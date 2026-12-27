"""Long-trajectory audit for V3.3 and V3.4. No derivatives cross run boundaries.

Run after V3.experiment34 --part parents. Quantiles of levels and changes
pool equally long trajectories; correlations average within-run coefficients.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from ._baseline.disturbances import (RegimeWeekGenerator, _generate_batch_channel_with_switches,
                                    smooth_second_order_drift)
from .config import Config
from .experiment34 import CHANNELS, CLOCKS, SEEDS


VERSIONS = ("legacy", "causal")
LABELS = {"legacy": "V3.3", "causal": "V3.4"}
DISPLAY = (
    ("Mtot", "总给矿", "t/h"), ("M1", "1 号给矿", "t/h"), ("M2", "2 号给矿", "t/h"),
    ("M3", "3 号给矿", "t/h"), ("Fsup", "上清流量", "m³/h"), ("Fmix", "混合液流量", "m³/h"),
    ("Cf", "废酸浓度", "g/L"), ("beta", "可溶性 β", "比例"), ("theta", "快相份额 θ", "比例"),
    ("activity", "慢相活性", "倍率"), ("Csup", "上清酸度", "g/L"), ("Cmix", "混合液酸度", "g/L"),
    ("temp", "温度", "℃"), ("fe3", "上清铁", "g/L"),
)
NAMES = [k for k, _, _ in DISPLAY]
CUT = 240
MINUTES = 7200


def _save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _legacy(seed, raw):
    """Replay only frozen exogenous streams to obtain unlogged process covariates.

    Recover underlying Cf and beta targets without mistaking ripple for a
    switch. The frozen code draws 'hold' *after* a ramp, unlike V3.4.
    """
    cfg = Config(disturbances="legacy")
    options = cfg.process_config()
    dc = options.disturbance
    n = cfg.plan_minutes
    generator = RegimeWeekGenerator(options.plant, dc, total_minutes=n)
    exo = np.random.SeedSequence(seed).spawn(5)[1]
    generator.reset(np.random.default_rng(exo))
    primary = generator._spawn_streams(np.random.default_rng(exo))[2]
    records = {}
    for name, bounds in (("Cf", dc.v22_cf_bounds_gl), ("beta", dc.v22_beta_bounds)):
        records[name] = _generate_batch_channel_with_switches(
            primary, n, bounds, dc.v22_primary_batch_hold_min_range,
            dc.v22_primary_batch_ramp_min_range)
    for name, tau, smooth, sigma, bound, limits in (
            ("Cf", 110, 32, 1.35, dc.v22_cf_ripple_gl, dc.v22_cf_bounds_gl),
            ("beta", 120, 35, .0022, dc.v22_beta_ripple, dc.v22_beta_bounds)):
        wave = smooth_second_order_drift(primary, n, tau_ou_min=tau, tau_smooth_min=smooth,
                                        sigma=sigma, bounds=(-bound, bound))
        base = records[name][0]
        np.testing.assert_array_equal(np.clip(base + wave, *limits)[:len(raw)],
                                      raw[:, CHANNELS.index(name)])
    np.testing.assert_array_equal(generator._m_tot_traj[:len(raw)], raw[:, CHANNELS.index("Mtot")])
    extra = dict(temp=generator._temp_traj[CUT:len(raw)], fe3=generator._fe3_traj[CUT:len(raw)])
    return records, extra, generator.macro_id_traj[CUT:len(raw)]


def _starts(mask):
    return np.flatnonzero(mask & ~np.r_[False, mask[:-1]])


def _clock_report(version, seed, raw, clocks):
    """Return individual renewal records; do not impute censored durations."""
    rows = []
    def add(label, idx, jumps=None):
        idx = np.asarray(idx, dtype=int)
        for j, t in enumerate(idx):
            if t < CUT or t >= len(raw):
                continue
            gap = int(t - idx[j-1]) if j and idx[j-1] >= CUT else ""
            delta = "" if jumps is None else float(jumps[j])
            rows.append(dict(version=version, seed=seed, clock=label, minute=int(t-CUT),
                             previous_gap=gap, target_delta=delta))
    if version == "legacy":
        records, extra, macro = _legacy(seed, raw)
        for k, (base, idx) in records.items():
            # Do not measure a partial ramp as a completed target jump.
            idx = np.asarray([t for t in idx if t >= CUT and t + 45 < len(raw)], dtype=int)
            add(k, idx, base[idx+45] - base[idx-1])
        for k in ("theta", "activity"):
            # No added OU noise in these two frozen channels.
            x = raw[:, CHANNELS.index(k)]
            idx = _starts(np.r_[False, np.abs(np.diff(x)) > 1e-12])
            idx = idx[(idx >= CUT) & (idx + 45 < len(raw))]
            add(k, idx, x[idx+45]-x[idx-1])
        # Frozen class IDs 1/2/3 correspond to normal/low/high.
        load = np.choose(macro-1, [1,0,2])
    else:
        assert clocks.shape == (len(raw), len(CLOCKS)+4)
        for i, name in enumerate(CLOCKS):
            add(name, np.flatnonzero(np.diff(clocks[:, i]))+1)
        for j, k in enumerate(("Cf", "beta", "theta", "activity")):
            idx = np.flatnonzero(np.diff(clocks[:, 4 if j == 0 else 5])) + 1
            x = clocks[:, len(CLOCKS)+j]
            add(k, idx, x[idx] - x[idx-1])
        extra = dict(temp=np.full(MINUTES, 70.), fe3=np.full(MINUTES, 2.45))
        load = raw[CUT:, CHANNELS.index("load")]
    return rows, extra, load


def _mean_corr(x, y):
    # Each row is one run. Constant segments have undefined correlation.
    xc, yc = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
    valid = (np.ptp(x, axis=1)>1e-12) & (np.ptp(y, axis=1)>1e-12)
    if not valid.any():
        return None, 0
    norm = np.sqrt((xc*xc).sum(1) * (yc*yc).sum(1))
    return float(np.mean((xc*yc).sum(1)[valid]/norm[valid])), int(valid.sum())


def _score(row, ph, prefix):
    deviation = np.abs(ph - 3.25)
    row[prefix+"_band"] = (deviation <= .25).mean()
    row[prefix+"_low"] = (ph < 3.).mean()
    row[prefix+"_high"] = (ph > 3.5).mean()
    row[prefix+"_mae"] = deviation.mean()
    row[prefix+"_excess"] = np.maximum(deviation-.25, 0).mean()


def _window_mask(mask, lag):
    # Rolling all-clear test includes both endpoints, not just the first one.
    acc = np.pad(np.cumsum(mask, axis=1), ((0,0),(1,0)))
    return acc[:,lag+1:] == acc[:,:-lag-1]


def collect(directory, out, seeds=SEEDS):
    amplitudes, scores, chronology, correlations, batches, clips = [], [], [], [], [], []
    for version in VERSIONS:
        series = defaultdict(list)
        for seed in seeds:
            with np.load(directory/f"{version}-{seed}.npz", allow_pickle=False) as d:
                raw, clk = d["history"], d["clocks"]
                np.testing.assert_array_equal(d["channels"], CHANNELS)
                assert int(d["seed"]) == seed and raw.shape == (CUT+MINUTES, len(CHANNELS))
                assert np.isfinite(raw).all()
                if version == "causal":
                    # One initial sample, and a newly committed sample after each advance.
                    totals = dict(zip(d["clip_keys"], d["clip_counts"]))
                    for name in ("cf_noise","beta_noise","cf","beta","sup","mix","csup","cmix"):
                        n = int(totals.get(name, 0))
                        clips.append(dict(seed=seed, channel=name, n=n, committed=len(raw)+1,
                                          rate=n/(len(raw)+1)))
            records, extra, load = _clock_report(version, seed, raw, clk)
            chronology.extend(records)
            x = dict(zip(CHANNELS, raw[CUT:].T))
            x.update(extra)
            for key, values in x.items():
                series[key].append(values)
            pump = x["Fmix"] == 0
            old = version == "legacy"
            row = dict(version=version, seed=seed, n=MINUTES, low=(load==0).mean(),
                       normal=(load==1).mean(), high=(load==2).mean(),
                       m3_open=(x["M3"]>0).mean(), zero_mix_min=int(pump.sum()),
                       zero_mix_runs=len(_starts(pump)), pump_wake_min=int((x["load"]==5).sum()),
                       transfer_wake_min=int((x["load"]==4).sum()))
            _score(row, x["ph"], "true")
            _score(row, x["meas"], "measured")
            mask = x["load"] < 4 if old else np.ones(MINUTES, bool)
            _score(row, x["ph"][mask], "non_event_true")
            _score(row, x["ph"][:60], "first_hour")
            _score(row, x["ph"][240:300], "hour_five")
            scores.append(row)
        matrix = {k: np.stack(v) for k,v in series.items()}
        events = matrix["load"] >= 4
        pump = matrix["load"] == 5
        no_event = _window_mask(events, 60)
        no_pump = _window_mask(pump, 60)
        for key in NAMES+["ph", "meas", "q1", "q2"]:
            x = matrix[key]
            d = np.abs(x[:,60:]-x[:,:-60])
            q05, q50, q95 = np.percentile(x, [5,50,95])
            row = dict(version=version, channel=key, mean=x.mean(), sd=x.std(),
                       within_sd=x.std(axis=1).mean(), p05=q05, p50=q50, p95=q95,
                       minimum=x.min(), maximum=x.max(), p95_abs_delta60=np.percentile(d,95),
                       p99_abs_delta60=np.percentile(d,99), max_abs_delta60=d.max(),
                       no_pump_sd=x[~pump].std(), no_pump_p95_delta60=np.percentile(d[no_pump],95),
                       non_event_sd=x[~events].std(), non_event_p95_delta60=np.percentile(d[no_event],95))
            for lag in (60,240):
                row[f"acf{lag}"], row[f"acf{lag}_n"] = _mean_corr(x[:,lag:], x[:,:-lag])
            amplitudes.append(row)
        for i, k in enumerate(NAMES):
            for j in range(i+1, len(NAMES)):
                v = NAMES[j]
                r, n = _mean_corr(matrix[k], matrix[v])
                correlations.append(dict(version=version, x=k, y=v, lag_y=0, r=r, valid_runs=n))
        for lag in (-240,-120,-60,60,120,240):
            x,y = matrix["Mtot"], matrix["Fsup"]
            a,b = (x[:,:-lag],y[:,lag:]) if lag > 0 else (x[:,-lag:],y[:,:lag])
            r,n = _mean_corr(a,b)
            correlations.append(dict(version=version,x="Mtot",y="Fsup",lag_y=lag,r=r,valid_runs=n))
        for name in (*CLOCKS, "Cf","beta","theta","activity"):
            records = [r for r in chronology if r["version"]==version and r["clock"]==name]
            if not records:
                continue
            gaps = [r["previous_gap"] for r in records if r["previous_gap"]!=""]
            changes = [abs(r["target_delta"]) for r in records if r["target_delta"]!=""]
            row = dict(version=version, clock=name, events=len(records), gaps=len(gaps))
            for k, v in (("gap",gaps), ("abs_jump",changes)):
                for p in (0,5,50,95,100):
                    row[f"{k}_p{p:02}"] = float(np.percentile(v,p)) if v else ""
            batches.append(row)
    for name, rows in (("amplitudes",amplitudes), ("scores",scores), ("chronology",chronology),
                       ("correlations",correlations), ("batches",batches), ("clips",clips)):
        _save(out/(name+".csv"), rows)
    return amplitudes, correlations


def _amplitude(rows, n, destination):
    from .plot_comparison import plt, Line2D, Rectangle, INK, GRAY, NEW, OLD, RULE, title
    base = {(r["version"], r["channel"]):r for r in rows}
    fig = plt.figure(figsize=(15,9.5))
    title(fig, "01", "扰动幅度与时间尺度   /   全时段离散度、短时变化和持续性",
          f"每版 {n} 条独立轨迹，各 120 小时。去掉 240 分钟预热后统计。旧版包含转矿和停泵，新版主实验将它们单列。")
    def lab(x,y,t,c=INK,fs=11,align="center",bold=False):
        fig.text(x,y,t,color=c,fontsize=fs,ha=align,va="center",weight="bold" if bold else "normal")
    for x,t in ((.265,"总体标准差"),(.435,"60 分绝对变化 P95"),(.615,"新版 / 旧版"),(.808,"60 分相关"),(.922,"240 分相关")):
        lab(x,.831,t,fs=12,bold=True)
    lab(.045,.831,"通道",fs=12,bold=True,align="left")
    lab(.157,.831,"单位",fs=12,bold=True)
    for x in (.265,.435,.808,.922):
        shift = .04 if x < .5 else .026
        lab(x-shift,.793,"V3.3",OLD)
        lab(x+shift,.793,"V3.4",NEW)
    for x,s in ((.532,"0"),(.665,"1.0"),(.698,"1.25")):
        lab(x,.793,s,GRAY,10)
    top,bot=.769,.134
    step=(top-bot)/len(DISPLAY)
    for i in [0,4,6,10,12,len(DISPLAY)]:
        y=top-step*i
        fig.add_artist(Line2D([.035,.967],[y,y],color=RULE,lw=.8))
    for i,(key,name,unit) in enumerate(DISPLAY):
        y=top-step*(i+.5)
        if i%2==0:
            fig.add_artist(Rectangle((.035,y-step/2),.932,step,transform=fig.transFigure,
                                     zorder=-1,facecolor="#F2F7FA"))
        lab(.045,y,name,align="left",bold=i==0)
        lab(.157,y,unit,GRAY,10)
        v=[base[m,key] for m in VERSIONS]
        for j,(field,x) in enumerate((("sd",.265),("p95_abs_delta60",.435))):
            for a,c,offset in ((0,OLD,-.04),(1,NEW,.04)):
                value=v[a][field]
                lab(x+offset,y,"0" if value<1.e-12 else f"{value:.3g}",c)
            ratio=v[1][field]/v[0][field] if v[0][field]>1.e-12 else 0.
            color=OLD if j==0 else NEW
            fig.add_artist(Rectangle((.532,y+.003-j*.013),ratio*.133,.007,
                                     transform=fig.transFigure,facecolor=color))
        for lag,x in ((60,.808),(240,.922)):
            for a,c,offset in ((0,OLD,-.026),(1,NEW,.026)):
                value=v[a]["acf"+str(lag)]
                lab(x+offset,y,"—" if value is None else f"{value:.2f}",c)
    fig.add_artist(Line2D([.665,.665],[top,bot],color="#C77737",lw=.85,ls="--"))
    lab(.042,.093,"比值图     上条为总体标准差之比，下条为 60 分变化 P95 之比。虚线表示两版相等。每行仅在同一通道内比较。",GRAY,10.6,"left")
    lab(.042,.053,"变化量均由同轨迹两时刻相减。相关系数先在轨迹内计算再等权平均，剔除常值轨迹。新版温度与上清铁固定，故相关系数无定义。",
        GRAY,10.6,"left")
    fig.savefig(destination,dpi=164)
    plt.close(fig)


def _correlation(rows, n, destination):
    from .plot_comparison import mpl, plt, INK, GRAY, NEW, OLD, title
    from matplotlib.colors import LinearSegmentedColormap
    colors = LinearSegmentedColormap.from_list("paired", ["#a84121","#f0bba2","#f8faf9","#97d3ca","#00665b"])
    fig = plt.figure(figsize=(16.4,9.8))
    title(fig,"02","扰动的同步相关与滞后相关   /   负荷与上清的先后关系",
          f"每版 {n} 条 120 小时轨迹。下三角为同时刻 Pearson 相关的轨迹均值。内嵌折线为总矿在前、上清在后的时间偏移。")
    short = ["总矿","1 号矿","2 号矿","3 号矿","上清量","混合量","废酸浓度","可溶性","快相份额","慢相活性","上清酸度","混合酸度"]
    top=.786
    width=.38
    height=width*16.4/9.8
    valid_counts=[]
    for version,left,col in zip(VERSIONS,(.091,.582),(OLD,NEW)):
        ax=fig.add_axes([left,top-height,width,height])
        selected={(r["x"],r["y"],r["lag_y"]):r for r in rows if r["version"]==version}
        z=np.full((12,12),np.nan)
        for i,x in enumerate(NAMES[:12]):
            for j,y in enumerate(NAMES[:i]):
                value=selected[y,x,0]["r"]
                if value is None:
                    continue
                z[i,j]=value
                ax.text(j,i,f"{value:.2f}" if abs(value)>=.005 else "0.00",ha="center",va="center",
                        fontsize=9.2,color="white" if abs(value)>.65 else INK)
        valid_counts.append(selected["Mtot","M3",0]["valid_runs"])
        im=ax.imshow(z,vmin=-1,vmax=1,cmap=colors,interpolation="none")
        ax.set_xticks(np.arange(11),labels=short[:11],rotation=32,ha="right",fontsize=10)
        ax.set_yticks(np.arange(1,12),labels=short[1:],fontsize=10)
        ax.tick_params(length=0,pad=5)
        ax.set_xticks(np.arange(-.5,12),minor=True)
        ax.set_yticks(np.arange(-.5,12),minor=True)
        ax.grid(which="minor",color="white",lw=1.5)
        ax.tick_params(which="minor",length=0)
        for s in range(12):
            ax.text(s,s,short[s],ha="center",va="center",fontsize=9.2,color=GRAY)
        fig.text(left-.04,.824,LABELS[version]+("    原扰动" if version=="legacy" else "    因果扰动"),
                 fontsize=13.5,weight="bold",color=col)
        a=fig.add_axes([left+.18,top-.175,.188,.168])
        lags=[-240,-120,-60,0,60,120,240]
        r=[selected["Mtot","Fsup",t]["r"] for t in lags]
        a.plot(lags,r,color=col,marker="o",ms=4.5,lw=2)
        a.axvline(0,ls="--",color=GRAY,alpha=.6,lw=.8)
        a.set(xlim=(-260,260),xticks=lags,ylim=(.20,.85),yticks=[.3,.5,.7])
        a.tick_params(length=0,pad=4,labelsize=8.5)
        a.grid(axis="y",color="#D7E2E8")
        a.set_title("总矿(t) 与上清流量(t + 分钟)",fontsize=10.6,color=INK)
        for t,v in zip(lags,r):
            if t in (-240,0,240):
                a.text(t,v+.05,f"{v:.2f}",color=col,ha="center",fontsize=10.3)
    cb=fig.colorbar(im,cax=fig.add_axes([.712,.84,.248,.012]),orientation="horizontal",
                    ticks=(-1,-.5,0,.5,1))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,labelsize=9)
    fig.text(.046,.044,f"正偏移表示上清滞后于总矿。3 号矿仅统计有变化的轨迹，旧版 {valid_counts[0]} 条、新版 {valid_counts[1]} 条。共用换批时钟并不要求各属性同向变化。",
             color=GRAY,fontsize=10.7)
    fig.savefig(destination,dpi=164)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--font",type=Path)
    parser.add_argument("--csv-only",action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    a,c=collect(args.directory,args.out)
    if not args.csv_only:
        from .plot_comparison import mpl, font_name, GRAY
        with mpl.rc_context({"font.family":[font_name(args.font),"DejaVu Sans"],
                             "xtick.color":GRAY,"ytick.color":GRAY,
                             **{"axes.spines."+s:False for s in ("left","right","top","bottom")}}):
            _amplitude(a,len(SEEDS),args.out/"amplitude.png")
            _correlation(c,len(SEEDS),args.out/"correlation.png")


if __name__ == "__main__":
    main()
