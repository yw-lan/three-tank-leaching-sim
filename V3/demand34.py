"""Distinguish direction around the setpoint from opposite hard violations.

All labels are retrospective conditional simulation labels, never triggers
available to a controller. Group bootstrap by parent, not by branch.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from .experiment34 import SEEDS, B, DRIVERS


def collect(directory, out):
    out.mkdir(parents=True, exist_ok=True)
    pieces, probes = {}, []
    (out/"curves").mkdir(exist_ok=True)
    for mode in ("main", "plan"):
        for seed in SEEDS:
            with np.load(directory/f"{mode}-{seed}.npz") as f:
                d = f["data"]
                v = d[:,:,:,0]
                if not np.isfinite(v).all() or v.shape[1:] != (B,120):
                    raise AssertionError("incomplete fork")
                if mode == "main":
                    with (directory/f"probes-{seed}.csv").open(encoding="utf8") as rows:
                        probes.extend(csv.DictReader(rows))
                for i,idx in enumerate(f["indices"]):
                    # Keep pH and first-hour driver means. Full minute data for the illustrated case.
                    key = (mode,seed,int(idx))
                    pieces[key] = (f["starts"][i], f["before"][i], v[i], d[i,:,:60,1:].mean(axis=1))
                    if key == ("main",34001,3):
                        np.savez_compressed(out/"example.npz", data=d[i], seed=seed,
                                            ordinal=idx, before=f["before"][i], origin=f["starts"][i],
                                            columns=f["columns"])
    with (out/"probes.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(probes[0]))
        w.writeheader()
        w.writerows(probes)
    for seed in SEEDS:
        bundle = {}
        for mode in ("main", "plan"):
            keys = [k for k in pieces if k[:2] == (mode,seed)]
            starts, before, y, x = [np.array(a) for a in zip(*(pieces[k] for k in keys))]
            bundle.update({mode+"_"+k:v for k,v in dict(
                seeds=[k[1] for k in keys],index=[k[2] for k in keys],origins=starts,
                before=before,ph=y,first_hour=x).items()})
        np.savez_compressed(out/"curves"/f"{seed}.npz", drivers=DRIVERS, **bundle)


def read(out, mode):
    parts = []
    for seed in SEEDS:
        with np.load(out/"curves"/f"{seed}.npz") as f:
            parts.append({k[len(mode)+1:]: f[k] for k in f.files if k.startswith(mode+"_")})
    return {k:np.concatenate([s[k] for s in parts]) for k in parts[0]}


def counts(z, band=.25):
    if band == .25:
        return (z > 3.5).sum(1), (z < 3.).sum(1)
    return (z >= 3.25+band).sum(1), (z <= 3.25-band).sum(1)


def final(y,h):
    return y[:,:,h-5:h].mean(-1)


def summarize(out):
    rng = np.random.default_rng(34009)
    boot = rng.integers(0,len(SEEDS),(2000,len(SEEDS)))
    stats, origins = [], []
    for name in ("main", "paired_main", "plan"):
        f = read(out,"plan" if name=="plan" else "main")
        ix = f["index"] % 4 == 0 if name == "paired_main" else slice(None)
        y,seeds,initial,ts = (f[k][ix] for k in ("ph","seeds","before","origins"))
        inband = abs(initial[:,0]-3.25) <= .25
        load = initial[:,2]
        for h in (30,60,90,120):
            z = final(y,h)
            p,m = counts(z)
            plus,minus = counts(z,.02)
            if name == "main":
                for i in range(len(seeds)):
                    origins.append([seeds[i],ts[i],initial[i,0],initial[i,1],load[i],h,
                                    z[i].min(),z[i].mean(),z[i].max(),p[i],m[i],plus[i],minus[i]])
            groups = {"all": np.ones(len(y),bool), "initial_in":inband,
                      "low":load<36.5, "normal":(load>=36.5)&(load<50), "high":load>=50}
            for group,keep in groups.items():
                if not keep.any():
                    continue
                two = (p>0)&(m>0)
                sr = np.array([((seeds==s)&keep&two).sum() for s in SEEDS])
                size = np.array([((seeds==s)&keep).sum() for s in SEEDS])
                num, den = sr[boot].sum(1), size[boot].sum(1)
                lo,hi = np.quantile(num[den>0]/den[den>0],[.025,.975])
                rec = dict(mode=name,group=group,H=h,n=int(keep.sum()),
                           strict=int(two[keep].sum()), parents=int((sr>0).sum()),
                           lower=lo,upper=hi,
                           both3=int(((p[keep]>=3)&(m[keep]>=3)).sum()),
                           pair_probability=float((2*p[keep]*m[keep]/(B*(B-1))).mean()),
                           p_high=float(p[keep].mean()/B),p_low=float(m[keep].mean()/B),
                           median_sd=np.median(z[keep].std(1)),
                           median_span=np.median(np.ptp(z[keep],axis=1)))
                for a in (1,2,3):
                    u,v = counts(z[keep],a/100.)
                    rec[f"center_{a}"] = int(((u>0)&(v>0)).sum())
                for n in (6,12,24):
                    u,v = counts(z[keep,:n])
                    rec[f"draws_{n}"] = int(((u>0)&(v>0)).sum())
                u,v = counts(y[keep,:,h-1])
                rec["one_min"] = int(((u>0)&(v>0)).sum())
                stats.append(rec)
    with (out/"demand.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f,fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)
    with (out/"origins.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","minute","measured","true","m_tot","horizon","min","mean","max",
                    "over_3p5","under_3","over_3p27","under_3p23"])
        w.writerows(origins)
    data = np.genfromtxt(out/"probes.csv",names=True,delimiter=",")
    probe = {}
    for h in (90,120):
        a = data[data["T"]==h]
        more = a["need"] > 0
        right = np.where(more,a["plus"],a["minus"])
        wrong = np.where(more,a["minus"],a["plus"])
        canonical = next(s for s in stats if s["mode"]=="main" and s["group"]=="all" and s["H"]==h)
        expected = canonical["strict"]
        assert len(a)==2*expected and np.all(a["need"].reshape(-1,2)==[1,-1])
        assert np.all((a["hold"]-3.25)*a["need"]>.25)
        probe[str(h)] = dict(n=len(a),
            expected_sign=int(((a["hold"]-right)*a["need"]>0).sum()),
            closer=int((abs(right-3.25)<abs(a["hold"]-3.25)).sum()),
            rescued=int((abs(right-3.25)<=.25).sum()), wrong_rescued=int((abs(wrong-3.25)<=.25).sum()),
            both_rescued=int((abs(right-3.25).reshape(-1,2)<=.25).all(1).sum()))
    (out/"probe_summary.json").write_text(json.dumps(probe,indent=2)+"\n",encoding="utf8")
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path,help="Raw experiments; omit to analyze shipped files")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.directory:
        collect(args.directory,args.out)
    for r in summarize(args.out):
        if r["group"]=="all": print(r["mode"],r["H"],r["strict"],r["n"],r["both3"])
