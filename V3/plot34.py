"""Generate closed-loop, branching and example figures for the V3.4 report."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .plot_comparison import mpl, plt, font_name, title, INK, GRAY, NEW, OLD, RULE, PRE, CHANGE

MUTED = "#8AA1AD"


def rows(folder,name):
    with (folder / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def finish(fig, out, filename, note):
    fig.text(.045,.033,note,fontsize=10.8,color=GRAY)
    fig.savefig(out / (filename+".png"), dpi=156)
    plt.close(fig)


def crossing(out):
    c = [r for r in rows(out,"crossed.csv") if int(r["minutes"])==7200]
    q = rows(out,"acid_only.csv")
    def vector(records, field, source, optional=None):
        return np.array([100*float(r["in_band"]) for r in records if r[field]==source
                         and (not optional or r["properties"]==optional)])
    data = [vector(c,"flows","legacy","legacy"),vector(c,"flows","causal","legacy"),
            vector(q,"other_inputs","legacy"),vector(c,"flows","legacy","causal"),
            vector(q,"other_inputs","causal"),vector(c,"flows","causal","causal")]
    labels = ["全部使用旧版","只换五路流量","只换废酸浓度","只换隐藏来料属性",
              "只保留旧废酸浓度","全部使用新版"]
    fig=plt.figure(figsize=(14,7.6))
    title(fig,"03","同一套 PI 下，哪些来料变化影响达标率？",
          "每行 12 条 120 小时轨迹。点为各条轨迹，竖线和右侧数字为均值。五路流量不含双阀废酸，隐藏来料属性包含废酸浓度。")
    ax=fig.add_axes([.226,.20,.63,.59])
    ax.set(xlim=(10,101),ylim=(-.65,5.65),xticks=range(10,101,10),yticks=[],
           xlabel="3 号槽真实出口 pH 达标分钟占比   /   %")
    ax.grid(axis="x",color=RULE,linewidth=.8)
    for i,(label,r) in enumerate(zip(labels,data)):
        j=5-i
        color=OLD if not i else NEW if i==5 else CHANGE if i in (2,4) else PRE
        ax.text(-.03,j,label,transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=12,color=INK)
        ax.text(1.03,j,f"{r.mean():.2f}%",transform=ax.get_yaxis_transform(),ha="left",
                va="center",fontsize=13,weight="bold",color=color)
        ax.plot([min(r),max(r)],[j,j],lw=1.3,color=color,alpha=.45)
        ax.scatter(r,j+np.linspace(-.11,.11,len(r)),s=40,zorder=3,color=color,edgecolor="white",lw=.6)
        ax.plot([r.mean()]*2,[j-.28,j+.28],color=INK,lw=2.6)
    finish(fig,out,"crossed","交叉回放仅用于拆分影响。序列组合可能改变流量与成分的联合关系，各行差值不能直接相加。旧版含独立事件，新版主库未注入压力试验。")


def demand(out):
    records=rows(out,"demand.csv")
    r=[x for x in records if x["mode"]=="main" and x["group"]=="all"]
    fig=plt.figure(figsize=(14,8.1))
    title(fig,"04","同一历史下，有多少起点需要相反方向的调节？",
          "每个目标取到期前 5 分钟的出口真 pH 均值。每个起点保持双阀设定，放开尚未承诺的未来计划。两侧须来自不同未来。")
    a,b=fig.subplots(1,2,gridspec_kw={"width_ratios":[1.02,1]})
    fig.subplots_adjust(left=.08,right=.95,bottom=.22,top=.74,wspace=.25)
    a.set_title("240 个起点   /   不同判据的命中比例",loc="left",pad=17)
    x=np.arange(len(r))
    for j,(field,color,label) in enumerate([("center_2",MUTED,"偏离 3.25 两侧各 ≥0.02"),
                                           ("strict",NEW,"越过 3.00 和 3.50"),("both3",CHANGE,"各侧越界 ≥3 条")]):
        y=np.array([int(t[field]) for t in r])
        pos=x+(j-1)*.24
        a.bar(pos,y/2.4,.212,label=label,color=color,zorder=3)
        for xi,yi in zip(pos,y):
            a.text(xi,yi/2.4+1.6,f"{yi}",color=color,fontsize=11,ha="center")
    a.set(ylim=(0,75),ylabel="起点占比 / %",xlabel="目标时间 / 分钟")
    a.set_xticks(x,labels=[30,60,90,120])
    a.legend(frameon=False,fontsize=10,loc="upper left")
    b.set_title("严格双向越界   /   抽取未来的数量影响结果",loc="left",pad=17)
    for h,c in ((120,NEW),(90,PRE)):
        s=next(t for t in r if int(t["H"])==h)
        v=np.array([int(s[f"draws_{n}"]) for n in (6,12,24)])
        b.plot([6,12,24],v/2.4,lw=2.5,color=c,marker="o",ms=7,label=f"{h} 分钟")
        for xi,yi in zip((6,12,24),v):
            b.text(xi,yi/2.4+1.3,f"{yi}/240",fontsize=11,ha="center",color=c)
    b.set(xlim=(3,27),xticks=(6,12,24),ylim=(0,35),xlabel="每个起点取前几条未来",ylabel="起点占比 / %")
    b.legend(frameon=False,loc="upper left")
    for ax in (a,b):
        ax.grid(axis="y",lw=.8,color=RULE)
    fig.text(.045,.098,"左图柱顶为起点数。右图复用同一批未来，更多抽样更容易同时观察到两侧尾部。",color=GRAY,fontsize=11)
    finish(fig,out,"demand","命中比例是抽样方案下的起点统计。不能解释为工厂发生冲突的概率，也不能表示可观测策略已经知道应向哪个方向调节。")


def example(out):
    with np.load(out/"example.npz") as f:
        d,start,seed,before=f["data"],int(f["origin"]),int(f["seed"]),f["before"]
    z=d[:,-5:,0].mean(1)
    high, low= z>3.5, z<3
    ids = [np.flatnonzero(g)[0] for g in (high,low)]
    fig=plt.figure(figsize=(14,9.25))
    title(fig,"05",f"同一历史的 24 条未来   /   种子 {seed}，正式运行第 {start} 分钟",
          f"起点实测 pH {before[0]:.3f}，两阀保持 {before[3]:.2f}、{before[4]:.2f} m³/h。"
          f"120 分钟末段均值有 {high.sum()} 条高于上限、{low.sum()} 条低于下限、{(~(high|low)).sum()} 条达标。")
    ax=fig.add_axes([.083,.49,.86,.32])
    ax.set_title("3 号槽出口真 pH   /   粗线为两侧各自按抽样顺序出现的第一条越界分支",loc="left")
    ax.axhspan(3.,3.5,color="#EBF6F2")
    ax.axhline(3.25,color=GRAY,ls="--",lw=.95)
    ax.axvspan(115,120,color="#E8EEF3",alpha=.7)
    for val in [3.,3.5]: ax.axhline(val,color=GRAY,lw=.85)
    t=np.arange(1,121)
    for i,q in enumerate(d):
        color=CHANGE if high[i] else PRE if low[i] else MUTED
        ax.plot(t,q[:,0],color=color,lw=2.7 if i in ids else 1.12,
                alpha=1. if i in ids else .52,zorder=4 if i in ids else 1)
    for i,col in zip(ids,(CHANGE,PRE)):
        ax.scatter([120],[d[i,-1,0]],color=col,zorder=6)
    ax.set_xlim(0,121)
    ax.set_xticks(range(0,121,15))
    ax.set_yticks([2.5,2.75,3,3.25,3.5,3.75])
    ax.grid(axis="y",color=RULE,lw=.6)
    for j,(channel,label) in enumerate([(1,"总给矿 / t/h"),(2,"酸上清 / m³/h"),(4,"废酸浓度 / g/L")]):
        a=fig.add_axes([.083+j*.301,.17,.258,.218])
        a.set_title(label,loc="left")
        for i,col in zip(ids,(CHANGE,PRE)):
            a.plot(t-1,d[i,:,channel],lw=2.1,color=col)
        a.set(xlim=(0,120),xticks=(0,30,60,90,120),xlabel="自起点经过的分钟")
        a.grid(axis="y",lw=.7,color=RULE)
    for x,i,col,s in zip((.065,.41),ids,(CHANGE,PRE),("高侧，需增酸","低侧，需减酸")):
        fig.text(x,.073,f"分支 {i+1:02d}    {s}    末段 pH {z[i]:.3f}",color=col,fontsize=11.5,weight="bold")
    finish(fig,out,"example","示例按双向越界事后选取，未施加酸浓度冲击。下排为两条粗线对应的实际入口变化，其他来料也在变化。来料真值仅用于仿真诊断。")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--font",type=Path)
    args=p.parse_args()
    with mpl.rc_context({"font.family":[font_name(args.font),"DejaVu Sans"],
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.bottom":False,
                         "axes.spines.left":False,"axes.titleweight":"bold","axes.titlesize":12.3,
                         "axes.titlecolor":INK,"axes.titlepad":11,"axes.labelcolor":GRAY,
                         "xtick.color":GRAY,"ytick.color":GRAY,"xtick.major.size":0,
                         "ytick.major.size":0,"axes.labelpad":8,"xtick.major.pad":6,"ytick.major.pad":5}):
        crossing(args.out)
        demand(args.out)
        example(args.out)


if __name__=="__main__":
    main()
