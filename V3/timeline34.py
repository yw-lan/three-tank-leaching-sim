"""An unselected long trace: first parent, 15-minute means for display only."""
import argparse
from pathlib import Path

import numpy as np

from .experiment34 import SEEDS, CHANNELS


def draw(directory, out, font):
    from .plot_comparison import mpl, plt, font_name, INK, GRAY, NEW, OLD, RULE, title
    seed = SEEDS[0]
    keys = ("Mtot","Fsup","Cf","beta","activity","ph")
    labels = ("总给矿  /  t/h","酸上清  /  m³/h","废酸浓度  /  g/L","可溶性 β","慢相活性","出口真 pH")
    if directory is not None:
        xs = []
        for version in ("legacy","causal"):
            with np.load(directory/f"{version}-{seed}.npz") as f:
                a=f["history"][240:,[CHANNELS.index(k) for k in keys]]
                xs.append(a.reshape(480,15,len(keys)).mean(1))
        np.savez_compressed(out/"timeline.npz",means=xs,seed=seed,columns=keys)
    with np.load(out/"timeline.npz") as z:
        x=z["means"]
    with mpl.rc_context({"font.family":[font_name(font),"DejaVu Sans"],"axes.labelcolor":GRAY,
                         "xtick.color":GRAY,"ytick.color":GRAY,"axes.titlecolor":INK,
                         **{"axes.spines."+s:False for s in ("top","bottom","left","right")}}):
        fig,axes=plt.subplots(6,2,figsize=(14,10.4),sharex=True,sharey="row")
        fig.subplots_adjust(left=.14,right=.95,hspace=.34,wspace=.1,bottom=.115,top=.807)
        title(fig,"06","原 PI 下的 120 小时轨迹   /   种子 10023",
              "选用首条轨迹。两栏使用相同随机种子，调度规则不同，时间轴上的换批和工况不一一对应。各行左右共享纵轴。")
        for i,label in enumerate(labels):
            fig.text(.022,axes[i,0].get_position().y0+.033,label,fontsize=10.4,va="center",color=INK)
            for j,color in enumerate((OLD,NEW)):
                a=axes[i,j]
                if i==5:
                    a.axhspan(3,3.5,color="#DEF2EB")
                    a.axhline(3.25,color=GRAY,ls="--",lw=.8)
                    a.set_yticks([2.5,3,3.5])
                if i==0:
                    a.set_title(("V3.3 原扰动","V3.4 逐分钟生成")[j],color=color,pad=13,weight="bold")
                a.plot((np.arange(len(x[j]))+.5)/4,x[j,:,i],lw=1.5,color=color)
                a.grid(axis="x",color=RULE,lw=.7)
                a.set_xticks(range(0,121,12))
                a.set_xlim(0,120)
                a.tick_params(length=0,labelsize=9.4)
                if i==5:
                    a.set_xlabel("正式运行时间 / 小时")
        fig.text(.046,.026,"图中每点为 15 分钟均值。绿色底纹为 pH 合格带。实际评分按每分钟真值计算，包含均值曲线可能掩盖的短时越界。",
                 color=GRAY,fontsize=10.6)
        fig.savefig(out/"timeline.png",dpi=158)
        plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--font",type=Path)
    a=p.parse_args()
    draw(a.directory,a.out,a.font)
