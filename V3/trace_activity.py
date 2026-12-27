"""Isolate inlet tagging with controlled ±10% pulses. No controller or generator."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np

from .plant import Plant
from .config import Config


def simulate():
    cfg = Config().process_config().plant
    records = []
    for factor in (1.10, .90):
        fixed, instant, carried = (Plant(cfg), Plant(cfg, global_activity=True), Plant(cfg))
        for plant in (fixed, instant, carried):
            plant.reset()
        np.testing.assert_array_equal(instant.state, carried.state)
        u = fixed.nominal_inputs()
        for t in range(1, 241):
            batch = replace(u, mult_slow=factor if t <= 90 else 1.0)
            ref = fixed.step_one_minute(u)["pH3_true"]
            old = instant.step_one_minute(batch)
            new = carried.step_one_minute(batch)
            act = [new[f"slow_activity_{i}"] for i in range(1, 4)]
            records.append([factor, t, batch.mult_slow, *act, ref, old["pH3_true"], new["pH3_true"]])
        if max(carried.balance()["relative"].values()) > 1.e-8:
            raise AssertionError("material closure")
    return np.array(records)


def plot(data, folder, font):
    from .plot_comparison import mpl, plt, font_name, title, INK, FLUX, NEW, PRE, GRAY, RULE
    with mpl.rc_context({"font.family": [font_name(font), "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelcolor": GRAY}):
        fig, ax = plt.subplots(2, 2, figsize=(14, 8.65), sharex=True)
        fig.subplots_adjust(left=.09, right=.96, top=.75, bottom=.15, wspace=.21, hspace=.33)
        title(fig, "03", "只改变新料活性，观察库存更新与出口响应",
              "D2 名义状态，1、2 号槽直接投料，3 号槽仅接收上游来料。第 1 至 90 分钟改变活性，随后恢复为 1.00。")
        for i, sign in enumerate((1.10, .90)):
            _, t, a, a1, a2, a3, ref, old, new = data[data[:, 0] == sign].T
            at, ab = ax[:, i]
            at.set_title(f"入口活性  1.00 → {sign:.2f} → 1.00", pad=16, color=INK, weight="bold")
            for panel in (at, ab):
                panel.axvspan(0, 90, color="#F1F6F9")
                panel.grid(axis="y", color=RULE, lw=.8)
                panel.set(xlim=(0, 240), xticks=range(0, 241, 30))
                panel.tick_params(length=0, pad=6)
            at.step(np.r_[0,t], np.r_[1.,a], color=FLUX, lw=2, label="入口 / 全槽倍率")
            for line, color, label in zip((a1,a2,a3), (PRE,"#885785",NEW), ("1 号","2 号","3 号")):
                at.plot(np.r_[0,t], np.r_[1.,line], color=color, lw=2.25, label=label)
            at.set_ylim((.99, 1.11) if i == 0 else (.89, 1.01))
            ab.axhline(0, color=GRAY, lw=.7)
            ab.plot(t, old-ref, color=FLUX, lw=2, ls="--", label="全槽瞬变")
            ab.plot(t, new-ref, color=NEW, lw=2.4, label="随料传播")
            ab.set_xlabel("分钟", labelpad=6)
            k = int(np.argmax(abs(old-new)))
            ab.plot([t[k], t[k]], [old[k]-ref[k], new[k]-ref[k]], color=INK, lw=1.3, marker="o", ms=4)
            ab.text(.97, .84 if i == 0 else .08, f"最大差  {abs(old[k]-new[k]):.5f}  ·  第 {k+1} 分钟",
                    transform=ab.transAxes, ha="right", color=INK, fontsize=11)
        ax[0, 0].set_ylabel("慢相有效活性", labelpad=10)
        ax[1, 0].set_ylabel("相对恒定活性的出口 pH 差", labelpad=10)
        for row, items in ((0,4), (1,2)):
            handles, labels = ax[row,0].get_legend_handles_labels()
            fig.legend(handles, labels, ncol=items, loc="center", frameon=False,
                       bbox_to_anchor=(.51, .846 if row == 0 else .451), fontsize=11, columnspacing=2)
        fig.text(.047, .037, "两版共用积分输送和同一初态。下排都减去全程活性 1.00 的保持分支。此图是单因素压力试验，不能代表自然换批频率。",
                 color=GRAY, fontsize=10.7)
        fig.savefig(folder / "propagation.png", dpi=170)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--font", type=Path)
    p.add_argument("--csv-only", action="store_true")
    a = p.parse_args()
    a.directory.mkdir(exist_ok=True, parents=True)
    data = simulate()
    np.savetxt(a.directory / "activity.csv", data, delimiter=",", comments="", fmt="%.14g",
               header="factor,minute,inlet,a1,a2,a3,ph_reference,ph_global,ph_carried")
    if not a.csv_only:
        plot(data, a.directory, a.font)


if __name__ == "__main__":
    main()
