"""Render V3.3 paired replay figures from channels.npz. Requires matplotlib."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

INK, GRAY, RULE = "#133148", "#486477", "#D7E2E8"
PRE, CHANGE = "#1C709A", "#C15322"
OLD, FLUX, NEW, DIFF = "#465A71", "#D18426", "#007D72", "#A54925"


def font_name(path):
    if path:
        font_manager.fontManager.addfont(str(path))
        return font_manager.FontProperties(fname=str(path)).get_name()
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "PingFang SC",
                 "WenQuanYi Zen Hei", "SimHei", "Noto Sans CJK JP", "Arial Unicode MS"):
        if name in installed:
            return name
    raise RuntimeError("No CJK font found. Pass --font /path/to/font.otf or install a CJK font.")


def number(value):
    """Three significant digits without common-offset labels."""
    return f"{value:.3g}" if value >= 1e-4 or value == 0 else f"{value:.2e}"


def title(fig, index, name, detail):
    fig.text(.045, .953, index, color=NEW, weight="bold", size=18, va="center")
    fig.text(.096, .953, name, color=INK, weight="bold", size=18, va="center")
    fig.text(.045, .901, detail, color=GRAY, size=11.2, va="center")


def overview(y, dest):
    # Subtract the within-version hold before differencing the two models.
    d = y[2] - y[0]
    d[:, :, 1:] -= d[:, :, :1]
    peaks = np.max(np.abs(d), axis=-1)
    med = np.median(peaks, axis=0)
    fig = plt.figure(figsize=(14, 8.65))
    n = y.shape[1]
    title(fig, "01", "保持走势与动作增量的版本差异",
          f"每个点为一个起点在 120 分钟内的最大绝对差。每种时段各 {n} 个点，竖线和右表表示中位数。")
    bottom, height = .175, .62
    top, head = bottom + height, .834
    left, width = .292, .465
    step = height / 9
    fig.text(.045, head, "持续时间", size=11, color=GRAY)
    fig.text(.125, head, "动作  (1 号, 2 号)", size=11, color=GRAY)
    fig.text(left, head, "最大绝对差   /   pH     ·     对数刻度", size=11, color=GRAY)
    for col, name, color in ((.848, "换批前", PRE), (.95, "换批时", CHANGE)):
        fig.text(col, head, name, ha="right", size=11.3, color=color, weight="bold")
    ax = fig.add_axes([left, bottom, width, height], facecolor="none")
    actions = ["基准保持", "只增 1 号  (+6, 0)", "只增 2 号  (0, +6)", "同步增酸  (+6, +6)",
               "同步减酸  (−6, −6)", "换配  (+6, −6)", "换配  (−6, +6)",
               "同步增酸  (+6, +6)", "换配  (+6, −6)"]
    floor = 1.e-8
    x = np.maximum(peaks, floor)
    for j, label in enumerate(actions):
        center = top - (j + .5) * step
        if j in (0, 7, 8):
            fig.add_artist(Rectangle((.035, center - step/2), .93, step,
                                     transform=fig.transFigure, zorder=-2,
                                     facecolor="#E8F4F2" if not j else "#F1F6F9"))
        if j in (0, 1, 7):
            fig.text(.045, center, {0: "保持", 1: "5 分钟", 7: "90 分钟"}[j],
                     color=INK, weight="bold", va="center", size=11.4)
        fig.text(.125, center, label, va="center", color=INK, size=11.3)
        for i, (color, col) in enumerate(((PRE, .848), (CHANGE, .95))):
            xp = x[:, i, j]
            pos = j + (2*i-1) * .178
            ax.hlines(pos, xp.min(), xp.max(), lw=1.25, color=color, alpha=.5)
            ax.scatter(xp, pos + np.linspace(-.091, .091, n), color=color, s=29,
                       edgecolor="white", linewidth=.6, alpha=.91, zorder=3)
            ax.scatter(max(floor, med[i, j]), pos, marker="|", s=146,
                       linewidth=2.65, color=INK, zorder=4)
            fig.text(col, center, number(med[i, j]), ha="right", va="center", color=color,
                     size=11.3, fontfamily="DejaVu Sans")
    for k in (0, 1, 7, 9):
        yy = top - k * step
        fig.add_artist(Line2D([.035, .965], [yy, yy], color=RULE, lw=.85))
    ax.set_xscale("log")
    ax.set_xlim(x.min() / 1.55, x.max() * 1.55)
    ax.set_ylim(8.5, -.5)
    ax.set_yticks([])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=RULE, linestyle="--", lw=.8)
    ax.tick_params(axis="x", pad=6, which="both", length=0)
    ax.xaxis.set_major_formatter(ticker.LogFormatterMathtext())
    note = "换批时取活性开始变化所在的 5 分钟区间起点，换批前取该起点前 150 分钟。设定增量单位为 m³/h。"
    if np.any(peaks < floor):
        note += "  小于 10⁻⁸ 的点压至 10⁻⁸。"
    fig.text(.045, .084, "基准比较两版保持曲线。动作增量先在各版内扣除自身保持曲线，再比较 V3.3 与 V3.2。", size=11, color=INK)
    fig.text(.045, .044, note, size=10.3, color=GRAY)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def case(y, activity, seeds, dest):
    response = y[:, :, 1, 7:9] - y[:, :, 1, :1]
    change = response[2] - response[0]
    k, _, _ = np.unravel_index(np.argmax(np.abs(change)), change.shape)
    t = np.arange(1, y.shape[-1] + 1)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.8))
    fig.subplots_adjust(left=.097, bottom=.117, top=.788, right=.956, hspace=.62, wspace=.215)
    title(fig, "02", f"同一入口换批下的保持与调节响应    ·    种子 {seeds[k]}",
          "在换批时点的两种 90 分钟动作中，选取增量差峰值最大的案例。第 90 分钟结束后恢复原设定。")
    curves = [(NEW, "-", "V3.3  活性随料传播"), (FLUX, (0, (2, 2)), "新输送＋全槽倍率"),
              (OLD, (0, (5, 3)), "V3.2  全槽活性同步变化")]
    handles = [Line2D([], [], lw=2.2, color=c, linestyle=ls, label=label)
               for c, ls, label in curves + [(DIFF, "-", "增量差  V3.3 − V3.2")]]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="center", bbox_to_anchor=(.5, .856),
               handlelength=3.3, columnspacing=2.1, fontsize=11)
    for i, ax in enumerate(axes.flat):
        ax.set_xlim(0, t[-1])
        ax.set_xticks(np.arange(0, t[-1]+1, 30))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.6g}"))
        ax.grid(axis="y", color=RULE, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.margins(y=.13)
        if i > 1:
            ax.axvline(90, color="#9AAFB8", ls="--", lw=1.1)
            ax.axhline(0, color="#94A6B2", lw=.95)
        if i > 3:
            ax.set_xlabel("自决策起经过时间  /  分钟", labelpad=5, fontsize=10.5)
    axes[0, 0].plot(t, activity[k, 1], color=INK, lw=2.15)
    axes[0, 0].set_title("新入料慢相活性倍率", loc="left")
    axes[0, 1].set_title("保持双阀设定   /   3 号出口 pH", loc="left")
    # Show the transport-only version over the old one when visually indistinguishable.
    for m in (2, 0, 1):
        color, ls, _ = curves[2 - m]
        axes[0, 1].plot(t, y[m, k, 1, 0], lw=[2.2, 1.55, 2.4][m], color=color, ls=ls)
    for j, name in enumerate(["同步增酸  (+6, +6)", "等总设定换配  (+6, −6)"]):
        axes[1, j].set_title(name + "   /   pH 增量", loc="left")
        for m in (2, 0):
            color, ls, _ = curves[2 - m]
            axes[1, j].plot(t, response[m, k, j], color=color, ls=ls, lw=2.15)
        ax = axes[2, j]
        ax.set_title(("同步增酸" if j == 0 else "等总设定换配") + "   /   pH 增量差", loc="left")
        diff = change[k, j]
        imax = int(np.argmax(np.abs(diff)))
        ax.plot(t, diff, color=DIFF, lw=2)
        ax.fill_between(t, 0, diff, color=DIFF, alpha=.09)
        ax.scatter(t[imax], diff[imax], color=DIFF, s=33, zorder=4)
        ax.text(1, 1.073, f"最大绝对差 {number(abs(diff[imax]))}   ·   第 {t[imax]} 分钟",
                ha="right", color=DIFF, fontsize=10.5, transform=ax.transAxes)
    lim = max(abs(a) for ax in axes[2] for a in ax.get_ylim())
    for ax in axes[2]:
        ax.set_ylim(-lim, lim)
    fig.text(.046, .032, "设定增量单位为 m³/h。增量是动作分支与同版本保持分支之差。末排使用相同纵轴，正值表示 V3.3 的增量更高。", color=GRAY, size=10.6)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def boundary(y, seeds, dest):
    """Show the unique natural-switch classification change in this experiment."""
    switch = y[:, :, 1]
    ok = np.all(np.abs(switch - 3.25) <= .25, axis=-1)
    flips = np.argwhere(ok[2] != ok[0])
    if len(flips) != 1 or seeds[flips[0, 0]] != 30013 or flips[0, 1] != 8:
        raise ValueError("Expected one switch classification change at seed 30013, action +-90")
    k, j = flips[0]
    raw, hold = switch[:, k, j], switch[:, k, 0]
    inc = raw - hold
    base, effect, total = hold[2] - hold[0], inc[2] - inc[0], raw[2] - raw[0]
    np.testing.assert_allclose(base + effect, total, atol=1e-12)
    t = np.arange(1, raw.shape[-1] + 1)
    above = t[raw[2] > 3.5]
    peaks = raw.argmax(axis=1)
    peak = peaks[2]
    first, last = above[0], above[-1]
    fig = plt.figure(figsize=(14, 9.5))
    title(fig, "04", f"换批时等总设定换配的上限越界   ·   种子 {seeds[k]}",
          f"换批时的 {len(seeds)} 个起点 × {ok.shape[-1]} 种方案中，仅此例改变了 120 分钟全程达标判定。"
          "1、2 号槽分别调整 +6、−6 m³/h，维持 90 分钟后恢复。")
    full = fig.add_axes([.094, .532, .385, .214])
    zoom = fig.add_axes([.57, .532, .385, .214])
    parts = fig.add_axes([.094, .163, .861, .228])
    for ax in (full, zoom, parts):
        ax.grid(axis="y", color=RULE, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        if ax is not zoom:
            ax.set_xlim(0, t[-1])
            ax.set_xticks(np.arange(0, t[-1]+1, 15))
            ax.axvline(90, color="#9AAFB8", ls="--", lw=1.1)
    full.set_title("3 号槽出口真实 pH   /   全时段", loc="left")
    full.set_ylim(2.97, 3.54)
    full.set_yticks([3, 3.1, 3.2, 3.25, 3.3, 3.4, 3.5])
    full.axhline(3, lw=1, color=GRAY)
    full.axhline(3.25, lw=1, color=GRAY, ls=":")
    zoom.set_title("上限附近放大   /   pH", loc="left")
    zoom.set_xlim(40, 72)
    zoom.set_xticks(np.arange(40, 73, 4))
    zoom.set_ylim(3.48, 3.511)
    zoom.set_yticks([3.48, 3.49, 3.50, 3.51])
    zoom.text(1, 1.08, f"第 {first}–{last} 分钟   ·   超过上限 {len(above)} 分钟",
              color=DIFF, size=10.8, ha="right", transform=zoom.transAxes)
    for ax in (full, zoom):
        ax.axhline(3.5, color=DIFF, lw=1.1)
        ax.fill_between(t, raw[2], 3.5, where=raw[2] > 3.5, color=CHANGE,
                        alpha=.17, interpolate=True)
    curves = [(OLD, (0, (5, 3)), "V3.2"), (FLUX, (0, (2, 2)), "新输送＋全槽倍率"),
              (NEW, "-", "V3.3")]
    handles = []
    for m in (2, 0, 1):
        color, ls, label = curves[m]
        p = peaks[m]
        handles.append(Line2D([], [], lw=2.2, color=color, ls=ls,
                              label=f"{label}   峰值 {raw[m, p]:.5f}（第 {t[p]} 分钟）"))
        for ax in (full, zoom):
            ax.plot(t, raw[m], color=color, ls=ls, lw=(2.3, 1.55, 2.35)[m])
        zoom.scatter(t[p], raw[m, p], color=color, s=18 if m == 1 else 46, zorder=4)
    fig.legend(handles=handles, ncol=3, frameon=False, loc="center", bbox_to_anchor=(.5, .841),
               handlelength=3.2, columnspacing=1.8, fontsize=10.5)
    parts.set_title("逐分钟分解   /   V3.3 − V3.2 的出口 pH 差", loc="left")
    parts.axhline(0, color="#94A6B2", lw=1)
    parts.axvspan(first - .5, last + .5, color=CHANGE, alpha=.075, lw=0)
    parts.axvline(t[peak], color=GRAY, lw=1, ls=":")
    parts.set_ylim(-.0062, .021)
    parts.set_yticks([-.005, 0, .005, .010, .015, .020])
    parts.set_xlabel("自决策起经过时间  /  分钟", labelpad=7, fontsize=11)
    parts.add_patch(Rectangle((.737, .48), .263, .52, transform=parts.transAxes,
                              facecolor="white", edgecolor="none", zorder=2.1))
    parts.text(.975, .95, f"V3.3 峰值时刻（第 {t[peak]} 分钟）",
               color=INK, size=10.7, ha="right", transform=parts.transAxes)
    for i, (values, color, ls, label) in enumerate([
            (base, PRE, "--", "保持基准差"), (effect, DIFF, "-.", "动作增量差"),
            (total, INK, "-", "出口总差")]):
        parts.plot(t, values, color=color, ls=ls, lw=2.1)
        parts.scatter(t[peak], values[peak], color=color, s=36, zorder=4)
        pos = .80 - i * .135
        parts.add_line(Line2D([.748, .784], [pos, pos], color=color, ls=ls, lw=2.1, zorder=3,
                              transform=parts.transAxes))
        parts.text(.795, pos, label, va="center", color=color, fontsize=10.7,
                   transform=parts.transAxes)
        parts.text(.975, pos, f"{values[peak]:+.6f}", ha="right", va="center", color=color,
                   fontfamily="DejaVu Sans", fontsize=10.9, transform=parts.transAxes)
    fig.text(.045, .039, "同一分钟的出口总差 = 保持基准差 + 动作增量差。每版的动作增量均扣除该版保持曲线。"
             "下图浅色区标出 V3.3 分钟末 pH 超过 3.5 的时段。", color=GRAY, size=10.6)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def balanced(source, dest):
    """Diagnostic for seed 30013: replay q1 and remove the total-flow error using q2."""
    d = np.genfromtxt(source, delimiter=",", names=True)
    t = d["minute"]
    np.testing.assert_array_equal(t, np.arange(1, 121))
    q1 = d["swap_q1"] - d["hold_q1"]
    q2 = d["swap_q2"] - d["hold_q2"]
    net = q1 + q2
    matched = q1 + d["matched_q2"] - d["hold_q2"]
    np.testing.assert_allclose(matched, 0, atol=1e-9)

    fig = plt.figure(figsize=(14, 7.6))
    title(fig, "05", "补足 2 号槽的流量缺口后，本例不再越界   ·   种子 30013",
          "换批时两槽加酸设定分别调整 +6、−6 m³/h，90 分钟后恢复。反事实回放沿用 1 号槽实际流量，仅逐分钟调整 2 号槽，使总流量与保持分支相同。")
    flow = fig.add_axes([.084, .558, .368, .215])
    residual = fig.add_axes([.084, .214, .368, .188])
    zoom = fig.add_axes([.558, .375, .395, .398])
    for ax in (flow, residual, zoom):
        ax.grid(axis="y", color=RULE, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        if ax is not zoom:
            ax.set_xlim(0, 120)
            ax.set_xticks(np.arange(0, 121, 15))
            ax.axvline(90, color="#9AAFB8", ls="--", lw=1.1)
    flow.set_title("实际加酸流量相对保持分支的变化   /   m³/h", loc="left")
    flow.set_ylim(-8.1, 8.1)
    flow.set_yticks([-6, -3, 0, 3, 6])
    flow.plot(t, q1, color=PRE, lw=2.2)
    flow.plot(t, q2, color=OLD, lw=2.2)
    flow.text(10, 3.78, f"1 号槽   {q1[89]:+.3f}", color=PRE, size=11)
    flow.text(10, -5.12, f"2 号槽   {q2[89]:+.3f}".replace("-", "−"), color=OLD, size=11)
    flow.text(92, 4.45, "恢复设定", color=GRAY, size=10)
    residual.set_title("两槽实际流量变化之和   /   m³/h", loc="left")
    residual.set_ylim(-.495, .085)
    residual.set_yticks([-.4, -.2, 0])
    residual.plot(t, net, color=DIFF, lw=2.1)
    residual.plot(t, matched, color=NEW, lw=2.1, ls="--")
    residual.text(5, -.112, "回放补足后   0", color=NEW, size=11)
    residual.text(5, -.335, f"原动作   {net[-1]:+.6f}，恢复设定后仍有缺口".replace("-", "−"),
                  color=DIFF, size=10.8)
    residual.set_xlabel("自决策起经过时间  /  分钟", labelpad=6, fontsize=10.8)

    zoom.set_title("3 号槽出口 pH   /   上限附近放大", loc="left")
    zoom.set_xlim(40, 72)
    zoom.set_xticks(np.arange(40, 73, 4))
    zoom.set_ylim(3.464, 3.512)
    zoom.set_yticks(np.arange(3.47, 3.511, .01))
    zoom.axhline(3.5, color=DIFF, lw=1.1)
    zoom.fill_between(t, d["v33"], 3.5, where=d["v33"] > 3.5, color=CHANGE,
                      alpha=.17, interpolate=True)
    zoom.text(40.6, 3.5015, "上限 3.50", color=DIFF, size=10.5)
    zoom.set_xlabel("自决策起经过时间  /  分钟", labelpad=6, fontsize=10.8)
    for x, label in ((.558, "流量条件"), (.719, "V3.2 峰值"), (.836, "V3.3 峰值"),
                     (.953, "V3.3 超限时间")):
        fig.text(x, .234, label, ha="left" if x < .65 else "right", color=GRAY, size=10.5)
    for row, (suffix, ls, label) in enumerate([("", "-", "原动作"), ("_matched", "--", "回放补足后")]):
        y = .192 - row * .048
        fig.text(.558, y, label, va="center", color=INK, size=10.8)
        for key, color, x in [("v32", OLD, .719), ("v33", NEW, .836)]:
            ph = d[key + suffix]
            peak = ph.argmax()
            zoom.plot(t, ph, color=color, ls=ls, lw=2.1)
            zoom.scatter(t[peak], ph[peak], color=color, edgecolor="white", lw=.7, s=42, zorder=4)
            fig.add_artist(Line2D([x-.081, x-.056], [y, y], color=color, ls=ls, lw=2.1))
            fig.text(x, y, f"{ph[peak]:.5f}", ha="right", va="center", color=color,
                     size=10.8, fontfamily="DejaVu Sans")
        count = np.count_nonzero(d["v33" + suffix] > 3.5)
        fig.text(.953, y, f"{count} 分钟", ha="right", va="center",
                 color=DIFF if count else NEW, size=11)
    fig.text(.045, .045, "本图直接指定入槽流量，用于分离总加酸量偏差的影响。该回放绕过阀门执行过程，不能据此判断现场能否实现同样的调节。"
             "超限时间按分钟末 pH > 3.5 统计。", color=GRAY, size=10.4)
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--font", type=Path)
    args = p.parse_args()
    folder = args.directory
    with np.load(folder / "channels.npz", allow_pickle=False) as f:
        y, a, seeds = f["y"], f["a"], f["seeds"]
    if (y.shape != (3, len(seeds), 2, 9, 120) or a.shape != (len(seeds), 2, 120)
            or not np.isfinite(y).all() or not np.isfinite(a).all()):
        raise ValueError("Expected finite version/seed/phase/action/minute response arrays")
    with mpl.rc_context({"font.family": [font_name(args.font), "DejaVu Sans"],
                         "axes.unicode_minus": True, "axes.titleweight": "bold",
                         "axes.titlecolor": INK, "axes.titlepad": 10,
                         "axes.titlesize": 12.6, "axes.labelcolor": GRAY,
                         "axes.spines.top": False, "axes.spines.left": False,
                         "axes.spines.bottom": False, "axes.spines.right": False,
                         "xtick.color": GRAY, "ytick.color": GRAY}):
        overview(y, folder / "overview.png")
        case(y, a, seeds, folder / "case.png")
        boundary(y, seeds, folder / "boundary.png")
        if (folder / "boundary_flow.csv").is_file():
            balanced(folder / "boundary_flow.csv", folder / "balanced.png")


if __name__ == "__main__":
    main()
