"""117_manuscript_figures.py: 改稿的正文图 1—5 与补充材料图 S1；只读归档工作簿与整理好的光谱，不产生新数字。

图:
    图 1   三个编码器的训练样品；每个样品的三种成绩与 U、G；三种挑参数办法看哪批样品
    图 2   6 种样品在各域的平均光谱；灰带是文献给出归属、且平均光谱在其中有极值的位置
    图 3   见过被评估样品的虚高：21 个数据集的 CNN；15 个新数据集上的六种编码器
    图 4   挑参数的虚高与每半样品数：两种学习器、两种网格
    图 5   CNN 减合并 SVM：见过的样品不一样多、都没见过、都见过同域别的样品
    图 S1  其余 9 个数据集在各域的平均光谱
输入:
    04outputs/108、109、113、114、115 号工作簿；--npz 107 号整理好的光谱
输出:
    04outputs/117_manuscript_figures-图{a..f}.pdf；06doc/01manuscript/figs/ 下的图1—图5、图S1.pdf
    英文的是 04outputs/117_manuscript_figures-fig-{a..f}.pdf 与 figs/Figure_1—Figure_5、Figure_S1.pdf，
    图上的字由 119 号的词条换写
运行方式:
    PYTHONPATH=<nature-figure 的 scripts 目录> python code/117_manuscript_figures.py
"""

from __future__ import annotations

import argparse
import importlib
import os
import subprocess
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import export_utils as eu

NDArray = npt.NDArray[Any]
m67: Any = importlib.import_module("67saa_figures")
m104: Any = importlib.import_module("104_exposure_tables")
m105: Any = importlib.import_module("105_exposure_figures")
m116: Any = importlib.import_module("116_manuscript_numbers")
m119: Any = importlib.import_module("119_english_terms")
STEM = "117_manuscript_figures"
MM, FIG_W = m67.MM, m67.FIG_W
BLUE, RED, GREEN, GREY, PALE = "#0072B2", "#D55E00", "#009E73", "#7F7F7F", "#D9D9D9"
DOMAIN_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
MARGIN = 0.02
DOMAIN_ZH = {"FC": "鲜", "FT": "冻融"}
LANG = ["zh"]


def say(text: str) -> str:
    """图上的字：出英文图时换成英文。"""
    if LANG[0] == "zh":
        return text
    out: str = m119.FIGURE.get(text) or m119.english(text)
    return out.replace("--", "–")


def title(ax: Any, letter: str, text: str) -> None:
    m67.panel_title(ax, letter, say(text))


def box(ax: Any, x: float, y: float, w: float, h: float, text: str, fc: str, ink: str = "black") -> None:
    text = say(text)
    dashed = fc == "white"
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=GREY if dashed else "#666666", lw=0.6, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.8, color=ink, fontfamily=m105.family(text))


def fig_design(_: str) -> Figure:
    """三个编码器、三种成绩、三种挑法。"""
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 58 * MM), gridspec_kw={"width_ratios": [1.0, 1.25, 1.1]})
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    ax = axes[0]
    title(ax, "a", "三个编码器各用哪些样品训练")
    ax.text(0.37, 0.93, say("源域"), ha="center", va="center", fontsize=6.8)
    ax.text(0.79, 0.93, say("留出域，逐类随机对半"), ha="center", va="center", fontsize=6.8)
    for i, (arm, a, b) in enumerate((("$R$", False, False), ("$H_A$", True, False), ("$H_B$", False, True))):
        y = 0.64 - i * 0.24
        ax.text(0.07, y + 0.09, arm, ha="center", va="center", fontsize=8)
        box(ax, 0.16, y, 0.42, 0.18, "源域样品", PALE)
        box(ax, 0.62, y, 0.17, 0.18, "A", BLUE if a else "white", "white" if a else GREY)
        box(ax, 0.81, y, 0.17, 0.18, "B", GREEN if b else "white", "white" if b else GREY)
    ax.text(0.5, 0.06, say("虚线框：不进入训练"), ha="center", va="center", fontsize=6.4, color="#444444")
    ax = axes[1]
    title(ax, "b", "每个留出样品有三种成绩")
    ax.text(0.5, 0.93, say("评估 A 半"), ha="center", va="center", fontsize=6.8)
    ax.text(0.73, 0.93, say("评估 B 半"), ha="center", va="center", fontsize=6.8)
    rows = (
        ("没见过留出域", "$R$", "$R$", PALE),
        ("见过同域别的样品", "$H_B$", "$H_A$", "#CFE3F1"),
        ("见过它自己", "$H_A$", "$H_B$", "#F6D5C0"),
    )
    for i, (what, left, right, fc) in enumerate(rows):
        y = 0.64 - i * 0.24
        ax.text(0.37, y + 0.09, say(what), ha="right", va="center", fontsize=6.8)
        box(ax, 0.4, y, 0.2, 0.18, left, fc)
        box(ax, 0.63, y, 0.2, 0.18, right, fc)
    for i, (sym, color) in enumerate((("$G$", BLUE), ("$U$", RED))):
        y = 0.73 - i * 0.24
        ax.annotate("", (0.88, y - 0.22), (0.88, y), arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": color})
        ax.text(0.94, y - 0.11, sym, ha="center", va="center", fontsize=9, color=color)
    ax.text(0.5, 0.06, say("两半互换后取平均"), ha="center", va="center", fontsize=6.4, color="#444444")
    ax = axes[2]
    title(ax, "c", "参数看哪批样品的成绩挑")
    ax.text(0.5, 0.93, say("同一批拟合好的候选模型，都报 A 半的成绩"), ha="center", va="center", fontsize=6.4)
    picks = (
        ("看 A 半挑", "被评估样品", RED, "white"),
        ("看 B 半挑", "同域另一半", GREEN, "white"),
        ("看源域挑", "各源域轮流", PALE, "black"),
    )
    for i, (what, who, fc, ink) in enumerate(picks):
        y = 0.64 - i * 0.24
        ax.text(0.01, y + 0.09, say(what), ha="left", va="center", fontsize=6.8)
        box(ax, 0.27, y, 0.31, 0.18, who, fc, ink)
        ax.annotate(
            "", (0.69, y + 0.09), (0.59, y + 0.09), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#444444"}
        )
        box(ax, 0.7, y, 0.16, 0.18, "A", "#F2F2F2")
    ax.annotate("", (0.91, 0.51), (0.91, 0.73), arrowprops={"arrowstyle": "<|-", "lw": 1.0, "color": RED})
    ax.text(0.965, 0.62, "$V$", ha="center", va="center", fontsize=9, color=RED)
    ax.text(0.5, 0.06, say("A、B 互换后取平均"), ha="center", va="center", fontsize=6.4, color="#444444")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.07)
    why = [{"panels": ["a", "b", "c"], "checks": ["panel-width"], "reason": "schematic panels sized to content"}]
    m67.alignment_gate(fig, f"{LANG[0]}-a", why)
    return fig


def snv(x: NDArray) -> NDArray:
    out: NDArray = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    return out


def draw_spectra(ax: Any, z: Any, ds: str, bands: list[tuple[float, float, str]], legend_cols: int) -> None:
    """一个数据集各域的平均光谱；只在两条光谱的公共网格上画。"""
    x, wl, dom = snv(z[f"{ds}|x"].astype(float)), z[f"{ds}|wl"], z[f"{ds}|domain"].astype(str)
    order = np.argsort(wl)
    step = np.diff(wl[order])
    gap = np.flatnonzero(step > 20 * np.median(step))  # 原始数据没有采的一段不连线
    names = [d for d in dict.fromkeys(dom) if d != "nan"]
    for color, d in zip(DOMAIN_COLORS, names, strict=False):
        label = say(DOMAIN_ZH.get(d, d.split(".")[0]))
        line = np.insert(x[dom == d].mean(0)[order], gap + 1, np.nan)
        ax.plot(np.insert(wl[order], gap + 1, np.nan), line, color=color, lw=0.8, label=label)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.5 * (hi - lo))
    for a, b, text in bands:
        ax.axvspan(a, b, color="#BBBBBB", alpha=0.45, lw=0, zorder=0)
        if text:
            at = min(max((a + b) / 2, wl.min() + 0.06 * np.ptp(wl)), wl.max() - 0.06 * np.ptp(wl))
            ax.text(
                at,
                hi + 0.01 * (hi - lo),
                say(text),
                linespacing=1.0,
                ha="center",
                va="bottom",
                fontsize=5.6,
                rotation=0,
                color="#333333",
            )
    ax.set_xlim(wl.min(), wl.max())
    ax.legend(
        loc="upper right",
        ncol=legend_cols,
        fontsize=5.4,
        handlelength=1.0,
        columnspacing=0.7,
        borderaxespad=0.1,
        frameon=False,
    )


def axis_name(ds: str) -> str:
    kind, unit = m116.SETS[ds][1], m116.SETS[ds][2]
    if not unit:
        return "仪器给出的点序号"
    return "波长（nm）" if unit == "nm" else ("拉曼位移" if "拉曼" in kind else "波数") + "（cm$^{-1}$）"


def set_axis(ax: Any, ds: str) -> None:
    text = say(axis_name(ds))
    ax.set_xlabel(text, fontfamily=m105.family(text))


def panel_name(ds: str) -> str:
    return f"{m116.SETS[ds][0]}，{m116.SETS[ds][1]}"


def seen_bands(npz: str, ds: str) -> list[tuple[float, float, str]]:
    """文献窗口里至少有一个域出现极值的才画灰带，相互重叠的并成一条；窗口定义与判据在 116 号。"""
    at = [w for e in m116.extrema(npz, ds).values() for w, _ in e]
    later = [(pos - 15, pos + 15, text) for _, pos, _, _, text in m116.LATER.get(ds, []) if text is not None]
    bands: list[tuple[float, float, str]] = []
    for lo, hi, text in sorted([*((b[1], b[2], b[6]) for b in m116.BANDS[ds]), *later]):
        if not any(lo <= w <= hi for w in at):
            continue
        if bands and lo <= bands[-1][1]:
            bands[-1] = (bands[-1][0], max(hi, bands[-1][1]), bands[-1][2] or text)
        else:
            bands.append((lo, hi, text))
    return bands


def fig_spectra(npz: str) -> Figure:
    z = np.load(npz, allow_pickle=True)
    fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 98 * MM))
    for ax, ds, letter in zip(axes.flat, m116.BANDS, "abcdef", strict=True):
        draw_spectra(ax, z, ds, seen_bands(npz, ds), 3 if ds == "手持土壤" else 2)
        set_axis(ax, ds)
        title(ax, letter, panel_name(ds))
    for ax in axes[:, 0]:
        ax.set_ylabel(say("SNV 强度"))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.095, wspace=0.18, hspace=0.42)
    m67.alignment_gate(
        fig, f"{LANG[0]}-b", axes=list(axes.flat), panel_ids=list("abcdef"), row_groups=[list("abc"), list("def")]
    )
    return fig


def fig_rest(npz: str) -> Figure:
    z = np.load(npz, allow_pickle=True)
    rest = [ds for ds in m116.SETS if ds not in m116.BANDS]
    fig, axes = plt.subplots(3, 3, figsize=(FIG_W, 140 * MM))
    for ax, ds, letter in zip(axes.flat, rest, "abcdefghi", strict=True):
        draw_spectra(ax, z, ds, [], 2)
        set_axis(ax, ds)
        title(ax, letter, panel_name(ds))
    for ax in axes[:, 0]:
        ax.set_ylabel(say("SNV 强度"))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.965, bottom=0.065, wspace=0.18, hspace=0.42)
    groups = [list("abc"), list("def"), list("ghi")]
    m67.alignment_gate(fig, f"{LANG[0]}-f", axes=list(axes.flat), panel_ids=list("abcdefghi"), row_groups=groups)
    return fig


def fig_reuse(_: str) -> Figure:
    used = m104.sheet("113_swap_and_pooled", "合并用的逐数据集")
    used = (
        used[used["来源"] != "旧，第二遍"]
        .assign(新=lambda d: d["来源"] == "新")
        .sort_values(["新", "U"], ascending=[True, True])
    )
    pool = (
        m104.sheet("113_swap_and_pooled", "合并").set_index(["量", "旧数据集用", "口径"]).loc[("U", "第一遍", "全部")]
    )
    main = m104.sheet("108_reuse_main_test", "主检验").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 88 * MM), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    labels = [say(m116.SETS[d][0] if d in m116.SETS else m116.OLD[d]) for d in used["数据集"]]
    ypos = np.arange(len(used)) + np.where(used["新"], 0.8, 0.0)
    for new, color in ((False, GREY), (True, BLUE)):
        pick = (used["新"] == new).to_numpy()
        t = float(eu_t(4))
        err = t * np.sqrt(used["U_方差"].to_numpy()[pick])
        ax.errorbar(used["U"].to_numpy()[pick], ypos[pick], xerr=err, fmt="o", ms=3.6, color=color, mfc=color, lw=0.9)
    top = ypos.max() + 1.5
    for i, (r, text, color) in enumerate(((main, "新数据集，15 个", BLUE), (pool, "新旧合并，21 个", "black"))):
        ax.errorbar(
            [r["均值"]],
            [top + i],
            xerr=[[r["均值"] - r["下限"]], [r["上限"] - r["均值"]]],
            fmt="D",
            ms=4.4,
            color=color,
            lw=1.1,
        )
        labels.append(say(text))
    ax.set_yticks([*ypos, top, top + 1], labels)
    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    ax.axhline(5.9, color="#BBBBBB", lw=0.5, ls=":")
    ax.text(0.7, 2.5, say("先前的\n6 个数据集"), ha="right", va="center", fontsize=6.4, color=GREY)
    ax.text(0.7, 9.5, say("新的\n15 个数据集"), ha="right", va="center", fontsize=6.4, color=BLUE)
    ax.set_xlim(-0.03, 0.72)
    ax.set_ylim(-0.7, top + 1.7)
    ax.set_xlabel(say("虚高 $U$（宏 F1）"), fontfamily=m105.family(say("虚高 $U$（宏 F1）")))
    title(ax, "a", "CNN 编码器，逐数据集")
    ax = axes[1]
    wide = m104.sheet("115_encoder_families", "逐数据集U").set_index("数据集")
    test = m104.sheet("115_encoder_families", "检验").set_index("编码器")
    rng = np.random.default_rng(0)
    for i, fam in enumerate(m116.FAMILIES):
        v = wide[fam].to_numpy(float)
        ax.scatter(i - 0.18 + rng.uniform(-0.1, 0.1, len(v)), v, s=9, color="#9CC3DD", lw=0, zorder=2)
        r = main if fam == "cnn" else test.loc[fam]
        ax.errorbar(
            [i + 0.16],
            [r["均值"]],
            yerr=[[r["均值"] - r["下限"]], [r["上限"] - r["均值"]]],
            fmt="D",
            ms=4,
            color=BLUE,
            lw=1.1,
            zorder=3,
        )
        ax.plot([i + 0.27, i + 0.45], [np.median(v)] * 2, color=RED, lw=1.6, zorder=3)
    ax.axhline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_xticks(range(6), ["CNN", "ResNet", "Trans-\nformer", "MLP", say("PLS\n投影"), say("PCA\n投影")])
    ax.set_ylabel(say("虚高 $U$（宏 F1）"), fontfamily=m105.family(say("虚高 $U$（宏 F1）")))
    ink = [
        Line2D([], [], marker="o", ls="", ms=3, color="#9CC3DD"),
        Line2D([], [], marker="D", ms=4, color=BLUE),
        Line2D([], [], color=RED, lw=1.6),
    ]
    ax.legend(ink, [say(x) for x in ("一个数据集", "均值与 95% 区间", "中位数")], loc="upper right")
    title(ax, "b", "六种编码器，15 个新数据集")
    fig.subplots_adjust(left=0.145, right=0.99, top=0.94, bottom=0.11, wspace=0.2)
    why = [{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "long category labels on the left panel"}]
    m67.alignment_gate(fig, f"{LANG[0]}-c", why)
    return fig


def eu_t(df: int) -> float:
    """双侧 95% 的 t 分位数。"""
    stats = importlib.import_module("scipy.stats")
    return float(stats.t.ppf(0.975, df))


def fig_select(_: str) -> Figure:
    d = m104.sheet("114_test_selection", "逐数据集")
    test = m104.sheet("114_test_selection", "检验").set_index(["学习器", "网格"])
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 66 * MM), sharey=True, sharex=True)
    count = {"PLS-DA": 64, "SVM": 128}
    shift = {
        "尿样": (4, 2),
        "奶样": (5, 2),
        "松树": (5, -2),
        "汽油": (-5, -2),
        "瑞士土壤": (-3, -9),
        "肉鸡部位": (5, 1),
    }
    for ax, learner, letter in zip(axes, count, "ab", strict=True):
        for grid, color, marker, face in (("大网格", BLUE, "o", BLUE), ("小网格", RED, "s", "white")):
            part = d[(d["学习器"] == learner) & (d["网格"] == grid)]
            r = test.loc[(learner, grid)]
            n = count[learner] if grid == "大网格" else 8
            what = "预处理与超参数" if grid == "大网格" else "只挑预处理"
            text = say(f"{what}，{n} 个候选")
            ax.plot(part["每半条数"], part["V"], marker, ms=4, color=color, mfc=face, mew=0.9, label=text)
            ax.axhspan(
                r["下限"],
                r["上限"],
                xmin=0.955 if grid == "大网格" else 0.975,
                xmax=0.97 if grid == "大网格" else 0.99,
                color=color,
                alpha=0.5,
                lw=0,
            )
            if grid == "大网格":
                for _, row in part.iterrows():
                    if row["数据集"] in shift:
                        ax.annotate(
                            say(m116.SETS[row["数据集"]][0]),
                            (row["每半条数"], row["V"]),
                            xytext=shift[row["数据集"]],
                            textcoords="offset points",
                            ha="right" if row["数据集"] == "汽油" else "left",
                            fontsize=5.8,
                            color="#444444",
                        )
        ax.axhline(MARGIN, color="#444444", lw=0.7, ls="--")
        ax.text(24, MARGIN - 0.002, "0.02", ha="right", va="top", fontsize=6.2, color="#444444")
        ax.set_xscale("log")
        ax.set_xticks([30, 50, 100, 200, 300], ["30", "50", "100", "200", "300"])
        ax.minorticks_off()
        ax.set_xlim(20, 420)
        ax.set_ylim(0, 0.14)
        ax.set_xlabel(say("留出域每半的样品条数"))
        handles, labels = ax.get_legend_handles_labels()
        bar = Rectangle((0, 0), 1, 1, color="#777777", alpha=0.5, lw=0)
        ax.legend(
            [*handles, bar],
            [*labels, say("右侧色条：均值的 95% 区间")],
            loc="upper right",
            bbox_to_anchor=(0.95, 1.0),
        )
        title(ax, letter, learner)
    axes[0].set_ylabel(say("虚高 $V$（宏 F1）"), fontfamily=m105.family(say("虚高 $V$（宏 F1）")))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.145, wspace=0.05)
    m67.alignment_gate(fig, f"{LANG[0]}-d")
    return fig


def fig_compare(_: str) -> Figure:
    d = m104.sheet("109_rank_flip_baselines", "逐数据集").set_index("数据集").sort_values("平常的比法")
    mean = m104.sheet("109_rank_flip_baselines", "平均领先").set_index(["对手", "情形"]).loc["合并SVM"]
    cases = (
        ("平常的比法", "只有 CNN 见过被评估样品", RED, "D", "-"),
        ("都没见过", "都没见过留出域", GREY, "o", "-"),
        ("都见过别的", "都见过同域别的样品", BLUE, "s", "-"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 84 * MM), sharey=True)
    ypos = np.arange(len(d)) + 1.6
    for ax, (case, text, color, marker, _), letter in zip(axes, cases, "abc", strict=True):
        lo, hi = d[f"{case}下限"], d[f"{case}上限"]
        clear = ((lo > 0) | (hi < 0)).to_numpy()
        for pick, face in ((clear, color), (~clear, "white")):
            if pick.any():
                mid = d[case].to_numpy()[pick]
                err = [mid - lo.to_numpy()[pick], hi.to_numpy()[pick] - mid]
                ax.errorbar(mid, ypos[pick], xerr=err, fmt=marker, ms=3.8, color=color, mfc=face, lw=0.9)
        r = mean.loc[case]
        ax.errorbar(
            [r["均值"]],
            [0],
            xerr=[[r["均值"] - r["下限"]], [r["上限"] - r["均值"]]],
            fmt="P",
            ms=5.5,
            color="black",
            lw=1.1,
        )
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.axhline(0.8, color="#BBBBBB", lw=0.5, ls=":")
        ax.set_xlabel(say("CNN 减合并 SVM（宏 F1）"))
        title(ax, letter, text)
    names = [say(m116.SETS[x][0]) + (" *" if d.loc[x, "翻"] else "") for x in d.index]
    axes[0].set_yticks([0, *ypos], [say("15 个的均值"), *names])
    axes[0].set_ylim(-0.8, ypos.max() + 0.7)
    for ax in axes[1:]:
        ax.set_xlim(-0.22, 0.22)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.935, bottom=0.11, wspace=0.08)
    m67.alignment_gate(fig, f"{LANG[0]}-e")
    return fig


FIGS: list[tuple[Callable[[str], Figure], str]] = [
    (fig_design, "1"), (fig_spectra, "2"), (fig_reuse, "3"), (fig_select, "4"), (fig_compare, "5"), (fig_rest, "S1"),
]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--npz", default=m116.NPZ)
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    eu.log_experiment_header(logger, {"任务": "改稿的图 1—5 与图 S1", **vars(args)})
    m67.style()
    m67.STEM = STEM
    pd.options.mode.copy_on_write = True
    for lang, stem in (("zh", "图"), ("en", "Figure_")):
        LANG[0] = lang
        for i, (draw, no) in enumerate(FIGS):
            path = eu.figure_output_path(STEM, i, lang)
            fig = draw(args.npz)
            fig.savefig(path, metadata={"Creator": None, "Producer": None})
            plt.close(fig)
            dest = os.path.join(m67.FIG_DIR, f"{stem}{no}.pdf")
            # 思源黑体原样嵌入时部分阅读器显示不出中文，经 poppler 重嵌一遍
            subprocess.run(["pdftocairo", "-pdf", path, dest], check=True)
            logger.log(f"  {path} → figs/{stem}{no}.pdf")
    logger.close()


if __name__ == "__main__":
    main()
