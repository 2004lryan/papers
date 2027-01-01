"""105_exposure_figures.py: 正文图 1、3、4、5 与补充材料图 S4，中英双语；只读归档工作簿，不产生新数字。

图:
    图 1   验证方案：留出域的对半划分；三种暴露情形各自的训练集，都在同一半没见过的样本上评估
    图 3   CNN 三次训练在各数据集上的暴露增益与 95% 区间；各编码器族在六个数据集上的均值与 95% 区间
    图 4   原型网络与其余最好方法的宏 F1 之差：16 个公开留出域、三种情形、两次训练
    图 5   判别波段：逐块置换后宏 F1 的下降量，五个公开数据集并画 SNV 平均光谱，苹果为年份内随机森林
    图 S4  暴露量曲线：留出域样本进训练的比例与宏 F1，逐数据集
输入:
    04outputs/98、101、102、103、70 号工作簿，并经 104 号的 gains() 取各次训练的暴露增益
输出:
    04outputs/105_exposure_figures-fig-{a..e}.pdf 与 -图{a..e}.pdf；
    06doc/01manuscript/figs/ 下的图1、图3、图4、图5、图S4.pdf 与英文 Figure_N.pdf（--lang 给了哪种就写哪种）
运行方式:
    PYTHONPATH=<nature-figure 的 scripts 目录> python code/105_exposure_figures.py --lang zh
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
from collections.abc import Callable
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import export_utils as eu

m67: Any = importlib.import_module("67saa_figures")
m104: Any = importlib.import_module("104_exposure_tables")
MM, FIG_W, FS_SUB = m67.MM, m67.FIG_W, m67.FS_SUB
STEM = "105_exposure_figures"
SRC, SEEN, HID = "#D9D9D9", "#0072B2", "white"
PUBLIC = list(m104.DS)[1:]
CASES = ["都没见过", "只有原型网络见过", "都见过"]
CASE_STYLE = {"都没见过": ("#7F7F7F", "o"), "只有原型网络见过": ("#D55E00", "D"), "都见过": ("#0072B2", "s")}
DOSE_STYLE = {
    "合并SVM": ("#D55E00", "s", "-"),
    "合并PLS-DA": ("#009E73", "^", "-"),
    "cnn": ("#0072B2", "D", "--"),
    "transformer": ("#CC79A7", "v", "--"),
}
TXT: dict[str, dict[str, str]] = {
    "zh": {
        "a1": "留出域的对半划分",
        "b1": "三种暴露情形的训练集",
        "src": "源域（带标签）",
        "ta": "T$_\\mathrm{A}$：可进训练",
        "tb": "T$_\\mathrm{B}$：始终不进训练",
        "held": "留出域",
        "split": "逐类随机对半",
        "ev": "K 个支持样本与查询样本\n都从 T$_\\mathrm{B}$ 抽取",
        "case0": "都没见过",
        "case1": "只有原型网络见过",
        "case2": "都见过",
        "pn": "原型网络的编码器",
        "pool": "合并 SVM、合并 PLS-DA",
        "s": "源域",
        "sup": "合并学习器另加入当次情节的 K 个支持样本",
        "gain": "暴露增益（宏 F1）",
        "a3": "CNN，三次训练",
        "b3": "六个数据集的均值",
        "run": "第 {} 次",
        "diff": "原型网络减其余最好方法（宏 F1）",
        "p4": "第 {} 次训练",
        "wl": "波长（nm）",
        "drop": "宏 F1 下降量",
        "snv": "SNV 强度",
        "frac": "进入训练的留出域样本比例",
        "f1": "宏 F1",
        "y": "{} 年",
        "合并SVM": "合并 SVM",
        "合并PLS-DA": "合并 PLS-DA",
        "cnn": "原型网络（CNN）",
        "transformer": "原型网络（Transformer）",
    },
    "en": {
        "a1": "Splitting the held-out domain",
        "b1": "Training data in three exposure cases",
        "src": "Source domains (labelled)",
        "ta": "T$_\\mathrm{A}$: may enter training",
        "tb": "T$_\\mathrm{B}$: never enters training",
        "held": "Held-out domain",
        "split": "Random halves within class",
        "ev": "K support and all query samples\nare drawn from T$_\\mathrm{B}$",
        "case0": "None exposed",
        "case1": "Only the prototypical\nnetwork exposed",
        "case2": "All exposed",
        "pn": "Encoder of the prototypical network",
        "pool": "Pooled SVM, pooled PLS-DA",
        "s": "Source",
        "sup": "Pooled learners also receive the K support samples of the episode",
        "gain": "Exposure gain (macro-F1)",
        "a3": "CNN, three trainings",
        "b3": "Mean over six data sets",
        "run": "Training {}",
        "diff": "Prototypical network minus best other method (macro-F1)",
        "p4": "Training {}",
        "wl": "Wavelength (nm)",
        "drop": "Drop in macro-F1",
        "snv": "SNV intensity",
        "frac": "Fraction of held-out samples in training",
        "f1": "Macro-F1",
        "y": "{}",
        "合并SVM": "Pooled SVM",
        "合并PLS-DA": "Pooled PLS-DA",
        "cnn": "Prototypical network (CNN)",
        "transformer": "Prototypical network (Transformer)",
    },
}


def family(text: str) -> list[str]:
    """中文与数学下标混排时由第一个字体画普通文字，逐字回退不起作用，所以把中文字体排到最前。"""
    fams = [str(f) for f in plt.rcParams["font.family"]]
    return fams if text.isascii() else sorted(fams, key=lambda f: "Han" not in f and "CJK" not in f)


def bar(ax: Any, x: float, y: float, w: float, h: float, text: str, fc: str, tc: str = "black") -> None:
    dashed = fc == HID
    ec = SEEN if fc in (SEEN, HID) else "#999999"
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.6, ls="--" if dashed else "-"))
    ink = {"color": SEEN if dashed else tc, "fontfamily": family(text)}
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS_SUB, **ink)


def fig_scheme(lang: str) -> Figure:
    t = TXT[lang]
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 56 * MM), gridspec_kw={"width_ratios": [1.0, 1.25]})
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
    ax = axes[0]
    m67.panel_title(ax, "a", t["a1"])
    bar(ax, 0.0, 0.68, 0.4, 0.2, t["src"], SRC)
    bar(ax, 0.5, 0.68, 0.48, 0.2, t["held"], "#F2F2F2")
    for x in (0.61, 0.87):
        ax.annotate("", (x, 0.44), (0.74, 0.67), arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": "#444444"})
    ax.text(0.6, 0.6, t["split"], ha="right", va="center", fontsize=6.3)
    bar(ax, 0.18, 0.24, 0.39, 0.2, t["ta"], SEEN, "white")
    bar(ax, 0.6, 0.24, 0.39, 0.2, t["tb"], HID)
    ax.text(0.795, 0.2, t["ev"], ha="center", va="top", fontsize=FS_SUB, linespacing=1.3, fontfamily=family(t["ev"]))
    ax = axes[1]
    m67.panel_title(ax, "b", t["b1"])
    ax.text(0.43, 0.94, t["pn"], ha="center", va="center", fontsize=6.6)
    ax.text(0.82, 0.94, t["pool"], ha="center", va="center", fontsize=6.6)
    for i, seen in enumerate(((False, False), (True, False), (True, True))):
        y = 0.68 - i * 0.255
        ax.text(0.0, y + 0.09, t[f"case{i}"], ha="left", va="center", fontsize=6.6)
        for x, hit in zip((0.255, 0.645), seen, strict=True):
            bar(ax, x, y, 0.17, 0.18, t["s"], SRC)
            if hit:
                bar(ax, x + 0.18, y, 0.17, 0.18, "T$_\\mathrm{A}$", SEEN, "white")
    ax.text(0.0, 0.06, t["sup"], ha="left", va="center", fontsize=6.3, color="#444444")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.06)
    why = [{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "schematic panels sized to content"}]
    m67.alignment_gate(fig, f"{lang}-a", why)
    return fig


def fig_gain(lang: str) -> Figure:
    t = TXT[lang]
    g = m104.gains()
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 62 * MM), gridspec_kw={"width_ratios": [1.6, 1.0]})
    ax = axes[0]
    marks = {"A": ("#0072B2", "D", "#0072B2"), "B": ("#0072B2", "o", "white"), "C": ("#D55E00", "s", "#D55E00")}
    for j, (run, (color, marker, face)) in enumerate(marks.items()):
        r = g.loc[[(ds, "cnn", run) for ds in m104.DS]]
        x = [i + 0.2 * (j - 1) for i in range(len(r))]
        err = [r["均值"] - r["下限"], r["上限"] - r["均值"]]
        name = t["run"].format(j + 1)
        ax.errorbar(x, r["均值"], yerr=err, fmt=marker, ms=4, color=color, mfc=face, lw=0.9, label=name)
    ax.axhline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_xticks(range(len(m104.DS)), [m67.GEN_SET_LABEL[lang][d] for d in m104.DS])
    ax.set_ylabel(t["gain"])
    ax.legend(loc="upper right", ncol=3)
    ax.set_ylim(-0.17, 0.32)
    m67.panel_title(ax, "a", t["a3"])
    ax = axes[1]
    lvl = m104.sheet("98_rank_and_bounds", "主估计量数据集层")
    lvl = lvl[(lvl["芒果对半单位"] == "取样点（主）") & (lvl["口径"] == "主口径（苹果两年设计 + 公开数据集）")]
    lvl = lvl.set_index("编码器")
    for i, fam in enumerate(m67.FAM_ORDER):
        r, sty = lvl.loc[fam], m67.FAM_STYLE[fam]
        mean = r["数据集均值的均值"]
        err = [[mean - r["数据集t区间下"]], [r["数据集t区间上"] - mean]]
        ax.errorbar([mean], [i], xerr=err, fmt=sty["marker"], ms=4, color=sty["color"], mfc=sty["mfc"], lw=0.9)
    ax.axvline(0, color="#999999", lw=0.6, zorder=0)
    ax.set_yticks(range(6), [m67.FAM_LABEL[f] for f in m67.FAM_ORDER])
    ax.set_ylim(5.6, -0.6)
    ax.set_xlabel(t["gain"])
    m67.panel_title(ax, "b", t["b3"])
    fig.subplots_adjust(left=0.075, right=0.99, top=0.91, bottom=0.17, wspace=0.27)
    why = [{"panels": ["a", "b"], "checks": ["panel-width"], "reason": "categorical axes of different length"}]
    m67.alignment_gate(fig, f"{lang}-b", why)
    return fig


def fig_rank(lang: str) -> Figure:
    t = TXT[lang]
    d = m104.sheet("98_rank_and_bounds", "两遍运行排名逐域")
    d = d[d["编码器"] == "cnn"].set_index(["运行", "dataset", "held", "情形"])
    keys = [(ds, h) for ds in PUBLIC for h in dict.fromkeys(d.loc[("第一遍", ds)].index.get_level_values(0))]
    pos, y = {}, 0.0
    for i, key in enumerate(keys):
        y += 0.6 if i and keys[i - 1][0] != key[0] else 0.0
        pos[key] = y
        y += 1.0
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, 96 * MM), sharex=True, sharey=True)
    for ax, run, n in zip(axes, m104.RUN, (1, 2), strict=True):
        for case, dy in zip(CASES, (-0.24, 0.0, 0.24), strict=True):
            r = d.loc[[(run, *k, case) for k in keys]]
            color, marker = CASE_STYLE[case]
            mid = r["原型网络减其余最好"]
            err = [mid - r["差下限"], r["差上限"] - mid]
            ys = [pos[k] + dy for k in keys]
            ax.errorbar(mid, ys, xerr=err, fmt=marker, ms=3, color=color, lw=0.7, label=case)
        ax.axvline(0, color="black", lw=0.6, zorder=0)
        ax.set_yticks(list(pos.values()), [m67._held_short(*k) for k in keys])
        ax.set_xlabel(t["diff"] if lang == "zh" else t["diff"].replace(" (", "\n("))
        m67.panel_title(ax, "ab"[n - 1], t["p4"].format(n))
    axes[0].set_ylim(y - 0.3, -0.7)
    for ds in PUBLIC:
        ys = [v for (k, _), v in pos.items() if k == ds]
        axes[0].text(
            -0.13, sum(ys) / len(ys), m67.GEN_SET_LABEL[lang][ds], rotation=90, ha="center", va="center",
            transform=axes[0].get_yaxis_transform(), fontsize=6.6,
        )  # fmt: skip
    names = [t[f"case{i}"].replace("\n", " ") for i in range(3)]
    ink = [Line2D([], [], color=CASE_STYLE[c][0], marker=CASE_STYLE[c][1], ms=3.5, lw=0.8) for c in CASES]
    fig.legend(ink, names, loc="lower center", ncol=3)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.94, bottom=0.17 if lang == "en" else 0.15, wspace=0.05)
    m67.alignment_gate(fig, f"{lang}-c")
    return fig


def fig_bands(lang: str) -> Figure:
    t = TXT[lang]
    drops = m104.sheet("103_band_permutation_public", "逐块按数据集")
    drops = drops[drops["学习器"] == "SVM"]
    spec = m104.sheet("103_band_permutation_public", "平均光谱")
    fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 96 * MM))
    twins = []
    for ax, ds, letter in zip(axes.flat[1:], PUBLIC, "bcdef", strict=True):
        d = drops[drops["dataset"] == ds]
        sure = d["下限"] > 0
        colors = ["#D55E00" if s else "#F3C9A8" for s in sure]
        ax.bar(d["波长起"], d["均值"], width=(d["波长止"] - d["波长起"]) * 0.92, align="edge", color=colors)
        ax.axhline(0, color="#999999", lw=0.5)
        top = ax.twinx()
        twins.append(top)
        for _, s in spec[spec["dataset"] == ds].groupby("域", sort=False):
            s = s.sort_values("波长")
            top.plot(s["波长"], s["SNV均值"], color="#0072B2", lw=0.7, alpha=0.8)
        top.spines["right"].set_visible(True)
        top.tick_params(axis="y", colors="#0072B2")
        m67.panel_title(ax, letter, m67.GEN_SET_LABEL[lang][ds])
        if letter in "cf":
            top.set_ylabel(t["snv"], color="#0072B2")
    ax = axes.flat[0]
    apple = m104.sheet("70_band_attribution", "逐年逐条件分块重要性")
    apple = apple[apple["条件"] == "canonical"]
    for year, color, dash in ((2018, "#7F7F7F", "--"), (2019, "#D55E00", "-")):
        d = apple[apple["年份"].astype(int) == year]
        ax.plot(d["中心nm"], d["宏F1下降"], color=color, ls=dash, lw=1.0, label=t["y"].format(year))
    ax.axhline(0, color="#999999", lw=0.5)
    ax.legend(loc="upper right")
    m67.panel_title(ax, "a", m67.GEN_SET_LABEL[lang]["apple_two_year"])
    for ax in axes[:, 0]:
        ax.set_ylabel(t["drop"])
    for ax in axes[1]:
        ax.set_xlabel(t["wl"])
    fig.subplots_adjust(left=0.075, right=0.935, top=0.95, bottom=0.1, wspace=0.42, hspace=0.33)
    rows = [list("abc"), list("def")]
    m67.alignment_gate(fig, f"{lang}-d", axes=list(axes.flat), panel_ids=list("abcdef"), row_groups=rows)
    return fig


def fig_dose(lang: str) -> Figure:
    t = TXT[lang]
    d = m104.sheet("101_exposure_dose_public", "暴露量曲线")
    d = d[d["单位"] == "row"].groupby(["dataset", "方法", "比例"])["F1均值"].mean()
    ticks = sorted(d.index.get_level_values("比例").unique())
    fig, axes = plt.subplots(1, 5, figsize=(FIG_W, 54 * MM), sharex=True, sharey=True)
    for ax, ds, letter in zip(axes, PUBLIC, "abcde", strict=True):
        for method, (color, marker, ls) in DOSE_STYLE.items():
            s = d.loc[(ds, method)].reindex(ticks)
            ax.plot(range(len(ticks)), s, color=color, marker=marker, ms=3, ls=ls, lw=0.9, label=t[method])
        ax.set_xticks(range(len(ticks)), ["0", "1/16", "1/8", "1/4", "1/2", "1"], rotation=90)
        m67.panel_title(ax, letter, m67.GEN_SET_LABEL[lang][ds])
    axes[0].set_ylabel(t["f1"])
    axes[2].set_xlabel(t["frac"])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.9, bottom=0.35, wspace=0.08)
    m67.alignment_gate(fig, f"{lang}-e")
    return fig


FIGS: list[tuple[Callable[[str], Figure], str]] = [
    (fig_scheme, "1"),
    (fig_gain, "3"),
    (fig_rank, "4"),
    (fig_bands, "5"),
    (fig_dose, "S4"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--lang", choices=["zh", "en", "both"], default="both")
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    eu.log_experiment_header(logger, {"任务": "正文图 1、3、4、5 与图 S4", **vars(args)})
    m67.style()
    m67.STEM = STEM
    for lang in ("zh", "en") if args.lang == "both" else (args.lang,):
        for i, (draw, no) in enumerate(FIGS):
            path = eu.figure_output_path(STEM, i, lang)
            fig = draw(lang)
            fig.savefig(path, metadata={"Creator": None, "Producer": None})
            plt.close(fig)
            name = f"图{no}.pdf" if lang == "zh" else f"Figure_{no}.pdf"
            dest = os.path.join(m67.FIG_DIR, name)
            if lang == "zh":  # 思源黑体原样嵌入时部分阅读器显示不出中文，经 poppler 重嵌一遍
                subprocess.run(["pdftocairo", "-pdf", path, dest], check=True)
            else:
                shutil.copyfile(path, dest)
            logger.log(f"  {path} → figs/{name}")
    logger.close()


if __name__ == "__main__":
    main()
