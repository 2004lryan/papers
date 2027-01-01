"""113_swap_and_pooled.py: 等量替换对照，与新旧 21 个数据集的合并分析。只读已有结果，不训练。

为什么:
    见过同域别的样品之后变准，有多少只是因为样品变多了；虚高与适应增益在新旧数据集合起来看有多大、差多少。
    口径在计划 9.19、9.20 第 4 条、9.35，没写死的算法在 9.38 补定。
等量替换:
    S_A、S_B 加入 A（或 B）的同时从源域去掉同样多的样品。GS = 两半平均的（S_B 在 A 半、S_A 在 B 半）− R；
    G − GS 是样品变多的部分。15 个新数据集等权，t 区间。与 109 号的 10 个次要检验一起做 Holm 校正。
合并分析:
    CNN 的 U 与 G 各一次。每个数据集一个均值，组内方差 = 5 个种子的方差 / 5；组间方差用 Paule–Mandel 法，
    区间用 Hartung–Knapp，预测区间用 t(k − 2)。“新还是旧”是同一模型加一个 0/1 变量。
    旧的 6 个有两遍，不合并：第一遍是主分析，第二遍并排。数取 102 号的“重复使用(扣除R)”与“真实变化”。
输入:
    --new_dir：108 号的逐格结果（main 与 swap）；--rank_book：109 号汇总表；--old_dir、--old_second_dir：旧数据集两遍
输出:
    04outputs/113_swap_and_pooled.xlsx
运行方式:
    python code/113_swap_and_pooled.py
"""

from __future__ import annotations

import argparse
import importlib
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests

import export_utils as eu

NDArray = npt.NDArray[Any]
m102: Any = importlib.import_module("102_reuse_replicate")
m109: Any = importlib.import_module("109_rank_flip_baselines")
m108: Any = m109.m108

STEM = "113_swap_and_pooled"
N_NEW, N_OLD = 15, 6
OLD_COLUMNS = {m102.MAIN: "U", "真实变化": "G"}
APPLE, PINES = m102.APPLE, m102.m101.IP_SET
# 玉米、药片的源域里有同一批样品在别的仪器上的光谱（计划 9.18）
SAME_SAMPLES = ("corn", "tablet")


def swap_cells(main: pd.DataFrame, swap: pd.DataFrame) -> pd.DataFrame:
    """逐格的 G、GS 与两者之差。"""
    index = ["数据集", "留出域", "种子"]
    a, b = (f.pivot(index=index, columns=["臂", "半"], values="宏F1") for f in (main, swap))
    if not a.index.equals(b.index) or a.isna().any(axis=None) or b.isna().any(axis=None):
        raise RuntimeError("等量替换与主臂的格子对不上")
    none = (a[("R", "A")] + a[("R", "B")]) / 2
    gain = (a[("H_B", "A")] + a[("H_A", "B")]) / 2 - none
    same = (b[("S_B", "A")] + b[("S_A", "B")]) / 2 - none
    return pd.DataFrame({"G": gain, "GS": same, "G−GS": gain - same}).reset_index()


def by_dataset(cells: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """先对留出域、再对种子：每个数据集的均值，与种子方差除以种子数。"""
    seed = cells.groupby(["数据集", "种子"], sort=False)[columns].mean()
    got = seed.groupby(level="数据集", sort=False)
    return got.mean().join(got.var(ddof=1).div(got.size(), axis=0).add_suffix("_方差"))


def heterogeneity(y: NDArray, v: NDArray, x: NDArray) -> float:
    """Paule–Mandel 组间方差：让加权残差平方和等于自由度。"""
    df = len(y) - x.shape[1]

    def excess(tau2: float) -> float:
        w = 1 / (v + tau2)
        beta = np.linalg.solve((x.T * w) @ x, (x.T * w) @ y)
        return float((w * (y - x @ beta) ** 2).sum() - df)

    if excess(0.0) <= 0:
        return 0.0
    top = float(np.var(y)) + 1e-6
    while excess(top) > 0:
        top *= 2
    return float(optimize.brentq(excess, 0.0, top, xtol=1e-14))


def fit(y: NDArray, v: NDArray, x: NDArray) -> tuple[NDArray, NDArray, float]:
    """随机效应回归，Hartung–Knapp 标准误（不设下限）。返回系数、标准误与组间方差。"""
    tau2 = heterogeneity(y, v, x)
    w = 1 / (v + tau2)
    bread = np.linalg.inv((x.T * w) @ x)
    beta = bread @ ((x.T * w) @ y)
    scale = float((w * (y - x @ beta) ** 2).sum()) / (len(y) - x.shape[1])
    return beta, np.sqrt(scale * np.diag(bread)), tau2


def pooled(y: NDArray, v: NDArray) -> dict[str, float]:
    """均值、95% 区间、数据集间标准差与 95% 预测区间。"""
    k = len(y)
    beta, se, tau2 = fit(y, v, np.ones((k, 1)))
    mean, error = float(beta[0]), float(se[0])
    half = float(stats.t.ppf(0.975, k - 1)) * error
    reach = float(stats.t.ppf(0.975, k - 2)) * (tau2 + error**2) ** 0.5
    p = float(2 * stats.t.sf(abs(mean / error), k - 1))
    out = {"数据集数": k, "均值": mean, "下限": mean - half, "上限": mean + half, "p": p}
    out |= {"数据集间标准差": tau2**0.5, "预测下限": mean - reach, "预测上限": mean + reach}
    return out | {"中位数": float(np.median(y)), "为正": int((y > 0).sum())}


def newer(y: NDArray, v: NDArray, new: NDArray) -> dict[str, float]:
    """新减旧的差，双侧。"""
    beta, se, _ = fit(y, v, np.column_stack([np.ones(len(y)), new.astype(float)]))
    gap, error, df = float(beta[1]), float(se[1]), len(y) - 2
    half = float(stats.t.ppf(0.975, df)) * error
    return {"新减旧": gap, "下限": gap - half, "上限": gap + half, "p": float(2 * stats.t.sf(abs(gap / error), df))}


def old_cells(folder: str, seeds: tuple[int, ...]) -> pd.DataFrame:
    """旧的 6 个数据集一遍运行里 CNN 的 U 与 G。"""
    both = pd.concat([m102.load_run(folder, seeds), m102.load_apple(folder, seeds)], ignore_index=True)
    d = both[both["方法"] == "cnn"].dropna(subset=list(OLD_COLUMNS))
    d = d.rename(columns={"dataset": "数据集", "held": "留出域", **OLD_COLUMNS})
    if d["数据集"].nunique() != N_OLD:
        raise RuntimeError(f"{folder}：旧数据集应有 {N_OLD} 个，读到 {d['数据集'].nunique()} 个")
    return d[["数据集", "留出域", "种子", "U", "G"]]


def scopes(names: list[str]) -> dict[str, NDArray]:
    """各口径留下哪些数据集。"""
    name = np.array(names)
    twin = np.array([any(k in n for k in SAME_SAMPLES) for n in names])
    if twin.sum() != 2 or (name == APPLE).sum() != 1 or (name == PINES).sum() != 1:
        raise RuntimeError(f"认不出要去掉的数据集：{names}")
    return {
        "全部": np.ones(len(names), dtype=bool),
        "只含公开的（去掉苹果）": name != APPLE,
        "去掉 Indian Pines": name != PINES,
        "去掉玉米与药片": ~twin,
    }


def merge(new: pd.DataFrame, old: pd.DataFrame, run: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """一遍旧结果与新结果合在一起，U、G 各算一次。"""
    both = pd.concat([new, old])
    is_new = np.arange(len(both)) < len(new)
    rows: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []
    for q in ("U", "G"):
        y, v = both[q].to_numpy(float), both[f"{q}_方差"].to_numpy(float)
        for scope, keep in scopes([str(n) for n in both.index]).items():
            head = {"量": q, "旧数据集用": run, "口径": scope}
            rows.append(head | pooled(y[keep], v[keep]))
            tests.append(head | newer(y[keep], v[keep], is_new[keep]))
        for scope, keep in (("只看新的", is_new), ("只看旧的", ~is_new)):
            rows.append({"量": q, "旧数据集用": run, "口径": scope} | pooled(y[keep], v[keep]))
    return rows, tests


def holm(book: str, extra: pd.DataFrame) -> pd.DataFrame:
    """109 号的 10 个次要检验加上等量替换的两个。"""
    means = pd.read_excel(book, sheet_name="平均领先")
    counts = pd.read_excel(book, sheet_name="主检验")
    counts = counts[counts["口径"].str.startswith("敏感性")]
    rows = [(f"领先均值：对{r['对手']}，{r['情形']}", r["p"]) for _, r in means.iterrows()]
    rows += [(f"翻转个数，{r['口径']}", r["单侧p"]) for _, r in counts.iterrows()]
    rows += [(f"等量替换：{r['量']}", r["p"]) for _, r in extra.iterrows() if r["量"] != "G"]
    out = pd.DataFrame(rows, columns=["检验", "p"])
    out["校正后p"] = multipletests(out["p"], method="holm")[1]
    return out.sort_values("p").reset_index(drop=True)


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="等量替换与合并分析")
    ap.add_argument("--new_dir", default=m108.OUT_DIR)
    ap.add_argument("--rank_book", default=os.path.join(eu.OUTPUT_DIR, "109_rank_flip_baselines.xlsx"))
    ap.add_argument("--old_dir", default=m102.m101.SEED_DIR)
    ap.add_argument("--old_second_dir", default=os.path.join(m102.m101.SEED_DIR, "102_new_seeds"))
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    score = m109.load_all(args.new_dir, "score__*__main__seed*.csv")
    cells = swap_cells(score, m109.load_all(args.new_dir, "score__*__swap__seed*.csv"))
    names = ["G", "GS", "G−GS"]
    parts = by_dataset(cells, names)
    if len(parts) != N_NEW:
        raise RuntimeError(f"新数据集应有 {N_NEW} 个，读到 {len(parts)} 个")
    swap = pd.DataFrame(
        [
            {"量": q, **m108.t_row(parts[q].to_numpy(float))}
            | {"中位数": float(parts[q].median()), "为正": int((parts[q] > 0).sum())}
            for q in names
        ]
    )
    new = by_dataset(m108.effects(score), ["U", "G"])
    rows: list[dict[str, Any]] = []
    tests: list[dict[str, Any]] = []
    sources = [new.assign(来源="新")]
    for run, folder, seeds in (
        ("第一遍", args.old_dir, m108.SEEDS),
        ("第二遍", args.old_second_dir, m102.NEW_SEEDS),
    ):
        old = by_dataset(old_cells(folder, seeds), ["U", "G"])
        sources.append(old.assign(来源=f"旧，{run}"))
        got = merge(new, old, run)
        rows += got[0]
        tests += got[1]
    tables: dict[str, pd.DataFrame] = {
        "等量替换": swap,
        "等量替换逐数据集": parts.reset_index(),
        "Holm校正": holm(args.rank_book, swap),
        "合并": pd.DataFrame(rows),
        "新还是旧": pd.DataFrame(tests),
        "合并用的逐数据集": pd.concat(sources).reset_index(),
    }
    for name, frame in tables.items():
        logger.log(f"{name}\n{frame.round(4).to_string(index=False)}")
    out: dict[object, object] = {"等量替换逐格": cells}
    out.update(tables)
    eu.write_script_workbook(__file__, out)
    logger.close()


if __name__ == "__main__":
    main()
