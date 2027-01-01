r"""102_reuse_replicate.py: 重复使用被评估样本的抬高——公开数据两遍独立运行并列，附多重比较校正。

为什么:
    101 号的两半对照只跑过一遍，数据集只有 5 个，六个编码器族一起看。主估计量的重训已经说明一遍的方向可能翻，
    所以换 5 个新种子再跑一遍，并对六族做 Holm 校正。口径在 计划 9.10 节，
    写定并提交之后才开第二遍。

设计:
    第一遍 = 101 号在 RECOMMENDED_SEEDS 上的结果，是主分析；第二遍 = 同一脚本在 NEW_SEEDS 上的结果，是独立重复，
    两遍不合并。种子决定 A/B 划分、网络初始化、元训练情节、评估情节，以及芒果每季 500 行的抽样。
    主量 = (S_half 编码器在 A 半减 B 半) − (R 编码器在 A 半减 B 半)。先在数据集内对留出域、再对种子取均值，
    得到每个数据集一个数；对 5 个数据集均值做单样本 t 检验（双侧，自由度 4）。芒果按取样点对半，其余按行。
    Holm 校正的族 = 六个编码器族，两遍各校正一次。去掉 Indian Pines 的一版并列，不参与判定。
    判定只看五个数据集的未校正 95% 区间，见 verdict。

输入:
    04outputs/formal_seeds/101_*__seed<S>.csv（第一遍）
    04outputs/formal_seeds/102_new_seeds/101_half__*__seed<S>.csv（第二遍；还没有时只出第一遍）
    两个目录里的 100_half_reuse_apple__part_*.csv（苹果；有就另出并入苹果的两行，见计划 9.12，不参与 9.10 的判定）

输出:
    04outputs/102_reuse_replicate.xlsx

运行方式:
    python code/101_exposure_dose_public.py --task half    # 第二遍的训练，种子换成 NEW_SEEDS，显卡
    python code/102_reuse_replicate.py                                   # 汇总
"""

from __future__ import annotations

import argparse
import glob
import importlib
import itertools
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import export_utils as eu

m101: Any = importlib.import_module("101_exposure_dose_public")

STEM = "102_reuse_replicate"
NEW_SEEDS = (3101, 3102, 3103, 3104, 3105)
FAMILIES = ("cnn", "mlp", "resnet", "transformer", "pls", "pca")
MAIN = "重复使用(扣除R)"
QUANTITIES = (MAIN, "重复使用", "核对(R)", "真实变化")
APPLE = "apple_two_year"
SCOPES = (  # 口径名、去掉的数据集；前两行是 9.10 的判定口径，后两行按 9.12 并列
    ("五个公开数据集", (APPLE,)),
    ("去掉 Indian Pines", (APPLE, m101.IP_SET)),
    ("并入苹果", ()),
    ("并入苹果，去掉 Indian Pines", (m101.IP_SET,)),
)
CELL = ["dataset", "held", "方法", "种子"]


def load_run(folder: str, seeds: tuple[int, ...]) -> pd.DataFrame:
    """一遍运行的逐格四个量；格不齐就中止。没有文件时返回空表。"""
    files = [f for s in seeds for f in sorted(glob.glob(os.path.join(folder, f"101_*__seed{s}.csv")))]
    if not files:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    unit = np.where(d["dataset"] == m101.MANGO, "pair", "row")
    d = d[d["方法"].isin(FAMILIES) & d["比例"].isin([0.0, 1.0]) & (d["单位"] == unit)]
    d = d.sort_values("task").drop_duplicates([*CELL, "比例"])  # 与 101 号汇总取同一份
    w = d.pivot(index=CELL, columns="比例", values=["A半F1", "B半F1"])
    held_of = d.groupby(["dataset", "种子", "方法"])["held"].agg(lambda s: "/".join(sorted(set(s))))
    if len(held_of) != len(FAMILIES) * len(seeds) * d["dataset"].nunique() or (
        held_of.groupby(["dataset", "种子"]).nunique().max() != 1
    ):
        raise RuntimeError(f"{folder}：缺了某个数据集 × 种子 × 方法，或同一种子下各族的留出域不一致")
    out = pd.DataFrame(
        {
            "重复使用": w[("A半F1", 1.0)] - w[("B半F1", 1.0)],
            "核对(R)": w[("A半F1", 0.0)] - w[("B半F1", 0.0)],
            "真实变化": w[("B半F1", 1.0)] - w[("B半F1", 0.0)],
        }
    )
    out[MAIN] = out["重复使用"] - out["核对(R)"]
    return out.reset_index()


def load_apple(folder: str, seeds: tuple[int, ...]) -> pd.DataFrame:
    """100 号的苹果逐种子部分表，整理成与 load_run 同样的列；没有文件时返回空表，格不齐就中止。"""
    files = sorted(glob.glob(os.path.join(folder, "100_half_reuse_apple__part_*.csv")))
    if not files:
        return pd.DataFrame()
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d["臂"].isin(["R", "S_half"])].rename(columns={"编码器": "方法", "目标年份": "held"})
    d = d.assign(dataset=APPLE, held=d["held"].astype(str))
    if set(d["种子"]) != set(seeds) or len(d) != len(FAMILIES) * d["held"].nunique() * len(seeds) * 2:
        raise RuntimeError(f"{folder}：苹果部分表的种子不对，或缺了某个留出年份 × 种子 × 方法")
    w = d.pivot(index=CELL, columns="臂", values=["A半", "B半"])
    out = pd.DataFrame(
        {
            "重复使用": w[("A半", "S_half")] - w[("B半", "S_half")],
            "核对(R)": w[("A半", "R")] - w[("B半", "R")],
            "真实变化": w[("B半", "S_half")] - w[("B半", "R")],
        }
    )
    out[MAIN] = out["重复使用"] - out["核对(R)"]
    return out.reset_index()


def scopes_for(ds: pd.DataFrame) -> list[str]:
    """没有苹果结果时，不出并入苹果的两行。"""
    return [name for name, drop in SCOPES if APPLE in drop or (ds["dataset"] == APPLE).any()]


def sign_flip_p(v: list[float]) -> float:
    """均值的精确符号翻转检验，双侧。"""
    a = np.asarray(v)
    flips = np.asarray(list(itertools.product((1.0, -1.0), repeat=len(a))))
    return float(np.mean(np.abs(flips @ a) >= abs(a.sum()) - 1e-12))


def across(ds: pd.DataFrame, run: str) -> pd.DataFrame:
    """数据集均值上的 t 检验；主量另按六族做 Holm 校正，并给逐个去掉一个数据集的均值范围。"""
    rows = []
    shown = scopes_for(ds)
    for (scope, drop), q in itertools.product([s for s in SCOPES if s[0] in shown], QUANTITIES):
        for fam in FAMILIES:
            s = ds[(ds["方法"] == fam) & (ds["量"] == q) & ~ds["dataset"].isin(drop)]
            v = [float(x) for x in s["均值"]]
            lo, hi = m101.m74._t_interval(v)
            loo = [float(np.mean(v[:i] + v[i + 1 :])) for i in range(len(v))]
            rows.append(
                {
                    "运行": run,
                    "口径": scope,
                    "量": q,
                    "方法": fam,
                    "数据集数": len(v),
                    "均值": float(np.mean(v)),
                    "下限": lo,
                    "上限": hi,
                    "为正数据集": sum(x > 0 for x in v),
                    "p未校正": float(stats.ttest_1samp(v, 0.0).pvalue),
                    "符号翻转p": sign_flip_p(v),
                    "去一数据集最小": min(loo),
                    "去一数据集最大": max(loo),
                }
            )
    t = pd.DataFrame(rows)
    main = t["量"] == MAIN
    t["p_Holm六族"] = float("nan")
    for scope in shown:
        m = main & (t["口径"] == scope)
        t.loc[m, "p_Holm六族"] = multipletests(t.loc[m, "p未校正"], method="holm")[1]
    return t


def verdict(first: pd.Series, second: pd.Series) -> str:
    """两遍的未校正区间都不含 0 且同向才算重复得到。"""
    side = [int(r["下限"] > 0) - int(r["上限"] < 0) for r in (first, second)]
    if side[0] == side[1]:
        return "重复得到" if side[0] else "两遍都没有测到"
    return "没有重复得到"


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--first_dir", default=m101.SEED_DIR)
    ap.add_argument("--second_dir", default=os.path.join(m101.SEED_DIR, "102_new_seeds"))
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    eu.log_experiment_header(logger, {"任务": "重复使用的抬高：两遍并列与多重比较校正", **vars(args)})
    folders = {"第一遍": (args.first_dir, eu.RECOMMENDED_SEEDS), "第二遍": (args.second_dir, NEW_SEEDS)}
    runs = {
        name: pd.concat([load_run(folder, seeds), load_apple(folder, seeds)], ignore_index=True)
        for name, (folder, seeds) in folders.items()
    }
    by_ds, tests = [], []
    for name, cells in runs.items():
        if cells.empty:
            logger.log(f"  [WARN] {name}还没有结果，略去")
            continue
        logger.log(f"  {name}：{len(cells)} 格，两半共有类别不足 3 类而记空的 {int(cells[MAIN].isna().sum())} 格")
        per_seed = cells.dropna().groupby(["dataset", "方法", "种子"])[list(QUANTITIES)].mean()
        rows = [
            {"运行": name, "dataset": key[0], "方法": key[1], "量": q, **m101.seed_ci(s[q])}
            for key, s in per_seed.groupby(level=[0, 1])
            for q in QUANTITIES
        ]
        by_ds.append(pd.DataFrame(rows))
        tests.append(across(by_ds[-1], name))
    sheets = [
        ("跨数据集检验", pd.concat(tests, ignore_index=True)),
        ("逐数据集", pd.concat(by_ds, ignore_index=True)),
        ("逐格", pd.concat([c.assign(运行=n) for n, c in runs.items() if len(c)], ignore_index=True)),
    ]
    if len(tests) == 2:
        rows = []
        both = [s for s in scopes_for(by_ds[0]) if s in scopes_for(by_ds[1])]
        for scope, fam in itertools.product(both, FAMILIES):
            a, b = (t[(t["口径"] == scope) & (t["量"] == MAIN) & (t["方法"] == fam)].iloc[0] for t in tests)
            row = {"口径": scope, "方法": fam, "判定": verdict(a, b)}
            for name, r in (("第一遍", a), ("第二遍", b)):
                row |= {f"{name}{c}": r[c] for c in ("均值", "下限", "上限", "p未校正", "p_Holm六族")}
            rows.append(row)
        sheets.insert(0, ("两遍并列与判定", pd.DataFrame(rows)))
    show = sheets[0][1]
    logger.log((show[show["量"] == MAIN] if "量" in show else show).round(4).to_string(index=False))
    out = os.path.join(eu.OUTPUT_DIR, f"{STEM}.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for i, (name, frame) in enumerate(sheets):
            frame.to_excel(writer, sheet_name=eu.table_sheet_name(i, name), index=False)
    logger.log(f"汇总表 → {out}")
    logger.close()


if __name__ == "__main__":
    main()
