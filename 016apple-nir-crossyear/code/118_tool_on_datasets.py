"""118_tool_on_datasets.py: 用检查工具对 15 个新数据集上 CNN 的 U 各判一次；只读已存的逐样品正确率，不训练。

为什么:
    正文的 U 只把划分与训练的随机性算进区间；读者用检查工具时还要算上样品的波动，
    这里给出两种算法差多少。描述性，不作检验。
口径:
    区间算法与合并留出域的办法照 109 号（exposure_audit 的样品方差加划分放大；样品跨域的按完全相关合，否则按独立合）；
    得分为按类等权的正确率，因为它对样品可加；判定的界 0.02。
输入:
    --npz：107 号整理好的光谱；--enc_dir：108 号的逐样品结果
输出:
    04outputs/118_tool_on_datasets.xlsx
运行方式:
    python code/118_tool_on_datasets.py --npz 04outputs/formal_seeds/107_new_datasets.npz
"""

from __future__ import annotations

import argparse
import importlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

import export_utils as eu
import exposure_audit as ea

NDArray = npt.NDArray[Any]
m109: Any = importlib.import_module("109_rank_flip_baselines")
m108: Any = m109.m108


def reuse_gap(table: pd.DataFrame) -> pd.Series:
    """一格里逐样品的“见过它自己”减“见过同域别的样品”，以行号为索引。"""
    state = [m109.encoder_state(a, h) for a, h in zip(table["arm"], table["half"], strict=True)]
    score = table.assign(情形=state).pivot(index="行", columns="情形", values="score")
    gap: pd.Series = score[m109.USUAL] - score[m109.OTHER]
    if gap.isna().any():
        raise RuntimeError("有样品缺少一臂的得分")
    return gap


def audit_reuse(name: str, data: Any, helds: list[str], enc_dir: str) -> tuple[float, float, float]:
    """一个数据集的 U 与检查工具的区间。"""
    unit = np.array([f"{g}|{c}" for g, c in zip(data.group, data.y, strict=True)])
    parts = []
    for held in helds:
        rows = np.flatnonzero(data.domain == held)
        place = {int(r): i for i, r in enumerate(rows)}
        mat = np.full((len(m108.SEEDS), len(rows)), np.nan)
        for j, seed in enumerate(m108.SEEDS):
            tag = f"{name}__{held}__main__seed{seed}".replace(" ", "").replace("/", "-")
            gap = reuse_gap(m109.read_samples(enc_dir, "sample__{tag}.csv.gz", tag))
            mat[j, [place[int(r)] for r in gap.index]] = gap.to_numpy()
        parts.append(m109.audit_interval(mat, data.y[rows], unit[rows]))
    out: tuple[float, float, float] = m109.merge_domains(parts, data.parts == 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--npz", required=True)
    ap.add_argument("--enc_dir", default=m108.OUT_DIR)
    args = ap.parse_args()
    logger = eu.get_logger("118_tool_on_datasets")
    eu.log_experiment_header(logger, {"任务": "检查工具对各数据集的 U 各判一次", **vars(args)})
    rows = []
    for name, data in m108.load(args.npz).items():
        helds = m108.held_domains(data, m108.MIN_HALF)
        if len(helds) < 2:
            continue
        value, low, high = audit_reuse(name, data, helds, args.enc_dir)
        least = pd.crosstab(data.domain, data.y).loc[helds].min(axis=1) // data.parts
        rows.append(
            {"数据集": name, "留出域数": len(helds), "每半每类最少": int(least.min()), "每半每类最多": int(least.max())}
            | {"U": value, "下限": low, "上限": high, "判定": ea.Estimate(value, low, high).verdict()}
        )
    table = pd.DataFrame(rows)
    count = table["判定"].value_counts().rename_axis("判定").reset_index(name="数据集数")
    for frame in (table, count):
        logger.log(frame.round(4).to_string(index=False))
    eu.write_script_workbook(__file__, {"逐数据集": table, "计数": count})
    logger.close()


if __name__ == "__main__":
    main()
