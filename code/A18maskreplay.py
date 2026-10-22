"""A18 · 猕猴桃缺失通道掩膜的逐划分重放：补充材料 S5.4 的 30/30。

属 v18 线；文件名不带版本后缀，版本信息见文末修订记录。

补充材料 S5.4 有两句：去掉缺参考值的行之后，猕猴桃光谱块没有任何缺失值，掩膜剔除 0/222 列
（A11derived 表d）；在所报告猕猴桃运行的 5×6=30 个外层训练划分内逐一重算掩膜，30/30 与全量掩膜相同。
本脚本产出后一句的数字。

做法：读预处理产物 v18_kiwi_instr.parquet，dropna(SSC, DM)，与 A6formal_v18.task_kiwi 同一行集。
掩膜 = 在给定行上没有缺失值的波长列。划分逐字复刻 A6formal_v18.cv_a1：default_rng(seed) →
对果编号 permutation → 前 round(TEST_FRAC × 果数) 个果为测试侧，TEST_FRAC=0.40；Formal 5 种子，
每种子 6 次（与 task_kiwi 的 nrep=6 相同；划分序只由种子与果编号决定，DM 与 SSC 共用）。
每个划分比较训练侧行上的掩膜与全量掩膜是否逐列相同。

只用公开数据：先跑 code/A3prep.py 得到 parquet，再跑本脚本。

导出：
  表a  逐划分：种子、第几次、测试侧与训练侧果数、训练侧行数、训练侧掩膜保留列数、全量掩膜保留列数、逐列相同否
  表b  汇总与口径

修订记录：| 2026-10-21 | 1 | 首版 | 补充材料 S5.4 的 30/30 由随稿发布的脚本产出 |
"""

from __future__ import annotations

import os as _os
import sys
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from export_utils import write_script_workbook

SEEDS_FORMAL = [20060515, 20041210, 19810915, 2023, 2024]
NREP, TEST_FRAC = 6, 0.40

HERE = _os.path.dirname(_os.path.abspath(__file__))
DATA = _os.path.join(HERE, "..", "03data", "processed")
if not _os.path.isdir(DATA):                       # 开源仓库布局
    DATA = _os.path.join(HERE, "..", "data")

FloatArr = NDArray[np.float64]
BoolArr = NDArray[np.bool_]


def complete_columns(v: FloatArr) -> BoolArr:
    """在给定行上没有任何缺失值的列。"""
    return np.asarray(~np.isnan(v).any(0), dtype=np.bool_)


def heldout_masks(groups: NDArray[Any], seed: int, nrep: int = NREP,
               test_frac: float = TEST_FRAC) -> Iterator[BoolArr]:
    """逐个给出测试侧行掩码；随机序列与 A6formal_v18.cv_a1 相同。"""
    rng = np.random.default_rng(seed)
    uq = np.unique(groups)
    for _ in range(nrep):
        te = set(rng.permutation(uq)[: int(round(test_frac * len(uq)))])  # noqa: RUF046 照录 A6formal_v18.cv_a1
        yield np.array([g in te for g in groups], dtype=np.bool_)


def replay(v: FloatArr, groups: NDArray[Any], seeds: Sequence[int] = SEEDS_FORMAL,
           nrep: int = NREP, test_frac: float = TEST_FRAC) -> list[dict[str, Any]]:
    """逐划分比较训练侧掩膜与全量掩膜。"""
    ok_all = complete_columns(v)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for rep, m in enumerate(heldout_masks(groups, seed, nrep, test_frac)):
            ok_tr = complete_columns(v[~m])
            rows.append({"种子": int(seed), "第几次": rep,
                         "测试侧果数": int(np.unique(groups[m]).size),
                         "训练侧果数": int(np.unique(groups[~m]).size),
                         "训练侧行数": int((~m).sum()),
                         "训练侧掩膜保留列数": int(ok_tr.sum()),
                         "全量掩膜保留列数": int(ok_all.sum()),
                         "与全量掩膜逐列相同": bool((ok_tr == ok_all).all())})
    return rows


def main() -> None:
    kd = pd.read_parquet(_os.path.join(DATA, "v18_kiwi_instr.parquet")).dropna(subset=["SSC", "DM"])
    kw = [c for c in kd.columns if c.startswith("X")]
    v = kd[kw].values.astype(np.float64)
    sid = kd["sample_id"].values
    rows = replay(v, sid)
    t_a = pd.DataFrame(rows)
    n_same = int(t_a["与全量掩膜逐列相同"].sum())
    ok_all = complete_columns(v)
    t_b = pd.DataFrame([
        {"项": "外层训练划分数", "值": f"{len(rows)}",
         "说明": f"Formal {len(SEEDS_FORMAL)} 种子 × 每种子 {NREP} 次"},
        {"项": "训练侧掩膜与全量掩膜逐列相同的划分数", "值": f"{n_same}/{len(rows)}",
         "说明": "补充材料 S5.4 所印"},
        {"项": "波长列总数", "值": f"{len(kw)}", "说明": "v18_kiwi_instr.parquet 的 X 列"},
        {"项": "全量掩膜保留列数", "值": f"{int(ok_all.sum())}",
         "说明": "与 A11derived 表d 的掩膜剔除列数互为补数"},
        {"项": "行集", "值": f"{len(kd)} 行 / {int(np.unique(sid).size)} 果",
         "说明": "dropna(SSC, DM)，与 A6formal_v18.task_kiwi 相同"},
        {"项": "划分", "值": f"TEST_FRAC={TEST_FRAC}",
         "说明": "default_rng(seed) → 果编号 permutation → 前 round(TEST_FRAC×果数) 个果为测试侧，"
                 "逐字复刻 A6formal_v18.cv_a1"},
    ])
    path = write_script_workbook(__file__, {0: ("逐划分掩膜比对", t_a), 1: ("汇总与口径", t_b)})
    print(f"→ {path}")
    print(f"  {len(kd)} 行 / {int(np.unique(sid).size)} 果；波长列 {len(kw)}，全量掩膜保留 {int(ok_all.sum())}；"
          f"逐列相同 {n_same}/{len(rows)}")


if __name__ == "__main__":
    main()
