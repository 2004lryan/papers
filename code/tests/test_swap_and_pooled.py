"""113 号脚本的单元测试：等量替换的两半对应关系、随机效应的几个已知情形。"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

m: Any = importlib.import_module("113_swap_and_pooled")


def score(arms: dict[tuple[str, str], float]) -> pd.DataFrame:
    """一格的逐臂逐半分数。"""
    rows = [{"数据集": "甲", "留出域": "1", "种子": 1, "臂": a, "半": h, "宏F1": v} for (a, h), v in arms.items()]
    return pd.DataFrame(rows)


def test_swap_uses_the_other_half() -> None:
    """GS 取没见过的那一半：S_B 在 A 半、S_A 在 B 半；见过自己的分数不进来。"""
    main = {("R", "A"): 0.4, ("R", "B"): 0.6, ("H_A", "A"): 9.0, ("H_B", "B"): 9.0}
    main |= {("H_A", "B"): 0.8, ("H_B", "A"): 0.6}
    swap = {("S_A", "A"): 9.0, ("S_A", "B"): 0.7, ("S_B", "A"): 0.5, ("S_B", "B"): 9.0}
    row = m.swap_cells(score(main), score(swap)).iloc[0]
    assert (row["G"], row["GS"], row["G−GS"]) == pytest.approx((0.2, 0.1, 0.1))


def test_equal_variances_reduce_to_the_t_interval() -> None:
    """组内方差相同时，合并的均值、区间与 p 就是普通的单样本 t 检验。"""
    y = np.array([0.1, 0.3, 0.2, 0.6, 0.05])
    got = m.pooled(y, np.full(5, 1e-4))
    low, high = stats.t.interval(0.95, 4, y.mean(), stats.sem(y))
    assert (got["均值"], got["下限"], got["上限"]) == pytest.approx((y.mean(), low, high))
    assert got["p"] == pytest.approx(stats.ttest_1samp(y, 0).pvalue)
    assert got["数据集间标准差"] ** 2 == pytest.approx(y.var(ddof=1) - 1e-4)


def test_no_heterogeneity_gives_zero() -> None:
    """数据集之间没有差别时，组间方差为 0。"""
    assert m.heterogeneity(np.full(6, 0.2), np.full(6, 0.01), np.ones((6, 1))) == 0.0


def test_newer_equals_two_sample_t_when_variances_match() -> None:
    """组内方差相同时，“新还是旧”就是等方差的两样本 t 检验。"""
    new, old = np.array([0.2, 0.4, 0.3, 0.7]), np.array([0.0, 0.1, 0.05])
    got = m.newer(np.r_[new, old], np.full(7, 1e-5), np.r_[np.ones(4), np.zeros(3)].astype(bool))
    want = stats.ttest_ind(new, old)
    assert got["新减旧"] == pytest.approx(new.mean() - old.mean())
    assert got["p"] == pytest.approx(want.pvalue, rel=1e-3)


def test_scopes_drop_the_right_datasets() -> None:
    """三种敏感性各去掉该去掉的；认不出名字就中止。"""
    names = ["谷物", m.APPLE, m.PINES, "corn_instrument", "tablet_instrument"]
    keep = m.scopes(names)
    assert [int(v.sum()) for v in keep.values()] == [5, 4, 4, 3]
    with pytest.raises(RuntimeError):
        m.scopes(names[:-1])
