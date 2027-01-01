"""108 号主检验脚本的单元测试：划分、等量替换、评估与旧函数一致、U 与 G 的算法。"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import crossdataset_lib as cdl

m: Any = importlib.import_module("108_reuse_main_test")


def shared(parts: int = 3) -> Any:
    """两个域、三类、每类 45 个样品；parts 为 3 时两个域是同一批样品。"""
    n = 135
    y = np.tile(np.repeat([0, 1, 2], 45), 2)
    group = np.r_[np.arange(n), np.arange(n) + (0 if parts == 3 else n)].astype(str)
    domain = np.repeat(["甲", "乙"], n)
    return m.Data(np.random.default_rng(0).normal(size=(2 * n, 20)), domain, y, group, parts)


@pytest.mark.parametrize("parts", [2, 3])
def test_split_keeps_samples_apart_and_balanced(parts: int) -> None:
    """A、B 与源域没有共同的实物样品，每半每类个数相差不超过 1。"""
    data = shared(parts)
    where = m.split(data, "甲", np.random.default_rng(3))
    sides = {s: set(data.group[where == s]) for s in ("S", "A", "B")}
    assert not sides["A"] & sides["B"]
    assert not sides["S"] & (sides["A"] | sides["B"])
    assert set(data.domain[where == "S"]) == {"乙"}
    for s in ("A", "B"):
        count = np.bincount(data.y[where == s])
        assert set(count) <= {45 // parts, 45 // parts + 1}
    if parts == 3:
        assert (where == "S").sum() == 45


def test_split_moves_a_whole_group_even_with_several_classes() -> None:
    """一个样品（或一组）含几个类别时整组走同一边。"""
    y = np.tile([0, 1, 2], 40)
    group = np.tile(np.repeat(np.arange(20), 3), 2).astype(str)
    data = m.Data(np.zeros((120, 5)), np.repeat(["甲", "乙"], 60), y, group, 3)
    where = m.split(data, "乙", np.random.default_rng(1))
    here = pd.DataFrame({"g": group, "w": where})[data.domain == "乙"]
    assert (here.groupby("g")["w"].nunique() == 1).all()


def test_swap_removes_as_many_as_added() -> None:
    """等量替换后各类总数不变。"""
    y, add = np.repeat([0, 1, 2], 30), np.repeat([0, 1, 2], [5, 6, 7])
    left = m.swap_out(y, add, np.random.default_rng(0))
    assert (np.bincount(y[left]) + np.bincount(add) == np.bincount(y)).all()


def test_evaluate_matches_old_function() -> None:
    """宏 F1 与旧数据集用的 eval_kshot 相同。"""
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(20, 8), nn.ReLU(), nn.Linear(8, 4))
    rng = np.random.default_rng(5)
    y = np.repeat([0, 1, 2], 16)
    x = rng.normal(size=(48, 20)) + y[:, None] * 0.5
    cpu = torch.device("cpu")
    got, right = m.evaluate(enc, x, y, [0, 1, 2], cpu, 11)
    assert got == pytest.approx(cdl.eval_kshot(enc, x, y, [0, 1, 2], cpu, m.K, m.REPS, 11), abs=1e-6)
    assert right.min() >= 0
    assert right.max() <= 1


def test_effects_arithmetic() -> None:
    """手算一格：U、G，且 T = U + G。"""
    value = {
        ("R", "A"): 0.4,
        ("R", "B"): 0.6,
        ("H_A", "A"): 0.9,
        ("H_A", "B"): 0.7,
        ("H_B", "A"): 0.6,
        ("H_B", "B"): 0.8,
    }
    rows = [["集", "域", 1, arm, half, v] for (arm, half), v in value.items()]
    got = m.effects(pd.DataFrame(rows, columns=["数据集", "留出域", "种子", "臂", "半", "宏F1"])).iloc[0]
    assert got["U"] == pytest.approx(0.2)
    assert got["G"] == pytest.approx(0.15)
    assert got["T"] == pytest.approx(0.35)
