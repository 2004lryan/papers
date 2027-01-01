"""109 号名次脚本的单元测试：情节与 108 号一致、选参不漏样品、区间与检查工具一致、翻转的判法。"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import exposure_audit as ea

m: Any = importlib.import_module("109_rank_flip_baselines")
m108: Any = m.m108


def toy(parts: int, domains: int = 3) -> Any:
    """几个域、三类、每类 45 个样品；parts 为 3 时各域是同一批样品。"""
    n = 135
    rng = np.random.default_rng(0)
    y = np.tile(np.repeat([0, 1, 2], 45), domains)
    group = np.concatenate([np.arange(n) + (0 if parts == 3 else n * d) for d in range(domains)]).astype(str)
    domain = np.repeat([f"域{d}" for d in range(domains)], n)
    return m108.Data(rng.normal(size=(len(y), 12)) + y[:, None] * 0.6, domain, y, group, parts)


def test_episodes_match_encoder_evaluation() -> None:
    """同一串情节：最近质心与 108 号用恒等编码器的评估，宏 F1 与逐样品正确率都相同。"""
    data = toy(2)
    idx = np.flatnonzero(data.domain == "域0")
    x, y = data.x[idx], data.y[idx]
    want, right = m108.evaluate(nn.Identity(), x, y, [0, 1, 2], torch.device("cpu"), 7)
    got, mine, _ = m.score_half((x[:0], y[:0]), (x, y), m.CENTROID, None, 7)
    assert got == pytest.approx(want, abs=1e-6)
    assert np.allclose(mine, right)


@pytest.mark.parametrize(("parts", "domains"), [(2, 3), (3, 3), (3, 2), (2, 2)])
def test_tuning_uses_source_only_and_keeps_samples_apart(parts: int, domains: int) -> None:
    """池与伪目标都在源域里，没有共同的实物样品。"""
    data = toy(parts, domains)
    tag = {row.tobytes(): i for i, row in enumerate(data.x)}
    where = m108.split(data, "域0", np.random.default_rng(1))
    source = np.flatnonzero(where == "S")
    tasks = m.tuning_tasks(data, source, [1, 109, 0])
    assert len(tasks) == domains - 1
    for task in tasks:
        pool, target = ({tag[row.tobytes()] for row in task[i]} for i in (1, 3))
        assert (pool | target) <= set(source.tolist())
        assert not {data.group[i] for i in pool} & {data.group[i] for i in target}


def test_audit_interval_equals_tool_without_gaps() -> None:
    """没有缺值时与检查工具的区间相同；有缺值也算得出来。"""
    rng = np.random.default_rng(3)
    klass, unit = np.repeat([0, 1, 2], 20), np.arange(60)
    diff = rng.normal(0.1, 0.4, size=(5, 60))
    est = ea.estimate(diff, ea.Design.build(klass, unit))
    value, se, df = m.audit_interval(diff, klass, unit)
    mean, low, high = m.merge_domains([(value, se, df)], crossed=False)
    assert (mean, low, high) == pytest.approx((est.value, est.low, est.high))
    diff[0, :15] = np.nan
    assert np.isfinite(m.audit_interval(diff, klass, unit)[1])


def test_merge_is_wider_when_samples_are_shared() -> None:
    """样品跨域时按完全相关合，区间更宽。"""
    parts = [(0.1, 0.05, 30), (0.2, 0.05, 40)]
    apart, shared = m.merge_domains(parts, False), m.merge_domains(parts, True)
    assert apart[0] == shared[0] == pytest.approx(0.15)
    assert np.ptp(shared[1:]) > np.ptp(apart[1:])


def test_flip_needs_both_intervals() -> None:
    """只有两个区间方向相反且都不含 0 才算翻。"""
    assert m.flipped((0.2, 0.1, 0.3), (-0.2, -0.3, -0.1))
    assert not m.flipped((0.2, -0.1, 0.5), (-0.2, -0.3, -0.1))
    assert not m.flipped((0.2, 0.1, 0.3), (-0.2, -0.5, 0.1))


def test_leads_arithmetic() -> None:
    """手算一格的四种领先幅度。"""
    arms = {"R": (0.5, 0.5), "H_A": (0.9, 0.6), "H_B": (0.6, 0.9)}
    enc = pd.DataFrame(
        [["集", "域", 1, a, h, v] for a, vs in arms.items() for h, v in zip("AB", vs, strict=True)],
        columns=["数据集", "留出域", "种子", "臂", "半", "宏F1"],
    )
    base = pd.DataFrame(
        [["集", "域", 1, m.RIVAL, s, h, v] for s, v in (("都没见过", 0.7), ("见过别的", 0.8)) for h in "AB"],
        columns=["数据集", "留出域", "种子", "方法", "见过", "半", "宏F1"],
    )
    got = m.leads(enc, base, m.RIVAL).iloc[0]
    assert [got[s] for s in (m.NONE, m.USUAL, m.OTHER, m.EQUAL)] == pytest.approx([-0.2, 0.2, -0.1, -0.2])


def test_four_flips_pass_and_three_do_not() -> None:
    """过线个数与精确二项一致。"""
    assert m.binomial_row("", 4, 15)["单侧p"] < 0.025 < m.binomial_row("", 3, 15)["单侧p"]
