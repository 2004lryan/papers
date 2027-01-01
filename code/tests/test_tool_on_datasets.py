"""118 号的单元测试：逐样品的差取对了臂，单个留出域时与 exposure_audit 直接算的一致。"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest

import exposure_audit as ea

m: Any = importlib.import_module("118_tool_on_datasets")


def cell(seed: int, n: int = 60) -> pd.DataFrame:
    """一格的逐样品表：本侧得分高，对侧得分低。"""
    rng = np.random.default_rng(seed)
    half = np.where(rng.permutation(n) % 2 == 0, "A", "B")
    lines = []
    for arm in ("R", "H_A", "H_B"):
        for i in range(n):
            level = 0.3 if arm == "R" else 0.8 if arm[-1] == half[i] else 0.5
            lines.append((i, arm, half[i], level + 0.1 * rng.random()))
    return pd.DataFrame(lines, columns=["行", "arm", "half", "score"])


def test_gap_is_own_minus_other_half() -> None:
    gap = m.reuse_gap(cell(0))
    assert len(gap) == 60
    assert gap.between(0.2, 0.4).all()


def test_missing_arm_is_rejected() -> None:
    table = cell(0)
    with pytest.raises(RuntimeError):
        m.reuse_gap(table.drop(table.index[(table["arm"] == "H_A") & (table["行"] == 3)]))


def test_single_domain_matches_audit(monkeypatch: pytest.MonkeyPatch) -> None:
    y = np.repeat([0, 1, 2], 20)
    data = m.m108.Data(np.zeros((60, 2)), np.repeat("甲", 60), y, np.arange(60).astype(str), 2)
    tables = {str(s): cell(i) for i, s in enumerate(m.m108.SEEDS)}
    monkeypatch.setattr(m.m109, "read_samples", lambda folder, pattern, tag: tables[tag.rsplit("seed", 1)[1]])
    got = m.audit_reuse("例", data, ["甲"], "")
    gaps = np.array([m.reuse_gap(t).sort_index().to_numpy() for t in tables.values()])
    want = ea.estimate(gaps, ea.Design.build(y, data.group))
    assert got == pytest.approx((want.value, want.low, want.high))
