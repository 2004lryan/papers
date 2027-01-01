"""exposure_audit 的单元测试：恒等式、手算例子、判定规则与输入核对。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import exposure_audit as ea


def table(seed: int = 0, repeats: int = 3, per_class: int = 8) -> pd.DataFrame:
    """两种方法、两类、每个实物样品两条光谱的随机判别结果。"""
    rng = np.random.default_rng(seed)
    n = 4 * per_class
    group = np.repeat(np.arange(n // 2), 2)
    y = np.where(group < per_class, "甲", "乙")
    rows = []
    halves = []
    for _ in range(repeats):
        order = np.r_[rng.permutation(per_class), per_class + rng.permutation(per_class)]
        halves.append(np.where(np.isin(group, order[np.arange(2 * per_class) % 2 == 0]), "A", "B"))
    for method in ("m1", "m2"):
        rows += [[i, group[i], y[i], method, None, None, "R", rng.integers(2)] for i in range(n)]
        for r, half in enumerate(halves):
            for arm in ("A", "B", "SA", "SB"):
                rows += [[i, group[i], y[i], method, r, half[i], arm, rng.integers(2)] for i in range(n)]
    return pd.DataFrame(rows, columns=["sample", "group", "y", "method", "repeat", "half", "arm", "score"])


def test_total_is_gain_plus_reuse() -> None:
    """总抬高恰等于 G 加 U。"""
    effects, _ = ea.audit(table())
    for _, sub in effects.groupby("方法"):
        got = sub.set_index("量")["估计"]
        assert got["T"] == pytest.approx(got["G"] + got["U"])
        assert "GS" in got


def test_reuse_does_not_depend_on_source_only_model() -> None:
    """互换之后 R 臂从 U 里消掉。"""
    df = table()
    changed = df.copy()
    changed.loc[changed["arm"] == "R", "score"] = 1 - changed.loc[changed["arm"] == "R", "score"]
    a, b = (ea.audit(d)[0].query("量 == 'U'")["估计"].to_numpy() for d in (df, changed))
    assert np.allclose(a, b)


def test_known_values() -> None:
    """见过全对、没见过全错、源域模型全错：U 为 1，G 为 0。"""
    df = table()
    own = df["arm"].str[-1] == df["half"]
    df["score"] = own.astype(int)
    effects = ea.audit(df)[0].set_index(["方法", "量"])
    assert effects.loc[("m1", "U"), "估计"] == 1
    assert effects.loc[("m1", "G"), "估计"] == 0
    assert effects.loc[("m1", "U"), "判定"] == "有"


def test_se_matches_textbook_and_kinds_are_ordered() -> None:
    """一条光谱一个样品、只划分一次时，波动够大时方差等于各类均值方差之和除以类别数平方；三种算法依次变宽。"""
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 10)
    design = ea.Design.build(y, np.arange(20))
    d = 3 * rng.normal(size=(4, 20))
    one = d[0]
    parts = [((one[y == c] - one[y == c].mean()) ** 2).sum() / 100 for c in (0, 1)]
    assert design.sample_var(one) == pytest.approx(sum(parts) / 4 * 20 / 18)
    widths = [ea.estimate(d, design, k).high - ea.estimate(d, design, k).low for k in ea.SE_KINDS]
    assert widths[0] < widths[1] < widths[2]


def test_constant_class_still_has_uncertainty() -> None:
    """每类 10 个样品的差全相同：样本方差为 0，区间按加虚拟样品后的方差给，手算核对；估计值不动。"""
    design = ea.Design.build(np.repeat([0, 1], 10), np.arange(20))
    d = np.repeat([1.0, 0.0], 10)
    by_hand = [(11 / 12 - (10 / 12) ** 2) / 12, (1 / 12) / 12]
    assert design.sample_var(d) == pytest.approx(sum(by_hand) / 4 * 20 / 18)
    est = ea.estimate(np.tile(d, (3, 1)), design)
    assert est.value == pytest.approx(0.5)
    assert est.low < 0.49
    assert est.high > 0.51


def test_repeated_spectra_do_not_add_information() -> None:
    """每个实物样品的光谱复制一份，方差不变。"""
    rng = np.random.default_rng(3)
    d = rng.integers(-1, 2, 20).astype(float)
    one = ea.Design.build(np.repeat([0, 1], 10), np.arange(20))
    two = ea.Design.build(np.repeat([0, 1], 20), np.repeat(np.arange(20), 2))
    assert two.sample_var(np.repeat(d, 2)) == pytest.approx(one.sample_var(d))


@pytest.mark.parametrize(
    ("low", "high", "word"),
    [(0.01, 0.05, "有"), (-0.05, -0.01, "为负"), (-0.01, 0.015, "可以忽略"), (-0.01, 0.03, "看不清")],
)
def test_verdict(low: float, high: float, word: str) -> None:
    """判定只看区间位置。"""
    assert ea.Estimate((low + high) / 2, low, high).verdict() == word


def test_rank_change_needs_both_intervals() -> None:
    """两种情形都分得清才写确定换了。"""
    n = 40
    design = ea.Design.build(np.repeat([0, 1], n // 2), np.arange(n))
    rng = np.random.default_rng(2)
    high, low = (np.broadcast_to(rng.random(n) < p, (3, n)).astype(float) for p in (0.95, 0.3))
    assert ea.rank_change({"a": high, "b": low}, {"a": low, "b": high}, design)[2] == "确定换了"
    near = high.copy()
    near[:, 0] = 0
    assert ea.rank_change({"a": high, "b": near * 0.999}, {"a": low, "b": high}, design)[2] == "不稳"
    assert ea.rank_change({"a": high, "b": low}, {"a": high, "b": low}, design)[2] == "没换"


def test_bad_tables_are_rejected() -> None:
    """同一实物跨两半、缺臂都要报错。"""
    df = table()
    broken = df.copy()
    row = broken.index[(broken["arm"] == "A") & (broken["sample"] == 0)][0]
    broken.loc[row, "half"] = "B" if broken.loc[row, "half"] == "A" else "A"
    with pytest.raises(ValueError, match="同时落进"):
        ea.audit(broken)
    with pytest.raises(ValueError, match="缺少"):
        ea.audit(df[~((df["arm"] == "A") & (df["sample"] == 0))])
