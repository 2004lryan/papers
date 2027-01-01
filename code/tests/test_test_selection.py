"""114 号挑参数脚本的单元测试：预处理、支持样品、三种挑法与判法。"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest

import crossdataset_lib as cdl

m: Any = importlib.import_module("114_test_selection")
m108: Any = m.m108


def toy(shared: bool = False) -> Any:
    """三个域、三类、每类 40 条；shared 时一个实物样品三类各一条。"""
    rng = np.random.default_rng(0)
    y = np.tile(np.repeat([0, 1, 2], 40), 3)
    domain = np.repeat(["甲", "乙", "丙"], 120)
    group = np.arange(360)
    if shared:
        group = np.repeat([0, 1, 2], 120) * 1000 + np.tile(np.arange(40), 9)
    x = np.cumsum(rng.normal(size=(360, 40)), axis=1) + y[:, None] * np.linspace(0, 3, 40)
    return m108.Data(x, domain, y, group.astype(str), 2)


def test_grid_sizes_match_the_plan() -> None:
    """八种预处理；PLS-DA 64 个候选，SVM 128 个。"""
    assert len(m.PREPS) == 8
    assert [len(m.PREPS) * len(g) for _, g in m.LEARNERS.values()] == [64, 128]


def test_msc_removes_offset_and_scale() -> None:
    """参考谱的线性变换校正后回到参考谱；标准正态变换与原有函数相同。"""
    ref = np.sin(np.linspace(0, 3, 40))
    x = np.stack([2 * ref + 1, 0.5 * ref - 3])
    assert np.allclose(m.preprocess("MSC", x, ref), np.stack([ref, ref]))
    assert np.allclose(m.preprocess("SNV", x, ref), cdl.snv(x))
    assert np.array_equal(m.preprocess("不处理", x, ref), x)


def test_derivative_of_a_parabola() -> None:
    """二次曲线的一阶、二阶导数能准确还原。"""
    t = np.arange(40, dtype=float)
    x = (t**2)[None, :]
    assert np.allclose(m.preprocess("一阶导数", x, x[0])[0], 2 * t)
    assert np.allclose(m.preprocess("二阶导数", x, x[0])[0], 2.0)


@pytest.mark.parametrize("shared", [False, True])
def test_support_leaves_the_evaluated_halves(shared: bool) -> None:
    """每类正好 5 条支持样品，它们的实物样品不再出现在评估里，两半也不重叠。"""
    data = toy(shared)
    where = m108.split(data, "甲", np.random.default_rng(1))
    support, left = m.take_support(data, where, np.random.default_rng(2))
    assert np.bincount(data.y[support]).tolist() == [5, 5, 5]
    asked = np.concatenate([left["A"], left["B"]])
    assert not set(data.group[support]) & set(data.group[asked])
    assert not set(data.group[left["A"]]) & set(data.group[left["B"]])
    assert set(where[left["A"]]) == {"A"}
    assert set(where[left["B"]]) == {"B"}


def frame(a: list[float], b: list[float], source: list[float]) -> pd.DataFrame:
    """一格的候选表。"""
    preps = ["不处理", "不处理", "SNV", "SNV"][: len(a)]
    return pd.DataFrame({"预处理": preps, "A宏F1": a, "B宏F1": b, "源域宏F1": source})


def test_three_ways_to_pick() -> None:
    """手算一格：直接挑、另一半挑、源域挑与 V；V 等于挑中的那组换一批样品掉的分。"""
    got = m.pick(frame([0.9, 0.5, 0.6, 0.7], [0.4, 0.8, 0.6, 0.5], [0.1, 0.2, 0.9, 0.3]))
    assert got["直接挑"] == pytest.approx(0.85)
    assert got["另一半挑"] == pytest.approx((0.5 + 0.4) / 2)
    assert got["源域挑"] == pytest.approx(0.6)
    assert got["V"] == pytest.approx(((0.9 - 0.4) + (0.8 - 0.5)) / 2)


def test_ties_and_small_grid() -> None:
    """并列取靠前者；小网格每种预处理只留源域上最好的一组。"""
    cell = frame([0.7, 0.7, 0.1, 0.2], [0.3, 0.6, 0.1, 0.2], [0.2, 0.5, 0.4, 0.4])
    assert m.first_best(cell["A宏F1"]) == 0
    small = m.small_grid(cell)
    assert small["A宏F1"].tolist() == [0.7, 0.1]
    assert small["B宏F1"].tolist() == [0.6, 0.1]


def test_verdicts() -> None:
    """界的两侧与分不出；主检验不进 Holm，次要三个进。"""
    rng = np.random.default_rng(3)
    level = {("PLS-DA", m.BIG): 0.06, ("PLS-DA", m.SMALL): 0.02, ("SVM", m.BIG): 0.05, ("SVM", m.SMALL): 0.004}
    rows = [
        {"学习器": k[0], "网格": k[1], "数据集": str(i), "V": v + e}
        for k, v in level.items()
        for i, e in enumerate(rng.permutation(np.linspace(-0.004, 0.004, 15)))
    ]
    out = m.test_table(pd.DataFrame(rows))
    assert out["判为"].tolist() == ["大", "分不出", "大", "小"]
    assert out.loc[0, "主次"] == "主检验"
    assert out.loc[0, "校正后p"] == out.loc[0, "p"]
    assert (out.loc[1:, "校正后p"] >= out.loc[1:, "p"]).all()


def test_one_cell_end_to_end(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """缩小网格跑一格：行数对、分数在 0 与 1 之间、同一格重跑不改文件。"""
    monkeypatch.setattr(m, "LEARNERS", {"PLS-DA": ("pls", (1, 3)), "SVM": ("svm", (("linear", 1.0),))})
    m.run_cell("玩具", toy(), "甲", 7, str(tmp_path))
    path = tmp_path / "grid__玩具__甲__seed7.csv"
    first = path.read_bytes()
    table = pd.read_csv(path)
    assert len(table) == 8 * 3
    assert table[["A宏F1", "B宏F1", "源域宏F1"]].to_numpy().min() >= 0
    assert table[["A宏F1", "B宏F1", "源域宏F1"]].to_numpy().max() <= 1
    assert table["训练条数"].unique().tolist() == [240 + 15]
    path.unlink()
    m.run_cell("玩具", toy(), "甲", 7, str(tmp_path))
    assert path.read_bytes() == first
