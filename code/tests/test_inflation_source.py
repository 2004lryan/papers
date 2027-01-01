"""110 号虚高来源脚本的单元测试：途中的编码器、样品的取法、几个对比。"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

import crossdataset_lib as cdl

m: Any = importlib.import_module("110_inflation_source")


def test_stop_equals_training_that_long() -> None:
    """途中留下的编码器与只训练到那里的编码器权重相同，且不受后面训练的影响。"""
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    x = rng.normal(size=(60, 40)) + y[:, None]
    cpu = torch.device("cpu")
    kept = m.train_stops(x, y, cpu, (3, 6), 9)
    for stop in (3, 6):
        want = cdl.meta_train(x, y, 40, cpu, stop, 9).state_dict()
        got = kept[stop].state_dict()
        assert all(torch.equal(got[k], want[k]) for k in want)


def test_pick_is_fixed_and_from_the_right_side() -> None:
    """两半每类 14 个；源域每类排成一列，取前几个就是一档。"""
    y = np.tile(np.repeat([0, 1, 2], 50), 3)
    where = np.repeat(["S", "A", "B"], 150)
    halves, order = m.pick(y, where, np.random.default_rng(2))
    for side, idx in halves.items():
        assert set(where[idx]) == {side}
        assert np.bincount(y[idx]).tolist() == [m.HALF] * 3
    assert all(set(where[o]) == {"S"} and len(set(o.tolist())) == 50 for o in order)


def curve(values: dict[tuple[int, int], float]) -> pd.DataFrame:
    """五个种子、只差一点抖动的 U 曲线。"""
    jitter = np.array([-0.002, -0.001, 0.0, 0.001, 0.002])
    frame = pd.DataFrame({k: v + jitter * (1 + i) for i, (k, v) in enumerate(values.items())})
    frame.columns = pd.MultiIndex.from_tuples(list(values))
    return frame


@pytest.mark.parametrize(
    ("equal", "large", "large_short", "want"),
    [
        (0.1, 0.1, 0.0, "只有遍数"),
        (0.5, 0.1, 0.1, "只有样品少"),
        (0.3, 0.1, 0.1, "两者都有"),
        (0.5, 0.5, 0.5, "都没有"),
    ],
)
def test_labels(equal: float, large: float, large_short: float, want: str) -> None:
    """四种标签各造一例；P 与 Q 之和等于总差。"""
    c = m.contrasts(curve({(19, 2000): 0.5, (19, 125): equal, (304, 2000): large, (304, 125): large_short}))
    assert m.label(c) == want
    assert c["P"][0] + c["Q"][0] == pytest.approx(c["P+Q"][0])
