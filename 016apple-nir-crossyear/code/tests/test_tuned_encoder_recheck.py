"""112 号选参补查脚本的单元测试：缺省参数等于旧配方、选参打分同 108 号、并列取靠前、四种判法。"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import crossdataset_lib as cdl

m: Any = importlib.import_module("112_tuned_encoder_recheck")
m108: Any = m.m108
CPU = torch.device("cpu")


def toy() -> Any:
    """三个域、三类、每类 40 个样品。"""
    rng = np.random.default_rng(0)
    y = np.tile(np.repeat([0, 1, 2], 40), 3)
    domain = np.repeat(["甲", "乙", "丙"], 120)
    return m108.Data(rng.normal(size=(360, 40)) + y[:, None] * 0.5, domain, y, np.arange(360).astype(str), 2)


def test_default_rate_is_the_old_recipe() -> None:
    """学习率 0.001 时与旧配方逐权重相同，途中留下的那份等于只训练到那里。"""
    data = toy()
    x, y = data.x[:120], data.y[:120]
    kept = m.train_path(x, y, CPU, 1e-3, (2, 4), 5)
    for stop in (2, 4):
        want = cdl.meta_train(x, y, 40, CPU, stop, 5).state_dict()
        got = kept[stop].state_dict()
        assert all(torch.equal(got[k], want[k]) for k in want)
    other = m.train_path(x, y, CPU, 3e-3, (4,), 5)[4].state_dict()
    assert any(not torch.equal(other[k], want[k]) for k in want)


def test_task_score_matches_encoder_evaluation() -> None:
    """同一批情节上，选参打分与 108 号 evaluate 的宏 F1 均值相同。"""
    data = toy()
    x, y = data.x[:120], data.y[:120]
    eps = list(m.m109.episodes(y, [0, 1, 2], 7))
    want, _ = m108.evaluate(nn.Identity(), x, y, [0, 1, 2], CPU, 7)
    assert np.mean(m.score_task(nn.Identity(), x, y, 3, eps, CPU)) == pytest.approx(want, abs=1e-6)


def test_ties_go_to_the_earlier_candidate() -> None:
    """全部并列取第一个；有更高的取更高的。"""
    table = {g: [0.5, 0.5] for g in m.GRID}
    assert m.best_of(table) == m.GRID[0]
    table[m.GRID[7]] = [0.6, 0.5]
    assert m.best_of(table) == m.GRID[7]


@pytest.mark.parametrize(
    ("usual", "none", "want"),
    [
        ((0.2, 0.1, 0.3), (-0.2, -0.3, -0.1), "还翻"),
        ((0.2, 0.1, 0.3), (-0.1, -0.3, 0.1), "优势消失，不再反号"),
        ((0.2, 0.1, 0.3), (0.2, 0.1, 0.3), "被扳回来"),
        ((0.0, -0.1, 0.1), (-0.2, -0.3, -0.1), "平常的比法也不再领先"),
    ],
)
def test_verdicts(usual: Any, none: Any, want: str) -> None:
    """计划 9.38 的四种结果各一例。"""
    assert m.verdict(usual, none) == want


def test_cell_writes_scores_for_every_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """一格走通：选参表 12 种组合都在，三臂两半都有分数，参数一致。"""
    monkeypatch.setattr(m, "STOPS", (1, 2))
    monkeypatch.setattr(m, "GRID", tuple((r, s) for r in m.RATES for s in (1, 2)))
    monkeypatch.setattr(m.eu, "save_checkpoint", lambda *_: None)
    args = argparse.Namespace(out_dir=str(tmp_path), stage="pilot")
    m.run_cell("玩具", toy(), "甲", 3, args, CPU)
    score = pd.read_csv(tmp_path / "score__玩具__甲__main__seed3.csv")
    tuned = pd.read_csv(tmp_path / "tune__玩具__甲__main__seed3.csv")
    assert len(score) == 6
    assert score[["学习率", "情节数"]].drop_duplicates().shape[0] == 1
    assert len(tuned) == 6 * 2 * m.m109.TUNE_EPS


def test_overall_weights_datasets_equally() -> None:
    """平均领先按数据集等权，选参前后各一行，不带 p 值。"""
    usual, none = m.m109.USUAL, m.m109.NONE
    lead = {usual: [0.1, 0.3, 0.2, 0.2], none: [-0.1, -0.3, 0.0, 0.2]}
    both = pd.DataFrame({"编码器": ["选参后"] * 2 + ["没选参"] * 2} | lead)
    out = m.overall(both).set_index(["编码器", "情形"])
    assert out.loc[("选参后", usual), "均值"] == pytest.approx(0.2)
    assert out.loc[("选参后", usual), "上限"] == pytest.approx(0.2 + 12.7062 * 0.1, abs=1e-4)
    assert out.loc[("没选参", none), "均值"] == pytest.approx(0.1)
    assert "p" not in out.columns
