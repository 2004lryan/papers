"""115 号五族编码器脚本的单元测试：与 108 号同一流程、线性族、检验与判法。"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

m: Any = importlib.import_module("115_encoder_families")
m108: Any = m.m108
CPU = torch.device("cpu")


def toy() -> Any:
    """三个域、三类、每类 40 个样品。"""
    rng = np.random.default_rng(0)
    y = np.tile(np.repeat([0, 1, 2], 40), 3)
    domain = np.repeat(["甲", "乙", "丙"], 120)
    return m108.Data(rng.normal(size=(360, 40)) + y[:, None] * 0.5, domain, y, np.arange(360).astype(str), 2)


def run(encoder: str, folder: Path, monkeypatch: pytest.MonkeyPatch) -> pd.DataFrame:
    """跑一格，权重不落盘。"""
    monkeypatch.setattr(m.eu, "save_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(m108, "EPISODES", 2)
    args = argparse.Namespace(out_dir=str(folder), stage="pilot", arms="main")
    m.run_cell(encoder, "玩具", toy(), "甲", 7, args, CPU)
    return pd.read_csv(folder / f"score__玩具__甲__{encoder}__seed7.csv")


@pytest.mark.parametrize("encoder", m.FAMILIES)
def test_every_family_runs(encoder: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """五族都能跑完三臂两半。"""
    got = run(encoder, tmp_path, monkeypatch)
    assert got["臂"].tolist() == ["R", "R", "H_A", "H_A", "H_B", "H_B"]
    assert got["宏F1"].between(0, 1).all()


def test_same_pipeline_as_the_main_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """编码器换成 CNN 时，逐臂逐半的分数与 108 号相同。"""
    monkeypatch.setitem(m.enc_lib.ARCH_DESC, "cnn", "cnn")
    mine = run("cnn", tmp_path, monkeypatch)
    args = argparse.Namespace(out_dir=str(tmp_path), stage="pilot", arms="main")
    m108.run_cell("玩具", toy(), "甲", 7, args, CPU)
    want = pd.read_csv(tmp_path / "score__玩具__甲__main__seed7.csv")
    assert np.array_equal(mine["宏F1"], want["宏F1"])
    assert mine["训练条数"].tolist() == want["训练条数"].tolist()


def test_pca_ignores_labels() -> None:
    """打乱标签，pca 的映射不变，pls 的会变。"""
    data = toy()
    other = np.random.default_rng(1).permutation(data.y)
    for encoder, same in (("pca", True), ("pls", False)):
        a = m.obtain(encoder, data.x, data.y, CPU, 0).state_dict()["weight"]
        b = m.obtain(encoder, data.x, other, CPU, 0).state_dict()["weight"]
        assert torch.equal(a, b) is same


def test_holm_over_five_families() -> None:
    """明显为正的判成立，均值为 0 或明显为负的不判；校正后的 p 不小于原来的。"""
    level = dict(zip(m.FAMILIES, (0.2, 0.0, 0.1, -0.1, 0.0), strict=True))
    noise = np.linspace(-0.05, 0.05, 15)
    rows = [
        {"编码器": e, "数据集": f"{'土壤' if i < 5 else '粮'}{i}", "U": v + n, "G": 0.1 + n, "T": 0.0, "R宏F1": 0.5}
        for e, v in level.items()
        for i, n in enumerate(noise)
    ]
    out = m.test_table(pd.DataFrame(rows))
    assert out["判为"].tolist() == ["成立", "没有测到", "成立", "没有测到", "没有测到"]
    assert (out["校正后p"] >= out["p"]).all()
    assert out["数据集数"].tolist() == [15] * 5
