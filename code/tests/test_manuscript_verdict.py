"""116 号的判定词按表 4 图注的次序由区间判出。"""

import importlib
from typing import Any

import pytest

m116: Any = importlib.import_module("116_manuscript_numbers")


@pytest.mark.parametrize(
    ("use", "none", "word"),
    [
        ((0.05, 0.12), (-0.10, -0.01), "换"),
        ((0.05, 0.12), (-0.06, 0.02), "领先消失"),
        ((0.05, 0.12), (0.01, 0.06), "都领先"),
        ((-0.01, 0.16), (-0.15, 0.02), "都不领先"),
        ((-0.01, 0.54), (-0.24, -0.06), "都不领先"),
    ],
)
def test_verdict_follows_the_caption(use: tuple[float, float], none: tuple[float, float], word: str) -> None:
    row = {"工具：平常的比法下限": use[0], "工具：都没见过下限": none[0], "工具：都没见过上限": none[1]}
    assert m116.verdict(row, "工具：") == word
