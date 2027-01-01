"""119 号英文词条：区间号、并列号与缺译报错。"""

import importlib
from typing import Any

import pytest

m119: Any = importlib.import_module("119_english_terms")


def test_span_uses_to_when_an_end_is_negative() -> None:
    assert m119.english("0.041（$-$0.001～0.083）") == "0.041 ($-$0.001 to 0.083)"
    assert m119.english("0.178（0.066～0.291）") == "0.178 (0.066--0.291)"
    assert m119.english(r"17.2\%（7.6\%～34.5\%）") == r"17.2\% (7.6\%--34.5\%)"


def test_longer_term_wins() -> None:
    assert m119.english("中红外土壤") == "MIR soil"
    assert m119.english("没有") == "No"
    assert m119.english("可见/近红外，401～2499 nm") == "Vis/NIR, 401--2499 nm"
    assert m119.english("中红外，第 240～1299 点") == "MIR, points 240--1299"


def test_last_item_gets_its_own_joiner() -> None:
    assert m119.english("703～706、1242～1245", " and ") == "703--706 and 1242--1245"


def test_untranslated_text_is_refused() -> None:
    with pytest.raises(RuntimeError, match="没译"):
        m119.english("蜂蜜")
