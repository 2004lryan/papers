"""111 号：文献计数的比例区间与一致率。"""

from __future__ import annotations

import importlib
import math
from typing import Any

import pandas as pd
import pytest

m111: Any = importlib.import_module("111_exposure_survey_counts")


def test_wilson_matches_known_value() -> None:
    low, high = m111.wilson(5, 34)
    assert low == pytest.approx(0.0645, abs=5e-4)
    assert high == pytest.approx(0.3013, abs=5e-4)
    assert m111.wilson(0, 10)[0] == 0.0
    with pytest.raises(ValueError, match="分母"):
        m111.wilson(0, 0)


def test_kappa_known_table() -> None:
    a = pd.Series(["是"] * 20 + ["是"] * 5 + ["不是"] * 10 + ["不是"] * 15)
    b = pd.Series(["是"] * 20 + ["不是"] * 5 + ["是"] * 10 + ["不是"] * 15)
    agree, k = m111.kappa(a, b)
    assert agree == pytest.approx(0.7)
    assert k == pytest.approx(0.4)
    assert math.isnan(m111.kappa(pd.Series(["是", "是"]), pd.Series(["是", "是"]))[1])


def test_final_model_counts_once() -> None:
    main, final = ["带标签", "没见过", "没见过", "说不清"], ["带标签", "带标签", "没见过", "说不清"]
    part = pd.DataFrame({"一": main, "最终模型": final})
    rows = {r["项"]: r["篇数"] for r in m111.main_rows(part)}
    assert rows["见过（两种合计，主口径）"] == 1
    assert rows["见过，加上只有最终模型见过的"] == 2
