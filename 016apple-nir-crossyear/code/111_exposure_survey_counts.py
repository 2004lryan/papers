"""111_exposure_survey_counts.py: 近三年目标刊文献里，学出来的部件见过被评估样品的有多少篇。

为什么:
    名次会不会翻、虚高从哪来，都要先回答“真有人这样评吗”。口径在计划 9.34 写定，最终模型一栏在汇总之前补定。
设计:
    逐篇表由两遍独立判读加作者裁决得到，一行一篇。这里只点数，不改判。
    比例的区间用 Wilson 法：篇数只有三十来篇、比例偏低，正态近似的下限会落到 0 以下。
    一致率与 κ 用裁决之前的两遍原始判读算；合格与否用全部候选，其余四项用两遍都判合格的。
输入:
    --table：data/exposure_judgments.csv
输出:
    04outputs/111_exposure_survey_counts.xlsx（比例、拆开、一致率、把握的上下界）
运行方式:
    python code/111_exposure_survey_counts.py --table <逐篇表>
"""

from __future__ import annotations

import argparse
import os

import pandas as pd
from scipy import stats

import export_utils as eu

STEM = "111_exposure_survey_counts"
TABLE = os.path.join(eu.BASE_DIR, "data", "exposure_judgments.csv")
LABELED, UNLABELED, UNCLEAR = "带标签", "无标签", "说不清"
STATED = "原文写明"
MAIN, FINAL, QUALIFIED = "一", "最终模型", "合格"


def wilson(hits: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """比例的 Wilson 区间。"""
    if total <= 0:
        raise ValueError("分母要大于 0")
    z = float(stats.norm.ppf(0.5 + level / 2))
    share = hits / total
    base = 1 + z * z / total
    center = (share + z * z / (2 * total)) / base
    half = z * float((share * (1 - share) / total + z * z / (4 * total * total)) ** 0.5) / base
    return max(0.0, center - half), min(1.0, center + half)


def kappa(first: pd.Series, second: pd.Series) -> tuple[float, float]:
    """两遍判读的一致率与 Cohen κ；两遍都只有同一个取值时 κ 没有定义，记缺失。"""
    a, b = first.reset_index(drop=True), second.reset_index(drop=True)
    agree = float((a == b).mean())
    names = sorted(set(a) | set(b))
    chance = sum(float((a == k).mean()) * float((b == k).mean()) for k in names)
    return agree, float("nan") if chance >= 1 else (agree - chance) / (1 - chance)


def row(label: str, mask: pd.Series) -> dict[str, object]:
    """一行比例：篇数、分母、比例与区间。"""
    hits, total = int(mask.sum()), len(mask)
    low, high = wilson(hits, total)
    return {"项": label, "篇数": hits, "分母": total, "比例": hits / total, "下限": low, "上限": high}


def main_rows(part: pd.DataFrame) -> list[dict[str, object]]:
    """主项的几个比例，加上最终模型那一栏。"""
    seen = part[MAIN].isin([LABELED, UNLABELED])
    return [
        row("见过带标签的", part[MAIN] == LABELED),
        row("只见过不带标签的", part[MAIN] == UNLABELED),
        row("见过（两种合计，主口径）", seen),
        row("见过，加上只有最终模型见过的", seen | (part[FINAL] == LABELED)),
        row("说不清", part[MAIN] == UNCLEAR),
        row("没见过", part[MAIN] == "没见过"),
    ]


def bounds(good: pd.DataFrame) -> pd.DataFrame:
    """拿不准的几处往两头推，看档位会不会变。"""
    seen = good[MAIN].isin([LABELED, UNLABELED])
    stated = seen & (good["见过的依据"] == STATED)
    unclear = good[MAIN] == UNCLEAR
    return pd.DataFrame(
        [
            row("最严：只算原文直接写明的", stated),
            row("主口径", seen),
            row("最宽：说不清的全算见过", seen | unclear),
            row("只看说得清的（分母去掉说不清）", seen[~unclear]),
        ]
    )


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="文献计数：学出来的部件见过被评估样品的比例")
    ap.add_argument("--table", default=TABLE)
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    table = pd.read_csv(args.table, dtype=str, keep_default_na=False)
    good = table[table[QUALIFIED] == "是"].reset_index(drop=True)
    logger.log(f"候选 {len(table)} 篇，合格 {len(good)} 篇")

    split = []
    for column in ("刊", "任务"):
        for name, part in good.groupby(column):
            split += [{"按": column, "组": name, **r} for r in main_rows(part)]
    others = [
        {"问": q, **row(str(v), good[q] == v)} for q in ("三", "四", "五") for v in good[q].value_counts().index
    ]
    same = []
    for item in ("一", "三", "四", "五"):
        agree, k = kappa(good[f"{item}_第一遍"], good[f"{item}_第二遍"])
        same.append({"项": item, "篇数": len(good), "一致率": agree, "κ": k})

    shown: dict[object, pd.DataFrame] = {
        "比例": pd.DataFrame(main_rows(good)),
        "按刊与任务": pd.DataFrame(split),
        "其余三项": pd.DataFrame(others),
        "一致率": pd.DataFrame(same),
        "上下界": bounds(good),
    }
    for name, frame in shown.items():
        logger.log(f"【{name}】\n{frame.round(4).to_string(index=False)}")
    sheets: dict[object, object] = {**shown, "逐篇": table}
    eu.write_script_workbook(__file__, sheets)
    logger.close()


if __name__ == "__main__":
    main()
