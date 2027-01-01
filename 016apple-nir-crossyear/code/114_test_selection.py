"""114_test_selection.py: 在被评估样品上挑预处理与超参数，报出的分数抬高多少。

为什么:
    近三年三本刊合格的 34 篇里有 18 篇看着测试成绩挑预处理、超参数或方法，又把同一成绩当最终成绩报。
    代价有多大，此前没有在新数据集上量过。口径在计划 9.44 写定。
设计:
    留出域   与 108 号同一划分对半成 A、B；再从 A 每类取 3 条、B 每类取 2 条作支持样品（按实物样品取，
             取中的样品退出评估），每个种子抽一次
    候选     一种预处理加一组超参数。每个候选只在“源域 + 支持样品”上拟合一次，同一个模型同时给 A、B 打分，
             所以几种挑法的训练数据逐条相同，只差在看哪批样品的分数挑
    挑法     直接在被评估样品上挑；用同域另一半挑；只用源域挑（各源域轮流作伪目标，每个伪目标抽一次支持样品）
    主量     V = 直接挑 − 用另一半挑，两半对换平均。它不会小于 0，所以与事先定的界 0.02 比，不与 0 比
网格:
    大网格   8 种预处理 × 超参数：PLS-DA 64 个候选，SVM 128 个
    小网格   只挑预处理，8 个候选，每种预处理的超参数先按源域定好
检验（--aggregate，格子齐了才算）:
    主检验   PLS-DA、大网格：先对种子、再对留出域取均值，每个数据集一个 V，双侧单样本 t 检验
    次要     其余三种（SVM 大网格、两个小网格），Holm 校正
    拟合是确定的，由数据、划分种子与候选重现，不另存模型。
输入:
    --npz：107 号整理好的光谱（未做标准正态变换的原谱）
输出:
    --out_dir（缺省 04outputs/formal_seeds/114）下 grid__*.csv：逐候选在 A、B、源域上的宏 F1
    04outputs/114_test_selection.xlsx（--aggregate）
运行方式:
    python code/114_test_selection.py --npz 04outputs/formal_seeds/107_new_datasets.npz --shard 0/2
    python code/114_test_selection.py --npz 04outputs/formal_seeds/107_new_datasets.npz --aggregate
"""

from __future__ import annotations

import argparse
import glob
import importlib
import os
import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter
from statsmodels.stats.multitest import multipletests

import crossdataset_lib as cdl
import export_utils as eu

NDArray = npt.NDArray[Any]
m83: Any = importlib.import_module("83_symmetric_exposure")
m108: Any = importlib.import_module("108_reuse_main_test")
m109: Any = importlib.import_module("109_rank_flip_baselines")

STEM = "114_test_selection"
OUT_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "114")
MARGIN, WINDOW, ORDER = 0.02, 15, 2
QUOTA = {"A": 3, "B": 2}
STREAM_SUPPORT = 6
PREPS: dict[str, tuple[str, int]] = {
    "不处理": ("", 0),
    "SNV": ("snv", 0),
    "MSC": ("msc", 0),
    "平滑": ("sg", 0),
    "一阶导数": ("sg", 1),
    "二阶导数": ("sg", 2),
    "SNV+一阶导数": ("snv+sg", 1),
    "SNV+二阶导数": ("snv+sg", 2),
}
PLS_GRID: tuple[Any, ...] = (1, 2, 3, 5, 8, 12, 16, 24)
SVM_GRID: tuple[Any, ...] = (
    *(("linear", c) for c in (0.1, 1.0, 10.0, 100.0)),
    *(("rbf", c, g) for c in (1.0, 10.0, 100.0, 1000.0) for g in (0.1, 1.0, 10.0)),
)
LEARNERS: dict[str, tuple[str, tuple[Any, ...]]] = {"PLS-DA": ("pls", PLS_GRID), "SVM": ("svm", SVM_GRID)}
BIG, SMALL = "大网格", "小网格"
MAIN = ("PLS-DA", BIG)
KEYS = ["数据集", "留出域", "种子"]
PICKS = ["直接挑", "另一半挑", "源域挑"]
EFFECTS = ["V", "直接挑减源域挑", "另一半挑减源域挑"]


def load_raw(path: str) -> dict[str, Any]:
    """108 号的数据集，光谱换回没有做过标准正态变换的原谱。"""
    sets = m108.load(path)
    with np.load(path) as z:
        return {n: d._replace(x=z[f"{n}|x"].astype(float)) for n, d in sets.items()}


def preprocess(name: str, x: NDArray, reference: NDArray) -> NDArray:
    """八种预处理之一；reference 是训练集的平均谱，只有多元散射校正用到。"""
    kind, deriv = PREPS[name]
    if kind == "msc":
        centred = reference - reference.mean()
        slope = (x - x.mean(1, keepdims=True)) @ centred / float(centred @ centred)
        slope = np.where(np.abs(slope) < 1e-12, 1.0, slope)[:, None]
        out: NDArray = (x - x.mean(1, keepdims=True)) / slope + reference.mean()
        return out
    if kind.startswith("snv"):
        x = np.asarray(cdl.snv(x))
    if kind.endswith("sg"):
        x = np.asarray(savgol_filter(x, WINDOW, ORDER, deriv=deriv, axis=1))
    return x


def take_support(data: Any, where: NDArray, rng: np.random.Generator) -> tuple[NDArray, dict[str, NDArray]]:
    """支持样品的行号，与 A、B 两半里剩下来评估的行号；支持样品所属的实物样品整个退出评估。"""
    support: list[int] = []
    left: dict[str, NDArray] = {}
    for half, quota in QUOTA.items():
        rows = np.flatnonzero(where == half)
        need = {int(c): quota for c in np.unique(data.y)}
        used: set[str] = set()
        for group in rng.permutation(np.unique(data.group[rows].astype(str))):
            mine = [int(r) for r in rows if str(data.group[r]) == group]
            wanted = [r for r in mine if need[int(data.y[r])] > 0]
            if not wanted:
                continue
            used.add(str(group))
            for r in wanted:
                if need[int(data.y[r])] > 0:
                    need[int(data.y[r])] -= 1
                    support.append(r)
            if not any(need.values()):
                break
        if any(need.values()):
            raise RuntimeError(f"{half} 半的支持样品不够")
        left[half] = np.array([r for r in rows if str(data.group[r]) not in used])
    return np.array(support), left


def score_grid(
    train: tuple[NDArray, NDArray], tests: list[tuple[NDArray, NDArray]], n_cls: int
) -> dict[tuple[str, str, str], tuple[list[float], int]]:
    """全部候选各拟合一次，返回每个候选在各测试集上的宏 F1 与是否停在迭代上限。"""
    (x_tr, y_tr), reference = train, train[0].mean(0)
    cuts = np.cumsum([len(y) for _, y in tests])[:-1]
    out = {}
    for prep in PREPS:
        fit_x = preprocess(prep, x_tr, reference)
        ask_x = np.concatenate([preprocess(prep, x, reference) for x, _ in tests])
        for learner, (kind, grid) in LEARNERS.items():
            for param in grid:
                pred, cut = m83.pooled_predict(kind, param, fit_x, y_tr, ask_x, n_cls, m83.SVM_MAX_ITER)
                parts = np.split(pred, cuts)
                f1s = [float(m83.macro_f1(y, p, n_cls)) for (_, y), p in zip(tests, parts, strict=True)]
                out[(learner, prep, str(param))] = (f1s, int(cut))
    return out


def source_scores(data: Any, source: NDArray, key: list[int]) -> dict[tuple[str, str, str], float]:
    """只用源域：各候选在全部伪目标上的宏 F1 均值。"""
    got: list[dict[tuple[str, str, str], tuple[list[float], int]]] = []
    for idx, x_pool, y_pool, x_t, y_t, n_cls in m109.tuning_tasks(data, source, key):
        sup, query = m83.draw_episodes(y_t, n_cls, m108.K, 1, [*key, m109.STREAM_EP, idx])[0]
        rows = np.concatenate(sup)
        train = (np.concatenate([x_pool, x_t[rows]]), np.concatenate([y_pool, y_t[rows]]))
        got.append(score_grid(train, [(x_t[query], y_t[query])], n_cls))
    if not got:
        raise RuntimeError("没有可用的选参任务")
    return {c: float(np.mean([g[c][0][0] for g in got])) for c in got[0]}


def run_cell(name: str, data: Any, held: str, seed: int, out_dir: str) -> None:
    """一格：一个数据集、一个留出域、一个种子，全部候选评分后落盘。"""
    tag = f"{name}__{held}__seed{seed}".replace(" ", "").replace("/", "-")
    path = os.path.join(out_dir, f"grid__{tag}.csv")
    if os.path.exists(path):
        return
    code = sorted(set(data.domain.tolist())).index(held)
    where = m108.split(data, held, np.random.default_rng([seed, 108, m108.STREAM_SPLIT, code]))
    support, left = take_support(data, where, np.random.default_rng([seed, 114, STREAM_SUPPORT, code]))
    source = np.flatnonzero(where == "S")
    train = np.concatenate([source, support])
    halves = [(data.x[left[h]], data.y[left[h]]) for h in ("A", "B")]
    n_cls = len(np.unique(data.y))
    scored = score_grid((data.x[train], data.y[train]), halves, n_cls)
    from_source = source_scores(data, source, [seed, 114, code])
    rows = [[name, held, seed, *c, *f1s, from_source[c], cut] for c, (f1s, cut) in scored.items()]
    columns = [*KEYS, "学习器", "预处理", "超参数", "A宏F1", "B宏F1", "源域宏F1", "截断"]
    sizes = {"训练条数": len(train), "A条数": len(left["A"]), "B条数": len(left["B"])}
    pd.DataFrame(rows, columns=columns).assign(**sizes).to_csv(path, index=False)


# ─────────────────────────── 汇总 ───────────────────────────
def first_best(values: pd.Series) -> int:
    """最高分的位置，并列取候选次序靠前者。"""
    return int(np.argmax(np.round(values.to_numpy(float), 12)))


def small_grid(cell: pd.DataFrame) -> pd.DataFrame:
    """每种预处理只留源域上最好的那组超参数。"""
    parts = [g.iloc[[first_best(g["源域宏F1"])]] for _, g in cell.groupby("预处理", sort=False)]
    return pd.concat(parts, ignore_index=True)


def pick(cell: pd.DataFrame) -> dict[str, float]:
    """一格一个网格里三种挑法报出的分数，两半对换平均。"""
    a, b = cell["A宏F1"].to_numpy(float), cell["B宏F1"].to_numpy(float)
    on_a, on_b = first_best(cell["A宏F1"]), first_best(cell["B宏F1"])
    on_source = first_best(cell["源域宏F1"])
    out = {"直接挑": (a[on_a] + b[on_b]) / 2, "另一半挑": (a[on_b] + b[on_a]) / 2}
    out["源域挑"] = (a[on_source] + b[on_source]) / 2
    out |= {"V": out["直接挑"] - out["另一半挑"], "直接挑减源域挑": out["直接挑"] - out["源域挑"]}
    out["另一半挑减源域挑"] = out["另一半挑"] - out["源域挑"]
    return {k: float(v) for k, v in out.items()}


def verdict(low: float, high: float, p: float) -> str:
    """9.44 第四段的三种结果；次要检验传校正后的 p。"""
    if p >= m108.ALPHA:
        return "分不出"
    return "大" if (low + high) / 2 > MARGIN else "小"


def test_table(per_set: pd.DataFrame) -> pd.DataFrame:
    """主检验与三个次要检验：V 与 0.02 比。"""
    rows = []
    for (learner, grid), s in per_set.groupby(["学习器", "网格"], sort=False):
        v = s["V"].to_numpy(float)
        row = {"学习器": learner, "网格": grid, "主次": "主检验" if (learner, grid) == MAIN else "次要"}
        row |= {"数据集数": len(v), **m108.t_row(v), "中位数": float(np.median(v))}
        row |= {"最小": float(v.min()), "最大": float(v.max()), "超过0.02的数据集": int((v > MARGIN).sum())}
        rows.append(row | {"p": float(stats.ttest_1samp(v, MARGIN).pvalue)})
    out = pd.DataFrame(rows)
    other = out["主次"] == "次要"
    out["校正后p"] = out["p"]
    out.loc[other, "校正后p"] = multipletests(out.loc[other, "p"], method="holm")[1]
    out["判为"] = [verdict(*r) for r in out[["下限", "上限", "校正后p"]].itertuples(index=False, name=None)]
    return out


def aggregate(sets: dict[str, Any], args: argparse.Namespace, logger: eu.Logger) -> None:
    """格子齐了才判。"""
    files = sorted(glob.glob(os.path.join(args.out_dir, "grid__*.csv")))
    grid = pd.concat([pd.read_csv(f, dtype={"留出域": str}) for f in files], ignore_index=True)
    want = {(n, h, s) for n, d in sets.items() for h in m108.held_domains(d, m108.MIN_HALF) for s in m108.SEEDS}
    got = set(grid[KEYS].itertuples(index=False, name=None))
    size = len(PREPS) * sum(len(g) for _, g in LEARNERS.values())
    if got != want or len(grid) != size * len(want):
        raise RuntimeError(f"格不齐：应有 {len(want)} 格，缺 {len(want - got)}，多 {len(got - want)}")
    rows, chosen = [], []
    for (*key, learner), cell in grid.groupby([*KEYS, "学习器"], sort=False):
        for label, frame in ((BIG, cell.reset_index(drop=True)), (SMALL, small_grid(cell))):
            base = dict(zip(KEYS, key, strict=True)) | {"学习器": learner, "网格": label}
            rows.append(base | pick(frame) | {"每半条数": float(frame[["A条数", "B条数"]].iloc[0].mean())})
            for half in ("A", "B"):
                best = frame.iloc[first_best(frame[f"{half}宏F1"])]
                chosen.append(base | {"半": half, "预处理": best["预处理"], "超参数": best["超参数"]})
    cells = pd.DataFrame(rows)
    keep = [*PICKS, *EFFECTS, "每半条数"]
    domain = cells.groupby(["学习器", "网格", "数据集", "留出域"], sort=False)[keep].mean().reset_index()
    per_set = domain.groupby(["学习器", "网格", "数据集"], sort=False)[keep].mean().reset_index()
    tests = test_table(per_set)
    side = pd.DataFrame(
        [
            {"学习器": k[0], "网格": k[1], "量": c, **m108.t_row(s[c].to_numpy(float))}
            for k, s in per_set.groupby(["学习器", "网格"], sort=False)
            for c in EFFECTS[1:]
        ]
    )
    size_link = pd.DataFrame(
        [
            {"学习器": k[0], "网格": k[1], "秩相关": float(stats.spearmanr(s["V"], s["每半条数"]).statistic)}
            for k, s in domain.groupby(["学习器", "网格"], sort=False)
        ]
    )
    hits = pd.DataFrame(chosen).groupby(["学习器", "网格", "预处理"], sort=False).size()
    counts = hits.rename("挑中次数").reset_index()
    cut = grid.groupby("学习器")["截断"].sum().reset_index()
    for table in (tests, per_set, side, size_link, counts, cut):
        logger.log(table.round(4).to_string(index=False))
    tables: dict[object, object] = {"检验": tests, "逐数据集": per_set, "逐留出域": domain, "另外两个差": side}
    tables |= {"与样品数": size_link, "挑中的预处理": counts, "停在迭代上限": cut, "逐格": cells}
    eu.write_script_workbook(__file__, tables)


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="在被评估样品上挑预处理与超参数抬高多少")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--expect_sha", default="")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--shard", default="0/1", help="第几份/共几份，几个进程分着跑")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(m108.SEEDS))
    ap.add_argument("--first_only", action="store_true", help="计时用：每个数据集只跑第一个留出域")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = eu.get_logger(STEM)
    sha = eu.compute_sha256(args.npz)
    if args.expect_sha and sha != args.expect_sha:
        raise ValueError(f"数据的 SHA-256 与登记值不符：{sha}")
    sets = {n: d for n, d in load_raw(args.npz).items() if len(m108.held_domains(d, m108.MIN_HALF)) >= 2}
    logger.log(f"数据 SHA-256 {sha}；{len(sets)} 个数据集：{'、'.join(sets)}")
    if args.aggregate:
        aggregate(sets, args, logger)
        logger.close()
        return
    warnings.filterwarnings("ignore")
    stop = 1 if args.first_only else None
    jobs = [(n, h, s) for s in args.seeds for n, d in sets.items() for h in m108.held_domains(d, m108.MIN_HALF)[:stop]]
    part, total = (int(v) for v in args.shard.split("/"))
    for i, (name, held, seed) in enumerate(jobs):
        if i % total != part:
            continue
        start = time.time()
        run_cell(name, sets[name], held, seed, args.out_dir)
        logger.log(f"{i + 1}/{len(jobs)} {name} 留出 {held} 种子 {seed} 用时 {time.time() - start:.1f} 秒")
    logger.close()


if __name__ == "__main__":
    main()
