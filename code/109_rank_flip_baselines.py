"""109_rank_flip_baselines.py: 名次会不会翻——基线在 108 号同一批情节上的分数，与“确定翻了几个数据集”的判定。

为什么:
    编码器见过被评估的样品、基线没见过，这样比出来的“编码器更好”，在都没见过时还成不成立。口径在计划 9.32 写定。
方法:
    合并 SVM、合并 PLS-DA    训练集 = 108 号的源域样品 + 5 个支持样品（都没见过），或再加对侧那一半（见过同域别的样品）
    支持 SVM、支持 PLS-DA    只用 5 个支持样品；最近质心同
    划分取自 108 号 split，情节与 108 号 evaluate 逐次相同；光谱逐条做标准正态变换
选参:
    只用源域。各源域轮流作伪目标，训练池是其余源域（每类至多 200 条），每个伪目标 5 个情节；
    候选网格同 71 号，并列取靠前者。
    同一批样品跨域都测过的数据集，池与伪目标按实物样品对半分开；只有一个源域时也对半分。
    两种情形用同一组超参数。拟合是确定的，由数据、划分种子与所选超参数重现，不另存模型。
判定（--aggregate，格子齐了才算）:
    领先幅度 L = CNN 宏 F1 − 合并 SVM 宏 F1，先对留出域、再对 5 个种子取均值，配 95% t 区间。
    翻 = 平常的比法 L 的区间在 0 以上，且都没见过时 L 的区间在 0 以下。15 个里翻 4 个及以上为成立（精确二项，5%）。
    必报：用检查工具的区间（exposure_audit.Design.sample_var 加划分放大）按逐样品正确率再判一次。
输入:
    --npz：107 号整理好的光谱；--enc_dir：108 号的逐格与逐样品结果（汇总时用）
输出:
    --out_dir（缺省 04outputs/formal_seeds/109）下 score__*.csv、sample__*.csv.gz
    04outputs/109_rank_flip_baselines.xlsx（--aggregate）
运行方式:
    python code/109_rank_flip_baselines.py --npz 04outputs/formal_seeds/107_new_datasets.npz --shard 0/2
    python code/109_rank_flip_baselines.py --npz 04outputs/formal_seeds/107_new_datasets.npz --aggregate
"""

from __future__ import annotations

import argparse
import glob
import importlib
import os
import time
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

import export_utils as eu
import exposure_audit as ea

NDArray = npt.NDArray[Any]
Episode = tuple[list[NDArray], NDArray]
m74: Any = importlib.import_module("74_multi_encoder_leakage")
m83: Any = importlib.import_module("83_symmetric_exposure")
m108: Any = importlib.import_module("108_reuse_main_test")

STEM = "109_rank_flip_baselines"
OUT_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "109")
TUNE_EPS, NEED_FLIPS, NULL_RATE, NEAR_CHANCE = 5, 4, 0.05, 0.05
STREAM_SELECT, STREAM_CAP, STREAM_EP = 3, 4, 5
RIVAL = "合并SVM"
POOLED = {"合并SVM": "SVM", "合并PLS-DA": "PLS-DA"}
SUPPORT = {"支持SVM": "SVM", "支持PLS-DA": "PLS-DA"}
CENTROID = "最近质心"
METHODS = (*POOLED, *SUPPORT, CENTROID)
NONE, USUAL, OTHER, EQUAL = "都没见过", "平常的比法", "编码器只见过别的", "都见过别的"
KEYS = ["数据集", "留出域", "种子"]


def episodes(y: NDArray, classes: list[int], seed: int) -> Iterator[Episode]:
    """108 号 evaluate 用的同一串情节：逐类的支持样品行号与全部查询行号。"""
    rng = np.random.RandomState(seed)
    usable = np.isin(y, classes)
    for _ in range(m108.REPS):
        support, free = [], usable.copy()
        for c in classes:
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            support.append(idx[: m108.K])
            free[idx[: m108.K]] = False
        yield support, np.flatnonzero(free)


def tuning_tasks(data: Any, source: NDArray, key: list[int]) -> list[Any]:
    """只用源域的选参任务：池与伪目标没有共同的实物样品。"""
    domains = sorted(set(data.domain[source].tolist()))
    rng = np.random.default_rng([*key, STREAM_SELECT])
    halve = data.parts == 3 or len(domains) == 1
    in_pool = np.ones(len(source), dtype=bool)
    if halve:
        kinds = pd.Series(data.y[source]).groupby(data.group[source]).agg(lambda v: str(sorted(set(v))))
        chosen: set[str] = set()
        for _, groups in sorted(kinds.groupby(kinds).groups.items()):
            order = rng.permutation(np.sort(np.asarray(groups, dtype=str)))
            chosen |= set(order[: len(order) // 2].tolist())
        in_pool = np.isin(data.group[source].astype(str), sorted(chosen))
    tasks = []
    for i, dom in enumerate(domains):
        here = data.domain[source] == dom
        away = here if len(domains) == 1 else ~here
        pool = source[away & in_pool]
        target = source[here & ~in_pool] if halve else source[here]
        cap = np.random.default_rng([*key, STREAM_CAP, i])
        task = m83.make_task(i, data.x[pool], data.y[pool], data.x[target], data.y[target], m108.K, cap)
        if task is not None:
            tasks.append(task)
    return tasks


def choose(data: Any, source: NDArray, key: list[int]) -> dict[str, tuple[Any, float, int]]:
    """四种学习器各自的超参数：(所选, 选参宏 F1, 停在迭代上限的拟合次数)。"""
    tasks = tuning_tasks(data, source, key)
    if not tasks:
        raise RuntimeError("没有可用的选参任务")
    eps = [m83.draw_episodes(t[4], t[5], m108.K, TUNE_EPS, [*key, STREAM_EP, t[0]]) for t in tasks]
    bare = [(t[0], t[1][:0], t[2][:0], *t[3:]) for t in tasks]
    out = {}
    for name, learner in {**POOLED, **SUPPORT}.items():
        kind, grid, _ = m83.KINDS[learner]
        use = tasks if name in POOLED else bare
        out[name] = m83.select_pooled(kind, grid, use, eps, m83.SVM_MAX_ITER)
    return out


def score_half(
    train: tuple[NDArray, NDArray], half: tuple[NDArray, NDArray], name: str, param: Any, seed: int
) -> tuple[float, NDArray, int]:
    """一种方法在一半上的宏 F1 均值、逐样品正确率与截断次数。train 是不含支持样品的训练集，可为空。"""
    (x_tr, y_tr), (x, y) = train, half
    classes = [int(c) for c in np.unique(y)]
    if classes != list(range(len(classes))):
        raise ValueError("类别序号要从 0 连续排")
    f1s, right, asked, cut = [], np.zeros(len(y)), np.zeros(len(y)), 0
    for support, query in episodes(y, classes, seed):
        if name == CENTROID:
            pred = m74.nc_pred(x, classes, support, query)
        else:
            sup = np.concatenate(support)
            learner = POOLED.get(name) or SUPPORT[name]
            fit_x, fit_y = np.concatenate([x_tr, x[sup]]), np.concatenate([y_tr, y[sup]])
            pred, stopped = m83.pooled_predict(
                m83.KINDS[learner][0], param, fit_x, fit_y, x[query], len(classes), m83.SVM_MAX_ITER
            )
            cut += stopped
        f1s.append(f1_score(y[query], pred, average="macro", labels=classes, zero_division=0))
        right[query] += pred == y[query]
        asked[query] += 1
    return float(np.mean(f1s)), right / np.maximum(asked, 1), cut


def run_cell(name: str, data: Any, held: str, seed: int, out_dir: str) -> None:
    """一格：一个数据集、一个留出域、一个种子，五种方法评估后落盘。"""
    tag = f"{name}__{held}__seed{seed}".replace(" ", "").replace("/", "-")
    path = os.path.join(out_dir, f"score__{tag}.csv")
    if os.path.exists(path):
        return
    code = sorted(set(data.domain.tolist())).index(held)
    where = m108.split(data, held, np.random.default_rng([seed, 108, m108.STREAM_SPLIT, code]))
    source = np.flatnonzero(where == "S")
    params = choose(data, source, [seed, 109, code])
    rows, samples = [], []
    for half, across in (("A", "B"), ("B", "A")):
        idx = np.flatnonzero(where == half)
        there = np.flatnonzero(where == across)
        for method in METHODS:
            pools = (
                {"都没见过": source, "见过别的": np.r_[source, there]} if method in POOLED else {"都没见过": source[:0]}
            )
            param, tuned, _ = params.get(method, (None, float("nan"), 0))
            for seen, pool in pools.items():
                f1, right, cut = score_half(
                    (data.x[pool], data.y[pool]), (data.x[idx], data.y[idx]), method, param, seed
                )
                rows.append([name, held, seed, method, seen, half, f1, len(pool), str(param), tuned, cut])
                samples.append(pd.DataFrame({"行": idx, "方法": method, "见过": seen, "half": half, "score": right}))
    pd.concat(samples).to_csv(os.path.join(out_dir, f"sample__{tag}.csv.gz"), index=False)
    columns = [*KEYS, "方法", "见过", "半", "宏F1", "训练条数", "超参数", "选参宏F1", "截断次数"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


# ─────────────────────────── 汇总 ───────────────────────────
def lead_interval(by_seed: NDArray) -> tuple[float, float, float]:
    """5 个种子的均值与 95% t 区间。"""
    n = len(by_seed)
    half = float(stats.t.ppf(0.975, n - 1) * np.std(by_seed, ddof=1) / n**0.5)
    mean = float(np.mean(by_seed))
    return mean, mean - half, mean + half


def audit_interval(diff: NDArray, klass: NDArray, unit: NDArray) -> tuple[float, float, int]:
    """检查工具的区间算法，容许一个样品在部分种子里没有被评估（NaN）。返回估计、标准误与自由度。"""
    keep = ~np.isnan(diff).all(axis=0)
    diff, klass, unit = diff[:, keep], klass[keep], unit[keep]
    design = ea.Design.build(klass, unit)
    k = int(design.klass.max()) + 1
    per_seed = np.array([np.mean([np.nanmean(row[design.klass == c]) for c in range(k)]) for row in diff], dtype=float)
    var = design.sample_var(np.nanmean(diff, axis=0))
    var += float(per_seed.var(ddof=1)) * (1.0 / len(per_seed) + 1.0)
    return float(per_seed.mean()), var**0.5, design.df


def merge_domains(parts: list[tuple[float, float, int]], crossed: bool) -> tuple[float, float, float]:
    """几个留出域合成数据集层：样品跨域的按完全相关合标准误，否则按独立合；自由度取最小的。"""
    value, se, df = (np.array(v, dtype=float) for v in zip(*parts, strict=True))
    joint = float(se.mean()) if crossed else float(np.sqrt((se**2).sum()) / len(se))
    half = float(stats.t.ppf(0.975, df.min())) * joint
    mean = float(value.mean())
    return mean, mean - half, mean + half


def flipped(usual: tuple[float, float, float], none: tuple[float, float, float]) -> bool:
    """平常的比法明确领先，都没见过时明确落后。"""
    return usual[1] > 0 and none[2] < 0


def encoder_state(arm: str, half: str) -> str:
    """108 号的臂与评估半对应的情形。"""
    if arm == "R":
        return NONE
    return USUAL if arm[-1] == half else OTHER


def leads(enc: pd.DataFrame, base: pd.DataFrame, rival: str) -> pd.DataFrame:
    """逐格（数据集、留出域、种子）四种情形下 CNN 减对手的宏 F1，两半平均。"""
    e = enc.assign(情形=[encoder_state(a, h) for a, h in zip(enc["臂"], enc["半"], strict=True)])
    cnn = e.groupby([*KEYS, "情形"])["宏F1"].mean().unstack()
    b = base[base["方法"] == rival].groupby([*KEYS, "见过"])["宏F1"].mean().unstack()
    free = b["都没见过"]
    out = pd.DataFrame({s: cnn[s] - free for s in (NONE, USUAL, OTHER)})
    out[EQUAL] = cnn[OTHER] - b.get("见过别的", free)
    out["CNN都没见过"], out["对手都没见过"] = cnn[NONE], free
    return out.reset_index()


def read_samples(folder: str, pattern: str, tag: str) -> pd.DataFrame:
    """一格的逐样品正确率。"""
    return pd.read_csv(os.path.join(folder, pattern.format(tag=tag)))


def audit_leads(
    name: str, data: Any, helds: list[str], args: argparse.Namespace
) -> dict[str, tuple[float, float, float]]:
    """一个数据集在“都没见过”与“平常的比法”下，按逐样品正确率由检查工具判的领先幅度。"""
    parts: dict[str, list[tuple[float, float, int]]] = {NONE: [], USUAL: []}
    unit = np.array([f"{g}|{c}" for g, c in zip(data.group, data.y, strict=True)])
    for held in helds:
        rows = np.flatnonzero(data.domain == held)
        mats = {s: np.full((len(m108.SEEDS), len(rows)), np.nan) for s in parts}
        place = {int(r): i for i, r in enumerate(rows)}
        for j, seed in enumerate(m108.SEEDS):
            tag = f"{name}__{held}__seed{seed}".replace(" ", "").replace("/", "-")
            etag = f"{name}__{held}__main__seed{seed}".replace(" ", "").replace("/", "-")
            e = read_samples(args.enc_dir, "sample__{tag}.csv.gz", etag)
            b = read_samples(args.out_dir, "sample__{tag}.csv.gz", tag)
            rival = b[(b["方法"] == RIVAL) & (b["见过"] == "都没见过")].set_index("行")["score"]
            e = e.assign(情形=[encoder_state(a, h) for a, h in zip(e["arm"], e["half"], strict=True)])
            for state, mat in mats.items():
                mine = e[e["情形"] == state].set_index("行")["score"]
                gap = mine - rival.reindex(mine.index)
                if gap.isna().any() or len(mine) != len(rival):
                    raise RuntimeError(f"{tag} 两边的样品对不上")
                mat[j, [place[int(r)] for r in gap.index]] = gap.to_numpy()
        for state, mat in mats.items():
            parts[state].append(audit_interval(mat, data.y[rows], unit[rows]))
    return {s: merge_domains(v, data.parts == 3) for s, v in parts.items()}


def binomial_row(label: str, count: int, total: int) -> dict[str, Any]:
    """翻转个数的精确二项 p 值与 95% 区间。"""
    test = stats.binomtest(count, total, NULL_RATE, alternative="greater")
    ci = stats.binomtest(count, total).proportion_ci(0.95, method="exact")
    return {"口径": label, "数据集数": total, "翻": count, "单侧p": test.pvalue, "下限": ci.low, "上限": ci.high}


def dataset_table(cells: pd.DataFrame) -> pd.DataFrame:
    """逐数据集四种情形的领先幅度与种子区间。"""
    rows = []
    for name, s in cells.groupby("数据集", sort=False):
        row: dict[str, Any] = {"数据集": name}
        by_seed = s.groupby("种子")[[NONE, USUAL, OTHER, EQUAL]].mean()
        got = {state: lead_interval(by_seed[state].to_numpy(float)) for state in by_seed}
        for state, (mean, low, high) in got.items():
            row |= {state: mean, f"{state}下限": low, f"{state}上限": high}
        level = s.groupby("留出域")[["CNN都没见过", "对手都没见过"]].mean().mean()
        row |= {k: float(v) for k, v in level.items()}
        row["翻"] = flipped(got[USUAL], got[NONE])
        row["凭空多出的优势"] = got[USUAL][1] > 0 and got[NONE][1] <= 0 <= got[NONE][2]
        row["只见过别的就已领先"] = got[OTHER][0] > 0
        rows.append(row)
    return pd.DataFrame(rows)


def ranking(enc: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """六种方法在三种情形下的名次：逐数据集宏 F1 均值；次强对手在一半上挑、另一半上比，再对换。"""
    e = enc.assign(情形=[encoder_state(a, h) for a, h in zip(enc["臂"], enc["半"], strict=True)])
    key = ["数据集", "留出域", "种子", "半"]
    cnn = e.pivot(index=key, columns="情形", values="宏F1")
    b = base.pivot(index=key, columns=["方法", "见过"], values="宏F1")
    free = pd.DataFrame({m: b[(m, "都没见过")] for m in METHODS})
    aware = pd.DataFrame({m: b[(m, "见过别的")] if m in POOLED else b[(m, "都没见过")] for m in METHODS})
    rows = []
    for state, mine, rest in ((NONE, NONE, free), (USUAL, USUAL, free), ("都见过别的", OTHER, aware)):
        table = rest.assign(CNN=cnn[mine])
        for name, s in table.groupby(level="数据集", sort=False):
            half = s.groupby(level=["留出域", "半"]).mean().groupby(level="半").mean()
            mean = half.mean()
            rival = half.drop(columns="CNN")
            gaps = [
                float(half.loc[there, "CNN"] - half.loc[there, str(rival.loc[here].idxmax())])
                for here, there in (("A", "B"), ("B", "A"))
            ]
            order = mean.rank(ascending=False, method="min")
            rows.append(
                {"情形": state, "数据集": name, "第一": str(mean.idxmax()), "CNN名次": int(order["CNN"])}
                | {"CNN减次强(对换挑选)": float(np.mean(gaps))}
                | {k: float(v) for k, v in mean.items()}
            )
    return pd.DataFrame(rows)


def load_all(folder: str, pattern: str) -> pd.DataFrame:
    """拼起一个文件夹里的逐格表。"""
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    return pd.concat([pd.read_csv(f, dtype={"留出域": str}) for f in files], ignore_index=True)


def aggregate(sets: dict[str, Any], args: argparse.Namespace, logger: eu.Logger) -> None:
    """格子齐了才判：先主检验，再必报的检查工具，最后次要结果。"""
    helds = {n: m108.held_domains(d, m108.MIN_HALF) for n, d in sets.items()}
    want = {(n, h, s) for n in sets for h in helds[n] for s in m108.SEEDS}
    enc, base = load_all(args.enc_dir, "score__*__main__seed*.csv"), load_all(args.out_dir, "score__*.csv")
    per_cell = 2 * (2 * len(POOLED) + len(SUPPORT) + 1)
    for frame, size in ((enc, 6), (base, per_cell)):
        got = set(frame[KEYS].itertuples(index=False, name=None))
        if got != want or len(frame) != size * len(want):
            raise RuntimeError(f"格不齐：应有 {len(want)} 格，缺 {len(want - got)}，多 {len(got - want)}")
    cells = leads(enc, base, RIVAL)
    table = dataset_table(cells)
    n_class = table["数据集"].map({n: len(np.unique(d.y)) for n, d in sets.items()})
    ceiling = table[["CNN都没见过", "对手都没见过"]].max(axis=1)
    table["两边都近瞎猜"] = ceiling <= 1 / n_class + NEAR_CHANCE
    tool = {n: audit_leads(n, d, helds[n], args) for n, d in sets.items()}
    for state in (NONE, USUAL):
        for i, part in enumerate(("", "下限", "上限")):
            table[f"工具：{state}{part}"] = [tool[n][state][i] for n in table["数据集"]]
    table["工具：翻"] = [flipped(tool[n][USUAL], tool[n][NONE]) for n in table["数据集"]]
    flips, clear = int(table["翻"].sum()), ~table["两边都近瞎猜"]
    soil = table["数据集"].str.contains("土壤")
    second = dataset_table(leads(enc, base, "合并PLS-DA"))
    tests = pd.DataFrame(
        [
            binomial_row("主检验：对合并 SVM", flips, len(table)),
            binomial_row("必报：检查工具的区间", int(table["工具：翻"].sum()), len(table)),
            binomial_row("去掉两边都近瞎猜的", int(table.loc[clear, "翻"].sum()), int(clear.sum())),
            binomial_row("敏感性：去掉土壤", int(table.loc[~soil, "翻"].sum()), int((~soil).sum())),
            binomial_row("敏感性：对手换成合并 PLS-DA", int(second["翻"].sum()), len(second)),
        ]
    )
    tests["判定"] = ["成立" if flips >= NEED_FLIPS else "不成立", *[""] * (len(tests) - 1)]
    means = pd.DataFrame(
        [
            {"对手": r, "情形": s, **m108.t_row(t[s].to_numpy(float))}
            for r, t in ((RIVAL, table), ("合并PLS-DA", second))
            for s in (NONE, USUAL, OTHER, EQUAL)
        ]
    )
    ranks = ranking(enc, base)
    first = ranks.groupby(["情形", "第一"], sort=False).size().rename("个数").reset_index()
    for frame in (tests, table, means, first):
        logger.log(frame.round(4).to_string(index=False))
    tables: dict[object, object] = {"主检验": tests, "逐数据集": table, "平均领先": means, "第一名计数": first}
    tables |= {"六种方法名次": ranks, "对手换PLS-DA": second, "逐格领先": cells, "逐格宏F1": base}
    eu.write_script_workbook(__file__, tables)


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="名次会不会翻：基线与判定")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--expect_sha", default="")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--enc_dir", default=m108.OUT_DIR)
    ap.add_argument("--shard", default="0/1", help="第几份/共几份，几个进程分着跑")
    ap.add_argument("--min_half", type=int, default=m108.MIN_HALF)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(m108.SEEDS))
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = eu.get_logger(STEM)
    sha = eu.compute_sha256(args.npz)
    if args.expect_sha and sha != args.expect_sha:
        raise ValueError(f"数据的 SHA-256 与登记值不符：{sha}")
    sets = {n: d for n, d in m108.load(args.npz).items() if len(m108.held_domains(d, args.min_half)) >= 2}
    logger.log(f"数据 SHA-256 {sha}；{len(sets)} 个数据集：{'、'.join(sets)}")
    if args.aggregate:
        aggregate(sets, args, logger)
        logger.close()
        return
    warnings.filterwarnings("ignore", category=UserWarning)
    jobs = [(n, h, s) for s in args.seeds for n, d in sets.items() for h in m108.held_domains(d, args.min_half)]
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
