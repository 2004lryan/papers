"""112_tuned_encoder_recheck.py: CNN 也在源域上选一次参，名次翻转还在不在。

为什么:
    109 号里合并 SVM 在源域上选过参数，CNN 沿用旧配方。都没见过时 CNN 落后，可能只是因为没有选参。
    口径在计划 9.32 次要结果 6 与 9.38 写定；只查翻了的数据集，先查落后最少的三个。
设计:
    候选    学习率 0.0003、0.001、0.003 × 情节数 250、500、1000、2000。同一学习率训练到 2000，途中四处各留一份。
    选参    伪目标与选参情节取自 109 号（与合并 SVM 逐个相同），只用源域；取宏 F1 均值最高者，并列取候选序列里靠前者。
            每个留出域、每个种子各选一组；R、H_A、H_B 三臂用同一组参数重训。
    评估    划分、种子、评估情节与 108 号相同；合并 SVM 的分数直接用 109 号的。
判定（--aggregate，格子齐了才算）:
    L = CNN 宏 F1 − 合并 SVM 宏 F1，区间算法同 109 号。还翻、优势消失不再反号、被扳回来、平常的比法也不再领先，
    四选一，见 verdict。检查工具的区间照同一张表再判一遍。没选参的结果并排给出，不替换。
输入:
    --npz：107 号整理好的光谱；--base_dir：109 号的逐格与逐样品结果；--plain_dir：108 号的（汇总时用）
输出:
    --out_dir（缺省 04outputs/formal_seeds/112）下 score__*.csv、sample__*.csv.gz、tune__*.csv（12 种组合的选参分数）
    07checkpoints/112_*；04outputs/112_tuned_encoder_recheck.xlsx（--aggregate）
运行方式:
    python code/112_tuned_encoder_recheck.py --npz 04outputs/formal_seeds/107_new_datasets.npz --sets 奥地利土壤 汽油 奶样 --shard 0/2
    python code/112_tuned_encoder_recheck.py --npz 04outputs/formal_seeds/107_new_datasets.npz --sets 奥地利土壤 汽油 奶样 --aggregate
"""

from __future__ import annotations

import argparse
import copy
import importlib
import os
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import nn

import crossdataset_lib as cdl
import encoders as enc_lib
import export_utils as eu
from protonet import proto_loss

NDArray = npt.NDArray[Any]
Interval = tuple[float, float, float]
m109: Any = importlib.import_module("109_rank_flip_baselines")
m83: Any = m109.m83
m108: Any = m109.m108

STEM = "112_tuned_encoder_recheck"
OUT_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "112")
RATES, STOPS = (3e-4, 1e-3, 3e-3), (250, 500, 1000, 2000)
GRID = tuple((rate, stop) for rate in RATES for stop in STOPS)
FIRST_SETS = ("奥地利土壤", "汽油", "奶样")
STILL, GONE, BACK, NO_LEAD = "还翻", "优势消失，不再反号", "被扳回来", "平常的比法也不再领先"


def train_path(
    x: NDArray, y: NDArray, device: torch.device, rate: float, stops: tuple[int, ...], seed: int
) -> dict[int, nn.Module]:
    """照 crossdataset_lib.meta_train 训练，只多一个学习率，在 stops 各处留一份编码器。"""
    eu.set_random_seed(seed)
    enc = enc_lib.build_encoder("cnn", x.shape[1], 64).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=rate)
    sampler = cdl.ArrSampler(x, y, 5, 10)
    enc.train()
    kept: dict[int, nn.Module] = {}
    for step in range(1, max(stops) + 1):
        sup_x, sup_y, qry_x, qry_y, n_way = sampler.sample()
        opt.zero_grad()
        loss, _ = proto_loss(enc, sup_x, sup_y, qry_x, qry_y, n_way, device)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        if step in stops:
            kept[step] = copy.deepcopy(enc)
    return kept


def score_task(
    enc: nn.Module, x: NDArray, y: NDArray, n_cls: int, eps: list[Any], device: torch.device
) -> list[float]:
    """一个伪目标上各选参情节的宏 F1；原型的算法同 108 号 evaluate。"""
    enc.eval()
    with torch.no_grad():
        feat = enc(torch.from_numpy(x).float().to(device)).cpu().numpy()
    out = []
    for support, query in eps:
        centre = np.stack([feat[s].mean(0) for s in support])
        centre /= np.linalg.norm(centre, axis=1, keepdims=True) + 1e-8
        out.append(float(m83.macro_f1(y[query], (feat[query] @ centre.T).argmax(1), n_cls)))
    return out


def best_of(table: dict[tuple[float, int], list[float]]) -> tuple[float, int]:
    """宏 F1 均值最高的组合，并列取候选序列里靠前者。"""
    return max(GRID, key=lambda g: (round(float(np.mean(table[g])), 12), -GRID.index(g)))


def tune(data: Any, source: NDArray, key: list[int], seed: int, device: torch.device) -> pd.DataFrame:
    """12 种组合在每个伪目标、每个选参情节上的宏 F1。"""
    rows = []
    for idx, x_pool, y_pool, x_t, y_t, n_cls in m109.tuning_tasks(data, source, key):
        eps = m83.draw_episodes(y_t, n_cls, m108.K, m109.TUNE_EPS, [*key, m109.STREAM_EP, idx])
        for rate in RATES:
            for stop, enc in train_path(x_pool, y_pool, device, rate, STOPS, seed).items():
                for j, f1 in enumerate(score_task(enc, x_t, y_t, n_cls, eps, device)):
                    rows.append({"学习率": rate, "情节数": stop, "伪目标": idx, "选参情节": j, "宏F1": f1})
    if not rows:
        raise RuntimeError("没有可用的选参任务")
    return pd.DataFrame(rows)


def run_cell(name: str, data: Any, held: str, seed: int, args: argparse.Namespace, device: torch.device) -> None:
    """一格：一个数据集、一个留出域、一个种子，选参后重训三臂并评估。"""
    tag = f"{name}__{held}__main__seed{seed}".replace(" ", "").replace("/", "-")
    path = os.path.join(args.out_dir, f"score__{tag}.csv")
    if os.path.exists(path):
        return
    code = sorted(set(data.domain.tolist())).index(held)
    where = m108.split(data, held, np.random.default_rng([seed, 108, m108.STREAM_SPLIT, code]))
    source = np.flatnonzero(where == "S")
    tuned = tune(data, source, [seed, 109, code], seed, device)
    tuned.to_csv(os.path.join(args.out_dir, f"tune__{tag}.csv"), index=False)
    by_param = tuned.set_index(["学习率", "情节数"])["宏F1"]
    rate, stop = best_of({g: by_param.loc[g].tolist() for g in GRID})
    classes = [int(c) for c in np.unique(data.y)]
    rows, samples = [], []
    for arm in m108.ARMS["main"]:
        pool = source if arm == "R" else np.concatenate([source, np.flatnonzero(where == arm[-1])])
        enc = train_path(data.x[pool], data.y[pool], device, rate, (stop,), seed)[stop]
        for half in ("A", "B"):
            idx = np.flatnonzero(where == half)
            f1, right = m108.evaluate(enc, data.x[idx], data.y[idx], classes, device, seed)
            rows.append([name, held, seed, arm, half, f1, len(pool), len(idx), rate, stop])
            samples.append(pd.DataFrame({"行": idx, "arm": arm, "half": half, "score": right}))
        card = {
            "stage": args.stage,
            "training_hardware": device.type,
            "deterministic_guarantee": "full" if device.type == "cuda" else "partial",
            "arch": f"cnn, in_dim={data.x.shape[1]}, feat_dim=64",
            "dataset": f"{name} 留出 {held}",
            "arm": arm,
            "seed": seed,
            "learning_rate": rate,
            "episodes": stop,
            "n_train": len(pool),
        }
        eu.save_checkpoint(enc, f"112_{tag}_{arm}", card)
    pd.concat(samples).to_csv(os.path.join(args.out_dir, f"sample__{tag}.csv.gz"), index=False)
    columns = ["数据集", "留出域", "种子", "臂", "半", "宏F1", "训练条数", "评估条数", "学习率", "情节数"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def verdict(usual: Interval, none: Interval) -> str:
    """计划 9.38 的四种结果；区间依次是均值、下限、上限。"""
    if none[1] > 0:
        return BACK
    if none[2] >= 0:
        return GONE
    return STILL if usual[1] > 0 else NO_LEAD


def judge(cells: pd.DataFrame, tool: dict[str, Any], label: str) -> pd.DataFrame:
    """一套编码器的逐数据集领先幅度，种子区间与检查工具各判一次。"""
    rows = []
    for row in m109.dataset_table(cells).to_dict("records"):
        got = {s: (row[s], row[f"{s}下限"], row[f"{s}上限"]) for s in (m109.USUAL, m109.NONE)}
        mine = tool[row["数据集"]]
        out = {"编码器": label, "数据集": row["数据集"], "判为": verdict(got[m109.USUAL], got[m109.NONE])}
        out["工具判为"] = verdict(mine[m109.USUAL], mine[m109.NONE])
        for s in (m109.USUAL, m109.NONE):
            out |= {f"工具：{s}{part}": mine[s][i] for i, part in enumerate(("", "下限", "上限"))}
        rows.append(out | {k: v for k, v in row.items() if k not in ("数据集", "翻")})
    return pd.DataFrame(rows)


def overall(both: pd.DataFrame) -> pd.DataFrame:
    """各数据集等权的平均领先幅度与 95% t 区间，选参前后并排；计划 9.41 第 5 条，只描述。"""
    rows = []
    for label, part in both.groupby("编码器", sort=False):
        for state in (m109.USUAL, m109.NONE):
            row = m108.t_row(part[state].to_numpy(dtype=float))
            head = {"编码器": label, "情形": state, "数据集数": len(part)}
            rows.append(head | {k: row[k] for k in ("均值", "下限", "上限")})
    return pd.DataFrame(rows)


def aggregate(sets: dict[str, Any], args: argparse.Namespace, logger: eu.Logger) -> None:
    """要查的几个数据集格子齐了才判。"""
    helds = {n: m108.held_domains(d, m108.MIN_HALF) for n, d in sets.items()}
    want = {(n, h, s) for n in sets for h in helds[n] for s in m108.SEEDS}
    tuned = m109.load_all(args.out_dir, "score__*__main__seed*.csv")
    plain = m109.load_all(args.plain_dir, "score__*__main__seed*.csv")
    base = m109.load_all(args.base_dir, "score__*.csv")
    tuned, plain, base = (f[f["数据集"].isin(list(sets))] for f in (tuned, plain, base))
    for frame in (tuned, plain, base):
        got = set(frame[m109.KEYS].itertuples(index=False, name=None))
        if got != want:
            raise RuntimeError(f"格不齐：应有 {len(want)} 格，缺 {len(want - got)}，多 {len(got - want)}")
    tables, effects = [], []
    for label, frame, folder in (("选参后", tuned, args.out_dir), ("没选参", plain, args.plain_dir)):
        where = argparse.Namespace(enc_dir=folder, out_dir=args.base_dir)
        tool = {n: m109.audit_leads(n, d, helds[n], where) for n, d in sets.items()}
        tables.append(judge(m109.leads(frame, base, m109.RIVAL), tool, label))
        mean = m108.effects(frame).groupby("数据集", sort=False)[["U", "G", "R宏F1"]].mean()
        effects.append(mean.assign(编码器=label).reset_index())
    both, effect = pd.concat(tables, ignore_index=True), pd.concat(effects, ignore_index=True)
    count = pd.DataFrame(
        [
            {"编码器": k, "数据集数": len(s), "还翻": int((s["判为"] == STILL).sum())}
            | {"工具还翻": int((s["工具判为"] == STILL).sum())}
            for k, s in both.groupby("编码器", sort=False)
        ]
    )
    chosen = tuned[(tuned["臂"] == "R") & (tuned["半"] == "A")]
    picks = chosen.groupby(["数据集", "学习率", "情节数"]).size().rename("次数").reset_index()
    means = overall(both)
    for table in (count, both, means, effect, picks):
        logger.log(table.round(4).to_string(index=False))
    out: dict[object, object] = {"计数": count, "逐数据集": both, "平均领先": means, "U与G": effect}
    eu.write_script_workbook(__file__, out | {"选中的参数": picks, "逐格宏F1": tuned})


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="CNN 选参后名次翻转还在不在")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--expect_sha", default="")
    ap.add_argument("--sets", nargs="+", default=list(FIRST_SETS))
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--base_dir", default=m109.OUT_DIR)
    ap.add_argument("--plain_dir", default=m108.OUT_DIR)
    ap.add_argument("--shard", default="0/1", help="第几份/共几份，几个进程分着跑")
    ap.add_argument("--stage", choices=("formal", "pilot"), default="formal")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = eu.get_logger(STEM)
    sha = eu.compute_sha256(args.npz)
    if args.expect_sha and sha != args.expect_sha:
        raise ValueError(f"数据的 SHA-256 与登记值不符：{sha}")
    every = m108.load(args.npz)
    sets = {n: every[n] for n in args.sets}
    if args.aggregate:
        aggregate(sets, args, logger)
        logger.close()
        return
    device = eu.get_device(args.device)
    if args.stage == "formal" and device.type != "cuda":
        raise RuntimeError("正式结果只在显卡上跑")
    jobs = [(n, h, s) for n, d in sets.items() for s in m108.SEEDS for h in m108.held_domains(d, m108.MIN_HALF)]
    part, total = (int(v) for v in args.shard.split("/"))
    for i, (name, held, seed) in enumerate(jobs):
        if i % total != part:
            continue
        start = time.time()
        run_cell(name, sets[name], held, seed, args, device)
        logger.log(f"{i + 1}/{len(jobs)} {name} 留出 {held} 种子 {seed} 用时 {time.time() - start:.1f} 秒")
    logger.close()


if __name__ == "__main__":
    main()
