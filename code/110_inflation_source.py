"""110_inflation_source.py: 重复使用的虚高由什么决定——每个样品被训练的遍数，还是样品少本身。

为什么:
    每个情节每类抽 15 条，训练 T 个情节、训练池每类 m 个样品时，每个样品平均被用 15T/m 遍。108 号里 T 固定，
    样品越少遍数越多，两件事绑在一起。口径在计划 9.33 写定。
设计:
    5 个数据集各 2 个留出域。留出域两半固定为每类 14 个，各档相同；只改源域样品数来凑每类 m 个，小档含在大档里。
    每档训练 H_A、H_B 两个编码器到 2000 个情节，途中在 125、250、500、1000、2000 处各评估一次。
    配方没有学习率变化，途中的编码器就等于只训练到那里的编码器。
看哪几个数（先对留出域取均值，5 个种子配 t 区间）:
    P  = U(19, 2000) − U(19, 2000/k)      样品数不变，遍数的作用；k 是最大档与 19 的倍数
    P′ = U(最大档, 2000) − U(最大档, 125)  同上，在样品多的一头看
    Q  = U(19, 2000/k) − U(最大档, 2000)   遍数相同，样品少本身的作用；P + Q 等于情节数固定时的总差
    P 或 P′ 的 97.5% 区间在 0 以上：遍数有作用；Q 的 95% 区间在 0 以上：样品少本身有作用。
    5 个数据集里至少 4 个标签相同才写“分清了”。
输入:
    --npz：107 号整理好的光谱
输出:
    --out_dir（缺省 04outputs/formal_seeds/110）下 score__*.csv；07checkpoints/110_*（一组 10 个编码器存一份）
    04outputs/110_inflation_source.xlsx（--aggregate）
运行方式:
    python code/110_inflation_source.py --npz 04outputs/formal_seeds/107_new_datasets.npz --shard 0/2
    python code/110_inflation_source.py --npz 04outputs/formal_seeds/107_new_datasets.npz --aggregate
"""

from __future__ import annotations

import argparse
import copy
import glob
import importlib
import os
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from scipy import stats
from torch import nn

import crossdataset_lib as cdl
import encoders as enc_lib
import export_utils as eu
from protonet import proto_loss

NDArray = npt.NDArray[Any]
m108: Any = importlib.import_module("108_reuse_main_test")

STEM = "110_inflation_source"
OUT_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "110")
HALF, SMALL = 14, 19
STOPS = (125, 250, 500, 1000, 2000)
PLAN: dict[str, tuple[tuple[str, str], tuple[int, ...]]] = {
    "松树": (("2023", "2024"), (19, 38)),
    "奶样": (("ShiJie", "RuTai"), (19, 76)),
    "奥地利土壤": (("2020", "2022"), (19, 76, 304)),
    "木薯": (("2019", "2021"), (19, 76, 304)),
    "土壤中红外": (("AFSIS1.SSL", "ICRAF.ISRIC"), (19, 76, 304)),
}
STREAM_PICK = 6
NEED_SAME = 4


class Stack(nn.Module):
    """一组里 10 个编码器放在一起存盘，键是“臂_情节数”。"""

    def __init__(self, parts: dict[str, nn.Module]) -> None:
        super().__init__()
        self.parts = nn.ModuleDict(parts)


def train_stops(
    x: NDArray, y: NDArray, device: torch.device, stops: tuple[int, ...], seed: int
) -> dict[int, nn.Module]:
    """照 crossdataset_lib.meta_train 训练，在 stops 各处留一份编码器。"""
    eu.set_random_seed(seed)
    enc = enc_lib.build_encoder("cnn", x.shape[1], 64).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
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


def pick(y: NDArray, where: NDArray, rng: np.random.Generator) -> tuple[dict[str, NDArray], list[NDArray]]:
    """两半各取每类 14 个；源域逐类排好次序，取前几个就是一档，小档含在大档里。"""
    halves = {}
    for side in ("A", "B"):
        rows = [rng.permutation(np.flatnonzero((where == side) & (y == c)))[:HALF] for c in np.unique(y)]
        halves[side] = np.sort(np.concatenate(rows))
    order = [rng.permutation(np.flatnonzero((where == "S") & (y == c))) for c in np.unique(y)]
    return halves, order


def run_group(name: str, data: Any, held: str, m: int, seed: int, args: argparse.Namespace, device: Any) -> None:
    """一组：一个留出域、一档样品数、一个种子，训练两个编码器并在五处评估。"""
    tag = f"{name}__{held}__m{m}__seed{seed}"
    path = os.path.join(args.out_dir, f"score__{tag}.csv")
    if os.path.exists(path):
        return
    code = sorted(set(data.domain.tolist())).index(held)
    where = m108.split(data, held, np.random.default_rng([seed, 108, m108.STREAM_SPLIT, code]))
    halves, order = pick(data.y, where, np.random.default_rng([seed, 110, STREAM_PICK, code]))
    if min(len(o) for o in order) < m - HALF or any(len(v) != HALF * len(order) for v in halves.values()):
        raise RuntimeError(f"{tag} 样品不够")
    source = np.concatenate([o[: m - HALF] for o in order])
    classes = [int(c) for c in np.unique(data.y)]
    rows, kept = [], {}
    for arm in ("A", "B"):
        pool = np.concatenate([source, halves[arm]])
        for stop, enc in train_stops(data.x[pool], data.y[pool], device, STOPS, seed).items():
            for half, idx in halves.items():
                f1, _ = m108.evaluate(enc, data.x[idx], data.y[idx], classes, device, seed)
                rows.append([name, held, seed, m, stop, 15 * stop / m, f"H_{arm}", half, f1])
            kept[f"{arm}_{stop}"] = enc
    card = {
        "stage": args.stage,
        "training_hardware": device.type,
        "deterministic_guarantee": "full" if device.type == "cuda" else "partial",
        "arch": f"cnn, in_dim={data.x.shape[1]}, feat_dim=64；10 个编码器，键为 臂_情节数",
        "dataset": f"{name} 留出 {held}",
        "samples_per_class": m,
        "seed": seed,
    }
    eu.save_checkpoint(Stack(kept), f"110_{tag}", card)
    columns = ["数据集", "留出域", "种子", "m", "情节数", "遍数", "臂", "半", "宏F1"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def interval(values: NDArray, level: float) -> tuple[float, float, float]:
    """种子均值与 t 区间。"""
    n = len(values)
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * np.std(values, ddof=1) / n**0.5)
    mean = float(np.mean(values))
    return mean, mean - half, mean + half


def contrasts(curve: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """curve：行是种子，列是 (m, 情节数) 的 U；返回 P、P′、Q、总差与区间。"""
    top = max(m for m, _ in curve.columns)
    short = 2000 * SMALL // top
    small, large = curve[(SMALL, 2000)], curve[(top, 2000)]
    equal = curve[(SMALL, short)]
    return {
        "P": interval((small - equal).to_numpy(float), 0.975),
        "P′": interval((large - curve[(top, 125)]).to_numpy(float), 0.975),
        "Q": interval((equal - large).to_numpy(float), 0.95),
        "P+Q": interval((small - large).to_numpy(float), 0.95),
    }


def label(c: dict[str, tuple[float, float, float]]) -> str:
    """一个数据集的标签。"""
    passes = c["P"][1] > 0 or c["P′"][1] > 0
    scarce = c["Q"][1] > 0
    word = {(True, True): "两者都有", (True, False): "只有遍数", (False, True): "只有样品少", (False, False): "都没有"}
    return word[(passes, scarce)]


def aggregate(args: argparse.Namespace, logger: eu.Logger) -> None:
    """格子齐了才算。"""
    files = sorted(glob.glob(os.path.join(args.out_dir, "score__*.csv")))
    score = pd.concat([pd.read_csv(f, dtype={"留出域": str}) for f in files], ignore_index=True)
    want = {(n, h, s, m) for n, (hs, ms) in PLAN.items() for h in hs for m in ms for s in m108.SEEDS}
    got = set(score[["数据集", "留出域", "种子", "m"]].itertuples(index=False, name=None))
    if got != want or len(score) != 4 * len(STOPS) * len(want):
        raise RuntimeError(f"组不齐：应有 {len(want)} 组，缺 {len(want - got)}，多 {len(got - want)}")
    own = score["臂"].str[-1] == score["半"]
    key = ["数据集", "种子", "m", "情节数"]
    level = score.assign(见=np.where(own, "自己", "别的")).groupby([*key, "见", "留出域"])["宏F1"].mean()
    wide = level.groupby([*key, "见"]).mean().unstack()
    wide["U"] = wide["自己"] - wide["别的"]
    curve = wide.groupby(["数据集", "m", "情节数"], sort=False).mean().reset_index()
    curve["遍数"] = 15 * curve["情节数"] / curve["m"]
    rows = []
    for name in PLAN:
        got_c = contrasts(wide["U"].loc[name].unstack(["m", "情节数"]))
        row: dict[str, Any] = {"数据集": name, "标签": label(got_c), "Q为负": got_c["Q"][2] < 0}
        for k, (mean, low, high) in got_c.items():
            row |= {k: mean, f"{k}下限": low, f"{k}上限": high}
        rows.append(row)
    table = pd.DataFrame(rows)
    count = table["标签"].value_counts()
    verdict = f"分清了：{count.index[0]}" if count.iloc[0] >= NEED_SAME else "随数据集变，没有分清"
    head = pd.DataFrame([{"判定": verdict, **{str(k): int(v) for k, v in count.items()}}])
    curve["比最高点低"] = curve.groupby(["数据集", "m"])["别的"].transform("max") - curve["别的"]
    curve["可少训"] = (curve["U"] < 0.02) & (curve["比最高点低"] < 0.02)
    for frame in (head, table, curve):
        logger.log(frame.round(4).to_string(index=False))
    eu.write_script_workbook(__file__, {"判定": head, "逐数据集": table, "曲线": curve, "逐组宏F1": score})


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="重复使用的虚高由什么决定")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--expect_sha", default="")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--shard", default="0/1", help="第几份/共几份，几个进程分着跑")
    ap.add_argument("--stage", choices=("formal", "pilot"), default="formal")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = eu.get_logger(STEM)
    if args.aggregate:
        aggregate(args, logger)
        logger.close()
        return
    sha = eu.compute_sha256(args.npz)
    if args.expect_sha and sha != args.expect_sha:
        raise ValueError(f"数据的 SHA-256 与登记值不符：{sha}")
    device = eu.get_device(args.device)
    if args.stage == "formal" and device.type != "cuda":
        raise RuntimeError("正式结果只在显卡上跑")
    sets = m108.load(args.npz)
    jobs = [(n, h, m, s) for s in m108.SEEDS for n, (hs, ms) in PLAN.items() for h in hs for m in ms]
    part, total = (int(v) for v in args.shard.split("/"))
    for i, (name, held, m, seed) in enumerate(jobs):
        if i % total != part:
            continue
        start = time.time()
        run_group(name, sets[name], held, m, seed, args, device)
        logger.log(f"{i + 1}/{len(jobs)} {name} 留出 {held} 每类 {m} 种子 {seed} 用时 {time.time() - start:.1f} 秒")
    logger.close()


if __name__ == "__main__":
    main()
