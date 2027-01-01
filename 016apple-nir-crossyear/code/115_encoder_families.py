"""115_encoder_families.py: 换几种编码器，重复使用被评估样品的虚高 U 还在不在。

为什么:
    新数据集上的主检验（108 号）只训练过一种一维卷积网络，结论只管得到它。这里把其余五族都做一遍，
    不按旧结果挑族。口径在计划 9.45 写定。
设计:
    与 108 号逐项相同，只换编码器：同样的数据集、留出域、5 个种子、划分、R 与 H_A、H_B 三臂、评估情节；
    结构照 encoders.py。神经网络（resnet、transformer、mlp）同一训练配方，1000 个情节、64 维特征；
    线性投影（pls、pca）在同一训练池上直接拟合 16 个成分
检验（--aggregate，五族都齐了才算）:
    每族一个 U：先对种子、再对留出域取均值，数据集等权，双侧单样本 t 检验；五族一起做 Holm 校正。
    校正后 p < 0.05 且均值为正写“成立”，其余写“没有测到”。去掉土壤、G、与 CNN 的差只描述。
输入:
    --npz：107 号整理好的光谱；--cnn_dir：108 号的逐格结果（汇总时用）
输出:
    --out_dir（缺省 04outputs/formal_seeds/115）下 score__*.csv、sample__*.csv.gz
    07checkpoints/115_*：每个编码器的权重与模型卡
    04outputs/115_encoder_families.xlsx（--aggregate）
运行方式:
    python code/115_encoder_families.py --npz 04outputs/formal_seeds/107_new_datasets.npz --encoders resnet transformer mlp --shard 0/2
    python code/115_encoder_families.py --npz 04outputs/formal_seeds/107_new_datasets.npz --encoders pls pca --device cpu
    python code/115_encoder_families.py --npz 04outputs/formal_seeds/107_new_datasets.npz --aggregate
"""

from __future__ import annotations

import argparse
import glob
import importlib
import os
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from statsmodels.stats.multitest import multipletests
from torch import nn

import crossdataset_lib as cdl
import encoders as enc_lib
import export_utils as eu

NDArray = npt.NDArray[Any]
m108: Any = importlib.import_module("108_reuse_main_test")

STEM = "115_encoder_families"
OUT_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "115")
DEEP = ("resnet", "transformer", "mlp")
LINEAR = ("pls", "pca")
FAMILIES = (*DEEP, *LINEAR)
LIN_DIM = 16
KEYS = ["数据集", "留出域", "种子"]
VALUES = ["U", "G", "T", "R宏F1"]


def obtain(encoder: str, x: NDArray, y: NDArray, device: torch.device, seed: int) -> nn.Module:
    """神经网络照 108 号的配方训练；线性投影在同一训练池上拟合，pca 不看标签。"""
    if encoder in LINEAR:
        enc, _ = enc_lib.fit_linear_encoder(encoder, x, y if encoder == "pls" else None, LIN_DIM)
        return enc.to(device).eval()
    return cdl.meta_train(x, y, x.shape[1], device, m108.EPISODES, seed, encoder=encoder)


def run_cell(encoder: str, name: str, data: Any, held: str, seed: int, args: Any, device: torch.device) -> None:
    """一格：一族编码器、一个数据集、一个留出域、一个种子，三臂训练并评估后落盘。"""
    tag = f"{name}__{held}__{encoder}__seed{seed}".replace(" ", "").replace("/", "-")
    path = os.path.join(args.out_dir, f"score__{tag}.csv")
    if os.path.exists(path):
        return
    code = sorted(set(data.domain.tolist())).index(held)
    where = m108.split(data, held, np.random.default_rng([seed, 108, m108.STREAM_SPLIT, code]))
    classes = [int(c) for c in np.unique(data.y)]
    source = np.flatnonzero(where == "S")
    rows, samples = [], []
    for arm in m108.ARMS["main"]:
        start = time.time()
        pool = source if arm == "R" else np.concatenate([source, np.flatnonzero(where == arm[-1])])
        enc = obtain(encoder, data.x[pool], data.y[pool], device, seed)
        trained = round(time.time() - start, 2)
        for half in ("A", "B"):
            idx = np.flatnonzero(where == half)
            f1, right = m108.evaluate(enc, data.x[idx], data.y[idx], classes, device, seed)
            rows.append([encoder, name, held, seed, arm, half, f1, len(pool), len(idx), trained])
            samples.append(pd.DataFrame({"行": idx, "arm": arm, "half": half, "score": right}))
        card = {
            "stage": args.stage,
            "training_hardware": device.type,
            "deterministic_guarantee": "full" if device.type == "cuda" or encoder in LINEAR else "partial",
            "arch": f"{enc_lib.ARCH_DESC[encoder]}, in_dim={data.x.shape[1]}",
            "dataset": f"{name} 留出 {held}",
            "arm": arm,
            "seed": seed,
            "n_train": len(pool),
        }
        eu.save_checkpoint(enc, f"115_{tag}_{arm}", card)
    pd.concat(samples).to_csv(os.path.join(args.out_dir, f"sample__{tag}.csv.gz"), index=False)
    columns = ["编码器", *KEYS, "臂", "半", "宏F1", "训练条数", "评估条数", "训练秒"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def read_scores(folder: str, pattern: str) -> pd.DataFrame:
    """拼起一个文件夹里的逐格表。"""
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    return pd.concat([pd.read_csv(f, dtype={"留出域": str}) for f in files], ignore_index=True)


def per_dataset(score: pd.DataFrame) -> pd.DataFrame:
    """逐数据集的 U、G、T 与 R 宏 F1，算法同 108 号。"""
    domain = m108.effects(score).groupby(["数据集", "留出域"], sort=False)[VALUES].mean().reset_index()
    out: pd.DataFrame = domain.groupby("数据集", sort=False)[VALUES].mean().reset_index()
    return out


def test_table(per_set: pd.DataFrame) -> pd.DataFrame:
    """五族各一个 U 检验，Holm 校正；另列去掉土壤与 G，只描述。"""
    rows = []
    for encoder in FAMILIES:
        s = per_set[per_set["编码器"] == encoder]
        u = s["U"].to_numpy(float)
        dry = m108.t_row(s.loc[~s["数据集"].str.contains("土壤"), "U"].to_numpy(float))
        gain = m108.t_row(s["G"].to_numpy(float))
        row = {"编码器": encoder, "数据集数": len(u), **m108.t_row(u), "中位数": float(np.median(u))}
        row |= {"最小": float(u.min()), "最大": float(u.max()), "为正的数据集": int((u > 0).sum())}
        row |= {f"去土壤{k}": dry[k] for k in ("均值", "下限", "上限")}
        rows.append(row | {f"G{k}": gain[k] for k in ("均值", "下限", "上限")})
    out = pd.DataFrame(rows)
    out["校正后p"] = multipletests(out["p"], method="holm")[1]
    holds = (out["校正后p"] < m108.ALPHA) & (out["均值"] > 0)
    out["判为"] = np.where(holds, "成立", "没有测到")
    return out


def aggregate(sets: dict[str, Any], args: argparse.Namespace, logger: eu.Logger) -> None:
    """五族的格子都齐了才判。"""
    score = read_scores(args.out_dir, "score__*.csv")
    cells = {(n, h, s) for n, d in sets.items() for h in m108.held_domains(d, m108.MIN_HALF) for s in m108.SEEDS}
    want = {(e, *c) for e in FAMILIES for c in cells}
    got = set(score[["编码器", *KEYS]].itertuples(index=False, name=None))
    if got != want or len(score) != 6 * len(want):
        raise RuntimeError(f"格不齐：应有 {len(want)} 格，缺 {len(want - got)}，多 {len(got - want)}")
    parts = [per_dataset(score[score["编码器"] == e]).assign(编码器=e) for e in FAMILIES]
    cnn = per_dataset(read_scores(args.cnn_dir, "score__*__main__seed*.csv")).assign(编码器="cnn")
    per_set = pd.concat(parts, ignore_index=True)
    tests = test_table(per_set)
    wide = pd.concat([cnn, per_set]).pivot(index="数据集", columns="编码器", values="U")[["cnn", *FAMILIES]]
    wide = wide.reindex(list(sets))
    gaps = pd.DataFrame(
        [{"编码器": e, "量": "U 减 CNN 的 U", **m108.t_row((wide[e] - wide["cnn"]).to_numpy(float))} for e in FAMILIES]
    ).drop(columns="p")
    for table in (tests, wide.reset_index(), gaps):
        logger.log(table.round(4).to_string(index=False))
    tables: dict[object, object] = {"检验": tests, "逐数据集U": wide.reset_index(), "逐数据集": per_set}
    tables |= {"与CNN的差": gaps, "逐格宏F1": score}
    eu.write_script_workbook(__file__, tables)


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="其余五族编码器的重复使用虚高")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--expect_sha", default="")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--cnn_dir", default=m108.OUT_DIR)
    ap.add_argument("--encoders", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    ap.add_argument("--sets", nargs="+", default=None, help="只跑这几个数据集，计时用")
    ap.add_argument("--first_only", action="store_true", help="计时用：每个数据集只跑第一个留出域")
    ap.add_argument("--shard", default="0/1", help="第几份/共几份，几个进程分着跑")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(m108.SEEDS))
    ap.add_argument("--stage", choices=("formal", "pilot"), default="formal")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = eu.get_logger(STEM)
    sha = eu.compute_sha256(args.npz)
    if args.expect_sha and sha != args.expect_sha:
        raise ValueError(f"数据的 SHA-256 与登记值不符：{sha}")
    sets = {n: d for n, d in m108.load(args.npz).items() if len(m108.held_domains(d, m108.MIN_HALF)) >= 2}
    logger.log(f"数据 SHA-256 {sha}；{len(sets)} 个数据集：{'、'.join(sets)}")
    if args.aggregate:
        aggregate(sets, args, logger)
        logger.close()
        return
    device = eu.get_device(args.device)
    if args.stage == "formal" and device.type != "cuda" and set(args.encoders) & set(DEEP):
        raise RuntimeError("神经网络的正式结果只在显卡上跑")
    stop = 1 if args.first_only else None
    jobs = [
        (e, n, h, s)
        for e in args.encoders
        for s in args.seeds
        for n in args.sets or sets
        for h in m108.held_domains(sets[n], m108.MIN_HALF)[:stop]
    ]
    part, total = (int(v) for v in args.shard.split("/"))
    for i, (encoder, name, held, seed) in enumerate(jobs):
        if i % total != part:
            continue
        start = time.time()
        run_cell(encoder, name, sets[name], held, seed, args, device)
        took = f"用时 {time.time() - start:.1f} 秒"
        logger.log(f"{i + 1}/{len(jobs)} {encoder} {name} 留出 {held} 种子 {seed} {took}")
    logger.close()


if __name__ == "__main__":
    main()
