"""108_reuse_main_test.py: 新数据集上的主检验——编码器重复使用被评估样品的虚高 U。

为什么:
    旧的 6 个数据集结果都看过，虚高是不是普遍现象，要在没有训练过任何模型的新数据集上单独判一次。
    只检验一个量，口径在计划 9.20 第 1 条写定，数据表在 9.30 锁定。
设计:
    留出域   一个数据集里，每类样品对半（或三等分）后每半不少于 --min_half 个的域，逐个留出；其余域只进源域
    划分     按实物样品（group）分，留出域里类别构成相同的样品放在一起分层随机。同一批样品跨域都测过的数据集
             分三份：一份只进源域，两份作 A、B，A、B 的样品在源域里的光谱一并去掉；其余数据集分两份
    臂       R 只用源域；H_A 源域加 A；H_B 源域加 B。
             --arms swap 另训 S_A、S_B：加入 A（或 B）的同时，从源域按类随机去掉同样多的样品（次要分析，9.19）
    训练     与旧数据集同一配方：crossdataset_lib.meta_train，1000 个情节，每类 5 个支持、10 个查询，特征 64 维；
             每条光谱先做标准正态变换
    评估     在 A 半、B 半上分别做 50 次每类 5 个支持样品的原型分类，取宏 F1 均值；同一半上各臂用同一批情节
    量       U = 两半平均的（见过它自己 − 见过同域别的样品）；G = 两半平均的（见过同域别的样品 − 都没见过）
    种子     export_utils.RECOMMENDED_SEEDS 去重后的 5 个，只跑一遍；种子决定划分、初始化与情节
主检验（--aggregate）:
    先对种子、再对留出域取均值，每个数据集一个 U；对数据集均值做双侧单样本 t 检验，α = 0.05。
    同时给逐个去掉一个数据集的均值范围，与去掉全部土壤数据集的结果，只作敏感性，不参与判定。
输入:
    --npz：107 号整理好的光谱（SHA-256 见计划 9.30），--expect_sha 给了就核对
输出:
    --out_dir（缺省 04outputs/formal_seeds/108）下 score__*.csv（逐格宏 F1）、sample__*.csv.gz（逐样品正确率）
    07checkpoints/108_*：每个编码器的权重与模型卡
    04outputs/108_reuse_main_test.xlsx（--aggregate）
运行方式:
    python code/108_reuse_main_test.py --npz 04outputs/formal_seeds/107_new_datasets.npz --shard 0/2
    python code/108_reuse_main_test.py --npz 04outputs/formal_seeds/107_new_datasets.npz --aggregate
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import f1_score
from torch import nn

import crossdataset_lib as cdl
import export_utils as eu

NDArray = npt.NDArray[Any]
STEM = "108_reuse_main_test"
OUT_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "108")
K, REPS, EPISODES, MIN_HALF, ALPHA = 5, 50, 1000, 14, 0.05
SEEDS = tuple(dict.fromkeys(eu.RECOMMENDED_SEEDS))
ARMS = {"main": ("R", "H_A", "H_B"), "swap": ("S_A", "S_B")}
STREAM_SPLIT, STREAM_SWAP = 1, 2


class Data(NamedTuple):
    """一个数据集：光谱（已做标准正态变换）、域、类别序号、实物样品。"""

    x: NDArray
    domain: NDArray
    y: NDArray
    group: NDArray
    parts: int


def load(path: str) -> dict[str, Data]:
    """读入整理好的光谱；有样品跨域的数据集分三份，否则分两份。"""
    out = {}
    with np.load(path) as z:
        names = list(dict.fromkeys(key.split("|")[0] for key in z.files if "|" in key))
        for name in names:
            domain, label, group = (z[f"{name}|{c}"] for c in ("domain", "label", "group"))
            y = np.unique(label, return_inverse=True)[1]
            crossed = pd.Series(domain).groupby(group).nunique().max() > 1
            out[name] = Data(cdl.snv(z[f"{name}|x"].astype(float)), domain, y, group, 3 if crossed else 2)
    return out


def held_domains(data: Data, min_half: int) -> list[str]:
    """每类每半不少于 min_half 个样品的域。"""
    count = pd.crosstab(data.domain, data.y).min(axis=1) // data.parts
    return [str(d) for d in count.index[count >= min_half]]


def split(data: Data, held: str, rng: np.random.Generator) -> NDArray:
    """逐行返回去向：S 进源域，A、B 是留出域的两半，空串表示这一次不用。"""
    here = data.domain == held
    kinds = pd.Series(data.y[here]).groupby(data.group[here]).agg(lambda v: str(sorted(v)))
    side: dict[str, str] = {}
    names = ("A", "B", "")[: data.parts]
    for _, groups in sorted(kinds.groupby(kinds).groups.items()):
        order = rng.permutation(np.sort(np.asarray(groups, dtype=str)))
        turn = rng.permutation(data.parts)
        side |= {str(g): names[turn[i % data.parts]] for i, g in enumerate(order)}
    mine = np.array([side.get(str(g), "") for g in data.group])
    return np.where(here, mine, np.where(mine == "", "S", ""))


def swap_out(y: NDArray, add: NDArray, rng: np.random.Generator) -> NDArray:
    """从源域标签 y 里按类随机去掉与 add 同样多的样品，返回留下的行号。"""
    drop = [rng.permutation(np.flatnonzero(y == c))[: int((add == c).sum())] for c in np.unique(add)]
    return np.setdiff1d(np.arange(len(y)), np.concatenate(drop))


def evaluate(
    enc: nn.Module, x: NDArray, y: NDArray, classes: list[int], device: torch.device, seed: int
) -> tuple[float, NDArray]:
    """原型分类：返回宏 F1 的均值与逐样品正确率；情节与 crossdataset_lib.eval_kshot 逐次相同。"""
    rng = np.random.RandomState(seed)
    enc.eval()
    with torch.no_grad():
        feat = enc(torch.from_numpy(x).float().to(device)).cpu().numpy()
    f1s, right, asked = [], np.zeros(len(y)), np.zeros(len(y))
    usable = np.isin(y, classes)
    for _ in range(REPS):
        protos, free = [], usable.copy()
        for c in classes:
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            free[idx[:K]] = False
            centre = feat[idx[:K]].mean(0)
            protos.append(centre / (np.linalg.norm(centre) + 1e-8))
        query = np.flatnonzero(free)
        pred = np.array(classes)[(feat[query] @ np.stack(protos).T).argmax(1)]
        f1s.append(f1_score(y[query], pred, average="macro", labels=classes))
        right[query] += pred == y[query]
        asked[query] += 1
    return float(np.mean(f1s)), right / np.maximum(asked, 1)


def run_cell(name: str, data: Data, held: str, seed: int, args: argparse.Namespace, device: torch.device) -> None:
    """一格：一个数据集、一个留出域、一个种子，训练并评估一组臂后落盘。"""
    tag = f"{name}__{held}__{args.arms}__seed{seed}".replace(" ", "").replace("/", "-")
    path = os.path.join(args.out_dir, f"score__{tag}.csv")
    if os.path.exists(path):
        return
    code = sorted(set(data.domain.tolist())).index(held)
    where = split(data, held, np.random.default_rng([seed, 108, STREAM_SPLIT, code]))
    classes = [int(c) for c in np.unique(data.y)]
    source = np.flatnonzero(where == "S")
    rows, samples = [], []
    for arm in ARMS[args.arms]:
        start = time.time()
        pool = source
        if arm != "R":
            extra = np.flatnonzero(where == arm[-1])
            if arm.startswith("S"):
                stream = np.random.default_rng([seed, 108, STREAM_SWAP, code, ord(arm[-1])])
                pool = source[swap_out(data.y[source], data.y[extra], stream)]
            pool = np.concatenate([pool, extra])
        enc = cdl.meta_train(data.x[pool], data.y[pool], data.x.shape[1], device, EPISODES, seed)
        trained = time.time() - start
        for half in ("A", "B"):
            idx = np.flatnonzero(where == half)
            f1, right = evaluate(enc, data.x[idx], data.y[idx], classes, device, seed)
            rows.append([name, held, seed, arm, half, f1, len(pool), len(idx), round(trained, 2)])
            samples.append(pd.DataFrame({"行": idx, "arm": arm, "half": half, "score": right}))
        card = {
            "stage": args.stage,
            "training_hardware": device.type,
            "deterministic_guarantee": "full" if device.type == "cuda" else "partial",
            "arch": f"cnn, in_dim={data.x.shape[1]}, feat_dim=64",
            "dataset": f"{name} 留出 {held}",
            "arm": arm,
            "seed": seed,
            "n_train": len(pool),
        }
        eu.save_checkpoint(enc, f"108_{tag}_{arm}", card)
    pd.concat(samples).to_csv(os.path.join(args.out_dir, f"sample__{tag}.csv.gz"), index=False)
    columns = ["数据集", "留出域", "种子", "臂", "半", "宏F1", "训练条数", "评估条数", "训练秒"]
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def effects(score: pd.DataFrame) -> pd.DataFrame:
    """逐格的 U、G 与总抬高。"""
    w = score.pivot(index=["数据集", "留出域", "种子"], columns=["臂", "半"], values="宏F1")
    own = (w[("H_A", "A")] + w[("H_B", "B")]) / 2
    other = (w[("H_B", "A")] + w[("H_A", "B")]) / 2
    none = (w[("R", "A")] + w[("R", "B")]) / 2
    return pd.DataFrame({"U": own - other, "G": other - none, "T": own - none, "R宏F1": none}).reset_index()


def t_row(values: NDArray) -> dict[str, float]:
    """均值、95% 区间与双侧 p 值。"""
    n = len(values)
    mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
    half = float(stats.t.ppf(1 - ALPHA / 2, n - 1)) * sd / n**0.5
    p = float(stats.ttest_1samp(values, 0.0).pvalue)
    return {"均值": mean, "标准差": sd, "下限": mean - half, "上限": mean + half, "p": p}


def aggregate(sets: dict[str, Data], args: argparse.Namespace, logger: eu.Logger) -> None:
    """格齐了才判主检验。"""
    files = sorted(glob.glob(os.path.join(args.out_dir, "score__*__main__seed*.csv")))
    score = pd.concat([pd.read_csv(f, dtype={"留出域": str}) for f in files], ignore_index=True)
    want = {(n, h, s) for n, d in sets.items() for h in held_domains(d, args.min_half) for s in SEEDS}
    got = set(score[["数据集", "留出域", "种子"]].itertuples(index=False, name=None))
    if got != want or len(score) != 6 * len(want):
        raise RuntimeError(f"格不齐：应有 {len(want)} 格，缺 {sorted(want - got)[:5]}，多 {sorted(got - want)[:5]}")
    cell = effects(score)
    domain = cell.groupby(["数据集", "留出域"], sort=False)[["U", "G", "T", "R宏F1"]].mean().reset_index()
    per_set = domain.groupby("数据集", sort=False)[["U", "G", "T", "R宏F1"]].mean()
    per_set["留出域数"] = domain.groupby("数据集").size()
    u = per_set["U"].to_numpy(float)
    main = t_row(u)
    loo = [float(np.delete(u, i).mean()) for i in range(len(u))]
    verdict = "成立" if main["p"] < ALPHA and main["均值"] > 0 else "不成立"
    first = {"口径": "主检验：全部新数据集", "数据集数": len(u), **main, "为正的数据集": int((u > 0).sum())}
    first |= {"去一个后最小": min(loo), "去一个后最大": max(loo), "判定": verdict}
    dry = per_set.loc[~per_set.index.str.contains("土壤"), "U"].to_numpy(float)
    second = {"口径": "敏感性：去掉土壤", "数据集数": len(dry), **t_row(dry), "为正的数据集": int((dry > 0).sum())}
    test = pd.DataFrame([first, second])
    for table in (test, per_set.reset_index(), domain):
        logger.log(table.round(4).to_string(index=False))
    tables: dict[object, object] = {"主检验": test, "逐数据集": per_set.reset_index(), "逐留出域": domain}
    tables |= {"逐格": cell, "逐格宏F1": score}
    eu.write_script_workbook(__file__, tables)


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="新数据集上的主检验")
    ap.add_argument("--npz", required=True)
    ap.add_argument("--expect_sha", default="")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--arms", choices=sorted(ARMS), default="main")
    ap.add_argument("--shard", default="0/1", help="第几份/共几份，几个进程分着跑")
    ap.add_argument("--min_half", type=int, default=MIN_HALF)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--stage", choices=("formal", "pilot"), default="formal")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    logger = eu.get_logger(STEM)
    sha = eu.compute_sha256(args.npz)
    if args.expect_sha and sha != args.expect_sha:
        raise ValueError(f"数据的 SHA-256 与登记值不符：{sha}")
    sets = {n: d for n, d in load(args.npz).items() if len(held_domains(d, args.min_half)) >= 2}
    logger.log(f"数据 SHA-256 {sha}；{len(sets)} 个数据集：{'、'.join(sets)}")
    if args.aggregate:
        aggregate(sets, args, logger)
        logger.close()
        return
    device = eu.get_device(args.device)
    if args.stage == "formal" and device.type != "cuda":
        raise RuntimeError("正式结果只在显卡上跑")
    jobs = [(n, h, s) for s in args.seeds for n, d in sets.items() for h in held_domains(d, args.min_half)]
    part, total = (int(v) for v in args.shard.split("/"))
    for i, (name, held, seed) in enumerate(jobs):
        if i % total != part:
            continue
        start = time.time()
        run_cell(name, sets[name], held, seed, args, device)
        logger.log(f"{i + 1}/{len(jobs)} {name} 留出 {held} 种子 {seed} {args.arms} 用时 {time.time() - start:.1f} 秒")
    logger.close()


if __name__ == "__main__":
    main()
