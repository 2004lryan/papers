r"""101_exposure_dose_public.py: 公开数据集——见过与没见过的一半之差，以及暴露量曲线。

为什么:
    ① 两半对照（--task half）：100 号在苹果上把抬高拆成「编码器真的更好」与「重复使用被评估样本」两部分，
      公开数据集的编码器当时没有落盘，要在同一种子下重新训练后才能补上同一对照。
    ② 暴露量曲线（--task dose）：留出域的 A 半按 0、1/16、1/8、1/4、1/2、1 的比例进训练池，始终在同一个 B 半、
      同一批情节上评估。被评估样本从不进训练池，所以整条曲线量的都是真实变化；它回答「见过多少带标签的留出域
      样本，分数就会改变」。曲线只在同一种方法内读：合并学习器的源域每类至多 200 条，编码器用全部源域，同一比例下
      留出域样本的占比不同，不同方法的曲线不直接相比。

设计:
    数据、类别集合、A/B 划分、元训练与评估全部照 74 号（fold_arrays、half_split、obtain、cdl.eval_kshot），
    合并学习器照 83 号（pooled_predict；源域每类至多 200 条）。芒果另按取样点、按采收批各做一遍划分（91 号的
    split_points、split_pops）：同一取样点有两条光谱，按行划分时 B 半可能有样本的另一条谱在 A 半，重复使用的
    偏差会漏进「真实变化」里。
    half：臂 R、S_half，各在 A 半与 B 半上评估；两半用同一组类别（两半里都不少于 K+2 个样本的类，不足 3 类的格记空）。
          dose 任务的比例 0 与 1 就是这两臂，同样在两半上评估，跑过 dose 的编码器族不用再跑 half。
    dose：A 半内逐类随机排序后取前 ceil(比例 × 类内样本数) 个，比例小的子集含在比例大的里；比例 0 即 R，1 即 S_half。
    dose 的编码器用 --encoders；合并 SVM 与合并 PLS-DA 用 --pooled，超参数取 83 号正式结果里源域选出的值
          （--params，用 --export_params 从归档表导出，只含公开数据集的格），各比例共用，曲线上只有训练样本在变。
          合并学习器每个情节的训练集 = 源域池 + A 半的子集 + 该情节的 K 个支持样本。

随机数:
    划分与元训练照 74、91 号的流；dose 的子集排序 default_rng([种子, 101, 1, 域编号])；合并学习器的源域限量
    default_rng([种子, 101, 2, 域编号])，评估情节用 74 号 kshot_episodes（与 cdl.eval_kshot 逐次相同）。

对账:
    row 单位的 R 与 S_half 在 B 半上的值对 74 号正式逐种子表逐格并排（汇总时读
    04outputs/formal_seeds）。训练所用显卡不同，深度族不要求逐位相同；线性族应当相同。汇总给出两边差值，不作筛选；
    S_half−R^h 两次运行各是多少另成一表，看训练的随机波动会不会改变方向。

输入:
    --data_root 下五个公开文件（SHA-256 与本文件 FILES 登记值不符即中止）；苹果数据不需要，也不要上传。

输出（--out_dir，缺省 04outputs/formal_seeds）:
    101_<task>__<名字>__seed<S>[__pilot].csv，每完成一个留出域就追加落盘，断线后同一命令接着跑
    权重：--save_ckpt 时经 export_utils.save_best_checkpoint 写入 07checkpoints/
    --aggregate：04outputs/101_exposure_dose_public.xlsx

运行方式:
    python code/101_exposure_dose_public.py --export_params
    python code/101_exposure_dose_public.py --task half --encoders cnn --seed 20060515 --stage formal --device cuda
    python code/101_exposure_dose_public.py --task dose --encoders cnn --seed 20060515 --stage formal --device cuda
    python code/101_exposure_dose_public.py --task dose --encoders "" --pooled --seed 20060515 --stage formal \
        --n_jobs 2
    python code/101_exposure_dose_public.py --aggregate
"""

from __future__ import annotations

import argparse
import ast
import glob
import importlib
import os
import time
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch.nn as nn
from joblib import Parallel, delayed

import crossdataset_lib as cdl
import encoders as enc_lib
import export_utils as eu

NDArray = npt.NDArray[Any]
m74: Any = importlib.import_module("74_multi_encoder_leakage")
m83: Any = importlib.import_module("83_symmetric_exposure")
m91: Any = importlib.import_module("91_mango_half_unit")

STEM = "101_exposure_dose_public"
SEED_DIR = os.path.join(eu.OUTPUT_DIR, "formal_seeds")
PARAMS_CSV = os.path.join(eu.OUTPUT_DIR, "101_pooled_params_public.csv")
FRACTIONS = (0.0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
MANGO = "mango_season"
IP_SET = "indianpines_spatial"
UNITS = ("row", "pair", "pop")
STREAM_ORDER, STREAM_CAP = 1, 2
STAGE = {"formal": {"episodes": 1000, "reps": 50}, "pilot": {"episodes": 100, "reps": 10}}
KEYS = ["task", "dataset", "held", "单位", "方法", "种子", "比例"]
FILES = {
    "036_corn_nir_3instruments/corn.mat": ("e28fd4be274a54ca57b1f2c67ef5a8bf4981f8314bcc73e4c64836fe658c46b5"),
    "037_tablet_nir_shootout2002/nir_shootout_2002.mat": (
        "129a32ec9e194e568cbd96a200c88aabeb347156081b5dfbb0120372fdd6c22a"
    ),
    "041_mango_anderson_crossseason/NAnderson2020MendeleyMangoNIRData.csv": m91.MANGO_SHA256,
    "034_hsi_classification_benchmarks/Indian_pines_corrected.mat": (
        "ec2f8808710919d566f70f0d4aa885aae1ddfd42b734aba71c5e12ca65450939"
    ),
    "034_hsi_classification_benchmarks/Indian_pines_gt.mat": (
        "65c4687a8ab04f6da4789799bc3bc4f6e88bccac3ed6a2e6ae367e5e6b9e429c"
    ),
    "012_kiwifruit_nir_drymatter/kiwifruit_dat.csv": (
        "37157f2c42a5d44176718590c9bd3086c1765da4565bc080536deb305f6c76bd"
    ),
}


# ═══════════════════════════════════════════════════════════════════════════════
# 一、数据、划分与训练池
# ═══════════════════════════════════════════════════════════════════════════════
def check_files(root: str, logger: eu.Logger) -> None:
    """五个公开数据集的文件逐个核对 SHA-256。"""
    for rel, want in FILES.items():
        got = eu.compute_sha256(os.path.join(root, rel))
        if got != want:
            raise ValueError(f"{rel} 的 SHA-256 与登记值不符：{got}")
    logger.log(f"  {len(FILES)} 个数据文件的 SHA-256 与登记值一致")


def split_mask(fa: cdl.FoldArrays, dom_of_row: NDArray, held: str, seed: int, unit: str, task: Any, k: int) -> NDArray:
    """留出域各行是否在 A 半。row 照 74 号 half_split，pair、pop 照 91 号。"""
    if unit == "row":
        _, _, b_idx = m74.half_split(fa, dom_of_row, held, seed)
        in_a = np.ones(len(fa.yh), dtype=bool)
        in_a[b_idx] = False
        return in_a
    meta = m91.held_meta(task, held, fa)
    rng = np.random.default_rng([seed, 91, m91.STREAMS[unit], task.season[held]])
    if unit == "pair":
        out: NDArray = m91.split_points(fa.yh, fa.classes, meta.points, rng)
    else:
        out = m91.split_pops(fa.yh, fa.classes, meta.pops, rng, k + m91.MIN_EXTRA)
    return out


def pool_with(fa: cdl.FoldArrays, dom_of_row: NDArray, held: str, chosen: NDArray) -> tuple[NDArray, NDArray]:
    """源域 ∪ 留出域里 chosen 为真的行，行序与 74 号的训练池相同。"""
    keep = np.ones(len(fa.yall), dtype=bool)
    keep[np.where(dom_of_row == held)[0][~chosen]] = False
    return fa.xall[keep], fa.yall[keep]


def nested_subset(yh: NDArray, in_a: NDArray, frac: float, rng_key: list[int]) -> NDArray:
    """A 半里逐类取前 ceil(frac × 类内样本数) 个；同一 rng_key 下比例小的子集含在比例大的里。"""
    out = np.zeros(len(yh), dtype=bool)
    rng = np.random.default_rng(rng_key)
    for c in np.unique(yh[in_a]):
        ids = np.flatnonzero(in_a & (yh == c))
        out[ids[rng.permutation(len(ids))[: int(np.ceil(frac * len(ids)))]]] = True
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# 二、评估
# ═══════════════════════════════════════════════════════════════════════════════
def eval_encoder(enc: nn.Module, x: NDArray, y: NDArray, classes: list[int], device: Any, args: Any) -> float:
    """在一组样本里只用 classes 的行做 K-shot 评估（cdl.eval_kshot）。"""
    m = np.isin(y, classes)
    return float(cdl.eval_kshot(enc, x[m], y[m], classes, device, args.k, args.reps, args.seed))


def pooled_score(kind: str, param: Any, tr: tuple[NDArray, NDArray], b: tuple[NDArray, NDArray], eps: Any) -> float:
    """合并学习器在 B 半情节上的宏 F1 均值；标签都是类别位置。"""
    x_pool, y_pool = tr
    x_b, y_b = b
    n_cls = int(y_b.max()) + 1
    out = []
    for sup, q in eps:
        si = np.concatenate(sup)
        x_tr, y_tr = np.concatenate([x_pool, x_b[si]]), np.concatenate([y_pool, y_b[si]])
        pred, _ = m83.pooled_predict(kind, param, x_tr, y_tr, x_b[q], n_cls, m83.SVM_MAX_ITER)
        out.append(m83.macro_f1(y_b[q], pred, n_cls))
    return float(np.mean(out))


def load_params(path: str) -> dict[tuple[str, str, int, str], Any]:
    """(数据集, 留出域, 种子, 学习器) → 83 号在源域选出的超参数。"""
    d = pd.read_csv(path)
    return {
        (str(r["dataset"]), str(r["held"]), int(r["种子"]), str(r["学习器"])): ast.literal_eval(str(r["所选超参数"]))
        for _, r in d.iterrows()
    }


def export_params(logger: eu.Logger) -> None:
    """从 83 号正式汇总导出公开数据集的合并学习器超参数（无暴露臂）。"""
    d = pd.read_excel(os.path.join(eu.OUTPUT_DIR, "83_symmetric_exposure.xlsx"), sheet_name="表d：逐种子长表")
    names = {m83.route_pool(n, m83.ARM_FREE): n for n in m83.KINDS}
    d = d[d["路线"].isin(list(names)) & d["dataset"].isin(list(m74.DATASETS))].copy()
    d["学习器"] = d["路线"].map(names)
    d = d[["dataset", "held", "种子", "学习器", "所选超参数"]].sort_values(["dataset", "held", "种子", "学习器"])
    d.to_csv(PARAMS_CSV, index=False)
    logger.log(f"导出 {len(d)} 行 → {PARAMS_CSV}")


# ═══════════════════════════════════════════════════════════════════════════════
# 三、单个留出域
# ═══════════════════════════════════════════════════════════════════════════════
def run_encoder(
    fa: cdl.FoldArrays,
    dom_of_row: NDArray,
    held: str,
    in_a: NDArray,
    args: Any,
    device: Any,
    encoder: str,
    tag: str,
    base: dict[str, nn.Module],
) -> list[dict[str, Any]]:
    """一个编码器族：half 任务训练 R、S_half，dose 任务训练六个比例。

    比例 0 与 1 两个编码器另在 A 半上评估。base 存本留出域的 R 编码器：它不随划分单位变，只训练一次。
    """
    xa, ya, xb, yb = fa.xh[in_a], fa.yh[in_a], fa.xh[~in_a], fa.yh[~in_a]
    cls_b = [c for c in fa.classes if int((yb == c).sum()) >= args.k + 2]
    cls_ab = [c for c in cls_b if int((ya == c).sum()) >= args.k + 2]
    fracs = (0.0, 1.0) if args.task == "half" else FRACTIONS
    if len(cls_b) < 3:
        return []
    dom_id = sorted(set(dom_of_row.tolist())).index(held)
    rows = []
    for frac in fracs:
        sub = nested_subset(fa.yh, in_a, frac, [args.seed, 101, STREAM_ORDER, dom_id])
        x, y = pool_with(fa, dom_of_row, held, sub)
        if frac == 0.0 and "R" in base:
            enc = base["R"]
        else:
            enc = m74.obtain(encoder, x, y, fa.in_dim, args, device, args.seed)
            enc.eval()
        if frac == 0.0:
            base["R"] = enc
        row = {
            "比例": frac,
            "n_train": len(y),
            "n_留出域训练样本": int(sub.sum()),
            "n_A": len(ya),
            "n_B": len(yb),
            "B半全类别F1": eval_encoder(enc, xb, yb, cls_b, device, args),
            "类别数_B": len(cls_b),
        }
        if frac in (0.0, 1.0) and len(cls_ab) >= 3:
            same = cls_ab == cls_b
            row["A半F1"] = eval_encoder(enc, xa, ya, cls_ab, device, args)
            row["B半F1"] = row["B半全类别F1"] if same else eval_encoder(enc, xb, yb, cls_ab, device, args)
            row["类别数_AB"] = len(cls_ab)
        else:
            row["A半F1"], row["B半F1"], row["类别数_AB"] = float("nan"), float("nan"), len(cls_ab)
        rows.append(row)
        if args.save_ckpt:
            card = {
                "stage": args.stage,
                "training_hardware": device.type,
                "deterministic_guarantee": "full" if device.type == "cuda" else "partial(non-CUDA pilot)",
                "architecture": enc_lib.ARCH_DESC[encoder],
                "task": f"{args.task}：留出 {held}，A 半进训练池的比例 {frac:g}",
                "seed": args.seed,
                "n_train": len(y),
            }
            eu.save_best_checkpoint(enc, f"101_{args.task}_{tag}_{encoder}_f{frac:g}_seed{args.seed}", card)
    return rows


def run_pooled(
    fa: cdl.FoldArrays, dom_of_row: NDArray, held: str, in_a: NDArray, args: Any, name: str, param: Any
) -> list[dict[str, Any]]:
    """一个合并学习器的六个比例（并行到比例一级）。"""
    kind = m83.KINDS[name][0]
    yb = fa.yh[~in_a]
    classes = [c for c in fa.classes if int((yb == c).sum()) >= args.k + 2]
    if len(classes) < 3:
        return []
    dom_id = sorted(set(dom_of_row.tolist())).index(held)
    pos_s, pos_h = m83.to_positions(fa.ys, classes), m83.to_positions(fa.yh, classes)
    x_s, y_s = fa.xs[pos_s >= 0], pos_s[pos_s >= 0]
    kept = m83.cap_per_class(y_s, m83.SRC_PER_CLASS, np.random.default_rng([args.seed, 101, STREAM_CAP, dom_id]))
    use_b = ~in_a & (pos_h >= 0)
    b = (fa.xh[use_b], pos_h[use_b])
    eps = m74.kshot_episodes(b[1], list(range(len(classes))), args.k, args.reps, args.seed)
    pools, sizes = [], []
    for frac in FRACTIONS:
        sub = nested_subset(fa.yh, in_a, frac, [args.seed, 101, STREAM_ORDER, dom_id]) & (pos_h >= 0)
        pools.append((np.concatenate([x_s[kept], fa.xh[sub]]), np.concatenate([y_s[kept], pos_h[sub]])))
        sizes.append(int(sub.sum()))
    f1 = Parallel(n_jobs=args.n_jobs)(delayed(pooled_score)(kind, param, p, b, eps) for p in pools)
    return [
        {
            "比例": frac,
            "n_train": len(p[1]),
            "n_留出域训练样本": n,
            "n_A": int(in_a.sum()),
            "n_B": len(yb),
            "B半全类别F1": v,
            "类别数_B": len(classes),
        }
        for frac, p, n, v in zip(FRACTIONS, pools, sizes, f1, strict=True)
    ]


def run(args: argparse.Namespace, logger: eu.Logger) -> None:
    device = eu.get_device(args.device)
    methods = [e for e in args.encoders.split(",") if e]
    deep = [e for e in methods if e in enc_lib.DEEP_ENCODERS]
    if deep:
        eu.enforce_publication_grade_device(device, stage=args.stage, logger=logger)
    eu.set_random_seed(args.seed, logger)
    check_files(args.data_root, logger)
    params = load_params(args.params) if args.pooled else {}
    suffix = "" if args.stage == "formal" else "__pilot"
    task = m91.load_task(args.data_root, args.seed, logger) if MANGO in args.datasets.split(",") else None
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [(e, None) for e in methods] + ([(f"合并{n}", n) for n in m83.KINDS] if args.pooled else [])
    for method, learner in jobs:
        out = os.path.join(args.out_dir, f"101_{args.task}__{method}__seed{args.seed}{suffix}.csv")
        done = set()
        if os.path.exists(out):
            old = pd.read_csv(out)
            done = set(zip(old["dataset"], old["held"], old["单位"], strict=True))
        for ds in args.datasets.split(","):
            doms, is_reg = m74.DATASETS[ds]["loader"](args.data_root, args.seed)
            for held in doms:
                got = m74.fold_arrays(doms, is_reg, held, args.k)
                if got is None:
                    continue
                fa, dom_of_row = got
                base: dict[str, nn.Module] = {}
                for unit in args.units.split(",") if ds == MANGO else UNITS[:1]:
                    if (ds, held, unit) in done:
                        continue
                    t0 = time.perf_counter()
                    in_a = split_mask(fa, dom_of_row, held, args.seed, unit, task, args.k)
                    if learner is None:
                        tag = f"{ds}_{held}_{unit}"
                        rows = run_encoder(fa, dom_of_row, held, in_a, args, device, method, tag, base)
                    else:
                        param = params[(ds, held, args.seed, learner)]
                        rows = run_pooled(fa, dom_of_row, held, in_a, args, learner, param)
                    sec = time.perf_counter() - t0
                    logger.log(
                        f"  [{method}] {ds} {held} {unit}：{sec:.1f}s  "
                        + "  ".join(f"{r['比例']:g}={r['B半全类别F1']:.4f}" for r in rows)
                    )
                    head = {"task": args.task, "dataset": ds, "held": held, "单位": unit, "方法": method}
                    frame = pd.DataFrame([{**head, "种子": args.seed, **r, "耗时s": round(sec, 1)} for r in rows])
                    if len(frame):
                        frame.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        logger.log(f"  {method} → {out}")


# ═══════════════════════════════════════════════════════════════════════════════
# 四、汇总
# ═══════════════════════════════════════════════════════════════════════════════
def seed_ci(v: pd.Series) -> dict[str, Any]:
    """种子均值与 95% t 区间。"""
    lo, hi = m74._t_interval([float(x) for x in v])
    return {"均值": float(v.mean()), "下限": lo, "上限": hi, "种子数": len(v)}


def aggregate(args: argparse.Namespace, logger: eu.Logger) -> None:
    suffix = "" if args.stage == "formal" else "__pilot"
    files = [
        f
        for f in sorted(glob.glob(os.path.join(args.out_dir, "101_*__seed*.csv")))
        if ("__pilot" in os.path.basename(f)) == bool(suffix)
    ]
    long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if long.duplicated(KEYS).any():
        raise RuntimeError("逐种子表里有重复的格")
    sheets: list[tuple[str, pd.DataFrame]] = [("长表", long)]
    idx = ["dataset", "held", "单位", "方法", "种子"]
    ends = long[long["比例"].isin([0.0, 1.0]) & ~long["方法"].str.startswith("合并")]
    half = ends.sort_values("task").drop_duplicates([*idx, "比例"])  # 同一格两种任务都有时取一份，数值相同
    if len(half):
        w = half.pivot(index=idx, columns="比例", values=["A半F1", "B半F1"])
        d = pd.DataFrame(
            {
                "重复使用": w[("A半F1", 1.0)] - w[("B半F1", 1.0)],
                "核对(R)": w[("A半F1", 0.0)] - w[("B半F1", 0.0)],
                "真实变化": w[("B半F1", 1.0)] - w[("B半F1", 0.0)],
            }
        )
        d["重复使用(扣除R)"] = d["重复使用"] - d["核对(R)"]
        rows = [
            {**dict(zip(idx[:4], key, strict=True)), "量": q, **seed_ci(s[q])}
            for key, s in d.dropna().groupby(level=idx[:4])
            for q in d.columns
        ]
        sheets.append(("两半对照", pd.DataFrame(rows)))
        by_ds = d.dropna().groupby(["dataset", "单位", "方法", "种子"]).mean()
        rows = [
            {**dict(zip(["dataset", "单位", "方法"], key, strict=True)), "量": q, **seed_ci(s[q])}
            for key, s in by_ds.groupby(level=[0, 1, 2])
            for q in d.columns
        ]
        ds_tab = pd.DataFrame(rows)
        sheets.append(("两半对照按数据集", ds_tab))
        rows = []
        for unit in ("pair", "row", "pop"):  # 芒果按取样点为主，另两种并列
            use = ds_tab[ds_tab["单位"] == np.where(ds_tab["dataset"] == MANGO, unit, "row")]
            for scope, drop in (("五个公开数据集", ""), ("去掉 Indian Pines", IP_SET)):
                for (method, q), s in use[use["dataset"] != drop].groupby(["方法", "量"], sort=False):
                    lo, hi = m74._t_interval([float(v) for v in s["均值"]])
                    rows.append(
                        {
                            "口径": scope,
                            "芒果对半单位": unit,
                            "方法": method,
                            "量": q,
                            "数据集数": len(s),
                            "数据集均值最小": float(s["均值"].min()),
                            "数据集均值最大": float(s["均值"].max()),
                            "数据集均值的均值": float(s["均值"].mean()),
                            "数据集t区间下": lo,
                            "数据集t区间上": hi,
                            "为正数据集": int((s["均值"] > 0).sum()),
                        }
                    )
        sheets.append(("两半对照跨数据集", pd.DataFrame(rows)))
        ref = m74.load_long("formal")
        ref = ref[ref["臂"].isin(["R_B", "S_half"])].assign(比例=lambda t: (t["臂"] == "S_half").astype(float))
        chk = half[half["单位"] == "row"].merge(
            ref[["dataset", "held", "编码器", "种子", "比例", "F1"]].rename(columns={"编码器": "方法", "F1": "74号"}),
            on=["dataset", "held", "方法", "种子", "比例"],
        )
        chk["差"] = chk["B半全类别F1"] - chk["74号"]
        sheets.append(("与74号对账", chk[[*idx, "比例", "B半全类别F1", "74号", "差"]]))
        # 同一套种子在另一种显卡与库版本上重训一遍：S_half−R^h 两次各是多少，芒果都按行
        cell = ["dataset", "held", "方法", "种子"]
        both = chk.pivot(index=cell, columns="比例", values=["B半全类别F1", "74号"]).dropna()
        two = pd.DataFrame(
            {
                "74号": both[("74号", 1.0)] - both[("74号", 0.0)],
                "本次": both[("B半全类别F1", 1.0)] - both[("B半全类别F1", 0.0)],
            }
        )
        two["本次减74号"] = two["本次"] - two["74号"]
        by_seed = two.groupby(["dataset", "方法", "种子"]).mean()
        rows = [
            {"dataset": key[0], "方法": key[1], "量": q, **seed_ci(s[q])}
            for key, s in by_seed.groupby(level=[0, 1])
            for q in two.columns
        ]
        sheets.append(("主估计量两次运行", pd.DataFrame(rows)))
    dose = long[long["task"] == "dose"]
    if len(dose):
        base = dose[dose["比例"] == 0].set_index(idx)["B半全类别F1"]
        gain = dose.set_index(idx)
        gain["增量"] = gain["B半全类别F1"] - base.reindex(gain.index)
        rows = []
        for key, s in gain.reset_index().groupby([*idx[:4], "比例"]):
            head = dict(zip([*idx[:4], "比例"], key, strict=True))
            rows.append({**head, "F1均值": float(s["B半全类别F1"].mean()), **seed_ci(s["增量"])})
        curve = pd.DataFrame(rows)
        sheets.append(("暴露量曲线", curve))
        rows = []
        for key, s in curve.groupby(idx[:4]):
            s = s.sort_values("比例")
            end = s.iloc[-1]
            reach = s[(s["均值"] >= end["均值"] / 2) & (s["比例"] > 0)]
            clear = float(end["下限"]) > 0  # 全量增量的区间含 0 时一半没有意义，不报
            n_rows = dose.groupby([*idx[:4], "比例"])["n_留出域训练样本"].mean()
            first = float(reach["比例"].iloc[0]) if clear else float("nan")
            at = (*key, first)
            rows.append(
                {
                    **dict(zip(idx[:4], key, strict=True)),
                    "全量增量": float(end["均值"]),
                    "全量增量区间不含0": clear,
                    "达到一半增量的最小比例": first,
                    "对应样本数": float(n_rows.loc[at]) if clear else float("nan"),
                }
            )
        sheets.append(("达到一半增量", pd.DataFrame(rows)))
    out = os.path.join(eu.OUTPUT_DIR, f"{STEM}{suffix}.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for i, (name, frame) in enumerate(sheets):
            frame.to_excel(writer, sheet_name=eu.table_sheet_name(i, name), index=False)
    logger.log(f"汇总表 → {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--task", choices=["half", "dose"], default="half")
    ap.add_argument("--encoders", default="cnn", help="逗号分隔；空串表示不跑编码器")
    ap.add_argument("--pooled", action="store_true", help="dose 任务另跑合并 SVM 与合并 PLS-DA")
    ap.add_argument("--datasets", default=",".join(m74.DATASETS))
    ap.add_argument("--units", default=",".join(UNITS), help="芒果的划分单位；其余数据集只用 row")
    ap.add_argument("--seed", type=int, default=eu.PILOT_SEED)
    ap.add_argument("--stage", choices=list(STAGE), default="pilot")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data_root", default="05data")
    ap.add_argument("--out_dir", default=SEED_DIR)
    ap.add_argument("--params", default=PARAMS_CSV)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--lin_dim", type=int, default=16)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--export_params", action="store_true")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    args.episodes, args.reps = STAGE[args.stage]["episodes"], STAGE[args.stage]["reps"]
    if args.pooled and args.task != "dose":
        raise SystemExit("--pooled 只用于 dose 任务")
    logger = eu.get_logger(STEM)
    eu.log_experiment_header(logger, {"任务": "公开数据集的两半对照与暴露量曲线", **vars(args)})
    if args.export_params:
        export_params(logger)
    elif args.aggregate:
        aggregate(args, logger)
    else:
        with eu.track_compute(f"101 {args.task}", logger) as budget:
            run(args, logger)
        logger.log(f"  用时 {budget['wall_clock_s'] / 60:.1f} 分钟")
    logger.close()


if __name__ == "__main__":
    main()
