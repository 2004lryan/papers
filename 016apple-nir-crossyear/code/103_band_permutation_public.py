r"""103_band_permutation_public.py: 五个公开数据集上，合并学习器靠哪些波段区分留出域的类别（逐块置换）。

为什么:
    正文要说明每个数据集里起作用的波段对应什么化学键或成分。苹果的波段归因已有（70 号，年份内随机森林按块置换；
    87 号，编码器按块遮蔽），五个公开数据集里玉米、药片、Indian Pines 一直没有。都没见过留出域时，合并 SVM 是第一名
    最多的方法（98 号），所以归因落在它身上；合并 PLS-DA 用同一做法并列，看结论是否只属于一种学习器。

设计:
    训练与评估照 101 号比例 0 的一格：源域每类至多 200 条加上该情节的 K 个支持样本，超参数取 83 号在源域上选出的值，
    留出域样本不进训练；芒果按行对半。只取前 --reps 个评估情节。
    波段按相邻若干个分成约 --blocks 块。每个情节拟合一次，再把一个块的全部波段在查询样本之间一起置换，记宏 F1 的下降量；
    置换只打乱「哪个样本有这段光谱」，不改这段光谱在留出域里的分布。平滑光谱的相邻块仍相关，下降量是该处信息的下界。
    置换用 default_rng([种子, 103, 域编号, 情节号])。

输出:
    04outputs/formal_seeds/103_band__seed<S>[__pilot].csv        逐留出域、逐学习器、逐块的下降量（情节均值）
    --aggregate：04outputs/103_band_permutation_public.xlsx
        逐块下降量按数据集汇总（先对留出域取均值，再对种子给 95% t 区间），各数据集的平均光谱

运行方式:
    python code/103_band_permutation_public.py --data_root <公开数据根目录> --seed 20060515 --stage formal --n_jobs 2
    python code/103_band_permutation_public.py --data_root <公开数据根目录> --aggregate
"""

from __future__ import annotations

import argparse
import glob
import importlib
import itertools
import os
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.io as sio
from joblib import Parallel, delayed

import export_utils as eu

NDArray = npt.NDArray[Any]
m74: Any = importlib.import_module("74_multi_encoder_leakage")
m83: Any = importlib.import_module("83_symmetric_exposure")
m101: Any = importlib.import_module("101_exposure_dose_public")

STEM = "103_band_permutation_public"
STAGE = {"formal": 10, "pilot": 2}
CELL = ["dataset", "学习器", "块", "波长起", "波长止"]
# Indian Pines 220 个波段的中心波长（nm），取自数据仓库附带的 Calibration_Information_for_220_Channel_Data_Band_Set
# （doi:10.4231/R7RX991C）：(首, 末, 波段数)，四台光谱仪各一段，段与段的波长重叠。段内按首末等间隔内插，与原表相差不到
# 1 nm；原表 191、192 号印作 2260.22、2270.15，与前后间隔不符，内插值避开了这两处。
AVIRIS_PARTS = ((400.02, 696.50, 31), (686.91, 1282.55, 63), (1273.00, 1888.28, 63), (1883.24, 2498.96, 63))


def wavelengths(root: str, ds: str, p: int) -> NDArray:
    """各数据集的波长（nm）。Indian Pines 的数据文件不带波长，用 AVIRIS_PARTS。"""
    if ds == "corn_instr":
        axis = sio.loadmat(f"{root}/036_corn_nir_3instruments/corn.mat")["m5spec"][0, 0]["axisscale"]
        out = np.asarray(axis[1, 0], dtype=np.float64).ravel()
    elif ds == "tablet_instr":
        mat = sio.loadmat(f"{root}/037_tablet_nir_shootout2002/nir_shootout_2002.mat")
        axis = mat["calibrate_1"][0, 0]["axisscale"]
        out = np.asarray(axis[1, 0], dtype=np.float64).ravel()
    elif ds == "mango_season":
        head = pd.read_csv(f"{root}/041_mango_anderson_crossseason/NAnderson2020MendeleyMangoNIRData.csv", nrows=1)
        out = np.asarray([float(c) for c in head.columns if c.isdigit()])
    elif ds == "kiwifruit_season":
        head = pd.read_csv(f"{root}/012_kiwifruit_nir_drymatter/kiwifruit_dat.csv", nrows=1)
        out = np.asarray([float(c[1:]) for c in head.columns if c.startswith("X") and int(c[1:]) <= 1065])
    else:
        # 公开的校正版本去掉了水汽波段 104–108、150–163、220，剩 200 个
        dropped = {*range(104, 109), *range(150, 164), 220}
        full = np.concatenate([np.linspace(a, b, n) for a, b, n in AVIRIS_PARTS])
        out = np.asarray([full[b - 1] for b in range(1, 221) if b not in dropped])
    if len(out) != p:
        raise RuntimeError(f"{ds} 的波长个数 {len(out)} 与光谱 {p} 不符")
    return out


def episode_drops(
    kind: str, param: Any, pool: tuple[NDArray, NDArray], b: tuple[NDArray, NDArray], ep: Any, edges: NDArray, key: Any
) -> NDArray:
    """一个情节：未置换的宏 F1，后接逐块置换后的下降量。查询样本的各份副本一次预测。"""
    (x_pool, y_pool), (x_b, y_b), (sup, q) = pool, b, ep
    n_cls = int(y_b.max()) + 1
    si = np.concatenate(sup)
    rng = np.random.default_rng(key)
    copies = [x_b[q]]
    for lo, hi in itertools.pairwise(edges):
        x = x_b[q].copy()
        x[:, lo:hi] = x[rng.permutation(len(q)), lo:hi]
        copies.append(x)
    x_tr, y_tr = np.concatenate([x_pool, x_b[si]]), np.concatenate([y_pool, y_b[si]])
    pred, _ = m83.pooled_predict(kind, param, x_tr, y_tr, np.concatenate(copies), n_cls, m83.SVM_MAX_ITER)
    f1 = np.asarray([m83.macro_f1(y_b[q], p, n_cls) for p in pred.reshape(len(copies), len(q))])
    return np.concatenate([f1[:1], f1[0] - f1[1:]])


def run(args: argparse.Namespace, logger: eu.Logger) -> None:
    eu.set_random_seed(args.seed, logger)
    m101.check_files(args.data_root, logger)
    params = m101.load_params(m101.PARAMS_CSV)
    rows: list[dict[str, Any]] = []
    for ds in m74.DATASETS:
        doms, is_reg = m74.DATASETS[ds]["loader"](args.data_root, args.seed)
        for held in doms:
            got = m74.fold_arrays(doms, is_reg, held, args.k)
            if got is None:
                continue
            fa, dom_of_row = got
            in_a = m101.split_mask(fa, dom_of_row, held, args.seed, "row", None, args.k)
            yb = fa.yh[~in_a]
            classes = [c for c in fa.classes if int((yb == c).sum()) >= args.k + 2]
            if len(classes) < 3:
                continue
            dom_id = sorted(set(dom_of_row.tolist())).index(held)
            pos_s, pos_h = m83.to_positions(fa.ys, classes), m83.to_positions(fa.yh, classes)
            x_s, y_s = fa.xs[pos_s >= 0], pos_s[pos_s >= 0]
            rng = np.random.default_rng([args.seed, 101, m101.STREAM_CAP, dom_id])
            kept = m83.cap_per_class(y_s, m83.SRC_PER_CLASS, rng)
            use = ~in_a & (pos_h >= 0)
            b = (fa.xh[use], pos_h[use])
            eps = m74.kshot_episodes(b[1], list(range(len(classes))), args.k, args.reps, args.seed)
            wl = wavelengths(args.data_root, ds, fa.in_dim)
            step = int(np.ceil(fa.in_dim / args.blocks))
            edges = np.append(np.arange(0, fa.in_dim, step), fa.in_dim)
            for name in m83.KINDS:
                param = params[(ds, held, args.seed, name)]
                got_f1 = Parallel(n_jobs=args.n_jobs)(
                    delayed(episode_drops)(
                        m83.KINDS[name][0], param, (x_s[kept], y_s[kept]), b, ep, edges, [args.seed, 103, dom_id, j]
                    )
                    for j, ep in enumerate(eps)
                )
                mean = np.mean(np.asarray(got_f1), axis=0)
                logger.log(f"  [{name}] {ds} {held}：F1 {mean[0]:.4f}，最大下降 {mean[1:].max():.4f}")
                for i, d in enumerate(mean[1:]):
                    part = wl[edges[i] : edges[i + 1]]
                    ends = {"块": i, "波长起": part.min(), "波长止": part.max()}
                    head = {"dataset": ds, "held": held, "学习器": name, "种子": args.seed, "情节数": len(eps)}
                    rows.append({**head, **ends, "F1": mean[0], "下降量": d})
    suffix = "" if args.stage == "formal" else "__pilot"
    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"103_band__seed{args.seed}{suffix}.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    logger.log(f"  逐块结果 → {out}")


def mean_spectra(root: str) -> pd.DataFrame:
    """各数据集、各域的 SNV 平均光谱（种子取第一个正式种子，只影响芒果每季的抽样）。"""
    frames = []
    for ds in m74.DATASETS:
        doms, _ = m74.DATASETS[ds]["loader"](root, int(eu.RECOMMENDED_SEEDS[0]))
        for dom, (x, _) in doms.items():
            wl = wavelengths(root, ds, x.shape[1])
            frames.append(pd.DataFrame({"dataset": ds, "域": dom, "波长": wl, "SNV均值": m74.cdl.snv(x).mean(axis=0)}))
    return pd.concat(frames, ignore_index=True)


def aggregate(args: argparse.Namespace, logger: eu.Logger) -> None:
    files = [f for f in sorted(glob.glob(os.path.join(args.out_dir, "103_band__seed*.csv"))) if "__pilot" not in f]
    long = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if long.duplicated(["dataset", "held", "学习器", "种子", "块"]).any():
        raise RuntimeError("逐种子表里有重复的格")
    by_seed = long.groupby([*CELL, "种子"], sort=False)[["F1", "下降量"]].mean().reset_index()
    rows: list[dict[str, Any]] = []
    for key, s in by_seed.groupby(CELL, sort=False):
        ci = m101.seed_ci(s["下降量"])
        rows.append({**dict(zip(CELL, key, strict=True)), "F1": float(s["F1"].mean()), **ci})
    tab = pd.DataFrame(rows)
    pos = tab["均值"].clip(lower=0)
    tab["占正下降量"] = pos / pos.groupby([tab["dataset"], tab["学习器"]]).transform("sum")
    tab["名次"] = tab.groupby(["dataset", "学习器"])["均值"].rank(ascending=False, method="first").astype(int)
    top = tab[tab["名次"] <= 6].sort_values(["dataset", "学习器", "名次"])
    logger.log("\n【各数据集下降最大的 6 块】\n" + top.to_string(index=False))
    out = os.path.join(eu.OUTPUT_DIR, f"{STEM}.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        sheets = [("逐块按数据集", tab), ("平均光谱", mean_spectra(args.data_root)), ("长表", long)]
        for i, (name, frame) in enumerate(sheets):
            frame.to_excel(writer, sheet_name=eu.table_sheet_name(i, name), index=False)
    logger.log(f"汇总表 → {out}（{len(files)} 个种子）")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--data_root", default="05data")
    ap.add_argument("--out_dir", default=m101.SEED_DIR)
    ap.add_argument("--seed", type=int, default=eu.PILOT_SEED)
    ap.add_argument("--stage", choices=list(STAGE), default="pilot")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--blocks", type=int, default=40)
    ap.add_argument("--n_jobs", type=int, default=1)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    args.reps = STAGE[args.stage]
    logger = eu.get_logger(STEM)
    eu.log_experiment_header(logger, {"任务": "公开数据集的波段置换归因", **vars(args)})
    if args.aggregate:
        aggregate(args, logger)
    else:
        run(args, logger)
    logger.close()


if __name__ == "__main__":
    main()
