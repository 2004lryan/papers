"""100_half_reuse_apple.py: 苹果两年设计——同一个半数暴露编码器在见过的一半与没见过的一半上的差。

为什么:
    把留出域带标签的数据放进训练池，评估分数的抬高由两部分组成：编码器学到了留出域的真实结构（在没见过的
    果实上也成立），以及被评估的果实本身就在训练池里。S_half 编码器只见过留出年份随机对半后的 A 半。A、B 两半
    是同一批果实的随机划分，可以互换，所以同一个编码器「在 A 半上的分 − 在 B 半上的分」的期望，就是重复使用
    被评估果实带来的乐观偏差，规模为 n/2。R 编码器两半都没见过，它的同一个差应当为零，用来核对两半的难度；
    两个差相减再去掉这次划分碰巧造成的难度差。

做法:
    不训练。读 64 号已归档的权重（两年设计、canonical 预处理、α=0、K=5、5 个正式种子、2 个留出年份、6 个编码器族，
    臂 R、S_half、S_src），按模型卡核对权重的 SHA-256；用 64 号的 split_target_half 重现 A/B 划分，用 64 号的
    evaluate 在 A 半与 B 半上各评估 50 个情节（情节种子 S+i）。奇数个果实时 B 半多一个。

自检:
    B 半上的三个臂必须与 64 号正式逐种子表一致。归档值在另一种硬件上算出，浮点末位可能让个别果实换类，
    容差取 --tol（缺省 0.003）；任何一格超出即中止，不写结果表。

输出:
    04outputs/100_half_reuse_apple.xlsx
        表a 逐种子：各臂在 A 半、B 半的宏 F1、归档值与差
        表b 逐留出年份：种子均值、差值的种子 t 区间
        表c 按编码器族：两个留出年份的均值
    05logs/100_half_reuse_apple_YY-MM-DD_HHMMSS.log

运行方式:
    cd <项目根>
    python code/100_half_reuse_apple.py [--encoders cnn,mlp] [--device cpu]
    各族可分开跑（--part 名字），再用 --aggregate 合并。
    换种子重训后的权重用 --seeds 指定种子，权重与逐种子表须在同一项目根下。
"""

from __future__ import annotations

import argparse
import glob
import importlib
import os
import re
from typing import Any

import pandas as pd
import torch
import torch.nn as nn

import encoders as enc_lib
import export_utils as eu
from protonet import build_apple_data, build_year_region_data

m64: Any = importlib.import_module("64_leakage_controls")
bmc: Any = importlib.import_module("44_budget_matched_control")

OUT_STEM = "100_half_reuse_apple"
DESIGN = "two_year"
VARIANT = "canonical"
ARMS = {"R": "R_B", "S_half": "S_half", "S_src": "S_src_B"}  # 臂 → 64 号逐种子表里 B 半上的名字
HALVES = ("A", "B")
KEYS = ["编码器", "目标年份", "种子"]


def run_name(encoder: str, arm: str, seed: int, year: int) -> str:
    """64 号的权重目录名；一维卷积不带编码器段。"""
    seg = "" if encoder == "cnn" else f"_{encoder}"
    return f"64_{DESIGN}_{VARIANT}{seg}_{arm}_seed{seed}_fold{year}"


def load_encoder(encoder: str, arm: str, seed: int, year: int, device: torch.device) -> nn.Module:
    """按模型卡核对 SHA-256 后载入归档权重，返回 eval 状态的编码器。"""
    folder = os.path.join(eu.CHECKPOINT_DIR, run_name(encoder, arm, seed, year))
    path = os.path.join(folder, "best.pt")
    with open(os.path.join(folder, "model_card.md"), encoding="utf-8") as f:
        card = f.read()
    found = re.search(r"checkpoint_sha256:\s*([0-9a-f]{64})", card)
    if found is None or found.group(1) != eu.compute_sha256(path):
        raise RuntimeError(f"{folder}：权重与模型卡登记的 SHA-256 不一致")
    if "stage: formal" not in card:
        raise RuntimeError(f"{folder}：不是正式权重")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["state_dict"]
    if encoder in enc_lib.LINEAR_ENCODERS:
        enc: nn.Module = enc_lib.LinearProjEncoder(*(state[k].numpy() for k in ("mean", "scale", "weight")))
    else:
        enc = enc_lib.build_encoder(encoder, int(blob["n_bands"]), int(blob["feat_dim"]))
    enc.load_state_dict(state)
    return enc.to(device).eval()


def archived(encoder: str, seed: int) -> dict[tuple[str, int], float]:
    """64 号正式逐种子表里 B 半上三个臂的宏 F1（α=0）。"""
    seg = "" if encoder == "cnn" else f"__{encoder}"
    path = os.path.join(eu.OUTPUT_DIR, "formal_seeds", f"64_leakage__{DESIGN}__{VARIANT}{seg}__seed{seed}.xlsx")
    d = pd.read_excel(path, sheet_name=0)
    d = d[d["src_alpha"] == 0]
    return {(str(a), int(y)): float(v) for a, y, v in zip(d["臂"], d["目标年份"], d["F1均值"], strict=True)}


def run(args: argparse.Namespace, logger: eu.Logger) -> pd.DataFrame:
    device = torch.device(args.device)
    df = m64.load_data(VARIANT, logger)
    wl = eu.get_spectrum_columns(df)
    apple_data, year_data = build_apple_data(df, wl), build_year_region_data(df, wl)
    folds = m64.DESIGNS[DESIGN]
    rows: list[dict[str, Any]] = []
    for encoder in args.encoders.split(","):
        for seed in args.seeds:
            ref = archived(encoder, seed)
            half: dict[str, dict[int, dict[str, set[Any]]]] = {h: {} for h in HALVES}
            for year, cfg in folds.items():
                part_a, part_b = m64.split_target_half(apple_data, cfg["tgt"], seed + year)
                half["A"][year] = {str(m64.ELEM_INFO[e][1]): set(v) for e, v in part_a.items()}
                half["B"][year] = part_b
            ns = argparse.Namespace(
                seed=seed, reps=args.reps, alphas="0", design=DESIGN, data_variant=VARIANT, encoder=encoder, k_shot=5
            )
            for arm, b_name in ARMS.items():
                encs = {y: load_encoder(encoder, arm, seed, y, device) for y in folds}
                got = {
                    h: {
                        r["目标年份"]: r
                        for r in m64.evaluate(arm, encs, folds, year_data, ns, device, logger, half[h], f"{arm}@{h}")
                    }
                    for h in HALVES
                }
                for y in folds:
                    rows.append(
                        {
                            "编码器": encoder,
                            "目标年份": y,
                            "种子": seed,
                            "臂": arm,
                            "A半": got["A"][y]["F1均值"],
                            "B半": got["B"][y]["F1均值"],
                            "A半情节SD": got["A"][y]["F1情节SD"],
                            "B半情节SD": got["B"][y]["F1情节SD"],
                            "B半归档值": ref[(b_name, y)],
                            "A半果数": sum(len(v) for v in half["A"][y].values()),
                            "B半果数": sum(len(v) for v in half["B"][y].values()),
                        }
                    )
    out = pd.DataFrame(rows)
    out["A−B"] = out["A半"] - out["B半"]
    out["与归档之差"] = (out["B半"] - out["B半归档值"]).abs()
    logger.log(f"\n与归档值逐格比对：{len(out)} 格，最大差 {out['与归档之差'].max():.4f}，容差 {args.tol}")
    if (out["与归档之差"] > args.tol).any():
        raise RuntimeError("B 半上的结果没有复现归档值：\n" + out[out["与归档之差"] > args.tol].to_string())
    return out


def summarise(per: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """按 by 汇总：先在种子内对留出年份取均值，再对种子求均值与 t 区间。"""
    wide = per.pivot_table(index=KEYS, columns="臂", values=["A半", "B半", "A−B"])
    t = pd.DataFrame(
        {
            "S_half_A": wide[("A半", "S_half")],
            "S_half_B": wide[("B半", "S_half")],
            "R_A": wide[("A半", "R")],
            "R_B": wide[("B半", "R")],
            "S_src_B": wide[("B半", "S_src")],
            "重复使用(S_half: A−B)": wide[("A−B", "S_half")],
            "核对(R: A−B)": wide[("A−B", "R")],
        }
    )
    t["重复使用(扣除R)"] = t["重复使用(S_half: A−B)"] - t["核对(R: A−B)"]
    t["真实变化(S_half−R, B半)"] = t["S_half_B"] - t["R_B"]
    t["其余(S_src−S_half, B半)"] = t["S_src_B"] - t["S_half_B"]
    seed_level = (
        t.reset_index().groupby([*by, "种子"]).mean(numeric_only=True).drop(columns="目标年份", errors="ignore")
    )
    rows: list[dict[str, Any]] = []
    for key, s in seed_level.groupby(level=list(range(len(by)))):
        names = key if isinstance(key, tuple) else (key,)
        row: dict[str, Any] = {**dict(zip(by, names, strict=True)), "种子数": len(s)}
        for c in s.columns:
            row[c] = float(s[c].mean())
            if "(" in c:
                lo, hi = bmc._seed_t_interval([float(v) for v in s[c]])
                row[f"{c}_种子t区间"] = f"{lo:.4f}–{hi:.4f}"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--encoders", default=",".join(enc_lib.ENCODERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(eu.RECOMMENDED_SEEDS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--tol", type=float, default=0.003)
    ap.add_argument("--part", default="", help="只写逐种子部分表 100_half_reuse_apple__part_<名字>.csv")
    ap.add_argument("--aggregate", action="store_true", help="合并各部分表并写工作簿")
    args = ap.parse_args()
    logger = eu.get_logger(OUT_STEM)
    eu.log_experiment_header(logger, {"任务": "见过的一半与没见过的一半", **vars(args)})
    seed_dir = os.path.join(eu.OUTPUT_DIR, "formal_seeds")
    if args.aggregate:
        files = sorted(glob.glob(os.path.join(seed_dir, f"{OUT_STEM}__part_*.csv")))
        per = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        want = len(enc_lib.ENCODERS) * 2 * len(args.seeds) * len(ARMS)
        if len(per) != want or per.duplicated([*KEYS, "臂"]).any():
            raise RuntimeError(f"部分表应有 {want} 行且不重复，实有 {len(per)} 行")
    else:
        per = run(args, logger)
        if args.part:
            out = os.path.join(seed_dir, f"{OUT_STEM}__part_{args.part}.csv")
            per.to_csv(out, index=False)
            logger.log(f"部分表 → {out}")
            logger.close()
            return
    folds, fams = summarise(per, ["编码器", "目标年份"]), summarise(per, ["编码器"])
    logger.log("\n" + folds.to_string(index=False) + "\n\n" + fams.to_string(index=False))
    out = os.path.join(eu.OUTPUT_DIR, f"{OUT_STEM}.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for i, (name, frame) in enumerate([("逐种子", per), ("逐留出年份", folds), ("按编码器族", fams)]):
            frame.to_excel(writer, sheet_name=eu.table_sheet_name(i, name), index=False)
    logger.log(f"结果表 → {out}")
    logger.close()


if __name__ == "__main__":
    main()
