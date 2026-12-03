#!/usr/bin/env python3
"""A3prep —— 把原始 CSV 收敛成分析脚本读取的预处理产物。

两段，各写一个 parquet 到 `03data/processed/`：

  1. prep_apple → v18_apple_faces.parquet —— 苹果逐面 SSC + 配对光谱
     （A4formal、A6formal、A8meta、A11derived、A13checkpoint、A15maskcheck、A17designtable 读它；
     93/94/95/96、A1consolidate、A2forensicfix、A8meta 与 A13checkpoint 直接读原始苹果表）。
     只对未公开的原始苹果数据运行：
     `$HSI_DATA_ROOT/001_apple_hyperspectral_multiyear/` 下没有那两份原始表时跳过本段。
  2. prep_kiwi  → v18_kiwi_instr.parquet  —— 猕猴桃仪器侧子集（公开数据）。
     97instrbudget、A12opscan、A1consolidate 与 A13checkpoint 直接读原始 CSV；A6formal、A8meta、
     A9semisynth、A11derived、A13checkpoint、A16retrainterm、A18maskreplay 读本段写出的 parquet，
     重跑这几个脚本之前须先跑本脚本：

    export HSI_DATA_ROOT=/path/to/your/data   # 含 012_kiwifruit_nir_drymatter/kiwifruit_dat.csv
    python code/A3prep.py

本文件即完整的预处理步骤，数据处理部分逐行照录原步骤；原步骤末尾另写数据卡，发布版的
数据卡在 docs/，这里不再生成，只把数据卡「样本统计」一节用到的计数写进日志。清洗口径与各分析脚本
一致，不引入任何新的过滤或变换：
  · 苹果：剔除含 SSC > 20 °Brix 的整果（生理上限约 18–20，超出即录入错误）；不剔除 < 5 °Brix 的
          低值；仅保留 5 面参考测定完整者（作用于参考值表，配对光谱表因个别面缺谱另少若干行）。
  · 猕猴桃：dropna(sample_id, device)；剔除在全部 5 台设备上都缺的 24 个波段（1068–1137 nm），
          取公共可用区间；波段列存为 float32。
样本统计见 docs/ 下两份数据卡；数据卡里记的产物 SHA-256 会随 pandas/pyarrow 写入的版本元数据
而变，核对内容请比样本统计。

[免检] parquet + zstd 压缩 —— 纯传输格式选择，不影响任何数字结果。

| 修订日期 | 轮次 | 改了什么 | 为什么改 |
|---|---|---|---|
| 2026-10-14 | 1 | 随本仓发布 prep_kiwi 一段 | 上列读猕猴桃 parquet 的脚本不发布它就无法从公开数据重跑 |
| 2026-10-21 | 2 | 补上 prep_apple 一段；没有原始苹果表时跳过 | 苹果数据卡的预处理流程指针指向这一段，代码随之发布 |
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_utils import Logger

# 数据根目录：默认取环境变量 HSI_DATA_ROOT，未设时回退到 ../data
DATA_ROOT = os.environ.get("HSI_DATA_ROOT", os.path.join(os.path.dirname(__file__), "..", "data"))
D001 = os.path.join(DATA_ROOT, "001_apple_hyperspectral_multiyear")
D012 = os.path.join(DATA_ROOT, "012_kiwifruit_nir_drymatter", "kiwifruit_dat.csv")
OUT = "03data/processed"

FACE_COLS = ["顶部", "底部", "侧面1", "侧面2", "侧面3"]
IMPOSSIBLE_HI = 20.0
# prep_apple 读的两份原始表
APPLE_RAW = ("新疆-山东-甘肃苹果糖度数据2025.csv",
             "新疆-山东-甘肃苹果光谱数据2025.csv")

logger = Logger(__file__)


# ── 1. 苹果逐面 ────────────────────────────────────────────────────────
def prep_apple() -> None:
    ssc_p = os.path.join(D001, "新疆-山东-甘肃苹果糖度数据2025.csv")
    spec_p = os.path.join(D001, "新疆-山东-甘肃苹果光谱数据2025.csv")

    ssc = pd.read_csv(ssc_p, encoding="gbk")
    ssc.columns = ["id"] + FACE_COLS  # noqa: RUF005
    raw = ssc[FACE_COLS].apply(pd.to_numeric, errors="coerce")
    keep = raw.drop(index=raw[(raw > IMPOSSIBLE_HI).any(axis=1)].index).dropna()
    ssc_long = (ssc.loc[keep.index, ["id"]].join(keep)
                .melt(id_vars="id", var_name="face", value_name="ssc"))
    ssc_long["key"] = ssc_long["id"].astype(str) + "-" + ssc_long["face"]

    spec = pd.read_csv(spec_p)
    wl_cols = [c for c in spec.columns if c.endswith("nm")]
    spec["key"] = spec["实际苹果编号"].astype(str)

    df = ssc_long.merge(spec[["key"] + wl_cols], on="key", how="inner")  # noqa: RUF005
    fruit_mean = df.groupby("id")["ssc"].transform("mean")
    df["y_face"] = df["ssc"]
    df["y_fruit"] = fruit_mean
    df["y_dev"] = df["ssc"] - fruit_mean

    out = os.path.join(OUT, "v18_apple_faces.parquet")
    df.to_parquet(out, index=False, compression="zstd")
    logger.log(f"[苹果] {len(df)} 行 / {df['id'].nunique()} 果 / {len(wl_cols)} 波段 → {out}"
               f"  {os.path.getsize(out)/1e6:.1f} MB")

    wl = [float(c[:-2]) for c in wl_cols]          # 列名形如 391.09nm
    n_ref = len(ssc_long)
    n_nospec = int((~ssc_long["key"].isin(spec["key"])).sum())
    logger.log(f"  参考值表 {ssc_long['id'].nunique()} 果 × 5 面 = {n_ref} 条；配上光谱 {len(df)} 条"
               f"（{n_nospec} 个面没有对应谱）；波长 {min(wl):.0f}–{max(wl):.0f} nm；"
               f"SSC {df['ssc'].min():.1f}–{df['ssc'].max():.1f} °Brix")


# ── 2. 猕猴桃仪器侧 ───────────────────────────────────────────────────
def prep_kiwi() -> None:
    df = pd.read_csv(D012, low_memory=False)
    wave = sorted([c for c in df.columns if c.startswith("X") and c[1:].isdigit()],
                  key=lambda c: int(c[1:]))
    df = df.dropna(subset=["sample_id", "device"])
    bad = [c for c in wave if df[c].isna().any()]   # 1068–1137 nm：5 台设备全缺
    wave = [c for c in wave if c not in bad]
    keep_cols = [c for c in ("sample_id", "device", "DM", "SSC") if c in df.columns] + wave
    sub = df[keep_cols].copy()
    for c in wave:
        sub[c] = sub[c].astype("float32")           # 传输体积减半，精度远超 PLS 需要

    out = os.path.join(OUT, "v18_kiwi_instr.parquet")
    sub.to_parquet(out, index=False, compression="zstd")
    n_dev = sub.groupby("sample_id")["device"].nunique()
    logger.log(f"[猕猴桃] {len(sub)} 谱 / {sub['sample_id'].nunique()} 果 / {len(wave)} 波段"
               f"（剔除全缺波段 {len(bad)} 个）→ {out}  {os.path.getsize(out)/1e6:.1f} MB")
    logger.log(f"  其中 {(n_dev >= 2).sum()} 个果由 ≥2 台设备扫描，{(n_dev == 5).sum()} 个果被 5 台全扫")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    if all(os.path.isfile(os.path.join(D001, f)) for f in APPLE_RAW):
        prep_apple()
    else:
        logger.log(f"[苹果] 跳过：{D001} 下没有原始糖度表与光谱表（未公开数据）")
    prep_kiwi()


if __name__ == "__main__":
    main()
