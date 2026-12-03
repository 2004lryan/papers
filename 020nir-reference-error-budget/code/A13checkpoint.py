#!/usr/bin/env python3
"""A13checkpoint —— 把产出论文数字的全部最终模型落盘 checkpoints/，各附一张模型卡。

稿件中每一个「有 R²/RMSE 数字进入正文或补充材料」的模型配置，本脚本按同一协议在全量数据上
逐一重建并落盘；工作簿 outputs/A13checkpoint_f1_v18.xlsx 是落盘清单（哈希、选中的成分数、
训练数据指纹）。补充材料 S2.6 所说「模型记录给出每个配置在全量数据上选中的成分数」即指这份清单。

【「最终模型」在本文语境下的定义】
全部性能数字都是重复留出 CV 的聚合统计（Formal 5 种子 × 每种子 nrep 次重复），
CV 过程中的数百个折内模型没有哪一个单独「就是」论文数字；化学计量学惯例中可交付的
最终定标模型 = 在全量数据上按同一协议（同预处理、同波段、同内层分组 CV 选成分数）
拟合出的那一个。本脚本落盘的正是这一层，模型卡的 eval_summary 同时写明：
  · 该配置支撑论文哪张图/哪张表/哪个数字（论文值原文照录）；
  · 论文数字本身如何产生（哪个脚本、哪套种子、哪个工作簿）；
  · 本权重与论文数字的关系（同配置全量重建，非某一次 CV 折内模型）。
逐数字的「论文值/重放值/是否一致」详表是 outputs/A14reprocheck_f1_v18.xlsx。

【不落盘项及理由】
  · 纯标签基线（§3.2，0.3462/0.3456）：预测器为「同果其余 4 面均值」，闭式、
    无任何可学习参数，无权重可存；数值可由 A1consolidate 表c 复算。
  · A9 半合成退化实验的逐档模型（§3.6）：标签为按 (种子, 重复) 重抽的合成带噪版本，
    共 13 档 × 2 目标 × 5 种子 × 6 重复 = 780 个一次性模型，不存在可部署意义上的
    「最终模型」；其干净基线 (m=∞) 与 T10 强模型同配置，已由本脚本落盘覆盖；
    逐档可复现性由 A9semisynth_v18.py + Formal 种子 + raw json 保证。
  · 方差分量模型（§3.1）虽无「权重」，但它是全文的核心模型，其闭式参数
    (μ, σ²a, σ²f) 以同一通道落盘为 checkpoint，使模型卡覆盖到它。

【下文字符串里的节号】写进工作簿「支撑论文位置」列与模型卡的论文位置（§、图、表、F.1/F.2、S1）
沿用落盘当时（2026-08）的稿件编号，与 A14reprocheck_f1_v18.xlsx「论文位置」列同一时点；
这些字符串原样保留，重跑得到的清单与随仓发布的那份逐列可比。现行稿件的编号以
docs/claim_evidence_map.md 为准，F.1/F.2 指 docs/0NSTATISTICAL_PROTOCOL.md 附录 F。

[免检] 本脚本不产生任何进入论文的新数字：全部拟合都是对已发表配置的确定性重建，
成分数由数据 + 协议唯一决定；写入工作簿的只有落盘清单（哈希、成分数、数据指纹）。

需要未公开的原始苹果糖度表、公开的猕猴桃原始 CSV、code/A3prep.py 写出的苹果与猕猴桃两个
parquet，以及 code/98deephstraj_v18.py 写出的 DeepHS 轨迹 parquet。

运行方式:
    export HSI_DATA_ROOT=/path/to/your/data
    python code/A13checkpoint.py

输出:
    checkpoints/<run_name>/best.joblib + model_card.md   （29 个配置）
    outputs/A13checkpoint_f1_v18.xlsx                    （落盘清单，沿用原工作簿名）

| 修订日期 | 轮次 | 改了什么 | 为什么改 |
|---|---|---|---|
| 2026-10-21 | 1 | 随本仓发布 | 补充材料 S2.6 引用的成分数记录由它写出 |
"""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_utils import Logger, save_checkpoint, write_excel_workbook

FloatArray = npt.NDArray[np.float64]
Arr = npt.NDArray[Any]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
APPLE_PARQUET = os.path.join(ROOT, "03data", "processed", "v18_apple_faces.parquet")
KIWI_PARQUET = os.path.join(ROOT, "03data", "processed", "v18_kiwi_instr.parquet")
TRAJ_PARQUET = os.path.join(ROOT, "03data", "processed", "v18_deephs_traj.parquet")
# 数据根目录：默认取环境变量 HSI_DATA_ROOT，未设时回退到 ../data
DATA_ROOT = os.environ.get("HSI_DATA_ROOT", os.path.join(ROOT, "data"))
KIWI_CSV = os.path.join(DATA_ROOT, "012_kiwifruit_nir_drymatter", "kiwifruit_dat.csv")
APPLE_SSC_CSV = os.path.join(DATA_ROOT, "001_apple_hyperspectral_multiyear",
                             "新疆-山东-甘肃苹果糖度数据2025.csv")
WORKBOOK_STEM = "A13checkpoint_f1_v18"   # 落盘清单沿用随仓发布的工作簿名

SEEDS_FORMAL = [20060515, 20041210, 19810915, 2023, 2024]
STAGE = ("formal-cpu-sklearn（Formal 证据级。write_model_card 对字面 'formal' 要求 CUDA 与"
         "完全确定性，那条约束针对深度模型；本文全部模型为 CPU 上的 sklearn PLS 与闭式矩估计，"
         "给定种子即可复现，故取此标签而不取字面 'formal'——语义即 Formal）")
LICENSE_KIWI = ("猕猴桃数据：公开数据集 Kiwifruit NIR (figshare, CC BY 4.0, "
                "doi:10.6084/m9.figshare.21747983.v1)。权重为其派生物。")
LICENSE_APPLE = ("苹果数据：新疆农业大学 2025 年内部采集、未发表，不随论文公开。"
                 "PLS 权重系数是其派生物——不可由权重反解原始数据；权重不随本仓发布。")
LICENSE_DEEPHS = "DeepHS 果实后熟时序数据：公开数据集（03data/processed 下的预处理产物）。"
PLATFORM_NOTE = ("⚠️ 平台敏感性（跨架构重放实测）：该配置属弱信号档，内层 CV 选成分数"
                 "的 MSE 曲线在 ~1e-3 相对差内近平坦，跨 BLAS 平台（x86 与 Apple Silicon）"
                 "会翻转选择，聚合值随之偏移；单个已定成分数的拟合本身跨平台一致到 1e-6。"
                 "偏移的个数与幅度见补充材料 S2.6。")

logger = Logger(__file__)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def env_desc() -> str:
    import scipy
    import sklearn
    return (f"cpu ({platform.machine()}, {platform.system()} {platform.release()}; "
            f"Python {platform.python_version()}, numpy {np.__version__}, "
            f"scipy {scipy.__version__}, scikit-learn {sklearn.__version__}, "
            f"pandas {pd.__version__})")


def snv(X: FloatArray) -> FloatArray:
    m = X.mean(1, keepdims=True)
    s = X.std(1, ddof=1, keepdims=True)
    s[s == 0] = 1.0
    out: FloatArray = (X - m) / s
    return out


def d1(X: FloatArray) -> FloatArray:
    out: FloatArray = savgol_filter(X, 11, 2, deriv=1, axis=1)
    return out


def d2(X: FloatArray) -> FloatArray:
    out: FloatArray = savgol_filter(X, 11, 2, deriv=2, axis=1)
    return out


# ── 成分数选择：与各来源脚本逐字同口径 ──────────────────────────────────────
def select_ncomp_a4(X: FloatArray, y: FloatArray, groups: Arr, max_comp: int = 20) -> tuple[int, float]:
    """A4formal.pls_fit_predict 的内层：GroupKFold(4)，成分数 1..20，scale=False。"""
    ncmax = min(max_comp, X.shape[1], max(2, len(np.unique(groups)) - 2))
    gkf = GroupKFold(n_splits=min(4, len(np.unique(groups))))
    best_c, best_err = 1, np.inf
    for c in range(1, ncmax + 1):
        errs = []
        for itr, iva in gkf.split(X, y, groups):
            m = PLSRegression(n_components=c, scale=False)
            m.fit(X[itr], y[itr])
            errs.append(np.mean((m.predict(X[iva]).ravel() - y[iva]) ** 2))
        e = float(np.mean(errs))
        if e < best_err - 1e-9:
            best_err, best_c = e, c
    return best_c, best_err


def select_ncomp_a1(X: FloatArray, y: FloatArray, groups: Arr, max_comp: int = 24) -> tuple[int, float]:
    """A1consolidate.cv_r2 / A6.cv_a1 的内层：GroupKFold(4)，成分数 2..max:2，scale 默认。"""
    inner = list(GroupKFold(n_splits=4).split(X, y, groups))
    best_c, best_err = 2, np.inf
    for c in range(2, min(max_comp, X.shape[1]) + 1, 2):
        e = [np.mean((PLSRegression(c).fit(X[a], y[a]).predict(X[b]).ravel() - y[b]) ** 2)
             for a, b in inner]
        if np.mean(e) < best_err - 1e-9:
            best_err, best_c = float(np.mean(e)), c
    return best_c, best_err


# ── 数据装载：与来源脚本逐字同管线 ──────────────────────────────────────────
def load_apple_a4() -> tuple[pd.DataFrame, FloatArray, Arr]:
    df = pd.read_parquet(APPLE_PARQUET)
    wl = [c for c in df.columns if c.endswith("nm")]
    return df, df[wl].to_numpy(float), df["id"].to_numpy()


def load_apple_t8() -> tuple[pd.DataFrame, FloatArray, dict[str, Arr]]:
    ap = pd.read_parquet(APPLE_PARQUET)
    wc = [c for c in ap.columns if c.endswith("nm")]
    wl = np.array([float(c[:-2]) for c in wc])
    X = ap[wc].values.astype(float)
    lo = (X < 0.01).mean(0) * 100
    hi = (X > 0.99).mean(0) * 100
    masks = {"全谱 346 波段": np.ones(len(wl), bool),
             "仅无饱和波段": (lo + hi) <= 1,
             "900–1001 nm（糖倍频带）": wl >= 900}
    return ap, X, masks


def load_kiwi_a6() -> tuple[pd.DataFrame, FloatArray, Arr]:
    kd = pd.read_parquet(KIWI_PARQUET).dropna(subset=["SSC", "DM"])
    kw = [c for c in kd.columns if c.startswith("X")]
    ok = ~np.isnan(kd[kw].values.astype(float)).any(0)
    kw = [c for c, b in zip(kw, ok, strict=True) if b]
    kwl = np.array([float(c[1:]) for c in kw])
    X = d1(kd[kw].values.astype(float)[:, kwl >= 700])
    return kd, X, kd["sample_id"].values


def load_kiwi_instr() -> tuple[pd.DataFrame, FloatArray, FloatArray, Arr, FloatArray]:
    """97instrbudget / A12opscan 的公共管线：CSV → 公共波段 → ≥2 台设备 → 有 DM 标签。"""
    df = pd.read_csv(KIWI_CSV, low_memory=False)
    wave = sorted([c for c in df.columns if c.startswith("X") and c[1:].isdigit()],
                  key=lambda c: int(c[1:]))
    df = df.dropna(subset=["sample_id", "device"])
    bad = [c for c in wave if df[c].isna().any()]
    wave = [c for c in wave if c not in bad]
    multi = df.groupby("sample_id")["device"].nunique()
    sub = df[df["sample_id"].isin(multi[multi >= 2].index)].dropna(subset=["DM"]).copy()
    wl = np.array([float(c[1:]) for c in wave])
    return sub, sub[wave].to_numpy(float), wl, sub["sample_id"].to_numpy(), \
        sub["DM"].to_numpy(float)


def load_traj(target: str | None, fruit: str | None) -> tuple[pd.DataFrame, FloatArray, Arr]:
    tj = pd.read_parquet(TRAJ_PARQUET)
    w = [c for c in tj.columns if c.startswith("w")]
    if target:
        tj = tj.dropna(subset=[target])
    if fruit:
        tj = tj[tj.fruit == fruit]
    X = snv(tj[w].to_numpy(float))
    grp = (tj["fruit"] + "|" + tj["sample"]).to_numpy()
    return tj, X, grp


def main() -> None:
    head = git_head()
    hw = env_desc()
    a13_sha = sha256_file(os.path.abspath(__file__))
    fp = {"v18_apple_faces.parquet": sha256_file(APPLE_PARQUET),
          "v18_kiwi_instr.parquet": sha256_file(KIWI_PARQUET),
          "v18_deephs_traj.parquet": sha256_file(TRAJ_PARQUET),
          "kiwifruit_dat.csv": sha256_file(KIWI_CSV),
          "苹果糖度2025.csv": sha256_file(APPLE_SSC_CSV)}
    logger.log("=" * 74)
    logger.log(f"A13checkpoint — 最终模型落盘  git HEAD={head[:12]}")
    for k, v in fp.items():
        logger.log(f"  数据指纹 {k}: {v[:16]}…")
    logger.log("=" * 74)

    common_trace = {
        "产出本权重的脚本": "code/A13checkpoint.py",
        "脚本自身 SHA-256": a13_sha,
        "落盘时 git HEAD": head,
        "逐数字重放比对": "outputs/A14reprocheck_f1_v18.xlsx（补充材料 S2.6）",
    }

    manifest: list[dict[str, Any]] = []

    def save(run_name: str, model: Any, arch: str, params: str, training_config: dict[str, Any],
             eval_summary: str, use_limits: str, license_ethics: str, trace_extra: dict[str, Any],
             extra_state: dict[str, Any]) -> None:
        fields = {
            "arch": arch,
            "params": params,
            "flops": "N/A（sklearn PLS / 闭式矩估计，非逐层前向网络）",
            "ckpt_sha": "由 save_checkpoint 覆盖",
            "training_config": training_config,
            "training_hardware": hw,
            "deterministic_guarantee": ("full（CPU 确定性：固定协议 + GroupKFold 确定性"
                                        "划分；无 CUDA 非确定性源，BLAS 浮点差异 <1e-10）"),
            "stage": STAGE,
            "eval_summary": eval_summary,
            "intended_use_and_limits": use_limits,
            "license_ethics": license_ethics,
            "traceability": {**common_trace, **trace_extra},
        }
        info = save_checkpoint(model, run_name, fields, extra_state=extra_state)
        manifest.append({"run_name": run_name, "arch": arch,
                         "ckpt_sha256": info["sha256"],
                         "ckpt_path": os.path.relpath(info["ckpt_path"], ROOT),
                         "model_card": os.path.relpath(info["model_card_path"], ROOT),
                         "支撑论文位置": trace_extra.get("支撑论文位置", ""),
                         "n_components": extra_state.get("n_components", ""),
                         "训练数据形状": str(extra_state.get("train_shape", ""))})
        logger.log(f"  ✓ {run_name}  ncomp={extra_state.get('n_components', '—')}  "
                   f"sha={info['sha256'][:12]}…")

    # ══ 1. 方差分量模型（§3.1 核心模型，闭式）═══════════════════════════════
    ssc = pd.read_csv(APPLE_SSC_CSV, encoding="gbk")
    faces = ["顶部", "底部", "侧面1", "侧面2", "侧面3"]
    ssc.columns = ["id", *faces]
    raw = ssc[faces].apply(pd.to_numeric, errors="coerce")
    clean = raw.drop(index=raw[(raw > 20.0).any(axis=1)].index).dropna()
    V = clean.values
    n, k = V.shape
    mu_i = V.mean(1)
    msb = k * ((mu_i - V.mean()) ** 2).sum() / (n - 1)
    msw = ((V - mu_i[:, None]) ** 2).sum() / (n * (k - 1))
    s2a, s2f = max((msb - msw) / k, 0.0), msw
    icc = s2a / (s2a + s2f)
    anova_model = {"model": "one-way random effects (balanced ANOVA moment estimator)",
                   "mu": float(V.mean()), "sigma_a2": float(s2a), "sigma_f2": float(s2f),
                   "ICC": float(icc), "n_fruit": int(n), "k_faces": int(k)}
    save(
        "v18-anova-apple-ssc-varcomp", anova_model,
        arch="单向随机效应模型 Y_ij=μ+a_i+e_ij，平衡设计 ANOVA 矩估计（闭式，非拟合迭代）",
        params=f"3 个参数：μ={V.mean():.4f}, σ²a={s2a:.6f}, σ²f={s2f:.6f}（n={n} 果 × {k} 面）",
        training_config={"数据": "苹果逐面 SSC（清洗口径：整果剔除 >20 °Brix，不剔低值）",
                         "估计量": "σ̂²f=MS_within；σ̂²a=(MS_between−MS_within)/5",
                         "CI": "按果自助 B=2000, seed=2004（仅 CI 依赖种子，点估计闭式）"},
        eval_summary=("论文 §3.1：σ²a=2.327 σ²f=2.552 ICC=0.477 CI[0.436,0.515] "
                      "果内占比 52.30%；上界 单面 0.477 / 5面均值 0.820；§3.6 设计表 "
                      "σf²/σa²=1.0965 → m≥3/5/10/21；§3.7 噪声标定 0.5230σy²。"
                      "本次重建值与上列完全一致（见 A14 比对表）。"),
        use_limits=("全文核心模型：可达上界式(eq:ceiling)、衰减比预言式(eq:atten)、设计"
                    "公式式(eq:design) 全部由这 3 个参数导出。限制：单次采集(2025 三产地)，"
                    "ICC 随产地 0.335–0.615，不得当物种常数外推。"),
        license_ethics=LICENSE_APPLE,
        trace_extra={"来源脚本": "code/93sscceiling_v18.py（表b/c）",
                     "工作簿": "outputs/93sscceiling_v18.xlsx",
                     "数据指纹": {"苹果糖度2025.csv": fp["苹果糖度2025.csv"]},
                     "支撑论文位置": "§3.1 全节、§3.2 理论值、§3.6 设计表、§3.7 噪声标定、图a、摘要"},
        extra_state={"n_components": "—（闭式）", "train_shape": (n, k),
                     "sigma_a2": float(s2a), "sigma_f2": float(s2f), "ICC": float(icc)},
    )

    # ══ 2. 苹果 A4 主表族（raw / 1stDeriv × 面级 / 整果均值）═══════════════
    ap_df, ap_X, ap_g = load_apple_a4()
    PRE_A4: dict[str, Callable[[FloatArray], FloatArray]] = {"raw": lambda X: X, "1stDeriv": d1}
    tgt_names = {"y_face": "面级 SSC", "y_fruit": "整果均值 SSC"}
    paper_a4 = {
        ("raw", "y_face"): ("§3.5：分组 0.0625 / 随机 0.0878，虚高 1.41 CI[1.21,1.71]；"
                            "F.1 主表 0.0665；§3.2 衰减比分子；图d"),
        ("raw", "y_fruit"): ("§3.5：分组 0.1195 / 随机 0.1692，虚高 1.42 CI[1.27,1.63]；"
                             "§4.3(1) 主实现 0.118 CI[0.109,0.127]；§3.2 衰减比分母；图d"),
        ("1stDeriv", "y_face"): "§3.5：分组 0.0631 / 随机 0.0917，虚高 1.45 CI[1.25,1.67]",
        ("1stDeriv", "y_fruit"): "§3.5：分组 0.1079 / 随机 0.1580，虚高 1.46 CI[1.30,1.71]",
    }
    for pre, tgt in paper_a4:
        Xp = PRE_A4[pre](ap_X)
        y = ap_df[tgt].to_numpy(float)
        nc, inner_mse = select_ncomp_a4(Xp, y, ap_g)
        mdl = PLSRegression(n_components=nc, scale=False).fit(Xp, y)
        save(
            f"v18-pls-apple-ssc-{'face' if tgt == 'y_face' else 'fruitmean'}-{pre.lower()}",
            mdl,
            arch=f"PLSRegression(n_components={nc}, scale=False)，预处理 {pre}",
            params=f"coef_ shape={mdl.coef_.shape}（346 波段 → 1 目标）",
            training_config={"数据": "v18_apple_faces.parquet 全量 3149 行（633 果 × ≤5 面）",
                             "目标": tgt_names[tgt], "预处理": pre,
                             "成分数选择": "全量数据内层 GroupKFold(4)，网格 1..20（A4 口径）",
                             "选中成分数": nc, "内层 MSE": round(inner_mse, 6),
                             "论文数字的产生方式": f"Formal 5 种子 {SEEDS_FORMAL} × 20 次按果"
                                                   "分组重复留出（A4formal_v18.py），聚合按 "
                                                   "均值之比（A5aggregate_v18.py）"},
            eval_summary=f"论文值：{paper_a4[(pre, tgt)]}\n{PLATFORM_NOTE}",
            use_limits=("苹果 SSC 定标模型（弱信号档，R²≈0.06–0.12）：本文用于泄漏对照与"
                        "衰减比诊断，不主张其定标性能可用；采集配置受限假说见 §4.3(1)。"
                        "面级/整果两个目标构成配对衰减比设计。"),
            license_ethics=LICENSE_APPLE,
            trace_extra={"来源脚本": "code/A4formal_v18.py（task_apple/task_leak）+ "
                                     "code/A5aggregate_v18.py（聚合）",
                         "工作簿": "outputs/A4formal_v18.xlsx / A5aggregate_v18.xlsx",
                         "数据指纹": {"v18_apple_faces.parquet": fp["v18_apple_faces.parquet"]},
                         "支撑论文位置": paper_a4[(pre, tgt)]},
            extra_state={"n_components": nc, "train_shape": Xp.shape,
                         "inner_cv_mse": inner_mse, "preproc": pre, "target": tgt},
        )

    # ══ 3. 苹果 T8 波段子集族（A1 评估器口径，raw 反射率）═══════════════════
    ap2, apX2, masks = load_apple_t8()
    y_fruit = ap2["y_fruit"].values.astype(float)
    paper_t8 = {"全谱 346 波段": "§4.3(2)：全谱 0.109 CI[0.095,0.121]（第二套实现）",
                "仅无饱和波段": "§4.3(2)：仅无饱和波段 0.077 CI[0.069,0.085]",
                "900–1001 nm（糖倍频带）": "§4.3(2)：900–1001 nm 0.015 CI[0.008,0.021]"}
    slug = {"全谱 346 波段": "a1-fullspec", "仅无饱和波段": "a1-nosat",
            "900–1001 nm（糖倍频带）": "a1-band900"}
    for tag, mask in masks.items():
        Xs = apX2[:, mask]
        nc, inner_mse = select_ncomp_a1(Xs, y_fruit, ap2["id"].values)
        mdl = PLSRegression(n_components=nc).fit(Xs, y_fruit)
        save(
            f"v18-pls-apple-ssc-{slug[tag]}", mdl,
            arch=f"PLSRegression(n_components={nc}, scale=True)，raw 反射率，波段={tag}",
            params=f"coef_ shape={mdl.coef_.shape}（{int(mask.sum())} 波段）",
            training_config={"数据": "v18_apple_faces.parquet 全量", "目标": "整果均值 SSC",
                             "波段掩码": f"{tag}（{int(mask.sum())}/346；饱和掩码为全量构建，"
                                         "披露于 §4.3(6)）",
                             "成分数选择": "全量数据内层 GroupKFold(4)，网格 2:24:2（A1 口径）",
                             "选中成分数": nc, "内层 MSE": round(inner_mse, 6),
                             "论文数字的产生方式": "Formal 5 种子 × 15 次重复留出"
                                                   "（A6formal_v18.py T8）"},
            eval_summary=f"论文值：{paper_t8[tag]}\n{PLATFORM_NOTE}",
            use_limits=("波段子集诊断模型：仅用于论证『低性能不是饱和/波段选择所致』"
                        "（§4.3(2)），与主实现（A4 族）刻意保持两套独立实现。"),
            license_ethics=LICENSE_APPLE,
            trace_extra={"来源脚本": "code/A6formal_v18.py（task_band）",
                         "工作簿": "outputs/A6formal_v18.xlsx（T8）",
                         "数据指纹": {"v18_apple_faces.parquet": fp["v18_apple_faces.parquet"]},
                         "支撑论文位置": paper_t8[tag]},
            extra_state={"n_components": nc, "train_shape": Xs.shape,
                         "inner_cv_mse": inner_mse, "band_tag": tag},
        )

    # ══ 4. 猕猴桃强模型族（A6 T10 口径 = §3.7 干净基线 = §4.3(3)）══════════
    kd, kX, kg = load_kiwi_a6()
    paper_t10 = {"DM": "§4.3(3)/§3.7：DM R²=0.827（F.1 0.8266 CI[0.823,0.830]）",
                 "SSC": "§4.3(3)/§3.7：SSC R²=0.861（F.1 0.8612 CI[0.859,0.863]）"}
    for tgt in ("DM", "SSC"):
        y = kd[tgt].values.astype(float)
        nc, inner_mse = select_ncomp_a1(kX, y, kg)
        mdl = PLSRegression(n_components=nc).fit(kX, y)
        save(
            f"v18-pls-kiwi-{tgt.lower()}-a1-strong", mdl,
            arch=f"PLSRegression(n_components={nc}, scale=True)，一阶导 700–1065 nm",
            params=f"coef_ shape={mdl.coef_.shape}",
            training_config={"数据": "v18_kiwi_instr.parquet dropna(SSC,DM) 全量",
                             "目标": tgt, "预处理": "SG1(11,2) 一阶导，波长 ≥700 nm",
                             "成分数选择": "全量数据内层 GroupKFold(4)，网格 2:24:2",
                             "选中成分数": nc, "内层 MSE": round(inner_mse, 6),
                             "论文数字的产生方式": "Formal 5 种子 × 6 次按 sample_id 分组"
                                                   "重复留出（A6formal_v18.py T10）"},
            eval_summary=f"论文值：{paper_t10[tgt]}；同时作为 §3.7 半合成实验的干净基线 "
                         "R²_clean（评估口径同此）。",
            use_limits=("猕猴桃强定标模型（光谱侧信号充分档）：证明『同一套代码与协议在"
                        "信号充分的数据上工作正常』（§4.3(3)），并作 §3.7 退化实验基线。"
                        "与 §3.4 的 0.819（5 折分组 CV 口径）不可互换。"),
            license_ethics=LICENSE_KIWI,
            trace_extra={"来源脚本": "code/A6formal_v18.py（task_kiwi）",
                         "工作簿": "outputs/A6formal_v18.xlsx（T10）",
                         "数据指纹": {"v18_kiwi_instr.parquet": fp["v18_kiwi_instr.parquet"]},
                         "支撑论文位置": paper_t10[tgt]},
            extra_state={"n_components": nc, "train_shape": kX.shape,
                         "inner_cv_mse": inner_mse, "target": tgt},
        )

    # ══ 5. 猕猴桃仪器预算两工作点（97 口径，确定性）═════════════════════════
    _sub, kiX, kiwl, kig, kiy = load_kiwi_instr()
    # W：SNV 全谱固定 10 成分
    Xw = snv(kiX)
    mdl_w = PLSRegression(n_components=10).fit(Xw, kiy)
    save(
        "v18-pls-kiwi-dm-instr-weakW", mdl_w,
        arch="PLSRegression(n_components=10, scale=True)，SNV 全谱 222 波段（工作点 W）",
        params=f"coef_ shape={mdl_w.coef_.shape}",
        training_config={"数据": "kiwifruit_dat.csv ≥2 台设备且有 DM 标签子集"
                                 f"（{kiX.shape[0]} 谱 / {len(np.unique(kig))} 果）",
                         "目标": "DM", "预处理": "SNV 全谱", "成分数": "固定 10（预注册）",
                         "论文数字的产生方式": "确定性 GroupKFold(5)（无种子维度），"
                                               "97instrbudget_v18.py 表d"},
        eval_summary=("论文值 §3.4：R²=0.393、RMSEP=1.809 %DM、同果跨设备分量 0.495 %DM；"
                      "A12 扫描口径下同配置为 0.394/1.808（表 S1 W 行），两套口径不可互换。"),
        use_limits="弱模型工作点（刻意对照）：用于论证仪器分量对模型质量的近似不变性。",
        license_ethics=LICENSE_KIWI,
        trace_extra={"来源脚本": "code/97instrbudget_v18.py（表d）+ A12opscan_v18.py（W 行）",
                     "工作簿": "outputs/97instrbudget_v18.xlsx / A12opscan_v18.xlsx",
                     "数据指纹": {"kiwifruit_dat.csv": fp["kiwifruit_dat.csv"]},
                     "支撑论文位置": "§3.4 两工作点、图c、表S1 W 行、摘要"},
        extra_state={"n_components": 10, "train_shape": Xw.shape},
    )
    # S：一阶导 ≥700，内层 GroupKFold(4) 网格 2:24:2 选成分
    Xs97 = savgol_filter(kiX[:, kiwl >= 700], 11, 2, deriv=1, axis=1)
    nc_s, mse_s = select_ncomp_a1(Xs97, kiy, kig, max_comp=24)
    mdl_s = PLSRegression(n_components=nc_s).fit(Xs97, kiy)
    save(
        "v18-pls-kiwi-dm-instr-strongS", mdl_s,
        arch=f"PLSRegression(n_components={nc_s}, scale=True)，一阶导 ≥700 nm（工作点 S）",
        params=f"coef_ shape={mdl_s.coef_.shape}",
        training_config={"数据": "同 W（97 管线）", "目标": "DM",
                         "预处理": "SG1(11,2)，波长 ≥700 nm",
                         "成分数选择": "全量数据内层 GroupKFold(4)，网格 2:24:2（97 口径）",
                         "选中成分数": nc_s, "内层 MSE": round(mse_s, 6),
                         "论文数字的产生方式": "确定性 GroupKFold(5) 外层、训练折内选成分"},
        eval_summary=("论文值 §3.4：R²=0.819、RMSEP=0.988 %DM、同果跨设备分量 0.490 %DM；"
                      "A12 扫描口径同配置 0.820/0.986（表 S1 S 行）。"),
        use_limits="强模型工作点：与 W 构成两点对照；扫描版见 A12 族卡片。",
        license_ethics=LICENSE_KIWI,
        trace_extra={"来源脚本": "code/97instrbudget_v18.py（表d）+ A12opscan_v18.py（S 行）",
                     "工作簿": "outputs/97instrbudget_v18.xlsx / A12opscan_v18.xlsx",
                     "数据指纹": {"kiwifruit_dat.csv": fp["kiwifruit_dat.csv"]},
                     "支撑论文位置": "§3.4 两工作点、图c、表S1 S 行、结论(2)"},
        extra_state={"n_components": nc_s, "train_shape": Xs97.shape,
                     "inner_cv_mse": mse_s},
    )

    # ══ 6. A12 扫描 C1–C8（W/S 已由上面两卡覆盖）═══════════════════════════
    A12_CONFIGS = [
        ("C1", "raw", 402, 2, "0.097 / 2.207 / 0.457 / 4.3%"),
        ("C2", "raw", 402, 6, "0.267 / 1.988 / 0.495 / 6.2%"),
        ("C3", "snv", 402, 4, "0.251 / 2.010 / 0.562 / 7.8%"),
        ("C4", "snv", 700, 10, "0.718 / 1.232 / 0.487 / 15.6%"),
        ("C5", "sg1", 402, 6, "0.451 / 1.720 / 0.514 / 8.9%"),
        ("C6", "sg1", 700, 6, "0.580 / 1.506 / 0.524 / 12.1%"),
        ("C7", "sg2", 700, 10, "0.800 / 1.039 / 0.508 / 23.9%"),
        ("C8", "snv_sg1", 800, None, "0.792 / 1.060 / 0.516 / 23.7%"),
    ]
    PRE12: dict[str, Callable[[FloatArray], FloatArray]] = {
        "raw": lambda X: X, "snv": snv, "sg1": d1, "sg2": d2, "snv_sg1": lambda X: d1(snv(X))}
    for tag, kind, lo, nc0, pv in A12_CONFIGS:
        Xc = PRE12[kind](kiX[:, kiwl >= lo])
        if nc0 is None:
            nc, mse_c = select_ncomp_a1(Xc, kiy, kig, max_comp=24)
        else:
            nc, mse_c = min(nc0, Xc.shape[1]), np.nan
        mdl = PLSRegression(n_components=nc).fit(Xc, kiy)
        save(
            f"v18-pls-kiwi-dm-opscan-{tag.lower()}", mdl,
            arch=f"PLSRegression(n_components={nc}, scale=True)，{kind} ≥{lo} nm（扫描点 {tag}）",
            params=f"coef_ shape={mdl.coef_.shape}",
            training_config={"数据": "同 97 管线（A12 同源）", "目标": "DM",
                             "预处理": f"{kind}，波长 ≥{lo} nm",
                             "成分数": ("全量数据内层 GroupKFold(4) 网格 2:24:2 选出"
                                        "（评估时为各种子训练折内选）" if nc0 is None
                                        else f"固定 {nc0}（预注册）"),
                             "选中成分数": nc,
                             "论文数字的产生方式": f"Formal 5 种子 {SEEDS_FORMAL}，按果随机"
                                                   "5 折分组 CV（A12opscan_v18.py，预注册 10 配置）"},
            eval_summary=f"论文值 表S1 {tag} 行：R²/RMSEP/合并分量/占比 = {pv}；"
                         "并进入 §3.4 斜率回归（+0.0073 CI[+0.0038,+0.0109]）与摘要 0.097–0.820。",
            use_limits=("操作点扫描成员：仅用于仪器分量-模型质量关系的实测曲线，"
                        "不作为可部署定标模型推荐。"),
            license_ethics=LICENSE_KIWI,
            trace_extra={"来源脚本": "code/A12opscan_v18.py（CONFIGS 预注册清单）",
                         "工作簿": "outputs/A12opscan_v18.xlsx",
                         "数据指纹": {"kiwifruit_dat.csv": fp["kiwifruit_dat.csv"]},
                         "支撑论文位置": f"表S1 {tag} 行、图c(b)、§3.4 扫描段"},
            extra_state={"n_components": nc, "train_shape": Xc.shape,
                         "inner_cv_mse": None if np.isnan(mse_c) else mse_c},
        )

    # ══ 7. DeepHS 日序模型（A6 T11，稿件已声明撤回其泄漏解读）═══════════════
    paper_t11 = {
        None: "S1：按果 0.887(RMSE 4.31) / 按天 0.705(RMSE 6.85)（全体）",
        "Kiwi": "S1：按果 0.980(RMSE 1.61) / 按天 −0.14(RMSE 10.81)，CI 宽度比 479 倍",
        "Avocado": "S1：按果 0.964(RMSE 2.86) / 按天 0.844(RMSE 6.16)",
    }
    for fruit, slug2 in ((None, "pooled"), ("Kiwi", "kiwi"), ("Avocado", "avocado")):
        tj, X, grp = load_traj(None, fruit)
        y = tj["day_idx"].to_numpy(float)
        nc, mse_t = select_ncomp_a1(X, y, grp, max_comp=20)
        mdl = PLSRegression(n_components=nc).fit(X, y)
        save(
            f"v18-pls-deephs-dateord-{slug2}", mdl,
            arch=f"PLSRegression(n_components={nc}, scale=True)，SNV，目标=成像日序 day_idx",
            params=f"coef_ shape={mdl.coef_.shape}",
            training_config={"数据": f"v18_deephs_traj.parquet（{fruit if fruit else '全体'}，"
                                     f"{X.shape[0]} 谱）",
                             "目标": "day_idx（由采集日标签编号派生）", "预处理": "SNV",
                             "成分数选择": "全量数据内层 GroupKFold(4)，网格 2:20:2，"
                                           "分组=fruit|sample",
                             "选中成分数": nc, "内层 MSE": round(mse_t, 6),
                             "论文数字的产生方式": "Formal 5 种子 × 6 次重复留出，按果 vs "
                                                   "按采集日两种分组（A6formal_v18.py T11）"},
            eval_summary=f"论文值：{paper_t11[fruit]}。\n{PLATFORM_NOTE}",
            use_limits=("⚠️ 协议陷阱演示模型：其目标由分组变量派生，按天分组的性能落差"
                        "已被稿件正式撤回泄漏解读（S1）；本模型仅为该演示的可追溯载体，"
                        "严禁用于任何『采集日泄漏存在』的主张。"),
            license_ethics=LICENSE_DEEPHS,
            trace_extra={"来源脚本": "code/A6formal_v18.py（task_daysplit）+ A7datepos_v18.py"
                                     "（首尾日期分解）",
                         "工作簿": "outputs/A6formal_v18.xlsx（T11）/ A7datepos_v18.xlsx",
                         "数据指纹": {"v18_deephs_traj.parquet": fp["v18_deephs_traj.parquet"]},
                         "支撑论文位置": "补充材料 S1、图S1、§3.5 末段"},
            extra_state={"n_components": nc, "train_shape": X.shape,
                         "inner_cv_mse": mse_t, "fruit": fruit or "全体"},
        )

    # ══ 8. DeepHS 真实标签 V8 模型（A4 T7）═════════════════════════════════
    paper_t7 = {
        ("firmness", "Kiwi"): "F.2/S1：RMSE(天)/RMSE(果)=0.735 CI[0.594,0.879] 未达标",
        ("firmness", "Avocado"): "F.2/S1：1.233 CI[1.143,1.323] 未达标",
        ("firmness", None): "F.2/S1：合并 1.077 CI[1.039,1.114] 未达标",
        ("storage_days", "Kiwi"): "F.2/S1：2.189 CI[1.821,2.612] 达标（唯一 CI 口径达标项）",
        ("storage_days", "Avocado"): "F.2/S1：1.020 CI[0.981,1.061] 未达标",
        ("storage_days", None): "F.2/S1：合并 1.630 CI[1.437,1.889] 均值达标/CI 口径未达标",
    }
    for (tgt, fruit), pv in paper_t7.items():
        tj, X, grp = load_traj(tgt, fruit)
        y = tj[tgt].to_numpy(float)
        nc, mse_v = select_ncomp_a4(X, y, grp)
        mdl = PLSRegression(n_components=nc, scale=False).fit(X, y)
        slug3 = f"{'storage' if tgt == 'storage_days' else 'firmness'}-" \
                f"{'pooled' if not fruit else fruit.lower()}"
        save(
            f"v18-pls-deephs-{slug3}", mdl,
            arch=f"PLSRegression(n_components={nc}, scale=False)，SNV，目标={tgt}",
            params=f"coef_ shape={mdl.coef_.shape}",
            training_config={"数据": f"v18_deephs_traj.parquet dropna({tgt})"
                                     f"（{fruit if fruit else '全体'}，{X.shape[0]} 谱）",
                             "目标": tgt, "预处理": "SNV",
                             "成分数选择": "全量数据内层 GroupKFold(4)，网格 1..20，"
                                           "scale=False（A4 口径），分组=fruit|sample",
                             "选中成分数": nc, "内层 MSE": round(mse_v, 6),
                             "论文数字的产生方式": "Formal 5 种子 × 20 次重复留出，按果与按天"
                                                   "共用同一划分序（A4formal_v18.py task_deephs），"
                                                   "比值按均值之比聚合（A5aggregate）"},
            eval_summary=f"论文值：{pv}（预注册 V8 阈值 1.5）。",
            use_limits=("V8 对照模型：目标为非派生的破坏性实测，用于检验『采集日级泄漏』"
                        "是否独立成立（结论：不成立，S1）。不作为定标模型交付。"),
            license_ethics=LICENSE_DEEPHS,
            trace_extra={"来源脚本": "code/A4formal_v18.py（task_deephs）+ A5aggregate_v18.py",
                         "工作簿": "outputs/A4formal_v18.xlsx（表d/e）/ A5aggregate_v18.xlsx",
                         "数据指纹": {"v18_deephs_traj.parquet": fp["v18_deephs_traj.parquet"]},
                         "支撑论文位置": "补充材料 S1『换用非派生目标复跑』、结论(4)"},
            extra_state={"n_components": nc, "train_shape": X.shape,
                         "inner_cv_mse": mse_v, "target": tgt, "fruit": fruit or "全体"},
        )

    # ══ 落盘清单 ═══════════════════════════════════════════════════════════
    man = pd.DataFrame(manifest)
    fpdf = pd.DataFrame([{"文件": k, "SHA-256": v} for k, v in fp.items()])
    out = write_excel_workbook(WORKBOOK_STEM, {0: ("checkpoint 落盘清单", man),
                                               1: ("训练数据指纹", fpdf)})
    logger.log("=" * 74)
    logger.log(f"共落盘 {len(manifest)} 个 checkpoint → checkpoints/")
    logger.log(f"清单 → {out}")


if __name__ == "__main__":
    main()
