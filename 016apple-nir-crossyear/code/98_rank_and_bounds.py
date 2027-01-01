"""98_rank_and_bounds.py: 只读归档结果表的六项复算（排名、挑选偏差、秩相关、三种情形的排名及其重复、主估计量）。

为什么:
    现稿图 4 的无泄漏排名只放了原型网络、只用支持样本的 SVM 与 PLS-DA、最近质心，没有放把源域与支持样本合在
    一起训练的基线；那是方法比较里读者最先会问的对照。命题 2 给出「在留出域上从 M 个候选里挑一个」的偏差上界，
    要有实测的偏差与它并排。现稿 3.1 节说抬高量随域间差异变化，要有一个定量的核对。各项都只读已归档的结果表，
    不训练、不重新评估。

各项:
    ① 排名：无暴露排名 = 原型网络(R)、SVM 与 PLS-DA(源域选参)、最近质心，另加合并 SVM 与合并 PLS-DA（82 号
      「标度」路径的无暴露臂：源域池 + K 个支持样本，标度只在训练集上拟合）。有暴露排名把前三条换成
      原型网络(S_src)、SVM 与 PLS-DA(留出域选参)，合并基线与最近质心不变。分别记不加与加合并基线时的第一名。
      苹果各路线用的是种子 S+i 的同一批单面情节，公开数据集用的是 74 号路线面板的同一批情节。
    ② 挑选偏差：82 号「交叉验证重用」表里「选参情节最高分 − 同一候选在另一批评估情节上的成绩」。给定留出域的样本，
      两批情节独立同分布，这个差的期望就是从 M 个候选里取最高分的偏差。上界两种：
        有界情形  sqrt(ln M / (2 N))，宏 F1 在 [0, 1] 内即成立，N 是选参情节数；
        代入情形  s·sqrt(2 ln M / N)，s 取 83 号评估情节上的标准差（K=5）。标准差不等于次高斯参数，
                  所以这一列是代入的近似值，不是严格上界。
    ③ 秩相关：公开数据集 16 个留出域上，MMD²（源域与留出域的 SNV 光谱）、评估样本数与各对照的 Spearman 相关，
      按编码器族分开；同时按数据集去中心后再算一次（数据集内部的相关）。
    ④ 三种情形的排名：83 号 B 半评估（K=5，合并学习器的超参数在源域上选），原型网络与合并学习器都没见过、只有原型
      网络见过、都见过留出域 A 半时各谁第一。① 的合并 SVM 固定 C=10、有暴露的一侧是全量暴露，两者不可并读；
      方法排名的结论以 ④ 为准，① 只说明现稿图 4 缺合并基线。
    ⑤ 主估计量 S_half−R^h：芒果给按取样点（主）、按行、按采收批三种对半。推断以数据集为重抽单位：数据集均值的 t 区间、
      精确符号翻转检验、逐个去掉一个数据集；75 号 infer 的混合效应并列，簇只有 5—6 个时它的区间偏窄。
    ⑥ ④ 的重复：五个公开数据集上，编码器重新训练、合并学习器的源域重抽之后（101 号）再排一次，与第一遍并列；另给
      原型网络与其余最好一条之差的种子配对区间，看「排第一」是不是只差在末位。

输入:
    04outputs/75_leakage_generality_summary.xlsx、82_chemometric_paths.xlsx、83_symmetric_exposure.xlsx、
    74_multi_encoder_leakage.xlsx、91_mango_half_unit.xlsx、101_exposure_dose_public.xlsx

输出:
    04outputs/98_rank_and_bounds.xlsx
        表a 逐格排名；表b 排名计数；表c 逐留出域挑选偏差；表d 挑选偏差汇总；表e 秩相关
        表f、g 三种情形的排名；表h 主估计量逐域值；表i 数据集层推断；表j 混合效应
        表k、l 五个公开数据集上三种情形的排名，两遍运行各算一次
    05logs/98_rank_and_bounds_YY-MM-DD_HHMMSS.log

运行方式:
    cd <项目根>
    python code/98_rank_and_bounds.py
"""

from __future__ import annotations

import importlib
import itertools
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

import export_utils as eu

m74: Any = importlib.import_module("74_multi_encoder_leakage")
m75: Any = importlib.import_module("75_leakage_generality_summary")
m83: Any = importlib.import_module("83_symmetric_exposure")

OUT_STEM = "98_rank_and_bounds"
KEYS = ["dataset", "held", "K"]
FREE = ["原型网络(R)", "SVM(源域选参)", "PLS-DA(源域选参)", "最近质心"]
EXPO = ["原型网络(S_src)", "SVM(留出域选参)", "PLS-DA(留出域选参)", "最近质心"]
POOLED = {"Pooled-SVM": "合并SVM", "Pooled-PLS-DA": "合并PLS-DA"}
K_LIST = (1, 5, 10, 20)
IP_SET = "indianpines_spatial"
MANGO = "mango_season"
MANGO_UNITS = {"pair": "取样点（主）", "row": "行", "pop": "采收批"}  # 91 号的三种对半单位
SCOPES: dict[str, list[str]] = {
    "主口径（苹果两年设计 + 公开数据集）": ["apple_two_year", *m74.DATASETS],
    "主口径去掉 Indian Pines": ["apple_two_year", *[d for d in m74.DATASETS if d != IP_SET]],
}
N_TUNE = 20  # 71、74、76 号的选参情节数
SHOT_ROUTE = {"SVM-Kshot": ("SVM", "SVM(仅支持)"), "PLS-DA-Kshot": ("PLS-DA", "PLS-DA(仅支持)")}
SD_K = 5  # 83 号的 K
CONTRASTS = ("Δ_rep", "Δ_half", "Δ_seen", "Δ_rep_B")


def read(stem: str, key: str) -> pd.DataFrame:
    """按表名里的关键字读一张归档表；找不到或不唯一即中止。"""
    path = os.path.join(eu.OUTPUT_DIR, f"{stem}.xlsx")
    names = [s for s in pd.ExcelFile(path).sheet_names if key in str(s)]
    if len(names) != 1:
        raise RuntimeError(f"{stem} 里含「{key}」的表有 {len(names)} 张")
    return pd.read_excel(path, sheet_name=names[0])


def family(route: str) -> str:
    """路线名去掉括号里的写法，得到方法名。"""
    return route.split("(")[0]


def rank_tables(logger: eu.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐格排名与计数。"""
    d = read("75_leakage_generality_summary", "逐域排序")
    p = read("82_chemometric_paths", "逐留出域对照")
    p = p[p["路径"] == "标度"].rename(columns={"数据集": "dataset", "留出域": "held"})
    p = p.pivot_table(index=KEYS, columns="学习器", values="无暴露", aggfunc="first").rename(columns=POOLED)
    d = d.merge(p.reset_index(), on=KEYS, how="left", validate="one_to_one")
    names = list(POOLED.values())
    lost = d[d[names].isna().any(axis=1)]
    if len(lost):
        raise RuntimeError(f"有 {len(lost)} 格缺合并基线：{lost[KEYS].to_string()}")
    out = d[[*KEYS, *FREE, *EXPO[:3], *names]].copy()
    out["无暴露第一"] = d[FREE].idxmax(axis=1)
    out["有暴露第一"] = d[EXPO].idxmax(axis=1)
    out["无暴露第一(含合并)"] = d[[*FREE, *names]].idxmax(axis=1)
    out["有暴露第一(含合并)"] = d[[*EXPO, *names]].idxmax(axis=1)
    for tag in ("", "(含合并)"):
        out[f"第一名改变{tag}"] = out[f"无暴露第一{tag}"].map(family) != out[f"有暴露第一{tag}"].map(family)
        free = [*FREE, *names] if tag else FREE
        expo = [*EXPO, *names] if tag else EXPO
        out[f"最佳值抬升{tag}"] = d[expo].max(axis=1) - d[free].max(axis=1)
    rows: list[dict[str, Any]] = []
    for scope, sets in SCOPES.items():
        base = out[out["dataset"].isin(sets) & out["K"].isin(K_LIST)]
        for k in [*K_LIST, "合计"]:
            s = base if k == "合计" else base[base["K"] == k]
            for tag in ("", "(含合并)"):
                first = s[f"无暴露第一{tag}"].map(family)
                rows.append(
                    {
                        "口径": scope,
                        "K": k,
                        "是否含合并基线": bool(tag),
                        "格数": len(s),
                        "无暴露时原型网络第一": int((first == "原型网络").sum()),
                        "无暴露第一的分布": "；".join(f"{a} {b}" for a, b in first.value_counts().items()),
                        "第一名改变": int(s[f"第一名改变{tag}"].sum()),
                        "改变后第一为原型网络(S_src)": int(
                            (s[f"第一名改变{tag}"] & (s[f"有暴露第一{tag}"] == EXPO[0])).sum()
                        ),
                        "最佳值抬升均值": float(s[f"最佳值抬升{tag}"].mean()),
                    }
                )
    cnt = pd.DataFrame(rows)
    logger.log("\n【排名计数】\n" + cnt.to_string(index=False))
    return out, cnt


def selection_tables(logger: eu.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐留出域的挑选偏差、两种上界，以及汇总。"""
    c = read("82_chemometric_paths", "表c")
    c = c.rename(columns={"数据集": "dataset", "留出域": "held", "选参最高分−评估成绩": "实测偏差"})
    c = c[c["dataset"].isin(SCOPES["主口径（苹果两年设计 + 公开数据集）"]) & c["K"].isin(K_LIST)].copy()
    sd = read("83_symmetric_exposure", "逐种子长表")
    sd = sd.groupby(["dataset", "held", "K", "路线"])["F1情节SD"].apply(lambda v: float(np.sqrt(np.mean(v**2))))
    rows: list[dict[str, Any]] = []
    for _, r in c.iterrows():
        kind, route = SHOT_ROUTE[str(r["学习器"])]
        m = len(m74.SK_KINDS[kind][1])
        s = sd.get((r["dataset"], r["held"], SD_K, route), float("nan")) if r["K"] == SD_K else float("nan")
        rows.append(
            {
                **{k: r[k] for k in ("dataset", "held", "K", "学习器", "种子数", "评估情节成绩", "选参情节最高分")},
                "实测偏差": float(r["实测偏差"]),
                "候选数M": m,
                "选参情节数N": N_TUNE,
                "有界情形上界": float(np.sqrt(np.log(m) / (2 * N_TUNE))),
                "情节标准差": s,
                "代入情形": s * float(np.sqrt(2 * np.log(m) / N_TUNE)),
            }
        )
    per = pd.DataFrame(rows)
    agg: list[dict[str, Any]] = []
    for (lr, k), s in per.groupby(["学习器", "K"]):
        t = stats.ttest_1samp(s["实测偏差"], 0.0)
        agg.append(
            {
                "学习器": lr,
                "K": k,
                "留出域数": len(s),
                "实测偏差均值": float(s["实测偏差"].mean()),
                "实测偏差最小": float(s["实测偏差"].min()),
                "实测偏差最大": float(s["实测偏差"].max()),
                "为正留出域": int((s["实测偏差"] > 0).sum()),
                "单样本t检验p": float(t.pvalue),
                "候选数M": int(s["候选数M"].iloc[0]),
                "有界情形上界": float(s["有界情形上界"].iloc[0]),
                "代入情形均值": float(s["代入情形"].mean()),
                "代入情形最小": float(s["代入情形"].min()),
                "实测不超过代入的留出域": int((s["实测偏差"] <= s["代入情形"]).sum()) if k == SD_K else None,
            }
        )
    tab = pd.DataFrame(agg)
    logger.log("\n【挑选偏差】\n" + tab.to_string(index=False))
    return per, tab


def corr_table(logger: eu.Logger) -> pd.DataFrame:
    """抬高量与域间差异、评估样本数的 Spearman 相关。"""
    a = read("74_multi_encoder_leakage", "逐折对照")
    long = read("74_multi_encoder_leakage", "长格式")
    full = long[long["臂"] == "R"].groupby(["dataset", "held"]).agg(mmd2=("mmd2", "mean"), n全部=("n_eval", "first"))
    n_b = long[long["臂"] == "R_B"].groupby(["dataset", "held"])["n_eval"].mean().rename("nB半")
    a = a.merge(full.join(n_b).reset_index(), on=["dataset", "held"], how="left", validate="many_to_one")
    rows: list[dict[str, Any]] = []
    for enc, s in a.groupby("编码器"):
        for con in CONTRASTS:
            for var in ("mmd2", "n全部" if con == "Δ_rep" else "nB半"):
                v = s[[con, var, "dataset"]].dropna()
                rho = stats.spearmanr(v[var], v[con])
                ranks = v[[var, con]].rank()
                inner = ranks - ranks.groupby(v["dataset"]).transform("mean")
                n_ds = v["dataset"].nunique()
                r_in = float(np.corrcoef(inner[var], inner[con])[0, 1])
                rows.append(
                    {
                        "编码器": enc,
                        "对照": con,
                        "自变量": var,
                        "留出域数": len(v),
                        "数据集数": n_ds,
                        "Spearman": float(rho.statistic),
                        "p": float(rho.pvalue),
                        "数据集内秩相关": r_in,
                    }
                )
    tab = pd.DataFrame(rows)
    logger.log("\n【秩相关】\n" + tab.to_string(index=False))
    return tab


def rank_b_half(logger: eu.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """83 号的 B 半评估上重排：都没见过留出域、只有原型网络见过 A 半、都见过 A 半。

    合并 SVM 与合并 PLS-DA 的超参数都在源域上从候选里选，见过与没见过的路线始终在同一批没进训练的样本上比。
    """
    d = read("83_symmetric_exposure", "逐留出域排名")
    rest = [r for r in m83.ROUTES_FREE if r != m83.PROTO_FREE]
    cases = {
        "都没见过": list(m83.ROUTES_FREE),
        "只有原型网络见过": [m83.PROTO_EXPO, *rest],
        "都见过": [*m83.ROUTES_EXPO, *m83.ROUTES_REF],
    }
    out = d[["编码器", *KEYS, *m83.ROUTES_FREE, *m83.ROUTES_EXPO]].copy()
    for name, routes in cases.items():
        out[f"{name}：第一"] = d[routes].idxmax(axis=1).map(m83.FAMILY)
        out[f"{name}：原型网络名次"] = d[routes].rank(axis=1, ascending=False, method="min")[routes[0]]
    rows: list[dict[str, Any]] = []
    for scope, sets in SCOPES.items():
        for enc, s in out[out["dataset"].isin(sets)].groupby("编码器", sort=False):
            base = s["都没见过：第一"]
            for name in cases:
                first = s[f"{name}：第一"]
                rows.append(
                    {
                        "口径": scope,
                        "编码器": enc,
                        "情形": name,
                        "留出域数": len(s),
                        "原型网络第一": int((first == m83.PROTO).sum()),
                        "原型网络平均名次": float(s[f"{name}：原型网络名次"].mean()),
                        "第一名与都没见过时不同": int((first != base).sum()),
                        "第一的分布": "；".join(f"{a} {b}" for a, b in first.value_counts().items()),
                    }
                )
    cnt = pd.DataFrame(rows)
    logger.log("\n【B 半上三种情形的排名】\n" + cnt.to_string(index=False))
    return out, cnt


def rank_two_runs(logger: eu.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    """五个公开数据集上，三种情形的排名用两遍运行各算一次（芒果按行，K=5）。

    第一遍：原型网络取 74 号，合并学习器取 83 号；第二遍：两者都取 101 号（同一套种子、同样的划分与情节，编码器重新
    训练，合并学习器的源域限量重抽）。只用支持样本的参照与训练无关，两遍共用 83 号的值。逐格记第一名、原型网络与
    其余路线里最好一条的差，以及这个差按种子配对的 95% t 区间。
    """
    cell = ["编码器", "dataset", "held", "种子"]
    chk = read("101_exposure_dose_public", "与74号对账").rename(columns={"方法": "编码器"})
    names = {0.0: m83.PROTO_FREE, 1.0: m83.PROTO_EXPO}
    proto = {
        run: chk.assign(路线=chk["比例"].map(names)).pivot(index=cell, columns="路线", values=col)
        for run, col in (("第一遍", "74号"), ("第二遍", "B半全类别F1"))
    }
    old = read("83_symmetric_exposure", "逐种子长表")
    old = old[old["dataset"].isin(list(m74.DATASETS)) & (old["K"] == SD_K)]
    old = old.pivot(index=cell[1:], columns="路线", values="F1")
    new = read("101_exposure_dose_public", "长表")
    new = new[(new["task"] == "dose") & (new["单位"] == "row") & new["比例"].isin(list(names))]
    new = new[new["方法"].str.startswith("合并")]
    arm = new["比例"].map({0.0: m83.ARM_FREE, 1.0: m83.ARM_EXPO})
    new = new.assign(路线=[m83.route_pool(n.removeprefix("合并"), a) for n, a in zip(new["方法"], arm, strict=True)])
    new = new.pivot(index=cell[1:], columns="路线", values="B半全类别F1")
    pooled = {"第一遍": old, "第二遍": new.join(old[list(m83.ROUTES_REF)])}
    rest = [r for r in m83.ROUTES_FREE if r != m83.PROTO_FREE]
    cases = {
        "都没见过": list(m83.ROUTES_FREE),
        "只有原型网络见过": [m83.PROTO_EXPO, *rest],
        "都见过": [*m83.ROUTES_EXPO, *m83.ROUTES_REF],
    }
    rows: list[dict[str, Any]] = []
    for run, p in proto.items():
        d = p.reset_index().merge(pooled[run].reset_index(), on=cell[1:], how="left", validate="many_to_one")
        need = sorted({r for v in cases.values() for r in v})
        if d[need].isna().any().any():
            raise RuntimeError(f"{run} 有缺格")
        for (enc, ds, held), s in d.groupby(cell[:3], sort=False):
            for name, routes in cases.items():
                m = s[routes].mean()
                rival = str(m.iloc[1:].idxmax())
                lo, hi = m74._t_interval([float(v) for v in s[routes[0]] - s[rival]])
                rows.append(
                    {
                        "运行": run,
                        "编码器": enc,
                        "dataset": ds,
                        "held": held,
                        "情形": name,
                        "种子数": len(s),
                        "第一": m83.FAMILY[str(m.idxmax())],
                        "其余最好": m83.FAMILY[rival],
                        "原型网络F1": float(m.iloc[0]),
                        "其余最好F1": float(m[rival]),
                        "原型网络减其余最好": float(m.iloc[0] - m[rival]),
                        "差下限": lo,
                        "差上限": hi,
                    }
                )
    out = pd.DataFrame(rows)
    cnt_rows: list[dict[str, Any]] = []
    for scope, drop in (("五个公开数据集", ""), ("去掉 Indian Pines", IP_SET)):
        for (enc, name, run), s in out[out["dataset"] != drop].groupby(["编码器", "情形", "运行"], sort=False):
            lead = s["原型网络减其余最好"]
            cnt_rows.append(
                {
                    "口径": scope,
                    "编码器": enc,
                    "情形": name,
                    "运行": run,
                    "留出域数": len(s),
                    "原型网络第一": int((lead > 0).sum()),
                    "其中差的区间不含0": int((s["差下限"] > 0).sum()),
                    "原型网络落后且区间不含0": int((s["差上限"] < 0).sum()),
                    "差的均值": float(lead.mean()),
                    "第一的分布": "；".join(f"{a} {b}" for a, b in s["第一"].value_counts().items()),
                }
            )
    cnt = pd.DataFrame(cnt_rows)
    logger.log("\n【三种情形的排名，两遍运行】\n" + cnt.to_string(index=False))
    return out, cnt


def dataset_level(values: pd.Series, groups: pd.Series) -> dict[str, Any]:
    """以数据集为重抽单位：数据集均值的 t 区间、精确符号翻转检验、逐个去掉一个数据集的均值范围。"""
    m = values.groupby(groups).mean()
    v = m.to_numpy(dtype=np.float64)
    n = len(v)
    half = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    flips = np.abs((signs * v).mean(axis=1))
    loo = [float(np.delete(v, i).mean()) for i in range(n)]
    return {
        "数据集数": n,
        "为正数据集": int((v > 0).sum()),
        "数据集均值最小": float(v.min()),
        "数据集均值最大": float(v.max()),
        "最大的数据集": str(m.idxmax()),
        "数据集均值的均值": float(v.mean()),
        "数据集t区间下": float(v.mean() - half),
        "数据集t区间上": float(v.mean() + half),
        "符号翻转双侧p": float((flips >= abs(v.mean()) - 1e-12).mean()),
        "去一个数据集后最小": min(loo),
        "去一个数据集后最大": max(loo),
    }


def main_effect(logger: eu.Logger) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """主估计量 S_half−R^h：芒果三种对半单位并列，按取样点为主；推断以数据集为单位，另给 75 号的混合效应。"""
    d = read("75_leakage_generality_summary", "逐留出域对照")[["dataset", "held", "编码器", "Δ_half"]].copy()
    m = read("91_mango_half_unit", "逐留出季对照")
    wide = m.pivot(index=["留出季", "编码器"], columns="半分单位", values="Δ_half").reset_index()
    wide = wide.rename(columns={"留出季": "held"}).assign(dataset=MANGO)
    d = d.merge(wide, on=["dataset", "held", "编码器"], how="left")
    is_mango = d["dataset"] == MANGO
    for unit in MANGO_UNITS:
        if d.loc[is_mango, unit].isna().any():
            raise RuntimeError(f"芒果有留出季缺 {unit} 单位的结果")
        d[unit] = d[unit].where(is_mango, d["Δ_half"])
    if (d["row"] - d["Δ_half"]).abs().max() > 1e-9:
        raise RuntimeError("91 号按行的值与 75 号不一致")
    level: list[dict[str, Any]] = []
    mixed: list[dict[str, Any]] = []
    for scope, sets in SCOPES.items():
        for enc, s in d[d["dataset"].isin(sets)].groupby("编码器", sort=False):
            for unit, label in MANGO_UNITS.items():
                head = {"口径": scope, "编码器": enc, "芒果对半单位": label}
                level.append({**head, **dataset_level(s[unit], s["dataset"])})
                mixed.append({**head, **m75.infer(s[unit], s["dataset"])})
    tab, mix = pd.DataFrame(level), pd.DataFrame(mixed)
    by_ds = d.groupby(["编码器", "dataset"], sort=False)[list(MANGO_UNITS)].agg(["mean", "min", "max"])
    logger.log("\n【主估计量 S_half−R^h，数据集层】\n" + tab.to_string(index=False))
    logger.log("\n【各数据集的均值与留出域范围】\n" + by_ds.to_string())
    logger.log("\n【混合效应】\n" + mix.to_string(index=False))
    return d, tab, mix


def main() -> None:
    logger = eu.get_logger(OUT_STEM)
    eu.log_experiment_header(logger, {"任务": "合并基线排名、挑选偏差与上界、秩相关", "数据": "只读归档结果表"})
    cells, cnt = rank_tables(logger)
    per, tab = selection_tables(logger)
    cor = corr_table(logger)
    b_cells, b_cnt = rank_b_half(logger)
    two_cells, two_cnt = rank_two_runs(logger)
    eff, eff_tab, eff_mix = main_effect(logger)
    out = os.path.join(eu.OUTPUT_DIR, f"{OUT_STEM}.xlsx")
    sheets = [
        ("逐格排名", cells),
        ("排名计数", cnt),
        ("逐域挑选偏差", per),
        ("挑选偏差汇总", tab),
        ("秩相关", cor),
        ("B半三种情形逐域", b_cells),
        ("B半三种情形计数", b_cnt),
        ("主估计量逐域", eff),
        ("主估计量数据集层", eff_tab),
        ("主估计量混合效应", eff_mix),
        ("两遍运行排名逐域", two_cells),
        ("两遍运行排名计数", two_cnt),
    ]
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for i, (name, frame) in enumerate(sheets):
            frame.to_excel(writer, sheet_name=eu.table_sheet_name(i, name), index=False)
    logger.log(f"\n结果表 → {out}")
    logger.close()


if __name__ == "__main__":
    main()
