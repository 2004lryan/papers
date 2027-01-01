"""104_exposure_tables.py: 中文稿里“见过与没见过留出域”一组结果的数字宏与表体，从归档工作簿读出后写回生成块。

内容:
    正文   数字宏 \\Nw…（生成块 NW）；表 2 暴露增益（NWA）；表 3 三种情形的排名（NWB）；表 4 判别波段（NWC）
    补充   数字宏（NW）；各编码器族两次训练的暴露增益（NWD）；CNN 逐留出域的排名差（NWE）；重复使用偏差（NWF）；
           暴露量曲线的全量增量（NWG）；合并 PLS-DA 的判别波段（NWH）
口径:
    芒果的暴露增益按取样点对半，排名与暴露量按行对半；区间都是 5 个种子的 t 区间。
    CNN 的三次训练：第一次为归档结果，第二次用同一组种子重训，第三次换 5 个新种子。
    波段的归属按 BANDS 里写死的窗口判定（窗口在看到置换结果之前定，见计划 9.16），块与窗口有重叠即列出，没有重叠的
    写“未见可核对的归属”。
输入:
    04outputs/83、91、98、101、102、103 号工作簿；04outputs/formal_seeds/100_retrain/100_half_reuse_apple.xlsx
输出:
    06doc/01manuscript/Elsevier_zh.tex、Supplementary_zh.tex 的生成块；04outputs/104_exposure_tables.xlsx（宏值）
运行方式:
    python code/104_exposure_tables.py            # 写回
    python code/104_exposure_tables.py --check    # 只核对，不一致时退出码 1
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
from typing import Any

import pandas as pd

import export_utils as eu

m68: Any = importlib.import_module("68si_tables")
num = m68.num

DS = {
    "apple_two_year": ("Ap", "苹果"),
    "corn_instr": ("Co", "玉米"),
    "tablet_instr": ("Ta", "药片"),
    "mango_season": ("Ma", "芒果"),
    "kiwifruit_season": ("Ki", "猕猴桃"),
    "indianpines_spatial": ("Ip", "Indian Pines"),
}
FAM = {
    "cnn": ("Cnn", "CNN"),
    "mlp": ("Mlp", "MLP"),
    "resnet": ("Res", "ResNet"),
    "transformer": ("Tfm", "Transformer"),
    "pls": ("Pls", "PLS"),
    "pca": ("Pca", "PCA"),
}
CASE = {"都没见过": "Cl", "只有原型网络见过": "On", "都见过": "Al"}
RUN = {"第一遍": "A", "第二遍": "B"}
GAIN, REUSE = "真实变化", "重复使用(扣除R)"
FIVE, SIX, SIX_NI = "五个公开数据集", "并入苹果", "并入苹果，去掉 Indian Pines"
FRUIT, GRAIN, FIELD = ("mango_season", "kiwifruit_season"), ("corn_instr",), ("indianpines_spatial",)
NONE_FOUND = "未见可核对的归属"
# (适用数据集，窗口起，窗口止，归属)；单一波长的归属取 ±15 nm
BANDS: list[tuple[tuple[str, ...], float, float, str]] = [
    (FRUIT + FIELD, 400, 700, r"叶绿素的电子跃迁\ucite{Curran1992}"),
    (FRUIT, 895, 925, r"糖与淀粉 C--H、O--H 伸缩的三级倍频（910 nm）\ucite{SantosNeto2017}"),
    (FRUIT, 920, 1041, r"水的 O--H 二级倍频（960 nm）\ucite{SantosNeto2017}"),
    (("tablet_instr", *FIELD), 955, 985, r"O--H（970 nm）\ucite{Curran1992}"),
    (("tablet_instr", *GRAIN, *FIELD), 1185, 1215, r"O--H（1200 nm）\ucite{Curran1992}"),
    (GRAIN, 1185, 1215, r"油脂 CH$_2$ 的二级倍频（1200 nm）\ucite{Varela2022}"),
    (("tablet_instr", *GRAIN, *FIELD), 1385, 1415, r"O--H（1400 nm）\ucite{Curran1992}"),
    (FIELD, 1660, 1766, r"木质素与纤维素\ucite{Kokaly1998}"),
    (GRAIN, 1695, 1740, r"油酸与亚油酸（1710、1725 nm）\ucite{Varela2022}"),
    (GRAIN, 1910, 1940, r"水的 O--H 合频（1925 nm）\ucite{Cozzolino2014}"),
    (FIELD, 1925, 1955, r"O--H（1940 nm）\ucite{Curran1992}"),
    (GRAIN, 2042, 2072, r"蛋白质 N--H 与酰胺的合频（2057 nm）\ucite{Cozzolino2014}"),
    (GRAIN, 2085, 2115, r"淀粉 O--H 与 C--O 的合频（2100 nm）\ucite{Cozzolino2014}"),
    (FIELD, 2036, 2180, r"含氮组分（2100 nm 吸收区）\ucite{Kokaly1998}"),
    (FIELD, 2186, 2346, r"木质素与纤维素\ucite{Kokaly1998}"),
]


def sheet(stem: str, key: str) -> pd.DataFrame:
    """读一个工作簿里表名含 key 的那张表。"""
    path = os.path.join(eu.OUTPUT_DIR, f"{stem}.xlsx")
    names = [s for s in pd.ExcelFile(path).sheet_names if str(s).split("：")[-1] == key]
    if len(names) != 1:
        raise RuntimeError(f"{stem} 里表名为 {key} 的有 {len(names)} 张")
    return pd.read_excel(path, sheet_name=names[0])


def span(lo: float, hi: float) -> str:
    return f"{num(lo)}～{num(hi)}"


def cell(r: Any) -> str:
    return f"{num(r['均值'])}（{span(r['下限'], r['上限'])}）"


def gains() -> pd.DataFrame:
    """每个数据集、每个编码器族、每次训练的暴露增益；CNN 有三次训练，其余两次。"""
    two = sheet("102_reuse_replicate", "逐数据集")
    two = two[two["量"] == GAIN].rename(columns={"方法": "族"})
    cols = ["dataset", "族", "次", "均值", "下限", "上限"]
    late = two.assign(次=[{"第一遍": "B", "第二遍": "C"}[r] for r in two["运行"]])
    # 102 号的苹果“第一遍”是首次训练的权重，算作第一次；第二次取同种子重训的工作簿
    late = late[~((late["dataset"] == "apple_two_year") & (late["次"] == "B"))]
    apple = two[(two["dataset"] == "apple_two_year") & (two["运行"] == "第一遍") & (two["族"] == "cnn")]
    old = sheet("101_exposure_dose_public", "主估计量两次运行")
    old = old[(old["方法"] == "cnn") & (old["量"] == "74号") & (old["dataset"] != "mango_season")]
    old = old.rename(columns={"方法": "族"})
    mango = sheet("91_mango_half_unit", "各季合并")
    mango = mango[(mango["半分单位"] == "pair") & (mango["编码器"] == "cnn")]
    d = "Δ_half"
    rows = [{"dataset": "mango_season", "均值": r[d], "下限": r[f"{d}_种子t区间下限"], "上限": r[f"{d}_种子t区间上限"]}
            for _, r in mango.iterrows()]  # fmt: skip
    re_apple = sheet("formal_seeds/100_retrain/100_half_reuse_apple", "按编码器族")
    name = "真实变化(S_half−R, B半)"
    again = re_apple.rename(columns={"编码器": "族", name: "均值"}).assign(dataset="apple_two_year", 次="B")
    ends = again[f"{name}_种子t区间"].astype(str).str.split("–", expand=True).astype(float)
    again["下限"], again["上限"] = ends[0], ends[1]
    first = pd.concat([apple, old, pd.DataFrame(rows)], ignore_index=True).assign(族="cnn", 次="A")
    out = pd.concat([first[cols], again[cols], late[cols]], ignore_index=True)
    if out.duplicated(["dataset", "族", "次"]).any():
        raise RuntimeError("暴露增益表有重复的格")
    return out.set_index(["dataset", "族", "次"]).sort_index()


def gain_blocks(g: pd.DataFrame, mac: dict[str, str]) -> dict[str, str]:
    lines = []
    for ds, (code, name) in DS.items():
        for run in "ABC":
            r = g.loc[(ds, "cnn", run)]
            mac[f"G{code}{run}"], mac[f"G{code}{run}I"] = num(r["均值"]), span(r["下限"], r["上限"])
        lines.append(" & ".join([name, *(cell(g.loc[(ds, "cnn", run)]) for run in "ABC")]) + r" \\")
    fam_lines = []
    for fam, (_, fam_name) in FAM.items():
        for i, (ds, (_, name)) in enumerate(DS.items()):
            head = fam_name if i == 0 else ""
            fam_lines.append(" & ".join([head, name, *(cell(g.loc[(ds, fam, run)]) for run in "BC")]) + r" \\")
        fam_lines.append(r"\midrule")
    for fam in ("mlp", "resnet", "transformer"):
        for ds, (code, _) in DS.items():
            for run in "BC":
                mac[f"G{FAM[fam][0]}{code}{run}"] = num(g.loc[(ds, fam, run), "均值"])
    lvl = sheet("98_rank_and_bounds", "主估计量数据集层")
    lvl = lvl[lvl["芒果对半单位"] == "取样点（主）"]
    for scope, tag in (("主口径（苹果两年设计 + 公开数据集）", "All"), ("主口径去掉 Indian Pines", "Ni")):
        for fam, (code, _) in FAM.items():
            r = lvl[(lvl["口径"] == scope) & (lvl["编码器"] == fam)].iloc[0]
            mac[f"{tag}{code}"] = num(r["数据集均值的均值"])
            mac[f"{tag}{code}I"] = span(r["数据集t区间下"], r["数据集t区间上"])
    new = sheet("102_reuse_replicate", "跨数据集检验")
    r = new[(new["运行"] == "第二遍") & (new["口径"] == SIX) & (new["量"] == GAIN) & (new["方法"] == "cnn")].iloc[0]
    mac["AllCnnC"], mac["AllCnnCI"] = num(r["均值"]), span(r["下限"], r["上限"])
    return {"NWA": "\n".join(lines) + "\n", "NWD": "\n".join(fam_lines[:-1]) + "\n"}


def rank_blocks(mac: dict[str, str]) -> dict[str, str]:
    cnt = sheet("98_rank_and_bounds", "两遍运行排名计数")
    cnt = cnt.set_index(["口径", "编码器", "情形", "运行"])
    scopes = (("五个公开数据集", ""), ("去掉 Indian Pines", "Ni"))
    lines = []
    for fam in ("cnn", "mlp", "resnet", "transformer"):
        for i, (case, tag) in enumerate(CASE.items()):
            cells = []
            for scope, sc in scopes:
                for run, letter in RUN.items():
                    r = cnt.loc[(scope, fam, case, run)]
                    first, sig = int(r["原型网络第一"]), int(r["其中差的区间不含0"])
                    behind = int(r["原型网络落后且区间不含0"])
                    cells += [f"{first}（{sig}）", str(behind)]
                    key = f"R{sc}{FAM[fam][0]}{tag}{letter}"
                    mac[key], mac[f"{key}S"], mac[f"{key}B"] = str(first), str(sig), str(behind)
            lines.append(" & ".join([FAM[fam][1] if i == 0 else "", case, *cells]) + r" \\")
        lines.append(r"\midrule")
    for run, letter in RUN.items():
        for case, tag in CASE.items():
            text = str(cnt.loc[("五个公开数据集", "cnn", case, run), "第一的分布"])
            got = dict(re.findall(r"([^；]+?) (\d+)(?:；|$)", text))
            mac[f"First{tag}{letter}"] = got.get("池化SVM", "0")
            only = [v for k, v in got.items() if "仅支持" in k]
            mac[f"FirstOnly{tag}{letter}"] = str(sum(int(v) for v in only))
            mac[f"FirstPls{tag}{letter}"] = got.get("池化PLS-DA", "0")
    wide = sheet("98_rank_and_bounds", "B半三种情形逐域")
    wide = wide[(wide["编码器"] == "cnn") & (wide["dataset"].isin(list(DS)[1:]))]
    if len(wide) != 16:
        raise RuntimeError(f"公开数据集的留出域应为 16 个，得到 {len(wide)}")
    # 第二次训练：CNN 与合并学习器都在 101 号长表里，任务 dose、比例 0、按条数对半
    late = sheet("101_exposure_dose_public", "长表")
    late = late[(late["task"] == "dose") & (late["比例"] == 0) & (late["单位"] == "row")]
    late = late.pivot_table(index=["dataset", "held"], columns="方法", values="B半全类别F1")
    for tag, col, new in (("Svm", "池化SVM(无暴露)", "合并SVM"), ("Pls", "池化PLS-DA(无暴露)", "合并PLS-DA")):
        mac[f"Above{tag}A"] = str(int((wide[col] > wide["原型网络(R^h)"]).sum()))
        mac[f"Above{tag}B"] = str(int((late[new] > late["cnn"]).sum()))
    cells = sheet("98_rank_and_bounds", "两遍运行排名逐域")
    cells = cells[cells["编码器"] == "cnn"].set_index(["dataset", "held", "运行", "情形"])
    col = "原型网络减其余最好"
    body = []
    for ds in list(DS)[1:]:
        for i, held in enumerate(dict.fromkeys(cells.loc[ds].index.get_level_values(0))):
            row = [DS[ds][1] if i == 0 else "", m68_held(held)]
            for run in RUN:
                for case in CASE:
                    r = cells.loc[(ds, held, run, case)]
                    star = r"\textsuperscript{*}" if r["差下限"] > 0 or r["差上限"] < 0 else ""
                    row.append(num(r[col]) + star)
            body.append(" & ".join(row) + r" \\")
    won = cells[(cells.index.get_level_values("情形") == "只有原型网络见过") & (cells["第一"] == "原型网络")][col]
    for run, letter in RUN.items():
        d = won[won.index.get_level_values("运行") == run]
        mac[f"Lead{letter}"] = f"{num(d.min())}～{num(d.max())}"
    return {"NWB": "\n".join(lines[:-1]) + "\n", "NWE": "\n".join(body) + "\n"}


def m68_held(held: str) -> str:
    """留出域在表里的写法。"""
    known = {"m5spec": "m5", "mp5spec": "mp5", "mp6spec": "mp6", "instr1": "仪器 1", "instr2": "仪器 2"}
    if held in known:
        return known[held]
    if held.startswith("Y"):
        return f"{held[1:]} 年"
    return f"第 {held[1:]} 季" if held.startswith("S") else f"象限 {int(held[1:]) + 1}"


def reuse_blocks(mac: dict[str, str]) -> dict[str, str]:
    t = sheet("102_reuse_replicate", "两遍并列与判定").set_index(["口径", "方法"])
    lines = []
    scopes = ((FIVE, "", "5 个公开数据集"), (SIX, "Six", "并入苹果，6 个"), (SIX_NI, "SixNi", SIX_NI))
    for scope, tag, name in scopes:
        for i, (fam, (code, fam_name)) in enumerate(FAM.items()):
            r = t.loc[(scope, fam)]
            row = [name if i == 0 else "", fam_name]
            for run, letter in RUN.items():
                key = f"U{tag}{code}{letter}"
                mac[key], mac[f"{key}P"] = num(r[f"{run}均值"]), num(r[f"{run}p_Holm六族"])
                mac[f"{key}I"] = span(r[f"{run}下限"], r[f"{run}上限"])
                row += [f"{mac[key]}（{mac[key + 'I']}）", mac[f"{key}P"]]
            lines.append(" & ".join(row) + r" \\")
        lines.append(r"\midrule")
    return {"NWF": "\n".join(lines[:-1]) + "\n"}


def dose_blocks(mac: dict[str, str]) -> dict[str, str]:
    t = sheet("101_exposure_dose_public", "达到一半增量")
    t = t[t["单位"] == "row"].set_index(["dataset", "held", "方法"])
    methods = {"cnn": "Cnn", "transformer": "Tfm", "合并SVM": "Svm", "合并PLS-DA": "Pls"}
    for m, code in methods.items():
        mac[f"Dose{code}"] = str(int(t.xs(m, level="方法")["全量增量区间不含0"].sum()))
    frac = {0.0625: "1/16", 0.125: "1/8", 0.25: "1/4", 0.5: "1/2", 1.0: "1"}
    body = []
    for ds in list(DS)[1:]:
        for i, held in enumerate(dict.fromkeys(t.loc[ds].index.get_level_values(0))):
            row = [DS[ds][1] if i == 0 else "", m68_held(held)]
            for m in methods:
                r = t.loc[(ds, held, m)]
                sig = bool(r["全量增量区间不含0"])
                row += [num(r["全量增量"]) + (r"\textsuperscript{*}" if sig else "")]
                row += [frac[round(float(r["达到一半增量的最小比例"]), 4)] if sig else "--"]
            body.append(" & ".join(row) + r" \\")
    return {"NWG": "\n".join(body) + "\n"}


def assign(ds: str, lo: float, hi: float) -> str:
    got = [name for sets, a, b, name in BANDS if ds in sets and lo <= b and hi >= a]
    return "；".join(got) if got else NONE_FOUND


def band_blocks(mac: dict[str, str]) -> dict[str, str]:
    """每个数据集里区间下限大于 0 的块，按下降量至多列 6 块。"""
    t = sheet("103_band_permutation_public", "逐块按数据集")
    out = {}
    for learner, key in (("SVM", "NWC"), ("PLS-DA", "NWH")):
        body, hits, tops = [], 0, 0
        for ds in list(DS)[1:]:
            d = t[(t["dataset"] == ds) & (t["学习器"] == learner)]
            mac[f"BandN{DS[ds][0]}{'S' if key == 'NWC' else 'P'}"] = str(int((d["下限"] > 0).sum()))
            top = d[d["下限"] > 0].sort_values("均值", ascending=False).head(6)
            if top.empty:
                body.append(rf"{DS[ds][1]} & -- & -- & 没有定位到 \\")
            for i, (_, r) in enumerate(top.iterrows()):
                rng = f"{r['波长起']:.0f}～{r['波长止']:.0f}"
                name = DS[ds][1] if i == 0 else ""
                found = assign(ds, r["波长起"], r["波长止"])
                hits, tops = hits + (found != NONE_FOUND), tops + 1
                if key == "NWH":  # 补充材料没有文献表
                    found = re.sub(r"\\ucite\{\w+\}", "", found)
                body.append(f"{name} & {rng} & {cell(r)} & {found}" + r" \\")
            body.append(r"\midrule")
        side = "S" if key == "NWC" else "P"
        mac[f"BandTop{side}"], mac[f"BandHit{side}"] = str(tops), str(hits)
        out[key] = "\n".join(body[:-1]) + "\n"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    logger = eu.get_logger("104_exposure_tables")
    eu.log_experiment_header(logger, {"任务": "暴露增益、排名、重复使用、暴露量与波段的宏和表体", **vars(args)})
    mac: dict[str, str] = {}
    blocks = gain_blocks(gains(), mac) | rank_blocks(mac) | reuse_blocks(mac) | dose_blocks(mac) | band_blocks(mac)
    # 控制序列只能含字母
    if bad := [k for k in mac if not k.isalpha()]:
        raise RuntimeError(f"宏名含非字母：{bad}")
    blocks["NW"] = "".join(f"\\newcommand{{\\Nw{k}}}{{{v}}}\n" for k, v in mac.items())
    ok = True
    for path, keys in (
        (m68.MAIN["zh"], ["NW", "NWA", "NWB", "NWC"]),
        (m68.TEX["zh"], ["NW", "NWD", "NWE", "NWF", "NWG", "NWH"]),
    ):
        ok &= m68.replace_blocks(path, {k: blocks[k] for k in keys}, args.check, logger)
    if not args.check:
        table = pd.DataFrame({"宏": [f"\\Nw{k}" for k in mac], "值": list(mac.values())})
        eu.write_script_workbook(__file__, {0: ("数字宏", table)})
    logger.close()
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
