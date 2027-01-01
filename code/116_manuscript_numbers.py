"""116_manuscript_numbers.py: 正文与补充材料的数字宏和表体，全部从归档工作簿读，不产生新结果。

为什么:
    改稿以 15 个新数据集为主，数字来自 107—115 号；手抄容易抄错或重复进位，所以由脚本写进稿件的生成块。
生成块（稿件里 %% <gen:KEY> 与 %% </gen:KEY> 之间）:
    MJ            数字宏 \\Mj…，正文与补充材料同一份
    正文          MJTA 数据集；MJTB 主要结果；MJTC 报告清单与文献计数；MJTD 方法比较
    补充材料      MJSA 逐留出域；MJSB 六种编码器逐数据集；MJSC 等量替换；MJSD 虚高来源；MJSE 挑参数逐数据集；
                  MJSF 三种挑法；MJSG 领先幅度的均值；MJSH 选参补查；MJSI 工具判出率；MJSJ 篇目；
                  MJSK 旧数据集三次训练；MJSL 旧数据集重复使用；MJSM 合并分析；MJSN 旧数据集判别波段；
                  MJSO 图 2 的谱带核对；MJSP 工具判各数据集的 U；
                  MJSQ 互换个数的几种口径；MJSR 其余编码器的描述项
输入:
    04outputs/ 下 81（bin512）、102、103、106—115 号工作簿；--npz 107 号整理好的光谱（只取波长范围）
输出:
    06doc/01manuscript/ 下中英两份正文与两份补充材料的生成块（英文由 119 号的词条换写，数字同一份）；
    04outputs/116_manuscript_numbers.xlsx
运行方式:
    python code/116_manuscript_numbers.py [--check]
"""

from __future__ import annotations

import argparse
import importlib
import os
import re
import sys
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks

import export_utils as eu

NDArray = npt.NDArray[Any]
m68: Any = importlib.import_module("68si_tables")
m104: Any = importlib.import_module("104_exposure_tables")
m107: Any = importlib.import_module("107_new_dataset_inventory")
m119: Any = importlib.import_module("119_english_terms")
STEM = "116_manuscript_numbers"
NPZ = os.path.join(eu.OUTPUT_DIR, "formal_seeds", "107_new_datasets.npz")

# 数据集: (表里的名字, 技术, 横轴单位, 域的说明, 类别, 引用键)
SETS: dict[str, tuple[str, str, str, str, str, str]] = {
    "谷物": ("小麦籽粒", "近红外", "nm", "来源单位", "蛋白质三分位", "GrainPerten,GrainGrainit,GrainCraw,GrainCordoba"),
    "手持土壤": ("手持仪土壤", "近红外", "nm", "仪器", "黏粒三分位", "Neospectra2024"),
    "土壤中红外": ("中红外土壤", "中红外", "cm", "实验室", "黏粒三分位", "Ossl2025,OsslData"),
    "瑞士土壤": ("瑞士土壤", "近红外", "nm", "仪器", "黏粒三分位", "Agroscope2024"),
    "奥地利土壤": ("奥地利土壤", "可见/近红外", "nm", "采样年份", "有机碳三分位", "Austria2026,AustriaData"),
    "巴西土壤": ("巴西土壤", "可见/近红外", "nm", "提供单位", "砂粒三分位", "Brazil2019,BrazilData2023"),
    "鸡胸肉": ("鸡胸肉", "近红外", "nm", "测量状态", "鲜、冻融", "Parastar2020,ChickenData"),
    "肉鸡部位": ("肉鸡部位", "近红外", "nm", "鲜、冻融", "胸、大腿、小腿、肝", "Broiler2026"),
    "牛肉饼": ("牛肉饼", "近红外", "nm", "仪器", "纯牛肉与 3 种植物蛋白", "LeonEcay2026,BeefData"),
    "奶样": ("牛奶", "中红外", "", "牧场", "血清游离脂肪酸三分位", "Milk2023,MilkData"),
    "小麦毒素": ("小麦毒素", "可见/近红外", "nm", "整粒、磨粉", "呕吐毒素三分位", "WheatDon2026"),
    "木薯": ("木薯", "可见/近红外", "nm", "年份", "干物质三分位", "Cassava2025,CassavaData"),
    "松树": ("松针", "中红外", "cm", "年份", "抗、中、感病", "Sherwood2026,PineData"),
    "汽油": ("汽油", "拉曼", "cm", "仪器", "辛烷值三分位", "Voigt2019,Legner2020,FuelBench,FuelHand"),
    "尿样": ("尿样", "表面增强拉曼", "cm", "激发波长", "卒中、对照", "Stroke2026,StrokeData"),
}
# 图 2 的谱带: 数据集: [(宏名, 窗口下限, 上限, 文献位置, 归属, 依据, 图上的字)]。窗口为文献位置左右各 15，
# 松针的文献本身给的是区间；土壤、汽油两组的窗口见计划 9.50
WHEAT, MEAT, URINE = "Curran（1992），植物叶片", "Wei 等（2025），冻羊肉", "Andras 等（2025），尿液"
CLAY, FUEL, PINE = "Stenberg 等（2010），土壤", "Flecher 等（1997），汽油", "Sherwood（2026），松针"
BANDS: dict[str, list[tuple[str, float, float, str, str, str, str]]] = {
    "谷物": [
        ("WhA", 1185, 1215, "1200", "O--H", WHEAT, "C–H\nO–H"),
        ("WhB", 1385, 1415, "1400", "O--H", WHEAT, "O–H"),
    ],
    "鸡胸肉": [
        ("ChA", 955, 985, "970", "C--H，水的 O--H", MEAT, "C–H\nO–H"),
        ("ChB", 1151, 1181, "1166", "C--H", MEAT, "C–H"),
        ("ChC", 1411, 1441, "1426", "N--H，O--H", MEAT, "N–H\nO–H"),
    ],
    "手持土壤": [
        ("SoA", 1385, 1415, "1400", "O--H 与水", CLAY, "O–H"),
        ("SoB", 1885, 1915, "1900", "水", CLAY, "水"),
        ("SoC", 2185, 2215, "2200", "黏土矿物的 Al--OH", CLAY, "Al–OH"),
    ],
    "松树": [
        ("PiA", 1000, 1050, "1000～1050", "细胞壁多糖", PINE, "多糖"),
        ("PiB", 1140, 1160, "1140～1160", "细胞壁多糖", PINE, "多糖"),
        ("PiC", 1570, 1680, "1570～1680", "酰胺与酚类", PINE, "酰胺\n酚类"),
        ("PiD", 2950, 3140, "2950～3140", "脂类的 C--H", PINE, "脂类\nC–H"),
    ],
    "汽油": [
        ("FuA", 685, 715, "700", "季碳", FUEL, "季\n碳"),
        ("FuB", 805, 835, "820", "叔碳", FUEL, "叔\n碳"),
        ("FuC", 915, 945, "930", "异丙基", FUEL, "异\n丙\n基"),
        ("FuD", 985, 1015, "1000", "苯环呼吸", FUEL, "苯\n环"),
        ("FuE", 1010, 1040, "1025", "单取代苯环的面内 C--H", FUEL, ""),
        ("FuF", 1335, 1365, "1350", "异丙基，芳烃上的甲基", FUEL, "异\n丙\n基"),
        ("FuG", 1465, 1495, "1480", "甲基与亚甲基", FUEL, "CH$_2$\nCH$_3$"),
    ],
    "尿样": [
        ("UrA", 620, 650, "635", "尿酸", URINE, "尿\n酸"),
        ("UrB", 710, 740, "725", "次黄嘌呤", URINE, "次黄\n嘌呤"),
        ("UrC", 1116, 1146, "1131", "尿酸", URINE, "尿酸"),
        ("UrD", 1405, 1435, "1420", "肌酐", URINE, "肌酐"),
    ],
}
# 窗口外的峰事后补查到的归属，见计划 9.51；窗口同样取文献位置左右各 15。图上的字为 None 的只进表，不画灰带
GRAIN, CUTIN = "De Girolamo 等（2019），硬粒小麦", "Heredia-Guerrero 等（2014），植物角质层"
FUEL_B, FUEL_C = "Bai 等（2026），汽油", "Lu 等（2024），汽油"
SERS = "Espinosa 等（2025），尿液"
LATER: dict[str, list[tuple[str, int, str, str, str | None]]] = {
    "谷物": [
        ("WhC", 1200, "C--H 二级倍频", GRAIN, None),
        ("WhD", 1470, "水的 O--H 一级倍频", GRAIN, "O–H"),
    ],
    "鸡胸肉": [("ChD", 1450, "水的 O--H", MEAT, "O–H")],
    "松树": [
        ("PiE", 725, r"CH\textsubscript{2} 弯曲", CUTIN, None),
        ("PiJ", 1313, r"CH\textsubscript{2} 弯曲", CUTIN, None),
        ("PiK", 1367, r"CH\textsubscript{2} 弯曲", CUTIN, None),
        ("PiL", 1468, r"CH\textsubscript{2} 弯曲", CUTIN, None),
        ("PiF", 1054, "多糖的糖苷键", CUTIN, None),
        ("PiG", 1104, "酯的 C--O--C", CUTIN, None),
        ("PiH", 1167, "酯的 C--O--C", CUTIN, None),
        ("PiI", 1244, "O--H", CUTIN, None),
        ("PiM", 1515, "酚类的芳环", CUTIN, None),
        ("PiN", 1551, "酚类的芳环", CUTIN, None),
        ("PiO", 1730, "酯的 C=O", CUTIN, "C=O\n\n\n"),
        ("PiP", 2850, r"CH\textsubscript{2} 伸缩", CUTIN, ""),
        ("PiQ", 2920, r"CH\textsubscript{2} 伸缩", CUTIN, "CH$_2$"),
    ],
    "汽油": [
        ("FuH", 525, "C--C 骨架变形", FUEL_C, None),
        ("FuI", 731, "C--C 骨架伸缩", FUEL_C, None),
        ("FuJ", 793, "环烷烃的环呼吸", FUEL_C, None),
        ("FuK", 1211, "苯与间二甲苯的环伸缩", FUEL_C, None),
        ("FuL", 1447, r"CH\textsubscript{2} 与 CH\textsubscript{3} 变形", FUEL_B, "CH$_2$\nCH$_3$"),
        ("FuM", 1612, "甲苯与烯烃的 C=C", FUEL_C, "C=C\n\n\n"),
    ],
    "尿样": [
        ("UrE", 1004, "尿素的 N--C--N 伸缩，或有苯丙氨酸", SERS, "尿素"),
        ("UrF", 1454, r"CH\textsubscript{2} 与 CH\textsubscript{3}，或为次黄嘌呤", SERS, None),
    ],
}
VALLEY = ("手持土壤", "松树")  # 反射率光谱与二阶导数谱，吸收处是谷
OUT_KEY = {"谷物": "Wh", "鸡胸肉": "Ch", "手持土壤": "So", "松树": "Pi", "汽油": "Fu", "尿样": "Ur"}
SHARE, NEAR = 0.1, 15.0  # 突出度不到该域最大极值一成的起伏不算极值；相距不到 15 的并成一组
NATIVE = ("鸡胸肉", "肉鸡部位", "牛肉饼", "松树", "尿样")  # 本来就是类别的数据集，其余为三分位
SOIL = ("手持土壤", "土壤中红外", "瑞士土壤", "奥地利土壤", "巴西土壤")
FAMILIES = {
    "cnn": "CNN",
    "resnet": "ResNet",
    "transformer": "Transformer",
    "mlp": "MLP",
    "pls": "PLS 投影",
    "pca": "PCA 投影",
}
FAM_KEY = {"resnet": "Res", "transformer": "Tfm", "mlp": "Mlp", "pls": "Pls", "pca": "Pca"}
CASES = {"平常的比法": "U", "都没见过": "N", "编码器只见过别的": "O", "都见过别的": "E"}
RIVALS = {"合并SVM": "S", "合并PLS-DA": "P"}
GRIDS = {("PLS-DA", "大网格"): "PL", ("PLS-DA", "小网格"): "PS", ("SVM", "大网格"): "SL", ("SVM", "小网格"): "SS"}
OLD = {
    "apple_two_year": "苹果", "corn_instr": "玉米", "tablet_instr": "药片", "mango_season": "芒果",
    "kiwifruit_season": "猕猴桃", "indianpines_spatial": "Indian Pines",
}  # fmt: skip
Blocks = dict[str, str]
Macros = dict[str, str]


def num(v: float, nd: int = 3) -> str:
    text: str = m68.num(float(v), nd)
    return text


def span(lo: float, hi: float, nd: int = 3) -> str:
    return f"{num(lo, nd)}～{num(hi, nd)}"


def with_span(r: Any, mean: str = "均值", nd: int = 3) -> str:
    return f"{num(r[mean], nd)}（{span(r['下限'], r['上限'], nd)}）"


def pval(p: float) -> str:
    """p 值：不到 0.001 的写成科学计数，其余两位有效数字。"""
    if p < 0.001:
        mantissa, exponent = f"{p:.1e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def sheet(stem: str, key: str) -> pd.DataFrame:
    frame: pd.DataFrame = m104.sheet(stem, key)
    return frame


def rows(lines: list[list[str]]) -> str:
    return "".join(" & ".join(line) + r" \\" + "\n" for line in lines)


def name(ds: str) -> str:
    return SETS[ds][0]


def extrema(npz: str, ds: str) -> dict[str, list[tuple[float, float]]]:
    """各域平均光谱（逐条标准正态变换后）的极值：{域: [(位置, 突出度)]}；吸收处是谷的数据集取谷。"""
    z = np.load(npz, allow_pickle=True)
    x, wl, dom = z[f"{ds}|x"].astype(float), z[f"{ds}|wl"].astype(float), z[f"{ds}|domain"].astype(str)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    order = np.argsort(wl)
    found = {}
    for d in dict.fromkeys(dom):
        line = (-1 if ds in VALLEY else 1) * x[dom == d].mean(0)[order]
        at, info = find_peaks(line, prominence=0)
        size = info["prominences"]
        found[d] = [(float(wl[order][i]), float(p)) for i, p in zip(at, size, strict=True) if p >= SHARE * size.max()]
    return found


def places(values: list[float]) -> str:
    lo, hi = f"{min(values):.0f}", f"{max(values):.0f}"
    return lo if lo == hi else f"{lo}～{hi}"


def band_check(mac: Macros, npz: str) -> Blocks:
    """图 2 的谱带：文献给的窗口里有没有极值；事后补查到的加标记；仍在窗口外、各域都有的另列。"""
    body: list[list[str]] = []
    for ds, first in BANDS.items():
        found = extrema(npz, ds)
        later = [(k, at - 15, at + 15, str(at), what, source) for k, at, what, source, _ in LATER.get(ds, [])]
        for i, (key, lo, hi, where, what, source) in enumerate([*(b[:6] for b in first), *later]):
            hit = {d: [w for w, _ in e if lo <= w <= hi] for d, e in found.items()}
            at = [w for v in hit.values() for w in v]
            n = sum(bool(v) for v in hit.values())
            if i >= len(first) and not at:
                raise RuntimeError(f"{ds} 事后补查的 {where} 处没有极值，不该列入")
            spot = places(at) if at else "无"
            mac |= {f"Bd{key}": spot, f"Bd{key}N": str(n)}
            mark = r"\textsuperscript{\dag}" if i >= len(first) else ""
            share = f"{n}/{len(found)}"
            if mark and body[-1][2:4] == [what, source] and body[-1][5] == share:  # 同一归属的几处并成一行
                body[-1][1] = body[-1][1].removesuffix(mark) + "、" + where + mark
                body[-1][4] += "、" + spot
            else:
                body.append([name(ds) if i == 0 else "", where + mark, what, source, spot, share])
        spans: list[tuple[float, float]] = [*((b[1], b[2]) for b in first), *((b[1], b[2]) for b in later)]
        out = [(w, d) for d, e in found.items() for w, _ in e if not any(lo <= w <= hi for lo, hi in spans)]
        groups: list[list[tuple[float, str]]] = []
        for item in sorted(out):
            if groups and item[0] - groups[-1][-1][0] <= NEAR:
                groups[-1].append(item)
            else:
                groups.append([item])
        shared = [places([w for w, _ in g]) for g in groups if {d for _, d in g} == set(found)]
        mac[f"Out{OUT_KEY[ds]}"] = "、".join(shared) if shared else "无"
        if shared:
            body.append(["", "窗口外", "所引文献未给出", "", "、".join(shared), ""])
    return {"MJSO": rows(body)}


def mean_test(v: NDArray) -> tuple[float, float, float, float]:
    """数据集层均值、95% t 区间与双侧 p。"""
    got = stats.ttest_1samp(v, 0.0)
    ci = got.confidence_interval(0.95)
    return float(np.mean(v)), float(ci.low), float(ci.high), float(got.pvalue)


def exposure(mac: Macros) -> Blocks:
    """主检验、真实增益、其余编码器与等量替换。"""
    main = sheet("108_reuse_main_test", "主检验").set_index("口径")
    top, soil = main.loc["主检验：全部新数据集"], main.loc["敏感性：去掉土壤"]
    d = sheet("108_reuse_main_test", "逐数据集").set_index("数据集")
    held = sheet("108_reuse_main_test", "逐留出域").astype({"留出域": str})
    inv = sheet("107_new_dataset_inventory", "逐域")
    size = inv[inv["可作留出域"]].astype({"域": str}).set_index(["数据集", "域"])
    mac |= {"U": num(top["均值"]), "UI": span(top["下限"], top["上限"]), "UP": pval(top["p"])}
    mac |= {"UMed": num(d["U"].median()), "UMin": num(d["U"].min()), "UMax": num(d["U"].max())}
    mac |= {"UNs": num(soil["均值"]), "UNsI": span(soil["下限"], soil["上限"]), "UNsP": pval(soil["p"])}
    assumed = sheet("107_new_dataset_inventory", "主检验功效").iloc[0]
    mac |= {"PowMean": num(assumed["均值"]), "PowSd": num(assumed["标准差"]), "USd": num(top["标准差"])}
    if not (d["U"] > 0).all():
        raise RuntimeError("U 不再全为正，正文的符号检验一句要改")
    mac["USignP"] = pval(float(stats.binomtest(len(d), len(d)).pvalue))
    under = sorted(d.index[d["U"] < 0.02])
    if under != sorted(["谷物", "木薯"]):
        raise RuntimeError(f"U 低于 0.02 的数据集变了：{under}，正文 3.2 节要改")
    mac["UAbove"] = str(len(d) - len(under))
    native = d["U"][list(NATIVE)]
    mac |= {"UNative": num(native.mean()), "UThird": num(d["U"].drop(list(NATIVE)).mean())}
    tuned = sheet("112_tuned_encoder_recheck", "U与G").groupby("编码器")["U"]
    for who, key in (("没选参", "UTunedA"), ("选参后", "UTunedB")):
        mac[key] = num(tuned.mean()[who])
    mac |= {"UTunedMin": num(tuned.min()["选参后"]), "UTunedMax": num(tuned.max()["选参后"])}
    if tuned.min()["选参后"] <= 0:
        raise RuntimeError("选参后的 U 不再都为正，正文 3.2 节要改")
    mac["ULoo"] = span(top["去一个后最小"], top["去一个后最大"])
    mac |= {"HeldN": str(len(held)), "HeldPos": str(int((held["U"] > 0).sum())), "HeldMin": num(held["U"].min())}
    mac |= {"ULow": str(int((d["U"] < 0.05).sum())), "UHigh": str(int((d["U"] > 0.36).sum()))}
    train = sheet("108_reuse_main_test", "逐格宏F1")
    count = train[train["臂"] == "H_A"].groupby("数据集")["训练条数"].mean()
    mac["URho"] = num(float(stats.spearmanr(d["U"], count.reindex(d.index))[0]), 2)
    picked = {"Pine": "松树", "Milk": "奶样", "Aut": "奥地利土壤", "Grain": "谷物", "Cass": "木薯"}
    for key, ds in picked.items():
        r = d.loc[ds]
        mac |= {f"{key}U": num(r["U"]), f"{key}R": num(r["R宏F1"])}
        mac |= {f"{key}O": num(r["R宏F1"] + r["G"]), f"{key}S": num(r["R宏F1"] + r["T"])}
    if d["U"].median() != d.loc["奥地利土壤", "U"]:
        raise RuntimeError("中位数的数据集不再是奥地利土壤，正文 3.2 节那一句要改")
    swap = sheet("113_swap_and_pooled", "等量替换").set_index("量")
    holm = sheet("113_swap_and_pooled", "Holm校正").set_index("检验")["校正后p"]
    for key, row in (("G", "G"), ("Gs", "GS"), ("Gd", "G−GS")):
        r = swap.loc[row]
        mac |= {key: num(r["均值"]), f"{key}I": span(r["下限"], r["上限"]), f"{key}P": pval(r["p"])}
        mac |= {f"{key}Med": num(r["中位数"]), f"{key}Pos": str(int(r["为正"]))}
    mac["GsPh"] = pval(holm["等量替换：GS"])
    each = sheet("113_swap_and_pooled", "等量替换逐数据集").set_index("数据集")
    mac |= {"GMin": num(d["G"].min()), "GMax": num(d["G"].max())}
    fam = sheet("115_encoder_families", "检验").set_index("编码器")
    for code, key in FAM_KEY.items():
        r = fam.loc[code]
        mac |= {f"U{key}": num(r["均值"]), f"U{key}I": span(r["下限"], r["上限"]), f"U{key}P": pval(r["校正后p"])}
        mac |= {f"U{key}Med": num(r["中位数"]), f"U{key}Min": num(r["最小"]), f"U{key}Max": num(r["最大"])}
    mac |= {"UPca": num(fam.loc["pca", "均值"], 4), "UPcaI": span(fam.loc["pca", "下限"], fam.loc["pca", "上限"], 4)}
    dry = mean_test(d.loc[~d.index.isin(SOIL), "G"].to_numpy(float))
    mac |= {"GNs": num(dry[0]), "GNsI": span(dry[1], dry[2]), "GNsP": pval(dry[3])}
    per_half = size["每半每类最少"].groupby(level="数据集").mean().reindex(d.index)
    mac["GRhoBase"] = num(float(stats.spearmanr(d["G"], d["R宏F1"])[0]), 2)
    mac["GRhoSize"] = num(float(stats.spearmanr(d["G"], per_half)[0]), 2)
    against = sheet("115_encoder_families", "与CNN的差").set_index("编码器")
    extra = []
    for code in FAM_KEY:
        r, gap = fam.loc[code], against.loc[code]
        cells = [(r["去土壤均值"], r["去土壤下限"], r["去土壤上限"]), (r["G均值"], r["G下限"], r["G上限"])]
        cells.append((gap["均值"], gap["下限"], gap["上限"]))
        extra.append([FAMILIES[code], *(f"{num(a)}（{span(b, c)}）" for a, b, c in cells)])
    wide = sheet("115_encoder_families", "逐数据集U").set_index("数据集")
    order = d["U"].sort_values(ascending=False).index
    body_held = []
    for ds in SETS:
        part = held[held["数据集"] == ds].sort_values("留出域")
        for i, (_, r) in enumerate(part.iterrows()):
            half = str(int(size.loc[(ds, str(r["留出域"])), "每半每类最少"]))
            label = str(r["留出域"]).replace("_", r"\_").replace(".SSL", "").replace(".ISRIC", "")
            body_held.append([name(ds) if i == 0 else "", label, half, *(num(r[c]) for c in ("R宏F1", "U", "G"))])
    cut = (len(body_held) + 1) // 2
    blank = [""] * 6
    pairs = [[*a, *b] for a, b in zip(body_held[:cut], [*body_held[cut:], blank][:cut], strict=True)]
    return {
        "MJSA": rows(pairs),
        "MJSB": rows([[name(ds), *(num(wide.loc[ds, f]) for f in FAMILIES)] for ds in order]),
        "MJSC": rows([[name(ds), *(num(each.loc[ds, c]) for c in ("G", "GS", "G−GS"))] for ds in order]),
        "MJSR": rows(extra),
    }


def selection(mac: Macros) -> Blocks:
    """在被评估样品上挑预处理与超参数。"""
    test = sheet("114_test_selection", "检验").set_index(["学习器", "网格"])
    for cell, key in GRIDS.items():
        r = test.loc[cell]
        mac |= {f"V{key}": num(r["均值"]), f"V{key}I": span(r["下限"], r["上限"])}
        mac |= {f"V{key}P": pval(r["校正后p"]), f"V{key}Med": num(r["中位数"])}
        mac |= {f"V{key}Min": num(r["最小"]), f"V{key}Max": num(r["最大"])}
    other = sheet("114_test_selection", "另外两个差").set_index(["学习器", "网格", "量"])
    for cell, key in GRIDS.items():
        for what, tag in (("直接挑减源域挑", "D"), ("另一半挑减源域挑", "B")):
            r = other.loc[(cell[0], cell[1], what)]
            mac |= {f"V{tag}{key}": num(r["均值"]), f"V{tag}{key}I": span(r["下限"], r["上限"])}
    rho = sheet("114_test_selection", "与样品数").set_index(["学习器", "网格"])["秩相关"]
    mac["VRho"] = num(rho.loc[("PLS-DA", "大网格")], 2)
    d = sheet("114_test_selection", "逐数据集")
    v = d.pivot(index="数据集", columns=["学习器", "网格"], values="V")
    half = d.groupby("数据集")["每半条数"].first().sort_values()
    first = v[("PLS-DA", "大网格")]
    small, large = first[half < 76], first[half > 190]
    mac |= {"VSmallN": str(len(small)), "VSmall": span(small.min(), small.max())}
    mac |= {"VLargeN": str(len(large)), "VLarge": span(large.min(), large.max())}
    stop = sheet("114_test_selection", "停在迭代上限").set_index("学习器")["截断"]
    mac["VStop"] = f"{int(stop['SVM'])}"
    cols = ("直接挑", "另一半挑", "源域挑")
    mean = d.groupby(["学习器", "网格"])[list(cols)].mean()
    three = []
    for (learner, grid), key in GRIDS.items():
        r = mean.loc[(learner, grid)]
        extra = [f"{mac[f'V{t}{key}']}（{mac[f'V{t}{key}I']}）" for t in ("D", "B")]
        three.append([learner, grid, *(num(r[c]) for c in cols), *extra])
    each = [[name(ds), f"{half[ds]:.0f}", *(num(v.loc[ds, cell]) for cell in GRIDS)] for ds in half.index]
    return {"MJSE": rows(each), "MJSF": rows(three)}


def verdict(r: Any, head: str = "") -> str:
    """一个数据集的判定；head 取“工具：”时用检查工具的区间。"""
    if r[f"{head}平常的比法下限"] <= 0:
        return "都不领先"
    if r[f"{head}都没见过上限"] < 0:
        return "换"
    return "都领先" if r[f"{head}都没见过下限"] > 0 else "领先消失"


def comparison(mac: Macros) -> Blocks:
    """各方法见过的样品对等与不对等时的领先幅度。"""
    mean = sheet("109_rank_flip_baselines", "平均领先").set_index(["对手", "情形"])
    holm = sheet("113_swap_and_pooled", "Holm校正").set_index("检验")["校正后p"]
    each = {
        "合并SVM": sheet("109_rank_flip_baselines", "逐数据集").set_index("数据集"),
        "合并PLS-DA": sheet("109_rank_flip_baselines", "对手换PLS-DA").set_index("数据集"),
    }
    lines = []
    for rival, rk in RIVALS.items():
        for case, ck in CASES.items():
            r, p = mean.loc[(rival, case)], holm[f"领先均值：对{rival}，{case}"]
            key = f"L{rk}{ck}"
            mac |= {key: num(r["均值"]), f"{key}I": span(r["下限"], r["上限"]), f"{key}P": pval(p)}
            mac[f"{key}Med"] = num(each[rival][case].median())
            shown = {
                "平常的比法": "只有 CNN 见过被评估样品",
                "编码器只见过别的": "只有 CNN 见过同域别的样品",
                "都见过别的": "都见过同域别的样品",
            }
            head = {"合并SVM": "合并 SVM", "合并PLS-DA": "合并 PLS-DA"}[rival] if ck == "U" else ""
            lines.append(
                [head, shown.get(case, case), f"{mac[key]}（{mac[key + 'I']}）", mac[f"{key}Med"], mac[f"{key}P"]]
            )
    d = each["合并SVM"]
    counts = sheet("109_rank_flip_baselines", "主检验").set_index("口径")
    top = counts.loc["主检验：对合并 SVM"]
    mac |= {"Flip": str(int(top["翻"])), "FlipP": pval(top["单侧p"]), "FlipPls": str(int(counts.iloc[-1]["翻"]))}
    must = counts.loc["必报：检查工具的区间"]
    mac |= {"FlipTool": str(int(must["翻"])), "FlipToolP": pval(must["单侧p"])}
    if top["单侧p"] >= 0.025 or int(top["翻"]) < 4 or int(must["翻"]) >= 4:
        raise RuntimeError("互换个数的主检验或降一级的条件变了，正文 2.5、3.6 节要改")
    mac["FlipI"] = f"{100 * top['下限']:.0f}\\%～{100 * top['上限']:.0f}\\%"
    mac["FlipNir"] = str(sum("近红外" in SETS[ds][1] for ds in d.index[d["翻"]]))
    mac["LostN"] = str(int(d["凭空多出的优势"].sum()))
    variant = []
    for label, text, p in (
        ("主检验：对合并 SVM", "主检验：对手为合并 SVM", pval(top["单侧p"])),
        ("必报：检查工具的区间", "改用检查工具的区间", mac["FlipToolP"]),
        ("去掉两边都近瞎猜的", "去掉两种方法都接近随机猜测的数据集", "未检验"),
        ("敏感性：去掉土壤", "去掉土壤", pval(holm["翻转个数，敏感性：去掉土壤"])),
        ("敏感性：对手换成合并 PLS-DA", "对手换成合并 PLS-DA", pval(holm["翻转个数，敏感性：对手换成合并 PLS-DA"])),
    ):
        r = counts.loc[label]
        share = f"{100 * r['翻'] / r['数据集数']:.0f}\\%（{100 * r['下限']:.0f}\\%～{100 * r['上限']:.0f}\\%）"
        variant.append([text, str(int(r["数据集数"])), str(int(r["翻"])), share, p])
    place = sheet("109_rank_flip_baselines", "六种方法名次").groupby("情形")
    for case, key in (("平常的比法", "Use"), ("都没见过", "None"), ("都见过别的", "Eq")):
        part = place.get_group(case)
        best = mean_test(part["CNN减次强(对换挑选)"].to_numpy(float))
        mac |= {f"Rank{key}": f"{part['CNN名次'].mean():.1f}", f"Best{key}": num(best[0])}
        mac[f"Best{key}I"] = span(best[1], best[2])
    tuned = sheet("112_tuned_encoder_recheck", "计数").set_index("编码器").loc["选参后"]
    mac |= {"Tuned": str(int(tuned["还翻"])), "TunedTool": str(int(tuned["工具还翻"]))}
    mac["NotTuned"] = str(len(d) - int(tuned["数据集数"]))
    flipped = d[d["翻"]]
    clear = flipped["编码器只见过别的下限"] > 0
    below = flipped["编码器只见过别的上限"] < 0
    mac |= {"FlipOther": str(int(clear.sum())), "FlipRest": str(int((~clear).sum()))}
    if set(flipped.index[~clear]) != {"肉鸡部位", "奥地利土壤", "奶样"} or below.any():
        raise RuntimeError("换高低的来源与正文 3.6 节写的不一致")
    mac |= {"EqWin": str(int((d["都见过别的下限"] > 0).sum())), "EqLose": str(int((d["都见过别的上限"] < 0).sum()))}
    mac |= {"UseWin": str(int((d["平常的比法下限"] > 0).sum())), "NoWin": str(int((d["都没见过下限"] > 0).sum()))}
    first = sheet("109_rank_flip_baselines", "第一名计数").set_index(["情形", "第一"])["个数"]
    mac["FirstUse"] = str(int(first[("平常的比法", "CNN")]))
    mac["FirstNone"] = str(int(first.get(("都没见过", "CNN"), 0)))
    mac["FirstEq"] = str(int(first.get(("都见过别的", "CNN"), 0)))
    t = sheet("112_tuned_encoder_recheck", "逐数据集")
    t = t[t["编码器"] == "选参后"].set_index("数据集")
    level = sheet("112_tuned_encoder_recheck", "平均领先").set_index(["编码器", "情形"])
    for who, key in (("没选参", "A"), ("选参后", "B")):
        for case, tag in (("平常的比法", "U"), ("都没见过", "N")):
            r = level.loc[(who, case)]
            mac |= {f"T{key}{tag}": num(r["均值"]), f"T{key}{tag}I": span(r["下限"], r["上限"])}
    if [verdict(r) for _, r in d.iterrows()].count("换") != int(top["翻"]):
        raise RuntimeError("逐数据集的判定与汇总的个数对不上")
    # 选参后的判定也按表 4 图注的次序由区间重新判；112 号的文字先看“都没见过”一侧，两侧都含 0 时用词不同
    for head, key in (("", "Tuned"), ("工具：", "TunedTool")):
        if [verdict(r, head) for _, r in t.iterrows()].count("换") != int(mac[key]):
            raise RuntimeError("选参后按区间重判的互换个数与 112 号对不上")
    body, recheck = [], []
    for ds in d["平常的比法"].sort_values(ascending=False).index:
        r = d.loc[ds]
        again = [verdict(t.loc[ds], h) for h in ("", "工具：")] if ds in t.index else ["未查", "未查"]
        cells = [f"{num(r[c])}（{span(r[c + '下限'], r[c + '上限'])}）" for c in ("平常的比法", "都没见过")]
        sure = r["都见过别的上限"] < 0 or r["都见过别的下限"] > 0
        cells.append(num(r["都见过别的"]) + (r"\textsuperscript{*}" if sure else ""))
        body.append([name(ds), *cells, verdict(r), verdict(r, "工具："), *again])
        if ds in t.index:
            s = t.loc[ds]
            cells = [f"{num(s[c])}（{span(s[c + '下限'], s[c + '上限'])}）" for c in ("平常的比法", "都没见过")]
            tools = [
                f"{num(s['工具：' + c])}（{span(s['工具：' + c + '下限'], s['工具：' + c + '上限'])}）"
                for c in ("平常的比法", "都没见过")
            ]
            recheck.append([name(ds), *cells, again[0], *tools, again[1]])
    return {"MJTD": rows(body), "MJSG": rows(lines), "MJSH": rows(recheck), "MJSQ": rows(variant)}


# 判为见过的各篇：原文写明还是推断，照 05EXPOSURE_JUDGMENTS.csv 的“见过的依据”与裁决理由
GROUNDS = {
    "aca.2026.346159": "写明",
    "microc.2024.111513": "推断",
    "microc.2025.116575": "推断",
    "microc.2026.119681": "照规则推断，影响多半很小",
    "talanta.2025.128324": "写明，是方法本意",
    "talanta.2025.129005": "写明，只有最终模型见过",
}


# 看着被评估样品的成绩挑的各篇：(挑的是哪一类, 候选数；原文没有写全的记 0)，逐篇位置见 07AUTHOR_CHECK.md 乙表
PICKED: dict[str, tuple[str, int]] = {
    "aca.2025.344151": ("设置", 0),
    "aca.2025.344459": ("设置", 0),
    "aca.2025.344728": ("设置", 0),
    "aca.2025.344857": ("方法", 4),
    "aca.2026.345451": ("设置", 2),
    "aca.2026.345908": ("设置", 5),
    "aca.2026.346575": ("设置", 3),
    "microc.2024.111130": ("设置", 9),
    "microc.2024.111513": ("方法", 16),
    "microc.2025.113375": ("设置", 0),
    "microc.2025.113543": ("方法", 5),
    "microc.2025.116575": ("方法", 9),
    "microc.2026.118442": ("设置", 3),
    "microc.2026.119545": ("方法", 7),
    "microc.2026.120257": ("方法", 6),
    "microc.2026.120592": ("设置与方法", 12),
    "talanta.2025.129005": ("方法", 2),
    "talanta.2026.129474": ("设置", 0),
}
# 各方法机会不一样的各篇：差在哪里，照 06EXPOSURE_READINGS.md 第三项的证据
UNEQUAL = {
    "aca.2025.344857": "挑选",
    "microc.2026.119545": "带标签",
    "microc.2026.120708": "不带标签",
    "talanta.2025.128324": "不带标签",
    "talanta.2026.129422": "不带标签",
}


def picking(mac: Macros, d: pd.DataFrame) -> None:
    """挑参数的各篇做什么任务、挑什么、有几个候选；各方法机会不一样的各篇差在哪里。"""
    chosen = d[d["四"] == "是"].set_index("编号")
    if set(chosen.index) != set(PICKED) or set(d.loc[d["三"] == "不一样", "编号"]) != set(UNEQUAL):
        raise RuntimeError("逐篇的分类与判读记录对不上")
    task = chosen["任务"].value_counts()
    kind = pd.Series({k: v[0] for k, v in PICKED.items()})
    mac |= {"PickQuant": str(task["定量"]), "PickBoth": str(task["两样都有"]), "PickClass": str(task["分类"])}
    for word, key in (("设置", "PickSet"), ("方法", "PickMethod"), ("设置与方法", "PickMix")):
        mac[key] = str(int((kind == word).sum()))
    mac["PickNear"] = str(int(((chosen["任务"] != "定量") & (kind.reindex(chosen.index) != "方法")).sum()))
    known = [n for _, n in PICKED.values() if n]
    mac |= {"CandN": str(len(known)), "CandR": f"{min(known)}～{max(known)}", "CandMed": f"{np.median(known):.0f}"}
    seen = d["一"].isin(["带标签", "无标签"])
    groups = (("任务", "分类", "Class"), ("任务", "定量", "Quant"), ("任务", "两样都有", "Both"))
    for column, value, key in (*groups, ("刊", "Analytica Chimica Acta", "Aca"), ("刊", "Microchemical Journal", "Mj")):
        mac[f"See{key}"] = f"{int((seen & (d[column] == value)).sum())}/{int((d[column] == value).sum())}"
    mac["SeeTal"] = f"{int((seen & (d['刊'] == 'Talanta')).sum())}/{int((d['刊'] == 'Talanta').sum())}"


def survey(mac: Macros) -> Blocks:
    """文献计数。"""
    part = sheet("111_exposure_survey_counts", "比例").set_index("项")
    rest = sheet("111_exposure_survey_counts", "其余三项").set_index(["问", "项"])

    def share(r: Any) -> str:
        return f"{int(r['篇数'])}（{100 * r['比例']:.1f}\\%，{100 * r['下限']:.1f}\\%～{100 * r['上限']:.1f}\\%）"

    picks = {
        "See": part.loc["见过（两种合计，主口径）"], "Unk": part.loc["说不清"],
        "Fin": part.loc["见过，加上只有最终模型见过的"],
        "Not": part.loc["没见过"], "Sel": rest.loc[("四", "是")], "SelUnk": rest.loc[("四", "说不清")],
        "Une": rest.loc[("三", "不一样")], "UneUnk": rest.loc[("三", "说不清")],
        "Two": rest.loc[("五", "有")], "TwoUnk": rest.loc[("五", "说不清")],
    }  # fmt: skip
    for key, r in picks.items():
        mac |= {f"Sv{key}": str(int(r["篇数"])), f"Sv{key}C": share(r)}
        mac[f"Sv{key}R"] = share(r).split("（", 1)[1].replace("，", "（", 1)
    mac["SvN"] = str(int(part.iloc[0]["分母"]))
    kappa = sheet("111_exposure_survey_counts", "一致率").set_index("项")
    mac |= {"SvAgree": f"{100 * kappa['一致率'].min():.1f}\\%～{100 * kappa['一致率'].max():.0f}\\%"}
    mac |= {f"Kappa{k}": f"{kappa.loc[i, 'κ']:.2f}" for i, k in (("一", "A"), ("四", "B"), ("三", "C"), ("五", "D"))}
    items = [
        (
            "每个由数据学到的部件（编码器、特征提取、变量选择、降维、用整批数据的预处理）在哪些样品上得到",
            "See",
            "见过被评估样品",
            "Unk",
        ),
        ("预处理、超参数、训练轮数或方法看哪批样品的成绩挑", "Sel", "看被评估样品的成绩挑", "SelUnk"),
        ("各方法见过的样品是否一样", "Une", "不一样", "UneUnk"),
        ("同一实物样品的几条光谱有没有分到训练与评估两边", "Two", "分到了两边", "TwoUnk"),
    ]
    d = sheet("111_exposure_survey_counts", "逐篇")
    d = d[d["合格"] == "是"]
    picking(mac, d)
    seen = d[d["一"].isin(["带标签", "无标签"])]
    mac |= {"SvLab": str(int((seen["一"] == "带标签").sum())), "SvNoLab": str(int((seen["一"] == "无标签").sum()))}
    mac["SvBoth"] = str(int((seen["五"] == "有").sum()))
    strict = sheet("111_exposure_survey_counts", "上下界").set_index("项").loc["最严：只算原文直接写明的"]
    mac |= {"SvStrict": str(int(strict["篇数"])), "SvStrictR": share(strict).split("（", 1)[1].replace("，", "（", 1)}
    if int((seen["见过的依据"] == "原文写明").sum()) != int(strict["篇数"]):
        raise RuntimeError("写明的篇数与最严口径对不上")
    if ((seen["一"] == "带标签") & (seen["五"] != "有")).any():
        raise RuntimeError("出现了划分干净而带标签见过的论文，正文 3.5 节要改")
    rival = int((d["三"] != "没有对照").sum())
    une = int(rest.loc[("三", "不一样"), "篇数"])
    wilson = stats.binomtest(une, rival).proportion_ci(0.95, method="wilson")
    mac |= {"SvRival": str(rival), "SvNoRival": str(len(d) - rival)}
    mac["SvUneRivalR"] = f"{100 * une / rival:.1f}\\%（{100 * wilson.low:.1f}\\%～{100 * wilson.high:.1f}\\%）"
    table = [[str(i + 1), q, what, mac[f"Sv{k}C"], mac[f"Sv{u}"]] for i, (q, k, what, u) in enumerate(items)]
    low, high = (f"{100 * v:.1f}\\%" for v in (wilson.low, wilson.high))
    among = f"{une}（{100 * une / rival:.1f}\\%，{low}～{high}）"
    table.insert(3, ["", "", f"不一样，只算有对照方法的 {rival} 篇", among, mac["SvUneUnk"]])
    short = {"Analytica Chimica Acta": "aca", "Microchemical Journal": "microc", "Talanta": "talanta"}
    mac |= {
        "SvAca": str(int((d["刊"] == "Analytica Chimica Acta").sum())),
        "SvMj": str(int((d["刊"] == "Microchemical Journal").sum())),
    }
    mac["SvTal"] = str(int((d["刊"] == "Talanta").sum()))
    listing = []
    for i, (_, r) in enumerate(d.iterrows()):
        doi = "10.1016/j." + str(r["编号"])
        if short[str(r["刊"])] not in doi:
            raise RuntimeError(f"编号与刊名对不上：{doi}")
        level = {"带标签": "见过（带标签）", "无标签": "见过（不带标签）"}.get(str(r["一"]), str(r["一"]))
        why = GROUNDS.get(str(r["编号"]), "")
        if bool(why) != (str(r["一"]) in ("带标签", "无标签") or str(r["编号"]) == "talanta.2025.129005"):
            raise RuntimeError(f"{r['编号']} 判为见过的依据没有写")
        pick, ask, both = (str(r[c]) for c in ("四", "三", "五"))
        if pick == "是":
            what, n = PICKED[str(r["编号"])]
            pick = f"{what}（{n}）" if n else what
        if ask == "不一样":
            ask = f"不一样，{UNEQUAL[str(r['编号'])]}"
        cells = [pick, ask, both]
        listing.append([str(i + 1), rf"\texttt{{{doi[8:]}}}", str(r["任务"]), level, why, *cells])
    return {"MJTC": rows(table), "MJSJ": rows(listing)}


def tool(mac: Macros) -> Blocks:
    """检查工具在人工数据上的检验。"""
    miss = sheet("106_exposure_audit_simulation", "误判逐格")
    bar = sheet("106_exposure_audit_simulation", "过关线").set_index("过关线")["实测"]
    mac |= {"ToolErr": str(int(miss["误判"].sum())), "ToolN": f"{1000 * len(miss):,}".replace(",", r"\,")}
    mac |= {"ToolBias": num(bar["偏差，单格最大"], 4), "ToolCover": num(bar["覆盖，合计最低"])}
    d = sheet("106_exposure_audit_simulation", "样品数与判出率")
    wide = d.pivot(index="真实虚高", columns="每类样品", values="mean")
    label = {
        "(0.02, 0.03]": "0.02～0.03",
        "(0.03, 0.05]": "0.03～0.05",
        "(0.05, 0.1]": "0.05～0.10",
        "(0.1, 1.0]": "0.10 以上",
    }
    got = [k for k in wide.index if k in label]
    if len(got) != len(label):
        raise RuntimeError(f"判出率的分档变了：{list(wide.index)}")
    body = [[label[k], *(f"{100 * wide.loc[k, n]:.0f}\\%" for n in (20, 40, 60, 120))] for k in label]
    mac |= {
        "ToolBig": f"{100 * wide.loc['(0.1, 1.0]', 40]:.0f}\\%",
        "ToolSmall": f"{100 * wide.loc['(0.03, 0.05]', 20]:.0f}\\%",
        "ToolMid": f"{100 * wide.loc['(0.05, 0.1]', 20]:.0f}\\%",
    }
    real = sheet("118_tool_on_datasets", "逐数据集").set_index("数据集")
    clean = sheet("108_reuse_main_test", "逐数据集").set_index("数据集")["U"]
    lines = []
    for ds in clean.sort_values(ascending=False).index:
        r = real.loc[ds]
        half = [int(r["每半每类最少"]), int(r["每半每类最多"])]
        size = str(half[0]) if half[0] == half[1] else f"{half[0]}～{half[1]}"
        lines.append([name(ds), size, num(clean[ds]), f"{num(r['U'])}（{span(r['下限'], r['上限'])}）", str(r["判定"])])
    word = real["判定"].value_counts()
    mac |= {"ToolYes": str(int(word.get("有", 0))), "ToolUnsure": str(int(word.get("看不清", 0)))}
    mac["ToolNil"] = str(int(word.get("可以忽略", 0)))
    unsure = [name(ds) for ds in clean.sort_values(ascending=False).index if real.loc[ds, "判定"] == "看不清"]
    mac["ToolUnsureList"] = "、".join(unsure)
    return {"MJSI": rows(body), "MJSP": rows(lines)}


def older(mac: Macros) -> Blocks:
    """旧的 6 个数据集、21 个数据集合并与虚高来源。"""
    pool = sheet("113_swap_and_pooled", "合并")
    pool = pool[pool["量"] == "U"].set_index(["旧数据集用", "口径"])
    for run, tag in (("第一遍", ""), ("第二遍", "B")):
        r = pool.loc[(run, "全部")]
        mac |= {f"Pool{tag}": num(r["均值"]), f"Pool{tag}I": span(r["下限"], r["上限"]), f"Pool{tag}P": pval(r["p"])}
        mac |= {
            f"Pool{tag}Med": num(r["中位数"]),
            f"Pool{tag}Pos": str(int(r["为正"])),
            f"Pool{tag}Sd": num(r["数据集间标准差"], 2),
        }
    fresh = sheet("113_swap_and_pooled", "新还是旧").set_index(["量", "旧数据集用", "口径"])
    for quantity in ("U", "G"):
        for run, tag in (("第一遍", ""), ("第二遍", "B")):
            r = fresh.loc[(quantity, run, "全部")]
            key = f"New{quantity}{tag}"
            mac |= {key: num(r["新减旧"]), f"{key}I": span(r["下限"], r["上限"]), f"{key}P": pval(r["p"])}
    across = sheet("102_reuse_replicate", "跨数据集检验")
    across = across[across["p_Holm六族"].notna() & (across["口径"] == "五个公开数据集")].set_index(["方法", "运行"])
    for code, key in (("cnn", "C"), ("mlp", "M")):
        low = [num(across.loc[(code, run), "去一数据集最小"]) for run in ("第一遍", "第二遍")]
        mac[f"OldLoo{key}"] = " 与 ".join(low)
    flips = across.loc[["cnn", "mlp"], "符号翻转p"]
    if flips.nunique() != 1:
        raise RuntimeError("两种编码器两次训练的符号翻转 p 不再相同，补充材料 S9.2 节要改")
    mac["OldFlipP"] = f"{flips.iloc[0]:.4f}"
    mac["PoolNa"] = num(pool.loc[("第一遍", "只含公开的（去掉苹果）"), "均值"])
    used = sheet("113_swap_and_pooled", "合并用的逐数据集")
    first = used[used["来源"] != "旧，第二遍"]["U"]
    mac |= {"PoolMin": num(first.min()), "PoolMax": num(first.max())}
    gains = m104.gains()
    for run in "ABC":
        mac[f"Ap{run}"] = num(gains.loc[("apple_two_year", "cnn", run), "均值"])
    lines = [[zh, *(with_span(gains.loc[(ds, "cnn", run)]) for run in "ABC")] for ds, zh in OLD.items()]
    both = sheet("102_reuse_replicate", "两遍并列与判定").set_index(["口径", "方法"])
    scopes = {
        "五个公开数据集": ("5 个公开数据集", "Five"),
        "并入苹果": ("并入苹果，6 个", "Six"),
        "并入苹果，去掉 Indian Pines": ("并入苹果，去掉 Indian Pines", ""),
    }
    old_rows = []
    for scope, (zh, tag) in scopes.items():
        for i, fam in enumerate(FAMILIES):
            r = both.loc[(scope, fam)]
            line = [zh if i == 0 else "", FAMILIES[fam]]
            for run in ("第一遍", "第二遍"):
                line += [
                    f"{num(r[run + '均值'])}（{span(r[run + '下限'], r[run + '上限'])}）",
                    pval(r[f"{run}p_Holm六族"]),
                ]
            old_rows.append(line)
        if tag:
            p = both.loc[[(scope, f) for f in ("cnn", "mlp")], ["第一遍p_Holm六族", "第二遍p_Holm六族"]].to_numpy(float)
            v = both.loc[[(scope, f) for f in ("cnn", "mlp")], ["第一遍均值", "第二遍均值"]].to_numpy(float)
            mac |= {f"Old{tag}P": f"{p.min():.3f}～{p.max():.3f}", f"Old{tag}": span(v.min(), v.max())}
            c = both.loc[(scope, "cnn")]
            mac[f"Old{tag}Cnn"] = f"{num(c['第一遍均值'])} 与 {num(c['第二遍均值'])}"
            mac[f"Old{tag}CnnP"] = f"{c['第一遍p_Holm六族']:.3f} 与 {c['第二遍p_Holm六族']:.3f}"
    book = os.path.join(eu.OUTPUT_DIR, "81_within_year_split__bin512.xlsx")
    sheets = [s for s in pd.ExcelFile(book).sheet_names if str(s).endswith("重建臂")]
    rec = pd.read_excel(book, sheet_name=sheets[0])
    rec = rec[(rec["学习器"] == "FD-PCA-SRDA 融合") & (rec["测试年份"] == 2019)].set_index("训练年份")
    mac |= {
        "ApIn": f"{100 * rec.loc[2019, '测试集准确率均值']:.1f}\\%",
        "ApOut": f"{100 * rec.loc[2018, '测试集准确率均值']:.1f}\\%",
    }
    source = sheet("110_inflation_source", "逐数据集")
    effect = {"两者都有": "遍数、样品数都有", "只有遍数": "只测到遍数"}
    src = [
        [
            name(str(r["数据集"])),
            *(f"{num(r[c])}（{span(r[c + '下限'], r[c + '上限'])}）" for c in ("P", "P′", "Q")),
            effect[str(r["标签"])],
        ]
        for _, r in source.iterrows()
    ]
    scope_zh = {
        "全部": "全部",
        "只含公开的（去掉苹果）": "去掉苹果",
        "去掉 Indian Pines": "去掉 Indian Pines",
        "去掉玉米与药片": "去掉玉米与药片",
    }
    both_runs = sheet("113_swap_and_pooled", "合并").set_index(["量", "旧数据集用", "口径"])
    merged = []
    for q in ("U", "G"):
        for i, (scope, zh) in enumerate(scope_zh.items()):
            a, b = both_runs.loc[(q, "第一遍", scope)], both_runs.loc[(q, "第二遍", scope)]
            merged.append(
                [
                    f"${q}$" if i == 0 else "",
                    zh,
                    str(int(a["数据集数"])),
                    with_span(a),
                    with_span(b),
                    num(a["数据集间标准差"], 2),
                    span(a["预测下限"], a["预测上限"], 2),
                    num(a["中位数"]),
                ]
            )
    return {"MJSD": rows(src), "MJSK": rows(lines), "MJSL": rows(old_rows), "MJSM": rows(merged)}


def overview(mac: Macros, npz: str) -> Blocks:
    """数据集表与主要结果表。"""
    inv = sheet("107_new_dataset_inventory", "数据集").set_index("数据集")
    dom = sheet("107_new_dataset_inventory", "逐域")
    dom = dom[dom["可作留出域"]]
    z = np.load(npz, allow_pickle=True)
    lines = []
    for ds, (zh, kind, unit, domain, klass, cite) in SETS.items():
        r, wl = inv.loc[ds], z[f"{ds}|wl"]
        lo, hi = f"{wl.min():.0f}", f"{wl.max():.0f}"
        where = {"nm": f"{lo}～{hi} nm", "cm": rf"{lo}～{hi} cm\textsuperscript{{$-$1}}", "": f"第 {lo}～{hi} 点"}[unit]
        least = dom[dom["数据集"] == ds]["每半每类最少"]
        size = f"{least.min()}" if least.min() == least.max() else f"{least.min()}～{least.max()}"
        use = f"{int(r['域数'])}（{int(r['可作留出域'])}）"
        lines.append(
            [
                rf"{zh}\ucite{{{cite}}}",
                f"{kind}，{where}",
                str(int(r["波段数"])),
                domain,
                use,
                klass,
                str(int(r["样品数"])),
                size,
            ]
        )
    bands = inv.loc[list(SETS), "波段数"]
    half = sheet("107_new_dataset_inventory", "主检验功效").set_index("假定")["功效"]
    mac |= {
        "BandMin": str(int(bands.min())),
        "BandMax": f"{int(bands.max())}",
        "HalfMin": str(int(dom["每半每类最少"].min())),
    }
    mac |= {"PowFull": num(half.iloc[0]), "PowSeventy": num(half.iloc[1]), "PowHalf": num(half.iloc[2])}
    six = m107.power_table(6).set_index("假定")["功效"]
    mac |= {"PowSix": num(six.iloc[0], 2), "PowSixSeventy": num(six.iloc[1], 2)}
    mac |= {"SoilN": str(len(SOIL)), "SetN": str(len(SETS))}
    q = {"U": "见过被评估的样品，$U$", "G": "见过同域别的样品，$G$", "V": "看被评估样品的成绩挑，$V$"}
    top = [
        [q["U"], "CNN", f"{mac['U']}（{mac['UI']}）", mac["UMed"], f"{mac['UMin']}～{mac['UMax']}", mac["UP"], "主检验"]
    ]
    for code, key in FAM_KEY.items():
        nd = (
            mac[f"U{key}"],
            mac[f"U{key}I"],
            mac[f"U{key}Med"],
            f"{mac[f'U{key}Min']}～{mac[f'U{key}Max']}",
            mac[f"U{key}P"],
        )
        top.append(["", FAMILIES[code], f"{nd[0]}（{nd[1]}）", *nd[2:], "次要，校正"])
    top.append(
        [
            "",
            "CNN，新旧 21 个合并",
            f"{mac['Pool']}（{mac['PoolI']}）",
            mac["PoolMed"],
            f"{mac['PoolMin']}～{mac['PoolMax']}",
            mac["PoolP"],
            "次要",
        ]
    )
    each = sheet("113_swap_and_pooled", "等量替换逐数据集")
    top.append(
        [
            q["G"],
            "CNN",
            f"{mac['G']}（{mac['GI']}）",
            mac["GMed"],
            span(each["G"].min(), each["G"].max()),
            mac["GP"],
            "次要",
        ]
    )
    top.append(
        [
            "",
            "CNN，样品总数不变",
            f"{mac['Gs']}（{mac['GsI']}）",
            mac["GsMed"],
            span(each["GS"].min(), each["GS"].max()),
            mac["GsPh"],
            "次要，校正",
        ]
    )
    grids = {
        "PL": ("PLS-DA，64 个候选", "主检验"),
        "PS": ("PLS-DA，只挑 8 种预处理", "次要，校正"),
        "SL": ("SVM，128 个候选", "次要，校正"),
        "SS": ("SVM，只挑 8 种预处理", "次要，校正"),
    }
    for i, (key, (what, kind)) in enumerate(grids.items()):
        top.append(
            [
                q["V"] if i == 0 else "",
                what,
                f"{mac['V' + key]}（{mac[f'V{key}I']}）",
                mac[f"V{key}Med"],
                f"{mac[f'V{key}Min']}～{mac[f'V{key}Max']}",
                mac[f"V{key}P"],
                kind,
            ]
        )
    return {"MJTA": rows(lines), "MJTB": rows(top)}


def bands(mac: Macros) -> Blocks:
    """旧数据集的判别波段：沿用 104 号的表体，去掉引用序号（补充材料没有文献表）。"""
    got: str = m104.band_blocks({})["NWC"].replace(m104.NONE_FOUND, "所引文献未给出")
    return {"MJSN": re.sub(r"\\ucite\{\w+\}", "", got)}


def english_macro(key: str, value: str) -> str:
    """正文里直接嵌在句中的宏：并列的最后一项用 and，句中的数据集名小写开头。"""
    text: str = m119.english(value, " and ")
    if key == "ToolUnsureList":
        text = re.sub(r"(?<![^ ])[HCW](?=[a-z])", lambda m: m.group(0).lower(), text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--npz", default=NPZ)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    eu.log_experiment_header(logger, {"任务": "改稿的数字宏与表体", **vars(args)})
    mac: Macros = {}
    blocks: Blocks = {}
    for build in (exposure, selection, comparison, survey, tool, older, bands):
        blocks |= build(mac)
    blocks |= overview(mac, args.npz) | band_check(mac, args.npz)
    if bad := [k for k in mac if not k.isalpha()]:
        raise RuntimeError(f"宏名含非字母：{bad}")
    keys = [k for k in blocks if k.startswith("MJS")]
    ok = True
    for lang in ("zh", "en"):
        use = blocks if lang == "zh" else {k: m119.english(v) for k, v in blocks.items()}
        words = mac if lang == "zh" else {k: english_macro(k, v) for k, v in mac.items()}
        use = use | {"MJ": "".join(f"\\newcommand{{\\Mj{k}}}{{{v}}}\n" for k, v in words.items())}
        ok &= m68.replace_blocks(m68.MAIN[lang], {k: v for k, v in use.items() if k not in keys}, args.check, logger)
        ok &= m68.replace_blocks(m68.TEX[lang], {k: use[k] for k in ("MJ", *keys)}, args.check, logger)
    if not args.check:
        table = pd.DataFrame({"宏": [f"\\Mj{k}" for k in mac], "值": list(mac.values())})
        eu.write_script_workbook(__file__, {0: ("数字宏", table)})
    logger.close()
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
