"""107_new_dataset_inventory.py: 新数据集的整理、核数、查重复样品与功效；不训练模型。

为什么:
    主检验只用新数据集，数据表、类别界、排除规则要在看到任何模型结果之前定死（计划 9.18、9.24、9.26、9.28—9.30）。
整理规则（逐条写死）:
    一行 = 一个实物样品在一个域里的平均光谱；鸡胸肉同一块肉的鲜、冻融各一行。同一样品的重复扫描先平均。
    类别：连续目标取三分位，界由各域等权合并后定；鸡胸肉为鲜与冻融；牛肉饼为纯牛肉、豌豆、大豆、鹰嘴豆。
    完全相同的光谱：同一域、同一标签的留一条，其余全删（原始数据的抄录错误，分不清哪条是真的）。
    每域每类多于 200 个样品的，按固定种子抽 200 个。
    谷物     四家单位的整粒小麦，1100—1650 nm 按 5 nm 插值。蛋白质统一到干基、氮乘 5.7：Perten 乘 5.7/6.25；CRA-W 不动；
             Grainit 与 Cordoba 按原样计，用水分折算，水分缺的用该域中位数。两家没有写明氮的系数，按小麦惯用的 5.7 看。
    手持土壤 样品最多的 6 台仪器；同一土样在一台仪器上的重复扫描取平均；黏粒三分位。
    土壤中红外 OSSL 1.2 版，去掉 LUCAS 两个子库（许可），再取样品最多的 6 个子库；每 8 个相邻波数取平均；
             去掉与手持土壤库同一批的土样（KSSL 子库的 layer 编号与手持库的 lay_id 相同）。
    鸡胸肉   三种测量状态。
    牛肉饼   手持仪与成像仪的平均光谱，1000—1676 nm 按手持仪波长插值，成像仪反射率取负对数。
    汽油     1064 与 785 nm 两台拉曼，400—2300 cm-1 按 4 cm-1 插值；辛烷值三分位；十二项参考值全同的两行算同一样品。
    葡萄     Crimson 品种 9—12 月四批；整果平均光谱，果与背景按平均图像的大津阈值分开；糖度三分位。
    以下为扩名单一轮找到的。一套数据能按几种方式分域时，按“仪器、年份、来源单位、测量状态”的次序取第一个达标的；
    分域多于 6 个的取样品最多的 6 个；1 nm 或更密的光谱每 5 点（小麦毒素 0.5 nm，每 4 点）取平均。
    奶样     四个牧场；波长轴是仪器的序号 240—1299；血清游离脂肪酸三分位。
    小麦毒素 整粒与磨粉两种状态，同一批样品；呕吐毒素三分位，低于检出限的按检出限计。按年份分域不达标。
    松树     2023、2024 两年；针叶；主梢病斑长度定的抗、中、感三类。同一棵树两年类别可以不同，按树拆分。
    肉鸡部位 鲜与冻融两种状态；胸、大腿、小腿、肝四类。鲜样与冻融样怎么对应没有写明，按登记表里的 20 组整组拆分。
    瑞士土壤 两台仪器；风干过筛的土样；黏粒三分位（水分是田间值，不对应风干样，不用）。
    奥地利土壤 采样年份；同一地点只留编号最小的一个样；有机碳三分位。
    巴西土壤 提供土样的单位；砂粒三分位。
    木薯     四个年份；鲜根中段；一个田间小区算一个样品；比重法干物质三分位。
    发酵液   八台拉曼仪里取样品最多的 6 台；一个配方算一个样品；葡萄糖三分位；304—1940 cm-1 按 4 cm-1 插值。
    尿样     532 与 633 nm 两种激发；一人一条平均光谱；卒中与对照。
核数规则:
    同一批样品跨域都测过的（见 SHARED），样品随机分三份，一份只进源域，两份作留出域的 A、B，
    所以每半每类 = 该域该类样品数 ÷ 3；其余 ÷ 2。
    每半每类都不少于 14 个的域才当留出域，其余只进源域；至少有 2 个域能当留出域的数据集才算达标。
查重:
    谷物看国家与年份有没有交集；两套土壤库按编号并核黏粒含量；各数据集跨样品的光谱是否完全相同。
功效:
    主检验按数据集层均值的双侧 t 检验（均值 0.026、标准差 0.020，另看打七折与减半）；
    单个留出域“判得出有虚高”的比例，按该域两半合计的每类样品数从 106 号的人工数据表插值，超过 120 的按 120。
输入:
    --data_root 下的 zenodo/<记录号>/、chicken/、fuel/、beef/、grape/、ossl/、more/（来源与哈希见计划 9.28、9.30）
    04outputs/106_exposure_audit_simulation.xlsx
输出:
    04outputs/107_new_dataset_inventory.xlsx
    --out_npz：整理好的光谱与标签，供训练用（不进 git，不再分发）
运行方式:
    python code/107_new_dataset_inventory.py --data_root data/new --out_npz 04outputs/formal_seeds/107_new_datasets.npz
"""

from __future__ import annotations

import argparse
import glob
import io
import os
import zipfile
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyreadr  # type: ignore[import-untyped]
from scipy import io as sio
from scipy import stats

import export_utils as eu

NDArray = npt.NDArray[Any]
STEM = "107_new_dataset_inventory"
SEED, CAP, MIN_HALF, MAX_DOMAIN, FACTOR = 107, 200, 14, 6, 5.7
GRAIN = {  # 域: (记录号/压缩包, 表)
    "Perten": ("15838136/sensAIfood_Perten.zip", "Wheat_sensAIfood_Perten.csv"),
    "Grainit": ("15838272/sensAIfood_Grainit.zip", "Wheat_sensAIfood_Grainit.csv"),
    "CRA-W": ("16108496/sensAIfood_CRAW.zip", "Protein/Wheat_sensAIfood_Protein_5046_NIRS5000_CRAW.csv"),
    "Cordoba": ("16759587/sensAIfood_UnivCordoba_v2.zip", "Wheat_sensAIfood_UnivCordoba_v2.csv"),
}
NEO = "zenodo/13122321/Neospectra_WoodwellKSSL_soil+site+NIR.csv"
OSSL, CLAY = "ossl/ossl_all_L1_v1.2.csv.gz", "clay.tot_usda.a334_w.pct"
SHARED = ("手持土壤", "鸡胸肉", "牛肉饼", "汽油", "小麦毒素", "松树", "肉鸡部位", "瑞士土壤", "发酵液", "尿样")
Table = tuple[pd.DataFrame, NDArray, NDArray]  # 元数据（domain、sample、value 或 label，可有 group）、光谱、波长


def number_columns(columns: pd.Index) -> list[str]:
    """列名是数字的列。"""
    return [c for c in columns if str(c).strip().replace(".", "", 1).isdigit()]


def resample(x: NDArray, wl: NDArray, grid: NDArray) -> NDArray:
    """逐条线性插值到新网格。"""
    order = np.argsort(wl)
    return np.stack([np.interp(grid, wl[order], row[order]) for row in x])


def average(df: pd.DataFrame, keys: list[str], x: NDArray) -> tuple[pd.DataFrame, NDArray]:
    """同一组键的几条光谱取平均。"""
    code = df.groupby(keys, sort=True).ngroup().to_numpy()
    total = np.zeros((code.max() + 1, x.shape[1]))
    np.add.at(total, code, x)
    meta = df.groupby(keys, sort=True).first().reset_index()
    return meta, total / np.bincount(code)[:, None]


def grain(root: str) -> Table:
    """四家单位的整粒小麦。"""
    grid = np.arange(1100.0, 1651.0, 5.0)
    metas, xs = [], []
    for domain, (archive, name) in GRAIN.items():
        with zipfile.ZipFile(os.path.join(root, "zenodo", archive)) as z:
            d = pd.read_csv(io.BytesIO(z.read(name)))
        d = d[d["Protein"] > 0].reset_index(drop=True)
        value = d["Protein"].astype(float)
        if domain == "Perten":
            value = value * FACTOR / 6.25
        elif domain != "CRA-W":
            water = d["Moisture"].where(d["Moisture"] > 0)
            value = value / (1 - water.fillna(water.median()) / 100)
        cols = number_columns(d.columns)
        xs.append(resample(d[cols].to_numpy(float), np.array(cols, dtype=float), grid))
        info = d[["Country", "Year"]].astype(str).agg(" ".join, axis=1)
        metas.append(
            pd.DataFrame({"domain": domain, "sample": domain + d["ID"].astype(str), "value": value, "来源": info})
        )
    return pd.concat(metas, ignore_index=True), np.concatenate(xs), grid


def neospectra(root: str) -> Table:
    """手持土壤库：样品最多的几台仪器。"""
    path = os.path.join(root, NEO)
    cols = number_columns(pd.read_csv(path, nrows=1).columns)
    d = pd.read_csv(path, usecols=["kssl_id", "SCANNER", "clay_tot_psa", *cols], low_memory=False)
    d = d[d[cols].notna().all(axis=1) & d["clay_tot_psa"].notna()].reset_index(drop=True)
    meta, x = average(d[["SCANNER", "kssl_id", "clay_tot_psa"]], ["SCANNER", "kssl_id"], d[cols].to_numpy(float))
    meta = meta.set_axis(["domain", "sample", "value"], axis=1)
    keep = meta["domain"].isin(meta["domain"].value_counts().index[:MAX_DOMAIN]).to_numpy()
    wl = np.array(cols, dtype=float)
    order = np.argsort(wl)
    return meta[keep].reset_index(drop=True), x[keep][:, order], wl[order]


def ossl(root: str) -> Table:
    """土壤中红外：去掉许可不合的子库，以及与手持土壤库同一批的土样。"""
    path = os.path.join(root, OSSL)
    head = pd.read_csv(path, nrows=1).columns
    mir = [c for c in head if c.startswith("scan_mir.") and c.endswith("_abs")]
    use = ["dataset.code_ascii_txt", "id.layer_local_c", CLAY]
    n = len(mir) // 8
    metas, xs = [], []
    kinds = dict.fromkeys(use[:2], str)
    for d in pd.read_csv(path, usecols=[*use, *mir], chunksize=4000, dtype=kinds):
        ok = d[CLAY].notna() & d[mir].notna().all(axis=1) & ~d[use[0]].str.contains("LUCAS")
        metas.append(d.loc[ok, use])
        xs.append(d.loc[ok, mir].to_numpy(float)[:, : 8 * n].reshape(int(ok.sum()), n, 8).mean(2))
    meta = pd.concat(metas, ignore_index=True).set_axis(["domain", "sample", "value"], axis=1)
    x = np.concatenate(xs)
    twin = pd.read_csv(os.path.join(root, NEO), usecols=["lay_id"])["lay_id"].astype(str).unique()
    keep = ~((meta["domain"] == "KSSL.SSL") & meta["sample"].isin(twin))
    keep &= meta["domain"].isin(meta["domain"].value_counts().index[:MAX_DOMAIN])
    meta["sample"] = meta["domain"] + meta["sample"]
    wn = np.array([float(c.split(".")[1].split("_")[0]) for c in mir])[: 8 * n].reshape(n, 8).mean(1)
    return meta[keep].reset_index(drop=True), x[keep.to_numpy()], wn


def chicken(root: str) -> Table:
    """鸡胸肉：三种测量状态，鲜与冻融。"""
    d = pd.read_csv(os.path.join(root, "chicken", "v2.csv"), sep=";")
    cols = list(d.columns[4:])
    meta, x = average(d.iloc[:, :4], ["Scan_type", "Sample_number", "Freshness"], d[cols].to_numpy(float))
    meta = meta[["Scan_type", "Sample_number", "Freshness"]].set_axis(["domain", "sample", "label"], axis=1)
    return meta, x, np.array([float(c.lstrip("X")) for c in cols])


def beef(root: str) -> Table:
    """牛肉饼：手持仪与成像仪。"""
    base = os.path.join(root, "beef")
    d = pd.read_csv(os.path.join(base, "microNIR", "All_data.csv"), sep=";", dtype=str, encoding_errors="replace")
    d = d[d["sample_code"].fillna("").str.match(r"\d{5}-\d")].reset_index(drop=True)
    cols = [c for c in d.columns if c.replace(",", "", 1).isdigit()]
    wl = np.array([float(c.replace(",", ".")) for c in cols])
    d["sample"] = d["sample_code"].str[:5].astype(int)
    values = np.stack([pd.to_numeric(d[c].str.replace(",", ".")).to_numpy(float) for c in cols], axis=1)
    meta, x = average(d[["sample", "sample_protein"]], ["sample"], values)
    m = sio.loadmat(os.path.join(base, "HSI", "meanSpectra", "All_mean.mat"))
    grid = wl[wl >= 1000]
    image = pd.DataFrame({"sample": m["allLabels"].ravel().astype(int), "sample_protein": m["protein"].ravel()})
    cube = -np.log10(np.clip(resample(m["hsAll"].astype(float), m["wv"].ravel().astype(float), grid), 1e-4, None))
    both = pd.concat([meta.assign(domain="手持仪"), image.assign(domain="成像仪")], ignore_index=True)
    both["label"] = both["sample_protein"].astype(int)
    return both[["domain", "sample", "label"]], np.concatenate([x[:, wl >= 1000], cube]), grid


def fuel(root: str) -> Table:
    """汽油拉曼：两台仪器逐行对应。"""
    grid = np.arange(400.0, 2301.0, 4.0)
    metas, xs, refs = [], [], []
    for domain, tag in (("1064 nm", "bench"), ("785 nm", "hand")):
        d = pd.concat(
            [pd.read_parquet(os.path.join(root, "fuel", tag, f"{s}.parquet")) for s in ("train", "val", "test")],
            ignore_index=True,
        )
        cols = number_columns(d.columns)
        ref = d.drop(columns=cols).fillna(-9.0).round(4)
        refs.append(ref)
        xs.append(resample(d[cols].to_numpy(float), np.array(cols, dtype=float), grid))
        sample = ref.groupby(list(ref.columns), sort=False).ngroup()
        metas.append(pd.DataFrame({"domain": domain, "sample": sample, "value": d["Research Octane Number"]}))
    if not np.array_equal(refs[0].to_numpy(), refs[1].to_numpy()):
        raise ValueError("两台仪器的参考值不是逐行相同，样品对不上")
    meta, x = average(pd.concat(metas, ignore_index=True), ["domain", "sample"], np.concatenate(xs))
    return meta, x, grid


def otsu(image: NDArray) -> float:
    """大津阈值。"""
    count, edge = np.histogram(image, bins=256)
    mid = (edge[:-1] + edge[1:]) / 2
    low = np.cumsum(count)[:-1]
    high = count.sum() - low
    total = np.cumsum(count * mid)
    between = low * high * (total[:-1] / np.maximum(low, 1) - (total[-1] - total[:-1]) / np.maximum(high, 1)) ** 2
    return float(mid[int(np.argmax(between))])


def grape(root: str) -> Table:
    """葡萄：一个品种的四批。"""
    truth = pd.read_csv(os.path.join(root, "grape", "imagesGroundTruth.txt"), sep="\t")
    truth = truth[truth["Type"] == "Crimson"].reset_index(drop=True)
    rows = []
    with zipfile.ZipFile(os.path.join(root, "grape", "multispectralImagesArrays.zip")) as z:
        path = {os.path.basename(n): n for n in z.namelist()}
        for name in truth["ArrayName"]:
            cube = np.load(io.BytesIO(z.read(path[name]))).astype(float)
            grey = cube.mean(2)
            rows.append(cube[grey > otsu(grey)].mean(0))
    meta = pd.DataFrame({"domain": truth["Measure"], "sample": truth["ArrayName"], "value": truth["Brix Index"]})
    return meta, np.stack(rows), np.arange(37.0)


def find(root: str, pattern: str) -> str:
    """more/ 下唯一的一个文件。"""
    hits = sorted(glob.glob(os.path.join(root, "more", pattern), recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"{pattern} 找到 {len(hits)} 个")
    return hits[0]


def thin(x: NDArray, wl: NDArray, step: int) -> tuple[NDArray, NDArray]:
    """每 step 个相邻波长取平均，尾数舍去。"""
    n = len(wl) // step
    return x[:, : n * step].reshape(len(x), n, step).mean(2), wl[: n * step].reshape(n, step).mean(1)


def biggest(meta: pd.DataFrame) -> NDArray:
    """样品最多的至多 MAX_DOMAIN 个域。"""
    count = meta.groupby("domain")["sample"].nunique().sort_values(ascending=False, kind="stable")
    return np.asarray(meta["domain"].isin(count.index[:MAX_DOMAIN]))


def milk(root: str) -> Table:
    """奶样中红外：四个牧场。"""
    d = pd.read_excel(find(root, "F23716995/*.xlsx"))
    cols = [c for c in d.columns if str(c).startswith("X") and str(c)[1:].isdigit()]
    meta = pd.DataFrame({"domain": d["Dairy farm"], "sample": d["Dairy farm"] + d["ID"].astype(str)})
    meta["value"] = d["NEFA (mmol L-1)"].astype(float)
    meta, x = average(meta, ["domain", "sample"], d[cols].to_numpy(float))
    return meta, x, np.array([float(c[1:]) for c in cols])


def mycotoxin(root: str) -> Table:
    """小麦呕吐毒素：整粒与磨粉。"""
    metas, xs = [], []
    wl = np.empty(0)
    for domain, name in (("整粒", "intact"), ("磨粉", "milled")):
        d = pd.read_excel(find(root, f"Z20931696/nirs_{name}.xlsx"))
        d = d[d["Deoxynivalenol"].notna()].reset_index(drop=True)
        value = d["Deoxynivalenol"].astype(str).str.lstrip("<").astype(float)
        cols = number_columns(d.columns)
        x, wl = thin(d[cols].to_numpy(float), np.array(cols, dtype=float), 4)
        xs.append(x)
        metas.append(pd.DataFrame({"domain": domain, "sample": d["Sample_ID"], "value": value}))
    return pd.concat(metas, ignore_index=True), np.concatenate(xs), wl


def pine(root: str) -> Table:
    """松树针叶中红外：两年。"""
    d = pd.read_csv(find(root, "Z17732890/FTIR_Diplodia_avr_2der.csv"), encoding="latin1")
    d = d[d["Tissue"] == "Needle"].reset_index(drop=True)
    cols = [c for c in d.columns if c.startswith("X") and c[1:].replace(".", "", 1).isdigit()]
    meta = d[["Year", "Family_Tree", "Pheno_leader"]].set_axis(["domain", "sample", "label"], axis=1)
    return meta, d[cols].to_numpy(float), np.array([float(c[1:]) for c in cols])


def broiler(root: str) -> Table:
    """肉鸡四个部位：鲜与冻融。"""
    base = os.path.dirname(os.path.dirname(find(root, "M7hv3yzbdwy/**/samples.csv")))
    info = pd.read_csv(os.path.join(base, "metadata", "samples.csv"))
    d = pd.read_csv(os.path.join(base, "spectra", "sample_spectra.csv"))
    d = d.merge(info[["sample", "set", "position_in_set"]], on="sample", validate="one_to_one")
    cols = number_columns(d.columns)
    piece = d["tissue"] + "_" + d["set"].astype(str) + "_" + d["position_in_set"].astype(str)
    meta = pd.DataFrame({"domain": d["state"], "sample": piece, "label": d["tissue"], "group": d["set"]})
    return meta, d[cols].to_numpy(float), np.array(cols, dtype=float)


def swiss(root: str) -> Table:
    """瑞士土壤：两台仪器，风干过筛样。"""
    grid = np.arange(1350.0, 2501.0, 5.0)
    lab = pd.read_csv(find(root, "Z11204174/01_*.csv"), sep=None, engine="python")
    metas, xs = [], []
    for domain, name in (("PSR+3500", "02"), ("NeoSpectra", "03")):
        d = pd.read_csv(find(root, f"Z11204174/{name}_*.csv"), sep=None, engine="python")
        d = d[d["scantype"] == "l"].merge(lab[["km_id", "clay_pc"]], on="km_id", validate="one_to_one")
        cols = number_columns(d.columns)
        xs.append(resample(d[cols].to_numpy(float), np.array(cols, dtype=float), grid))
        metas.append(pd.DataFrame({"domain": domain, "sample": d["km_id"], "value": d["clay_pc"]}))
    return pd.concat(metas, ignore_index=True), np.concatenate(xs), grid


def austria(root: str) -> Table:
    """奥地利土壤：采样年份，一个地点一个样。"""
    d = pd.read_excel(find(root, "Z15772618/*.xlsx"), sheet_name="Dataset")
    d = d[d["SOC"].notna() & d["Sampling_year"].notna()].sort_values("Sample_number")
    d = d.drop_duplicates("Experiment_number").reset_index(drop=True)
    cols = number_columns(d.columns)
    d = d[d[cols].notna().all(axis=1)].reset_index(drop=True)
    x, wl = thin(d[cols].to_numpy(float), np.array(cols, dtype=float), 5)
    year = d["Sampling_year"].astype(int).astype(str)
    meta = pd.DataFrame({"domain": year, "sample": d["Experiment_number"], "value": d["SOC"].astype(float)})
    keep = biggest(meta)
    return meta[keep].reset_index(drop=True), x[keep], wl


def brazil(root: str) -> Table:
    """巴西土壤：提供土样的单位。"""
    path = find(root, "Z8361419/*.xlsx")
    lab = pd.read_excel(path, sheet_name="BSSL_Soil_Attributes_Dataset").rename(columns=str.strip)
    d = pd.read_excel(path, sheet_name="Vis_NIR_SWIR_Dataset").rename(columns=lambda c: str(c).strip())
    d = d.merge(lab[["ID_Unique", "Sand_gkg"]], on="ID_Unique", validate="one_to_one")
    cols = number_columns(d.columns)
    d = d[d["Sand_gkg"].notna() & d[cols].notna().all(axis=1)].reset_index(drop=True)
    x, wl = thin(d[cols].to_numpy(float), np.array(cols, dtype=float), 5)
    meta = d[["Owner_code", "ID_Unique", "Sand_gkg"]].set_axis(["domain", "sample", "value"], axis=1)
    keep = biggest(meta)
    return meta[keep].reset_index(drop=True), x[keep], wl


def cassava(root: str) -> Table:
    """木薯鲜根中段：四个年份，一个小区一个样品。"""
    d = next(iter(pyreadr.read_r(find(root, "F30518312/**/dados_SCiO_2018_2024.RData")).values()))
    for c in ("Year", "Trial", "plot_name", "Sample_type", "Part_of_Root"):
        d[c] = d[c].astype(str)
    cols = number_columns(d.columns)
    ok = (d["Sample_type"] == "Fresh root") & (d["Part_of_Root"] == "Central") & d["DMC_grav"].notna()
    d = d[ok & d[cols].notna().all(axis=1)].reset_index(drop=True)
    meta = pd.DataFrame({"domain": d["Year"], "sample": d["Trial"] + "|" + d["plot_name"], "value": d["DMC_grav"]})
    meta, x = average(meta, ["domain", "sample"], d[cols].to_numpy(float))
    return meta, x, np.array(cols, dtype=float)


def broth(root: str) -> Table:
    """发酵液组分的拉曼光谱：几台仪器，一个配方一个样品。"""
    grid = np.arange(304.0, 1941.0, 4.0)
    metas, xs = [], []
    for path in sorted(glob.glob(os.path.join(root, "more", "RB", "bioprocess_analytes_*.parquet"))):
        d = pd.read_parquet(path)
        cols = number_columns(d.columns)
        mix = d[["Glucose", "Acetate", "MagnesiumSulfate"]].astype(float).round(4)
        name = os.path.basename(path)[len("bioprocess_analytes_") : -len("_0.parquet")]
        meta = pd.DataFrame({"domain": name, "sample": mix.astype(str).agg("|".join, axis=1)})
        meta["value"] = mix["Glucose"].to_numpy()
        xs.append(resample(d[cols].to_numpy(float), np.array(cols, dtype=float), grid))
        metas.append(meta)
    meta, x = average(pd.concat(metas, ignore_index=True), ["domain", "sample"], np.concatenate(xs))
    keep = biggest(meta)
    return meta[keep].reset_index(drop=True), x[keep], grid


def urine(root: str) -> Table:
    """尿样表面增强拉曼：两种激发波长，一人一条。"""
    metas, xs = [], []
    wn = np.empty(0)
    for wave in ("532", "633"):
        d = pd.read_parquet(find(root, f"RB/stroke_urine_sers_{wave}_0.parquet"))
        cols = number_columns(d.columns)
        meta = pd.DataFrame({"domain": wave + " nm", "sample": d["_group_id"].astype(str), "label": d["target"]})
        meta, x = average(meta, ["domain", "sample"], d[cols].to_numpy(float))
        metas.append(meta)
        xs.append(x)
        axis = np.array(cols, dtype=float)
        if len(wn) and not np.array_equal(wn, axis):
            raise ValueError("两种激发的波数轴不同")
        wn = axis
    return pd.concat(metas, ignore_index=True), np.concatenate(xs), wn


def tercile(meta: pd.DataFrame) -> tuple[NDArray, tuple[float, float]]:
    """各域等权合并后的三分位分类。"""
    weight = 1.0 / meta.groupby("domain")["value"].transform("size").to_numpy(float)
    value = meta["value"].to_numpy(float)
    order = np.argsort(value, kind="stable")
    share = np.cumsum(weight[order]) / weight.sum()
    low, high = (float(value[order][np.searchsorted(share, q)]) for q in (1 / 3, 2 / 3))
    return np.digitize(value, [low, high], right=True), (low, high)


def drop_copies(meta: pd.DataFrame, x: NDArray) -> tuple[NDArray, int]:
    """完全相同的光谱：同域同标签的留第一条，其余全删。返回留下的行，以及重复组数。"""
    code = pd.factorize(pd.util.hash_pandas_object(pd.DataFrame(x.round(6)), index=False))[0]
    target = meta["value"] if "value" in meta else meta["label"]
    g = pd.DataFrame({"code": code, "domain": meta["domain"], "target": target})
    size = g.groupby("code")["code"].transform("size")
    one = g.groupby("code")[["domain", "target"]].transform("nunique").eq(1).all(axis=1)
    keep = (size == 1) | (one & ~g["code"].duplicated())
    return np.flatnonzero(keep.to_numpy()), int((g["code"].value_counts() > 1).sum())


def cap(meta: pd.DataFrame, rng: np.random.Generator) -> NDArray:
    """每域每类最多留 CAP 个，返回留下的行号。"""
    kept = [
        rng.permutation(np.asarray(rows))[:CAP] for _, rows in sorted(meta.groupby(["domain", "label"]).indices.items())
    ]
    return np.sort(np.concatenate(kept))


def power_table(n_sets: int) -> pd.DataFrame:
    """数据集层 t 检验的功效。"""
    rows = []
    for tag, mean in (("旧结果的大小", 0.026), ("打七折", 0.026 * 0.7), ("减半", 0.013)):
        df = n_sets - 1
        cut = stats.t.ppf(0.975, df)
        shift = mean / 0.020 * n_sets**0.5
        rows.append([tag, mean, 0.020, n_sets, stats.nct.sf(cut, df, shift) + stats.nct.cdf(-cut, df, shift)])
    return pd.DataFrame(rows, columns=["假定", "均值", "标准差", "数据集数", "功效"])


def detect(sim: pd.DataFrame, size: float) -> dict[str, float]:
    """按每类样品数从人工数据表插值，得到单个留出域判出“有虚高”的比例。"""
    out = {}
    for band, sub in sim.groupby("真实虚高"):
        low, high = (float(v) for v in str(band).strip("(]").split(","))
        if 0.02 <= low < 0.1:
            sub = sub.sort_values("每类样品")
            rate = np.interp(np.log(size), np.log(sub["每类样品"].astype(float)), sub["mean"])
            out[f"虚高 {low:g}—{high:g} 判出率"] = float(rate)
    return out


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="新数据集的整理与核数")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()
    logger = eu.get_logger(STEM)
    sim = pd.read_excel(os.path.join(eu.OUTPUT_DIR, "106_exposure_audit_simulation.xlsx"), sheet_name="样品数与判出率")
    makers: dict[str, Callable[[str], Table]] = {
        "谷物": grain,
        "手持土壤": neospectra,
        "土壤中红外": ossl,
        "鸡胸肉": chicken,
        "牛肉饼": beef,
        "汽油": fuel,
        "葡萄": grape,
        "奶样": milk,
        "小麦毒素": mycotoxin,
        "松树": pine,
        "肉鸡部位": broiler,
        "瑞士土壤": swiss,
        "奥地利土壤": austria,
        "巴西土壤": brazil,
        "木薯": cassava,
        "发酵液": broth,
        "尿样": urine,
    }
    rng = np.random.default_rng(SEED)
    per_domain: list[dict[str, Any]] = []
    per_set: list[dict[str, Any]] = []
    saved: dict[str, NDArray] = {}
    for name, make in makers.items():
        meta, x, wl = make(args.data_root)
        if "group" not in meta:
            meta["group"] = meta["sample"]
        if not np.isfinite(x).all():
            raise ValueError(f"{name} 的光谱里有缺值")
        unique, copies = drop_copies(meta, x)
        before = len(meta)
        meta, x = meta.iloc[unique].reset_index(drop=True), x[unique]
        cuts: tuple[float, ...] = ()
        if "value" in meta:
            meta["label"], cuts = tercile(meta)
        if "来源" in meta:
            spots = meta.groupby("domain")["来源"].agg(set)
            clash = {v for a in spots.index for b in spots.index if a < b for v in spots[a] & spots[b]}
            logger.log(f"{name}：各域国家与年份的交集 {sorted(clash)}")
        full = meta.groupby(["domain", "label"])["sample"].nunique().unstack(fill_value=0)
        keep = cap(meta, rng)
        meta, x = meta.iloc[keep].reset_index(drop=True), x[keep]
        used = meta.groupby(["domain", "label"])["sample"].nunique().unstack(fill_value=0)
        parts = 3 if name in SHARED else 2
        half = used.min(axis=1) // parts
        for domain in used.index:
            size = 2 * int(half[domain])
            row = {"数据集": name, "域": domain, "原有各类": str(full.loc[domain].tolist())}
            row |= {"采用各类": str(used.loc[domain].tolist()), "每半每类最少": int(half[domain])}
            row["可作留出域"] = bool(half[domain] >= MIN_HALF)
            per_domain.append(row | (detect(sim, max(size, 20)) if row["可作留出域"] else {}))
        good = int((half >= MIN_HALF).sum())
        across = meta.groupby("sample")["domain"].nunique()
        per_set.append(
            {
                "数据集": name,
                "域数": len(used),
                "可作留出域": good,
                "类数": used.shape[1],
                "波段数": x.shape[1],
                "样品数": len(across),
                "跨域都测过的样品": int((across > 1).sum()),
                "完全相同的光谱组": copies,
                "因此删去的行": before - len(unique),
                "类别界": " / ".join(f"{c:.3f}" for c in cuts),
                "达标": good >= 2,
            }
        )
        if (across > 1).any() != (name in SHARED):
            raise ValueError(f"{name} 的样品跨域情况与登记的不符")
        saved |= {f"{name}|x": x.astype("float32"), f"{name}|wl": wl}
        columns = ("domain", "sample", "label", "group")
        saved |= {f"{name}|{c}": meta[c].astype(str).to_numpy(dtype=str) for c in columns}
        logger.log(f"{name} 整理完：{x.shape}")
    sets = pd.DataFrame(per_set)
    power = power_table(int(sets["达标"].sum()))
    np.savez_compressed(args.out_npz, allow_pickle=False, **saved)
    for table in (sets, pd.DataFrame(per_domain), power):
        logger.log(table.round(4).to_string(index=False))
    logger.log(f"整理好的数据 SHA-256 {eu.compute_sha256(args.out_npz)}")
    logger.close()
    eu.write_script_workbook(__file__, {"数据集": sets, "逐域": pd.DataFrame(per_domain), "主检验功效": power})


if __name__ == "__main__":
    main()
