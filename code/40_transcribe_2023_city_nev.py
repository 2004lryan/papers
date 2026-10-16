"""
40_transcribe_2023_city_nev.py: 2023 city-level new energy vehicle (NEV) stock — check of the screenshot transcription
against provincial totals

Source: data/raw/公安部口径-新能源汽车保有量-2017_2023/23市1.jpg, 23市2.jpg, 23市3.jpg
        (directory: NEV stock 2017–2023, Ministry of Public Security registration basis; files: 2023 cities, parts 1–3;
        342 cities, serial numbers 1–342).
Transcription: on 2026-09-02 the images were cut into 14 strips and transcribed strip by strip; the transcription
        was checked by hand. It is kept in the table that script 37 reads,
        data/raw/公安部口径-新能源汽车保有量-2017_2023/2023各省市新能源汽车保有量（截图识别）.csv
        (2023 NEV stock by province and city, transcribed from screenshots), in the rows whose 来源 (source) is
        截图识别 (transcribed). Like the other vehicle stock tables it is not in this repository; it is shared on
        request subject to the terms of the compilation (data/DATA.md).
Check: sum over the cities of each province vs. the 2023 value in the provincial table of the same raw package,
        17-23年新能源汽车保有量.xlsx (that table already matches the Ministry of Public Security national total to
        within 0.01%).
        A non-zero difference in any province indicates a transcription error or a missing row; the difference itself
        gives the value of the missing row.

Known gap: serial number 293 was lost at the seam between two screenshots; this script infers its province and value
        from the provincial difference and checks that the transcribed rows, with this row added, reproduce the table,
        where the row is marked 省级差值推断 (inferred from the provincial difference).

Usage:
    python code/40_transcribe_2023_city_nev.py

Output:
    outputs/40_2023城市NEV识别校验.xlsx (2023 city NEV transcription check)
        — sheets 01_识别结果, 02_省级校验_补行后
    logs/40_transcribe_2023_city_nev.log
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location("export_utils", Path(__file__).with_name("01_export_utils.py"))
assert _SPEC
assert _SPEC.loader
export_utils = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(export_utils)
RAW = export_utils.DATA_DIR / "raw" / "公安部口径-新能源汽车保有量-2017_2023"

TABLE = RAW / "2023各省市新能源汽车保有量（截图识别）.csv"


def main() -> None:
    logger, log_path = export_utils.configure_file_logger("40_transcribe_2023_city_nev")
    table = pd.read_csv(TABLE, encoding="utf-8-sig")
    df = table.loc[table["来源"] == "截图识别", ["序号", "省份", "城市", "保有量"]].reset_index(drop=True)
    df["来源"] = "截图识别"
    assert df["序号"].is_unique, f"应有 341 行（缺 293），实得 {len(df)}"
    assert len(df) == 341, f"应有 341 行（缺 293），实得 {len(df)}"

    prov = pd.read_excel(RAW / "17-23年新能源汽车保有量.xlsx")
    prov.columns = ["省份", "代码", "年份", "保有量"]
    p23 = prov[prov["年份"] == 2023].set_index("省份")["保有量"]

    city_sum = df.groupby("省份")["保有量"].sum()
    chk = pd.DataFrame({"城市之和": city_sum, "省级表2023": p23}).fillna(0).astype(int)
    chk["差值(省级−城市和)"] = chk["省级表2023"] - chk["城市之和"]
    chk = chk.sort_values("差值(省级−城市和)", key=abs, ascending=False)
    off = chk[chk["差值(省级−城市和)"] != 0]
    logger.info("省级校验：31 省中差值≠0 的 %s 个", len(off))
    print("=== 各省校验（只列差值≠0）===")
    print(off.to_string() if len(off) else "  全部 31 省城市之和 = 省级值")

    # Infer row 293: exactly one province has a non-zero difference, and it lies between the values of rows 294 and
    # 292, between which row 293 must fall (serial numbers rank the cities by stock)
    lo = int(df.loc[df["序号"] == 294, "保有量"].iloc[0])
    hi = int(df.loc[df["序号"] == 292, "保有量"].iloc[0])
    cand = off[(off["差值(省级−城市和)"] >= lo) & (off["差值(省级−城市和)"] <= hi)]
    if len(cand) == 1 and len(off) == 1:
        p, v = cand.index[0], int(cand["差值(省级−城市和)"].iloc[0])
        known = set(df.loc[df["省份"] == p, "城市"])
        # The only one of Heilongjiang's 13 prefecture-level divisions that is not in the transcribed table: Mudanjiang
        missing_name = {"黑龙江": "牡丹江市"}.get(p, f"{p}未识别城市")
        df = pd.concat([df, pd.DataFrame([{"序号": 293, "省份": p, "城市": missing_name, "保有量": v,
                                           "来源": "省级差值推断"}])])
        df = df.sort_values("序号").reset_index(drop=True)
        logger.info("推断第 293 行：%s %s %s（省级差值唯一命中区间）", p, missing_name, v)
        print(f"\n推断第 293 行 = {p} {missing_name} {v}"
              f"（该省差值唯一落在 {lo}–{hi} 区间；已知该省城市 {len(known)} 个）")
    elif len(off):
        print("\n⚠ 差值省份不止一个或不在缺行区间，存在识别错误，需回看截图")

    # The transcribed rows with row 293 inferred should reproduce the table that was read
    same = df.equals(table.sort_values("序号").reset_index(drop=True))
    logger.info("补行后与读入的表逐行相同：%s", same)
    chk2 = pd.DataFrame({"城市之和": df.groupby("省份")["保有量"].sum(), "省级表2023": p23}).astype(int)
    chk2["差值"] = chk2["省级表2023"] - chk2["城市之和"]
    export_utils.write_excel_workbook(
        "40_2023城市NEV识别校验", [("识别结果", df), ("省级校验_补行后", chk2.reset_index())]
    )
    print(f"\n补行后 31 省差值全为 0：{bool((chk2['差值'] == 0).all())}；全国合计 {int(df['保有量'].sum()):,} 辆")
    print(f"补行后与读入的表逐行相同：{same}")
    print(f"  日志: {log_path}")


if __name__ == "__main__":
    main()
