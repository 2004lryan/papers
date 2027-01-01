"""119_english_terms.py: 稿件表格、数字宏与图里的中文词条对应的英文，由 116、117 号共用。

为什么:
    中英两稿的数字必须出自同一份结果；表体只生成一次中文，再逐词换成英文，数字不经手抄。
口径:
    词条按长度从长到短替换，之后换标点与区间号；换完仍有汉字就报错，不让缺译的词混进英文稿。
    区间一般用短横；只要有一端是负数就写成 to，免得负号与短横连在一起。
输入输出:
    无文件输入输出；english(text) 返回英文。
运行方式:
    由 116、117 号导入。
"""

from __future__ import annotations

import re

WORDS: dict[str, str] = {
    # 数据集
    "小麦籽粒": "Wheat grain",
    "手持仪土壤": "Handheld soil",
    "中红外土壤": "MIR soil",
    "瑞士土壤": "Swiss soil",
    "奥地利土壤": "Austrian soil",
    "巴西土壤": "Brazilian soil",
    "鸡胸肉": "Chicken breast",
    "肉鸡部位": "Broiler parts",
    "牛肉饼": "Beef patties",
    "牛奶": "Milk",
    "小麦毒素": "Wheat toxin",
    "木薯": "Cassava",
    "松针": "Pine needles",
    "汽油": "Gasoline",
    "尿样": "Urine",
    "苹果": "Apple",
    "玉米": "Corn",
    "药片": "Tablet",
    "芒果": "Mango",
    "猕猴桃": "Kiwifruit",
    # 技术、域与类别
    "可见/近红外": "Vis/NIR",
    "近红外": "NIR",
    "中红外": "MIR",
    "表面增强拉曼": "SERS",
    "拉曼": "Raman",
    "来源单位": "Source institution",
    "提供单位": "Contributor",
    "仪器": "Instrument",
    "实验室": "Laboratory",
    "采样年份": "Sampling year",
    "测量状态": "Measurement state",
    "牧场": "Farm",
    "整粒、磨粉": "Whole, ground",
    "整粒": "Whole",
    "磨粉": "Ground",
    "手持仪": "Handheld",
    "成像仪": "Imaging",
    "年份": "Year",
    "激发波长": "Excitation",
    "鲜、冻融": "Fresh, frozen--thawed",
    "蛋白质三分位": "Protein tertile",
    "黏粒三分位": "Clay tertile",
    "有机碳三分位": "Organic carbon tertile",
    "砂粒三分位": "Sand tertile",
    "胸、大腿、小腿、肝": "Breast, thigh, drumstick, liver",
    "纯牛肉与 3 种植物蛋白": "Pure beef, 3 plant proteins",
    "血清游离脂肪酸三分位": "Serum NEFA tertile",
    "呕吐毒素三分位": "Deoxynivalenol tertile",
    "干物质三分位": "Dry matter tertile",
    "抗、中、感病": "Resistant, intermediate, susceptible",
    "辛烷值三分位": "Octane number tertile",
    "卒中、对照": "Stroke, control",
    # 主要结果
    "见过被评估的样品": "Evaluated samples seen",
    "见过同域别的样品": "Other samples of the domain seen",
    "看被评估样品的成绩挑": "Tuned on the evaluated samples",
    "见过被评估的样品，$U$": "Reuse inflation, $U$",
    "见过同域别的样品，$G$": "Within-domain gain, $G$",
    "看被评估样品的成绩挑，$V$": "Tuning inflation, $V$",
    "主检验": "Primary",
    "次要，校正": "Corrected",
    "次要": "Secondary",
    "PLS 投影": "PLS projection",
    "PCA 投影": "PCA projection",
    "CNN，新旧 21 个合并": "CNN, all 21 datasets",
    "CNN，样品总数不变": "CNN, constant sample total",
    "64 个候选": "64 candidates",
    "128 个候选": "128 candidates",
    "只挑 8 种预处理": "preprocessing only",
    "大网格": "Large grid",
    "小网格": "Small grid",
    # 报告清单
    "每个由数据学到的部件（编码器、特征提取、变量选择、降维、用整批数据的预处理）在哪些样品上得到": (
        "Samples on which each learned component was obtained (encoder, feature extraction, variable selection, "
        "dimension reduction, preprocessing computed across samples)"
    ),
    "见过被评估样品": "Evaluated samples seen",
    "预处理、超参数、训练轮数或方法看哪批样品的成绩挑": (
        "Samples whose scores were used to choose preprocessing, hyperparameters, training length or methods"
    ),
    "各方法见过的样品是否一样": "Whether all methods had seen the same samples",
    "不一样": "Unequal",
    "不一样，只算有对照方法的 29 篇": "Unequal, among the 29 with a rival",
    "同一实物样品的几条光谱有没有分到训练与评估两边": (
        "Whether spectra of one physical sample were split between training and evaluation"
    ),
    "分到了两边": "Split between both",
    # 方法比较
    "合并 SVM": "Pooled SVM",
    "合并 PLS-DA": "Pooled PLS-DA",
    "只有 CNN 见过被评估样品": "Evaluated samples seen by CNN only",
    "只有 CNN 见过同域别的样品": "Other samples seen by CNN only",
    "都没见过": "Domain unseen by all methods",
    "都见过同域别的样品": "Other samples seen by all methods",
    "领先消失": "Lead lost",
    "都不领先": "No lead",
    "都领先": "Always leads",
    "换": "Reversed",
    "未查": "Not tested",
    "主检验：对手为合并 SVM": "Primary test, pooled SVM as the rival",
    "改用检查工具的区间": "With intervals of the checking tool",
    "去掉两种方法都接近随机猜测的数据集": "Without datasets on which both methods were near chance",
    "去掉土壤": "Without soils",
    "对手换成合并 PLS-DA": "Pooled PLS-DA as the rival",
    "未检验": "Not tested",
    # 虚高来源与检查工具
    "遍数、样品数都有": "Passes and sample number",
    "只测到遍数": "Passes only",
    "0.10 以上": "above 0.10",
    "看不清": "Inconclusive",
    # 文献判读
    "分类": "Classification",
    "定量": "Quantification",
    "两样都有": "Both",
    "见过（带标签）": "Seen, labeled",
    "见过（不带标签）": "Seen, unlabeled",
    "没见过": "Not seen",
    "说不清": "Unclear",
    "照规则推断，影响多半很小": "Inferred by rule; effect probably small",
    "写明，是方法本意": "Stated; intended by the method",
    "写明，只有最终模型见过": "Stated; final model only",
    "写明": "Stated",
    "推断": "Inferred",
    "没有对照": "No rival",
    "设置与方法": "Both",
    "设置": "Settings",
    "方法": "Methods",
    "不一样，挑选": "Unequal, tuning",
    "不一样，带标签": "Unequal, labeled",
    "不一样，不带标签": "Unequal, unlabeled",
    "每样一条": "One spectrum each",
    "一样": "Equal",
    "不是": "No",
    "没有": "No",
    "是": "Yes",
    "有": "Yes",
    # 先前的数据集
    "5 个公开数据集": "5 public datasets",
    "并入苹果，6 个": "Apple added, 6 datasets",
    "并入苹果，去掉 Indian Pines": "Apple added, without Indian Pines",
    "去掉苹果": "Without apple",
    "去掉 Indian Pines": "Without Indian Pines",
    "去掉玉米与药片": "Without corn and tablet",
    "全部": "All",
    # 谱带归属
    "Curran（1992），植物叶片": "Curran (1992), plant leaves",
    "Wei 等（2025），冻羊肉": "Wei et al. (2025), frozen mutton",
    "Andras 等（2025），尿液": "Andras et al. (2025), urine",
    "Stenberg 等（2010），土壤": "Stenberg et al. (2010), soil",
    "Flecher 等（1997），汽油": "Flecher et al. (1997), gasoline",
    "Sherwood（2026），松针": "Sherwood (2026), pine needles",
    "De Girolamo 等（2019），硬粒小麦": "De Girolamo et al. (2019), durum wheat",
    "Heredia-Guerrero 等（2014），植物角质层": "Heredia-Guerrero et al. (2014), plant cuticle",
    "Bai 等（2026），汽油": "Bai et al. (2026), gasoline",
    "Lu 等（2024），汽油": "Lu et al. (2024), gasoline",
    "Espinosa 等（2025），尿液": "Espinosa et al. (2025), urine",
    "C--H 二级倍频": "C--H second overtone",
    "水的 O--H 一级倍频": "water O--H first overtone",
    "水的 O--H 二级倍频": "water O--H second overtone",
    "O--H 与水": "O--H and water",
    "水的 O--H": "water O--H",
    "黏土矿物的 Al--OH": "Al--OH in clay minerals",
    "细胞壁多糖": "cell-wall polysaccharides",
    "酰胺与酚类": "amides and phenolics",
    "脂类的 C--H": "C--H in lipids",
    "季碳": "quaternary carbon",
    "叔碳": "tertiary carbon",
    "异丙基，芳烃上的甲基": "isopropyl, aromatic methyl",
    "异丙基": "isopropyl",
    "苯环呼吸": "benzene ring breathing",
    "单取代苯环的面内 C--H": "in-plane C--H of monosubstituted benzene",
    "甲基与亚甲基": "methyl and methylene",
    "次黄嘌呤": "hypoxanthine",
    "尿酸": "uric acid",
    "肌酐": "creatinine",
    r"CH\textsubscript{2} 弯曲": r"CH\textsubscript{2} bending",
    r"CH\textsubscript{2} 伸缩": r"CH\textsubscript{2} stretching",
    "多糖的糖苷键": "glycosidic bonds of polysaccharides",
    "酯的 C--O--C": "ester C--O--C",
    "酯的 C=O": "ester C=O",
    "酚类的芳环": "aromatic rings of phenolics",
    "C--C 骨架变形": "C--C skeletal deformation",
    "C--C 骨架伸缩": "C--C skeletal stretching",
    "环烷烃的环呼吸": "naphthene ring breathing",
    "苯与间二甲苯的环伸缩": r"ring stretching of benzene and \textit{m}-xylene",
    r"CH\textsubscript{2} 与 CH\textsubscript{3} 变形": r"CH\textsubscript{2} and CH\textsubscript{3} deformation",
    "甲苯与烯烃的 C=C": "C=C of toluene and olefins",
    "尿素的 N--C--N 伸缩，或有苯丙氨酸": "N--C--N stretching of urea, possibly phenylalanine",
    r"CH\textsubscript{2} 与 CH\textsubscript{3}，或为次黄嘌呤": (
        r"CH\textsubscript{2} and CH\textsubscript{3}, or hypoxanthine"
    ),
    "窗口外": "Outside windows",
    "所引文献未给出": "not assigned in the cited sources",
    "叶绿素的电子跃迁": "electronic transition of chlorophyll",
    "糖与淀粉 C--H、O--H 伸缩的三级倍频": "third overtone of C--H and O--H stretching in sugars and starch",
    "油脂 CH$_2$ 的二级倍频": "second overtone of CH$_2$ in oil",
    "木质素与纤维素": "lignin and cellulose",
    "油酸与亚油酸": "oleic and linoleic acids",
    "水的 O--H 合频": "water O--H combination band",
    "蛋白质 N--H 与酰胺的合频": "combination band of protein N--H and amide",
    "淀粉 O--H 与 C--O 的合频": "combination band of starch O--H and C--O",
    "含氮组分（2100 nm 吸收区）": "nitrogen-bearing constituents (2100 nm region)",
    "无": "none",
    # 图
    "三个编码器各用哪些样品训练": "Training samples of the three encoders",
    "源域样品": "Source samples",
    "虚线框：不进入训练": "Dashed: not used in training",
    "每个留出样品有三种成绩": "Three scores for each held-out sample",
    "评估 A 半": "Score on A",
    "评估 B 半": "Score on B",
    "没见过留出域": "Domain unseen",
    "见过它自己": "Sample itself seen",
    "两半互换后取平均": "Averaged over the two halves",
    "参数看哪批样品的成绩挑": "Samples used to choose settings",
    "同一批拟合好的候选模型，都报 A 半的成绩": "Same fitted candidates, all reported on A",
    "被评估样品": "Evaluated half",
    "同域另一半": "Other half",
    "A、B 互换后取平均": "Averaged over the two halves",
    "仪器给出的点序号": "Point index",
    "波长（nm）": "Wavelength (nm)",
    "拉曼位移（cm$^{-1}$）": "Raman shift (cm$^{-1}$)",
    "波数（cm$^{-1}$）": "Wavenumber (cm$^{-1}$)",
    "SNV 强度": "SNV intensity",
    "冻融": "Frozen--thawed",
    "鲜": "Fresh",
    "水": "water",
    "多糖": "poly-\nsacch.",
    "酰胺\n酚类": "amide\nphenol",
    "脂类\nC–H": "lipid\nC–H",
    "季\n碳": "C$_q$",
    "叔\n碳": "C$_t$",
    "异\n丙\n基": "iPr",
    "苯\n环": "ring",
    "尿\n酸": "uric\nacid",
    "次黄\n嘌呤": "hypo-\nxanthine",
    "尿素": "urea",
    "新数据集，15 个": "15 new datasets",
    "新旧合并，21 个": "All 21 datasets",
    "先前的\n6 个数据集": "6 earlier\ndatasets",
    "新的\n15 个数据集": "15 new\ndatasets",
    "虚高 $U$（宏 F1）": "Reuse inflation $U$ (macro-F1)",
    "虚高 $V$（宏 F1）": "Tuning inflation $V$ (macro-F1)",
    "CNN 编码器，逐数据集": "CNN encoder, by dataset",
    "六种编码器，15 个新数据集": "Six encoders, 15 new datasets",
    "PLS\n投影": "PLS\nproj.",
    "PCA\n投影": "PCA\nproj.",
    "一个数据集": "One dataset",
    "均值与 95% 区间": "Mean, 95% CI",
    "中位数": "Median",
    "预处理与超参数": "Large grid",
    "只挑预处理": "Small grid",
    "右侧色条：均值的 95% 区间": "Bars: mean, 95% CI",
    "8 个候选": "8 candidates",
    "留出域每半的样品条数": "Samples per half of the held-out domain",
    "都没见过留出域": "Domain unseen by all methods",
    "CNN 减合并 SVM（宏 F1）": "CNN minus pooled SVM (macro-F1)",
    "15 个的均值": "Mean of 15",
}
# 示意图的框窄，用更短的说法
FIGURE: dict[str, str] = {
    "源域": "Source",
    "留出域，逐类随机对半": "Held-out halves",
    "见过同域别的样品": "Other half seen",
    "看 A 半挑": "On A",
    "看 B 半挑": "On B",
    "看源域挑": "On source",
    "各源域轮流": "Each source",
}
ORDER = sorted(WORDS, key=len, reverse=True)
HAN = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")
NUMBER = r"(?:\$-\$)?\d[\d.]*(?:\\%)?"


def span(m: re.Match[str]) -> str:
    return " to ".join(m.groups()) if "-" in m.group(0) else "--".join(m.groups())


def english(text: str, last: str = ", ") -> str:
    """把一段表体、宏或图上的字换成英文；last 是并列项中最后一个顿号换成的连接。"""
    text = text.replace(r"\ucite{", r"~\cite{")
    for zh in ORDER:
        text = text.replace(zh, WORDS[zh])
    text = re.sub(r"第 (\S+) 点", r"points \1", text)
    text = re.sub(rf"({NUMBER})～({NUMBER})", span, text)
    head, dot, tail = text.rpartition("、")
    text = f"{head}{last}{tail}" if dot else text
    for zh, en in (("、", ", "), ("，", ", "), ("；", "; "), ("（", " ("), ("）", ")"), (" 与 ", " and ")):
        text = text.replace(zh, en)
    if left := HAN.findall(text):
        raise RuntimeError(f"英文稿里还有没译的字 {''.join(sorted(set(left)))}：{text[:120]}")
    return text
