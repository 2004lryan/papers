"""exposure_audit.py: 跨域评估的见过与没见过检查工具。只读一张判别结果表，不训练模型。

做法:
    留出域的样品按类随机对半成 A、B，训练三个模型：R 只用源域，A 臂用源域加 A 半，B 臂用源域加 B 半；
    换随机划分重复几次，各方法共用同一套划分。
    每个留出样品于是有三种得分：都没见过（R）、见过同域别的样品（对侧那一臂）、见过它自己（本侧那一臂）。
        G 域内适应增益   = 见过同域别的样品 − 都没见过
        U 重复使用虚高   = 见过它自己 − 见过同域别的样品
        T 总抬高         = G + U
    另有 SA、SB 两臂（加入 A 或 B 的同时从源域去掉同样多的样品）时，再给 GS：样品总数不变时的适应增益。
输入表（CSV）的列:
    sample  样品行编号；group  实物样品编号（同一实物的几条光谱相同，缺省等于 sample）；y  类别
    method  方法名；repeat  第几次随机划分；half  该行在这次划分里属于 A 还是 B
    arm     R、A、B，可另有 SA、SB；score  得分：判对为 1，判错为 0，或同一样品多次判别的正确率
    R 臂每个样品给一行即可，repeat 与 half 留空。
得分按类等权平均（平衡正确率）。区间的标准误取自实物样品之间的波动与重复划分之间的波动，算法见 SE_KINDS；
样品之间的波动对全判对或全判错的类有下限，见 Design.sample_var。同一实物的几条光谱须属于同一类。
判定:
    区间下限大于 0：有；上限小于 0：为负；整个落在 ±margin 以内：可以忽略；其余：看不清。
    名次：都没见过、只有某一种方法见过、都见过三种情形比第一名。换了人，且两种情形下这两种方法之差的区间都不含 0，写
    “确定换了”；换了人但有区间含 0，写“不稳”；没换写“没换”。
运行方式:
    python code/exposure_audit.py --input 判别结果.csv --out_dir 输出目录 [--margin 0.02]
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

NDArray = npt.NDArray[Any]
SE_KINDS = ("样品", "样品+划分", "样品+划分放大")
DEFAULT_SE = "样品+划分放大"
MARGIN = 0.02
LEVEL = 0.95


@dataclass(frozen=True)
class Estimate:
    """一个量的估计值与区间。"""

    value: float
    low: float
    high: float

    def verdict(self, margin: float = MARGIN) -> str:
        """区间对 0 与 ±margin 的位置决定写哪一句。"""
        if self.low > 0:
            return "有"
        if self.high < 0:
            return "为负"
        if self.low > -margin and self.high < margin:
            return "可以忽略"
        return "看不清"


@dataclass(frozen=True)
class Design:
    """各样品的类别权重与实物样品分组；所有方法共用。"""

    klass: NDArray
    group: NDArray
    weight: NDArray

    @classmethod
    def build(cls, y: NDArray, group: NDArray) -> Design:
        """y、group 逐样品给出，类别等权。"""
        _, klass = np.unique(y, return_inverse=True)
        _, grp = np.unique(group, return_inverse=True)
        counts = np.bincount(klass)
        return cls(klass, grp, 1.0 / (len(counts) * counts[klass]))

    @property
    def df(self) -> int:
        """自由度：实物样品数减类别数。"""
        return int(self.group.max() + 1 - (self.klass.max() + 1))

    def mean(self, d: NDArray) -> NDArray:
        """最后一维是样品，返回按类等权的平均。"""
        out: NDArray = d @ self.weight
        return out

    def sample_var(self, d: NDArray) -> float:
        """各类的方差之和。同一实物的几行先相加再求平方；每类另按加两个虚拟样品再算一遍，取大的。

        某一类的样品全判对或全判错时，逐样品的差全都相同，样本方差是 0，但样品有限，不等于没有不确定性。
        虚拟样品照 Agresti 与 Min 对配对比例之差的做法：差为 1、-1 的各半个，差为 0 的一个。只用于方差，不动估计值。
        """
        k = int(self.klass.max()) + 1
        centre = np.bincount(self.klass, d) / np.bincount(self.klass)
        e = np.bincount(self.group, self.weight * (d - centre[self.klass]))
        own = np.zeros(len(e), dtype=int)
        own[self.group] = self.klass
        n = np.bincount(own, minlength=k)
        raw = np.bincount(own, e**2, minlength=k)
        square = raw * n * k**2 + centre**2
        padded = ((n * square + 1) / (n + 2) - (n * centre / (n + 2)) ** 2) / (n + 2) / k**2
        return float(np.maximum(raw, padded).sum() * len(e) / self.df)


def estimate(d: NDArray, design: Design, kind: str = DEFAULT_SE, level: float = LEVEL) -> Estimate:
    """d 的形状为（重复次数，样品数），是逐样品的配对差。"""
    per_repeat = design.mean(d)
    n_rep = len(per_repeat)
    var = design.sample_var(d.mean(0))
    if kind != "样品" and n_rep > 1:
        between = float(per_repeat.var(ddof=1))
        # 几次划分用的是同一批样品，彼此相关；放大一项照 Nadeau 与 Bengio 的修正，对半划分时测试与训练之比为 1
        var += between * (1.0 / n_rep + (1.0 if kind == "样品+划分放大" else 0.0))
    half = float(stats.t.ppf(0.5 + level / 2, design.df)) * var**0.5
    value = float(per_repeat.mean())
    return Estimate(value, value - half, value + half)


@dataclass(frozen=True)
class MethodScores:
    """一种方法的得分：base（样品）；unseen、seen（重复，样品）；swap 为等量替换下没见过的得分，可缺。"""

    base: NDArray
    unseen: NDArray
    seen: NDArray
    swap: NDArray | None = None

    def contrasts(self) -> dict[str, NDArray]:
        """各量的逐样品配对差。"""
        out = {"G": self.unseen - self.base, "U": self.seen - self.unseen, "T": self.seen - self.base}
        if self.swap is not None:
            out["GS"] = self.swap - self.base
        return out


def state_scores(methods: dict[str, MethodScores], exposed: set[str], on: str) -> dict[str, NDArray]:
    """某种情形下各方法的得分；on 为 unseen 或 seen，决定见过留出域的方法在哪种样品上计分。"""
    n_rep = len(next(iter(methods.values())).unseen)
    return {
        name: getattr(ms, on) if name in exposed else np.broadcast_to(ms.base, (n_rep, len(ms.base)))
        for name, ms in methods.items()
    }


def rank_change(
    before: dict[str, NDArray], after: dict[str, NDArray], design: Design, kind: str = DEFAULT_SE
) -> tuple[str, str, str]:
    """两种情形的第一名与判定。"""
    first = [max(s, key=lambda name, s=s: float(design.mean(s[name].mean(0)))) for s in (before, after)]  # type: ignore[misc]
    if first[0] == first[1]:
        return first[0], first[1], "没换"
    lead_before = estimate(before[first[0]] - before[first[1]], design, kind)
    lead_after = estimate(after[first[1]] - after[first[0]], design, kind)
    sure = lead_before.low > 0 and lead_after.low > 0
    return first[0], first[1], "确定换了" if sure else "不稳"


def groups_needed(est: Estimate, n_group: int, margin: float = MARGIN) -> int:
    """看不清时，粗估多少个实物样品能让区间离开 0 或缩进 ±margin；按区间宽度与样品数的平方根成反比。"""
    half = (est.high - est.low) / 2
    gap = max(abs(est.value), margin - abs(est.value))
    return int(np.ceil(n_group * (half / gap) ** 2))


def load_scores(df: pd.DataFrame) -> tuple[dict[str, MethodScores], Design]:
    """把输入表变成各方法的得分矩阵，并核对每个样品在每次划分里都齐全。"""
    df = df.copy()
    if "group" not in df:
        df["group"] = df["sample"]
    info = df.drop_duplicates("sample").set_index("sample").sort_index()
    per_sample = df.groupby("sample")[["y", "group"]].nunique()
    if (per_sample > 1).to_numpy().any():
        raise ValueError("同一 sample 对应了不同的 y 或 group")
    if (info.groupby("group")["y"].nunique() > 1).any():
        raise ValueError("同一实物样品的几条光谱类别不同")
    split = df[df["arm"] != "R"]
    if (split.groupby(["repeat", "group"])["half"].nunique() > 1).any():
        raise ValueError("同一实物样品在一次划分里同时落进了 A 半与 B 半，或各方法的划分不同")
    out = {}
    for name, sub in df.groupby("method"):
        base = sub[sub["arm"] == "R"].groupby("sample")["score"].mean().reindex(info.index)
        moved = sub[sub["arm"] != "R"]
        own = moved["arm"].str[-1] == moved["half"]
        swapped = moved["arm"].str.startswith("S")
        parts = {
            "unseen": moved[~own & ~swapped],
            "seen": moved[own & ~swapped],
            "swap": moved[~own & swapped],
        }
        mats = {
            key: part.pivot(index="repeat", columns="sample", values="score").reindex(columns=info.index)
            for key, part in parts.items()
            if len(part)
        }
        if base.isna().any() or not {"unseen", "seen"} <= set(mats) or any(m.isna().any().any() for m in mats.values()):
            raise ValueError(f"方法 {name} 有样品缺少某一臂的得分")
        arrays = {key: mat.to_numpy(float) for key, mat in mats.items()}
        out[str(name)] = MethodScores(base.to_numpy(float), arrays["unseen"], arrays["seen"], arrays.get("swap"))
    return out, Design.build(info["y"].to_numpy(), info["group"].to_numpy())


def audit(df: pd.DataFrame, margin: float = MARGIN, kind: str = DEFAULT_SE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回两张表：各方法的 G、U、T（与 GS）；各种情形的第一名。"""
    methods, design = load_scores(df)
    n_group = int(design.group.max() + 1)
    rows = []
    for name, ms in methods.items():
        for quantity, d in ms.contrasts().items():
            est = estimate(d, design, kind)
            word = est.verdict(margin)
            need = groups_needed(est, n_group, margin) if word == "看不清" else np.nan
            rows.append([name, quantity, est.value, est.low, est.high, word, n_group, need])
    effects = pd.DataFrame(
        rows, columns=["方法", "量", "估计", "下限", "上限", "判定", "实物样品数", "看不清时约需样品数"]
    )
    clean = state_scores(methods, set(), "unseen")
    ranks = []
    for on, label in (("unseen", "没见过的样品"), ("seen", "见过的样品")):
        cases = {f"只有 {name} 见过": {name} for name in methods} | {"都见过": set(methods)}
        for case, exposed in cases.items():
            old, new, word = rank_change(clean, state_scores(methods, exposed, on), design, kind)
            ranks.append([case, label, old, new, word])
    return effects, pd.DataFrame(ranks, columns=["情形", "见过的方法计分于", "都没见过时第一", "此时第一", "判定"])


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="跨域评估的见过与没见过检查")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--margin", type=float, default=MARGIN)
    args = ap.parse_args()
    effects, ranks = audit(pd.read_csv(args.input), args.margin)
    os.makedirs(args.out_dir, exist_ok=True)
    effects.to_csv(os.path.join(args.out_dir, "exposure_effects.csv"), index=False)
    ranks.to_csv(os.path.join(args.out_dir, "exposure_ranks.csv"), index=False)
    print(effects.to_string(index=False))
    print(ranks.to_string(index=False))


if __name__ == "__main__":
    main()
