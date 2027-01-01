"""106_exposure_audit_simulation.py: 用已知真值的人工光谱检验 exposure_audit 的估计、区间与误报。

为什么:
    检查办法要给别人用，先得知道它在真值已知时准不准：没有虚高时会不会误判为有，区间盖不盖得住真值，每类要多少样品才判得出来。
人工光谱:
    120 个波段，8 个高斯峰；类别决定各峰的平均高度，样品另有随机起伏，再加散射增益、基线偏移与倾斜、噪声。
    域差改变留出域的峰高（随类别不同）、峰位与增益。逐条做标准正态变换，再用源域定的标准化与 20 个主成分。
因素:
    学习器三种（PLS-DA、SVM、小型神经网络）；域差 0、1、2；虚高 0、0.5、1；留出域每类样品 20、40、60、120。
    虚高 0：声称见过的一半实际换成同分布的新样品，真实的重复使用虚高恰为 0；0.5：只有一半真的进过训练；1：全部进过训练。
真值（逐个域算）:
    同一个域、同一批源域样品，重新抽几百到一千次 A 半训练，在每次另抽的新样品上得到“没见过”的正确率，在 A 半自己身上得到
    “见过”的正确率。工具的估计与这个域自己的真值比。
两个阶段:
    dev      每组 5 个域 × 40 次，只用来在 SE_KINDS 三种区间算法里挑一种
    confirm  每组 20 个域 × 50 次，随机数流另起，只看挑中的那一种，按过关线判
    第一轮 dev 按下面的规则挑中“样品+划分放大”，confirm（2 号流）单格覆盖没过线；改了 exposure_audit 的样品方差一处，
    区间算法不重挑，重考只跑 confirm（3 号流），过关线不变
挑选（dev，第一轮已挑定，见 exposure_audit.DEFAULT_SE）:
    按 SE_KINDS 的次序取第一个满足“逐格覆盖率的平均不低于 0.945、最低一格不低于 0.90”的；都不满足取最后一个。
过关线（confirm，事先写定）:
    误判：虚高为 0 时判“有”的比例，按方法 × 每类样品数合计不超过 0.05，任何一格不超过 0.065
    覆盖：G、U、T 的区间盖住真值的比例，按方法 × 量 × 每类样品数合计不低于 0.93，
          任何一格不低于 0.914（0.93 减两倍抽样误差）
    偏差：任何一格估计减真值的平均，绝对值不超过 0.005
    名次：真值里第一名没换而判“确定换了”的比例，按每类样品数合计不超过 0.05
输入:
    无
输出:
    --out_dir 下每组一个 CSV（跑完一组落盘一组，重跑时跳过已有的）
    --aggregate：04outputs/106_exposure_audit_simulation.xlsx
运行方式:
    python code/106_exposure_audit_simulation.py --stage confirm
    python code/106_exposure_audit_simulation.py --aggregate
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os
import time
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import export_utils as eu
import exposure_audit as ea

NDArray = npt.NDArray[Any]
STEM = "106_exposure_audit_simulation"
N_CLASS, N_BAND, N_PEAK, N_SOURCE, N_FRESH = 3, 120, 8, 60, 200
SPLITS = 5
TRUTH_SAMPLES, TRUTH_MIN = 10_000, 300  # A 半每类 m 个时重抽 max(TRUTH_MIN, TRUTH_SAMPLES / m) 次
SHIFTS, REUSES, PER_CLASS = (0, 1, 2), (0.0, 0.5, 1.0), (20, 40, 60, 120)
STAGES = {"dev": (1, 5, 40), "confirm": (3, 20, 50)}  # 随机数流、域数、每个域的重复次数
METHODS = ("PLS-DA", "SVM", "神经网络")
CELL = ["域差", "虚高", "每类样品"]


class PlsDa:
    """独热编码上的 PLS 回归，取得分最大的类。"""

    def fit(self, x: NDArray, y: NDArray) -> PlsDa:
        """5 个潜变量。"""
        self.model = PLSRegression(n_components=5, scale=False).fit(x, np.eye(N_CLASS)[y])
        return self

    def predict(self, x: NDArray) -> NDArray:
        """逐条给出类别。"""
        out: NDArray = np.argmax(self.model.predict(x), axis=1)
        return out


def make_learner(name: str, seed: int) -> Any:
    """三种记忆能力不同的学习器。"""
    if name == "PLS-DA":
        return PlsDa()
    if name == "SVM":
        return SVC(C=10.0, gamma="scale")
    return MLPClassifier((32,), solver="lbfgs", alpha=1e-2, max_iter=40, random_state=seed)


class Domain:
    """一对源域与留出域：参数固定，可以反复抽样品。"""

    def __init__(self, shift: int, rng: np.random.Generator) -> None:
        self.centre = np.sort(rng.uniform(8, N_BAND - 8, N_PEAK))
        self.width = rng.uniform(4, 10, N_PEAK)
        self.height = 1.0 + rng.uniform(0, 1, N_PEAK)
        self.mu = rng.normal(0, 0.08, (N_CLASS, N_PEAK))
        self.dmu = shift * rng.normal(0, 0.05, (N_CLASS, N_PEAK))
        self.move = shift * float(rng.normal(0, 0.5))
        self.gain = 1.0 + shift * float(rng.normal(0, 0.05))
        xs, self.ys = self.draw(N_SOURCE, held=False, rng=rng, raw=True)
        self.scaler = StandardScaler().fit(xs)
        self.pca = PCA(20, random_state=0).fit(self.scaler.transform(xs))
        self.xs = self.pca.transform(self.scaler.transform(xs))

    def draw(self, per_class: int, held: bool, rng: np.random.Generator, raw: bool = False) -> tuple[NDArray, NDArray]:
        """每类抽 per_class 个样品，返回特征与类别。"""
        y = np.repeat(np.arange(N_CLASS), per_class)
        n = len(y)
        z = self.height + self.mu[y] + (self.dmu[y] if held else 0.0) + rng.normal(0, 0.1, (n, N_PEAK))
        axis = np.arange(N_BAND)
        centre = self.centre + (self.move if held else 0.0)
        peaks = np.exp(-0.5 * ((axis[None, :] - centre[:, None]) / self.width[:, None]) ** 2)
        gain = (self.gain if held else 1.0) * (1 + rng.normal(0, 0.05, (n, 1)))
        tilt = rng.normal(0, 0.05, (n, 1)) + rng.normal(0, 0.05, (n, 1)) * (axis / N_BAND)
        x = gain * (z @ peaks) + tilt + rng.normal(0, 0.02, (n, N_BAND))
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        if raw:
            return x, y
        return self.pca.transform(self.scaler.transform(x)), y


def train_half(
    dom: Domain, half_x: NDArray, half_y: NDArray, reuse: float, name: str, seed: int, rng: np.random.Generator
) -> Any:
    """源域加这一半训练；reuse 小于 1 时，这一半里每类有相应比例换成同分布的新样品。"""
    m = len(half_y) // N_CLASS
    fresh_x, _ = dom.draw(m, held=True, rng=rng)
    order = np.argsort(half_y, kind="stable")
    rank = np.empty(len(half_y), dtype=int)
    rank[order] = np.tile(np.arange(m), N_CLASS)
    real = rank < round(reuse * m)
    x = np.where(real[:, None], half_x, fresh_x[np.argsort(order, kind="stable")])
    return make_learner(name, seed).fit(np.r_[dom.xs, x], np.r_[dom.ys, half_y])


def true_scores(dom: Domain, base: Any, m: int, reuse: float, name: str, rng: np.random.Generator) -> NDArray:
    """这个域、这种方法的三种得分的真值：都没见过、没见过、见过。后两种都先减同一批样品上源域模型的得分，压低抽样误差。"""
    draws = max(TRUTH_MIN, TRUTH_SAMPLES // m)
    got = np.empty((draws, 2))
    for i in range(draws):
        fx, fy = dom.draw(N_FRESH, held=True, rng=rng)
        ax, ay = dom.draw(m, held=True, rng=rng)
        model = train_half(dom, ax, ay, reuse, name, i, rng)
        got[i] = [(model.predict(x) == y).mean() - (base.predict(x) == y).mean() for x, y in ((fx, fy), (ax, ay))]
    big_x, big_y = dom.draw(100 * N_FRESH, held=True, rng=rng)
    clean = (base.predict(big_x) == big_y).mean()
    return np.asarray([clean, clean + got[:, 0].mean(), clean + got[:, 1].mean()])


def one_rep(
    dom: Domain, bases: dict[str, Any], per_class: int, reuse: float, rng: np.random.Generator
) -> tuple[dict[str, ea.MethodScores], ea.Design]:
    """抽一批留出样品，对半并互换 SPLITS 次，返回工具要的得分。"""
    x, y = dom.draw(per_class, held=True, rng=rng)
    n = len(y)
    seen = {name: np.empty((SPLITS, n)) for name in METHODS}
    unseen = {name: np.empty((SPLITS, n)) for name in METHODS}
    for r in range(SPLITS):
        in_a = np.zeros(n, dtype=bool)
        for c in range(N_CLASS):
            in_a[rng.permutation(np.flatnonzero(y == c))[: per_class // 2]] = True
        for half, name in itertools.product((in_a, ~in_a), METHODS):
            model = train_half(dom, x[half], y[half], reuse, name, r, rng)
            hit = (model.predict(x) == y).astype(float)
            seen[name][r, half] = hit[half]
            unseen[name][r, ~half] = hit[~half]
    scores = {
        name: ea.MethodScores((bases[name].predict(x) == y).astype(float), unseen[name], seen[name]) for name in METHODS
    }
    return scores, ea.Design.build(y, np.arange(n))


def run_domain(stage: str, cell: tuple[int, float, int], index: int) -> list[dict[str, Any]]:
    """一个域：先算真值，再重复抽样检验。"""
    warnings.filterwarnings("ignore")
    shift, reuse, per_class = cell
    stream, _, reps = STAGES[stage]
    key = [106, stream, shift, int(10 * reuse), per_class, index]
    dom = Domain(shift, np.random.default_rng([*key, 0]))
    bases = {name: make_learner(name, 0).fit(dom.xs, dom.ys) for name in METHODS}
    truth_rng = np.random.default_rng([*key, 1])
    truth = {name: true_scores(dom, bases[name], per_class // 2, reuse, name, truth_rng) for name in METHODS}
    clean_first = max(METHODS, key=lambda name: truth[name][0])
    rows: list[dict[str, Any]] = []
    for rep in range(reps):
        scores, design = one_rep(dom, bases, per_class, reuse, np.random.default_rng([*key, 2, rep]))
        where = dict(zip(CELL, cell, strict=True)) | {"域": index, "次": rep}
        for name, kind in itertools.product(METHODS, ea.SE_KINDS):
            base, unseen, seen = truth[name]
            real = {"G": unseen - base, "U": seen - unseen, "T": seen - base}
            for quantity, d in scores[name].contrasts().items():
                est = ea.estimate(d, design, kind)
                rows.append(
                    where
                    | {"方法": name, "量": quantity, "区间": kind, "真值": real[quantity]}
                    | {"估计": est.value, "下限": est.low, "上限": est.high, "判定": est.verdict()}
                )
        clean = ea.state_scores(scores, set(), "unseen")
        cases = [{name} for name in METHODS] + [set(METHODS)]
        for exposed, kind in itertools.product(cases, ea.SE_KINDS):
            now_first = max(METHODS, key=lambda name, e=exposed: truth[name][1 if name in e else 0])  # type: ignore[misc]
            _, _, word = ea.rank_change(clean, ea.state_scores(scores, exposed, "unseen"), design, kind)
            label = "都见过" if len(exposed) > 1 else next(iter(exposed))
            changed = float(now_first != clean_first)
            rows.append(where | {"方法": label, "量": "名次", "区间": kind, "真值": changed, "判定": word})
    return rows


def run_stage(stage: str, out_dir: str, n_jobs: int, limit: int | None, part: str) -> None:
    """逐组跑，跑完一组落盘一组；part 写 i/n，表示 n 台机器里的第 i 台（从 0 数）。"""
    os.makedirs(out_dir, exist_ok=True)
    _, domains, _ = STAGES[stage]
    which, total = (int(v) for v in part.split("/"))
    cells = list(itertools.product(SHIFTS, REUSES, PER_CLASS))[which::total][:limit]
    for cell in cells:
        path = os.path.join(out_dir, f"106_{stage}__shift{cell[0]}_reuse{cell[1]:g}_n{cell[2]}.csv")
        if os.path.exists(path):
            continue
        t0 = time.time()
        parts = Parallel(n_jobs=n_jobs)(delayed(run_domain)(stage, cell, i) for i in range(domains))
        pd.DataFrame([row for part in parts for row in part]).to_csv(path + ".part", index=False)
        os.replace(path + ".part", path)
        print(f"{os.path.basename(path)} {time.time() - t0:.0f} 秒", flush=True)


def load_stage(stage: str, out_dir: str) -> pd.DataFrame:
    """读齐一个阶段的全部分组；缺组就中止。"""
    files = sorted(glob.glob(os.path.join(out_dir, f"106_{stage}__*.csv")))
    want = len(SHIFTS) * len(REUSES) * len(PER_CLASS)
    if len(files) != want:
        raise FileNotFoundError(f"{stage} 阶段应有 {want} 组，只有 {len(files)} 组")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["盖住"] = (df["下限"] <= df["真值"]) & (df["真值"] <= df["上限"])
    df["偏差"] = df["估计"] - df["真值"]
    return df


def judge(df: pd.DataFrame, kind: str) -> dict[str, pd.DataFrame]:
    """confirm 阶段各条过关线，以及样品数表。"""
    df = df[df["区间"] == kind]
    eff, rank = df[df["量"] != "名次"], df[df["量"] == "名次"]
    cell = eff.groupby([*CELL, "方法", "量"]).agg(盖住=("盖住", "mean"), 偏差=("偏差", "mean")).reset_index()
    pooled = eff.groupby(["每类样品", "方法", "量"])["盖住"].mean().reset_index()
    null = eff[(eff["量"] == "U") & (eff["虚高"] == 0)].assign(误判=lambda d: d["判定"] == "有")
    null_cell = null.groupby([*CELL, "方法"])["误判"].mean().reset_index()
    null_pool = null.groupby(["每类样品", "方法"])["误判"].mean().reset_index()
    still = rank[rank["真值"] == 0].assign(误判=lambda d: d["判定"] == "确定换了")
    rank_pool = still.groupby("每类样品")["误判"].mean().reset_index()
    checks = [
        ("误判，合计最高", null_pool["误判"].max(), "<=", 0.05),
        ("误判，单格最高", null_cell["误判"].max(), "<=", 0.065),
        ("覆盖，合计最低", pooled["盖住"].min(), ">=", 0.93),
        ("覆盖，单格最低", cell["盖住"].min(), ">=", 0.914),
        ("偏差，单格最大", cell["偏差"].abs().max(), "<=", 0.005),
        ("名次误判，合计最高", rank_pool["误判"].max(), "<=", 0.05),
    ]
    verdict = pd.DataFrame(
        [[n, v, op, line, v <= line if op == "<=" else v >= line] for n, v, op, line in checks],
        columns=["过关线", "实测", "方向", "界", "过"],
    )
    real = eff[(eff["量"] == "U") & (eff["虚高"] > 0)].copy()
    real["真实虚高"] = pd.cut(real["真值"], [-1, 0.01, 0.02, 0.03, 0.05, 0.10, 1]).astype(str)
    power = (
        real.assign(判出=lambda d: d["判定"] == "有").groupby(["真实虚高", "每类样品"])["判出"].agg(["mean", "size"])
    )
    wrong = eff[eff["真值"].abs() > ea.MARGIN].assign(误=lambda d: d["判定"] == "可以忽略")
    ignore = wrong.groupby(["量", "每类样品"])["误"].mean()
    out: dict[str, pd.DataFrame] = {
        "过关线": verdict,
        "样品数与判出率": power.reset_index(),
        "超过界却判可忽略": ignore.reset_index(),
        "逐格": cell,
        "合计覆盖": pooled,
        "误判逐格": null_cell,
        "名次误判": rank_pool,
    }
    return out


def main() -> None:
    """命令行入口。"""
    ap = argparse.ArgumentParser(description="检查工具的人工数据检验")
    ap.add_argument("--stage", choices=list(STAGES))
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--out_dir", default=os.path.join(eu.OUTPUT_DIR, "formal_seeds", "106_simulation"))
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--limit", type=int, help="只跑前几组，计时用")
    ap.add_argument("--part", default="0/1", help="i/n：分给 n 台机器时的第 i 份")
    args = ap.parse_args()
    if args.stage:
        run_stage(args.stage, args.out_dir, args.n_jobs, args.limit, args.part)
    if args.aggregate:
        sheets = judge(load_stage("confirm", args.out_dir), ea.DEFAULT_SE)
        logger = eu.get_logger(STEM)
        logger.log(f"区间算法：{ea.DEFAULT_SE}")
        logger.log(sheets["过关线"].to_string(index=False))
        logger.close()
        eu.write_script_workbook(__file__, dict(sheets.items()))


if __name__ == "__main__":
    main()
