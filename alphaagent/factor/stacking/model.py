"""Stacking 模型：Ridge / LightGBM 统一接口 + walk-forward 训练与 OOS 预测。

时间隔离：所有 fold 的训练样本起点严格晚于 ``mining_end``；每折 train 与
OOS 之间留 ``purge_days`` 个交易日的 purge gap（≥ 标签期），消除前向标签
跨折泄漏。**2026-12-12 起增加独立的 ``embargo_days``（§70.238）**：purge 剔的是
「标签窗口跨边界」的样本，embargo 剔的是「训练段末尾的特征窗口仍受测试段影响」
的样本（如 60 日均量、20 日波动等长窗口特征）——两者语义不同，实际剔除
``max(purge_days, embargo_days)`` 个交易日，折上带 ``gap_days`` 记录真实间隔。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd

from alphaagent.core.fold_counts import fold_counts_from_lists, fold_entry_ok

from .dataset import daily_spearman_ic, ic_significance

ModelKind = Literal["ridge", "lgbm"]

_MODEL_KINDS = ("ridge", "lgbm")

LGBM_OBJECTIVES = ("regression", "huber", "lambdarank")
"""LightGBM 目标函数白名单（2026-12-18）：regression=旧口径 MSE；huber=稳健回归；
lambdarank=逐日分组离散相关度排序。仅影响 model.fit，OOS 评估一律用原始 label。"""

# 与旧口径逐字一致的 LGBM 超参（huber 只额外加 objective/alpha，便于单变量 A/B）
_LGBM_TREE_PARAMS = dict(
    n_estimators=200,
    num_leaves=15,
    max_depth=4,
    learning_rate=0.05,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
)


def _make_lgbm_ranker(seed: int = 0):
    """LambdaRank 排序器：其余超参与回归腿对齐，仅目标函数与截断档位不同。"""
    from lightgbm import LGBMRanker

    return LGBMRanker(
        objective="lambdarank",
        lambdarank_truncation_level=30,
        **_LGBM_TREE_PARAMS,
        random_state=int(seed),
        n_jobs=-1,
        verbose=-1,
    )


def _discretize_rank_relevance(
    y: np.ndarray, dates: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把连续目标按「每日截面分位」离散成 0..n_bins-1 相关度（0=最差，n_bins-1=最好）。

    返回 ``(order, rel_int, groups)``：order 按日期排序、且只含样本数 >=20 的日子；
    rel_int 与 order 等长；groups 为各保留日的连续样本数，供 LightGBMRanker.fit(group=...)。
    少于 20 只票的异常日跳过（不参与训练）。
    """
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim != 1:
        raise ValueError("y 必须是一维数组")
    if y_arr.shape[0] != len(dates):
        raise ValueError(f"y 长度({y_arr.shape[0]})与 dates 长度({len(dates)})不一致")
    n_bins = int(n_bins)
    if n_bins < 2:
        raise ValueError(f"n_bins 必须 >=2，收到 {n_bins}")
    dates_arr = pd.to_datetime(pd.Series(np.asarray(dates))).to_numpy()
    order_all = np.argsort(dates_arr, kind="mergesort")
    from scipy.stats import rankdata

    kept_idx: list[np.ndarray] = []
    kept_rel: list[np.ndarray] = []
    groups: list[int] = []
    n = len(order_all)
    start = 0
    while start < n:
        end = start + 1
        while end < n and dates_arr[order_all[end]] == dates_arr[order_all[start]]:
            end += 1
        idx = order_all[start:end]
        yb = y_arr[idx]
        finite = np.isfinite(yb)
        n_ok = int(finite.sum())
        if n_ok >= 20:
            ranks = rankdata(yb[finite], method="average")
            rel = np.floor((ranks - 0.5) / n_ok * n_bins).astype(np.int32)
            np.clip(rel, 0, n_bins - 1, out=rel)
            kept_idx.append(idx[finite])
            kept_rel.append(rel)
            groups.append(n_ok)
        start = end
    if not kept_idx:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    return (
        np.concatenate(kept_idx).astype(np.int64),
        np.concatenate(kept_rel).astype(np.int32),
        np.asarray(groups, dtype=np.int32),
    )

EMBARGO_DAYS_DEFAULT = 0
"""训练段尾部 embargo 的缺省值（交易日）。

**为什么默认 0**：embargo 会缩短每一折的训练样本；本项目现有面板的特征以
日频短窗口为主（≤60 日），而 label_days=5 时 `max(purge, embargo)` 已由 purge 承担
跨边界标签泄漏，再加 embargo 是「保险」，代价是样本更少、折间不可比。
**调大的后果**：训练样本每折少 N 个交易日（expanding 窗口，绝对量不大），
OOS 读数会轻微变化 ⇒ 与未开 embargo 的 run **不可同表**。
**调小的后果**：长窗口特征（60 日均量/20 日波动）的最后几天仍含 OOS 段信息，
存在少量前视；量级远小于 purge 处理的那一类。
仅影响 walk-forward 折生成，不影响引擎与净值链。
"""

RIDGE_MIN_FEATURE_COVERAGE = 0.80
"""ridge 腿的缺失填充门槛（2026-12-06）。

背景：特征已按日截面 zscore，NaN 的语义是「该票当日没有这个特征」。旧口径要求
**全部特征有限**才参与 ridge 拟合/预测，56 个特征时联合覆盖率掉到 4% 量级
（实测 1 例：`both` 模式 ridge 折内 n_train=76,975 / lgbm=1,827,112）⇒ 名义上是
Ridge+LGBM 集成，实际 96% 的票只有 LGBM 打分，ridge 的强正则那一半等于不存在。

新口径：缺失填 **0**（截面 zscore 下 0 = 当日截面中位，是有序数意义的填充，
不是凭空造值），只按**覆盖率**剔除样本——单行有限特征占比低于该门限的行不参与
拟合也不出预测。调大 ⇒ 更接近旧行为（更干净但样本更少）；调小 ⇒ 覆盖更广但
填充噪声变多。改这个值 = 改口径，训练与推理（serve._predict_group）必须同值。
"""


def ridge_fill(feature_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ridge 的缺失处理：返回 (可用行掩码, 缺失填 0 的特征矩阵)。

    特征矩阵列为 0（无特征）时视为全部可用，原样返回。
    """
    if feature_matrix.ndim != 2 or feature_matrix.shape[1] == 0:
        return np.ones(feature_matrix.shape[0], dtype=bool), feature_matrix
    finite = np.isfinite(feature_matrix)
    mask = finite.mean(axis=1) >= RIDGE_MIN_FEATURE_COVERAGE
    if finite.all():
        return mask, feature_matrix
    return mask, np.where(finite, feature_matrix, 0.0).astype(feature_matrix.dtype, copy=False)


class _LgbmBag:
    """多 seed LightGBM bagging：N 个不同种子模型的预测均值（2026-11-28）。

    动机：LGBMRegressor 的 seed 影响行/列抽样与树结构抖动，单 seed 的 OOS
    分数带有抽样噪声；N seed 取均值是标准的降方差手段（不改变期望偏差）。
    接口与 LGBMRegressor 兼容：fit / predict / booster_（诊断采集用，
    返回首成员 booster 的 gain 重要性视图；跨 seed 重要性排序高度一致，
    单成员近似够用，predict 不经过它）。
    """

    def __init__(self, n_seeds: int = 5, objective: str = "regression"):
        if n_seeds < 2:
            raise ValueError(f"_LgbmBag 需要 n_seeds >= 2，收到 {n_seeds}")
        if objective not in LGBM_OBJECTIVES:
            raise ValueError(f"unknown lgbm_objective: {objective}（可选 {LGBM_OBJECTIVES}）")
        self.n_seeds = int(n_seeds)
        self.objective = objective
        self.models_: list = []

    def _make(self, seed: int):
        if self.objective == "lambdarank":
            return _make_lgbm_ranker(seed)
        from lightgbm import LGBMRegressor

        extra = {"objective": "huber", "alpha": 1.5} if self.objective == "huber" else {}
        return LGBMRegressor(
            **_LGBM_TREE_PARAMS,
            **extra,
            random_state=int(seed),
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, X, y, sample_weight=None, group=None):
        if self.objective == "lambdarank" and group is None:
            raise ValueError("lgbm_objective='lambdarank' 需要显式传入 group")
        self.models_ = []
        for seed in range(self.n_seeds):
            m = self._make(seed)
            if self.objective == "lambdarank":
                if sample_weight is None:
                    m.fit(X, y, group=group)
                else:
                    m.fit(X, y, sample_weight=sample_weight, group=group)
            elif sample_weight is None:
                m.fit(X, y)
            else:
                m.fit(X, y, sample_weight=sample_weight)
            self.models_.append(m)
        return self

    def predict(self, X):
        if not self.models_:
            raise RuntimeError("_LgbmBag 未拟合")
        preds = [np.asarray(m.predict(X), dtype=np.float64) for m in self.models_]
        return np.mean(preds, axis=0)

    @property
    def booster_(self):  # 诊断兼容：feature_importance(gain) 采集
        if not self.models_:
            raise RuntimeError("_LgbmBag 未拟合")
        return self.models_[0].booster_


def make_model(kind: ModelKind, n_seeds: int = 1, lgbm_objective: str = "regression"):
    """构建模型实例。特征已截面 zscore，Ridge 用强正则。

    ``n_seeds``（仅 lgbm）：>1 时返回多 seed bagging（预测均值降方差）；
    默认 1 = 旧行为（单 seed 0）。
    """
    if kind == "ridge":
        from sklearn.linear_model import Ridge

        return Ridge(alpha=10.0)
    if kind == "lgbm":
        if lgbm_objective not in LGBM_OBJECTIVES:
            raise ValueError(f"unknown lgbm_objective: {lgbm_objective}（可选 {LGBM_OBJECTIVES}）")
        if int(n_seeds) > 1:
            return _LgbmBag(int(n_seeds), objective=lgbm_objective)
        if lgbm_objective == "lambdarank":
            return _make_lgbm_ranker(0)
        from lightgbm import LGBMRegressor

        extra = {"objective": "huber", "alpha": 1.5} if lgbm_objective == "huber" else {}
        return LGBMRegressor(
            **_LGBM_TREE_PARAMS,
            **extra,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"unknown model kind: {kind}（可选 {_MODEL_KINDS}）")


@dataclass(frozen=True)
class WalkForwardFold:
    train_dates: pd.DatetimeIndex
    oos_dates: pd.DatetimeIndex
    gap_days: int = 0
    """train 末个交易日与 OOS 首日之间的**交易日**个数（不含两端）。

    这是「间隔」的唯一读数（§70.238）：训练集里最后一个样本的日期到 OOS 第一天
    之间还剩几个交易日。`max(purge_days, embargo_days)` 是**要求的**间隔，
    `gap_days` 是**实际**间隔，两者必须 >= 关系，回归里锁。
    """


def walk_forward_splits(
    dates: pd.DatetimeIndex,
    *,
    train_start: pd.Timestamp,
    train_months: int = 18,
    step_months: int = 6,
    purge_days: int = 5,
    embargo_days: int = EMBARGO_DAYS_DEFAULT,
    shift_months: int = 0,
) -> list[WalkForwardFold]:
    """expanding 窗口 walk-forward 折。

    训练样本仅取 ``>= train_start``（时间隔离边界）；第 i 折 OOS 为
    ``[train_start + (train_months + i*step_months + shift_months), +step_months)``，
    train 侧剔除 OOS 前最后 ``max(purge_days, embargo_days)`` 个交易日——purge 消除
    前向标签跨折泄漏，embargo 消除长窗口特征在边界处的信息渗透（§70.238）。
    OOS 不足一个交易日的不成折。

    ``embargo_days <= purge_days``（缺省 0）时行为与旧口径**逐位相同**：
    实际剔除量 = ``max(purge_days, embargo_days)``，旧口径就是 ``purge_days``，
    所以不传 embargo 的历史 run 不受影响。

    ``shift_months``：把整条折边界后移（多路径评估用）——同一段干净历史可
    切出边界不同的多条 OOS 路径，单条路径的表现可能只是该切法的运气。
    """
    if purge_days < 0 or embargo_days < 0:
        raise ValueError("purge_days / embargo_days 必须 >= 0")
    gap = max(int(purge_days), int(embargo_days))
    trading_days = dates.unique().sort_values()
    pos = pd.Series(np.arange(len(trading_days)), index=trading_days)
    start = pd.Timestamp(train_start)
    folds: list[WalkForwardFold] = []
    i = 0
    while True:
        oos_start = start + pd.DateOffset(months=train_months + i * step_months + shift_months)
        oos_end = oos_start + pd.DateOffset(months=step_months)
        oos = trading_days[(trading_days >= oos_start) & (trading_days < oos_end)]
        if oos.empty:
            break
        train = trading_days[(trading_days >= start) & (trading_days < oos[0])]
        if gap > 0 and len(train) > gap:
            train = train[:-gap]
        # 实际间隔按**交易日网格**量（不是按剔除条数反推）：剔除条数只是要求，
        # 间隔是读数，两者分开算才能在回归里锁「实际 >= 要求」。
        gap_days = int(pos[oos[0]]) - int(pos[train[-1]]) - 1 if len(train) else 0
        if len(train) >= 20:
            folds.append(
                WalkForwardFold(
                    train_dates=pd.DatetimeIndex(train),
                    oos_dates=pd.DatetimeIndex(oos),
                    gap_days=gap_days,
                )
            )
        i += 1
    return folds


def fold_gap_report(
    folds: Sequence[WalkForwardFold],
    *,
    purge_days: int,
    label_days: int,
    embargo_days: int,
    effective_purge_days: int | None = None,
) -> dict:
    """train/OOS 间隔读数（§70.238 缺陷 NB 的读数形状 + §70.243 缺陷 NG 的修正）。

    **缺陷 NG（§70.243）修什么**：`required_days` 旧写法只取
    `max(purge_days, label_days, embargo_days)`，而分频模式的折上**实际** purge 是
    「最慢组标签期」（本仓库实测 20 日）。于是 ①读数把真的要求 20 报成 5，
    `satisfied` 因此恒为真；②`--embargo-days 20` 与 20 日组共存时
    `max(20, 20) = 20` ⇒ **训练集逐位不变、读数完全不动**的静默空转
    （纪律 284：调了一个参数 ≠ 换了一个策略）。

    现在要求取 `max(effective_purge_days, embargo_days)`，并把
    「真的多削了几天」（`embargo_extra_days`）与「是否空转」（`embargo_noop`）
    随读数一起返回——**空转必须能被读出来，而不是靠人去比两个参数**。

    `effective_purge_days` 不传时退化为 `max(purge_days, label_days)`
    （非分频分支的真实口径）。
    """
    eff = (
        max(int(purge_days), int(label_days))
        if effective_purge_days is None
        else int(effective_purge_days)
    )
    gaps = [int(f.gap_days) for f in folds]
    extra = max(0, int(embargo_days) - eff)
    return {
        "required_days": max(eff, int(embargo_days)),
        "purge_days_arg": int(purge_days),
        "label_days": int(label_days),
        "embargo_days_arg": int(embargo_days),
        "effective_purge_days": eff,
        "embargo_extra_days": extra,
        "embargo_noop": bool(int(embargo_days) > 0 and extra == 0),
        "actual_gap_days": gaps,
        "actual_min_days": min(gaps) if gaps else None,
        "satisfied": (min(gaps) >= max(eff, int(embargo_days))) if gaps else None,
    }


FOLD_THIN_OOS_DAYS = 20
"""「薄折」的 OOS 交易日门限（缺陷 LE，docs §70.202）。

不是有效性判据，只是记录刻度：OOS 不足 20 个交易日的折仍算有效（它确实出了
OOS 预测），但它的折级 IC 标准误大到不该单独读。调大 ⇒ 更多折被标记为薄折，
只影响报告里的 `thin` 清单，不改变任何门槛判定。
"""


def _fold_entries_ok(entries: Sequence[dict]) -> tuple[bool, int, int]:
    """一个折序位上的判据：返回 (是否有效, 最好那一天的 n_days, 最大 n_train)。

    有效 = 至少一个条目 `not skipped and n_oos > 0`。判据的**真源**已经搬到
    `alphaagent/core/fold_counts.py::fold_entry_ok`（缺陷 OO / docs §70.279）：训练侧、
    准入门控与页面三处各写过一遍，页面那处整条判据缺席。这里退成薄别名。
    """
    return fold_entry_ok(entries)


def count_effective_from_reports(
    report_lists: Sequence[Sequence[dict]],
) -> dict | None:
    """**没有 folds 对象时**从 report 的逐折条目数有效折（缺陷 LE 读侧补全）。

    用途：`report.json` 里的 `fold_metrics` 逐折落盘了 `skipped` / `n_oos` /
    `n_days`，所以 `admit_ml_runs` 这类**只读产物**的读者不必重训也能把
    `folds_effective` 反推出来——前提是条目真的在（缺席时返回 None，不猜 0；
    纪律 163：没记 ≠ 记了且是）。

    语义与 `count_effective_folds` 完全同源（同走 `fold_entry_ok`），区别只在
    折序位取自「报告条目的最大长度」而不是 `folds`，因此没有 `oos_start/oos_end`
    可填（位序对齐由「每折一条、跳过也记一条」的写入契约保证）。

    返回 `{"generated", "effective", "degenerate": [1-based index...], "n_lists"}`。
    实现已搬到 `alphaagent/core/fold_counts.py::fold_counts_from_lists`（同一份判据
    给读侧共用，`alphaagent.core` 零依赖，后端热路径能直接 import）。
    """
    return fold_counts_from_lists(report_lists)


def count_effective_folds(
    folds: Sequence["WalkForwardFold"],
    report_lists: Sequence[Sequence[dict]],
) -> dict:
    """数**有效折**：真正产出过 OOS 预测的折，而不是切出来的折数（缺陷 LE）。

    背景（docs §70.202）：`walk_forward_splits` 会在数据右端切出退化折——面板
    终点正好落在折边界上时，最后一折的 OOS 只有 1 个交易日（例：`oos_start ==
    oos_end == 2024-12-31`），而那一天的标签尚未成熟 ⇒ `fit_predict_walkforward`
    记为 `skipped`，不出任何 OOS 预测。但历史口径把 `len(folds)` 当折数：报告的
    `folds=2`、gate 的 `n_folds=2`、`min_folds>=2` 门槛全部放行，而实际只有 **1 折**
    在提供读数。docs §50 的污染证据正是按「折数=1」统计的（folds=1 的 8 条折级 IC
    中位 −0.0310、1/8 为正；folds≥2 的 317 条 +0.0683、84/86 为正）⇒ 退化折让
    `min_folds` 形同虚设，单折 run 可以顶着「2 折」的名头过关。

    有效 = 至少一个报告条目满足 `not skipped and n_oos > 0`（条目缺席、全 skipped、
    OOS 行数为 0 都不算）。`report_lists` 里每个列表必须与 `folds` **同序等长**
    （`fit_predict_walkforward` 与 `train_frequency_model` 都是「每折一条、跳过也
    记一条」）；分频模式下传各组各模型的多个列表，同一折序位取「任一组任一条有
    产出即有效」——各组折是同一份 `folds`，行集也一致。

    返回::

        {
          "generated": 切出来的折数（= len(folds)，历史口径的那个数）,
          "effective": 有效折数,
          "thin_threshold": FOLD_THIN_OOS_DAYS,
          "degenerate": [{index, oos_start, oos_end, oos_days, reason, n_train,
                          n_oos}, ...],   # 1-based index，无效折明细
          "thin": [{index, oos_start, oos_end, n_days}, ...],  # 有效但偏薄
        }

    只算不作判：本函数不改变折生成，也不改任何门槛。它提供的 `effective` 是
    「折数」这个口径的诚实值，由调用方决定用在哪（gate 的 `n_folds` 就该用这个）。
    """
    lists = [list(lst) for lst in report_lists if lst is not None]
    degenerate: list[dict] = []
    thin: list[dict] = []
    effective = 0
    for i, fold in enumerate(folds):
        oos_start = str(pd.Timestamp(fold.oos_dates.min()).date()) if len(fold.oos_dates) else None
        oos_end = str(pd.Timestamp(fold.oos_dates.max()).date()) if len(fold.oos_dates) else None
        entries = [lst[i] for lst in lists if i < len(lst)]
        any_ok, best_days, max_n_train = _fold_entries_ok(entries)
        best_n_oos = max(
            (int(e.get("n_oos") or 0) for e in entries if isinstance(e, dict) and not e.get("skipped")),
            default=0,
        )
        if any_ok:
            effective += 1
            if best_days < FOLD_THIN_OOS_DAYS:
                thin.append({
                    "index": i + 1, "oos_start": oos_start, "oos_end": oos_end,
                    "n_days": best_days,
                })
            continue
        if not entries:
            reason = "missing_report"
        elif max_n_train < 100:
            reason = "train_too_small"
        else:
            reason = "no_mature_label"
        degenerate.append({
            "index": i + 1,
            "oos_start": oos_start,
            "oos_end": oos_end,
            "oos_days": int(len(fold.oos_dates)),
            "reason": reason,
            "n_train": max_n_train,
            "n_oos": best_n_oos,
        })
    return {
        "generated": len(folds),
        "effective": effective,
        "thin_threshold": FOLD_THIN_OOS_DAYS,
        "degenerate": degenerate,
        "thin": thin,
    }


def _fold_metrics(
    pred_oos: np.ndarray,
    label_oos: np.ndarray,
    dates_oos: pd.Series,
) -> dict:
    ic = daily_spearman_ic(pred_oos, label_oos, dates_oos)
    df = pd.DataFrame({"p": pred_oos, "y": label_oos, "d": dates_oos.to_numpy()}).dropna()
    spread = None
    if not df.empty:
        # 逐日 top20% - bottom20% 平均前向收益（多头-空头价差，日频口径）
        pr = df.groupby("d")["p"].rank(pct=True)
        top = df[pr >= 0.8].groupby("d")["y"].mean()
        bot = df[pr <= 0.2].groupby("d")["y"].mean()
        spread_series = (top - bot).dropna()
        spread = float(spread_series.mean()) if len(spread_series) else None
    return {
        "ic_mean": float(ic.mean()) if len(ic) else None,
        "ic_ir": float(ic.mean() / ic.std()) if len(ic) > 2 and ic.std() > 1e-12 else None,
        "n_days": int(len(ic)),
        "long_short_daily_spread": spread,
    }


def _portfolio_risk_metrics(
    pred_oos: np.ndarray,
    label_oos: np.ndarray,
    dates_oos: pd.Series,
    *,
    horizon_days: int = 5,
    top_frac: float = 0.2,
    min_samples: int = 8,
) -> dict:
    """轻量组合风险口径（相对比较用，非 engine_gate 净超额口径）。

    OOS 段逐日按预测取前 ``top_frac`` 等权多头，组合收益 = 该层前向标签收益；
    label 为 ``horizon_days`` 个交易日的前向收益，逐日序列相互重叠会高估
    Sharpe，故每 ``horizon_days`` 个交易日取一个非重叠样本再计算年化 Sharpe
    与最大回撤。样本不足（< min_samples 个非重叠期）返回 None 字段。
    """
    empty = {"oos_sharpe": None, "oos_max_drawdown": None}
    df = pd.DataFrame({"p": pred_oos, "y": label_oos, "d": pd.Series(dates_oos).to_numpy()}).dropna()
    if df.empty:
        return empty
    rank_pct = df.groupby("d")["p"].rank(pct=True)
    day_ret = df[rank_pct >= 1 - top_frac].groupby("d")["y"].mean().sort_index()
    if len(day_ret) < horizon_days * min_samples:
        return empty
    r = day_ret.to_numpy()[::horizon_days]
    std = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(np.mean(r) / std * np.sqrt(252.0 / horizon_days)) if std > 1e-12 else None
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    mdd = float(np.min(equity / peak - 1.0))  # ≤0，与 engine_gate 回撤同号
    return {
        "oos_sharpe": None if sharpe is None else round(sharpe, 4),
        "oos_max_drawdown": round(mdd, 5),
    }


OVERLAP_WEIGHT_MODES = ("none", "uniqueness")
"""训练样本权重口径（P0-4，docs §70.240）。

``none``       — 旧行为：等权，不向 ``model.fit`` 传 ``sample_weight``（与历史 run 逐位相同）。
``uniqueness`` — 平均唯一性（mlfinlab ``get_av_uniqueness_from_t1`` 的等价实现）：每行权重 =
                 其前向标签窗口内``1/并发数``的**平均**，再把权重均值归一到 1。
"""

WEIGHT_FLAT_EPS = 1e-12
"""权重「全等于同一个值」的判定阈值；flat 时不传 ``sample_weight``，保证与等权逐位可比。"""

CONTRIB_REL_MIN_BASE_IC = 0.01
"""置换贡献「IC 份额」``ic_drop_rel = ic_drop / base_ic`` 的分母可读性下限（§70.268，缺陷 OC）。

含义：``base_ic`` 是该折/该模型的**组合平均日频截面 IC**（``fold_metrics[*].ic_mean`` 的跨折均值），
``ic_drop_rel`` 声称它等于「这个因子驱动了组合 IC 的百分之多少」。分母低于 1% 时这个百分比
只是把分母噪声放大：OOS 段 ``n_days`` 约 60~120 天、日频 IC 标准幅约 0.10，均值的标准误
≈ ``0.10/√60 ≈ 0.013`` ⇒ **分母自身相对标准误已 ~90%~130%**，比值可以任意大。

**不是拍出来的阈值**：本地 97 份 ``stacking/*/report.json``（64 份带 ``feature_contribution``、
3717 行）里，按 ``ic_drop/ic_drop_rel`` 反解出每 run×model 的 ``|base_ic|`` 共 126 组，
中位 0.0678、**最小 3.0e-3**；``|base_ic|<0.01`` 的 **6 组**恰好就是比值最难看的那几组
（``max|rel|`` = **6.374**（反解 0.0042）/ **4.589**（反解 0.0030，而该 run 的
``oos_ic_blended.ic_mean`` 是 **−0.0010**，负 IC 上「份额」连符号语义都没有））。

只做标记、不改数值：``ic_drop_rel`` 数值照旧下发（存量报表可比），
「能不能当百分比读」由同行的 ``ic_drop_rel_usable`` / ``rel_note`` 决定（纪律 333/334）。
"""


def contribution_rel(
    ic_drop: float | None,
    base_ic: float | None,
) -> tuple[float | None, bool, str]:
    """``ic_drop → ic_drop_rel`` 的唯一实现（§70.268，缺陷 OC）。

    返回值 ``(rel, usable, note)``：

    - ``rel``：分母过 ``1e-12`` 即照算（旧数值逐位不变）；分母不可用 / ``ic_drop`` 缺失 ⇒ ``None``。
    - ``usable``：**``rel`` 能不能当「IC 份额」读**——要求 ``base_ic`` 有限且
      ``|base_ic| ≥ CONTRIB_REL_MIN_BASE_IC``。
    - ``note``：``"ok"`` / ``"denominator_near_zero"`` / ``"denominator_negative"`` /
      ``"no_base_ic"`` / ``"ic_drop_missing"``。

    「没测到」与「测到且为零」必须分开：``ic_drop`` 为 ``None``（该因子在所有折的置换 IC
    都没测出）时走 ``ic_drop_missing``，**不许**回落成 ``0.0``（纪律 307/318）。
    分母为负时比值符号语义翻面（正贡献印成「拖后腿 x%」）⇒ 同样只保留数值、收回判读权。
    """
    if ic_drop is None or not math.isfinite(ic_drop):
        return None, False, "ic_drop_missing"
    if base_ic is None or not math.isfinite(base_ic) or abs(base_ic) <= 1e-12:
        return None, False, "no_base_ic"
    rel = ic_drop / base_ic
    if not math.isfinite(rel):
        return None, False, "no_base_ic"
    if base_ic < 0:
        return float(rel), False, "denominator_negative"
    if abs(base_ic) < CONTRIB_REL_MIN_BASE_IC:
        return float(rel), False, "denominator_near_zero"
    return float(rel), True, "ok"


def _avg_uniqueness_one_code(p: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """单票的平均唯一性（内部函数）。

    ``p``：该票样本的**交易日序号**（升序，可能重复）。返回
    ``(每行平均唯一性, 每行起点并发数)``。

    第 i 行的标签占 ``[p_i, p_i + horizon)`` 这段交易日；时段内某交易日的**并发数**
    ``c_t`` = 覆盖该日的标签个数（含自己）。平均唯一性 ``u_i = mean_t 1/c_t``。
    用事件扫描 + 前缀积分算：``1/c_t`` 在相邻事件日之间是常数，故积分可解析累加，
    整体 O(n log n)，不需要按「天 × 票」展开成稠密矩阵。
    """
    n = p.size
    starts = p.astype(np.int64)
    ends = starts + horizon
    ev = np.concatenate([starts, ends])
    delta = np.concatenate([np.ones(n), -np.ones(n)])
    order = np.argsort(ev, kind="stable")
    ev = ev[order]
    delta = delta[order]
    uniq, inv = np.unique(ev, return_inverse=True)
    net = np.zeros(uniq.size, dtype=np.float64)
    np.add.at(net, inv, delta)
    conc = np.cumsum(net)                      # 在 [uniq[k], uniq[k+1]) 上取此值
    inv_conc = 1.0 / np.maximum(conc, 1e-12)
    seg = np.diff(uniq).astype(np.float64) * inv_conc[:-1]
    pref = np.concatenate([[0.0], np.cumsum(seg)])

    def _cum(day):
        k = np.clip(np.searchsorted(uniq, day, side="right") - 1, 0, uniq.size - 1)
        return pref[k] + inv_conc[k] * (day - uniq[k])

    avg = (_cum(ends.astype(np.float64)) - _cum(starts.astype(np.float64))) / float(horizon)
    k0 = np.clip(np.searchsorted(uniq, starts, side="right") - 1, 0, uniq.size - 1)
    return avg, conc[k0]


def overlap_sample_weights(
    dates, codes, horizon_days: int
) -> tuple[np.ndarray, dict]:
    """按前向标签窗口的重叠程度给样本降权，返回 ``(权重, 诊断)``。

    ``label_days=5`` 时同一只票相邻交易日的样本共享同一段未来收益 —— 它们不是 5 个独立
    观测（mlfinlab 的 ``uniqueness`` 就是为此而设）。这里给每行一个 ``1/并发数`` 的
    **窗口平均**（见 ``_avg_uniqueness_one_code``），再把权重均值归一到 1
    （``min_child_samples`` / 正则强度等按权重尺度生效的超参不被整体缩放）。

    **诚实边界**（必须与读数一起看）：在「每票每天都有、无停牌」的稳态面板上，所有行的
    并发数都等于 ``horizon`` ⇒ 归一化后权重**几乎全等**，此时本功能近似空转。真正被区分
    的是窗口边缘与不连续处（停牌 / 上市退市 / 稀疏采样）——即「重叠程度确实不同」的行。
    「多少独立观测」这个量由诊断里的 ``n_eff_overlap = 行数 / 平均并发数``（≈ 行数/horizon）
    如实报出，它是**读数**，不是靠权重能改掉的事实。

    只影响训练权重：OOS 评估、IC、门禁、净值链一律不动。
    """
    horizon = int(horizon_days)
    if horizon < 1:
        raise ValueError(f"horizon_days 必须 >= 1，收到 {horizon_days}")
    d = pd.DatetimeIndex(dates).to_numpy()
    codes_arr = pd.Index(codes)
    if len(codes_arr) != len(d):
        raise ValueError(f"codes 长度({len(codes_arr)})与 dates 长度({len(d)})不一致")
    n = len(d)
    if n == 0:
        return np.empty(0, dtype=np.float64), {"horizon_days": horizon, "n_rows": 0}
    # 交易日序号：面板全部唯一日期排序后的位置（不是日历天）
    uniq_days = np.unique(d)
    pos = np.searchsorted(uniq_days, d).astype(np.int64)
    # 一次性把行按「标的」分组：O(n log n)。**不要**在循环里 `codes == 某代码`
    # ——那是 O(n × 标的数)，真实面板 582 万行 × 5304 只 = 逐票扫描 230 秒（实测）。
    fid = pd.factorize(codes_arr, sort=False)[0].astype(np.int64)
    order = np.argsort(fid, kind="stable")
    fid_sorted = fid[order]
    bounds = np.flatnonzero(
        np.r_[True, fid_sorted[1:] != fid_sorted[:-1], True]
    )
    weights = np.ones(n, dtype=np.float64)
    conc_start = np.ones(n, dtype=np.float64)
    for k in range(bounds.size - 1):
        sel = order[bounds[k]:bounds[k + 1]]
        sel = sel[np.argsort(pos[sel], kind="stable")]
        avg, cc = _avg_uniqueness_one_code(pos[sel], horizon)
        weights[sel] = avg
        conc_start[sel] = cc
    mean_w = float(weights.mean())
    if not np.isfinite(mean_w) or mean_w <= 0:
        raise ValueError("overlap_sample_weights 均值非正，输入日期/代码可疑")
    mean_conc = float(conc_start.mean())
    diag = {
        "horizon_days": horizon,
        "n_rows": int(n),
        "mean_concurrency": round(mean_conc, 6) if mean_conc > 0 else None,
        # 「独立观测数」的诚实估计：行数 / 平均并发数。与权重无关，权重改不掉它。
        "n_eff_overlap": round(n / mean_conc, 1) if mean_conc > 0 else None,
        "n_eff_overlap_ratio": round(1.0 / mean_conc, 6) if mean_conc > 0 else None,
    }
    return weights / mean_w, diag


def sample_weight_summary(
    weights,
    mode: str,
    *,
    horizon_days: int | None = None,
    diagnostics: dict | None = None,
) -> dict:
    """权重口径摘要（落 ``report["sample_weights"]``）。

    两个「等效样本量」必须分开读：
    * ``n_eff_kish`` = ``(Σw)²/Σw²`` —— 权重**离散度**的等效量，只说明「权重有没有区分度」；
      权重全等时它恒等于行数（无论权重尺度）。
    * ``n_eff_overlap`` —— 标签重叠造成的独立观测数上界（行数 / 平均并发数），
      由 ``overlap_sample_weights`` 的诊断给出；它才是「多少行 ≠ 多少独立观测」的那个数。
    """
    if mode == "none" or weights is None:
        return {
            "mode": "none",
            "horizon_days": horizon_days,
            "note": "等权（旧行为，不传 sample_weight）",
        }
    out: dict = {"mode": str(mode), "horizon_days": horizon_days}
    if diagnostics:
        out.update({k: v for k, v in diagnostics.items() if k != "horizon_days"})
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        out["n_rows"] = 0
        return out
    s1 = float(w.sum())
    s2 = float((w * w).sum())
    n_eff = (s1 * s1 / s2) if s2 > 0 else None
    n = int(w.size)
    out.update({
        "n_rows": n,
        "mean": round(float(w.mean()), 6),
        "cv": round(float(w.std(ddof=0) / w.mean()), 6) if w.mean() > 0 else None,
        "min": round(float(w.min()), 6),
        "max": round(float(w.max()), 6),
        "share_downweighted": round(float((w < 1.0 - 1e-9).mean()), 6),
        "n_eff_kish": round(n_eff, 1) if n_eff is not None else None,
        "n_eff_kish_ratio": round(n_eff / n, 6) if n_eff else None,
        "note": "权重只进训练；OOS 评估/IC/门禁不动",
    })
    return out


def _fit_model(model, X, y, sample_weight=None, group=None) -> None:
    """统一拟合入口：``sample_weight is None`` 时**不传**该参数（保证与历史 run 逐位可比）。

    ``group`` 仅在 LambdaRank 排序器上非空，用于声明每个交易日的连续样本数。
    """
    kwargs = {}
    if sample_weight is not None:
        kwargs["sample_weight"] = sample_weight
    if group is not None:
        kwargs["group"] = group
    model.fit(X, y, **kwargs)


def fit_predict_walkforward(
    feature_matrix: np.ndarray,
    label: np.ndarray,
    dates: pd.Series,
    folds: Sequence[WalkForwardFold],
    *,
    kind: ModelKind,
    feature_names: Sequence[str] | None = None,
    collect_diagnostics: bool = True,
    label_horizon: int = 5,
    train_day_mask: np.ndarray | None = None,
    n_seeds: int = 1,
    sample_weight: np.ndarray | None = None,
    train_target: np.ndarray | None = None,
    lgbm_objective: str = "regression",
) -> tuple[np.ndarray, list[dict], list[dict] | None, list[dict] | None]:
    """逐折训练 + OOS 预测；返回 (拼接 OOS 预测 [n_rows]（折外 NaN）, 逐折指标, 特征权重, 置换贡献)。

    训练行过滤：日期在折 train_dates 内、label 有限；ridge 另要求特征全有限
    （无缺失处理），lgbm 原生支持 NaN 特征 → 放行，保住基本面/事件等稀疏面
    的样本行（原先整行丢弃会造成训练集缩水与宇宙偏化）。预测原样写回对应行，
    不做截面再标准化（模型输出经 OOS 评估，engine_gate 直接消费）。

    train_day_mask（全量行长的 bool，可选）：调仓节拍对齐采样——只有掩膜为
    True 的行可作训练样本（每 step 个交易日一个整截面），OOS 评估仍为全量
    日频，不改变下游日频契约。

    特征权重：每折提取重要性并归一为份额后跨折平均——ridge 取 |coef|（特征
    已截面 zscore，系数可比），lgbm 取 gain 重要性；返回按权重降序的
    [{name, weight}]（weight 合计 1），feature_names 缺失时为 None。

    置换贡献：逐折在 OOS 段把单个特征行内打乱后重预测，IC 相对未打乱的
    下降量跨折平均——"没有这个因子组合损失多少 IC"。同一份打乱预测上顺便
    计算组合风险口径（_portfolio_risk_metrics）：sharpe_drop = 基线 Sharpe −
    打乱后 Sharpe（正 = 该因子在贡献收益稳定性）；dd_impact = 打乱后回撤
    幅度 − 基线回撤幅度（正 = 打乱后回撤更深 ⇒ 该因子在压回撤；负 = 该
    因子在放大回撤）。返回
    ``[{name, ic_drop, base_ic, ic_drop_rel, ic_drop_rel_usable, rel_note,
    n_perm_measured, n_folds, n_folds_no_perm, sharpe_drop, dd_impact}]``
    按 ``ic_drop`` 降序（``ic_drop is None`` 的行排最后）；
    ``ic_drop_rel = ic_drop / base_ic``（≈ 该因子驱动的组合 IC 份额）；负值
    = 打乱后反而更好（该因子在拖后腿）。lgbm 侧该值近似线性化贡献，ridge
    侧精确。

    **三态（§70.268，缺陷 OC）**：``ic_drop`` 的缺值保持 ``None``（置换后一天 IC
    都没测出 ≠ 零贡献），并随行下发 ``n_perm_measured``/``n_folds_no_perm``；
    ``ic_drop_rel`` 的分母 ``base_ic`` **随比值一起下发**，能不能当百分比读由
    ``ic_drop_rel_usable``（``0 < base_ic`` 且 ``|base_ic| ≥ CONTRIB_REL_MIN_BASE_IC``）与
    ``rel_note`` ∈ {``ok``, ``denominator_near_zero``, ``denominator_negative``,
    ``no_base_ic``, ``ic_drop_missing``} 决定。
    ``ic_drop_rel`` 数值本身与旧实现逐位相同（存量报表可比）。

    collect_diagnostics=False（累积曲线等批量重训场景）时跳过权重与置换
    采集——置换是 O(n_features) 次重预测，批量场景下是平方级浪费。

    sample_weight（全长 float 数组，可选，docs §70.240）：按 ``train_mask`` 切片后
    传给 ``model.fit``；**全等于同一值时不传**（``WEIGHT_FLAT_EPS``）⇒ 与等权逐位
    相同。权重只进训练，OOS 评估/IC/门禁一律不动。逐折报告里落
    ``weight_n_eff``（Kish 等效样本量 ``(Σw)²/Σw²``），提醒行数 ≠ 独立观测数。
    """
    if lgbm_objective not in LGBM_OBJECTIVES:
        raise ValueError(f"unknown lgbm_objective: {lgbm_objective}（可选 {LGBM_OBJECTIVES}）")
    n_rows = feature_matrix.shape[0]
    if train_target is not None:
        train_target = np.asarray(train_target)
        if train_target.shape[0] != n_rows:
            raise ValueError(
                f"train_target 长度({train_target.shape[0]})与行数({n_rows})不一致"
            )
    # 训练目标与评估标签隔离：y_fit 只喂 model.fit；label 永远留给 OOS 指标/置换贡献。
    y_fit = label if train_target is None else train_target
    oos_pred = np.full(n_rows, np.nan, dtype=np.float32)
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()
    weight_np = None
    if sample_weight is not None:
        weight_np = np.asarray(sample_weight, dtype=np.float64)
        if weight_np.shape[0] != n_rows:
            raise ValueError(
                f"sample_weight 长度({weight_np.shape[0]})与行数({n_rows})不一致"
            )
        if not np.all(np.isfinite(weight_np)):
            raise ValueError("sample_weight 含非有限值（NaN/inf）")
    report: list[dict] = []
    weight_acc: list[np.ndarray] = []
    contrib_acc: list[dict] = []
    for fold in folds:
        train_mask = np.isin(date_np, fold.train_dates.to_numpy())
        if train_day_mask is not None:
            train_mask = train_mask & train_day_mask
        valid = train_mask & np.isfinite(y_fit) & np.isfinite(label)
        ridge_rows = None
        if kind == "ridge":
            # 缺失填 0（截面中位）+ 覆盖率门限，见 ridge_fill 的 docstring。
            ridge_rows, X_use = ridge_fill(feature_matrix)
        else:
            X_use = feature_matrix
        if ridge_rows is not None:
            valid &= ridge_rows
        oos_mask = np.isin(date_np, fold.oos_dates.to_numpy())
        oos_ok = oos_mask & np.isfinite(label)
        if ridge_rows is not None:
            oos_ok &= ridge_rows
        if valid.sum() < 100 or oos_ok.sum() == 0:
            report.append({
                "oos_start": str(fold.oos_dates.min().date()),
                "oos_end": str(fold.oos_dates.max().date()),
                "n_train": int(valid.sum()),
                "skipped": True,
            })
            continue
        model = make_model(kind, n_seeds=n_seeds, lgbm_objective=lgbm_objective)
        w_fold = None
        if weight_np is not None:
            sw = weight_np[valid]
            if float(sw.max() - sw.min()) > WEIGHT_FLAT_EPS:
                w_fold = sw
        group_fold = None
        if kind == "lgbm" and lgbm_objective == "lambdarank":
            order, rel_int, group_fold = _discretize_rank_relevance(
                np.asarray(y_fit[valid], dtype=np.float64), date_np[valid]
            )
            if len(order) < 100 or len(group_fold) == 0:
                report.append({
                    "oos_start": str(fold.oos_dates.min().date()),
                    "oos_end": str(fold.oos_dates.max().date()),
                    "n_train": int(len(order)),
                    "skipped": True,
                })
                continue
            X_fit = X_use[valid][order]
            y_obs = rel_int
            if w_fold is not None:
                w_fold = w_fold[order]
        else:
            X_fit = X_use[valid]
            y_obs = y_fit[valid]
        _fit_model(model, X_fit, y_obs, w_fold, group=group_fold)
        if collect_diagnostics and feature_names and feature_matrix.shape[1]:
            try:
                if kind == "ridge":
                    raw_w = np.abs(np.asarray(model.coef_, dtype=np.float64))
                else:
                    raw_w = np.asarray(
                        model.booster_.feature_importance(importance_type="gain"), dtype=np.float64
                    )
                total = float(raw_w.sum())
                if total > 0:
                    weight_acc.append(raw_w / total)
            except Exception:  # noqa: BLE001 — 权重采集失败不影响训练主流程
                pass
        pred = np.asarray(model.predict(X_use[oos_ok]), dtype=np.float32)
        oos_pred[oos_ok] = pred
        metrics = _fold_metrics(
            pred, label[oos_ok], pd.Series(date_np[oos_ok])
        )
        report.append({
            "oos_start": str(fold.oos_dates.min().date()),
            "oos_end": str(fold.oos_dates.max().date()),
            "n_train": int(valid.sum()),
            "n_oos": int(oos_ok.sum()),
            **({"weight_n_eff": round(
                float(w_fold.sum() ** 2 / float((w_fold * w_fold).sum())), 1
            )} if w_fold is not None else {}),
            **metrics,
        })

        # ── 置换贡献：逐特征打乱 OOS 行后重预测，IC / Sharpe / 回撤 三口径下降量 ──
        if collect_diagnostics and feature_names and feature_matrix.shape[1] and metrics.get("ic_mean") is not None:
            rng = np.random.default_rng(20260907)
            Xo = X_use[oos_ok]
            yo = label[oos_ok]
            do = pd.Series(date_np[oos_ok])
            base_ic = float(metrics["ic_mean"])
            base_risk = _portfolio_risk_metrics(pred, yo, do, horizon_days=label_horizon)
            base_sharpe = base_risk["oos_sharpe"]
            base_mdd = abs(base_risk["oos_max_drawdown"]) if base_risk["oos_max_drawdown"] is not None else None
            drops: dict[str, float | None] = {}
            sharpe_drops: dict[str, float | None] = {}
            dd_impacts: dict[str, float | None] = {}
            n_perm_measured = 0
            for j, name in enumerate(feature_names):
                Xp = Xo.copy()
                rng.shuffle(Xp[:, j])
                pred_p = np.asarray(model.predict(Xp), dtype=np.float32)
                ic_p = daily_spearman_ic(pred_p, yo, do)
                # 置换后「一天 IC 都没测出」⇒ 这一折的贡献**没测到**，不许写成
                # base_ic − 0.0（那等于宣布「这个因子贡献了组合 IC 的全部」，§70.268）
                if len(ic_p):
                    drops[str(name)] = base_ic - float(ic_p.mean())
                    n_perm_measured += 1
                else:
                    drops[str(name)] = None
                risk_p = _portfolio_risk_metrics(pred_p, yo, do, horizon_days=label_horizon)
                sharpe_drops[str(name)] = (
                    base_sharpe - risk_p["oos_sharpe"]
                    if base_sharpe is not None and risk_p["oos_sharpe"] is not None
                    else None
                )
                dd_impacts[str(name)] = (
                    abs(risk_p["oos_max_drawdown"]) - base_mdd
                    if base_mdd is not None and risk_p["oos_max_drawdown"] is not None
                    else None
                )
            contrib_acc.append({
                "base_ic": base_ic,
                "drops": drops,
                "sharpe_drops": sharpe_drops,
                "dd_impacts": dd_impacts,
                "n_perm_measured": n_perm_measured,
            })

    feature_weights: list[dict] | None = None
    if feature_names and weight_acc:
        mean_w = np.mean(np.asarray(weight_acc, dtype=np.float64), axis=0)
        feature_weights = sorted(
            ({"name": str(n), "weight": round(float(w), 6)} for n, w in zip(feature_names, mean_w)),
            key=lambda x: -x["weight"],
        )

    feature_contribution: list[dict] | None = None
    if feature_names and contrib_acc:
        base_ic = float(np.mean([c["base_ic"] for c in contrib_acc]))
        n_folds = len(contrib_acc)

        def _mean_nonull(key: str, name: str) -> tuple[float | None, int]:
            """跨折均值 + **参与平均的折数**（缺值折不进平均，也不再被当成 0）。"""
            vals = [c[key][str(name)] for c in contrib_acc if c[key].get(str(name)) is not None]
            return (float(np.mean(vals)) if vals else None), len(vals)

        rows: list[dict] = []
        for n in feature_names:
            ic_drop, n_folds_measured = _mean_nonull("drops", n)
            rel, rel_usable, rel_note = contribution_rel(ic_drop, base_ic)
            sharpe_drop, _ = _mean_nonull("sharpe_drops", n)
            dd_impact, _ = _mean_nonull("dd_impacts", n)
            rows.append({
                "name": n,
                # 缺值保持 None：旧写法回落 0.0 让「没测到」与「零贡献」同形（§70.268）
                "ic_drop": round(ic_drop, 6) if ic_drop is not None else None,
                # 分母随比值一起落盘（纪律 333）——否则 ic_drop_rel 只是没有基数说明的百分比
                "base_ic": round(base_ic, 6),
                "ic_drop_rel": round(rel, 4) if rel is not None else None,
                # 三态：None=比值没算出 / False=算出但分母不可读 / True=可当「IC 份额」读
                "ic_drop_rel_usable": rel_usable if rel is not None else None,
                "rel_note": rel_note,
                "n_perm_measured": n_folds_measured,
                "n_folds": n_folds,
                "n_folds_no_perm": n_folds - n_folds_measured,
                "sharpe_drop": round(sharpe_drop, 4) if sharpe_drop is not None else None,
                "dd_impact": round(dd_impact, 5) if dd_impact is not None else None,
            })
        # 排序：有 ic_drop 的按降序在前，缺值的排最后（纪律 319：先比母体、缺值不许当零参与排名）
        feature_contribution = sorted(
            rows,
            key=lambda x: (x["ic_drop"] is None, -(x["ic_drop"] if x["ic_drop"] is not None else 0.0)),
        )
    return oos_pred, report, feature_weights, feature_contribution


SUBSET_CURVE_BLEND_RULE = "equal_weight_nanmean_across_kinds"
"""累积子集曲线里 `blended` 的融合规则（缺陷 OE / §70.270）。

**它不是报告 headline 那一条**：`report["oos_ic_blended"]` 吃 `--blend-weight`（默认
ICIR 加权）再叠分数平滑，这里是「可用各模型预测逐行等权 `nanmean`」。同一份预测上两者
不等（真实语料 `20260907_221540` 全量 k=12：0.04215 vs 0.03989，差 +5.7% 相对）
⇒ 曲线里的数只能与**曲线内其它 k** 比，不得与 report 的 OOS IC 同表。
"""


def cumulative_subset_curve(
    feature_matrix: np.ndarray,
    label: np.ndarray,
    dates: pd.Series,
    folds: Sequence[WalkForwardFold],
    *,
    ranked_names: Sequence[str],
    feature_names: Sequence[str],
    kinds: Sequence[ModelKind],
    first_oos=None,
    label_horizon: int = 5,
    train_day_mask: np.ndarray | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """贡献排序累积子集曲线：按贡献降序取 Top-k 特征逐级重训，返回每 k 的 OOS IC。

    ranked_names：完整特征名按置换贡献降序排列（来自 fit_predict_walkforward
    的第 4 返回值）。每 k 对每个 kind 重训一遍（collect_diagnostics=False，
    避免 O(n²) 次置换重预测）。IC 的**掩码**口径 = 主训练 `_blended_oos_ic`：date ≥
    first_oos（给了 first_oos 时）且 pred/label 有限值的行；**融合口径不同**——这里是
    跨模型等权 `nanmean`（`SUBSET_CURVE_BLEND_RULE`），报告 headline 走 `--blend-weight`
    ⇒ 两个数不可互换（缺陷 OE / §70.270）。blended 预测上顺便计算组合 OOS Sharpe 与
    最大回撤（`_portfolio_risk_metrics`，轻量口径）。
    返回 [{"k", per-kind IC..., "blended", "blended_ic_ir", "blended_z",
    "blended_n_days", "oos_sharpe", "oos_max_drawdown", "blend_rule"}]；
    读侧小结走 `summarize_subset_curve` / `format_subset_curve`。
    """
    name_to_idx = {str(n): i for i, n in enumerate(feature_names)}
    order = [name_to_idx[str(n)] for n in ranked_names if str(n) in name_to_idx]
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()

    def _mask(pred: np.ndarray) -> np.ndarray:
        mask = np.isfinite(pred) & np.isfinite(label)
        if first_oos is not None:
            mask &= date_np >= pd.Timestamp(first_oos)
        return mask

    def _ic(pred: np.ndarray) -> float | None:
        sig = _ic_sig(pred)
        return sig["ic_mean"] if sig else None

    def _ic_sig(pred: np.ndarray) -> dict | None:
        """一段预测的 OOS IC 读数（**带母体与显著性**，缺陷 OE / §70.270）。

        修前只返回一个 `round(mean, 5)`：`n_days`（在几天上算的）与 HAC `z`（这个均值
        有没有分辨力）都不下发 ⇒ 读侧拿 12 个 `k` 的均值直接 `max()` 挑最优规模，相当于
        在 12 个点估计里挑最大且不知道噪声多大。均值算式一行未改（`ic.mean()` 相同、
        同一 `round` 位数），只是**顺带**把 `ic_significance` 的读数一起带出来。
        """
        mask = _mask(pred)
        if mask.sum() < 20:
            return None
        ic = daily_spearman_ic(pred[mask], label[mask], pd.Series(date_np[mask]))
        if not len(ic):
            return None
        sig = ic_significance(ic, horizon_days=label_horizon)
        mean = sig.get("ic_mean")
        if mean is None or not math.isfinite(float(mean)):
            return None
        return {
            "ic_mean": round(float(mean), 5),
            "ic_ir": sig.get("ic_ir"),
            "z": sig.get("z"),
            "n_days": sig.get("n_days"),
            "z_method": sig.get("z_method"),
        }

    def _risk(pred: np.ndarray) -> dict:
        mask = _mask(pred)
        if mask.sum() < 20:
            return {"oos_sharpe": None, "oos_max_drawdown": None}
        return _portfolio_risk_metrics(
            pred[mask], label[mask], pd.Series(date_np[mask]), horizon_days=label_horizon
        )

    curve: list[dict] = []
    for k in range(1, len(order) + 1):
        idx = order[:k]
        row: dict = {"k": k, "names": [str(feature_names[i]) for i in idx]}
        preds: list[np.ndarray] = []
        for kind in kinds:
            p, _rep, _w, _c = fit_predict_walkforward(
                feature_matrix[:, idx], label, dates, folds, kind=kind, collect_diagnostics=False,
                train_day_mask=train_day_mask,
            )
            row[kind] = _ic(p)
            preds.append(p)
        usable = [p for p in preds if np.isfinite(p).any()]
        if usable:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                blended = np.nanmean(np.column_stack(usable), axis=1).astype(np.float32)
            _sig = _ic_sig(blended)
            row["blended"] = _sig["ic_mean"] if _sig else None
            row["blended_ic_ir"] = _sig.get("ic_ir") if _sig else None
            row["blended_z"] = _sig.get("z") if _sig else None
            row["blended_n_days"] = _sig.get("n_days") if _sig else None
            row.update(_risk(blended))
        else:
            row["blended"] = None
            row["blended_ic_ir"] = None
            row["blended_z"] = None
            row["blended_n_days"] = None
            row["oos_sharpe"] = None
            row["oos_max_drawdown"] = None
        row["blend_rule"] = SUBSET_CURVE_BLEND_RULE
        curve.append(row)
        if progress:
            risk_txt = ""
            if row.get("oos_sharpe") is not None:
                risk_txt = f"，Sharpe={row['oos_sharpe']}，回撤={row['oos_max_drawdown']}"
            z_txt = f"，z={row['blended_z']:+.2f}" if row.get("blended_z") is not None else ""
            progress(
                f"[{k}/{len(order)}] Top{k} 子集 blended OOS IC = {row['blended']}"
                f"（{row['blended_n_days'] if row['blended_n_days'] is not None else '未测'}"
                f" 天{z_txt}）{risk_txt}"
            )
    return curve


def _finite_num(v: object) -> float | None:
    """三态取数（纪律 345 同族）：`bool` 先判、非数值/`None`/`NaN`/`inf` 一律 `None`。

    真 `0.0` 原样返回——「测到零」不是「没测到」。
    """
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def summarize_subset_curve(curve, *, full_k: int | None = None) -> dict:
    """累积子集曲线的读侧小结（缺陷 OE / §70.270，唯一实现）。

    修前印这段的是 `scripts/train_ml_composite.py` 内联的五行：`valid = [r for r in curve
    if r.get("blended") is not None]` 之后 `max(valid, key=...["blended"])`，三个病：

    1. **口径冒充**：修前 docstring 写「IC 统一口径 = 主训练 `_blended_oos_ic`」，但这里
       的融合是**跨模型等权 `nanmean`**，而报告 headline 吃的是 `--blend-weight`（ICIR）
       再加分数平滑。真实语料 `20260907_221540`（唯一跑过曲线的 run，12 个特征）：
       全量 k=12 的 `blended` = **0.04215**，同 run `report.oos_ic_blended.ic_mean` =
       **0.03989** ⇒ **+5.7% 相对差**，两个数不同基、不可互换。
    2. **在 12 个点估计里挑最大**：那个 run 的最优是 k=11（`blended` **0.04857**）对全量
       k=12 的 **0.04215**，差 **+0.00642**，而当行 `n_days` 与 HAC `z` 一个都没印
       ⇒ 读不出这是信号还是噪声（`inference="none_unpaired"`，本节**不做**配对检验，
       不给裁决权）。
    3. **崩溃与错标**：`best` 只在 `valid` 非空时定义，而下一段 `risk_valid`（按
       `oos_sharpe`）可以非空 ⇒ `f"IC 峰值 k={best['k']}"` 抛 `NameError`；`full =
       valid[-1]` 把「最大的**有读数**的 k」当全量（末几个 k 没读数时标签就错）。

    「全量」一律按 **k 最大**那一行取（`full_k` 显式给定优先），取不到就 `full_measured
    = False`，不许拿 `valid[-1]` 顶替。`best_*` 只在**有限值**里挑、并列取**小 k**
    （纪律 346）。
    """
    rows = [r for r in (curve or []) if isinstance(r, dict)]
    out: dict = {
        "n_points": len(rows),
        "blend_rule": SUBSET_CURVE_BLEND_RULE,
        "caliber": "empty",
        "inference": "none_unpaired",
        "n_ic_measured": 0,
        "n_ic_missing": 0,
        "best_k": None,
        "best_ic": None,
        "best_z": None,
        "best_n_days": None,
        "best_names": None,
        "full_k": full_k,
        "full_ic": None,
        "full_z": None,
        "full_n_days": None,
        "full_measured": False,
        "best_is_full": None,
        "delta_best_vs_full": None,
        "n_risk_measured": 0,
        "risk_best_k": None,
        "risk_best_sharpe": None,
        "risk_best_max_drawdown": None,
        "flags": [],
    }
    if not rows:
        out["flags"].append("empty_curve")
        return out

    ic_rows = []
    risk_rows = []
    for r in rows:
        k = _finite_num(r.get("k"))
        if k is None:
            continue
        k = int(k)
        ic = _finite_num(r.get("blended"))
        if ic is not None:
            ic_rows.append({
                "k": k,
                "ic": ic,
                "z": _finite_num(r.get("blended_z")),
                "n_days": _finite_num(r.get("blended_n_days")),
            })
        shp = _finite_num(r.get("oos_sharpe"))
        if shp is not None:
            risk_rows.append({
                "k": k,
                "sharpe": shp,
                "mdd": _finite_num(r.get("oos_max_drawdown")),
            })

    out["n_ic_measured"] = len(ic_rows)
    out["n_ic_missing"] = len(rows) - len(ic_rows)
    out["n_risk_measured"] = len(risk_rows)
    out["caliber"] = "ic" if ic_rows else ("risk_only" if risk_rows else "none")

    if full_k is None:
        ks = [int(_finite_num(r.get("k"))) for r in rows if _finite_num(r.get("k")) is not None]
        full_k = max(ks) if ks else None
        out["full_k"] = full_k
    full_row = next((r for r in rows if _finite_num(r.get("k")) == full_k), None)
    if full_row is not None:
        out["full_ic"] = _finite_num(full_row.get("blended"))
        out["full_z"] = _finite_num(full_row.get("blended_z"))
        out["full_n_days"] = _finite_num(full_row.get("blended_n_days"))
        out["full_measured"] = out["full_ic"] is not None
    if not out["full_measured"]:
        out["flags"].append("full_row_missing_ic")

    if ic_rows:
        best = sorted(ic_rows, key=lambda x: (-x["ic"], x["k"]))[0]
        out["best_k"] = best["k"]
        out["best_ic"] = best["ic"]
        out["best_z"] = best["z"]
        out["best_n_days"] = best["n_days"]
        best_row = next((r for r in rows if _finite_num(r.get("k")) == best["k"]), None)
        if best_row is not None:
            names = best_row.get("names")
            out["best_names"] = [str(n) for n in names] if isinstance(names, (list, tuple)) else None
        if out["full_ic"] is not None:
            out["delta_best_vs_full"] = round(best["ic"] - out["full_ic"], 6)
            out["best_is_full"] = best["k"] == full_k
            if out["best_is_full"]:
                out["flags"].append("best_equals_full")
        if best["z"] is not None and abs(best["z"]) < 2.0:
            out["flags"].append("best_z_below_2")
    else:
        out["flags"].append("no_ic_measured")

    if risk_rows:
        rb = sorted(risk_rows, key=lambda x: (-x["sharpe"], x["k"]))[0]
        out["risk_best_k"] = rb["k"]
        out["risk_best_sharpe"] = rb["sharpe"]
        out["risk_best_max_drawdown"] = rb["mdd"]
    else:
        out["flags"].append("no_risk_measured")
    return out


def format_subset_curve(summary: dict) -> list[str]:
    """`summarize_subset_curve` → 可直接 print 的行（读侧唯一实现，缺陷 OE / §70.270）。

    三处必须印：**口径**（等权 nanmean ≠ 报告 headline 的 `--blend-weight` 融合）、
    **母体**（`n_days` 与 `n_ic_measured/n_points`）、**不做裁决**（`inference`），
    否则「最优规模 k=4」会被当成「砍到 4 个因子」的依据。
    """
    cal = summary.get("caliber")
    n_pt = int(summary.get("n_points") or 0)
    out: list[str] = []
    out.append(
        f"口径：跨模型等权 nanmean 融合（blend_rule={summary.get('blend_rule')}）"
        f"⇒ 与 report.oos_ic_blended（--blend-weight 融合 + 分数平滑）不同基，不可互换"
    )
    if cal == "empty":
        out.append("累积子集曲线：没有 k 行（未跑或全部被跳过）")
        return out
    n_ic = int(summary.get("n_ic_measured") or 0)
    if n_ic:
        bk = summary.get("best_k")
        bz = summary.get("best_z")
        bnd = summary.get("best_n_days")
        z_txt = f"z={bz:+.2f}" if bz is not None else "z=未测"
        nd_txt = f"{int(bnd)} 天" if bnd is not None else "天数未测"
        out.append(
            f"IC 口径最优：k={bk}，blended OOS IC={summary.get('best_ic')}"
            f"（{nd_txt}，{z_txt}）"
            f"；全部 {n_pt} 个 k 里有读数 {n_ic} 个、缺读数 {int(summary.get('n_ic_missing') or 0)} 个"
        )
    else:
        out.append(f"IC 口径：{n_pt} 个 k 一个都没测出 IC（不是「IC 为零」）")
    if summary.get("full_measured"):
        fz = summary.get("full_z")
        fnd = summary.get("full_n_days")
        z_txt = f"z={fz:+.2f}" if fz is not None else "z=未测"
        nd_txt = f"{int(fnd)} 天" if fnd is not None else "天数未测"
        out.append(
            f"全量（k={summary.get('full_k')}）：blended OOS IC={summary.get('full_ic')}"
            f"（{nd_txt}，{z_txt}）"
        )
    else:
        out.append(
            f"全量（k={summary.get('full_k')}）：这一行没有可读 IC ⇒ 全量基线取不到，"
            f"「精简多少」的问题本 run 无法回答"
        )
    if summary.get("best_is_full") is True:
        out.append("结论：IC 峰值就在全量那一行 ⇒ 没有可精简的空间（IC 口径）")
    elif summary.get("delta_best_vs_full") is not None:
        names = summary.get("best_names")
        names_txt = f"（精简到 {summary.get('best_k')} 个：{'、'.join(names)}）" if names else ""
        out.append(
            f"差值：最优 k={summary.get('best_k')} − 全量 k={summary.get('full_k')} = "
            f"{summary.get('delta_best_vs_full'):+.6f}{names_txt} —— **未配对检验**，"
            f"只能记录，不得据此删因子（inference={summary.get('inference')}）"
        )
    if summary.get("risk_best_k") is not None:
        mdd = summary.get("risk_best_max_drawdown")
        mdd_txt = f"{mdd:.2%}" if isinstance(mdd, float) else "未测"
        out.append(
            f"风险口径峰值：k={summary.get('risk_best_k')}，OOS Sharpe="
            f"{summary.get('risk_best_sharpe')}，回撤={mdd_txt}"
            f"（风险口径母体 {int(summary.get('n_risk_measured') or 0)} 个 k；"
            f"两口径不一致时优先风险口径——IC 高不等于可交易）"
        )
    flags = [f for f in (summary.get("flags") or []) if f not in ("no_risk_measured",)]
    if flags:
        out.append(f"标记：{'、'.join(flags)}")
    return out


# ── D 族对照：不挑因子——全因子简单投票合成 OOS 分数 ─────────────────────
# 与 ridge/lgbm（在 train 折上"学习"权重）相对：三种方案都在 train 折上做
# 同等级的信息使用（符号/ICIR/相关结构），但权重形式是显式规则而非回归——
# 回答"挑选/拟合权重 vs 不挑全上的简单投票，OOS 差多少"。

_SCHEME_META = [
    ("equal", "等权 1/N", "符号对齐后可用因子每人一票（谁在场谁投票，行内按在场数归一）"),
    ("icir", "ICIR 加权", "因子权重 = train 折日均 IC / 日 IC 标准差（带符号，历史越稳权重越大）"),
    ("hrp", "HRP 风险平价", "按因子日 IC 序列相关性层次聚类 + 递归二分逆方差配权（同类抱团、团间按风险分摊）"),
]


def _daily_ic_frame(values: np.ndarray, label: np.ndarray, dates_np: np.ndarray) -> pd.DataFrame:
    """成员值矩阵 → 逐日 Spearman IC 表 [交易日 × 成员列索引]。"""
    sub = pd.DataFrame({"y": label, "d": pd.Series(dates_np)})
    out: dict[int, pd.Series] = {}
    for j in range(values.shape[1]):
        v = pd.Series(values[:, j], name="v")
        s = pd.concat([v, sub["d"], sub["y"]], axis=1).dropna(subset=["v", "y"])
        if len(s) >= 5:
            ic = daily_spearman_ic(s["v"].to_numpy(), s["y"].to_numpy(), s["d"].to_numpy())
            if len(ic):
                out[j] = ic
    frame = pd.DataFrame(out)
    if not frame.empty:
        frame.index = pd.to_datetime(frame.index)
    return frame


def _hrp_weights_from_ic(frame: pd.DataFrame) -> np.ndarray | None:
    """日 IC 序列 → 层次聚类风险平价权重（López de Prado HRP 简化递归二分版）。

    相关矩阵 → 平均连接层次聚类（leaves 拟对角序）→ 按序递归二分，每层两侧
    按"团内逆方差组合方差"的风险平价分配 alpha；scipy 缺失时退化为自然序。
    """
    n = frame.shape[1]
    if frame.shape[0] < 10 or n < 2:
        return None
    cov = frame.cov(min_periods=8).to_numpy(dtype=np.float64)
    if cov.shape != (n, n):
        return None
    corr = frame.corr(min_periods=8).to_numpy(dtype=np.float64)
    # NaN 兜底：对角保正，非对角按 0 处理（缺重叠样本 = 假设不相关）
    diag = np.nan_to_num(np.diag(cov), nan=1.0)
    diag = np.maximum(diag, 1e-9)
    cov = np.where(np.isnan(cov), 0.0, cov)
    np.fill_diagonal(cov, diag)
    corr = np.where(np.isnan(corr), 0.0, corr)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))
    np.fill_diagonal(dist, 0.0)
    order: np.ndarray | None = None
    try:
        from scipy.cluster.hierarchy import leaves_list, linkage
        from scipy.spatial.distance import squareform

        Z = linkage(squareform(dist, checks=False), method="average")
        order = np.asarray(leaves_list(Z), dtype=int)
    except Exception:  # noqa: BLE001 — scipy 缺失/异常时用自然序，结果仍可用
        order = None
    if order is None or len(order) != n:
        order = np.arange(n)

    def _ivp_var(idx: np.ndarray) -> float:
        sub = cov[np.ix_(idx, idx)]
        iv = 1.0 / np.maximum(np.diag(sub), 1e-12)
        wv = iv / iv.sum()
        return float(wv @ sub @ wv)

    w = np.ones(n)

    def _alloc(sli: np.ndarray, weight: float) -> None:
        if len(sli) == 1:
            w[sli[0]] = weight
            return
        mid = len(sli) // 2
        left, right = sli[:mid], sli[mid:]
        vl, vr = _ivp_var(left), _ivp_var(right)
        if vl + vr <= 1e-12:
            vl = vr = 1.0
        alpha = 1.0 - vl / (vl + vr)  # 方差小（更稳）的一侧分更多
        _alloc(left, weight * alpha)
        _alloc(right, weight * (1.0 - alpha))

    _alloc(order, 1.0)
    total = float(w.sum())
    return w / total if total > 1e-12 else None


def fit_scheme_compare_scores(
    feature_matrix: np.ndarray,
    label: np.ndarray,
    dates: pd.Series,
    folds: Sequence[WalkForwardFold],
) -> dict[str, np.ndarray]:
    """D 族三种"不挑"方案的全长 OOS 合成分数（与 panel 行序对齐，NaN 保持）。

    每折：train 段估计符号/ICIR/聚类结构（与模型拟合同段，无未来信息）→
    应用到该折 OOS；行内只对在场成员做加权平均（分母按在场权重重归一）。
    """
    n_rows = feature_matrix.shape[0]
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()
    fin = np.isfinite(feature_matrix)
    out = {name: np.full(n_rows, np.nan, dtype=np.float32) for name, _, _ in _SCHEME_META}
    for fold in folds:
        train_rows = np.isin(date_np, fold.train_dates.to_numpy()) & np.isfinite(label)
        oos_rows = np.isin(date_np, fold.oos_dates.to_numpy()) & np.isfinite(label)
        if int(train_rows.sum()) < 100 or not oos_rows.any():
            continue
        icf = _daily_ic_frame(feature_matrix[train_rows], label[train_rows], date_np[train_rows])
        voting: list[int] = []
        mean_ic: dict[int, float] = {}
        icir: dict[int, float] = {}
        for j in range(feature_matrix.shape[1]):
            s = icf.get(j)
            if s is None:
                continue
            s = s.dropna()
            if len(s) < 5:
                continue
            m = float(s.mean())
            sd = float(s.std(ddof=1))
            if abs(m) < 1e-9:
                continue
            voting.append(j)
            mean_ic[j] = m
            icir[j] = (m / sd) if sd > 1e-12 else 0.0
        if not voting:
            continue
        oos_fin = fin[oos_rows][:, voting]
        avail_any = oos_fin.any(axis=1)
        if not avail_any.any():
            continue
        oos_idx_full = np.where(oos_rows)[0]
        oos_idx = oos_idx_full[avail_any]
        Xo = feature_matrix[oos_rows][:, voting]
        signs = np.asarray([1.0 if mean_ic[j] > 0 else -1.0 for j in voting], dtype=np.float64)
        aligned = Xo * signs[None, :]  # 符号对齐：谁在投票谁带方向
        with np.errstate(invalid="ignore", divide="ignore"):
            # equal：在场者等权
            cnt = oos_fin.sum(axis=1, dtype=np.float64)
            num = np.where(oos_fin, aligned, 0.0).sum(axis=1)
            eq = np.where(avail_any, num / np.maximum(cnt, 1e-12), np.nan)
        out["equal"][oos_idx] = eq[avail_any].astype(np.float32)

        w_icir = np.asarray([icir[j] for j in voting], dtype=np.float64)
        total_abs = np.abs(w_icir).sum()
        if total_abs > 1e-12:
            w_icir = w_icir / total_abs
        w_hrp = _hrp_weights_from_ic(icf[voting])
        if w_hrp is None:
            w_hrp = np.ones(len(voting), dtype=np.float64) / len(voting)
        for name, wv in (("icir", w_icir), ("hrp", w_hrp)):
            denom = np.where(oos_fin, wv[None, :], 0.0).sum(axis=1)
            numer = np.where(oos_fin, aligned * wv[None, :], 0.0).sum(axis=1)
            ok = avail_any & (denom > 1e-12)
            vals = np.where(ok, numer / np.maximum(denom, 1e-12), np.nan)
            # oos_idx 已按 avail_any 过滤（长度=在场行数），vals 是未过滤 OOS 全行
            # 集（长度=OOS 行数）——必须同样先按 avail_any 过滤再写入，否则当某折
            # OOS 存在"全部投票因子均 NaN"的行时长度不匹配（IndexError，
            # 2026-10-08 实锤：oos_idx=578763 vs ok=579205）。与上方 equal 分支
            # `out["equal"][oos_idx] = eq[avail_any]` 同构。
            out[name][oos_idx] = vals[avail_any].astype(np.float32)
    return out


def scheme_compare_report(
    scheme_scores: dict[str, np.ndarray],
    stacked: np.ndarray,
    label: np.ndarray,
    dates: pd.Series,
    *,
    first_oos,
    label_horizon: int = 5,
) -> dict:
    """把三种投票方案与当前组合（stacked）放在同一行集上做 OOS 对照。

    对齐行集 = date ≥ first_oos 且 stacked/方案/label 全有限的交。stacked 也
    用同一行集重算（保证 IC 差口径一致），避免与 report.oos_ic_blended
    （全有效行）口径打架。
    """
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()
    ts0 = pd.Timestamp(first_oos)
    rows = {}
    for name in list(scheme_scores) + ["stacked"]:
        arr = stacked if name == "stacked" else scheme_scores[name]
        rows[name] = (
            (date_np >= ts0) & np.isfinite(arr) & np.isfinite(stacked) & np.isfinite(label)
        )

    def _metrics(score: np.ndarray, mask: np.ndarray) -> dict | None:
        if mask.sum() < 20:
            return None
        m = np.asarray(mask, dtype=bool)
        ic = daily_spearman_ic(score[m], label[m], pd.Series(date_np[m]))
        risk = _portfolio_risk_metrics(score[m], label[m], pd.Series(date_np[m]), horizon_days=label_horizon)
        if not len(ic):
            return None
        sd = float(ic.std(ddof=1))
        return {
            "ic_mean": round(float(ic.mean()), 6),
            "ic_ir": round(float(ic.mean() / sd), 4) if len(ic) > 2 and sd > 1e-12 else None,
            "oos_sharpe": risk.get("oos_sharpe"),
            "oos_max_drawdown": risk.get("oos_max_drawdown"),
            "n_days": int(len(ic)),
        }

    ref = _metrics(stacked, rows["stacked"])
    stacked_ic = float(ref["ic_mean"]) if ref else None
    schemes_out: list[dict] = []
    if ref:
        schemes_out.append({"scheme": "stacked", "label": "当前组合（ridge+LGBM 加权）", "note": "报告其余各处口径",
                            **ref, "ic_gap": 0.0})
    for name, label_txt, note in _SCHEME_META:
        mm = _metrics(scheme_scores[name], rows[name])
        if mm is None:
            continue
        mm = dict(mm)
        mm["ic_gap"] = round(float(mm["ic_mean"]) - stacked_ic, 6) if stacked_ic is not None else None
        schemes_out.append({"scheme": name, "label": label_txt, "note": note, **mm})
    return {"note": "同一 OOS 行集对照（date ≥ 首个 OOS 折起点，且当前组合/方案/标签均有效）；"
                    "三种方案都不做因子挑选，权重只由 train 折估计——用于回答'拟合加权 vs 不挑全上简单投票'。",
            "schemes": schemes_out}


# ── B 族推荐：mRMR 贪心因子排序（精确两两相关，mining 窗口口径）─────────────

def _window_corr_matrix(
    feature_matrix: np.ndarray,
    dates_np: np.ndarray,
    window_start,
    window_end,
    *,
    stride: int = 5,
    min_day_stocks: int = 5,
) -> np.ndarray:
    """mining 窗口内成员两两截面 Pearson 相关（按日抽样跨日拼接口径）。

    与 dataset._sampled_corr 同口径（逐日抽取截面相关对的拼接样本），返回
    [K,K] 对称阵，对角 1；样本不足的对为 0（视为不相关）。dates_np 为逐行日期。
    """
    start = np.datetime64(pd.Timestamp(window_start))
    end = np.datetime64(pd.Timestamp(window_end))
    in_win = (dates_np >= start) & (dates_np < end)
    days = np.unique(dates_np[in_win])
    day_arrays: list[np.ndarray] = []
    for day in days[::stride]:
        m = (dates_np == day) & in_win
        if int(m.sum()) >= min_day_stocks:
            day_arrays.append(feature_matrix[m])
    k = feature_matrix.shape[1]
    out = np.eye(k, dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            a_all: list[np.ndarray] = []
            b_all: list[np.ndarray] = []
            for arr in day_arrays:
                ai, bj = arr[:, i], arr[:, j]
                ok = np.isfinite(ai) & np.isfinite(bj)
                if int(ok.sum()) >= 5:
                    a_all.append(ai[ok])
                    b_all.append(bj[ok])
            if len(a_all) >= 3:
                A = np.concatenate(a_all)
                B = np.concatenate(b_all)
                if A.std() > 1e-12 and B.std() > 1e-12:
                    c = float(np.corrcoef(A, B)[0, 1])
                    if np.isfinite(c):
                        out[i, j] = out[j, i] = c
    return out


def mrmr_rank_features(
    feature_matrix: np.ndarray,
    label: np.ndarray,
    dates: pd.Series,
    feature_names: Sequence[str],
    *,
    window_start,
    window_end,
    k: int = 8,
    beta: float = 0.7,
) -> list[dict]:
    """mRMR 贪心因子排序（B 族推荐）：先选 |mining IC| 最强，之后每一步取
    "自己强 + 与已选越不像越好"的下一个。

    质量 q_j = mining 窗口（[window_start, window_end)）内日均 |Spearman IC|；
    冗余 r_j = 与已选因子 |Pearson corr| 的最大值（逐日抽样拼接口径）；
    得分 score = q_j · (1 − beta · r_j)（beta=0.7：与已选相关 0.6 的因子
    只保留 ~58% 质量分，完全同源 ~1 只保留 30%）。输出按得分降序的推荐清单，
    用于"照单勾选"而非硬性裁决（是否入选仍由 OOS 检验说话）。
    """
    names = [str(n) for n in feature_names]
    k = max(1, min(int(k), feature_matrix.shape[1]))
    date_np = pd.to_datetime(pd.Series(dates)).to_numpy()
    start = np.datetime64(pd.Timestamp(window_start))
    end = np.datetime64(pd.Timestamp(window_end))
    win = (date_np >= start) & (date_np < end) & np.isfinite(label)
    n_members = feature_matrix.shape[1]

    # 质量：窗口内日均 |IC|
    ic_mean = np.zeros(n_members, dtype=np.float64)
    for j in range(n_members):
        ic = daily_spearman_ic(feature_matrix[win, j], label[win], pd.Series(date_np[win]))
        ic_mean[j] = float(ic.abs().mean()) if len(ic) else 0.0
    corr = _window_corr_matrix(feature_matrix, date_np, window_start, window_end)

    selected: list[int] = []
    remaining = list(range(n_members))
    ranking: list[dict] = []
    for _ in range(k):
        if not remaining:
            break
        best_j, best_score = -1, -1.0
        for j in remaining:
            q = ic_mean[j]
            if q <= 1e-12:
                continue
            red = max((abs(corr[j, s]) for s in selected), default=0.0)
            score = q * (1.0 - beta * min(red, 1.0))
            if score > best_score:
                best_j, best_score = j, score
        if best_j < 0:  # 剩余成员都没有可用质量分
            break
        selected.append(best_j)
        remaining.remove(best_j)
        red = max((abs(corr[best_j, s]) for s in selected if s != best_j), default=0.0)
        ranking.append({
            "rank": len(ranking) + 1,
            "name": names[best_j],
            "ic_mean": round(float(ic_mean[best_j]), 6),
            "redundancy": round(float(red), 4),
            "score": round(float(best_score), 6),
        })
    return ranking
