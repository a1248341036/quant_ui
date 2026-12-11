from __future__ import annotations

"""Walk-forward 样本外验证 + 参数稳健性分析。

核心思路：把时间轴切成多个连续窗口，每个窗口独立从零回测，
看策略在「不同市场段落」下的指标分布，而不是只看一段的总收益。
参数稳健性：对参数网格逐组跑 walk-forward，按均值夏普/收益胜率/
最差窗口等排序，输出参数热力图，避免「单点最优 = 过拟合」。
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from .event_engine import EventStrategy, GoldenCrossStrategy, run_event_backtest
from . import trading_config


# ── 引擎旋钮透传通道（缺陷 FW，§70.99）────────────────────────────────
# `run_backtest(panel, codes, factor, ascending, start, end, capital, ...)`
# 的 7 个位置参数由本模块自己给，调用方不得经通道覆盖。
_ENGINE_POSITIONAL = frozenset(
    {"panel", "codes", "factor", "ascending", "start", "end", "capital"})
# 本模块已有显式形参的旋钮也不许走通道（会与显式传参冲突 ⇒ TypeError）。
_WALKFORWARD_EXPLICIT = frozenset({
    "top_n", "freq", "top_n_list", "freq_list", "n_folds", "warmup_days",
    "amount_q", "affordable", "buffer_ratio", "no_trade_band",
})


def engine_passthrough(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """把调用方给的引擎旋钮校验成 `run_backtest` 的额外 kwargs。

    **白名单从引擎 dataclass 派生**，不在这里手写：`BacktestConfig` 加一个字段，
    通道立刻支持，不需要改本模块、不需要改路由、不需要改前端 —— 手挑字段的写法
    必然漏掉第 N+1 个旋钮（纪律 59 的同族，缺陷 FB/FC/FO 连踩三次）。

    未知键 / 与位置参数或本模块显式形参冲突的键**一律抛错**，不静默丢弃：
    静默丢弃会表现成「传了参数、读数不变」，正是纪律 63 要抓的空转。
    """
    if not overrides:
        return {}
    from .engine.config import BacktestConfig

    allowed = {f.name for f in dataclasses.fields(BacktestConfig)}
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(
            f"engine_overrides 含引擎不认识的旋钮：{unknown}；"
            f"BacktestConfig 共 {len(allowed)} 个字段")
    clash = sorted(set(overrides) & (_ENGINE_POSITIONAL | _WALKFORWARD_EXPLICIT))
    if clash:
        raise ValueError(
            f"engine_overrides 不得覆盖位置参数或本函数显式形参：{clash}")
    return dict(overrides)


def split_windows(start: str, end: str, n_folds: int = 4) -> list[tuple[str, str]]:
    """把 [start, end] 均匀切成 n_folds 个连续窗口。"""
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    edges = pd.date_range(start_ts, end_ts, periods=n_folds + 1)
    return [(edges[i].strftime("%Y-%m-%d"), edges[i + 1].strftime("%Y-%m-%d"))
            for i in range(n_folds)]


def make_golden_cross(short: int = 5, long: int = 20, top_n: int = 3,
                      max_weight: float = 0.5) -> type[GoldenCrossStrategy]:
    """按参数生成双均线金叉策略类（参数化工厂）。"""
    return type("GoldenCross", (GoldenCrossStrategy,), {
        "short": int(short), "long": int(long),
        "top_n": int(top_n), "max_weight": float(max_weight),
    })


def _cost_cols(res: dict) -> dict:
    """折叠表里的成本 / 换手列（缺陷 HP，§70.141）。

    与主回测页同键同义：`fee_annual_pct` / `turnover_annual`（单边、年化）。
    底层结果没有 `cost` 段时**留空并标 `cost_available=False`**，不写 0.0
    （纪律 134：结构性缺列 ≠ 该量为零）。
    """
    cost = res.get("cost") or {}
    if not cost:
        return {
            "fee_annual_pct": None,
            "fee_basis": None,
            "turnover_annual": None,
            "turnover_daily": None,
            "turnover_available": False,
            "cost_available": False,
        }
    return {
        "fee_annual_pct": cost.get("fee_annual_pct"),
        "fee_basis": cost.get("fee_basis"),
        "turnover_annual": cost.get("turnover_annual"),
        "turnover_daily": cost.get("turnover_daily"),
        "turnover_available": bool(cost.get("turnover_available")),
        "cost_available": True,
    }


def _mean_col(rows: pd.DataFrame, key: str, scale: float = 1.0) -> float | None:
    """列均值；缺列或全 NaN ⇒ `None`（不许把「没测」印成 0.0，纪律 134）。"""
    if rows is None or key not in rows.columns:
        return None
    vals = pd.to_numeric(rows[key], errors="coerce").dropna()
    if not len(vals):
        return None
    return float(vals.mean() * scale)


def _measured(rows: pd.DataFrame, key: str) -> pd.Series:
    """列里**真有读数**的折（非 NaN / 非 ±inf）；缺列 ⇒ 空序列。

    扫描汇总的每一个统计量都必须先回答「这一列有几折有读数」（缺陷 NQ，
    §70.256）：修前 `mean_sharpe` 走 pandas 的 NaN 跳过语义（母体 = 有读数的折），
    而同一行的 `win_rate` 走 `(total > 0).mean()`（母体 = **全部折**，且 NaN 与
    0.0 都算「没赢」）⇒ 同一张表两列分母不同，且「没测到」被记成一票失败。
    """
    if rows is None or key not in rows.columns:
        return pd.Series(dtype=float)
    vals = pd.to_numeric(rows[key], errors="coerce").astype(float)
    return vals[np.isfinite(vals.to_numpy())]


def _col_stat(rows: pd.DataFrame, key: str
              ) -> tuple[float | None, float | None, float | None, int]:
    """(均值, 中位, 标准差, 有读数的折数)。

    三态：一折都没读数 ⇒ 三个值全 `None`；**只有一折 ⇒ `std=None`**（修前写
    `0.0`，与「所有折完全一致」同形，纪律 315）。标准差用 ddof=1。
    """
    vals = _measured(rows, key)
    n = int(len(vals))
    if not n:
        return None, None, None, 0
    std = float(vals.std(ddof=1)) if n > 1 else None
    return float(vals.mean()), float(vals.median()), std, n


def _outcome_counts(rows: pd.DataFrame) -> dict:
    """跨折胜负的**三态**母体：赢 / 亏 / 平（收益恰为 0）/ 没测到。

    修前是「按 total > 0 逐折判真假再取均值」：NaN 比较恒 `False`、「不交易」
    的平盘折（`total == 0.0`）也是 `False` ⇒ 两者都被记成**亏损票**，胜率被
    系统性压低，且分母含没测到的折。修后 `win_rate` 的分母只有**可裁决**的折
    （赢 + 亏），平盘与没测到各自单独计数、都能落库；一个可裁决折都没有时
    返回 `None`（"没测到"不是"0% 胜率"）。
    """
    totals = _measured(rows, "total")
    n_all = int(len(rows)) if (rows is not None and "total" in rows.columns) else 0
    wins = int((totals > 0).sum())
    losses = int((totals < 0).sum())
    ties = int((totals == 0).sum())
    decisive = wins + losses
    return {
        "win_n": wins,
        "loss_n": losses,
        "tie_n": ties,
        "unmeasured_n": n_all - int(len(totals)),
        "win_rate": (wins / decisive) if decisive else None,
    }


def _metrics_row(fold: int, ws: str, we: str, res: dict) -> dict:
    m = res["metrics"]
    row = {
        "fold": fold,
        "start": ws,
        "end": we,
        "n_days": int(len(res["nav"])),
        "total": float(m["总收益"]),
        "annual": float(m["年化收益"]),
        "sharpe": float(m["夏普"]),
        "mdd": float(m["最大回撤"]),
        "calmar": float(m["卡玛"]),
        "win_rate": float(m["胜率"]),
        "end_nav": float(res["nav"].iloc[-1]),
    }
    # 缺陷 HP（§70.141）：`annual` 是**扣费后**的净额，而这张表此前不带成本/换手，
    # 于是「哪个参数组合更好」只能看净额，看不出它是「赚得多」还是「交易得少」
    # （§70.39 的 `max_swaps=1` 就是靠冻结组合把成本压到 0.04%）。纪律 139 的
    # 消费者从主回测页延伸到扫描/滚动验证：成本与换手必须同屏。
    row.update(_cost_cols(res))
    return row


def walk_forward_event(
    panel: pd.DataFrame,
    codes: list[str],
    strategy_factory: Callable[[], EventStrategy],
    start: str,
    end: str,
    capital: float,
    n_folds: int = 4,
    warmup_days: int = 400,
    limit_flags: bool = True,
    amount_q: float = trading_config.AMOUNT_Q,
) -> pd.DataFrame:
    """对事件策略做滚动样本外回测，返回逐窗口指标明细。"""
    rows: list[dict] = []
    for i, (ws, we) in enumerate(split_windows(start, end, n_folds), 1):
        strategy = strategy_factory()
        res = run_event_backtest(
            panel, codes, type(strategy), ws, we, capital,
            warmup_days=warmup_days, limit_flags=limit_flags, amount_q=amount_q,
        )
        rows.append(_metrics_row(i, ws, we, res))
    return pd.DataFrame(rows)


def walk_forward_factor(
    panel: pd.DataFrame,
    codes: list[str],
    factor: str,
    ascending: bool,
    start: str,
    end: str,
    capital: float,
    top_n: int = 3,
    freq: str = "monthly",
    n_folds: int = 4,
    warmup_days: int = 400,
    amount_q: float = trading_config.AMOUNT_Q,
    affordable: bool = True,
    buffer_ratio: float = trading_config.BACKTEST_BUFFER_RATIO,
    no_trade_band: float = trading_config.BACKTEST_NO_TRADE_BAND,
    engine_overrides: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """对旧因子轮动策略做 walk-forward，返回逐窗口指标明细。

    `buffer_ratio` / `no_trade_band` 是**调仓规则**（缺陷 FB/FC）：页面主回测与
    交付门禁 `EngineGateCriteria` 用的都是量产口径 0.50 / 0.25，本函数是同一个
    「回测」页面的「参数稳健性扫描」分页，必须同一套规则，否则同一策略在相邻两个
    分页给出不同净值。默认值直接取配置中心常量，调用方可覆盖。

    `engine_overrides` 是**开放透传通道**（缺陷 FW，§70.99）：此前本函数只认
    `buffer_ratio` / `no_trade_band` 两个旋钮，`position_scale`（AGENTS 红线 1 里
    唯一实证有效的回撤控制手段）、`max_swaps`、`industry_cap`、`amount_q`、
    `weight_mode` 等 40+ 个引擎旋钮在扫描页**一个都传不进来** ⇒ 用户能在主回测页
    做的事，在「参数稳健性」分页做不了。通道的键白名单由 `BacktestConfig` 派生。
    """
    from .engine import run_backtest

    passthrough = engine_passthrough(engine_overrides)
    rows: list[dict] = []
    for i, (ws, we) in enumerate(split_windows(start, end, n_folds), 1):
        res = run_backtest(
            panel, codes, factor, ascending, ws, we, capital,
            top_n=top_n, freq=freq, warmup_days=warmup_days,
            amount_q=amount_q, affordable=affordable,
            buffer_ratio=buffer_ratio, no_trade_band=no_trade_band,
            **passthrough,
        )
        rows.append(_metrics_row(i, ws, we, res))
    return pd.DataFrame(rows)


def _rolling_summary(windows: pd.DataFrame) -> dict:
    """滚动训练-测试的汇总行。

    母体与三态见 `_col_stat` / `_outcome_counts`（缺陷 NQ，§70.256）：`mean_*` 只
    在有读数的折上取，`std_*` 单折回落 `None`，`win_rate` 只除以可裁决折，并把
    赢/亏/平/没测到四类计数随行下发。
    """
    mean_sharpe, median_sharpe, _, n_sharpe = _col_stat(windows, "sharpe")
    mean_total, _, _, n_total = _col_stat(windows, "total")
    totals = _measured(windows, "total")
    n_windows = int(len(windows))
    return {
        "mode": "rolling",
        "n_windows": n_windows,
        "trained_windows": int(windows["trained"].sum())
        if "trained" in windows else 0,
        "mean_sharpe": mean_sharpe,
        "median_sharpe": median_sharpe,
        **_outcome_counts(windows),
        "mean_total": mean_total,
        "worst_total": float(totals.min()) if len(totals) else None,
        "best_total": float(totals.max()) if len(totals) else None,
        "n_total_measured": n_total,
        "n_sharpe_measured": n_sharpe,
        "partial_measure": bool(n_total < n_windows or n_sharpe < n_windows),
        # 缺陷 HP（§70.141）：汇总行也必须带成本与换手（纪律 139 的汇总版）
        "mean_fee_annual_pct": _mean_col(windows, "fee_annual_pct"),
        "mean_turnover_annual": _mean_col(windows, "turnover_annual"),
        "cost_available": bool("cost_available" in windows
                              and windows["cost_available"].any()),
    }


def _train_prefix(folds: list[tuple[str, str]], i: int, start: str) -> str:
    """第 i 个测试窗口之前的训练区间终点（前一天）。"""
    if i <= 0:
        return start
    tws = pd.Timestamp(folds[i][0])
    return (tws - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def rolling_train_test_factor(
    panel: pd.DataFrame,
    codes: list[str],
    factor: str,
    ascending: bool,
    start: str,
    end: str,
    capital: float,
    top_n_list: list[int] | tuple[int, ...] = (3, 5),
    freq_list: list[str] | tuple[str, ...] = ("monthly",),
    n_folds: int = 4,
    warmup_days: int = 400,
    amount_q: float = trading_config.AMOUNT_Q,
    affordable: bool = True,
    buffer_ratio: float = trading_config.BACKTEST_BUFFER_RATIO,
    no_trade_band: float = trading_config.BACKTEST_NO_TRADE_BAND,
    engine_overrides: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """滚动训练-测试（因子策略）。

    每个测试窗口之前，用 [start, 窗口前一天] 的全部历史在参数网格
    （top_n × freq）上选最优（按夏普），再跑当前测试窗口做样本外验证。
    第一个窗口没有训练前缀，用默认参数，标记 trained=False。

    返回 (windows, summary, param_history)：
    - windows：逐测试窗口指标 + 训练区间 + 所选参数
    - summary：单行汇总
    - param_history：每窗口训练结果（train_sharpe / 所选参数）

    `buffer_ratio` / `no_trade_band` **必须同时传给训练段与测试段**（缺陷 FC）：
    只在测试段生效会让「用 A 规则挑参数、用 B 规则报指标」，参数选择本身就不可归因。
    `engine_overrides`（缺陷 FW，§70.99）同理：训练网格段与测试段都透传，
    否则「用 A 口径挑参数、用 B 口径报指标」会比不传更糟。
    """
    from .engine import run_backtest

    passthrough = engine_passthrough(engine_overrides)
    folds = split_windows(start, end, n_folds)
    rows: list[dict] = []
    hist: list[dict] = []
    for i, (tws, twe) in enumerate(folds):
        train_end = _train_prefix(folds, i, start)
        params = {"top_n": int(top_n_list[0]), "freq": str(freq_list[0])}
        train_sharpe = np.nan
        if i > 0 and train_end >= start:
            best: tuple[tuple, float] | None = None
            for tn in top_n_list:
                for fr in freq_list:
                    tres = run_backtest(
                        panel, codes, factor, ascending, start, train_end,
                        capital, top_n=int(tn), freq=str(fr),
                        warmup_days=warmup_days, amount_q=amount_q,
                        affordable=affordable,
                        buffer_ratio=buffer_ratio,
                        no_trade_band=no_trade_band,
                        **passthrough,
                    )
                    sharpe = float(tres["metrics"].get("夏普", np.nan))
                    if not np.isfinite(sharpe):
                        sharpe = -np.inf
                    if best is None or sharpe > best[1]:
                        best = ((int(tn), str(fr)), sharpe)
            if best is not None:
                params = {"top_n": best[0][0], "freq": best[0][1]}
                train_sharpe = best[1]
        res = run_backtest(
            panel, codes, factor, ascending, tws, twe, capital,
            top_n=params["top_n"], freq=params["freq"],
            warmup_days=warmup_days, amount_q=amount_q, affordable=affordable,
            buffer_ratio=buffer_ratio, no_trade_band=no_trade_band,
            **passthrough,
        )
        row = _metrics_row(i + 1, tws, twe, res)
        row.update({
            "train_start": start,
            "train_end": train_end,
            "chosen_top_n": params["top_n"],
            "chosen_freq": params["freq"],
            "trained": i > 0,
        })
        rows.append(row)
        hist.append({
            "fold": i + 1,
            "train_start": start,
            "train_end": train_end,
            "test_start": tws,
            "test_end": twe,
            "chosen_top_n": params["top_n"],
            "chosen_freq": params["freq"],
            "train_sharpe": train_sharpe,
        })
    windows = pd.DataFrame(rows)
    summary = pd.DataFrame([_rolling_summary(windows)])
    return windows, summary, pd.DataFrame(hist)


def rolling_train_test_event(
    panel: pd.DataFrame,
    codes: list[str],
    start: str,
    end: str,
    capital: float,
    short_list: list[int] | tuple[int, ...] = (3, 5),
    long_list: list[int] | tuple[int, ...] = (10, 20),
    n_folds: int = 4,
    top_n: int = 3,
    max_weight: float = 0.5,
    warmup_days: int = 400,
    limit_flags: bool = True,
    amount_q: float = trading_config.AMOUNT_Q,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """滚动训练-测试（双均线金叉事件策略）。

    每个测试窗口之前，在 [start, 窗口前一天] 上跑 golden_cross_sweep
    选择 short/long（按跨训练窗均值夏普），再用所选参数跑当前测试窗口。
    """
    folds = split_windows(start, end, n_folds)
    rows: list[dict] = []
    hist: list[dict] = []
    for i, (tws, twe) in enumerate(folds):
        train_end = _train_prefix(folds, i, start)
        params = (5, 20)
        train_sharpe = np.nan
        if i > 0 and train_end >= start:
            s, _, _ = golden_cross_sweep(
                panel, codes, start, train_end, capital,
                short_list=list(short_list), long_list=list(long_list),
                n_folds=min(2, max(1, n_folds)), top_n=top_n,
                max_weight=max_weight, warmup_days=warmup_days,
                limit_flags=limit_flags, amount_q=amount_q,
            )
            if len(s):
                best = s.iloc[0]
                params = (int(best["short"]), int(best["long"]))
                train_sharpe = float(best["mean_sharpe"])
        strategy_cls = make_golden_cross(params[0], params[1], top_n=top_n,
                                         max_weight=max_weight)
        res = run_event_backtest(
            panel, codes, strategy_cls, tws, twe, capital,
            warmup_days=warmup_days, limit_flags=limit_flags, amount_q=amount_q,
        )
        row = _metrics_row(i + 1, tws, twe, res)
        row.update({
            "train_start": start,
            "train_end": train_end,
            "chosen_short": params[0],
            "chosen_long": params[1],
            "trained": i > 0,
        })
        rows.append(row)
        hist.append({
            "fold": i + 1,
            "train_start": start,
            "train_end": train_end,
            "test_start": tws,
            "test_end": twe,
            "chosen_short": params[0],
            "chosen_long": params[1],
            "train_sharpe": train_sharpe,
        })
    windows = pd.DataFrame(rows)
    summary = pd.DataFrame([_rolling_summary(windows)])
    return windows, summary, pd.DataFrame(hist)


def _aggregate(windows: pd.DataFrame, params: dict) -> dict:
    """单组参数跨折汇总。

    三处母体修正在此收口（缺陷 NQ，§70.256）：`mean_total` / `mean_sharpe` /
    `mean_mdd` 只在**有读数的折**上取，`std_total` / `std_sharpe` 单折回落
    `None`（修前写 `0.0`＝"完全稳定"），`win_rate` 只除以**可裁决折**（修前把
    没测到的 NaN 与平盘折都记成亏损）。`n_*_measured` / `partial_measure` 随行
    下发，保证「均值夏普 1.5」这句话能被追问「它是在几折上算的」。
    """
    mean_total, median_total, std_total, n_total = _col_stat(windows, "total")
    mean_sharpe, median_sharpe, std_sharpe, n_sharpe = _col_stat(windows, "sharpe")
    mean_mdd, _, _, _ = _col_stat(windows, "mdd")
    totals = _measured(windows, "total")
    n_windows = int(len(windows))
    return {
        **params,
        "n_windows": n_windows,
        "mean_total": mean_total,
        "median_total": median_total,
        "std_total": std_total,
        "mean_sharpe": mean_sharpe,
        "median_sharpe": median_sharpe,
        "std_sharpe": std_sharpe,
        "mean_mdd": mean_mdd,
        "worst_total": float(totals.min()) if len(totals) else None,
        "best_total": float(totals.max()) if len(totals) else None,
        **_outcome_counts(windows),
        "n_total_measured": n_total,
        "n_sharpe_measured": n_sharpe,
        "partial_measure": bool(n_total < n_windows or n_sharpe < n_windows),
        # 缺陷 HP（§70.141）：参数网格汇总也带成本与换手，否则「均值夏普」高
        # 到底是赚来的还是「不交易」来的，在这一页看不出来（纪律 139）。
        "mean_fee_annual_pct": _mean_col(windows, "fee_annual_pct"),
        "mean_turnover_annual": _mean_col(windows, "turnover_annual"),
        "cost_available": bool("cost_available" in windows
                              and windows["cost_available"].any()),
    }


def golden_cross_sweep(
    panel: pd.DataFrame,
    codes: list[str],
    start: str,
    end: str,
    capital: float,
    short_list: list[int],
    long_list: list[int],
    n_folds: int = 4,
    top_n: int = 3,
    max_weight: float = 0.5,
    warmup_days: int = 400,
    limit_flags: bool = True,
    amount_q: float = trading_config.AMOUNT_Q,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """双均线金叉参数网格 walk-forward 扫描。

    返回 (summary, heatmap, windows)：
    - summary：每个参数组合的跨窗口汇总指标，**先按读数覆盖度（`partial_measure`
      升序）再按 `mean_sharpe` 降序**——缺陷 NQ（§70.256）：修前只按 `mean_sharpe`
      排，而每个组合的均值可以来自**不同数量的折**，于是「只在 1 折上测到」的参数
      能凭一次好读数排到「4 折都测到」的组合前面（纪律 285 同族：单点估计不配排序）。
    - heatmap：short x long 的均值夏普透视表
    - windows：逐参数逐窗口明细
    """
    summaries: list[dict] = []
    windows_list: list[pd.DataFrame] = []
    for s in short_list:
        for l in long_list:
            if s >= l:
                continue
            fac = make_golden_cross(s, l, top_n=top_n, max_weight=max_weight)
            wf = walk_forward_event(
                panel, codes, fac, start, end, capital,
                n_folds=n_folds, warmup_days=warmup_days,
                limit_flags=limit_flags, amount_q=amount_q,
            )
            wf.insert(0, "short", s)
            wf.insert(1, "long", l)
            windows_list.append(wf)
            summaries.append(_aggregate(wf, {"short": s, "long": l}))

    windows = pd.concat(windows_list, ignore_index=True) if windows_list else \
        pd.DataFrame(columns=["short", "long", "fold", "start", "end", "n_days",
                              "total", "annual", "sharpe", "mdd", "calmar",
                              "win_rate", "end_nav", "fee_annual_pct",
                              "turnover_annual", "turnover_available",
                              "cost_available"])
    # 空网格（无 short<long 组合）时不要 sort_values——空 DataFrame 没有
    # `mean_sharpe` 列，会抛 KeyError（缺陷 HP 顺带修的边界）
    summary = pd.DataFrame(summaries)
    if len(summary):
        summary = summary.sort_values(
            ["partial_measure", "mean_sharpe", "mean_total"],
            ascending=[True, False, False],
            na_position="last",
        ).reset_index(drop=True)
    heatmap = (summary.pivot_table(index="short", columns="long",
                                   values="mean_sharpe")
               if len(summary) else pd.DataFrame())
    return summary, heatmap, windows
