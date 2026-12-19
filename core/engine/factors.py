"""因子构建函数。"""
from __future__ import annotations

import sys
from collections.abc import Callable

import numpy as np
import pandas as pd

# pred 分数在回测窗口内的「有分数交易日占比」下限。低于它说明分数文件与
# 回测窗口基本不重叠（典型成因：生产 pred_demo.parquet 被单日预测覆盖成
# 只剩几天），此时组合几乎从不交易、净值恒 1.0，而指标仍照常输出
# （年化 0%、超额 −28%），读起来像「策略大幅跑输」而不是「没有信号」。
PRED_MIN_DAY_COVERAGE = 0.5

# 缺陷 HG（§70.159）：占比够 ≠ 两端对齐。`pred_demo.parquet` 实测覆盖
# 2024-07-01~2026-11-27，而「3 年窗」2023-05-01~2026-06-30 的有分数日占比是
# 484/765 = **63.3%**（过 50% 线 ⇒ 一条告警都不打），缺口全部在**前 281 个交易日**
# （约 1.15 年）——那段组合从不建仓、净值是一条平线，指标却与真实交易期混在一起
# 按整窗年化。同理推分停在旧日期（pred 右端早于面板右端）会让**最后几天**冻结在
# 旧持仓上，而这几天正是「本周名单」被读的那几天。⇒ 两端各自单独设线：
# 允许 5 个交易日（放假/停牌级），超过就点名告警并把覆盖写进读数。
PRED_MAX_HEAD_GAP_DAYS = 5
PRED_MAX_TAIL_GAP_DAYS = 5

# 缺陷 JA（§70.161）：同一套守卫此前只装在 **pred 素材**这一条路上，而「最终分数
# 矩阵」在**任何**因子路径上都会整段为空——因子的滚动窗口比 `warmup_days` 长时
# （`ma_cross10_500` 要 500 个交易日、预热 250），读数窗口开头就有一大段全 NaN，
# 引擎把 NaN 读作「不可选」⇒ 不建仓、净值平线。实测 2023-05~2026-06：
# 有分数日占比 **56.3%**、头缺口 **334 个交易日**、零成交日 335 天，
# **一条告警都不打**；同一时段的短窗口因子（`mom20`）是 100% / 0 天。
# ⇒ 占比、两端缺口这三把尺子在「落点层」必须再量一次：素材有分数不等于最终矩阵
# 有分数（枚举口径与掩码都在素材之后才作用）。
SCORE_MIN_DAY_COVERAGE = 0.5
SCORE_MAX_HEAD_GAP_DAYS = 5
SCORE_MAX_TAIL_GAP_DAYS = 5


def matrix_coverage(mat, index=None, reading_start=None) -> dict:
    """分数矩阵相对读数窗口的覆盖画像（含两端缺口）。

    一份实现两处共用（纪律 185：同一标识符两端归一必须共用函数）：
    `pred_coverage` 量的是 pred **素材**，`score_coverage` 量的是**最终分数矩阵**
    （所有枚举/掩码落完之后）。两者返回的键完全一致，可以直接对读。

    `mat`：DataFrame，或 ndarray + `index`（引擎内部 fmat 是裸 ndarray）。
    `reading_start`：读数起点（预热段之后的第一个净值日）。给了就只量**会被读数
    用到的那一段**——预热段缺分数无害，把它算进缺口会让「窗口内缺 281 天」被写成
    「缺 446 天」，两段混在一起（纪律 161：同一窗口）。

    返回（落进 `result["score_coverage"]` / `result["pred_coverage"]`）：
      `window_start` / `window_end` 量覆盖用的首末交易日
      `covered_days` / `total_days` / `ratio` 有分数的交易日个数与占比
      `first_covered` / `last_covered` 首末有分数日（全 NaN 时为 None）
      `head_gap_days` / `tail_gap_days` 窗口首/末到首个/末个有分数日之间的交易日数
      `warmup_excluded_days` 因早于 `reading_start` 而未计入的交易日数

    「有分数」= 该行**至少一个**有限值。`inf` 不算：引擎的选择器只认有限值
    （`np.isfinite`），`inf` 排出来的名次是垃圾（§70.55 的 `open=0` 事故）。
    """
    if isinstance(mat, pd.DataFrame):
        idx = mat.index
        arr = np.asarray(mat.to_numpy(), dtype=float)
    else:
        arr = np.asarray(mat, dtype=float)
        if index is None:
            raise ValueError("matrix_coverage 收到 ndarray 时必须同时给 index")
        idx = pd.DatetimeIndex(index)
    if len(idx) != arr.shape[0]:
        raise ValueError(
            f"matrix_coverage 行列不对齐：index {len(idx)} 行 vs 矩阵 {arr.shape[0]} 行")
    warmup_excluded = 0
    if reading_start is not None and len(idx):
        mask = np.asarray(idx >= pd.Timestamp(reading_start), dtype=bool)
        if not mask.all():
            warmup_excluded = int((~mask).sum())
            idx = idx[mask]
            arr = arr[mask]
    total = int(len(idx))
    has = np.isfinite(arr).any(axis=1) if total else np.zeros(0, dtype=bool)
    covered = int(has.sum()) if total else 0
    out = {
        "window_start": None if not total else idx[0],
        "window_end": None if not total else idx[-1],
        "covered_days": covered,
        "total_days": total,
        "ratio": (covered / total) if total else 0.0,
        "first_covered": None,
        "last_covered": None,
        "head_gap_days": total,
        "tail_gap_days": total,
        "warmup_excluded_days": warmup_excluded,
    }
    if not covered:
        return out
    good = idx[has]
    out["first_covered"] = good[0]
    out["last_covered"] = good[-1]
    # 缺口按**交易日**数，不按日历天：年化与 SE 都按交易日算（纪律 BB）。
    out["head_gap_days"] = int((idx < good[0]).sum())
    out["tail_gap_days"] = int((idx > good[-1]).sum())
    return out


def pred_coverage(pred: pd.DataFrame, reading_start=None) -> dict:
    """pred 分数矩阵的覆盖画像（`matrix_coverage` 的 DataFrame 入口，旧名保留）。"""
    return matrix_coverage(pred, reading_start=reading_start)


def _compute_atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
                 period: int = 14) -> pd.DataFrame:
    """Average True Range（简化滚动均值版），与 high 同索引/列。"""
    tr = pd.DataFrame(
        np.maximum.reduce([(high - low).values,
                           (high - close.shift()).abs().values,
                           (low - close.shift()).abs().values]),
        index=high.index, columns=high.columns)
    return tr.rolling(period).mean()


def _compute_adx(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame,
                 period: int = 14) -> pd.DataFrame:
    """Wilder 平均趋向指标（简化滚动均值版），返回与 close 同索引/列的 ADX 矩阵。"""
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    atr = _compute_atr(high, low, close, period)
    plus_dm_df = pd.DataFrame(plus_dm, index=high.index, columns=high.columns)
    minus_dm_df = pd.DataFrame(minus_dm, index=high.index, columns=high.columns)
    plus_di = 100.0 * (plus_dm_df.rolling(period).mean() / atr)
    minus_di = 100.0 * (minus_dm_df.rolling(period).mean() / atr)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return dx.rolling(period).mean()


def _price_frames(close: pd.DataFrame,
                  adjfactor: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回（原始价, 因子计价价）。

    `close` 是**未复权**原始价（缺陷 EC 定的口径：成交与估值都走原始价，一条记账链），
    但因子定义是**收益率类**运算，拿原始价会把除权除息/送转的 ex-date 跳空读成真实涨跌
    （一次 10 转 10 ⇒ mom20 读出 −50%，缺陷 EV）。所以因子一律在建仓价坐标
    `close × adjfactor` 上算——与 `core.performance.total_return_close` 同一实现，
    不复制算法；没有 adjfactor 时原样返回（qfq 面板/基金净值面板口径不变）。
    """
    if adjfactor is None:
        return close, close
    from ..performance import total_return_close
    return close, total_return_close(close, adjfactor)


def build_factor_frames(close: pd.DataFrame, am20: pd.DataFrame,
                        turn20: pd.DataFrame,
                        financial: dict[str, pd.DataFrame] | None = None,
                        asset_type: str = "stock",
                        volume: pd.DataFrame | None = None,
                        adjfactor: pd.DataFrame | None = None,
                        ) -> dict[str, pd.DataFrame]:
    """构建因子矩阵。

    asset_type 控制因子集：
    - stock/etf：全量因子（量价 + 财务）
    - fund_nav：跳过 turn20/am20（恒 1.0 无区分度），新增净值专属因子

    adjfactor: 后复权因子（水平矩阵，`prepare` 导出）。给了就按 `close × adjfactor`
    算全部价格派生因子，避免除权跳空污染（缺陷 EV / §70.73）；不给则用原始价，
    与 2026-12-06 之前读数可比。
    """
    close, px = _price_frames(close, adjfactor)
    mom20 = px.pct_change(20, fill_method=None)
    mom60 = px.pct_change(60, fill_method=None)
    vol20 = px.pct_change(fill_method=None).rolling(20).std().reindex_like(am20)
    # 双均线交叉：短期均线相对长期均线的乖离率。
    ma_cross5_10 = (px.rolling(5).mean() / px.rolling(10).mean() - 1.0)
    ma_cross5_20 = (px.rolling(5).mean() / px.rolling(20).mean() - 1.0)
    ma_cross10_30 = (px.rolling(10).mean() / px.rolling(30).mean() - 1.0)
    ma_cross20_30 = (px.rolling(20).mean() / px.rolling(30).mean() - 1.0)
    ma_cross20_60 = (px.rolling(20).mean() / px.rolling(60).mean() - 1.0)

    if asset_type == "fund_nav":
        # 基金净值专属因子（纯净值计算，无需额外数据源）
        # 滚动最大回撤（向量化 2D，与逐列 rolling(w, min_periods=1).max() 逐位一致）：
        # 返回负回撤，越接近 0 越稳健，因此选更大值。
        mdd20 = (px / px.rolling(20, min_periods=1).max() - 1.0).reindex_like(am20)
        mdd60 = (px / px.rolling(60, min_periods=1).max() - 1.0).reindex_like(am20)

        # 滚动夏普：收益/波动，选最大
        rets = px.pct_change(fill_method=None)
        sharpe20 = (rets.rolling(20).mean() / rets.rolling(20).std()
                    ).reindex_like(am20)
        sharpe60 = (rets.rolling(60).mean() / rets.rolling(60).std()
                    ).reindex_like(am20)

        # 滚动 Sortino：只用下行波动
        downside = rets.clip(upper=0.0)
        sortino20 = (rets.rolling(20).mean()
                     / downside.rolling(20).std()
                     ).reindex_like(am20)

        # 动量加速度：短期动量 - 长期动量
        mom_accel = mom20 - mom60

        # 净值稳定性：滚动线性拟合 R²（NumPy 滑动视图向量化，实测比逐窗 apply 快 248×、
        # 误差 <= 1.33e-15、NaN 掩码完全一致）。
        _r2_w = 60
        _px_arr = px.to_numpy(dtype=np.float64, copy=False)
        _r2_out = np.full(_px_arr.shape, np.nan, dtype=np.float64)
        if _px_arr.shape[0] >= _r2_w:
            _win = np.lib.stride_tricks.sliding_window_view(_px_arr, _r2_w, axis=0)
            _x = np.arange(_r2_w, dtype=np.float64)
            _xc = _x - _x.mean()
            _x_var = float(np.dot(_xc, _xc))
            _y_mean = _win.mean(axis=-1)
            _yc = _win - _y_mean[..., None]
            _ss_xy = _yc @ _xc
            _ss_yy = np.einsum("...i,...i->...", _yc, _yc)
            with np.errstate(invalid="ignore", divide="ignore"):
                _r2_out[_r2_w - 1:] = np.where(
                    np.isfinite(_ss_yy) & (_ss_yy >= 1e-12),
                    (_ss_xy ** 2) / (_x_var * _ss_yy),
                    np.nan,
                )
        nav_stability = pd.DataFrame(
            _r2_out, index=px.index, columns=px.columns
        ).reindex_like(am20)

        # composite 用低波动 + 低回撤。mdd20 为负数，排名后取反，
        # 使回撤越小（越接近 0）得分越低。
        composite = vol20.rank(axis=1) - mdd20.rank(axis=1)

        frames = {
            "mom20": mom20,
            "mom60": mom60,
            "vol20": vol20,
            "composite": composite,
            "ma_cross5_10": ma_cross5_10,
            "ma_cross5_20": ma_cross5_20,
            "ma_cross10_30": ma_cross10_30,
            "ma_cross20_60": ma_cross20_60,
            "ma_cross20_30": ma_cross20_30,
            "mdd20": mdd20,
            "mdd60": mdd60,
            "sharpe20": sharpe20,
            "sharpe60": sharpe60,
            "sortino20": sortino20,
            "mom_accel": mom_accel,
            "nav_stability": nav_stability,
        }
    else:
        # 股票/ETF：全量因子
        composite = am20.rank(axis=1) + vol20.rank(axis=1)
        # 趋势突破强度：收盘相对前20日最高价的突破幅度，>0 表示创20日新高
        brk20 = px / px.shift(1).rolling(20).max() - 1.0
        frames = {
            "mom20": mom20,
            "mom60": mom60,
            "vol20": vol20,
            "am20": am20,
            "turn20": turn20,
            "composite": composite,
            "ma_cross5_10": ma_cross5_10,
            "ma_cross5_20": ma_cross5_20,
            "ma_cross10_30": ma_cross10_30,
            "ma_cross20_60": ma_cross20_60,
            "ma_cross20_30": ma_cross20_30,
            "brk20": brk20,
        }
        if volume is not None:
            # 放量确认突破：量比 = 当日成交量 / 20日均量。
            # 缩量突破（量比 < 1.5）视为无效信号置 NaN，被有效性过滤剔除。
            vratio = volume / volume.rolling(20, min_periods=15).mean()
            frames["brk20_vol"] = brk20.where(vratio >= 1.5)
        if financial:
            for name, mat in financial.items():
                if name not in frames:
                    frames[name] = mat.reindex(index=close.index,
                                               columns=close.columns)
    return frames


def _warn_pred_coverage(cov: dict) -> None:
    """把覆盖缺口打成可见告警（缺陷 HG：此前只在「基本不重叠」时打一条）。"""
    total = cov["total_days"]
    if not total:
        return
    cov_pct = cov["ratio"]
    if cov["covered_days"] == 0:
        print(
            f"警告: pred 分数在回测窗口 {cov['window_start'].date()}~"
            f"{cov['window_end'].date()} 内**没有任何一天**有分数"
            f"（{total} 个交易日全为 NaN）——本次回测将从不交易、净值恒 1.0，指标无意义。"
            "请先确认 data/stock/pred_demo.parquet 的覆盖区间"
            "（单日 predict 会把它覆盖成只剩几天）。",
            file=sys.stderr)
        return
    first, last = cov["first_covered"], cov["last_covered"]
    if cov_pct < PRED_MIN_DAY_COVERAGE:
        print(
            f"警告: pred 分数只覆盖回测窗口 {cov['covered_days']}/{total} 个交易日"
            f"（{cov_pct:.1%} < {PRED_MIN_DAY_COVERAGE:.0%}，"
            f"有效区间 {first.date()}~{last.date()}）——"
            "其余交易日无信号，组合会退化为「不换仓/不建仓」，读数不可直接当策略表现。",
            file=sys.stderr)
    # 两端缺口单列：占比够高也可能整段没有信号（占 63.3% 但前 1.15 年全空）。
    if cov["head_gap_days"] > PRED_MAX_HEAD_GAP_DAYS:
        print(
            f"警告: pred 分数在窗口开头缺 {cov['head_gap_days']} 个交易日"
            f"（{cov['window_start'].date()} ~ {first.date()} 之前无分数，"
            f"阈值 {PRED_MAX_HEAD_GAP_DAYS}）——这段组合不建仓、净值是平线，"
            f"整窗年化/超额把这段和真实交易期混在一起算。分数文件最早只有 "
            f"{first.date()}，把回测起点改到该日或之后，或补推更早的分数。",
            file=sys.stderr)
    if cov["tail_gap_days"] > PRED_MAX_TAIL_GAP_DAYS:
        print(
            f"警告: pred 分数在窗口末尾缺 {cov['tail_gap_days']} 个交易日"
            f"（{last.date()} 之后到 {cov['window_end'].date()} 无分数，"
            f"阈值 {PRED_MAX_TAIL_GAP_DAYS}）——这段组合冻结在最后一份名单上，"
            "而「最近一周名单」正的就在这几天。请重推 data/stock/pred_demo.parquet。",
            file=sys.stderr)


def _warn_score_coverage(cov: dict, label: str) -> None:
    """最终分数矩阵的覆盖告警（缺陷 JA）。

    `label` = 因子名/模式名，让告警能直接定位到「哪个旋钮设错了」。
    与 `_warn_pred_coverage` 同样的四段结构、各自独立阈值：pred 段说的是
    「素材有没有」，本段说的是「落点有没有」（枚举/掩码/中性化都在素材之后）。
    """
    total = cov["total_days"]
    if not total:
        return
    if cov["covered_days"] == 0:
        print(
            f"警告: 因子 {label} 在读数窗口 {cov['window_start'].date()}~"
            f"{cov['window_end'].date()} 内**没有任何一天**产生有效分数"
            f"（{total} 个交易日全为 NaN）——组合从不交易、净值恒 1.0，指标无意义。"
            "先查两处：①因子窗口是否长于 `warmup_days`（长窗口因子在窗口开头必然全空）；"
            "②可买集合掩码（ST/价格/流动性）是否把整列置空（缺陷 JA）。",
            file=sys.stderr)
        return
    first, last = cov["first_covered"], cov["last_covered"]
    if cov["ratio"] < SCORE_MIN_DAY_COVERAGE:
        print(
            f"警告: 因子 {label} 的分数只覆盖读数窗口 {cov['covered_days']}/{total} "
            f"个交易日（{cov['ratio']:.1%} < {SCORE_MIN_DAY_COVERAGE:.0%}，"
            f"有效区间 {first.date()}~{last.date()}）——其余交易日引擎读作「不可选」，"
            "组合空仓或冻结在旧名单上，读数不可直接当策略表现（缺陷 JA）。",
            file=sys.stderr)
    if cov["head_gap_days"] > SCORE_MAX_HEAD_GAP_DAYS:
        print(
            f"警告: 因子 {label} 的分数在窗口开头缺 {cov['head_gap_days']} 个交易日"
            f"（{cov['window_start'].date()} ~ {first.date()} 之前无有效分数，"
            f"阈值 {SCORE_MAX_HEAD_GAP_DAYS}）——这段不建仓、净值是平线，整窗年化/超额"
            f"把这段和真实交易期混在一起算。把 `warmup_days` 调到 ≥ 因子窗口"
            f"（首次有分行 {first.date()}），或把回测起点改到该日或之后（缺陷 JA）。",
            file=sys.stderr)
    if cov["tail_gap_days"] > SCORE_MAX_TAIL_GAP_DAYS:
        print(
            f"警告: 因子 {label} 的分数在窗口末尾缺 {cov['tail_gap_days']} 个交易日"
            f"（{last.date()} 之后到 {cov['window_end'].date()} 无有效分数，"
            f"阈值 {SCORE_MAX_TAIL_GAP_DAYS}）——这段组合冻结在最后一份名单上，"
            "而「最近一周名单」正的就在这几天（缺陷 JA）。",
            file=sys.stderr)


def _inject_pred_factor(factors: dict, close: pd.DataFrame,
                        factor: str, factor_weights: dict | None,
                        external_scores: pd.DataFrame | None = None,
                        coverage_out: dict | None = None,
                        reading_start=None) -> dict:
    """外部 ML 预测分数因子：读 data/pred_demo.parquet 注入 factors['pred']。

    `coverage_out`（可选，就地写入）：覆盖画像，供 result/页面把「这段有没有信号」
    随读数一起带出去（缺陷 HG）。不传时行为与修前一致，只有 stderr 告警。
    `reading_start`：读数起点，覆盖画像只量这一段（预热段不计缺口，纪律 161）。
    """
    needs_pred = factor == "pred" or (factor_weights and "pred" in factor_weights)
    if not needs_pred:
        if coverage_out is not None:
            # 结构性缺项要显式（纪律 79）：本次读数根本没用 pred。
            coverage_out["used"] = False
        return factors
    if external_scores is not None:
        pred = external_scores.reindex(index=close.index,
                                       columns=close.columns)
    else:
        from ..data import load_pred_scores
        pred = load_pred_scores(close.columns.tolist(), close.index)
    if pred is None:
        raise ValueError(
            "缺少外部预测分数 data/pred_demo.parquet，请先运行 "
            "scripts/qweave_research.py --train-model")
    pred = pred.reindex(index=close.index, columns=close.columns)
    # 覆盖区间守卫：reindex 之后「全 NaN」不会报错，只会让组合从不交易。
    # 缺陷 HG：守卫必须分三段——完全没有 / 总占比太低 / **两端各有缺口**，
    # 并且把画像交给调用方随读数带出去（stderr 告警在页面上看不见）。
    cov = pred_coverage(pred, reading_start=reading_start)
    _warn_pred_coverage(cov)
    if coverage_out is not None:
        coverage_out.update(cov)
        coverage_out["used"] = True
    factors["pred"] = pred
    return factors


def build_composite_factor(
    close: pd.DataFrame,
    am20: pd.DataFrame,
    turn20: pd.DataFrame,
    weights: dict[str, float],
    directions: dict[str, bool] | None = None,
    factor_builder: Callable | None = None,
    extra_factors: dict | None = None,
) -> pd.DataFrame:
    """多因子加权合成：每个因子先做横截面百分位排名（0~1），
    按方向翻转后乘以权重求和，得到组合得分矩阵。

    weights: {因子名: 权重}，权重可正可负（负权重=反向暴露）。
    directions: {因子名: ascending}，True 表示该因子买低（取 1-rank），
    False 表示买高（取 rank）。缺省按 False 处理。
    """
    if not weights:
        raise ValueError("组合至少需要一个因子")
    builder = factor_builder or build_factor_frames
    factors = builder(close, am20, turn20)
    if extra_factors:
        factors.update(extra_factors)
    directions = directions or {}
    total: pd.DataFrame | None = None
    for name, w in weights.items():
        if name not in factors:
            # 缺陷 OG（§1.34）：财务因子缺席时这里原本抛「未知因子: ep」——`ep` 明明在
            # `FINANCIAL_FACTORS` 里注册着，被指错方向的是人（去改因子名）。
            # `missing_factor_message` 会把真因（财务表加载不到）写进同一句里。
            from ..financial import missing_factor_message
            raise ValueError(missing_factor_message(name))
        mat = factors[name]
        rank = mat.rank(axis=1, pct=True)
        if directions.get(name, False):
            rank = 1.0 - rank
        term = w * rank
        total = term if total is None else total.add(term)
    if total is None:
        raise ValueError("组合因子为空")
    return total.reindex_like(close)


def _ensure_ma_cross_factor(factors: dict, close: pd.DataFrame,
                            factor: str,
                            adjfactor: pd.DataFrame | None = None) -> dict:
    """参数化双均线因子 ma_cross{fast}_{slow}（如 10/120）动态补齐。

    与 `build_factor_frames` 同口径：给了 adjfactor 就在 `close × adjfactor` 上算
    （缺陷 EV），否则用原始价。

    名字与参数区间走 `core.factor_registry.parse_ma_cross`（唯一真源）：组合保存
    校验用的是同一个函数，两处对「这个名字能不能算出来」不会给出不同答案。
    """
    if factor in factors:
        return factors
    from ..factor_registry import parse_ma_cross

    parsed = parse_ma_cross(factor)
    if parsed is not None:
        fast, slow = parsed
        _, px = _price_frames(close, adjfactor)
        factors[factor] = (px.rolling(fast).mean()
                           / px.rolling(slow).mean() - 1.0)
    return factors


def _selection_count(candidate_count: int, top_n: int,
                     selection_mode: str = "top_n",
                     selection_pct: float = 0.10,
                     min_positions: int = 1,
                     max_positions: int | None = None) -> int:
    """Resolve a fixed or dynamic number of holdings from today's eligible set."""
    if candidate_count <= 0:
        return 0
    if selection_mode == "top_pct":
        pct = min(max(float(selection_pct), 0.001), 1.0)
        count = int(np.ceil(candidate_count * pct))
    else:
        count = int(top_n)
    count = max(int(min_positions), count)
    if max_positions is not None and int(max_positions) > 0:
        count = min(count, int(max_positions))
    return min(candidate_count, count)
