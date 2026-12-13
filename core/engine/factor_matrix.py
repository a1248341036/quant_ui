"""阶段 2 因子矩阵：财务帧、因子构建、pred 注入、composite 与中性化。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .factors import (
    build_factor_frames,
    _inject_pred_factor,
    _ensure_ma_cross_factor,
    build_composite_factor,
    matrix_coverage,
    _warn_score_coverage,
)
from ..industry import lookup_industry
from ..screener import screen_factors, ScreenerConfig


# `risk_neutral` 的「风格」一侧共 7 维（`core/risk_model.build_exposures`）：
# liquidity/momentum/volatility/turnover 来自价格，value/quality/growth 只来自财务帧。
RISK_STYLE_FINANCIAL_KEYS = ("pb", "roe", "rev_yoy")
RISK_STYLE_PRICE_KEYS = ("liquidity", "momentum", "volatility", "turnover")


def _warn_missing_risk_styles(factors: dict) -> list[str]:
    """`risk_neutral` 缺财务风格时打一行可见告警，返回缺失的因子名（缺陷 OG）。"""
    missing = [n for n in RISK_STYLE_FINANCIAL_KEYS if n not in factors]
    if not missing:
        return []
    from ..financial import financial_unavailable_reason
    print(f"警告: risk_neutral 要求「风格+行业」中性化，但 {','.join(missing)} 不可用"
          f"（{financial_unavailable_reason() or '财务帧未构建'}）⇒ 本次只按 "
          f"{'/'.join(RISK_STYLE_PRICE_KEYS)} {len(RISK_STYLE_PRICE_KEYS)} 个风格中性化，"
          f"value/quality/growth 三项没有生效（缺陷 OG）", file=sys.stderr)
    return missing


def _build_factor_matrix(cfg, prep: dict) -> dict:
    """阶段 2 因子矩阵:财务帧、因子构建、pred 注入、composite 与中性化。"""
    close = prep["close"]
    am20 = prep["am20"]
    turn20 = prep["turn20"]
    volume_w = prep["volume_w"]
    cal = prep["cal"]
    codes_used = prep["codes_used"]
    profile = prep["profile"]
    # 后复权因子矩阵（prepare 与 corp_ratio_mat 同源导出）；面板没有 adjfactor 时为
    # None ⇒ 前瞻收益退回原始价，与 2026-12-06 之前读数可比（缺陷 EU / §70.72）。
    # prepare 已经就「有没有 adjfactor」打过一次可见告警，这里不再重复。
    adjf = prep.get("adjfactor")
    factor = cfg.factor
    factor_weights = cfg.factor_weights
    factor_directions = cfg.factor_directions
    external_scores = cfg.external_scores
    analyze = cfg.analyze
    industry_map = cfg.industry_map
    risk_neutral = cfg.risk_neutral
    industry_neutral = cfg.industry_neutral
    factor_builder = cfg.factor_builder
    use_financial = cfg.use_financial

    from ..financial import FINANCIAL_FACTORS, load_financial_frames_or_warn
    need_financial = use_financial or factor in FINANCIAL_FACTORS
    if factor_weights:
        need_financial = need_financial or any(
            n in FINANCIAL_FACTORS for n in factor_weights)
    # 缺陷 OG（§1.34）：修前这里是 `try: ... except Exception: financial_frames = None`，
    # 一处没有日志的吞异常——财务表缺/读不动与「本次本来不要财务因子」在下游完全同形。
    # 现在走 `load_financial_frames_or_warn`：降级照样降级，但 stderr 必须有一行说清
    # 「哪几个因子没进来 + 为什么」（纪律 427）。
    financial_frames: dict = {}
    if need_financial:
        financial_frames = load_financial_frames_or_warn(
            codes_used, cal, close,
            purpose=f"回测因子矩阵（factor={factor}）")

    _asset_type = profile.asset_type

    def _default_builder(c: pd.DataFrame, a: pd.DataFrame, t: pd.DataFrame):
        # 价格派生因子统一在 `close × adjfactor` 坐标上算（缺陷 EV）；
        # adjf 为 None 时与旧口径逐位相同。
        return build_factor_frames(c, a, t, financial=financial_frames,
                                   asset_type=_asset_type, volume=volume_w,
                                   adjfactor=adjf)

    builder = factor_builder or _default_builder
    # 缺陷 KA（§1.14）：`factor="pred"` 且没有任何「要多个因子帧」的消费者时，
    # 技术因子帧（20 余个 rolling/max/std）算完就地丢掉——引擎只取 `factors[factor]`
    # 一格，而 pred 由 `_inject_pred_factor` 从外部分数注入。实测 4 个月×4,983 列
    # 面板上这块占 `run_backtest` 的 **53%**（3.03s 里 1.61s，profile 见 §1.14），
    # 省掉后同臂净值逐位相同（`tests/test_engine_factor_frames_lazy.py`）。
    # 触发条件必须穷举「真的会读其它帧」的四条支路：
    #   ① `factor_weights`  → `build_composite_factor` 要按名字取多个帧；
    #   ② `use_screener`    → 默认 screener_factor_names = 全部帧；
    #   ③ `risk_neutral`    → `build_exposures` 读 mom20/vol20/pb/roe/rev_yoy；
    #   ④ 自定义 `factor_builder` → 行为未知，照旧全量构建。
    # 命中时只注入 pred，`factors` 里没有的键一律走调用处的 `.get(...)` 回落。
    lazy_pred_only = (
        factor_builder is None
        and not factor_weights
        and not prep.get("use_screener", False)
        and not risk_neutral
        and factor == "pred"
    )
    factors = {} if lazy_pred_only else builder(close, am20, turn20)
    # 缺陷 HG（§70.159）：pred 覆盖画像随读数走——`used=False` 表示本次读数没有用
    # pred，与「用了但全覆盖」可区分（纪律 134）。
    pred_cov: dict = {"used": False}
    _inject_pred_factor(factors, close, factor, factor_weights, external_scores,
                        coverage_out=pred_cov,
                        reading_start=prep.get("start_ts"))
    _ensure_ma_cross_factor(factors, close, factor, adjfactor=adjf)
    if factor_weights:
        # 缺陷 JL（§1.44）：参数化双均线 `ma_cross{fast}_{slow}` 只补 `factor` 自己不够——
        # 组合路径的每个权重名此前无人补齐（`build_composite_factor` 不做这件事），而前置
        # 校验 `_validate_composite_for_universe` 对未收录名是 `continue`（放行，注释写着
        # 「引擎负责兼容动态因子」）⇒ API 传 `ma_cross10_120` 能过校验，到引擎抛
        # 「未知因子: ma_cross10_120」。这里对权重名逐个补齐，与单因子路径同口径。
        for _w_name in factor_weights:
            _ensure_ma_cross_factor(factors, close, _w_name, adjfactor=adjf)
        # 多因子自由组合：权重合成后的得分矩阵。
        # 复用上面已经建好的帧：修前把 `builder` 传下去，`build_composite_factor` 内部
        # 又整份重算一遍（缺陷 JL 第二处，实测 750d×400 白算 165 ms、1500d×800 白算 537 ms，
        # 占组合路径该段 82~85%）。返回浅拷贝，避免下游 `factors.update(extra_factors)`
        # 改到这里的帧字典。
        combo = build_composite_factor(
            close, am20, turn20, factor_weights, factor_directions,
            factor_builder=lambda c, a, t: dict(factors),
            extra_factors={"pred": factors["pred"]} if "pred" in factors else None,
        )
        fmat = combo.values
        quality = None
        if analyze:
            from ..performance import factor_quality
            quality = factor_quality(combo, close, horizon=20, groups=5, min_n=10,
                                     adjfactor=adjf)
    else:
        if factor not in factors:
            # 缺陷 OG（§1.34）：财务因子取不到时这里原本抛裸 `KeyError: 'ep'`，
            # 页面/日志里看不出是「财务表缺」还是「因子名写错」。把真因写进异常。
            from ..financial import missing_factor_message
            raise ValueError(missing_factor_message(factor))
        fmat = factors[factor].values
        quality = None
        if analyze:
            from ..performance import factor_quality
            quality = factor_quality(factors[factor], close, horizon=20, groups=5,
                                     min_n=10, adjfactor=adjf)

    use_screener = prep.get("use_screener", False)

    # Screener 模式：保留全部因子帧供信号日动态评分
    if use_screener:
        screener_cfg = ScreenerConfig(
            lookback=prep.get("screener_lookback", 10),
            min_ic=prep.get("screener_min_ic", 0.02),
            max_corr=prep.get("screener_max_corr", 0.7),
        )
        # 筛选要参与 Screener 的因子（用户可指定子集，否则取 factor_weights 的键）
        screener_factor_names = prep.get("screener_factors") or list(factors.keys())
        screener_frames = {n: factors[n] for n in screener_factor_names
                           if n in factors and n != "composite"}
        signal_indices = prep.get("signal_indices", [])
        close_df = prep["close"]
        high_df = prep.get("high")
        low_df = prep.get("low")
        # 用等权均值近似指数
        index_close_s = close_df.mean(axis=1)
        index_high_s = high_df.mean(axis=1) if high_df is not None else None
        index_low_s = low_df.mean(axis=1) if low_df is not None else None

        # 逐信号日算 Screener → 动态权重 → 合成得分
        combo_arr = np.full_like(close_df.values, np.nan)
        screener_log: list[dict] = []
        for sig_i in signal_indices:
            result = screen_factors(
                screener_frames, close_df, sig_i, screener_cfg,
                index_close=index_close_s,
                index_high=index_high_s,
                index_low=index_low_s,
                all_dates=close_df.index,
                adjfactor=adjf,
            )
            if not result.weights:
                # 没有因子通过，该信号日得分全 NaN（选不出股 → 空仓）
                screener_log.append({
                    "date": str(result.signal_date.date()),
                    "regime": result.regime_label,
                    "regime_measured": result.regime_measured,
                    "selected": [],
                    "rejected": dict(list(result.rejected.items())[:5]),
                    "weights": {},
                })
                continue
            # 用动态权重合成该信号日的截面得分
            row = np.zeros(len(codes_used))
            for fname, w in result.weights.items():
                fmat_row = factors[fname].iloc[sig_i].values
                ascending = result.directions.get(fname, False)
                rank = pd.Series(fmat_row).rank(pct=True).values
                if ascending:
                    rank = 1.0 - rank
                row += w * rank
            combo_arr[sig_i] = row
            screener_log.append({
                "date": str(result.signal_date.date()),
                "regime": result.regime_label,
                "regime_measured": result.regime_measured,
                "selected": result.selected,
                "factor_ic": {k: round(v, 4) for k, v in result.factor_ic.items()},
                "weights": {k: round(v, 4) for k, v in result.weights.items()},
                "directions": {k: "买低" if v else "买高"
                               for k, v in result.directions.items()},
                "rejected": dict(list(result.rejected.items())[:5]),
            })

        # 填充非信号日的值（用前一个信号日的得分延持到次日执行）
        fmat_frame = pd.DataFrame(combo_arr, index=close_df.index,
                                  columns=codes_used)
        fmat = fmat_frame.values
        quality = None
        if analyze:
            from ..performance import factor_quality
            quality = factor_quality(fmat_frame, close, horizon=20, groups=5,
                                     min_n=10, adjfactor=adjf)
        # 缺陷 JA（§70.161）：最终分数矩阵的覆盖画像。Screener 支路的 fmat 在
        # 非信号日恒 NaN（得分只写在信号日行上），所以这里量它与主支路同义。
        score_cov = matrix_coverage(fmat, index=close_df.index,
                                    reading_start=prep.get("start_ts"))
        score_cov["used"] = True
        _warn_score_coverage(score_cov, "screener")
        return {
            "fmat": fmat,
            "quality": quality,
            "_X_risk": None,
            "_risk_names": [],
            "screener_log": screener_log,
            "pred_coverage": pred_cov,
            "score_coverage": score_cov,
        }

    if factor_weights:
        factor = "composite"

    _X_risk: np.ndarray | None = None
    _risk_names: list[str] = []
    if risk_neutral and industry_map:
        # 缺陷 OG（§1.34）第二半：`risk_neutral` 的「风格」一侧有 7 个维度，其中
        # value/quality/growth 三项**只来自财务帧**。财务表不可用时 `factors` 里没有
        # pb/roe/rev_yoy，`build_exposures` 收 None 静默跳过 ⇒ 实际只按 4 个风格中性化，
        # 而结果里没有任何一处能看出「少中性化了三项」。与 industry_neutral 分支的
        # 处理对齐（那里缺行业会告警），降级必须可见。
        _warn_missing_risk_styles(factors)
        from ..risk_model import (build_exposures, neutralize)
        _X_risk, _risk_names = build_exposures(
            close.values, am20.values, turn20.values,
            mom20=factors.get("mom20").values if "mom20" in factors else None,
            vol20=factors.get("vol20").values if "vol20" in factors else None,
            pb=factors.get("pb").values if "pb" in factors else None,
            roe=factors.get("roe").values if "roe" in factors else None,
            growth=factors.get("rev_yoy").values if "rev_yoy" in factors else None,
            industry_map=industry_map, codes=codes_used,
        )
        fmat = neutralize(np.array(fmat, dtype=float, copy=True), _X_risk)
        fmat_frame = pd.DataFrame(fmat, index=close.index, columns=codes_used)
        if analyze:
            from ..performance import factor_quality
            quality = factor_quality(fmat_frame, close, horizon=20, groups=5,
                                     min_n=10, adjfactor=adjf)
    elif industry_neutral and industry_map:
        # 键空间容忍全码/6 位（缺陷 FE）。查不到行业的票**不参与组内去均值**：
        # 修前它们全落进 `"?"` 一个桶（调用方字典命中率 0.0% 时就是全池），
        # 于是「行业中性化」静默退化成「市场中性化」——看起来做了中性化、
        # 实际上换掉的是另一个因子。降级必须可见。
        ind_arr = np.array([lookup_industry(industry_map, c) for c in codes_used],
                           dtype=object)
        known = np.array([v is not None for v in ind_arr])
        if not known.all():
            print(f"警告: {int((~known).sum())}/{len(known)} 只票查不到行业，"
                  f"industry_neutral 对这些票不生效（缺陷 FE）", file=sys.stderr)
        raw_fmat = np.array(fmat, dtype=float, copy=True)
        for ind in {v for v in ind_arr if v is not None}:
            mask = ind_arr == ind
            if mask.sum() == 0:
                continue
            sub = raw_fmat[:, mask]
            valid_cnt = np.sum(~np.isnan(sub), axis=1, keepdims=True)
            valid_sum = np.nansum(np.where(np.isnan(sub), 0.0, sub), axis=1, keepdims=True)
            row_means = np.divide(valid_sum, valid_cnt,
                                  out=np.full_like(valid_sum, np.nan),
                                  where=valid_cnt > 0)
            raw_fmat[:, mask] = sub - row_means
        fmat = raw_fmat

    # 选股池剔除 ST（缺陷 GG，§70.109）。单一落点：所有支路（单因子 / 多因子
    # 自由组合 / risk_neutral / industry_neutral）都在上面把 fmat 装配完，这里
    # 一次性把 ST 单元格置 NaN —— 引擎的选股只认「有限分数」，NaN 即不可选，
    # 与生产链路 `scripts/predict_ml_composite.py::_apply_st_mask` 同语义
    # （那份实现也是把 score 置 NaN，不是打标记）。
    #
    # 为什么要这个开关：引擎此前只用 `is_st` 判涨跌停幅度（5%），**选股从不
    # 排除 ST**，而生产名单恒剔 ST ⇒ 回测页/门禁的净值里含实盘买不到的名字。
    # 四窗同分数 A/B 超额 −29.19/−12.22/−18.13/−13.86 pp（4/4 同号，最长窗
    # HAC t=−2.49）——这不是小偏差，是「读数的主语错了」。
    if getattr(cfg, "exclude_st", False):
        st = prep.get("st_mask")
        if st is None:
            print("警告: exclude_st=True 但拿不到 ST 标记（面板无 is_st 且 CNE "
                  "trading_status 不可用）⇒ 选股池仍含 ST，读数与生产名单不同源"
                  "（缺陷 GG）", file=sys.stderr)
        else:
            st_arr = st.reindex(index=close.index, columns=codes_used)
            blocked = np.asarray(st_arr.fillna(False).to_numpy(), dtype=bool)
            fmat = np.where(blocked, np.nan, np.array(fmat, dtype=float, copy=True))

    # 选股池价格上界（缺陷 HS，§70.143）。与上面 `exclude_st` 同一形态、同一落点：
    # 所有支路把 fmat 装配完之后一次性置 NaN，与生产链路
    # `scripts/predict_ml_composite.py::_apply_low_price_floor` 同语义
    # （那份实现是 `blocked = close > floor` 后 `dropna`，等价于把高分格置 NaN）。
    #
    # 为什么要这个开关：生产推分的股票池**只留当日 close ≤ 10 元的票**，而门禁/回测
    # 此前没有任何价格约束 ⇒ 门禁读数的「主语」不是实盘能买的那个组合。量级：
    # raw top10 中 97.8% 的行被该掩码剔掉，530 个共同交易日 top10 名单重合度中位 0.000
    # （0/530 天完全一致），池子 raw 5543 只 / pred 1680 只。三窗同分数 A/B 超额差
    # −38.04/−5.59/−5.87 pp（低价池更高，|t| 0.33~0.93 判不动 ⇒ 只是「不是同一个组合」）。
    #
    # 价格用**原始 close**（不是 `close × adjfactor`）：实盘的「10 元」是成交价口径，
    # 推分链路读的也是原始 `close`，这里必须同源（纪律 138：单位是读数的一部分）。
    _pc = getattr(cfg, "price_ceiling", 0.0)
    price_ceiling = float(_pc if _pc is not None else 0.0)
    if price_ceiling > 0.0:
        px = close.reindex(index=close.index, columns=codes_used)
        if px.isna().all().all():
            print(f"警告: price_ceiling={price_ceiling:g} 但 close 与选股列无交集 ⇒ "
                  f"价格上界不生效（缺陷 HS）", file=sys.stderr)
        else:
            too_pricey = np.asarray(px.to_numpy(dtype=float) > price_ceiling,
                                    dtype=bool)
            fmat = np.where(too_pricey, np.nan, np.array(fmat, dtype=float, copy=True))

    # 缺陷 JA（§70.161）：最终分数矩阵的覆盖画像——**所有**支路（单因子 / 多因子 /
    # 中性化 / ST / 价格上界）在上面都把 fmat 装配完、掩码落完之后，这里量一次。
    # 与 `pred_coverage` 分两层：素材有分数 ≠ 最终矩阵有分数（长窗口因子在窗口开头
    # 必然全空，而它根本不经过 pred 那条路）。
    score_cov = matrix_coverage(fmat, index=close.index,
                                reading_start=prep.get("start_ts"))
    score_cov["used"] = True
    _warn_score_coverage(score_cov, str(factor))

    return {
        "fmat": fmat,
        "quality": quality,
        "_X_risk": _X_risk,
        "_risk_names": _risk_names,
        "screener_log": [],
        "pred_coverage": pred_cov,
        "score_coverage": score_cov,
        # 可观测性（纪律 234：省掉的成本要能随读数看见）：本次是否跳过了技术
        # 因子帧构建 ⇒ `False` 表示这次读数只用了 pred 一格分数矩阵。
        "factor_frames_built": not lazy_pred_only,
    }
