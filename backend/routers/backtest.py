from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
from typing import Any

from fastapi import APIRouter
from pydantic import Field, field_validator
from backend.validation import StrictRequestModel

from backend import services
from backend.logging_config import error_logger
from backend.logging_decorators import log_function_call, log_backtest_operation
from core import backtest_archive
from core.attribution import brinson_attribution
from core.assets import ETF_PROFILE, STOCK_PROFILE
from core.composites import (FACTOR_OPTIONS, delete_composite,
                             load_composites, save_composite)
from core.data import load_signal_panel
from core.engine import latest_signals, run_backtest
from core.engine.config import BacktestConfig
from core.engine.simulate import VECTOR_DEAD_KNOBS
from core.jsonutil import json_safe
from core import trading_config
from core.event_engine import run_event_backtest
from core.fund_engine import FUND_STOCK_ONLY_CALIBERS, run_fund_backtest
from core.performance import quantstats_html
from core.store import DEFAULT_UNIVERSE as _DEFAULT_UNIVERSE
from core.store import normalize_universe
from core.strategy_pool import resolve_strategy as resolve_pool_strategy
from strategies.registry import STRATEGIES, list_strategies_by_type


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


router = APIRouter()


# ── 引擎旋钮入口的派生式守卫（缺陷 FY / §70.101）────────────────────────────
#
# 修前 `BacktestRequest` 是一份**手挑的 54 字段清单**，而 `BacktestConfig` 有 70 个
# 字段 ⇒ 13 个真实用户旋钮在 API 上**根本没有入口**（`selection_mode` /
# `selection_pct` / `min_positions` / `max_positions` / `weight_mode` /
# `vol_target_*` ×4 / `adjust_corporate_actions` / `bench_basis_cash` /
# `statutory_stamp_duty` / `statutory_fee_split`）。更要紧的是 pydantic 的默认
# `extra="ignore"`：显式传 `weight_mode="score"` **不报错、不落字段、不告警**，
# 静默按 `equal` 跑完 —— 以为自己验的是别的口径，实际跑了默认口径。
#
# `vol_target_*` 那四个尤其刺眼：整个功能在引擎与 `SelectionPolicy` 里都实现了，
# 只有页面/API 表达不出来；`bench_basis_cash` / `statutory_*` 是 2026-12-06 新建的
# **回退口**（配置注释明写「显式传 open/False 复现历史读数」），而页面上传不了。
#
# 现在：请求模型的默认值**直接从引擎 dataclass 取**（下面 `_engine_default`），
# 默认口径因此逐位零影响；`ENGINE_ROUTE_EXCLUDED` 只列「结构上不可能来自 JSON」的
# 字段并写明理由，`tests/test_backtest_router_engine_fields.py` 断言
# 「引擎字段 − 请求字段 == 这份清单」—— 以后给引擎加字段忘了加路由，测试直接红。
_ENGINE_FIELDS = {f.name: f for f in dataclasses.fields(BacktestConfig)}


def _engine_default(name: str):
    """引擎 dataclass 的默认值（请求模型的默认值与引擎同源，避免口径漂移）。"""
    value = _ENGINE_FIELDS[name].default
    if value is dataclasses.MISSING:
        raise KeyError(f"{name} 是必填字段，不能作为请求默认值")
    return value


# 结构上不可能从 JSON 请求体传进来的引擎字段（键 = 字段名，值 = 由谁提供）。
ENGINE_ROUTE_EXCLUDED: dict[str, str] = {
    "panel": "DataFrame，由 _load_panel_for(universe) 物化",
    "codes": "由 services.build_codes(universe, exclude_kechuang) 生成",
    "external_scores": "DataFrame，AlphaAgent 因子模式下 _eval_alpha_factor 求值",
    "factor_builder": "Callable，仅脚本可注入",
    "factor": "由 strategy / alpha_factor_id / composite_weights 三选一解析",
    "ascending": "由策略定义（+ alpha_ascending）决定，不是页面旋钮",
    "factor_weights": "别名：请求字段是 composite_weights",
    "factor_directions": "别名：请求字段是 composite_directions",
    "industry_map": "查表，由 services.get_industry_map() 提供",
    "execution_profile": "按资产类别取 STOCK_PROFILE / ETF_PROFILE / FUND_NAV_PROFILE",
    "screener_factors": "由 composite_weights 的键派生",
    "share_classes": "查表，基金腿由 fund_names 识别 A/C 类",
}


def _resolve_strategy(name: str) -> dict | None:
    """注册表 → 配置池 → 全量池解析；找不到返回 None。"""
    try:
        return resolve_pool_strategy(name)
    except KeyError:
        return None


def _is_etf(universe: str) -> bool:
    return normalize_universe(universe) == "ETF"


def _is_fund(universe: str) -> bool:
    return normalize_universe(universe) == "场外基金"


def _universe_to_asset_type(universe: str) -> str:
    """universe 名称 → 资产类型标识。"""
    n = normalize_universe(universe)
    if n == "ETF":
        return "etf"
    if n == "场外基金":
        return "fund"
    return "stock"


def _validate_strategy_for_universe(name: str, universe: str) -> str | None:
    """返回策略不适用时的错误信息；适用或未知配置时返回 None。"""
    strat = _resolve_strategy(name)
    if strat is None:
        return f"未知策略: {name}"
    asset_type = _universe_to_asset_type(universe)
    allowed = strat.get("types", ["stock", "etf", "fund"])
    if asset_type not in allowed:
        return f"策略「{name}」不适用于「{universe}」（仅 {allowed}）"
    return None


def _validate_composite_for_universe(
    weights: dict[str, float] | None, universe: str,
) -> str | None:
    """校验自定义组合中每个因子是否适用于所选资产类型。"""
    if not weights:
        return None
    asset_type = _universe_to_asset_type(universe)
    options = {item["name"]: item for item in FACTOR_OPTIONS}
    for name in weights:
        if name == "pred" and asset_type != "stock":
            return f"因子「pred」不适用于「{universe}」"
        item = options.get(name)
        if item is None:
            continue  # 引擎负责兼容动态因子/外部 pred 因子
        if asset_type not in item.get("types", ["stock", "etf", "fund"]):
            return f"因子「{name}」不适用于「{universe}」"
    return None


def _calc_start(start: str, warmup_days: int | None) -> str:
    """回测因子计算起点 = start 前移 warmup_days（与引擎口径一致）。"""
    ts = pd.Timestamp(start)
    if warmup_days and warmup_days > 0:
        ts = ts - pd.Timedelta(days=int(warmup_days))
    return ts.date().isoformat()


def _load_panel_for(universe: str, start: str | None = None,
                    end: str | None = None,
                    codes: list[str] | None = None) -> pd.DataFrame:
    data = services.load_data(start=start, end=end, codes=codes,
                              need_panel=not _is_fund(universe),
                              need_heavy=_is_etf(universe) or _is_fund(universe))
    if _is_etf(universe):
        return data["etf_panel"]
    if _is_fund(universe):
        return data["fund_panel"]
    return data["panel"]


def _eval_alpha_factor(factor_id: str, library: str,
                       bt_panel: pd.DataFrame,
                       start: str, end: str) -> pd.DataFrame:
    """从 AlphaAgent 因子库读取 DSL 表达式，在 CNE 面板上求值，
    返回 date×code 的因子得分矩阵（与 bt_panel 对齐）。

    bt_panel: 回测引擎使用的扁平面板（有 date/code 列）。
    返回的 DataFrame 索引为 date，列为 code，值同 _inject_pred_factor 期望。
    """
    from backend.alphaagent_service import get_factor_detail
    from alphaagent.data.adapters.cnequity import load_panel_from_cne
    from alphaagent.dsl import eval_factor
    from alphaagent.dsl.eval import referenced_column_names
    from alphaagent.factor.align import align_series_to_panel

    # 1. 获取 DSL 表达式
    detail = get_factor_detail(factor_id, library=library)
    if "error" in detail:
        raise ValueError(detail["error"])
    expr = detail.get("expr", "")
    if not expr:
        raise ValueError(f"因子 {factor_id} 无 DSL 表达式")

    # 2. 从 CNE 数据湖加载 AlphaAgent 格式面板
    # 按需取列：只物化表达式 `$col` 实际引用的列（系统必需列自动补齐）。
    # 不传 keep_columns = 全量 232 列，回测每跑一次就要为无关列付内存与 IO。
    keep_cols = tuple(referenced_column_names(expr))
    cne_panel = load_panel_from_cne(start=start, end=end, universe_mask=False,
                                    keep_columns=keep_cols or None)
    cne_panel = cne_panel.sort_index()

    # 3. DSL 求值
    raw = eval_factor(expr, cne_panel)
    if not isinstance(raw, pd.Series):
        raise TypeError(f"DSL 求值结果类型异常: {type(raw)!r}")
    values = align_series_to_panel(raw, cne_panel)
    factor_series = pd.Series(values, index=cne_panel.index, name="alpha_factor",
                              dtype="float32")

    # 4. 转为 date×code 矩阵并对齐回测面板（统一转换，见 core.score_matrix）
    bt_dates = pd.DatetimeIndex(sorted(bt_panel["date"].unique()))
    bt_codes = [str(c) for c in bt_panel["code"].unique()]
    from core.score_matrix import scores_to_engine_matrix
    return scores_to_engine_matrix(
        factor_series,
        bt_dates=bt_dates,
        bt_codes=bt_codes,
    )


def _merge_strategy_params(req, strat: dict | None) -> dict:
    """请求参数优先，缺省回落策略定义参数（统一合并规则）。

    替换此前散落的 ``req.x if req.x is not None else strat.get("x")`` 手写分支。
    strat 为 None（组合/DSL 模式）时全部取请求值。
    """
    strat = strat or {}
    out: dict = {}
    out["long_short"] = (req.long_short if req.long_short is not None
                         else strat.get("long_short", False))
    out["short_n"] = (req.short_n if req.short_n is not None
                      else strat.get("short_n"))
    out["short_cost_rate"] = (req.short_cost_rate
                              if req.short_cost_rate is not None
                              else strat.get("short_cost_rate", 0.0))
    out["industry_neutral"] = (req.industry_neutral
                               if req.industry_neutral is not None
                               else strat.get("industry_neutral", False))
    # 行业上限（缺陷 KE / §70.180）：修前**不在**这份合并规则里 —— `/backtest` 只读
    # `req.industry_cap`，`/backtest/compare` 读 `strat.get("industry_cap")`，
    # 而内置策略 `冷门+行业分散` 的定义就是 `industry_cap=1` ⇒ 同一个策略名在两个
    # 入口跑的不是同一条策略（实测 nav 末值 1.50 vs 1.32）。合并规则只许有一份（纪律 66）。
    out["industry_cap"] = (req.industry_cap if req.industry_cap is not None
                           else strat.get("industry_cap"))
    out["adx_filter"] = req.adx_filter
    if out["adx_filter"] is None and strat.get("adx_filter") is not None:
        try:
            out["adx_filter"] = float(strat["adx_filter"])
        except (TypeError, ValueError):
            pass
    out["min_score"] = req.min_score
    if out["min_score"] is None and strat.get("min_score") is not None:
        try:
            out["min_score"] = float(strat["min_score"])
        except (TypeError, ValueError):
            pass
    return out


# 策略表里可以定义、并且**必须进引擎**的旋钮（缺陷 KL / §70.182）。这份清单是
# `_strategy_table_overrides`（扫描页的 `engine_overrides`）的候选集；口径画像那一侧
# （`_strategy_supplied`）不抄清单，它由「请求模型字段 ∩ 策略表定义」结构推导
# （纪律 66/100：两份手写清单必然漏掉第 N+1 个）。
_STRATEGY_TABLE_KNOBS: tuple[str, ...] = (
    "industry_cap", "industry_neutral", "long_short", "short_n", "short_cost_rate",
    "adx_filter", "min_score",
)


def _strategy_table_overrides(req, strat: dict | None) -> dict:
    """策略表补出来的生效旋钮 → `engine_overrides`（缺陷 KL / §70.182）。

    「参数稳健性」分页（`/sweep` 的 factor / rolling）走 `core/walkforward.py`，
    那条路只认 `buffer_ratio` / `no_trade_band` 两个显式形参 + 一个开放透传通道
    `engine_overrides`（缺陷 FW）。而修前**没有人把策略表合并进来**：
    策略表里 `多空动量 20 日` 定义的是 `long_short=True / short_n=3 /
    short_cost_rate=0.086`，扫描页跑它时引擎收到的是默认 `long_short=False`
    ⇒ **同名策略在主回测页是向量化多空支路、在扫描页是纯多头现金支路**
    （实测两折 `annual` −34.5% vs −88.5%、`end_nav` 0.804 vs 0.336）。

    合并规则不在这里重写：一律走 `_merge_strategy_params`（请求 > 策略表），
    本函数只做「把结果塞进透传通道」这一件事。`None` 一律不进通道——引擎的
    `None` 与「没传」语义不同（`industry_cap=None` 是「不设上限」，
    `short_n=None` 是「按名数推」），不能拿来当缺值占位（AGENTS 红线 2）。
    """
    if not strat:
        return {}
    merged = _merge_strategy_params(req, strat)
    # 只放「策略表定义了」或「请求显式给了」的键：合并规则的兜底默认（`long_short=False`
    # 之类）不是口径，塞进通道等于用同一套值覆盖引擎默认，会让 `strategy_overrides`
    # 在每个策略上都浮出无意义的假改写（纪律 118/134）。
    return {
        k: merged[k] for k in _STRATEGY_TABLE_KNOBS
        if merged[k] is not None
        and (getattr(req, k, None) is not None or k in strat)
    }


# 策略表补出来的值在口径画像里的说法（缺陷 KE）。这几个旋钮在请求里可以是 `None`
# （= 没设），此时生效值来自**策略表定义**——画像报 `null` + 引擎跑 `True` 就是
# 「画像与本腿自相矛盾」（`long_short=None` 而 `branch="vector"` 这种组合本身能自证）。
# 统一走 `forced` 通道：`requested=None`、`applied=<策略表值>`，与「本腿按资产类别改写」
# 共用同一个形状，不新造第二格（纪律 100/117）。
_STRATEGY_TABLE_NOTE = "请求未设该旋钮，生效值来自策略表定义"


def _strategy_supplied(req, merged: dict, strat: dict | None) -> dict:
    """`merged` 里**由策略表补上**（请求未设、策略定义里有）的请求字段 → 生效值。

    只认两件事：①字段在请求模型里（否则进不了画像，纪律 63）；②字段**真的写在策略表
    定义里**（`name in strat`）——合并规则的兜底默认（`long_short=False` 之类）不是
    「策略表定义」，把它记成 `forced` 会让每个策略都多出四条无意义的改写。
    """
    strat = strat or {}
    req_fields = set(_request_field_names(req))
    out: dict = {}
    for name, value in merged.items():
        if name not in req_fields or name not in strat or value is None:
            continue
        if getattr(req, name, None) != value:
            out[name] = value
    return out


class BacktestRequest(StrictRequestModel):
    universe: str = _DEFAULT_UNIVERSE
    strategy: str = "低换手冷门"
    top_n: int = 3
    capital: float = trading_config.COMPARE_CAPITAL
    freq: str = "monthly"
    start: str
    end: str
    exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG
    affordable: bool = True
    amount_q: float = trading_config.AMOUNT_Q
    warmup_days: int | None = trading_config.WARMUP_DAYS
    cash_mode: bool = trading_config.CASH_MODE
    limit_flags: bool = trading_config.LIMIT_FLAGS
    # 选股池剔除 ST（缺陷 GG，docs §70.109）。默认 True = **生产名单口径**：
    # `scripts/predict_ml_composite.py` 默认把 ST 的 (date, code) 分数置 NaN，实盘买不到 ST。
    # 引擎 dataclass 默认仍是 False（历史逐位可比）——双口径是故意的（纪律 58）。
    exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST
    # 选股池价格上界（缺陷 HS，docs §70.143）。默认 = 生产推分口径（close ≤ 10 元），
    # 与 `exclude_st` 同一性质：实盘池不是全市场，页面读数的「主语」必须与之一致。
    # 引擎 dataclass 默认仍是 0.0（不过滤，历史逐位可比）——双口径是故意的（纪律 58）。
    # 传 0 即回到 2026-12-12 之前的全市场读数。
    price_ceiling: float = trading_config.GATE_PRICE_CEILING
    slippage_bps: float = trading_config.SLIPPAGE_BPS
    max_participation: float = trading_config.MAX_PARTICIPATION
    max_weight: float | None = None
    lot_size: int = trading_config.LOT_SIZE
    buy_cost: float = trading_config.BUY_COST
    sell_cost: float = trading_config.SELL_COST
    spread_bps: float | None = None
    min_commission: float | None = None
    impact_coef: float = 0.0
    impact_vol: float = 0.02
    industry_cap: int | None = None
    analyze: bool = False
    composite_weights: dict[str, float] | None = None
    composite_directions: dict[str, bool] | None = None
    composite_name: str | None = None
    long_short: bool | None = None
    short_n: int | None = None
    short_cost_rate: float | None = None
    industry_neutral: bool | None = None
    use_financial: bool = False
    risk_neutral: bool = False
    adx_filter: float | None = None
    min_score: float | None = None
    chandelier_mult: float = 0.0
    chandelier_period: int = 22
    regime_adx: float | None = None
    regime_scale: float = 0.5
    alpha_factor_id: str | None = None
    alpha_library: str = "production"
    alpha_ascending: bool = False
    # Screener（regime 感知因子选择）
    use_screener: bool = False
    screener_lookback: int = 10
    screener_min_ic: float = 0.02
    screener_max_corr: float = 0.7
    # ── 调仓规则（缺陷 FB，docs §70.79）──
    # 此前这两个旋钮**完全没有入口**，页面一直跑 0.0/0.0（每次全换），
    # 与交付门禁/文档基线的 0.5/0.25 不是同一套交易规则。默认取配置中心量产口径，
    # 显式传 0.0 即回到旧行为。
    buffer_ratio: float = trading_config.BACKTEST_BUFFER_RATIO
    no_trade_band: float = trading_config.BACKTEST_NO_TRADE_BAND
    sell_down_to_target: bool = trading_config.BACKTEST_SELL_DOWN_TO_TARGET
    weight_band: float = 0.15
    max_swaps: int = 0
    reject_fallback: bool = False
    position_scale: float = 1.0
    # ── 选股数量 / 权重 / 波动率目标 / 记账口径（缺陷 FY / §70.101）──
    # 默认值全部取自 `BacktestConfig` 的 dataclass 默认 ⇒ 默认口径逐位零影响；
    # 修前这 13 个旋钮在此模型里**一个都没有**，且 pydantic 默认 ignore 会把它们
    # 静默丢掉（传了不生效、也不告警）。
    selection_mode: str = _engine_default("selection_mode")
    selection_pct: float = _engine_default("selection_pct")
    min_positions: int = _engine_default("min_positions")
    max_positions: int | None = _engine_default("max_positions")
    weight_mode: str = _engine_default("weight_mode")
    vol_target_annual: float | None = _engine_default("vol_target_annual")
    vol_target_lo: float = _engine_default("vol_target_lo")
    vol_target_hi: float = _engine_default("vol_target_hi")
    vol_target_window: int = _engine_default("vol_target_window")
    adjust_corporate_actions: bool = _engine_default("adjust_corporate_actions")
    bench_basis_cash: str = _engine_default("bench_basis_cash")
    statutory_stamp_duty: bool = _engine_default("statutory_stamp_duty")
    statutory_fee_split: bool = _engine_default("statutory_fee_split")


# 归档字段**由请求模型自己的字段集派生**（缺陷 FN / §70.92，FG 的加强版）。
#
# 修前是一份手挑的 20 名清单 `_CALIBER_FIELDS`，而 `BacktestRequest` 有 54 个字段、
# `CompareRequest` 有 30 个 —— 其中这 14 个**都真的进了引擎、都改净值**，却一个都
# 不在归档里（`factor_directions=` / `adx_filter=` / `impact_coef=` / `regime_scale=`…）：
#   impact_coef, impact_vol, composite_directions, adx_filter, min_score,
#   chandelier_mult, chandelier_period, regime_adx, regime_scale, alpha_ascending,
#   use_screener, screener_lookback, screener_min_ic, screener_max_corr
# ⇒ 只改因子方向（`composite_directions`）、只开成本冲击项、只换状态门/因子筛选参数
# 的两条 run，在记录表里带**逐字相同的 params**，事后既不能复现也不能归因。
# 手挑清单与真实字段集之间没有任何结构联系，第 N+1 个字段必然漏（与 FM 同一病根，
# 那里漏的是报告文件名指纹，这里漏的是归档）。
#
# 现在：枚举 `type(req).model_fields` ⇒ 新增字段自动进归档。原来那套
# `_CALIBER_UNSUPPORTED = "端点不支持"` 标记一并删掉 —— 字段是模型自己声明的，
# 「端点没暴露这个字段」= 键不存在，比塞一个哨兵字符串更直接（也不会再把
# `None`（合法取值）与「不支持」挤成同一个形状）。


def _request_field_names(req) -> tuple[str, ...]:
    """请求模型的字段名（pydantic v2 `model_fields`，v1 回落 `__fields__`）。"""
    fields = getattr(type(req), "model_fields", None)
    if not fields:
        fields = getattr(type(req), "__fields__", None) or {}
    return tuple(fields)


# ── 口径画像随读数返回（缺陷 JZ / §70.175）──
#
# 修前 `/backtest` 的响应里只有读数（年化/夏普/回撤/成本），**没有「这套读数由哪套规则产生」**：
# 页面/API 现在能吃 60+ 个旋钮（FB/FC/GG/HS/FY 陆续补的），但用户看不出这次跑的是
# 「剔 ST + 价格上界 10 元 + 免调带 0.25 + 缓冲 0.50」，也看不出三条腿各自改了什么：
#   * ETF 腿把 `limit_flags` / `exclude_st` / `price_ceiling` **结构性强制关掉**
#     （ETF 无涨跌停价、无 ST、close 是份额净值）；
#   * 场外基金腿结构上吃不到二十个股票专用旋钮（`_fund_leg_unsupported` 只打 stderr）。
# 参数「有值」和「生效」是两件事（纪律 63），而「读数不带这条信息」正是 DZ/GF 反复踩的病根
# （纪律 79）。这里不写字清单，按 `BacktestConfig` 字段集机械派生（纪律 66）：
# 引擎/请求模型新增一个旋钮，它会自己出现在画像里，不需要有人记得来加第二份清单。
_CALIBER_LEG_LABELS: dict[str, str] = {
    "stock": "股票腿",
    "etf": "ETF 腿",
    "fund": "场外基金腿",
    # 事件腿（`/backtest/attribution`）也进同一张表（缺陷 KC / §70.178）：腿标签是
    # 渲染器要显示的字段，第四个入口自己写一个中文名 = 第二份文案（纪律 104）。
    "event": "事件策略腿",
}

# 口径画像的形状版本（缺陷 KC / §70.178）。同一路由族四个入口共用**一个**形状，
# 形状再变时必须能识别（页面拿到不认识的 `schema` 应当只渲染通用部分，不要猜键名）。
CALIBER_SCHEMA = "caliber/v1"

# ── 支路（不是腿）：同一只股票，`cash_mode=False` 或 `long_short=True` 走的是
# 「权重向量支路」（缺陷 KB / §70.177）──
#
# 两条支路吃的是**不同的旋钮子集**：权重支路按权重向量撮合，没有整手、没有最低佣金、
# 没有成交额占比，于是「ATR 追踪止损 / regime 降仓 / 波动率目标 / 硬换手上限」这四族
# 在它里面**一行实现都没有**（引擎侧 `_VECTOR_DEAD_KNOBS`，缺陷 GE 只在 stderr 告警）。
# 但 `/backtest` 的 `caliber.rules` 是按「有没有把值传进 `run_backtest`」判 `delivered`
# 的 ⇒ 这四族在权重支路上**会显示 `delivered=True`**，页面读成「本次已启用止损」，
# 实际跑的是满仓等权。这正是纪律 79（口径必须随读数返回）与纪律 63（参数有值≠生效）
# 的交点：**同一声明在一条支路上为真、在另一条上为假**，所以支路本身也必须进画像。
#
# 名字与理由保持**单一来源**：父旋钮直接读引擎那张表（`_VECTOR_DEAD_KNOBS`），
# 只有「引擎表里没有、但同样实现不了」的四项在下面补（FZ 的最低佣金/冲击成本、
# FX 的加权/单票上限、以及现金支路专属的超目标减仓段）。子参数（`chandelier_period`
# / `regime_scale` / `vol_target_lo` …）只在父旋钮被请求时才有意义，跟父旋钮一起报。
_VECTOR_LEG_EXTRA_NOTES: dict[str, str] = {
    "min_commission": "权重向量支路没有整手撮合，最低佣金无法表达（缺陷 FZ）",
    "impact_coef": "权重向量支路没有成交额占比，冲击成本无法表达（缺陷 FZ）",
    "weight_mode": "权重向量支路只做等权，weight_mode 在此支路不生效（缺陷 FX）",
    "max_weight": "权重向量支路只做等权，单票上限 max_weight 在此支路不生效（缺陷 FX）",
    "weight_band": "「超目标减仓」只在现金支路（整手卖出）里有实现，权重支路每天重算目标",
    "sell_down_to_target": "同上：减仓段是现金支路的记账动作，权重支路没有这一段",
}
_VECTOR_LEG_SUB_KNOBS: dict[str, str] = {
    "chandelier_period": "chandelier_mult",
    "regime_scale": "regime_adx",
    "vol_target_lo": "vol_target_annual",
    "vol_target_hi": "vol_target_annual",
    "vol_target_window": "vol_target_annual",
}


def _cash_branch(req, long_short: bool | None = None) -> bool:
    """本次请求走的是现金支路还是权重向量支路（与 `prepare.py:380` 同一判据）。"""
    ls = req.long_short if long_short is None else long_short
    return bool(getattr(req, "cash_mode", True)) and not bool(ls)


def _knob_requested(req, name: str) -> bool:
    """这次请求是不是**真的**要了这个旋钮（值 ≠ 引擎默认），与引擎告警同判据。

    默认值一律取 `_engine_default`（引擎 dataclass，第 58 行那套），不在这里手写
    `weight_band=0.15` / `sell_down_to_target=False` —— 抄一份就是下一个「改了默认
    值这里不知道」（纪律 58/66）。
    """
    value = getattr(req, name, None)
    try:
        default = _engine_default(name)
    except KeyError:
        return value is not None
    if value is None or value == default:
        return False
    if isinstance(default, bool):
        return bool(value) is not default
    return True


def _vector_leg_unsupported(req, long_short: bool | None = None,
                            *, delivered: set[str] | None = None) -> dict[str, str]:
    """权重向量支路上「请求有值、结构上做不到」的旋钮 → 理由。

    判据与引擎告警一致：**只有值 ≠ 引擎默认才报**（没人碰的默认值不该刷屏）；`delivered`
    里没有的字段由 `_backtest_caliber` 记 `delivered=False`，不重复进 `unsupported`。
    """
    if _cash_branch(req, long_short):
        return {}
    out: dict[str, str] = {}
    for name, _default, note in VECTOR_DEAD_KNOBS:
        if not _knob_requested(req, name):
            continue
        out[name] = f"权重向量支路（cash_mode=False / long_short=True）没有实现「{note}」（缺陷 GE）"
    for name, note in _VECTOR_LEG_EXTRA_NOTES.items():
        if _knob_requested(req, name):
            out[name] = note
    for sub, parent in _VECTOR_LEG_SUB_KNOBS.items():
        if parent in out:
            out[sub] = f"随 {parent} 一起：父旋钮在本支路没有实现，子参数同样不生效"
    if delivered is not None:
        out = {k: v for k, v in out.items() if k in delivered}
    return out

# 三条腿各自**结构性**改掉的旋钮 → 理由（缺理由时用通用文案；有理由才叫「显式不支持」，
# 纪律 73/79）。这些不是引擎字段清单，而是「本腿为什么必须改写它」的业务语义，
# 所以只能手写；字段清单那部分仍由 `BacktestConfig` 派生。
_ETF_LEG_FORCED_NOTES: dict[str, str] = {
    "limit_flags": "ETF 按份额撮合，没有涨跌停价可判",
    "exclude_st": "ETF 无 ST 概念",
    "price_ceiling": "ETF close 是份额净值，低价股池（close≤10 元）语义不成立",
    "buy_cost": "ETF 默认按 ETF_BUY_COST 计（与个股佣金口径不同）",
    "sell_cost": "ETF 默认按 ETF_SELL_COST 计（与个股印花税口径不同）",
}
_FUND_LEG_FORCED_NOTES: dict[str, str] = {
    "limit_flags": "场外基金按净值申赎，没有涨跌停价可判",
    "lot_size": "场外基金按金额申赎（1 份起），不走 100 股整手",
    "buy_cost": "场外基金按申购费 FUND_BUY_COST 计（不是券商佣金）",
    "sell_cost": "场外基金按赎回费 FUND_SELL_COST 计（不含印花税）",
}


def _caliber_value(value):
    """把旋钮值转成可 JSON 序列化的形态（dict/list 递归，其余非标量转 str）。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _caliber_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_caliber_value(v) for v in value]
    return str(value)


def _backtest_caliber(req, *, universe: str, leg: str,
                      overrides: dict[str, Any] | None = None,
                      override_reasons: dict[str, str] | None = None,
                      delivered: set[str] | None = None,
                      unsupported: dict[str, str] | None = None,
                      branch: str | None = None,
                      include_engine_only: bool = True) -> dict:
    """这次回测**实际生效**的交易规则画像（缺陷 JZ / §70.175）。

    这是**唯一**的画像构造点（缺陷 KC / §70.178）：`/backtest`、`/backtest/compare`、
    `/backtest/quantstats`、`/backtest/attribution` 四个入口都从这里拿 dict，差异只在
    传进来的四格内容。修前 attribution 自己长了一套（`applied` + `{engine, reason}` 值），
    与这里的 `rules`/`unsupported`(字符串) 无法共用一个渲染器（纪律 104）。

    `overrides`：调用点在本腿上**强制改掉**的请求值（键 = 引擎字段名，值 = 实际喂给引擎的值）。
    `override_reasons`：改掉的理由（缺理由时用通用文案，绝不静默）。
    `delivered`：本腿**真的把值传进引擎**的字段集（缺省 = 全部）。不在集合里的字段
    记 `value=None, delivered=False` —— 把「请求里有值」当「生效值」是纪律 63 那个老坑，
    画像要能自己说出「这个旋钮在这条腿上没有通道」。
    `unsupported`：请求里设了、但本腿结构上做不到的旋钮 → 理由（基金腿由
    `_fund_leg_unsupported` 派生，与 stderr 告警同源，不会出现两套说法）。
    `branch`：`"cash"`（现金/整手支路）或 `"vector"`（权重向量支路）。**同一个旋钮名在两条
    支路上真假不同**（缺陷 KB）：权重支路没有整手、最低佣金、成交额占比 ⇒ ATR 止损 / regime
    降仓 / 波动率目标 / 硬换手上限在里面一行实现都没有，却仍会 `delivered=True`。
    支路本身必须进画像，否则「已启用止损」是句假话。
    `include_engine_only`：是否列出「引擎有、本请求模型表达不了」的字段。事件腿传 `False`
    —— 它根本不吃 `run_backtest` 那套旋钮，把五十来个 dataclass 默认值列出来会被读成
    「那些默认值在这条腿上生效了」（`leg`/`branch` 已经说清它走的是另一个引擎）。

    返回结构：
    * `schema`：形状版本（`CALIBER_SCHEMA`）。
    * `rules`：请求能表达的规则旋钮 → `{value, explicit, delivered}`。`value` 是**引擎实际
      收到的值**（被本腿改过的以 `overrides` 为准，`forced` 里给出改前/改后）；`explicit=False`
      表示请求体里没设、吃的是模型默认（纪律 134：默认必须与「显式设成默认值」可区分）。
    * `forced` / `unsupported`：本腿的「改掉了」与「做不到」，都带理由。
    * `not_delivered`：请求有值但本腿没传给引擎的字段名（按字母序）。
    * `engine_only`：引擎有、请求模型表达不了的字段（值 = dataclass 默认）——正常应为空，
      `ENGINE_ROUTE_EXCLUDED` 负责列它们，留这一格只为「多了个没人管的字段」能被看见。
    * `route`：不是页面旋钮的字段由谁提供（`ENGINE_ROUTE_EXCLUDED` 原样带出）。
    * `branch`：本次读数由哪条执行支路产生（`None` = 该腿只有一条路，如场外基金）。
    """
    overrides = dict(overrides or {})
    reasons = dict(override_reasons or {})
    explicit = set(getattr(req, "model_fields_set", None) or ())
    req_fields = set(_request_field_names(req))
    rules: dict[str, dict] = {}
    forced: dict[str, dict] = {}
    engine_only: dict[str, Any] = {}
    for name, field in _ENGINE_FIELDS.items():
        if name in ENGINE_ROUTE_EXCLUDED:
            continue
        if name not in req_fields:
            if include_engine_only:
                default = field.default
                engine_only[name] = (None if default is dataclasses.MISSING
                                     else _caliber_value(default))
            continue
        requested = getattr(req, name, None)
        applied = overrides.get(name, requested)
        is_delivered = delivered is None or name in delivered
        rules[name] = {
            "value": _caliber_value(applied) if is_delivered else None,
            "explicit": name in explicit,
            "delivered": is_delivered,
        }
        if is_delivered and name in overrides and applied != requested:
            forced[name] = {
                "requested": _caliber_value(requested),
                "applied": _caliber_value(applied),
                "reason": reasons.get(name, "本腿按资产类别改写了该旋钮"),
            }
    return {
        "schema": CALIBER_SCHEMA,
        "universe": universe,
        "leg": leg,
        "leg_label": _CALIBER_LEG_LABELS.get(leg, leg),
        "branch": branch,
        "rules": rules,
        "forced": forced,
        "unsupported": {k: v for k, v in (unsupported or {}).items()},
        "not_delivered": sorted(n for n, v in rules.items() if not v["delivered"]),
        "engine_only": engine_only,
        "route": dict(ENGINE_ROUTE_EXCLUDED),
        "n_rules": len(rules),
        "n_explicit": sum(1 for v in rules.values() if v["explicit"]),
    }


def _leg_caliber_kwargs(req, engine_kw: dict, *, leg: str,
                        effective: dict | None = None) -> dict:
    """从**真正喂给引擎的 kwargs** 反推腿口径四格（缺陷 KC / §70.178）。

    `_backtest_caliber` 只管形状，四格（`overrides` / `override_reasons` / `delivered` /
    `unsupported`）由调用点提供。`/backtest`（JZ）是手写这四格的地方；报告页若再手写一遍
    就是第二份清单（纪律 66/100），所以这里改成**从 kwargs 反推**：引擎拿到什么，画像就报
    什么，不存在「画像说 0.25、引擎跑 0.50」的可能。

    * `fund`：生效值 = 真进了 kwargs 的引擎字段；做不到的旋钮取 `_fund_leg_unsupported`
      （与 stderr 那条告警**同源**，两处不会说法不一）。`delivered` 只含真进了 kwargs 的
      字段 —— 请求模型里其余股票专用旋钮基金腿根本没有形参（纪律 63）。
    * `etf`：只把 `_ETF_LEG_FORCED_NOTES` 那五项记成 forced（其余字段腿不改写）。
    * `stock`：本腿不改写任何旋钮（`delivered=None` = 全部生效）。
    """
    if leg == "fund":
        overrides = {k: v for k, v in engine_kw.items() if k in _ENGINE_FIELDS}
        return {
            "overrides": overrides,
            "override_reasons": {**_FUND_KNOB_NOTES, **_FUND_LEG_FORCED_NOTES},
            "delivered": set(overrides),
            "unsupported": {name: reason for name, _value, reason
                            in _fund_leg_unsupported(req, engine_kw, effective)},
        }
    forced = {k: engine_kw[k] for k in _ETF_LEG_FORCED_NOTES if k in engine_kw}
    return {
        "overrides": forced if leg == "etf" else {},
        "override_reasons": dict(_ETF_LEG_FORCED_NOTES) if leg == "etf" else {},
        "delivered": None,
        "unsupported": {},
    }


def _archive_params(req, **derived) -> dict:
    """执行口径快照，供 `save_run(params=...)` 展开（缺陷 FG / FN）。

    两部分：①请求模型的**全部字段**；②调用点用 `**derived` 传进来的**实际生效值**
    —— 它们不是请求字段，而是经 `_merge_strategy_params(req, strat)` 与策略表合并后
    的结果（`adx_filter` / `min_score` / `long_short` / `short_n` / `short_cost_rate` /
    `industry_neutral` / `ascending` / `factor` …）。归档必须记生效值：策略表改一版，
    **同一个请求在归档里就该看起来不同**，否则「按 params 复现」复现的是另一套东西。

    请求值 → 引擎值的其余变换（ETF/基金腿把 `buy_cost` 换成 `ETF_BUY_COST`、
    ETF 关掉 `limit_flags`、基金腿 `lot_size=1`）不进 `derived`：它们是
    （请求字段, universe）的**纯函数**，照 params 重放会得到同一个值。
    """
    params = {name: getattr(req, name) for name in _request_field_names(req)}
    params.update(derived)
    return params


# 报告文件名的「口径指纹」不许手挑字段（缺陷 FM / §70.91）：修前是一份 18 键手写
# dict，而同一函数里两个引擎调用点分别传了 50 / 31 个 kwarg —— `universe`、
# `amount_q`、`limit_flags`、`cash_mode`、`max_participation`、`industry_cap`、
# `regime_*`、`screener_*`、`long_short`、`sell_down_to_target` 等全在指纹之外
# ⇒ 换股票池、换流动性分位、开关涨跌停判定跑同一个策略，文件名**逐字相同**，
# 后一次静默覆盖前一次（与 FL 同族：参数有值、不进标签）。
#
# 现在指纹直接由**真正喂给引擎的那份 kwargs** 生成（`_report_tag(engine_kw, ...)`），
# 新增 kwarg 自动进入指纹，不会再有「加了旋钮忘了加标签」。
# 唯一例外是两张查表：它们的值由数据源/全库决定（不是口径旋钮），既不进指纹也不该
# 让指纹随库更新而漂移。
_TAG_IGNORE_KWARGS = frozenset({"fund_names", "industry_map"})


# ── 场外基金腿「不支持的旋钮」必须可见（缺陷 GF / §70.108）────────────────────
#
# 修前：场外基金腿（`run_fund_backtest`，40 个形参）对股票腿的 50 个可调量**没有位置**，
# 而 `BacktestRequest` 把它们全暴露给页面。用户在基金回测里设 `chandelier_mult=2`、
# `min_score=0.5`、`industry_cap=2`、`long_short=True`…. 参数被 pydantic 收下、
# 存档里也有值，**净值逐位不变、零告警**（纪律 63：参数有值 ≠ 生效）。
# 同一请求换成股票 universe 就真的生效 —— 于是「同一策略换资产类别比」这件事
# 在基金腿上是静默的假比较（纪律 62）。
#
# 更糟的是 ET 那次修复：`FundNavExecutionAdapter` 拿到非 0 的 spread/min_commission/
# impact 会打「已忽略」告警，但入口没有形参、调用方按旧签名不敢传 ⇒
# **那段告警代码永远不可达**（参数有值、告警不触发，纪律 59 的变体）。
#
# 现在：告警不靠手挑清单，靠**结构推导** ——
#   候选集 = 请求模型字段 ∩ `run_backtest` 形参（= 股票腿真能吃的东西）
#   排除   = 真正传给 `run_fund_backtest` 的 kwargs ∪ `FUND_STOCK_ONLY_CALIBERS`
#            （后者是基金腿结构上不吃的股票专用口径，唯一真源在 core/fund_engine）
# 剩下的一律报出来 ⇒ 引擎侧新增一个旋钮、基金腿没跟上，第二天就会自己出现在告警里。
_FUND_KNOB_NOTES: dict[str, str] = {
    "chandelier_mult": "ATR 追踪止损要 high/low，基金面板 open==close==净值",
    "chandelier_period": "ATR 追踪止损要 high/low，基金面板无振幅",
    "adx_filter": "ADX 要 high/low，基金面板无振幅",
    "regime_adx": "弱市 regime 降仓依赖 ADX，基金面板无振幅",
    "regime_scale": "弱市 regime 降仓依赖 ADX，基金面板无振幅",
    "min_score": "分数门槛还没接到基金腿（股票腿已实现）",
    "industry_cap": "场外基金没有申万行业映射",
    "industry_neutral": "场外基金没有申万行业映射",
    "risk_neutral": "场外基金没有申万行业映射（中性化要行业/风格暴露）",
    "long_short": "场外基金不能做空",
    "short_n": "场外基金不能做空",
    "short_cost_rate": "场外基金不能做空",
    "use_screener": "regime 因子筛选只在股票腿实现",
    "screener_lookback": "regime 因子筛选只在股票腿实现",
    "screener_min_ic": "regime 因子筛选只在股票腿实现",
    "screener_max_corr": "regime 因子筛选只在股票腿实现",
    "use_financial": "财务因子字段不在基金面板里",
    # 缺陷 HZ（docs §70.149）：HS 给股票腿加了「选股池价格上界」，但没给基金腿留
    # 披露文案 ⇒ 结构推导出来的 gap 里有它、`_FUND_KNOB_NOTES` 里没有，这条守卫
    # 在 main 上就是红的。基金腿结构上做不到：`price_ceiling` 的语义是「当日 close
    # ≤ 10 元的低价池」（与实盘推分 `_apply_low_price_floor` 同口径），而场外基金
    # 的 `close` 是单位净值（0.5~5 元极常见）⇒ 套上去不是「筛低价股」，是随机踢池。
    "price_ceiling": "价格上界是股票低价池口径（close≤10 元），基金 close 是单位净值，语义不成立",
}

_ENGINE_PARAM_CACHE: dict[int, tuple[str, ...]] = {}


def _engine_param_names(fn) -> tuple[str, ...]:
    """`run_backtest` 的形参名（缓存：告警在每次请求里都要算）。"""
    key = id(fn)
    if key not in _ENGINE_PARAM_CACHE:
        _ENGINE_PARAM_CACHE[key] = tuple(inspect.signature(fn).parameters)
    return _ENGINE_PARAM_CACHE[key]


def _request_default(req, name):
    """请求模型字段的默认值（pydantic v2 FieldInfo；拿不到就 None）。"""
    fields = getattr(type(req), "model_fields", None)
    if not fields:
        fields = getattr(type(req), "__fields__", None) or {}
    field = fields.get(name)
    if field is None:
        return None
    default = getattr(field, "default", None)
    factory = getattr(field, "default_factory", None)
    if default is None and factory is not None:
        try:
            return factory()
        except Exception:      # pragma: no cover - 工厂异常不该影响回测
            return None
    if type(default).__name__ == "PydanticUndefinedType":
        return None
    return default


def _fund_leg_unsupported(req, passed: dict,
                         effective: dict | None = None) -> list[tuple[str, object, str]]:
    """请求里设了、但**场外基金腿结构上吃不到**的引擎旋钮（缺陷 GF）。

    `passed`：真正传给 `run_fund_backtest` 的 kwargs；`effective`：策略表合并后的
    生效值（`_merge_strategy_params` 的结果），用于 `long_short` / `adx_filter` /
    `min_score` / `industry_neutral` 这些「请求里可能留空、由策略定义给值」的量。

    只报**值 ≠ 默认**的项：默认值就是「没设」，不必打扰；显式设成默认值同理。
    """
    engine_params = set(_engine_param_names(run_backtest))
    effective = effective or {}
    out: list[tuple[str, object, str]] = []
    for name in _request_field_names(req):
        if name in passed or name in FUND_STOCK_ONLY_CALIBERS:
            continue
        if name not in engine_params:
            continue          # 路由层自己的字段（universe / strategies / folds …）
        value = effective[name] if name in effective else getattr(req, name)
        if value == _request_default(req, name):
            continue
        out.append((name, value, _FUND_KNOB_NOTES.get(name, "基金腿入口未接这个旋钮")))
    return out


def _warn_fund_leg_unsupported(req, passed: dict,
                               effective: dict | None = None) -> list[str]:
    """把 `_fund_leg_unsupported` 的结果打一行可见告警，返回被丢弃的旋钮名。"""
    dropped = _fund_leg_unsupported(req, passed, effective)
    if not dropped:
        return []
    detail = "、".join(
        f"{name}={value if not isinstance(value, float) else format(value, 'g')}——{note}"
        for name, value, note in dropped
    )
    print(
        f"[fund] 场外基金腿不支持这 {len(dropped)} 个旋钮，本次请求已设置但**不会生效**："
        f"{detail}。要验这些旋钮请换股票 / ETF universe（缺陷 GF / §70.108）",
        file=sys.stderr, flush=True,
    )
    return [name for name, _, _ in dropped]



def _tag_value(value):
    """把引擎 kwarg 值规约成稳定、可比、可 JSON 化的对象（口径指纹用）。"""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _tag_value(v)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_tag_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_tag_value(v) for v in value), key=str)
    # DataFrame / ndarray / ExecutionProfile 等：内容由「哪个因子/哪个资产」决定，
    # 已体现在 label 与 universe 里；这里只留形状指纹，避免把大对象塞进键
    # （纪律 54：报「有值」与报「内容」分开）。
    parts = [type(value).__name__]
    shape = getattr(value, "shape", None)
    if shape is not None:
        parts.append("x".join(str(int(s)) for s in shape))
    cols = getattr(value, "columns", None)
    if cols is not None:
        parts.append("|".join(str(c) for c in list(cols)[:32]))
    return "<" + ":".join(parts) + ">"


def _report_tag(engine_kw: dict, *, label: str, universe: str,
                start: str, end: str) -> str:
    """由引擎实参 + 信号来源 + 股票池 + 区间生成 8 位指纹（缺陷 FM）。"""
    payload = {k: _tag_value(v) for k, v in engine_kw.items()
               if k not in _TAG_IGNORE_KWARGS}
    payload["_signal"] = label
    payload["_universe"] = universe
    payload["_span"] = [start, end]
    return hashlib.md5(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:8]


class CompareRequest(StrictRequestModel):
    universe: str = _DEFAULT_UNIVERSE
    strategies: list[str] = ["低换手冷门", "反转 20 日", "低波动"]
    top_n: int = trading_config.COMPARE_TOP_N
    capital: float = trading_config.COMPARE_CAPITAL
    freq: str = "monthly"
    start: str
    end: str
    exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG
    affordable: bool = True
    amount_q: float = trading_config.AMOUNT_Q
    warmup_days: int | None = trading_config.WARMUP_DAYS
    cash_mode: bool = trading_config.CASH_MODE
    limit_flags: bool = trading_config.LIMIT_FLAGS
    # 与 `BacktestRequest` 同源（缺陷 GG / §70.109）：对比页也是选股决策面，
    # 若这里不剔 ST，两页的「哪个策略好」是在不同可买集合上比出来的。
    exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST
    # 选股池价格上界（缺陷 HS，docs §70.143）。默认 = 生产推分口径（close ≤ 10 元），
    # 与 `exclude_st` 同一性质：实盘池不是全市场，页面读数的「主语」必须与之一致。
    # 引擎 dataclass 默认仍是 0.0（不过滤，历史逐位可比）——双口径是故意的（纪律 58）。
    # 传 0 即回到 2026-12-12 之前的全市场读数。
    price_ceiling: float = trading_config.GATE_PRICE_CEILING
    slippage_bps: float = trading_config.SLIPPAGE_BPS
    max_participation: float = trading_config.MAX_PARTICIPATION
    max_weight: float | None = None
    lot_size: int = trading_config.LOT_SIZE
    buy_cost: float = trading_config.BUY_COST
    sell_cost: float = trading_config.SELL_COST
    spread_bps: float | None = None
    min_commission: float | None = None
    adx_filter: float | None = None
    # 六个「引擎有、修前对比页请求模型表达不了」的旋钮（缺陷 KE / §70.180）。
    # 修前 pydantic 默认 `extra="ignore"` 把它们**静默丢掉**：请求体里写着
    # `long_short=true`，净值逐位不变、零告警（实测四个旋钮在 `/backtest` 上改净值
    # 8.3e-02~3.6e-01、在对比页上 **0.000e+00**），而口径画像只把「引擎有这字段」
    # 列进 `engine_only`（读起来像「本页不支持表达」而不是「你传的值被丢了」）。
    # 语义与 `BacktestRequest` 逐项相同：请求 > 策略表（`_merge_strategy_params`）。
    industry_cap: int | None = None
    industry_neutral: bool | None = None
    long_short: bool | None = None
    short_n: int | None = None
    short_cost_rate: float | None = None
    analyze: bool = False
    chandelier_mult: float = 0.0
    chandelier_period: int = 22
    regime_adx: float | None = None
    regime_scale: float = 0.5
    # 调仓规则与 `BacktestRequest` 同源（缺陷 FB）：对比页也必须与单策略页同口径，
    # 否则「哪个策略好」是在另一套交易规则上比出来的。
    buffer_ratio: float = trading_config.BACKTEST_BUFFER_RATIO
    no_trade_band: float = trading_config.BACKTEST_NO_TRADE_BAND
    sell_down_to_target: bool = trading_config.BACKTEST_SELL_DOWN_TO_TARGET
    weight_band: float = 0.15
    # 引擎口径旋钮与 `BacktestRequest` 对齐（缺陷 FO / §70.93）：对比页是**判断「哪个
    # 策略好」的决策面**，修前它有 12 个引擎旋钮没有入口 ⇒ 一律吃 `core/engine/config.py`
    # 的 dataclass 默认（满仓 1.0 / 无换手上限 / 无成本冲击 / 无分数门槛 / 不做风控中性化）。
    # 与单策略页的差别在**默认值下恰好为零**（请求默认与引擎默认逐项相同），但只要用户
    # 在单策略页动过任何一个，对比页给出的排序就是另一套交易规则上的排序。特别是
    # AGENTS 红线 3 的三件套（`position_scale` + `reject_fallback` + 核对实际仓位）：
    # 修前对比页根本无法表达降仓位，等于这条研究线在对比页不可用。
    position_scale: float = 1.0
    max_swaps: int = 0
    reject_fallback: bool = False
    min_score: float | None = None
    impact_coef: float = 0.0
    impact_vol: float = 0.02
    risk_neutral: bool = False
    use_financial: bool = False
    use_screener: bool = False
    screener_lookback: int = 10
    screener_min_ic: float = 0.02
    screener_max_corr: float = 0.7
    # 与 `BacktestRequest` 同源（缺陷 FY / §70.101）：对比页是「哪个策略好」的决策面，
    # 它缺旋钮 = 在另一套选股/权重/记账口径上比出来一个排序。
    selection_mode: str = _engine_default("selection_mode")
    selection_pct: float = _engine_default("selection_pct")
    min_positions: int = _engine_default("min_positions")
    max_positions: int | None = _engine_default("max_positions")
    weight_mode: str = _engine_default("weight_mode")
    vol_target_annual: float | None = _engine_default("vol_target_annual")
    vol_target_lo: float = _engine_default("vol_target_lo")
    vol_target_hi: float = _engine_default("vol_target_hi")
    vol_target_window: int = _engine_default("vol_target_window")
    adjust_corporate_actions: bool = _engine_default("adjust_corporate_actions")
    bench_basis_cash: str = _engine_default("bench_basis_cash")
    statutory_stamp_duty: bool = _engine_default("statutory_stamp_duty")
    statutory_fee_split: bool = _engine_default("statutory_fee_split")


def _cost_payload(cost) -> dict:
    """把引擎的成本读数规整成 JSON 友好形态并原样带出（缺陷 HM / §70.138）。

    引擎自 §70.137（缺陷 HL）起在两个撮合支路都下发 ``cost``（单位统一为**元**，
    含 ``fee_total`` / ``fee_annual_pct`` / ``borrow_fee_total`` / ``branch`` /
    ``fee_basis``），但**修前没有任何 API 返回它、也不进归档 summary** ⇒ 页面
    与存量 run 都读不到年成本，只能靠「再跑一遍零成本对照相减」才知道付了多少钱
    （正是纪律 130 记的那个原始场景）。

    这里只做两件事：
    ①数值统一过 ``services._to_float``（NaN/inf → None，前端不会画炸）；
    ②``branch`` / ``fee_basis`` / ``fee_basis_note`` 原样保留 —— 现金支路的
      ``fee`` 不含滑点（滑点折进成交价）、权重支路含点差与滑点，**两列的绝对
      量级不可比**，口径必须随读数走（纪律 79）。

    ``cost`` 缺失时返回显式的「不可用」而不是空 dict：缺列 ≠ 成本为零。
    """
    if not isinstance(cost, dict) or not cost:
        return {"available": False,
                "note": "该引擎未上报成本读数（结构性缺列，不代表成本为零）"}
    out: dict = {}
    for key, value in cost.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            out[key] = value
        else:
            out[key] = services._to_float(value)
    out["available"] = True
    return out


def _quality_payload(quality, sign: float = 1.0) -> dict | None:
    """把引擎的 `factor_quality` 序列化成 HTTP 形态（`analyze=True` 才有）。

    唯一渲染器（纪律 100/117）：`/backtest` 与 `/backtest/compare` 共用这一份，
    否则同一个形状会出现两套键名/两套取整规则。

    `sign` 只影响 `direction_adjusted` 那一格：降序策略（`ascending=True`）的
    IC/分组价差符号要翻过来才能与「分数越高越好」的直觉对齐，原始值原样保留
    （两个都给，读者自己选；只给翻转后的值等于隐藏了因子的方向定义）。

    缺陷 KF（docs §70.181）：`analyze` 在对比页修前**只有引擎收得到、页面看不到**
    —— `_ENGINE_FIELDS` 里它算「已送达」，item 里却没有 `factor_quality` 键
    ⇒ 打开开关后对比页一位不变，与纪律 63「参数有值≠生效」同形。
    """
    if quality is None:
        return None
    return {
        "horizon": quality["horizon"],
        "ic": {k: services._to_float(v) for k, v in quality["ic"].items()},
        "group": {
            "groups": [{**g, "mean_fwd_ret": services._to_float(g["mean_fwd_ret"])}
                       for g in quality["group"]["groups"]],
            "spread": services._to_float(quality["group"]["spread"]),
            "spread_pa": services._to_float(quality["group"]["spread_pa"]),
        },
        "ic_series": [{"date": p["date"], "ic": p["value"]}
                      for p in services.series_to_points(quality["ic_series"])],
        "group_table": services.clean_records(
            quality["group_table"].to_dict(orient="records")),
        "direction_adjusted": {
            "ic": services._to_float(
                quality["ic"]["mean_ic"] * sign
                if quality["ic"]["mean_ic"] is not None else None),
            "spread": services._to_float(
                quality["group"]["spread"] * sign
                if quality["group"]["spread"] is not None else None),
        },
    }


@router.get("/universes")
def universes(exclude_kechuang: bool | None = None,
              with_counts: bool = True):
    """股票池下拉选项的**运行时真源**（缺陷 JN，docs §70.169）。

    存在的理由：四个页面的下拉框此前各写一份手写字面量，主回测页/仪表盘/组合页
    连「全部A股」「全A主板」都没有（页面无法复现全A口径读数），因子实验室写的是
    旧名「全部股票」，没有任何地方把「UI 能送出的名字」与「`build_codes` 真的
    实现了分支的名字」对账 ⇒ 任一侧多写一个字面量都会静默回退到 1800 只宽基。

    `n_codes` 是**按当前环境算出来**的（不是写死的 1800/5249）：池规模随板块过滤
    开关与数据更新变化，前端把它显示出来，用户才能在上百秒的回测前知道池有多大。

    `same_as` 是**同池告警**：两个名字解析到完全相同的代码集合时，第二个会标上
    第一个的名字。当前环境实测 `exclude_kechuang=True` 下「全部A股」== 「全A主板」
    （3212 == 3212，剔掉科创/创业后全A就只剩主板）——这正是缺陷 JM 的形态：
    下拉框里两个选项、一个池子。此处显式返回，UI 才能在选项上标注，而不是让用户
    以为换了个池。
    """
    from core.store import (DEFAULT_UNIVERSE, FUND_UNIVERSE_CHOICES,
                            STOCK_UNIVERSE_CHOICES, is_known_universe)
    kc = (trading_config.BACKTEST_EXCLUDE_KECHUANG
          if exclude_kechuang is None else bool(exclude_kechuang))
    seen: list[tuple[str, frozenset[str]]] = []

    def _item(name: str) -> dict[str, Any]:
        item: dict[str, Any] = {
            "name": name,
            "asset_type": _universe_to_asset_type(name),
            "known": is_known_universe(name),
        }
        if with_counts:
            try:
                codes = frozenset(services.build_codes(name, kc))
                item["n_codes"] = len(codes)
                same = next((n for n, s in seen if s == codes), None)
                if same is not None:
                    item["same_as"] = same
                seen.append((name, codes))
            except Exception as exc:  # 数据缺失不该让整张下拉框挂掉
                item["n_codes"] = None
                item["error"] = str(exc)
        return item

    return {
        "exclude_kechuang": kc,
        "stocks": [_item(n) for n in STOCK_UNIVERSE_CHOICES],
        "funds": [_item(n) for n in FUND_UNIVERSE_CHOICES],
        "default": DEFAULT_UNIVERSE,
    }


@router.get("/strategies")
def strategies(universe: str | None = None):
    """统一策略源：配置池优先，空配置池回退注册表全量。

    universe: 传入时按资产类型过滤，只返回该类型可用的策略。
    """
    from core.strategy_pool import pool_names, resolve_strategy
    asset_type = _universe_to_asset_type(universe) if universe else None
    names = pool_names()
    if not names:
        items = [{"name": k, **v} for k, v in STRATEGIES.items()]
    else:
        items = []
        for n in names:
            try:
                d = resolve_strategy(n)
            except KeyError:
                continue
            items.append({"name": n, **d})
        if not items:
            items = [{"name": k, **v} for k, v in STRATEGIES.items()]
    if asset_type:
        items = [
            it for it in items
            if asset_type in it.get("types", ["stock", "etf", "fund"])
        ]
    return items


@router.get("/factors")
def factors():
    return FACTOR_OPTIONS


@router.get("/alpha-factors")
def alpha_factors(library: str = "production"):
    """列出 AlphaAgent 因子库中的因子，供回测页面选择。"""
    try:
        from backend.alphaagent_service import list_factors
        data = list_factors(library=library)
        # 精简返回：只取回测选择所需的字段
        items = []
        for f in data.get("factors", []):
            items.append({
                "factor_id": f["factor_id"],
                "name": f["name"],
                "expr": f["expr"],
                "library": library,
                "metrics": f.get("metrics", {}),
            })
        return {"library": library, "factors": items,
                "n_factors": len(items)}
    except Exception as exc:
        error_logger.warning("列出 AlphaAgent 因子失败: %s", exc)
        return {"library": library, "factors": [], "n_factors": 0,
                "error": str(exc)}


@router.get("/composites")
def composites():
    return list(load_composites().values())


class CompositeSave(StrictRequestModel):
    name: str
    weights: dict[str, float]
    directions: dict[str, bool] | None = None


@router.post("/composites")
def composite_save(req: CompositeSave):
    try:
        item = save_composite(req.name, req.weights, req.directions)
    except ValueError as exc:
        return {"error": str(exc)}
    return item


@router.delete("/composites/{name}")
def composite_delete(name: str):
    return {"ok": delete_composite(name)}


@router.get("/names")
def names():
    return services.get_name_map()


@router.post("/backtest")
@log_backtest_operation
def backtest(req: BacktestRequest):
    is_composite = bool(req.composite_weights)
    is_alpha = bool(req.alpha_factor_id)
    if is_alpha:
        # AlphaAgent 因子模式：不走策略/组合验证，用 DSL 因子注入回测
        strat = None
    else:
        strat = None if is_composite else _resolve_strategy(req.strategy)
        if not is_composite:
            strategy_error = _validate_strategy_for_universe(req.strategy, req.universe)
            if strategy_error:
                return {"error": strategy_error}
    composite_error = _validate_composite_for_universe(
        req.composite_weights, req.universe)
    if composite_error:
        return {"error": composite_error}
    merged = _merge_strategy_params(req, strat)
    long_short = merged["long_short"]
    short_n = merged["short_n"]
    short_cost_rate = merged["short_cost_rate"]
    industry_neutral = merged["industry_neutral"]
    # 行业上限的**生效值**也只算一次（缺陷 KE）：请求没设时取策略表定义，
    # 前置拒绝、`ind_map` 是否装配、引擎实参、口径画像全部读这一个变量（纪律 59）。
    eff_industry_cap = merged["industry_cap"]
    adx_filter = merged["adx_filter"]
    min_score = merged["min_score"]
    is_fund = _is_fund(req.universe)
    is_etf = _is_etf(req.universe)
    if is_etf and (
        eff_industry_cap or industry_neutral or req.risk_neutral
    ):
        return {"error": "ETF 当前没有可靠的成分行业映射，暂不支持行业上限/行业中性/风险中性"}
    # 本腿「可买集合」三个闸的**生效值**各算一次（缺陷 GG / HS）：引擎实参与口径画像
    # 必须来自同一份表达式，不能一处算 `req.x and not is_etf`、另一处再照抄一遍（纪律 59）。
    eff_limit_flags = req.limit_flags and not is_etf
    eff_exclude_st = req.exclude_st and not is_etf
    eff_price_ceiling = req.price_ceiling if not is_etf else 0.0
    need_heavy = is_etf or is_fund
    calc_start = _calc_start(req.start, req.warmup_days)
    codes = services.build_codes(req.universe, req.exclude_kechuang)
    data = services.load_data(start=calc_start, end=req.end, codes=codes,
                              need_panel=not is_fund, need_heavy=need_heavy)
    panel = None if is_fund else _load_panel_for(req.universe,
                                                 start=calc_start, end=req.end,
                                                 codes=codes)
    data_version = (str(data["fund_nav"]["date"].max().date())
                    if is_fund and len(data["fund_nav"])
                    else str(panel["date"].max().date()))
    fund_cost = is_fund and req.buy_cost == trading_config.BUY_COST and req.sell_cost == trading_config.SELL_COST
    etf_cost = is_etf and req.buy_cost == trading_config.BUY_COST and req.sell_cost == trading_config.SELL_COST
    # 成本四项同样「请求值 → 引擎值」有变换（ETF 换 ETF_BUY_COST/ETF_SELL_COST）：
    # 生效值各算一次，既喂引擎也喂口径画像（缺陷 JZ，纪律 59）。
    eff_buy_cost = trading_config.ETF_BUY_COST if etf_cost else req.buy_cost
    eff_sell_cost = trading_config.ETF_SELL_COST if etf_cost else req.sell_cost
    # 口径画像的四格（缺陷 JZ）：强制改掉的值 / 改掉的理由 / 真的传给引擎的字段 /
    # 结构上做不到的旋钮。
    # 起点是**策略表补上**的那几个旋钮（缺陷 KE）：请求留空时生效值来自策略定义，
    # 画像必须把它记成 `forced`（requested=None → applied=<策略表值>），否则
    # `rules.long_short=None` 会和 `branch="vector"` 并排出现，自相矛盾。
    _leg_overrides: dict[str, Any] = _strategy_supplied(req, merged, strat)
    _leg_reasons: dict[str, str] = {k: _STRATEGY_TABLE_NOTE for k in _leg_overrides}
    _leg_unsupported: dict[str, str] = {}
    _leg_delivered: set[str] | None = None
    
    if is_fund:
        fund_kw = dict(
            nav=data["fund_nav"],
            codes=codes,
            factor="composite" if is_composite else strat["factor"],
            ascending=False if is_composite else strat["ascending"],
            start=req.start,
            end=req.end,
            capital=req.capital,
            top_n=req.top_n,
            freq=req.freq,
            affordable=req.affordable,
            amount_q=req.amount_q,
            warmup_days=req.warmup_days,
            cash_mode=req.cash_mode,
            limit_flags=False,
            slippage_bps=req.slippage_bps,
            max_participation=req.max_participation,
            # 执行成本四项（缺陷 GF / §70.108）：场外基金按净值申赎，这四项不参与定价，
            # 但**必须传下去** —— 适配器在非 0 时会打「已忽略」告警；修前入口没有形参
            # ⇒ 参数被静默丢弃，那段告警永远不可达。
            spread_bps=req.spread_bps,
            min_commission=req.min_commission,
            impact_coef=req.impact_coef,
            impact_vol=req.impact_vol,
            max_weight=req.max_weight,
            lot_size=1,
            buy_cost=trading_config.FUND_BUY_COST if fund_cost else req.buy_cost,
            sell_cost=trading_config.FUND_SELL_COST if fund_cost else req.sell_cost,
            analyze=req.analyze,
            factor_weights=req.composite_weights,
            factor_directions=req.composite_directions,
            fund_names=services.get_fund_name_map(),
            # 调仓规则与股票腿同源（缺陷 FB）：基金腿入口此前也不透传（缺陷 ET 同族）。
            buffer_ratio=req.buffer_ratio,
            no_trade_band=req.no_trade_band,
            sell_down_to_target=req.sell_down_to_target,
            weight_band=req.weight_band,
            max_swaps=req.max_swaps,
            reject_fallback=req.reject_fallback,
            position_scale=req.position_scale,
            # 选股数量 / 权重 / 波动率目标（缺陷 FY / §70.101）：基金腿与股票腿同源，
            # 否则「同一策略换资产类别比」比的是另一套选股与加权规则。
            selection_mode=req.selection_mode,
            selection_pct=req.selection_pct,
            min_positions=req.min_positions,
            max_positions=req.max_positions,
            weight_mode=req.weight_mode,
            vol_target_annual=req.vol_target_annual,
            vol_target_lo=req.vol_target_lo,
            vol_target_hi=req.vol_target_hi,
            vol_target_window=req.vol_target_window,
        )
        # 基金腿结构上吃不到的旋钮必须可见（缺陷 GF / §70.108）：修前它们被
        # pydantic 收下、进存档，净值逐位不变、零告警（纪律 63）。
        _warn_fund_leg_unsupported(req, fund_kw, merged)
        # 口径画像（缺陷 JZ）：生效值直接取**真正喂给引擎的 fund_kw**，做不到的旋钮取
        # `_fund_leg_unsupported`（与 stderr 那条告警同源）⇒ 画像不会与告警说法不一。
        # `update` 保留策略表补上的旋钮（缺陷 KE），基金腿自己的生效值覆盖同名字段。
        _leg_overrides.update({k: v for k, v in fund_kw.items()
                              if k in _ENGINE_FIELDS})
        # 只把**真的进了 fund_kw** 的字段 + 策略表补的字段标成 delivered：请求模型里
        # 其余股票专用旋钮基金腿根本没有形参，报它们的「值」等于把没生效的东西写成生效（纪律 63）。
        _leg_delivered = set(_leg_overrides)
        _leg_reasons.update({**_FUND_KNOB_NOTES, **_FUND_LEG_FORCED_NOTES})
        _leg_unsupported = {name: reason for name, _value, reason
                            in _fund_leg_unsupported(req, fund_kw, merged)}
        res = run_fund_backtest(**fund_kw)
    else:
        # AlphaAgent 因子模式：从 DSL 求值注入 external_scores
        external_scores = None
        if is_alpha:
            try:
                external_scores = _eval_alpha_factor(
                    req.alpha_factor_id, req.alpha_library,
                    panel, calc_start, req.end)
            except Exception as exc:
                return {"error": f"AlphaAgent 因子求值失败：{exc}"}
        res = run_backtest(
            panel=panel,
            codes=codes,
            factor="pred" if is_alpha else ("composite" if is_composite else strat["factor"]),
            ascending=req.alpha_ascending if is_alpha else (False if is_composite else strat["ascending"]),
            start=req.start,
            end=req.end,
            capital=req.capital,
            top_n=req.top_n,
            freq=req.freq,
            affordable=req.affordable,
            amount_q=req.amount_q,
            warmup_days=req.warmup_days,
            cash_mode=req.cash_mode,
            limit_flags=eff_limit_flags,
            # 选股池剔除 ST（缺陷 GG / §70.109）：ETF 无 ST 概念，与 limit_flags 同闸。
            exclude_st=eff_exclude_st,
            # 选股池价格上界（缺陷 HS / §70.143）：ETF 无「低价池」业务语义（价格量级
            # 与个股不可比），与 exclude_st 同闸。
            price_ceiling=eff_price_ceiling,
            slippage_bps=req.slippage_bps,
            max_participation=req.max_participation,
            max_weight=req.max_weight,
            spread_bps=req.spread_bps,
            min_commission=req.min_commission,
            impact_coef=req.impact_coef,
            impact_vol=req.impact_vol,
            lot_size=req.lot_size,
            buy_cost=eff_buy_cost,
            sell_cost=eff_sell_cost,
            industry_map=services.get_industry_map()
            if (eff_industry_cap or industry_neutral or req.risk_neutral) else None,
            industry_cap=eff_industry_cap,
            analyze=req.analyze,
            factor_weights=req.composite_weights,
            factor_directions=req.composite_directions,
            long_short=long_short,
            short_n=short_n,
            short_cost_rate=short_cost_rate,
            industry_neutral=industry_neutral,
            use_financial=req.use_financial,
            risk_neutral=req.risk_neutral,
            adx_filter=adx_filter,
            min_score=min_score,
        chandelier_mult=req.chandelier_mult,
        chandelier_period=req.chandelier_period,
        regime_adx=req.regime_adx,
        regime_scale=req.regime_scale,
        execution_profile=ETF_PROFILE if _is_etf(req.universe) else STOCK_PROFILE,
        external_scores=external_scores,
        use_screener=req.use_screener,
        screener_lookback=req.screener_lookback,
        screener_min_ic=req.screener_min_ic,
        screener_max_corr=req.screener_max_corr,
        screener_factors=list(req.composite_weights.keys()) if req.composite_weights else None,
        # 调仓规则（缺陷 FB，docs §70.79）：页面此前完全没有这两个入口，一直跑引擎
        # dataclass 默认 0.0/0.0（每次全换），与交付门禁 / 文档基线的 0.5/0.25 不是
        # 同一套交易规则。默认取配置中心量产口径，显式传 0.0 即回到旧行为。
        buffer_ratio=req.buffer_ratio,
        no_trade_band=req.no_trade_band,
        sell_down_to_target=req.sell_down_to_target,
        weight_band=req.weight_band,
        max_swaps=req.max_swaps,
        reject_fallback=req.reject_fallback,
        position_scale=req.position_scale,
        # 选股数量 / 权重 / 波动率目标 / 记账口径（缺陷 FY / §70.101）：这 13 个都是
        # `BacktestConfig` 的真旋钮，但请求模型里一个都没有 ⇒ pydantic 默认 ignore 把
        # 它们静默丢掉。股票腿能吃全部 13 个（`statutory_*` 是印花税/费用拆分、
        # `adjust_corporate_actions` 走 adjfactor 股数缩放、`bench_basis_cash` 决定基准
        # 用开盘还是收盘对齐）⇒ 全部透传。
        selection_mode=req.selection_mode,
        selection_pct=req.selection_pct,
        min_positions=req.min_positions,
        max_positions=req.max_positions,
        weight_mode=req.weight_mode,
        vol_target_annual=req.vol_target_annual,
        vol_target_lo=req.vol_target_lo,
        vol_target_hi=req.vol_target_hi,
        vol_target_window=req.vol_target_window,
        adjust_corporate_actions=req.adjust_corporate_actions,
        bench_basis_cash=req.bench_basis_cash,
        statutory_stamp_duty=req.statutory_stamp_duty,
        statutory_fee_split=req.statutory_fee_split,
    )
    if is_etf and not is_fund:
        # ETF 腿结构性改掉的值（缺陷 JZ）：口径画像里必须看得见「我要了 True、
        # 实际跑的是 False」，否则用户会以为这个旋钮对 ETF 生效（纪律 63/79）。
        _leg_overrides.update({
            "limit_flags": eff_limit_flags,
            "exclude_st": eff_exclude_st,
            "price_ceiling": eff_price_ceiling,
            "buy_cost": eff_buy_cost,
            "sell_cost": eff_sell_cost,
        })
        _leg_reasons.update(_ETF_LEG_FORCED_NOTES)
    brinson = None
    if (not is_fund and not _is_etf(req.universe)
            and res.get("weight_history")
            and len(res["dates"]) == len(res["weight_history"])):
        try:
            b_detail, b_summary = brinson_attribution(
                panel, codes, res["weight_history"],
                pd.DatetimeIndex(res["dates"]), services.get_industry_map())
            brinson = {
                "detail": services.clean_records(b_detail.to_dict(orient="records")),
                "summary": services.clean_records(b_summary.to_dict(orient="records")),
            }
        except Exception:
            brinson = None
    nm = services.get_name_map()
    if is_fund:
        nm = {**nm, **services.get_fund_name_map()}
    holdings = res["holdings"].copy()
    holdings["name"] = [nm.get(str(c), "") for c in holdings["code"]]
    quality = _quality_payload(
        res.get("factor_quality"),
        # 降序策略的 IC/价差要翻符号才与「分数越高越好」对齐（原始值另存）。
        -1.0 if (not is_composite and not is_alpha
                 and strat and strat.get("ascending")) else 1.0)
    metrics = {k: services._to_float(v) for k, v in res["metrics"].items()}
    bench_metrics = {k: services._to_float(v)
                     for k, v in res["bench_metrics"].items()}
    cost = _cost_payload(res.get("cost"))
    caliber = _backtest_caliber(
        req,
        universe=req.universe,
        leg=("fund" if is_fund else ("etf" if is_etf else "stock")),
        overrides=_leg_overrides,
        override_reasons=_leg_reasons,
        delivered=_leg_delivered,
        # 支路做不到的旋钮与腿做不到的旋钮合并（缺陷 KB）：基金腿只有一条路，不再叠支路判断。
        unsupported={**_leg_unsupported,
                     **({} if is_fund else _vector_leg_unsupported(req, long_short))},
        branch=None if is_fund else ("cash" if _cash_branch(req, long_short) else "vector"),
    )
    nav_points = services.series_to_points(res["nav"])
    bench_points = services.series_to_points(res["bench"])
    dd_points = services.series_to_points(res["drawdown"])
    last_signal = str(res["last_signal_date"].date()) if res["last_signal_date"] else None
    run_id = backtest_archive.save_run(
        kind="backtest",
        # 全部请求字段由 `_archive_params` 枚举（缺陷 FN），这里只补**生效值**：
        # 策略表合并后的方向/门/成本冲击项，以及实际跑的是哪个 factor。
        params=_archive_params(
            req,
            composite=is_composite,
            factor=("pred" if is_alpha
                    else ("composite" if is_composite else strat["factor"])),
            ascending=(req.alpha_ascending if is_alpha
                       else (False if is_composite else strat["ascending"])),
            alpha_library=(req.alpha_library if req.alpha_factor_id else None),
            long_short=long_short,
            short_n=short_n,
            short_cost_rate=short_cost_rate,
            industry_neutral=industry_neutral,
            # 行业上限的生效值也要落盘（缺陷 KE）：请求留空、策略表给 1 时，
            # 存档里的 `industry_cap=null` 会让这条 run 的口径无法重放。
            industry_cap=eff_industry_cap,
            adx_filter=adx_filter,
            min_score=min_score,
        ),
        metrics=metrics,
        bench_metrics=bench_metrics,
        nav=nav_points,
        bench=bench_points,
        drawdown=dd_points,
        holdings=json_safe(holdings.to_dict(orient="records")),
        trades=json_safe(res["trades"].to_dict(orient="records")),
        summary={
            "strategy": req.strategy, "universe": req.universe,
            "start": req.start, "end": req.end, "freq": req.freq,
            "composite": is_composite,
            "composite_name": req.composite_name,
            "alpha_factor_id": req.alpha_factor_id,
            "total_return": metrics.get("总收益"),
            "annual": metrics.get("年化收益"),
            "sharpe": metrics.get("夏普"),
            "excess_annual": metrics.get("超额年化"),
            "excess_sharpe": metrics.get("超额夏普"),
            "max_drawdown": metrics.get("最大回撤"),
            "last_signal_date": last_signal,
            # 成本口径随 run 落盘（缺陷 HM）：历史 run 里 `fee_total` 缺失即
            # 「当年没测成本」，与「成本为零」必须能区分开（纪律 79）。
            "fee_total": cost.get("fee_total"),
            "fee_annual_pct": cost.get("fee_annual_pct"),
            "fee_annual_pct_incl_borrow": cost.get("fee_annual_pct_incl_borrow"),
            # 缺陷 NP（§70.255）：成本率两个基都要落盘——`fee_annual_pct` 的分母是
            # **初始资本**（不随净值变，与同一行的 `annual`/`excess_annual` 不同基），
            # `fee_annual_pct_nav` 的分母是**平均净值**（与收益同基，判「吃掉多少收益」
            # 只能用这一列）。两者比值 = 平均净值/初始资本，亏钱窗口里历史列低估成本。
            "fee_annual_pct_nav": cost.get("fee_annual_pct_nav"),
            "nav_mean": cost.get("nav_mean"),
            "fee_cost_basis": cost.get("fee_cost_basis"),
            "borrow_fee_total": cost.get("borrow_fee_total"),
            "borrow_available": cost.get("borrow_available"),
            "fee_basis": cost.get("fee_basis"),
            "cost_branch": cost.get("branch"),
            "cost_available": cost.get("available"),
            # 缺陷 HO（§70.140）：成本列必须带换手列一起落盘。只看 `fee_annual_pct`
            # 会把「冻结组合」（`max_swaps=1`）读成「降本成功」，而那一列的全部信息
            # 在换手里（换手 0.196→0.001/日）。缺列时 `turnover_available=False`，
            # 与「换手为零」可区分（纪律 134）。
            "turnover_daily": cost.get("turnover_daily"),
            "turnover_annual": cost.get("turnover_annual"),
            "turnover_available": cost.get("turnover_available"),
        },
        data_version=data_version,
    )
    
    return {
        "run_id": run_id,
        "composite": is_composite,
        "composite_name": req.composite_name,
        "alpha_factor_id": req.alpha_factor_id,
        "long_short": long_short,
        "short_n": short_n,
        "short_cost_rate": short_cost_rate,
        "industry_neutral": industry_neutral,
        "use_financial": req.use_financial,
        "risk_neutral": req.risk_neutral,
        "risk_attribution": res.get("risk_attribution"),
        "brinson": brinson,
        "metrics": metrics,
        "bench_metrics": bench_metrics,
        # 成本读数随响应走（缺陷 HM）：修前 `res["cost"]` 到不了任何消费者。
        "cost": cost,
        "nav": nav_points,
        "bench": bench_points,
        "drawdown": dd_points,
        "holdings": json_safe(holdings.to_dict(orient="records")),
        "trades": json_safe(res["trades"].to_dict(orient="records")),
        "last_signal_date": last_signal,
        "factor_quality": quality,
        "screener_log": res.get("screener_log", []),
        # 缺陷 HG（§70.159）：pred 分数覆盖画像（两端缺口/占比）。修前覆盖守卫只打
        # stderr，「占比 63.3% 但前 1.15 年全空」这类读数在页面上完全看不出来。
        "pred_coverage": res.get("pred_coverage"),
        # 缺陷 JA（§70.161）：**最终分数矩阵**的覆盖画像（占比 / 两端缺口 / 首个有效日）。
        # 与上一行分两层：pred 说的是「素材有没有」，这里说的是「落点有没有」——
        # 长窗口因子（如 `ma_cross10_500`）在窗口开头必然全空，根本不经过 pred。
        "score_coverage": res.get("score_coverage"),
        # 缺陷 JZ（§70.175）：这次回测**实际生效**的交易规则画像。修前响应里只有读数，
        # 页面/存档都看不出「这套数字由哪套规则产生」（纪律 79：口径必须随读数走）。
        "caliber": caliber,
    }


# 缺陷 KA（§70.176）：这个装饰器**从来没有存在过**（`git log -S'@router.post("/compare")'`
# 零命中），于是 `backtest_compare` 是一段死代码：前端 `Dashboard.vue:307` 调
# `/api/backtest/compare`，而路由表里连 `/api/compare` 都没有（路由器前缀是 `/api`），
# 「策略对比」整页恒 404。路径按同族命名取 `/backtest/compare`
# （`/backtest/runs`、`/backtest/quantstats`、`/backtest/attribution` 都是这个形状），
# 既不新造前缀也直接对上既有调用方。
@router.post("/backtest/compare")
def backtest_compare(req: CompareRequest):
    if not req.strategies:
        return {"error": "请至少选择一个策略"}
    unknown = [s for s in req.strategies if _resolve_strategy(s) is None]
    if unknown:
        return {"error": f"未知策略: {unknown}"}
    for strategy_name in req.strategies:
        strategy_error = _validate_strategy_for_universe(
            strategy_name, req.universe)
        if strategy_error:
            return {"error": strategy_error}
    # 风险中性化需要成分行业映射，ETF 没有可靠来源（缺陷 FO）：与单策略页同一条前置拒绝，
    # 否则引擎会静默退化成市场中性（`prepare.py` 的覆盖度告警只到 stderr，页面上看不到）。
    if _is_etf(req.universe) and req.risk_neutral:
        return {"error": "ETF 当前没有可靠的成分行业映射，暂不支持风险中性化"}
    is_fund = _is_fund(req.universe)
    need_heavy = _is_etf(req.universe) or is_fund
    calc_start = _calc_start(req.start, req.warmup_days)
    codes = services.build_codes(req.universe, req.exclude_kechuang)
    data = services.load_data(start=calc_start, end=req.end, codes=codes,
                              need_panel=not is_fund, need_heavy=need_heavy)
    panel = None if is_fund else _load_panel_for(req.universe,
                                                 start=calc_start, end=req.end,
                                                 codes=codes)
    data_version = (str(data["fund_nav"]["date"].max().date())
                    if is_fund and len(data["fund_nav"])
                    else str(panel["date"].max().date()))
    etf_cost = _is_etf(req.universe) and req.buy_cost == trading_config.BUY_COST and req.sell_cost == trading_config.SELL_COST
    # 基金费率与主入口同源判定（缺陷 FL）：修前对比页的基金腿无条件吃
    # `FUND_BUY_COST/FUND_SELL_COST`，用户自定义的 buy_cost/sell_cost 静默不生效，
    # 而同一页的股票腿是认这两个字段的。
    fund_cost = is_fund and req.buy_cost == trading_config.BUY_COST and req.sell_cost == trading_config.SELL_COST
    # 生效费率各算一次，既喂引擎也喂口径画像（缺陷 KA，纪律 59）——与 /backtest 同源。
    eff_buy_cost = trading_config.ETF_BUY_COST if etf_cost else req.buy_cost
    eff_sell_cost = trading_config.ETF_SELL_COST if etf_cost else req.sell_cost
    # 口径画像（缺陷 KA / §70.176）：对比页修前每个 item 只有读数，看不出各腿吃的是哪套
    # 规则。`/backtest` 已带 `caliber`（JZ），同一路由族的这个入口必须同样带（纪律 61）。
    _cmp_leg = "fund" if is_fund else ("etf" if _is_etf(req.universe) else "stock")
    _cmp_overrides: dict[str, Any] = {}
    _cmp_reasons: dict[str, str] = {}
    _cmp_unsupported: dict[str, str] = {}
    _cmp_delivered: set[str] | None = None
    nm = services.get_name_map()
    if is_fund:
        nm = {**nm, **services.get_fund_name_map()}
    ind_map = services.get_industry_map()
    items = []
    bench_points = None
    bench_metrics = None
    # 每个策略**各自**的生效旋钮（缺陷 KE）：合并规则是「请求 > 策略表」，而策略表
    # 逐策略不同，所以画像/存档必须逐策略求值，不能提到循环外算一次（纪律 66）。
    effectives: list[dict] = []
    for sname in req.strategies:
        strat = _resolve_strategy(sname) or {}
        merged = _merge_strategy_params(req, strat)
        # 口径画像四格逐策略重置（缺陷 KE）：修前 `_cmp_overrides` 在循环外初始化，
        # 基金腿赋值后会被下一个策略继承 —— 那是「策略 A 的改写记到策略 B 头上」。
        _cmp_overrides = _strategy_supplied(req, merged, strat)
        _cmp_reasons = {k: _STRATEGY_TABLE_NOTE for k in _cmp_overrides}
        _cmp_unsupported = {}
        _cmp_delivered = None
        # ETF 腿与单策略页同一条前置拒绝（缺陷 KE）：策略表里带 `industry_cap` 的内置
        # 策略（如「冷门+行业分散」）在 ETF 上没有成分行业映射，不能静默退化成无约束。
        if (_is_etf(req.universe)
                and (merged["industry_cap"] or merged["industry_neutral"])):
            return {"error": "ETF 当前没有可靠的成分行业映射，"
                             f"策略「{sname}」的行业上限/行业中性在 ETF 上做不到"}
        if is_fund:
            fund_kw = dict(
                nav=data["fund_nav"], codes=codes, factor=strat["factor"],
                ascending=strat["ascending"], start=req.start, end=req.end,
                capital=req.capital, top_n=req.top_n, freq=req.freq,
                affordable=req.affordable, amount_q=req.amount_q,
                warmup_days=req.warmup_days, cash_mode=req.cash_mode,
                limit_flags=False, slippage_bps=req.slippage_bps,
                max_participation=req.max_participation,
                # 执行成本四项（缺陷 GF / §70.108）：场外基金不参与定价，但要传下去
                # 才会触发适配器的「已忽略」告警；修前这里按旧签名整组不传。
                spread_bps=req.spread_bps,
                min_commission=req.min_commission,
                impact_coef=req.impact_coef,
                impact_vol=req.impact_vol,
                max_weight=req.max_weight, lot_size=1,
                buy_cost=trading_config.FUND_BUY_COST if fund_cost else req.buy_cost,
                sell_cost=trading_config.FUND_SELL_COST if fund_cost else req.sell_cost,
                fund_names=services.get_fund_name_map(),
                # 调仓规则（缺陷 FB）：基金腿与股票腿同口径。
                buffer_ratio=req.buffer_ratio,
                no_trade_band=req.no_trade_band,
                sell_down_to_target=req.sell_down_to_target,
                weight_band=req.weight_band,
                # 风险承诺三件套（缺陷 FO / AGENTS 红线 3）：基金腿同样必须能表达，
                # 否则「同一个策略在不同资产类别上比」也是两套规则。
                max_swaps=req.max_swaps,
                reject_fallback=req.reject_fallback,
                position_scale=req.position_scale,
                # 选股数量 / 权重 / 波动率目标（缺陷 FY / §70.101）。
                selection_mode=req.selection_mode,
                selection_pct=req.selection_pct,
                min_positions=req.min_positions,
                max_positions=req.max_positions,
                weight_mode=req.weight_mode,
                vol_target_annual=req.vol_target_annual,
                vol_target_lo=req.vol_target_lo,
                vol_target_hi=req.vol_target_hi,
                vol_target_window=req.vol_target_window,
            )
            # 基金腿吃不到的旋钮必须可见（缺陷 GF / §70.108）。
            _warn_fund_leg_unsupported(req, fund_kw)
            # 口径画像四格（缺陷 KA）：与 /backtest 同一套派生方式，不另写判断。
            # `update` 而非赋值（缺陷 KE）：策略表补上的旋钮先记账，基金腿自己的
            # 生效值再覆盖同名字段，两处都不丢。
            _cmp_overrides.update({k: v for k, v in fund_kw.items()
                                   if k in _ENGINE_FIELDS})
            _cmp_reasons.update({**_FUND_KNOB_NOTES, **_FUND_LEG_FORCED_NOTES})
            _cmp_unsupported = {name: reason for name, _value, reason
                                in _fund_leg_unsupported(req, fund_kw)}
            _cmp_delivered = set(_cmp_overrides)
            res = run_fund_backtest(**fund_kw)
        else:
            res = run_backtest(
                panel=panel, codes=codes, factor=strat["factor"],
                ascending=strat["ascending"], start=req.start, end=req.end,
                capital=req.capital, top_n=req.top_n, freq=req.freq,
                affordable=req.affordable, amount_q=req.amount_q,
                warmup_days=req.warmup_days,
                cash_mode=req.cash_mode,
                limit_flags=req.limit_flags and not _is_etf(req.universe),
                # 选股池剔除 ST（缺陷 GG / §70.109）：对比页与单策略页同口径。
                exclude_st=req.exclude_st and not _is_etf(req.universe),
            # 选股池价格上界（缺陷 HS / §70.143）：ETF 无「低价池」业务语义（价格量级
            # 与个股不可比），与 exclude_st 同闸。
            price_ceiling=req.price_ceiling if not _is_etf(req.universe) else 0.0,
                slippage_bps=req.slippage_bps,
                max_participation=req.max_participation,
                max_weight=req.max_weight,
                spread_bps=req.spread_bps,
                min_commission=req.min_commission,
                lot_size=req.lot_size,
                buy_cost=eff_buy_cost,
                sell_cost=eff_sell_cost,
                # 行业约束的映射表判据与主入口同源（缺陷 FO/KF）：`risk_neutral` 也要成分行业，
                # 修前只看 `industry_cap` ⇒ 打开风险中性化时 ind_map 被丢成 None。
                # 生效值一律取 `merged`（请求 > 策略表），不再直接读 `strat`/`req`
                # —— 那是缺陷 KE：同一个策略名在两个入口跑的不是同一条策略。
                industry_map=ind_map
                if (merged["industry_cap"] or merged["industry_neutral"]
                    or req.risk_neutral) else None,
                industry_cap=merged["industry_cap"],
                long_short=bool(merged["long_short"]),
                short_n=merged["short_n"],
                short_cost_rate=merged["short_cost_rate"] or 0.0,
                industry_neutral=bool(merged["industry_neutral"]),
                # 事件/盈亏归因开关（缺陷 KE）：与单策略页同名字段，修前对比页没有
                # 入口 ⇒ 引擎恒吃 dataclass 默认 False，两页的「成本/成交明细」口径不同。
                analyze=req.analyze,
                adx_filter=req.adx_filter,
                chandelier_mult=req.chandelier_mult,
                chandelier_period=req.chandelier_period,
                regime_adx=req.regime_adx,
                regime_scale=req.regime_scale,
                execution_profile=(ETF_PROFILE if _is_etf(req.universe)
                                   else STOCK_PROFILE),
                # 调仓规则（缺陷 FB）：对比页与单策略页同口径。
                buffer_ratio=req.buffer_ratio,
                no_trade_band=req.no_trade_band,
                sell_down_to_target=req.sell_down_to_target,
                weight_band=req.weight_band,
                # 以下 12 个旋钮修前对比页**没有入口**（缺陷 FO / §70.93）：一律吃引擎
                # dataclass 默认（满仓 / 无换手上限 / 无冲击成本 / 无分数门槛 / 不中性化 /
                # 不筛因子）⇒ 与单策略页不是同一套规则。全部按请求值透传。
                impact_coef=req.impact_coef,
                impact_vol=req.impact_vol,
                min_score=req.min_score,
                use_financial=req.use_financial,
                risk_neutral=req.risk_neutral,
                use_screener=req.use_screener,
                screener_lookback=req.screener_lookback,
                screener_min_ic=req.screener_min_ic,
                screener_max_corr=req.screener_max_corr,
                max_swaps=req.max_swaps,
                reject_fallback=req.reject_fallback,
                position_scale=req.position_scale,
                # 选股数量 / 权重 / 波动率目标 / 记账口径（缺陷 FY / §70.101）：
                # 对比页要在同一套口径下比排序，13 个全传。
                selection_mode=req.selection_mode,
                selection_pct=req.selection_pct,
                min_positions=req.min_positions,
                max_positions=req.max_positions,
                weight_mode=req.weight_mode,
                vol_target_annual=req.vol_target_annual,
                vol_target_lo=req.vol_target_lo,
                vol_target_hi=req.vol_target_hi,
                vol_target_window=req.vol_target_window,
                adjust_corporate_actions=req.adjust_corporate_actions,
                bench_basis_cash=req.bench_basis_cash,
                statutory_stamp_duty=req.statutory_stamp_duty,
                statutory_fee_split=req.statutory_fee_split,
            )
            # ETF 腿那五条强制改写（缺陷 KA）：与 /backtest 的 `_ETF_LEG_FORCED_NOTES`
            # 同一份文案，不另写一套说法（纪律 100）。
            if _cmp_leg == "etf":
                _cmp_overrides.update({
                    "limit_flags": False, "exclude_st": False, "price_ceiling": 0.0,
                    "buy_cost": eff_buy_cost, "sell_cost": eff_sell_cost,
                })
                _cmp_reasons.update(_ETF_LEG_FORCED_NOTES)
        holdings = res["holdings"].copy()
        holdings["name"] = [nm.get(str(c), "") for c in holdings["code"]]
        if bench_points is None:
            bench_points = services.series_to_points(res["bench"])
            bench_metrics = {k: services._to_float(v)
                             for k, v in res["bench_metrics"].items()}
        items.append({
            "name": sname,
            "group": strat.get("group", ""),
            "desc": strat.get("desc", ""),
            "metrics": {k: services._to_float(v) for k, v in res["metrics"].items()},
            # 对比页是「哪个策略好」的决策面：成本不可见时，高换手策略的
            # 优势会被系统性高估（缺陷 HM，与 FB/FC 同一族口径分叉）。
            "cost": _cost_payload(res.get("cost")),
            "nav": services.series_to_points(res["nav"]),
            "drawdown": services.series_to_points(res["drawdown"]),
            "holdings": json_safe(holdings.to_dict(orient="records")),
            "trades": json_safe(res["trades"].to_dict(orient="records")),
            # 因子质量（`analyze=True`）：修前对比页只有引擎收得到、item 里没有这个键
            # ⇒ 打开开关后页面一位不变（缺陷 KF / 纪律 63）。降序策略翻符号。
            "factor_quality": _quality_payload(
                res.get("factor_quality"),
                -1.0 if strat.get("ascending") else 1.0),
            "last_signal_date": str(res["last_signal_date"].date()) if res["last_signal_date"] else None,
            # 口径画像随每个策略的读数走（缺陷 KA / §70.176）：对比页是「哪个策略好」的
            # 决策面，两腿口径不同时排序本身没有意义（纪律 62）。
            "caliber": _backtest_caliber(
                req, universe=req.universe, leg=_cmp_leg,
                overrides=_cmp_overrides, override_reasons=_cmp_reasons,
                delivered=_cmp_delivered,
                unsupported={
                    **_cmp_unsupported,
                    # 支路做不到的旋钮（缺陷 KB）：对比页同样可能被切到权重向量支路。
                    **({} if _cmp_leg == "fund"
                       else _vector_leg_unsupported(
                           req, bool(merged["long_short"]))),
                },
                branch=(None if _cmp_leg == "fund"
                        else ("cash" if _cash_branch(
                            req, bool(merged["long_short"])) else "vector"))),
        })
        effectives.append({
            "name": sname,
            # 每个策略的生效旋钮（缺陷 KE）：合并规则逐策略不同，存档只能逐策略记。
            **{k: merged[k] for k in (
                "industry_cap", "industry_neutral", "long_short",
                "short_n", "short_cost_rate", "adx_filter", "min_score")},
            "strategy_table": {k: strat[k] for k in (
                "industry_cap", "industry_neutral", "long_short",
                "short_n", "short_cost_rate", "adx_filter", "min_score")
                if k in strat},
        })
    run_id = backtest_archive.save_run(
        kind="compare",
        # 对比页同样必须记全（缺陷 FG/FN）：否则「哪个策略好」是在一套
        # 不可追溯的交易规则上比出来的。请求侧的枚举 + 每策略的生效旋钮
        # （`summary["effectives"]`，缺陷 KE —— 合并规则逐策略不同，
        # 一个全局 `params` 装不下）两件一起才够重放。
        params=_archive_params(req),
        bench_metrics=bench_metrics,
        nav=[{"name": it["name"], "points": it["nav"]} for it in items],
        drawdown=[{"name": it["name"], "points": it["drawdown"]} for it in items],
        holdings=[{"name": it["name"], "records": it["holdings"]} for it in items],
        trades=[{"name": it["name"], "records": it["trades"]} for it in items],
        summary={
            "universe": req.universe, "start": req.start, "end": req.end,
            "freq": req.freq,
            "strategies": [{
                "name": it["name"],
                "total_return": it["metrics"].get("总收益"),
                "annual": it["metrics"].get("年化收益"),
                "sharpe": it["metrics"].get("夏普"),
                "max_drawdown": it["metrics"].get("最大回撤"),
                "last_signal_date": it["last_signal_date"],
                "fee_annual_pct": it["cost"].get("fee_annual_pct"),
                # 缺陷 NP（§70.255）：对比页也要能给「占净值」那一列——
                # `fee_annual_pct` 的分母是初始资本，与同一行的 `annual` 不同基。
                "fee_annual_pct_nav": it["cost"].get("fee_annual_pct_nav"),
                "fee_basis": it["cost"].get("fee_basis"),
                # 缺陷 HO：对比页的成本必须带换手，否则「谁更省成本」里混着
                # 「谁更不交易」（§70.39）。
                "turnover_annual": it["cost"].get("turnover_annual"),
                "turnover_available": it["cost"].get("turnover_available"),
            } for it in items],
            # 逐策略生效旋钮（缺陷 KE）：同一个策略名在两个入口必须是同一条策略，
            # 存档要能回答「这一格读数是哪套规则跑的」。
            "effectives": effectives,
        },
        data_version=data_version,
    )
    return {"run_id": run_id, "items": items, "bench": bench_points,
            "bench_metrics": bench_metrics}


class SignalsRequest(StrictRequestModel):
    universe: str = _DEFAULT_UNIVERSE
    strategy: str = "低换手冷门"
    top_n: int = 10
    composite_weights: dict[str, float] | None = None
    composite_directions: dict[str, bool] | None = None
    long_short: bool | None = None
    short_n: int | None = None
    use_financial: bool = False
    # 缺陷 JC（§70.163）：股票池的板块开关此前是**字面量实参**
    # （`build_codes(universe, True)`），请求里没有字段 ⇒ 回测页取消勾选后
    # 最新名单仍按「只主板」出票，同一个策略在两处隔着一千多只票。
    exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG
    # 缺陷 JB（§70.162）：可买集合开关。回测页/交付门禁（`BACKTEST_EXCLUDE_ST` /
    # `AMOUNT_Q`）与生产推分链路都生效，而这条「最新名单」链路此前**一个字段都没有**
    # ⇒ 名单可能落在 ST 与 am20 最低那档上，`/signals/orders` 又直接把它变成隔夜单。
    exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST
    amount_q: float = trading_config.AMOUNT_Q
    # 缺陷 JL（§70.167）：可买集合的第三个开关（价格上界）。生产推分只留
    # 当日 close ≤ 10 元的票，名单不带上界 ⇒ 隔夜单落在实盘不推的价带上。
    price_ceiling: float = trading_config.GATE_PRICE_CEILING


# ── 事件类扫描腿真正生效的请求字段（缺陷 KN / §70.184）──
#
# `/backtest/sweep` 有四个模式，前两个走**事件引擎**（`core/walkforward.golden_cross_sweep`
# / `rolling_train_test_event`），后两个走因子 walk-forward。事件网格的形参只有
# `short_list` / `long_list` / `n_folds` / `top_n` / `max_weight` / `warmup_days` /
# `limit_flags` / `amount_q`，路由层只传了前四 + `capital` ⇒ `SweepRequest` 里
# **16 个字段有值、`save_run(params=...)` 原样记下、一次都没进过引擎**：
# `exclude_st` / `price_ceiling`（可买集合）、`buffer_ratio` / `no_trade_band`（调仓规则）、
# `engine_overrides`（透传通道，只做了键校验就被丢掉）、7 个策略表旋钮、
# `top_n_list` / `freq_list` / `strategy`、以及 `warmup_days`（只用于面板回看起点，
# 事件引擎恒用 400 天）。
#
# 这与 GH（`/attribution` 事件腿）是同一个病根，但后果更重：GH 的响应至少还带
# `caliber`，这里连画像都没有，归档却写着「剔 ST + 价格上界 10 元 + 免调带 0.25」
# ⇒ 「按 params 复现」复现的是另一套东西（纪律 59/63/79）。
#
# 名字不手写第二份（纪律 66）：生效集是本常量，其余字段由
# `_request_field_names(req)` **机械派生**为 unsupported，请求模型新增字段会自动出现。
SWEEP_EVENT_LEG_APPLIED: tuple[str, ...] = (
    "mode", "start", "end", "universe", "exclude_kechuang",
    "capital", "folds", "short_list", "long_list", "top_n",
)

# 逐项理由（纪律 73）：不写「不支持」三个字了事，要让读的人知道下一步该怎么做。
_SWEEP_EVENT_UNSUPPORTED_REASONS: dict[str, str] = {
    "exclude_st": (
        "不生效：事件腿的候选域 = 传入的 codes，引擎没有「逐日可买集合」裁剪层。"
        "静态按 codes 剔 ST 会把 ST 状态当成时不变常量（窗口内会摘帽/戴帽），"
        "所以只报不猜——要剔 ST 请先在股票池层面缩 universe。"
    ),
    "price_ceiling": (
        "不生效：同上，事件腿没有逐日价格上界裁剪，网格会买到任意价带"
        "（生产推分只留当日 close ≤ GATE_PRICE_CEILING 的票）。"
    ),
    "buffer_ratio": (
        "不生效：事件腿的调仓时机由策略 on_bar 决定，「缓冲位」只在主引擎的日频"
        "重排里实现（`core/engine/simulate.py`）。"
    ),
    "no_trade_band": (
        "不生效：免调带只在主引擎的日频重排里有实现，事件腿没有「今天要不要调」这一层。"
    ),
    "engine_overrides": (
        "不生效：`engine_passthrough` 只做键合法性校验，事件网格没有接收方——"
        "本分支只把 short_list/long_list/folds/top_n/capital 传下去。"
    ),
    "strategy": (
        "不生效：事件模式恒用双均线金叉（short×long 网格），不读 "
        "`strategies.registry` 策略表；`strategy` 只在 factor/rolling 模式生效。"
    ),
    "top_n_list": "不生效：只在 rolling（因子）模式使用。",
    "freq_list": "不生效：只在 rolling（因子）模式使用。",
    "warmup_days": (
        "部分生效：只用于面板回看起点（`_calc_start`），事件引擎的预热恒为 400 天，"
        "与本字段的值无关。"
    ),
}

_SWEEP_EVENT_UNSUPPORTED_FALLBACK = (
    "不生效：事件腿只认 short_list/long_list/folds/top_n/capital，"
    "该字段在事件网格里没有落点。"
)

# 策略表旋钮的统一理由（`strategies.registry` 只在 factor/rolling 模式被读）。
for _knob in ("industry_cap", "industry_neutral", "long_short", "short_n",
              "short_cost_rate", "adx_filter", "min_score"):
    _SWEEP_EVENT_UNSUPPORTED_REASONS.setdefault(
        _knob, "不生效：策略表旋钮，事件网格固定走 make_golden_cross(short, long)，"
               "不读 `strategies.registry`。")
del _knob


def _sweep_event_caliber(req) -> dict:
    """事件类扫描腿的口径画像（缺陷 KN / §70.184）。

    与 GH 的 `_event_leg_caliber` 同一个渲染契约（`_backtest_caliber` 是唯一构造点，
    纪律 104/KC），差别只在「做不到的清单」由请求字段**机械派生**：
    `SWEEP_EVENT_LEG_APPLIED` 之外的每个字段都进 `unsupported` 与 `not_delivered`。

    顺带打一条可见告警（纪律 79）：用户**显式**设了某个事件腿做不到的旋钮时，
    静默忽略会让他得出「这个旋钮没用」并据此改研究路线。
    """
    applied = set(SWEEP_EVENT_LEG_APPLIED)
    explicit = set(getattr(req, "model_fields_set", None) or ())
    dropped = [name for name in _request_field_names(req) if name not in applied]
    unsupported = {
        name: _SWEEP_EVENT_UNSUPPORTED_REASONS.get(
            name, _SWEEP_EVENT_UNSUPPORTED_FALLBACK)
        for name in dropped
    }
    requested = sorted(n for n in dropped if n in explicit)
    if requested:
        print(f"[sweep] mode={getattr(req, 'mode', '?')} 事件腿做不到这些旋钮，"
              f"本次读数**不含**它们：{', '.join(requested)}（缺陷 KN，docs §70.184）",
              file=sys.stderr)
    caliber = _backtest_caliber(
        req, universe=req.universe, leg="event",
        delivered=applied, unsupported=unsupported,
        include_engine_only=False, branch="cash",
    )
    # `_backtest_caliber` 的 `not_delivered` 只看引擎字段；事件腿丢掉的多数是
    # 非引擎字段（策略表旋钮/透传通道/池开关），必须在这里补全，否则画像自己
    # 也说不出「这次读数缺了什么」。
    caliber["not_delivered"] = sorted(dropped)
    return caliber


class SweepRequest(StrictRequestModel):
    mode: str = "event"  # event=双均线金叉参数扫描, factor=因子策略 walk-forward
    start: str
    end: str
    # 股票池 / 历史预热（缺陷 FF）：`sweep()` 的**第一行**就是
    # `_calc_start(req.start, req.warmup_days)`、紧接着 `services.build_codes(req.universe, …)`，
    # 而这两个字段此前从未在本模型里声明 ⇒ 每次调用都 `AttributeError` → 整页 500
    # （「参数稳健性」四个模式全部不可用，而界面只把它显示成一行错误文案）。
    # 同时 `codes` 曾硬编码成 `services.build_codes("科技TMT", True)`：即便字段补齐，
    # `universe` 也只决定面板口径、不决定股票池 ⇒ 换池必然池/面板错配。
    universe: str = _DEFAULT_UNIVERSE
    exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG
    warmup_days: int | None = trading_config.WARMUP_DAYS
    capital: float = 50000.0
    folds: int = 4
    short_list: list[int] = [3, 5, 8, 10, 13]
    long_list: list[int] = [10, 20, 30, 60]
    top_n: int = 3
    strategy: str = "双均线多头 5/20"
    top_n_list: list[int] = [3, 5]  # rolling 训练-测试：训练期候选持仓数
    freq_list: list[str] = ["monthly"]  # rolling 训练-测试：候选调仓频率
    # 调仓规则（缺陷 FB/FC）：默认取配置中心量产口径，与 /run 主回测同一套；
    # 显式传 0.0 / 0.0 可回到「严格 top-N、每次重排」的旧口径。
    buffer_ratio: float = trading_config.BACKTEST_BUFFER_RATIO
    no_trade_band: float = trading_config.BACKTEST_NO_TRADE_BAND
    # 选股池剔除 ST（缺陷 GG / §70.109）：与主回测/对比/quantstats 同一默认
    # （生产名单口径）。本分页的 **factor / rolling 两个模式**走 `core/walkforward.py`，
    # 旋钮经 `engine_overrides` 透传（白名单从 `BacktestConfig` 派生，不在这里手写）。
    # **event / rolling_event 两个模式不生效**（缺陷 KN / §70.184）：事件网格没有候选域
    # 裁剪层，`_sweep_event_caliber` 会把它列进 `unsupported` 并随读数返回。
    exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST
    # 选股池价格上界（缺陷 HS / §70.143）：与主回测/对比/quantstats 同一默认
    # （生产推分口径 close ≤ 10 元）。同样只在 factor / rolling 模式生效（缺陷 KN）。
    price_ceiling: float = trading_config.GATE_PRICE_CEILING
    # 策略表旋钮（缺陷 KL / §70.182）：「参数稳健性」分页与主回测页跑的是**同一条策略**，
    # 而策略表里 `多空动量 20 日` / `多空低换手` 定义了 `long_short/short_n/short_cost_rate`、
    # `冷门+行业分散` 定义了 `industry_cap`。修前这 5 个字段在本模型里一个都没有，
    # 扫描页也就从不调用 `_merge_strategy_params` ⇒ **同名策略在两页是两个组合**
    # （实测 `多空动量 20 日` 两折 `annual` −34.5% vs −88.5%、`end_nav` 0.804 vs 0.336）。
    # 语义与 `BacktestRequest` 完全一致：`None` = 让策略表说话，给了值 = 请求压过策略表
    # （`_merge_strategy_params` 唯一实现，本模型只是把字段补齐）。
    industry_cap: int | None = None
    industry_neutral: bool | None = None
    long_short: bool | None = None
    short_n: int | None = None
    short_cost_rate: float | None = None
    # `adx_filter` / `min_score` 同族：`_merge_strategy_params` 的合并规则里本来就有它们
    # （策略表 `双均线多头 20/30 ADX25` 定义 `adx_filter=25`），本模型不给字段 ⇒ 合并规则
    # 连调用都调不起来（`req.adx_filter` 直接 AttributeError），引擎更拿不到值。
    adx_filter: float | None = None
    min_score: float | None = None
    # 引擎旋钮开放透传（缺陷 FW，§70.99）：本模型只有 16 个字段，而主回测页
    # `BacktestRequest` 有 54 个、引擎 `BacktestConfig` 有 70 个 ⇒ 修前「参数稳健性」
    # 分页连 `position_scale`（AGENTS 红线 1 里唯一实证有效的回撤控制手段）都传不进来。
    # 键白名单由 `core.walkforward.engine_passthrough` 从 `BacktestConfig` **派生**，
    # 引擎加字段这里自动支持；未知键与冲突键显式报错（不静默丢弃）。
    engine_overrides: dict[str, Any] = Field(default_factory=dict)

    @field_validator("end")
    @classmethod
    def _fill_missing_end(cls, v: str) -> str:
        """空 `end` 直接补成今天（缺陷 FF）。

        前端「参数稳健性」分页的 `sweep.end` 默认值曾是 `''`，而 `end` 是必填 `str`
        ⇒ `''` 合法通过校验，随后 `services.load_data(end='')` /
        `split_windows(start, '')` 才炸；补在这里比在每个调用点判空更可靠。
        """
        import datetime as _dt

        return v or _dt.date.today().isoformat()


class AttributionRequest(StrictRequestModel):
    """事件策略回测 + Brinson 归因的请求。

    注意：本模型里有 4 个字段在事件腿上**结构性不落地**（`amount_q`/`affordable`/
    `cash_mode`/`max_weight`，逐项原因见 `EVENT_LEG_UNSUPPORTED_KNOBS`）——它们是从
    主回测页照抄过来的字段，保留是为了前端不必分叉表单，但读数一概不含其影响；
    响应里的 `caliber` 会把「引擎实际口径」与「原因」一起带回（缺陷 GH / §70.110）。
    """

    code: str
    strategy: str
    universe: str = _DEFAULT_UNIVERSE
    capital: float = trading_config.COMPARE_CAPITAL
    start: str
    end: str
    exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG
    affordable: bool = True
    amount_q: float = trading_config.AMOUNT_Q
    warmup_days: int | None = trading_config.WARMUP_DAYS
    cash_mode: bool = trading_config.CASH_MODE
    limit_flags: bool = trading_config.LIMIT_FLAGS
    max_weight: float | None = None
    lot_size: int = trading_config.LOT_SIZE
    slippage_bps: float = trading_config.SLIPPAGE_BPS
    max_participation: float = trading_config.MAX_PARTICIPATION
    buy_cost: float = trading_config.BUY_COST
    sell_cost: float = trading_config.SELL_COST


# 事件腿（事件驱动引擎 + Brinson 归因）**结构性做不到**的旋钮（缺陷 GH / §70.110）。
# 纪律 73：结构性不支持 = 常量表 + 逐项原因，不允许静默丢弃；纪律 63：参数有值 ≠ 生效。
# 键=请求模型字段名，值=(引擎实际口径, 原因)。放宽任何一条前先确认真能表达，
# 否则「输入框改了、净值一位不变」会再一次被当成「这个旋钮没用」。
EVENT_LEG_UNSUPPORTED_KNOBS: dict[str, tuple[str, str]] = {
    "amount_q": (
        "不生效（候选域=传入的 codes，不做 am20 分位剔除）",
        "事件引擎的候选域由策略类 on_bar 决定，引擎只负责执行；am20 分位剔除只在"
        "主引擎 core/engine/simulate.py 实现（缺陷 FH / §70.86）。需要流动性过滤时，"
        "策略里用 bar.am20 自己筛。",
    ),
    "affordable": (
        "不生效（事件腿不做「一手买得起」候选域过滤）",
        "该过滤器是主引擎 weight/signal 支路的候选域裁剪（core/engine/simulate.py:471），"
        "事件腿没有候选域这一层；价格在策略里可见（bar.close/open），要筛就由策略筛。",
    ),
    "cash_mode": (
        "恒为现金账本撮合（无法切到权重向量支路）",
        "主引擎 cash_mode 在「现金账本撮合」与「权重向量」两条支路间切换"
        "（core/engine/prepare.py:380）；事件引擎只有现金账本一条路"
        "（order_target_pct → 整手撮合 → 拒单），传 False 无法表达。",
    ),
}

# 事件腿**确实生效**的旋钮（唯一展开点就在这一张表里，新增键必须同时加进
# `_event_leg_kwargs`，否则又是一次空转）。
EVENT_LEG_APPLIED_KNOBS: tuple[str, ...] = (
    "capital", "warmup_days", "limit_flags", "lot_size", "slippage_bps",
    "max_participation", "buy_cost", "sell_cost",
)


def _event_strategy_with_knobs(strategy_class, max_weight: float | None = None):
    """把请求里的策略级旋钮落到策略类上（缺陷 GH / §70.110）。

    `max_weight` 不是 `run_event_backtest` 的参数，而是策略类的类属性
    （`core/event_engine/strategies.py:14/65`，由 `on_bar` 里的 `self.max_weight`
    读取）⇒ 修前这个输入框保存成功、归因/回测结果一位不变（纪律 63）。
    用动态子类覆盖而不是改原类：`EVENT_STRATEGIES` 来自用户临时模块，直接改类属性
    会把同一次请求的改动带到下一次。
    策略类没有该属性时**不静默忽略**，由 `_event_leg_caliber` 报为不支持。
    """
    if max_weight is None or not hasattr(strategy_class, "max_weight"):
        return strategy_class
    return type(
        f"{strategy_class.__name__}__knobs",
        (strategy_class,),
        {"max_weight": float(max_weight)},
    )


def _event_leg_caliber(req: "AttributionRequest", strategy_class) -> dict:
    """事件腿口径画像（缺陷 GH 建立；KC 起与主回测页**同一形状**）。

    修前这里是另一套形状：`applied` + `unsupported` 的值是 `{engine, reason}` dict，而
    `/backtest` 是 `rules`/`forced` + 字符串理由 ⇒ 同一路由族的两个入口无法共用渲染器
    （纪律 104），页面要为每个入口各写一套文案（纪律 100）。现在统一由 `_backtest_caliber`
    产出，事件腿的差异只体现在四格内容上：

    * `delivered` = `EVENT_LEG_APPLIED_KNOBS`（事件引擎签名里真有的）+ 策略类上真能落地的
      `max_weight`；
    * `unsupported` = 3 个结构性旋钮（`EVENT_LEG_UNSUPPORTED_KNOBS`）+ 策略类没有
      `max_weight` 时的那一项，值一律是 `引擎实际口径｜原因` 字符串（与 stderr 告警同一段
      文字，两处不会说法不一）；
    * `max_weight` 未设置时报 `forced`（请求没给 → 实际吃类属性默认值），而不是往 `value`
      里塞一句中文 —— 那会让 `value` 有时数字有时字符串，消费方无法统一处理（纪律 61）；
    * `engine_only` 传 `False`：事件腿根本不吃 `run_backtest` 那套旋钮，把五十来个 dataclass
      默认值列出来会被读成「那些默认值在这条腿上生效了」（`leg`/`branch` 已说清是另一个引擎）。
    * `branch="cash"`：事件引擎只有现金账本一条撮合路（GH 已定位），这句必须显式说。
    """
    delivered = set(EVENT_LEG_APPLIED_KNOBS)
    unsupported = {
        key: f"{engine_side}｜{reason}"
        for key, (engine_side, reason) in EVENT_LEG_UNSUPPORTED_KNOBS.items()
    }
    overrides: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    has_knob = hasattr(strategy_class, "max_weight")
    if has_knob:
        delivered.add("max_weight")
        if req.max_weight is None:
            overrides["max_weight"] = strategy_class.max_weight
            reasons["max_weight"] = (
                "请求未设置 max_weight，事件腿沿用策略类的类属性默认值"
                f"（{strategy_class.__name__}.max_weight）")
    else:
        unsupported["max_weight"] = (
            f"不生效（{strategy_class.__name__} 没有 max_weight 类属性）｜"
            "策略类没有该属性时引擎没有可覆盖的落点；权重完全由 on_bar 里的 "
            "order_target_pct/optimize_* 决定，请在策略代码里限权。"
        )
    return _backtest_caliber(
        req, universe=req.universe, leg="event",
        overrides=overrides, override_reasons=reasons,
        delivered=delivered, unsupported=unsupported,
        branch="cash", include_engine_only=False,
    )


def _compute_signals(universe, strategy, top_n, composite_weights=None,
                     composite_directions=None, long_short=None, short_n=None,
                     use_financial=False,
                     exclude_st: bool | None = None,
                     amount_q: float | None = None,
                     price_ceiling: float | None = None,
                     exclude_kechuang: bool | None = None):
    is_composite = bool(composite_weights)
    strat = None if is_composite else _resolve_strategy(strategy)
    if not is_composite:
        strategy_error = _validate_strategy_for_universe(strategy, universe)
        if strategy_error:
            return None, {"error": strategy_error}
    composite_error = _validate_composite_for_universe(
        composite_weights, universe)
    if composite_error:
        return None, {"error": composite_error}
    # 缺陷 JE（§70.165）：组合分支里 `strat` 恒为 None，修前这里无条件
    # `strat.get(...)` ⇒ POST /api/signals 带 `composite_weights` 必抛
    # AttributeError（HTTP 500）——「组合因子 → 出名单」这条路整条不可用，
    # 而前端 Composite.vue 的「按当前组合刷新」正好走它。
    # 组合口径没有策略字典，多空腿只能由请求显式给（默认纯多头）。
    _strat = strat or {}
    if long_short is None:
        long_short = bool(_strat.get("long_short", False))
    if short_n is None:
        short_n = _strat.get("short_n")
    # 缺陷 JC（§70.163）：股票池板块开关此前是**字面量实参** `True`——
    # 回测页取消勾选后（`BacktestRequest.exclude_kechuang=False`）名单仍只出主板，
    # 同一个策略在两处隔着一千多只票，而页面从不告诉用户（纪律 79）。
    # 必须在**加载面板之前**定下来：`codes` 参与 `load_signal_panel`。
    if exclude_kechuang is None:
        exclude_kechuang = trading_config.BACKTEST_EXCLUDE_KECHUANG
    codes = services.build_codes(universe, bool(exclude_kechuang))
    if _is_fund(universe) or _is_etf(universe):
        panel = _load_panel_for(universe)
    else:
        try:
            panel = load_signal_panel(codes)
        except Exception as exc:
            print(f"[signals] 流式面板加载失败，回退普通加载: {exc}", file=sys.stderr)
            panel = _load_panel_for(universe, codes=codes)
    _asset_type = "fund_nav" if _is_fund(universe) else ("etf" if _is_etf(universe) else "stock")
    # 缺陷 HG（§70.159）：这份名单可能来自陈旧的 pred（右端比面板早几天），
    # 覆盖画像与名单同响应下发，页面才能标出「名单日期」与「面板日期」的差。
    sig_cov: dict = {"used": False}
    # 缺陷 JA（§70.161）：落点覆盖（最后一个截面有几只票有分数）与 pred 覆盖分开两栏。
    sig_score_cov: dict = {"used": False}
    # 缺陷 JB（§70.162）：可买集合收窄（ST / am20 分位）此前这条链路一条都没带。
    # `None` = 调用方没传 ⇒ 用配置中心默认值（与回测页/门禁同一个口径，纪律 76）。
    if exclude_st is None:
        exclude_st = trading_config.BACKTEST_EXCLUDE_ST
    if amount_q is None:
        amount_q = trading_config.AMOUNT_Q
    # 缺陷 JL（§70.167）：可买集合的**第三个**开关（价格上界）。JB 补了 ST/流动性，
    # 生产推分与回测页还有「当日 close ≤ GATE_PRICE_CEILING」这一条，这条链路此前
    # 一个字段都没有 ⇒ 名单与回测读数不同池。实测科技TMT top10 有 7~9 只越界。
    # ETF/场外基金没有「低价池」语义（基金净值/场内价都可能是几十元），
    # 与 `core/paper/rebalance.py` 同做法：非股票腿恒传 0.0（不过滤）。
    if price_ceiling is None:
        price_ceiling = trading_config.GATE_PRICE_CEILING
    _is_fund_like = _is_fund(universe) or _is_etf(universe)
    if _is_fund_like:
        price_ceiling = 0.0
    sig_caliber: dict = {"used": False}
    sig, sig_date = latest_signals(
        panel, codes,
        "composite" if is_composite else strat["factor"],
        False if is_composite else strat["ascending"],
        top_n=top_n,
        factor_weights=composite_weights,
        factor_directions=composite_directions,
        long_short=long_short,
        short_n=short_n,
        use_financial=use_financial,
        asset_type=_asset_type,
        coverage_out=sig_cov,
        score_cov_out=sig_score_cov,
        exclude_st=bool(exclude_st),
        amount_q=float(amount_q),
        price_ceiling=float(price_ceiling),
        caliber_out=sig_caliber,
    )
    sig_caliber["used"] = True
    nm = services.get_name_map()
    if _is_fund(universe):
        nm = {**nm, **services.get_fund_name_map()}
    items = json_safe(sig.to_dict(orient="records"))
    for it in items:
        it["name"] = nm.get(str(it["code"]), "")
    return {
        "signal_date": str(sig_date.date()),
        "factor": "composite" if is_composite else strat["factor"],
        "ascending": False if is_composite else strat["ascending"],
        "composite": is_composite,
        "pred_coverage": sig_cov,
        # 缺陷 JA（§70.161）：名单空不空是「落点」的事——`last_row_finite=0`
        # 说明最后那个截面**一只票都没有分数**（因子窗口太长 / 掩码剔空），
        # 而 `pred_coverage` 可能显示全覆盖（pred 根本不是这个名单的素材）。
        "score_coverage": sig_score_cov,
        # 缺陷 JB（§70.162）：这份名单收窄了什么（ST / am20 分位 / 剔掉几只）随名单走。
        "caliber": sig_caliber,
        # 缺陷 JC（§70.163）：**股票池本身**也是口径（`exclude_kechuang` 决定的是池，
        # 不是选股规则）。名单不带它，用户无法判断这份名单与回测读数的池是不是同一份。
        "pool": {
            "universe": universe,
            "exclude_kechuang": bool(exclude_kechuang),
            "n_codes": len(codes),
        },
        "items": items,
    }, None


@router.get("/signals")
def signals(universe: str = _DEFAULT_UNIVERSE, strategy: str = "低换手冷门", top_n: int = 10,
            composite_weights: str | None = None, composite_directions: str | None = None,
            long_short: bool | None = None, short_n: int | None = None,
            use_financial: bool = False,
            exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST,
            amount_q: float = trading_config.AMOUNT_Q,
            price_ceiling: float = trading_config.GATE_PRICE_CEILING,
            exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG):
    weights = json.loads(composite_weights) if composite_weights else None
    directions = json.loads(composite_directions) if composite_directions else None
    data, err = _compute_signals(universe, strategy, top_n, weights, directions,
                                 long_short, short_n, use_financial,
                                 exclude_st=exclude_st, amount_q=amount_q,
                                 price_ceiling=price_ceiling,
                                 exclude_kechuang=exclude_kechuang)
    return err if err is not None else data


@router.post("/signals")
def signals_post(req: SignalsRequest):
    data, err = _compute_signals(
        req.universe, req.strategy, req.top_n,
        req.composite_weights, req.composite_directions,
        req.long_short, req.short_n, req.use_financial,
        exclude_st=req.exclude_st, amount_q=req.amount_q,
        price_ceiling=req.price_ceiling,
        exclude_kechuang=req.exclude_kechuang)
    return err if err is not None else data


class SignalOrderRequest(StrictRequestModel):
    """信号 → 隔夜订单单请求。

    持仓来源二选一：account_id（模拟盘账户，含 avg_cost → 止损触发价）
    或 holdings（手动输入 [{code, shares, avg_cost}]）；都缺省视为空仓。
    """
    universe: str = _DEFAULT_UNIVERSE
    strategy: str = "低换手冷门"
    top_n: int = 10
    composite_weights: dict[str, float] | None = None
    composite_directions: dict[str, bool] | None = None
    long_short: bool | None = None
    short_n: int | None = None
    use_financial: bool = False
    capital: float = 100000.0
    max_weight: float = 0.25
    lot_size: int = trading_config.LOT_SIZE
    buy_cost: float = trading_config.BUY_COST
    sell_cost: float = trading_config.SELL_COST
    limit_buffer_pct: float = 0.02   # 建议限价缓冲: 买 close*(1+b) / 卖 close*(1-b)
    stoploss_pct: float = 0.07       # 止损条件单触发价: avg_cost*(1-该值)
    account_id: int | None = None
    holdings: list[dict] | None = None
    # 缺陷 JC（§70.163）：股票池板块开关（真下单链路必须与回测页同池）。
    exclude_kechuang: bool = trading_config.BACKTEST_EXCLUDE_KECHUANG
    # 缺陷 JB（§70.162）：这条链路把名单变成**真隔夜单**，可买集合必须与回测/门禁同口径。
    exclude_st: bool = trading_config.BACKTEST_EXCLUDE_ST
    amount_q: float = trading_config.AMOUNT_Q
    # 缺陷 JL（§70.167）：价格上界同样是可买集合——真下单链路漏了它，
    # 名单里那些 >10 元的票会被直接算成「买入 N 股」的隔夜单。
    price_ceiling: float = trading_config.GATE_PRICE_CEILING


def _finite_price(*candidates: Any) -> float | None:
    """按顺序取第一个**有限且为正**的价格；缺键 / `None` / NaN / inf / ≤0 一律 `None`。

    缺陷 NM（§70.252）：修前这张订单表的价格全走真值回落 ——
    `float(it.get("close") or 0.0)`。两处病：

    1. **`float("nan")` 在 Python 里是真值**，`or 0.0` 拦不住它 ⇒ NaN 原样进
       `_buy_shares` 的 `int(capital * pct // (px * (1 + cost)) // lot)`，
       抛 `ValueError: cannot convert float NaN to integer` ⇒ **整条
       `/api/signals/orders` 500**（一只停牌票让整份下单表消失）；`inf` 更远一步，
       它躲过整数运算，直接进响应体，FastAPI 的 JSON 编码器（`allow_nan=False`）
       再抛 `ValueError` ⇒ 同样 500。
    2. **真缺值（键缺 / `None`）被读成 0 元** ⇒ 下游印「资金不足一手」+
       `target_value: 0`，把「这只票今天没有价格」报成「你的钱不够买一手」；
       `avg_cost` 缺值则印 `0.00` 成本（纪律 305：缺值不许伪装成某个具体读数）。

    `NaN` 在这里不是假设：`load_signal_panel` → `pivot("close")` 对**当日无行情**
    （停牌 / 退市 / 未上市）的票给出 NaN，而持仓侧的补查正是把这列原样塞进价格表。
    """
    for v in candidates:
        if v is None:
            continue
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f) and f > 0:
            return f
    return None


@router.post("/signals/orders")
def signal_orders(req: SignalOrderRequest):
    """把最新信号变成可挂隔夜单的订单清单（T-1 收盘信号 → T 开盘竞价成交）。

    输出: 买入(权重/股数/预计金额/建议限价)、卖出(离场原因/现价/盈亏)、
    止损条件单触发价、继续持有。挂单后无需看盘。
    """
    data, err = _compute_signals(
        req.universe, req.strategy, req.top_n, req.composite_weights,
        req.composite_directions, req.long_short, req.short_n, req.use_financial,
        exclude_st=req.exclude_st, amount_q=req.amount_q,
        price_ceiling=req.price_ceiling,
        exclude_kechuang=req.exclude_kechuang)
    if err:
        return {"error": err}
    # 订单单只做纯多头（空头腿不适合散户隔夜单场景）
    items = [it for it in data.get("items", []) if it.get("side", "多") == "多"]
    if not items:
        return {"error": "最新信号为空"}
    n = len(items)
    weight = min(1.0 / n, max(req.max_weight, 0.01))

    # ---- 持仓来源 ----
    from core.instruments import normalize_code
    held: dict[str, dict] = {}
    if req.account_id is not None:
        try:
            from core.paper.details import account_positions
            for r in account_positions(int(req.account_id)):
                c = normalize_code(r["code"])
                if float(r.get("shares") or 0) > 0:
                    held[c] = {"shares": float(r["shares"]),
                               "avg_cost": float(r.get("avg_cost") or 0.0)}
        except Exception as exc:
            return {"error": f"读取模拟盘持仓失败: {type(exc).__name__}: {exc}"}
    elif req.holdings:
        for r in req.holdings:
            c = normalize_code(r.get("code", ""))
            if c and float(r.get("shares") or 0) > 0:
                held[c] = {"shares": float(r["shares"]),
                           "avg_cost": float(r.get("avg_cost") or 0.0)}

    target_codes = [normalize_code(it["code"]) for it in items]
    # 缺陷 NM（§70.252）：价格表只收**有限且为正**的价格，缺值/NaN/inf 不入表
    # （`close_map` 的「在不在」从此等价于「有没有可用价格」，下面的 `missing`
    # 才真的表示「缺价格」而不是「键不在」）。
    close_map: dict[str, float] = {}
    for it in items:
        _px = _finite_price(it.get("close"))
        if _px is not None:
            close_map[normalize_code(it["code"])] = _px
    nm = services.get_name_map()

    # 持仓现价补查（信号 items 只含目标股）
    missing = [c for c in held if c not in close_map]
    if missing:
        try:
            hp = load_signal_panel(missing)
            last = hp[hp["date"] == hp["date"].max()]
            for c, px in zip(last["code"].astype(str).map(normalize_code),
                             last["close"]):
                _px = _finite_price(px)
                if _px is not None:
                    close_map.setdefault(str(c), _px)
        except Exception as exc:
            print(f"[signals/orders] 持仓现价补查失败: {exc}", file=sys.stderr)

    lot = max(int(req.lot_size), 1)

    def _buy_shares(px: float | None, pct: float) -> int:
        if px is None:
            return 0
        return int(req.capital * pct // (px * (1 + req.buy_cost)) // lot) * lot

    buys, holds, unknown_price = [], [], []

    def _note_unknown(c: str) -> None:
        if c not in unknown_price:
            unknown_price.append(c)

    for it in items:
        c = normalize_code(it["code"])
        px = close_map.get(c)
        base = {"code": c, "name": it.get("name") or nm.get(c, ""),
                "score": it.get("score"), "close": px,
                "turnover": it.get("turnover"), "weight": round(weight, 4)}
        if c in held:
            holds.append({**base, "shares": int(held[c]["shares"]),
                          "action": "继续持有"})
            continue
        if px is None:
            # 没有价格 ⇒ 生成不出股数/限价，也必须**说清是价格缺失**，
            # 不许落到「资金不足一手」那一侧（缺陷 NM）
            _note_unknown(c)
            buys.append({**base, "shares": 0, "action": "价格缺失，未生成订单",
                         "target_value": None, "limit_price": None})
            continue
        sh = _buy_shares(px, weight)
        buys.append({**base, "shares": sh,
                     "action": "买入" if sh > 0 else "资金不足一手",
                     "target_value": round(sh * px, 2),
                     "limit_price": round(px * (1 + req.limit_buffer_pct), 2) if px else None})

    sells, stoploss = [], []
    for c, pos in held.items():
        px = close_map.get(c)
        # 成本同样是三态：缺值不许写成 0.00 元成本（缺陷 NM）
        cost = _finite_price(pos.get("avg_cost"))
        pnl = round(px / cost - 1, 4) if (px is not None and cost is not None) else None
        if c not in target_codes:
            if px is None:
                _note_unknown(c)
            sells.append({"code": c, "name": nm.get(c, ""),
                          "shares": int(pos["shares"]), "close": px,
                          "pnl_pct": pnl,
                          "limit_price": round(px * (1 - req.limit_buffer_pct), 2) if px is not None else None,
                          "reason": "不在最新目标持仓"})
        stoploss.append({"code": c, "name": nm.get(c, ""),
                         "shares": int(pos["shares"]), "avg_cost": cost,
                         "close": px, "pnl_pct": pnl,
                         "trigger_price": round(cost * (1 - req.stoploss_pct), 2) if cost is not None else None})

    return {
        "signal_date": data.get("signal_date"),
        "strategy": data.get("factor"),
        "universe": req.universe,
        "capital": req.capital, "weight": round(weight, 4),
        "n_held": len(held),
        "buys": buys, "sells": sells, "holds": holds, "stoploss": stoploss,
        # 缺陷 NM（§70.252）：哪些票「今天没有可用价格」必须随单子交出去——
        # 修前这些票要么让整份订单 500，要么被印成「资金不足一手」。
        "unknown_price": unknown_price,
        # 缺陷 JL（§70.167）：隔夜单也必须带口径——这份订单是在哪个可买集合上生成的
        # （ST / am20 分位 / 价格上界 / 股票池），否则用户无法复核单子与回测是否同池。
        "caliber": data.get("caliber"),
        "pool": data.get("pool"),
        "notes": [
            "买入按 T 开盘集合竞价成交: 限价=收盘×(1+缓冲)，开盘高于限价自动放弃",
            "卖出限价=收盘×(1-缓冲)，防止竞价砸跌停价成交",
            "止损条件单触发价=成本×(1-止损%)，委托价请再留 2% 滑点空间",
            "价格缺失（停牌 / 无当日行情）的票不会生成单子，也不会按 0 元计价",
        ],
    }


# ── 实时信号页的可买集合（缺陷 KM / §70.183；单一实现已收口到 core/buyable.py，缺陷 KO）──
# 修前 `alpha_signals` 只做 `raw.dropna().sort_values()[:top_n]`：**先取前 N 名、
# 再没有任何掩码**。而生产推分 `predict_ml_composite` 是「先剔 ST + 限板块 + 低价池，
# 再取名次」⇒ 同一批分数在信号页与实盘名单上是两个集合（纪律 76 的第三次命中）。
# 掩码实现已抽到 `core.buyable`（缺陷 KO 发现运营总览页 `_latest_watchlist` 又写了一份只掩板块的弱版本，
# 且不剔 ST / 不剔停牌 / 不送 caliber）；本模块保留同名别名，一个构造点、两个调用方。
from core.buyable import SIGNAL_DROP_KEYS as _SIGNAL_DROP_KEYS  # noqa: F401  (回归测试读取)
from core.buyable import signal_universe_mask as _signal_universe_mask  # noqa: F401



@router.get("/signals/alpha")
def alpha_signals(factor_id: str, library: str = "candidate", top_n: int = 10,
                  exclude_st: bool | None = None, board: str | None = None,
                  price_ceiling: float | None = None):
    """AlphaAgent 因子 → 实时信号：评估 DSL 表达式并返回最新截面 TopN 持仓。

    可买集合与生产名单同口径（缺陷 KM）：默认剔 ST、限沪深主板
    （`trading_config.BACKTEST_EXCLUDE_ST` / `GATE_BOARD`），掩码**先于**取前
    `top_n` 名。低价池的 `price_ceiling` 不是「可买性」口径，默认关闭、要显式传。
    """
    from backend.alphaagent_service import get_factor_detail
    from alphaagent.data.adapters.cnequity import load_panel_from_cne
    from alphaagent.dsl import eval_factor
    from alphaagent.dsl.eval import referenced_column_names
    from alphaagent.factor.align import align_series_to_panel
    from core.strategy_types import from_dsl_factor
    import datetime as _dt

    detail = get_factor_detail(factor_id, library=library)
    if "error" in detail:
        return {"error": detail["error"]}
    # DSL 因子统一走策略定义模型（kind="dsl"），不回填策略注册表
    strategy_def = from_dsl_factor(
        factor_id,
        name=str(detail.get("name") or factor_id),
        dsl_expr=str(detail.get("expr") or ""),
    )
    expr = strategy_def.dsl_expr or ""
    if not expr:
        return {"error": f"因子 {factor_id} 无 DSL 表达式"}
    name = strategy_def.display_name

    end = _dt.date.today().isoformat()
    start = (_dt.date.today() - _dt.timedelta(days=400)).isoformat()
    try:
        # 按需取列（内存红线）：只物化表达式 `$col` 引用的列 —— 只要最新一日的截面，
        # 却为 232 列付全窗口的加载代价没有必要。
        keep_cols = tuple(referenced_column_names(expr))
        cne_panel = load_panel_from_cne(start=start, end=end, universe_mask=False,
                                        keep_columns=keep_cols or None)
        cne_panel = cne_panel.sort_index()
    except Exception as exc:
        return {"error": f"CNE 面板加载失败: {exc}"}

    raw = eval_factor(expr, cne_panel)
    if not isinstance(raw, pd.Series):
        return {"error": f"DSL 求值结果类型异常: {type(raw)!r}"}

    # 取最新交易日截面
    latest_date = cne_panel.index.get_level_values(0).max()
    snap = raw.xs(latest_date, level=0, drop_level=True) if cne_panel.index.nlevels > 1 else raw
    snap = snap.dropna().sort_values(ascending=False)

    # 缺陷 KM / §70.183：掩码必须**先于**取前 top_n 名。取 N 之后再掩码会让
    # 被剔掉的名字继续占名次（top_n=10 实际只买 6~7 只），信号页与实盘名单两个集合。
    try:
        excluded = trading_config.BACKTEST_EXCLUDE_ST if exclude_st is None else bool(exclude_st)
        board_name = trading_config.GATE_BOARD if board is None else str(board)
        ceiling = 0.0 if price_ceiling is None else float(price_ceiling)
        snap_panel = (cne_panel.xs(latest_date, level=0, drop_level=True)
                      if cne_panel.index.nlevels > 1 else cne_panel)
        snap_masked, signal_caliber = _signal_universe_mask(
            snap, snap_panel, exclude_st=excluded,
            boards=board_name, price_ceiling=ceiling,
        )
    except ValueError as exc:      # 板块口径写错要直接报出来，不要静默退回全板池
        return {"error": str(exc)}

    nm = services.get_name_map()
    items = []
    for code_6 in snap_masked.index[:top_n]:
        code_clean = str(code_6).split(".")[0]
        items.append({
            "code": code_clean,
            "name": nm.get(code_clean, ""),
            "score": round(float(snap_masked[code_6]), 6),
        })
    return {
        "signal_date": str(latest_date.date()) if hasattr(latest_date, 'date') else str(latest_date),
        "factor": name,
        "factor_id": factor_id,
        "library": library,
        "items": items,
        "total_scored": int(len(snap_masked)),
        "total_scored_raw": int(len(snap)),
        "caliber": signal_caliber,
    }


@router.post("/sweep")
def sweep(req: SweepRequest):
    """参数稳健性扫描（同步执行，event 模式可能耗时 1-2 分钟）。"""
    # 透传通道先校验再动手（缺陷 FW）：非法键要在**加载面板之前**报错，
    # 否则用户等几分钟才拿到 500，且看不出是哪个键不合法。
    if req.engine_overrides:
        from core.walkforward import engine_passthrough
        try:
            engine_passthrough(req.engine_overrides)
        except ValueError as exc:
            return {"error": str(exc)}
    codes = services.build_codes(req.universe, req.exclude_kechuang)
    calc_start = _calc_start(req.start, req.warmup_days)
    data = services.load_data(start=calc_start, end=req.end, codes=codes,
                              need_panel=not _is_etf(req.universe),
                              need_heavy=_is_etf(req.universe))
    panel = data["etf_panel"] if _is_etf(req.universe) else data["panel"]
    if req.mode == "event":
        from core.walkforward import golden_cross_sweep
        # 缺陷 KN / §70.184：事件腿真正吃什么、丢掉什么，必须随读数返回（纪律 79）。
        caliber = _sweep_event_caliber(req)
        summary, heatmap, windows = golden_cross_sweep(
            panel, codes, req.start, req.end, req.capital,
            short_list=req.short_list, long_list=req.long_list,
            n_folds=req.folds, top_n=req.top_n,
        )
        heatmap_rows = heatmap.reset_index().rename(columns={"index": "short"})
        run_id = backtest_archive.save_run(
            kind="sweep",
            params={
                "mode": "event", "start": req.start, "end": req.end,
                "capital": req.capital, "folds": req.folds,
                "short_list": req.short_list, "long_list": req.long_list,
                "top_n": req.top_n,
                # 池与预热天数（缺陷 FF 新增字段）+ 执行口径（缺陷 FG）
                "universe": req.universe, "warmup_days": req.warmup_days,
                "exclude_kechuang": req.exclude_kechuang,
                **_archive_params(req, caliber=caliber),
            },
            summary={
                "mode": "event", "n_combos": len(summary),
                "best": services.clean_records(
                    summary.head(5).to_dict(orient="records")),
            },
            nav=services.clean_records(summary.to_dict(orient="records")),
            bench=services.clean_records(heatmap_rows.to_dict(orient="records")),
            trades=services.clean_records(windows.to_dict(orient="records")),
            data_version=str(panel["date"].max().date()),
        )
        return {
            "run_id": run_id,
            "mode": "event",
            "summary": services.clean_records(summary.to_dict(orient="records")),
            "heatmap": services.clean_records(heatmap_rows.to_dict(orient="records")),
            "heatmap_cols": [str(c) for c in heatmap.columns],
            "windows": services.clean_records(windows.to_dict(orient="records")),
            "caliber": caliber,
        }
    if req.mode == "rolling_event":
        from core.walkforward import rolling_train_test_event
        caliber = _sweep_event_caliber(req)
        windows, summary, param_history = rolling_train_test_event(
            panel, codes, req.start, req.end, req.capital,
            short_list=req.short_list, long_list=req.long_list,
            n_folds=req.folds, top_n=req.top_n,
        )
        run_id = backtest_archive.save_run(
            kind="sweep",
            params={
                "mode": "rolling_event", "start": req.start, "end": req.end,
                "capital": req.capital, "folds": req.folds,
                "short_list": req.short_list, "long_list": req.long_list,
                "top_n": req.top_n,
                "universe": req.universe, "warmup_days": req.warmup_days,
                "exclude_kechuang": req.exclude_kechuang,
                **_archive_params(req, caliber=caliber),
            },
            summary={
                "mode": "rolling_event", "n_windows": len(windows),
            },
            nav=services.clean_records(windows.to_dict(orient="records")),
            trades=services.clean_records(param_history.to_dict(orient="records")),
            data_version=str(panel["date"].max().date()),
        )
        return {
            "run_id": run_id,
            "mode": "rolling_event",
            "windows": services.clean_records(windows.to_dict(orient="records")),
            "summary": services.clean_records(summary.to_dict(orient="records")),
            "param_history": services.clean_records(
                param_history.to_dict(orient="records")),
            "caliber": caliber,
        }
    if req.mode == "rolling":
        from core.walkforward import rolling_train_test_factor
        strat = _resolve_strategy(req.strategy)
        if strat is None:
            return {"error": f"未知策略: {req.strategy}"}
        # 缺陷 KL / §70.182：策略表定义的旋钮必须跟着一起进引擎。
        # 修前只透传 `exclude_st` / `price_ceiling` ⇒ `多空动量 20 日` 在本页是纯多头
        # 现金支路、在主回测页是 `long_short=True` 的向量化多空支路（同一个策略名）。
        table_overrides = _strategy_table_overrides(req, strat)
        windows, summary, param_history = rolling_train_test_factor(
            panel, codes, strat["factor"], strat["ascending"],
            req.start, req.end, req.capital,
            top_n_list=req.top_n_list, freq_list=req.freq_list,
            n_folds=req.folds,
            buffer_ratio=req.buffer_ratio, no_trade_band=req.no_trade_band,
            # 缺陷 GG / §70.109：`exclude_st` 也必须进入**训练网格段与测试段**
            # （walkforward 两段都走同一份 passthrough），否则会变成「用 A 口径挑
            # 参数、用 B 口径报指标」（FC 踩过的同型坑）。显式 override 优先。
            engine_overrides={**table_overrides,
                              "exclude_st": req.exclude_st,
                              "price_ceiling": req.price_ceiling,
                              **req.engine_overrides},
        )
        run_id = backtest_archive.save_run(
            kind="sweep",
            params={
                "mode": "rolling", "strategy": req.strategy, "start": req.start,
                "end": req.end, "capital": req.capital, "folds": req.folds,
                "top_n_list": req.top_n_list, "freq_list": req.freq_list,
                "buffer_ratio": req.buffer_ratio,
                "no_trade_band": req.no_trade_band,
                "exclude_st": req.exclude_st,
                "price_ceiling": req.price_ceiling,
                "strategy_overrides": table_overrides,
                "engine_overrides": req.engine_overrides,
                "universe": req.universe, "warmup_days": req.warmup_days,
                "exclude_kechuang": req.exclude_kechuang,
                **_archive_params(req),
            },
            summary={
                "mode": "rolling", "strategy": req.strategy,
                "n_windows": len(windows),
            },
            nav=services.clean_records(windows.to_dict(orient="records")),
            trades=services.clean_records(param_history.to_dict(orient="records")),
            data_version=str(panel["date"].max().date()),
        )
        return {
            "run_id": run_id,
            "mode": "rolling",
            "strategy": req.strategy,
            # 缺陷 KL / §70.182（纪律 79）：策略表替你改了哪些口径必须随读数返回，
            # 否则「加了 industry_cap 没反应」这类判读没有落点。
            "strategy_overrides": table_overrides,
            "windows": services.clean_records(windows.to_dict(orient="records")),
            "summary": services.clean_records(summary.to_dict(orient="records")),
            "param_history": services.clean_records(
                param_history.to_dict(orient="records")),
        }
    strat = _resolve_strategy(req.strategy)
    if strat is None:
        return {"error": f"未知策略: {req.strategy}"}
    from core.walkforward import walk_forward_factor
    # 缺陷 KL / §70.182：与 rolling 分支同一条规则（同一份 `_strategy_table_overrides`）。
    table_overrides = _strategy_table_overrides(req, strat)
    windows = walk_forward_factor(
        panel, codes, strat["factor"], strat["ascending"],
        req.start, req.end, req.capital, top_n=req.top_n, n_folds=req.folds,
        buffer_ratio=req.buffer_ratio, no_trade_band=req.no_trade_band,
        engine_overrides={**table_overrides,
                          "exclude_st": req.exclude_st,
                          "price_ceiling": req.price_ceiling,
                          **req.engine_overrides},
    )
    run_id = backtest_archive.save_run(
        kind="sweep",
        params={
            "mode": "factor", "strategy": req.strategy, "start": req.start,
            "end": req.end, "capital": req.capital, "folds": req.folds,
            "top_n": req.top_n,
            "buffer_ratio": req.buffer_ratio,
            "no_trade_band": req.no_trade_band,
            "exclude_st": req.exclude_st,
            "price_ceiling": req.price_ceiling,
            "strategy_overrides": table_overrides,
            "engine_overrides": req.engine_overrides,
            "universe": req.universe, "warmup_days": req.warmup_days,
            "exclude_kechuang": req.exclude_kechuang,
            **_archive_params(req),
        },
        summary={
            "mode": "factor", "strategy": req.strategy,
            "n_windows": len(windows),
        },
        nav=services.clean_records(windows.to_dict(orient="records")),
        data_version=str(panel["date"].max().date()),
    )
    return {
        "run_id": run_id,
        "mode": "factor",
        "strategy": req.strategy,
        "strategy_overrides": table_overrides,
        "windows": services.clean_records(windows.to_dict(orient="records")),
    }


@router.get("/backtest/runs")
def backtest_runs(kind: str | None = None, limit: int = 50):
    """最近回测/对比/扫描记录列表。"""
    df = backtest_archive.list_runs(kind=kind or None, limit=limit)
    return {"items": services.clean_records(df.to_dict(orient="records"))}


@router.get("/backtest/runs/{run_id}")
def backtest_run(run_id: int):
    """单条回测完整记录（含净值/持仓/交易）。"""
    rec = backtest_archive.get_run(run_id)
    if rec is None:
        return {"error": "记录不存在"}
    return rec


@router.delete("/backtest/runs/{run_id}")
def backtest_run_delete(run_id: int):
    deleted = bool(backtest_archive.delete_run(run_id))
    # ok 与 deleted 同值但分两个键：调用方要能区分「删掉了」与「本来就没有」（缺陷 JJ）。
    return {"ok": deleted, "deleted": deleted, "reason": None if deleted else "run_not_found"}


@router.post("/backtest/quantstats")
def backtest_quantstats(req: BacktestRequest):
    """跑一次回测并生成 QuantStats HTML 报告，返回 HTML 文本。"""
    if not req.composite_weights and not req.alpha_factor_id:
        strategy_error = _validate_strategy_for_universe(req.strategy, req.universe)
        if strategy_error:
            return {"error": strategy_error}
    composite_error = _validate_composite_for_universe(
        req.composite_weights, req.universe)
    if composite_error:
        return {"error": composite_error}
    # 缺陷 FL / §70.90：「导出 QuantStats 报告」此前只认单策略 —— 复合因子的
    # `composite_weights` 只参与校验、从不进引擎（股票腿连 `factor_weights` 都没传，
    # 基金腿传了 weights 但 `factor` 仍取单策略名 ⇒ 引擎不切 composite 路径），
    # AlphaAgent 因子模式更是直接报「未知策略:」（前端该模式下 strategy 是空串）
    # ⇒ 报告与回测页跑的是两套信号，且默认成本参数还少四项。见 §70.90。
    is_composite = bool(req.composite_weights)
    is_alpha = bool(req.alpha_factor_id)
    strat = None if (is_composite or is_alpha) else _resolve_strategy(req.strategy)
    if strat is None and not (is_composite or is_alpha):
        return {"error": f"未知策略: {req.strategy}"}
    is_fund = _is_fund(req.universe)
    is_etf = _is_etf(req.universe) and not is_fund
    # 口径画像要用到「这条支路是不是权重向量支路」（缺陷 KB/KC）：只在股票分支里赋值，
    # 基金腿没有 `long_short` 这一层（`_cash_branch` 也不该被基金腿调用）。
    long_short: bool | None = None
    if _is_etf(req.universe) and (
        req.industry_cap or req.industry_neutral or req.risk_neutral
    ):
        return {"error": "ETF 当前没有可靠的成分行业映射，暂不支持行业上限/行业中性/风险中性"}
    need_heavy = _is_etf(req.universe) or is_fund
    calc_start = _calc_start(req.start, req.warmup_days)
    codes = services.build_codes(req.universe, req.exclude_kechuang)
    data = services.load_data(start=calc_start, end=req.end, codes=codes,
                              need_panel=not is_fund, need_heavy=need_heavy)
    panel = None if is_fund else _load_panel_for(req.universe,
                                                 start=calc_start, end=req.end,
                                                 codes=codes)
    if is_fund:
        fund_cost = req.buy_cost == trading_config.BUY_COST and req.sell_cost == trading_config.SELL_COST
        # 引擎入参先落成 dict 再展开（缺陷 FM / §70.91）：报告文件的「口径指纹」
        # 必须由**真正喂给引擎的那份 kwargs**生成，手挑字段必然漏（修前就是 18 键
        # 手写 dict 对 50/31 个 kwarg）。
        engine_kw = dict(
            nav=data["fund_nav"], codes=codes,
            factor="composite" if is_composite else strat["factor"],
            ascending=False if is_composite else strat["ascending"],
            start=req.start, end=req.end,
            capital=req.capital, top_n=req.top_n, freq=req.freq,
            affordable=req.affordable, amount_q=req.amount_q,
            warmup_days=req.warmup_days, cash_mode=req.cash_mode,
            limit_flags=False, slippage_bps=req.slippage_bps,
            max_participation=req.max_participation,
            # 执行成本四项（缺陷 GF / §70.108）：场外基金按净值申赎、不参与定价，
            # 但必须传下去才会触发适配器的「已忽略」告警（修前按旧签名整组不传）。
            spread_bps=req.spread_bps,
            min_commission=req.min_commission,
            impact_coef=req.impact_coef,
            impact_vol=req.impact_vol,
            max_weight=req.max_weight, lot_size=1,
            # 费率与主入口同源（缺陷 FL）：修前无条件取基金默认费率。
            buy_cost=trading_config.FUND_BUY_COST if fund_cost else req.buy_cost,
            sell_cost=trading_config.FUND_SELL_COST if fund_cost else req.sell_cost,
            analyze=req.analyze,
            factor_weights=req.composite_weights,
            factor_directions=req.composite_directions,
            fund_names=services.get_fund_name_map(),
            # 调仓规则（缺陷 FB）：quantstats 报告与回测页同口径，否则两边数字对不上。
            buffer_ratio=req.buffer_ratio,
            no_trade_band=req.no_trade_band,
            sell_down_to_target=req.sell_down_to_target,
            weight_band=req.weight_band,
            max_swaps=req.max_swaps,
            reject_fallback=req.reject_fallback,
            position_scale=req.position_scale,
            # 选股数量 / 权重 / 波动率目标（缺陷 FY / §70.101）：报告页与回测页同一套口径。
            selection_mode=req.selection_mode,
            selection_pct=req.selection_pct,
            min_positions=req.min_positions,
            max_positions=req.max_positions,
            weight_mode=req.weight_mode,
            vol_target_annual=req.vol_target_annual,
            vol_target_lo=req.vol_target_lo,
            vol_target_hi=req.vol_target_hi,
            vol_target_window=req.vol_target_window,
        )
        # 基金腿吃不到的旋钮必须可见（缺陷 GF / §70.108）：报告页与回测页同一条告警。
        _warn_fund_leg_unsupported(req, engine_kw)
        res = run_fund_backtest(**engine_kw)
    else:
        # AlphaAgent 因子模式：与主回测入口同一份外部分数（缺陷 FL / §70.90）
        external_scores = None
        if is_alpha:
            try:
                external_scores = _eval_alpha_factor(
                    req.alpha_factor_id, req.alpha_library,
                    panel, calc_start, req.end)
            except Exception as exc:
                return {"error": f"AlphaAgent 因子求值失败：{exc}"}
        merged = _merge_strategy_params(req, strat)
        long_short = merged["long_short"]
        etf_cost = _is_etf(req.universe) and req.buy_cost == trading_config.BUY_COST and req.sell_cost == trading_config.SELL_COST
        engine_kw = dict(
            panel=panel, codes=codes,
            factor="pred" if is_alpha else ("composite" if is_composite else strat["factor"]),
            ascending=(req.alpha_ascending if is_alpha
                       else (False if is_composite else strat["ascending"])),
            start=req.start, end=req.end,
            capital=req.capital, top_n=req.top_n, freq=req.freq,
            affordable=req.affordable, amount_q=req.amount_q,
            warmup_days=req.warmup_days,
            cash_mode=req.cash_mode,
            limit_flags=req.limit_flags and not _is_etf(req.universe),
            # 选股池剔除 ST（缺陷 GG / §70.109）：quantstats 报告与回测页同口径。
            exclude_st=req.exclude_st and not _is_etf(req.universe),
            # 选股池价格上界（缺陷 HS / §70.143）：ETF 无「低价池」业务语义（价格量级
            # 与个股不可比），与 exclude_st 同闸。
            price_ceiling=req.price_ceiling if not _is_etf(req.universe) else 0.0,
            slippage_bps=req.slippage_bps,
            max_participation=req.max_participation,
            max_weight=req.max_weight,
            # 执行成本四项：修前这里一个都没传（缺陷 FL），报告与回测页成本口径不同。
            spread_bps=req.spread_bps,
            min_commission=req.min_commission,
            impact_coef=req.impact_coef,
            impact_vol=req.impact_vol,
            lot_size=req.lot_size,
            buy_cost=trading_config.ETF_BUY_COST if etf_cost else req.buy_cost,
            sell_cost=trading_config.ETF_SELL_COST if etf_cost else req.sell_cost,
            # `industry_cap` 的生效值一律取 `merged`（缺陷 KE）：请求 > 策略表。
            # 修前这里读请求值、主入口也读请求值、对比页读策略值 ⇒ 「冷门+行业分散」
            # 在 quantstats 报告里没有行业上限、在对比页里有（同一策略两条读数）。
            industry_map=services.get_industry_map()
            if (merged["industry_cap"] or merged["industry_neutral"]
                or req.risk_neutral)
            else None,
            industry_cap=merged["industry_cap"],
            analyze=req.analyze,
            factor_weights=req.composite_weights,
            factor_directions=req.composite_directions,
            long_short=merged["long_short"],
            short_n=merged["short_n"],
            short_cost_rate=merged["short_cost_rate"],
            industry_neutral=merged["industry_neutral"],
            use_financial=req.use_financial,
            risk_neutral=req.risk_neutral,
            adx_filter=merged["adx_filter"],
            min_score=merged["min_score"],
            chandelier_mult=req.chandelier_mult,
            chandelier_period=req.chandelier_period,
            regime_adx=req.regime_adx,
            regime_scale=req.regime_scale,
            execution_profile=ETF_PROFILE if _is_etf(req.universe) else STOCK_PROFILE,
            external_scores=external_scores,
            use_screener=req.use_screener,
            screener_lookback=req.screener_lookback,
            screener_min_ic=req.screener_min_ic,
            screener_max_corr=req.screener_max_corr,
            screener_factors=list(req.composite_weights.keys()) if req.composite_weights else None,
            # 调仓规则（缺陷 FB）：quantstats 报告与回测页同口径。
            buffer_ratio=req.buffer_ratio,
            no_trade_band=req.no_trade_band,
            sell_down_to_target=req.sell_down_to_target,
            weight_band=req.weight_band,
            max_swaps=req.max_swaps,
            reject_fallback=req.reject_fallback,
            position_scale=req.position_scale,
            # 选股数量 / 权重 / 波动率目标 / 记账口径（缺陷 FY / §70.101）。
            selection_mode=req.selection_mode,
            selection_pct=req.selection_pct,
            min_positions=req.min_positions,
            max_positions=req.max_positions,
            weight_mode=req.weight_mode,
            vol_target_annual=req.vol_target_annual,
            vol_target_lo=req.vol_target_lo,
            vol_target_hi=req.vol_target_hi,
            vol_target_window=req.vol_target_window,
            adjust_corporate_actions=req.adjust_corporate_actions,
            bench_basis_cash=req.bench_basis_cash,
            statutory_stamp_duty=req.statutory_stamp_duty,
            statutory_fee_split=req.statutory_fee_split,
        )
        res = run_backtest(**engine_kw)
    # 口径画像随读数走（缺陷 KC / §70.178）：导出的 HTML 报告是**读数**，它同样必须能
    # 自报「这套数字由哪套规则产生」。修前这里一个字段都不带 —— 口径只漏进了文件名里的
    # `tag` 与标题里那几个数，机器侧（前端/脚本）读不到「ETF 腿把 ST 剔除关掉了」这类事实。
    # 四格从**真正喂给引擎的 kwargs** 反推（`_leg_caliber_kwargs`），与 `/backtest` 同一
    # 个构造器 `_backtest_caliber` ⇒ 两个入口的画像不会漂移（纪律 61/100）。
    _leg = "fund" if is_fund else ("etf" if is_etf else "stock")
    _cal_kwargs = _leg_caliber_kwargs(req, engine_kw, leg=_leg)
    caliber = _backtest_caliber(
        req,
        universe=req.universe,
        leg=_leg,
        overrides=_cal_kwargs["overrides"],
        override_reasons=_cal_kwargs["override_reasons"],
        delivered=_cal_kwargs["delivered"],
        # 支路做不到的旋钮与腿做不到的旋钮合并（缺陷 KB）：基金腿只有一条路，不叠支路判断。
        unsupported={**_cal_kwargs["unsupported"],
                     **({} if is_fund else _vector_leg_unsupported(req, long_short))},
        branch=None if is_fund else ("cash" if _cash_branch(req, long_short) else "vector"),
    )
    # 文件名/标题必须带信号来源与口径（缺陷 FL / §70.90）：修前只有
    # `strategy_start_end`，复合模式与单策略模式、top_n/资本/带宽任意组合都写同一个
    # 文件，后一次静默覆盖前一次，打开的报告看不出是哪套口径。
    if is_alpha:
        label = f"alpha-{req.alpha_factor_id}"
    elif is_composite:
        label = f"composite-{req.composite_name or len(req.composite_weights)}f"
    else:
        label = req.strategy
    safe = label.replace("/", "_").replace(" ", "")
    tag = _report_tag(engine_kw, label=label, universe=req.universe,
                      start=req.start, end=req.end)
    out_dir = PROJECT_ROOT / "results" / "performance"
    out_path = out_dir / f"quantstats_{safe}_{req.start}_{req.end}_{tag}.html"
    title = (f"{label} · {req.universe} · {req.start}~{req.end} · "
             f"top{req.top_n} / {req.capital:,.0f} / {req.freq} / band {req.no_trade_band}")
    # 报告标题带成本读数（缺陷 HM）：本报告只有净值曲线，而成本是唯一符号
    # 已知的量（§70.32/DZ）；不写进来，打开报告的人会把净额当毛额读。
    _cost = _cost_payload(res.get("cost"))
    if _cost.get("available") and _cost.get("fee_annual_pct") is not None:
        # 缺陷 HR（§70.142）：`fee_annual_pct` **已经是百分数**（`core/cost_report.py`
        # 里乘过 100），修前这里又乘一次 ⇒ 报告标题把 1.02% 印成 102.00%。百分比
        # 换算只允许出现在 `core/cost_report.py` 一处（纪律 143），这里直接格式化。
        title += f" · 年成本 {_cost['fee_annual_pct']:.2f}%(占初始资本)"
        # 缺陷 NP（§70.255）：与收益同基的那一列必须一起印——报告里的净值是净值口径，
        # 把「占初始资本」的成本率与它并排会读成同基。
        if _cost.get("fee_annual_pct_nav") is not None:
            title += f"/{_cost['fee_annual_pct_nav']:.2f}%(占净值)"
        if _cost.get("fee_annual_pct_incl_borrow") not in (None, _cost.get("fee_annual_pct")):
            title += f"（含融券 {_cost['fee_annual_pct_incl_borrow']:.2f}%）"
        if _cost.get("fee_basis") == "explicit_fees_only":
            title += " · 仅显式费用（滑点已折进成交价）"
    html_path = quantstats_html(res["nav"], res["bench"], title=title,
                                out_path=out_path)
    if html_path is None or not html_path.exists():
        return {"error": "QuantStats 未安装或报告生成失败（不影响回测本身）"}
    return {"path": str(html_path), "html": html_path.read_text(encoding="utf-8"),
            # 口径随读数走（缺陷 KC）：与 `/backtest` 同一形状，前端一个渲染器就够
            # （纪律 104）。`schema` 变号时消费方只渲染通用部分，别猜键名。
            "caliber": caliber}


@router.post("/backtest/attribution")
def backtest_attribution(req: AttributionRequest):
    """事件策略回测 + Brinson 归因（行业配置/个股选择/交互）。"""
    if _is_etf(req.universe) or _is_fund(req.universe):
        return {"error": "事件归因当前仅支持股票；ETF 尚未接入成分行业映射，场外基金也不使用 OHLCV 事件引擎"}
    from backend.lab_runner import load_module
    fd, tmp = tempfile.mkstemp(suffix=".py", prefix="attribution_")
    with open(fd, "w", encoding="utf-8") as f:
        f.write(req.code or "")
    tmp_path = Path(tmp)
    try:
        mod = load_module(str(tmp_path))
    except Exception as exc:
        return {"error": f"代码加载失败: {type(exc).__name__}: {exc}"}
    finally:
        tmp_path.unlink(missing_ok=True)
    EVENT_STRATEGIES = getattr(mod, "EVENT_STRATEGIES", {}) or {}
    if req.strategy not in EVENT_STRATEGIES:
        return {"error": f"事件策略不存在: {req.strategy}，可用: "
                         + ", ".join(EVENT_STRATEGIES) or "(空)"}
    calc_start = _calc_start(req.start, req.warmup_days)
    codes = services.build_codes(req.universe, req.exclude_kechuang)
    data = services.load_data(start=calc_start, end=req.end, codes=codes,
                              need_heavy=False)
    panel = data["panel"]
    # 缺陷 GH（§70.110）：修前 `req.max_weight` 从不落地（策略类属性，不是引擎参数），
    # `affordable`/`cash_mode`/`amount_q` 三个输入框在事件腿上结构性做不到 ⇒ 静默丢弃。
    strategy_class = _event_strategy_with_knobs(
        EVENT_STRATEGIES[req.strategy], max_weight=req.max_weight)
    caliber = _event_leg_caliber(req, strategy_class)
    ignored = [k for k in caliber["unsupported"]
               if (k == "amount_q" and req.amount_q)
               or k == "max_weight"
               or (k == "affordable" and not req.affordable)
               or (k == "cash_mode" and not req.cash_mode)]
    if ignored:
        print(f"[attribution] 以下旋钮在事件腿不生效，读数不含其影响: {', '.join(ignored)}"
              f"（缺陷 GH / docs §70.110）", file=sys.stderr)
    try:
        from core.assets import ETF_PROFILE, STOCK_PROFILE
        res = run_event_backtest(
            panel=panel, codes=codes,
            strategy_class=strategy_class,
            start=req.start, end=req.end, capital=req.capital,
            warmup_days=req.warmup_days, amount_q=req.amount_q,
            limit_flags=req.limit_flags and not _is_etf(req.universe),
            lot_size=req.lot_size,
            slippage_bps=req.slippage_bps,
            max_participation=req.max_participation,
            buy_cost=req.buy_cost, sell_cost=req.sell_cost,
            execution_profile=ETF_PROFILE if _is_etf(req.universe) else STOCK_PROFILE,
        )
    except Exception as exc:
        return {"error": f"回测失败: {type(exc).__name__}: {exc}"}
    import pandas as pd
    dates = pd.DatetimeIndex(res["dates"])
    wh = res["weight_history"]
    # 预热窗口会导致 weight_history 比 dates 短，取尾部对齐（缺失日为月初空仓）
    if len(wh) < len(dates):
        dates = dates[-len(wh):]
    if len(wh) != len(dates):
        return {"error": f"归因数据长度不一致: weight={len(wh)} dates={len(dates)}"}
    industry_map = services.get_industry_map()
    detail, summary = brinson_attribution(
        panel=panel, codes=codes,
        weight_history=wh, dates=dates, industry_map=industry_map,
    )
    return {
        "detail": services.clean_records(detail.to_dict(orient="records")),
        "summary": services.clean_records(summary.to_dict(orient="records")),
        # 口径随读数走（纪律 73）：哪些旋钮真到了引擎、哪些结构性做不到 + 原因。
        "caliber": caliber,
        # 缺陷 HP（§70.141）：归因表此前只有毛贡献（行业/个股），成本与换手不出现在
        # 这一页 ⇒ 「这个组合赚的钱是不是被交易成本吃掉了」在本页无法回答。
        # 事件腿现在自带 `cost` 段（`core/cost_report.build_cost_report`），
        # 与主回测页同键同义。
        "cost": _cost_payload(res.get("cost")),
        # 缺陷 IB（§70.152）：费用**生效值**随读数走。事件腿没有法定印花税日程与
        # 三项分解（`sell_cost_basis="flat"`），与主回测页同键不同值是有意的——
        # 写在这里，两条链路的读数才不会被当成同一笔钱（纪律 144）。
        "fee_caliber": res.get("fee_caliber"),
    }
