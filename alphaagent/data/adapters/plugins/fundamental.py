"""辅助数据源插件：CNE 季频基本面（PIT 对齐）。

直接读取 CNE curated 层的 balancesheet / income / cashflow / fina_indicator
parquet 文件，以 ann_date 为 point-in-time 锚点，展开为日频后 join 到核心行情 Panel。

设计要点：
- PIT：每条记录以 ann_date（公告日）为准，而非 end_date（报告期末）。
- **锚点严格晚一天**（§70.249 / 缺陷 NJ）：``join_asof(allow_exact_matches=False)``
  ⇒ ann_date 当日**不用**，从次一交易日起生效，与离线路径
  ``panel.py::expand_quarterly_fundamentals_pit``（``np.searchsorted(side="right")``）
  同一口径。此前默认 ``allow_exact_matches=True`` ⇒ 公告当日即用，两条链路差一天，
  实测 **467,380 个 (票,日) 行（6.69%）** 提前一日读到财报，是前视。
  环境变量 ``ALPHA_FUNDAMENTAL_PIT_SAME_DAY=1`` 可回到旧口径（只为复现旧面板）。
- 去重：同一 (symbol, end_date) 可能存在多版报告（更正/重述），保留 **ann_date 最早**
  的那条——即"当时市场看到的第一版"。锚点与数值必须来自**同一行**，故用
  ``sort + unique(keep="first")`` 显式取行，不再依赖 ``group_by`` 的组内顺序。
- 展开：polars join_asof(backward) 把季频记录广播到每个交易日，
  直到下一份财报披露才切换值。
"""

from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

from alphaagent.data.adapters.registry import DataSourcePlugin

logger = logging.getLogger(__name__)

# CNE curated 根目录：优先从 CNE config data.root 解析，避免硬编码路径
# 在换环境（docker/服务器）时失效；config 解析失败时逐候选仓库根探测。
# **worktree 里 `__file__` 上溯的根结构完整但数据为空**（§70.247 / §70.249），
# 只认它会让基本面整族列变 NaN 而面板照建，故走 `core.paths.data_roots()`。
_CNE_ROOT = Path(__file__).resolve().parents[4] / "CNEquity"
_CNE_CONFIG = _CNE_ROOT / "configs" / "cnequity.quant_dataset.toml"
_CURATED_REL = Path("CNEquity") / "data" / "quant_dataset" / "_cnequity" / "curated"
_CURATED_ROOT_FALLBACK = _CNE_ROOT.parent / _CURATED_REL.relative_to("CNEquity")
_curated_root_cache: Path | None = None


def _curated_root() -> Path:
    """curated 根目录：环境变量 → CNE config → 逐个候选仓库根（进程内缓存）。

    都找不到时返回默认路径并打 **ERROR 级**告警——下游 ``_read_curated`` 会因此
    抛 ``FileNotFoundError``，不再静默降级（纪律 294/295）。
    """
    global _curated_root_cache
    env = (os.environ.get("ALPHA_CURATED_ROOT") or "").strip()
    if env:  # 环境变量优先且不进缓存（运维会中途改它）
        return Path(env)
    if _curated_root_cache is not None:
        return _curated_root_cache
    try:
        from alphaagent.data.adapters.plugins._pitlib import load_cne_config

        cfg = load_cne_config(
            default_root=_CNE_ROOT,
            default_config=_CNE_CONFIG,
        )
        root = Path(cfg.curated_root)
        if root.is_dir():
            _curated_root_cache = root
            logger.info("fundamental: curated 根 = %s（来自 CNE config）", root)
            return root
    except Exception as exc:  # noqa: BLE001
        logger.warning("fundamental: 解析 CNE config curated 根失败，逐根探测: %s", exc)

    from alphaagent.core.paths import data_roots

    for cand_root in data_roots():
        cand = cand_root / _CURATED_REL
        if cand.is_dir():
            _curated_root_cache = cand
            logger.info("fundamental: curated 根 = %s（候选根探测命中）", cand)
            return cand

    logger.error(
        "fundamental: 所有候选根都没有 %s（候选 %s）⇒ 基本面列将整族缺失，"
        "面板不应被当作有效产物",
        _CURATED_REL,
        [str(r) for r in data_roots()],
    )
    _curated_root_cache = _CURATED_ROOT_FALLBACK
    return _curated_root_cache

# ── 各数据集选取的列 → funda_* 映射 ────────────────────────────────────

_INCOME_COLS = {
    "total_revenue": "funda_total_revenue",
    "n_income_attr_p": "funda_net_profit",
    "operate_profit": "funda_operate_profit",
    "ebit": "funda_ebit",
    "sell_exp": "funda_selling_expense",
    "admin_exp": "funda_admin_expense",
    "fin_exp": "funda_finance_expense",
    "rd_exp": "funda_rd_expense",
}

_BALANCE_COLS = {
    "total_assets": "funda_total_assets",
    "total_liab": "funda_total_liabilities",
    "total_cur_assets": "funda_current_assets",
    "total_cur_liab": "funda_current_liabilities",
    "total_hldr_eqy_exc_min_int": "funda_total_equity",
    "inventories": "funda_inventory",
    "accounts_receiv": "funda_accounts_receivable",
    "fix_assets": "funda_fixed_assets",
    "goodwill": "funda_goodwill",
    "money_cap": "funda_cash",
    # 制造业/科技类研报高频：在建工程（产能扩张）与无形资产
    "cip_total": "funda_cip",
    "intan_assets": "funda_intangible_assets",
}

_CASHFLOW_COLS = {
    "n_cashflow_act": "funda_ocf",
    "n_cashflow_inv_act": "funda_icf",
    "n_cash_flows_fnc_act": "funda_fcf",
    "free_cashflow": "funda_free_cashflow",
}

_FINA_INDICATOR_COLS = {
    "roe": "funda_roe",
    "roa": "funda_roa",
    "roic": "funda_roic",
    # 息税折旧摊销前利润（绝对额，元）：curated fina_indicator 原列 ebitda
    "ebitda": "funda_ebitda",
    "grossprofit_margin": "funda_gross_margin",
    "netprofit_margin": "funda_net_margin",
    "debt_to_assets": "funda_debt_to_assets",
    "current_ratio": "funda_current_ratio",
    "quick_ratio": "funda_quick_ratio",
    "dt_eps": "funda_eps_diluted",
    "eps": "funda_eps",
    "bps": "funda_bps",
    "ocfps": "funda_ocfps",
    "profit_dedt": "funda_profit_dedt",
    # 同比增长（%）：财报期同比，PIT 阶跃序列
    "netprofit_yoy": "funda_netprofit_yoy",
    "or_yoy": "funda_or_yoy",
    "tr_yoy": "funda_tr_yoy",
    "ocf_yoy": "funda_ocf_yoy",
    "roe_yoy": "funda_roe_yoy",
    # 单季度口径（研报"单季 ROE / 单季营收同比"因子的直接来源，2026-10-08 补）
    "q_roe": "funda_q_roe",
    "q_dt_roe": "funda_q_dt_roe",
    "q_sales_yoy": "funda_q_sales_yoy",
    # 同比与周转（研报因子表高频字段，2026-10-08 补）
    "dt_netprofit_yoy": "funda_dt_netprofit_yoy",
    "fa_turn": "funda_fa_turn",
    "assets_turn": "funda_assets_turn",
    "ar_turn": "funda_ar_turn",
    "roe_waa": "funda_roe_waa",
    "roe_dt": "funda_roe_dt",
}

_ALL_FUNDA_COLS = [
    *(_INCOME_COLS | _BALANCE_COLS | _CASHFLOW_COLS | _FINA_INDICATOR_COLS).values(),
    "funda_end_date",
    "funda_ann_date",
]

# ── 插件声明 ──────────────────────────────────────────────────────────

PLUGIN = DataSourcePlugin(
    name="fundamental",
    dataset="fundamental",  # 虚拟名；实际读 curated 多个 parquet
    join_keys=("trade_date", "ts_code"),
    datetime_key="trade_date",
    instrument_key="ts_code",
    # load() 内部已完成重命名，这里 identity 映射告诉 registry 保留这些列
    column_map={c: c for c in _ALL_FUNDA_COLS},
    priority=30,
)

# ── 内部工具 ──────────────────────────────────────────────────────────


def _read_curated(dataset: str) -> pl.DataFrame:
    """扫描 curated/{dataset}/ 下所有 parquet 文件并合并（复用 _pitlib 同口径读取）。"""
    root = _curated_root() / dataset
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"CNE curated {dataset} 无 parquet 文件")
    from alphaagent.data.adapters.plugins._pitlib import read_curated

    return read_curated(dataset)


def _select_and_rename(df: pl.DataFrame, col_map: dict[str, str]) -> pl.DataFrame:
    keep = list(col_map.keys()) + ["symbol", "end_date", "ann_date"]
    available = [c for c in keep if c in df.columns]
    missing = sorted(k for k in col_map if k not in df.columns)
    if missing:
        # 声明了但 curated 层没有的列：显式告警，避免字段静默消失导致下游"不可用字段"。
        logger.warning("fundamental: curated 缺少声明列(跳过): %s", missing)
    out = df.select(available)
    rename = {k: v for k, v in col_map.items() if k in available}
    return out.rename(rename).with_columns(pl.col("ann_date").cast(pl.Date))


# ── 加载函数 ──────────────────────────────────────────────────────────


def load(
    dataset: str,
    *,
    start: str | None = None,
    end: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """从 CNE curated 加载季频基本面并 PIT 展开为日频。"""
    logger.info("fundamental adapter: reading curated from %s", _curated_root())

    specs = [
        ("balancesheet", _BALANCE_COLS),
        ("income", _INCOME_COLS),
        ("cashflow", _CASHFLOW_COLS),
        ("fina_indicator", _FINA_INDICATOR_COLS),
    ]
    parts: list[pl.DataFrame] = []
    loaded: list[str] = []
    missing: list[str] = []
    for ds_name, ds_cols in specs:
        try:
            raw = _read_curated(ds_name)
            sub = _select_and_rename(raw, ds_cols)
            parts.append(sub)
            loaded.append(ds_name)
            logger.info("fundamental: %s loaded (%d rows)", ds_name, sub.height)
        except Exception as exc:
            missing.append(ds_name)
            logger.warning("fundamental: skip %s: %s", ds_name, exc)

    if not parts:
        raise ValueError("fundamental: 所有 CNE 基本面数据集均无数据")
    # 缺一个数据集 = 那一族 funda_* 整列 NaN，而面板照建、照缓存、照训练
    # ⇒ 必须显式失败（纪律 294/295）。只有明确知道自己在干什么时才放行。
    if missing and os.environ.get("ALPHA_FUNDAMENTAL_ALLOW_PARTIAL", "0") != "1":
        raise ValueError(
            "fundamental: 声明的 CNE 基本面数据集缺失 "
            f"{missing}（已加载 {loaded}）⇒ 这些 funda_* 列会整族为 NaN。"
            "确认要部分基本面请设 ALPHA_FUNDAMENTAL_ALLOW_PARTIAL=1。"
        )

    # 1. 每个数据集聚合到 (symbol, end_date) 粒度，重命名 PIT 列避免 join 冲突
    pit_names: list[str] = []
    for i, p in enumerate(parts):
        funda_cols_p = [c for c in p.columns if c.startswith("funda_")]
        pit_name = f"_pit_{i}"
        pit_names.append(pit_name)
        # 同一 (symbol, end_date) 多版本时报「当时看到的第一版」：sort 后整行去重，
        # 锚点 ann_date 与数值必然来自同一行（不再依赖 group_by 的组内顺序）。
        parts[i] = (
            p.sort(["symbol", "end_date", "ann_date"])
            .unique(subset=["symbol", "end_date"], keep="first", maintain_order=True)
            .rename({"ann_date": pit_name})
        )

    # 顺序 full outer join（只有 symbol/end_date 是共享键）
    merged = parts[0]
    for i in range(1, len(parts)):
        merged = merged.join(parts[i], on=["symbol", "end_date"], how="full", coalesce=True)

    # 合并各数据集的 _pit_* 为统一 ann_date（取最早的披露日）
    avail_pit = [pl.col(c) for c in pit_names if c in merged.columns]
    if len(avail_pit) == 1:
        merged = merged.rename({pit_names[0]: "ann_date"})
    else:
        merged = merged.with_columns(
            pl.min_horizontal(avail_pit).alias("ann_date")
        ).drop([c for c in pit_names if c in merged.columns])

    # 过滤 + 排序
    quarterly = merged.filter(pl.col("ann_date").is_not_null())
    if end:
        end_d = datetime.date.fromisoformat(end)
        quarterly = quarterly.filter(pl.col("ann_date") <= end_d)

    # 确定性 tie-breaker：同一 symbol 同一 ann_date 可能同时公告两期报表
    # （如 2023 年报 + 2024Q1 同在 2024-04-29 披露）。polars join_asof 在等值右键上
    # 取哪一行取决于物理行序 → 面板不可复现。这里先按 end_date 排序，再按
    # (symbol, ann_date) 去重保留最后一行（= 报告期更晚的一期），使右表在 asof 键上唯一，
    # 取值完全由数据决定、与物理行序无关。
    quarterly_sorted = quarterly.sort(["symbol", "ann_date", "end_date"]).unique(
        subset=["symbol", "ann_date"], keep="last", maintain_order=True
    )
    # 只保留把「至今可见的最新报告期」推高的行：更正/重述有时会**晚公告一个更老的报告期**，
    # 若直接按 ann_date 取最后一行，展开值会回退到旧报告期（§70.249 对账实测 1,178 行违例）。
    # 取过 cum_max 之后右表的 end_date 沿 ann_date 单调不减，asof 取值即「当下最新的报告期」。
    quarterly_sorted = (
        quarterly_sorted.with_columns(
            pl.col("end_date").cum_max().over("symbol").alias("_end_max")
        )
        .filter(pl.col("end_date") == pl.col("_end_max"))
        .drop("_end_max")
    )

    if start:
        start_d = datetime.date.fromisoformat(start)
        cutoff = start_d - datetime.timedelta(days=400)
        # 保留 start 前最后一份**可见状态**作为初始值。整段砍掉 ann_date < cutoff 的行会让
        # 公告节奏慢的票（IPO 前集中补披）失去锚点、回落到更老的报告期（实测 248 行）。
        keep_recent = quarterly_sorted.filter(pl.col("ann_date") >= cutoff)
        seed = (
            quarterly_sorted.filter(pl.col("ann_date") < cutoff)
            .group_by("symbol")
            .agg(pl.col("ann_date").max().alias("_seed_ann"))
        )
        seed = (
            quarterly_sorted.join(seed, on="symbol", how="inner")
            .filter(pl.col("ann_date") == pl.col("_seed_ann"))
            .drop("_seed_ann")
        )
        quarterly_sorted = pl.concat(
            [seed.select(keep_recent.columns), keep_recent]
        ).sort(["symbol", "ann_date", "end_date"])

    if quarterly_sorted.height == 0:
        raise ValueError(f"fundamental: 过滤后无数据 (start={start}, end={end})")

    logger.info(
        "fundamental: %d unique (symbol, period) records after merge",
        quarterly_sorted.height,
    )

    # 2. PIT 展开为日频
    symbols = quarterly_sorted["symbol"].unique().to_list()

    s = datetime.date.fromisoformat(start) if start else datetime.date(2015, 1, 1)
    e = datetime.date.fromisoformat(end) if end else datetime.date.today()

    # 构建工作日序列（Mon-Fri）
    all_days = []
    d = s
    while d <= e:
        if d.weekday() < 5:
            all_days.append(d)
        d += datetime.timedelta(days=1)

    grid = pl.DataFrame({
        "date": pl.Series(all_days, dtype=pl.Date)
    }).join(
        pl.DataFrame({"symbol": pl.Series(symbols, dtype=pl.Utf8)}), how="cross"
    )

    grid_sorted = grid.sort(["symbol", "date"])

    # allow_exact_matches=False：ann_date **当日不用**，从次一交易日起生效，
    # 与离线路径 panel.py::expand_quarterly_fundamentals_pit 严格同口径。
    same_day = os.environ.get("ALPHA_FUNDAMENTAL_PIT_SAME_DAY", "0") == "1"
    expanded = grid_sorted.join_asof(
        quarterly_sorted,
        left_on="date",
        right_on="ann_date",
        by="symbol",
        strategy="backward",
        allow_exact_matches=same_day,
    )
    if same_day:
        logger.warning(
            "fundamental: PIT 锚点回退到「公告当日生效」旧口径"
            "（ALPHA_FUNDAMENTAL_PIT_SAME_DAY=1）⇒ 与离线面板路径差一天，读数不可与默认口径同表"
        )

    # 过滤掉完全没有基本面数据的行（用 total_assets 是否非空判断）
    expanded = expanded.filter(pl.col("funda_total_assets").is_not_null())

    # 3. 输出格式适配 registry（原始列名，由 column_map 重命名）
    result = expanded.rename({"date": "trade_date", "symbol": "ts_code"})
    pdf = result.to_pandas()
    pdf.attrs["pit_anchor"] = "same_day" if same_day else "strict_next_day"
    pdf.attrs["funda_datasets"] = list(loaded)
    pdf.attrs["funda_datasets_missing"] = list(missing)
    logger.info(
        "fundamental adapter: expanded to %d rows × %d cols（PIT=%s，数据集 %s）",
        *pdf.shape,
        pdf.attrs["pit_anchor"],
        ",".join(loaded),
    )
    return pdf
