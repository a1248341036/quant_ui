"""数据源插件协议与注册中心。

设计要点
--------
1. 每个插件声明 ``name``、``dataset``（CNE 数据集名）、``join_keys``（索引列）
   和 ``column_map``（原始列 → Panel 列名映射）。
2. ``load()`` 返回原始 DataFrame（pandas），注册中心负责统一构建 Panel。
3. 插件自动发现：扫描 ``alphaagent/data/adapters/plugins/`` 下所有非下划线开头的
   ``.py`` 模块，导入后检查是否暴露 ``PLUGIN`` 实例。
4. Panel 构建时按插件优先级合并列：core 插件（行情）先加载，其他插件左 join。

加新数据源只需在 ``plugins/`` 下新增一个 ``.py`` 文件：

    from alphaagent.data.adapters.registry import DataSourcePlugin

    PLUGIN = DataSourcePlugin(
        name="my_new_data",
        dataset="my_cne_dataset",
        join_keys=("trade_date", "ts_code"),
        column_map={"raw_col": "panel_col", ...},
        priority=50,
    )

    def load(dataset, *, start=None, end=None, config=None):
        # 从 CNE 加载并返回 pandas DataFrame
        ...
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import inspect
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

# 插件自身已实现内部 lookback/seed/固定锚点，且经 245 列对账确认起点收到 seg_start 与 400d 逐位一致。
# 注意：forecast/event_faces/express/regulatory_events/share_structure/announcement/
# research_views/block_trades 的滚动窗/stale 窗口依赖外部 start，保留 full warmup 以确保 0 差异。
SELF_WARMUP_PLUGINS: frozenset[str] = frozenset({
    "fundamental",
    "shareholder_counts",
    "share_unlock",
    "industry",
    "institutional",
    "top_holders",
    "disclosure",
    "index_membership",
    "financial_items",
    "fund_flow",
    "margin",
    "industry_index",
    "market_context",
    "style_state",
})


def resolve_plugin_starts(
    plugins: Sequence["DataSourcePlugin"],
    *,
    seg_start: str,
    global_start: str,
    warmup_days: int = 400,
    core_margin_days: int = 15,
    mode: str = "auto",
) -> dict[str, str]:
    """计算各插件的加载起点（L3：warmup 下沉）。

    - ``mode="full"``：所有插件都从 ``max(global_start, seg_start - warmup_days)`` 起（旧行为）。
    - ``mode="auto"``：自带内部 lookback/锚点的插件直接从 ``seg_start`` 起；
      核心插件（如 ``stock_daily_wide``）仅保留 ``core_margin_days``（默认 15 自然日）
      供 ``ret`` 前日计算；任何未分类的新插件保守回退 ``warmup_days``。
    """
    seg_ts = pd.Timestamp(seg_start)
    glob_ts = pd.Timestamp(global_start)
    full_s = max(glob_ts, seg_ts - pd.Timedelta(days=int(warmup_days))).date().isoformat()
    core_s = max(glob_ts, seg_ts - pd.Timedelta(days=int(core_margin_days))).date().isoformat()
    seg_s = max(glob_ts, seg_ts).date().isoformat()
    out: dict[str, str] = {}
    for p in plugins:
        if mode == "full":
            out[p.name] = full_s
        elif p.is_core():
            out[p.name] = core_s
        elif p.name in SELF_WARMUP_PLUGINS:
            out[p.name] = seg_s
        else:
            out[p.name] = full_s
    return out


def _downcast_float64_pandas(df: pd.DataFrame) -> pd.DataFrame:
    """将 float64 列原地降为 float32（避免宽表连接时每份拷贝翻倍）。"""
    for col in df.columns:
        if str(df[col].dtype) == "float64":
            df[col] = df[col].astype("float32")
    return df


def _to_polars_frame(obj: Any) -> Any:
    """将插件输出零拷贝/轻量转为 Polars DataFrame。"""
    import polars as pl

    if isinstance(obj, pl.DataFrame):
        return obj
    if isinstance(obj, pd.DataFrame):
        # 避免 pandas MultiIndex/RangeIndex 进额外列
        if isinstance(obj.index, pd.MultiIndex):
            obj = obj.reset_index()
        return pl.from_pandas(obj)
    return pl.DataFrame(obj)


def _release_memory_pool() -> None:
    gc.collect()
    try:
        import pyarrow as _pa

        _pa.default_memory_pool().release_unused()
    except Exception:
        pass


# ─── 插件协议 ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class DataSourcePlugin:
    """一个数据源插件的声明。

    Parameters
    ----------
    name : str
        插件唯一标识，用于日志与去重。
    dataset : str
        对应的 CNE 数据集名称（传给 ``cnequity.query.reader.load``）。
    join_keys : tuple[str, ...]
        与主表 join 的键列（如 ``("trade_date", "ts_code")``）。
        必须包含 datetime 键和 instrument 键。
    datetime_key : str
        join_keys 中哪个是日期列（原始名）。
    instrument_key : str
        join_keys 中哪个是标的列（原始名）。
    column_map : dict[str, str]
        原始列名 → Panel 列名映射。未映射的列将被丢弃。
    priority : int
        加载优先级（小先加载）。核心行情数据应为 0，补充数据 50+。
    raw_filter : str | None
        可选的 polars filter 表达式，在加载时应用。
    """

    name: str
    dataset: str
    join_keys: tuple[str, ...]
    datetime_key: str
    instrument_key: str
    column_map: dict[str, str] = field(default_factory=dict)
    priority: int = 50
    raw_filter: str | None = None

    def panel_columns(self) -> list[str]:
        """此插件映射后提供的 Panel 列名。"""
        return list(self.column_map.values())

    def is_core(self) -> bool:
        """是否为核心插件（提供行情数据，决定 Panel 的行索引）。"""
        return self.priority == 0


# ─── 加载函数签名 ──────────────────────────────────────────────────────

# 每个插件模块应暴露一个 ``load`` 函数：
# def load(dataset: str, *, start=None, end=None, config=None) -> pd.DataFrame
LoadFunc = Callable[..., pd.DataFrame]


# ─── 注册中心 ──────────────────────────────────────────────────────────


class PluginRegistry:
    """数据源插件注册中心。

    生命周期：
        1. 启动时 ``discover()`` 扫描 plugins/ 目录
        2. 按优先级排序
        3. ``build_panel()`` 时逐个调用 ``load()``，以 core 插件为基准左 join
    """

    def __init__(self) -> None:
        self._plugins: dict[str, DataSourcePlugin] = {}
        self._loaders: dict[str, LoadFunc] = {}

    # ── 注册 ──

    def register(
        self,
        plugin: DataSourcePlugin,
        loader: LoadFunc,
    ) -> None:
        if plugin.name in self._plugins:
            logger.warning("插件 %r 已注册，覆盖旧定义", plugin.name)
        self._plugins[plugin.name] = plugin
        self._loaders[plugin.name] = loader
        logger.info("注册数据源插件: %s (dataset=%s, %d 列, priority=%d)",
                    plugin.name, plugin.dataset, len(plugin.column_map), plugin.priority)

    # ── 发现 ──

    def discover(self, package: str = "alphaagent.data.adapters.plugins") -> int:
        """扫描包目录下所有非下划线 .py 模块，导入并收集 ``PLUGIN`` + ``load``。"""
        try:
            mod = importlib.import_module(package)
        except ImportError:
            return 0

        pkg_path = getattr(mod, "__path__", None)
        if not pkg_path:
            return 0
        root = Path(pkg_path[0])
        if not root.is_dir():
            return 0

        n = 0
        for path in sorted(root.glob("*.py")):
            stem = path.stem
            if stem == "__init__" or stem.startswith("_"):
                continue
            full_name = f"{package}.{stem}"
            try:
                m = importlib.import_module(full_name)
            except Exception as exc:
                logger.warning("跳过插件模块 %s: %s", full_name, exc)
                continue

            plugin = getattr(m, "PLUGIN", None)
            loader = getattr(m, "load", None)
            if plugin is None or loader is None:
                logger.debug("模块 %s 缺少 PLUGIN 或 load，跳过", full_name)
                continue
            if not isinstance(plugin, DataSourcePlugin):
                logger.warning("模块 %s 的 PLUGIN 不是 DataSourcePlugin 实例", full_name)
                continue
            if not callable(loader):
                logger.warning("模块 %s 的 load 不可调用", full_name)
                continue

            self.register(plugin, loader)
            n += 1

        return n

    # ── 查询 ──

    def list_plugins(self) -> list[DataSourcePlugin]:
        """按优先级排序返回所有已注册插件。"""
        return sorted(self._plugins.values(), key=lambda p: p.priority)

    def get(self, name: str) -> DataSourcePlugin | None:
        return self._plugins.get(name)

    def all_panel_columns(self) -> list[str]:
        """所有插件提供的 Panel 列名（去重、保持优先级顺序）。"""
        seen: set[str] = set()
        out: list[str] = []
        for plugin in self.list_plugins():
            for col in plugin.panel_columns():
                if col not in seen:
                    seen.add(col)
                    out.append(col)
        return out

    # ── Panel 构建 ──

    def build_panel(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        cne_root: Path | str | None = None,
        cne_config: Path | str | None = None,
        universe_mask: bool = False,
        include_fundamentals: bool = True,
        asset_type: str = "stock",
        include_columns: set[str] | None = None,
        plugin_starts: dict[str, str] | None = None,
        downcast_float32: bool = True,
    ) -> pd.DataFrame:
        """从所有已注册插件加载数据，合并为统一 Panel（L1 低内存 pandas 路径）。

        1. 加载 core 插件（priority=0），构建 (datetime, instrument) MultiIndex 基表
        2. 逐个加载辅助插件，立即 downcast float32 并对齐到基表索引，最后**一次性**
           ``pd.concat(..., axis=1)`` 避免 24 次整表深拷贝
        3. 对核心列做原地衍生计算（adj_*, ret, vwap, label 等）
        """
        from alphaagent.data.panel import build_panel_from_hq

        core_plugins, aux_plugins = self._select_plugins(
            include_fundamentals=include_fundamentals,
            asset_type=asset_type,
            include_columns=include_columns,
        )

        # 1. 加载核心插件，构建 hq 基表
        hq: pd.DataFrame | None = None
        for plugin in core_plugins:
            p_start = plugin_starts.get(plugin.name, start) if plugin_starts else start
            logger.info("加载核心插件 %s (dataset=%s, start=%s)", plugin.name, plugin.dataset, p_start)
            raw = self._call_loader(plugin, start=p_start, end=end,
                                    cne_root=cne_root, cne_config=cne_config)
            if raw is None or raw.empty:
                logger.warning("核心插件 %s 返回空数据", plugin.name)
                continue
            # 核心插件保留 Float64，避免 adj_*/vwap/ret/label 在衍生计算前引入 float32 舍入差
            mapped = self._apply_column_map(raw, plugin, downcast_float32=False)
            del raw
            hq = self._merge_core(hq, mapped, plugin)
            del mapped
            if hq is None:
                continue

        if hq is None or hq.empty:
            raise RuntimeError("所有核心插件均返回空数据，无法构建 Panel")

        # 2. 加载辅助插件，对齐后一次性 concat（消除 24 次整表 join 深拷贝）
        failed_aux: list[str] = []
        seen_cols: set[str] = set(hq.columns)
        aligned_parts: list[pd.DataFrame] = [hq]
        base_index = hq.index
        for plugin in aux_plugins:
            p_start = plugin_starts.get(plugin.name, start) if plugin_starts else start
            logger.info("加载辅助插件 %s (dataset=%s, start=%s)", plugin.name, plugin.dataset, p_start)
            try:
                raw = self._call_loader(plugin, start=p_start, end=end,
                                        cne_root=cne_root, cne_config=cne_config)
            except Exception as exc:
                logger.warning("辅助插件 %s 加载失败: %s", plugin.name, exc)
                failed_aux.append(plugin.name)
                continue
            if raw is None or raw.empty:
                logger.debug("辅助插件 %s 无数据，跳过", plugin.name)
                continue
            # 核心插件保留 Float64，避免 adj_*/vwap/ret/label 在衍生计算前引入 float32 舍入差
            mapped = self._apply_column_map(raw, plugin, downcast_float32=False)
            del raw
            aligned = self._align_aux(base_index, seen_cols, mapped, plugin)
            del mapped
            if aligned is not None:
                seen_cols.update(aligned.columns)
                aligned_parts.append(aligned)
            gc.collect()

        hq = pd.concat(aligned_parts, axis=1) if len(aligned_parts) > 1 else aligned_parts[0]
        del aligned_parts
        _release_memory_pool()

        # 3. 原地构建衍生列 + Panel（免 3 次全宽表 copy）
        logger.info("所有插件加载完成，hq shape=%s, 列数=%d", hq.shape, hq.shape[1])
        panel = build_panel_from_hq(hq, universe_mask=universe_mask, inplace=True)
        del hq
        if failed_aux:
            panel.attrs["failed_aux_plugins"] = failed_aux
            logger.warning("辅助插件加载失败 %s，Panel 可能缺列（哨兵校验将拦截落盘）",
                           failed_aux)
        logger.info("Panel 构建完成: shape=%s", panel.shape)
        return panel

    def build_panel_polars(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        cne_root: Path | str | None = None,
        cne_config: Path | str | None = None,
        universe_mask: bool = False,
        include_fundamentals: bool = True,
        asset_type: str = "stock",
        include_columns: set[str] | None = None,
        plugin_starts: dict[str, str] | None = None,
    ) -> tuple[Any, list[str]]:
        """原生 Polars Panel 构建路径（L2 低内存引擎）。

        全程在 Polars 中做 ``left join``、``Float32`` downcast 与衍生列
        （``adj_*`` / ``vwap`` / ``adj_vwap`` / ``ret`` / ``label_*``）计算，
        跳过 pandas MultiIndex 与 24 次宽表拷贝。返回 ``(pl.DataFrame, failed_aux)``，
        列顺序与 ``panel_v13`` parquet 契约一致（``datetime`` ms / ``instrument`` utf8）。
        """
        import polars as pl

        from alphaagent.data.panel import (
            CLOSE_TO_CLOSE_LABEL_HOLD_DAYS,
            OUTPUT_COLUMNS,
            close_to_close_label_name,
        )

        if universe_mask:
            raise ValueError("build_panel_polars 仅用于 universe_mask=False 的缓存构建路径")

        core_plugins, aux_plugins = self._select_plugins(
            include_fundamentals=include_fundamentals,
            asset_type=asset_type,
            include_columns=include_columns,
        )

        def _prep_pl(raw_obj: Any, plugin: DataSourcePlugin, *, keep_float64: bool = False) -> pl.DataFrame | None:
            df = _to_polars_frame(raw_obj)
            if df is None or df.is_empty():
                return None
            dt_col, inst_col = plugin.datetime_key, plugin.instrument_key
            if dt_col not in df.columns or inst_col not in df.columns:
                logger.debug("插件 %s 缺少 join 键列 (%s, %s)，跳过", plugin.name, dt_col, inst_col)
                return None
            keep = set(plugin.column_map.keys()) | set(plugin.join_keys)
            avail = [c for c in df.columns if c in keep]
            df = df.select(avail)
            rename = {k: v for k, v in plugin.column_map.items() if k in df.columns and k != v}
            if rename:
                df = df.rename(rename)
            # 统一主键类型：datetime → Datetime('ms')（对齐 panel_v13 契约），instrument → Utf8
            exprs: list[pl.Expr] = [
                pl.col(dt_col).cast(pl.Datetime("ms")).alias("datetime"),
                pl.col(inst_col).cast(pl.Utf8).alias("instrument"),
            ]
            data_cols = [c for c in df.columns if c not in (dt_col, inst_col)]
            for c in data_cols:
                dt = df.schema[c]
                if not keep_float64 and dt == pl.Float64:
                    exprs.append(pl.col(c).cast(pl.Float32).alias(c))
                else:
                    exprs.append(pl.col(c))
            # maintain_order=True 确保重复键 keep="first" 与 pandas 严格一致（如 inst_*）
            df = df.select(exprs).unique(
                subset=["datetime", "instrument"], keep="first", maintain_order=True
            )
            return df

        base: pl.DataFrame | None = None
        for plugin in core_plugins:
            p_start = plugin_starts.get(plugin.name, start) if plugin_starts else start
            logger.info("[polars] 加载核心插件 %s (dataset=%s, start=%s)", plugin.name, plugin.dataset, p_start)
            raw = self._call_loader(plugin, start=p_start, end=end,
                                    cne_root=cne_root, cne_config=cne_config)
            if raw is None or (isinstance(raw, pd.DataFrame) and raw.empty):
                logger.warning("核心插件 %s 返回空数据", plugin.name)
                continue
            part = _prep_pl(raw, plugin, keep_float64=True)
            del raw
            if part is None:
                continue
            if base is None:
                base = part.sort(["datetime", "instrument"])
            else:
                overlapping = (set(base.columns) & set(part.columns)) - {"datetime", "instrument"}
                if overlapping:
                    part = part.rename({c: f"{c}__{plugin.name}" for c in overlapping})
                base = base.join(part, on=["datetime", "instrument"], how="left")
            del part
            _release_memory_pool()

        if base is None or base.is_empty():
            raise RuntimeError("所有核心插件均返回空数据，无法构建 Panel")

        base_min_dt = base["datetime"].min()
        base_max_dt = base["datetime"].max()
        failed_aux: list[str] = []
        for plugin in aux_plugins:
            p_start = plugin_starts.get(plugin.name, start) if plugin_starts else start
            logger.info("[polars] 加载辅助插件 %s (dataset=%s, start=%s)", plugin.name, plugin.dataset, p_start)
            try:
                raw = self._call_loader(plugin, start=p_start, end=end,
                                        cne_root=cne_root, cne_config=cne_config)
            except Exception as exc:
                logger.warning("辅助插件 %s 加载失败: %s", plugin.name, exc)
                failed_aux.append(plugin.name)
                continue
            if raw is None or (isinstance(raw, pd.DataFrame) and raw.empty) or (
                isinstance(raw, pl.DataFrame) and raw.is_empty()
            ):
                logger.debug("辅助插件 %s 无数据，跳过", plugin.name)
                continue
            part = _prep_pl(raw, plugin, keep_float64=False)
            del raw
            if part is None or len(part.columns) <= 2:
                continue
            # 仅保留基表日期范围内的行再 join，避免全 warmup 辅助插件放大连接临时内存
            part = part.filter(
                (pl.col("datetime") >= base_min_dt) & (pl.col("datetime") <= base_max_dt)
            )
            overlapping = (set(base.columns) & set(part.columns)) - {"datetime", "instrument"}
            if overlapping:
                part = part.rename({c: f"{c}__{plugin.name}" for c in overlapping})
            base = base.join(part, on=["datetime", "instrument"], how="left")
            del part
            _release_memory_pool()

        # 按 (datetime, instrument) 排序确保 .over("instrument") 严格时间序
        base = base.sort(["datetime", "instrument"])
        if "isTrade" in base.columns and "is_trade" not in base.columns:
            base = base.rename({"isTrade": "is_trade"})
        if "notST" in base.columns and "not_st" not in base.columns:
            base = base.rename({"notST": "not_st"})

        # 基础衍生列（Float64 中间计算 → Float32 输出，与 panel.py 同精度）
        if "adjfactor" not in base.columns:
            base = base.with_columns(pl.lit(1.0, dtype=pl.Float64).alias("adjfactor"))
        adj_exprs = [
            (pl.col(c).cast(pl.Float64) * pl.col("adjfactor").cast(pl.Float64)).alias(f"adj_{c}")
            for c in ("open", "high", "low", "close")
            if c in base.columns
        ]
        if "float_cap" not in base.columns:
            adj_exprs.append(pl.lit(None, dtype=pl.Float32).alias("float_cap"))
        if "tot_cap" not in base.columns:
            adj_exprs.append(pl.lit(None, dtype=pl.Float32).alias("tot_cap"))
        vol_denom = pl.when(pl.col("volume").cast(pl.Float64) != 0.0).then(
            pl.col("volume").cast(pl.Float64)
        ).otherwise(None)
        vwap_expr = (pl.col("amount").cast(pl.Float64) / vol_denom).alias("vwap")
        base = base.with_columns([*adj_exprs, vwap_expr])
        base = base.with_columns(
            (pl.col("vwap") * pl.col("adjfactor").cast(pl.Float64)).alias("adj_vwap")
        )

        # 时序衍生列（.over("instrument") 原生向量化）
        def _fwd_ret(col_name: str, entry_shift: int, exit_shift: int, out_name: str) -> pl.Expr:
            entry = pl.col(col_name).shift(-entry_shift).over("instrument")
            exit_ = pl.col(col_name).shift(-exit_shift).over("instrument")
            denom = pl.when(entry != 0.0).then(entry).otherwise(None)
            return ((exit_ - entry) / denom).alias(out_name)

        prev_close = pl.col("adj_close").shift(1).over("instrument")
        ret_denom = pl.when(prev_close != 0.0).then(prev_close).otherwise(None)
        ts_exprs: list[pl.Expr] = [
            ((pl.col("adj_close") - prev_close) / ret_denom).alias("ret"),
            *[
                _fwd_ret("adj_close", 1, hold_days + 1, close_to_close_label_name(hold_days))
                for hold_days in CLOSE_TO_CLOSE_LABEL_HOLD_DAYS
            ],
            _fwd_ret("adj_open", 1, 2, "label_1d_open_to_open"),
        ]
        base = base.with_columns(ts_exprs)

        # 补齐 OUTPUT_COLUMNS 并按契约顺序输出，数值列统一 Float32（排除标记列）
        missing_out = [c for c in OUTPUT_COLUMNS if c not in base.columns]
        if missing_out:
            base = base.with_columns([pl.lit(None, dtype=pl.Float32).alias(c) for c in missing_out])
        extra_cols = [c for c in base.columns if c not in OUTPUT_COLUMNS and c not in ("datetime", "instrument")]
        final_cols = ["datetime", "instrument", *OUTPUT_COLUMNS, *extra_cols]
        non_float = {"datetime", "instrument", "is_trade", "not_st", "is_st"}
        cast_exprs: list[pl.Expr] = []
        for c in final_cols:
            dt = base.schema[c]
            if c not in non_float and dt in (pl.Float64, pl.Int64, pl.Int32, pl.Int16, pl.UInt64, pl.UInt32, pl.UInt16, pl.UInt8):
                cast_exprs.append(pl.col(c).cast(pl.Float32).alias(c))
            else:
                cast_exprs.append(pl.col(c))
        base = base.select(cast_exprs)
        if failed_aux:
            logger.warning("辅助插件加载失败 %s，Panel 可能缺列（哨兵校验将拦截落盘）", failed_aux)
        logger.info("[polars] Panel 构建完成: shape=%s", base.shape)
        return base, failed_aux

    def _select_plugins(
        self,
        *,
        include_fundamentals: bool,
        asset_type: str,
        include_columns: set[str] | None,
    ) -> tuple[list[DataSourcePlugin], list[DataSourcePlugin]]:
        plugins = self.list_plugins()
        if not plugins:
            raise RuntimeError("无已注册的数据源插件")

        if asset_type == "etf":
            etf_plugins = [p for p in plugins if p.name == "etf_bars"]
            if not etf_plugins:
                raise RuntimeError("asset_type='etf' 但未发现 etf_bars 数据源插件")
            plugins = etf_plugins
            logger.info("asset_type=etf：仅加载插件 %s", [p.name for p in plugins])
        else:
            plugins = [p for p in plugins if p.name != "etf_bars"]
            logger.info("asset_type=%s：排除 etf_bars，加载插件 %s", asset_type, [p.name for p in plugins])

        core_plugins = [p for p in plugins if p.is_core()]
        aux_plugins = [p for p in plugins if not p.is_core()]
        if not include_fundamentals:
            skipped = [p.name for p in aux_plugins if p.name == "fundamental"]
            if skipped:
                logger.info("include_fundamentals=False，跳过辅助插件: %s", skipped)
            aux_plugins = [p for p in aux_plugins if p.name != "fundamental"]
        if include_columns is not None:
            wanted = {str(c) for c in include_columns}
            skipped = [
                p.name for p in aux_plugins if not (set(p.panel_columns()) & wanted)
            ]
            if skipped:
                logger.info("include_columns 过滤：跳过无相关列的辅助插件 %s", skipped)
            aux_plugins = [p for p in aux_plugins if set(p.panel_columns()) & wanted]

        if not core_plugins:
            raise RuntimeError("无核心插件（priority=0），无法确定 Panel 行索引")
        return core_plugins, aux_plugins

    # ── 内部方法 ──

    def _call_loader(
        self,
        plugin: DataSourcePlugin,
        *,
        start: str | None = None,
        end: str | None = None,
        cne_root: Path | str | None = None,
        cne_config: Path | str | None = None,
    ) -> pd.DataFrame | None:
        """调用插件的 load 函数，注入 CNE 配置。"""
        loader = self._loaders.get(plugin.name)
        if loader is None:
            return None

        # 统一注入 cne_root / cne_config（通过环境变量或闭包）
        kwargs: dict[str, Any] = {}
        if cne_root is not None:
            kwargs["cne_root"] = str(cne_root)
        if cne_config is not None:
            kwargs["cne_config"] = str(cne_config)

        # 静态探测 loader 是否接受 cne_root/cne_config 参数（避免用 TypeError
        # 异常捕获做签名检测——loader 内部抛的 TypeError 会被误判为参数不兼容）
        accepts_extra = True
        try:
            sig = inspect.signature(loader)
            accepts_extra = all(
                p in sig.parameters
                for p in ("cne_root", "cne_config")
                if p in kwargs
            )
        except (TypeError, ValueError):
            accepts_extra = False

        if accepts_extra:
            return loader(plugin.dataset, start=start, end=end, **kwargs)
        return loader(plugin.dataset, start=start, end=end)

    @staticmethod
    def _apply_column_map(
        raw: pd.DataFrame,
        plugin: DataSourcePlugin,
        *,
        downcast_float32: bool = False,
    ) -> pd.DataFrame:
        """应用列名映射，保留 column_map 中的列 + join_keys。

        column_map 的 value（映射后的列名）也会保留，
        例如 is_st 映射为 is_st（identity mapping）也会保留。
        """
        keep = set(plugin.column_map.keys()) | set(plugin.join_keys)
        available = [c for c in keep if c in raw.columns]
        subset = raw.loc[:, available]
        if downcast_float32:
            subset = subset.copy()
            _downcast_float64_pandas(subset)
        rename = {k: v for k, v in plugin.column_map.items() if k in subset.columns}
        if rename:
            subset = subset.rename(columns=rename)
        return subset

    @staticmethod
    def _merge_core(
        base: pd.DataFrame | None,
        new: pd.DataFrame,
        plugin: DataSourcePlugin,
    ) -> pd.DataFrame:
        """合并核心插件数据：构建 (datetime, instrument) MultiIndex 基表。

        第一个核心插件建立基表，后续核心插件补充列（同索引左 join）。
        """
        dt_col = plugin.datetime_key
        inst_col = plugin.instrument_key

        # join_keys 在 _apply_column_map 中保留为原始列名（不在 column_map 中）
        if dt_col not in new.columns:
            raise ValueError(f"核心插件 {plugin.name} 缺少 datetime 列: {dt_col}")
        if inst_col not in new.columns:
            raise ValueError(f"核心插件 {plugin.name} 缺少 instrument 列: {inst_col}")

        # 构建 MultiIndex
        df = new.copy()
        dt = pd.to_datetime(df[dt_col])
        inst = df[inst_col].astype(str)

        # 数据列 = 除 join_keys 外的所有列
        data_cols = [c for c in df.columns if c not in (dt_col, inst_col)]
        result = df[data_cols].copy()
        result.index = pd.MultiIndex.from_arrays([dt, inst], names=["datetime", "instrument"])
        result = result[~result.index.duplicated(keep="first")]
        result = result.sort_index()

        if base is None:
            return result

        # 后续核心插件：左 join 补充列（重名列加后缀防冲突）
        overlapping = set(base.columns) & set(result.columns)
        if overlapping:
            result = result.rename(columns={c: f"{c}__{plugin.name}" for c in overlapping})
        return base.join(result, how="left")

    @staticmethod
    def _align_aux(
        base_index: pd.MultiIndex,
        seen_cols: set[str],
        new: pd.DataFrame,
        plugin: DataSourcePlugin,
    ) -> pd.DataFrame | None:
        """将辅助插件数据对齐到 base_index（供一次性 pd.concat 使用）。"""
        dt_col = plugin.datetime_key
        inst_col = plugin.instrument_key
        if dt_col not in new.columns or inst_col not in new.columns:
            logger.debug("辅助插件 %s 缺少 join 键列，跳过", plugin.name)
            return None

        data_cols = [c for c in new.columns if c not in (dt_col, inst_col)]
        if not data_cols:
            return None

        dt = pd.to_datetime(new[dt_col])
        inst = new[inst_col].astype(str)
        right = new[data_cols]
        right.index = pd.MultiIndex.from_arrays([dt, inst], names=["datetime", "instrument"])
        dup_mask = right.index.duplicated(keep="first")
        if dup_mask.any():
            right = right.loc[~dup_mask]

        overlapping = seen_cols & set(right.columns)
        if overlapping:
            right = right.rename(columns={c: f"{c}__{plugin.name}" for c in overlapping})
        return right.reindex(base_index)

    @staticmethod
    def _left_join(
        base: pd.DataFrame,
        new: pd.DataFrame,
        plugin: DataSourcePlugin,
    ) -> pd.DataFrame:
        """辅助插件数据左 join 到基表（保留给既有调用/单测兼容）。"""
        aligned = PluginRegistry._align_aux(base.index, set(base.columns), new, plugin)
        if aligned is None:
            return base
        return pd.concat([base, aligned], axis=1)


# ─── 全局单例 ──────────────────────────────────────────────────────────

_global_registry: PluginRegistry | None = None


def get_registry() -> PluginRegistry:
    """获取全局插件注册中心（首次调用时自动发现插件）。"""
    global _global_registry
    if _global_registry is None:
        _global_registry = PluginRegistry()
        n = _global_registry.discover()
        logger.info("插件发现完成，共注册 %d 个数据源插件", n)
    return _global_registry


def reset_registry() -> None:
    """重置全局注册中心（测试用）。"""
    global _global_registry
    _global_registry = None
