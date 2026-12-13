"""阶段 1 准备：面板切片/pivot、ADX/止损矩阵、估值矩阵、o2o 与调仓计划。"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .factors import _compute_adx, _compute_atr
from .. import trading_config
from ..assets import STOCK_PROFILE
from ..industry import (INDUSTRY_COVERAGE_WARN, coverage,
                        resolve_industry_map)
from ..limit import build_limit_flags
from ..selection import PortfolioBuilder, SelectionPolicy


# 阶段 1 需要展成宽表的列（adjfactor 单独走逐列路径，只在开了企业行为记账时才用）。
PIVOT_COLUMNS = ("close", "open", "turnover", "am20", "turn20",
                 "high", "low", "volume")


def _ffill_last_valid(mat: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """按列（时间轴）把无效点替换为最近一次有效值；此前无有效值处保持 NaN。

    与 `frame.mask(~valid).ffill()` 逐位等价（含「首段全无效 ⇒ NaN」），但纯 numpy
    一次 `maximum.accumulate` 求最近有效行号 + 一次 `take_along_axis` 取值，
    不建 pandas 中间对象。O(T·K) 内存、无 Python 循环。
    """
    T, _ = mat.shape
    idx = np.where(valid, np.arange(T)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    filled = np.take_along_axis(mat, idx, axis=0)
    filled[~np.maximum.accumulate(valid, axis=0)] = np.nan
    return filled


def _open_to_open_returns(open_mat: np.ndarray, valid_open: np.ndarray) -> np.ndarray:
    """基准「开盘对开盘」收益矩阵：`open[.where(>0).ffill()].pct_change()` 的等价实现。

    第 0 行恒 0（无前值）；停牌/缺失（open 为 NaN 或 ≤0）按上一有效价结转，跨停牌
    区间一次性结转（与 `pct_change` 语义一致）；任一端无有效价时记 0，不产生 inf
    （防御除零/极小价）。浮点除法只有一次，与 pandas 路径逐位相同。
    """
    T, K = open_mat.shape
    filled = _ffill_last_valid(open_mat, valid_open)
    out = np.zeros((T, K), dtype=float)
    if T < 2:
        return out
    prev = filled[:-1]
    cur = filled[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((prev > 0) & (cur > 0), cur / prev - 1.0, 0.0)
    out[1:] = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _long_to_wide_keys(
    flat: pd.DataFrame,
    cal: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, pd.Index]:
    """长表 → 宽表散射用的 (行号, 列号, 列名)，口径与 `unstack` 完全一致。

    行号：`cal` 就是 `flat["date"].unique()` 的排序结果，查表必然命中；
    列号：列序必须是 code 的字典序（`unstack` 如此），用 pandas 排序保证同一口径。

    ⚠ 列号不能用 `np.searchsorted` 查 string 数组——object dtype 的 searchsorted 是
    Python 级逐元素比较，实测把 8 列散射的总收入从 20ms 拖到 167ms（比它替换掉的
    unstack 还慢）。这里走 `pd.factorize` 的哈希表。

    两次「一次哈希 + 一次取值」都收成了 `factorize`（真实面板 486k 行 / 4,900 只，
    单测见 `.temp/micro_keys2.py`，两版映射与列序逐位相同）：
      · 列号 23.9ms（`unique` 12.5 + `get_indexer` 11.6）→ **18.2ms**
        （`unique+get_indexer` 是两趟哈希，`factorize` 一趟拿到编码与去重值，
         字典序靠 4,900 个元素的 `argsort` 还原，rank 直接索引进编码）；
      · 行号 6.0ms（`astype("datetime64[ns]")` 复制 486k×8B 再 searchsorted）
        → **3.2ms**（`factorize` 得到 98 个唯一日期，只对这 98 个查 cal）。
    """
    cal_i8 = cal.values.view("int64")
    d_i, d_uniq = pd.factorize(flat["date"])
    row = np.searchsorted(cal_i8, d_uniq.astype("datetime64[ns]").view("int64"))[d_i]
    c_i, c_uniq = pd.factorize(flat["code"])
    order = np.argsort(c_uniq, kind="stable")
    rank = np.empty(len(c_uniq), dtype=np.int64)
    rank[order] = np.arange(len(c_uniq))
    col_codes = pd.Index(c_uniq).take(order)
    col = rank[c_i]
    if col.min() < 0:  # -1 = 没配上，绝不该发生（code 全取自同一批 flat）
        raise ValueError("代码列定位失败：_long_to_wide_keys 收到不匹配的 flat")
    return row, col, col_codes


def _pivot_columns(
    sub: pd.DataFrame,
    cols: tuple[str, ...] | list[str],
    cal: pd.DatetimeIndex,
    keys: tuple[np.ndarray, np.ndarray, pd.Index] | None = None,
    *,
    column_source: str | None = "close",
) -> dict[str, pd.DataFrame]:
    """把 sub 里若干列一次性展成 {列名: 宽表}（行=cal 交易日，列=code）。

    语义与逐列 `sub[col].unstack().dropna(axis=1, how="all").reindex(cal)` 逐位等价：
    unstack 会保留全 NaN 行/列（pivot_table 会丢弃），dropna+reindex 恢复其语义——
    全 NaN 列（如新上市代码的 am20）在此丢弃，调用方随后统一 reindex 回 close 列；
    全 NaN 行（如 am20 前 20 个交易日）经 reindex(cal) 回到交易日历。

    性能（三轮迭代，真实面板 485k 行 × 8 列 / 98 日 × 4,970 只）：
      ① 逐列 `Series.unstack` 8 次 → 一次 `DataFrame.unstack`：1.037s → 0.374s
         （因式分解只做一次）；
      ② 之后剩下的成本其实全在「让 unstack 能用」的前置步骤上：`duplicated` 28ms +
         `sort_values` 37ms + `set_index` 37ms + `unstack` 40ms ≈ **142ms**；
      ③ 现在改为**纯 numpy 散射**（行号 = `searchsorted(cal)`，列号 =
         `searchsorted(代码列序)`，`mat[r, c] = 值`）：重复键天然「后写覆盖前写」
           = `keep="last"`；缺失的 (日, 代码) 组合天然留 NaN；全 NaN 列用
          `np.isnan(...).all(axis=0)` 丢弃。**不再要求 sub 已排序/已去重/已建索引**，
          实测 8 列合计 ≈ 20ms。
      ④ 列集**只由 `column_source`（默认 close）判定一次**：其余列不再各做一遍
          `np.isnan(mat).all(axis=0)`，也不再各复制一份 `mat[:, keep]`，并且调用方
          原先逐列 `reindex(columns=close.columns)` 的全表 take 一并消失。语义不变：
          旧路径里某列「本列有值但 close 全 NaN」的代码先被本列留下、随后被那次
          reindex 丢掉，净结果与现在「散射时就落在 -1 位」完全相同。

    `sub` 既可以是带 `date`/`code` 列的长表，也可以是老的 `set_index(["date","code"])`
    形态（内部会 reset_index 一次），保证既有调用方与单测不用改。
    """
    base = [c for c in cols if c in sub.columns]
    if not base:
        return {}
    flat = sub
    names = tuple(sub.index.names)
    if "date" not in sub.columns and len(names) >= 2 and set(names[:2]) == {"date", "code"}:
        flat = sub.reset_index()

    row, col, col_codes = keys if keys is not None else _long_to_wide_keys(flat, cal)

    n_cal, n_code = len(cal), len(col_codes)
    # 锚列（默认 close）先算：只有它需要判定「哪些代码整列全 NaN」，其余列直接散射到
    # 它定下的列位上。单列调用（`_widen` 的 adjfactor 等回落路径）没有可共享的列集，
    # 保持旧行为（本列自己 dropna）。
    anchor = column_source if (column_source in base and len(base) > 1) else None
    order = list(base)
    if anchor is not None:
        order.remove(anchor)
        order.insert(0, anchor)

    out: dict[str, pd.DataFrame] = {}
    cols_used = col_codes
    remap: np.ndarray | None = None  # 旧列号 → 新列号（-1 = 该代码在本窗口被丢弃）
    for name in order:
        values = flat[name]
        if values.dtype.kind not in "fiub":
            # 非数值列（实际未出现）退回 unstack，语义完全一致，只是慢。
            wide = flat.set_index(["date", "code"])[name].unstack()
            out[name] = wide.dropna(axis=1, how="all").reindex(cal).sort_index()
            continue
        vals = values.to_numpy(dtype="float64")
        mat = np.full((n_cal, len(cols_used)), np.nan, dtype="float64")
        if remap is None:
            mat[row, col] = vals
        else:
            c2 = remap[col]
            sel = c2 >= 0
            mat[row[sel], c2[sel]] = vals[sel]
        if name is anchor:
            # close 全 NaN 的代码必须被丢弃（codes_used 由它定）。
            keep = ~np.isnan(mat).all(axis=0)
            if not keep.all():
                cols_used = col_codes[keep]
                remap = np.full(n_code, -1, dtype=np.int64)
                remap[keep] = np.arange(int(keep.sum()), dtype=np.int64)
                mat = mat[:, keep]
        frame = pd.DataFrame(mat, index=cal, columns=cols_used)
        # 轴名与 unstack 产出一致（下游有 check_names 的等价测试与列名拼接依赖它）。
        frame.index.name, frame.columns.name = "date", "code"
        out[name] = frame
    return out


def _st_mask_from_panel(
    sub: pd.DataFrame,
    cal: pd.DatetimeIndex,
    cols: pd.Index,
    keys: tuple[np.ndarray, np.ndarray, pd.Index] | None = None,
) -> pd.DataFrame | None:
    """从引擎面板的 ``is_st`` 列构造 st_mask（index=交易日, columns=代码, True=ST）。

    面板口径覆盖率满，是首选来源；``is_st`` 缺失或全为 NaN 时返回 None，
    由调用方回落到 CNE trading_status。缺失日/代码按非 ST 处理（与
    ``build_limit_flags`` 的契约一致），不要用 ``fillna(True)``。
    """
    if "is_st" not in sub.columns:
        return None
    flag = pd.to_numeric(sub["is_st"], errors="coerce")
    if not flag.notna().any():
        return None
    # 与 `(flag > 0.5).astype(float).unstack()[...].fillna(0.0)` 逐位等价，但走 numpy
    # 散射（27ms → 约 4ms），且不再要求 sub 已 set_index(["date","code"])。
    flat = sub
    names = tuple(sub.index.names)
    if "date" not in sub.columns and len(names) >= 2 and set(names[:2]) == {"date", "code"}:
        flat = sub.reset_index()
    row, col, col_codes = keys if keys is not None else _long_to_wide_keys(flat, cal)
    mat = np.zeros((len(cal), len(col_codes)), dtype="float64")
    mat[row, col] = (flag.to_numpy() > 0.5).astype("float64")
    if col_codes.empty:
        return None
    wide = pd.DataFrame(mat, index=cal, columns=col_codes).reindex(columns=cols).fillna(0.0)
    mask = pd.DataFrame(wide.to_numpy() > 0.5, index=cal, columns=cols)
    if not bool(mask.to_numpy().any()):
        # 全 0 的掩码不是「全市场无 ST」，而是面板缺这一列的值（缺陷 EQ，§70.67）：
        # quant_dataset 年度 stock_daily 的 is_st 在 2018–2024 全为 0。
        # 静默返回全 False 会让 build_limit_flags 对所有票按 10% 判涨跌停
        # （真实 ST 是 5%），且挡住 CNE 后备源——必须留可见告警并按缺失处理。
        print(
            f"警告: 面板 is_st 在 {cal[0].date()}~{cal[-1].date()} 全为 0（疑似缺值），"
            "按缺失处理，ST 涨跌停退回板块比例近似（缺陷 EQ）",
            file=sys.stderr,
        )
        return None
    return mask


def _load_st_mask_for(
    cal: pd.DatetimeIndex,
    codes_used: list[str],
    calc_start: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame | None:
    """读取回测窗口内逐日 ST 标记（6 位 code 宽表），失败时返回 None。

    返回与 build_limit_flags 契约一致的 st_mask（index=交易日, columns=code,
    True=ST）。CNE 读取不可用时（未启用/无数据/失败）静默降级为 None，
    由 limit 层按板块比例近似——保持旧行为。
    """
    try:
        from ..cne_reader import load_st_mask, CneUnavailable
        mask = load_st_mask(
            codes_used,
            start=calc_start.date().isoformat(),
            end=end_ts.date().isoformat(),
        )
        if mask is None or mask.empty:
            return None
        return mask.reindex(index=cal, columns=codes_used)
    except (CneUnavailable, Exception):  # noqa: BLE001 - 降级不打断回测
        return None


def _prepare_backtest(cfg) -> dict:
    """阶段 1 准备:面板切片/pivot、ADX/止损矩阵、估值矩阵、o2o 与调仓计划。

    产出后续阶段所需全部矩阵/计划/构建器;因子矩阵构建在阶段 2。
    """
    panel = cfg.panel
    codes = cfg.codes
    factor = cfg.factor
    ascending = cfg.ascending
    start = cfg.start
    end = cfg.end
    capital = cfg.capital
    top_n = cfg.top_n
    freq = cfg.freq
    buy_cost = cfg.buy_cost
    sell_cost = cfg.sell_cost
    amount_q = cfg.amount_q
    affordable = cfg.affordable
    lot_size = cfg.lot_size
    warmup_days = cfg.warmup_days
    cash_mode = cfg.cash_mode
    limit_flags = cfg.limit_flags
    exclude_st = bool(getattr(cfg, "exclude_st", False))
    slippage_bps = cfg.slippage_bps
    max_participation = cfg.max_participation
    max_weight = cfg.max_weight
    industry_map = cfg.industry_map
    industry_cap = cfg.industry_cap
    factor_builder = cfg.factor_builder
    external_scores = cfg.external_scores
    factor_weights = cfg.factor_weights
    factor_directions = cfg.factor_directions
    analyze = cfg.analyze
    long_short = cfg.long_short
    short_n = cfg.short_n
    short_cost_rate = cfg.short_cost_rate
    industry_neutral = cfg.industry_neutral
    use_financial = cfg.use_financial
    risk_neutral = cfg.risk_neutral
    adx_filter = cfg.adx_filter
    chandelier_mult = cfg.chandelier_mult
    chandelier_period = cfg.chandelier_period
    regime_adx = cfg.regime_adx
    regime_scale = cfg.regime_scale
    vol_target_annual = cfg.vol_target_annual
    vol_target_lo = cfg.vol_target_lo
    vol_target_hi = cfg.vol_target_hi
    vol_target_window = cfg.vol_target_window
    sell_down_to_target = cfg.sell_down_to_target
    weight_band = cfg.weight_band
    adjust_corporate_actions = bool(
        getattr(cfg, "adjust_corporate_actions", False))
    statutory_stamp_duty = bool(
        getattr(cfg, "statutory_stamp_duty", True))
    statutory_fee_split = bool(
        getattr(cfg, "statutory_fee_split", True))
    selection_mode = cfg.selection_mode
    selection_pct = cfg.selection_pct
    min_positions = cfg.min_positions
    max_positions = cfg.max_positions
    min_score = cfg.min_score
    weight_mode = str(getattr(cfg, "weight_mode", "equal") or "equal")
    execution_profile = cfg.execution_profile
    share_classes = cfg.share_classes
    spread_bps = cfg.spread_bps
    min_commission = cfg.min_commission
    impact_coef = cfg.impact_coef
    impact_vol = cfg.impact_vol
    profile = execution_profile or STOCK_PROFILE
    spread_bps = profile.spread_bps if spread_bps is None else spread_bps
    min_commission = profile.min_commission if min_commission is None else min_commission
    if profile.asset_type in ("etf", "fund_nav"):
        # ETF/基金入口使用各自默认费率；显式传入非股票默认费率时保留调用方配置。
        if buy_cost == STOCK_PROFILE.buy_cost:
            buy_cost = profile.buy_cost
        if sell_cost == STOCK_PROFILE.sell_cost:
            sell_cost = profile.sell_cost
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    calc_start = (start_ts - pd.Timedelta(days=warmup_days)
                  if warmup_days and warmup_days > 0 else start_ts)
    # 入口两次筛选的顺序决定了中间集合的大小，而这正是本函数最大的单笔开销：
    # 真实面板 4.34M 行 / 4,983 只票，`code.isin(codes)` 命中 **95.5%** 的行
    # （4.15M），先按票筛再按日筛 ⇒ 白建一张 4.15M 行的中间表（实测 isin 71ms +
    # 取数 93ms + 再按日筛 29ms = **193ms**，占整个 run_backtest 的 28%）。
    # 先按日筛（4.34M → 485k）再按票筛只需 **47ms**，两者都是布尔索引、都保持
    # 原行序，最终集合与顺序完全相同（下游还要 drop 重复键 + 稳定排序）。
    # 日期掩码：两次全列比较要在 4.34M 个 datetime64 上各扫一遍（实测 14.5ms）。
    # 面板正常是按日排好的（真实面板实测 `is_monotonic_increasing=True`），此时
    # 只需 searchsorted 取两条边界再填一段连续 True。**右值必须显式落到与列相同
    # 的时间单位**：把 ns 精度的 datetime64 拿去 searchsorted，numpy 会把整列提升
    # 到 [ns]（4.34M×8B = 35MB 复制，实测 0.19ms 变成 28.1ms）；落成列的 [ms] 单位
    # 后是 0.19ms。未排序时退回逐元素比较（结果逐位相同，两版都验过）。
    dates = panel["date"]
    if dates.is_monotonic_increasing:
        _dates = dates.to_numpy()
        _lo = int(np.searchsorted(
            _dates, np.datetime64(calc_start.to_datetime64()).astype(_dates.dtype), "left"))
        _hi = int(np.searchsorted(
            _dates, np.datetime64(end_ts.to_datetime64()).astype(_dates.dtype), "right"))
        date_mask = np.zeros(len(_dates), dtype=bool)
        date_mask[_lo:_hi] = True
    else:
        date_mask = ((dates >= calc_start) & (dates <= end_ts)).to_numpy()
    sub = panel[date_mask]
    # 不再 `.copy()`：sub 之后全程只读（本函数内对 sub 只有列访问与 to_numpy，
    # 无任何写入；返回值也不带 sub），省掉一次 486k×11 的整块复制（实测 5ms），
    # 改为与上面那张 486k 行中间表共享缓冲。
    sub = sub[sub["code"].isin(codes)]
    if sub.empty:
        raise ValueError("所选区间/股票池内没有数据")

    cal = pd.DatetimeIndex(sorted(sub["date"].unique()))

    # 不再对 sub 做 duplicated / sort_values / set_index：展宽表已改成纯 numpy 散射
    # （见 `_pivot_columns` 的 ③），重复键由「后写覆盖前写」保证 keep="last"，
    # 行列顺序由 cal 与代码字典序保证。这三步在真实面板上合计 102ms（dup 28 +
    # sort 37 + set_index 37），占 run_backtest 的 20%，现在整段消失。
    def _widen(frame: pd.Series | pd.DataFrame) -> pd.DataFrame:
        # unstack 会保留全 NaN 行/列（pivot_table 会丢弃），dropna+reindex 恢复其语义：
        # 全 NaN 列（如新上市代码的 am20）丢弃后由下方统一对齐回 close 列；
        # 全 NaN 行（如 am20 前 20 个交易日）经 reindex(cal) 回到交易日历。
        name = frame.name
        return _pivot_columns(sub, [name], cal, keys)[name]

    # 8 列一次性 unstack：DataFrame.unstack 只对 (date, code) 做一次因式分解，
    # 逐列 Series.unstack 会把这一步重复 8 次。实测 2.4M 行 × 8 列
    # 1.037s → 0.374s；整表在 _pivot_columns 内即释放，稳态持有量与逐列版相同。
    # keys（行号/列号/列序）只算一次，8 + N 列共用；code 列序的哈希建表是本函数的
    # 主要固定成本（约 4ms），重复算会让散射优化的收益被吃掉。
    keys = _long_to_wide_keys(sub, cal)
    mats = _pivot_columns(sub, PIVOT_COLUMNS, cal, keys)

    def pivot(col: str) -> pd.DataFrame:
        """取单列宽表；缺列时退回逐列 unstack（如 adjfactor）。"""
        if col in mats:
            return mats[col]
        return _widen(sub[col])

    close = pivot("close")
    open_ = pivot("open")
    turnover = pivot("turnover")
    am20 = pivot("am20")
    turn20 = pivot("turn20")
    high = pivot("high") if "high" in sub.columns else None
    low = pivot("low") if "low" in sub.columns else None
    volume_w = pivot("volume") if "volume" in sub.columns else None
    # 新上市/新发代码可能在部分因子矩阵中整列全 NaN（如 am20 前 20 个交易日）——
    # 这些代码的**列位**已由 `_pivot_columns` 的锚列（close）统一裁决，各列直接散射到
    # 同一套列位上，此处不再逐列 `reindex(columns=close.columns)`（等价，省一次全表 take）。
    # 单列回落路径（`_widen`，如 adjfactor）仍按自己的列集返回，见下方 reindex。
    codes_used = close.columns.tolist()

    # ── 行业字典解析（缺陷 FE）──
    # 只有在真的要用行业信息时才解析（默认路径 industry_cap=None、
    # industry_neutral=False、risk_neutral=False ⇒ 零成本、零告警）。
    #
    # 修前：`industry_map = cfg.industry_map` 直接用调用方字典，而调用方给的是
    # `backend.services.get_industry_map()`——键是 6 位、只覆盖科技 TMT 池 185 只，
    # 引擎面板的 code 是 `000001.SZ` ⇒ **命中率 0.0%**，每个票都落到 `"?"` 一个桶
    # ⇒ `industry_cap=2` 退化成「全组合最多 2 只」（实测名数 9.94→2.00、
    # 年化 −56.08pp），`industry_neutral` 退化成市场中性。
    # 正解不是修那个 6 位字典（它本来就只有 TMT 池），而是**面板自己带着行业列**
    # （`industry_sw_l1`，实测覆盖 100%、31 个申万一级行业）——与缺陷 ED 的
    # `is_st` 同构：源面板里有、转换层/引擎没接。
    if industry_map or industry_cap or industry_neutral or risk_neutral:
        industry_map = resolve_industry_map(industry_map, sub, codes_used)
        cov = coverage(industry_map, codes_used)
        if (industry_cap or industry_neutral or risk_neutral) \
                and cov < INDUSTRY_COVERAGE_WARN:
            print(f"警告: 行业字典只覆盖可选池 {cov:.1%}（{len(codes_used)} 只），"
                  f"industry_cap / industry_neutral 会近似失效"
                  f"（缺陷 FE：先查面板 industry_sw_l1 列）", file=sys.stderr)

    # ── 除权除息比值矩阵（缺陷 EC 正解）──
    # 面板 close 是**未复权**原始价，adjfactor 是后复权因子（adj_close = close×adjfactor），
    # 于是 r[t] = adjfactor[t] / adjfactor[t−1] 恰好等于「企业行为带来的总回报倍数」
    # （现金分红全额再投资 + 送转扩股合一）。除权日把持有股数乘以 r，价值路径
    # 就等于总回报路径，而成交/估值仍走原始价，全程只有一条记账链。
    # 停牌会让该票某些交易日没有行：先沿时间 ffill 再相邻相除，累积比值不丢。
    # 越界值（r≤0 或 >10，数据异常）与 NaN 一律归 1.0 = 不做调整。
    # 同一开关还负责两处配套口径（否则只修一半会引入新偏差）：
    #   * 基准 o2o / c2c 也按 (1+ret)·r−1 换算 ⇒ 组合与基准同为总回报口径，
    #     超额不被除权读数污染（注意不是 ret·r，见缺陷 EM）；
    #   * 涨跌停判定改用复权价 ⇒ 除权日不再被误判跌停（§70.44 记录 1478 次误判，
    #     占全部跌停标记 24.4%）。
    corp_ratio_mat = None
    adjf_mat = None
    adjf_export = None
    if adjust_corporate_actions:
        if "adjfactor" not in sub.columns:
            # 面板没有 adjfactor 有两种完全不同的情形，警告必须同时交代：
            #   ① raw 口径（alphaagent CNE 适配器面板）⇒ 除权跳空被当真实亏损，
            #      绝对收益被系统性低估（缺陷 EC 的原始症状）；
            #   ② qfq 口径（`core.data.load_panel` → `_finalize_stock_df(adj="qfq")`，
            #      UI 回测走的就是这条路）⇒ 价格本身已含企业行为，无需再记账。
            # 两种情况都不需要/不应该在此报错退出，但读数不能互比（见 §70.65）。
            if getattr(profile, "asset_type", "") == "fund_nav":
                # 场外基金腿：净值面板已在 core.assets.repair_fund_nav_payouts
                # 里按前复权对齐（缺陷 ES / §70.70），分红/份额折算跳空不再被
                # 当成真实亏损 ⇒ 没有 adjfactor 是**正确形态**，不是降级，
                # 不能报「净值会被低估」（那会把人引到错的方向上）。
                print("提示: 场外基金净值已前复权对齐（分红/折算跳空已修，"
                      "缺陷 ES），无需 adjfactor 记账", file=sys.stderr)
            else:
                print("警告: 面板无 adjfactor，除权除息记账被跳过"
                      "（raw 口径下净值会被低估，前复权 qfq 面板无需该记账）",
                      file=sys.stderr)
        else:
            adjf = pivot("adjfactor").reindex(columns=close.columns)
            if adjf.notna().any().any():
                adjf = adjf.ffill()
                prev_adjf = adjf.shift(1)
                ratio = adjf / prev_adjf
                arr = ratio.to_numpy(dtype=float, copy=True)
                bad = (~np.isfinite(arr)) | (arr <= 0.0) | (arr > 10.0)
                arr[bad] = 1.0
                corp_ratio_mat = arr
                # NaN（上市首日之前）按 1.0 处理：该日没有持仓也就没有调整
                adjf_mat = adjf.fillna(1.0).to_numpy(dtype=float, copy=True)
                # 对外导出的「水平」因子：给 core.performance.forward_returns 做总回报
                # 换算用（缺陷 EU）。与上面的比值矩阵同一份素材、同一套越界处理，
                # 避免两条口径在异常值上分叉成两个答案。
                _lv = adjf_mat.copy()
                _lv[(~np.isfinite(_lv)) | (_lv <= 0.0)] = 1.0
                adjf_export = pd.DataFrame(_lv, index=close.index, columns=close.columns)
            else:
                print("警告: adjfactor 列全为 NaN，除权除息记账被跳过", file=sys.stderr)

    adx_mat = None
    if adx_filter is not None and adx_filter > 0:
        if high is None or low is None:
            print("警告: 面板无 high/low，ADX 过滤被跳过", file=sys.stderr)
        else:
            adx_mat = _compute_adx(high, low, close).values
    if regime_adx is not None and adx_mat is None:
        # 缺陷 GE（§70.107）：弱市 regime 降仓（`regime_adx`/`regime_scale`）要读
        # 「当日全池 ADX 中位数」，而那张矩阵只在 `adx_filter > 0` 时才计算
        # ⇒ 只设 `regime_adx` 不设 `adx_filter` 时，降仓**一声不响地彻底不生效**
        # （`simulate.py` 里 `market_adx=None` 分支直接跳过）。修前无任何提示，
        # 用户以为在跑「弱市减半仓」，实际是满仓。这里必须说清缺的是哪个量。
        print(
            f"警告: regime_adx={float(regime_adx):g} 需要 ADX 矩阵，而该矩阵只在 "
            f"adx_filter>0 时才计算（当前 adx_filter={adx_filter}）⇒ 弱市 regime 降仓"
            f"（regime_scale={float(regime_scale):g}）本次回测完全不生效；"
            f"要启用请同时传 adx_filter（取一个很小的正数即只提供 ADX、不筛股）"
            f"（缺陷 GE）", file=sys.stderr)

    stop_mat = None
    if chandelier_mult > 0:
        if high is None or low is None:
            print("警告: 面板无 high/low，Chandelier 出场被跳过", file=sys.stderr)
        else:
            stop_mat = (high.rolling(chandelier_period).max()
                        - chandelier_mult * _compute_atr(high, low, close, chandelier_period)).values

    close_mat = close.values
    # 停牌日 close 为 NaN，持仓按最后一笔有效收盘价（每股 ffill）继续估值，
    # 避免停牌期间市值被当成 0、复牌日净值跳变。
    close_fill_mat = close.ffill().values
    open_mat = open_.values
    turn_mat = turnover.values
    am20_mat = am20.values
    valid_close = ~np.isnan(close_mat)
    valid_open = ~np.isnan(open_mat) & (open_mat > 0)

    dates = close.index
    # 卖出费率逐日解析（缺陷 EY）：印花税是**卖出单边**征收、税率由法定调整过一次
    # （2023-08-28 由万10 减半至万5），而 SELL_COST 一直是一个常数全价（万12.5）
    # ⇒ 2023-08-28 之后每 1 元卖出多扣 0.0005。只在股票腿、调用方没显式钉死费率、
    # 且开关打开时按日期解析；否则 sell_cost 保持标量，与 2026-12-06 之前逐位相同。
    #
    # 法定费用分解（缺陷 EZ）：佣金 / 印花税 / 过户费是**三个独立法定项**，
    # 而引擎把三项合成一个费率再套「单笔最低 5 元」⇒ 印花税没有最低额却被兜住、
    # 过户费根本没进模型。⇒ 分解口径要额外带出 `sell_commission` / `stamp_duty` /
    # `transfer_fee` 三个分量；任一缺失时执行器退回合并口径（逐位等于旧行为）。
    sell_commission = None
    stamp_duty = None
    transfer_fee = 0.0
    sell_cost_base = sell_cost          # 调用方原始入参（哨兵语义要用它，不能被覆写）
    if profile.asset_type == "stock" and statutory_stamp_duty:
        sell_cost = trading_config.sell_cost_series(dates, sell_cost_base)
        # 分解只对「按法定日程解析」的那条路生效：调用方显式钉死费率时
        # （`sell_cost_series` 原样返回标量）保持合并口径，逐位等于旧行为。
        if statutory_fee_split and isinstance(sell_cost, np.ndarray):
            sell_commission = trading_config.SELL_COMMISSION
            stamp_duty = trading_config.stamp_duty_series(dates, sell_cost_base)
            transfer_fee = trading_config.TRANSFER_FEE
    T, K = close.shape
    if T < 5:
        raise ValueError("数据区间太短")

    # 基准开盘对开盘收益（§1.15）：等价改写为纯 numpy。原实现
    # `open_.where(open_ > 0).ffill().pct_change()` 在真实面板（125 日 × 4,983 列）
    # 上实测 **0.413s**，占整个 `run_backtest` 的 29%——pandas 的宽表 where/ffill/
    # pct_change 每一步都要建一整张同形 DataFrame 再做块对齐，而这里要的只是
    # 「每列按时间 ffill 后相邻相除」。数值逐位相同（同一个除法、同一处 nan_to_num），
    # 停牌/缺失日 open=0 时 inf 一并归零，避免污染等权基准。
    o2o = _open_to_open_returns(open_mat, valid_open)
    if corp_ratio_mat is not None:
        # 基准同口径（总回报）：总回报收益率 = (1+ret)·r − 1，**不是** ret·r（缺陷 EM）。
        # r 是比值（adjfactor[t]/adjfactor[t−1]），o2o 是收益率，量纲不同不能直接相乘：
        # 写成 ret·r 时事件日误差恒为 1−r，10 转 10（r=2、ret=−50%）会算成 −100%。
        # 停牌跨越的比值在 prepare 里已按 ffill 累计，与 o2o 跨越停牌的区间一致，不会错位。
        o2o = (1.0 + o2o) * corp_ratio_mat - 1.0

    # 收盘对收盘基准（缺陷 EJ）：现金/整手路径的净值按 `close_fill_mat` 收盘估值，
    # 基准必须用同一估值边界，否则「超额」里混进一天错位的日内腿噪声
    # （实测 σ 37.47% → 16.51%，§70.61）。停牌日按 ffill 价，收益记 0。
    c2c = np.zeros_like(close_mat, dtype=float)
    prev_px = close_fill_mat[:-1]
    cur_px = close_fill_mat[1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((prev_px > 0) & (cur_px > 0), cur_px / prev_px - 1.0, 0.0)
    c2c[1:] = np.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0)
    if corp_ratio_mat is not None:
        # 与 o2o 同一套总回报处理：除权日跳空按 adjfactor 比值回补，
        # 同样是 (1+ret)·r − 1（缺陷 EM），不是 ret·r。
        c2c = (1.0 + c2c) * corp_ratio_mat - 1.0

    start_idx = int(np.argmax(dates >= start_ts)) if (dates >= start_ts).any() else 0
    if freq == "daily":
        signal_idx = list(range(max(1, start_idx)))
    elif freq == "monthly":
        signal_idx = [i - 1 for i in range(1, T) if dates[i].month != dates[i - 1].month]
    elif freq == "semiannual":
        # 每年 3 月/9 月换仓：信号取前一交易日收盘，次日开盘成交
        signal_idx = [i - 1 for i in range(1, T)
                      if dates[i].month != dates[i - 1].month
                      and dates[i].month in (3, 9)]
    else:
        signal_idx = [i for i, d in enumerate(dates) if d.weekday() == 4]
    exec_dates = [i + 1 for i in signal_idx if i + 1 < T]
    # 模拟盘不支持空头；空头回测继续走权重模型
    use_cash = bool(cash_mode) and not long_short
    if freq == "daily":
        # 每日收盘信号 -> 次日开盘成交，现金/权重模式统一每日调仓
        exec_dates = list(range(max(1, start_idx), T))
    if use_cash:
        # 与模拟盘一致：窗口起点即首次调仓日（立即建仓）
        exec_dates = sorted(set(exec_dates) | {start_idx})
    limit_up = limit_down = None
    # ST 标记有**两个**消费者（缺陷 GG，§70.109）：
    #   ① limit_flags → build_limit_flags（ST 是 5% 涨跌停带，不是板块 10%）；
    #   ② exclude_st   → 选股池剔除（生产名单 `predict_ml_composite` 恒剔 ST）。
    # 此前它只长在 `if limit_flags:` 里面，于是「要涨跌停 × 不要剔除」的调用方
    # 顺手也拿不到标记。标记与消费解耦：有任一消费者就构造。
    st_mask = None
    if limit_flags or exclude_st:
        st_mask = _st_mask_from_panel(sub, cal, close.columns, keys)
        if st_mask is None:
            st_mask = _load_st_mask_for(cal, codes_used, calc_start, end_ts)
        if st_mask is None:
            print("警告: 无 ST 标记来源（面板无 is_st 且 CNE trading_status 不可用），"
                  "ST 涨跌停按板块比例近似 → 可成交性偏乐观"
                  + ("；exclude_st 无法生效，ST 仍在选股池内（缺陷 GG）"
                     if exclude_st else ""),
                  file=sys.stderr)
    if limit_flags:
        # 缺陷 GA（§70.103）：修前这里是 `if use_cash and limit_flags:` ⇒ 权重向量支路
        # （`cash_mode=False` 或 `long_short=True`）连涨跌停标记都不计算，
        # `limit_flags=True` 与 `False` 给出同一条净值（实测 Δ=0.000e+00）。
        # 涨跌停是执行可成交性约束，与撮合方式无关 ⇒ 标记按开关生成、由各支路消费。
        # 涨跌停判定用复权价：未复权的除权跳空会被读成「跌停」⇒ 卖不出（§70.44
        # 记录 1478 次误判、占全部跌停标记 24.4%）。开关关闭时退回原始价（旧口径）。
        if adjf_mat is not None:
            px_close = pd.DataFrame(close.to_numpy(dtype=float) * adjf_mat,
                                    index=close.index, columns=close.columns)
            px_open = pd.DataFrame(open_.to_numpy(dtype=float) * adjf_mat,
                                   index=open_.index, columns=open_.columns)
        else:
            px_close, px_open = close, open_
        limit_up, limit_down, _, _ = build_limit_flags(px_close, px_open, st_mask=st_mask)
    # 预热模式：窗口起点不继承预热段持仓，也不在窗口起点当天调仓，
    # 与"全量算因子、窗口起点从零开始"的旧脚本语义一致。
    exec_set = ({i for i in exec_dates if i != start_idx}
                if (warmup_days and not use_cash) else set(exec_dates))

    vol_on = vol_target_annual is not None
    # vol targeting 数据通道：把收盘价宽表与调仓信号日序列挂到 builder 上，
    # build_targets 按调用顺序消费信号日、切片"截至该日"的窗口估 σ_p
    # （消费日期 ≤ 真实信号日，无前视）。功能关（vol_on=False）时不注入，
    # builder 保持旧默认状态。
    vol_signal_dates = None
    if vol_on:
        vol_signal_dates = [dates[i] for i in sorted(set(
            i for i in (e - 1 for e in exec_dates if e > 0) if 0 <= i < T))]
    portfolio_builder = PortfolioBuilder(
        codes_used, industry_map, industry_cap,
        close_history=close if vol_on else None,
        signal_dates=vol_signal_dates,
    )
    # 选股策略对象：把散装选股参数收拢，选股逻辑统一走 build_targets
    selection_policy = SelectionPolicy(
        count_mode=selection_mode, top_n=top_n, pct=selection_pct,
        min_positions=min_positions, max_positions=max_positions,
        ascending=ascending, min_score=min_score,
        industry_cap=industry_cap,
        regime_adx=regime_adx, regime_scale=regime_scale,
        vol_target_annual=vol_target_annual, vol_target_lo=vol_target_lo,
        vol_target_hi=vol_target_hi, vol_target_window=vol_target_window,
        weight_mode=weight_mode,
    )

    return {
        "profile": profile, "spread_bps": spread_bps,
        "min_commission": min_commission, "buy_cost": buy_cost,
        "sell_cost": sell_cost, "start_ts": start_ts, "end_ts": end_ts,
        "sell_commission": sell_commission, "stamp_duty": stamp_duty,
        "transfer_fee": transfer_fee,
        "cal": cal, "close": close, "open_": open_, "turnover": turnover,
        "am20": am20, "turn20": turn20, "high": high, "low": low,
        "volume_w": volume_w, "codes_used": codes_used,
        "adx_mat": adx_mat, "stop_mat": stop_mat,
        "close_mat": close_mat, "close_fill_mat": close_fill_mat,
        "corp_ratio_mat": corp_ratio_mat,
        "adjfactor": adjf_export,
        "open_mat": open_mat, "turn_mat": turn_mat, "am20_mat": am20_mat,
        "valid_close": valid_close, "valid_open": valid_open,
        "dates": dates, "T": T, "K": K, "o2o": o2o, "c2c": c2c, "start_idx": start_idx,
        "exec_dates": exec_dates, "use_cash": use_cash,
        "limit_up": limit_up, "limit_down": limit_down, "exec_set": exec_set,
        # ST 逐日标记（index=交易日, columns=代码）。缺陷 GG：选股池剔除要用它，
        # 由 factor_matrix 在因子矩阵装配完成后统一置 NaN（单一落点）。
        "st_mask": st_mask,
        "portfolio_builder": portfolio_builder,
        "selection_policy": selection_policy,
        "capital": capital, "top_n": top_n, "freq": freq,
        "amount_q": amount_q, "affordable": affordable, "lot_size": lot_size,
        "warmup_days": warmup_days, "cash_mode": cash_mode,
        "limit_flags": limit_flags, "slippage_bps": slippage_bps,
        "max_participation": max_participation, "max_weight": max_weight,
        "sell_down_to_target": sell_down_to_target,
        "weight_band": weight_band,
        "industry_map": industry_map, "industry_cap": industry_cap,
        "factor_builder": factor_builder, "external_scores": external_scores,
        "factor_weights": factor_weights,
        "factor_directions": factor_directions, "analyze": analyze,
        "long_short": long_short, "short_n": short_n,
        "short_cost_rate": short_cost_rate,
        "industry_neutral": industry_neutral, "use_financial": use_financial,
        "risk_neutral": risk_neutral, "adx_filter": adx_filter,
        "chandelier_mult": chandelier_mult,
        "chandelier_period": chandelier_period,
        "regime_adx": regime_adx, "regime_scale": regime_scale,
        "selection_mode": selection_mode, "selection_pct": selection_pct,
        "min_positions": min_positions, "max_positions": max_positions,
        "min_score": min_score,
        "execution_profile": execution_profile,
        "share_classes": share_classes,
        "impact_coef": impact_coef, "impact_vol": impact_vol,
        "use_screener": cfg.use_screener,
        "screener_lookback": cfg.screener_lookback,
        "screener_min_ic": cfg.screener_min_ic,
        "screener_max_corr": cfg.screener_max_corr,
        "screener_factors": cfg.screener_factors,
        "signal_indices": sorted(set(i for i in
            (e - 1 for e in exec_dates if e > 0)
            if 0 <= i < T)),
    }
