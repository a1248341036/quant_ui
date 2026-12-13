from __future__ import annotations

"""涨跌停/停牌标记计算。

面板数据是前复权日线，没有现成的涨跌停标记，这里用涨跌幅近似识别。
判定基准是**开盘价相对前收的涨幅**：引擎统一在开盘时点成交，
判定口径应为"此刻还能不能成交"——
- 涨停：开盘涨幅 >= 板块限制 - 容差（开盘即封死，买不进）
- 跌停：开盘跌幅 >= 板块限制 - 容差（开盘封死跌停，卖不出）
- 一字板：开盘封板且收盘价与开盘价一致（全天未开板）
- 停牌：开盘价缺失（引擎已用 valid_open 处理不可交易）

盘中才封板的股票开盘仍可正常成交，不会被提前剔除。

板块限制：沪深主板 10%，创业板/科创板 20%，北交所 30%。
ST 股 5%：当调用方传入逐日 ST 标记（st_mask）时按 5% 判定，
缺标记（无 ST 数据源 / 历史早于 ST 覆盖）退化为按板块比例近似。
**5% 只适用于主板**（缺陷 2026-12-14）：创业板/科创板 ST 仍是 20%、北交所 ST 仍
与普通票同带，交易所自有涨跌停价的隐含比例可直证（见 `_ST_APPLIES_TO_BASE`）。
"""

from functools import lru_cache

import numpy as np
import pandas as pd


@lru_cache(maxsize=8192)
def limit_ratio(code: str) -> float:
    """按代码前缀返回涨跌停幅度（小数）。"""
    # 基金/ETF：沪市 5 开头、深市 15/16/18 开头，多数无涨跌幅限制或规则不同，
    # 用 1.0 使其不会被近似识别为涨跌停
    if code.startswith(("5", "15", "16", "18")):
        return 1.0
    if code.startswith(("300", "301", "688", "689")):
        return 0.20
    if code.startswith(("8", "4", "920")):
        return 0.30
    return 0.10


_ST_RATIO = 0.05

# ST 的 5% 只对「基础比例 0.10」的板块（沪深主板）成立。
# 交易所自有 `up_limit/pre_close−1` 是这套规则的独立真值来源，2025+ 实测中位：
# 主板ST **0.0501**、主板非ST **0.1000**、创业板/科创板ST **0.2000**（n=15031，
# 0.199~0.202 占 96.9%）、创业板/科创板非ST 0.2000 ⇒ 把 5% 套到所有非基金板块
# 会让双创 ST 在开盘涨 4.5%~19.5% 时被误判涨停（买不进）、跌同样幅度误判跌停
# （卖不出）。7 年口径实测多打出 1058 个假标记（51724 → 50666）。
_ST_APPLIES_TO_BASE = 0.10


def build_limit_flags(
    close: pd.DataFrame,
    open_: pd.DataFrame,
    st_mask: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (limit_up, limit_down, one_word_up, one_word_down) 布尔矩阵。

    矩阵形状与 close 一致（行=交易日，列=股票），True 表示当日处于该状态。
    涨跌幅基于前复权开盘价/前日收盘价，NaN（停牌/无历史）不会被识别为
    涨跌停。

    st_mask: 可选，与 close 同形状的布尔 DataFrame（index=交易日,
    columns=代码，True=当日为 ST/*ST）。为 True 的位置涨跌停幅度按 5%
    计算；未传/全 NaN/缺失列时该股按板块比例（limit_ratio）近似。
    """
    # ── 纯 numpy 实现（口径逐位不变，2026-12-13）──
    # 修前整段走宽表：`close.shift(1)` + `open_/prev - 1` + 比较 + `DataFrame(False)`
    # 分配 + `.loc` 赋值 + `np.where(...)` 再套一层 DataFrame + 四处
    # `.values.astype(bool)`，98×4,970 的表上实测 **16.2ms**，而它只要做的是
    # 「逐元素比较」。改成一次取值 + 原地算术 + 直接比较后 **≈4ms**；
    # 元素级语义完全等价：NaN 参与的比较仍为 False，`shift(1)` 的首行仍取 NaN，
    # 比值矩阵仍是「ST 且该板块真的有涨跌停（limit_ratio<1）才用 5%」。
    # 这块占 prepare 约 10%，而 prepare 已是 run_backtest 的最大单项。
    codes = close.columns.tolist()
    close_np = close.to_numpy(dtype=float)
    open_np = open_.reindex(index=close.index, columns=close.columns).to_numpy(dtype=float)
    prev_close = np.full_like(close_np, np.nan)
    prev_close[1:] = close_np[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        open_ret = open_np / prev_close - 1.0

    base_ratios = np.fromiter((limit_ratio(c) for c in codes), dtype=float, count=len(codes))
    base_ratios = base_ratios.reshape(1, -1)
    st_np = None
    if st_mask is not None and len(st_mask):
        # 对齐到 close 的索引/列：缺失日期/代码按非 ST 处理（= False）。
        # 用「交集位置 + np.ix_ 赋值」而不是 `reindex`：bool 表 reindex 出缺失列会
        # 退化成 object dtype，`to_numpy(dtype=bool, na_value=False)` 对 object 里的
        # NaN 走 `bool(nan) == True`（实测：缺列反而被当成 ST，`test_limit.py::
        # test_st_mask_missing_column_falls_back_to_board` 直接抓到这个退化）。
        st_np = np.zeros(close_np.shape, dtype=bool)
        st_idx = close.index.get_indexer(st_mask.index)
        st_cols = close.columns.get_indexer(st_mask.columns)
        keep_r = st_idx >= 0
        keep_c = st_cols >= 0
        if keep_r.any() and keep_c.any():
            src = st_mask.to_numpy(dtype=bool)[np.ix_(keep_r, keep_c)]
            st_np[np.ix_(st_idx[keep_r], st_cols[keep_c])] = src
        # ST 5% 只对**主板**（基础比例 0.10）生效。旧写法是 `base_ratios < 1.0`，
        # 把 5% 套到了创业板/科创板（0.20）与北交所（0.30）⇒ 双创 ST 在开盘涨
        # 4.5%~19.5% 时被误判涨停（买不进）、跌同样幅度误判跌停（卖不出）。
        st_np &= np.isclose(base_ratios, _ST_APPLIES_TO_BASE)
        if not st_np.any():
            st_np = None

    # 判据「开板幅度 ≥ 涨跌停比例 − 0.005」。修前为了 IM 上下一体的比值矩阵，
    # 先 `np.where(st, 5%, 板块比例)` 造一张 98×4,970 的 float 矩阵再 `− 0.005`
    # （实测 ~4ms 纯分配）；这里改成两段布尔或：板块档 + ST 档，只在真有 ST 行时
    # 才多算一次比较（等价：ST 单元格取 5%，非 ST 取板块比例）。
    band = base_ratios - 0.005
    limit_up_mat = open_ret >= band
    limit_down_mat = open_ret <= -band
    if st_np is not None:
        st_band = _ST_RATIO - 0.005
        limit_up_mat |= st_np & (open_ret >= st_band)
        limit_down_mat |= st_np & (open_ret <= -st_band)

    # 一字板：开盘即封在该价位，且**全天没有离开过**这个价位。
    # 本函数只拿到 open/close 两列，所以判据只能是「收盘价 == 开盘价」——
    # 盘中有没有过一瞬离开需要 high/low，这里没有（要判得更严必须改函数签名，
    # 由 prepare/runner 传入 high/low）。
    # 修前写的是单向比较 `open_ >= close - 1e-6`（跌停侧是 `open_ <= close + 1e-6`）：
    # 只要求「收盘不高于开盘」，于是「开盘封涨停、盘中回落」的票也被算成一字板
    # （实测 open=+10%、close=+3% ⇒ limit_up 与 one_word_up 同时为 True）。
    # 一字板的必要条件是两个方向都不动，补上另一侧。
    _pX_tol = 1e-6
    flat = np.abs(close_np - open_np) <= _pX_tol
    return (limit_up_mat,
            limit_down_mat,
            limit_up_mat & flat,
            limit_down_mat & flat)
