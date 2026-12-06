"""面板价格口径（缺陷 EN，§70.65）的回归测试。

背景：同一份 `stock_daily.parquet` 被两条链路按**两套价格刻度**消费——

  * 引擎面板 `core.data.load_panel`（UI 回测、`backend/services/common.py`）
    旧默认 `adj="qfq"`，且输出列把 `adjfactor`/`is_st` 一起丢掉
    ⇒ 缺陷 EC（除权记账）、EL（事件引擎记账）在这条路上**静默不生效**，
       缺陷 ED 退化成用 10% 板块幅度判 ST 涨跌停。
  * alphaagent CNE 适配器面板（ML 门禁、脚本链路）是 **raw + adjfactor**
    ⇒ EC/ED/EL 全部生效。

两条链路的数字因此**不可比较**，且前复权还带来两个副作用：
① 历史价格随最新 `adj_factor` 漂移（每拉一次分红，同一窗口的回测结果就变）；
② qfq 不是真实成交价，整手取整/最低佣金/最小买入额的可行性被系统性放大
   （002594.SZ 2025-07-29 除权：raw 337.00 → qfq 110.57，10 万本金能买的名数差 3 倍）。

本测试钉住四条语义：
  1. `raw` 口径不改价格，并且**带出** `adjfactor`（引擎记账的唯一依据）；
  2. `qfq` 口径改价格，并且**不带** `adjfactor`（价格已复权，再记账就是双算）；
  3. `is_st` 与价格口径无关，两个口径都带出（ED 的本地表来源）；
  4. `load_panel` 的默认 `price_basis` 必须是 `"raw"`（改回去就是改口径，必须报错）。
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from core.data import panel as panel_mod


def _raw_df() -> pd.DataFrame:
    """3 天单票：第 3 天 10 转 10（价格腰斩 + 因子翻倍）。"""
    return pd.DataFrame({
        "ts_code": ["002594.SZ"] * 3,
        "date": pd.to_datetime(["2025-07-28", "2025-07-29", "2025-07-30"]),
        "open": [337.00, 168.50, 111.42],
        "high": [340.00, 170.00, 113.00],
        "low": [335.00, 167.00, 110.00],
        "close": [337.00, 168.50, 111.42],
        "volume": [1e5, 2e5, 1e5],
        "amount": [3.4e9, 3.4e9, 1.1e9],
        "turnover": [0.4289, 0.8578, 0.4289],
        "adj_factor": [1.0, 2.0, 2.0],
        "is_st": [0, 0, 1],
    })


def test_raw_keeps_prices_and_carries_adjfactor() -> None:
    out = panel_mod._finalize_stock_df(_raw_df(), adj="raw")
    assert "adjfactor" in out.columns, "raw 口径必须带 adjfactor（引擎记账依据）"
    assert "is_st" in out.columns
    # 价格逐位不变（真实成交价）
    np.testing.assert_allclose(out["close"].to_numpy(),
                               np.array([337.00, 168.50, 111.42]))
    # 因子随行
    np.testing.assert_allclose(out["adjfactor"].to_numpy(),
                               np.array([1.0, 2.0, 2.0]))
    # turn20/am20 仍是比例/元口径（换算常量走 panel_schema）
    assert abs(float(out["turnover"].iloc[0]) - 0.004289) < 1e-9


def test_qfq_scales_prices_and_drops_adjfactor() -> None:
    df = _raw_df()
    last_adj = pd.DataFrame({"ts_code": ["002594.SZ"], "last_adj": [2.0]})
    out = panel_mod._finalize_stock_df(df, last_adj=last_adj, adj="qfq")
    assert "adjfactor" not in out.columns, (
        "前复权价再带 adjfactor 会让引擎双算企业行为（缺陷 EC/EL）"
    )
    # 锚定最新因子：第 1 天 *1/2，除权日之后不动
    np.testing.assert_allclose(out["close"].to_numpy(),
                               np.array([168.50, 168.50, 111.42]))


def _phi() -> None:
    return None


def test_qfq_breaks_lot_feasibility_but_raw_does_not() -> None:
    """同一笔 100 万本金、10 名等权（每名 10 万）：qfq 把「买不起」的高价股变得买得起。"""
    budget = 1_000_000.0 / 10.0
    lot = 100
    raw_close, qfq_close = 337.00, 110.57
    assert int(budget // (raw_close * lot)) == 2       # 真实价：只能买 2 手（6.74 万）
    assert int(budget // (qfq_close * lot)) == 9       # 前复权：误判能买 9 手（9.95 万）
    # 一手的最小买入额也差 3 倍
    assert (raw_close * lot) / (qfq_close * lot) > 3.0
    # 10 万本金 / 10 名（每名 1 万）时，两种口径都买不起一手 ⇒ 该名字必须被跳过，
    # 而不是像前复权那样给出「能买」的假读数。
    for px in (raw_close, qfq_close):
        assert int((100_000.0 / 10.0) // (px * lot)) == 0


def test_is_st_survives_both_bases() -> None:
    raw = panel_mod._finalize_stock_df(_raw_df(), adj="raw")
    last_adj = pd.DataFrame({"ts_code": ["002594.SZ"], "last_adj": [2.0]})
    qfq = panel_mod._finalize_stock_df(_raw_df(), last_adj=last_adj, adj="qfq")
    for out in (raw, qfq):
        assert "is_st" in out.columns, "is_st 与价格口径无关，必须始终带出（缺陷 ED）"
        assert int(out["is_st"].iloc[-1]) == 1


def test_load_panel_default_price_basis_is_raw() -> None:
    """默认值就是口径：改回 qfq 等于把 EC/EL 关掉，必须在这里炸掉。"""
    sig = inspect.signature(panel_mod.load_panel)
    assert sig.parameters["price_basis"].default == "raw"
    sig_impl = inspect.signature(panel_mod._load_panel_impl)
    assert sig_impl.parameters["price_basis"].default == "raw"
    sig_pg = inspect.signature(panel_mod._load_panel_pg_parquet)
    assert sig_pg.parameters["adj"].default == "raw"


def test_missing_adjfactor_column_absent_when_source_lacks_it() -> None:
    """源表没有 adj_factor 时不能凭空造出 adjfactor=1.0 假装记账成功。"""
    df = _raw_df().drop(columns=["adj_factor"])
    out = panel_mod._finalize_stock_df(df, adj="raw")
    assert "adjfactor" not in out.columns
