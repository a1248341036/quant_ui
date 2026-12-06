"""前端指标分类表与引擎实际键名的同源校验（缺陷 HN / §70.139）。

问题形态（纪律 102「手挑字段必然漏第 N+1 个」）：`static/src/utils/format.js` 的
`PCT_KEYS` / `RATIO_KEYS` 是一份**手抄**的指标键表，与真正生产这些键的
`core/metrics.py` 没有任何机械联系。实测漏了两个、抄错一个：

- `超额年化` 漏登记 ⇒ 回测页头条超额被 `fmt()` 渲染成 `0.32`（读成 0.32%，真值 32.14%）；
- `夏普` 漏登记（表里只有 QuantStats 的 `夏普比率`）⇒ 走 `fmt()` 两小数；
- `卡玛` 误登记进 `PCT_KEYS` ⇒ 1.23 倍的卡玛被渲染成 `123.00%`。

本测试把「引擎会下发哪些键」用**真实函数调用**取出来（不手抄第二份名单，纪律 116），
再逐个要求前端分类表显式登记。引擎将来新增指标而前端没登记，这里就会失败 ——
这正是想要的：**新增读数必须同时回答「这是百分比还是倍数」**。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core import metrics as metrics_mod

ROOT = Path(__file__).resolve().parents[1]
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
HISTORY_VUE = ROOT / "static" / "src" / "views" / "History.vue"
BACKTEST_VUE = ROOT / "static" / "src" / "views" / "Backtest.vue"


def _engine_metric_keys() -> set[str]:
    """引擎/报告会下发的指标键（真实调用，不手抄）。"""
    idx = pd.bdate_range("2024-01-01", periods=520)
    rng = np.random.default_rng(7)
    nav = pd.Series(1.0 + np.cumsum(rng.normal(0.0006, 0.01, len(idx))), index=idx)
    bench = pd.Series(1.0 + np.cumsum(rng.normal(0.0003, 0.009, len(idx))), index=idx)
    keys: set[str] = set()
    keys |= set(metrics_mod.compute_metrics(nav))
    keys |= set(metrics_mod.compute_excess_metrics(nav, bench))
    profile_fn = getattr(metrics_mod, "compute_excess_profile", None)
    if profile_fn is not None:
        keys |= set(profile_fn(nav, bench))
    return keys


def _js_key_set(name: str) -> set[str]:
    src = FORMAT_JS.read_text(encoding="utf-8")
    m = re.search(rf"const {name} = new Set\(\[(.*?)\]\);", src, re.S)
    if not m:
        # 允许跨行的写法：抓到下一个 ']);' 为止
        m = re.search(rf"const {name} = new Set\(\[(.*?)\n\]\);", src, re.S)
    assert m, f"format.js 里找不到 {name} 集合"
    return set(re.findall(r"'([^']+)'", m.group(1)))


def test_every_engine_metric_key_is_classified():
    """引擎下发的每个指标键都必须在前端分类表里显式登记。"""
    unclassified = sorted(_engine_metric_keys() - _js_key_set("PCT_KEYS")
                          - _js_key_set("RATIO_KEYS") - _js_key_set("INT_KEYS"))
    assert not unclassified, (
        "前端未登记的单位口径（会走 fmt() 渲染成裸数字）：" + "、".join(unclassified)
        + " —— 在 static/src/utils/format.js 的 PCT_KEYS / RATIO_KEYS / INT_KEYS 里加一条"
    )


def test_excess_annual_is_percent():
    """`超额年化` 是小数口径（0.3214 = 32.14%）。"""
    assert "超额年化" in _js_key_set("PCT_KEYS")


def test_calmar_is_ratio_not_percent():
    """`卡玛` = 年化/|最大回撤| 的倍数，不能当百分比渲染（修复前 1.23 → 123.00%）。"""
    assert "卡玛" in _js_key_set("RATIO_KEYS")
    assert "卡玛" not in _js_key_set("PCT_KEYS")


def test_sharpe_is_ratio():
    assert "夏普" in _js_key_set("RATIO_KEYS")


def test_metric_text_has_suffix_fallback():
    """显式表之外的兜底：后缀语义规则必须在，且 metricText 经由 classifyKey 分派。"""
    src = FORMAT_JS.read_text(encoding="utf-8")
    assert "function classifyKey" in src
    assert "PCT_SUFFIX" in src and "RATIO_SUFFIX" in src
    assert "switch (classifyKey(k))" in src


def test_history_detail_uses_metric_text():
    """历史详情的指标卡必须走 metricText，不能 `num()` 全量渲染（百分比会变裸小数）。"""
    src = HISTORY_VUE.read_text(encoding="utf-8")
    assert "metricText(k, v)" in src
    assert "{{num(v)}}" not in src, "历史详情仍把百分比指标渲染成裸小数"


def test_cost_reading_has_frontend_consumer():
    """HM 下发的成本读数必须有页面消费者，且缺列显示「未测」而不是 0.00%。"""
    hist = HISTORY_VUE.read_text(encoding="utf-8")
    bt = BACKTEST_VUE.read_text(encoding="utf-8")
    # 历史页：列 + 缺列语义
    assert "年成本" in hist and "fee_annual_pct" in hist
    assert "costText" in hist and "未测" in hist
    # 回测页：成本卡读 btResult.cost，且口径/可用性随读数显示
    assert "btResult.cost" in bt
    assert "fee_annual_pct" in bt
    assert "available === false" in bt
    assert "costBranch" in bt
