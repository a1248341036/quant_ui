# -*- coding: utf-8 -*-
"""分箱塌缩口径契约测试（2026-12-05，缺陷 DF + DG）。

两个被这条测试锁死的错误，都在改动前**真实存在于主分支**：

1. **`collapse_ratio` 只在「已判不可用」的分支返回**（缺陷 **DF**，`portfolio.py` 的
   `n_days == 0` 与 `ratio > 0.5` 两处）。成功分支不带这个键，于是
   `delivery_checker.py` 与 `eval/service.py` 里声明的 `> 0.30` 门槛在
   `(0.30, 0.50]` 区间永远拿到 `None` —— **声明阈值 0.30，实际生效阈值 0.50**。
   现有 152 池里落在该区间的因子是 0 个，所以这条错误从未被任何产物暴露。

2. **`annualized_long_group_excess_return` 完全没有塌缩检测**（缺陷 **DG**，
   `ic.py`）。`pd.qcut(..., duplicates="drop")` 在塌缩时静默减少箱数，
   `except ValueError` 分支回落到 `rank(method="first")` 按索引顺序打破并列，
   把常数簇伪造成十分位。实测 `clv_rev_gated_chip_wma3` 因此报出
   **59.3%** 的多头组年化超额，而同一因子的 `quantile_portfolio` 是
   `collapse_ratio=0.9858 / available=0` —— 同一因子两个阶段的方向完全相反。

附带发现：`tests/test_eval_dedup_and_collapse.py::test_partial_collapse_still_available`
的 docstring 写着「并记录 collapse_ratio」，但断言只验了 `available` 与 `n_days`，
**从未检查过这个字段**。测试名给了假的信心，这是缺键长期不被发现的原因。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.factor.metrics import (
    annualized_long_group_excess_return,
    quantile_portfolio_metrics,
)
from alphaagent.factor.metrics._core import COLLAPSE_RATIO_UNAVAILABLE


def _panel(n_days: int = 60, n_inst: int = 40, seed: int = 11) -> pd.DataFrame:
    days = pd.bdate_range("2024-01-01", periods=n_days)
    inst = [f"S{i:03d}" for i in range(n_inst)]
    idx = pd.MultiIndex.from_product([days, inst], names=["datetime", "instrument"])
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.02, len(idx))
    return pd.DataFrame({"adj_close": 10.0 * np.exp(np.cumsum(ret))}, index=idx)


def _label_from(panel: pd.DataFrame) -> pd.Series:
    close = panel["adj_close"]
    entry = close.groupby(level="instrument", sort=False).shift(-1)
    exit_ = close.groupby(level="instrument", sort=False).shift(-2)
    return exit_ / entry - 1.0


def _factor(panel: pd.DataFrame, collapsed_days: int, seed: int = 3) -> pd.Series:
    """连续因子，但前 ``collapsed_days`` 天被压成 2 个唯一值（塌缩）。"""
    dts = panel.index.get_level_values("datetime")
    days = pd.DatetimeIndex(pd.unique(dts))
    rng = np.random.default_rng(seed)
    vals = rng.normal(0, 1, len(panel))
    for d in days[:collapsed_days]:
        mask = np.asarray(dts == d)
        n = int(mask.sum())
        vals[mask] = np.tile([0.1, 0.2], n // 2 + 1)[:n]
    return pd.Series(vals, index=panel.index)


# label 尾部有 2 天 NaN → 那 2 天在 max(min_stocks, n_groups) 处就被跳过，
# 不计入 processed_days。所以 60 天的面板 processed_days = 58。
_PROCESSED = 58


class TestCollapseRatioAlwaysReported:
    """契约一：`collapse_ratio` 在**所有**分支都要带真值，不只「已判不可用」时。"""

    def test_constant_is_shared_and_sane(self):
        assert COLLAPSE_RATIO_UNAVAILABLE == 0.5

    def test_clean_factor_reports_zero(self):
        panel = _panel()
        fac = _factor(panel, collapsed_days=0)
        out = quantile_portfolio_metrics(fac, _label_from(panel), cost_bps=0.0, n_groups=10)
        assert out["available"] is True
        assert out["collapse_ratio"] == 0.0

    def test_partial_collapse_reports_true_ratio(self):
        """10/58 天塌缩 → 成功分支必须报 0.1724，而不是缺键。"""
        panel = _panel()
        fac = _factor(panel, collapsed_days=10)
        out = quantile_portfolio_metrics(fac, _label_from(panel), cost_bps=0.0, n_groups=10)
        assert out["available"] is True
        assert out["collapse_ratio"] == pytest.approx(10 / _PROCESSED, abs=1e-3)

    def test_ratio_band_30_to_50_is_now_visible(self):
        """**这条是修复的主目标**：(0.30, 0.50] 区间的比值此前不可见。

        24/58 = 0.4138，落在 (0.30, 0.50]：`available` 仍是 True（未过半），
        但 `collapse_ratio` 必须真实暴露，`> 0.30` 的交付门槛才第一次能触发。
        """
        panel = _panel()
        fac = _factor(panel, collapsed_days=24)
        out = quantile_portfolio_metrics(fac, _label_from(panel), cost_bps=0.0, n_groups=10)
        assert out["available"] is True, "0.4138 < 0.5，整体仍判可用"
        assert "collapse_ratio" in out, "修复前这里 KeyError —— 门槛根本看不到这个值"
        ratio = float(out["collapse_ratio"])
        assert 0.30 < ratio <= 0.50
        assert ratio == pytest.approx(24 / _PROCESSED, abs=1e-3)
        # 这正是 delivery_checker / eval 预筛的判据
        assert ratio > 0.30

    def test_full_collapse_still_unavailable(self):
        panel = _panel()
        fac = _factor(panel, collapsed_days=60)
        out = quantile_portfolio_metrics(fac, _label_from(panel), cost_bps=0.0, n_groups=10)
        assert out["available"] is False
        assert out["error"] == "insufficient_distinct_values"
        assert out["collapse_ratio"] == 1.0


class TestLongGroupExcessReturnCollapseGuard:
    """契约二：多头组毛值超额不得在塌缩上伪造数字，且与 above 常量同源。"""

    def test_fully_constant_factor_returns_nan(self):
        """整天同值 → qcut 抛 ValueError。修复前走 rank(method="first") 伪造十分位。"""
        panel = _panel()
        vals = np.full(len(panel), 0.5)
        fac = pd.Series(vals, index=panel.index)
        out = annualized_long_group_excess_return(
            fac, _label_from(panel), direction=1
        )
        assert np.isnan(out), "常数簇上「最高十分位」不存在，不能产出数字"

    def test_two_value_factor_returns_nan(self):
        """每天只有 2 个唯一值 → collapse 占比 1.0 → nan。"""
        panel = _panel()
        fac = _factor(panel, collapsed_days=60)
        out = annualized_long_group_excess_return(
            fac, _label_from(panel), direction=1
        )
        assert np.isnan(out)

    def test_continuous_factor_is_finite(self):
        panel = _panel()
        fac = _factor(panel, collapsed_days=0)
        out = annualized_long_group_excess_return(
            fac, _label_from(panel), direction=1
        )
        assert np.isfinite(out)

    def test_over_half_collapse_returns_nan_under_half_is_finite(self):
        """30/58 = 0.5172 > 0.5 → nan；24/58 = 0.4138 ≤ 0.5 → 有限值。"""
        panel = _panel()
        label = _label_from(panel)
        over = annualized_long_group_excess_return(
            _factor(panel, collapsed_days=30), label, direction=1
        )
        under = annualized_long_group_excess_return(
            _factor(panel, collapsed_days=24), label, direction=1
        )
        assert np.isnan(over)
        assert np.isfinite(under)

    def test_collapsed_days_are_skipped_not_fabricated(self):
        """把塌缩天整段从面板里删掉，结果必须与「跳过塌缩天」一致。

        这条锁死「跳过」而不是「降级减箱」：减箱会用到这些天，删掉就会变值。
        """
        panel = _panel()
        collapsed = 12
        dts = panel.index.get_level_values("datetime")
        days = pd.DatetimeIndex(pd.unique(dts))
        keep_days = days[collapsed:]
        keep_mask = np.asarray(np.isin(dts, keep_days))

        fac = _factor(panel, collapsed_days=collapsed)
        label = _label_from(panel)
        with_collapsed = annualized_long_group_excess_return(
            fac, label, direction=1, holding_days=1
        )

        # 只保留未塌缩的天（factor / label 同步裁）
        fac_trim = fac[keep_mask]
        label_trim = label[keep_mask]
        trimmed = annualized_long_group_excess_return(
            fac_trim, label_trim, direction=1, holding_days=1
        )

        assert np.isfinite(with_collapsed) and np.isfinite(trimmed)
        assert with_collapsed == pytest.approx(trimmed, rel=1e-9, abs=1e-12)

    def test_direction_flips_long_side(self):
        """方向 -1 取最低组，不应与 +1 相同。"""
        panel = _panel()
        fac = _factor(panel, collapsed_days=0)
        label = _label_from(panel)
        up = annualized_long_group_excess_return(fac, label, direction=1)
        down = annualized_long_group_excess_return(fac, label, direction=-1)
        assert np.isfinite(up) and np.isfinite(down)
        assert up != pytest.approx(down, rel=1e-6)


class TestCollapseHintWording:
    """短路文案不得把两个口径当成一个（缺陷 DI，㉖ 号复核问的实例）。

    旧文案写「该结构在 stage_one（要求组数 ≥ 8）必然失败」。逐日塌缩率与聚合
    分箱数之间没有必然关系，这句全称断言既高估了确定性，也会把模型推向
    「反正必然失败」的错误归因。
    """

    def test_does_not_claim_stage_one_must_fail(self):
        from alphaagent.factor.mining.eval.service import _collapse_hint

        text = _collapse_hint(0.42)
        assert "必然失败" not in text
        assert "必然" not in text

    def test_names_both_calibers(self):
        """必须同时点名逐日口径与聚合口径，并写清不是同一个量。"""
        from alphaagent.factor.mining.eval.service import _collapse_hint

        text = _collapse_hint(0.42)
        assert "逐日" in text
        assert "聚合" in text
        assert "decile_bins" in text
        assert "不是同一个量" in text

    def test_percentage_rendered(self):
        from alphaagent.factor.mining.eval.service import _collapse_hint

        assert "42%" in _collapse_hint(0.42)

    def test_keeps_actionable_fix(self):
        """软化断言不等于放弃引导：修法建议必须还在。"""
        from alphaagent.factor.mining.eval.service import _collapse_hint

        text = _collapse_hint(0.9)
        assert "SOFT_GATE" in text
        assert "CS_GROUP_RANK" in text
