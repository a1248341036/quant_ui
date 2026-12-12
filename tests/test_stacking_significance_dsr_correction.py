"""DSR 的「校正到底做了没有」必须显式声明（三态），不许让 PSR 冒名 DSR。

背景（审计 §2）：`expected_max_sharpe` 在 `sr_std_annual<=0` 时退回 `mean_sharpe_annual`
（默认 0）⇒ 基准 `SR*` 变成常数 ⇒ `dsr` 与 `psr` 数值相同。修前仍按 DSR 名义打印/落盘，
读者会把「未校正的 PSR」当「已校正的 DSR」。本文件钉住修后口径：

1. `N>1` 且 σ_SR 未测 ⇒ `dsr is None` + `dsr_correction == "unmeasured_sr_std"`；
2. `N>1` 且 σ_SR>0 ⇒ `dsr is not None`、`dsr < psr`（有惩罚才叫校正）；
3. `N<=1` ⇒ `dsr == psr`（定义如此，不是缺陷）；
4. 去重前的第二读数受同一规矩约束；
5. `format_line` 在第三态必须写出「未做多重比较校正」，不许只印一个像 DSR 的数字。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphaagent.factor.stacking import significance as S  # noqa: E402

BASE = dict(sr_annual=2.2643, t_years=0.25)


def test_multi_trial_without_sr_std_is_not_called_dsr() -> None:
    res = S.deflated_sharpe(**BASE, n_trials=86, sr_std_annual=0.0)
    assert res["dsr_correction"] == "unmeasured_sr_std"
    assert res["dsr"] is None
    assert res["judged"] is False
    # PSR 仍然要给（它是单条读数的正确量），只是不能再冒充 DSR
    assert res["psr"] is not None


def test_missing_sr_std_kwarg_behaves_like_zero() -> None:
    res = S.deflated_sharpe(**BASE, n_trials=51)
    assert res["dsr_correction"] == "unmeasured_sr_std"
    assert res["dsr"] is None


def test_measured_sr_std_is_a_real_correction() -> None:
    res = S.deflated_sharpe(**BASE, n_trials=86, sr_std_annual=0.8251)
    assert res["dsr_correction"] == "applied"
    assert res["dsr"] is not None and res["dsr"] < res["psr"]


def test_single_trial_keeps_dsr_equal_psr() -> None:
    res = S.deflated_sharpe(**BASE, n_trials=1, sr_std_annual=0.0)
    assert res["dsr_correction"] == "not_applicable_single_trial"
    assert res["dsr"] == res["psr"]


def test_raw_trial_reading_obeys_same_rule() -> None:
    res = S.deflated_sharpe(**BASE, n_trials=86, n_trials_effective=26, sr_std_annual=0.0)
    assert res["dsr"] is None and res["dsr_at_raw_trials"] is None
    assert res["judged_at_raw_trials"] is False
    # 去重后的 N_eff 仍然要报出来（读数不能因为第三态就整段消失）
    assert res["n_trials_effective"] == pytest.approx(26.0)


def test_format_line_never_prints_a_bare_dsr_in_third_state() -> None:
    line = S.format_line(S.deflated_sharpe(**BASE, n_trials=86, sr_std_annual=0.0))
    assert "未做多重比较校正" in line
    assert "PSR" in line
    # 判据：第三态不允许出现「可判读」，也不允许给出判决口吻
    assert "可判读" not in line


def test_format_line_still_reports_verdict_when_correction_applied() -> None:
    line = S.format_line(S.deflated_sharpe(**BASE, n_trials=86, sr_std_annual=0.8251))
    assert "未做多重比较校正" not in line
    assert "DSR=" in line


def test_correction_field_always_present() -> None:
    """三态字段必须每次都下发——缺键的下游只能猜。"""
    for kwargs in (
        dict(n_trials=1, sr_std_annual=0.0),
        dict(n_trials=10, sr_std_annual=0.0),
        dict(n_trials=10, sr_std_annual=0.5),
        dict(n_trials=10, n_trials_effective=3, sr_std_annual=0.5),
    ):
        assert S.deflated_sharpe(**BASE, **kwargs)["dsr_correction"] in (
            "applied", "not_applicable_single_trial", "unmeasured_sr_std")
