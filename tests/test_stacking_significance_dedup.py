# -*- coding: utf-8 -*-
"""`N_eff`（去重后的独立试验数）与 DSR 的双读数（docs §70.237）。

锁住四件事：

1. **指纹判重是逐位的**——同一份分数换个容器（list / ndarray / Series）得到同一个指纹；
   差一位就不同；`NaN` 有位置信息；判不出指纹的按「独立」算，不按「重复」算。
2. **`count_effective_trials` 只做计数**——`n_raw / n_eff / n_duplicate` 自洽，
   `n_eff + (被折叠的条数) == n_raw`，重复组大小降序。
3. **DSR 在两种 N 下都给出**——`E[max SR]` 随 N 单调增 ⇒ 用 `N_eff`（更小）时 DSR **上升**；
   这是「填原始条数 = 过头惩罚」，不是宽松化。
4. **`n_trials_effective > n_trials` 是非法输入**（独立试验不可能多于总试验）⇒ 忽略，
   而不是悄悄按更大的 N 算出一个更好看的数。
"""
from __future__ import annotations

import math

import pytest

from alphaagent.factor.stacking import significance as S


# ---------------------------------------------------------------- 指纹


def test_fingerprint_is_bitwise_and_container_agnostic() -> None:
    base = [0.01, -0.02, 0.03, math.nan, 0.0]
    fp = S.trial_fingerprint(base)
    assert fp is not None and len(fp) == S.TRIAL_FP_DIGITS
    assert S.trial_fingerprint(list(base)) == fp
    assert S.trial_fingerprint(tuple(base)) == fp
    assert S.trial_fingerprint([[0.01, -0.02], [0.03, math.nan, 0.0]]) == fp


def test_fingerprint_detects_single_digit_difference() -> None:
    a = S.trial_fingerprint([0.1] * 8)
    b = S.trial_fingerprint([0.1] * 7 + [0.1 + 1e-15])
    assert a is not None and b is not None and a != b


def test_fingerprint_nan_position_matters() -> None:
    """NaN 的位置是信息：同一个位置集合才算同一份序列。"""
    a = S.trial_fingerprint([math.nan, 0.1, 0.2])
    b = S.trial_fingerprint([0.1, math.nan, 0.2])
    same = S.trial_fingerprint([math.nan, 0.1, 0.2])
    assert a is not None and b is not None and a != b and a == same


def test_fingerprint_rejects_non_series() -> None:
    for bad in ([], None, "0.1,0.2", [], [[[[[[1.0]]]]]]):
        assert S.trial_fingerprint(bad) is None


def test_fingerprint_handles_numpy_scalars_without_recursion() -> None:
    """回归：`np.float64` 也有 `.ravel()`，第一版一路递归到深度上限 ⇒ 全部指纹为 None。"""
    np = pytest.importorskip("numpy")
    arr = np.arange(12, dtype="float64").reshape(6, 2)
    assert S.trial_fingerprint(arr) == S.trial_fingerprint(list(range(12)))
    assert S.trial_fingerprint(np.float64(0.5)) == S.trial_fingerprint([0.5])


def test_fingerprint_accepts_pandas_series() -> None:
    pd = pytest.importorskip("pandas")
    s = pd.Series([0.3, -0.1, 0.05])
    assert S.trial_fingerprint(s) == S.trial_fingerprint([0.3, -0.1, 0.05])


# ---------------------------------------------------------------- 计数


def test_count_effective_trials_basic() -> None:
    fps = ["a", "a", "a", "b", "b", "c"]
    got = S.count_effective_trials(fps)
    assert got["n_raw"] == 6
    assert got["n_eff"] == 3
    assert got["n_duplicate"] == 3
    assert got["n_eff"] + got["n_duplicate"] == got["n_raw"]
    assert got["duplicate_groups"] == [3, 2]
    assert got["n_unfingerprintable"] == 0


def test_count_effective_trials_unfingerprintable_counts_as_independent() -> None:
    """缺证据 ≠ 重复（纪律 240 的同一口径）：判不出指纹的一律当独立试验。"""
    got = S.count_effective_trials([None, "", "x", "x"])
    assert got["n_raw"] == 4
    assert got["n_unfingerprintable"] == 2
    assert got["n_eff"] == 3
    assert got["duplicate_groups"] == [2]


def test_count_effective_trials_all_unique_and_empty() -> None:
    got = S.count_effective_trials(["a", "b", "c"])
    assert (got["n_raw"], got["n_eff"], got["n_duplicate"]) == (3, 3, 0)
    assert got["duplicate_groups"] == []
    empty = S.count_effective_trials([])
    assert (empty["n_raw"], empty["n_eff"], empty["duplicate_groups"]) == (0, 0, [])


# ---------------------------------------------------------------- DSR 双读数


def test_dsr_rises_when_trials_are_deduplicated() -> None:
    """E[max SR] 随 N 单调增 ⇒ N_eff < N_raw 时 DSR（对更低的门槛）必然更高。"""
    res = S.deflated_sharpe(sr_annual=1.88, t_years=1.62, n_trials=86,
                            n_trials_effective=26, sr_std_annual=0.8251)
    assert res["n_trials"] == pytest.approx(86.0)
    assert res["n_trials_effective"] == pytest.approx(26.0)
    assert res["expected_max_sharpe"] < res["expected_max_sharpe_at_raw_trials"]
    assert res["dsr"] > res["dsr_at_raw_trials"]
    assert res["judged"] is False and res["judged_at_raw_trials"] is False


def test_dsr_eff_matches_plain_call_with_that_n() -> None:
    """`n_trials=86, n_eff=26` 的 `dsr` 必须逐位等于直接用 `n_trials=26` 算出来的值。"""
    both = S.deflated_sharpe(sr_annual=2.2643, t_years=0.25, n_trials=86,
                             n_trials_effective=26, sr_std_annual=0.8251)
    plain = S.deflated_sharpe(sr_annual=2.2643, t_years=0.25, n_trials=26,
                              sr_std_annual=0.8251)
    raw = S.deflated_sharpe(sr_annual=2.2643, t_years=0.25, n_trials=86,
                            sr_std_annual=0.8251)
    assert both["dsr"] == plain["dsr"]
    assert both["dsr_at_raw_trials"] == raw["dsr"]
    assert both["psr"] == raw["psr"]


def test_dsr_without_effective_trials_has_no_second_reading() -> None:
    res = S.deflated_sharpe(sr_annual=1.0, t_years=2.0, n_trials=10)
    assert res["n_trials_effective"] is None
    assert "dsr_at_raw_trials" not in res
    assert "expected_max_sharpe_at_raw_trials" not in res


def test_dsr_rejects_effective_trials_above_raw() -> None:
    """独立试验不可能多于总试验 ⇒ 忽略并回填 None，绝不按更大的 N 出数。"""
    res = S.deflated_sharpe(sr_annual=1.0, t_years=2.0, n_trials=10, n_trials_effective=99)
    assert res["n_trials_effective"] is None
    plain = S.deflated_sharpe(sr_annual=1.0, t_years=2.0, n_trials=10)
    assert res["dsr"] == plain["dsr"] and res["expected_max_sharpe"] == plain["expected_max_sharpe"]


def test_dsr_ignores_nonpositive_effective_trials() -> None:
    for bad in (0, -3, None):
        res = S.deflated_sharpe(sr_annual=1.0, t_years=2.0, n_trials=10,
                                n_trials_effective=bad)
        if bad is None:
            assert res["n_trials_effective"] is None
        else:
            assert res["n_trials_effective"] is None


def test_dsr_judgement_flip_is_visible_in_line() -> None:
    """去重前后结论不同时，那一行必须自报原因（否则读者以为口径没变）。"""
    # 构造一个刚好卡在 0.95 上下的读数：DSR(eff) ≥ 0.95 > DSR(raw)
    lo, hi = 0.0, 10.0
    target = None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        r = S.deflated_sharpe(sr_annual=mid, t_years=6.0, n_trials=86,
                              n_trials_effective=20, sr_std_annual=0.8251)
        if r["dsr"] is not None and r["dsr"] < 0.95:
            lo = mid
        else:
            hi = mid
        target = r
    assert target is not None
    assert target["dsr"] >= 0.95 > target["dsr_at_raw_trials"]
    line = S.format_line(target)
    assert "N_eff=20/86" in line
    assert "DSR(按 N=86)" in line
    assert "N_eff" in line.split("⇒")[-1]


def test_line_has_no_dedup_text_without_effective_trials() -> None:
    line = S.format_line(S.deflated_sharpe(sr_annual=1.0, t_years=2.0, n_trials=10))
    assert "N_eff" not in line


def test_real_corpus_shape_stays_monotone() -> None:
    """§70.237 实测形状（51 条试验 / 42 个独立假设）：E[max] 差 0.062、DSR 反向。"""
    res = S.deflated_sharpe(sr_annual=2.2643, t_years=3.06, n_trials=51,
                            n_trials_effective=42, sr_std_annual=0.8251)
    gap = res["expected_max_sharpe_at_raw_trials"] - res["expected_max_sharpe"]
    assert 0.05 < gap < 0.08
    assert res["dsr"] > res["dsr_at_raw_trials"]
