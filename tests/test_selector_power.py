# -*- coding: utf-8 -*-
"""`scripts/factor_selector_power.py` 的判据测试（docs §70.24 / 缺陷 DT）。

重点锁两件事：
1. **置换检验的观测值必须来自选择规则**，不能从样本自身取理论最优。2026-12-05 第一版
   就是这么错的，48 个组合全部报 0.0005（= 1/(n_perm+1)）——「全表同一个 p 值」是判据
   没有分辨力的指纹。这里用「选择变量与 OOS 完全无关」的构造把那个错误钉死。
2. **口径守卫**：两窗刻度不同必须退出码 2，且能 `--allow-caliber-mismatch` 显式越过。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import factor_selector_power as fsp  # noqa: E402


# ── 一 置换检验本身 ────────────────────────────────────────────────────


def test_permutation_returns_mid_p_when_observed_is_the_mean() -> None:
    """观测值正好等于全样本均值 ⇒ 双侧尾巴都应该是 0.5 上下，绝不是下界。"""
    values = [0.01 * i for i in range(-20, 21)]
    mean = sum(values) / len(values)
    p_hi = fsp.permutation_tail(values, mean, 8, lower=False, n_perm=800, seed=1)
    p_lo = fsp.permutation_tail(values, mean, 8, lower=True, n_perm=800, seed=1)
    assert 0.35 < p_hi < 0.65
    assert 0.35 < p_lo < 0.65


def test_permutation_floor_is_reserved_for_extremes() -> None:
    """夹具一头沉：把最大的一批当真观测，上尾 p 才允许贴近下界。"""
    values = [-0.30] * 20 + [0.02] * 20
    best_mean = sum(sorted(values)[-8:]) / 8
    p_hi = fsp.permutation_tail(values, best_mean, 8, lower=False, n_perm=800, seed=2)
    assert p_hi < 0.01
    mid = sum(values) / len(values)
    p_mid = fsp.permutation_tail(values, mid, 8, lower=False, n_perm=800, seed=2)
    assert p_mid > 0.2


def test_permutation_lower_tail_detects_planted_bad_bottom() -> None:
    values = [-0.25] * 15 + [0.10] * 25
    worst = sum(sorted(values)[:8]) / 8
    p_lo = fsp.permutation_tail(values, worst, 8, lower=True, n_perm=800, seed=3)
    assert p_lo < 0.01


def test_permutation_degenerate_inputs() -> None:
    assert fsp.permutation_tail([1.0, 2.0], 1.5, 2, lower=False, n_perm=50) != fsp.permutation_tail(
        [1.0, 2.0], 1.5, 2, lower=False, n_perm=50
    )  # nan != nan
    assert fsp.permutation_tail([], 0.0, 0, lower=False, n_perm=10) != 0  # nan


# ── 二 表格判读：无信号时不许报「显著」 ────────────────────────────────


def _rows(n: int = 60, *, tie_selector: bool = False) -> list[dict]:
    """构造 rows：`_oos` 与所有选择变量独立（或完全并列）。"""
    rows = []
    for i in range(n):
        rows.append(
            {
                "factor": f"f{i:03d}",
                "promotion_status": "stage_two_failed",
                "freq": "weekly",
                # 选择变量按 i 递增
                "excess_annual": 0.001 * i,
                "excess_sharpe": 0.001 * i,
                "sharpe": 0.001 * i,
                "ic": 0.001 * i,
                # OOS 与 i 无关：偶数位 +10%，奇数位 −10%
                "_oos": 0.10 if i % 2 == 0 else -0.10,
            }
        )
    if tie_selector:
        for r in rows:
            r["sharpe"] = 0.0
    return rows


def test_no_signal_selector_is_not_reported_as_significant() -> None:
    """选择变量与 OOS 完全无关 ⇒ 择优 p 必须大。

    这是对 2026-12-05 那个 bug 的回归锁：当时把「理论最优 top-k」当观测值，
    这个夹具会报 0.0005。
    """
    rows = _rows()
    lines = fsp.selector_table(rows, title="t", n_perm=600, seed=4)
    body = "\n".join(lines)
    assert "val_Sharpe" in body
    for line in lines:
        if line.startswith("val_Sharpe"):
            parts = line.split()
            p_top = float(parts[-2])
            # 无关变量：0.05 以下是 bug，不是发现
            assert p_top > 0.05, f"无信号变量被判成显著：{line}"


def test_all_ties_do_not_produce_floor_p_value() -> None:
    """全池常数选择变量：排名无意义，p 值不许落在下界。"""
    rows = _rows(tie_selector=True)
    for line in fsp.selector_table(rows, title="t", n_perm=300, seed=5):
        if line.startswith("val_Sharpe"):
            assert float(line.split()[-2]) > 0.05, line
            return
    pytest.fail("未输出 val_Sharpe 行")


def test_sample_insufficient_branch() -> None:
    rows = _rows(n=6)
    body = "\n".join(fsp.selector_table(rows, title="t", n_perm=100, seed=6))
    assert "样本不足" in body


# ── 三 归一化方向 ──────────────────────────────────────────────────────


def test_neg_flips_drawdown_so_bigger_is_better() -> None:
    # 取负后「越浅越大」：回撤 0.10 → −0.10 > 0.30 → −0.30
    assert fsp._neg(-0.10) > fsp._neg(-0.30)
    assert fsp._neg(0.30) == fsp._neg(-0.30)  # 符号无关，取绝对值
    assert fsp._neg(None) is None


def test_reported_top10_mean_uses_selector_order() -> None:
    """top10 必须是「按选择变量排序后的前 10 个的 OOS 均值」，不是 OOS 自身前 10。

    注意 k10 = max(3, n // 10)：n=100 时正好 10，n<30 时会被托底成 3。
    """
    rows = [
        {"factor": "a", "excess_annual": 9.0, "sharpe": 1.0, "ic": 1.0,
         "promotion_status": "x", "freq": "weekly", "_oos": -0.50},
        {"factor": "b", "excess_annual": 8.0, "sharpe": 0.0, "ic": 0.0,
         "promotion_status": "x", "freq": "weekly", "_oos": 0.90},
    ]
    # 其余 98 条：选择变量严格更小，OOS 全 0
    rows += [
        {"factor": f"z{i:02d}", "excess_annual": 7.0 - i / 100.0, "sharpe": 0.0,
         "ic": 0.0, "promotion_status": "x", "freq": "weekly", "_oos": 0.0}
        for i in range(1, 99)
    ]
    lines = fsp.selector_table(rows, title="t", n_perm=100, seed=7)
    line = next(l for l in lines if l.startswith("val_超额年化"))
    # 前 10 个按 excess_annual 降序 = a, b, 然后 z01..z08；OOS 均值 = (-0.5+0.9)/10 = 4.0%
    assert abs(float(line.split()[2].rstrip("%")) - 4.0) < 0.01


# ── 四 口径守卫 ────────────────────────────────────────────────────────


def _pool(rows: list[dict], *, st_mask: bool, amount_q: float) -> dict:
    out = []
    for r in rows:
        rr = dict(r)
        rr["ruler"] = {
            "st_mask": st_mask,
            "materialize": "full",
            "amount_q": amount_q,
            "slippage_bps": 0.0,
        }
        out.append(rr)
    return {
        "schema_version": 1,
        "params": {"st_mask": st_mask, "amount_q": amount_q,
                   "materialize": "full", "slippage_bps": 0.0},
        "rows": out,
    }


def test_main_refuses_on_caliber_mismatch(tmp_path, capsys) -> None:
    rows_v = [{k: v for k, v in r.items() if k != "_oos"} for r in _rows()]
    rows_o = [{k: v for k, v in r.items() if k != "_oos"} for r in _rows()]
    for r in rows_o:
        r.setdefault("excess_profile", {})
    import json

    vp = tmp_path / "val.json"
    op = tmp_path / "oos.json"
    vp.write_text(json.dumps(_pool(rows_v, st_mask=False, amount_q=0.0)), encoding="utf-8")
    op.write_text(json.dumps(_pool(rows_o, st_mask=True, amount_q=0.2)), encoding="utf-8")

    rc = fsp.main(["--val", str(vp), "--oos", str(op), "--perm", "50"])
    assert rc == 2
    assert "拒绝出判读" in capsys.readouterr().out

    rc2 = fsp.main(
        ["--val", str(vp), "--oos", str(op), "--perm", "50", "--allow-caliber-mismatch"]
    )
    assert rc2 == 0


def test_report_pairs_only_common_factors() -> None:
    v = _pool([r for r in _rows() if r["factor"] != "f000"], st_mask=False, amount_q=0.0)
    o = _pool([r for r in _rows() if r["factor"] != "f059"], st_mask=False, amount_q=0.0)
    for r in o["rows"]:
        r["excess_annual"] = r["excess_annual"]  # OOS 侧字段名一致，配对靠 factor
    txt = fsp.report(v, o, n_perm=100, split_by=())
    assert "公共因子 58 条" in txt
