# -*- coding: utf-8 -*-
"""跨窗一致性审计判据的单元测试（`scripts/factor_cross_window_audit.py`，docs §70.23）。

测四件事，缺一不可：

1. **判定正方向**：两窗同号为正 → `admit`；异号 / 同号为负 / 贴零 → 不 admit。
2. **反方向失效**（本仓库反复强调的㉕）：口径不一致时必须**拒绝出判据**（返回 2），
   而不是悄悄算出一份看似正常的名单。这是本脚本最重要的防线——§68.8/§70.19 的教训是
   「不同尺子的数字摆在同一张表里」比没有数字更坏。
3. **缺失 ≠ 不一致**：早期落盘的行 ruler 缺 `st_mask` 等键（None），不能因此把整池
   误判成混口径（否则 2026-12-05 之前的所有产池都无法审计）。
4. **秩相关**不引入 scipy：并列值取平均秩，样本 <3 或常数侧返回 None（不下结论）。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from factor_cross_window_audit import (  # noqa: E402
    audit,
    caliber_diff,
    main,
    pool_caliber,
    same_sign,
    spearman,
)


def _pool(rows: list[dict], *, amount_q: float = 0.0, st_mask: bool = False, **params) -> dict:
    base = {
        "amount_q": amount_q,
        "st_mask": st_mask,
        "slippage_bps": 0.0,
        "val_start": params.pop("val_start", "2023-01-01"),
        "val_end": params.pop("val_end", "2024-12-31"),
    }
    base.update(params)
    # 行级 ruler 是口径真值（`pool_caliber` 先读它、params 只作补齐），所以夹具必须让
    # 两者一致，否则测的是"拼过的池子"，不是"两份不同的池子"。
    ruler = {
        "st_mask": st_mask,
        "materialize": "full",
        "amount_q": amount_q,
        "slippage_bps": 0.0,
    }
    for r in rows:
        r["ruler"] = dict(ruler)
    return {
        "schema_version": 1,
        "params": base,
        "rows": rows,
    }


def _row(fid: str, ea: float | None, es: float | None = None, *, passed=False, names=4.0) -> dict:
    return {
        "factor": fid,
        "freq": "weekly",
        "ok": True,
        "passed": passed,
        "excess_annual": ea,
        "excess_sharpe": es,
        "avg_names": names,
        "ruler": {"st_mask": False, "materialize": "full", "amount_q": 0.0, "slippage_bps": 0.0},
    }


# ─────────────────────────── 1. 判定正方向 ───────────────────────────
def test_same_sign_helper_boundaries() -> None:
    assert same_sign(0.10, 0.05) == 1
    assert same_sign(-0.10, -0.05) == -1
    assert same_sign(0.10, -0.05) == 0
    assert same_sign(0.10, None) == 0
    # eps 死区：+0.1% 与 -0.1% 在 1% 死区里都算「贴零」，不算同号为正
    assert same_sign(0.001, 0.002, eps=0.01) == 0
    assert same_sign(0.05, 0.06, eps=0.01) == 1


def test_audit_admits_only_both_positive() -> None:
    val = _pool([_row("a", 0.20), _row("b", 0.20), _row("c", -0.20), _row("d", 0.20)])
    oos = _pool([_row("a", 0.10), _row("b", -0.10), _row("c", -0.10), _row("d", None)])
    out = audit(val, oos)
    by = {r["factor"]: r for r in out["rows"]}
    assert by["a"]["admit"] is True
    assert by["a"]["same_sign_excess"] == 1
    assert by["a"]["min_excess_annual"] == pytest.approx(0.10)
    assert by["b"]["admit"] is False  # 异号
    assert by["c"]["admit"] is False  # 同号为负
    assert by["d"]["admit"] is False  # oos 缺失
    assert out["summary"]["n_same_sign_positive"] == 1
    assert out["summary"]["n_same_sign_negative"] == 1
    assert out["summary"]["n_mixed_sign"] == 2


def test_audit_min_excess_and_sharpe_filters() -> None:
    val = _pool([_row("a", 0.20, 0.30), _row("b", 0.05, 0.30), _row("c", 0.20, 0.10)])
    oos = _pool([_row("a", 0.15, 0.40), _row("b", 0.10, 0.40), _row("c", 0.15, 0.40)])
    out = audit(val, oos, min_excess=0.08)
    assert {r["factor"] for r in out["rows"] if r["admit"]} == {"a", "c"}
    out2 = audit(val, oos, min_sharpe=0.25)
    assert {r["factor"] for r in out2["rows"] if r["admit"]} == {"a", "b"}


def test_audit_require_both_passed_narrows_to_gate_intersection() -> None:
    val = _pool([_row("a", 0.20, passed=True), _row("b", 0.20, passed=False)])
    oos = _pool([_row("a", 0.10, passed=True), _row("b", 0.10, passed=True)])
    loose = audit(val, oos)
    tight = audit(val, oos, require_both_passed=True)
    assert {r["factor"] for r in loose["rows"] if r["admit"]} == {"a", "b"}
    assert {r["factor"] for r in tight["rows"] if r["admit"]} == {"a"}
    assert tight["summary"]["n_passed_gate_both"] == 1
    assert tight["summary"]["n_passed_gate_both_and_positive"] == 1


# ─────────────────────────── 2. 口径守卫（反方向） ───────────────────────────
def test_caliber_mismatch_is_detected() -> None:
    a = pool_caliber(_pool([_row("a", 0.1)], amount_q=0.2, st_mask=True))
    b = pool_caliber(_pool([_row("a", 0.1)], amount_q=0.0, st_mask=False))
    diffs = caliber_diff(a, b)
    assert any("st_mask" in d for d in diffs)
    assert any("amount_q" in d for d in diffs)


def test_main_refuses_on_caliber_mismatch(tmp_path: Path) -> None:
    val = _pool([_row("a", 0.2)], amount_q=0.2)
    oos = _pool([_row("a", 0.1)], amount_q=0.0)
    pv, po = tmp_path / "val.json", tmp_path / "oos.json"
    pv.write_text(json.dumps(val), encoding="utf-8")
    po.write_text(json.dumps(oos), encoding="utf-8")
    rc = main(["--val", str(pv), "--oos", str(po)])
    assert rc == 2  # 拒绝出判据

    outp = tmp_path / "cross.json"
    rc2 = main(
        ["--val", str(pv), "--oos", str(po), "--allow-caliber-mismatch", "--out", str(outp)]
    )
    assert rc2 == 0
    payload = json.loads(outp.read_text(encoding="utf-8"))
    assert payload["caliber"]["mismatch"] is True


# ─────────────────────────── 3. 缺失 ≠ 不一致 ───────────────────────────
def test_missing_ruler_keys_are_not_mismatch() -> None:
    """早期行没有 st_mask 键（None）时，不能把整池判成混口径。"""
    r_old = {"factor": "a", "ok": True, "excess_annual": 0.1, "ruler": {}}
    r_new = {
        "factor": "b",
        "ok": True,
        "excess_annual": 0.1,
        "ruler": {"st_mask": False, "materialize": "full", "amount_q": 0.0, "slippage_bps": 0.0},
    }
    cal = pool_caliber(_pool([r_old, r_new], amount_q=0.0, st_mask=False))
    assert cal["st_mask"] is False
    assert cal["amount_q"] == 0.0
    assert cal["materialize"] == "full"


def test_truly_mixed_pool_is_flagged() -> None:
    """行级 ruler 出现两个不同非空值 ⇒ 池子被拼过，必须报 `__mixed__`。"""
    r1 = {"factor": "a", "ok": True, "excess_annual": 0.1, "ruler": {"st_mask": True}}
    r2 = {"factor": "b", "ok": True, "excess_annual": 0.1, "ruler": {"st_mask": False}}
    cal = pool_caliber({"params": {"amount_q": 0.0}, "rows": [r1, r2]})
    assert cal["st_mask"] == "__mixed__"


# ─────────────────────────── 4. 秩相关 ───────────────────────────
def test_spearman_matches_known_values() -> None:
    assert spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # 并列取平均秩：x=[1,1,2] → 秩 [1.5,1.5,3]，与 y=[1,2,3] 的秩 [1,2,3] 相关 ≈ 0.866
    val = spearman([1, 1, 2], [1, 2, 3])
    assert val == pytest.approx(0.8660254, abs=1e-6)
    # 常数侧 → None（不下结论）
    assert spearman([1, 1, 1], [1, 2, 3]) is None
    assert spearman([1, 2], [1, 2]) is None  # 样本 <3
