"""缺陷 KB（§70.177）：支路做不到的旋钮必须随读数返回，且支路本身要在画像里。

修前：`/backtest` 的 `caliber.rules` 按「有没有把值传进 `run_backtest`」判 `delivered`
⇒ `cash_mode=False` 切到权重向量支路后，`chandelier_mult` / `regime_adx` /
`vol_target_annual` / `max_swaps` / `min_commission` / `impact_coef` / `weight_mode` /
`max_weight` 全部显示 `delivered=True`，而引擎在这条支路上**一行实现都没有**（GE/FZ/FX
只在 stderr 告警）。页面读成「本次已启用 ATR 止损」，实际跑的是满仓等权（纪律 63 / 79）。

本测试守四件事：
1. 支路判定与引擎同构（`prepare.py` 的 `cash_mode and not long_short`）；
2. 权重支路的「做不到」清单**机械派生**（父旋钮读引擎 `VECTOR_DEAD_KNOBS`，不手抄名字）；
3. 现金支路绝不误报（否则用户会以为止损坏了）；
4. 语义守卫：这些旋钮在权重支路上**真的**不改净值，而在现金支路上真的改
   ——画像说的是真话，不是安慰话。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.routers.backtest import (
    BacktestRequest,
    _VECTOR_LEG_EXTRA_NOTES,
    _VECTOR_LEG_SUB_KNOBS,
    _backtest_caliber,
    _cash_branch,
    _vector_leg_unsupported,
)
from core.engine.config import BacktestConfig
from core.engine.simulate import VECTOR_DEAD_KNOBS, _VECTOR_DEAD_KNOBS

ROUTER_SRC = (Path(__file__).resolve().parents[1]
              / "backend" / "routers" / "backtest.py").read_text(encoding="utf-8")

PAYLOAD = {
    "universe": "科技TMT",
    "start": "2025-06-02",
    "end": "2025-06-20",
    "top_n": 3,
    "freq": "weekly",
    "capital": 100000,
    "strategy": "低换手冷门",
}

# 每条支路都做不到、而且在请求模型里都有的旋钮（含父旋钮与支路专属项）。
DEAD_REQUEST = {
    "chandelier_mult": 2.0,
    "regime_adx": 20.0,
    "vol_target_annual": 0.15,
    "max_swaps": 2,
    "min_commission": 5.0,
    "impact_coef": 0.1,
    "weight_mode": "score",
    "max_weight": 0.2,
    # 这两项的默认值（0.15 / False）在现金支路里是**实现了的**，只有显式改过才在此支路失效。
    "weight_band": 0.05,
    "sell_down_to_target": True,
}


def _req(**kw) -> BacktestRequest:
    return BacktestRequest(start="2025-01-01", end="2025-06-30", **kw)


# ── 1. 支路判定 ────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cash_mode,long_short,expect", [
    (True, False, True),
    (True, True, False),        # 做空必然走权重向量
    (False, False, False),
    (False, True, False),
])
def test_cash_branch_matrix(cash_mode, long_short, expect):
    assert _cash_branch(_req(cash_mode=cash_mode, long_short=long_short)) is expect


def test_cash_branch_honors_strategy_merged_long_short():
    """`long_short` 可以来自策略表（请求里是 None）⇒ 判定必须接受生效值。"""
    req = _req(cash_mode=True, long_short=None)
    assert _cash_branch(req, None) is True
    assert _cash_branch(req, True) is False


# ── 2. 清单机械派生 ───────────────────────────────────────────────────────────
def test_vector_dead_knob_alias_is_the_engine_table():
    """公开别名必须就是引擎那张表本身（纪律 100：不写第二份名字清单）。"""
    assert VECTOR_DEAD_KNOBS is _VECTOR_DEAD_KNOBS


def test_every_requested_dead_knob_is_reported():
    got = _vector_leg_unsupported(_req(cash_mode=False, **DEAD_REQUEST))
    expected = {name for name, _default, _note in VECTOR_DEAD_KNOBS
                if DEAD_REQUEST.get(name) is not None}
    expected |= set(_VECTOR_LEG_EXTRA_NOTES)
    assert expected <= set(got), f"漏报: {sorted(expected - set(got))}"
    assert all(reason.strip() for reason in got.values())


def test_sub_knobs_ride_with_their_parent():
    """子参数只在父旋钮被请求时有意义：报了父就必须报子，没报父就不该出现。"""
    got = _vector_leg_unsupported(_req(cash_mode=False, **DEAD_REQUEST))
    for sub, parent in _VECTOR_LEG_SUB_KNOBS.items():
        assert (sub in got) is (parent in got), f"{sub} 与父旋钮 {parent} 不一致"


def test_defaults_are_not_reported():
    """没人碰的默认值不该刷屏（与引擎 `_requested_dead_knobs` 同判据）。"""
    assert _vector_leg_unsupported(_req(cash_mode=False)) == {}


def test_reported_names_are_real_engine_fields():
    """理由表里不许出现引擎不认识的字段名（手写清单最容易打错一个字就永不上报）。"""
    engine_fields = set(BacktestConfig.__dataclass_fields__)
    got = _vector_leg_unsupported(_req(cash_mode=False, **DEAD_REQUEST))
    assert set(got) <= engine_fields, f"不是引擎字段: {sorted(set(got) - engine_fields)}"


def test_cash_branch_never_reports_vector_knobs():
    """现金支路这些旋钮**是**实现了的 ⇒ 误报会让用户以为止损坏了。"""
    got = _vector_leg_unsupported(_req(cash_mode=True, **DEAD_REQUEST))
    assert got == {}


def test_no_second_hand_written_list_in_router():
    """结构守卫：路由里必须 import 引擎那张表，不能自己再列一遍父旋钮名字。"""
    assert re.search(r"from core\.engine\.simulate import VECTOR_DEAD_KNOBS", ROUTER_SRC)
    assert "for name, _default, note in VECTOR_DEAD_KNOBS" in ROUTER_SRC
    block = ROUTER_SRC.split("_VECTOR_LEG_EXTRA_NOTES", 1)[1].split("}", 1)[0]
    for name, _default, _note in VECTOR_DEAD_KNOBS:
        assert name not in block, f"{name} 是引擎表里的父旋钮，不要在路由里再抄一份"


# ── 3. 画像字段 ───────────────────────────────────────────────────────────────
def test_caliber_carries_branch_label():
    cash = _backtest_caliber(_req(), universe="科技TMT", leg="stock", branch="cash")
    vec = _backtest_caliber(_req(), universe="科技TMT", leg="stock", branch="vector")
    assert cash["branch"] == "cash" and vec["branch"] == "vector"
    assert _backtest_caliber(_req(), universe="场外基金", leg="fund")["branch"] is None


# ── 4. 走真路由：读数与净值两边对得上 ────────────────────────────────────────
@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _nav(resp_json):
    return np.asarray([p["value"] for p in resp_json["nav"]], dtype=float)


def test_route_vector_branch_reports_unsupported_knobs(client):
    plain = client.post("/api/backtest", json={**PAYLOAD, "cash_mode": False})
    assert plain.status_code == 200, plain.text[:400]
    plain_cal = plain.json()["caliber"]
    assert plain_cal["branch"] == "vector"
    assert plain_cal["unsupported"] == {}

    dead = client.post("/api/backtest",
                       json={**PAYLOAD, "cash_mode": False, **DEAD_REQUEST})
    assert dead.status_code == 200, dead.text[:400]
    body = dead.json()
    cal = body["caliber"]
    assert cal["branch"] == "vector"
    assert set(DEAD_REQUEST) <= set(cal["unsupported"]), \
        f"漏报: {sorted(set(DEAD_REQUEST) - set(cal['unsupported']))}"

    # 语义守卫：画像说「不生效」，净值就必须逐点相同（否则画像在骗人）。
    a, b = _nav(plain.json()), _nav(body)
    assert a.shape == b.shape and a.size > 0
    assert float(np.max(np.abs(a - b))) == pytest.approx(0.0, abs=1e-12)


def test_route_cash_branch_has_no_vector_unsupported(client):
    cash = client.post("/api/backtest", json=PAYLOAD)
    assert cash.status_code == 200, cash.text[:400]
    cal = cash.json()["caliber"]
    assert cal["branch"] == "cash"
    assert cal["unsupported"] == {}

    # 阳性对照：现金支路上同一个旋钮真的改净值 ⇒ 上面的「不生效」不是支路整体没接通。
    dead = client.post("/api/backtest", json={**PAYLOAD, "chandelier_mult": 2.0})
    assert dead.status_code == 200, dead.text[:400]
    a, b = _nav(cash.json()), _nav(dead.json())
    assert a.shape == b.shape
    assert float(np.max(np.abs(a - b))) > 1e-6


def test_compare_route_carries_branch_too(client):
    """纪律 61：同一路由族的所有入口都要对口径负责，对比页不能漏（缺陷 KB）。"""
    payload = {k: v for k, v in PAYLOAD.items() if k != "strategy"}
    payload["strategies"] = ["低换手冷门"]
    resp = client.post("/api/backtest/compare", json={**payload, "cash_mode": False,
                                                      **DEAD_REQUEST})
    assert resp.status_code == 200, resp.text[:400]
    body = resp.json()
    assert "error" not in body, body.get("error")
    items = body["items"]
    assert items, "对比页没有任何策略结果"
    cal = items[0]["caliber"]
    assert cal["branch"] == "vector", cal["branch"]
    assert set(DEAD_REQUEST) <= set(cal["unsupported"]), \
        f"漏报: {sorted(set(DEAD_REQUEST) - set(cal['unsupported']))}"
