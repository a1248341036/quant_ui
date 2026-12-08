"""缺陷 KD / docs §70.179：前端口径渲染器读的键，后端每个入口都给得起。

背景：JZ/KA/KB/KC（§70.175–§70.178）把 `/api/backtest` 路由族的四个读入口统一成
`caliber/v1`，而前端 `grep -ri caliber static/src/views/Backtest.vue` 命中 **0** ——
净值与指标都在，产生它们的规则一个字都没有（纪律 79 的落地缺口）。

本轮新增 `static/src/components/CaliberCard.vue` 作为**唯一**渲染器。本文件守两件事：

1. **组件 ↔ 后端键契约**：组件真正读的每一个键（caliber 根键 + `rules`/`forced` 子键）
   都必须出现在四个入口的真实返回里。少一个键的前端不会报错，它只是把那一行渲染成空白，
   用户读到的是「没有这条信息」而不是「后端漏了」。
2. **schema 同一号**：组件认识的 `caliber/v1` 必须与 `backend.routers.backtest.CALIBER_SCHEMA`
   逐字符相同；认不出来时组件只渲染腿/支路 + 显式告警，不按已知键名硬猜（纪律 176）。

渲染本身用 SSR 取证（`artifacts/_tmp/kd_ssr_render.txt`），这里只守数据契约——
前端模板的回归要靠构建，不靠 pytest。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

# QuantStats 会拉 matplotlib（见 test_caliber_family 的同款注释），固定 Agg。
try:  # pragma: no cover
    import matplotlib

    matplotlib.use("Agg")
except Exception:  # noqa: BLE001
    pass

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "static" / "src" / "components" / "CaliberCard.vue"

# 组件读的键（改组件时同步改这里）——根键
CARD_ROOT_KEYS = {
    "schema", "universe", "leg", "leg_label", "branch", "rules", "forced",
    "unsupported", "not_delivered", "engine_only", "n_rules", "n_explicit",
}
# rules[*] 与 forced[*] 的子键
CARD_RULE_KEYS = {"value", "explicit", "delivered"}
CARD_FORCED_KEYS = {"requested", "applied", "reason"}

STOCK_PAYLOAD = {
    "universe": "科技TMT", "start": "2025-06-02", "end": "2025-06-20",
    "top_n": 3, "freq": "weekly", "capital": 100000,
    "strategy": "低换手冷门",
}

EVENT_CODE = '''
from core.event_engine.context import EventStrategy


class BuyTwo(EventStrategy):
    max_weight = 0.40

    def on_bar(self, ctx, bar):
        held = {c for c, s in ctx.positions.items() if s > 0}
        tradable = [c for c in bar.tradable if c not in held]
        for code in sorted(tradable)[: max(0, 2 - len(held))]:
            ctx.order_target_pct(code, self.max_weight)


EVENT_STRATEGIES = {"buy_two": BuyTwo}
'''


def _post(path: str, payload: dict) -> dict:
    from fastapi.testclient import TestClient

    from backend.main import app

    resp = TestClient(app).post(path, json=payload)
    assert resp.status_code == 200, f"{path} {resp.status_code}: {resp.text[:400]}"
    body = resp.json()
    assert "error" not in body, f"{path}: {body.get('error')}"
    return body


@pytest.fixture(scope="module")
def payloads():
    """四个读入口各跑一次，返回 `route -> caliber`。"""
    backtest = _post("/api/backtest", STOCK_PAYLOAD)
    quantstats = _post("/api/backtest/quantstats", STOCK_PAYLOAD)
    compare = _post("/api/backtest/compare", {
        **{k: v for k, v in STOCK_PAYLOAD.items() if k != "strategy"},
        "strategies": ["低换手冷门"],
    })
    attribution = _post("/api/backtest/attribution", {
        "code": EVENT_CODE, "strategy": "buy_two",
        "universe": "科技TMT", "start": "2025-06-02", "end": "2025-06-20",
        "capital": 100000, "max_weight": None,
    })
    return {
        "/backtest": backtest["caliber"],
        "/backtest/quantstats": quantstats["caliber"],
        "/backtest/compare": compare["items"][0]["caliber"],
        "/backtest/attribution": attribution["caliber"],
    }


# ── 1. 组件读的根键，四个入口都得给 ────────────────────────────
def test_card_root_keys_exist_in_every_payload(payloads):
    for route, cal in payloads.items():
        missing = CARD_ROOT_KEYS - set(cal)
        assert not missing, f"{route} 缺组件要读的根键 {sorted(missing)}（缺陷 KD）"


# ── 2. 子结构形状与组件渲染假设一致 ────────────────────────────
def test_rule_and_forced_rows_match_card_shape(payloads):
    for route, cal in payloads.items():
        for name, rule in cal["rules"].items():
            missing = CARD_RULE_KEYS - set(rule)
            assert not missing, f"{route} rules[{name}] 缺 {sorted(missing)}"
            if not rule["delivered"]:
                # 组件对这一档渲染「未传给引擎」，值必须为空，否则页面会印出
                # 一个其实没生效的数字（纪律 63 的渲染侧）
                assert rule["value"] is None, f"{route} rules[{name}] 未交付却有值"
        for name, item in cal["forced"].items():
            missing = CARD_FORCED_KEYS - set(item)
            assert not missing, f"{route} forced[{name}] 缺 {sorted(missing)}"
            assert item["applied"] is not None, (
                f"{route} forced[{name}] 的 applied 为空，组件会渲染成「—」"
                "（读起来像「没有值」，而 forced 的语义就是「有值但被改了」）")


# ── 3. 组件认的 schema 与后端同号 ───────────────────────────────
def test_card_knows_the_backend_schema():
    from backend.routers import backtest as bt

    src = CARD.read_text(encoding="utf-8")
    match = re.search(r"KNOWN_SCHEMA\s*=\s*['\"]([^'\"]+)['\"]", src)
    assert match, "CaliberCard.vue 里找不到 KNOWN_SCHEMA 常量"
    assert match.group(1) == bt.CALIBER_SCHEMA, (
        f"组件认 {match.group(1)}，后端发 {bt.CALIBER_SCHEMA}（会走「未知形状」降级）")


# ── 4. 组件确实读了那些键（防止契约常量与模板脱节）──────────────
def test_card_template_actually_reads_the_contract_keys():
    src = CARD.read_text(encoding="utf-8")
    for key in sorted(CARD_ROOT_KEYS - {"schema"}):  # schema 单独用 KNOWN_SCHEMA 校验
        assert re.search(rf"\b{key}\b", src), f"CaliberCard.vue 没引用 {key}"
    for key in sorted(CARD_RULE_KEYS | CARD_FORCED_KEYS):
        assert re.search(rf"\b{key}\b", src), f"CaliberCard.vue 没引用 {key}"
    # 未知 schema 必须显式告警，不许静默按已知键名渲染（纪律 176）
    assert "caliber/v1" in src or "KNOWN_SCHEMA" in src
    assert "不要按本页猜键名" in src or "warn" in src


# ── 5. 组件真的挂上了页面（写了但没挂 = 修了没人看得见）─────────
def test_card_is_registered_and_mounted():
    main_js = (ROOT / "static" / "src" / "main.js").read_text(encoding="utf-8")
    assert "CaliberCard" in main_js, "main.js 没有 import CaliberCard"
    assert "caliber-card" in main_js, "main.js 没有全局注册 caliber-card"

    view = (ROOT / "static" / "src" / "views" / "Backtest.vue").read_text(encoding="utf-8")
    assert "<caliber-card" in view, "回测页没有挂口径卡片"
    assert "btResult.caliber" in view, "结果区没有把 caliber 传进卡片"
    # 报告弹窗里的读数同样是读数（纪律 79/111）：那条路也要带口径
    assert "reportCaliber" in view, "QuantStats 弹窗没有渲染 caliber"
