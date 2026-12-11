"""回归：响应体出界的唯一清洗实现与出口守卫（缺陷 NN / §70.253）。

覆盖四件事：
1. `core.jsonutil.json_safe` 的取值表（真零必须留、缺值一律 `None`）；
2. 两份旧实现的盲区（`clean_records` 只看顶层 float，`paper.storage._jsonable`
   的 `np.floating` 提前返回漏 `np.float32(nan)`）——修后两者都委托同一实现；
3. `SafeJSONResponse` + `default_response_class` 这条出口真的把 NaN 转成 `null`
   并给出 200（用真 app 打，不新造 app，否则测的不是线上那条路）；
4. 结构锁：`backend/` 里不许再出现「裸 `to_dict(orient="records")` 直接进响应」，
   也不许有路由自己指定 `response_class` 绕过出口守卫。
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.jsonutil import json_safe

REPO = Path(__file__).resolve().parents[1]
BACKEND = REPO / "backend"


# ── 1. json_safe 取值表 ────────────────────────────────────────────────
@pytest.mark.parametrize("value,expected", [
    (float("nan"), None),
    (float("inf"), None),
    (float("-inf"), None),
    (np.float32("nan"), None),
    (np.float16("inf"), None),
    (np.float64("nan"), None),
    (0.0, 0.0),
    (0, 0),
    (False, False),
    (None, None),
    ("x", "x"),
    (np.int64(7), 7),
    (np.bool_(True), True),
    (pd.NaT, None),
    (pd.NA, None),
    (pd.Timestamp("2026-01-05 10:00"), "2026-01-05T10:00:00"),
    (date(2026, 1, 5), "2026-01-05"),
])
def test_json_safe_values(value, expected):
    out = json_safe(value)
    assert out == expected
    if expected is None:
        assert out is None


def test_json_safe_recurses_and_stays_dumpable():
    payload = {
        "nested": {"a": [float("nan"), 1.0], "b": {"c": np.float32("inf")}},
        "arr": np.array([1.0, np.nan]),
        "tuple": (np.int64(1), pd.NaT),
        "zero": 0.0,
        "kind": "ok",
    }
    out = json_safe(payload)
    json.dumps(out, allow_nan=False)  # 出界就抛，这条断言就是「出口不崩」
    assert out["nested"]["a"] == [None, 1.0]
    assert out["arr"] == [1.0, None]
    assert out["tuple"] == [1, None]
    assert out["zero"] == 0.0  # 真零不许被当成缺值


def test_json_safe_leaves_unknown_types_alone():
    """认不出来的类型原样返回：不静默改成字符串（那会伪造可读性）。"""

    class Weird:
        pass

    obj = Weird()
    assert json_safe(obj) is obj


# ── 2. 旧实现盲区已被收口 ─────────────────────────────────────────────
def test_clean_records_handles_nested_list_and_numpy_nan():
    rows = [
        {"top": float("nan")},
        {"nested": {"v": float("nan")}},
        {"lst": [float("nan"), 2.0]},
        {"np32": np.float32("nan")},
        {"np64": np.float64("nan")},
        {"real_zero": 0.0},
    ]
    out = clean_records(rows)
    assert out[0]["top"] is None
    assert out[1]["nested"]["v"] is None
    assert out[2]["lst"] == [None, 2.0]
    assert out[3]["np32"] is None
    assert out[4]["np64"] is None
    assert out[5]["real_zero"] == 0.0
    json.dumps(out, allow_nan=False)


def test_paper_jsonable_delegates_numpy_nan():
    from core.paper.storage import _jsonable

    # 旧实现的 `np.floating -> float(obj)` 提前返回 ⇒ np.float32(nan) 直接漏
    assert _jsonable(np.float32("nan")) is None
    assert _jsonable({"a": np.float64("inf")}) == {"a": None}
    assert _jsonable(pd.Timestamp("2026-01-05")) == "2026-01-05T00:00:00"
    assert _jsonable(0.0) == 0.0


def test_clean_records_is_json_safe_per_record():
    """两处实现同一个函数：口径不许分叉。"""
    import core.jsonutil as J
    import backend.services.common as C

    rec = {"a": float("nan"), "b": [np.float32("nan")], "c": 1}
    assert C.json_safe is J.json_safe
    assert C.clean_records([rec]) == [J.json_safe(rec)]


# ── 3. 出口守卫（真 app）──────────────────────────────────────────────
def test_app_default_response_class_is_safe():
    import backend.main as M
    from backend.responses import SafeJSONResponse

    assert M.app.router.default_response_class is SafeJSONResponse


def test_nan_payload_renders_as_null_through_real_app(monkeypatch):
    import backend.main as M
    import backend.routers.ledger as L
    from fastapi.testclient import TestClient

    df = pd.DataFrame([
        {"date": pd.Timestamp("2026-01-05"), "amount": np.nan, "note": "缺值"},
        {"date": pd.Timestamp("2026-01-06"), "amount": 1000.0, "note": "正常"},
    ])
    monkeypatch.setattr(L, "load_deposits", lambda: df)
    resp = TestClient(M.app).get("/api/ledger/deposits")
    assert resp.status_code == 200
    body = resp.json()
    assert body[0]["amount"] is None
    assert body[1]["amount"] == 1000.0


def test_safe_response_render_turns_nan_into_null():
    from backend.responses import SafeJSONResponse

    out = SafeJSONResponse({"v": float("nan"), "z": 0.0}).render(
        {"v": float("nan"), "z": 0.0})
    assert json.loads(out) == {"v": None, "z": 0.0}


# ── 4. 结构锁 ─────────────────────────────────────────────────────────
_TO_DICT = re.compile(r"to_dict\(orient=.(?:records|index).?\)")
_WRAPPED = ("json_safe(", "clean_records(")


def _backend_py_files() -> list[Path]:
    files = list((BACKEND / "routers").glob("*.py"))
    files += list(BACKEND.glob("*.py"))
    files += list((BACKEND / "services").glob("*.py"))
    return [p for p in files if p.name != "responses.py"]


def test_no_bare_to_dict_in_responses():
    offenders = []
    for path in _backend_py_files():
        lines = path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines):
            if not _TO_DICT.search(line):
                continue
            # 允许跨行的包装写法（`json_safe(\n  df.to_dict(...)`）
            window = "".join(lines[max(0, idx - 2):idx + 1])
            if not any(mark in window for mark in _WRAPPED):
                offenders.append(f"{path.relative_to(REPO)}:{idx + 1}: {line.strip()}")
    assert not offenders, "响应体里的 to_dict 未过出口清洗:\n" + "\n".join(offenders)


def test_no_route_overrides_response_class():
    """任何路由自己指定 response_class 就等于绕过出口守卫。"""
    offenders = []
    for path in _backend_py_files():
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\bresponse_class\s*=", line) and "default_response_class" not in line:
                offenders.append(f"{path.relative_to(REPO)}:{idx}: {line.strip()}")
    assert not offenders, "路由自行指定 response_class（绕过 SafeJSONResponse）:\n" + "\n".join(offenders)


def test_known_aliases_stay_aliases():
    """`clean_records` / `paper.storage._jsonable` 只许是别名，不许再长出实现。

    修前它们是两份独立实现，而且两份都漏（一份只看顶层 float，一份被
    `np.floating -> float()` 提前返回吃掉 NaN）。这里锁住「函数体只有一句委托」。
    """
    for path, func in [
        (BACKEND / "services" / "common.py", "def clean_records"),
        (REPO / "core" / "paper" / "storage.py", "def _jsonable"),
    ]:
        text = path.read_text(encoding="utf-8")
        start = text.index(func)
        body = text[start:text.index("\n\n\n", start)]
        # 只审代码：docstring 里会写「旧实现用 isnan」这类说明文字
        code = body.split('"""')[-1].splitlines()
        code = [ln.strip() for ln in code if ln.strip() and not ln.strip().startswith("#")]
        assert any(ln.startswith("return") and "json_safe(" in ln for ln in code), (
            f"{path.name}: 没委托 json_safe")
        assert not any("isnan" in ln or "isinstance(" in ln for ln in code), (
            f"{path.name}: 又长出第二份清洗逻辑")



from backend.services import clean_records  # noqa: E402  (放最后：导入即加载日志配置)
