"""请求体数值形参入口守卫（缺陷 NO，§70.254）。

三组锁：
1. 行为——`NaN` / `inf` 在 `float` / `float | None` / `list[float]` / 嵌套模型里一律被拒；
   有限值（含真 `0.0`、负值）照原样通过。
2. 结构——backend 里**每一个**请求模型都必须继承 `StrictRequestModel`（新增模型漏继承立刻红），
   且不许再出现裸 `Field(allow_inf_nan=True)`。
3. 端到端——FastAPI 用**真实请求模型**收一条带 `NaN` 的请求体得到 **422**（而不是 500 或静默
   跑通）；引擎入口 `run_backtest_config` 对非有限形参抛 `ValueError` 且报错点名参数。

刻意**不 import `backend.main`**：那个模块带访问门禁（`_ACCESS_KEY` 取
`QUANT_UI_ACCESS_KEY`/`QUANT_UI_PASSWORD`，读到值时全站强制 401）与 `require_auth`，
在这里搭起来就得改进程级环境变量，从而把**同一次 pytest 会话里的其他测试**一起打成 401
（`test_json_out_guard` 的真 app 用例就吃过这一口）。422 是框架层的判定，用真实模型挂一个
极小 app 测即可；真 app 的实测另存 `testtmp/probe_no_realapp_422.py`（结论：422 +
`{"type":"finite_number","loc":["body","capital"]}`）。
"""
from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

import pytest

import pydantic
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.validation import StrictRequestModel
from core.engine.config import BacktestConfig, non_finite_params, require_finite_params

NAN = float("nan")
INF = float("inf")
REPO = Path(__file__).resolve().parents[1]

# 极小 app 必须建在**模块级**：模块开了 `from __future__ import annotations`，注解是字符串，
# FastAPI 用 `get_type_hints` 在函数所在模块的全局命名空间里解析——建在 fixture 内部的函数
# 看不见 local import 的模型名，会把 body 当成 query 参数（症状：422 说缺 `query.req`）。
from backend.routers.backtest import BacktestRequest  # noqa: E402

_app = FastAPI()


@_app.post("/api/backtest")
def _echo(req: BacktestRequest) -> dict:  # pragma: no cover - 只在有限值时进入
    return {"capital": req.capital}


# ── 1. 行为：基类本身 ──────────────────────────────────────────────


class _Nested(StrictRequestModel):
    rate: float = 0.0


class _Sample(StrictRequestModel):
    plain: float = 0.0
    optional: float | None = None
    series: list[float] = []
    mapping: dict[str, float] = {}
    nested: _Nested | None = None
    count: int = 0
    flag: bool = False


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
@pytest.mark.parametrize("field", ["plain", "optional"])
def test_float_fields_reject_non_finite(field: str, bad: float) -> None:
    with pytest.raises(pydantic.ValidationError):
        _Sample(**{field: bad})


@pytest.mark.parametrize("bad", [NAN, INF])
def test_list_and_mapping_reject_non_finite(bad: float) -> None:
    with pytest.raises(pydantic.ValidationError):
        _Sample(series=[1.0, bad])
    with pytest.raises(pydantic.ValidationError):
        _Sample(mapping={"a": bad})


@pytest.mark.parametrize("bad", [NAN, INF])
def test_nested_model_rejects_non_finite(bad: float) -> None:
    with pytest.raises(pydantic.ValidationError):
        _Sample(nested={"rate": bad})


def test_finite_values_still_pass_through_untouched() -> None:
    """真 0.0 / 负值 / 整数都不许被守卫吃掉（纪律 243：零与缺失不是一回事）。"""
    m = _Sample(plain=0.0, optional=-1.5, series=[0.0, -2.0], mapping={"a": 0.0},
                nested={"rate": 0.0}, count=7, flag=True)
    assert m.plain == 0.0
    assert m.optional == -1.5
    assert m.series == [0.0, -2.0]
    assert m.mapping == {"a": 0.0}
    assert m.nested is not None and m.nested.rate == 0.0
    assert m.count == 7 and m.flag is True


def test_numeric_strings_still_coerced_but_not_to_non_finite() -> None:
    assert _Sample(plain="1.5").plain == 1.5
    with pytest.raises(pydantic.ValidationError):
        _Sample(plain="NaN")
    with pytest.raises(pydantic.ValidationError):
        _Sample(plain="inf")


# ── 2. 结构：backend 里每个请求模型都要继承基类 ────────────────────


def _request_models() -> list[tuple[str, type]]:
    """收集 backend/routers 下能安全 import 的 pydantic 模型。

    `backend.auth` 与依赖它的模块刻意不在名单里：auth 在模块级要求
    `QUANT_UI_PASSWORD`，在这里补环境变量会把访问门禁打开、连带打红同会话其它测试。
    auth 的 `LoginRequest` 由下面的 AST 锁覆盖（它没有 float 形参）。
    """
    import backend.routers as routers_pkg

    found: list[tuple[str, type]] = []
    for info in pkgutil.iter_modules(routers_pkg.__path__, prefix="backend.routers."):
        name = info.name
        try:
            mod = importlib.import_module(name)
        except Exception as exc:  # pragma: no cover - 环境缺依赖时跳过，但要说出来
            print(f"[skip] {name}: {type(exc).__name__}: {exc}")
            continue
        for attr in dir(mod):
            obj = getattr(mod, attr, None)
            if isinstance(obj, type) and issubclass(obj, pydantic.BaseModel) \
                    and obj is not pydantic.BaseModel and obj is not StrictRequestModel \
                    and getattr(obj, "__module__", "") == name:
                found.append((name, obj))
    return found


def _model_classes() -> list[tuple[str, str, list[str]]]:
    """AST 扫 backend 全部源码：`(文件, 类名, 基类名列表)`，不 import、不带副作用。

    收两类基名：裸 `BaseModel`（违规形态，留着才能抓）与 `StrictRequestModel`（合规形态）。
    只看 `"BaseModel" in 基名` 会把合规的那 36 个直接漏掉——`StrictRequestModel` 这个字面量
    里不含 `BaseModel`。
    """
    import ast

    out: list[tuple[str, str, list[str]]] = []
    for path in sorted((REPO / "backend").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [b.id for b in node.bases if isinstance(b, ast.Name)]
            if any(b in {"BaseModel", "StrictRequestModel"} for b in bases):
                out.append((path.relative_to(REPO).as_posix(), node.name, bases))
    return out


def test_every_backend_request_model_inherits_strict_base() -> None:
    """静态锁：任何以 `*BaseModel` 为基的类都必须经 `StrictRequestModel`。

    用 AST 而不是 import：`backend.auth` 在模块级要求环境变量，import 式扫描会把
    「环境没配」变成「测试红」。同一把锁也因此覆盖到跑不起来的模块。
    """
    classes = _model_classes()
    assert len(classes) >= 30, f"只找到 {len(classes)} 个模型，扫描逻辑可能失效"
    # 基类自身（`backend/validation.py::StrictRequestModel`）就是裸 `BaseModel` 的直接子类，
    # 它是唯一允许的例外。
    offenders = [(f, c, b) for f, c, b in classes
                 if "StrictRequestModel" not in b and "BaseModel" in b
                 and (f, c) != ("backend/validation.py", "StrictRequestModel")]
    assert offenders == [], f"这些请求模型没有继承 StrictRequestModel：{offenders}"


def test_no_bare_float_model_rejects_nothing() -> None:
    """逐模型钉住：每个模型拿自己第一个 `float` 形参喂 NaN 必须被拒。

    这是「基类被子类用 `model_config` 覆盖掉」的防线——pydantic 允许子类重设
    `model_config`，一旦有人写回 `allow_inf_nan=True`，上一条结构断言抓不到。
    """
    checked = 0
    for _, cls in _request_models():
        floats = [n for n, f in cls.model_fields.items() if f.annotation is float]
        if not floats:
            continue
        required = [n for n, f in cls.model_fields.items() if f.is_required()]
        sample = _minimal_payload(cls, required)
        if sample is None:
            continue
        for name in floats:
            payload = dict(sample)
            payload[name] = NAN
            with pytest.raises(pydantic.ValidationError):
                cls(**payload)
            checked += 1
    assert checked >= 40, f"只钉住 {checked} 个 float 形参，扫描逻辑可能失效"


def _minimal_payload(cls: type, required: list[str]) -> dict | None:
    """按注解给必填字段造值；造不出来返回 None（跳过该模型，不假装测过）。"""
    fill = {
        "str": "x", "int": 1, "float": 0.5, "bool": False,
        "date": "2024-01-01", "datetime": "2024-01-01", "list": [],
        "dict": {}, "Any": None,
    }
    out: dict = {}
    for name in required:
        ann = cls.model_fields[name].annotation
        key = getattr(ann, "__name__", None) or str(ann)
        if key not in fill:
            return None
        out[name] = fill[key]
    return out


def _allow_inf_nan_sites(text: str) -> list[bool]:
    """AST 里所有 `allow_inf_nan=<bool>` 的取值（关键字参数或类属性赋值）。

    刻意不用字符串搜索：模块 docstring 里会提到这个键名（本守卫自己的说明就提到了），
    文本匹配会把「解释」当成「配置」（§70.253 的 `test_known_aliases_stay_aliases`
    也栽在同一处）。
    """
    import ast

    values: list[bool] = []
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "allow_inf_nan" \
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool):
            values.append(node.value.value)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id == "allow_inf_nan" \
                        and isinstance(node.value, ast.Constant) \
                        and isinstance(node.value.value, bool):
                    values.append(node.value.value)
    return values


def test_no_allow_inf_nan_true_anywhere() -> None:
    hits = []
    for path in sorted((REPO / "backend").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if any(_allow_inf_nan_sites(text)):
            hits.append(path.relative_to(REPO).as_posix())
    assert hits == [], f"这些文件把非有限值放行了：{hits}"


def test_single_source_for_the_strict_base() -> None:
    """`allow_inf_nan=False` 只许出现在 backend/validation.py。"""
    hits = []
    for path in sorted((REPO / "backend").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if _allow_inf_nan_sites(text):
            hits.append(path.relative_to(REPO).as_posix())
    assert hits == ["backend/validation.py"], hits


# ── 3. 端到端：框架层 422 + 引擎入口 ───────────────────────────────


@pytest.fixture(scope="module")
def client():
    """用**真实请求模型**挂一个极小 app——只要框架层的 422 判定，不要门禁/认证/数据层。"""
    with TestClient(_app, raise_server_exceptions=False) as c:
        yield c


@pytest.mark.parametrize("bad", ["NaN", "inf", "-inf"])
def test_framework_returns_422_for_non_finite_body(client, bad: str) -> None:
    """带 NaN 的回测请求必须在**校验层**被拒（422），不进引擎、不 500。"""
    r = client.post("/api/backtest", json={
        "start": "2024-01-01", "end": "2024-06-30", "capital": bad, "top_n": 3,
    })
    assert r.status_code == 422, (r.status_code, r.text[:400])
    detail = r.json().get("detail")
    assert isinstance(detail, list) and detail, detail
    first = detail[0]
    assert first.get("type") == "finite_number", first
    assert list(first.get("loc") or []) == ["body", "capital"], first


def test_framework_still_accepts_finite_capital(client) -> None:
    """有限值不许被误拦。"""
    r = client.post("/api/backtest", json={
        "start": "2024-01-01", "end": "2024-06-30", "capital": 100000.0, "top_n": 3,
    })
    assert r.status_code == 200, (r.status_code, r.text[:300])
    assert r.json() == {"capital": 100000.0}


def _cfg(**kw) -> BacktestConfig:
    import pandas as pd

    base = dict(panel=pd.DataFrame(), codes=[], factor="f", ascending=False,
                start="2024-01-01", end="2024-06-30", capital=100_000.0, top_n=3)
    base.update(kw)
    return BacktestConfig(**base)


def test_engine_entry_lists_non_finite_params() -> None:
    assert non_finite_params(_cfg()) == []
    bad = non_finite_params(_cfg(capital=NAN, slippage_bps=INF, position_scale=NAN))
    assert len(bad) == 3
    assert any(x.startswith("capital=") for x in bad)
    assert any(x.startswith("position_scale=") for x in bad)


def test_engine_entry_raises_and_names_the_parameter() -> None:
    with pytest.raises(ValueError) as ei:
        require_finite_params(_cfg(amount_q=NAN, no_trade_band=INF))
    msg = str(ei.value)
    assert "amount_q" in msg and "no_trade_band" in msg
    assert "有限数" in msg


@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_engine_entry_accepts_true_zero(zero: float) -> None:
    """真 0 不许被当成缺值拦下（`0.0` 是合法的「不设约束」）。"""
    require_finite_params(_cfg(price_ceiling=zero, no_trade_band=zero,
                              max_participation=zero, position_scale=zero))
