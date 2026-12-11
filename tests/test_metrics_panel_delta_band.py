"""前端指标卡读侧判据回归（缺陷 MX / §70.234）。

修前的三件事，全部在 `static/src/components/alphaagent/MetricsPanel.vue` 里：

1. **量纲靠猜**：`formatMetricVal` / `formatDelta` / 折线图 yAxis 三处都写
   `Math.abs(v) <= 1.0 ? v*100 : v`。「0~1 的率」与「0~100 的百分点」共用 `isPct`
   ⇒ 一条真实 0.4% 的过线率被乘 100 印成 40%，而 130% 的破界值被原样印成「130.0%」。
2. **容差带是死的**：`getSpark` 先 `Number((curr-base).toFixed(4))` 再判
   `Math.abs(delta) < 1e-4` —— 舍入到 4 位之后 `|Δ|` 只能是 `0` 或 `≥1e-4`，
   那条带结构上一次没生效过（纪律 268：先判后舍入）。
3. **第三份判据**：前端「`|Δ|<1e-4` 即没变」与 `bench.compare.classify_delta`
   （对称相对 10% / 1.5 个百分点）各算各的。真语料 284 个 run 实测 **887 格**
   「前端印 +/- 并涂色、权威判带内」（纪律 239）。

修复把判据收敛成 `classifyDelta()` —— 逐字镜像 `compare.classify_delta`，并把量纲
改成由 spec 的 `isPp` / `isPct` 声明。本文件锁四件事：常量同值、量纲声明到位、
死带与被删的重复实现不再回来、以及（有 node 时）**逐点对撞 Python 判据**。
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from alphaagent.factor.mining.bench import compare

ROOT = Path(__file__).resolve().parents[1]
VUE = ROOT / "static" / "src" / "components" / "alphaagent" / "MetricsPanel.vue"
CSS = ROOT / "static" / "src" / "styles" / "alphaagent.css"


def _vue_text() -> str:
    assert VUE.is_file(), f"找不到前端组件: {VUE}"
    return VUE.read_text(encoding="utf-8")


def _js_fn_body(src: str, name: str) -> str:
    """抠出 `methods` 里某个方法的方法体（按花括号配对，跳过字面量里的括号）。"""
    m = re.search(rf"\n    {re.escape(name)}\(", src)
    assert m, f"Vue 里找不到方法 {name}"
    i = src.index("{", m.end())
    depth = 0
    quote: str | None = None
    esc = False
    for pos in range(i, len(src)):
        ch = src[pos]
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in "'\"`":
            quote = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[i : pos + 1]
    raise AssertionError(f"{name} 的方法体没有闭合")


def _js_const(src: str, name: str) -> float:
    m = re.search(rf"const {name} = ([0-9.eE+-]+)", src)
    assert m, f"Vue 里找不到常量 {name}"
    return float(m.group(1))


# ── 1. 常量同值：前端与 Python 必须是同一把尺子 ────────────────────────────


def test_frontend_band_constants_match_python():
    src = _vue_text()
    assert _js_const(src, "DELTA_REL_TOL") == compare._DEFAULT_REL_TOL
    assert _js_const(src, "DELTA_ABS_TOL_PP") == compare._DEFAULT_ABS_TOL_PP
    assert _js_const(src, "DELTA_REL_BAND_EPS") == compare._REL_BAND_EPS


# ── 2. 量纲必须声明，不许从取值反推 ────────────────────────────────────────


def test_pp_metrics_declared_as_pp_not_pct():
    src = _vue_text()
    for key in ("stage_one_yield_pct", "gate_survival_pct"):
        m = re.search(rf"\{{ key: '{key}',[^}}]*\}}", src)
        assert m, f"指标卡里找不到 {key}"
        spec = m.group(0)
        assert "isPp: true" in spec, f"{key} 的值域是 0~100，必须声明 isPp:true：{spec}"
        assert "isPct: true" not in spec, f"{key} 不能再复用 isPct（会按 0~1 乘 100）：{spec}"


def _vue_code() -> str:
    """剥掉 `//` 注释行 —— 修前实现的字面量允许留在注释里当留档，不许留在代码里。"""
    return "\n".join(
        ln for ln in _vue_text().splitlines() if not ln.strip().startswith("//")
    )


def test_no_dimension_inference_by_magnitude():
    code = _vue_code()
    for pattern in (
        r"Math\.abs\(val\) <= 1\.0",
        r"Math\.abs\(v\) <= 1\.0",
        r"Math\.abs\(delta\) <= 1\.0",
        r"spec\.isPct && Math\.abs",
    ):
        assert not re.search(pattern, code), f"量纲又在按取值大小猜：{pattern}"


def test_delta_unit_follows_quantity():
    """两个 0~1 的率相减，差值单位是百分点（`pp`），不是百分比（纪律 242）。"""
    body = _js_fn_body(_vue_text(), "formatDelta")
    assert "'pp'" in body or "}pp" in body, "Δ 的百分点单位丢了"
    assert "'%'" not in body and '+"%' not in body, "Δ 仍在用百分比格式串"


# ── 3. 死带与重复实现不许回来 ──────────────────────────────────────────────


def test_no_pre_rounded_band():
    src = _vue_text()
    assert not re.search(r"Math\.abs\(delta\) < 1e-4", src), "先舍入再判带的死带回来了"


def test_band_judged_on_raw_delta_not_rounded():
    body = _js_fn_body(_vue_text(), "classifyDelta")
    m = re.search(r"out\.inBand =[\s\S]*?(?=\n\s*if \()", body)
    assert m, "classifyDelta 里找不到判带语句"
    band_stmt = m.group(0)
    assert "deltaRaw" in band_stmt and "relRaw" in band_stmt, band_stmt
    assert "out.delta" not in band_stmt and "out.relDelta" not in band_stmt, (
        "判带不许读四舍五入后的值（纪律 268）"
    )


def test_single_spark_builder():
    src = _vue_text()
    assert "getSpark" not in _vue_code(), "重复的 getSpark 实现回来了"
    assert "sparkMap()" in src, "缺 sparkMap computed（模板每行 5 次调用）"
    assert src.count("sparkMap[m.key]") >= 4, "模板没有走 sparkMap 查表"


def test_latest_missing_is_visible():
    src = _vue_text()
    assert "latestMissing" in src and "◷" in src, "最新 run 缺测时没有任何可见标记"
    css = CSS.read_text(encoding="utf-8")
    assert ".metrics-stale-mark" in css, "缺测标记没有样式"


# ── 4. 逐点对撞 Python 判据（有 node 时执行）───────────────────────────────

_CASES: list[tuple[str, float | None, float | None]] = [
    ("effective_novelty_rate", 0.9364, 0.9474),   # 相对 +1.16%：权威判带内，修前前端印 +0.011
    ("effective_novelty_rate", 0.0, 0.0),
    ("effective_novelty_rate", 0.0, 0.05),        # 零基线：对称分母
    ("effective_novelty_rate", 0.0, 0.001),
    ("effective_novelty_rate", 0.5, 0.5001),      # 修前印 [+]，真值带内
    ("effective_novelty_rate", 1.0, 0.0),
    ("effective_novelty_rate", None, 1.0),
    ("effective_novelty_rate", 1.0, None),
    ("operator_entropy", 2.5, 2.5),
    ("operator_entropy", 2.5, 2.6),
    ("operator_entropy", 0.0, 6e-10),             # 两侧同零尺度
    ("saturation_turn", 4.0, 6.0),                # higher_is_better=False
    ("saturation_turn", 6.0, 4.0),
    ("temporal_stability", 0.4, 0.40005),
    ("stage_one_yield_pct", 0.0, 0.4),            # 百分点量：|Δ|=0.4 <= 1.5 ⇒ 带内
    ("stage_one_yield_pct", 0.0, 2.0),            # 超出 1.5pp ⇒ 判变化
    ("stage_one_yield_pct", 11.11, 0.3),
    ("gate_survival_pct", 0.0, 1.0),
    ("gate_survival_pct", 0.0, 0.0),
]


def _js_spec(spec: dict) -> dict:
    return {
        "isPp": bool(spec.get("is_pp", False)),
        "higherGood": bool(spec.get("higher_is_better", True)),
    }


def test_classify_delta_matches_python_on_fixture_matrix():
    node = shutil.which("node")
    if not node:
        pytest.skip("没有 node 可执行文件，跳过跨语言逐点对撞（其余用例仍在跑）")

    src = _vue_text()
    body = _js_fn_body(src, "classifyDelta")
    script = f"""
const DELTA_REL_TOL = {_js_const(src, 'DELTA_REL_TOL')}
const DELTA_ABS_TOL_PP = {_js_const(src, 'DELTA_ABS_TOL_PP')}
const DELTA_REL_BAND_EPS = {_js_const(src, 'DELTA_REL_BAND_EPS')}
const mod = {{
  classifyDelta(spec, baseV, currV) {body},
}}
const CASES = {json.dumps([
        {"key": k, "spec": _js_spec(compare.METRIC_SPECS.get(k, {})), "base": b, "curr": c}
        for k, b, c in _CASES
    ])}
const out = CASES.map(cs => {{
  const r = mod.classifyDelta(cs.spec, cs.base, cs.curr)
  return {{ key: cs.key, verdict: r.verdict, delta: r.delta, relDelta: r.relDelta, inBand: r.inBand }}
}})
process.stdout.write(JSON.stringify(out))
"""

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "delta_band.mjs"
        path.write_text(script, encoding="utf-8")
        proc = subprocess.run(
            [node, str(path)], capture_output=True, text=True, encoding="utf-8", timeout=120
        )
    assert proc.returncode == 0, f"node 执行失败：{proc.stderr[:2000]}"
    js_rows = json.loads(proc.stdout)

    mismatches = []
    for (key, base, curr), js in zip(_CASES, js_rows):
        py = compare.classify_delta(compare.METRIC_SPECS.get(key, {}), base, curr)
        want = {
            "verdict": py["verdict"],
            "delta": py["delta"],
            "relDelta": py["rel_delta"],
            "inBand": py["in_band"],
        }
        got = {k: js[k] for k in want}
        if want != got:
            mismatches.append((key, base, curr, want, got))
    assert not mismatches, "前端判据与 compare.classify_delta 给出了相反答案：\n" + "\n".join(
        f"  {k}: {b} -> {c} | python={w} js={g}" for k, b, c, w, g in mismatches
    )


def test_pp_band_is_not_wider_than_domain():
    """`is_pp` 只给 0~100 的百分点量用：带宽 1.5pp 必须小于值域宽（纪律 261）。

    反例形状就是缺陷 MO / §70.225 —— 0~1 的率被标成 `is_pp`，1.5pp 的带比整条
    值域（1.0）还宽，那一栏结构上不可能被判成变化。
    """
    for key in ("stage_one_yield_pct", "gate_survival_pct"):
        spec = compare.METRIC_SPECS.get(key)
        assert spec is not None, f"METRIC_SPECS 里没有 {key}"
        assert spec["is_pp"] is True
    for key, spec in compare.METRIC_SPECS.items():
        if spec.get("is_pp"):
            assert not re.search(r"_(rate|coverage|ratio|share)$", key), (
                f"{key} 标了 is_pp，但名字是 0~1 的量 —— 带宽会比值域还宽（§70.225）"
            )
