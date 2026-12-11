"""缺陷 OI / §70.274：训练历史把不同持有周期的 OOS IC / ICIR 并排在一列（无周期列）。

修前三个病，同一个病根（**读一个数时不问它是按几日标签算的**）：

1. `MlOpsPanel.vue` 训练历史表（`stacking_ops_service.list_trainings(limit=10)` 的消费端）
   `<thead>` 里没有「持有周期」列，`oos_ic_mean` / `oos_ic_ir` 直接印。真实语料
   （共享 `stacking/` 里 97 份可读 `report.json`）**97 份的周期是 5d×90 / 20d×4 / 10d×1 /
   3d×1 / 1d×1**，页面首屏 10 行里有 **1/3/5/10 四种周期**，而且表内 IC 最大的那行
   （`20261206_130000`，`ic=0.0958`）**正是唯一一条 10 日**，第二名 0.0835 是 5 日
   ⇒ 看上去「表里最好的训练是 0.0958」，其实它比的是 10 日后向收益。
2. `MlPanel.vue::paramSummary` 写 `持有${t.label_days ?? 5}d`：**读不出时印「持有5d」**，
   把口径未知伪装成已知（纪律 212：脚本默认值 ≠ 这条老 run 当年的入参）。
3. 同族次生病：`MlOpsPanel` 与 `MlPanel` 两处都写 `gate_passed ? '通过' : '未过'`，门
   **根本没跑**（`report["gate"]` 缺失）也印「未过」，把「没测」读成「没通过」。

判据只有两份实现，都在产出侧/读侧的唯一位置：
- `alphaagent/core/label_horizon.py`（Python，`horizon_of` / `horizon_token`，三态）
- `static/src/utils/format.js`（JS，`horizonCell` 内部判据 + `trainHorizonText` /
  `trainHorizonMixNote` / `gateCell`），组件只搬。

这里钉五层：Python 三态、后端 args 优先、JS 三态与混口径提示、结构锁、真实语料不变式。
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
ML_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlPanel.vue"
OPS_PANEL = ROOT / "static" / "src" / "components" / "alphaagent" / "MlOpsPanel.vue"
SERVICE = ROOT / "backend" / "stacking_service.py"
STACKING = Path(r"D:\Quant\quant_ui\artifacts\alphaagent\stacking")

from alphaagent.core.label_horizon import (  # noqa: E402
    HORIZON_KEY, horizon_of, horizon_token,
)


# ── 一、Python 侧三态：读不出必须是 None，绝不是 0、更不是 5 ──────────
def test_horizon_key_is_the_arg_name():
    assert HORIZON_KEY == "label_days"


@pytest.mark.parametrize("value", [5, 20, 1, 10, 3, 250, "5", "20", 5.0, "5.0"])
def test_horizon_of_reads_positive_integers(value):
    assert horizon_of(value) == int(float(value))


@pytest.mark.parametrize("value", [
    None, "", "  ", "abc", "5d", True, False, 0, 0.0, -1, -5, 1.5, 2.5,
    float("nan"), float("inf"), float("-inf"), [], {}, [5], (5,), {"x": 1},
])
def test_horizon_of_unknown_is_none(value):
    """第三态：读不出 ⇒ None。`True` 要挡掉（`int(True) == 1` 会变成「1 日」）。"""
    assert horizon_of(value) is None


def test_horizon_of_accepts_a_caliber_dict():
    assert horizon_of({"label_days": 20}) == 20
    assert horizon_of({"label_days": "5"}) == 5
    assert horizon_of({}) is None
    assert horizon_of({"label_days": None}) is None


@pytest.mark.parametrize("value,expect", [
    (5, "5"), ("20", "20"), (1, "1"),
    (None, ""), ("", ""), (True, ""), (False, ""), (0, ""), (-1, ""),
    (1.5, ""), (float("nan"), ""), (float("inf"), ""), ("abc", ""),
])
def test_horizon_token_is_the_identity_form(value, expect):
    """指纹/身份用的 token：读不出是空串（自成一体），不是 '0' 也不是 '5'。"""
    assert horizon_token(value) == expect


def test_horizon_module_has_no_heavy_imports():
    """放在 `alphaagent/core/` 是因为 `alphaagent.factor.stacking` 会拖进 numba/pandas，
    进不了 FastAPI 热路径。这里钉住「零重依赖」这条前提（只看真实 import，不看注释）。"""
    import ast

    src = (ROOT / "alphaagent" / "core" / "label_horizon.py").read_text(encoding="utf-8")
    mods: list[str] = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.append(node.module)
    heavy = [m for m in mods
             if m.split(".")[0] in {"numpy", "pandas", "numba", "scipy", "alphaagent"}]
    assert heavy == [], heavy
    assert not any(m.startswith("alphaagent.factor") for m in mods)


# ── 二、后端：args 优先、读不出即 None（不许回落 5） ─────────────────
def test_train_horizon_prefers_args(monkeypatch):
    import backend.stacking_service as ss
    got = ss._train_horizon({"args": {"label_days": 20}, "label_days": 5})
    assert got == 20            # 入参压过读数（§70.264 起 args 才是运行身份）
    assert ss._train_horizon({"label_days": 3}) == 3        # 老 run 只能读顶层
    assert ss._train_horizon({"args": {}, "label_days": 10}) == 10
    assert ss._train_horizon({}) is None
    assert ss._train_horizon({"args": None, "label_days": None}) is None
    assert ss._train_horizon({"args": {"label_days": "20"}}) == 20
    for bad in (True, 0, -1, float("nan"), float("inf"), "abc"):
        assert ss._train_horizon({"label_days": bad}) is None, bad


def test_list_trainings_ships_caliber_fields(monkeypatch, tmp_path):
    """`list_trainings` 必须同时下发周期与它的口径键（纪律 359：结论带口径）。"""
    import backend.stacking_service as ss
    run = tmp_path / "run_a"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({
        "args": {"label_days": 20},
        "oos_ic_blended": {"ic_mean": 0.0887, "ic_ir": 0.5},
        "feature_names": ["f1"],
        "gate": {"passed": True},
    }), encoding="utf-8")
    monkeypatch.setattr(ss, "STACKING_ROOT", tmp_path)
    monkeypatch.setattr(ss, "_proc_status", lambda: ("idle", None))
    rows = [r for r in ss.list_trainings(limit=5) if r.get("train_id") == "run_a"]
    assert rows, "run_a 不在列表里"
    row = rows[0]
    assert row["label_days"] == 20
    assert row["oos_ic_label_days"] == 20        # OOS IC 是按这个周期算的
    assert row["oos_ic_caliber"] == "label_days"


def test_list_trainings_unknown_horizon_is_none_not_five(monkeypatch, tmp_path):
    import backend.stacking_service as ss
    run = tmp_path / "run_b"
    run.mkdir()
    (run / "report.json").write_text(json.dumps({
        "oos_ic_blended": {"ic_mean": 0.05},     # 老 run：没有 args、没有 label_days
        "feature_names": ["f1"],
    }), encoding="utf-8")
    monkeypatch.setattr(ss, "STACKING_ROOT", tmp_path)
    monkeypatch.setattr(ss, "_proc_status", lambda: ("idle", None))
    row = [r for r in ss.list_trainings(limit=5) if r.get("train_id") == "run_b"][0]
    assert row["label_days"] is None
    assert row["label_days"] != 5                # 纪律 212
    assert row["oos_ic_caliber"] == "unknown"


# ── 三、前端：真跑 node 看三态与混口径提示 ───────────────────────────
def _node(expr: str, payload=None):
    node = shutil.which("node")
    if not node:
        pytest.skip("node 不可用，跳过 JS 逐位对账")
    script = (
        "import('" + FORMAT_JS.as_uri() + "').then(m => {"
        "const payload = " + json.dumps(payload, ensure_ascii=False) + ";"
        "console.log(JSON.stringify(" + expr + "));"
        "});"
    )
    out = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def _horizon(row):
    return _node("m.trainHorizonText(payload)", row)


def _mix(rows):
    return _node("m.trainHorizonMixNote(payload)", rows)


@pytest.mark.parametrize("value,text,warn", [
    (5, "5d", False), (20, "20d", False), ("3", "3d", False),
    (None, "周期未知", True), (0, "周期未知", True), (-1, "周期未知", True),
    (1.5, "周期未知", True), ("abc", "周期未知", True), (True, "周期未知", True),
])
def test_js_horizon_three_states(value, text, warn):
    got = _horizon({"label_days": value})
    assert got["text"] == text
    assert got["warn"] is warn
    assert isinstance(got["title"], str) and got["title"]


def test_js_unknown_never_prints_five():
    """`MlPanel.vue` 修前的 `label_days ?? 5` 就是这个形状：读不出印成 5 日。"""
    got = _horizon({})
    assert got["text"] == "周期未知"
    assert got["text"] != "5d"
    assert got["horizon"] is None
    assert "不回落 5 日" in got["title"]


def test_js_horizon_falls_back_to_ic_label_days():
    assert _horizon({"oos_ic_label_days": 20})["horizon"] == 20
    assert _horizon({"label_days": 5, "oos_ic_label_days": 20})["horizon"] == 5


def test_js_mix_note_empty_when_homogeneous():
    assert _mix([{"label_days": 5}, {"label_days": "5"}])["text"] == ""
    assert _mix([])["text"] == ""
    assert _mix(None)["text"] == ""


def test_js_mix_note_lists_every_horizon():
    got = _mix([{"label_days": 5}, {"label_days": 10}, {"label_days": None}])
    assert got["warn"] is True
    assert got["horizons"] == [5, 10]
    assert got["n_unknown"] == 1
    assert got["n_rows"] == 3
    assert "10d" in got["text"] and "未知×1" in got["text"]
    assert "same_horizon" in got["text"]


def test_js_mix_note_all_unknown_is_not_silent():
    """全表都读不出周期 → 「一处口径都没有」，照样要说话，不能因为「只有一种」就静默。"""
    got = _mix([{}, {"label_days": None}])
    assert got["warn"] is True and got["n_unknown"] == 2
    assert got["horizons"] == []
    assert "全部读不出" in got["text"]


def test_js_mix_note_single_known_plus_unknown_warns():
    got = _mix([{"label_days": 5}, {}])
    assert got["warn"] is True
    assert got["horizons"] == [5] and got["n_unknown"] == 1
    assert "未知×1" in got["text"]


def test_js_gate_cell_three_states():
    assert _node("m.gateCell(payload)", {"gate_passed": True})["state"] == "passed"
    assert _node("m.gateCell(payload)", {"gate_passed": False})["state"] == "failed"
    for raw in (None, "missing"):
        got = _node("m.gateCell(payload)", {"gate_passed": raw} if raw else {})
        assert got["state"] == "missing", raw
        assert got["text"] == "未测"
        assert got["warn"] is True
    assert _node("m.gateCell(payload)", {})["text"] == "未测"


# ── 四、结构锁：组件只搬、周期列必须在、不许再出现 `?? 5` ────────────
def test_ops_panel_has_horizon_column():
    vue = OPS_PANEL.read_text(encoding="utf-8")
    assert "持有周期" in vue
    assert "horizonCell(t).text" in vue
    assert "trainHorizonMixNote" in vue
    assert "horizonMix.text" in vue


def test_components_do_not_default_horizon_to_five():
    """修前的形状是模板/method 里的 ``t.label_days ?? 5``（注释里提到它是允许的）。"""
    for path in (ML_PANEL, OPS_PANEL):
        vue = path.read_text(encoding="utf-8")
        for line in vue.splitlines():
            code = line.split("//")[0]
            assert "label_days ?? 5" not in code, (path, line)
            assert "label_days || 5" not in code, (path, line)


def test_components_do_not_inline_gate_ternary():
    """未测 ≠ 未过：三态只在 format.js 判一次（注释里可以引用修前那行）。"""
    for path in (ML_PANEL, OPS_PANEL):
        vue = path.read_text(encoding="utf-8")
        for line in vue.splitlines():
            code = line.split("//")[0]
            assert "gate_passed ? '通过' : '未过'" not in code, (path, line)
        assert "gateCell" in vue, path


def test_helpers_have_single_implementation():
    js = FORMAT_JS.read_text(encoding="utf-8")
    for name in ("trainHorizonText", "trainHorizonMixNote", "gateCell"):
        assert f"export function {name}" in js, name
    for path in (ROOT / "static" / "src").rglob("*.vue"):
        src = path.read_text(encoding="utf-8")
        for name in ("trainHorizonText", "trainHorizonMixNote"):
            assert f"function {name}" not in src, path


def test_service_delegates_horizon_to_module():
    """持有周期的归一化只有一份：服务层是薄别名，不许自己再判一遍。"""
    src = SERVICE.read_text(encoding="utf-8")
    assert "from alphaagent.core.label_horizon import" in src
    assert "horizon_of(" in src


# ── 五、真实语料不变式：首屏确实混口径，且周期集合与实测一致 ─────────
@pytest.mark.skipif(not STACKING.is_dir(), reason="本机没有 stacking 语料")
def test_corpus_ops_page_really_mixes_horizons():
    """共享语料里 ops 首屏（10 行）不许是单一口径。

    §70.274 二、的实测：10 行里 `ld` = [5,5,None,10,3,5,1,5,5,5]，带 IC 的 9 行跨
    1/3/5/10 四种周期，表内最大 IC 0.0958 属于唯一那条 10 日 ⇒ 这一列不加周期就必然被
    读成「0.0958 是表里最好的」。本测试在语料变化后允许失败，但失败就说明「混口径」
    这个前提需要重新量一遍，而不是把断言删掉。
    """
    rows = []
    for path in sorted(STACKING.glob("*/report.json")):
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        args = rep.get("args") if isinstance(rep.get("args"), dict) else {}
        days = horizon_of(args.get(HORIZON_KEY))
        if days is None:
            days = horizon_of(rep.get(HORIZON_KEY))
        ic = ((rep.get("oos_ic_blended") or {}).get("ic_mean"))
        if not isinstance(ic, (int, float)) or not math.isfinite(ic):
            ic = None
        rows.append({"train_id": path.parent.name, "label_days": days,
                     "oos_ic_mean": ic, "mtime": path.stat().st_mtime})
    assert len(rows) >= 90, len(rows)
    rows.sort(key=lambda r: r["mtime"], reverse=True)
    top = rows[:10]
    mix = _mix(top)
    assert mix["warn"] is True and len(mix["horizons"]) >= 2, mix
    # 首屏那 10 行里，IC 最大的那行是不是唯一一条该周期 ⇒ 正是修前被读成「最好」的那行
    scored = [r for r in top if r["oos_ic_mean"] is not None]
    assert scored, "首屏没有带 IC 的行，语料变了？"
    best = max(scored, key=lambda r: r["oos_ic_mean"])
    same = [r for r in scored if r["label_days"] == best["label_days"]]
    assert best["label_days"] is not None
    assert len(same) == 1, (best, same)   # 榜首是孤例 ⇒ 拿它当「全表最好」纯属口径错配


@pytest.mark.skipif(not STACKING.is_dir(), reason="本机没有 stacking 语料")
def test_corpus_no_report_has_bogus_horizon():
    """语料里任何一份 report 的周期读数都不许被读成 0 或负数。"""
    for path in sorted(STACKING.glob("*/report.json")):
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for block in (rep.get("args"), rep):
            if not isinstance(block, dict):
                continue
            days = horizon_of(block.get(HORIZON_KEY))
            assert days is None or days >= 1, (path, days)
