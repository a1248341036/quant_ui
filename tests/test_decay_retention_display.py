"""缺陷 OD / §70.269：保留比那格的展示口径（三态 + 分母 + 旧口径标记）。

修前页面写死 `decay_retention * 100`：95 份存量 report 里 38 份印出 >100%
（最高 254%），而「可读 0/76」这个分母一次都没上过屏。判据现在只在 Python 侧
（`decay_retention_summary().display_caliber`）写一次，展示层只搬。

这里钉三层：
1. Python 侧的 `display_caliber` 三态（含 `0.0` 与不可读行的区分）；
2. 后端把口径随 `item` 下发（结构锁）；
3. 前端 helper 的输出（真跑 node）与「组件里不许再自己乘 100」（结构锁）。
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from alphaagent.factor.stacking.dataset import decay_retention_summary

ROOT = Path(__file__).resolve().parents[1]
FORMAT_JS = ROOT / "static" / "src" / "utils" / "format.js"
MLOPS_VUE = ROOT / "static" / "src" / "components" / "alphaagent" / "MlOpsPanel.vue"
SERVICE_PY = ROOT / "backend" / "stacking_service.py"


# ── 一、Python 侧口径 ────────────────────────────────────────────────
def test_caliber_usable_when_any_readable_row():
    rows = [
        {"decay_ratio": 1.10, "decay_usable": True},
        {"decay_ratio": 0.90, "decay_usable": True},
        {"decay_ratio": 109.83, "decay_usable": False},
    ]
    s = decay_retention_summary(rows)
    assert s["display_caliber"] == "usable"
    assert s["n_usable"] == 2 and s["n_total"] == 3 and s["n_unreadable"] == 1
    # 全量均值仍给（对账用），但不是展示口径
    assert s["retention_all_mean"] == pytest.approx((1.10 + 0.90 + 109.83) / 3)


def test_caliber_legacy_when_no_readable_row():
    # 存量 run 的形状：没有 decay_usable 键 ⇒ 既不进可读也不进不可读母体
    rows = [{"decay_ratio": 2.5449}, {"decay_ratio": 1.0}]
    s = decay_retention_summary(rows)
    assert s["display_caliber"] == "legacy_all_mean"
    assert s["retention_usable_mean"] is None
    assert s["n_not_measured"] == 2 and s["n_unreadable"] == 0


def test_caliber_none_when_nothing_finite():
    rows = [{"decay_usable": False}, {"decay_ratio": float("nan"), "decay_usable": True}]
    s = decay_retention_summary(rows)
    assert s["display_caliber"] == "none"
    assert s["retention_all_mean"] is None and s["retention_usable_mean"] is None
    assert s["n_total"] == 0


def test_zero_ratio_is_kept_not_treated_as_missing():
    rows = [{"decay_ratio": 0.0, "decay_usable": True}]
    s = decay_retention_summary(rows)
    assert s["display_caliber"] == "usable"
    assert s["retention_usable_mean"] == 0.0


def test_caliber_is_one_of_three_literals():
    seen = set()
    for rows in (
        [{"decay_ratio": 1.0, "decay_usable": True}],
        [{"decay_ratio": 1.0}],
        [],
    ):
        seen.add(decay_retention_summary(rows)["display_caliber"])
    assert seen == {"usable", "legacy_all_mean", "none"}


# ── 二、后端下发（结构锁）───────────────────────────────────────────
def test_service_lands_caliber_with_denominators():
    src = SERVICE_PY.read_text(encoding="utf-8")
    assert 'item["decay_retention_caliber"]' in src
    assert "display_caliber" in src
    assert 'item["decay_retention_unreadable_n"]' in src
    assert 'item["decay_retention_not_measured_n"]' in src
    # 口径判据只许在 dataset 里写一次：服务层不许自己拍板三态（不许出现口径字面量）
    assert "legacy_all_mean" not in src
    assert "display_caliber" in src


# ── 三、前端 helper（真跑 node）──────────────────────────────────────
def _run_node(payload: dict) -> list[dict]:
    node = shutil.which("node")
    if not node:
        pytest.skip("node 不可用，跳过 JS 逐位对账")
    script = (
        "import('" + FORMAT_JS.as_uri() + "').then(m => {"
        "const cases = " + json.dumps(payload["cases"], ensure_ascii=False) + ";"
        "console.log(JSON.stringify(cases.map(c => m.decayRetentionText(c))));"
        "});"
    )
    out = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_helper_three_states_and_denominator():
    rows = _run_node({"cases": [
        {"decay_retention_caliber": "usable", "decay_retention_usable": 0.8512,
         "decay_retention": 2.5449, "decay_retention_usable_n": 70,
         "decay_retention_n": 76, "decay_retention_unreadable_n": 6},
        {"decay_retention_caliber": "legacy_all_mean", "decay_retention": 2.5449,
         "decay_retention_usable": None, "decay_retention_usable_n": 0,
         "decay_retention_n": 76, "decay_retention_not_measured_n": 76},
        {"decay_retention_caliber": "none"},
    ]})
    usable, legacy, none = rows
    assert usable["text"] == "85%（可读 70/76）"
    assert usable["warn"] is False
    assert "0.8512" in usable["title"] and "2.5449" in usable["title"]
    # 旧口径：必须带星、必须可见告警、必须把「可读 0/76」印在标题里
    assert legacy["text"] == "254%*"
    assert legacy["warn"] is True
    assert "0/76" in legacy["title"]
    assert none["text"] == "未测"
    assert none["warn"] is False


def test_helper_keeps_true_zero_and_rejects_missing():
    rows = _run_node({"cases": [
        {"decay_retention_caliber": "usable", "decay_retention_usable": 0.0,
         "decay_retention_usable_n": 3, "decay_retention_n": 3},
        {"decay_retention_caliber": "none", "decay_retention": None},
        {},
    ]})
    assert rows[0]["text"] == "0%（可读 3/3）"
    assert rows[1]["text"] == "未测"
    assert rows[2]["text"] == "未测"


def test_format_exports_helper_and_components_do_not_rescale():
    js = FORMAT_JS.read_text(encoding="utf-8")
    assert "export function decayRetentionText" in js
    vue = MLOPS_VUE.read_text(encoding="utf-8")
    assert "decayRetentionText" in vue
    # 结构锁：那句「自己乘 100」不许复活
    assert "decay_retention * 100" not in vue
    assert "t.decay_retention !=" not in vue
