"""缺陷 OY（docs §70.289）：缓存命中率的第三态在四处读点上必须一致。

真实语料（`logs/factor_mining/ui` + 桌面 `logs`，只读 JSON/JSONL）：

* 174 个 run 带 `run_summary.json.usage` 块，其中 **36 个（20.7%）**`calls=0` /
  `input_tokens=0` / `cache_hit_rate=0.0` —— 修前写侧把它读成「命中率 0%」，
  而同一份 run 的 scorecard（读侧 `run_metrics`）写的是 `None`（没测到）；
* `usage_total` 事件 13971 条，`input_tokens == 0` 的 **0 条**（这条分支在事件路径上
  不可达，属潜伏）；`cache_hit_rate == 0.0` 的 105 条全部 `input_tokens > 0`，
  是**真零**，必须继续给 `0.0`。

本文件钉三件事：①唯一实现的三态真值表；②三处读点都指到同一个函数（结构锁，纪律 398）；
③「测到是零」与「没测到」不许互相顶替（纪律 381/394）。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from alphaagent.factor.mining.usage import CACHE_RATE_DIGITS, cache_hit_rate

ROOT = Path(__file__).resolve().parents[1]


# ── 一、唯一实现的三态真值表 ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "totals,expected",
    [
        # 没测到 ⇒ None（不是 0.0）
        ({}, None),
        ({"input_tokens": 0, "cache_input_tokens": 0}, None),
        ({"input_tokens": 0, "cache_input_tokens": 900}, None),
        ({"cache_input_tokens": 900}, None),
        ({"input_tokens": None, "cache_input_tokens": 900}, None),
        ({"input_tokens": True, "cache_input_tokens": 1}, None),  # bool 不是计数
        ({"input_tokens": float("nan"), "cache_input_tokens": 1}, None),
        ({"input_tokens": float("inf"), "cache_input_tokens": 1}, None),
        ({"input_tokens": -5, "cache_input_tokens": 1}, None),
        ({"input_tokens": "12028", "cache_input_tokens": "300"}, round(300 / 12028, 4)),
        # 分母测到、分子没测到 ⇒ None（分母有了不等于分子有了）
        ({"input_tokens": 1000}, None),
        ({"input_tokens": 1000, "cache_input_tokens": None}, None),
        # 测到是零 ⇒ 0.0（真零，不许被当成没测到）
        ({"input_tokens": 1000, "cache_input_tokens": 0}, 0.0),
        # 正常读数
        ({"input_tokens": 1000, "cache_input_tokens": 250}, 0.25),
        ({"input_tokens": 12028, "cache_input_tokens": 11968}, round(11968 / 12028, 4)),
    ],
)
def test_three_state_truth_table(totals, expected):
    got = cache_hit_rate(totals)
    if expected is None:
        assert got is None, f"{totals} 应回 None（没测到），实际 {got!r}"
    else:
        assert got == expected


def test_none_totals_is_unmeasured():
    assert cache_hit_rate(None) is None


def test_digits_are_the_documented_ones():
    """保留位数是口径的一部分：改它要让 `CACHE_RATE_DIGITS` 一起动。"""
    assert CACHE_RATE_DIGITS == 4
    assert cache_hit_rate({"input_tokens": 3, "cache_input_tokens": 1}) == round(1 / 3, 4)


# ── 二、四处读点必须指到同一个函数（结构锁，纪律 398）──────────────────────


def _read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "rel",
    [
        "alphaagent/factor/mining/run_metrics.py",
        "alphaagent/factor/mining/agent/agentscope_run.py",
        "alphaagent/factor/mining/infra/cli_stream.py",
    ],
)
def test_every_reader_imports_the_single_implementation(rel):
    text = _read(rel)
    assert "from alphaagent.factor.mining.usage import cache_hit_rate" in text, (
        f"{rel} 没走唯一实现 `alphaagent.factor.mining.usage.cache_hit_rate`"
    )


@pytest.mark.parametrize(
    "rel",
    [
        "alphaagent/factor/mining/run_metrics.py",
        "alphaagent/factor/mining/agent/agentscope_run.py",
        "alphaagent/factor/mining/infra/cli_stream.py",
    ],
)
def test_no_second_division_by_input_tokens(rel):
    """结构锁：仓内不许再出现「命中/输入」的第二次除法（三份实现就是这么长出来的）。

    允许的形态只有唯一实现里的那一次；这里扫的是「`cache_input_tokens` 与
    `input_tokens` 出现在同一条除法表达式里」的形状。
    """
    text = _read(rel)
    bad = [
        line.strip()
        for line in text.splitlines()
        if re.search(r"cache_input_tokens\b", line)
        and re.search(r"/\s*\w*input_tokens\b", line)
    ]
    assert not bad, f"{rel} 里还有第二份实现：{bad}"


def test_agentscope_shim_only_forwards():
    """`agentscope_run._cache_hit_rate` 只做转发，不许再自带逻辑。"""
    text = _read("alphaagent/factor/mining/agent/agentscope_run.py")
    m = re.search(
        r"def _cache_hit_rate\(totals: dict\[str, Any\]\) -> float \| None:(.*?)\n\ndef ",
        text,
        re.S,
    )
    assert m, "没找到 `_cache_hit_rate` 定义（签名或返回值类型变了？）"
    body = "\n".join(
        line for line in m.group(1).splitlines() if line.strip() and not line.strip().startswith("#")
    )
    # 去掉文档字符串后，函数体只允许一行 `return cache_hit_rate(totals)`
    body_wo_doc = re.sub(r'""".*?"""', "", m.group(1), flags=re.S)
    code = [line.strip() for line in body_wo_doc.splitlines() if line.strip()]
    assert code == ["return cache_hit_rate(totals)"], f"转发函数里出现了别的逻辑：{code}"
    assert body  # 文档字符串必须在（写明第三态与出处）


# ── 三、真语料不变式（只读 JSON / JSONL，不加载面板）────────────────────────

_REAL_ROOTS = [
    Path(r"D:\Quant\quant_ui\logs\factor_mining\ui"),
    Path(r"C:\Users\zhoubw\Desktop\quant\logs"),
]


@pytest.mark.parametrize("root", _REAL_ROOTS)
def test_real_corpus_true_zeros_stay_zeros(root):
    """真零与缺测在语料里必须可分辨：`input_tokens > 0` 的 run 读数 > 0 或恰为 0.0。

    （写死「> 0」会是错的口径——真零是合法读数。这里锁的是**不许出现 None**：
    分母测到的 run 一定有命中率读数。）
    """
    if not root.is_dir():
        pytest.skip(f"语料目录不存在：{root}")
    import json

    checked = 0
    for d in sorted(p for p in root.iterdir() if p.is_dir())[:400]:
        sp = d / "run_summary.json"
        if not sp.is_file():
            continue
        try:
            usage = (json.loads(sp.read_text(encoding="utf-8")) or {}).get("usage") or {}
        except Exception:
            continue
        if not isinstance(usage, dict):
            continue
        in_tok = usage.get("input_tokens") or 0
        ch = usage.get("cache_hit_rate")
        if in_tok and usage.get("calls"):
            # 分母测到 ⇒ 要么真零、要么正读数；缺测与真零同形就是本缺陷的病根
            assert isinstance(ch, (int, float)) and ch >= 0, f"{d.name} 分母测到却没有读数：{ch!r}"
            checked += 1
        elif not in_tok:
            # 修后新写的 run 必须回 None；存量 36 个仍写着 0.0（不可反推，不回填）
            assert (ch is None) or (ch == 0.0), f"{d.name} 没调用模型却写了 {ch!r}"
    if checked == 0:
        pytest.skip("语料里没有「分母测到」的 run 可比对")
