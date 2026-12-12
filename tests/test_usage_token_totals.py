"""缺陷 PB（docs §70.292）：`summary.total_tokens` 是「圆整值反推 + 缺测写零」。

三件事各自独立、叠在一起就不可分辨：

1. `total_tokens` 修前是 `int((input_k_tokens + output_k_tokens) * 1000)`，而那两个
   `*_k_tokens` 本身就是 `round(tokens / 1000, 1)` 的**展示值** ⇒ 真语料 187 个带
   `usage_total` 的 run 里 **186 个（99.5%）**落盘值与真值不等（|差| p50 32 / max 97），
   而原始整数一直躺在 `usage_total` 事件里（纪律 408：不许用已被圆整的发布形态反推自己）；
2. 缺 `usage_total` 时三个 token 字段一律写 `0` ⇒ 「没测到」被印成「零消耗」；
3. 同一个 `0` 也写给 `llm_calls` ⇒ run `13790110a0db` 有 `agent_thinking` +
   `assistant_message` 却显示「0 次调用、0 token」，同一份文件自相矛盾。

本文件守五件事：原始计数不许过千 token 再回来；三态各带具名出处；有活动无 `usage_total`
⇒ `None` 而不是 0；跨 run 汇总不吃 `None`、也不把它算成零；源码结构锁（旧反推与两处
手搓 `sum()` 不许回来）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaagent.factor.mining.run_metrics import (
    compute_run_metrics,
    generate_scorecard,
    token_totals,
)
from alphaagent.factor.mining.usage import (
    LLM_ACTIVITY_EVENTS,
    TOKEN_SOURCE_NO_LLM_CALLS,
    TOKEN_SOURCE_USAGE_MISSING,
    TOKEN_SOURCE_USAGE_TOTAL,
    has_llm_activity,
    run_token_totals,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path(r"D:\Quant\quant_ui\logs\factor_mining\ui")


def _write_run(run_dir: Path, events: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = "\n".join(json.dumps(e, ensure_ascii=False) for e in events)
    (run_dir / "run_1.jsonl").write_text(lines + "\n", encoding="utf-8")
    (run_dir / "steps.log").write_text("", encoding="utf-8")


def _usage(ts: str, *, input_tokens=1000, output_tokens=500, calls=3) -> dict:
    return {
        "ts": ts,
        "event": "usage_total",
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_input_tokens": 0,
    }


# ── 1. run_token_totals 真值表 ────────────────────────────────────────────

def test_full_usage_total_yields_raw_integers():
    out = run_token_totals({"calls": 60, "input_tokens": 2611253, "output_tokens": 550750})
    assert out["input_tokens"] == 2611253
    assert out["output_tokens"] == 550750
    assert out["total_tokens"] == 3162003
    assert out["calls"] == 60
    assert out["source"] == TOKEN_SOURCE_USAGE_TOTAL


def test_float_tokens_are_coerced_to_int_not_rebuilt_from_k():
    """真实事件里 `input_tokens` 是 float；**不许**先除 1000 再乘回来（会掉 97 个 token）。"""
    out = run_token_totals({"input_tokens": 2611253.0, "output_tokens": 550750.0})
    assert isinstance(out["input_tokens"], int) and out["input_tokens"] == 2611253
    assert out["total_tokens"] == 3162003
    assert out["total_tokens"] != 3162100  # 旧反推值


def test_half_measured_total_is_none_not_half_sum():
    """只有 input 测到 ⇒ 总量 `None`（半个和比没有更坏）。"""
    out = run_token_totals({"calls": 2, "input_tokens": 1000})
    assert out["input_tokens"] == 1000
    assert out["output_tokens"] is None
    assert out["total_tokens"] is None
    assert out["source"] == TOKEN_SOURCE_USAGE_TOTAL


def test_true_zero_tokens_are_measured_zeros():
    out = run_token_totals({"calls": 0, "input_tokens": 0, "output_tokens": 0})
    assert out["total_tokens"] == 0
    assert out["source"] == TOKEN_SOURCE_USAGE_TOTAL


def test_missing_everything_and_no_activity_is_a_true_zero():
    out = run_token_totals({}, [])
    assert out == {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "source": TOKEN_SOURCE_NO_LLM_CALLS,
    }


@pytest.mark.parametrize("kind", LLM_ACTIVITY_EVENTS)
def test_activity_without_usage_total_is_unmeasured(kind):
    """四种模型侧事件各一条都够定罪：调过模型却没落 `usage_total` ⇒ 三态第三档。"""
    events = [{"ts": "2026-12-11T00:00:00Z", "event": kind}]
    out = run_token_totals({}, events)
    assert out["input_tokens"] is None
    assert out["output_tokens"] is None
    assert out["total_tokens"] is None
    assert out["calls"] is None
    assert out["source"] == TOKEN_SOURCE_USAGE_MISSING


def test_user_and_tool_events_do_not_count_as_llm_activity():
    """`user_message` / `tool_results` 只证明有人或工具动了，不证明模型产出了。"""
    events = [
        {"ts": "2026-12-11T00:00:00Z", "event": "user_message"},
        {"ts": "2026-12-11T00:00:00Z", "event": "tool_results", "results": []},
        {"ts": "2026-12-11T00:00:00Z", "event": "usage_total_is_not_this"},
    ]
    assert has_llm_activity(events) is False
    assert run_token_totals({}, events)["source"] == TOKEN_SOURCE_NO_LLM_CALLS


@pytest.mark.parametrize("bad", ["nan", float("nan"), float("inf"), -1, True, None])
def test_unparsable_declared_tokens_are_unmeasured_not_no_calls(bad):
    """键在场但读不动 ⇒ `usage_missing`；不许因为解析失败退化成「真没调用」。"""
    out = run_token_totals({"input_tokens": bad, "output_tokens": bad})
    assert out["total_tokens"] is None
    assert out["source"] == TOKEN_SOURCE_USAGE_MISSING


def test_non_dict_totals_is_tolerated():
    assert run_token_totals(None, [])["source"] == TOKEN_SOURCE_NO_LLM_CALLS
    assert run_token_totals("garbage", [])["source"] == TOKEN_SOURCE_NO_LLM_CALLS


# ── 2. scorecard 端到端 ──────────────────────────────────────────────────

def test_scorecard_total_tokens_is_exact_and_carries_source(tmp_path):
    run_dir = tmp_path / "run_full"
    _write_run(run_dir, [
        {"ts": "2026-12-11T00:00:00Z", "event": "agent_thinking", "content": "x"},
        _usage("2026-12-11T00:01:00Z", input_tokens=2611253, output_tokens=550750, calls=60),
    ])
    m = compute_run_metrics("run_full", run_dir)
    assert (m["input_tokens"], m["output_tokens"], m["total_tokens"]) == (2611253, 550750, 3162003)
    assert m["tokens_source"] == TOKEN_SOURCE_USAGE_TOTAL
    assert m["input_k_tokens"] == 2611.3 and m["output_k_tokens"] == 550.8
    sc = generate_scorecard("run_full", run_dir)["summary"]
    assert sc["total_tokens"] == 3162003
    assert sc["input_tokens"] == 2611253 and sc["output_tokens"] == 550750
    assert sc["tokens_source"] == TOKEN_SOURCE_USAGE_TOTAL


def test_scorecard_activity_without_usage_total_publishes_null_not_zero(tmp_path):
    """`13790110a0db` 的形状：思考 + 助手消息，但没有 `usage_total`。"""
    run_dir = tmp_path / "run_nousage"
    _write_run(run_dir, [
        {"ts": "2026-12-11T00:00:00Z", "event": "agent_thinking", "content": "想一想"},
        {"ts": "2026-12-11T00:00:30Z", "event": "assistant_message", "content": "好"},
        {"ts": "2026-12-11T00:01:00Z", "event": "tool_call_start", "name": "eval"},
    ])
    m = compute_run_metrics("run_nousage", run_dir)
    assert m["tokens_source"] == TOKEN_SOURCE_USAGE_MISSING
    assert m["total_tokens"] is None and m["input_tokens"] is None and m["output_tokens"] is None
    assert m["llm_calls"] is None
    assert m["input_k_tokens"] is None and m["output_k_tokens"] is None
    assert m["llm_gen_minutes_est"] is None
    assert m["output_tokens_per_delivered_k"] is None
    sc = generate_scorecard("run_nousage", run_dir)["summary"]
    for key in ("total_tokens", "input_tokens", "output_tokens", "llm_calls",
                "output_k_tokens", "cache_hit_rate"):
        assert sc[key] is None, key
    assert sc["tokens_source"] == TOKEN_SOURCE_USAGE_MISSING
    assert sc["token_factor_yield"] is None
    assert sc["tokens_measured"] is False


def test_scorecard_empty_run_keeps_measured_zeros(tmp_path):
    run_dir = tmp_path / "run_empty"
    _write_run(run_dir, [{"ts": "2026-12-11T00:00:00Z", "event": "turn_start"}])
    sc = generate_scorecard("run_empty", run_dir)["summary"]
    assert sc["total_tokens"] == 0
    assert sc["llm_calls"] == 0
    assert sc["tokens_source"] == TOKEN_SOURCE_NO_LLM_CALLS
    assert sc["tokens_measured"] is True
    assert sc["output_k_tokens"] == 0.0


# ── 3. 跨 run 汇总 ──────────────────────────────────────────────────────

def test_cross_run_totals_skip_none_and_report_population():
    rows = [
        {"input_tokens": 1000, "output_tokens": 500},
        {"input_tokens": 3000, "output_tokens": 1500},
        {"input_tokens": None, "output_tokens": None},
    ]
    out = token_totals(rows)
    assert out["total_input_tokens"] == 4000
    assert out["total_output_tokens"] == 2000
    assert out["total_tokens"] == 6000
    assert out["total_input_k_tokens"] == 4.0 and out["total_output_k_tokens"] == 2.0
    assert out["n_token_measured"] == 2 and out["n_token_unmeasured"] == 1


def test_cross_run_totals_all_unmeasured_is_none_not_zero():
    out = token_totals([{"input_tokens": None, "output_tokens": None}])
    assert out["total_input_tokens"] is None
    assert out["total_output_tokens"] is None
    assert out["total_tokens"] is None
    assert out["total_input_k_tokens"] is None
    assert out["n_token_measured"] == 0


def test_cross_run_totals_ignore_legacy_k_only_rows():
    """只有千 token（旧缓存形状）的行不进分子——不许 `k * 1000` 反推（纪律 408）。"""
    out = token_totals([{"input_k_tokens": 2.5, "output_k_tokens": 0.5}])
    assert out["total_tokens"] is None
    assert out["n_token_unmeasured"] == 1


# ── 4. 源码结构锁 ───────────────────────────────────────────────────────

def _code_only(path: Path) -> str:
    """去掉注释行再做结构锁——否则「说明为什么不许这么写」的注释会被判成这么写。"""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith("#"))


def test_no_reconstruction_from_k_tokens_in_scorecard():
    src = _code_only(ROOT / "alphaagent/factor/mining/run_metrics.py")
    assert 'int(((m.get("input_k_tokens")' not in src
    assert "* 1000)" not in src, "千 token 反推不许回来"
    assert '"total_tokens": m.get("total_tokens")' in src


def test_no_hand_rolled_token_sums_left():
    backend = _code_only(ROOT / "backend/routers/alphaagent.py")
    script = _code_only(ROOT / "scripts/alphaagent_metrics.py")
    for src in (backend, script):
        assert 'sum(m["input_k_tokens"]' not in src
        assert 'sum(m["output_k_tokens"]' not in src
    assert "token_totals(rows)" in backend
    assert "token_totals(rows)" in script


def test_usage_module_is_the_only_place_that_reads_usage_total():
    """`compute_run_metrics` 里不许再自己 `.get("input_tokens")`（纪律 398）。"""
    src = _code_only(ROOT / "alphaagent/factor/mining/run_metrics.py")
    assert 'tot.get("input_tokens")' not in src
    assert 'tot.get("output_tokens")' not in src
    assert 'tot.get("calls")' not in src
    assert "run_token_totals(tot, ev)" in src


# ── 5. 真语料不变式（只读）────────────────────────────────────────────────

@pytest.mark.skipif(not CORPUS.is_dir(), reason="共享语料不可用")
def test_real_corpus_token_three_state_invariants():
    dirs = [p for p in sorted(CORPUS.iterdir()) if p.is_dir()]
    seen = {}
    for d in dirs:
        m = compute_run_metrics(d.name, d)
        source = m["tokens_source"]
        assert source in (TOKEN_SOURCE_USAGE_TOTAL, TOKEN_SOURCE_NO_LLM_CALLS,
                          TOKEN_SOURCE_USAGE_MISSING), (d.name, source)
        seen[source] = seen.get(source, 0) + 1
        triple = (m["input_tokens"], m["output_tokens"], m["total_tokens"])
        if source == TOKEN_SOURCE_USAGE_MISSING:
            assert triple == (None, None, None), d.name
            assert m["llm_calls"] is None, d.name
        elif source == TOKEN_SOURCE_NO_LLM_CALLS:
            assert triple == (0, 0, 0), d.name
            assert m["llm_calls"] == 0, d.name
        else:
            assert None not in triple, d.name
            assert m["total_tokens"] == m["input_tokens"] + m["output_tokens"], d.name
    # 语料现状：绝大多数 run 有 usage_total；第三态至少出现过一次（自相矛盾那个 run）
    assert seen.get(TOKEN_SOURCE_USAGE_TOTAL, 0) > 100
    assert seen.get(TOKEN_SOURCE_USAGE_MISSING, 0) >= 1
