"""LLM usage 比率类读数的**唯一实现**（缺陷 OY，docs §70.289）。

为什么要单独一个模块：`cache_hit_rate` 在仓里被算过三遍——

* `alphaagent/factor/mining/run_metrics.py`（读侧，scorecard / `metrics_snapshot`）：
  没有 input token 时给 `None`；
* `alphaagent/factor/mining/agent/agentscope_run.py::_cache_hit_rate`（写侧，
  `usage_total` 事件 + `run_summary.json` 的 `usage` 块）：没有 input token 时给 **`0.0`**；
* `alphaagent/factor/mining/infra/cli_stream.py`（写侧，逐次调用的 `usage` 事件）：
  同样给 **`0.0`**。

同一个量、同一个真实情况（**这一轮根本没调用模型**），读侧答「没测到」、写侧答
「命中率 0%」。`0.0` 是命中率**最差**的一格，所以这不是保守，是把「没测到」写成了
「最坏读数」——真实语料里 174 个带 `usage` 块的 run 有 **36 个（20.7%）**落在这条路上
（`calls=0` / `input_tokens=0` / `cache_hit_rate=0.0`）。

三态约定（与 §70.222 / 缺陷 ML 同一条口径）：

* `input_tokens` 缺测 / 为 0 / 非有限 ⇒ **`None`**（没测到，不是命中率 0%）；
* `input_tokens` 测到 > 0、`cache_input_tokens` 测到为 0 ⇒ **`0.0`**（真零：确实没命中）；
* 两者都测到 ⇒ 比值。

`input_tokens` 测到了、`cache_input_tokens` 没测到 ⇒ `None`（分母有了不代表分子有了，
纪律 379 的比值版）。这条分支在仓内调用点不可达（两处写侧都把 `cache_input_tokens`
先摆成 `0`），但把「缺键」当 `0` 才是要防的那种静默——纪律 381。

§70.292（缺陷 PB）起，本模块同时持有**同一个 `usage_total` 事件上的另一组读数**：
`run_token_totals()`（原始 input/output/total token + 调用次数 + 出处）与
`has_llm_activity()`。理由与上面一样——「token 有多少」这件事只许有一份读法，
而且必须读原始计数，不许拿圆整过的展示值反推（纪律 408）。
"""

from __future__ import annotations

import math
from typing import Any

#: 命中率保留位数（改它 = 改口径：前端按百分比渲染，4 位足够区分 0.01%）。
CACHE_RATE_DIGITS = 4

#: token 三元组的出处（缺陷 PB，§70.292）。三值互斥，进 `metrics.tokens_source`：
#:
#: * `usage_total` —— 轨迹里有 `usage_total` 事件，读数来自它的**原始计数**；
#: * `no_llm_calls` —— 没有 `usage_total`，但轨迹里**一条 LLM 活动事件都没有**
#:   ⇒ 这一轮真的没调模型，`0` 是测到的零；
#: * `usage_missing` —— 轨迹里有 LLM 活动（思考/助手消息/逐次 usage），却**没有**
#:   `usage_total` ⇒ token 数**没测到**，不是 0。
TOKEN_SOURCE_USAGE_TOTAL = "usage_total"
TOKEN_SOURCE_NO_LLM_CALLS = "no_llm_calls"
TOKEN_SOURCE_USAGE_MISSING = "usage_missing"

#: 「这一轮调用过模型」的事件面。判据取**模型侧产物**（助手消息/助手发起的工具调用/
#: 思考/逐次 usage），不取 `user_message`/`tool_results`——后者只证明有人或工具动了。
LLM_ACTIVITY_EVENTS = ("assistant_message", "assistant_tool_call", "agent_thinking", "usage")


def _token_count(value: Any) -> float | None:
    """token 计数归一：`bool`/`None`/`NaN`/`inf`/不可解析 ⇒ `None`（没测到）。

    `bool` 是 `int` 的子类，`True` 会被算成 1 个 token，所以先拒（同
    `delivery_checker._finite_float` 的处置）。
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out) or out < 0:
        return None
    return out


def cache_hit_rate(totals: dict[str, Any] | None) -> float | None:
    """缓存命中率 = 命中 tokens / 总 input tokens（OpenAI 口径 prompt 含 cached）。

    「没测到」回 `None`、「测到是零」回 `0.0`——两者在页面上一个渲染「-」、一个渲染
    「0%」，不许互相顶替。
    """
    src = totals or {}
    inp = _token_count(src.get("input_tokens"))
    if inp is None or inp <= 0:
        return None
    cached = _token_count(src.get("cache_input_tokens"))
    if cached is None:
        return None
    return round(cached / inp, CACHE_RATE_DIGITS)


def has_llm_activity(events: Any) -> bool:
    """轨迹里有没有**模型侧产物**事件（判据见 `LLM_ACTIVITY_EVENTS`）。

    只用于区分「这一轮真的没调模型」与「调了但没落 `usage_total`」，不参与任何读数。
    """
    for e in events or ():
        if isinstance(e, dict) and e.get("event") in LLM_ACTIVITY_EVENTS:
            return True
    return False


def run_token_totals(totals: dict[str, Any] | None, events: Any = ()) -> dict[str, Any]:
    """一个 run 的 token 三元组（input / output / total）+ 调用次数 + 出处。

    缺陷 PB（§70.292）：修前 `run_metrics.generate_scorecard` 的 `summary.total_tokens` 是
    `int((input_k_tokens + output_k_tokens) * 1000)` —— 而那两个 `*_k_tokens` 本身就是
    `round(tokens / 1000, 1)` 的**展示值**。一个量不能由它自己已经被圆整过的发布形态反推
    （纪律 408）：真语料 187 个带 `usage_total` 的 run 里 **186 个（99.5%）**这样算出来的
    `total_tokens` 与真值不等（|差| p50 **32** / max **97** tokens），而原始整数就在
    `usage_total` 事件的 `input_tokens`/`output_tokens` 里。

    第二病是第三态：缺 `usage_total` 时三个字段一起写 `0`。真语料 245 个有轨迹的 run 里
    58 个没有 `usage_total`，其中 **57 个**轨迹里一条模型侧事件都没有（真没调用，`0` 是
    测到的零），但 `13790110a0db` 有 `agent_thinking` + `assistant_message` 却仍然印
    「0 次调用、0 token」——同一份文件里自相矛盾（纪律 401 的同族：同一个真实情况不许
    两个答案）。

    三态由 `source` 声明（纪律 400：读数必须带出处）：
    `usage_total` / `no_llm_calls`（真零）/ `usage_missing`（没测到 ⇒ 三个值全 `None`）。
    `total_tokens` 只在 input 与 output **都测到**时给和，否则 `None`——半个和比没有更坏。
    """
    src = totals if isinstance(totals, dict) else {}
    inp = _token_count(src.get("input_tokens"))
    out = _token_count(src.get("output_tokens"))
    calls = _token_count(src.get("calls"))
    # 键**在场**但读不动（字符串/负数/`NaN`/`inf`/`bool`）= 有记录、数值没测到 ⇒ 第三态；
    # 不能因为「解析失败」就退化成「真没调用」那一条路（纪律 383）。
    declared = any(k in src for k in ("input_tokens", "output_tokens", "calls"))
    if inp is not None or out is not None or calls is not None:
        total = int(inp + out) if (inp is not None and out is not None) else None
        return {
            "input_tokens": int(inp) if inp is not None else None,
            "output_tokens": int(out) if out is not None else None,
            "total_tokens": total,
            "calls": int(calls) if calls is not None else None,
            "source": TOKEN_SOURCE_USAGE_TOTAL,
        }
    if declared or has_llm_activity(events):
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "calls": None,
            "source": TOKEN_SOURCE_USAGE_MISSING,
        }
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "source": TOKEN_SOURCE_NO_LLM_CALLS,
    }
