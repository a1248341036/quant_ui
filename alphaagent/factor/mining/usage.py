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
"""

from __future__ import annotations

import math
from typing import Any

#: 命中率保留位数（改它 = 改口径：前端按百分比渲染，4 位足够区分 0.01%）。
CACHE_RATE_DIGITS = 4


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
