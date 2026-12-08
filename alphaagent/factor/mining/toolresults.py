"""``tool_results`` 事件的行解析器：把「外置」的结果从 .gz 工件里读回来。

缺陷 LY（§70.210）。写侧在 `agentscope_run._emit` 里有一条静默降级：整条
`results` 序列化后超过 12,000 字节时，**整行**被替换成存根
`{tool_call_id, name, elapsed_seconds, result_ref, result_sha256}`，并把真值
写进 `artifacts_<run>/tool_results_<turn>_<sha1>.json.gz`（`results_externalized=True`）。

问题在于 `result_ref` **全仓零消费者**（`grep result_ref` 只有那一个生产者）：
任何离线读 JSONL 的模块都看到 `result: None`，而它们全都写成
`res = r.get("result") if isinstance(r.get("result"), dict) else {}`
——于是那一行被当成「工具没返回任何东西」继续算下去。实测 245 个 run：

* `submit_factor` **193/602 = 32.1%** 的结果行是外置的 ⇒ 提交母体在报表里少了三分之一
  （`stored` / `candidate_stored` / `skipped_reason` / `stage_one` 过线标记一起消失）；
* `evaluate_factor` 268/58,699 = 0.6%，但被外置的恰恰是**最长的那几条**
  （大 metrics / 大 similar_existing）。

外置本身是合理的（trace 不能被单个大 payload 撑爆），错的是**读侧没有对称的解析器**。
判据与纪律见 `docs/alphaagent_effect_diagnosis_20261203.md` §70.210。
"""

from __future__ import annotations

import gzip
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

#: 写侧置位的标记（`agentscope_run._emit`）。
EXTERNALIZED_FLAG = "results_externalized"

#: 行来源标签——读侧必须逐档计数，否则「结果数少」与「结果被外置」不可区分（纪律 221）。
SOURCE_INLINE = "inline"
SOURCE_EXTERNAL = "external_ref"
SOURCE_MISSING = "external_missing"
SOURCE_HASH = "external_hash_mismatch"
SOURCE_UNPARSABLE = "external_unparsable"
SOURCE_NO_RUN_DIR = "external_no_run_dir"

ALL_SOURCES = (
    SOURCE_INLINE,
    SOURCE_EXTERNAL,
    SOURCE_MISSING,
    SOURCE_HASH,
    SOURCE_UNPARSABLE,
    SOURCE_NO_RUN_DIR,
)


@lru_cache(maxsize=512)
def _load_ref(ref_path: str, expect_sha: str) -> tuple[tuple[dict[str, Any], ...], str]:
    """读一个外置工件，返回（行元组, 来源标签）。失败不抛，只标来源。"""
    path = Path(ref_path)
    if not path.is_file():
        return (), SOURCE_MISSING
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            raw = fh.read()
    except OSError:
        return (), SOURCE_MISSING
    except Exception:  # noqa: BLE001 - 坏 gz / 非 UTF-8 都归到「不可解析」
        return (), SOURCE_UNPARSABLE
    if expect_sha:
        got = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if got != expect_sha:
            # 工件被改写 / 半写：宁可报缺，不猜内容（错标签比空标签贵，纪律 226）
            return (), SOURCE_HASH
    try:
        rows = json.loads(raw)
    except Exception:  # noqa: BLE001
        return (), SOURCE_UNPARSABLE
    if not isinstance(rows, list):
        return (), SOURCE_UNPARSABLE
    return tuple(r for r in rows if isinstance(r, dict)), SOURCE_EXTERNAL


def resolve_tool_result_rows(
    event: dict[str, Any],
    run_dir: Path | str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """返回（可用的结果行, 来源标签）。

    * 未外置 → 原样返回 `event["results"]`，标签 `inline`；
    * 外置 → 按 `result_ref`（相对 run 目录）读回工件并校验 sha256，标签 `external_ref`；
    * 读不到 / 校验失败 / 解析失败 → 返回存根行（保留 `result=None`）并标对应来源，
      **不抛异常**——报表宁可少样本，也不能因为一个坏工件整体失败（纪律 218 的同族：
      缺样本要能被读成「缺样本」，而不是静默变成空读数）。
    """
    rows = [r for r in (event.get("results") or []) if isinstance(r, dict)]
    if not event.get(EXTERNALIZED_FLAG):
        return rows, SOURCE_INLINE
    if not rows:
        return [], SOURCE_MISSING
    ref = str(rows[0].get("result_ref") or "")
    expect_sha = str(rows[0].get("result_sha256") or "")
    if not ref:
        return rows, SOURCE_MISSING
    ref_path = Path(ref)
    if not ref_path.is_absolute():
        if run_dir is None:
            return rows, SOURCE_NO_RUN_DIR
        ref_path = Path(run_dir) / ref
    inner, source = _load_ref(str(ref_path), expect_sha)
    if source == SOURCE_EXTERNAL:
        return list(inner), source
    return rows, source


def count_source(counter: dict[str, int] | Any, source: str) -> None:
    """把来源标签记进 Counter / dict（两种形状都支持，读侧各自持有计数器）。"""
    counter[source] = counter.get(source, 0) + 1
