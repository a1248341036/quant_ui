# -*- coding: utf-8 -*-
"""证据归因工具：结论重建、失败码、失效细节和 FactorMiner 式签名。"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any


from alphaagent.core.timeutil import utc_now_iso

from core.numutil import to_float

# ── 基础工具 ──

_now = utc_now_iso


def _safe_float(value: Any) -> float | None:
    return to_float(value, allow_inf=True)


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _neg_str(s: Any) -> str:
    """Return a string that sorts *before* all normal strings, so that when
    used as a secondary sort key in ascending order the *most recent*
    (lexicographically largest) timestamp comes first."""
    return "\uffff" + str(s)


# ── 失败码 ──

# 缺陷 MM（docs §70.223）：submit 的失败码先看**确定性阶段判定**（submit 回执里的
# `verdict_stage` / `skipped_reason` 前缀 / `promotion_status`），再看 error 文本。
# 修前 `verdict == "eval_error"` 的短路排在 submit 分支之前，而每条确定性拒收都会
# 同时写 error（⇒ 记成 eval_error），于是下面这张表在 178/193 条实测回执上一次没执行。
_SUBMIT_STAGE_FAILURE_CODE = {
    "stage_one": "stage_one_failed",
    "blind_test": "blind_test_failed",
    "orthogonality": "correlation_duplicate",
    "review": "review_rejected",
    "stage_two": "stage_two_failed",
    "engine_gate": "backtest_failed",
    "ingest": "ingest_failed",
}


def _submit_stage_failure_code(result: dict[str, Any]) -> str | None:
    """submit 回执里的阶段 → 失败码；没有阶段判定返回 None（交给文本规则）。"""
    from alphaagent.factor.mining.submit_verdict import submit_stage_of

    stage = submit_stage_of(result)
    return _SUBMIT_STAGE_FAILURE_CODE.get(stage) if stage else None


def _failure_code(name: str, result: dict[str, Any], error: str, verdict: str) -> str | None:
    if not error and verdict not in {"weak", "rejected", "revise_required", "eval_error"}:
        return None
    if name == "submit_factor":
        stage_code = _submit_stage_failure_code(result)
        if stage_code:
            return stage_code
    if verdict == "eval_error":
        return "eval_failed"
    text = error.lower()
    if "timeout" in text:
        return "model_timeout" if "model" in text else "eval_timeout"
    if "corr" in text or "similar" in text or "duplicate" in text:
        return "correlation_duplicate"
    if "sign" in text:
        return "sign_flip"
    if name == "submit_factor":
        if "engine_gate" in text:
            return "backtest_failed"
        return "stage_one_failed" if not result.get("candidate_stored") else "stage_two_failed"
    if name == "eval_on_train_set":
        return "train_threshold"
    if name == "eval_on_val_set":
        return "val_threshold"
    return "tool_error" if error else "metric_threshold"


# ── 结论重建 ──

def _rebuild_conclusion(name: str, result: dict[str, Any], metrics: dict[str, Any], error: str) -> tuple[str, str]:
    """从工具结果中重建 verdict 和 conclusion。

    **这里曾经是 `SchemaMixin._classify` 的逐行副本**（缺陷 MM，docs §70.223）：
    两套实现回答同一个问题，只是没有任何机制保证它们一起改。现在只剩一处
    ——入库路径与重建路径都走 `SchemaMixin._classify`，本函数只做导入转发
    （延迟 import：`schema` 依赖本模块的 `_failure_code` / `_now` / `_safe_float`，
    顶层 import 会成环）。
    """
    from .schema import SchemaMixin

    return SchemaMixin._classify(name, result, metrics, error)


# ── 失效细节提取 ──

def _extract_fail_detail(name: str, result: dict[str, Any], error: str) -> str | None:
    """从工具结果中提取结构化失效细节字符串。

    格式: ``stage_one:min_abs_ic; correlation:max_corr=0.62``；冷门赛道结果直接透传
    ``cold_track:fail_detail=<label>``。
    """
    parts: list[str] = []

    # 冷门赛道 fail_detail（spec §9 R3）：M4 回填后按 data_gap 定向重放
    if result.get("cold_track") and result.get("fail_detail"):
        parts.append(f"cold_track:{result.get('fail_detail')}")

    # delivery_check 中的 stage 失败原因
    dc = result.get("delivery_check")
    if isinstance(dc, dict):
        for stage_key in ("stage_one", "stage_two"):
            stage = dc.get(stage_key)
            if isinstance(stage, dict):
                reasons = stage.get("fail_reasons")
                if isinstance(reasons, list):
                    for r in reasons:
                        parts.append(f"{stage_key}:{r}")

    # similarity 中的相关性信息
    sim = result.get("similarity")
    if isinstance(sim, dict):
        max_corr = sim.get("max_abs_corr")
        if max_corr is not None:
            parts.append(f"correlation:max_corr={max_corr}")

    # engine_gate 失败
    eg = result.get("engine_gate")
    if isinstance(eg, dict) and not eg.get("passed", True):
        parts.append("engine_gate:failed")

    # error 文本
    if error:
        parts.append(f"error:{error[:200]}")

    return "; ".join(parts) if parts else None


# ── FactorMiner 式签名 ──

# 成功模式签名：从结论/表达式特征中提取的模式标记
_SUCCESS_SIGNATURES: dict[str, re.Pattern[str]] = {
    "momentum": re.compile(r"momentum|pctchange|ma_w|ma_dev", re.IGNORECASE),
    "reversal": re.compile(r"reversal|neg_ts", re.IGNORECASE),
    "gap_overnight": re.compile(r"gap|overnight|open_close", re.IGNORECASE),
    "vwap": re.compile(r"vwap", re.IGNORECASE),
    "volume": re.compile(r"volume|amount|turnover", re.IGNORECASE),
    "volatility": re.compile(r"std|var|vol_", re.IGNORECASE),
    "fundamental": re.compile(r"funda_|roe|roa|growth|quality", re.IGNORECASE),
}

# 禁忌方向签名
_FORBIDDEN_SIGNATURES: dict[str, re.Pattern[str]] = {
    "dead_end_low_ic": re.compile(r"IC.*低于.*0\.0[01]", re.IGNORECASE),
    "dead_end_saturation": re.compile(r"饱和|saturat", re.IGNORECASE),
    "correlation_duplicate": re.compile(r"相关.*0\.[5-9]|corr.*dup", re.IGNORECASE),
    "sign_flip": re.compile(r"方向.*不一致|sign.*flip", re.IGNORECASE),
}


def _match_signature(text: str, signatures: dict[str, re.Pattern[str]]) -> str | None:
    """在文本中匹配签名，返回第一个命中的签名 key。"""
    if not text:
        return None
    for key, pattern in signatures.items():
        if pattern.search(text):
            return key
    return None

