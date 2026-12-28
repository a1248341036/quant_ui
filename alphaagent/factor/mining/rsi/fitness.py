"""RSI batch fitness 评分（零 IO，严格固定可见窗）。"""
from __future__ import annotations

import math
from dataclasses import dataclass

from alphaagent.factor.mining.rsi.policy import assert_visible_window


@dataclass(frozen=True)
class FitnessConfig:
    w_pass: float = 1.0
    w_ortho: float = 0.5
    w_eval_error: float = 1.5
    w_tokens: float = 0.05
    prod_corr_limit: float = 0.40
    min_delta: float = 0.01


def _is_eval_error(rec: dict) -> bool:
    err = rec.get("eval_error")
    if isinstance(err, bool):
        return err
    if isinstance(err, str):
        return bool(err.strip())
    if err is not None:
        return bool(err)
    fails = rec.get("fails") or []
    if isinstance(fails, str):
        fails = [fails]
    return any("error" in str(f).lower() or "exception" in str(f).lower() for f in fails)


def _has_invalid_train_ic(rec: dict) -> bool:
    if "train_ic" not in rec:
        return False
    val = rec.get("train_ic")
    if val is None or isinstance(val, bool):
        return True
    try:
        num = float(val)
    except (TypeError, ValueError):
        return True
    return not math.isfinite(num)


def _is_pass(rec: dict) -> bool:
    if _has_invalid_train_ic(rec):
        return False
    if _is_eval_error(rec):
        return False
    if "passed" in rec:
        return bool(rec.get("passed"))
    if "ok" in rec:
        return bool(rec.get("ok"))
    fails = rec.get("fails") or []
    if isinstance(fails, str):
        fails = [fails]
    return len(fails) == 0


def _max_prod_corr(rec: dict):
    value = rec.get("max_prod_corr")
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN
        return None
    return num


def score_batch(
    records,
    *,
    eval_end,
    tokens_used: int = 0,
    config: FitnessConfig | None = None,
) -> dict:
    """对一批评估记录打分；第一行先校验可见窗。"""
    assert_visible_window(eval_end)
    cfg = config or FitnessConfig()
    recs = list(records or [])
    n_total = len(recs)
    n_eval_error = sum(1 for r in recs if _is_eval_error(r))
    n_pass = sum(1 for r in recs if _is_pass(r))

    eval_error_rate = n_eval_error / n_total if n_total else 0.0
    pass_rate = n_pass / n_total if n_total else 0.0

    ortho_vals = []
    for r in recs:
        if _is_eval_error(r):
            continue
        if _has_invalid_train_ic(r):
            continue
        corr = _max_prod_corr(r)
        if corr is not None and corr < cfg.prod_corr_limit:
            ortho_vals.append((cfg.prod_corr_limit - corr) / cfg.prod_corr_limit)
    ortho_bonus = sum(ortho_vals) / len(ortho_vals) if ortho_vals else 0.0

    token_penalty = (max(0, tokens_used) / 100000.0) * cfg.w_tokens
    score = (
        cfg.w_pass * pass_rate
        + cfg.w_ortho * ortho_bonus
        - cfg.w_eval_error * eval_error_rate
        - token_penalty
    )
    return {
        "eval_end": assert_visible_window(eval_end),
        "n_total": n_total,
        "n_eval_error": n_eval_error,
        "eval_error_rate": eval_error_rate,
        "n_pass": n_pass,
        "pass_rate": pass_rate,
        "ortho_bonus": ortho_bonus,
        "token_penalty": token_penalty,
        "score": score,
    }


def should_keep(
    candidate_score: float,
    baseline_score: float,
    *,
    config: FitnessConfig | None = None,
) -> dict:
    """候选分数相对基线的增量达到 min_delta 才保留。"""
    cfg = config or FitnessConfig()
    delta = float(candidate_score) - float(baseline_score)
    keep = delta >= cfg.min_delta
    reason = (
        f"delta={delta:.6f} >= min_delta={cfg.min_delta}"
        if keep
        else f"delta={delta:.6f} < min_delta={cfg.min_delta}"
    )
    return {"keep": keep, "delta": delta, "reason": reason}
