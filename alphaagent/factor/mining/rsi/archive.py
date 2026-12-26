"""RSI 轨迹存档：JSONL 持久化、去重、定向变异与跨臂交叉建议。"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

_WS_RE = re.compile(r"\s+")


def dedup_key(expr: str) -> str:
    """表达式归一（去空白、小写）后取 sha256 前 16 位。"""
    norm = _WS_RE.sub("", str(expr or "")).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _expr_of(rec: dict) -> str:
    for key in ("expr", "expression"):
        if isinstance(rec.get(key), str):
            return rec[key]
    return ""


_REAL_KEYS = ("winsor_decay", "mean_rho", "eval_error", "submit_ready")
def _has_real(rec: dict) -> bool:
    return any(k in rec for k in _REAL_KEYS)
def _is_eval_error(rec: dict) -> bool:
    err = rec.get("eval_error")
    if isinstance(err, bool):
        return err
    if err is not None and str(err).strip():
        return True
    joined = " ".join(_as_fails(rec)).lower()
    return any(t in joined for t in ("error", "exception", "parse"))
def _risk_score(rec: dict, corr_weight: float) -> float:
    fs, icir = _num(rec, "fitness_score"), _num(rec, "train_icir")
    if fs is None and icir is None:
        return float("-inf")
    score = fs if fs is not None else abs(icir)
    corr, decay, rho = _num(rec, "max_prod_corr"), _num(rec, "winsor_decay"), _num(rec, "mean_rho")
    if corr is not None:
        score -= corr_weight * max(0.0, corr)
    if decay is not None:
        score -= 0.35 * max(0.0, min(1.0, decay))
    if rho is not None:
        score += 0.15 * max(-1.0, min(1.0, rho)) - 0.15 * max(0.0, 0.1 - rho)
    if rec.get("submit_ready") is True or (_num(rec, "submit_ready") or 0.0) > 0:
        score += 0.25
    return score
def _rank_value(rec: dict) -> float:
    if _has_real(rec):
        return float("-inf") if _is_eval_error(rec) else _risk_score(rec, 0.30)
    for key in ("fitness_score", "train_icir"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return float("-inf")
def _effective_score(rec: dict, memory_policy: dict | None) -> float:
    real = _has_real(rec)
    if real and _is_eval_error(rec):
        return float("-inf")
    base = _risk_score(rec, 0.0) if real else _rank_value(rec)
    corr = _num(rec, "max_prod_corr")
    if not memory_policy or base == float("-inf"):
        return base - 0.30 * max(0.0, corr) if real and corr is not None else base
    penalty = _num(memory_policy, "crowd_corr_penalty") if isinstance(memory_policy, dict) else None
    if corr is not None:
        if penalty is not None:
            return base - penalty * max(0.0, corr)
        if real:
            return base - 0.30 * max(0.0, corr)
    return base


def _as_fails(rec: dict) -> list[str]:
    fails = rec.get("fails") or []
    if isinstance(fails, str):
        fails = [fails]
    return [str(f) for f in fails]


def _num(rec: dict, key: str):
    val = rec.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


class TrajectoryArchive:
    """RSI JSONL 轨迹存档（UTF-8 无 BOM）。"""

    def __init__(self, path):
        self.path = Path(path)

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        rows: list[dict] = []
        text = self.path.read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                rows.append(rec)
        return rows

    def append(
        self,
        record: dict,
        *,
        allow_dup: bool = False,
        memory_policy: dict | None = None,
    ) -> dict:
        rec = dict(record)
        key = dedup_key(_expr_of(rec))
        rec.setdefault("dedup_key", key)
        rec.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if isinstance(memory_policy, dict) and memory_policy.get("dedup_strict") is False:
            allow_dup = True
        if not allow_dup and any(r.get("dedup_key") == key for r in self.load()):
            return {"skipped": True, "dedup_key": key, "reason": "duplicate"}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        return rec

    def top_k(
        self,
        k: int = 5,
        *,
        arm: str | None = None,
        memory_policy: dict | None = None,
    ) -> list[dict]:
        rows = [r for r in self.load() if arm is None or r.get("arm") == arm]
        if isinstance(memory_policy, dict):
            min_conf = _num(memory_policy, "min_confidence")
            if min_conf is not None:
                rows = [
                    r for r in rows
                    if _num(r, "confidence") is None or _num(r, "confidence") >= min_conf
                ]
        if memory_policy is None:
            rows.sort(key=_rank_value, reverse=True)
        else:
            rows.sort(key=lambda r: _effective_score(r, memory_policy), reverse=True)
        return rows[: max(0, int(k))]

    def propose_mutation(self, parent: dict) -> dict:
        fails = _as_fails(parent)
        joined = " ".join(fails).lower()
        actions: list[dict] = []
        if _is_eval_error(parent) or "parse" in joined or "syntax" in joined:
            actions.append({
                "reason": "eval_error",
                "action": "先过 preflight_dsl 修复语法/括号/算子签名，再重跑评估",
            })
        corr = _num(parent, "max_prod_corr")
        if corr is not None and corr >= 0.40 or "prod_corr" in joined:
            actions.append({
                "reason": "prod_corr_threshold",
                "action": "去拥挤腿或换独立数据面，降低与正式库相关性",
            })
        rho = _num(parent, "mean_rho")
        if rho is not None and rho < 0.1 or "mean_rho" in joined:
            actions.append({
                "reason": "low_mean_rho",
                "action": "行业内 zscore 或引入偏度/左尾腿提升区分度",
            })
        decay = _num(parent, "winsor_decay")
        if decay is not None and decay > 0.3 or "winsor_decay" in joined:
            actions.append({
                "reason": "high_winsor_decay",
                "action": "对腿部做秩化或 winsorize 抑制极值衰减",
            })
        ic = _num(parent, "train_ic")
        if ic is not None and abs(ic) < 0.01 or "train_ic" in joined:
            actions.append({
                "reason": "low_train_ic",
                "action": "换臂或切换持有周期（如 20d 低频臂）",
            })
        if not actions:
            actions.append({"reason": "generic", "action": "围绕父因子做小步参数/窗口变异"})
        return {
            "parent": parent.get("dedup_key") or dedup_key(_expr_of(parent)),
            "arm": parent.get("arm"),
            "fails": fails,
            "actions": actions,
            "suggested": [a["action"] for a in actions],
        }

    def propose_crossover(
        self,
        parent_a: dict,
        parent_b: dict,
        *,
        memory_policy: dict | None = None,
    ) -> dict | None:
        key_a = parent_a.get("dedup_key") or dedup_key(_expr_of(parent_a))
        key_b = parent_b.get("dedup_key") or dedup_key(_expr_of(parent_b))
        if key_a == key_b:
            return None
        arm_a = parent_a.get("arm")
        arm_b = parent_b.get("arm")
        cross_arm = bool(arm_a and arm_b and arm_a != arm_b)
        prefer_cross_arm = bool(
            isinstance(memory_policy, dict) and memory_policy.get("prefer_cross_arm")
        )
        if prefer_cross_arm and cross_arm:
            hint = "跨族融合两父因子独立腿"
        elif cross_arm:
            hint = "跨族融合两父因子独立腿"
        else:
            hint = "同臂重组两父因子腿并去冗余"
        return {
            "parents": [key_a, key_b],
            "mode": "cross_arm" if cross_arm else "same_arm",
            "cross_arm": cross_arm,
            "skeleton": {
                "expr_a": _expr_of(parent_a),
                "expr_b": _expr_of(parent_b),
                "hint": hint,
            },
        }
