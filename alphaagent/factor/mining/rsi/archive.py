"""RSI 轨迹存档：JSONL 持久化、去重、定向变异与跨臂交叉建议。"""
from __future__ import annotations

import hashlib
import json
import math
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


def _fin(rec: dict, key: str):
    val = _num(rec, key)
    return val if val is not None and math.isfinite(val) else None


def _prep_leg(rec: dict) -> tuple[str, list[str]]:
    """把父因子表达式转为可组合的合法 DSL 腿（仅用合法算子）。"""
    expr = _expr_of(rec).strip()
    if not expr:
        return "", []
    tf: list[str] = []
    ic, icir = _fin(rec, "train_ic"), _fin(rec, "train_icir")
    neg = ic < 0 if ic is not None else (icir is not None and icir < 0)
    if neg:
        expr = f"NEG({expr})"
        tf.append("neg_align")
    cov = _fin(rec, "coverage")
    decay = _fin(rec, "winsor_decay")
    if decay is not None and decay > 0.10:
        expr = f"CS_WINSORIZE({expr}, 0.02, 0.98)"
        tf.append("winsor_high_decay")
    expr = f"CS_ZSCORE({expr})"
    if cov is not None and cov < 0.75:
        expr = f"FILLNA({expr}, 0.0)"
        tf.append("fillna_low_cov")
    return expr, tf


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
        mode = "cross_arm" if cross_arm else "same_arm"
        leg_a, ta = _prep_leg(parent_a)
        leg_b, tb = _prep_leg(parent_b)
        candidates: list[dict] = []
        if leg_a and leg_b:
            from alphaagent.factor.mining.rsi.preflight import preflight_dsl
            for wa, wb in ((0.50, 0.50), (0.65, 0.35), (0.35, 0.65)):
                expr = f"ADD(MULTIPLY({wa:.2f}, {leg_a}), MULTIPLY({wb:.2f}, {leg_b}))"
                if not preflight_dsl(expr)["ok"]:
                    continue
                candidates.append({
                    "name": f"xo_{key_a[:4]}_{key_b[:4]}_{int(wa * 100)}_{int(wb * 100)}",
                    "expr": expr, "parents": [key_a, key_b], "weights": [wa, wb],
                    "transforms_a": ta, "transforms_b": tb, "mode": mode,
                })
        return {
            "parents": [key_a, key_b],
            "mode": mode,
            "cross_arm": cross_arm,
            "skeleton": {"expr_a": _expr_of(parent_a), "expr_b": _expr_of(parent_b), "hint": hint},
            "candidates": candidates,
        }

    def propose_auto_combos(
        self, *, k_legs: int = 5, max_combos: int = 6, max_prod_corr: float = 0.38,
        memory_policy: dict | None = None, min_cov: float | None = None,
        target_label_days: int | None = None,
    ) -> list[dict]:
        rows = [r for r in self.load()
                if not _is_eval_error(r) and _expr_of(r).strip()
                and _fin(r, "train_icir") is not None
                and (_fin(r, "max_prod_corr") is None or _fin(r, "max_prod_corr") <= max_prod_corr)
                and (min_cov is None or _fin(r, "coverage") is None or _fin(r, "coverage") >= float(min_cov))
                and (target_label_days is None or _fin(r, "label_days") is None
                     or int(round(_fin(r, "label_days"))) == int(target_label_days))]
        rows.sort(key=lambda r: _effective_score(r, memory_policy), reverse=True)
        picked, seen, arms = [], set(), set()
        for per_arm in (True, False):
            for r in rows:
                if len(picked) >= k_legs:
                    break
                arm = r.get("arm")
                k = r.get("dedup_key") or dedup_key(_expr_of(r))
                if k in seen or (per_arm and arm and arm in arms):
                    continue
                seen.add(k)
                picked.append((k, r))
                if arm:
                    arms.add(arm)
        legs = []
        for k, r in picked:
            leg, tf = _prep_leg(r)
            if leg:
                legs.append({"key": k, "leg": leg, "tf": tf, "arm": r.get("arm")})
        from alphaagent.factor.mining.rsi.preflight import preflight_dsl
        items: list[dict] = []
        pairs = [(i, j) for i in range(len(legs)) for j in range(i + 1, len(legs))]
        pairs.sort(key=lambda ij: int(not (legs[ij[0]]["arm"] and legs[ij[1]]["arm"]
                                           and legs[ij[0]]["arm"] != legs[ij[1]]["arm"])))
        for i, j in pairs:
            a, b = legs[i], legs[j]
            arms_ij = [a["arm"], b["arm"]]
            mode = "cross_arm" if arms_ij[0] and arms_ij[1] and arms_ij[0] != arms_ij[1] else "same_arm"
            for wa, wb in ((0.50, 0.50), (0.65, 0.35)):
                items.append({
                    "name": f"auto_xo_{a['key'][:4]}_{b['key'][:4]}_{int(wa * 100)}_{int(wb * 100)}",
                    "expr": f"ADD(MULTIPLY({wa:.2f}, {a['leg']}), MULTIPLY({wb:.2f}, {b['leg']}))",
                    "parents": [a["key"], b["key"]], "weights": [wa, wb], "arms": arms_ij,
                    "mode": mode, "transforms": [a["tf"], b["tf"]],
                    "rationale": f"2-leg {mode} blend {wa:.2f}/{wb:.2f}",
                })
        three = []
        for i in range(len(legs)):
            for j in range(i + 1, len(legs)):
                for m in range(j + 1, len(legs)):
                    a, b, c = legs[i], legs[j], legs[m]
                    arms_ijm = [a["arm"], b["arm"], c["arm"]]
                    cross = bool(all(arms_ijm) and len(set(arms_ijm)) > 1)
                    three.append({
                        "name": f"auto_xo3_{a['key'][:4]}_{b['key'][:4]}_{c['key'][:4]}",
                        "expr": f"ADD(ADD(MULTIPLY(0.34, {a['leg']}), MULTIPLY(0.33, {b['leg']})), "
                                f"MULTIPLY(0.33, {c['leg']}))",
                        "parents": [a["key"], b["key"], c["key"]],
                        "weights": [0.34, 0.33, 0.33], "arms": arms_ijm,
                        "mode": "cross_arm" if cross else "same_arm",
                        "transforms": [a["tf"], b["tf"], c["tf"]],
                        "rationale": "3-leg equal-weight blend 0.34/0.33/0.33",
                    })
                    if len(three) >= 2:
                        break
                if len(three) >= 2:
                    break
            if len(three) >= 2:
                break
        ordered = items[:2] + three + items[2:]
        out: list[dict] = []
        seen_expr: set[str] = set()
        limit = max(0, int(max_combos))
        for item in ordered:
            if len(out) >= limit:
                break
            key = dedup_key(item["expr"])
            if key in seen_expr or not preflight_dsl(item["expr"])["ok"]:
                continue
            seen_expr.add(key)
            out.append(item)
        return out
