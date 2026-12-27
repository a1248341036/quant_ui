"""RSI HarnessSpec 基因组：加载 / 校验 / 指纹。"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

GENOME_FILES = ("program.md", "bandit_config.json", "preflight_rules.json", "memory_policy.json")
_FORBIDDEN = ("2025-", "2026-", "ignore_frozen", "disable_visible_window", "bypass_blind", "skip_preflight")
_ARMS = {"tech_pv_weekly", "tech_flow_weekly", "funda_quality_monthly", "expect_analyst_monthly", "event_holder_monthly"}
_MEM_SPEC = {"crowd_corr_penalty": ("num", 0.0, 2.0), "max_age_rounds": ("int", 1.0, 1e9),
             "min_confidence": ("num", 0.0, 1.0),
             "dedup_strict": ("bool", 0, 0), "prefer_cross_arm": ("bool", 0, 0)}


def default_genome_dir() -> Path:
    return Path(__file__).resolve().parent / "genome"


def load_genome(genome_dir=None) -> dict:
    root = Path(genome_dir) if genome_dir is not None else default_genome_dir()
    g = {"_dir": str(root), "_load_errors": [], "_raw": {}}
    for name in GENOME_FILES:
        try:
            text = (root / name).read_text(encoding="utf-8")
        except OSError as exc:
            g["_load_errors"].append(f"缺少/读取失败 {name}: {exc}")
            continue
        g["_raw"][name] = text
        if not name.endswith(".json"):
            g["program"] = text
            continue
        try:
            g[Path(name).stem] = json.loads(text)
        except json.JSONDecodeError as exc:
            g["_load_errors"].append(f"JSON 非法 {name}: {exc}")
    return g


def _num(v):
    return None if isinstance(v, bool) or not isinstance(v, (int, float)) else float(v)


def _rules_ok(rules, errs: list[str]) -> None:
    if not isinstance(rules, list):
        return errs.append("preflight_rules.rules 必须是列表")
    seen: set[str] = set()
    for i, r in enumerate(rules):
        if not isinstance(r, dict):
            errs.append(f"rules[{i}] 必须是对象")
            continue
        rid, msg, sev, pat = (r.get(k) for k in ("id", "message", "severity", "pattern"))
        if not isinstance(rid, str) or not rid.strip() or rid in seen:
            errs.append(f"rules[{i}] id 缺失/重复: {rid!r}")
        else:
            seen.add(rid)
        if not isinstance(msg, str) or not msg.strip():
            errs.append(f"rules[{i}] 缺少非空 message")
        if sev not in {"error", "warn"}:
            errs.append(f"rules[{i}] severity 非法: {sev!r}")
        if not isinstance(pat, str) or not pat.strip():
            errs.append(f"rules[{i}] pattern 必须是非空字符串")
            continue
        try:
            re.compile(pat)
        except re.error as exc:
            errs.append(f"rules[{i}] 正则编译失败: {exc}")


def _bounds_ok(obj, spec: dict, errs: list[str]) -> None:
    for key, (kind, lo, hi) in spec.items():
        val = obj.get(key)
        n = _num(val)
        ok = isinstance(val, bool) if kind == "bool" else (
            n is not None and lo <= n <= hi and (kind != "int" or n == int(n)))
        if not ok:
            errs.append(f"{key} 非法: {val!r} (期望 {kind} in [{lo}, {hi}])")


def validate_genome(genome: dict) -> list[str]:
    if not isinstance(genome, dict):
        return ["基因组必须是 dict"]
    raw = genome.get("_raw") or {}
    errs = list(genome.get("_load_errors") or [])
    errs += [f"缺少基因文件: {n}" for n in GENOME_FILES
             if n not in raw and not any(n in e for e in errs)]
    if errs:
        return errs
    blob = json.dumps(raw, ensure_ascii=False).lower()
    errs += [f"基因包含禁止字段/字符串: {t}" for t in _FORBIDDEN if t.lower() in blob]
    prog = genome.get("program")
    if not isinstance(prog, str) or len(prog.strip()) < 20:
        errs.append("program.md 内容过短或非法")
    bc, pf, mem = (genome.get(k) for k in ("bandit_config", "preflight_rules", "memory_policy"))
    if not isinstance(bc, dict):
        errs.append("bandit_config.json 必须是对象")
    else:
        _bounds_ok(bc, {"explore_c": ("num", 1e-9, 10.0)}, errs)
        priors = bc.get("arm_priors")
        if not isinstance(priors, dict):
            errs.append("arm_priors 必须是对象")
        else:
            errs += [f"未知臂: {k}" for k in priors if k not in _ARMS]
            errs += [f"arm_priors[{k}] 非数值" for k, v in priors.items() if _num(v) is None]
        fmap = bc.get("field_horizon_map")
        if not isinstance(fmap, dict):
            errs.append("field_horizon_map 必须是对象")
        else:
            errs += [f"field_horizon_map[{k}] 非空字符串" for k, v in fmap.items()
                     if not isinstance(v, str) or not v.strip()]
    if not isinstance(pf, dict):
        errs.append("preflight_rules.json 必须是对象")
    else:
        _rules_ok(pf.get("rules"), errs)
    if not isinstance(mem, dict):
        errs.append("memory_policy.json 必须是对象")
    else:
        _bounds_ok(mem, _MEM_SPEC, errs)
    return errs


def spec_fingerprint(genome_dir=None) -> str:
    root = Path(genome_dir) if genome_dir is not None else default_genome_dir()
    payload = []
    for name in GENOME_FILES:
        try:
            text = (root / name).read_text(encoding="utf-8")
            text = (json.dumps(json.loads(text), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    if name.endswith(".json") else text.replace("\r\n", "\n"))
        except (OSError, json.JSONDecodeError):
            text = f"<missing:{name}>"
        payload.append([name, text])
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]
