"""MAP-Elites 行为生态位存档：按 (horizon, cov, risk) 网格每格保留最优因子。"""
from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

_LONG_ARM = ("month", "funda", "expect", "event")


def _num(rec, key):
    v = rec.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _fin(rec, key):
    v = _num(rec, key)
    return v if v is not None and math.isfinite(v) else None


def _eval_error(rec) -> bool:
    err = rec.get("eval_error")
    return err if isinstance(err, bool) else (err is not None and str(err).strip() != "")


def _expr(rec) -> str:
    return next((rec[k] for k in ("expr", "expression") if isinstance(rec.get(k), str)), "")


def _parse(cell):
    if isinstance(cell, str):
        parts = tuple(p for p in cell.split("|") if p)
    elif isinstance(cell, (tuple, list)):
        parts = tuple(str(p) for p in cell)
    else:
        return None
    return parts if len(parts) == 3 else None


def feature_coords(rec: dict) -> tuple[str, str, str]:
    days, arm = _fin(rec, "label_days"), str(rec.get("arm") or "").lower()
    horizon = "20d" if (days is not None and days >= 15) or any(
        t in arm for t in _LONG_ARM) else "5d"
    cov = _fin(rec, "coverage")
    cov_bin = "unk" if cov is None else (
        "low" if cov < 0.65 else "mid" if cov < 0.85 else "high")
    wdec, corr = _fin(rec, "winsor_decay") or 0.0, _fin(rec, "max_prod_corr") or 0.0
    risk = "clean" if wdec <= 0.05 and corr < 0.30 else (
        "mid" if wdec <= 0.15 and corr < 0.40 else "crowded")
    return horizon, cov_bin, risk


def elite_score(rec: dict) -> float:
    if _eval_error(rec):
        return float("-inf")
    icir = _fin(rec, "train_icir")
    if icir is None:
        return float("-inf")
    corr, wdec = _fin(rec, "max_prod_corr") or 0.0, _fin(rec, "winsor_decay") or 0.0
    rho = _fin(rec, "mean_rho") or 0.0
    ready = rec.get("submit_ready") is True or (_num(rec, "submit_ready") or 0.0) > 0
    return (abs(icir) - 0.30 * max(0.0, corr) - 0.35 * min(1.0, max(0.0, wdec))
            + 0.15 * max(-1.0, min(1.0, rho)) + (0.25 if ready else 0.0))


class NicheArchive:
    """按行为生态位保留最优精英；path=None 纯内存，.jsonl 用 JSONL 其余用 JSON。"""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self._cells: dict[str, dict] = {}
        self._counts: dict[str, int] = {}
        self._replaced: dict[str, int] = {}
        self._total_seen = 0
        if self.path is not None and self.path.exists():
            self.load()

    def add(self, rec: dict) -> dict:
        if not isinstance(rec, dict):
            return {"accepted": False, "cell": "", "score": float("-inf"), "replaced": False}
        self._total_seen += 1
        cell, score = "|".join(feature_coords(rec)), elite_score(rec)
        if _eval_error(rec) or not _expr(rec).strip() or not math.isfinite(score):
            return {"accepted": False, "cell": cell, "score": score, "replaced": False}
        self._counts[cell] = self._counts.get(cell, 0) + 1
        old = self._cells.get(cell)
        if old is not None and score <= float(old.get("elite_score", elite_score(old))):
            old["history_count"] = self._counts[cell]
            return {"accepted": False, "cell": cell, "score": score, "replaced": False}
        replaced = old is not None
        if replaced:
            self._replaced[cell] = self._replaced.get(cell, 0) + 1
        stored = dict(rec, cell_id=cell, elite_score=score,
                      history_count=self._counts[cell],
                      replaced_count=self._replaced.get(cell, 0))
        self._cells[cell] = stored
        return {"accepted": True, "cell": cell, "score": score, "replaced": replaced}

    def bulk_add(self, records: list[dict]) -> dict:
        out = {"seen": 0, "accepted": 0, "replaced": 0, "rejected": 0}
        for rec in records or []:
            out["seen"] += 1
            res = self.add(rec)
            if res["accepted"]:
                out["accepted"] += 1
                out["replaced"] += int(res["replaced"])
            else:
                out["rejected"] += 1
        return out

    def elites(self) -> list[dict]:
        return sorted(self._cells.values(),
                      key=lambda r: float(r.get("elite_score", elite_score(r))), reverse=True)

    def sample_parents(self, k: int = 6, *, exploit_ratio: float = 0.5,
                       seed: int | None = None, min_cov: float | None = None) -> list[dict]:
        k = max(0, int(k))
        if k == 0 or not self._cells:
            return []
        rows = self.elites()
        if min_cov is not None:
            eligible = [r for r in rows if _fin(r, "coverage") is None or _fin(r, "coverage") >= float(min_cov)]
            if eligible:
                rows = eligible
        rng = random.Random(seed) if seed is not None else random.Random()
        ratio = max(0.0, min(1.0, float(exploit_ratio)))
        n_exploit = min(len(rows), int(round(k * ratio)))
        if ratio > 0 and n_exploit == 0:
            n_exploit = 1
        picked = list(rows[:n_exploit])
        picked_ids = {id(r) for r in picked}
        remaining = [r for r in rows if id(r) not in picked_ids]
        rng.shuffle(remaining)
        arm_freq = Counter(str(r.get("arm") or "") for r in rows)
        while len(picked) < k and remaining:
            chosen = Counter(str(r.get("arm") or "") for r in picked)
            remaining.sort(key=lambda r: (chosen[str(r.get("arm") or "")],
                                          arm_freq[str(r.get("arm") or "")]))
            picked.append(remaining.pop(0))
        return picked

    def sample_inspirations(self, cell: str | tuple, k: int = 3) -> list[dict]:
        k, target = max(0, int(k)), _parse(cell)
        if target is None or k == 0:
            return []
        buckets: dict[int, list[dict]] = {}
        for key, rec in self._cells.items():
            coords = _parse(key)
            dist = sum(1 for a, b in zip(target, coords) if a != b) if coords else 0
            if dist:
                buckets.setdefault(dist, []).append(rec)
        out: list[dict] = []
        for dist in sorted(buckets):
            out.extend(sorted(buckets[dist], key=lambda r: float(
                r.get("elite_score", elite_score(r))), reverse=True))
            if len(out) >= k:
                break
        return out[:k]

    def summary(self) -> dict:
        arms = Counter(str(r.get("arm") or "unknown") for r in self._cells.values())
        cells = {cell: {"count": int(self._counts.get(cell, rec.get("history_count", 1))),
                        "best_score": float(rec.get("elite_score", elite_score(rec))),
                        "replaced": int(self._replaced.get(
                            cell, rec.get("replaced_count", 0)))}
                 for cell, rec in self._cells.items()}
        return {"n_cells_filled": len(self._cells), "total_seen": self._total_seen,
                "arms": dict(arms), "cells": cells}

    def save(self) -> None:
        if self.path is None:
            return
        meta = {"total_seen": self._total_seen, "cell_counts": dict(self._counts),
                "cell_replaced": dict(self._replaced)}
        rows = self.elites()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.suffix.lower() == ".jsonl":
            lines = [json.dumps({"_meta": meta}, ensure_ascii=False)]
            lines += [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows]
            text = "\n".join(lines) + "\n"
        else:
            text = json.dumps({"meta": meta, "elites": rows}, ensure_ascii=False,
                              sort_keys=True) + "\n"
        self.path.write_text(text, encoding="utf-8")

    def _read_records(self, text):
        if self.path.suffix.lower() == ".jsonl":
            objs = []
            for line in text.splitlines():
                try:
                    obj = json.loads(line.strip()) if line.strip() else None
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    objs.append(obj)
            meta = next((o["_meta"] for o in objs if "_meta" in o), None)
            return meta, [o for o in objs if "_meta" not in o]
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return None, []
        if isinstance(payload, dict):
            return payload.get("meta"), [r for r in payload.get("elites", []) if isinstance(r, dict)]
        if isinstance(payload, list):
            return None, [r for r in payload if isinstance(r, dict)]
        return None, []

    def load(self) -> "NicheArchive":
        self._cells.clear(); self._counts.clear(); self._replaced.clear()
        self._total_seen = 0
        if self.path is None or not self.path.exists():
            return self
        text = self.path.read_text(encoding="utf-8-sig")
        if not text.strip():
            return self
        meta, records = self._read_records(text)
        if isinstance(meta, dict):
            self._total_seen = int(meta.get("total_seen", 0) or 0)
            self._counts = {str(k): int(v) for k, v in (meta.get("cell_counts") or {}).items()}
            self._replaced = {str(k): int(v)
                              for k, v in (meta.get("cell_replaced") or {}).items()}
        for rec in records:
            if _eval_error(rec) or not _expr(rec).strip():
                continue
            cell = str(rec.get("cell_id") or "|".join(feature_coords(rec)))
            stored = dict(rec, cell_id=cell)
            stored.setdefault("elite_score", elite_score(stored))
            self._cells[cell] = stored
            self._counts.setdefault(cell, int(stored.get("history_count", 1) or 1))
            self._replaced.setdefault(cell, int(stored.get("replaced_count", 0) or 0))
        if self._total_seen == 0:
            self._total_seen = sum(self._counts.values())
        return self
