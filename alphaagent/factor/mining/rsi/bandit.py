"""多臂老虎机调度（UCB1），避免低频预期/股东/基本面字段被 5d IC 硬筛。"""
from __future__ import annotations

import json
import math
from pathlib import Path

DEFAULT_ARMS = (
    {
        "name": "tech_pv_weekly",
        "mode": "technical_weekly",
        "label_days": 5,
        "focus": "量价/微观结构",
    },
    {
        "name": "tech_flow_weekly",
        "mode": "technical_weekly",
        "label_days": 5,
        "focus": "资金流/换手",
    },
    {
        "name": "funda_quality_monthly",
        "mode": "fundamental",
        "label_days": 20,
        "focus": "财务质量/应计",
    },
    {
        "name": "expect_analyst_monthly",
        "mode": "technical_monthly",
        "label_days": 20,
        "focus": "分析师预期/修正",
    },
    {
        "name": "event_holder_monthly",
        "mode": "technical_monthly",
        "label_days": 20,
        "focus": "股东户数/解禁/大宗",
    },
)

_HORIZON_ALIASES = {
    "20d": "20d",
    "monthly": "20d",
    "month": "20d",
    "5d": "5d",
    "weekly": "5d",
    "week": "5d",
}


def _norm_horizon(value) -> str | None:
    if not isinstance(value, str):
        return None
    key = value.strip().lower()
    if not key:
        return None
    return _HORIZON_ALIASES.get(key, value.strip())


def route_field_horizon(field: str, field_horizon_map: dict | None = None) -> str | None:
    """按字段名路由持有周期：精确匹配优先，否则最长前缀匹配（去掉尾部 *）。"""
    if not field or not isinstance(field_horizon_map, dict):
        return None
    if field in field_horizon_map:
        return _norm_horizon(field_horizon_map[field])
    best_prefix = None
    best_value = None
    for raw_key, raw_value in field_horizon_map.items():
        if not isinstance(raw_key, str):
            continue
        prefix = raw_key[:-1] if raw_key.endswith("*") else raw_key
        if not prefix or not field.startswith(prefix):
            continue
        if best_prefix is None or len(prefix) > len(best_prefix):
            best_prefix = prefix
            best_value = raw_value
    return _norm_horizon(best_value)


def _empty_stat() -> dict:
    return {"count": 0, "sum_reward": 0.0, "mean_reward": 0.0, "last_reward": None}


class ArmBandit:
    """UCB1 多臂老虎机，状态可 JSON 持久化。"""

    def __init__(self, arms=None, *, explore_c: float = 1.0, arm_priors: dict | None = None):
        source = list(arms) if arms is not None else [dict(a) for a in DEFAULT_ARMS]
        self.arms: list[dict] = [dict(a) for a in source]
        self.explore_c = float(explore_c)
        self.arm_priors: dict[str, float] = {}
        for key, val in dict(arm_priors or {}).items():
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                self.arm_priors[str(key)] = float(val)
        self.stats: dict[str, dict] = {a["name"]: _empty_stat() for a in self.arms}

    def select(self) -> dict:
        cold: list[dict] = []
        for arm in self.arms:
            if self.stats[arm["name"]]["count"] == 0:
                cold.append(arm)
        if cold:
            best = cold[0]
            best_prior = self.arm_priors.get(best["name"], 0.0)
            for arm in cold[1:]:
                prior = self.arm_priors.get(arm["name"], 0.0)
                if prior > best_prior:
                    best, best_prior = arm, prior
            return best
        means = [self.stats[arm["name"]]["mean_reward"] for arm in self.arms]
        avg = sum(means) / len(means)
        scale = math.sqrt(sum((m - avg) ** 2 for m in means) / len(means))
        if scale <= 0.0:
            scale = 1.0
        total = sum(s["count"] for s in self.stats.values())
        best = None
        best_value = float("-inf")
        for arm in self.arms:
            stat = self.stats[arm["name"]]
            value = stat["mean_reward"] + self.explore_c * scale * math.sqrt(
                math.log(total + 1) / stat["count"]
            )
            if value > best_value:
                best_value = value
                best = arm
        return best

    def update(self, arm_name: str, reward: float) -> dict:
        if arm_name not in self.stats:
            raise KeyError(f"unknown arm: {arm_name}")
        stat = self.stats[arm_name]
        value = float(reward)
        stat["count"] += 1
        stat["sum_reward"] += value
        stat["mean_reward"] = stat["sum_reward"] / stat["count"]
        stat["last_reward"] = value
        return dict(stat)

    def summary(self) -> list[dict]:
        rows: list[dict] = []
        for arm in self.arms:
            row = dict(arm)
            row.update(self.stats[arm["name"]])
            row["prior"] = self.arm_priors.get(arm["name"], 0.0)
            rows.append(row)
        return rows

    def save(self, path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arms": self.arms,
            "explore_c": self.explore_c,
            "stats": self.stats,
            "arm_priors": self.arm_priors,
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        path,
        arms=None,
        explore_c: float | None = None,
        *,
        arm_priors: dict | None = None,
    ) -> "ArmBandit":
        source = Path(path)
        if not source.exists():
            return cls(
                arms=arms,
                explore_c=1.0 if explore_c is None else explore_c,
                arm_priors=arm_priors,
            )
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        stored_arms = payload.get("arms")
        stored_priors = payload.get("arm_priors") or {}
        if not isinstance(stored_priors, dict) or not stored_priors:
            stored_priors = arm_priors or {}
        bandit = cls(
            arms=arms if arms is not None else stored_arms,
            explore_c=explore_c if explore_c is not None else payload.get("explore_c", 1.0),
            arm_priors=stored_priors,
        )
        stored_stats = payload.get("stats") or {}
        for name, stat in stored_stats.items():
            if name in bandit.stats and isinstance(stat, dict):
                bandit.stats[name] = {
                    "count": int(stat.get("count", 0)),
                    "sum_reward": float(stat.get("sum_reward", 0.0)),
                    "mean_reward": float(stat.get("mean_reward", 0.0)),
                    "last_reward": stat.get("last_reward"),
                }
        return bandit
