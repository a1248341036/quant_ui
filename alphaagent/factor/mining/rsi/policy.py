"""RSI 进化路径与可见时间窗策略（唯一真源，禁止散落硬编码）。"""
from __future__ import annotations

import datetime as _dt
import os
import re
from pathlib import Path

EVOLVABLE_PREFIXES = (
    "alphaagent/factor/mining/prompt/modules/",
    "alphaagent/factor/mining/rotation/",
    "alphaagent/factor/mining/memory/",
    "alphaagent/factor/mining/rsi/",
)
FROZEN_PREFIXES = (
    "alphaagent/factor/evaluation/",
    "alphaagent/factor/metrics/",
)
FROZEN_FILES = (
    "alphaagent/factor/mining/delivery/delivery_criteria.py",
    "alphaagent/factor/mining/delivery_criteria.py",
    "alphaagent/factor/stacking/significance.py",
    "alphaagent/factor/stacking/pbo.py",
    "alphaagent/factor/mining/research_spec.py",
)
META_EVOLVABLE_GENOME_PREFIX = "alphaagent/factor/mining/rsi/genome/"
META_EVOLVABLE_CODE_FILES = (
    "alphaagent/factor/mining/rsi/reducer.py",
    "alphaagent/factor/mining/rsi/bandit.py",
    "alphaagent/factor/mining/rsi/archive.py",
)
VISIBLE_END_MAX = "2024-12-31"
_DATE_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}"
    r"(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)


class PolicyViolation(ValueError):
    """路径/时间窗越界违规。"""


def normalize_relpath(path, repo_root=None) -> str:
    """归一为仓库内正斜杠相对路径；拒绝 `..` 穿越与越界绝对路径。"""
    raw = str(path or "").strip()
    if not raw:
        raise PolicyViolation("空路径不允许")
    raw = raw.replace("\\", "/")
    if ".." in raw.split("/"):
        raise PolicyViolation(f"路径含 .. 穿越: {path}")
    if repo_root is not None:
        root = Path(os.path.abspath(str(repo_root))).resolve()
        candidate = Path(raw)
        full = (
            candidate.resolve()
            if candidate.is_absolute()
            else (root / candidate).resolve()
        )
        try:
            rel = full.relative_to(root)
        except ValueError as exc:
            # Windows 路径大小写不敏感，Path.relative_to 在某些版本下按字面比较
            try:
                root_norm = os.path.normcase(str(root))
                full_norm = os.path.normcase(str(full))
                if os.path.commonpath([root_norm, full_norm]) != root_norm:
                    raise ValueError
                rel = Path(os.path.relpath(str(full), str(root)))
            except (ValueError, OSError):
                raise PolicyViolation(f"路径越出仓库根目录: {path}") from exc
        rel_str = rel.as_posix()
    else:
        parts = [p for p in raw.split("/") if p not in ("", ".")]
        if ".." in parts:
            raise PolicyViolation(f"路径含 .. 穿越: {path}")
        rel_str = "/".join(parts)
    if not rel_str or rel_str == ".":
        raise PolicyViolation(f"非法路径: {path}")
    if ".." in rel_str.split("/"):
        raise PolicyViolation(f"路径含 .. 穿越: {path}")
    return rel_str


def _normalize_any(path) -> str:
    raw = str(path or "").strip().replace("\\", "/")
    if os.path.isabs(raw):
        # 绝对路径不在 repo_root 已知时按剥盘符/前导斜杠处理，仍检查 .. 穿越
        raw = raw.split(":", 1)[-1].lstrip("/")
    return normalize_relpath(raw, None)


def is_frozen(path) -> bool:
    key = _normalize_any(path).lower()
    if any(key == f.lower() for f in FROZEN_FILES):
        return True
    return any(key.startswith(p.lower()) for p in FROZEN_PREFIXES)


def is_evolvable(path) -> bool:
    if is_frozen(path):
        return False
    key = _normalize_any(path).lower()
    return any(key.startswith(p.lower()) for p in EVOLVABLE_PREFIXES)


def is_meta_evolvable(path, mode: str = "genome") -> bool:
    if is_frozen(path):
        return False
    key = _normalize_any(path).lower()
    genome_ok = key.startswith(META_EVOLVABLE_GENOME_PREFIX.lower())
    code_ok = key in {f.lower() for f in META_EVOLVABLE_CODE_FILES}
    if mode == "genome":
        return genome_ok
    if mode == "code":
        return code_ok
    if mode == "auto":
        return genome_ok or code_ok
    raise ValueError(f"未知 meta 进化模式: {mode!r}")


def validate_paths(paths, repo_root=None) -> list[str]:
    """校验全部路径落在可进化前缀内且非冻结；任一违规抛 PolicyViolation。"""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    out: list[str] = []
    for p in paths:
        rel = normalize_relpath(p, repo_root)
        if is_frozen(rel):
            raise PolicyViolation(f"禁止修改冻结路径: {rel}")
        if not is_evolvable(rel):
            raise PolicyViolation(f"路径不在可进化前缀内: {rel}")
        out.append(rel)
    return out


def assert_visible_window(eval_end) -> str:
    """评估截止日必须可解析且不晚于 VISIBLE_END_MAX。"""
    if eval_end is None:
        raise PolicyViolation("eval_end 不能为空")
    if isinstance(eval_end, _dt.datetime):
        date = eval_end.date()
    elif isinstance(eval_end, _dt.date):
        date = eval_end
    else:
        text = str(eval_end).strip()
        if not text:
            raise PolicyViolation("eval_end 不能为空")
        if not _DATE_RE.fullmatch(text):
            raise PolicyViolation(f"eval_end 非法日期: {eval_end!r}")
        try:
            date = _dt.date.fromisoformat(text[:10])
        except (ValueError, TypeError) as exc:
            raise PolicyViolation(f"eval_end 非法日期: {eval_end!r}") from exc
    limit = _dt.date.fromisoformat(VISIBLE_END_MAX)
    if date > limit:
        raise PolicyViolation(f"eval_end={date.isoformat()} 晚于可见窗上界 {VISIBLE_END_MAX}")
    return date.isoformat()
