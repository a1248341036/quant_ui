"""代码身份（code identity）：把「这条读数是哪份代码算出来的」变成一条可读记录。

缺陷 OV / §70.286 的背景：评测台账已经**采集**代码身份（`bench_meta.json` 的
`commit`/`dirty`，`ledger.csv` 的 `commit`/`dirty` 两列），`bench_compare` 的报告头
也把它**印**出来了（`Commit: 4d4b0be`），但「能不能同表比」那套判据
（`compare._config_compare`）**一个键都没读**——它只比
`(research_spec_hash, research_mode)`。于是：

  · 台账 8 条记录横跨 **8 个不同 commit**（其中 3 条 `dirty=True`，代码根本不可复现），
    却全部落在**同一个** `config_hash` 上；只要基线格式修好，它们就会被判成
    「同口径、可以直接比」；
  · 监控 / API 启动的 run（真实语料 284 个 run 目录里 **273 个**）连代码身份都不落，
    scorecard 里那一格恒为空 —— 不是「未知」，是**从来没写过**。

本模块是这一件事的**唯一实现**：写侧（run 启动时落盘）与读侧（比可比性、印报告、
排趋势）都从这里取，避免出现第二份「哪份代码」的判据（纪律 239/304）。

放在 `alphaagent/core/` 而不是 `alphaagent/factor/mining/bench/`：`backend/`（FastAPI
热路径）与 bench 两边都要用，而 `alphaagent.factor.*` 的包 `__init__` 会把
numba/pandas 拖进导入链。**本模块只依赖标准库。**

三态口径（纪律 240/377/368）：
  · `commit` 是字符串 ⇒ 测到了；
  · `commit is None` 且 `source == "unknown"` ⇒ **没测到**（不写 `""`、不写 `"unknown"`
    去冒充一个可比较的取值）；
  · `dirty is True` ⇒ 代码与任何 commit 都不等 ⇒ 这一轴**不可比**，理由是
    `code_dirty`（工作区改动不在版本库里，别人拿不到那份代码）。
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

#: 落盘用的四个键（**形状恒定**：每个 run_meta / scorecard 的 `time_meta` 都写这四个，
#: 未知时写 `None`/`"unknown"`，读侧不用猜键在不在）。
CODE_IDENTITY_KEYS: tuple[str, ...] = ("code_commit", "code_dirty", "code_branch", "code_source")

CODE_SOURCE_GIT = "git"
CODE_SOURCE_UNKNOWN = "unknown"

#: `run_meta.json` / `bench_meta.json` 里可能承载 commit 的键，按优先级排列。
#: `commit`/`dirty`/`branch` 是 `bench_meta.json`（`bench/runner.get_git_info`）的旧名字，
#: 必须继续认——存量 11 份 bench_meta 用的就是它。
_LEGACY_COMMIT_KEYS: tuple[str, ...] = ("code_commit", "commit", "bench_commit", "git_commit")
_LEGACY_DIRTY_KEYS: tuple[str, ...] = ("code_dirty", "dirty", "git_dirty")
_LEGACY_BRANCH_KEYS: tuple[str, ...] = ("code_branch", "branch", "git_branch")

#: 「这一轴不知道」的占位哨兵（与 `bench/compare._IDENTITY_SENTINELS` 同源语义）：
#: 它是「不知道」，不是「等于 'unknown'」这个取值（纪律 240）。
_SENTINELS = frozenset({"-", "--", "unknown", "n/a", "na", "none", "null"})

#: 短哈希与全哈希都算「同一个 commit」的最短前缀（git 默认 abbrev 就是 7 位）。
_MIN_PREFIX = 7

_GIT_TIMEOUT_S = 5.0


def _git(args: list[str], cwd: Path) -> str | None:
    """跑一条 git 命令；任何失败（无 git / 非仓库 / 超时 / 非零退出）⇒ `None`。

    不许把失败吞成空串再往下走——空串会在读侧被当「测到了空值」（纪律 368）。
    """
    try:
        r = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip()


def _clean(raw: Any) -> str | None:
    """身份字面量归一：空白/哨兵/非字符串 ⇒ `None`；否则去空白后返回。"""
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if not text or text.lower() in _SENTINELS:
        return None
    return text


def _clean_dirty(raw: Any) -> bool | None:
    """脏标记归一：只有明确的布尔/`"true"`/`"false"` 才算测到，其余 `None`（未知）。"""
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in {"true", "1", "yes", "dirty"}:
        return True
    if text in {"false", "0", "no", "clean"}:
        return False
    return None


def code_identity(repo_root: str | Path | None = None) -> dict[str, Any]:
    """**现采**代码身份（run 启动时调用；返回的 dict 直接塞进 `run_meta.json`）。

    采不到就如实写 `None` + `"unknown"`，绝不编造。`dirty` 只看 **tracked** 改动：
    未跟踪文件（`testtmp/`、`jieba.cache` 之类）不影响「代码是哪份」。
    """
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    commit = _git(["rev-parse", "HEAD"], root)
    branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    dirty: bool | None = None
    porcelain = _git(["status", "--porcelain"], root)
    if porcelain is not None:
        tracked = [ln for ln in porcelain.splitlines() if ln.strip() and not ln.strip().startswith("??")]
        dirty = bool(tracked)
    return {
        "code_commit": commit,
        "code_dirty": dirty,
        "code_branch": None if branch in (None, "HEAD") else branch,
        "code_source": CODE_SOURCE_GIT if commit else CODE_SOURCE_UNKNOWN,
    }


def code_identity_from_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    """从**已落盘**的 meta（`run_meta.json` / `bench_meta.json` / `time_meta`）读代码身份。

    键形状与 `code_identity()` 一致（四个键恒在），未知写 `None` + `"unknown"`；
    这就是读侧唯一的读法，报告/台账/趋势都调它。
    """
    meta = meta or {}

    def first(keys: tuple[str, ...]) -> Any:
        for k in keys:
            if k in meta and meta.get(k) is not None:
                return meta.get(k)
        return None

    commit = _clean(first(_LEGACY_COMMIT_KEYS))
    dirty = _clean_dirty(first(_LEGACY_DIRTY_KEYS))
    branch = _clean(first(_LEGACY_BRANCH_KEYS))
    source = _clean(meta.get("code_source")) or (CODE_SOURCE_GIT if commit else CODE_SOURCE_UNKNOWN)
    return {
        "code_commit": commit,
        "code_dirty": dirty,
        "code_branch": branch,
        "code_source": source,
    }


def code_axis(meta: dict[str, Any] | None) -> dict[str, Any]:
    """这一侧的代码轴读数：`{"token", "commit", "dirty", "reason"}`。

    `token` 是**可比较**的身份（`None` = 不可比）；`reason` 说明不可比的原因：
      · `code_missing` —— 从未落盘（存量 273/284 个 run 就落在这里）；
      · `code_dirty`   —— 工作区脏，commit 不是那份代码的身份；
      · `code_unknown_dirty` —— 有 commit 但脏标记也没测到（`dirty is None`）。
    """
    ident = code_identity_from_meta(meta)
    commit = ident["code_commit"]
    dirty = ident["code_dirty"]
    if not commit:
        return {"token": None, "commit": None, "dirty": dirty, "reason": "code_missing"}
    if dirty is True:
        return {"token": None, "commit": commit, "dirty": True, "reason": "code_dirty"}
    if dirty is None:
        # 有 commit、却没有脏标记：不能断言「等于某个 commit」——脏改动不可见。
        return {"token": None, "commit": commit, "dirty": None, "reason": "code_unknown_dirty"}
    return {"token": commit, "commit": commit, "dirty": False, "reason": None}


def same_commit(a: str | None, b: str | None) -> bool | None:
    """两个 commit 字面量是不是同一份代码；任一侧未知 ⇒ `None`。

    容忍「短哈希 vs 全哈希」（台账 `ledger.csv` 存 7 位、`bench_meta.json` 存 40 位）：
    短的那个（≥7 位）是另一个的前缀就算同一个 —— 否则每一对 bench 记录都会被判成代码已变。
    """
    if not a or not b:
        return None
    x, y = a.strip().lower(), b.strip().lower()
    if x == y:
        return True
    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
    if len(short) < _MIN_PREFIX:
        # 太短的前缀不构成证据（git 自己也不接受 <4 位，这里取更严的 7 位）。
        return False
    return long_.startswith(short)


def code_break(curr_meta: dict[str, Any] | None, base_meta: dict[str, Any] | None) -> dict[str, Any]:
    """「这两份读数之间代码变过没有」—— 三态，且**永不**单独否决可比性。

    为什么不做成否决条件：代码每天都在动，把它当「口径不同」会让评测表整年清空
    （正是本文档要修的那种「判据太狠 ⇒ 有用状态不可达」）。它正确的用途是**归因标注**：
    `True` 意味着这次的 Δ 里混着代码改动，不能读成「配置旋钮的效应」。

    返回 `{"changed": True/False/None, "curr": code_axis, "base": code_axis, "note"}`。
    """
    c = code_axis(curr_meta)
    b = code_axis(base_meta)
    same = same_commit(c["token"], b["token"])
    if same is None:
        reasons = [r for r in (c["reason"], b["reason"]) if r]
        note = "、".join(dict.fromkeys(reasons)) or "代码身份未测到"
        return {"changed": None, "curr": c, "base": b, "note": note}
    if same:
        return {"changed": False, "curr": c, "base": b, "note": "同一 commit"}
    return {
        "changed": True,
        "curr": c,
        "base": b,
        "note": f"代码已变 {b['commit'][:8]} → {c['commit'][:8]}",
    }


def format_code_note(info: dict[str, Any]) -> str:
    """把 `code_break()` 的结果印成一行人话（报告与趋势表共用）。"""
    changed = info.get("changed")
    if changed is True:
        return f"代码已变 {info['base']['commit'][:8]} → {info['curr']['commit'][:8]}（Δ 含代码改动，不是纯配置效应）"
    if changed is False:
        return f"代码未变（{info['curr']['commit'][:8]}）"
    return f"代码身份不可比（{info.get('note') or '未测到'}）"
