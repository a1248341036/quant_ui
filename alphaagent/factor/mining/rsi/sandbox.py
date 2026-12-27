"""RSI 演进用的 Git 沙箱：分支守卫、快照、回滚与精确提交。"""
from __future__ import annotations

import subprocess
from pathlib import Path

from alphaagent.factor.mining.rsi.policy import PolicyViolation, validate_paths

_FORBIDDEN_BRANCHES = {"main", "master", "head"}


class GitSandbox:
    def __init__(self, repo_root):
        self.repo_root = Path(repo_root).resolve()

    def _git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} 失败: {proc.stderr.strip()}")
        return proc.stdout.strip()

    def current_branch(self) -> str:
        return self._git("rev-parse", "--abbrev-ref", "HEAD")

    def ensure_safe_branch(self) -> str:
        branch = self.current_branch()
        if not branch or branch.lower() == "head" or branch in ("HEAD", "(detached)"):
            raise PolicyViolation("拒绝在 detached HEAD 上操作")
        if branch.lower() in _FORBIDDEN_BRANCHES:
            raise PolicyViolation(f"拒绝在保护分支 {branch} 上操作")
        return branch

    def _untracked(self) -> set[str]:
        out = self._git("ls-files", "--others", "--exclude-standard")
        return {line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()}

    def snapshot(self) -> dict:
        return {"head_sha": self._git("rev-parse", "HEAD"), "untracked": self._untracked()}

    def apply_and_guard(self, modified_paths) -> list[str]:
        return validate_paths(modified_paths, repo_root=self.repo_root)

    def revert(self, snap: dict, target_paths=None):
        """恢复 tracked 改动（含删除），只清理本轮新增的 untracked/staged 文件。"""
        self.ensure_safe_branch()
        now_untracked = self._untracked()
        baseline = set(snap.get("untracked", set()))
        new_untracked = now_untracked - baseline
        scope = None
        if target_paths is not None:
            scope = {p.replace("\\", "/") for p in validate_paths(target_paths, self.repo_root)}

        # 本轮新增且已 staged（head 中不存在）的文件：先 reset 出 index 再删除
        staged_new = self._git(
            "diff", "--cached", "--name-only", "--diff-filter=A", snap["head_sha"]
        )
        for rel in [x.strip().replace("\\", "/") for x in staged_new.splitlines() if x.strip()]:
            if scope is not None and rel not in scope:
                continue
            self._git("reset", "-q", "HEAD", "--", rel)
            fp = self.repo_root / rel
            if fp.is_file() or fp.is_symlink():
                fp.unlink()

        # 本轮新增未暂存的 untracked 文件
        for rel in sorted(new_untracked):
            if scope is not None and rel not in scope:
                continue
            fp = self.repo_root / rel
            if fp.is_file():
                fp.unlink()

        # head 中已存在的 tracked 文件：修改/删除统一 checkout 恢复，绝不 git rm
        changed = self._git(
            "diff", "--name-only", "--diff-filter=MDRT", snap["head_sha"]
        )
        for rel in [x.strip().replace("\\", "/") for x in changed.splitlines() if x.strip()]:
            if scope is not None and rel not in scope:
                continue
            self._git("checkout", snap["head_sha"], "--", rel)

    def commit(self, message: str, paths):
        self.ensure_safe_branch()
        safe = validate_paths(paths, repo_root=self.repo_root)
        if not safe:
            raise PolicyViolation("commit 路径列表为空")
        for rel in safe:
            self._git("add", "--", rel)
        self._git("commit", "-m", message, "--", *safe)
        return self._git("rev-parse", "HEAD")
