# -*- coding: utf-8 -*-
"""项目磁盘占用体检：按「真实占用」口径统计，junction/symlink 不重复计数。

为什么需要单独一个脚本
----------------------
本仓库的多 agent 惯例是给额外 worktree 挂 junction 共享 ``data/quant_dataset``、
``artifacts/panel``、``static/node_modules``、``logs/factor_mining/ui``。这样确实省空间，
但任何普通递归（资源管理器属性、``Get-ChildItem -Recurse``、``os.walk``、``du``）都会
**跟着 junction 走进去把同一份数据算第二遍**：

    2026-12-12 实测：直接递归得 289.43 GB，跳过 reparse point 后真实只有 164.85 GB，
    差额 124.6 GB 全部来自 worktree 里指向主工作区的 junction。

判据：Windows reparse tag ``IO_REPARSE_TAG_MOUNT_POINT (0xA0000003)``（junction）
与 ``IO_REPARSE_TAG_SYMLINK (0xA000000C)``（符号链接），Python 3.12 另有
``os.path.isjunction``。

用法
----
    python scripts/disk_report.py                       # 顶层真实占用 + junction 清单
    python scripts/disk_report.py --path data --depth 2  # 下钻某目录两层
    python scripts/disk_report.py --min-mb 200
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUNCTION_TAGS = (0xA0000003, 0xA000000C)

SKIP_NAMES = {".venv", "node_modules", ".git"}   # 默认仍统计，但 --fast 时跳过


def _is_link_dir(entry: os.DirEntry) -> str | None:
    """是 junction/符号链接则返回目标，否则 None。"""
    try:
        st = entry.stat(follow_symlinks=False)
    except OSError:
        return None
    if getattr(st, "st_reparse_tag", 0) in JUNCTION_TAGS or entry.is_symlink():
        try:
            return os.readlink(entry.path)
        except OSError:
            return "?"
    return None


def walk_real(p: Path, links: list[tuple[str, str]], fast: bool = False) -> tuple[int, int]:
    """真实占用（跳过 junction 内部），并把遇到的链接记进 links。"""
    total = files = 0
    stack = [str(p)]
    while stack:
        cur = stack.pop()
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    if e.is_dir(follow_symlinks=False):
                        tgt = _is_link_dir(e)
                        if tgt is not None:
                            links.append((e.path, tgt))
                            continue
                        if fast and e.name in SKIP_NAMES:
                            continue
                        stack.append(e.path)
                    else:
                        total += e.stat(follow_symlinks=False).st_size
                        files += 1
                except OSError:
                    continue
    return total, files


def report(base: Path, depth: int, min_mb: float, links: list[tuple[str, str]], fast: bool) -> int:
    total, files = walk_real(base, links, fast)
    rows: list[tuple[int, int, Path]] = []
    for e in sorted(os.scandir(base), key=lambda x: x.name):
        try:
            if e.is_dir(follow_symlinks=False):
                tgt = _is_link_dir(e)
                if tgt is not None:
                    links.append((e.path, tgt))
                    continue
                sub_links: list[tuple[str, str]] = []
                t, n = walk_real(Path(e.path), sub_links, fast)
                links.extend(sub_links)
            else:
                t, n = e.stat(follow_symlinks=False).st_size, 1
        except OSError:
            continue
        if t / 1024 ** 2 >= min_mb:
            rows.append((t, n, Path(e.path)))
            rows.sort(reverse=True)
    print(f"\n{base}  真实占用 {total / 1024 ** 3:.2f} GB / {files} files")
    for t, n, p in rows:
        print(f"  {t / 1024 ** 3:8.2f} GB {n:8d}  {p.name}")
        if depth > 1:
            sub_links2: list[tuple[str, str]] = []
            sub, sn = walk_real(p, sub_links2, fast)
            inner: list[tuple[int, int, Path]] = []
            try:
                for e2 in os.scandir(p):
                    if e2.is_dir(follow_symlinks=False):
                        if _is_link_dir(e2):
                            continue
                        t2, n2 = walk_real(Path(e2.path), sub_links2, fast)
                    else:
                        t2, n2 = e2.stat(follow_symlinks=False).st_size, 1
                    if t2 / 1024 ** 2 >= min_mb:
                        inner.append((t2, n2, Path(e2.path)))
            except OSError:
                pass
            for t2, n2, p2 in sorted(inner, reverse=True)[:15]:
                print(f"      {t2 / 1024 ** 3:8.2f} GB {n2:8d}  {p2.name}")
            links.extend(sub_links2)
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=".", help="相对仓库根的目录（默认整仓）")
    ap.add_argument("--depth", type=int, default=1, help="下钻层数（默认 1）")
    ap.add_argument("--min-mb", type=float, default=50, help="只列超过该体积的项（默认 50MB）")
    ap.add_argument("--fast", action="store_true", help="跳过 .venv/node_modules/.git 内部")
    ap.add_argument("--list-links", action="store_true", default=True, help="列出 junction（默认开）")
    args = ap.parse_args()

    base = (ROOT / args.path).resolve()
    if not base.is_dir():
        print(f"目录不存在: {base}")
        return 1
    t0 = time.time()
    links: list[tuple[str, str]] = []
    total = report(base, args.depth, args.min_mb, links, args.fast)
    if args.list_links and links:
        print(f"\njunction / symlink（指向别处，不是额外占用，共 {len(links)} 个）:")
        for p, tgt in links:
            try:
                print(f"  {os.path.relpath(p, base)} -> {tgt}")
            except ValueError:
                print(f"  {p} -> {tgt}")
    print(f"\n合计 {total / 1024 ** 3:.2f} GB，用时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
