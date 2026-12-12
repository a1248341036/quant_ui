# -*- coding: utf-8 -*-
"""挖掘 run 日志冷热分离：把超过 N 天的 ``logs/factor_mining/ui/<run_id>/`` 打成单个 tar.xz。

为什么需要
----------
每次 Web run 在 ``logs/factor_mining/ui/<run_id>/`` 落一份 JSONL 轨迹 + run_meta + steps.log。
单 run 几 MB 到十几 MB，跑几个月就是 1GB 级；JSONL 文本压缩比实测 **14.6x**
（2026-12-12：279 个 run / 995.3 MB → 68.4 MB），归档后仍可用
``tar -xJf`` 按需取回单个 run。

口径
----
- 阈值按目录 **mtime**，缺省 30 天（近期 run 仍要能直接看，不压）；
- 只归档、不删数据：tar.xz 里保留 ``ui/<run_id>/`` 原路径，解包即还原；
- 同名 manifest JSON 记录本次归档的 run 清单与体积，便于回溯"哪个 run 在哪份归档里"。

用法
----
    python scripts/log_archive.py                 # dry-run，只打印会归档什么
    python scripts/log_archive.py --days 30 --apply
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UI_DIR = ROOT / "logs" / "factor_mining" / "ui"
ARCHIVE_DIR = ROOT / "logs" / "archive"


def _dir_size(p: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(p, onerror=lambda e: None):
        for f in filenames:
            try:
                total += os.stat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30, help="mtime 早于多少天视为冷数据（默认 30）")
    ap.add_argument("--apply", action="store_true", help="真正归档并删除原目录（缺省只打印）")
    args = ap.parse_args()

    if not UI_DIR.is_dir():
        print(f"日志目录不存在: {UI_DIR}")
        return 0

    cutoff = time.time() - args.days * 86400
    cold: list[tuple[str, Path, int]] = []
    for e in os.scandir(UI_DIR):
        if not e.is_dir():
            continue
        if e.stat().st_mtime < cutoff:
            cold.append((e.name, Path(e.path), _dir_size(Path(e.path))))
    cold.sort()

    total = sum(s for _, _, s in cold)
    print(f"冷 run 目录：{len(cold)} 个 / {total / 1024 ** 2:.1f} MB（阈值 mtime > {args.days} 天）")
    for nm, _p, s in cold[:10]:
        print(f"  {s / 1024 ** 2:8.1f} MB  {nm}")
    if len(cold) > 10:
        print(f"  ... 其余 {len(cold) - 10} 个")
    if not cold:
        return 0
    if not args.apply:
        print("\n（dry-run；加 --apply 执行）")
        return 0

    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ARCHIVE_DIR / f"factor_mining_ui_old{args.days}d_{stamp}.tar.xz"
    t0 = time.time()
    with tarfile.open(out, "w:xz", preset=6) as tf:
        for nm, p, _s in cold:
            tf.add(p, arcname=os.path.join("ui", nm))
    csize = out.stat().st_size
    ratio = (total / csize) if csize else 0.0
    print(f"归档完成：{out}（{csize / 1024 ** 2:.1f} MB，压缩比 {ratio:.1f}x，{time.time() - t0:.0f}s）")

    failed: list[tuple[str, str]] = []
    for nm, p, _s in cold:
        try:
            shutil.rmtree(p)
        except OSError as ex:
            failed.append((nm, str(ex)))
    manifest = {
        "archive": str(out),
        "archive_bytes": csize,
        "raw_bytes": total,
        "days": args.days,
        "runs": [nm for nm, _, _ in cold],
        "failed": failed,
    }
    mf = ARCHIVE_DIR / f"manifest_{stamp}.json"
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已删除原目录 {len(cold) - len(failed)} 个（失败 {len(failed)}），回收 {total / 1024 ** 2:.1f} MB")
    print(f"manifest -> {mf}")
    if failed:
        print("失败：", failed[:10])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
