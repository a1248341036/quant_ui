# -*- coding: utf-8 -*-
"""按目标最大回撤设置模拟盘账户的策略仓位（equity_weight）。

背景：本系统内部择时门已被实证证伪，唯一可靠的回撤控制手段是策略仓位
（回撤近似线性缩放、夏普随仓位下降单调上升）。因此不要"猜什么时候减仓"，
而是先定能承受的回撤，反推仓位。见 docs/drawdown_gate_research_20261129.md。

用法：
    # 只算不写：目标回撤 15% 应该配多少仓位
    python scripts/set_equity_weight.py --target-dd 0.15

    # 写进账户（7 号模拟盘）
    python scripts/set_equity_weight.py --target-dd 0.15 --account-id 7 --apply

    # 直接指定仓位
    python scripts/set_equity_weight.py --weight 0.7 --account-id 7 --apply

    # 查现有账户仓位
    python scripts/set_equity_weight.py --list
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _cmd_list() -> None:
    from core.paper import DEFAULT_RISK, list_accounts
    accs = list_accounts()
    if not accs:
        print("没有模拟盘账户")
        return
    print("满仓基准最大回撤 = %.1f%%\n"
          % (float(DEFAULT_RISK["hist_max_drawdown"]) * 100))
    print("%-4s %-22s %-8s %-6s %s" % ("id", "名称", "仓位", "状态", "策略"))
    for a in accs:
        risk = a.get("risk_config") or {}
        w = risk.get("equity_weight", 1.0)
        print("%-4s %-22s %-8.0f%% %-6s %s"
              % (a["id"], str(a.get("name"))[:22], float(w) * 100,
                 a.get("status", ""), str(a.get("factor"))[:30]))


def main() -> int:
    ap = argparse.ArgumentParser(description="模拟盘策略仓位（回撤控制）设置")
    ap.add_argument("--target-dd", type=float, default=None,
                    help="目标最大回撤（正数，如 0.15 表示 -15%%）")
    ap.add_argument("--weight", type=float, default=None,
                    help="直接指定策略仓位（0~1），与 --target-dd 二选一")
    ap.add_argument("--hist-dd", type=float, default=None,
                    help="满仓基准最大回撤（默认取 DEFAULT_RISK）")
    ap.add_argument("--account-id", type=int, default=None, help="要写入的账户 id")
    ap.add_argument("--apply", action="store_true", help="实际写入（缺省只打印）")
    ap.add_argument("--list", action="store_true", help="列出账户及当前仓位")
    args = ap.parse_args()

    if args.list or (args.account_id is None and args.target_dd is None
                     and args.weight is None):
        _cmd_list()
        return 0

    from core.paper import DEFAULT_RISK, get_account, suggest_equity_weight

    base = (args.hist_dd if args.hist_dd is not None
            else float(DEFAULT_RISK["hist_max_drawdown"]))

    if args.weight is not None:
        w = min(max(float(args.weight), 0.0), 1.0)
        src = "显式指定"
    elif args.target_dd is not None:
        w = suggest_equity_weight(args.target_dd, hist_max_drawdown=base)
        src = "目标回撤 %.0f%% / 满仓基准 %.0f%%" % (args.target_dd * 100, base * 100)
    else:
        print("需要 --target-dd 或 --weight（或用 --list 查看现有账户）")
        return 2

    # 线性预期：年化与回撤都按 w 缩放（夏普略升）
    print("建议策略仓位 equity_weight = %.4f（%.0f%%）  [%s]"
          % (w, w * 100, src))
    print("预期：回撤 ≈ 满仓的 %.0f%%，年化也近似按该比例缩放；余额放货基/短债。"
          % (w * 100))

    if args.account_id is None:
        print("\n未指定 --account-id，仅计算不写入。")
        return 0

    acc = get_account(int(args.account_id))
    if not acc:
        print("账户 %s 不存在" % args.account_id)
        return 1

    risk = dict(acc.get("risk_config") or {})
    old = float(risk.get("equity_weight", 1.0))
    print("\n账户 %s（%s）当前仓位 %.0f%% → 目标 %.0f%%"
          % (acc["id"], acc.get("name"), old * 100, w * 100))

    if not args.apply:
        print("（dry-run，未写入；加 --apply 生效）")
        return 0

    from core.paper import update_account_strategy
    risk["equity_weight"] = w
    upd = update_account_strategy(int(args.account_id), risk_config=risk)
    if not upd:
        print("写入失败")
        return 1
    print("已写入。下次调仓生效（已有持仓会在下一次调仓日按目标仓位减仓）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
