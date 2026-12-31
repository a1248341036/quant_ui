#!/usr/bin/env python
"""动作③：全池 152 个候选 × `engine_gate @ amount_q=0.0`，结构化真值落盘。

## 为什么需要这个脚本

`docs/alphaagent_effect_diagnosis_20261203.md` §12.19 查明两件事：

1. **缺陷 R**：§11.3 用的 132 个 `engine_gate` 真值是当年现算、从未落盘。
   全仓找不到任何一份含 ≥100 条 `excess_annual` 的结构化结果，
   registry 里 `engine_gate.metrics.excess_annual` 覆盖 **0/152**。
   ⇒ `trad_k5` AUC 0.739 与 `trad_k20` ρ=+0.470 目前**无法从磁盘复核**。

2. **样本量是真正的瓶颈**：现有独立目标只有 43~49 个配对观测，
   `k5` 的 ρ=+0.286 落在 p=0.063（Fisher z，n=43），**n=48 才过 0.05**。
   ⇒ 「哪个尺子更好」这个问题现在连检验力都不够。

本脚本一次解决两件事：把 152 个候选的真值算出来并落盘，样本 49 → 152。

## 口径（复刻 `submit.py:1106-1128` 的历史裁决口径，只改一个变量）

| 项 | 值 | 来源 |
|---|---|---|
| `capital` | 100000.0 | `DEFAULT_RESEARCH_SPEC.delivery_policy.production.engine_gate` |
| `selection_mode` / `selection_pct` / `top_n` | `top_pct` / 0.001 / 5 | 同上 |
| `slippage_bps` / `max_participation` / `min_am20_yuan` | 0.0 / 0.1 / 5e6 | 同上 |
| `buffer_ratio` / `no_trade_band` | 0.5 / 0.15 | 同上 |
| `direction` | `sign(metrics.ic)` | `submit.py:1117` |
| `freq` | 候选自己的 `rebalance_freq`（缺省 weekly） | `submit.py:1126` |
| **`amount_q`** | **0.0** | 本轮要测的口径（历史生效值 0.3）；`--amount-q 0.2` 可对齐 submit |
| **`st_mask`** | **0** | 缺省不掩码；`--st-mask 1` 与 submit 同源（ST 置 NaN ⇒ 不选入组合） |
| **`enforce_nav_gates`** | **True** | 与历史（False）不同：这样能同时拿到 |
| | | ① `excess_annual` 真值 ② 开关打开后会拦掉多少人 |

`enforce_nav_gates=True` 不改变任何 metrics 的计算，只额外产出 `fail_reasons` 与
`passed`，因此**不影响真值**，但能顺带回答「K 的修法打开后会发生什么」。

## 用法

    .venv\\Scripts\\python.exe scripts\\engine_gate_full_pool.py
    .venv\\Scripts\\python.exe scripts\\engine_gate_full_pool.py --limit 5   # 冒烟
    .venv\\Scripts\\python.exe scripts\\engine_gate_full_pool.py --resume    # 续跑（默认就续）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PANEL = ROOT / "artifacts/panel/cache/panel_v13_a01b92b4ca0d58f3_all.parquet"
REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"
DEFAULT_OUT = ROOT / "_engine_gate_full152_aq0.json"

# 执行掩码与中性化必需列（parquet 直读，绕开 panel 签名，不触发重建）
BASE_COLS = [
    "open", "high", "low", "close", "amount", "turnover_rate", "volume",
    "is_trade", "not_st", "is_st",
    "adj_open", "adj_close", "adj_high", "adj_low", "adj_vwap", "vwap",
    "ret", "turnover_rate_f", "volume_ratio", "float_cap", "tot_cap",
    "industry_sw_l1", "style_state",
]
# 引擎/DSL 的硬必需列，缺任何一个直接退出
REQUIRED = ("open", "high", "low", "close", "amount", "turnover_rate", "volume")


def _collect_fields(exprs: dict[str, str]) -> set[str]:
    """从 DSL 文本里收集所有 `$field` 引用。"""
    out: set[str] = set()
    for txt in exprs.values():
        for tok in (txt.replace("(", " ").replace(")", " ")
                       .replace(",", " ").replace("\n", " ").split()):
            if tok.startswith("$") and len(tok) > 1:
                out.add(tok[1:])
    return out


def _load_panel(cols: list[str], end: str, panel_path: Path | None = None) -> pd.DataFrame:
    """直读 parquet 缓存并重建 (datetime, instrument) MultiIndex。"""
    import pyarrow.parquet as pq

    target = panel_path or PANEL
    have = set(pq.read_schema(target).names)
    missing_req = [c for c in REQUIRED if c not in have]
    if missing_req:
        raise SystemExit("缓存缺必需列: %s" % missing_req)
    cols = [c for c in cols if c in have]
    keep = ["datetime", "instrument"] + [c for c in cols if c not in ("datetime", "instrument")]

    t0 = time.time()
    raw = pd.read_parquet(target, columns=keep)
    raw = raw[raw["datetime"] <= pd.Timestamp(end)].reset_index(drop=True)
    panel = raw.drop(columns=["datetime", "instrument"])
    panel.index = pd.MultiIndex.from_arrays(
        [raw["datetime"].to_numpy(), raw["instrument"].to_numpy()],
        names=["datetime", "instrument"],
    )
    print("      panel %s: %d 行 / %d 列 (%.1fs)" % (target.name, len(panel), panel.shape[1], time.time() - t0), flush=True)
    return panel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--panel", default=str(PANEL),
                    help="面板缓存 parquet 路径（缺省最新全窗口 245 列 panel_v13_a01b92b4ca0d58f3_all.parquet）。")
    ap.add_argument("--registry", default=str(REGISTRY),
                    help="因子 registry JSON 路径（缺省 candidate_main）。")
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--val-start", default=None,
                    help="回测区间起点；缺省用 DEFAULT_VAL_START（2023-01-01）。"
                         "传 2025-01-01 即做样本外验证。")
    ap.add_argument("--val-end", default=None,
                    help="回测区间终点；缺省用 DEFAULT_VAL_END（2024-12-31）。")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个（冒烟用）")
    ap.add_argument("--factors", default=None,
                    help="只跑指定因子：逗号分隔的 factor uid，或一行一个的文件路径。"
                         "用于做定向实验（如持仓重叠门槛的滑点敏感性），避免跑满 152 个。")
    ap.add_argument("--amount-q", type=float, default=0.0)
    ap.add_argument("--st-mask", type=int, default=0, choices=(0, 1),
                    help="是否按 ST 掩码后再跑引擎（缺省 0 = 老口径，与历史全池产物可比）。"
                         "submit 交付链路是 1（`metric_values = _st_mask_values(...)`，ST 置 NaN ⇒ "
                         "引擎不选入组合）。要与 registry 的 submit 值对账必须 `--amount-q 0.2 "
                         "--st-mask 1`，否则两处差两维口径（docs §70.18）。")
    ap.add_argument("--slippage-bps", type=float, default=None,
                    help="固定滑点（基点）。缺省沿用 delivery_policy 里的值（0.0）。"
                         "本参数存在的原因：`slippage_bps` 是 execution 成交价里的真实乘数"
                         "（买 1+s / 卖 1-s），改它直接改净值——换手类门槛的阈值是否合理"
                         "只能靠这张敏感性表定，不能靠拍结构阈值（docs §70.11）。")
    ap.add_argument("--enforce-nav", type=int, default=1, choices=(0, 1))
    ap.add_argument("--no-resume", action="store_true", help="忽略已有输出，全部重跑")
    args = ap.parse_args()

    from alphaagent.dsl.eval import eval_factor
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate, turnover_fields
    from alphaagent.factor.mining.research_spec import DEFAULT_RESEARCH_SPEC
    from alphaagent.factor.window_config import DEFAULT_VAL_START, DEFAULT_VAL_END
    from core.panel_schema import alpha_panel_to_engine_frame

    out_path = Path(args.out)
    panel_path = Path(args.panel)
    registry_path = Path(args.registry)

    print("[1/5] 读 registry: %s ..." % registry_path.name, flush=True)
    reg = json.loads(registry_path.read_text(encoding="utf-8"))

    def _jsonish(x):
        if isinstance(x, str):
            try:
                return json.loads(x)
            except Exception:  # noqa: BLE001
                return None
        return x

    cands: list[dict] = []
    skipped: list[dict] = []
    for uid, c in reg.items():
        expr = (c.get("expr") or "").strip()
        if not expr:
            skipped.append({"factor": uid, "reason": "no_expr"})
            continue
        m = _jsonish(c.get("metrics")) or {}
        ic = m.get("ic")
        if ic is None:
            ic = m.get("train_ic")
        label_col = m.get("label_col") or c.get("eval_label")
        freq = c.get("rebalance_freq")
        if freq not in ("daily", "weekly", "monthly"):
            if isinstance(label_col, str) and "20d" in label_col:
                freq = "monthly"
            elif isinstance(label_col, str) and "1d" in label_col:
                freq = "daily"
            else:
                freq = "weekly"
        cands.append({
            "factor": uid,
            "expr": expr,
            "freq": freq,
            "ic": ic,
            "direction": 1 if float(ic or 0.0) >= 0 else -1,
            "label_col": label_col,
            "research_mode": c.get("research_mode"),
            "promotion_status": c.get("promotion_status"),
        })
    cands.sort(key=lambda r: r["factor"])
    if args.factors:
        raw_f = args.factors
        fp = Path(raw_f)
        if fp.exists() and fp.is_file():
            wanted = {ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()}
        else:
            wanted = {x.strip() for x in raw_f.split(",") if x.strip()}
        n_before = len(cands)
        cands = [c for c in cands if c["factor"] in wanted]
        missing = sorted(wanted - {c["factor"] for c in cands})
        print("      --factors 过滤：%d -> %d" % (n_before, len(cands)), flush=True)
        if missing:
            print("      ⚠ registry 里找不到 %d 个：%s" % (len(missing), ", ".join(missing[:6])), flush=True)
    if args.limit > 0:
        cands = cands[: args.limit]
    print("      候选 %d（跳过 %d）" % (len(cands), len(skipped)), flush=True)

    print("[2/5] 载入 panel（直读缓存，绕开签名）...", flush=True)
    need = set(BASE_COLS) | _collect_fields({r["factor"]: r["expr"] for r in cands})
    panel = _load_panel(sorted(need), args.end, panel_path=panel_path)

    print("[3/5] 构造 engine_frame（一次性，全部候选复用）...", flush=True)
    t0 = time.time()
    eframe = alpha_panel_to_engine_frame(panel, asset_type="stock")
    print("      %d 行 (%.1fs)" % (len(eframe), time.time() - t0), flush=True)

    val_start = str(args.val_start or DEFAULT_VAL_START)
    val_end = str(args.val_end or DEFAULT_VAL_END)
    print("      val 窗口 %s ~ %s" % (val_start, val_end), flush=True)

    eg_spec = dict(((DEFAULT_RESEARCH_SPEC.get("delivery_policy") or {})
                    .get("production") or {}).get("engine_gate") or {})
    print("[4/5] 逐因子跑 engine_gate（amount_q=%s, enforce_nav=%s）...\n"
          % (args.amount_q, bool(args.enforce_nav)), flush=True)

    # 断点续跑：读已有输出
    done: dict[str, dict] = {}
    if out_path.exists() and not args.no_resume:
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("rows") or []:
                if r.get("ok"):
                    done[r["factor"]] = r
            print("      续跑：已有 %d 个完成，跳过它们" % len(done), flush=True)
        except Exception:  # noqa: BLE001
            pass

    rows: list[dict] = list(done.values())
    t_all = time.time()
    for i, c in enumerate(cands, 1):
        uid = c["factor"]
        if uid in done:
            continue
        t1 = time.time()
        rec: dict = {
            "factor": uid, "freq": c["freq"], "direction": c["direction"],
            "ic": c["ic"], "label_col": c["label_col"],
            "research_mode": c["research_mode"],
            "promotion_status": c["promotion_status"],
        }
        try:
            fv = eval_factor(c["expr"], panel, operator_monitor=False)
            arr = np.asarray(fv, dtype=np.float64)
            n_finite = int(np.isfinite(arr).sum())
            rec["n_finite"] = n_finite
            if n_finite < 1000:
                rec.update({"ok": False, "error": "insufficient_finite:%d" % n_finite})
                rows.append(rec)
                print("  [%3d/%3d] %-42s 跳过 finite=%d" % (i, len(cands), uid[:42], n_finite), flush=True)
                continue
            pol = {**eg_spec,
                   "amount_q": args.amount_q,
                   "enforce_nav_gates": bool(args.enforce_nav),
                   "freq": c["freq"]}
            if args.slippage_bps is not None:
                pol["slippage_bps"] = float(args.slippage_bps)
            if args.st_mask:
                # ST 掩码（与 submit 同源）：ST 置 NaN ⇒ 引擎不选入组合。
                # 这是 submit 与全池脚本长期两套口径中的一维（docs §70.18 实测：
                # 同一因子 val 上 aq0/st_mask=False +13.15% vs submit aq0.2/True +5.34%）。
                from alphaagent.factor.metrics.st_mask import mask_values as _st_mask_values

                arr = np.asarray(_st_mask_values(arr, panel), dtype=np.float64)
                rec["n_finite_masked"] = int(np.isfinite(arr).sum())
            r = run_engine_gate(
                panel, arr,
                val_start=val_start, val_end=val_end,
                direction=c["direction"], policy=pol,
                engine_frame=eframe,
                # 口径来源标签（docs §33.7 待办 1 / §36 缺陷 AF+AP）：与 submit 交付链路
                # 的差曾经有两维（ST mask、物化方式）；物化自 938bbf8 起两侧都是**全量**
                # （`_materialize_for_submit`），只剩 ST mask 与 amount_q 两项，
                # 而这两项都可由 CLI 对齐（`--amount-q 0.2 --st-mask 1`）。
                # ⚠ 默认参数（aq0 / st_mask=False）的结果**不得**与 registry 的 submit
                # 值直接比较排序 —— 标签不同就是不同尺子（docs §70.18）。
                ruler_source="pool_screen",
                # `segment` 原先**硬编码为 "val"**，用 --val-start 2025-01-01 跑 OOS 时
                # 产物会被标成 val —— 与缺陷 DL 同一类病（标签说谎比没有标签更坏）。
                # 现按窗口实际起点判定，并额外记完整窗口串，跨年份改动也不会错。
                ruler_extra={"st_mask": bool(args.st_mask), "materialize": "full",
                             "segment": ("val" if val_start <= DEFAULT_VAL_END else "oos"),
                             "window": "%s~%s" % (val_start, val_end),
                             "slippage_bps": (float(args.slippage_bps)
                                              if args.slippage_bps is not None
                                              else eg_spec.get("slippage_bps"))},
            )
            m = r.get("metrics") or {}
            d = r.get("diagnostics") or {}
            rec.update({
                "ok": True,
                "passed": r.get("passed"),
                "fail_reasons": r.get("fail_reasons") or [],
                "excess_annual": m.get("excess_annual"),
                "annual_return": m.get("annual_return"),
                "excess_sharpe": m.get("excess_sharpe"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                # 2026-12-05 补：原先漏了这一列，导致所有落盘结果都无法复核
                # hold_overlap 门槛（docs §27 定位门槛方向性错误时只能改用 registry 的
                # daily_overlap，跨了口径）。engine_gate 的 metrics 里本来就算了它。
                "daily_overlap": m.get("daily_overlap"),
                # `excess_profile`（超额最大回撤 / 月度超额胜率 / 最差月 …）engine_gate
                # 一直在算（`engine_gate.py:566`，「只测量、不裁决」），但从来不进产物，
                # 于是「该用超额回撤还是绝对回撤当风险门槛」这个问题没有数据可答（§70.11
                # 六的待办）。落盘成本约 200 字节/因子，先记录，不动判据。
                "excess_profile": d.get("excess_profile"),
                "avg_names": d.get("avg_num_hold"),
                "invested_ratio": d.get("avg_invested_ratio"),
                "n_rejections": d.get("n_rejections"),
                # 换手三档随行落盘（缺陷 GS，docs §70.120）：修前这里只写
                # `avg_daily_turnover`（=**每次调仓**的单边换手），全池结果一跨 freq
                # 就没有共同刻度；现在把日频/调仓/存量三档 + `turnover_caliber`
                # 一起落，下游不用再猜哪个是日均。
                **turnover_fields(d),
                # 口径标签随行落盘（docs §33.7 待办 1）：没有它，未来任何
                # 「全池 vs registry 数字不一致」的排查都只能靠猜。
                "ruler": r.get("ruler"),
            })
            print("  [%3d/%3d] %-42s 超额=%8s 回撤=%8s 仓位=%6s %s %.1fs" % (
                i, len(cands), uid[:42],
                ("%.4f" % rec["excess_annual"]) if rec["excess_annual"] is not None else "n/a",
                ("%.4f" % rec["max_drawdown"]) if rec["max_drawdown"] is not None else "n/a",
                ("%.3f" % rec["invested_ratio"]) if rec["invested_ratio"] is not None else "n/a",
                "PASS" if rec["passed"] else "fail",
                time.time() - t1), flush=True)
        except Exception as exc:  # noqa: BLE001
            rec.update({"ok": False, "error": "%s: %s" % (type(exc).__name__, exc),
                        "trace": traceback.format_exc()[-600:]})
            print("  [%3d/%3d] %-42s ERROR %s" % (i, len(cands), uid[:42], rec["error"][:80]), flush=True)
        rec["secs"] = round(time.time() - t1, 1)
        rows.append(rec)
        # 每完成一个就落盘，防中断丢失
        payload = {
            "schema_version": 1,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "params": {
                "amount_q": args.amount_q,
                "st_mask": bool(args.st_mask),
                "enforce_nav_gates": bool(args.enforce_nav),
                "capital": eg_spec.get("capital"),
                "selection_mode": eg_spec.get("selection_mode"),
                "selection_pct": eg_spec.get("selection_pct"),
                "top_n": eg_spec.get("top_n"),
                # 记**实际生效**的滑点，不是 spec 里的默认值（否则 --slippage-bps 的
                # 实验产物又会变成不可归属的数字，缺陷 DL 的同一类问题）。
                "slippage_bps": (float(args.slippage_bps) if args.slippage_bps is not None
                                 else eg_spec.get("slippage_bps")),
                "factors_filter": args.factors,
                "min_am20_yuan": eg_spec.get("min_am20_yuan"),
                "buffer_ratio": eg_spec.get("buffer_ratio"),
                "no_trade_band": eg_spec.get("no_trade_band"),
                "val_start": val_start, "val_end": val_end,
                "panel": panel_path.name,
                "registry": registry_path.name,
                # 把**生效中的整份 engine_gate 策略**原样落盘。
                # 起因（2026-12-05）：原先只记 9 个标量，`min_daily_overlap` /
                # `max_drawdown` / `min_excess_annual` / `min_excess_sharpe` /
                # `min_invested_ratio` / `enforce_turnover_gate` 全都不在 params 里。
                # 后果是 `e29a81a`（2026-12-05 05:30）把 `min_daily_overlap` 0.5→0 之后，
                # 三小时前产出的两份 JSON 仍然被当作「现在的门槛」重算了一遍结论，
                # 而产物里没有任何字段能说明它们用的是旧门槛。**门槛也是口径**，
                # 与 `ruler` 同级，必须随行落盘（缺陷 CY 的同类）。
                "engine_gate_spec": eg_spec,
            },
            "skipped": skipped,
            "rows": rows,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ok = [r for r in rows if r.get("ok")]
    dt = time.time() - t_all
    print("\n[5/5] 完成：%d 成功 / %d 总计，用时 %.1f 分钟 -> %s"
          % (len(ok), len(rows), dt / 60, out_path), flush=True)
    if ok:
        ea = np.array([r["excess_annual"] for r in ok if r.get("excess_annual") is not None])
        dd = np.array([r["max_drawdown"] for r in ok if r.get("max_drawdown") is not None])
        if ea.size:
            print("      超额年化 中位 %+.4f / 均值 %+.4f / 正超额 %d/%d (%.0f%%)"
                  % (np.median(ea), ea.mean(), int((ea > 0).sum()), ea.size,
                     100.0 * (ea > 0).sum() / ea.size), flush=True)
        if dd.size:
            print("      最大回撤 中位 %.4f / 最差 %.4f" % (np.median(dd), dd.min()), flush=True)
        print("      passed %d/%d" % (sum(1 for r in ok if r.get("passed")), len(ok)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
