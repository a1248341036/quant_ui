"""探针：单因子 engine_gate 的 amount_q 口径漂移实测。

背景（docs 12.14 / 缺陷 M）：`amount_q` 既不在 `EngineGateCriteria` 也不在
`trading_config.gate_policy()`，`engine_gate.py` 只在 `policy` 显式带键时才覆盖，
因此回落的是 `run_backtest(amount_q=0.3)` 的引擎默认——比配置中心的
`trading_config.AMOUNT_Q=0.2` 更狠，而 ML 链路按 `AGENTS.md` 要求传 0。

本脚本对同一批因子、同一 val 窗口，只改 amount_q 一档，量化「剔掉低流动性尾部」
对净值超额的实际代价。

用法：
    .venv\\Scripts\\python.exe scripts\\probe_amount_q_gate.py --limit 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PANEL = ROOT / "artifacts/panel/cache/panel_v11_d0ce05c81aeb1493_all.parquet"

TECH_COLS = (
    "open", "high", "low", "close", "adj_close", "volume", "amount",
    "turnover_rate", "turnover_rate_f", "adj_open", "adj_high", "adj_low",
    "adj_vwap", "vwap", "ret", "float_cap", "tot_cap", "industry_sw_l1",
    "style_state",
)
EXEC_COLS = ("is_trade", "not_st", "is_st")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=6, help="手工诊断分数的数量上限")
    ap.add_argument("--dsl", type=int, default=0, help="额外跑多少个真实 DSL 因子")
    ap.add_argument("--capital", type=float, default=100_000.0)
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--out", default="_probe_amount_q_gate.json")
    args = ap.parse_args()

    from alphaagent.dsl.eval import eval_factor
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate
    from core.panel_schema import alpha_panel_to_engine_frame

    print("[1/4] 扫描表达式 ...", flush=True)
    exprs: dict[str, str] = {}
    edir = ROOT / "artifacts" / "alphaagent" / "factorzoo" / "candidate_main" / "expressions"
    for p in sorted(edir.glob("*.dsl")):
        try:
            txt = p.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if txt:
            exprs[p.stem] = txt
    tech = []
    for name, txt in exprs.items():
        fields = {t[1:] for t in txt.replace("(", " ").replace(")", " ").replace(",", " ").split()
                  if t.startswith("$")}
        if fields and fields <= set(TECH_COLS) | set(EXEC_COLS):
            tech.append(name)
    print("      纯技术表达式 %d 个" % len(tech), flush=True)

    print("[2/4] 载入 panel（直读缓存 parquet，绕开签名，不触发重建）...", flush=True)
    # 必须列 = panel_to_engine_frame 的 7 列 + 执行掩码 3 列 + DSL 技术因子会引用的列
    need = ["open", "high", "low", "close", "amount", "turnover_rate", "volume",
            "is_trade", "not_st", "is_st",
            "adj_open", "adj_close", "adj_high", "adj_low", "adj_vwap", "vwap",
            "ret", "turnover_rate_f", "volume_ratio", "float_cap", "tot_cap",
            "industry_sw_l1", "style_state"]
    t0 = time.time()
    import pyarrow.parquet as _pq

    have = set(_pq.read_schema(PANEL).names)
    need = [c for c in need if c in have]
    miss = [c for c in ("open", "high", "low", "close", "amount", "turnover_rate", "volume")
            if c not in have]
    if miss:
        raise SystemExit("缓存缺必需列: %s" % miss)
    raw = pd.read_parquet(PANEL, columns=["datetime", "instrument"] + need)
    raw = raw[raw["datetime"] <= pd.Timestamp(args.end)].reset_index(drop=True)
    panel = raw.drop(columns=["datetime", "instrument"])
    panel.index = pd.MultiIndex.from_arrays(
        [raw["datetime"].to_numpy(), raw["instrument"].to_numpy()],
        names=["datetime", "instrument"],
    )
    print("      %d 行 / %d 列 (%.1fs)" % (len(panel), panel.shape[1], time.time() - t0), flush=True)

    print("[3/4] 构造 engine_frame ...", flush=True)
    t0 = time.time()
    eframe = alpha_panel_to_engine_frame(panel, asset_type="stock")
    print("      %d 行 (%.1fs)" % (len(eframe), time.time() - t0), flush=True)

    from alphaagent.factor.window_config import DEFAULT_VAL_START, DEFAULT_VAL_END

    val_start, val_end = str(DEFAULT_VAL_START), str(DEFAULT_VAL_END)
    print("      val 窗口 %s ~ %s" % (val_start, val_end), flush=True)

    # 先按 1d label / val 段 IC 绝对值排序挑因子，让样本包含强中弱
    label_col = "label_1d_open_to_open"
    if label_col not in panel.columns:
        lab = [c for c in panel.columns if c.startswith("label_1d")]
        label_col = lab[0] if lab else None
    print("      label = %s" % label_col, flush=True)

    print("[4/4] 逐因子跑 engine_gate（amount_q = 0.3 / 0.2 / 0.0）...", flush=True)
    # 手工构造分数而非 DSL 表达式：隔离 amount_q 单变量。
    # -amount / -close / -turnover_rate 都是「选低流动性小票」的代理——正是
    # AGENTS.md 说的 alpha 尾部；amount_q>0 会先把这个尾部剔掉，理论上直接腰斩。
    # rnd_fixed 是与流动性无关的随机分数，作为「amount_q 只缩池子、不该改变
    # 排序质量」的对照基准。
    rng = np.random.default_rng(20261203)
    cols_present = panel.columns
    cand: list[tuple[str, np.ndarray]] = []
    for cname in ("amount", "close", "turnover_rate", "volume", "ret"):
        if cname in cols_present:
            cand.append(("neg_" + cname,
                         -np.asarray(panel[cname], dtype=np.float64)))
    cand.append(("rnd_fixed", rng.standard_normal(len(panel))))
    cand = cand[: args.limit]

    # 真实 DSL 因子（纯技术子集），用 eval_factor 重算；这是「存量 152 个候选
    # 当初怎么被裁决的」同一口径，用来量化 amount_q 对历史结论的实际影响。
    if args.dsl > 0:
        from alphaagent.dsl.eval import eval_factor

        dsl_cand: list[tuple[str, np.ndarray]] = []
        for name in tech:
            try:
                fv = eval_factor(exprs[name], panel, operator_monitor=False)
            except Exception:  # noqa: BLE001
                continue
            a = np.asarray(fv, dtype=np.float64)
            if np.isfinite(a).sum() < 1000:
                continue
            dsl_cand.append((name, a))
            if len(dsl_cand) >= args.dsl:
                break
        print("      DSL 因子可用 %d 个" % len(dsl_cand), flush=True)
        cand = dsl_cand + cand

    rows: list[dict] = []
    for name, arr in cand:
        rec: dict = {"factor": name}
        for aq in (0.3, 0.2, 0.0):
            pol = {"amount_q": aq, "capital": args.capital, "enforce_nav_gates": True}
            t1 = time.time()
            try:
                r = run_engine_gate(
                    panel, arr,
                    val_start=val_start, val_end=val_end,
                    direction=1, policy=pol, engine_frame=None,
                    ruler_source="probe_rescan",
                    # 缺陷 CR：本探针只改 amount_q，其余口径保持与全池一致
                    # ——不置 ST mask（无 _st_mask_values 调用）、全量物化。
                    ruler_extra={"st_mask": False, "materialize": "full",
                                 "probe": "amount_q", "amount_q": aq},
                )
            except Exception as exc:  # noqa: BLE001
                rec["aq_%.1f" % aq] = {"error": "%s: %s" % (type(exc).__name__, exc)}
                continue
            m = r.get("metrics") or {}
            d = r.get("diagnostics") or {}
            if aq == 0.3:
                rec["metrics_keys"] = sorted(m.keys())
                rec["diag_keys"] = sorted(d.keys())
            # run_engine_gate 的输出 metrics 用英文键（见 engine_gate.py:279-289）
            rec["aq_%.1f" % aq] = {
                "excess_annual": m.get("excess_annual"),
                "annual_return": m.get("annual_return"),
                "max_drawdown": m.get("max_drawdown"),
                "excess_sharpe": m.get("excess_sharpe"),
                "avg_names": d.get("avg_num_hold"),
                "invested_ratio": d.get("avg_invested_ratio"),
                "n_rejections": d.get("n_rejections"),
                "passed": r.get("passed"),
                "fail_reasons": r.get("fail_reasons"),
                "secs": round(time.time() - t1, 1),
            }
            _ea = m.get("excess_annual")
            _dd = m.get("max_drawdown")
            _ir = d.get("avg_invested_ratio")
            print("  %-30s aq=%.1f  超额年化=%8s  回撤=%8s  仓位=%6s  %.1fs"
                  % (name[:30], aq,
                     ("%.4f" % _ea) if _ea is not None else "n/a",
                     ("%.4f" % _dd) if _dd is not None else "n/a",
                     ("%.3f" % _ir) if _ir is not None else "n/a",
                     time.time() - t1), flush=True)
        rows.append(rec)

    dst = ROOT / args.out
    dst.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[done] %d 个因子 -> %s" % (len(rows), dst), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
