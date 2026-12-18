# -*- coding: utf-8 -*-
"""生成 docs/ml_target_ab_20261218.md（Task 1 五臂受控 A/B 报告）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WT = ROOT / ".worktrees" / "bottleneck"
LOGS = WT / "artifacts" / "ab_logs"
OUT = WT / "docs" / "ml_target_ab_20261218.md"
TAGS = ["t0_raw_mse", "t1_exw_mse", "t2_rg_mse", "t3_exw_huber", "t4_rank_lrank"]


def pct(x, nd=2, sign=True):
    if x is None:
        return "—"
    return f"{x*100:+.{nd}f}%" if sign else f"{x*100:.{nd}f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default=str(LOGS / "target_ab_metrics.json"))
    ap.add_argument("--four-window", default=str(LOGS / "target_ab_4window_t2.json"))
    ap.add_argument("--best-tag", default="t2_rg_mse")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    m = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    fw = json.loads(Path(args.four_window).read_text(encoding="utf-8"))
    base = m["t0_raw_mse"]
    rows = [(t, m[t]) for t in TAGS]
    L = []
    L.append("# Task 1 受控 A/B：训练目标逐日截面变换 × LightGBM 损失")
    L.append("")
    L.append("日期：2026-12-18；分支：`feat/bottleneck-breakthrough-20261218`（worktree `.worktrees/bottleneck`）。所有数字为实跑落盘 `report.json` / `scores.parquet` / `nav.parquet` 的读数，不估算补零。")
    L.append("")
    L.append("## 固定命令（仅 `--target-transform` 与 `--lgbm-objective` 逐臂改变）")
    L.append("")
    L.append("```powershell")
    L.append("$env:PYTHONPATH='D:\\Quant\\quant_ui\\.worktrees\\bottleneck'")
    L.append("$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'")
    L.append("D:\\Quant\\quant_ui\\.venv\\Scripts\\python.exe scripts\\train_ml_composite.py `")
    L.append("  --eval-mode tuning --isolation strict --modes technical fundamental --scheme ml --model both `")
    L.append("  --label-days 5 --train-months 12 --step-months 6 --purge-days 5 --warmup-days 250 `")
    L.append("  --max-corr 0.6 --split-models --blend-weight icir --include-ml-increment --no-write-pred `")
    L.append("  --gate-top-n 10 --gate-amount-q 0 --target-transform <ARM> --lgbm-objective <OBJ>")
    L.append("```")
    L.append("")
    L.append("五臂（各自独立 run 目录；`t0/t1/t2` 顺序完成，`t3` 为 exw+huber，`t4` 为 rank+lambdarank）：")
    L.append("")
    L.append("| 臂 | run_id | target_transform | lgbm_objective | OOS RankIC mean | OOS RankICIR | D10 多头日均超额 | D1 负尾日均超额 | D1~D10 单调性 | 引擎超额年化 | 真实 σ_excess_ann | z（真实σ） | 年化单边换手 | 年成本(线性估) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, v in rows:
        if v.get("status") != "ok":
            L.append(f"| {tag} | — | — | — | " + "— |" * 10)
            continue
        L.append(
            f"| {tag} | {v['run_id']} | {v['target_transform']} | {v['lgbm_objective']} | "
            f"{v['oos_ic_mean']:.6f} | {v['oos_ic_ir']:.4f} | {pct(v['d10_daily_excess'],4)} | "
            f"{pct(v['d1_daily_excess'],4)} | {v['monotonicity']:+.4f} | {pct(v['excess_annual'])} | "
            f"{pct(v['true_excess_sigma_ann'],1,False)} | {v['true_z']:+.2f} | {v['annual_side_turnover']:.1f}× | ≈{pct(v['annual_cost_est'],2,False)} |"
        )
    L.append("")
    L.append("- OOS RankIC mean/IR 取 `report.json.oos_ic_blended`（`ic_mean` / `ic_ir`，n_days=236，blend label_days=5，严格隔离）；不是 Pearson IC。")
    L.append("- D10/D1 口径：用每臂 OOS `scores.parquet`（2024-01-02~2024-12-27）按日等频十分位；D10 多头日均超额=D10 当日 `label_5d` 均值−同日全池均值，D1 负尾同理；单调性=十分位序号 1..10 与跨日均值排序的 Spearman。基线原始均值：D10 +0.0950%/日、全池 +0.1075%/日、D1 −0.5792%/日。")
    L.append("- 年化单边换手=`gate.diagnostics.avg_daily_side_turnover × 244`；年成本(线性估)=年换手×平均费率 0.051%（买佣金0.025%+过户0.001% 与 卖佣金0.025%+印花0.05%+过户0.001% 的均值，不含最低5元佣金/整手非线性；逐臂精确成本以四窗引擎的 `trades_detail.fee` 为准，见表三）。")
    L.append("- 引擎回测为每臂 val 窗（2024 全年）gate 净额；`judgement_resolution.z` 的 σ 来自该 run 的 nav/基准超额序列（非几何反解）；所有 |z|<2（最大为 t4 的 −1.97），均只记录不裁决。")
    L.append("")
    L.append("## 对照基线的增量与改默认门限逐项核对")
    L.append("")
    L.append("| 臂 | ΔOOS RankIC | ΔRankICIR | ΔD10 日均超额(bp) | ΔD1 日均超额(bp) | Δ单调性 | OOS IC 提升？ | D10 不降级？ | 4 窗净超额≥3/4？ | 达标？ |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    best_tag = args.best_tag
    for tag, v in rows[1:]:
        if v.get("status") != "ok":
            continue
        d_ic = v["oos_ic_mean"] - base["oos_ic_mean"]
        d_ir = v["oos_ic_ir"] - base["oos_ic_ir"]
        d_d10 = (v["d10_daily_excess"] - base["d10_daily_excess"]) * 10000
        d_d1 = (v["d1_daily_excess"] - base["d1_daily_excess"]) * 10000
        d_mono = v["monotonicity"] - base["monotonicity"]
        ic_ok = d_ic > 0
        d10_ok = d_d10 >= 0
        if tag == best_tag:
            fw_ok = fw["diff_positive_windows"] >= 3
            fw_txt = f"{fw['diff_positive_windows']}/4"
        else:
            fw_ok = False
            fw_txt = "未单独跑（仅最优臂四窗）"
        overall = ic_ok and d10_ok and fw_ok
        L.append(f"| {tag} | {d_ic:+.6f} | {d_ir:+.4f} | {d_d10:+.2f} | {d_d1:+.2f} | {d_mono:+.4f} | {'是' if ic_ok else '否'} | {'是' if d10_ok else '否'}（{pct(v['d10_daily_excess'],4)} vs {pct(base['d10_daily_excess'],4)}） | {fw_txt} | {'是' if overall else '否'} |")
    L.append("")
    L.append(f"**判读与默认决定**：目标变换三臂的确抬升了 OOS RankIC/ICIR 与单调性，但提升主要来自负尾（D1 更负，避雷排序更准）；多头 D10 日均超额反而从基线 {pct(base['d10_daily_excess'],4)} 降到 {pct(m['t2_rg_mse']['d10_daily_excess'],4)}（rg）/{pct(m['t3_exw_huber']['d10_daily_excess'],4)}（exw+huber）→ **D10 不降级不成立**。相对 OOS 读数最优臂 `{best_tag}` 的四窗引擎净超额也只有 {fw['diff_positive_windows']}/{fw['n_windows']} 同向优于基线，且每次差值 HAC |t|<1，既未过 3/4 线也无统计显著性。⇒ **不满足改默认门限，保留默认 `--target-transform raw` + `--lgbm-objective regression` 不动**；新参数与新损失保留为显式可选研究开关，待出现多头端不降级且跨窗净超额稳定占优的配置再另立默认切换提交。")
    L.append("")
    L.append(f"## 相对基线最优臂 `{best_tag}` 的四窗引擎复核（probe_postfix 同口径）")
    L.append("")
    L.append(f"baseline=`{fw['baseline']}`，candidate=`{fw['candidate']}`；面板使用当前可用 `{Path(fw['panel']).name}`（probe_ec_engine 原硬编码的 v11 文件在缓存目录不存在，故换用同一份最新 v12，其余参数逐项沿用：band=0.25、adjust_corporate_actions=True、panel is_st、capital 10万、top_n=10、daily、amount_q=0、min_am20=500万、slippage=0、buffer=0.5、max_participation=0.1）；逐窗配对日超额收益差做 Newey-West HAC(lag=5)。")
    L.append("")
    L.append("| 窗口 | 天数 | 超额年化：基线→候选 | 日差年化（HAC t） | 年化：基线→候选 | σ_excess：基线/候选 | z：基线/候选 | 年换手×日频均值：基线/候选 | 年成本(exact)：基线/候选 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in fw["windows"]:
        a, b = r["baseline"], r["candidate"]
        L.append(
            f"| {r['window']} | {a['days']} | {pct(a['excess_annual'])} → {pct(b['excess_annual'])} | "
            f"{r['diff_annual_raw']*100:+.2f}pp（t={r['diff_hac_t']:+.2f}） | {pct(a['annual_return'])} → {pct(b['annual_return'])} | "
            f"{pct(a['sigma'],1,False)} / {pct(b['sigma'],1,False)} | {a['z']:+.2f} / {b['z']:+.2f} | "
            f"{a['turnover']:.3f} / {b['turnover']:.3f} | {pct(a['annual_cost_exact'])} / {pct(b['annual_cost_exact'])} |"
        )
    L.append("")
    L.append(f"四窗合计差值为正 **{fw['diff_positive_windows']}/{fw['n_windows']}**；整体不是多头收益增强，且候选换手/成本更低，超额却多数略逊，符合「排序改善集中在负尾、D10 多头端无增益」的判断。")
    L.append("")
    L.append("## 结论与复现")
    L.append("")
    L.append("- 代码默认未改：`DEFAULT_TARGET_TRANSFORM`/`build_stacking_dataset` 仍为 `raw`，LightGBM 默认仍 `regression`，原有默认逐位兼容回归全绿。")
    L.append("- `cs_rank_gauss` 是本次五个受控臂里 OOS RankIC/ICIR/单调性最高者，但它与另两个目标变换一样牺牲了多头端 D10 日均超额，且四窗引擎净值未跑赢 raw，故仅作为显式参数供后续研究，不进入默认。")
    L.append("- `cs_rank + lambdarank`（t4）实测方向反转为强负：OOS RankIC −0.076874、ICIR −0.5594，D1~D10 单调性 −1.0000，引擎超额年化 −58.30%（t4 的 lgbm 腿在 3 组 × 2 折逐折 IC 全为负，而同臂 ridge 腿用同一 cs_rank 目标逐折为正），属于必须保留并继续追因的失败臂证据，绝不可切默认；其显式参数仍可用但研究上不推荐。")
    L.append("- 复现落盘：各臂 `artifacts/alphaagent/stacking/<run_id>/report.json`+`scores.parquet`；本报告原始整理 JSON 在 worktree `artifacts/ab_logs/target_ab_metrics.json`、`target_ab_4window_t2.json`；分析脚本 `artifacts/_tmp/ml_target_ab_analysis_20261218.py`、`target_ab_4window_20261218.py`、`gen_target_ab_report_20261218.py`。")
    L.append("")
    Path(args.out).write_text("\n".join(L), encoding="utf-8")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
