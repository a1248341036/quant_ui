# Task 1 受控 A/B：训练目标逐日截面变换 × LightGBM 损失

日期：2026-12-18；分支：`feat/bottleneck-breakthrough-20261218`（worktree `.worktrees/bottleneck`）。所有数字为实跑落盘 `report.json` / `scores.parquet` / `nav.parquet` 的读数，不估算补零。

## 固定命令（仅 `--target-transform` 与 `--lgbm-objective` 逐臂改变）

```powershell
$env:PYTHONPATH='D:\Quant\quant_ui\.worktrees\bottleneck'
$env:PYTHONIOENCODING='utf-8'; $env:PYTHONUTF8='1'
D:\Quant\quant_ui\.venv\Scripts\python.exe scripts\train_ml_composite.py `
  --eval-mode tuning --isolation strict --modes technical fundamental --scheme ml --model both `
  --label-days 5 --train-months 12 --step-months 6 --purge-days 5 --warmup-days 250 `
  --max-corr 0.6 --split-models --blend-weight icir --include-ml-increment --no-write-pred `
  --gate-top-n 10 --gate-amount-q 0 --target-transform <ARM> --lgbm-objective <OBJ>
```

五臂（各自独立 run 目录；`t0/t1/t2` 顺序完成，`t3` 为 exw+huber，`t4` 为 rank+lambdarank）：

| 臂 | run_id | target_transform | lgbm_objective | OOS RankIC mean | OOS RankICIR | D10 多头日均超额 | D1 负尾日均超额 | D1~D10 单调性 | 引擎超额年化 | 真实 σ_excess_ann | z（真实σ） | 年化单边换手 | 年成本(线性估) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t0_raw_mse | 20261218_142611 | raw | regression | 0.059146 | 0.3433 | -0.0125% | -0.6867% | +0.0788 | -1.77% | 18.5% | -0.09 | 33.2× | ≈1.69% |
| t1_exw_mse | 20261218_145000 | cs_excess_winsor | regression | 0.063340 | 0.3800 | -0.0261% | -0.7621% | +0.1030 | -1.24% | 18.1% | -0.07 | 29.3× | ≈1.49% |
| t2_rg_mse | 20261218_150857 | cs_rank_gauss | regression | 0.071742 | 0.4774 | -0.0511% | -0.8593% | +0.4303 | -5.53% | 15.8% | -0.35 | 29.0× | ≈1.48% |
| t3_exw_huber | 20261218_152913 | cs_excess_winsor | huber | 0.067992 | 0.4338 | -0.0524% | -0.8304% | +0.2727 | -1.20% | 17.3% | -0.07 | 29.2× | ≈1.49% |
| t4_rank_lrank | 20261218_154925 | cs_rank | lambdarank | -0.076874 | -0.5594 | -0.7197% | +0.5255% | -1.0000 | -58.30% | 29.4% | -1.97 | 27.5× | ≈1.40% |

- OOS RankIC mean/IR 取 `report.json.oos_ic_blended`（`ic_mean` / `ic_ir`，n_days=236，blend label_days=5，严格隔离）；不是 Pearson IC。
- D10/D1 口径：用每臂 OOS `scores.parquet`（2024-01-02~2024-12-27）按日等频十分位；D10 多头日均超额=D10 当日 `label_5d` 均值−同日全池均值，D1 负尾同理；单调性=十分位序号 1..10 与跨日均值排序的 Spearman。基线原始均值：D10 +0.0950%/日、全池 +0.1075%/日、D1 −0.5792%/日。
- 年化单边换手=`gate.diagnostics.avg_daily_side_turnover × 244`；年成本(线性估)=年换手×平均费率 0.051%（买佣金0.025%+过户0.001% 与 卖佣金0.025%+印花0.05%+过户0.001% 的均值，不含最低5元佣金/整手非线性；逐臂精确成本以四窗引擎的 `trades_detail.fee` 为准，见表三）。
- 引擎回测为每臂 val 窗（2024 全年）gate 净额；`judgement_resolution.z` 的 σ 来自该 run 的 nav/基准超额序列（非几何反解）；所有 |z|<2（最大为 t4 的 −1.97），均只记录不裁决。

## 对照基线的增量与改默认门限逐项核对

| 臂 | ΔOOS RankIC | ΔRankICIR | ΔD10 日均超额(bp) | ΔD1 日均超额(bp) | Δ单调性 | OOS IC 提升？ | D10 不降级？ | 4 窗净超额≥3/4？ | 达标？ |
|---|---|---|---|---|---|---|---|---|---|
| t1_exw_mse | +0.004194 | +0.0367 | -1.36 | -7.54 | +0.0242 | 是 | 否（-0.0261% vs -0.0125%） | 未单独跑（仅最优臂四窗） | 否 |
| t2_rg_mse | +0.012596 | +0.1341 | -3.86 | -17.25 | +0.3515 | 是 | 否（-0.0511% vs -0.0125%） | 0/4 | 否 |
| t3_exw_huber | +0.008846 | +0.0904 | -3.99 | -14.36 | +0.1939 | 是 | 否（-0.0524% vs -0.0125%） | 未单独跑（仅最优臂四窗） | 否 |
| t4_rank_lrank | -0.136020 | -0.9028 | -70.72 | +121.22 | -1.0788 | 否 | 否（-0.7197% vs -0.0125%） | 未单独跑（仅最优臂四窗） | 否 |

**判读与默认决定**：目标变换三臂的确抬升了 OOS RankIC/ICIR 与单调性，但提升主要来自负尾（D1 更负，避雷排序更准）；多头 D10 日均超额反而从基线 -0.0125% 降到 -0.0511%（rg）/-0.0524%（exw+huber）→ **D10 不降级不成立**。相对 OOS 读数最优臂 `t2_rg_mse` 的四窗引擎净超额也只有 0/4 同向优于基线，且每次差值 HAC |t|<1，既未过 3/4 线也无统计显著性。⇒ **不满足改默认门限，保留默认 `--target-transform raw` + `--lgbm-objective regression` 不动**；新参数与新损失保留为显式可选研究开关，待出现多头端不降级且跨窗净超额稳定占优的配置再另立默认切换提交。

## 相对基线最优臂 `t2_rg_mse` 的四窗引擎复核（probe_postfix 同口径）

baseline=`20261218_142611`，candidate=`20261218_150857`；面板使用当前可用 `panel_v12_907b32ad5f6aaa8e_all.parquet`（probe_ec_engine 原硬编码的 v11 文件在缓存目录不存在，故换用同一份最新 v12，其余参数逐项沿用：band=0.25、adjust_corporate_actions=True、panel is_st、capital 10万、top_n=10、daily、amount_q=0、min_am20=500万、slippage=0、buffer=0.5、max_participation=0.1）；逐窗配对日超额收益差做 Newey-West HAC(lag=5)。

| 窗口 | 天数 | 超额年化：基线→候选 | 日差年化（HAC t） | 年化：基线→候选 | σ_excess：基线/候选 | z：基线/候选 | 年换手×日频均值：基线/候选 | 年成本(exact)：基线/候选 |
|---|---|---|---|---|---|---|---|---|
| 2024H2 | 125 | -13.72% → -18.13% | -6.43pp（t=-0.51） | +47.25% → +39.72% | 42.9% / 41.0% | -0.31 / -0.44 | 0.149 / 0.109 | +7.15% / +5.20% |
| 2023-05~2025-04 | 484 | -6.58% → -6.31% | -0.11pp（t=-0.02） | -6.17% → -5.90% | 37.4% / 37.0% | -0.30 / -0.31 | 0.063 / 0.052 | +2.45% / +2.06% |
| 2024-07~2026-06 | 484 | -14.95% → -16.08% | -1.65pp（t=-0.51） | +10.44% → +8.97% | 28.4% / 27.7% | -0.94 / -1.04 | 0.038 / 0.028 | +1.85% / +1.34% |
| 2023-05~2026-06 | 765 | -11.22% → -11.05% | -0.07pp（t=-0.02） | -3.95% → -3.77% | 31.8% / 31.5% | -0.74 / -0.75 | 0.040 / 0.033 | +1.55% / +1.30% |

四窗合计差值为正 **0/4**；整体不是多头收益增强，且候选换手/成本更低，超额却多数略逊，符合「排序改善集中在负尾、D10 多头端无增益」的判断。

## 结论与复现

- 代码默认未改：`DEFAULT_TARGET_TRANSFORM`/`build_stacking_dataset` 仍为 `raw`，LightGBM 默认仍 `regression`，原有默认逐位兼容回归全绿。
- `cs_rank_gauss` 是本次五个受控臂里 OOS RankIC/ICIR/单调性最高者，但它与另两个目标变换一样牺牲了多头端 D10 日均超额，且四窗引擎净值未跑赢 raw，故仅作为显式参数供后续研究，不进入默认。
- `cs_rank + lambdarank`（t4）实测方向反转为强负：OOS RankIC −0.076874、ICIR −0.5594，D1~D10 单调性 −1.0000，引擎超额年化 −58.30%（t4 的 lgbm 腿在 3 组 × 2 折逐折 IC 全为负，而同臂 ridge 腿用同一 cs_rank 目标逐折为正），属于必须保留并继续追因的失败臂证据，绝不可切默认；其显式参数仍可用但研究上不推荐。
- 复现落盘：各臂 `artifacts/alphaagent/stacking/<run_id>/report.json`+`scores.parquet`；本报告原始整理 JSON 在 worktree `artifacts/ab_logs/target_ab_metrics.json`、`target_ab_4window_t2.json`；分析脚本 `artifacts/_tmp/ml_target_ab_analysis_20261218.py`、`target_ab_4window_20261218.py`、`gen_target_ab_report_20261218.py`。
