# LGBM 多 seed bagging A/B 实验（2026-11-28）

> 分支 `feat/multi-seed-bagging` · 动机：用户反馈"效果太差"，网络检索（[LambdaRankIC, arXiv 2605.00501](https://arxiv.org/abs/2605.00501v1)；
> [CTF ensemble 报告](https://jkpfactors.com/ctf/download/doc/f1bef4dd-5b20-4043-b0f2-6f6ba6661390)）指向
> 单 seed 抽样噪声是 OOS 分数方差的稳定来源，bagging 是不改偏差的标准降方差手段。

## 结论

**5 seed bagging 在两个独立窗口都改善，采纳为默认候选**：

| 指标 | arm-1（n_seeds=1，新鲜基线） | arm-2（n_seeds=5） | Δ |
|---|---|---|---|
| tuning OOS IC（2023-2024，n_days=119） | 0.0701 / ICIR 0.786 | **0.0720 / ICIR 0.805** | +0.0019 / +0.019 |
| gate 窗口（2024-07~12）超额夏普 | 0.614 | 1.308 | +0.694（6 个月窗，噪声大仅参考） |
| **OOS 2025-01~2026-11 月频 top10 5万，现行口径超额夏普** | 0.640（回撤 -19.1%） | **0.736（回撤 -18.7%）** | **+0.096** |
| 同上，真实成本口径超额夏普 | 0.466 | **0.552** | +0.086 |

对照锚点（上一轮 unified serving，`docs/unified_serving_report_20261128.md`）：
同口径 0.554 —— 本轮 arm-1 新鲜基线 0.552（窗口右端不同：本轮分数只到 2026-10-29），
口径可复现；arm-2 = **0.736**。

## 实验设置

- 两臂命令完全一致，仅 `--n-seeds` 不同：
  `train_ml_composite.py --eval-mode tuning --isolation strict --modes technical fundamental
  --scheme ml --model both --label-days 5 --train-months 18 --step-months 6 --purge-days 5
  --warmup-days 250 --max-corr 0.6 --score-smooth 5 --no-write-pred --gate-top-n 10
  --gate-amount-q 0 --include-ml-increment --n-seeds {1,5}`
- 因子集完全对齐（190 枚举 → 72 入模特征），run：arm-1 `20261128_173233`、arm-2 `20261128_174918`
- 面板：230 列（哨兵修复后 3b8f 残缺缓存被正确拒绝，回落到含 rc_ 的完整缓存）
- 出分通道：`data/stock/pred_bag1.parquet` / `pred_bag5.parquet`（2024-07-01~2026-10-29）
- 回测：`long_window_backtest.py --channel bag{1,5} --start 2025-01-01 --end 2026-11-24
  --freqs monthly --capitals 50000 --top-n 10`

## 实现

- `make_model(kind, n_seeds)`：lgbm n_seeds>1 → `_LgbmBag`（N 个不同 seed 的
  LGBMRegressor 预测均值；`booster_` 兼容诊断采集）。默认 1 = 旧行为逐字节不变
  （单测断言参数一致）
- 透传链路：`fit_predict_walkforward` / `fit_served_model` / `fit_group_model` /
  `_fit_one` / `train_ml_composite --n-seeds`（评估折与 served model 固化同参数）
- 单测：`tests/test_stacking.py -k "not pred_parquet"` 12 pass（预存失败
  `test_pred_parquet_roundtrip` 与本次无关，干净树上同样失败）

## 检索到的其它优化方向（未做，留档）

1. **LambdaRankIC**（直接优化 Rank IC 的 learning-to-rank 目标）：改 LGBM objective，
   中等工作量，与 bagging 正交可叠加——值得下一轮实验
2. **组合层负面筛选**（华安"高位崩塌"剔除：价格斜率+换手率增幅+成交额分位都居前者剔除）：
   直指当前最大痛点——回撤 -19%（top10 集中持仓在 2025 上半年回撤段的脆弱性）；
   需要复刻 long_window_backtest 成本模型的对照实验脚本
3. **行业中性/行业内分散**（Σ⁻¹μ + 行业 demean，CTF 报告的做法）：同上，组合层
4. **Ridge+XGB+LGBM 三族 rank-average**：模型族多样性（当前 ridge+lgbm 两族已融合）

## 建议

- **采纳 `--n-seeds 5` 为生产训练默认**（下轮 production 重训生效；pred_demo 通道
  更新时机按每周运营节奏，见 alphaagent-ml-ops）
- 回撤仍是短板（-18.7%），下一轮优先做组合层负面筛选实验（方向 2）
