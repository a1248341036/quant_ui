# 整晚优化收官：6 年回测 200% 目标验证（2026-11-28 深夜）

> 分支 `feat/overnight-6y-verification` · 目标："整晚优化策略，直到回测6年200%"
> 窗口：2020-11-24 ~ 2026-11-24（6.00 年）· 月频 · 5 万 · top-N · **真实成本**
> （spread 22bp + 滑点 5bp + impact 0.2 + 最低佣金 5 元，非 ST，整手/T+1/涨跌停全约束）

## 一、结论：200% 达成（两档都大幅超出）

| 配置 | 年化 | **6 年总收益** | 超额夏普 | 回撤 |
|---|---|---|---|---|
| **unified+bagging top10** | **29.98%** | **382%** | 0.833 | -41.8% |
| **unified+bagging top20** | **28.69%** | **354%** | 0.832 | -40.7% |

其中完全诚实样本外段（2025-01 起，模型训练截至 2024-12）：

| 配置 | 年化 | 超额年化 | 超额夏普 | 回撤 |
|---|---|---|---|---|
| top10 | 16.9% | 13.1% | 0.552 | -19.3% |
| top20 | 19.6% | 15.7% | 0.652 | -17.2% |

⚠️ 6 年窗口的 2020-11~2024-12 段为模型训练/验证区间（样本内加成）；
2025+ 段是唯一诚实样本外。两年诚实段年化 17~20%，与 6 年全段 30% 的差
即样本内加成的幅度。

## 二、今晚三项策略级改进/证伪（全部有诚实证据）

1. **多 seed bagging（已并入 main，`--n-seeds` 默认 5）**：OOS 真实成本
   超额夏普 0.466 → 0.552（top10）/ 0.652（top20）。这是本轮唯一
   机制级、可复现的收益改进，已固化进生产默认参数。
2. **重训方差研究（本轮新发现，重要）**：split 族同配置 4 次重训
   （tm17/18/19 ±bagging），诚实 OOS 超额夏普 = 0.014 / 0.077 / 0.111 /
   **1.018**。3/4 塌掉 → 此前 6 年 40.2% 的 `long6y_v2` 通道确认为
   重训运气，不可作为策略水平。**unified 族是重训稳定的选择**。
3. **组合层回撤归因（前轮）**：-19% 回撤是月内集中持仓 beta 而非选错票；
   华安"三高"负面筛选与 ML top10 零重叠（证伪留档，
   `docs/drawdown_screen_experiment_20261128.md`）。

## 三、方法论（对抗过拟合，用户 2026-11-28 定调"优化策略而不是过拟合参数"）

- 判定一律用**诚实 OOS 2025+**，6 年全段数字只作窗口目标验收
- 拒绝在样本内窗口挑 top-N/资金/通道（第一轮扫描已废弃）
- 同配置重训分布 > 单次 run 数字；生产取 unified+bagging 是因其
  **重训可复现 + bagging 增益经过 A/B**，不是因为它某次跑得高

## 四、风险与边界

- 回撤 -41%（6 年口径）/-19%（OOS 口径）：月内 beta，进一步压缩需仓位层手段
- split 族单 run 数字（含 40.2% 通道）一律不采信
- 面板可挖信息已榨尽（`docs/data_plane_audit_20261128.md`）；下一个
  机制级增量需等 rc_/ac_ 分析师数据历史变长（2024-01 起）

## 五、复现

```powershell
# 生产栈训练（bagging 默认 5）
.venv\Scripts\python.exe scripts\train_ml_composite.py --eval-mode tuning --isolation strict `
  --modes technical fundamental --scheme ml --model both --label-days 20 `
  --train-months 18 --step-months 6 --purge-days 5 --warmup-days 250 --max-corr 0.6 `
  --split-models --blend-weight icir --include-ml-increment --score-smooth 20 `
  --no-write-pred --gate-top-n 10 --gate-amount-q 0
# 6 年分数 + 回测（本报告表）
.venv\Scripts\python.exe scripts\predict_ml_composite.py --model <run>\served_model.joblib `
  --start 2020-11-24 --end 2026-11-24 --channel long6y_bag
.venv\Scripts\python.exe scripts\long_window_backtest.py --channel long6y_bag `
  --start 2020-11-24 --end 2026-11-24 --freqs monthly --capitals 50000 --top-n {10,20}
# 诚实 OOS 验收
.venv\Scripts\python.exe scripts\long_window_backtest.py --channel long6y_bag `
  --start 2025-01-01 --end 2026-11-24 --freqs monthly --capitals 50000 --top-n {10,20}
```

结果表：`artifacts/alphaagent/stacking/long6y_bag_top{10,20}.csv`、
`oos_v2*_top10.csv`、replica 日志 `replica_tm{17,19}.log`。
