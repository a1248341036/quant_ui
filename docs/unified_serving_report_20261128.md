# 统一架构 serving 补全与跨架构实测：超额夏普 0.36→0.55

> 2026-11-28 · 分支 `feat/exclude-groups`（提交 3f94faf）
> 承接 `docs/ic_breadth_improvement_report_20261128.md` 的遗留项：
> unified 模型无 serving 路径 → 跨架构集成测不了。

## 一、改动

1. `train_ml_composite.py`：unified（非 split-models）训练完成后，把统一
   数据集包成单频段组（键 = `label_days` 节拍）复用 `fit_served_model`
   链路固化 `served_model.joblib`。
2. `--exclude-groups` 实验开关（split-models 下剔除频段组）。

## 二、实测结果（全部非 ST、月频、5万本金、真实成本 spread22/slip5/impact0.2）

### 20d 组剔除（无效，不启用）

| 配置 | OOS IC | OOS IR |
|---|---|---|
| tm18 基线（split，含 20d 组） | **0.0771** | 0.748 |
| tm18 + --exclude-groups 20d | 0.0734 | 0.784 |

20d 组虽自身 IC 低（0.0666），但对混合分数有分散贡献，组级剔除反而降 IC。

### 跨架构对比（干净 OOS 2025-01~2026-11）

| 通道 | 超额年化 | 超额夏普 | 回撤 |
|---|---|---|---|
| essplit（生产 split 模型 serving） | 6.59% | 0.362 | -24.5% |
| **esuni（unified serving）** | **12.76%** | **0.554** | **-21.3%** |
| esblend（两者 rank 平均） | 12.33% | 0.533 | -22.1% |

### 完整 OOS 窗口（2024-07~2026-11，月频 top10）

| | 生产 split | unified |
|---|---|---|
| 年化 | 9.95% | **30.50%** |
| 超额年化 | +6.74% | **+13.20%** |
| 夏普 | 0.50 | **1.06** |
| 最大回撤 | -24.3% | **-21.8%** |

⚠ 口径说明：两个 served 模型都训练至 2024-12-23，2024-07~12 段对双方均为
样本内；**干净对比以上表 2025+ 为准（0.362→0.554）**。

### 稳健性（2025+ 各 top_n / 频率，超额夏普）

| | essplit | esuni |
|---|---|---|
| monthly top5 | 0.252 | 0.574 |
| monthly top10 | 0.362 | **0.554** |
| monthly top20 | 0.203 | **0.743** |
| weekly top10 | 0.322 | **-0.220** |

月频三个 top_n unified 全面胜出；**周频 unified 崩塌（-0.22）**——unified
单模型分数更新慢，周频调仓只加成本不加信息。**必须月频调仓。**

## 三、解读

- unified 训练 OOS IC（0.068）低于 split（0.077），但那是 2023-2024 调优
  段、5 日 label 的 IC；组合层 2025+ 表现反转，说明 split 的 icir 混合权重
  （20d 组 0.25）在 2025+ 是净拖累，unified 的单一 5d 节拍更稳。
- 模型集成（rank 平均）仍不敌最优单模型——与上一报告 BR-3 结论一致：
  同特征源集成无效，但**架构选择本身**是有效杠杆。

## 四、建议（需用户拍板）

1. **模拟盘验证**：用 unified serving 建新模拟盘户（月频 top10，5万），
   与 #7（split serving）并行跑 1-2 个月，实盘口径验证后再考虑替换生产通道。
2. 若采纳，生产命令去掉 `--split-models` 即可（serving 已补全）。
3. 不建议周频使用 unified 分数。

## 五、复现

```powershell
# unified 训练（产出 served_model.joblib）
.venv\Scripts\python.exe scripts\train_ml_composite.py --eval-mode tuning --isolation strict ^
  --modes technical fundamental --scheme ml --model both --label-days 5 ^
  --train-months 18 --step-months 6 --purge-days 5 --warmup-days 250 ^
  --max-corr 0.6 --blend-weight icir --include-ml-increment ^
  --no-write-pred --gate-top-n 10 --gate-amount-q 0
# 出分 + 回测
.venv\Scripts\python.exe scripts\predict_ml_composite.py --model artifacts\alphaagent\stacking\20261128_131144\served_model.joblib --start 2024-07-01 --end 2026-11-24 --channel esuni
.venv\Scripts\python.exe scripts\long_window_backtest.py --start 2024-07-01 --end 2026-11-24 --freqs monthly --capitals 50000 --top-n 10 --channel esuni --out artifacts\alphaagent\stacking\full_oos_esuni.csv
```

产物：`artifacts/alphaagent/stacking/20261128_131144`（unified run，
含 served_model）、`full_oos_esuni.csv`、`ensemble_*.csv`、`robust_*.csv`。
