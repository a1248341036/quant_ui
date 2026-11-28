# 提高 IC 与提高 Breadth：可行方案与初步测试报告

> 2026-11-28 · 分支 `feat/ic-breadth-experiments`
> 背景问题：非 ST 重训模型 OOS IC 0.0771，月频 top10 实测年化超额 +6.74%，
> 与 IC×√BR 理论换算（≈6.4%）吻合——信号传导完整，瓶颈在信号量级与下注广度。

## 一、实验总览

| # | 实验 | 结论 | 证据 |
|---|---|---|---|
| IC-1 | 训练窗口消融（12/18/30 个月） | **18 个月是最优且是上限** | tm12 OOS IC 0.0597；tm30 被时间隔离锁死（mining_end 2022-12 后不足 30 个月） |
| IC-2 | 统一架构 vs split-models | split-models 更优 | 统一 0.0680 vs split 0.0771 |
| IC-3 | 采样节拍对齐（sample-step-days=5） | 无效且降 IC | 0.0596 vs 统一基线 0.0680 |
| IC-4 | 历史 13 次训练 IC 全景 | **IC 平台期 0.065~0.077，调参饱和** | 2026-10~11 全部 run 的 oos_ic |
| IC-5 | ST 依赖因子定位 | 无单一"ST 因子"，溢价分散在低价/流动性因子整体倾斜 | 含ST vs 非ST 模型权重迁移全部 ≤±0.012 |
| BR-1 | 同源分数账户层再切片（top5/10/20） | **无 breadth 增益** | OOS mo5+mo10 超额夏普 0.994 < 单 mo10 1.008（月采样口径） |
| BR-2 | 跨频组合（月+周） | 真分散，幅度 +7% | 六年 mo10+we5 0.823 vs 最佳单策略 we5 0.775；月↔周超额相关 0.65-0.75 |
| BR-3 | 双窗口模型分数集成（tm12+tm18 rank 平均） | **无效** | blend 0.353 < tm18 0.362 < tm12 0.370（同特征 → 误差相关） |

关键产物：
- `scripts/breadth_combine_test.py`（口径纪律：单策略与组合统一月频采样；总相关/超额相关分开报）
- 结果表：`artifacts/alphaagent/stacking/breadth_{oos,6y}*.csv`、`ensemble_*.csv`
- 训练 run：`20261128_115257`（tm12）、`20261128_121631`（unified）、`20261128_123256`（sstep5）

## 二、口径纪律（本报告数字的可信前提）

1. **月频采样统一**：单策略与组合指标都用 periods_per_year=12。日频采样的
   active 夏普含每日跟踪噪音会低估月频策略——初版脚本混用两种采样曾把
   mo5+mo10 虚报成"超额夏普 0.62→0.99"，修正后无增益。教训已写进脚本 docstring。
2. **非 ST**：所有回测/预测默认剔除 ST（用户 2026-11-27 定调）。
3. **真实成本**：spread 22bp + 滑点 5bp + 最低佣金 5 元 + impact 0.2。
4. 超额收益相关（非总收益相关）才是组合 IR 提升依据；总相关被共同 beta 抬高
   （mo5/mo10 总相关 0.96 vs 超额相关 0.89）。

## 三、IC 轨道结论：调参已饱和，提升必须靠新信息源

**已排除的路**（本报告 + 此前消融）：
- 训练窗口：12 太短、30 不可行、18 即最优
- 模型架构：统一 < split；采样对齐反而更差
- label：20 日已证伪（超额夏普 0.27）；5+20 融合六年失效
- 因子权重层：无 ST 因子可摘（IC-5）
- 组合层花活：行业/风险中性不生效、vol target、ADX、buffer、跟踪止损、score 加权全部已证伪

**剩余可行路径**（按性价比排序）：
1. **非 ST 池重挖因子**（推荐下一步）：现有因子库的 IC/交付门槛都在含 ST 样本上
   评出，ST 贡献混在其中。在挖掘端把评估宇宙换成非 ST 池后重新挖一轮，
   是唯一可能把 IC 平台从 0.077 抬到 0.10+ 的手段。
2. **20d 组瘦身**：split-models 的 20d 组 IC 0.0666/IR 0.51，49 个特征贡献低于
   5d 组（0.074/0.84）。测试去掉 20d 组或收缩其特征数——潜在小幅改进，需
   改 train 脚本加组过滤开关。
3. **另类数据源**：龙虎榜/北向/资金流/舆情——面板列已 232 列，但因子库几乎
   全是价量衍生，真正的"新信息"类数据尚未接入。工程量最大，天花板也最高。

## 四、Breadth 轨道结论：同一信号源的广度已经榨干

- 同源分数再切片：无效（BR-1）。
- 跨频组合：有效但有限（+7% IR，BR-2），且周频子策略 OOS 显著退化
  （we5 六年超额 22.0% vs OOS 仅 0.5%）——直接上实盘有体制风险。
- 同特征模型集成：无效（BR-3）。
- **推论**：有效 breadth 与有效 IC 指向同一件事——需要**互不相关的 alpha 源**
  （不同因子家族 / 不同数据源的独立分数）。有了第二个源，账户层等权组合的
  IR 提升公式（√(有效子策略数) 倍）才有的放矢。

**当前唯一值得执行的低风险组合改进**：模拟盘 #7（mo10）+ 周频小仓 we5 的
组合账户，六年证据支持（+7% IR、回撤 -41% vs -51%），但需接受周频腿的
OOS 退化风险。建议观察一个季度再决定。

## 五、复现命令

```powershell
# breadth（两个窗口）
.venv\Scripts\python.exe scripts\breadth_combine_test.py --channel demo --start 2024-07-01 --end 2026-11-24 --out artifacts\alphaagent\stacking\breadth_oos.csv
.venv\Scripts\python.exe scripts\breadth_combine_test.py --channel long6y_nost --start 2020-11-24 --end 2026-11-24 --out artifacts\alphaagent\stacking\breadth_6y.csv

# IC 消融（tm12；tm18 基线 = 生产 run 20261128_102434）
.venv\Scripts\python.exe scripts\train_ml_composite.py --eval-mode tuning --isolation strict ^
  --modes technical fundamental --scheme ml --model both --label-days 5 --train-months 12 ^
  --step-months 6 --purge-days 5 --warmup-days 250 --max-corr 0.6 --split-models ^
  --blend-weight icir --include-ml-increment --no-write-pred --gate-top-n 10 --gate-amount-q 0

# 双模型集成（rank 平均 + 同口径回测）
.venv\Scripts\python.exe scripts\predict_ml_composite.py --model <run>\served_model.joblib --start 2025-01-01 --end 2026-11-24 --channel tm12
.venv\Scripts\python.exe scripts\long_window_backtest.py --start 2025-01-01 --end 2026-11-24 --freqs monthly --capitals 50000 --top-n 10 --channel esblend --out artifacts\alphaagent\stacking\ensemble_esblend.csv
```

## 六、遗留项

- unified 架构无 served_model.joblib（只有 split-models 固化 serving）——跨架构
  集成实验因此未完成；如需补，要给 unified 加 serving 路径。
- 20d 组过滤开关未实现（IC-2 路径②）。
- 非 ST 池重挖：需在挖掘端（research_spec/评估引擎宇宙）落地非 ST 约束后
  跑整轮挖掘，属下一个大任务。
