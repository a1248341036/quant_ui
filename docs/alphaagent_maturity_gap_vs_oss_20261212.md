# 与成熟开源量化栈的能力差距盘点（2026-12-12）

> 触发问题：「和市场上成熟项目对比还有哪些可以提升，或者逻辑上有没有逻辑错误导致结果错误」。
>
> **本文的口径声明**：对比对象的能力清单来自各自**公开文档 / API 表**，不是逐行读源码。
> 本项目侧的每一条「现状」都写了可核对的落点（文件 / 函数 / 文档节号）；凡给数字的都是
> 已在本仓库实测过的读数，不引外部基准数字。**本文不新增缺陷编号**——它盘点的是「缺能力」，
> 不是「读错了数」；缺陷链见 `docs/alphaagent_defect_index.md`。
>
> 排序判据只有一条：**这一项补上，会不会让某个判读结论变**。会 → P0；不会（工程/效率）→ P1；
> 已被本仓库实测否掉的 → 单列「不要再对标」，避免换一个库的名义重开已经证伪的方向。

---

## 一、对标对象与选取理由

| 项目 | 取它做对照的理由 | 本文取用的能力面 |
|---|---|---|
| **qlib**（Microsoft） | 唯一与本项目形态最接近的「表达式因子 + 数据层 + 回测 + 滚动训练」全链路 | `Alpha158/360` handler、`DataHandlerLP` 处理管线、`RollingGen` 滚动窗、`qlib.backtest`（nested decision + `Exchange` 成本/涨跌停）、`qrun` 声明式工作流、`qlib.workflow.online`（`OnlineManager` 滚动推理）、`qlib.contrib.report` 报告 |
| **mlfinlab**（López de Prado 体系） | 统计判据的正确形态全部在这里，且是本项目缺得最多的那一层 | `backtest_statistics`（PSR / DSR / MinTRL）、`backtest_overfitting.cscv`（PBO）、`cross_validation`（PurgedKFold + **embargo**）、`sample_weights.uniqueness`、`labeling`（meta-labeling / trend-scanning）、`features`（frac diff、CUSUM 结构断点）、`codependence`（denoise / detoning）、`portfolio_optimization`（HRP / NCO）、`feature_importance`（MDA/MDI/SFI） |
| **vectorbt** | 参数网格与撮合层的工程形态，以及「敏感性矩阵」怎么当一等公民 | numba 向量化回测、参数广播、`rolling_split` / `split_kfold`、`from_signals` vs `from_orders` 两种撮合层、`stats(group_by=...)` |
| **alphalens / empyrical / quantstats** | 单因子 tear sheet 与指标字典的行业默认形态 | `get_clean_factor_and_forward_returns`（分位分桶 + 前向收益对齐）、IC 分解 / 分位收益 / 换手 / 行业市值中性对齐、指标字典 |

---

## 二、能力矩阵

图例：**●** 有且已在本仓库实测过；**○** 有但形态不同；**—** 没有。

| 维度 | 本项目 | qlib | mlfinlab | vectorbt | 差距定性 |
|---|---|---|---|---|---|
| 因子表达式 DSL | ● `alphaagent/dsl/`（parser + operators + numba accel） | ● | — | — | 平手 |
| 数据层 / panel 缓存 | ● `alphaagent/data/`，签名缓存 `panel_v11_*` | ● PIT DB | — | — | 平手（PIT 未审计，见 P1-3） |
| 冻结 profile 评估引擎 | ● `alphaagent/factor/evaluation/` | ○ | — | — | **本项目更细** |
| 向量化参数网格 | ○ `scripts/probe_gate_matrix.py`（10 臂，一次性） | ○ | — | ● `stats(group_by)` | P1-5 |
| Walk-forward 切分 | ● `--train-months/--step-months/--purge-days` | ● `RollingGen` | ● `PurgedKFold` | ● `rolling_split` | 缺 embargo，P0-3 |
| **样本重叠权重** | ● `--sample-weights uniqueness`（默认 `none`，A/B 未跑） | — | ● `uniqueness` | — | 已落码（§70.240） |
| **真样本外池（滚动训练后只在未见段打分）** | ● `out_dir/oos_pool.parquet` + `report["oos_pool"]`（裁决窗口中位 0.50 年，§70.25） | ● `OnlineManager` | ○ | ○ | 已落码（§70.239） |
| PBO（cscv） | ● `pbo.py`（真实数据跑过，§70.54/§70.55） | — | ● | — | **本项目已对齐，qlib 都没有** |
| DSR / PSR / MinTRL | ● `significance.py`（`DSR_CONFIDENCE=0.95`） | — | ● | ○ `qs` 代理 | `N_eff` 已落码（§70.237） |
| 单因子交付门 | ● `delivery_criteria` + 三门已降级为记录量（§70.21） | ○ | — | — | **本项目更保守** |
| 否决器（底部剔除） | ● `stacking/veto.py`（方向有据，§70.24） | — | — | — | **本项目独有** |
| 成本口径 | ● 事后分账 `trades_detail.fee`（§70.32）+ 零成本重跑分解 | ○ `Exchange` 费率 | — | ○ 费率 | **本项目更硬** |
| 撮合层 | ○ 单一 `core/engine/simulate.py` | ● nested decision | — | ● signals/orders 双模式 | P1-2 |
| 组合优化 | ○ `risk_parity` 已坏并静默退化等权 | ○ | ● HRP / NCO | ○ | 见「不要再对标」 |
| 报告 / tear sheet | ○ 自研 `format_one_page_report` + 面板 | ● `contrib.report` | — | ● `stats` | P1-1 |
| 声明式工作流 | — 长命令行 + `bench_meta.json` | ● `qrun` yaml | — | — | P1-4 |
| 在线推理服务 | — 每周手工推分数 | ● `OnlineManager` | — | — | P1-6 |
| 口径考古 / 缺陷纪律体系 | ● 284 条缺陷 + 283 条纪律（`alphaagent_defect_index.md`） | — | — | — | **本项目独有** |

---

## 三、P0：会改变判读结论的五项

### P0-1 没有真样本外池（最贵的一项）（已落码，2026-12-12；长度欠账仍开放）

- **现状**：`scripts/train_ml_composite.py` 的 walk-forward 只产出**折内**指标；`--eval-mode blind_test`
  是「定稿后一次性消费」的终审通道（盲测段单次消费纪律），**不能当日常评估用**。
  结果是 §70.25 的读数：86 个历史 run 的裁决窗口中位 **0.50 年**、`SE(年化超额)` 中位 **50.7pp**、
  **84/86（98%）|z|<2**。所有「效果太差」的判断都建在这样一批读数上。
- **成熟做法**：qlib `RollingGen` + `OnlineManager` 把「每一折只用折前数据训练、只在折后未见段打分」
  固化成产品形态；结果是一条**跨折拼接**的净值/IC 序列，而不是折内指标的平均。
- **落点**：`train_ml_composite.py` 的 fold 生成处 + 新增 `oos_pool.parquet`
  （列：`date, code, score, fold_id, is_oos`），跨折合并成一条序列后再进 `resolution_stats` / `pbo`。
- **验收判据**：①`oos_pool` 里每一行的 `date > 该 fold 的 train_end + embargo`；②跨折拼接序列长度
  ≥ 3 年；③同一批超参下，拼接序列的 z 与「折内指标平均」的 z **不一样**（不一样才是修好了，
  一样说明还在读折内）。
- **成本**：一次性约 5 折 × 18 分钟训练 + 面板命中缓存（`keep_columns=("close","amount")` +
  `include_fundamentals=True`，实测 5.3s / 峰值 2.27GB）。
- **已落地（§70.239 / 缺陷 NC）**：新增 `build_oos_pool` / `_pool_ic` / `oos_pool_summary`，
  落 `out_dir/oos_pool.parquet` + `report["oos_pool"]`（split 与非 split 两处都接），
  池列 `date, code, score, fold_id, is_oos, train_end, gap_days, row_pos`；两折 OOS 重叠或
  `gap<1` 一律抛 `ValueError`。**实测**：默认命令池 620,368 行 / 123 天 / 1 折；
  `--train-months 6` 池 1,826,011 行 / 365 天 / 3 折、gap 全 20 ⇒ 池化 IC **+0.07732** vs
  折均值 **+0.07657**、池化 z **+10.06** vs 折内 z 均值 **+7.29**；
  **默认口径池化值与旧标量逐位相同（0.07731502768805214）⇒ 这次修的是可审计性，不是抬高读数**。
  回归 `tests/test_stacking_oos_pool.py`（13 项）。
- **仍未达标的判据②**：`meets_3y` 在现行隔离口径下**不可达**（tuning 面板止 2024-12-31、
  `mining_end` 不晚于 2022-12-31 ⇒ 可用样本外上限 **2.00 年**）。如实记账，不假装达标；
  要满足只能改隔离口径或延后 `mining_end`，属另一件事。

### P0-2 DSR 的试验次数没有去重（`N_eff`）

- **现状（2026-12-12 已落地，§70.237）**：`significance.py::deflated_sharpe` 原先的 `n_trials`
  只能用 run 个数。§70.55 实测：所谓「86 run」不是 86 次独立试验——逐位相同的 `scores.parquet`
  去重后 A 簇 **32→26**、B 簇 **10→7**（本轮按 51 份真实 `scores.parquet` 实测 `n_raw=51`、
  `n_eff=42`、重复组 `[3,2,2,2,2,2,2,2]`）。
  **方向必须写对**：`E[max SR]` 随 `N` **单调递增** ⇒ 把 `n_trials` 填成 raw（更大的 N）会
  **高估** `E[max SR]`，从而**压低（过头惩罚）** DSR，不是「低估 / 高估 DSR」的反向。
  实测 42 vs 51：`E[max SR]` **1.8981 vs 1.9601**（超额口径，Δ −0.0620；绝对口径 2.9542 vs 3.0319），
  DSR 因此**上升** +0.0005~+0.0363。⇒ 它是**数值修正、不是结论修正**：8 组读数裁决翻转 **0** 次，
  没有任何 run 越过 `DSR_CONFIDENCE=0.95`，**不许当「效果变好」引用**。
- **成熟做法**：mlfinlab 的 DSR 文档明确要求 `n_trials` 是有效独立试验数；多重比较的分母必须是
  独立试验，不是「跑过几次脚本」。
- **落点（已实现）**：`alphaagent/factor/stacking/significance.py` 新增 `trial_fingerprint()` /
  `count_effective_trials()`（**逐位哈希去重**，`sha256` over `struct.pack("<d")`，`TRIAL_FP_DIGITS=12`；
  不指纹化的条目按独立计——纪律 240 口径）+ `deflated_sharpe(n_trials_effective=…)`；
  `scripts/train_ml_composite.py --dsr-trials-n-eff`。**去重必须逐位精确，不许用「相关 >0.99」近似**
  （纪律 254 同族：近似会把真实假设折掉，方向偏向显著）。
- **验收判据（已兑现）**：报告里同时出现 `n_trials / n_trials_effective / dsr / dsr_at_raw_trials` 四格，
  `n_eff + n_duplicate == n_raw` 恒成立；回归锁住「`n_eff < n_raw` ⇒ DSR 反向变化」且
  「`n_eff > n_raw` 被拒」。回归 `tests/test_stacking_significance_dedup.py`（17 项）。
- **成本**：小（无需重训，读侧一次性读 51 份 `scores.parquet` 即得）。

### P0-3 训练折缺 embargo（只有 purge）

- **现状（2026-12-12 已落地，§70.238）**：`--purge-days 5` 只把**标签窗口与训练段重叠**的样本剔除；
  `embargo` 这个概念此前**只出现在 `scripts/full_period_sharpe.py:148`（硬编码 20 天）**，
  alphaagent / core 全目录零命中。两者语义不同：purge 剔「标签跨边界」的样本，
  embargo 剔「训练段末尾与测试段头部近似重复」的样本（60 日均量/20 日波动这类长窗口特征）。
  **mlfinlab 的 embargo 原义是「测试段之后」的训练样本；本仓库是严格 forward-only，那半个语义不存在**
  ——可移植的是「边界带」这半个，照抄原文会得出「本仓库没有 embargo 需求」的错误结论。
- **成熟做法**：mlfinlab `PurgedKFold(n_splits, embargo)`，两个都要。
- **落点（已实现）**：`model.py::walk_forward_splits(embargo_days=…)` + `EMBARGO_DAYS_DEFAULT=0`
  （配置中心常量）+ `WalkForwardFold.gap_days`（**实际**间隔，按交易日网格量）；
  `split_fusion.build_frequency_folds(embargo_days=…)` **独立透传**（不并进「最慢组标签期」那个 purge）；
  `scripts/train_ml_composite.py --embargo-days` + 四处折生成全传参 + `report["fold_gap"]`
  （`required_days / actual_gap_days / actual_min_days / satisfied`）。
- **验收判据（已兑现）**：每个 fold 满足 `val_start − train_end >= max(purge_days, embargo_days)`，
  报告打印并落盘实际间隔；`embargo_days=0` 时与旧实现**逐折逐日相同**（6 折锁死）。
  回归 `tests/test_stacking_walkforward_embargo.py`（17 项）。
- **实测成本**：真实交易日历下 `embargo` 0→20→60 时**折数与 OOS 窗口一位不变**，训练样本只少
  15 / 55 行（第一折 255 行的 5.9% / 21.6%）⇒ A/B 很便宜。
- **缺省仍是 0**：`embargo > 0` 对 OOS IC / 折级 SE 的影响**未实测**，改默认属改口径，需单独 A/B。
- **成本**：小（已交付）。

### P0-4 前向收益重叠 ⇒ 有效样本数被高估（已落码，2026-12-12；默认仍关闭）

- **现状**：`--label-days 5` 的标签在相邻样本间**重叠 4/5**；`--sample-step-days` 缺省是日频全量。
  于是「样本数 N」与「独立观测数」差一个 √5 量级的因子，IC 的 t 值、fold 的 SE 全部偏乐观。
  本项目已经在别处吃过同类亏（§70.25「裁决窗口中位 0.50 年」/ 纪律㉞「分子分母必须同源」）。
- **成熟做法**：mlfinlab `sample_weights.uniqueness` — 每个标签的**平均唯一性**当样本权重
  （重叠越多权重越低），并在报告里给出 `n_samples_raw / n_eff_uniqueness`。
- **已落地（§70.240 / 缺陷 ND）**：`overlap_sample_weights(dates, codes, horizon)` 按 mlfinlab 语义
  算窗口平均唯一性（`mean_t 1/c_t`），均值归一到 1；`sample_weight_summary` 落
  `report["sample_weights"]`；`--sample-weights {none,uniqueness}`，默认 `none`；Ridge/LGBM
  两个分支都走 `_fit_model`，权重全等时**不传** `sample_weight` ⇒ 与历史 run 逐位相同（回归锁）。
- **实测的关键结论（必须一起读）**：真实面板 5,820,963 行 / 1,273 天 / 5,304 只，
  `horizon=5` 平均并发数 **4.988** ⇒ **独立观测上界只占行数 20.0%**（`horizon=10` 为 10.0%）；
  但权重 p1~p75 全在 0.990~0.996、被放大 2 倍以上的行只占 **0.212%**、被压到半权以下 **0%**
  ⇒ **这个加权在稳态密集面板上近似空转**。真正被区分的是窗口边缘/停牌/上市退市处。
  另外池化 IC 的 `n` 是**天数**（361）不是行数 ⇒ 本诊断不给 IC 的 z 打折，别混读。
- **验收判据**：①报告落两个**不同名字**的等效样本量——`n_eff_overlap`（重叠上界，事实读数）
  与 `n_eff_kish`（权重离散度，尺度无关）；②flat 权重逐位退化为旧口径（回归锁）；③A/B 未跑
  ⇒ **不进默认流程**（第三节已说明预期差异极小，优先级低于 P0-5）。
- **成本**：中（已交付代码；A/B 一次训练，未做）。

### P0-5 超参敏感性没有一等输出（已落码，2026-12-12，§70.241 / 缺陷 NE）

- **原状**：`pbo.py` 已经吃 `(T, M)` 日收益矩阵，`scripts/probe_gate_matrix.py` 已经能做 10 臂，
  但**这两件都是探针级**：`report.json` 里没有「参数 × 指标」的敏感性表，读者看不到
  「换个 top_n 结论会怎样」。§70.30 的名数矩阵就是这样一次性的。
- **成熟做法**：vectorbt 把参数广播做成语言特性，`stats(group_by=参数)` 直接出敏感性矩阵。
- **已落地**：`pbo.py` 新增 `_arm_stats` / `sensitivity_table` / `format_sensitivity_line`，
  `train_ml_composite` 接 `--sensitivity-top-n` / `--sensitivity-bands`（**缺省不跑**，
  两个都空 ⇒ 历史 run 逐位不变），逐臂重跑 `run_engine_gate`（`ruler_source="ml_sensitivity"`）
  落 `out_dir/sensitivity/<arm>.parquet`，再从各臂 `nav.parquet` 反推每日超额拼成 `(T, M)`
  ——**同一个矩阵对象既喂 `cscv` 又喂 `sensitivity_table`**（`n_arms` 与 PBO 的 `M` 不一致
  直接抛 `ValueError`）。
- **真实语料首测**（run `20261212_020929`，2023-07-03~2024-12-31 / 366 期 /
  6 臂 = `top_n{5,10,20} × band{0.20,0.25}`）：最好 `n5_b0.20` 年化 **+6.51%** / 夏普 0.437 /
  回撤 −18.79%，中位 `n10_b0.20` −0.30% / 0.054，最差 `n20_b0.20` −2.48% / −0.117；
  夏普极差 0.554、`best − median` 0.383、**PBO 0.621**（S=16 / 12,870 分法 / OOS 名次中位 4）。
- **三条必须一起读的结论**：①**参数敏感性 ≫ 效应量**（`top_n` 5→20 让超额年化走 8.99pp，
  而 §70.53 四窗 z 只有 +0.43~+0.91 ⇒ 挑错一格大于整个 alpha 假设）；②**`no_trade_band`
  是阶梯不是旋钮**（`floor(band·top_n)` ⇒ `n5_b0.20 = n5_b0.25`、`n10_b0.20 = n10_b0.25`
  净值逐位相同，6 臂只有 4 条独立净值；被区分的是 `n20`：−2.48% vs +4.05%）⇒ 表里带
  `duplicate_arms` 分组并在人话里印「实际只有 N 条独立净值」；③**PBO 不可跨 M/T 比大小**
  （§70.54 的 14 臂/747 期是 0.318，这里 6 臂/366 期是 0.621；纯噪声 T=256/M=8/S=8 均值 0.418）。
- **口径告警**：该次面板 `is_st` 全 0、无 ST 来源 ⇒ 引擎按 §70.44 告警降级（`exclude_st`
  不生效），绝对数**不得**与 §70.53 四窗表同表；结论是三行读数的形状与网格方差。
- **剩余**：`label_days` 维度未进网格（换 `label_days` 需重训，属新一次训练成本）。
- **成本**：中（6 臂几分钟；14 臂历史实测 ≈70 分钟单核）。

---

## 四、P1：不改结论，只改工程与可读性

| 编号 | 差距 | 落点 | 说明 |
|---|---|---|---|
| P1-1 | 单因子 tear sheet（分位收益 / IC 分解 / 换手 / 行业市值对齐） | `alphaagent/factor/evaluation/tear_sheet.py` + `scripts/factor_tear_sheet.py` | **已落码 2026-12-12**：纯函数 `factor_tear_sheet` 出五块读数（分位前向收益 / 单调性 / top−bottom / 逐日 IC / 成分重叠 / 行业市值画像），HAC 与逐日 IC **复用** `stacking.dataset.ic_significance`、`daily_spearman_ic`（模块里 `sqrt` 零命中，测试锁住「没有第二份 mean/std·√n」）；CLI 只 `pd.read_parquet` 指定列、**从不调面板加载器**（缓存文件缺失退 2，不回落全量）。口径边界写进 docstring 与屏上：`t_hac` 只是分辨率不是裁决、`fwd_ret` 由调用方给且是重叠标签、`turnover` 只是成分重叠代理、缺列 ⇒ `exposure=None` 不许 0 顶替。回归 `tests/test_factor_tear_sheet.py`（18 项）。**未做**：中性化/残差 IC（要走风险模型） |
| P1-2 | 撮合层可插拔（向量化 signals 模式） | `core/engine/` | 现在只有一条 `simulate.py`；注意 `§70.31` 买入预算已修，别把旧读数带回来 |
| P1-3 | PIT（point-in-time）审计 | `alphaagent/data/` | **已落码 2026-12-12（§70.249 / 缺陷 NJ）**：`scripts/audit_pit_fundamentals.py` 三段式（数据面 / 第三方独立重算对账 / 存量缓存实证）+ 严格次一日锚点修复；实测公告日落在交易日上的记录占 43.5116%、受影响面板行 6.6879% |
| P1-4 | 声明式工作流 | 新 yaml loader | 当前是长命令行 + `bench_meta.json` 部分落盘 |
| P1-5 | 参数网格的官方入口 | 见 P0-5 | 与 P0-5 同一件事，工程侧（CLI 入口已落码，`--sensitivity-top-n/--sensitivity-bands`） |
| P1-6 | 在线/滚动推理服务 | `scripts/ml_weekly_ops.py` 延伸 | 现在每周手工推分数；qlib 有 `OnlineManager` |

---

## 五、已被本仓库实测否掉的方向：不要以「对标」的名义重开

这四条都是这个仓库花真实算力证伪过的，换一个开源库的名字不改变证据。

| 方向 | 结论与出处 |
|---|---|
| 组合内加权（HRP / NCO / risk parity 类） | §70 系列已证伪；`risk_parity` 在本仓库实现**已坏并静默退化为等权** ⇒ 引入 NCO 前必须先把「组合内加权」这条**整体**重新裁决，成本远高于收益 |
| 择时门 / 止损止盈 / 动态触发调仓 | 36 条已全部实测证伪（`AGENTS.md` ens9 段）；共同病根是「收益来自风格、回撤来自 β」 |
| 提高分散度 / 加腿 | §70.30 名数矩阵：名数 4.88→24.06 时 `SE(超额)` 只在 48~56pp 徘徊、无单调趋势 |
| 缩池解锁容量 | §70.40 固定池对照一上就全塌（+9.19%→+3.94%、t=+0.03） |

**反过来**：以下四项本项目**已经超过**对标对象，不要为了「对齐 qlib / vectorbt」而回退——
① PBO 在真实数据上跑通过（qlib、vectorbt 都没有）；② 成本用 `trades_detail.fee` 事后分账，
比费率近似硬；③ 单因子否决器（底部剔除，`p=0.0005`）成熟库都不做；④ 285 条缺陷 + 纪律体系的
口径考古资产。

---

## 六、下一步排序（按「单位成本能改动的判读数」）

1. ~~**P0-2 `N_eff`**（小、无需重训、直接改 DSR 判读）——先做这个。~~
   **已完成 2026-12-12（§70.237）**：`trial_fingerprint` / `count_effective_trials` +
   `deflated_sharpe(n_trials_effective=…)` + `--dsr-trials-n-eff`；实测 51→42、
   `E[max SR]` −0.0620、DSR 上升 0.0005~0.0363、**裁决翻转 0 次**。
2. **P0-3 embargo**（小、与 P0-1 同一处代码）——**已落码（§70.238）**，缺省仍 0、A/B 未跑。
3. **P0-1 真样本外池**——**已落码（§70.239）**，`oos_pool.parquet` 已产出；长度判据②仍欠账。
4. **P0-4 样本重叠权重**——**已落码（§70.240）**，缺省 `none`；实测权重近似空转（见该节）。
5. **P0-5 敏感性表**——**已落码（§70.241）**：`pbo.py::sensitivity_table` +
   `train_ml_composite --sensitivity-top-n/--sensitivity-bands`（缺省不跑）；真实 6 臂首测
   夏普极差 0.554 / PBO 0.621 / 6 臂只有 4 条独立净值。P0 五项至此全部有代码。
6. **P1-1 tear sheet**——**已落码 2026-12-12**（`alphaagent/factor/evaluation/tear_sheet.py`
   + `scripts/factor_tear_sheet.py`）。它是**读数的形状**工具，不是新判据：能把「这个因子赚的
   是什么钱、分位是否单调、两端差多宽、成分是否大换血」一次读出来，但 `t_hac` 明确不作
   显著性裁决（裁决渠道仍是组合层净值），也不做中性化。
7. **P1-2 撮合层可插拔** 与 **P1-6 在线推理** 仍是空档；P1-4/P1-5 只是工程形态，不动判读结论。

**一句结论**：本项目的**统计判据层**已经不难看（PBO / DSR / MinTRL / 分辨率 z / 敏感性表都有），
真正缺的是**「这些判据喂进去的样本是不是独立、是不是样本外」**——即 P0-1 到 P0-4 这四件事。
换句话说：不是尺子不够多，是**被量的东西还没被量对**。这与 §70.55 结尾那句
「下一件该做的是真样本外池，不是再挑一个 run」是同一个判断。P0-5 落地后新增的读数反而更硬：
**参数网格方差（`top_n` 5→20 走 8.99pp）比 alpha 效应量（四窗 |z|≤0.95）大一个量级**
⇒ 在网格方差收窄之前，任何「调参调好了」的说法都不成立。
