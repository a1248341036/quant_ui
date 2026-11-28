# 数据面盘点：232 列里还有什么没被用（2026-11-28）

> 分支 `feat/data-plane-audit` · 目标：检查数据面还有没用的吗，继续改善。
> 结论先行：**面板可挖信息基本已被既有挖掘榨尽（与 4.D 实测边界地图一致）；
> 唯一真正的新信息源是 rc_/ac_ 分析师预期数据，2024-01 起才有历史，
> 当前无法过挖掘训练门槛（train 2020-2022 全空），已加哨兵保证未来可用。**

## 一、盘点方法

- 面板列清单：`artifacts/panel/cache/panel_v11_d0ce05c81aeb1493_all.parquet`（232 列，
  2019-10~2026-11，2026-11-26 构建）。
- 因子表达式引用统计：factorzoo 全库 805 条表达式的 `$field` 引用 vs 面板列，
  排除 label/掩码/索引列 → **115 列从未被因子引用**。
- 覆盖率按窗口：`scripts/diag_analyst_coverage.py`、`scripts/diag_data_plane_prescreen.py`。

## 二、未用列分层（按可用性）

| 层 | 列族 | 覆盖 | 结论 |
|---|---|---|---|
| **新信息源** | rc_*/ac_*（研报预期/一致预期，14 列） | rc_ 2024-01 起（17%→61%→66%），ac_ 2025 起且仅 ~6-11% | 历史太短，无法过挖掘 train/val 门槛；**2026-11-23~26 才回补进数据湖**，此前构建的面板缓存全部缺失 |
| 已测死（4.D 地图） | inst_ 细分（mv/count by 类型）、mgn_short_sell_vol、th_、unlock_days_to_next、ds_delay、div/ff_medium/bt 原始值 | 多数全历史 50-99% | 预筛 |IC| 0.002~0.039，低于月频 IC 门 0.053；与 4.D「解禁/两融/机构/股东族无 alpha」一致 |
| 原始低层列 | funda_ 未用 40+ 列（roic/gross_margin/…）、pe/ps/dv_ratio 等 | 全历史 | 属已挖掘机制族的原料细分，4.D 判定基本面机制族已穷尽 |

### 预筛明细（val 2023-2024，月频 rank-IC vs 20d 前瞻，未中性化，n≈10 个月）

```
factor                n_m  IC_mean  ICIR_ann
unlock_near           10  -0.0394   -4.570   # 解禁临近（4.D 已判死，val 段同样弱）
th_top10_chg          10   0.0235    2.637   # 股东集中度变化（同族 t3_hd_hconc 已在库）
ds_delay              10   0.0154    2.264   # 披露延迟（样本太短，不达门）
short_press           10  -0.0309   -0.860   # 融券压力（两融族 4.D 已判死）
mgn_buy_ratio         10  -0.0139   -0.703   # 融资买入占比（同上）
inst_ratio_chg        10   0.0010    0.057   # 机构持仓变化（4.D 已判死）
```

样本仅 ~10 个月且未过 train 段验证、未中性化——按收敛止损纪律**不提交**。

## 三、发现的基础设施缺陷（已修复）

**research_views 插件无哨兵列**：`_FUNDAMENTAL_SENTINEL_COLUMNS` 覆盖了龙虎榜/两融/
机构/快报等 12 个插件，唯独没有 research_views。2026-11-23 构建的 tuning 训练缓存
（`panel_v11_3b8f4f0b71f66c4a`，2021-04~2024-12，214 列）在分析师数据回补**之前**固化，
rc_/ac_ 整族 + idx_ 4 列缺失，且因无哨兵**每次训练都被静默命中**——候选库里
`i1_g1ul05_w`（引用 $rc_eps_y）因"不可用字段"被评估层丢弃的根因。

修复：`alphaagent/data/adapters/cnequity.py` 的 `_FUNDAMENTAL_SENTINEL_COLUMNS`
加入 `rc_eps_y`。作用域安全：聚焦 run 的哨兵按面收窄（`_column_facets("rc_eps_y")`
为空 → 聚焦请求不要求该列），仅全量口径（sig=all）缓存命中时校验；
`panel_v11_3b8f4f0b71f66c4a` 将被永久拒绝命中（预期行为——残缺缓存不该被复用）。

**副作用提醒**：下一次 tuning 训练（panel 区间 2021-04~2024-12）会触发整份面板重建
（约 3.4GB / 数十分钟），需按纪律用 `build_panel_cache_batched.py` 分批执行。

## 四、rc_ 分析师数据：可用性路线图

| 窗口 | rc_ 覆盖 | 可用性 |
|---|---|---|
| train 2020-2022 | 0% | 无法训练 |
| val 2023-2024 | 25%（2024-01 起 17%→61%） | 不足 |
| test/生产 2025+ | 62-66% | 数据在，但因子库没有已验证的 rc_ 因子 |

**启用条件**：等 2026 年数据再积累（或数据湖回补更早历史）后，
以 mining_end ≥ 2025-12 的训练窗重开分析师面挖掘；届时 60%+ 覆盖窗口足够
过 stage_one 覆盖门。挖掘链路本身无需改造——`harness_mine.py` 按表达式列
自动取列，缓存里已有数据即可评估。

## 五、对"继续改善"的落点

数据面维度本轮无可立即变现的增量（诚实边界）；改善的主战场仍是已交付的
**unified 架构 serving**（见 `docs/unified_serving_report_20261128.md`，
OOS 超额夏普 0.362→0.554）。数据面的增量要等 rc_ 历史变长。

## 六、复现

```powershell
.venv\Scripts\python.exe scripts\diag_analyst_coverage.py      # rc_/ac_ 分窗口覆盖率
.venv\Scripts\python.exe scripts\diag_analyst_ic_prescreen.py  # rc_ 因子预筛（3af8 缓存）
.venv\Scripts\python.exe scripts\diag_data_plane_prescreen.py  # 未用列预筛（6y 缓存）
```
