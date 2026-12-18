# Rank IC 阈值重标定（存量 candidate registry 分位对照）

- 样本：159 条存量候选；当前 Pearson 默认门槛 min_abs_ic=0.02、min_icir=0.28。
- 说明：旧条目未落盘 train_rank_icir，表中 |rank_icir| 除实测外以 proxy（|rank_ic|×|icir|/|ic|）估计并标出数量；结论供人工定调，不自动改默认门槛。

## 分组分位表

| 分组 | n | rank_icir 实测/代理 | 指标 | p25 | p50 | p75 | p90 |
|---|---|---|---|---|---|---|---|
| label_1d | 32 | 0/32 | abs(ic) | 0.0218 | 0.0231 | 0.0243 | 0.0312 |
| label_1d | 32 | 0/32 | abs(rank_ic) | 0.0235 | 0.0285 | 0.0341 | 0.0399 |
| label_1d | 32 | 0/32 | abs(icir) | 0.2874 | 0.2964 | 0.3302 | 0.4530 |
| label_1d | 32 | 0/32 | abs(rank_icir) | 0.3201 | 0.3778 | 0.4529 | 0.5140 |
| label_1d | 倍率 | — | abs(rank_ic/ic) | 1.0339 | 1.2214 | 1.3969 | 1.7104 |
| label_5d | 29 | 0/29 | abs(ic) | 0.0379 | 0.0416 | 0.0501 | 0.0512 |
| label_5d | 29 | 0/29 | abs(rank_ic) | 0.0478 | 0.0582 | 0.0623 | 0.0647 |
| label_5d | 29 | 0/29 | abs(icir) | 0.4919 | 0.5248 | 0.5643 | 0.5938 |
| label_5d | 29 | 0/29 | abs(rank_icir) | 0.6265 | 0.6788 | 0.7152 | 0.7644 |
| label_5d | 倍率 | — | abs(rank_ic/ic) | 1.1924 | 1.2616 | 1.3630 | 1.5358 |
| label_20d | 98 | 0/98 | abs(ic) | 0.0546 | 0.0577 | 0.0626 | 0.0707 |
| label_20d | 98 | 0/98 | abs(rank_ic) | 0.0766 | 0.0854 | 0.0989 | 0.1082 |
| label_20d | 98 | 0/98 | abs(icir) | 0.6865 | 0.7568 | 0.8224 | 0.8900 |
| label_20d | 98 | 0/98 | abs(rank_icir) | 0.9746 | 1.0762 | 1.3004 | 1.3703 |
| label_20d | 倍率 | — | abs(rank_ic/ic) | 1.3318 | 1.4549 | 1.7721 | 1.9125 |

## 推荐 Rank 阈值（候选门 min_abs_ic / min_icir）

| 分组 | 当前 Pearson 通过率 | 旧阈值直接套 Rank 通过率 | 锚点 | 推荐 min_abs_ic(rank) | 推荐 min_icir(rank_icir) | 实际联合通过率 |
|---|---|---|---|---|---|---|
| label_1d | 0.9375 | 0.8125 | 对齐当前观测 | 0.01352 | 0.1788 | 0.9688 |
| label_1d | 0.9375 | 0.8125 | 对齐 35% | 0.03026 | 0.4004 | 0.3438 |
| label_5d | 1.0000 | 0.9655 | 对齐当前观测 | 0.05836 | 0.6790 | 0.3448 |
| label_5d | 1.0000 | 0.9655 | 对齐 35% | 0.05836 | 0.6790 | 0.3448 |
| label_20d | 0.9796 | 1.0000 | 对齐当前观测 | 0.04395 | 0.4716 | 0.9796 |
| label_20d | 0.9796 | 1.0000 | 对齐 35% | 0.08704 | 1.0924 | 0.3469 |

## 判读

- 存量 registry 是已经过筛选的幸存者，Pearson 通过率高只说明池子已被筛过，不代表全市场自然通过率；按当前通过率锚定会偏松，按 35% 锚定更接近重新定档的保守刻度。
- 分组倍率中位显示月频（20d）的 |rank_ic| 明显高于 |ic|，说明原始 Pearson 对月频厚尾标签存在系统性压低；是否对 fundamental / technical_monthly / technical_event_monthly 启用 rank 需结合重放后的组合层 A/B 由人工定调。
- 默认保持 ic_metric=pearson（旧行为逐位不变）；本表仅作启用前的分布依据。

## 新增键不改变旧读数的实测（2026-12-19）

`cross_sectional_core` 现在多算三把尺子（`rank_icir` / `winsor_label_ic` / `winsor_label_icir`）
与一个分母（`avg_daily_valid_stocks`）。这两处都是**纯增量**：先用 `git diff 2bea954f..HEAD -- alphaagent/factor/metrics/ic.py`
确认 `ic.py` 只有新增行、零删除行（`cs_ic_summary` 本体未改），再在随机面板上实测新旧读数。

| 键 | 旧路径（直接 `cs_ic_summary(cross_sectional_ic(...), cross_sectional_rank_ic(...))`） | 新 `cross_sectional_core` 输出 | 逐位相同 |
|---|---|---|---|
| `ic` | 0.051547191990375385 | 同一值 | **是** |
| `icir` | 0.32007226627052787 | 同一值 | **是** |
| `rank_ic` | 0.040231394621638515 | 同一值 | **是** |

测试面板：60 个交易日 × 40 只 = 2,400 行随机高斯因子与带噪标签（`default_rng(11)`，`min_pairs=5`）。
新键同一次调用即产出：`rank_icir=0.23689262276856538`、`winsor_label_ic=0.0504357971271856`、
`winsor_label_icir=0.3126700329197987`、`avg_daily_valid_stocks=40.0`、`n_days=60`。

旧键值不变的原因是算它们的三行仍是原样（`context.daily_ic()` / `context.daily_rank_ic()` +
同一 `cs_ic_summary(..., holding_days=...)` 调用），新逻辑只往返回 dict 里多加键。
`tests/test_ablation_contract_passthrough.py` / `test_compute_eval.py` 等 56 个相关测试文件回归全绿。
