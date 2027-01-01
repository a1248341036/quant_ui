# 2027-01-01 精英因子：去共线聚类 + Barra 风格归因 + ML 增量验证（2020–2024）

- 面板：`panel_v13_37d1a7e0d0db550e_all.parquet`（仅取 `64` 列，严格可见窗 `2020-01-01 ~ 2024-12-31`，**0 次触碰 2025+ 盲测**）
- 风险暴露：5 风格代理（`size` / `liquidity` / `momentum` / `volatility` / `turnover`，窗口 20 日）+ `33` 个申万一级行业哑变量
- 聚类漏斗：`82` 个精英骨架 → **`32` 个正交代表**（`|corr vs prod|<0.40` 且 `|corr vs peers|<0.60`）
- 风格归因分布（`val 2023–2024`）：**`alpha_clean` (<20% 掉幅) = 1** · **`mixed` (20–50%) = 1** · **`style_dominated` (>50%) = 30**

## 1. 正交精英 Barra 风格归因 Top 20（按 `|IC_neut × ICIR_neut|` 排序）

| Name | Arm | H | Raw IC (ICIR) | Neut IC (ICIR) | IC 掉幅 | ICIR 掉幅 | R²_style | R²_ind | Size | Turn | 判决 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r376_revision_cheapness_interaction` | `expect_analyst_monthly` | 20d | +0.0207 (+0.19) | **+0.0171 (+0.40)** | 17.4% | -106.6% | 10.5% | 11.5% | +0.14 | +0.07 | `alpha_clean` |
| `r099_holder_value_inflow` | `event_holder_monthly` | 20d | +0.0309 (+0.25) | **-0.0123 (-0.49)** | 139.8% | 293.0% | 59.5% | 12.0% | +0.04 | +0.07 | `style_dominated` |
| `r240_cash_earnings_quality` | `funda_quality_monthly` | 20d | +0.0330 (+0.41) | **+0.0121 (+0.49)** | 63.4% | -20.5% | 14.1% | 12.3% | +0.16 | +0.13 | `style_dominated` |
| `r478_fcf_profit_backing` | `funda_quality_monthly` | 20d | +0.0287 (+0.42) | **+0.0147 (+0.38)** | 48.7% | 10.1% | 9.5% | 5.4% | +0.13 | +0.07 | `mixed` |
| `r447_inst_liquidity_absorption` | `event_holder_monthly` | 20d | +0.0213 (+0.29) | **-0.0098 (-0.38)** | 146.0% | 229.6% | 33.4% | 8.4% | -0.98 | -1.25 | `style_dominated` |
| `r190_deducted_profit_fidelity` | `funda_quality_monthly` | 20d | +0.0400 (+0.29) | **+0.0097 (+0.33)** | 75.7% | -13.0% | 45.5% | 13.2% | +0.10 | +0.12 | `style_dominated` |
| `r452_inst_freshness_breadth` | `event_holder_monthly` | 20d | +0.0276 (+0.23) | **-0.0129 (-0.25)** | 146.6% | 209.0% | 39.6% | 9.6% | +0.25 | -0.29 | `style_dominated` |
| `r465_trend_efficiency_per_turnover` | `tech_flow_weekly` | 5d | +0.0167 (+0.16) | **-0.0103 (-0.31)** | 161.5% | 300.0% | 41.0% | 11.3% | +0.46 | -0.28 | `style_dominated` |
| `r413_nwc_cash_efficiency` | `funda_quality_monthly` | 20d | +0.0429 (+0.33) | **+0.0105 (+0.30)** | 75.5% | 9.5% | 43.2% | 14.5% | +0.17 | +0.12 | `style_dominated` |
| `r240_receivable_cash_gap` | `funda_quality_monthly` | 20d | +0.0320 (+0.22) | **+0.0092 (+0.33)** | 71.4% | -53.4% | 57.0% | 11.1% | -0.01 | -0.02 | `style_dominated` |
| `r241_fixed_asset_turn_improvement` | `funda_quality_monthly` | 20d | +0.0269 (+0.29) | **+0.0091 (+0.33)** | 66.2% | -13.5% | 24.5% | 8.9% | +0.01 | +0.02 | `style_dominated` |
| `r233_cash_coverage_safety` | `funda_quality_monthly` | 20d | +0.0258 (+0.25) | **+0.0112 (+0.21)** | 56.7% | 17.6% | 11.1% | 14.4% | +0.28 | +0.19 | `style_dominated` |
| `r039_holder_value_accum` | `event_holder_monthly` | 20d | +0.0248 (+0.20) | **-0.0112 (-0.19)** | 145.1% | 195.9% | 25.9% | 10.0% | -0.05 | -0.22 | `style_dominated` |
| `r091_disclosure_recency_gap` | `event_holder_monthly` | 20d | +0.0158 (+0.17) | **-0.0054 (-0.24)** | 134.1% | 237.7% | 21.8% | 5.4% | +0.31 | -0.14 | `style_dominated` |
| `r219_turnover_accel_return_precision` | `tech_flow_weekly` | 5d | +0.0237 (+0.29) | **+0.0062 (+0.18)** | 73.7% | 36.1% | 17.1% | 7.4% | +0.13 | +0.05 | `style_dominated` |
| `r478_earnings_yield_lag` | `funda_quality_monthly` | 20d | +0.0262 (+0.18) | **-0.0100 (-0.11)** | 138.1% | 162.7% | 49.7% | 15.0% | +0.19 | +0.17 | `style_dominated` |
| `r117_l3_relative_reversal` | `tech_pv_weekly` | 5d | +0.0209 (+0.22) | **+0.0062 (+0.15)** | 70.4% | 33.0% | 27.8% | 1.3% | -0.01 | +0.10 | `style_dominated` |
| `r390_turnover_dispersion` | `tech_flow_weekly` | 5d | +0.0139 (+0.22) | **-0.0051 (-0.14)** | 136.8% | 166.9% | 20.6% | 4.9% | +0.15 | +0.28 | `style_dominated` |
| `r386_revision_price_underreaction` | `expect_analyst_monthly` | 20d | +0.0231 (+0.25) | **+0.0049 (+0.12)** | 78.7% | 54.0% | 21.5% | 10.6% | +0.05 | +0.04 | `style_dominated` |
| `r117_amihud_illiquidity` | `tech_pv_weekly` | 5d | +0.0240 (+0.22) | **-0.0045 (-0.12)** | 118.6% | 156.6% | 44.3% | 10.8% | +0.03 | +0.17 | `style_dominated` |

## 2. Walk-Forward ML Stacking 增量验证（`val 2023–2024`，4 个半年折，purge=label_days）

### `20d_monthly_plus8`（新增 8 条 Barra 中性化后 `IC_neut >= +0.009` 正交因子：`r376_revision_cheapness_interaction`、`r240_cash_earnings_quality`、`r478_fcf_profit_backing`、`r190_deducted_profit_fidelity`、`r413_nwc_cash_efficiency`、`r240_receivable_cash_gap`、`r241_fixed_asset_turn_improvement`、`r233_cash_coverage_safety`）

| 模型 | Base IC (ICIR) | Plus-8 IC (ICIR) | ΔIC (t-stat) | Base 中性 IC (ICIR) | Plus-8 中性 IC (ICIR) | Base 最差折 | Plus-8 最差折 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`equal`** | +0.1050 (+1.16) | **+0.1246 (+0.94)** | **+0.0196 (t=+5.93)** | +0.0202 (+0.55) | **+0.0301 (+0.79)** | +0.0629 | **+0.0854** |
| **`ridge`** | +0.1083 (+1.11) | **+0.1206 (+0.90)** | **+0.0123 (t=+4.10)** | +0.0176 (+0.47) | **+0.0233 (+0.59)** | +0.0650 | **+0.0842** |
| **`lgbm`** | +0.1108 (+1.07) | **+0.1193 (+0.86)** | **+0.0085 (t=+2.79)** | +0.0189 (+0.47) | **+0.0211 (+0.53)** | +0.0619 | **+0.0865** |

### `20d_monthly`（仅新增 1 条 `alpha_clean`：`r376_revision_cheapness_interaction`）

| 模型 | Base IC (ICIR) | Plus IC (ICIR) | ΔIC (t-stat) | Base 中性 IC | Plus 中性 IC | Base 最差折 | Plus 最差折 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `equal` | +0.1050 (+1.16) | **+0.1086 (+1.11)** | **+0.0036 (t=+3.58)** | +0.0202 | **+0.0225** | +0.0629 | +0.0739 |
| `ridge` | +0.1083 (+1.11) | **+0.1102 (+1.04)** | **+0.0019 (t=+1.62)** | +0.0176 | **+0.0194** | +0.0650 | +0.0765 |
| `lgbm` | +0.1108 (+1.07) | **+0.1118 (+1.02)** | **+0.0010 (t=+0.96)** | +0.0189 | **+0.0199** | +0.0619 | +0.0714 |

### `20d_monthly_allclean`（新增 1 条正交干净因子：`r376_revision_cheapness_interaction`）

| 模型 | Base IC (ICIR) | Plus IC (ICIR) | ΔIC (t-stat) | Base 中性 IC | Plus 中性 IC | Base 最差折 | Plus 最差折 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `equal` | +0.1050 (+1.16) | **+0.1086 (+1.11)** | **+0.0036 (t=+3.58)** | +0.0202 | **+0.0225** | +0.0629 | +0.0739 |
| `ridge` | +0.1083 (+1.11) | **+0.1102 (+1.04)** | **+0.0019 (t=+1.62)** | +0.0176 | **+0.0194** | +0.0650 | +0.0765 |
| `lgbm` | +0.1108 (+1.07) | **+0.1118 (+1.02)** | **+0.0010 (t=+0.96)** | +0.0189 | **+0.0199** | +0.0619 | +0.0714 |

## 边界
- 风格为代理定义（非 CNE5 标准），R²/相关为下限估计。
- 期均画像，非逐日风险预测；未估协方差 Σ。
- `neutralize` 只去线性暴露，ML 非线性暴露不会被完全去除。
- 全部计算严格限制在 `2020-01-01 ~ 2024-12-31`，**未触碰 2025+ 盲测段**。
