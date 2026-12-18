# panel_v13 构建与验证（Task 3B 收口，2026-12-19）

> 结论：schema 13 缓存已建成并验完 —— **245 列 / 8,206,795 行 / 2019-10-08 ~ 2026-11-30**，
> 13 个新列在覆盖窗内非空率 **0.9992**，端到端 DSL 能直接取用并出 IC。
> 构建中暴露并修掉一个真实缺陷：**覆盖率分母把休市日算进去了**（见 §3）。

## 1. 产物与复现

| 项 | 值 |
|---|---|
| 文件 | `artifacts/panel/cache/panel_v13_a01b92b4ca0d58f3_all.parquet`（3.39 GB）+ `.meta.json` |
| schema | `13`（`cnequity._CACHE_SCHEMA_VERSION`） |
| 列 / 行 | **245** / **8,206,795** |
| 区间 | `2019-10-01` 请求，实际数据 `2019-10-08 ~ 2026-11-30` |
| 口径 | `include_fundamentals=True`、`board_filter=bse1|kc0|cyb0`、`signature=all` |
| 分片 | `parts=131`（20 天/批 + 400 天回溯），保留在 `artifacts/panel/parts_v13` |

```powershell
# 首次构建（断点续跑）与本次修复后重建都用同一条命令：--parts-dir 让已完成分片按 sidecar 复用
.venv\Scripts\python.exe scripts\build_panel_cache_batched.py `
  --start 2019-10-01 --end 2026-11-30 --include-fundamentals `
  --batch-days 20 --parts-dir artifacts\panel\parts_v13 --low-priority
```

- 首次全量：131 批，**5960.1 s**，单批峰值最高 17.25 GB；中途被 harness 重启杀过一次，靠
  `--parts-dir` 从 57/131 续跑。
- 本次修复后重建：只重做 14 个受影响分片 + 合并，**347.9 s**，进程峰值 2.51 GB。
- 分片数从 131 掉到 117 的那一步是手工删的：`part_001~014` 缺列，必须先删再让 sidecar 判定失效重建。

## 2. 13 个新列与验证读数

| 插件 | 列 | 来源 |
|---|---|---|
| `industry_index`（priority 65） | `ind_l1_ret_eq` `ind_l1_ret_amt` `ind_l1_lead_spread` `ind_l1_amt_share` `ind_l1_breadth` `ind_l3_ret_eq` `ind_l3_ret_amt` | `derived/industry_index`（L1 38 码 / L3 483 码）+ `curated/industry_members` 的 PIT 归属 |
| `market_context`（priority 70） | `mkt_advance_ratio` `mkt_limit_up_ratio` `mkt_limit_down_ratio` `idx_hs300_ret` `idx_csi1000_ret` `mkt_size_spread` | `curated/market_breadth` + `curated/index_bars`（000300.SH / 000852.SH 1d） |

实测：

| 检查 | 读数 |
|---|---|
| 新列整体非空率 | **0.9648**（8,206,795 行） |
| `datetime >= 2020-01-23` 的 7,924,610 行 | **0.9992**，逐日覆盖率 min **0.9913** / 中位 **0.9996**，**全 NaN 日为 0** |
| `datetime < 2020-01-23` 的 282,185 行（3.44% / 76 个交易日） | 全 NaN —— 真实数据边界：`industry_members` 分区自 2020-01-23 起，外部 L1 指数同日起 |
| 同日截面 `mkt_advance_ratio` 的 nunique | **1**（市场级列正确广播） |
| `mkt_size_spread − (idx_csi1000_ret − idx_hs300_ret)` | 最大偏差 **3.73e-09**（float32 舍入，非缺陷） |
| 缓存命中 | `load_panel_from_cne(2023-01-01~2023-06-30, include_fundamentals=True, keep_columns=("close","amount",*新列))` **3.2 s**、36 列、新列非空 **0.9993** |
| 未显式请求新列时 | 只返回 32 列（`keep_columns` 语义，正常；不是丢列） |

### 端到端 DSL 验证

`artifacts/_tmp/verify_v13_dsl_20261219.py`，2023-01-01 ~ 2024-12-31，非 ST、逐日 ≥30 只、
逐日 Spearman 对 **`label_5d_close_to_close`（面板自带前瞻标签）**：

| 表达式 | IC 均值 | ICIR | n_days | 因子非空 |
|---|---|---|---|---|
| `-TS_STD(SUBTRACT(TS_PCTCHANGE($close,1), $ind_l3_ret_eq), 20)` | **+0.0808** | **+0.5893** | 476 | 0.9953 |
| `TS_CORR(TS_PCTCHANGE($close,1), $mkt_size_spread, 60)` | +0.0245 | +0.1437 | 476 | 0.9952 |
| `SUBTRACT(TS_PCTCHANGE($close,5), TS_PCTCHANGE($ind_l1_ret_eq,5))` | −0.0028 | −0.0210 | 473 | 0.9888 |
| `CS_RANK(MULTIPLY($mkt_advance_ratio, $ind_l1_breadth))` | −0.0023 | −0.0172 | 478 | 0.9995 |
| `TS_PCTCHANGE($idx_hs300_ret, 20)` | +0.0009 | +0.0464 | 457 | 0.9568 |

- 这条 `ind_l3_idio_vol_20d` 的 **+0.0808 / +0.5893** 与 Task 3A 零重建探针里
  `ind_l3_idio_vol_20d`（label_20d：train .0716 / val .1031 / holdout .1286）方向一致，
  是「新列进面板后仍能复现探针结论」的连通性证据。
- **两条使用注意**：①`CS_GROUP_RANK(..., $industry_sw_l1)` 必须写 `$` 前缀，裸名报「未定义的名称」；
  ②拿 `panel.close.pct_change(5)` 当 label 是**后视**收益，会得到一组毫无意义但看起来正常的读数
  （修复前同脚本 `ind_l1_lead5` 曾读 +0.1078/+0.6327）——验证脚本必须用 `label_*_close_to_close`。

## 3. 构建中修掉的缺陷：覆盖率分母含休市日 ⇒ 整批新列被丢弃

**现象**：首次构建 131 个分片里有 **14 个缺全部 13 个新列**（`part_001~014`，列数 211/214 而正常是 227），
最终面板新列非空率只有 **0.9158**，而不是应有的 0.9992。

**定位**：`industry_members` 的骨架网格**含休市日**（春节 2020-01-24~01-31、2024-02-09~02-16、
国庆 2020-10-01~10-08 …，实测 2020-01-23~02-19 这 20 个日历日里有 6 天是休市），而外部行业指数与
`market_breadth` 只在真实交易日有行。两个插件都用

```python
covered = (dates >= tables["min_date"]) & (dates <= tables["max_date"])
rate = float(np.isfinite(out.loc[covered, col]).mean())
if rate < 0.90: raise ValueError(...)
```

当分母包含休市日时，**长假附近的窗口必然跌破 90%**：

| 窗口 | 修前判定的非空率 | 真实原因 |
|---|---|---|
| 2020-05-01 ~ 2020-05-31 | **85.26%** | 5/1、5/4、5/5 三天休市进了分母 |
| 2019-10-01 ~ 2020-02-19 | **69.62%** | 春节 6 天 + 窗口起点早于外部覆盖 |
| 2019-05-14 ~ 2020-07-06（400 天回溯首窗） | **89.37%** | 四个长假段累积 |

插件抛 `ValueError` → `registry` 记为「辅助插件加载失败」→ 该批 13 列全部缺席（日志里
`辅助插件加载失败 ['industry_members', 'industry_index', 'market_context']` 就是它）。

**修复**：分母改成「**外部源确实有行的交易日**」。

- `industry_index._load_tables()` 新增 `src_days = l1_eq.index`；
  `covered = dates.isin(tables["src_days"]) & l1c.notna()`；同时在日志里打出 L1/L3 两个非空率与
  被排除的源外骨架行数（不再只有一个数字）。
- `market_context.load()` 同改成 `covered = dates.isin(daily.index)`，日志同格式。
- 回归 `tests/test_plugins_industry_market.py::test_coverage_check_ignores_holiday_rows_in_skeleton`：
  用 2020-01-23~02-19（含 6 个春节休市日）这个窗口，断言「源交易日行数严格小于全部骨架行数」
  且两个插件在源交易日上的非空率 ≥0.90 —— 修前这条会直接抛 `ValueError`。

**修后**：14 个分片重建后全部 227 列，新列日覆盖率 0.9913~1.000。

**纪律（新）**：**覆盖率/对齐率的分母必须是「源有行的键」，不是「骨架里有行的键」**——
两张表做覆盖率断言时，先确认两边日历是否同一套；拿含休市日的日历当分母，错误方向永远是
「判成覆盖不足 → 丢列」，而丢列在最终面板上看起来只是「非空率偏低」，与真实数据边界同形。

## 4. 未做 / 边界

- **未重跑** Task 1 的四窗 A/B 与 Task 3A 探针（它们读的是 v12 或 `scores.parquet`，与 v13 无关）。
  若要拿 v13 重跑 ML 训练，需先确认 `train_ml_composite` 的 `keep_columns` 会带出新列。
- 旧派生缓存 `panel_v13_7621e0b2e7ea754b_all`（2021-04-25~2024-12-31 / 245 列 / 4,339,326 行）
  列集与新缓存完全一致（双向 diff 为空），是同日更早的中间产物；留着可作短窗命中缓存，
  需要干净环境时可直接删。
- `ac_*` / `rc_*` 列在 2019~2025 段本就缺（`report_rc` / `analyst_consensus` 分区自 2026-09-07 起），
  与本轮无关；构建日志里 `index_membership` 的「无有效事件记录」41 次同属既有数据边界。
