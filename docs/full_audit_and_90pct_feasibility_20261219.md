# 全仓审计报告：合并验收、「−90%」可行性核定与实锤 Bug 修复（2026-12-19）

> 分支：`fix/full-audit-20261219`（基于已 fast-forward 合并 `feat/bottleneck-breakthrough-20261218` 后的 `main` = `ea3886dd`）。
> 工作区：`.worktrees/goal-audit`（未触碰主工作区 `D:\Quant\quant_ui` 的 `chore/slim-code-volume` 在途改动）。

## 一、合并结果

- `feat/bottleneck-breakthrough-20261218`（12 个提交，领先 `main` 12、落后 0）已通过 fast-forward-only 方式合入 `main`：`2bea954f..ea3886dd`。

## 二、「功能不变、代码量 −90%、内存 −90%、性能 +90%」的客观可行性裁定

**核心结论**：**在不删功能的前提下，三项「−90% / +90%」整体目标均不能靠局部重构达成，必须诚实拆成「物理边界」与「实际已落地改进」。**

### 1. 代码量 −90%（实测算术不成立）

来源：`scripts/measure_code_volume.py`（当前 HEAD `ea3886dd` 实测，对比 `scripts/code_volume_baseline.json`）。

| 分层 | 基线 SLOC | 当前 SLOC | 占比 |
|---|---:|---:|---:|
| product（产品代码） | 99,854 | **100,957** | 35.3% |
| vendored（CNEquity / sentiment-mvp） | 78,328 | 78,328 | 27.4% |
| tests（回归测试） | 61,084 | 61,941 | 21.7% |
| archaeology（一次性脚本） | 44,270 | 44,478 | 15.6% |
| **合计** | **283,536** | **285,704** | 100.0% |

- −90% 目标值 = **28,570 SLOC**。
- 即使清空全部 `vendored + tests + archaeology`（184,747 SLOC，−64.7%），剩余 **产品代码 100,957 SLOC 仍为目标值的 3.53×**。
- 要到 28,570 必须砍掉 **72,387 SLOC = 产品代码的 71.7%**，与「功能不变」直接冲突（与 `docs/refactor_slim_audit_20261213.md` 同结论）。

### 2. 运行内存 −90%（局部可降 50%，全量不可降 90%）

- **刚性下界**：全历史 `panel_v13`（245 列 × 820 万行，parquet 3.39 GB）；即使只做单列 float32 向量化加载，30+ 必备执行/中性化列也需 ~1 GB 级别；`400` 天回溯窗口 + LightGBM 训练矩阵决定了分批下峰值仍在 GB 级（现有 `build_panel_cache_batched.py --batch-days 20` 已做分批控峰）。
- **本轮真实落地**：`alphaagent/factor/stacking/dataset.py::_ffill_along_time` 去掉冗余的 `float32 → float64 → float32` 拓宽拷贝，保留输入 `float32` 精度（ffill 不做浮点算术），**该步峰值内存 −50%**（8M×76 矩阵：4.8 GB → 2.4 GB）。

### 3. 性能 +90%（局部热点已实测提速 2.4×~248×，整链路不可笼统宣称 +90%）

| 热点 | 优化前 | 优化后 | 实测倍数 / 降幅 | 误差验证 |
|---|---:|---:|---:|---|
| `core/engine/factors.py`：`nav_stability`（`rolling_r2(60)`） | 1.2038 s | **0.0049 s** | **248.1×（−99.6%）** | `max_diff=1.33e-15`，NaN 掩码一致 |
| `core/engine/factors.py`：`mdd20` / `mdd60` | 0.0098 s | **0.0029 s** | **3.4×（−70.5%）** | `max_diff=0.00e+00` |
| `alphaagent/factor/stacking/serve.py`：`wma_smooth_scores` | 0.221 s | **0.092 s** | **2.4×（−58.3%）** | `max_diff=1.19e-07`，NaN 掩码一致 |

> 说明：端到端挖掘与全量训练的大头在面板 I/O、Numba DSL 求值与 LightGBM 树拟合，局部热点已达 58%~99.6% 耗时下降，但无法把整条训练/回测管线笼统宣称为「整体 +90%」。

## 三、本轮全仓扫描发现并修复的真实 Bug（11 处）

扫描范围：613 个源码 Python 文件（`alphaagent/`、`backend/`、`core/`、`scripts/`）+ 完整 `pytest tests` 全量跑测。

| 序号 | 位置 | 缺陷类型 | 影响与修复 |
|---:|---|---|---|
| 1 | `alphaagent/factor/mining/agent/agentscope_run.py:574` | 未定义名称 `logger` | 按需裁列异常分支必崩 `NameError` → 改为同文件通用的 `logging.warning` |
| 2 | `alphaagent/factor/mining/agent/agentscope_run.py:261` | 缺失类型导入 `Callable` | 运行时 `get_type_hints` 崩溃 → 补 `from typing import Any, Callable` |
| 3 | `alphaagent/factor/mining/memory/ingestion.py:527,545` | 缺失导入 + 错误函数名 `_parse_expression_structure_full` | `_record_edit_pattern_from_parent` 必崩 `NameError` → 从 `.expressions` 导入 `_parse_expression_structure` 与 `classify_family` 并改正调用名 |
| 4 | `alphaagent/factor/mining/run_metrics.py:1011` | 未定义名称 `stage`（被 `except: pass` 静默吞掉） | 所有 scorecard 的 `submit_review_*_n` 恒为 `None` → 改为已定义的 `_stage_block` |
| 5 | `backend/routers/backtest.py:1147` | 未定义名称 `logger` | `/alpha-factors` 异常分支 HTTP 500 `NameError` → 改为已导入的 `error_logger.warning` |
| 6 | `scripts/train_ml_composite.py:602` | f-string 单花括号 `{name, passed}` | 非法 `--screening-report` 时崩 `NameError` → 转义为 `{{name, passed}}` |
| 7 | `alphaagent/dsl/core/operators.py:352,2709,2716` | 缺失类型导入 `Optional` | 类型内省崩溃 → 补 `Optional` |
| 8 | `alphaagent/dsl/eval.py:162` | 缺失类型导入 `Iterable` | 类型内省崩溃 → 补 `Iterable` |
| 9 | `alphaagent/factor/mining/tools/_dispatch.py:1560` | `or 0.6` 吞掉合法 `0.0` | `max_corr=0.0` 被静默改写为 `0.6` → 改为仅 `None`/空串回落 |
| 10 | `alphaagent/factor/mining/tools/_dispatch.py:1596-1597` | **`UnboundLocalError`（缩进错误）** | `cache = get_default_cache()` 误缩进到 `if panel is None:` 内，session 命中 panel 时必崩 → 移出分支 |
| 11 | `scripts/factor_tear_sheet.py:258-259` | 死 CLI 参数 `--date-col` / `--code-col` | 参数被声明但 `_build_frame` 硬编码忽略 → 透传至 `_build_frame` |

附带修复：
- `scripts/measure_code_volume.py:147`：`a` 重命名为 `args`（对齐 `tests/test_cli_flags_wired.py` 检查约定）。
- `tests/test_engine_fee_split.py:152` & `tests/test_engine_stamp_duty.py:90`：合成 `_scores()` 中 `b[8:18] = 1.0` 与 `a=1.0` 打平导致引擎从未产生卖出，改为 `2.0` 恢复真实法定费用分解与印花税减半跨日回归验证。

## 四、全量 pytest 里的其余失败分类（未盲改，如实留档）

1. **隔离 worktree 缺少未入库运行数据导致的预期失败**：`CNEquity/`、`artifacts/`、`logs/factor_mining/ui/` 下的实盘语料/缓存测试（如 `test_caliber_*`、`test_compare_route`、`test_panel_fundamental_*`、`test_stock_daily_wide_units`、`test_fold_counts_readside`、`test_ops_pred_source`、`test_training_horizon_caliber`、`test_usage_token_totals`、`test_alphaagent_mcp_server`、`test_panel_cache_stale`）。
2. **`TEMP` 在仓库内导致**：`tests/test_st_mask.py::test_env_path_outside_repo_is_rejected`（因本次 pytest 设置 `TEMP=.worktrees/goal-audit/.pytest_tmp` 落在 repo_root 内）。
3. **测试夹具受本机 `stock_st` 真实数据污染**：`tests/test_long_group_direction_source.py` 2 项（`compute_ingest_metrics` 按设计执行 `st_mask`，对照裸调用未关 `ALPHA_ST_MASK`）。
4. **上游重构后测试快照/断言未同步（非运行 bug）**：
   - `tests/test_excess_profile.py::test_profile_keys_are_stable`（多出合法键 `月度平盘数`）；
   - `tests/test_system_prompt_modules.py::test_system_prompt_matches_golden[*]`（黄金快照早于 regime 提示词文档更新）；
   - `tests/test_engine_gate_delivery_entry.py` 2 项（缺陷 PG 重构后 `extended_metrics` 改读 `run_summary.json` 记录口径，不再回落 `events` 自计数）。
