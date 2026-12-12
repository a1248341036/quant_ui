# 平台性能与逻辑审计（2026-12-13，main @ 0cac8d0b 起）

审计动机：用户要求「优化当前平台性能 + 检查整个平台代码逻辑是否有错」。
方法：6 个只读子 agent 分域审计（core / backend+static / mining+zoo / data+dsl / stacking / scripts），
宿主逐条回 main 复核对齐行号，**只保留在 main 上仍成立的条目**；已修条目单列一节防止重复投入。

分支：`perf/panel-columns`。本轮已提交 2 个修复（见 §1），其余为待办清单。

---

## 1. 本轮已修（本分支提交）

### 1.1 `perf(panel)`: 4 处请求路径按需取列（提交 `3ebcdb03`）

全量缓存 `panel_v11_d0ce05c81aeb1493_all` = **8,191,134 行 × 232 列 / 3,399MB**，
65 处 `load_panel_from_cne` 调用里 36 处不带 `keep_columns`/`focus_facets`。
本轮修掉请求/生产路径上最贵的 4 处：

| 位置 | 场景 | 修法 |
|---|---|---|
| `backend/alphaagent_service.py::_eval_factor_matrix`（panel=None 分支） | 因子实验室回测 | `referenced_column_names(expr)` → `keep_columns` |
| `backend/routers/backtest.py::_eval_alpha_factor` | 回测 API 每次请求 | 同上 |
| `backend/routers/backtest.py::alpha_signals` | 400 天信号窗口 | 同上 |
| `alphaagent/factor/zoo/index.py::RowIndex.build_from_panel_path` | 因子库建索引（`init_factorlib.py:31`、`submit.py` 同路径） | 固定 `keep_columns=("close",)` |

设计要点（loader 实证，不是推断）：

- 缓存命中判定只校验「**请求列 ⊆ 缓存列集**」（`cnequity._find_cached_panel` →
  `matrix_column_names`/`arrow_column_names`/`_parquet_column_names`，只读元数据），
  **`keep_columns` 不进缓存 key** ⇒ 加列不会触发重建；只有缺列才 miss 重建。
  （AGENTS.md「keep_columns 参与缓存签名」的旧说法与当前代码不符，建议订正。）
- 命中后 `read_panel_matrix(columns=keep_columns)` 单 block 零拷贝，再按窗口 iloc 连续切片。
- `referenced_column_names` 返回空 → 传 `None` → 回退全量，与修前逐字节等价；
  系统必需列由 `_ALWAYS_KEEP_COLUMNS`（is_trade/not_st/adjfactor/tot_cap/float_cap/行业/风格）自动补齐。
- 重建路径 `keep_columns` 不生效（loader 日志原文），故本改动只在**缓存未命中**时无收益，
  不会引入重建风险。

### 1.2 `fix(mining)`: `_prefilter` 变量回溯环保护跨阶段共享（提交 `05a8a364`）

`alphaagent/factor/mining/tools/_prefilter.py` 的 `_ast_signal_fingerprint` 与
`_outer_transform_signature` 各自内联一份 `_resolve_var`，`seen` 集合建在函数内部，
而外层 `while` 每剥一层包装就重新进一次 ⇒ `rot = EMA(rot, 15)`（全库 193/68,584 = 0.281%）
在 EMA → var rot → EMA 之间**永久死循环**。

实测（faulthandler 之外的可复现方式，`.temp/check_prefilter.py`）：修前 6s 无返回，修后 0.000s；
5 个普通表达式（含中间变量链、平滑、中性化键）新旧指纹与变换签名 **DIFF=0**。

影响面：`_dispatch.py` 每次 evaluate 记账、submit 前预过滤都会经过它；命中即挂死工具线程，
12 路并发全挂 = run 假死。这是缺陷 EF 在 `dsl/core/ast.py` 修好后留下的**第二份副本**。

---

## 2. 待修（按严重度）

### [高] `backend/routers/paper.py:301-314` 任意本地 `.py` 路径落成策略模块，最终被 `exec_module` 执行

```python
mod_path = Path(req.module)                 # 来自请求体，无白名单
if not mod_path.is_file(): return {...}
src = mod_path.read_text(encoding="utf-8")
... create_account(..., strategy_type="event", module=str(mod_path), ...)
```
`core/paper/storage.py:328-337` 在调仓时 `spec.loader.exec_module(mod)`。
配 `POST /api/code/save`（原样写 `labs/<name>.py`，只 sanitize 文件名）构成完整执行链。
最小修复：`module` 只接受 `LABS_DIR`/`EVENT_MODULES_DIR` 下 `*.py` 的**名**
（`Path(name).name == name` 且 `resolve().is_relative_to(root)`），`_load_module` 加同样断言。

### [高] `backend/routers/alphaagent.py:1058-1080` + `backend/stacking_service.py:50` `train_id` 零校验，GET 顺手 `mkdir`

`_progress_log(train_id)` 里 `d.mkdir(parents=True, exist_ok=True)`；Windows 上 `\` 是分隔符且
单段 path param 不被 `/` 阻断 ⇒ 一次读请求即可在任意目录建目录，并把该目录的
`report.json`/`progress.log` 当训练结果返回。最小修复：路由加 `pattern=r"^\d{8}_\d{6}$"`
（对齐 `_now_id()`），并删掉读接口里的 `mkdir`。

### [高] `backend/services/common.py:105-140` 最重的全量加载无 single-flight，并发互相清缓存

`key` 含 `start/end` ⇒ 两个不同窗口的并发请求必然 miss；两者同时执行全量加载
（8M 行面板，重建峰值十几 GB），随后 `:139 DATA_CACHE.clear()` 把对方条目清掉。
模块里已有 `_lock` 但这段未使用。最小修复：miss 后整段包 `_lock`（或 per-key Event），
`clear()` 改 LRU。

### [高] `core/paper/rebalance.py` 模拟盘持仓由成交回放累加，不施除权股数缩放

引擎侧（`core/engine/simulate.py`）在除权日按 `r = adjfactor[t]/adjfactor[t-1]` 缩放股数且
**不产生 trades 记录**；模拟盘从 trades 反推持仓 ⇒ 10 转 10 之后股数少一半，且每次全量重放
都重犯（无法自愈）。最小修复：回放里同步维护 ratio 账（消费引擎 `corp_ratio`），
或直接消费引擎 `positions_history`。

### [高] `alphaagent/factor/mining/tools/_prefilter.py` — 已修（见 §1.2）

### [中高] `alphaagent/factor/stacking/dataset.py:957` 冗余过滤用整份 panel 算相关

`_sampled_corr(transformed, kept_arr, panel)` 传的是**全量 panel**（含 val/OOS/盲测段），
而 `mining_end` 只用于质量分 mask ⇒ 冗余剔除（特征选择）看到了 mining 之后的截面。
最小修复：调用前把 panel 裁到 `datetime <= mining_end`（`_sampled_corr` 只用 `panel` 取日行切片与
截面列，裁剪不改变语义）。

### [中高] `alphaagent/factor/zoo/zoo.py:160-182` `append_factor` 对样本摘要 meta 无锁 read-modify-write

`col_idx = meta["next_col_idx"]` → 写回；`_dispatch_parallel` 以 12 并发跑同一批 submit，
同轮两次读到同一 `next_col_idx` ⇒ 后者覆盖前者样本摘要列，catalog 两行同 `col_idx`
⇒ 相似度/饱和度/pearson 静默串位。最小修复：全段进 `threading.Lock` + 同目录文件锁，
`col_idx` 锁内重读。

### [中高] `alphaagent/factor/mining/delivery/submit.py` 每次工具调用重开因子库

`_ensure_factorzoo` 直接 `FactorZoo.open(...)`；索引 `rows.parquet` 实测 **77MB / 14.3M 行**，
单次解析 2~4s、~1GB RSS；12 并发 submit ≈ 12GB。`backend/services/factor_repository.py:33-37`
已有 `_zoo_cache`，submit 链路漏了同一份缓存。最小修复：按
`(factorlib_path, catalog mtime, n_factors)` memoize。

### [中] `core/paper/details.py:166` 写库失败静默改写 JSON，读侧只读 SQL

单行 `except` 后落 JSON ⇒ 订单/成交/估值一半在 SQL 一半在 JSON，页面读不到且只有一行 print。
最小修复：写路径失败直接抛（或整段回滚），`except` 至少把 `account_id/表名/日期` 打进 `_add_event`。

### [中] `alphaagent/factor/mining/agent/loop.py:204-220` 截断 tool_calls 但不补 tool 响应

`assistant_msg["tool_calls"]` 放全部 N 条，只执行 20 条、只补 20 条 `role=tool` ⇒ 下一轮 API 400，
`_chat_with_retry` 对 400 直接 raise ⇒ 整 run 崩。最小修复：序列化前先截断 `msg.tool_calls`。

### [中] `alphaagent/factor/stacking/significance.py:119` + `train_ml_composite` 只传 `--dsr-trials`

`sr_std_annual<=0` 时 `expected_max_sharpe` 直接返回均值 ⇒ DSR 退化成 PSR，但仍按 DSR 名义打印。
最小修复：`n_trials>1` 且 `σ_SR<=0` 时 DSR 置 `None` 并打「未做校正」。

### [中] `core/limit.py` 一字板判据恒等于涨停判据

`one_up = limit_up & (open_ >= close - 1e-6)`：开盘价已在涨停价时收盘不可能更高 ⇒ `one_up == limit_up`。
当前仅测试消费，属潜伏坑。最小修复：改用 `low >= close - 1e-6`（需引入 low）或 `high == low`。

### [中] `core/selection.py::max_swaps` 分支可能静默少仓

`picked = allow | set(keep)`，`keep` 里可能有已掉出候选池的老持仓（不在 `ordered_all`）⇒
交集不足 `long_n`，随后按更少名数分配 ⇒ 总仓位被放大。最小修复：交集后按 `need` 从 `ordered_all` 补位。

### [中] `core/risk_model.py` / `core/engine/simulate.py` 预算分子分母不同日（低优先，量级小）

`pv` 用信号日收盘、扣除与成交用执行日开盘 ⇒ 隔夜跳空时目标权重偏差与换手读数同向偏差。
最小修复：用开盘价重算 `pv_open` 作为预算基准。

### [中 · 本轮已修] `scripts/blind_test_factors.py` `--clean` 把「算不出保留比」当衰减删除

`(r.get("ic_retention_vs_ref") or 0) < threshold`：`None` 折成 0 ⇒ 元数据不全的因子被删。
最小修复：`ret is not None and ret < thr`，`None` 归入「无法判定，保留」并单列计数。

### [中·已修] `scripts/analyze_ml_score_exposure.py:196-201` 动态 start + `include_fundamentals=False` ⇒ 必然全量重建

缓存 key 含 `start`，且 `funda=False` 与现存 6 年 `funda=True` 缓存不同族 ⇒ 每次运行十几分钟 / 峰值十几 GB。
最小修复：`include_fundamentals=True` + `keep_columns`，start 固定锚点。
（全 `scripts/` 有 26 个 `funda=False` 调用点，19 个不带 `keep_columns`。）

### [低] 硬编码用户路径 / 退出码不区分失败 / 文档与代码漂移

- `backend/overnight_monitor_service.py`、`scripts/factorzoo_weekly.py` 硬编码
  `C:\Users\zhoubw\Desktop\quant\...`。
- 三个入口脚本 `return 0` 无条件（`blind_test_factors`、`promote_candidates`、
  `rescreen_candidate_pool`），桌面快捷方式/cron 只能 grep stdout。
- `scripts/build_panel_cache_batched.py`：分片复用只按序号+存在判断（不校验区间），
  parquet 与 meta 非原子对（中途被杀 → 二次重建）。
- `AGENTS.md` 关于 `keep_columns` 参与缓存签名的描述与 `cnequity._find_cached_panel` 实现不符。

---

## 3. 已复核为「main 上已修」，不要再报

| 子 agent 旧分支结论 | main 实际状态 |
|---|---|
| `core/risk_model.py` `_standardize` 标准差又除样本数（critical） | 已是 `sd = np.sqrt(np.divide(sq, np.maximum(cnt-1,1.0)))`，**已修** |
| `core/engine/prepare.py` 基准 `o2o` 漏 `(1+r)`（critical） | 已是 `o2o = (1.0+o2o)*corp_ratio_mat - 1.0`，**已修**（且 `c2c` 同改） |
| `resolution.py` σ 仍由「几何年化 ÷ 算术夏普」反解（高） | 已有 `excess_sigma_ann(nav, bench)` + `resolution_stats(sigma_ann=...)`，**已修**（§70.57 落地） |
| `dsl/core/ast.py` 变量回溯死循环 | 已修（`c9318a6`）；但 `_prefilter.py` 副本未跟 ⇒ 本轮补（§1.2） |

---

## 4. 性能热点（未改，按收益排序）

1. **模拟盘每次执行全量重跑回测（O(N²)）** — `core/paper/rebalance.py` 日频回放 N 天跑 N 次
   `run_backtest`；748 天 × 1~3s ≈ 12~37 分钟纯重复计算。改法：缓存 `prep`（面板 pivot /
   adjfactor / limit flags / 因子矩阵只算一次）+ 按 `last_processed_date` 增量推进。
2. **`FactorZoo.open` 每次 submit 重建**（§2，77MB → ~1GB，12 并发 ≈ 12GB）。
3. **逐行写库 / JSON 全量重写** — `core/paper/details.py` 每次新建 sqlite 连接（autocommit），
   750 条估值 = 上千次连接 + fsync；JSON 分支每条读写整份文件。改法：一段重放一个连接 + 事务
   + `executemany`。
4. **`load_data` 无 single-flight**（§2 高）——并发双倍内存/耗时。
5. **`core/paper/rebalance.py::_last_close` 逐持仓全 panel 布尔扫描** — 10 持仓 × 80 万行/账户/交易日。
   改法：`groupby("code")["close"].last()` 建一次 map。
6. **`genetic: core/engine/prepare.py` 8 列各做一次 `pivot()`** — 改一次 `pivot_table(values=[...])`。
7. **`dsl/eval.py` 辅频按全宽 232 列 groupby + 每列一次 `merge_asof`** —1w 首建 ~127s。
8. **`stacking/model.py::ridge_fill` 在折内循环对 8M×56 全矩阵 `isfinite`+`where`** — 折间不变，
   提到循环外；`cumulative_subset_curve` 每 k×kind 全程重训（K=56×2 = 112 次）。
9. **`GET /api/alphaagent/factors` 全库无分页** — 响应 5~6MB，前端还用 `&t=Date.now()` 破缓存。
10. **启动耗时**：`import backend.main` 2.09s，其中 `backend.routers.alphaagent` 1.62s
    （pandas 0.48s）⇒ 该路由对 alphaagent 重型依赖懒加载可省 ~1.5s。

---

## 5. 复核方法（可重放）

```powershell
# 逐条确认 finding 是否还在 main（不带 include 的全仓 grep 禁止）
git -C D:\Quant\quant_ui\.worktrees\perf-panel-cols grep -n -E "<pattern>" -- <path>

# 环保护回归（自引用 6s 挂死 → 立即返回，普通表达式 DIFF=0）
cd .worktrees\perf-panel-cols
..\..\.venv\Scripts\python.exe .temp\check_prefilter.py
```

未做的实测：`keep_columns` 的加载耗时 A/B 需要 `CNEquity/` 与 `artifacts/`（worktree 内缺），
本轮只做代码级确认 + loader 缓存语义取证；`('close','amount')` 实测 32 列 / 5.3s / 峰值 2.27GB
的读数来自 AGENTS.md 已有实测，可在主工作区复跑。
