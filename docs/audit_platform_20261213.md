# 平台性能与逻辑审计（2026-12-13，main @ 0cac8d0b 起）

审计动机：用户要求「优化当前平台性能 + 检查整个平台代码逻辑是否有错」。
方法：6 个只读子 agent 分域审计（core / backend+static / mining+zoo / data+dsl / stacking / scripts），
宿主逐条回 main 复核对齐行号，**只保留在 main 上仍成立的条目**；已修条目单列一节防止重复投入。

分支：`perf/panel-columns`。已提交 5 个修复（见 §1），其余为待办清单（§2）。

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

### 1.3 `fix(backend)`: 事件模块路径收束 + `train_id` 校验 + 全量加载 single-flight（提交 `fcc2a44a`）

对应 §2 原「三条高危」，逐条落地（回归 `tests/test_backend_input_guards.py`，11 项）：

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `backend/routers/paper.py` + `core/paper/storage.py` | `module` 原样落账户记录，调仓时 `exec_module` 执行 ⇒ 任意本地 `.py` 执行链 | API 层 `_resolve_event_module()`（裸文件名在两个根里找；路径形态要求 `resolved.parent` 恰为根，子目录也不放行）+ 存储层 `_assert_module_path()` 在 exec 前再校验（历史脏数据/直接改库也拦） | 穿越/绝对路径/子目录/非 `.py` 全部 `None`；根内仍可正常执行 |
| `backend/stacking_service.py` | `train_id` 零校验，读路径 `mkdir(parents=True)` ⇒ 一次 GET 可在任意目录建目录 | `TRAIN_ID_RE = ^[A-Za-z0-9_-]{1,64}$`（锁「能否当单级目录名」，不锁 id 格式，历史 `ab_freq_A_daily` 仍可用）+ `_progress_log(create=False)` 供读路径 | 非法 id 返回 `unknown`/`[]` 且**目录前后比对无新增** |
| `backend/services/common.py` | miss 分支无 single-flight；key 含 start/end ⇒ 不同窗口并发必然各自全量加载（峰值十几 GB），后到者还 `clear()` 掉前者 | per-key 锁 + 锁内 double-check；`clear()` 改 LRU（保留最近 `LOAD_CACHE_MAX=3` 个窗口） | 4 线程同 key 并发：`load_panel` 只调 1 次；4 个窗口后只剩最近 2 个（`LOAD_CACHE_MAX=2` 时） |

### 1.4 `fix(mining)`: 截断 `tool_calls` 同步裁 assistant 消息 + FactorZoo 入库加锁（提交 `763fcf34`）

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `alphaagent/factor/mining/agent/loop.py` | `assistant_msg["tool_calls"]` 放全部 N 条，只执行前 `max_tool_calls_per_round` 条 ⇒ 下一轮请求含孤儿 `tool_call_id` ⇒ API 400（`_chat_with_retry` 对 400 不重试）⇒ 整 run 死 | 在 append assistant 消息**之前**截断 `tc_payload`，两者永远同集合；落 `tool_calls_truncated`（total/executed/limit）让截断可见 | 3 条调用 + limit 2：assistant id 集合 == tool 响应集合，事件只发一次；未超额时不发 |
| `alphaagent/factor/zoo/zoo.py::append_factor` | `next_col_idx` 无锁 read-modify-write ⇒ 并发抢同列，后者覆盖前者样本摘要 | 模块级 `_APPEND_LOCK`（RLock；同一份库会被多个 `FactorZoo` 实例打开，`submit` 每轮重开）罩住「读 meta → 分配列 → 写 memmap → 回写 meta」 | 12 线程并发：`col_idx` 两两不同、meta 列号与样本值一一对应；**去掉锁同一用例 11/12 抛错**（8×`OSError(22)` memmap 撕裂 + 3×`JSONDecodeError` 半截 meta）⇒ 修前不只是「可能串列」，Windows 上直接坏 |

### 1.5 `fix(scripts)`: 两个分析/维护脚本的口径错（提交 `8a6f62dd`）

| 位置 | 修前 | 修法 |
|---|---|---|
| `scripts/blind_test_factors.py --clean` | `(r.get("ic_retention_vs_ref") or 0) < thr` ⇒ `None`（元数据不全）折成 0，被当衰减**删除因子** | `_retention()` 把 `bool`/非数/`NaN`/`inf` 归 `None`；`decayed`（真低于线）与 `unmeasured`（无法判定，保留）两档分开，且打可见告警 |
| `scripts/analyze_ml_score_exposure.py` | 动态 `start` + `funda=False` ⇒ 与现存 6 年 `funda=True` 缓存不同族，每次运行必然全量重建（十几分钟 / 峰值十几 GB） | 自然月对齐 `start`/`end` + `include_fundamentals=True` + `keep_columns=("close","amount","turnover_rate","industry_sw_l1")` |

（附带发现，未改：全 `scripts/` 有 26 处 `funda=False` 调用点，19 处不带 `keep_columns`。）

### 1.6 `perf(zoo)`: `FactorZoo.open_cached` 按文件戳复用实例（提交 `db90f168`）

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `alphaagent/factor/mining/delivery/submit.py::_ensure_factorzoo` | 每次 submit 都 `FactorZoo.open()`，一次 submit 内调用两次（门禁前 + 入库后）；`index/rows.parquet` 实测 **81MB / 14,328,299 行**，单次 open **1.24s**、常驻约 1GB RSS，12 并发 submit ≈ 十几 GB 纯重复解析 | 新增 `FactorZoo.open_cached(root, *, verify_hash=True)`：以 `manifest.json` + `index/rows.parquet` + `catalog/factors.parquet` 三个文件的 `(mtime_ns, size)` 为戳，戳不变返回同一实例、变了重开并刷新；模块级 `_ZOO_OPEN_LOCK` + 上限 4 的 FIFO 缓存，缓存键含 `verify_hash`；manifest 缺失仍抛 `FileNotFoundError`（`init_library` 后戳会变，自然重载） | 真库实测 `production_main` open **1241ms → cached(hit) 0.365ms**、`candidate_main` **1165ms → 0.350ms**，两库 `same=True` |
| `alphaagent/factor/zoo/zoo.py::append_factor` | 列号分配在锁内、`catalog.append` 在锁外；`catalog.append` 是「内存 concat + 整份 parquet 重写」，共享缓存实例后并发会丢行 | `catalog.append` 移进 `_APPEND_LOCK`，与列号分配同一次临界区 | 12 线程并发 `col_idx` 仍两两不同、meta 列号与样本值一一对应；`tests/test_agent_zoo_concurrency.py` 3 项全绿 |
| `backend/services/factor_repository.py::_get_zoo` | 自己维护实例级 `_zoo_cache`（`FactorZoo.open`），与 submit 链路各解析一份；且入库后永不刷新。 | 改走 `FactorZoo.open_cached(path, verify_hash=False)`，与 submit 共用同一份缓存，入库后按文件戳自动重开。 | `import backend.services.factor_repository` ok；相关组 pytest 全绿 |

新增 `tests/test_zoo_open_cache.py`（4 项：库没变不重解析且同实例 / 入库后必须失效看到新因子且重复入库仍报「已存在」/ `verify_hash` 不共用缓存 / submit 源码结构锁）。`tests/test_submit_payload.py` 的假 `FactorZoo` 补 `open_cached` 入口。

### 1.7 `fix(stacking)`: 冗余过滤（特征选择）不再看 mining 之后的截面（提交 `bc5538bd`）

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `alphaagent/factor/stacking/dataset.py::build_dataset_from_values` | `_sampled_corr(transformed, kept_arr, panel)` 传的是**整份 panel**（含 val / OOS / 盲测段），`mining_end` 只用于质量分 mask ⇒ `max_corr` 贪心剔除（特征选择）看到了 mining 之后的截面，样本外高相关的两因子会被剔掉一个 | 新增 `_mining_window_mask(panel, mining_end)`（`datetime <= mining_end` 行掩码，按**日**过滤 ⇒ 保留连续前缀，`_sampled_corr` 的日切片语义不变），冗余过滤前一次性算好，循环内只做数组切片 | 同一份数据、阈值 0.6、只改 `mining_end` 位置：正确边界下两个因子**都保留**，**去掉修复即变红**；对照臂（边界放到数据末尾 = 旧行为）必剔一个 ⇒ 用例有分辨力。`tests/test_stacking_redundancy_no_lookahead.py` 3 项 |

### 1.8 `fix(engine)`: 一字板判据改成双向比较 + `max_swaps` 少仓复核（提交 `48389a8e`）

复审发现 §2 那两条记录**都不准**：一条描述错了机制，一条根本不可达。

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `core/limit.py:81-83` | `one_up = limit_up & (open_ >= close - 1e-6)` / `one_down = limit_down & (open_ <= close + 1e-6)`——**单向**比较，只要求「收盘不高于开盘」⇒ 「开盘封涨停、盘中回落」被判成一字板。**不是**原文写的「恒等于涨停判据」（原文猜的 `low >= close` 需引入 `low`，实际病在比较方向） | `flat = (close - open_).abs() <= _pX_tol`、`one_up = limit_up & flat`；跌停侧同构，并在注释里写明「本函数不接收 high/low，盘中是否离开算不出来」 | 实测前收 10.0 / open 11.0(+10%) / close 10.3 ⇒ 修前 `limit_up=True` 且 `one_word_up=True`（错），修后 `one_word_up=False`。`tests/test_limit.py` 新增 5 项：开盘涨停后回落 / 封死 / 容差带内开盘后拉板 / 跌停侧对称 / `one_word ⊆ limit` 不变式。**去掉修复即变红**。消费面：`one_word_*` 只被该测试读，`prepare.py:418`、`runner.py:251` 都丢弃为 `_, _` ⇒ **对净值零影响** |
| `core/selection.py::max_swaps` | 记为「`keep` 含掉出候选池的老持仓 ⇒ 交集不足 `long_n` ⇒ 静默少仓」 | **未改代码，改记录**：穷举证伪，该路径结构性不可达 | 不变式 `allow ⊆ chosen ⊆ ordered_all`（`gated` 就是 `ordered_all`）⇒ `[k for k in ordered_all if k in picked]` 永远不丢票；`keep` 补位取自 `ordered_all[:long_n+max_swaps]`、`len(allow) <= max_swaps` ⇒ 前缀永远够补到 `long_n`；`long_n = len(chosen) <= len(ordered_all)` 恒成立。`tests/test_selection_max_swaps_name_count.py`（50 项）：`top_n{1,3,10,20} × max_swaps{1,2,5} × n_cand{1,5,10,30}` 参数化 + 300 组随机持集，断言名数 `== min(top_n, n_cand)`、无重名、权重和 ≈1；另有一项证明 `max_swaps` **确实**限制新进数（判据有效性对照）。曾写的「补位 + 告警」补丁判为死代码后回滚 |

### 1.9 `fix(stacking)`: σ_SR 未测到时不许把未校正的 PSR 按 DSR 名义发布（提交 `b4e07297`）

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `alphaagent/factor/stacking/significance.py::deflated_sharpe` | `expected_max_sharpe` 在 `sr_std_annual<=0` 时退回 `mean_sharpe_annual`（默认 0）⇒ 基准 `SR*` 变常数 ⇒ `dsr` 与 `psr` **数值相同**，却仍写进 `dsr` 键、落 `report["judgement_significance"]`、按 DSR 名义打印 | 新增**三态** `dsr_correction`：`applied`（`N>1` 且 σ_SR>0）/ `not_applicable_single_trial`（`N<=1`，`dsr==psr` 是定义）/ `unmeasured_sr_std`（`N>1` 但 σ_SR 未测或非正 ⇒ **`dsr` 与 `dsr_at_raw_trials` 一律 `None`**，PSR 照给）。`format_line` 第三态输出「未做多重比较校正（σ_SR 未测到，N=86）⇒ 只能看 PSR，不得引用 DSR」，不给判决口吻。`--dsr-sr-std` 的 help 从「缺省按 0 处理（不退化为无校正）」改为如实说明 | `tests/test_stacking_significance_dsr_correction.py` 8 项（三态各自成立 / 缺 kwarg 与显式 0 同路径 / 有 σ_SR 时 `dsr < psr` / 单试验 `dsr == psr` / 第二读数同步 / 第三态不出现「可判读」/ 三态字段恒在场）。**去掉修复即变红**（`KeyError: 'dsr_correction'`）。§70.54 的 `mean_SR=+0.950` 是最危险的场景（高位夏普里混着行情） |

> 这两条都不改判定链与门槛（`dsr` 本就不进 `passed`），存量 `report.json` 不回填
> （σ_SR 不可反推）⇒ §70.53 四窗基线不用重跑。

### 1.10 `fix(paper)`: 明细写库失败不再静默改落 JSON

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `core/paper/details.py` 的 `_add_order` / `_add_trade` / `_set_position` / `_add_snapshot` | `pg.configured()` 且 INSERT 失败 ⇒ 打一行 `[paper] SQLite xx写入失败`（文案还写成 SQLite，实际是 pg）**然后把记录写进 JSON**；而四处读路径（`account_orders` 等）只在 **SQL 读失败**时才回落 JSON ⇒ 那条被改道的记录 **SQL 读得通、页面上永远看不见**：订单凭空消失、估值曲线断点、持仓与净值对不上。更坏的是它把「存储层坏了」伪装成「今天没成交」——账户停在旧曲线上，`status` 仍是 `active` | 新增 `PaperWriteError(table, account_id, date)` + `_fail_write()`：`pg.configured()` 时写失败 = 真失败，先把 表名/account/日期/异常 记成一条 `error` 事件（`_add_event` 自己的 DB→JSON 降级是既有语义），再**抛**。JSON 只在 `not pg.configured()`（本地 JSON 模式）时写——那是另一套存储，不是降级。`unique/duplicate` 仍走幂等返回 0。`PaperWriteError` 从 `core/paper/__init__.py` 导出 | `tests/test_paper_details_write_guard.py`（11 项）：四条写路径各自「抛 + JSON 里不许出现该记录」；错误带 `table/account_id/date` 三上下文 + `date` 回落到 `signal_date`；失败留一条 `error` 事件且带 `table=`/`account_id=`；事件也写不动时不许掩盖原始异常；`duplicate` 仍幂等；JSON 模式四条照旧写 JSON；源码结构锁（`_fail_write` 恰好 5 处 = 4 调用 + 1 定义、四个旧 print 文案全消失）。**去掉修复即变红**（旧版会在 JSON 里留下订单） |

> 落点正好对：`run_paper_trade` 的 per-account `try/except Exception`（缺陷 OU 那层）会把
> `PaperWriteError` 转成 `_failed()` ⇒ 该账户 `processed="error"` + 事件带完整上下文，
> 同批后面的账户照跑。**残留（未改）**：`_add_event` / `_update_account_dates` 仍保留
> DB→JSON 降级（事件是诊断通路、且降级递归），以及 PG 逐语句自动提交 ⇒ 中途失败会留部分
> 明细行；后者修前同样存在，只是修前连「失败了」都读不到。

### 1.11 `fix(scripts)+docs`: 入口脚本退出码 / 硬编码路径 / 分片复用校验 / AGENTS.md 漂移

原 §2 那条 `[低]` 打包处理，四件事各自独立可回退：

| 位置 | 修前 | 修法 | 证据 |
|---|---|---|---|
| `scripts/blind_test_factors.py`、`scripts/promote_candidates.py`、`scripts/rescreen_candidate_pool.py` | 三个入口都 `return 0`：**「一条都没评到」与「全部通过」在退出码上同形**，cron/快捷方式只能 grep stdout（grep 到「失败」字样才知道出事，而 `--clean` 那一类副作用已经落地了） | 各自新增 `_exit_code()` + 具名常量，`__main__` 改 `raise SystemExit(main())`。**盲测**：0=全部成功 / 1=部分失败或台账没记上 / 2=一个都没成功；**晋升**：0=无报错 / 1=部分因子报错 / 2=全报错或零结果；**重筛**：0=正常（含 dry-run）/ 2=一条记录都没读到（门槛一条都没验过，不许与「全部通过」同形）。跳过类不计入失败 | `tests/test_entry_script_exit_codes.py`（14 项）：三张真值表（含 `(0,0)→2`、`(10,10,warn=True)→1`、`[]→2`、`skipped_reason` 仍 0）+ 结构锁（三处都必须 `raise SystemExit(main())` 且 `def main() -> int`）。三个 `--help` 不炸 |
| `backend/overnight_monitor_service.py` | `MONITOR_SCRIPT_CANDIDATES` / `LOG_DIR` 硬编码 `C:\Users\zhoubw\Desktop\quant\...` ⇒ 换机器/换账号就 `script_not_found`，而面板上只看到「启动失败」 | 新增 `DEFAULT_MONITOR_DIR` + `_env_path()`：`QUANT_MONITOR_DIR` 覆盖脚本目录、`QUANT_LOG_DIR` 覆盖日志目录（缺省 `<MONITOR_DIR>/logs`）。**不设环境变量时逐字节等于旧行为**（实测 `C:\Users\zhoubw\Desktop\quant` / `...\logs`），v2→v1 的后备顺序不变 | 实测两个分支：缺省 `MONITOR_DIR=C:\...\quant`、`LOG_DIR=C:\...\quant\logs`；`QUANT_MONITOR_DIR=D:\tmp\qmon` + `QUANT_LOG_DIR=D:\tmp\qlog` ⇒ 脚本候选变成 `D:\tmp\qmon\overnight_mining_monitor.v2.py`。`tests/test_overnight_monitor_state.py` 45 项全绿 |
| `scripts/factorzoo_weekly.py` | 同一个桌面日志目录写死在模块常量 + docstring 里 | `DEFAULT_LOG_DIR` 改 `QUANT_LOG_DIR` 优先；docstring 同步。**同一个环境变量名**，运维只记一个 | 实测：不设 ⇒ `C:\...\quant\logs`；设 `D:\tmp\logs_probe` ⇒ 生效；设空串 ⇒ 回落缺省（空串按未设置处理）。`--help` 正常 |
| `scripts/build_panel_cache_batched.py` | ①分片复用只看 `out.exists()`：改过 `--start/--end/--batch-days/--warmup-days` 后，第 i 个分片覆盖的已不是新 `seg_s~seg_e` 却照样复用 ⇒ **最终缓存缺日期而 meta 声明新区间，全程不报错**；②`os.replace` 原子换 parquet，但 meta 是 `write_text`（先截断再写）⇒ 崩在两步之间留下**新 parquet + 旧 meta**，loader 拿旧 `start/end` 命中新数据 | ①每片旁边落 `*.partmeta.json`（`start`/`end`/`warmup_days`/`build_start`/`rows`/`columns`），复用前逐字段比对，不一致即重建并**打印是哪个字段变了**；无 sidecar 的旧分片退化成读 parquet 自己的 `datetime` min/max 核对；写新分片前先删旧 sidecar（半截文件不会配旧 sidecar）；`--merge-only` 缺片改成 `FileNotFoundError` 点名缺哪片。②落盘顺序改成 **删旧 meta → 原子换 parquet → 原子写 meta**，任何时刻中断都只会得到「meta 缺失＝未命中（安全侧）」，不会出现错配对 | `tests/test_panel_cache_batched_parts.py`（11 项）：缺片/sidecar 一致/sidecar 三个字段各自不一致必须点名字段/坏 sidecar/无 sidecar 按实际范围通过/无 sidecar 且范围不符被拒/`_write_json_atomic` 不留 `.tmp`/两条结构锁（`unlink → os.replace → 写 meta` 的先后、sidecar 先删后写 parquet）/`merge-only` 缺片抛错 |

`AGENTS.md` 同步订正（第 1 条内存红线里的「`keep_columns` 参与缓存签名」）：
真签名是 `cnequity._facet_signature(focus_facets)`，`_find_cached_panel` 的命中判定只比
**数据面签名 + `start/end` + `include_fundamentals` + 请求列 ⊆ 缓存 schema 列名**（①②③ 三步）。
往 `keep_columns` 里加一列**不会**触发重建——只要那份缓存的 schema 里本来就有这一列
（6 年全量 `..._all` 有 232 列，`open`/`turnover` 都在）；真正会 miss 的是**请求列不在该缓存
列集里**。固定用 `("close","amount")` 的建议保留，但理由改成「少物化」而不是「签名」。

### 1.12 `fix(portfolio)`: 风险平价实现已坏（静默退化等权）+ 单票上限被归一化顶掉

`AGENTS.md` 里「组合内加权（`risk_parity` 在本仓库实现已坏，静默退化为等权）」这句话
**是对的**，本轮把它修成「实现正确」。三个独立缺陷，互相叠加：

| # | 位置 | 修前 | 病根 |
|---|---|---|---|
| ① | `risk_parity_weights` 目标函数 | `obj = np.var((w·mrc)²)` —— 对风险贡献**平方后取方差** | 平方后各资产按自身波动率被加权，量纲随 `vol⁴` 漂移；真平价应为「RC 全等」，这个目标的最优解不是它 |
| ② | 同上，约束形式 | Σ=1 交给 SLSQP 等式约束 + 有限差分梯度 | ①的目标在小尺度下梯度被判不出来 ⇒ **在初始点上就地 `success=True`**，返回等权，看上去「收敛了」 |
| ③ | 三个优化器的 `max_weight` | `min(w,cap)` 后**除以和** | 归一化把压顶项重新抬过 cap ⇒ n=3、`cap=0.2` 返回 `[1/3,1/3,1/3]`，每个都超上限且**一句话都没有** |

修前实测（`.temp\t_rp.py`，3 资产 vol 0.100/0.165/0.412、含相关）：

| 输入 | 修前 | 修后 |
|---|---|---|
| 常规 3 资产 | 权重 `[0.403,0.420,0.177]`、RC 极差/均值 **0.7019** | 权重 `[0.529,0.321,0.150]`、RC 极差/均值 **0.0** |
| 波动比 1:1:1/1000 | 权重 `[1e-4,0.0126,0.9873]`、RC 极差/均值 **2.985** | `[8e-4,9e-4,0.9982]`、**0.0**（解析解 `1/σ` 归一） |
| `n=3, max_weight=0.2` | `[1/3,1/3,1/3]`，无提示 | 放宽到 `1/n` 并 `RuntimeWarning` 点名「0.2×3=0.6<1 不可行」 |
| `n=3, max_weight=0.5` | `[1/3,1/3,1/3]`（cap 被顶掉） | `[0.5,0.335,0.165]`，Σ=1 且上限不破 |
| 全 NaN / 零方差 | 静默退等权 | 零协方差走良性极限（等权，无告警）；解不可用才告警并退等权 |

修法：

1. `risk_parity_weights` 换 Spinu(2013) 凸形式 `min ½·w'Σw − Σ b_i·ln(w_i)`（`b_i=1/n`），
   **解无约束**（L-BFGS-B + 解析梯度），再归一化。Σ 先归一到「平均方差=1」——乘常数不改变
   归一化后的解，但让 quadratic 项与 log 项同量级（否则 L-BFGS-B 在 `gtol` 上判不收敛）。
   首解不可用时换 TNC 重试一次；仍不可用才退等权并 `warnings`；**解可用但没完全收敛也出声**
   （等权比它更差，所以返回这个解而不是等权，但绝不静默）。
2. `_project` 改 **water-filling**：先归一化 → 压顶 → 缺口均摊给未压顶项、迭代到无溢出。
   顺序反过来（先压顶再归一化）正是缺陷③。
3. `max_diversification_weights` 同样有②的病（尺度不变目标 + Σ=1 等式约束，`n=4,cap=0.3`
   实测直接 `success=False`）⇒ 改**闭式解** `w ∝ Σ⁻¹σ`（`w'σ=1` 下最小化 `w'Σw` 的一阶条件），
   截负后投影；奇异协方差走伪逆。
4. 新增 `_feasible_max_weight()`：`max_weight` 非有限正数 ⇒ `ValueError`；`cap·n<1` 不可行 ⇒
   告警并放宽到 `1/n`。
5. `mean_variance_weights` 只补上限与不收敛出声（它的目标本身尺度可比，实测会动、不退回 w0）。

**边界（重要）**：`risk_parity_weights` **不在生产净值路径上**——只有
`core/event_engine/strategies.py` 的 demo、`core/event_engine/context.py::optimize_risk_parity`、
`scripts/selftest.py` 用它，`nan` 改成交叉路径都不动 ⇒ **本轮零净值影响**。
而「修好」≠「该上线」：`risk_parity` 本身仍属 `AGENTS.md` 36 条已实测证伪的方向
（组合内加权在选股层改掉了收益来源），此事只是把它从「代码缺陷」变成「口径正确但方向无据」。

回归 `tests/test_portfolio_risk_parity.py`（**25 项**）：不相关=逆波动解析解 / 相关资产 RC 相对
极差 <1e-4 / 极端波动比 4 档×解析解 / 尺度不变 / 置换等变 / 单资产 / 零协方差无告警 / NaN 协方差 /
求解失败必须告警且退等权 / 上限生效（3 个优化器）/ 不可行上限放宽告警 / 非法上限 `ValueError`×4 /
water-filling 投影 4 格 / `weights_from_returns` 三种方法 / 空表与未知方法 / 两条结构锁
（函数体不许再出现 `np.var(`、必须有 `np.log(w)`）。相关组 `pytest -k "portfolio or event_engine
or parity or optimize or weight"` **459 项全绿**；`selftest.py` 的四处调用在新实现下逐个复算通过
（`-W error` 无告警）。

### 1.13 `perf(engine)`: 阶段 1 八列一次 `unstack`（原 §4 第 6 项）

`core/engine/prepare.py::_prepare_backtest` 原来对 `close/open/turnover/am20/turn20/high/low/volume`
各做一次 `Series.unstack()`，每次都要重新因式分解同一套 `(date, code)` 索引。改成一次
`sub[cols].unstack()` + 逐列 `droplevel` 切片：

- 新增模块级常量 `PIVOT_COLUMNS`（八列的唯一真源）与 `_pivot_columns(sub, cols, cal)`；
  `pivot(col)` 命中 `mats` 直接返回，未命中退回原实现 `_widen`（`adjfactor` 走这条回落路径）。
- **逐列 `dropna(axis=1, how="all")` 不能省**：`codes_used` 由 `close.columns` 决定，全 NaN 的
  close 列必须丢；其他列丢了的列会被后续 `reindex(columns=close.columns)` 补回 NaN。整表在
  helper 返回时释放，稳态内存不变（只多一次列的临时视图）。

**真实面板实测**（`panel_v11_d0ce05c81aeb1493_all` 命中的 2024H2 段、4000 只 × 125 日 /
49.6 万行 × 7 列，`alpha_panel_to_engine_frame` 产出的引擎长表）：旧实现 **0.265s** →
新实现 **0.093s（2.85×）**，`assert_frame_equal` **逐位相同**。合成 2.4M 行 × 8 列上
1.037s → 0.374s（2.8×），说明倍数与规模无关。

**顺带订正 §4 第 6 项原先的定性**：阶段 1 的 pivot 整段在真实面板上只有 **0.27s**，
它从来不是「回测主要耗时」；回测时间大头在 `simulate.py` 的逐日撮合循环。这次改动是
「顺手清掉一个不必要开销」，不是性能救命。回归 `tests/test_engine_prepare_pivot_equiv.py`
（9 项：八列/两列、某 code 的 am20 全 NaN 该列丢而 close 保留、close 全 NaN 的 code 被丢、
交易日整日缺失后 `reindex(cal)` 补 NaN 行、请求列不在面板→不产键、全不匹配→`{}`、
重复 `(date,code)` 保留最后一条、两条源码结构锁）。

### 1.14 `perf(engine)`: `factor="pred"` 懒构建技术因子帧（提交 `214d43fa`）

`core/engine/factor_matrix.py::_build_factor_matrix` 原来**无条件**执行
`builder(close, am20, turn20)`——把 20 余个技术因子帧（`mom20`/`vol20`/`ma_cross*`/
`pb`/`roe`… 每个都是全宽表 rolling/max/std）整盘算一遍；而 `factor="pred"` 的读数
**只取 `factors["pred"]` 一格**，且这一格由 `_inject_pred_factor` 从外部分数注入，
与前面算的帧毫无关系 ⇒ 那批帧算完就地丢弃。

**实测（profile，不是估算）**：4 个月 × 4,983 列面板 + 外部 `scores.parquet`
（`stacking/20261206_172139`）的 `run_backtest` 全程 **3.03s / 529 万次调用**，
其中 `rolling._apply_columnwise` cum **1.681s**、`rolling.mean` cum 1.328s、
`rolling.max` 0.138s、`rolling.std` 0.163s —— 调用方经 `print_callers` 定位到
**唯一一处**：`core/engine/factors.py:154 build_factor_frames`（`prepare.py` 里的
rolling 只有本口默认关掉的 `chandelier_period`）。即 **54% 的回测时间花在随后被
丢掉的帧上**。

**改法**（只省不做、判定链一字未动）：新增局部开关 `lazy_pred_only`，命中时
`factors = {}` 再注入 pred。触发条件**穷举**四条「真的会读其它帧」的支路——
① `factor_weights`（`build_composite_factor` 按名字取多个帧）、② `use_screener`
（`screener_factor_names` 默认取全部帧）、③ `risk_neutral`（`build_exposures`
读 `mom20/vol20/pb/roe/rev_yoy`）、④ 自定义 `factor_builder`（行为未知）。
缺键一律走调用处既有的 `.get(...)` 回落；返回 dict 加 `factor_frames_built`
（`False` = 本次读数只用 pred 一格）供归因。

**A/B（同一面板、同一分数、只差这一处）**：nav **逐位相同（最大偏差 0.000e+00）**、
`metrics` **11/11 键逐项相同**；`run_backtest` **1.841s → 0.847s（2.17×）**，
省 **0.994s**。回归 `tests/test_engine_factor_frames_lazy.py`（6 项：净值/指标等价、
pred 支路一次都不构建〔monkeypatch 成"一调就炸"〕、两条多帧支路仍构建、自定义
builder 不被绕过、源码结构锁）。相关 test 组只剩 4 条**修前既有**的缺失型失败
（`test_engine_gate_delivery_entry`×2、`test_stock_daily_wide_units`×1、
`test_caliber_family` 缺 `quant_data/panel/tech_universe_sw.csv`）。

**诚实边界**：这只对「`factor="pred"` + 外部分数」这条主链路有效（ML 门禁/回测页
都是它）；单因子技术因子回测（`factor="mom20"` 等）一分不省——那条链路的因子帧
本来就是产品。复盘脚本：`.temp/prof_engine.py`（profile + callers）、
`.temp/time_lazy.py`（计时）、`.temp/ab_lazy.py`（等价性）。

### 1.15 方法论订正：cProfile 在 numpy 热路径上会虚高，改用阶段计时

**先说结论**：本轮的优化排序**不再用 cProfile 的 cum 值定**。原因是一次实测反例——

在真实面板（4 个月 × 4,983 列）上 `cProfile` 报 `pct_change` cum **0.413s、占 29%**，
排在所有 pandas 方法第一位；但把同一段包进 `perf_counter` 直接计时，真实成本只有
**~10ms**。差别在于 `DataFrame.pct_change` 内部对 4,983 列逐列调用 `Series.pct_change`
⇒ cProfile 记到 **4,983 次** Python 帧进入/退出的开销（每次 ~80µs 的 profile hook），
而真正的 numpy 减法不到 10ms。**凡是「一次调用 → 上千次 Python 级子调用」的方法，
cProfile 的 cum 主要量的是它自己的开销。**

替代方案（已脚本化，`.temp/phase_time2.py`）：把阶段函数用一层
`func_times` 包裹，成功返回后按 `perf_counter` 累加，**跑 3 次取最优**（避免首次
`import`/页错误/GC 抖动）。同时脚本里对争议方法做**单项计时**（`df.unstack` /
`df.set_index` / `df.sort_values` / `df.duplicated` / `df.copy` / `df.reindex` /
`df.dropna`），只信这一列，不信 cum。

**诚实阶段表**（worktree、真实面板 `panel_v11_d0ce05c8…`、窗口 2024-07-01~10-31 ⇒
`sub` 484,884 行 / 98 日 / 4,970 票；`factor="pred"` + `stacking/20261206_172139` 分数）：

| 项 | 改前（`4e71f3e5` 父提交） | 改后（`a70c15cb`） | 变化 |
|---|---|---|---|
| `run_backtest` wall | 499ms | **445ms** | **1.12×** |
| `prepare(total)` | 288.3ms | **188.7ms** | **−34.5%** |
| `_pivot_columns` | 68.4ms | **30.9ms** | −55% |
| ├ `df.unstack`（在 `_pivot_columns` 内） | 39.5ms | **0** | 散射替代 |
| ├ `df.set_index` + `df.sort_values` + `df.duplicated` | 95.3ms | **0** | 三步整段删除 |
| `_st_mask_from_panel` | 27.4ms | **6.1ms** | −78% |
| `df.copy`（16 次） | 14.5ms | 6.6ms（8 次） | 去重/排序段删掉后次数减半 |
| `df.reindex`（9 次） | 12.9ms | 10.4ms | — |
| `df.dropna` | 6.3ms（8 次） | 0.4ms（1 次） | 逐列 dropna 归零 |

wall 只降 1.12× 而 `prepare` 降 34.5%，是因为本窗口 `run_backtest` 里 `prepare` 只占
57.8%，剩下的 `_simulate` + `_finalize_result` 一分没动 —— **这也是下一处该改的地方**
（见 §4 第 1/5 项）。

### 1.16 `perf(engine)`: 入口先按日筛再按票筛（1.70×）+ 展宽表改纯 numpy 散射

**(a) 入口筛选顺序**（提交 `4e71f3e5`、回归 `tests/test_engine_prepare_entry_filter.py` 4 项）

原入口先 `panel[panel["code"].isin(codes)]` 再按日期窗切片：`codes` 是 4,983 只，
在 4.34M 行全历史上做 `isin` 建 4.15M 行中间表，随后才按窗口切到 485k 行 ——
实测 `isin` 71ms + 取数 93ms + 再按日筛 29ms = **193ms**，占 `run_backtest` 的 28%。
改成先按日筛（4.34M → 485k，布尔索引）再按票筛：**47ms**。两者都是布尔索引、都保持
原行序，最终集合与顺序完全相同。`run_backtest` **0.829s → 0.488s（1.70×）**。

**(b) 展宽表改纯 numpy 散射**（提交 `a70c15cb`）

`unstack` 之前必须先对 `sub` 做 `duplicated(keep="last")` + `sort_values` +
`set_index(["date","code"])`，真实面板上这三步 **102ms**，目的只是让 `unstack` 能吃。
散射直接算：行号 = `searchsorted(cal)`、列号 = code 列序上的 `Index.get_indexer`、
`mat[row, col] = values`。**重复键天然「后写覆盖前写」= keep="last"**；缺失的
(日, 代码) 组合天然留 NaN；全 NaN 列用 `np.isnan(mat).all(axis=0)` 丢弃，与
`dropna(axis=1, how="all")` 同口径。`adjfactor` 这类未进 `PIVOT_COLUMNS` 的列走同一个
`_widen` ⇒ **`_prepare_backtest` 里 `unstack` 出现次数归零**。行/列号抽成
`_long_to_wide_keys`，由调用方**只算一次**喂给 8 + N 列与 `st_mask`。

**一个必须记住的坑**：列号不能用 `np.searchsorted` 查 object dtype 的 string 数组 ——
它是 Python 级逐元素比较，实测把散射总收入从 20ms 拖到 **167ms**（比被替换掉的
`unstack` 还慢）。必须用 `Index.get_indexer`（哈希表，~4ms）。

**逐位等价证据（同面板、同分数、只差这一处）**：nav 82 点 **max|diff| = 0.000e+00**、
`metrics` 全等（夏普 `1.8854757124993036`、超额年化 `−0.08418434230732785`）、
o2o 收益矩阵 (82 × 5,274) **max|diff| = 0.000e+00**、脚本退出码 0。
回归扩到 13 项：未排序重复键 keep=last、打乱行序逐位不变、`keys` 复用与自算一致、
非数值列回落 `unstack`、`st_mask` 长表/索引两种形态逐位相同、结构锁改为
「keys 只算一次 + 无 unstack」。相关 5 个 test 文件 **37 项全绿**。
复盘脚本：`.temp/phase_time2.py`（阶段 + 单项计时）、`.temp/probe_sort_dup.py`
（duplicated/sort/set_index/lexsort 对比）、`.temp/ab_o2o_real.py OUT.json`（A/B + 逐位比对）。

### 1.17 `perf(selection)`: 全序位次只算一次（提交 `1dcaf97f`）

`PortfolioBuilder.rank_select` 每次调用都在 `order` 上重排全池再逐元素 `int()`；
一次 `build_targets` 里要按多个键（分数、am20 掩码）各排一遍。改为把排序结果与位次
字典**算一次复用**、`tolist()` 一次拿到原生 int（逐元素 `int()` 在 4,970 个元素上
≈3ms，`tolist()` 近 0）。`run_backtest` 实测 **−18ms**，nav 逐位相同。
`equal_weights` 是 `staticmethod`（不可被 `setattr` 包 wrapper），改的是调用方而非它本身。

### 1.18 `perf(engine)`: `build_limit_flags` 改纯 numpy，并顺手修掉 ST 缺列的 object 退化（提交 `434efbd0`）

修前 `_prepare_backtest` 的 limit 段 16.2ms，三段改造（**判定口径一字未动**）：

1. **ST 对齐改「交集位置 + `np.ix_` 赋值」**。原写法 `st_mask.reindex(...)` +
   `to_numpy(dtype=bool, na_value=False)` 有个**真 bug**：bool 表 reindex 出缺失列时
   dtype 退化成 `object`，`na_value` 不生效 ⇒ `bool(nan) == True`，**缺 ST 标记的票
   反被当成 ST**（`tests/test_limit.py::test_st_mask_missing_column_falls_back_to_board`
   修前直接红）。改成先求两表列交集、再按位置整体赋值，缺列天然落在「非 ST」侧。
2. **涨跌停判据改两段布尔或**：删掉 `ratios = np.where(st_np, _ST_RATIO, base_ratios)`
   这个 float 比值矩阵（4.34M 元素纯分配，~4ms），改
   `limit_up_mat = open_ret >= base_ratios - 0.005` 再 `|= st_np & (open_ret >= _ST_RATIO - 0.005)`。
   等价性：`st_band(0.045) ≤ band(≥0.095)` 恒成立 ⇒ ST 单元格 OR 结果正好取 `st_band`，
   与旧 `np.where` 逐位相同；ETF（`limit_ratio == 1.0`）已被 `st_np &= base_ratios < 1.0` 排除。
3. `limit_ratio` 加 `@lru_cache(maxsize=8192)`（纯函数，单次回测 4,970 次 `startswith`，
   网格回测里跨臂复用）。

**读数**：`build_limit_flags` **16.2 → 10.0ms**；`run_backtest` 配对交替实测
**349/348 → 326/327ms（−22ms / −6.4%）**；A/B 对账 nav `max|diff| = 0.0`、
`metrics diff = {}`、末值 `1.2154544029267573`；`test_limit.py` 等 5 个文件 **65 项全绿**。

### 1.19 `perf(engine)`: prepare 入口筛选再省 20ms（提交 `bb581a8f`）

入口筛选修前 49ms = 日期掩码 14.5ms + 取数 15.1ms + `[isin].copy()` 15.4ms。

1. **日期掩码改「判序 + searchsorted + 填一段 True」**：面板实测
   `is_monotonic_increasing=True`（判序 5ms），排序成立时只需两条边界。
   **坑（必须记住）**：把 ns 精度的 `np.datetime64` 直接喂 `searchsorted`，numpy 会把整列
   提升到 `[ns]`（4.34M×8B = 35MB 复制）⇒ **0.19ms 变成 28.1ms**；把右值
   `.astype(_dates.dtype)` 显式落到列的 `[ms]` 单位才是 0.19ms。未排序时退回逐元素比较，
   两分支掩码用 `np.array_equal` 验过**逐位相同**。
2. **去掉 `sub[ism].copy()`**：`sub` 在函数内全程只读（只有列访问与 `to_numpy`，
   返回值 dict 里没有 sub），落成视图，省一次 486k×11 整块复制（~5ms）。

**读数**：`date_mask` **14.5 → 5.2ms**、`[isin].copy()` **15.4 → 11.8ms**；
`run_backtest` 配对 **304/310 vs 326/327ms ⇒ −20ms**；A/B 同上（`max|diff| 0.0`）。

### 1.20 `perf(engine)`: `_long_to_wide_keys` 两处建表改 `factorize`（提交 `4be4cb09`）

行号与列号原来各要两趟哈希（`unique` 12.5 + `get_indexer` 11.6；行号还要
`astype("datetime64[ns]")` 复制 486k×8B）。改各一趟 `pd.factorize`：

- 列号：`factorize` 直接给编码 + 去重值，字典序靠 4,900 个元素的 `argsort` 还原成 rank，
  `col = rank[编码]` ⇒ **23.9 → 18.2ms**；
- 行号：`factorize(date)` 只有 98 个唯一日期，只对这 98 个查 cal 再按编码取 ⇒ **6.0 → 3.2ms**。

**硬约束**：列序必须仍等于 `pd.Index(unique).sort_values()`（`codes_used` 顺序参与并列时的
稳定排序），已用 `Index.equals` 验过 True；映射用 `np.array_equal` 验过逐位相同。
配对实测 **229/235 vs 234/248ms ⇒ −5ms**；A/B 同上。

### 1.21 累积读数（配对交替，同进程条件，`1dcaf97f^` → `4be4cb09`）

| 项 | 基线 | 现在 | 变化 |
|---|---|---|---|
| `run_backtest` wall | 353 / 359ms | **230 / 233ms** | **1.54×，−35%** |
| `prepare(total)` | 189ms | **120ms** | −36% |
| `build_limit_flags` | 16.2ms | 10.0ms | −38% |
| 入口筛选 | 49ms | 29ms | −41% |
| `_long_to_wide_keys` | 30ms | 21ms | −30% |

四个提交全部 nav `max|diff| = 0.0`、`metrics diff = {}`、末值
`1.2154544029267573` ⇒ **纯提速，零口径漂移**。剩余壁钟里 `prepare` 52.8%
（`_pivot_columns` 24.3ms 是它内部最大单块）、`_simulate` 约 32%、`_finalize_result` 约 12%。

### 1.22 `perf(engine)`: `weight_history` 稀疏化（提交 `71ca9522`）

前四条都落在 `prepare` 侧。这一条是**profile 反过来指着收尾段**的结果：`prepare` 那几笔做完
以后重跑 cProfile，`_finalize_result` 一次就吃掉 tottime **42ms**，比 `_simulate` 本体
（13ms）还大；顺着排下去，`builtins.abs` 竟有 **408,360 次调用 / 23ms**——这个数量等于
`nav_len × K = 82 × 4,970 = 407,540`，指纹非常明确：

```python
weight_history = [{codes_used[k]: float(v) for k, v in enumerate(h) if abs(v) > 1e-9}
                  for h in wh_list]
```

逐日 `enumerate` 整个 (T × K) 持仓矩阵，而每天真正非零的只有持仓那 10 只：
**输入规模 O(T·K) = 40.7 万格，实际信息量 O(T·持仓数) = 810 个键**。改法是先用
`np.nonzero(h)[0]` 把候选位置压到 O(持仓)，再按 `|w| > 1e-9` 筛，最后
`dict(zip(keys, vals))` 一次建出。

等价性靠两件事守住，都写进代码注释：
- `np.nonzero` 返回**升序**下标，与 `enumerate` 的 k 递增同序 ⇒ 字典插入顺序不变
  （`weight_history` 的消费方有直接按序取首个的，顺序不是装饰）；
- 阈值 `1e-9`、`float(v)`、键类型 `codes_used[k]` 一个字没动；`keep.all()` 时跳过筛选分支，
  省掉一次 4,970 长的布尔索引。

A/B（同进程、新旧交替、每臂 3 次）：
`wall 0.3005/0.3028 → 0.2137/0.2103`（best **−0.093s，−31%**）；
`weight_history` 逐日 `sha256` 全等（**n_entries 810 / n_days 82 全等**，指纹用
`json.dumps(list(row.items()))` 生成 ⇒ **插入顺序也验过**）；`nav_last`
`1.2154544029267573`、`nav_sum` `82.69701378223871`、`metrics diff {}`、`n_trades 82` 全等。
单测 8 个文件 66 项全绿（`test_attribution_ep.py` 与 `test_engine_cash_history.py` 都直接读
`weight_history`）。

**这条的教训**：§1.15 记的「cProfile 在 numpy 热路径上虚高」是**局部**结论——挡住的是
「按 cProfile 排 numpy 调用」，不是「不看 cProfile」。恰恰相反，`builtins.abs` 这种
**调用次数本身就是读数**的内建函数（40.7 万次 = T×K，不可能是巧合）是 cProfile 最不会
骗人的地方：它在告诉你「有一个 Python 级循环跑遍了整个矩阵」。判据是
「`ncalls` 能不能被数据形状整除」。

### 1.23 累积读数（配对交替，`3fb06309` → `71ca9522`，六个提交）

同进程、同面板、同 kwargs、新旧交替、每臂 3 次取 best：

| 项 | 基线 `3fb06309` | 现在 `71ca9522` | 变化 |
|---|---|---|---|
| `run_backtest` wall（本轮窗口） | 453.8 / 456.4ms | **272.7 / 270.7ms** | **1.67×，−40%** |
| `run_backtest` wall（§1.21 那个窗口） | 353 / 359ms | 230 / 233ms（前五笔） | 1.54× |
| `prepare(total)` | 189ms | 120ms | −36% |
| `_finalize_result` | 76ms cum | ~**10ms** | −87% |
| `build_limit_flags` | 16.2ms | 10.0ms | −38% |
| 入口筛选 | 49ms | 29ms | −41% |
| `_long_to_wide_keys` | 30ms | 21ms | −30% |

六个提交**全部** nav 末值 `1.2154544029267573`、`metrics diff = {}`、`weight_history` 指纹
全等 ⇒ **纯提速，零口径漂移**（跨基线臂与 HEAD 臂直接对比也逐位相同）。

**机器负载会漂**：同一个 HEAD 在 1 小时内 best 从 0.207 漂到 0.271（+31%），
所以 `1.67×` 与 `1.54×` 不是矛盾，各自只在**自己的配对窗口内**成立。
只报绝对值不报配对窗口的加速比在本机上是没有意义的。

剩下的壁钟已经没有单块 >35ms 的了：`_pivot_columns` 26ms、`_long_to_wide_keys` 的
`pd.factorize` 22ms（这是 §1.20 换来的，比 `unique+get_indexer` 的 23.9ms 只快一点，
但那次同时省了行号表）、`build_targets` 81 次共 52ms（内含 `argsort` 22ms，
每天对 4,970 个分数排一次全序——要动它得改选股语义，不做）、`execute_targets` 13ms。
**再往下走只有结构性一条路**（`prepare` 结果跨 arm 缓存），那是「改架构」不是「改实现」，
归 §4。

### 1.24 `perf(engine)`: `_pivot_columns` 列集只由 `close` 裁决，删掉六次全表 `reindex`（提交 `4c2f8a3c`）

§1.23 收尾时 `_pivot_columns` 是最大的一块（tottime 19ms / cum 27ms）。它的形状是
**「每列各自 `dropna(axis=1, how="all")`，再由调用方逐列 `reindex(columns=close.columns)` 对齐」**：

```python
mats = {col: _pivot(col) for col in PIVOT_COLUMNS}     # 每列自己的列集
close = mats["close"]
for name in ("open_", "turnover", "am20", "turn20", "high", "low"):
    mats[name] = mats[name].reindex(columns=close.columns)   # 六次全表 take
```

两句都在描述同一件事——**最终列集由 `close` 决定**——只是分在两步做。所以改法不是
「把 reindex 写快点」，而是**把裁决权收进 `_pivot_columns` 一次做完**：新增关键字参数
`column_source="close"`，只有锚列算 `~np.isnan(mat).all(0)`，其余列直接散射到同一套列位上
（`remap[col]` 取 −1 的代码自然落空），各自的 `isnan` + `dropna` + `DataFrame` 复制全部消失。
单列调用（`_widen` 的 adjfactor/volume 回落）没有可共享的锚列，保持原语义（本列自己 dropna）。

**等价性论证**（不靠实测，靠两条路径的净效果）：
- 「本列有值但 `close` 全 NaN」的代码：旧路径先被本列保留，随后被 `reindex` **丢掉**
  ⇒ 净效果 = 现在散射不到（`remap = -1`）；
- 「`close` 有值但本列全 NaN」的代码：旧路径先被 `dropna` 丢掉，随后被 `reindex`
  补成整列 NaN ⇒ 净效果 = 现在散射后整列 NaN。

即**两条路径丢的是同一批列、补的是同一批 NaN**，改的只是「谁裁决、在第几步裁决」。

**逐位验证**（`.temp/fp_frames.py`，直接调 `_prepare_backtest`）：同一份 `BacktestConfig`
（2024-07-01~2024-10-31、95 天窗、4,970 列）下取 8 个宽帧（`close`/`open_`/`turnover`/
`am20`/`turn20`/`high`/`low`/`volume_w`）与 11 个中间矩阵（`valid_close`/`valid_open`/
`close_mat`/`close_fill_mat`/`open_mat`/`turn_mat`/`am20_mat`/`o2o`/`c2c`/`corp_ratio_mat`/
`adjfactor`），逐项记 `shape` / 值 `sha256` / 列名 `sha256` / NaN 数 / `sum` / `codes_used`：
新旧两份 JSON **`diff keys: []`**（8 帧 `cols_sha` 全 `bd41b90605c9dea9`、shape 全
`[98, 4970]`）。

**A/B 读数**（同进程、新旧交替、每臂 2 次、取 best）：

| 项 | 旧（`d9ee6efb`） | 新（`4c2f8a3c`） | 变化 |
|---|---|---|---|
| `run_backtest` wall | 0.1959 / 0.1971 s | **0.1757 / 0.1773 s** | **−17~21ms，1.11~1.12×** |
| `nav_last` | 1.2154544029267573 | 同 | 逐位相同 |
| `nav_sum` 差 | — | 0.0 | — |
| `metrics` diff | — | `{}` | — |
| `weight_history` / `n_trades` | 810 键 / 82 | 同 | 逐字节相同 |

⚠️ 绝对壁钟又漂了一轮：同一天更早的配对里 HEAD 是 0.271，本轮旧臂只有 0.196（机器负载）。
**加速比只在本配对窗口内成立**，不要与 §1.23 的 1.67× 相除。

**单测口径变更（必须记）**：`test_engine_prepare_pivot_equiv.py::test_all_nan_column_is_dropped_per_column`
旧断言是「`am20` 整列全 NaN 的代码要被丢掉」——那条断言描述的正是**现在已经不存在的
「逐列各自 dropna」**，按新契约它是错的（列集由 `close` 决定，该代码必须占位为 NaN，否则
下游按列号取数会错位）。已改名 `test_all_nan_column_is_dropped_per_anchor` 并改为断言
「该代码在每帧都占位、值为 NaN，且与 legacy 逐列语义 + `reindex(columns=close.columns)`
逐位相同」。新增 `tests/test_engine_pivot_column_linkage.py`（6 项）专门钉住新契约：
锚列裁决列集 / 非锚列全 NaN 占位 / 与 legacy + reindex 逐位相同 / 重复键 `keep="last"` /
单列回落语义 / 全保留走直通散射。相关组 33 项全绿。

顺带记录两条**与本次改动无关**的既有红：`test_panel_fundamental_determinism` 与
`test_stock_daily_wide_units::test_end_to_end_engine_amount_is_yuan` 在 worktree 里因缺
`CNEquity/configs/*.toml` 失败（环境）；`test_engine_gate_delivery_entry` 的两项在
**旧代码上同样红**（已用 stash 复验），属 §1 之外的既有问题，不在本轮范围。

### 1.25 执行层四条口径缺陷 + 限价层 ST 板块（提交 `08161d7f`、`222529d1`）

§1.1–§1.24 动的是**速度**（同一个答案算得更快）。这一节动的是**答案本身**：回测引擎在
「现金能买到多少 / 卖得出去多少 / 冲击算多大 / 哪一格算涨停」四处用了与实际规则不一致的
口径。四条已修并上单测，一条（`weight_band` 绝对值语义）属口径变更只报告。

#### 缺陷① 买入现金校验漏最低佣金与过户费 ⇒ 现金可以被打成负数

旧买入段用**只含佣金率**的单手成本判「买不买得起」：

```python
gross = px * (1.0 + self.buy_cost)          # 0.00025，不含 max(…, 5.0) 与过户费
cash_lots = int(result.cash // gross // self.lot_size)
...
result.cash -= amount + fee                 # 这里才用真的 buy_fee()
```

两端不一致：判定乐观、扣款写实。实测 `cash=1001.00`、一手 1000 元、`buy_fee(1000)=5.00`
时判成买得起 1 手，成交后现金 **−4.01**。它自限（下一笔就被拒）但破坏「现金≥0」不变式，
并把这类拒绝混进「现金不足/预算过小」计数里。

**修法**：新增 `_lots_affordable(cap_value, px)`——从乐观上界（`cap//(px·lot)`）起逐手
回退，每步实扣 `buy_fee(lots·lot·px)`，返回真正买得起的整手数。

#### 缺陷② 卖出三条路径没有 `max_participation`，只有买入有

买入段有 `liq_lots = int((am20·参与率)/gross)//lot`，清仓 / 减仓 / 止损三段直接
`shares = 持仓全额`。实测 ADV=1 万元、`max_participation=0.1`：

- 买入 10% 目标 → `liq_lots=0`，被拒（这是对的）；
- 同一只票卖 10 万股 @10 元 = **100 万元成交 = ADV 的 100 倍**，无拒单、无部分成交。

即**限流只约束做多不约束退出**，回测在低流动性票上给出「进得来、随时出得去」的假流动性。

**修法**：新增 `_sell_cap_shares(shares, px, adv_value)` = `min(shares, floor(ADV·参与率
/(px·lot))·lot)`；`max_participation<=0` 或 ADV 非有限时原样返回（关闭即旧行为）。三处
统一调用，部分成交保留剩余持仓，全额拒单记 `流动性不足(参与率)`，`trades_detail.shares`
记实际成交股数而非下单股数。

#### 缺陷④ 止损路径不套冲击，与清仓路径两套价

清仓段早就有 `px *= (1 - _impact(...))`，止损段没有。同一笔 100 万元卖出：
清仓价 **9.80**（含 2% 冲击）vs 止损价 **10.00** ⇒ 止损在回测里系统性少记 2.0%
（本例 2 万元）。这是**按开关键分开的两条记账链**，同一笔单子换个触发原因就换个价。

**修法**：止损段补上同一个 `_impact` 与 `_sell_cap_shares`，与清仓/减仓同口径。

#### 缺陷⑤ 买入冲击按名义预算算，不按实际成交额

旧代码 `impact = self._impact(budget, am20)` 里的 `budget` 是**下单前**的名义目标额，
而实际成交往往小一个量级（限流、整手取整、现金约束）。实测预算 10 万而成交 9,017 元：
套 0.006325，按成交额应 0.001903 ⇒ **高估 3.3 倍**（预算越偏离成交，倍数越大）。

**修法**：新增 `_buy_plan(budget, cash, px, adv)` 作为「预算 / 现金 / 参与率」三重限制的
唯一实现，先定股数、再按**实际成交额**重算冲击与价格。

#### 缺陷 L1 限价层：ST 的 5% 被套到所有非基金板块

```python
# 旧：st_np &= base_ratios < 1.0     ← 双创(20%)、北交所(30%) 的 ST 也被判 5%
st_np &= np.isclose(base_ratios, _ST_APPLIES_TO_BASE)   # 新：只对主板(10%)生效
```

交易所隐含比例实测（7 年面板、n=15031）：主板 ST **0.0501**、主板非 ST **0.1000**、
双创 ST **0.2000**（96.9% 落 0.199~0.202）。旧掩码让科创/创业 ST 只涨 5% 就被判涨停
（买不进）、只跌 5% 就被判跌停（卖不出）。

口径读数：7 年涨停格 **51724 → 只修 ST 板块 50666**（去掉 **1058** 个假标记）；
2025-04~2026-08 真值对拍 `TP=6387 / FP=1943(误报 23.33%) / FN=23` → 只修 ST 板块
`FP=1708(21.10%)` → 再叠 `pre_close` 才到 `FP=1199`。ST 占 (票,日) **2.93%**，而策略
top10 买入命中 ST **13.66%** ⇒ 这条不是纸面缺陷，但**本轮所有回测窗口上它的净影响都是 0**
（见下表），如实记录为「机制已修、样本未覆盖」。

#### 回归测试

`tests/test_execution_liquidity_symmetry.py`（**6 项**，旧代码上 **5 红**）：
现金非负 / 现金边界恰好够一手 / 清仓受参与率上限 / 减仓受参与率上限 / 止损含冲击 /
冲击按实际成交额。`tests/test_limit.py` 增 2 项（双创与北交所 ST 不被 5% 判停、主板 ST
仍 5%），共 **16 passed**。相关组（limit + execution + etf + 基金腿 + st_mask + 新增）
**38 passed**。

最小复现脚本 `.temp/repro_exec_fix.py`（直接构造 adapter，不跑回测，逐例打印旧值 vs 新值）：

```
① cash=1001 成交手数=0 cash_after=1001.00 OK(非负)      ‖ 旧: 1 手, cash=-4.00
② 卖出金额=1000.00（上限 1000）剩余=99900股 OK(受限)    ‖ 旧: 1000000.00，超上限 1000 倍
④ 止损成交价=8.0000（应 8.0000，名义 10.0）OK(含冲击)   ‖ 旧: 10.0000，降幅 0.00%
⑤ 成交额=9017 implied=0.001897 按成交额=0.001899 OK     ‖ 旧: 按预算 0.006325
```

#### 四臂 A/B（同一份分数、同一窗口，只换被修口径；`.temp/ab_fix.py`）

三窗：`w1_10w` 2024-07-01~10-31 资本 10 万 `impact_coef=0`；`w2_100w` 同起始到 12-31 资本
100 万；`w3_impact` 同 w1 但 `impact_coef=0.5`。

| 臂 | w1 `nav_last` / 费用 | w2 `nav_last` / 费用 | w3 `nav_last` / 费用 |
|---|---|---|---|
| A HEAD | 1.215454 / 2349.562239 | 1.255384 / 26198.936043 | 1.209828 / 2343.307897 |
| B 只修 limit | **与 A 逐位全等** | **与 A 逐位全等** | **与 A 逐位全等** |
| C 只修 execution | 1.215648 / 2349.205329 | 1.255410 / 26199.217033 | 1.209374 / **2326.613726** |
| D 都修 | 与 C 逐位全等 | 与 C 逐位全等 | 与 C 逐位全等 |

**必须如实写出的两件事**：

1. **限价层修复在这三个窗口零影响**（NAV / 费用 / 成交笔数完全一致），2024H2 与
   2024-07~2026-06 长窗、2025 年窗复跑也一样（`.temp/ab_st_long.py`，新旧两臂所有指纹
   逐位相同）。原因是这个 top10 组合没碰到「双创/北交所 ST 的边界格」⇒ 该缺陷用**机制
   单测 + 7 年口径分解**证明，**不声称回测收益变化**。
2. **执行层修复在关闭冲击时几乎不动**（w1 费用 −0.36 元、NAV +0.016%；w2 费用 +0.28 元，
   因为卖出限流让部分减仓顺延到下一日），**在开启冲击时才有量级**（w3 费用
   2343.31 → 2326.61，**−16.7 元 / −0.71%**，NAV −0.037%）⇒ 缺陷⑤的量级取决于
   `impact_coef`，默认 0 时它不咬人。

三窗拒单只有一种 `reason`：`现金不足/预算过小`（w1 268 / w2 143 / w3 274），**没有出现
`流动性不足(参与率)`** ⇒ 10 万/100 万口径下 ADV 限流不触发，它靠极小 ADV 的单测证明
（ADV=1 万元时上限生效）。

#### 未修（只报告，属口径变更或他人范围）

- **`weight_band` 是绝对值语义**（`core/execution.py` 减仓段 `excess_value <= pv·band`、
  基金腿同款）：`pv=1e5`、`band=0.10` 时持仓 24%（超 14%）不减仓、26%（超 16%）才减；
  `position_scale=0.5` 时需 4 倍超配才动 ⇒ `AGENTS.md` 红线 1「`<1` 强制
  `sell_down_to_target`」只在极端超配才生效。改它=改口径，须单独 A/B。
- **基金腿收四个费用 kwarg 只 `print` 就丢**（`_fee` 系列在 ETF/基金分支未接线）。
- **`core/paper/rebalance.py` 有同款买入预算与限流问题**，属模拟盘链路，本轮不动。

#### 选股层三条（S1/S2/S3，已修，详见 §1.26）

- **S1 `core/selection.py:146-149`**：`argsort(kind="mergesort")` 把 NaN 排末尾、
  `order[::-1]` 翻到首位；`gate()` 只在 `min_score is not None` 时过滤 ⇒ `ascending=False`
  且不传 `min_score` 时 **NaN 被选成 100% 权重**。引擎不可达（`simulate.py:629-634` 已
  gate），但 `build_targets` / `rank_select` 是公开入口（19 个测试 + 外部 paper 脚本）
  ⇒ API 契约缺陷。
- **S2 同分退化**：`mergesort` 保行序 + 整体反转 ⇒ 同分等价「取行序最后 N 只」，系统性
  偏向北交所/科创板；三种输入行序给三个不同选择集。修法 `np.lexsort((codes_idx, ±scores))`。
- **S3 `:290`**：`sc[np.isin(cand, gated)]` 是值掩码，`cand` 含重复 code_idx 时 `IndexError`；
  修法是 `gate` 一并返回位置掩码。低危。

### 1.26 选股层契约三条（S1 NaN / S2 同分 / S3 值掩码）

三条都属「公开入口的契约缺陷」而非引擎可达缺陷：引擎侧 `simulate.py` 早已用 `valid`
掩码剔掉 NaN 候选，所以**四臂指纹逐位不变**（下表）。但 `build_targets` /
`rank_select` 是 19 个单测和外部 paper 脚本的入口，错在这里就是错在 API 上。

#### 修法

| 项 | 修前 | 修后 |
|---|---|---|
| S1 | `gate()` 在 `min_score is None` 时原样返回入参，NaN 不过滤；降序 `mergesort` 把 NaN 排末尾、`order[::-1]` 翻到首位 ⇒ **NaN 拿 100% 权重** | 新增 `gate_mask()`：`isfinite` 无条件生效，`min_score` 只叠加绝对阈值。`min_score=None` = 「没有绝对阈值」，不等于「不过滤」 |
| S2 | `argsort(kind="mergesort")` + `order[::-1]`：稳定排序保的是**输入行序**，反转后同分等价「取行序最后 N 只」⇒ 选择集随面板行序漂移，且行序按交易所/代码段排 ⇒ **系统性偏向北交所与科创板** | 新增 `SelectionPolicy.order_by_quality` = `np.lexsort((code_idx, ±scores))`：同分按小 code_idx 优先；NaN 在键里恒排末尾、降序取 `-q` 后仍在末尾 |
| S3 | `build_targets` / `simulate` 用 `sc[np.isin(cand, gated)]` 反推分数，候选含重复 code_idx 时 `IndexError` 或静默错配 | 两处改成同一个 `keep_mask`（位置掩码），顺带省掉每次 24µs 的 `isin` |

#### 语义差异（实测）

- 无同分、无 NaN 时：`old_argsort+s[::-1]` 与 `np.lexsort` 位次**逐位相同**（`np.array_equal == True`）。
- 同分（`scores=[0.5,0.5,0.5,0.1]`、`cand=[10,11,12,13]`）：修前取 `[12,11]`、修后取 `[10,11]`。
  同一个「降序取 2 只」在修前取决于面板行序，修后只取决于分数与代码。
- 代价：4,970 元素 152.8µs → 161.6µs（**1.06×，+9µs/次**，每个调仓日只算一次）。
  不为此加「有没有同分」的预检——预检本身比 9µs 贵。

#### 引擎逐位不变（四臂指纹，`.temp\ab_fix.py`）

| 臂 | w1_10w nav / fees | w2_100w nav / fees | w3_impact nav / fees |
|---|---|---|---|
| 修前（D 臂） | 1.215648 / 2349.205329 | 1.255410 / 26199.217033 | 1.209374 / 2326.613726 |
| **修后** | **1.215648 / 2349.205329** | **1.255410 / 26199.217033** | **1.209374 / 2326.613726** |

三窗 `nav_last` / `fees` / `n_trades`（82 / 125 / 82）全部逐位相同 ⇒ S1 的引擎不可达
得到实证，S2 的差异只发生在本批分数没有同分的窗口里。

#### 回归

`tests\test_selection_gate_contract.py`（**7 项**）：NaN 降序 / 升序 / 整列 NaN 三个方向、
同分下行序重排不改变选择集（升序与降序各一）、重复 code_idx 不抛且与 `gate` 取值掩码
逐位一致、`order_by_quality` 与「按分数排序」等价。

相关组：`tests\test_selection*.py` **67 项全绿**；`test_engine_gate*.py` +
`test_engine_st_mask` + `test_engine_pivot_column_linkage` + `test_limit` 全绿，
仅 `test_engine_gate_delivery_entry` 两项仍红（旧代码同样红，属既有失败项）。

### 1.27 缺陷 S4：名单链路把「宽表缺列」当 KeyError ⇒ `/signals` 必 500

**位置**：`core/engine/result.py::latest_signals`（原 `:527-530`，现走 `.reindex()`）。

**病根**：同一个函数里 `close` / `am20` / `turnover` / `adx` 四张宽表各自由自己的
`pivot(...).dropna(axis=1, how="all")` 决定列集——**整列全 NaN 的代码会被丢掉**，
于是四张表的列集互不相同。修前随后用 `am_row[cand.index]` / `turn_row[cand.index]` /
`close_row[cand.index]` / `adx_row[cand.index]` 做 **list 索引**：只要候选集里出现
一只在 `am20` 宽表里不存在的票，就是 `KeyError: "['000020.SZ'] not in index"`，
`/signals`、`/signals/orders` 一起 500。

**触发条件**：窗口内一次都没算出 `am20` 的票（次新股、长期停牌/ST）。
技术因子全部由 `close` 派生（`mom20` / `vol20` / `ma_cross*`），`close` 有值而
`am20` 整列缺失的票**天然落进候选集** ⇒ 走 close 派生因子的路径必然命中。

**真实面板读数**（`.temp\au_sig_am20_real.py`，w2 窗 2024-07-01~2024-12-31 / 125 日 /
5,138 只）：`am20` 与 `turnover` 宽表各 **5,072 列**，比 `close` 少 **66 只（1.28%）**，
其中多数在面板里有完整 125 行（代表：`000004.SZ 000023.SZ 000040.SZ 300029.SZ
600083.SH 688287.SH`）。
**可达性铁证**（`.temp\au_sig_am20_real2.py`）：同窗口直接调
`latest_signals(frame, codes, "mom20", ...)` ⇒ 「**48 只**票在 am20 宽表里整列缺失」
告警，名单正常出 10 只，`universe_names=5093 / buyable_names=5045 / selected_names=10`。
> 之前用生产 `scores.parquet` 做的可达性脚本读数「0 只有分数」是**探针错觉**：scores 列名是
> 6 位、`close.columns` 带 `.SZ` 后缀，`reindex` 全空。修正列名后该截面 4,957/5,138 有分数，
> 但「无 am20 却有分数」仍 0 只（生产 scores 已被 `am20<5e6` 掩码）⇒ **scores 路径不可达，
> 只能用 close 派生因子证明可达**。

**修法**：缺列 = 该票**不可买**（与同函数 `amount_q` 分支的 `.reindex(...).fillna(True)`、
`simulate._liquidity_buyable` 的 `~isnan(am20)` 同义）。四处 list 索引改 `.reindex()`，
缺口由下一名补位、`top_n` 名数不缩水；缺口非空时往 stderr 打**一行带只数**的告警
（纪律 79：降级必须可见），不再静默。

**双向验证**：`git stash push -- core/engine/result.py` ⇒ `tests\test_signals_missing_wide_columns.py`
**3/4 项红**（第 4 项按设计仍绿，它锁的是「不许再出现裸 list 索引」）；`git stash pop` 后
`Get-FileHash` 与备份逐字节相同，4 项全绿。合成最小用例 `.temp\au_sig_am20.py` 修前
`KeyError: "['000020.SZ'] not in index"`。

**回归**：`tests\test_signals_missing_wide_columns.py`（4 项）——缺 `am20` 不崩且被剔、
缺口由下一名补上、`caliber` 三个计数正确、stderr 有两段关键词；缺 `turnover` 同病；无缺列时
名单**逐位不变且不打告警**；源码层锁「`am_row[cand.index]` 等四处裸 list 索引不复存在」
（按行剥掉 `#` 注释后断言，否则会被自己的说明文字绊红）。

**顺带修一条自己的回归**：`tests\test_name_shortfall_visible.py` 的 `_policy()` 桩对象在
`7b5ac13d`（S1/S2/S3）之后缺 `gate_mask` / `order_by_quality` ⇒ 该用例自那笔起
`AttributeError`（不是测到东西，是桩过时）。已补 `gate_mask=全放行` 与
`order_by_quality=SelectionPolicy.order_by_quality`（真实现，避免把位次口径测成假的）。

### 1.28 名单排序的「第二把尺子」：已量化，**不改**

`latest_signals` 的名单排序走 `Series.sort_values`（quicksort，不稳定、无 code 次键），
与引擎 `SelectionPolicy.order_by_quality`（`np.lexsort((code_idx, -key))`）**不是同一判据**。
本轮先量化再决定（`.temp\au_tie_freq.py`，w2 窗最后 40 个交易日 × 4 个因子，
判据是「第 `top_n` 名与第 `top_n+1` 名分数相等」）：

| 因子 | 截面日数 | 截断处同分日数 | 同分票数合计 | 截面不同取值数（均值） | 有效名数（均值） |
|---|---|---|---|---|---|
| `mom20` | 40 | **0** | 0 | 4,970.6 | 5,087.0 |
| `ma_cross20_60` | 40 | **0** | 0 | 5,007.3 | 5,008.0 |
| `ma_cross5_10` | 40 | **0** | 0 | 5,083.0 | 5,087.0 |
| `pred`（ML 分数） | 40 | **0** | 0 | 4,955.1 | 4,956.0 |

覆盖面 **160/160 个截面对零同分**，且「不同取值数 ≈ 有效名数」⇒ 现役因子全为连续量
（`ma_cross` 是 EMA 差、不是 ±1 离散），**两把尺子在真实数据上不存在可比分歧**。
⇒ 记文档、**不改代码**：改它要么把面板路径改成走 `SelectionPolicy`（多一层依赖、
`/signals` 每次多一次 lexsort），要么给面板补 code 次键（同分概率近 0，收益为零）。
若将来接入 ±1 类离散因子（如某条 `gate`/`breakout` 布尔因子直接当分数用），
**这条要重测**——判据就一句：截断位同分日数是否仍为 0。

### 1.29 `core/portfolio.py` 审计：优化器是**死代码**，仅记 latent

全仓调用面：`weights_from_returns` / `risk_parity_weights` / `mean_variance_weights` /
`max_diversification_weights` 的调用点只有 `core/selftest.py`（3 处），
**生产路径只用 `portfolio_vol`**（`core/selection.py:432`，vol targeting 的 σ_p）。
两个 latent（**不改**，因为没有调用方，改了只有风险没有收益）：

1. `mean_variance_weights` 的目标函数里 `w = w / w.sum()` **没有零和守卫**——SLSQP 的
   边界 `(0, cap)` 一旦把试探点推成全 0，`w.sum()=0` ⇒ NaN 目标 ⇒ 优化器退化成
   「未收敛 + 等权兜底」（有告警，不会静默），但会白掉一次 `maxiter=200`。
2. `weights_from_returns` 末尾 `if wi > 1e-8` **丢小权重但不重新归一化** ⇒ Σw < 1，
   调用方若当「满仓权重」用会少投一点。同样只影响 `selftest.py`。

`portfolio_vol`（唯一活的）本轮复核**无缺陷**：`pct_change(fill_method=None)` 不前向填充、
停牌日被逐日等权均值剔除、`min_obs` 不足/全非有限一律 `NaN`（调用方退化为 scale=1）、
σ_p 恰为 0 时返回 0.0 并注明「零波动=数据不可信」。

### 1.30 缺陷 S5：vol targeting 的 σ_p 窗口**按调用顺序**消费信号日 ⇒ 漏一次调用永久错位

`PortfolioBuilder._consume_signal_slice()` 修前只吃游标 `_vol_cursor`：每次
`build_targets` 取 `signal_dates[cursor]` 并 `cursor += 1`，隐含前提是
**「每次调仓恰好调用一次 `build_targets`」**。这个前提在两处不成立：

1. `core/engine/simulate.py:379` 的守卫 `if len(cand) > 0:` —— 候选集合为空的日子
   （预热、全池停牌、`price_ceiling`/`amount_q`/ADX 过滤清空）**根本不调用**；
2. `core/selection.py:339` 的 `if len(gated) == 0: return [], {}` —— 门控把候选清空时
   提前返回，也不消费游标。

任一处漏一次，游标就与真实信号日错位一格，**此后每天**的 σ_p 都停在前一个信号日的
窗口上；末尾 `min(cursor, len-1)` 钳制还会把它永久钉在最后一个信号日。方向安全
（只读更早的数据、不前视），但 `vol_scale = clip(target/σ_p, lo, hi)` 整条链都在错的
σ 上做仓位缩放。

**真实读数**（2024-07-01~2024-12-31 / 125 日 / 资本 100 万 / `top_n=10` / 日频 /
w2 面板 + `20261206_172139` 分数 / `vol_target_annual=0.20`、`window=60`；
`.temp\au_vol_cursor_real.py` A/B，只替换 `_consume_signal_slice` 一个方法）：

| 臂 | 年化 | 夏普 | 超额年化 | 最大回撤 |
|---|---|---|---|---|
| A 修后（按信号日切片） | **+50.62%** | **1.594** | **−3.54%** | −8.87% |
| B 修前（游标，漏一天后整体滞后） | +47.47% | 1.510 | −5.56% | −9.00% |
| C vol targeting 关（参照） | +56.45% | 1.537 | +0.19% | −10.11% |

终值比 **A/B = 1.0108**、nav 最大绝对差 **1.329e-02**。机制当场可数：
`build_targets` 实际调用 **123 次**，而该窗 `exec_set` 有 **124** 个调仓日——差的正是
日志里那条 `现金支路可买候选 0 只 → 选出 0 只`（缺陷 JY）的空候选日，它之后每一天
的 σ_p 窗口都落在前一天上。

**修复**：`build_targets` 新增 `as_of`（本次调仓的信号日，引擎传 `dates[sig]`），
`_consume_signal_slice(as_of)` 改 `close_history.loc[:as_of]`——与调用次数无关、不再有
末尾钳制；未给 `as_of`（库外调用/旧单测）时**原样退回**游标口径，行为不变。
`close_wide` 显式传参通道优先级不变。

**未改**：`vol_target_annual` 默认仍 `None`（功能关，默认路径逐位不变）、
`vol_target_lo/hi/window` 三个默认值、`portfolio_vol` 与 `vol_scale_for` 的实现、
`scale_for_regime`。回归 `tests/test_vol_target_signal_alignment.py`（**11 项**：
`as_of` 切片/无 `signal_dates` 可用/旧游标错位与钳制逐条钉死/端到端
`as_of` 通道 ≡ 显式 `close_wide` 切片（相对误差 1e-12）/ 旧口径给出不同缩放/功能关
恒等/空候选早退 + 一条源码结构锁 `as_of=dates[sig]`）。

### 1.31 `core/regime.py` 复核：无活缺陷，记一条 latent（ATR=0 时落「没测到」）

全模块 223 行通读 + 真实面板实测（`.temp\au_regime_atr0.py`）。唯一调用面是
`core/screener.py:244/263`（`detect_regime_series_masked` + `regime_summary(mask=…)`），
`detect_regime_series` 只是旧签名包装，`regime_summary` 的三态（`None` 而非 0）已按
§70.258 / 缺陷 NS 修好，`_pct` / `current_regime` / `basis` 三条口径都对。

**latent（不改代码）**：`compute_adx_series:68-79` 的 `di_sum == 0.0 → dx = 0` 只兜住了
「`plus_di`/`minus_di` 都是 0」那一种分母为 0 的形态；**另一种是 `atr == 0`** —— 此时
`plus_dm/atr` 是 `0/0 → NaN`，`di_sum` 是 NaN（不是 0.0），mask 兜不住 ⇒ `dx` NaN ⇒
`adx` 全 NaN ⇒ `measured` False ⇒ 冻结行情被记成「没测到」而不是「测到且判为震荡」。
合成序列复现：80 个交易日全平的收盘 ⇒ `measured` True 行数 **0**；半冻结（前 40 天不动）
⇒ 首个已测到行号 59（=MA(60) 暖机），**前 40 天一律没测到**。

**为什么不动**：真实面板两条 high/low 路径都零命中——生产口径（各股 high/low 截面均值）
895 行里 `adx` NaN 只有暖机 **26** 行、暖机之外 `measured` False **0** 行；fallback 口径
（close 滚动 max/min）`ATR == 0` **0 / 882** 行。触发它需要指数连续 14 个交易日
`high == low == prev_close`（股票池均值意义上 = 全池冻结），结构上不可达；且退化方向安全
——`measured=False` ⇒ screener 的 `current_regime=None` ⇒ `FACTOR_FAMILY_BOOST` 中性、
标签印「未测到」，不会把冻结行情当趋势。⇒ 记 latent，等真有冻结行情数据源（停牌合成池、
合成指数）时再兜。

### 1.32 `core/buyable.py` 剔除披露：四个理由可重叠，加总读「剔了多少只」多算 45%

**现象**：`signal_universe_mask` 返回的 `caliber["dropped"]` 是四个理由（`st` / `board` /
`halted` / `price`）**各命中多少个名字**，四者可重叠——同一只票既可能 ST、又在双创、又超价格
上限，于是在这里被数三次。生产消费面是实时信号页 `/signals/alpha` 与观察池掩码页
（`backend/routers/backtest.py:2635`），`dropped` 随 `caliber` 原样下发。

**源码实证**（真实面板 `load_engine_frame()` 末日截面，`.temp\au_buyable_disc2.py`）：

| 口径 | `n_raw` | `sum(dropped)` | 真剔除 `n_dropped` | 重叠 | 多算 |
|---|---|---|---|---|---|
| `main`，无价格上限 | 5108 | 2069 | **2039** | 30 | +1.5% |
| `main` + `price_ceiling=10`（**低价池生产口径** `GATE_PRICE_CEILING=10`） | 5108 | **5124** | **3530** | 1594 | **+45%** |
| `main_chinext` + `price_ceiling=10` | 5108 | 3759 | 3224 | 535 | +16.6% |

低价池那行最刺眼：`sum(dropped) = 5124` **大于总名数 5108**，而 `n_kept = 1578` 就在同一份
披露体里（`n_raw − n_kept = 3530`）——同一段读数自相矛盾（纪律 417 的教科书形态）。
逐理由：`price` 命中 **3055** 只，但**净新增剔除只有 1491 只**（其余 1564 只已先被 `board`
剔掉：低价股集中在双创/北交所），`st` 命中 124 只里 30 只同时在双创。

**处置**：`dropped` 语义与取值**一字不动**（要「各类占比」仍读它），另加三键：
`dropped_exclusive`（按 `SIGNAL_DROP_KEYS` 固定顺序 `st → halted → board → price` **首次归属**，
四者之和恒等于 `n_dropped`）、`n_dropped = n_raw − n_kept`、`drop_overlap =
sum(dropped) − n_dropped`。四个理由的收口收进一个内嵌 `_drop()`（`dropped` 收命中数、
`dropped_exclusive` 收 `hit & keep`），`keep &= ~hit` 全文件只剩一处。修后同语料：
低价池口径 `n_dropped=3530`、`dropped_exclusive={st:124, halted:0, board:1915, price:1491}`、
`drop_overlap=1594`（=45% 那个数，现在是个**读数**而不是读者脑补）。

**顺带补一条静默**：`price_ceiling` 开启时 `close` 缺格按「不超上限」放行（行为正确，缺价不等于
超价），但此前**不披露**——与 `is_st` 缺格（已披露）不对称。现在补 `not_delivered` 一行
`price_ceiling（close 缺格 N 行按不超上限处理）`；`is_trade` / `close` 缺列的两条既有披露不动。

**未改**：四个理由的判定本身（`is_st > 0.5`、`is_trade < 0.5`、板块解析、`close > ceiling`）、
`SIGNAL_DROP_KEYS` 的键与顺序、`boards="all"` 时 `board` 恒 0 的既有行为、前端不读 `dropped`
（`CaliberCard.vue` 只渲染 `not_delivered` 与开关取值）⇒ 页面读数不变、API 只多三个键。

回归 `tests/test_buyable_caliber_counts.py`（**9 项**：无重叠时两表相等 / 重叠时不膨胀 /
归属顺序 `board` 先于 `price`、`st` 先于 `board` / `exclude_st` 关时不变式仍成立 /
`close` 缺格披露且名字不被价格剔 / 缺 `close` 列披露 / 三板块口径 × 价格上限的参数化不变式 /
两条源码结构锁 `keep &= ` 与 `dropped[` 各只出现一次），相关组
（`test_buyable_caliber_counts` + `test_signals_alpha_masks` + `test_ops_watchlist_masks`）
**25 项全绿**。

**纪律 423**：**可重叠的计数表旁边必须有非重叠表与重叠量**——「各理由命中数」与「一共少了多少」
是两个问题，只发布前者时读者一定会去加总，加出来的数可以大于母数（本题 +45%）。
**纪律 424**：同一函数里「命中」与「新增命中」分开记——只在剔除链的**首次归属**处计一次，
其余理由记命中数，两者同时下发并各自带分母。

### §1.33 `core/screener.py` 的 IC 窗口吃进「信号日之后才实现」的前瞻收益（前视一日）

**现象**：`screen_factors` 的 Rank IC 窗口是 `iloc[start_i : signal_idx + 1]`，而
`_compute_fwd_returns` 是 `pct_change(h).shift(-h)`（h=1）—— 第 `signal_idx` 行是
`close[sig] → close[sig+1]` 的收益，**在 signal 日收盘做决策时还没实现**。于是 screener
给因子定的权重与方向读了未来一天的信息。

**源码实证**（修前 `core/screener.py:267-275`）：`end_i = signal_idx`，
`fwd_ret = _compute_fwd_returns(close, horizon=1, ...)`，两者拼起来窗口末行必然包含
未实现收益。同一份 `core/performance.py:38` 的 `forward_returns` docstring 写着
「不含当日，天然避免前视」—— 那句话对**历史 IC 评估**成立（只需窗口尾早于决策日 H 天），
对 screener 这个**决策时点的实时权重**不成立，本仓因此踩到同型漏项。

**真实面板一手读数**（`.temp\au_screener_lookahead.py`，895 日 / 5274 列 / 12 个量价因子 /
lookback 10 / min_ic 0.02 / 10 个抽样信号日）：

| 指标 | 含信号日行（旧） | 到 `sig-1`（新） |
|---|---|---|
| 过阈值因子数 均值 | 9.90 | 9.40 |
| 截面 \|IC\| 均值 | 0.05982 | 0.05896（旧虚高 +1.46%） |
| 两窗 IC 秩相关 | — | 中位 0.9161 / 最小 0.5524 |
| 通过集合不同的天数 | — | 6 / 10 |

端到端对拍（`.temp\au_screener_ab.py`，真实面板、旧窗口 vs 新窗口、6 个信号日）：
**选中因子集合不同 2/6**、权重秩相关中位 0.9429（最小 0.8857）、权重绝对差均值
**0.0279**（最大 0.0667）。

**处置**：新增模块常量 `IC_FWD_HORIZON = 1`（前瞻收益周期与窗口尾的**同一个**量），
`end_i = signal_idx - IC_FWD_HORIZON`；窗口不足（`end_i < start_i`，即 `signal_idx == 0`）
时不再静默回空，逐因子写 `rejected["<名>"] = "IC 窗口不足：…"`；相关性去重的两处切片
同步走 `end_i`。**判定链与门槛一字未动**（`min_ic` / `max_corr` / `FACTOR_FAMILY_BOOST`
全原样），动的只有窗口右端一行。

**未动清单**：`use_screener` 默认仍是 `False`（`core/engine/factor_matrix.py:114`），
⇒ **默认回测读数不受影响，无需重跑**；打开该开关的存量 run 里，screener 权重是**旧口径
（前视一日）**，与本轮之后的读数不可同表比较；`max_corr` 去重窗口本身不含前瞻收益
（前视不成立），但与 IC 共用一个 `end_i` 以免两把尺子；`_daily_rank_ic` 的
`min_cross_section` 跳天逻辑、`spearmanr` 调用、`pct_change` 的 `fill_method` 默认值
（既有 FutureWarning）都不在本轮范围。

回归 `tests/test_screener_ic_lookahead.py`（**7 项**：拖后数据扰动读数逐位不变 /
窗口末行与手算逐位对齐 / **teeth**「被排除那一行确有信息」/ `signal_idx=0` 窗口不足披露 /
`signal_idx=1` 不算不足 / 四条源码结构锁），配 `test_screener_regime_three_state.py`
与 6 个 screener 下游消费端测试文件 ⇒ **89 项全绿**。

**纪律 425**：**「避免前视」的成立条件是「窗口尾相对决策日」而不是「窗口里没有当日行」**
——`shift(-h)` 的收益天然包含 t→t+h，任何一个把 `signal_idx` 当窗口右端的实时读者都在读未来；
写这种窗口时把周期做成具名常量，让「右端该减多少」在代码里看得见。
**纪律 426**：**前视缺陷的方向是单向的**（只能删不能加），所以量级小不构成不修的理据——
本处 |IC| 只虚高 1.46%，但 60% 的信号日会换掉选中因子集合，权重差最多 6.7pp。

### §1.34 财务表缺失被四处静默吞掉：告警没有、口径退化、报错还指错方向（缺陷 OG）

**现象**：本环境请求财务因子（`ep`/`pb`/`roe`/`gross_margin`/`rev_yoy`/`np_yoy`）时，
回测给出的是 `ValueError: 未知因子: ep`；名单链路（`/signals`）给出裸 `KeyError('ep')`
⇒ 界面 500，文本里读不出「财务表没加载」。而开 `risk_neutral=True` 时，缺财务表也不报警，
静默只按 4 个风格中性化。

**源码实证（四层，逐层都有证据）**：

1. **供给方静默吞因**：`core/financial.py::financial_factor_frames` 缺表 `return {}`
   （原 docstring 明写「表缺失时返回空 dict，引擎自动降级」）——「为什么没有」当场丢掉。
2. **两个读点裸吞异常**：`core/engine/factor_matrix.py:52-55` 与
   `core/engine/result.py:381-387` 各有一份**逐字复制**的
   `try: ... except Exception: financial_frames = None`，无 log、无 stderr。
3. **口径静默退化（最重）**：`risk_neutral=True` 时 `core/risk_model.py::build_exposures`
   对 `None` 参数**逐项跳过**（`:66-86`）⇒ 财务缺失只按
   **4 个风格**（liquidity/momentum/volatility/turnover）中性化，而
   `core/engine/config.py:370` 承诺的是「风格+行业」**7 个**（缺 value/quality/growth），
   零告警。同文件的兄弟分支 `industry_neutral`（`factor_matrix.py:228-238`）**一直 print
   到 stderr** ⇒ **同文件内标准不一致**。
4. **报错误导**：`core/engine/factors.py:430` 抛 `未知因子: {name}`、`result.py` 的
   `factors[factor]` 抛 `KeyError('ep')` —— 而 `ep` 明明在
   `core/financial.py:21 FINANCIAL_FACTORS` 里注册着，被指错方向的是人（去改因子名）。

**修前一手读数**（`.temp\au_fina_silent.py`）：
`financial_factor_frames(...) -> 0 个因子: []`（本环境确实缺表，返回 `{}` 而非抛错）；
`build_composite_factor({'ep': 1.0}) -> ValueError: 未知因子: ep`；
AST 证据：`factor_matrix.py:52-55` 的 `except Exception` 体内**只有** `financial_frames = None`。

**处置**（`core/financial.py` 成为唯一真源）：

- `_load_raw()` 把三种失败原因写进 `_CACHE["raw_reason"]`：表不在（带两个文件名与目录）/
  读取抛错（带 `exc!r`）/ 源不是 parquet 模式（带 `QUANT_DATA_SOURCE` 实值）；
  新增 `financial_unavailable_reason() -> str | None`（可用时为 `None`，不被「正常」占用）。
- 新增 `load_financial_frames_or_warn(codes, cal, close, *, purpose)`：降级照旧降级，
  但 stderr 必须有一行说清「哪个 purpose + 少了哪 6 个因子 + 为什么 + 这不是因子名写错」；
  两个读点（因子矩阵 / 名单链路）全改走它。
- 新增 `missing_factor_message(name)`：财务因子命中时给「财务因子 X 不可用：财务表加载不到
  （原因）……这不是因子名写错」，非财务名仍是「未知因子: X」；`factors.py`、`result.py`、
  `factor_matrix.py` 三处缺席分支统一走它。
- `factor_matrix.py` 新增 `RISK_STYLE_FINANCIAL_KEYS` / `RISK_STYLE_PRICE_KEYS` +
  `_warn_missing_risk_styles(factors)`，在 `risk_neutral and industry_map` 块**首行**调用：
  缺 pb/roe/rev_yoy 时 stderr 打「本次只按 4 个风格中性化，value/quality/growth 三项没有生效」。

**修后一手读数**（`.temp\au_fina_live.py`，真跑 `factor='ep'`、2024-07~08）：
stderr 出现「回测因子矩阵（factor=ep） 需要财务因子，但财务表不可用（fina_indicator.parquet /
income.parquet 不在 <dir>）⇒ 本次结果不含 ep,gross_margin,np_yoy,pb,rev_yoy,roe 这 6 个财务因子；
这不是因子名写错」，随后 `ValueError` 点名「财务因子 ep 不可用：财务表加载不到」；对照臂
非财务名仍报「未知因子: close」。**降级路径未变**：`financial_factor_frames` 缺表仍返回 `{}`，
旧调用方判真假照旧。

**未动清单**：`financial_factor_frames` 的返回类型与「缺表返回空 dict」语义；6 个财务因子的
计算公式与 `_map_code_to_ts` 的代码映射；`risk_neutral` 的中性化数学（只加告警，**没有**在缺
财务表时改成「跳过风险中性化」——那会把 4 风格中性化一起拿掉，反而改了读数）；
`use_financial` 默认值；存量面板/分数产物（本次不重跑任何回测净值）。

回归 `tests/test_engine_financial_degrade_visible.py`（**22 项**：原因三态 + 表在但读不动 +
非 parquet 源 / 告警带 purpose 与 6 个因子名 / 加载抛错保留 `repr` / 不请求财务因子时不进加载 /
stdout 不被污染 / `missing_factor_message` 分流 / `risk_neutral` 4-7 告警与有风格时静默 /
四条源码结构锁），配 `test_engine.py`、`test_engine_factor_frames_lazy.py`、
`test_engine_factor_adjfactor.py`、`test_engine_industry_map.py` ⇒ **52 项全绿**。

**纪律 427**：**加载失败被吞成 `None` / `{}` 时，必须把「少了哪几个量」说到 stderr**——
这是 §1.34 四个层的共同病根；判据是「把数据源删掉再跑一遍，输出里能不能读出少了哪 6 个因子」。
缺数据不得报成「名字写错」，否则错误信息会把人送去改对的地方。
**纪律 428**：**同一文件内的降级可见性必须同标准**——`industry_neutral` 已经告警，
`risk_neutral` 不许静默；一个文件里出现两种降级风格，说明作者知道要告警、只是漏了一处。

### §1.35 账户账本：入金被读成盈亏、两套成本基、缺价与超卖静默（缺陷 IA）

`core/ledger.py` 的 `compute_equity` / `current_positions` 是「账户」页与「持仓」页的
**唯一**读数来源，四个接口（`/api/ledger/transactions|deposits|equity|positions`）全部走它。
合成面板取证（`.temp/au_ledger_probe.py`、`.temp/au_ledger_key.py`；`600000/000001`、
6 个交易日、两笔买入各 fee 5、首日入金 2 万 + 第 4 天再入 1 万）：

| # | 缺陷（修前源码） | 修前实测 |
|---|---|---|
| ① | `pnl = equity - equity.iloc[0]`（用**首个估值日权益**当盈亏基准） | 真实盈亏 **+740.00**；代码印 `pnl=+10745.00`、`pnl_pct=+53.7384%`，差额 **+10005.00** |
| ② | `cost_total = h["cost"] - h["fee"]`（持仓侧不含费、equity 侧含费） | positions 盈亏 **+750.00** vs equity **+740.00**，差 **10.00** = 累计费用 |
| ③ | `if t["action"] == "buy"` 之外**一律**走卖出分支 | 一笔 `action='BUY'` 被读成卖出：现金 9995 → **29995**、持仓变负、市值 0，**零告警** |
| ④ | 卖出不校验持仓量 | 持 1000 股卖 5000 股 ⇒ 现金 **60490**、equity 从 19995 跳到 **60490**（凭空造钱） |
| ⑤ | `if not np.isnan(px)` 无 else 分支 | 面板里没有 600000 ⇒ 1000 股按 0 估值，equity 假跌 **10000**，`n_unpriced` 概念不存在 |
| ⑥ | `transactions.groupby("date")` 与 `close.index`（midnight）键空间不同 | 同一笔买入改写成 `2024-07-01 15:00:00` ⇒ 现金不动 20000、持仓 0、equity 平线 20000，**零告警** |

**生产活样本**（`.temp/au_ledger_live.py`）：PG `ledger_deposits` 现有 **3 行 / 累计 15000 /
全部落在 `2026-08-16`**、交易 **0 笔** ⇒ ①⑤⑥ 目前是潜伏态（没有第二天入金、没有持仓、
没有带时刻的流水），但**再追加任何一行次日入金就当场失真**；③④ 只要前端传一次大写
action 或一次超额卖出立刻生效。

**处置（一条记账链，改动集中在读数侧）**：

- 新增 `_apply_tx(holdings, cash, row, warn)`，`compute_equity` 与 `current_positions`
  **共用**：方向按 `lower().strip()` 归一，只认 `buy`/`sell`（`"BUY"`、`" Sell "` 现在记对账），
  其余方向与 `shares<=0` **不记账并告警**；卖出超持仓**截到持仓量并告警**；`cost` 统一为
  **含费成本**（买入累加 `shares*price+fee`，卖出按 `shares/held` 比例摊销，清仓归零）
  ⇒ `market_value − Σcost` 与 `equity − 累计净流入` 成为**同一个盈亏口径**。
- `_day_key()` 把流水与入金日期 `normalize()` 到日 ⇒ 两侧键空间一致（⑥ 消失）。
- `compute_equity` 输出新增 `net_deposit` / `n_unpriced`：`pnl = equity − net_deposit`，
  `pnl_pct = pnl / net_deposit`（净流入 `<=0` ⇒ `NaN`，不出 `inf`）。
- `_num()` 收口 `fee`/`price`/`shares` 的 `"-"`/`NaN`/空串（按 0），CSV 手改后不许把
  现金链变成 NaN。
- 告警走 `_warn_ledger()`：**逐条前 5 条 + 一行「另有 N 条同类告警未列出」**（纪律 427 的
  有界版；缺价 36 次不会刷屏、也藏不住）。
- `backend/routers/ledger.py` 的 `/equity` items 增列 `net_deposit`/`n_unpriced`，summary
  同落两键（`services._to_float`）⇒ 前端能自证 `pnl == equity − net_deposit`，不必盲信
  后端算出来的那个数。

**修后同口径实测**（同一批脚本，逐格对照上表）：①`pnl=+740.00`、`pnl_pct=+2.4667%`，
差额 **+0.00**；②positions 与 equity 都是 **+740.00**，两套成本基之差 **0.00**；③`'BUY'`
正确记为买入，`'买入'`/`'B'` **不记账 + 告警「方向非法」**；④超卖按 1000 股记账并告警
「卖出超过持仓（持有 1000 / 卖出 5000）」，现金不再虚增；⑤`n_unpriced=1` 且逐条
「持仓 600000 无收盘价」；⑥`15:00:00` 与 `00:00:00` 两版流水 `assert_frame_equal`
**逐位相同**（入金侧同）。

**口径变更（旧值 → 新值）**：`scripts/selftest.py` 记账段「持仓成本 3050」→
**「持仓成本 3052.5（含费）」**。买入 `800×6.10+4 = 4884`；卖出 `300/800 = 0.375` 按比例
摊销 `−1831.5` ⇒ **3052.5**；旧值 3050 是不含费的 `500×6.10`。同段新增一条恒等式断言
「`pnl == equity − net_deposit`」。首日现金 116、市值 `800×当日收盘`、盈利 > 0 三条不受影响。

**回归** `tests/test_ledger_accounting.py`（**22 项**：中途入金不进 pnl / 恒等式逐日成立 /
入金当天 pnl 只随行情 / positions 与 equity 同源 / 部分卖出含费摊销 3052.5 / 方向四种写法
归一 / 四种非法方向不记账且告警 / 非正数量跳过 / 超卖截到持仓 / 超卖不产生负持仓 / 缺价
计数+告警 / 告警条数有界（36 条只打 6 行）/ 流水与入金各一条「15:00 与 00:00 逐位相同」/
净流入 0 时 `pnl_pct` 为 NaN / 空表列名契约 / fee 脏值不清空现金），配
`test_bench_ledger_cell_parse.py`、`test_blind_ledger.py`、`test_pending_delivery_ledger.py`
⇒ **38 项全绿**；`-k 'ledger or 记账 or account'` **70 项全绿**（1 skip）。

**未动清单**：`add_transaction` / `add_deposit` 的**写侧**（PG 路仍 `pd.Timestamp(date).date()`、
CSV 路仍保留时刻——读数侧 `_day_key` 已兜住，写侧归一留待下一轮）、CSV/PG 落盘格式、存量
`transactions.csv` / `deposits.csv` / PG 里那 3 行入金（**不需要迁移**：口径在读数侧统一）、
前端展示列（多两列属附加信息，不读也不报错）、**不再**给 `_POSITION_COLS` 加 `fee` 单列
（含费成本已对齐口径，`avg_cost` 就是含费摊薄价）。

**纪律 429**：**出现在首个估值日之后的现金流不是收益**——盈亏的分母必须是**累计净流入**，
不是期初净值；判据是「往第 2 天再入一笔钱，`pnl` 会不会跳」，跳了就是口径错，而曲线本身
永远自洽、永远查不出来。
**纪律 430**：**同一次记账两处实现 = 两套账**（`compute_equity` 与 `current_positions` 各算
一遍成本基，差一个累计费用）；**日粒度事件必须在入口或出口归一到日**，键空间不归一的
`groupby` / `join` 会**静默丢掉整笔**，表现是「这笔交易没发生」而不是报错。

### 1.36 `core/ledger.py` 写侧：三条静默分叉（缺陷 IZ，2026-12-13 已修）

§1.35 修的是**读数侧**（IA），写侧当时明确列进「未动清单」。把写侧摊开之后是三个各自
独立、**全都不报错**的分叉：

**① 写失败「回退 CSV」是个假回退。** `add_transaction` / `add_deposit` 的 DB 分支一旦
抛错，就 `except` 掉改写成一行 CSV；而 `load_transactions` 的路径是「DB 里有行就
`return`」，CSV 只在 DB 完全不可用时才被读 ⇒ **那一笔永久不可见**，且 `add_transaction`
不抛异常，`POST /transactions` 照旧回 `{"status":"ok"}`（`backend/routers/ledger.py:67-71`
修前对结果零验证）。修前实测（`.temp\au_ledger_write2.py`）：

```
②-b 参数合法、DB 侧 database is locked ⇒ 回退 CSV，而 CSV 永远不会被再读
  [ledger] PG 写入失败，回退 CSV: database is locked
  add_transaction 未抛异常（调用方无从知道这笔去了哪）
  读侧总行数 = 1  code = ['600000']
  CSV 实际内容 = ... | 2024-07-02,000001,平安,buy,100.0,11.0,5.0,PG 故障期间的下单
  → 读侧看得见 000001 吗： False
  DB 行数 = 1  CSV 行数 = 1
```

**② 迁移半途失败 = 剩余行永久进不了库。** `migrate_legacy_csv` 的两个
`count(*) == 0` 守卫只看「表空不空」：第一行插进去之后守卫就再也不成立，进程内
`_migrated` 标志虽然失败不置位，**守卫先把它拦住**。`core/sqldb.py::_connect` 是
`isolation_level=None`（autocommit）⇒ 没有事务保护，插到一半的行留在库里、
`db/schema_sqlite.sql` 的两张 ledger 表**没有 UNIQUE** ⇒ 补迁时还会插重。修前实测：

```
①-b 迁移中途中断后，剩余 2 行是否还有机会进库
  [ledger] CSV->PG 迁移失败: disk I/O error
  重启后再迁移：DB 行数 = 1  读侧行数 = 1  code = ['600000']
  CSV 里还有几行 = 3
  → 600001 / 600002 还在 CSV 里，但读侧永不返回它们（tx_n != 0 守卫）
```

**③ 同一份账本两种日期形状。** 修前 DB 路写 `pd.Timestamp(date).date()`（截到日）、
CSV 路写 `pd.Timestamp(date)`（保留 `15:00:00`）⇒ 落盘键形状两套；读数侧 `_day_key` 能
兜住，但「DB 驱动 CSS 导出的账本」与「CSV 手工编辑的账本」形状不同，任何按字符串比
`date` 的下游都会分叉。

**②附（同一病灶）**：`float(fee)` 遇到历史 CSV 里的 `'-'` 时，DB 分支先炸 → 打一行
「回退 CSV」→ CSV 分支**以同样的方式**炸掉 ⇒ 前端 500，而日志说它回退了。

**处置**（`core/ledger.py` 391 → 约 495 行，`backend/routers/ledger.py` 同步）：
新增 `_TX_COLS` / `_DEP_COLS` / `_DATE_FMT` / `class LedgerWriteError(RuntimeError)`；
`_coerce_date()` 归一成 `YYYY-MM-DD`（**解析失败翻成 `LedgerWriteError`**——这条是写
单测时才发现的：裸 `pandas.DateParseError` 会穿过接口层的 `except` 变成 500）、
`_coerce_num(value, field)` 严格（非法即抛，不再静默当 0）、`_insert_missing()` 逐行
`SELECT 1 … WHERE c IS ?` 去重后插入并回传真插入数、`_warn_pending_csv()` 在
「`_migrated` 为假且 CSV 行数 > DB 行数」时打印「CSV 里还有 N 笔…未进库」。
`migrate_legacy_csv` **重写**：去掉两个 `count(*) == 0` 守卫，先全量构造行（迁移侧用
宽松 `_num`，兼容历史 CSV 的 `'-'`；写入入口仍然严格），再单事务
`cur.execute("BEGIN")` → `_insert_missing` ×2 → `"COMMIT"`，异常 `ROLLBACK` 后打
「下次读账本重试」，成功才置 `_migrated = True`。`add_transaction` / `add_deposit`
**重写**：先归一（非法即抛），DB 分支失败 `raise LedgerWriteError(...) from exc`
（**不再落 CSV**），只有 `pg.configured()` 为假时才走 CSV 且用同一份归一后元组。
接口层两个 POST 捕获 `LedgerWriteError` → `HTTPException(400, detail=...)`。

**修后实测**（`.temp\au_ledger_write_after.py`，同口径复跑）：

```
②-b 抛异常 = LedgerWriteError
     detail = 账本写入失败，本笔未记账: database is locked
     CSV 文件不存在（未被创建）；DB 行数 = 1  CSV 行数 = 0 → 两个存储一致： True
①-b 失败当场：DB 行数 = 0（事务整体回滚）读侧行数 = 3（回落 CSV，一行不丢）
     重启后再迁移：DB 行数 = 3  读侧行数 = 3  code = ['600000','600001','600002']
     再重启一次（幂等）：DB 行数 = 3  读侧行数 = 3
③ DB 路 date = 2024-07-03   CSV 路 date = 2024-07-04
```

⇒ 修前「DB 1 行 / CSV 3 行 / 读侧 1 行、重启也救不回」变成「**失败当场整体回滚 + 读侧
回落 CSV 一行不丢 + 下次读账本补齐**」；写失败从「静默去别处」变成「抛错且接口 400」。

**回归** `tests/test_ledger_write_path.py`（**13 项**：DB 写失败抛错且双存储都不写 /
入金同款 / 坏 fee 在任何存储落地前失败 / 坏 amount 与坏日期 / 迁移半途失败后重启补齐
3 行 / 重复迁移幂等 / 已直写行不被迁移插重 / 旧 CSV 的 `'-'` 迁移侧宽容 / 未补齐行打印
可见告警（断言「未进库」「2 笔」）/ 两侧日期归一各一条 / 接口层不许吞错的结构锁）。
`-k 'ledger or 记账 or account'` **83 项全绿**（1 skip，修前 70）。

**未动清单**：`db/schema_sqlite.sql`（仍无 UNIQUE——去重改在写侧做，给存量库加约束需要
迁移脚本）、`core/sqldb.py`（仍 autocommit；事务只在 `migrate_legacy_csv` 里显式开）、
存量 `transactions.csv` / `deposits.csv` 与 PG 里那 3 行入金（**不需要迁移**，读侧口径
不变）、CSV 追加路径沿用旧 `pd.concat`（`FutureWarning` 属既有，不影响读数）。

**纪律 431**：**「回退到另一个存储」只有在读侧也回退时才成立**——写路有 A/B、读路却
「有 A 就不看 B」，等于把失败静默搬运到永久不可见的地方；判据是「把 A 写坏，这笔账
还读得到吗」，读不到就不许叫回退，只能叫失败。**纪律 432**：**修复必须包住异常的类型
边界**——写侧新增的异常类型要覆盖**同一个入口的每一条失败路径**（这里日期解析仍抛
裸 `pandas.DateParseError`，接口层的 `except LedgerWriteError` 接不住，前端拿到 500、
调用方仍不知道这笔没记上）；判据是「把每一类坏输入逐个喂进入口，落到的异常类型
是否只有一种」。

### 1.37 缺陷 JA：`/api/data/panel-info` 的日期形状随数据源漂移，前端「对比」必崩

**现象（用户视角）**：仪表盘「账户和策略对比」在**回看终点留空**时点「对比」，必弹
「对比失败: Invalid time value」；同时两个 `<input type="date">` 的 `min`/`max` 全部失效
（能选到 2009 年以前、也能选到未来），而页面头部却正常显示「数据截至：2026-12-11 00:00:00」。

**① 形状漂移（源码实证）。** `backend/routers/data.py::panel_info` 有四个出口，
日期分别由三套不同的表达式生成：

| 出口 | 修前表达式 | 落盘形状 |
|---|---|---|
| CNE 分支 | `str(df["first_date"])`，`df` 是 DuckDB 的 `Timestamp` | `2009-01-05 00:00:00` |
| PG 分支 | `str(df["first_date"])`，`df` 是 `datetime.date` | `2009-01-05` |
| parquet 回退 | `str(cols["date"].min().date())` | `2015-01-05` |
| 全空返回 | 字面量 | `None` |

实测（`.temp\au_panelinfo_dates.py`，CNE 可用）：

```
CNE 原值类型: {'n_rows': 'int64', 'n_codes': 'int64', 'first_date': 'Timestamp', 'last_date': 'Timestamp'}
CNE 落盘形状: {'n_rows': '15271843', 'n_codes': '6119',
              'first_date': '2009-01-05 00:00:00', 'last_date': '2026-12-11 00:00:00'}
CNE 查询耗时: 0.101s
```

于是同一接口在三条路径上给出两种日期形状，靠「当前哪条源可用」决定，调用方无从预期。

**② 前端在带时刻的串上硬崩。** `static/src/views/Dashboard.vue` 的对比段把
`panelInfo.last_date` 当纯日期用：

```
:302  new Date(end + 'T00:00:00Z')   // end = '2026-12-11 00:00:00'
:304  d.toISOString()                // → RangeError
```

node 实测（`.temp\au_dateonly_smoke.js`）：

```
修前: new Date('2026-12-11 00:00:00' + 'T00:00:00Z') → Invalid Date
修前抛错: RangeError Invalid time value
```

`runCompare` 的 `catch` 把它翻成 `cmpError = '对比失败: ' + e.message` ⇒ 用户看到的是
「对比失败: Invalid time value」，而真正的原因是**接口给了带时刻的日期**。
同一批串还喂给了 `:86/:87` 的 `min`/`max`——按 HTML 规范 `input[type=date]` 只接受
`YYYY-MM-DD`，非法值被浏览器**静默忽略**，所以约束失效这件事在界面上完全没有提示。

**③ `n_codes` 是一个键、三个母体。** 三条分支对同一个键取了不同分母：
CNE 走 `count(DISTINCT ts_code) FROM stock_daily`（**全历史**，含已退市）、
PG 分支走 `count(*) FROM stock_basic`（**主表**，既有注释说明是为了躲开 1160 万行的
`count(DISTINCT)` 约 27s）、parquet 回退走面板帧 `nunique`。实测差 **540 只**：

```
n_codes = 6119 | 末日截面 = 5579 | 差 = 540
```

而下发时**不带任何出处**，前端「名数」与回测实际可交易截面（末日 5579）不是同一个数。

**④ 空读数被缓存 5 分钟。** `_panel_info_cache` 是 300 秒 TTL，修前**任何**返回值都写缓存
——包括三路全失败时的 `n_rows=0`。瞬时故障（CNE 抖动 / PG 连不上 / 文件锁）会被固化成
5 分钟的「空库」，而这 5 分钟里前端显示的是「没有数据」而不是「没读到」。

**处置**（`backend/routers/data.py` 182 → 306 行）：

1. 新增 `_iso_date(value) -> str | None`：`str`（含 `YYYYMMDD`、带 `T`、带空格、
   `'NaT'`/`'nan'`/`'None'` token）、`date`、`datetime`、`Timestamp`（NaT 用自我不等守卫）
   一律归一成 `YYYY-MM-DD`；认不出回 `None`，**不猜当天、不原串透传**。
2. 新增 `_panel_info_payload(*, n_rows, n_codes, n_codes_latest, first_date, last_date,
   source, n_codes_basis)` —— **四个出口的唯一构造点**，固定 7 键。
3. `n_codes` 加两个伴随字段：`n_codes_latest`（末日截面名数，CNE 分支用子查询
   `count(DISTINCT ts_code) WHERE trade_date = (SELECT max(trade_date) …)`，实测 **0.059s**；
   parquet 分支按最后一日的 `nunique`）与 `n_codes_basis`
   （`stock_daily_all` / `stock_basic` / `panel_frame`）。PG 分支**不改 SQL**，
   `n_codes_latest=None` 如实标「缺测」——那 27s 正是它当初换母体的原因，不能装作量到了。
4. 新增 `source`（`cne` / `pg` / `parquet` / `unavailable`）与
   `alphaagent_last_date_source`（`panel_parquet` / `missing_file` / `query_failed` 三态）。
5. 缓存只在 `payload["n_rows"] > 0` 时写（`_publish`），空读数下次必重探。
6. 前端 `Dashboard.vue` 加 `dateOnly(v)`（`slice(0,10)` + `^\d{4}-\d{2}-\d{2}$` 校验，
   不合法回 `''`），`:86/:87` 的 `min`/`max`、`:195` 的渲染终点、`:299` 的 `end`
   统一走它；`end` 归一后再 `new Date(...)`，解析失败时 `cmpError` 说「数据截至日期不可用」。

**修后实测**（同口径复跑）：

```
n_rows: 15271843, n_codes: 6119, n_codes_latest: 5579, n_codes_basis: 'stock_daily_all'
source: 'cne', first_date: '2009-01-05', last_date: '2026-12-11'
alphaagent_last_date: None（第三态）  alphaagent_last_date_source: 'missing_file'
first_date 严格 ISO = True   last_date 严格 ISO = True
```

前端守卫（`.temp\au_dateonly_smoke.js`）：

```
"2026-12-11 00:00:00" -> "2026-12-11" | start = 2026-06-11
"2026-12-11T00:00:00Z" -> "2026-12-11" | start = 2026-06-11
"" / null / undefined / "garbage" -> "" | start = 2026-06-11（走兜底）
```

**回归** `tests/test_panel_info_dates.py`（**28 项**）：`_iso_date` 真值表 19 条
（`Timestamp`/`datetime`/`date`/`YYYYMMDD`/带时区 ISO/空格/`NaT`/`nan`/`''`/`'not-a-date'`）、
「输出必须能被 `input[type=date]` 接受」的结构锁、payload 7 键与第三态、三条分支日期口径
一致（CNE / PG / parquet 逐条断言）、全空 `source='unavailable'` 且**不写缓存**（连调两次
看到源被查两次）、正读数命中缓存、`alphaagent_last_date_source` 三态。
同组 `tests\test_backend_input_guards.py` / `test_backend_services.py` /
`test_compare_router_knobs.py` / `test_backtest_router_engine_fields.py` **合计 61 项全绿**。

**未动清单**：`static/dist`（按 `AGENTS.md` 纪律 1 只改源码、不在此 worktree 构建）；
`views\Composite.vue:119`、`views\Data.vue:27/149/164`、`views\Sentiment.vue:6`、
`App.vue:10/121` 五处**纯展示**（接口已归一，无需各自再兜）；PG 分支的分母
（`stock_basic`）保留原样——要真对齐得再扫一次 1160 万行，成本远超本次收益，
改为如实下发 `n_codes_basis` 让调用方自己判断。

**纪律 433**：**接口契约的形状要在出口收口，不要让每个消费者各自兼容数据源的方言**
——同一个键在四个出口上由三套表达式生成，代价不是「多写几行 `str()`」，而是每个消费方
都要自己猜「这次带不带时刻」；判据是「把每个出口的同一字段并排打印，肉眼分不分得出来」。

**纪律 434**：**同一个键在不同数据源里换了母体，就必须连出处一起下发**
——`n_codes` 在三条路径上是三个分母（全历史 6119 / 主表 / 面板帧），差 540 只，
而「名数」这个读数直接决定用户对「选股面有多宽」的理解；判据是「这个数字换一次源会不会
变，变了调用方知不知道」。

### 1.38 `core/run_log.py`：失败原因被从头部截断，异常行（唯一有用的一行）被切掉（缺陷 JB）

**修前**：`RunContext.__exit__` 把 `f"{exc_val}\n{traceback.format_exc()}"` 直接
`error_message[:2000]` 写进 `manifest.db`。这看着像「预算 2000 字符的合理保护」，实际是
**截错端**：`traceback.format_exc()` 的顺序是「**最外层 frame → 最内层 frame → 异常行**」，
异常类名与消息**永远在最后一行** ⇒ 头部切片把诊断价值最高的一行扔掉，留下的是「谁调了谁」
这半截 frame 链。

**实测（`.temp\au_runlog_len.py`，8 条真实失败链）**：

| 失败 | traceback 长度 | 异常行落在 `[:2000]` 里 |
|---|---|---|
| `pd.read_parquet` 缺文件 | 1198 | 有 |
| `pd.read_csv` 缺文件 | 1390 | 有 |
| `groupby.apply` 缺列 | 2196 | 有（勉强） |
| `pd.to_datetime` 脏值 | 2243 | 有（勉强） |
| **`astype` 类型不符** | **3739** | **没有** |
| `merge` 缺键 | 1150 | 有 |
| **`.loc` 缺列** | **2088** | **没有** |
| 项目链 4 层 + `read_parquet` | 1767 | 有 |

⇒ 8 例里 **2 例（25%）落库的失败原因是半句 frame 链、连 `ValueError:` 都没有**，
而且溢出的是**最普通的操作**（列类型不符、列名缺失），不是极端嵌套。另实测「只保尾部
2000 字符」也不够：尾部策略下异常行确实在，但 `[Errno 2] No such file...` 这类**异常自带
消息在头部**的信息会丢 ⇒ 必须**头尾都保**（头部 400 / 尾部 1400）。

**修法**（`core/run_log.py`）：

1. 新常量 `ERROR_MESSAGE_MAX_CHARS=2000` / `ERROR_MESSAGE_HEAD_CHARS=400` /
   `ERROR_MESSAGE_TAIL_CHARS=1400`；
2. 新函数 `clip_error_message(message, max_chars=2000)`：不超长**原样返回不加标记**（避免
   给正常记录塞噪声）；超长返回 `头 400 + "\n…[省略 N 字符]…\n" + 尾部余量`；
   `max_chars <= HEAD` 时退化成纯尾部切片；
3. **`finish_run` 是唯一写入口**，裁剪统一在这一层做（`RunContext.__exit__` 的 `[:2000]`
   删除，`backend/services/common.py` 里直接调 `finish_run` 的路径同样被覆盖）；
4. **顺带修同一模块的第二个静默故障**：`_resolve_manifest` 的 `_init_error` 修前是
   「置位即永久返回 `None`」——CNE 起晚一次或配置临时不可读，整个 uvicorn 进程此后**一条
   运行记录都不写**，且只有一行 `warning`（多数启动方式下没配 logging，等于静默）。改为
   **冷却 60s 后重试**（新全局 `_init_error_at` / `_init_attempts`），成功时清空标记；
   `_init_error_at` 缺失时保守不重试（外部直接置位的老路径行为不变）。

**回归** `tests\test_run_log_error_message.py`（**21 项**）：`clip_error_message` 真值表
（短串原样 / `None` / `''` / 长串保末行 / 长度 ≤ 预算 / 省略数自洽 / 头部入口上下文保留 /
预算小于头部时退化为纯尾部）、**用真实 pandas `astype` 失败链**断言「修前头部切片里没有
异常行、修后一定有」、`finish_run` 三层（长串被裁 / 短串原样 / `run_id` 为 `None` 时不写）、
`RunContext` 端到端（失败记 `status='failed'` 且末行就是那条异常、超长失败仍带
`ValueError`、成功记 `None`、`set_rows` 覆盖语义）、`_init_error` 冷却重试三态
（冷却内不重试 / 冷却后成功并清标记 / 无时间戳保守不重试）、两条源码结构锁
（`__exit__` 里不许再出现 `error_message[:2000]`、`finish_run` 必须经 `clip_error_message`）。
同组 `test_mining_runlog.py` / `test_runs_api_tail_cache.py` / `test_archive_all_runs.py` /
`test_backtest_archive_caliber.py` / `test_finalize_run.py` **合计 56 项全绿**。

**为什么存量语料证明不了它**：`CNEquity\...\meta\manifest.db` **本机根本不存在**
（全盘 `-Depth 6` 无结果）⇒ `run_log` 的记录在本环境从不落盘；`logs\` / `data_status\`
共 400 个日志文件里 `Traceback (most recent call last)` **0 命中**。所以这条只能靠上面的
**隔离实测链**成案，不能靠翻历史记录。

**顺带记录两条潜伏（本轮未改，不构成缺陷）**：

- `core\backtest_archive.py::_clean` 的 `isinstance(np.floating)` 抢在 `nan` 判断之前
  ——库层面成立（`np.float64('nan')` 会输出非法 JSON 字面量 `NaN`），但**真语料普查 0/39**
  （按 `run_id+col+递归路径` 扫 `params/metrics/bench_metrics/nav/bench/drawdown/holdings/
  trades/summary` 九列），且端到端实测 `compute_metrics` / `compute_excess_metrics` 在
  退化输入下产出的 nan **全是原生 `float`**、走另一分支变 `null`，`_dumps` 严格 JSON
  全通过 ⇒ 当前**无写入点产出 np 标量**，`isinstance` 抢先属潜伏，等真出现 np 标量再动。
- `core\sqldb.py::configured()` **恒返回 True** ⇒ `backtest_archive.save_run` 返回 `None`
  只剩「异常被吞」一义，而 8 处调用方都把它当「没归档」处理（不报错、不重试）。

**纪律 435**：**失败原因字段必须保尾部——异常行是唯一有诊断价值的一行**
——`traceback.format_exc()` 把异常行放在最后，任何「从头截 N 字符」的保护都会在最普通的
失败上（列类型不符 3739 字符、列名缺失 2088 字符）先切掉异常本身；判据是「把裁剪结果
`strip()` 后的最后一行打印出来，它是不是 `SomeError: ...`」。

**纪律 436**：**一次性的临时失败不许永久置位缓存**
——`_init_error` 修前是「错一次、本进程终生放弃」，代价不是「少写几条日志」，而是整个
服务再来数据也不留任何运行记录，且失败只有一行 warning；凡是把「失败」缓存成永久状态的
懒加载都必须带**冷却重试**与**成功清位**，判据是「这个标记有没有任何代码路径能把它清回
初值」。

---

### 1.39 一键更新「完成」吞掉全部子步骤失败：读数三处同时错，前端印「0 只 · 0 行」（缺陷 JG）

**修前**：点一次「一键更新」，页面上永远只有一句「更新完成：**0 只 · 0 行**」，而
`data/stock/meta.json` 里明明写着 `n_rows=4016554`。三个病叠在同一条链上：

1. **幽灵键**。`core/fetcher/update.update_data` 的返回键是
   `{n_codes, n_rows, etf, fund}`，而唯一消费者 `backend/services/common.py:423` 读的是
   `result.get("rows_written", 0)` —— **这个键从来不存在** ⇒ 每一次一键更新的运行记录
   都写「0 行」，与真实行数无关。
2. **默认路径的读数恒 0**。`refresh_all` 默认 `include_stocks=True, rebuild_panel=True`，
   而它自己会把这句改成 `include_stocks=False`（股票面板交给
   `rebuild_stock_panel_from_pg.py` 子进程写）⇒ `panel` 空 ⇒ `n_codes=0, n_rows=0`
   ⇒ 前端那句「0 只 · 0 行」是**结构性的**，只要走默认路径就必然出现。
3. **子步骤失败被吞**。`sync_market_data` / `rebuild_stock_panel` / `rebuild_fund_panel`
   修前都是 `-> None`：子进程 `returncode != 0` 只 `print` 到 stderr，异常也只 `print`
   ⇒ `refresh_all` 照常返回 ⇒ `common.py` 写 `status="success", error=None`；
   `scripts/refresh_data.py` 印 `ok: ...` 并发 QQ「数据刷新完成 ✅」；前端看到
   `error` 为 None 就印「更新完成」。**面板没重建、日线没同步、基金面板挂了，全部表现为成功。**

**实测**（`.temp/au_updater_swallow.py`，`subprocess.run` 全部 mock 成退出码 1，
零网络零面板重建）：

| 项 | 修前 | 修后 |
|---|---|---|
| `update_data` 返回键 | `{n_codes, n_rows, etf, fund}` | 增 `rows_written` / `panel_measured` |
| `sync_market_data()` 遇退出码 1 | 返回 `None`、不抛 | `{"ok": False, "returncode": 1, "error": "…退出码 1", "stderr_tail": "…boom"}` |
| `rebuild_stock_panel()` 同上 | 返回 `None`、不抛 | 同形状 |
| `rebuild_fund_panel()` 空净值 | 返回 `None` | `{"ok": True, "skipped": "fund_nav_empty", "n_rows": 0, "n_codes": None}` |
| `refresh_all()` 返回键 | 无 `ok`、无 `steps` | `steps={market_data, stock_panel, fund_panel}` + `ok`（三态） |
| backend 那三行 | `rows_written=0 / status=success / error=None` | `ok=False` ⇒ `status=failed` + `error="更新未完成（失败步骤：…）"` |
| 前端 | `更新完成：0 只 · 0 行` | `panel_measured=False` ⇒ 不印行数，改指「数据状态」 |
| 默认路径传给 `update_data` 的 `include_stocks` | `False`（⇒ `n_rows=0`） | `False`（但读数改成 `None`，不再冒充 0） |
| `refresh_all(sync_tushare=False)` 的 `ok` | （无此字段） | **`None`**，不是 `True` |

**修法**（六处，判据一行没动）：

1. `core/fetcher/update.py`：`etf_stats` / `fund_stats` 加 `ok` + `error`（失败时
   `n_rows`/`n_codes` 一律 `None`，不再用 0 冒充「真的空表」）；返回块里
   `include_stocks` 为 False 时 `n_codes`/`n_rows` 回 **`None`**，补
   `"rows_written": n_rows`（填幽灵键）与 `"panel_measured": include_stocks`。
2. `core/updater.py` 重写：`_run_script()` 把**退出码当读数**（永不抛，
   `STDERR_TAIL_CHARS=800` 保尾部）、三步各自回结构化 dict、
   `aggregate_ok()` 三态（任一 False⇒False；全 True⇒True；有未测量⇒None）、
   `failed_steps()` 出「步骤名: 原因 + stderr 尾」。
3. `backend/services/common.py`：`ok is False` ⇒ `UPDATE_STATE.error` 带失败步骤、
   `finish_run(status="failed", rows_written=rows_written, …)` 后 `return`；
   `ok is None` ⇒ 把「未测量步骤」写进 `error` 字段（前端因此不会印「更新完成」）。
   路由 `backend/routers/data.py` **不用改**：`POST /update` 与 `GET /update/status`
   直接转发 `UPDATE_STATE`，置 `error` 即走失败分支。
4. `core/run_log.py`：`finish_run` / `set_rows` 的 `rows_read`/`rows_written` 放宽成
   `int | None`（manifest 的这两列是 `INTEGER DEFAULT 0`，可空）⇒「没测到」与
   「真的写了 0 行」在盘上可区分。
5. `scripts/refresh_data.py`：`ok is False` 时 `raise RuntimeError(failed_steps…)`
   走既有 `except` ⇒ 印 `error:` → QQ 失败文案 → `job()` 记 failed → 非零退出。
6. `static/src/views/Data.vue`：行数只在 `panel_measured` 为真时显示，否则改为
   「股票面板由重建子进程写入（行数见上方『数据状态』）」。

**回归** `tests/test_update_result_caliber.py`（**30 项**）：子步骤三态各带
`CompletedProcess(returncode=1, stderr="…boom")`、`_tail` 保尾部（不许只剩
`Traceback (most recent call last):`）、`aggregate_ok` **10 格真值表**（含
`{"a":{"ok":True},"b":None} → None`、`{} → None`）、`failed_steps` 只列失败、
`refresh_all` 默认路径必须把 `include_stocks` 压成 False、`sync_tushare=False` 时
`ok=None`（没做的步骤不许算及格）、`update_data(include_stocks=False)` 三处读数全
`None` 且 `rows_written` 键在场、ETF 失败不许带崩基金池、`finish_run` 把 `None`
透传到 manifest 且真 0 仍写 0，另有 **3 条消费侧源码结构锁**（backend 不许出现
`"rows_written", 0`、`refresh_data.py` 必须有 `result.get("ok") is False`、
`Data.vue` 必须读 `panel_measured`）。同组 `test_run_log_error_message.py` /
`test_finalize_run.py` / `test_archive_all_runs.py` **合计 66 项全绿**。

**纪律 437**：**不知道的数字不许写 0**——凡 `result.get("key", 0)` 这类兜底，
先证明这个键真的有人写；缺测与真零是两个事实，前者必须回 `None`（三态），
判据是「把生产端那一行删掉，这个读数的值会不会变」。

**纪律 438**：**产物由子进程写出时，行数必须由子进程报回，父进程不许猜**——
父进程手里没有那张表，它算出来的「0 行」既不是读数也不是错误，只是它看不见；
子进程退出码非 0 必须变成调用方能读到的字段（`ok`/`returncode`/`stderr_tail`），
`print` 到 stderr 不算报告。

---

### 1.40 配置化更新的「0」被当没提供、线程死在 try 之外把功能永久锁死（缺陷 JH）

`backend/services/common.py` 的两个入口，一个吞参数、一个吞异常，都在 `JG` 的同一条链上
（`Data.vue` → `/api/data/update-configs/{task_id}` → `run_configured_update_background`）。

**病 1：`supplied[name] in (None, "", False)` 把数值 `0` 当「没提供」**（`_configured_task_command`）。
Python 里 `0 == False`、`0.0 == False` 为真 ⇒ 直连 JSON API 传 `{"sleep": 0}`（明确的
「不节流」）时该参数**被静默丢弃**，回落脚本默认 `sleep=None` ⇒ 走 `TUSHARE_SLEEP`
环境默认值，等于「我要关节流」被翻译成「按环境变量节流」，全程无任何提示。
`.temp/au_jh_threadlock.py` A 段七格实证（修前 → 修后）：

| 任务 | 传参 | 修前 | 修后 |
|---|---|---|---|
| `sync-basic` | `{"sleep": 0}` | **参数未出现** | `--sleep 0.0` |
| `sync-basic` | `{"sleep": 0.0}` | **参数未出现** | `--sleep 0.0` |
| `sync-basic` | `{"sleep": "0"}` | `--sleep 0.0` | `--sleep 0.0` |
| `refresh-fund-fees` | `{"limit": 0}` | **参数未出现** | `--limit 0` |
| `rebuild-panel` | `{"batch": 0}` | **参数未出现** | `--batch 0` |

**可达性（不夸大）**：`static/src/views/Data.vue:76` 的 `<input v-model>` **没有 `.number`**
⇒ `type=number` 输入框出来的值是**字符串** `"0"`，本来就能下发 ⇒ **UI 面不受影响**；
这条只对「直连 JSON API 传数字」成立。`--limit` 默认就是 `0`（语义「不限」）⇒ 丢 `0`
无行为变化；`--batch` 默认 200、`--workers` 默认 3 ⇒ `0` 本就非法。**唯一有实际后果的是
`--sleep`**（默认 `None` = 用环境默认，丢 `0` 会从「不节流」变成「节流」）。定为**窄口潜伏 +
一个真实后果**，不是 UI 级缺陷。

**修后 `0` 传到哪里去了（逐个核过，不留「换了个错法」）**：`--limit 0` 是脚本自己的默认
（语义「不限」，无变化）；`--sleep 0.0` 被 `type=float` 接住 = 真不节流；
`--batch 0` 会走到 `rebuild_stock_panel_from_pg.py:129`
`range(0, len(ts_codes), 0)` ⇒ `ValueError: range() arg 3 must not be zero`，脚本**当场
失败并带 traceback**（退出码非 0 → state `failed` + 日志里能读到原因）。
即「非法值变成可见失败」而不是修前的「非法值静默变成合法默认值」——这是本缺陷要的方向，
因此**不额外给每个参数编一个范围表**：`--limit` 的 `0` 与 `--batch` 的 `0` 语义相反，
一刀切「非正数即拒」会把合法的「不限」也砍掉。

**病 2：worker 的 `DATA_UPDATE_LOG_DIR.mkdir()` 在 `try` 之外**（`run_configured_update_background`）。
日志目录建不出来（只读盘 / 同名文件占位 / 权限）时线程在 `:536` 直接死掉，而
`:531` 已经置了 `running=True`、`:533` 已经 `start_run` ⇒ ①`CONFIG_UPDATE_STATES[task_id]["running"]`
**永久 True** ②`configured_update_tasks()` 把它当「在跑」⇒ 前端按钮**永久禁用**
③此后每次派发都被 `:520` 的「another configured data update is already running」挡住
⇒ **整个配置化更新功能到重启后端为止不可用** ④`finish_run` 从未调用，run_log 记录停在
`running` 且 `error=None`（线程死了但没人记账）。`start_run` 同族：它修前在锁外且无
失败处理，抛异常时同样把 state 留在 `running=True`。
对照：`:545` 的「退出码非 0 → `raise RuntimeError` → `status="failed"`」这半边本来就对，
**这个缺陷不在退出码侧**。

`.temp/au_jh_threadlock.py` B 段把 `DATA_UPDATE_LOG_DIR` 指向一个**故意建成文件**的路径
（`mkdir` 必抛 `FileExistsError`）后派发 `healthcheck`，1.5 s 后读状态：

| 读数 | 修前 | 修后 |
|---|---|---|
| `state.running` | **True** | `False` |
| `state.status` | **`running`** | `failed` |
| `state.error` | **`None`** | `FileExistsError: [WinError 183] …` |
| 第二次派发 | **`RuntimeError: already running`** | 成功 |
| 前端 `configured_update_tasks().state.running` | **True（按钮 disabled）** | `False` |

**修法**（只动读侧与线程收尾，判定/门槛一个没动）：
1. `_configured_task_command` 的存在性判据改成「键在不在 + 是否 `None`/空串」，布尔参数
   单独只看 `is True`（`False`/`0` 不发射 flag）；数值转换失败改成带参数名的
   `ValueError`（路由已经把它转 400，修前 `int("abc")` 的报错看不出是哪个参数）。
2. worker 里「目录准备 + 子进程 + 记账」全部进同一个 `try`，`finally` **无条件**释锁：
   `finish_run` 自己也包一层（记账再失败就把原因落 `run_log_error`，不许阻断释锁），
   失败态统一写成 `f"{type(exc).__name__}: {exc}"`。
3. `start_run` 包 `try/except`：失败时把 state 落 `failed` + 「无法创建运行记录：…」再
   向上抛，不许留在 `running`。

**回归** `tests/test_configured_update_state.py`（**21 项**：`sleep` 的 `0`/`0.0`/`"0"` 三形态
逐个必须进 argv、`limit=0`/`batch=0`、布尔只认 `True`、`None`/`""` 仍跳过、坏数值报错带
参数名、目录不可用时 `running=False` 且第二次派发不 raise、`start_run` 抛异常时 state 释放、
正常路径写日志 + `success`、退出码 3 落 `failed`、`finish_run` 抛错不阻断释锁、
并发保护仍在（正在跑时第二个派发必须被拒），外加 **3 条源码结构锁**（不许出现
`or supplied[name] in (`、`mkdir` 必须在 `try` 之后、`start_run` 必须被 `try` 包住）。
相关组（update / run_log / backend guards / boards / 价格基准）**130 项全绿**，
`py_compile` OK。

**顺带**（独立小提交，无行为变化）：`backend/routers/ledger.py:106` 是一处**跨 3 行**的
`json_safe(...)` 包装，而出口清洗结构锁 `test_json_out_guard.py` 只回看 2 行 ⇒ 该用例在
`IZ`(9c713959) 之后一直是红的。把列清单收进两行、让 `.to_dict` 紧贴 `json_safe(`，
代码语义与响应体逐位不变，`test_json_out_guard.py` 28 项 + ledger 57 项转绿。

**纪律 439**：**存在性判据不许用 falsy 成员测试**——`x in (None, "", False)` 会把 `0`/`0.0`
一起吃掉（`0 == False`），而「我要 0」与「我不要这个参数」是两个相反的意图；
判据只能是 `x is None or x == ""`，布尔开关单独写 `if x is True`。

**纪律 440**：**线程里的锁必须由 `finally` 释放**——`running=True` 与「谁来清它」必须在同一个
`try/finally` 里，`try` 之前的任何一步（建目录、开文件、写运行记录）都算在临界区内；
判据是「把这一步改成一抛就错，功能还能不能重来一次」，不能就是永久锁死。

### 1.41 `core/db.py`：重试装在了不会失败的一侧，`duck.db` 刷新失败还被吞成退出码 0（缺陷 JI）

`duck.db` 的刷新方式是「写 tmp → `os.replace` 原子替换」，`query()` 为此写了 3 次重试并
注释「文件可能正被原子替换」。**重试装反了**：真正会被读者挡住的是写侧那一句
`os.replace`（`core/db.py:107`），它零重试；而读侧那 3 次重试救不了写侧——文件没被换掉，
读到的永远是旧文件，重试只会拿到同一个旧的正确答案。

**Windows 上的硬事实（实测，`.temp/au_duck_swap.py` / `au_duck_swap2.py`）**：只要任何进程或
线程持有 `duck.db` 的只读连接，`os.replace` 立刻抛 `PermissionError: [WinError 5] 拒绝访问`；
子进程挂一条只读连接 6 秒时，`[try1]/[try2]/[try3]` 全败，读者一退出 `[after-reader-exit]`
立刻成功 ⇒ **锁在写侧、跨进程生效**。同一进程里换配置开写连接则报
`ConnectionException: Can't open a connection to same database file with a different configuration`。
读者窗口不长（`data/db/duck.db` 274,432 B / 18 个视图；`backend/routers/data.py` 那条
panel-info 五子查询聚合实测 **0.073 s / 0.072 s**，`SELECT count(*) FROM panel` 0.002 s），
所以单次冲突概率不高——**真正的可达路径是冷启动并发**。

**第二条病：建库路径没有进程内互斥，tmp 名只带 pid**
（`f".{DUCKDB_FILE.name}.{os.getpid()}.tmp"`）。同进程两个线程同时发现 `duck.db` 缺失，
拿到**同一个** tmp 路径——实测 4 线程冷启动 **5/5 轮全失败**（`.temp/au_duck_race.py`）：
3 个 `TransactionException: Catalog write-write conflict on create with "…View\0main\0v0"` +
1 个 `FileNotFoundError`（先完成者已经把 tmp 替换走了）。也就是说，「新机器/清掉 duck.db 后
第一波并发请求」不是偶发失败，是**全部失败**；而 `backend/routers/data.py:153` 的
`except Exception` 会把它折成面板缺数据，用户只看到「日期/行数没出来」。

**第三条病：失败对机器不可见。** `scripts/import_local_data.py` 的用途就是「服务运行中导入，
让新数据立刻可见」（docstring 原文），而它的刷新段是
`try: db.refresh_views() except Exception as exc: print(...)` 然后
`return 0 if imported else 1`——**退出码只看文件导入**。于是视图没刷新这件事，对同步脚本、
退出码、日志扫描全都等于「成功」，而 `_pg_parquet_view_sql` 对不存在的 parquet 返回 `None`
⇒ 新上线一份数据表的视图要等**下一次成功刷新**才出现，失败则永远缺
（现值取证：盘上 21 个 parquet（含 `report_rc.parquet`）对 18 个视图，`index_weight` 无文件
故无视图，`文件在但视图缺 = []` —— 这一刻没缺，缺的是「失败之后一直缺」的形态）。

**处置**

1. `core/db.py`：新增 `REPLACE_ATTEMPTS=20` / `REPLACE_BACKOFF_S=0.05` /
   `REPLACE_BACKOFF_MAX_S=0.5`（总预算 ≈7 s，覆盖一条面板查询的 0.073 s）与
   `_BUILD_LOCK = threading.Lock()`；新增 `_replace_with_retry(src, dst)`：`FileNotFoundError`
   直接上抛（那是更上层的竞争，不该被读成「被占用」），其余 `OSError`（含 `PermissionError`）
   按 `min(0.05·(n+1), 0.5)` 退避，耗尽抛
   `RuntimeError("duck.db 视图文件替换失败：20 次尝试均被拒绝……多半是有进程/线程正持有
   duck.db 的只读连接")` 并用 `from last_exc` 串原始异常；`_build_db_file(force=True)` 整体进
   `_BUILD_LOCK`、tmp 名加 `threading.get_ident()`、替换走 `_replace_with_retry`；
   `get_conn`/`query`/`tables` 的「文件不存在才补建」改传 `force=False`（后来者看到文件已存在
   直接返回，不会重复注册 18 个视图），`refresh_views()` 保持强制重建。
2. `scripts/import_local_data.py`：刷新段置 `views_ok=False`、stderr 打
   `f"duckdb view refresh failed: {type(exc).__name__}: {exc}"`；`imported and not views_ok` 时
   再打一条明确告警并 **`return 3`**（文件已替换 ⇒ 不能用 1 冒充「什么都没导入」）。
3. `tests/test_duck_view_refresh.py`（**10 项**）：无占用直通 / 读者 0.3 s 后释放 ⇒ 重试最终成功 /
   读者永不释放 ⇒ `RuntimeError` 含 `duck.db`+`只读连接`+尝试次数、`__cause__` 是 `OSError`、
   tmp 已清理 / 冷启动补建 / **8 线程并发冷启动全部成功且替换只发生 1 次** /
   导入脚本刷新失败 `main()` 返回 **3** 且日志含异常类型 / 刷新成功仍返回 0 /
   三条源码结构锁（`os.replace` 只许出现在 `_replace_with_retry` 内、`_build_db_file` 内有
   `with _BUILD_LOCK`、三处补建都传 `force=False`、导入脚本必须有 `return 3`）。

**未动**：`data/db/duck.db`（盘上现有文件不重建，视图名册与现值逐条一致）、读侧那 3 次重试
（它对「读者撞上替换的瞬时窗口」确实有用，保留）、`REPLACE_ATTEMPTS` 之外没有任何行为开关。

**纪律 441**：**重试必须装在会被挡住的那一侧**——判断方法不是「哪边看起来危险」，而是
「把另一侧的重试全部删掉，故障还在不在」：这里删掉读侧重试，慢一点但仍正确；删掉写侧，
文件永远是旧的。凡是「谁都不可能失败，所以我给另一边加了重试」，先怀疑自己认错了方向。

**纪律 442**：**替换类失败不许吞成一行 stderr + 退出码 0**——「文件已更新」与「派生索引
已更新」是两个可独立失败的阶段，后者失败必须改变退出码（本处 3），否则下游（同步脚本、
CI、日志扫描）读到的是「全成功」，而新上线的表在查询面上长期不存在。

**补记（同日实测，见 §1.42）**：这条纪律在本仓库**不是理论风险**——写路径的真正死因是
`index` 视图的读法错配（每次都抛 `InvalidInputException`），而它被导入脚本吞了整整
三个半月；`refresh_views()` 直到修完 §1.42 之后才第一次在本机成功返回。

---

### 1.42 `core/db.py`：`index` 视图用 CSV 读器读 parquet，写路径一次都没成功过（缺陷 JK）

`store.py:42` 早已是 `INDEX_FILE = STOCK_DIR / "index.parquet"`（注释写明「由 CNE
`step_index_bars_external` 维护」，改于 `47f91ab4` / 2026-08-27），而 `core/db.py::_view_sql`
只有一条通用分支：**非 `panel` 一律 `read_csv(..., header=true, columns={...})`**（原 `:69-79`）
⇒ 建库时对 `index.parquet` 做 CSV 嗅探，DuckDB 直接抛
`InvalidInputException: Error when sniffing file "…\data\stock\index.parquet" … It was not
possible to automatically detect the CSV parsing dialect`。

**这条异常出在建库的中途**：`_register` 逐条执行语句，前 3 条（panel / universe / tech）
已建好，第 4 条抛错 ⇒ `_build_db_file` 的 `finally` 删掉 tmp ⇒ **本次刷新一条视图都没写进去**
（不是「少一个 index 视图」，是**全部作废**）。而它唯一的调用方 `scripts/import_local_data.py`
把异常压成一行 stderr、退出码 0（§1.41 病 3）⇒ 从 2026-08-27 到 2026-12-13，写路径**一次都没
成功过**，盘上 `duck.db` 的 mtime 仍是 2026-08-22 15:43:21。

**盘上现役视图为什么还能查**：它的 SQL 是**建库时烧进去的旧绑定**，指向当时的
`stock\index.csv`——
`CREATE VIEW "index" AS … read_csv('D:\Quant\quant_ui\data\stock\index.csv', …)`（`duckdb_views()`
实测原文）。那份 CSV 还在盘上，视图就一直能 `count(*) = 9539`，**但它早就停更了**：

| 口径 | 行数 | 末日 | 代码数 |
|---|---|---|---|
| 现役视图（旧 `index.csv`） | 9,539 | **2026-08-26** | 6 |
| 真实文件（`index.parquet`） | **9,965** | **2026-12-11** | 6 |

差 **426 行 / 71 个交易日**，即指数序列少了三个半月的尾巴，而 `SELECT count(*)` 一切正常、
无任何告警。

**处置**：`_view_sql` 改为**按文件后缀选读器**——`.parquet` → `read_parquet(path)`（schema
由 parquet 自带，不再传 `columns`），其余 → `read_csv(path, header=true, columns={…})`；
`panel` 的特判随之删除（它本来就是 parquet，走同一条分支，行为逐位不变）。
`refresh_views()` 在真实数据上第一次成功：**0.06 s / 18 视图 / `index` 9,965 行 /
无 tmp 残留**（这也是 §1.41 那套互斥+重试的端到端验收）。

回归 `tests/test_duck_view_refresh.py` 新增 2 项：①`_view_sql` 后缀选择（parquet → 
`read_parquet`、csv → `read_csv`、文件不存在 → `None`）；②**真 `_register` 端到端**——用
tmp 目录造真 parquet（`COPY … (FORMAT PARQUET)`）+ 两个 csv，monkeypatch 四个模块级路径后
调未打桩的 `_register`，断言 4 视图齐备且能读值。**修前这条必红**（就是上面那个
`InvalidInputException`）。该文件合计 **12 项**，全绿。

**影响面（如实）**：仓内 **没有**代码消费 `index` 视图——`FROM "index"` 全仓源码 grep 零命中，
`data_status/status.py:40` 的 `("index", _file_entry(...))` 是**文件清单**不是视图查询，
`backend/routers/data.py:157-165` 的 panel-info 只查 `stock_daily` ⇒ 这次损失没有通过任何面板
暴露出来。真正的伤害是「**任何视图都刷不进去**」——新上线/改名的数据表在 DuckDB 里长期不可见，
以及任何走 SQL 控制台 / `scripts/query_db.py --sql` 查指数的人拿到停更 3.5 个月的序列。

**未动**：`data\stock\index.csv`（旧文件留在盘上，回滚与对账用）、阈值、其他 17 个视图、
`_pg_parquet_view_sql` 的 glob 逻辑。生产 `duck.db` 已被 `refresh_views()` **就地刷新**，
这是修复后的正确状态（`index` 从此绑 parquet），不是实验污染；旧文件可随时重建。

**纪律 443**：**文件换了格式，读法必须跟着换——「路径存在」不等于「能按老读法读」**。
判据不是「盘上那个库还能不能查」（视图 SQL 是建库时烧进去的，能查只说明当时能建），
而是「**在一台从没建过库的机器上，这条 SQL 能不能建出来**」——本处一条 `refresh_views()`
就够，可它被吞了 3.5 个月。

**纪律 444**：**「视图查得出数」不是「视图是对的」**。绑错文件时 `count(*)` 照常返回，
只是数据悄悄停更——这比报错更贵。任何 `CREATE VIEW` 的源路径必须与产线**写入**的路径是同一个
文件名；名字若曾迁移（`index.csv` → `index.parquet`），迁移的那个提交必须同时改读器，并在
视图名下能取回 `sql` / 源文件 mtime 供对账。

---

### 1.43 `core/backtest_archive.py`：删除说谎、一条坏行打死整张列表、指纹每条白读 205 MB（缺陷 JJ）

**症状一：`delete_run` 无条件回 `True`。** `delete_run` 的注释写「DuckDB 不报告 rowcount
（返回 -1），执行成功即视为删除完成」，于是 `:194` 直接 `return True`。但 `core/sqldb.py`
是**SQLite** 包装（`_Cursor.execute` 已经把真 `rowcount` 抄过来），而且 `DELETE` 本来就不需要
rowcount——`SELECT` 一下就知道。实测在 `data/db/quant.db` 副本上：`delete_run(999999)`（库里
**没有**这条）→ **`True`**；`delete_run(45)` → `True` 且那行确实没了。上层
`DELETE /api/backtest/runs/{id}` 原样返回 `{"ok": True}` ⇒ 调用方拿不到「删掉了」与
「本来就没有」的区别。这是一次**不可逆动作**上的假成功。

**症状二：一条坏 `params` 打死整张列表，而同一行 `get_run` 却容错。** `list_runs:124`
是 `df[col].apply(lambda x: json.loads(x) if isinstance(x, str) else x)`（`params` / `summary`
两列，**无 try**）。把副本某行 `params` 改成 `'{broken'` 之后：`list_runs(limit=5)` 抛
`json.JSONDecodeError: Expecting property name enclosed in double quotes: line 1 column 2`；
而 `get_run` 对**同一行**返回 `params='{broken'`（它那个 `try` 只捕 `JSONDecodeError` 并
`pass`，行为上等于原样透传）。⇒ 同一个坏行，列表接口 500、详情接口正常。

**症状三：每条归档白读一遍 205 MB，缺测还不吭声。** `data_snapshot_hash` 是在 `INSERT` 的
参数元组里算的（`data_snapshot_hash or _data_snapshot_hash(params)`），而 `_data_snapshot_hash`
对 `data/stock/panel.parquet`（**205,157,183 B**）做整份 sha256。实测：单次 **204.6 ms**
（同轮复测；round 15 首测 161.7 ms，差在缓存温度），`save_run(...)` 不传 hash **150.7 ms**、
传 hash **5.4 ms** ⇒ **每写一条归档白等 145.3 ms 的读盘**，而且这段读发生在
`with pg.get_conn()` **内部**（写连接陪着读一遍整文件）。`backend/routers/backtest.py` 的
**6 处** `save_run`（`:1465 :1839 :2690 :2729 :2779 :2830`）**没有一处**传
`data_snapshot_hash` ⇒ 全部走这条路。另一面：文件不存在时 `_data_snapshot_hash` **静默
`return None`**（worktree 里 `data/` junction 已删，不设 `QUANT_UI_DATA_DIR` 时直接 `None`），
于是 `backtest_runs` **39 行里 21 行** `data_snapshot_hash` 为空，盘上没有任何提示。

**已修**（只动这三个函数 + 一个路由，判定/口径零改动）：

1. `delete_run` 先 `SELECT 1 FROM backtest_runs WHERE run_id = %s`，不存在直接 `False`，
   存在才 `DELETE` 并 `True`；不依赖任何驱动的 rowcount 口径（注释同步改成真话）。
   路由改成 `{"ok": deleted, "deleted": deleted, "reason": None | "run_not_found"}`，
   `ok` 键保留（形状向后兼容），改的是「值」。**不存在的 run 不再报成功**。
2. 新增 `_loads_lenient(value)`（解不动原样返回）作**唯一**的归档 JSON 读法，
   `list_runs` 两列与 `get_run` 的全部字符串列都走它 ⇒ 一条坏行只影响它自己那一行
   （`params` 保留原文 `'{broken'`，调用方至少知道这条记录存在），列表不再 500。
3. `_data_snapshot_hash` 按 **(size, mtime_ns)** 缓存成 `_SNAPSHOT_CACHE`（进程内），
   并把这次计算挪到 `pg.get_conn()` **之前**；文件缺失时打一行
   `[backtest_archive] 数据快照指纹缺测：<path> 不存在 …`（`_SNAPSHOT_MISS_WARNED` 保证
   同路径只喊一次，不刷屏）。**「没有指纹」从静默变成可见。**

**修后同语料读数**（真实 `panel.parquet` + `quant.db` 副本）：
指纹 冷 **204.6 ms** / 热 **0.000 ms**；`save_run` 连续三次 **10.0 / 5.5 / 5.0 ms**
（首次含读盘，其后命中缓存；修前每条 150.7 ms）；`delete_run(999999)` → **`False`**、
`delete_run(47)` → `True`、再来一次 → **`False`**；把 `run_id=44` 的 `params` 改坏后
`list_runs(limit=3)` **正常返回 3 行**、坏行 `params='{broken'`（`str`）、`get_run(44)`
同一口径 `'{broken'`。

**未动**：`save_run` 的 6 个调用点（不传 hash 仍会算，现在只是不再每条重读）、
`data_snapshot_hash` 的语义（整份文件 sha256，不是 mtime 指纹）、存量 21 条空指纹不回填
（不可反推）、`_clean` 的 `np.floating` 抢先（语料 0 条 `NaN`，仍属潜伏）、
`backfill_excess_metrics` 的读法（它本来就有 try）。回归
`tests/test_backtest_archive_store.py`（**14 项**：删除三态 4 / 坏行容错与两入口同口径 4 /
指纹缓存与缺测告警 3 / 三条源码结构锁），相关组
（`test_backtest_archive_caliber` / `test_backtest_sweep_request` /
`test_sweep_event_leg_knobs` / `test_json_out_guard`）**82 项全绿**。

**纪律 445**：**不可逆动作的返回值必须区分「做成了」与「本来就不需要做」**。幂等不等于
可以少一个状态——删除/撤销/清空类接口在「目标不存在」时回 `True`，等于把「我删了」和
「我什么都没碰」印成同一句话，事后连「到底谁删的」都查不出来。判据：拿一个**不存在**的
主键调一次，看返回值能不能和真删区分开。

**纪律 446**：**同一个字段的容错必须在所有入口一致**。本处同一个坏 `params`，列表接口
抛异常、详情接口透传原文——两套行为意味着「这个界面能不能打开」取决于走的是哪条路，
而修复前谁也没发现，因为真实语料恰好 0 条坏 JSON。判据不是「我的数据是干净的」，
而是「把这一行改坏，所有读这个字段的入口是不是都还活着，且给出同一个答案」。

**纪律 447**：**摘要/指纹类计算的代价必须与文件体量解耦，缺测必须出声**。
`205 MB` 整份 sha256 放在写路径上，单次 150 ms、每条归档都付一次——而 `(size, mtime_ns)`
两个 stat 就能判断「文件没变」，命中后 0.000 ms。两条配套：①这类计算要算在**开连接之前**
（别让写事务陪着读盘）；②文件不在时回 `None` 必须留一行可见告警——否则「没有指纹」
与「有指纹但值为空」在盘上同形，`data_snapshot_hash` 列空掉 21/39 也没人知道。

---

### 1.44 `core/factor_registry.py` + `core/engine/factor_matrix.py`：注册表把「基金能用」写在了产不出来的因子上、组合路径整份重算因子帧、参数化双均线在组合里没人补（缺陷 JK / JL / JM）

三个案发现场在**同一条链路上**（注册表声明 → 前置校验 → 引擎建帧），一起改、一起交。

**JK：`brk20` 声明 `types=("stock","etf","fund")`，而 `fund_nav` 分支根本不产出它。**
`build_factor_frames` 的 fund 分支（`core/engine/factors.py:182-246`）只算净值类因子
（`mdd20`/`mdd60`/`sharpe20`/`sharpe60`/`sortino20`/`mom_accel`/`nav_stability` + 量价通用那
8 个均线/动量），`brk20` 在 `:251` 才建、`:264` 才进 dict，**全都在 stock/etf 分支里**。
声明与实现相反以后，一次实测把整条错误路径走完了：拿基金面板建帧 → `brk20` **不在** dict 里；
`_validate_composite_for_universe({"brk20": 1.0}, "场外基金")` 读的就是这张注册表
（`backend/routers/backtest.py:131`），于是**回 `None` 放行**；真跑到引擎才
`ValueError: 未知因子: brk20`（`factors.py:428-434` 的 `missing_factor_message`）。
用户看到的是「因子名写错了」，而真因是「这个因子不适用于基金」——**报错信息把用户带偏**。
而且「突破 20 日新高」在净值序列上没有量价语义，不是漏实现，是本来就不该提供。

实测（探针 `.temp/au_r16_registry2.py`）：修前 `factor_spec("brk20").types` =
`('stock','etf','fund')`、`fund_nav` 帧**无** `brk20`、基金+`brk20` 组合确定抛上句；
逐因子 types 校验里**唯一**违反者是 `[('brk20','fund')]`（其余 27 条全一致）。
`brk20` 的整条引用面（`core/selection.py:30` 只是 docstring 举例、前端不硬编码、
`tests/test_engine_factor_adjfactor.py` 走的是 stock 面板）⇒ 改 `types` 零副作用。

**存量数据是干净的**（只读取证）：`data/stocks/composites.json` **不存在**；
`data/db/quant.db` 的 `backtest_runs` **39 行 / params 含 `brk20` 的 0 行** ⇒ 这是
**潜在缺陷**（手工配一次组合即命中），不是「存量回测已被污染」。故**不回填、不需要迁移**。

**JL：组合路径把已建好的因子帧整份重算一遍。** `_build_factor_matrix` 在 `:107` 已经
`factors = builder(close, am20, turn20)` 建好全部帧，组合分支（修前 `:115-121`）却把
`factor_builder=builder` 传给 `build_composite_factor`，后者在 `:423` 又
`factors = builder(close, am20, turn20)` 建了**同一份**（20 余个 rolling/max/std）。
实测（`.temp/au_r16_verify.py`，`build_composite_factor` 两种传法对比）：

| 面板 | 建帧 | 旧组合段 | 新组合段 | 省 |
|---|---|---|---|---|
| 750d × 400 列 | 164 ms | 226 ms | 63 ms | **163 ms（−72%）** |
| 1500d × 800 列 | 566 ms | 858 ms | 265 ms | **593 ms（−69%）** |

判据是**净值必须逐位相同**：`np.nan_to_num` 逐元素 `array_equal` 在 750d/1500d 两档都
**`True`**（口径只删了一次白算，没动任何计算式）。修法是 `factor_builder=lambda c,a,t:
dict(factors)` —— **浅拷贝**是必须的，`build_composite_factor` 内部 `factors.update(
extra_factors)`（`:424-425`）会就地改传进去的字典，直接传 `factors` 会污染调用方的帧表。

**JM：参数化双均线 `ma_cross{fast}_{slow}` 在组合路径没人补，前置校验还一律放行。**
`_ensure_ma_cross_factor` 只在单因子路径被调（`:114`），组合路径的**每个权重名**此前无人过问，
而 `build_composite_factor` 自己不做这件事。叠加 `_validate_composite_for_universe:131` 对
**未收录名一律 `continue`**（代码注释写着「引擎负责兼容动态因子」）⇒ API 传
`{"ma_cross10_120": 1.0}` 能过所有前置校验，到引擎抛 `未知因子: ma_cross10_120`。
这是一条**合法输入 + 合理组合**（10/120 日双均线是常见参数）被拒，且拒在错误的位置。
修法：进组合分支前 `for _w_name in factor_weights: _ensure_ma_cross_factor(...)`，与单因子路径同口径
（`1 <= fast < slow <= 500` 的守卫复用同一个函数，非法参数照旧不补、照旧报错）。

**没改校验的原因**（避免下一个人再修一遍）：`_validate_composite_for_universe` 的 `continue`
在语义上是对的——它只挡「注册表里有、但类型不符」（实测 `mdd20` 拒 A股+ETF、`am20` 拒基金，
都对），**不该由它承担「动态因子是否存在」**（那需要算一遍）。真正该做的是让引擎把动态因子
补齐，与单因子路径保持一致。它挡不住拼写错误（`totally_bogus` 三资产全放行）是**已知设计缺口**，
记 `docs §2 待修` 的口径问题，不在本轮范围。

**回归 `tests/test_factor_registry_engine_parity.py`（新增，13 项全绿）**：
① 注册表声明 ⊆ 引擎产出（stock/etf/fund 三分参数化，豁免 `EXTERNALLY_INJECTED={"pred"}`
——`pred` 由 `_inject_pred_factor` 外部注入，不在 `build_factor_frames` 里）② 引擎产出 ⊆ 注册表
（参数化 `ma_cross` 豁免）③ `brk20.types == ("stock","etf")` 且仍在 `factor_options()` 里
（组合编辑器对股票/ETF 仍能选）④ `spec.name == key`（28 条逐条）⑤ `brk20` 在「场外基金」被拒、
在「A股」「ETF」放行 ⑥ `ma_cross10_120` 可动态补但不在注册表，三个非法参数（`10_5`/`0_120`/
`624_120`）不补 ⑦ `build_composite_factor` 传 `ma_cross10_120` 能算出非空 ⑧ **端到端
`run_backtest(factor="composite", factor_weights={...})` 里 `build_factor_frames` 只被调 1 次**
（monkeypatch `fm.build_factor_frames` 计数，修前为 2 —— 这条是 JL 的回归锁）⑨ 源码结构锁
（`inspect.getsource(fm._build_factor_matrix)` 必须含 `for _w_name in factor_weights`、不含
`factor_builder=builder`、含 `factor_builder=lambda`）。

相关组**四批 217 项全绿**：`test_factor_registry_engine_parity` + `test_factor_registry` +
`test_engine_factor_frames_lazy` + `test_engine_factor_adjfactor` + `test_signals_composite_branch`
+ `test_composite_ingest_comparison` + `test_backtest_caliber`（74 项）；`test_composite_library_caliber`
+ `test_composite_repro_command` + `test_backtest_archive_caliber` + `test_engine_gate_caliber_defaults`
+ `test_signals_pool_caliber`（27 项）。`py_compile` 三文件 exit 0。

**纪律 448**：**能力声明必须与实现同向，且报错要报在「为什么不能」而不是「名字对不对」**。
注册表不是文档，它是前置校验的输入——一条 types 写宽，用户会在**两个界面之外**（引擎深处）
收到一个把真因藏起来的异常。判据：对每个 `(factor, asset_type)` 组合，声明「可用」就必须真有帧，
声明「不可用」就必须在**提交前**被拒。

**纪律 449**：**同一次调用里已经算出来的东西，不许在下一层再算一遍**。判据是「把已经拿到手的
结果换成惰性回调传下去，输出是否逐位不变」——变了说明两层算的不是同一件事（那是另一个 bug）；
不变就只是白算。配套：传共享字典时必须浅拷贝，否则下游的 `update` 会改回上层的状态。

**纪律 450**：**「校验放行」与「引擎补齐」是一条链的两端，只做一半就是延迟崩溃**。
动态生成的合法名字（参数化因子名）要么在校验层能查存在性，要么在引擎层统一补齐；
`continue`（不知者不罪）只有在下游**一定有兜底**时才成立——本处的下游兜底恰恰没写。

---

### 1.45 `core/composites.py` + `core/factor_registry.py`：组合保存对因子名零校验、坏配置被静默当成「没有组合」（缺陷 JS）

§1.44 把「谁能用哪个因子」收进了注册表，但**组合的落盘入口**还是一个洞：`save_composite`
（`core/composites.py:36`）只检查名字非空、权重非空，然后 `{str(k): float(v) for k, v in
weights.items()}` 直接原子写盘——**任何字符串都能成为组合成员**。后果是一次实测就成立的
延迟崩溃：`POST /api/composites {"weights":{"mom200":1.0}}` 当次回「成功」，此后每次用这个
组合回测都在引擎深处收到 `未知因子: mom200`（`factors.py:428-434`），而用户手里握着的是
一个「已保存」的组合。同一条链上 §1.44 的 JM 已经证明：**名字的正确性只有保存处能负责**，
引擎只能报错、前置校验对未收录名一律放行。

**第二处（同族，更贵）：坏文件被静默当成「没有组合」。** `load_composites` 对
`JSONDecodeError` / `OSError` 一律 `return {}`，而 `save_composite` 拿这个 `{}` 当基底写盘
⇒ **文件一旦损坏，下一次保存就把此前所有组合清零，且没有任何一行输出**。这条不是理论：
`atomic_write_text` 只能保证单次写不撕裂，挡不住手改、外部工具、跨版本格式变化。
按纪律「降级必须出声」，改成往 stderr 打一行警告，说清「本次按没有组合处理 + 保存会覆盖
整份文件 + 请先修好或备份」。

**修法（两处共用一个真源）**：
1. `core/factor_registry.py` 新增 `MA_CROSS_PATTERN` / `MA_CROSS_MAX=500` /
   `parse_ma_cross(name)` / `is_engine_factor_name(name)`——参数化双均线的**形状与取值区间**
   从此只有一份。返回值沿用 `None` 表示「这个名字算不出来」（形状不符与越界同归，
   因为对调用方而言它们没有区别：都不能算）。
2. `core/composites.save_composite` 逐个权重名过 `is_engine_factor_name`，非法名一次性列出、
   `ValueError` 说明合法形状与区间；权重转 `float` 失败单独报「因子 X 的权重不是数字」，
   不再抛 Python 的裸 `could not convert string to float: 'abc'`。
3. `core/engine/factors._ensure_ma_cross_factor` 改用 `parse_ma_cross`，**删掉自己那份
   `re.fullmatch(...)+1<=fast<slow<=500`**（双份正则就是下一次口径漂移的入口，§1.44 的
   JM 就是「两处各有一套补齐逻辑」的直接产物）。

**行为变化边界**（谁会被这次改动挡住）：只用 `/api/backtest/factors` 列表里因子的调用方
**零影响**（前端 `Composite.vue` 的 `collectComposite` 只从 `factorOptions` 取值，实测
改完后 UI 路径一个名字都不会被拒）；被挡住的是「拼错的名字」和「参数越界的
`ma_cross`」，这两类原本 100% 会在回测时报错。存量干净：`data/stocks/composites.json`
**不存在**（§1.44 已取证），无组合需要回填或迁移。`pred` / `composite` 这类注册表里存在的
名字照旧放行——组合保存只管「引擎认不认得这个名字」，注入与递归组合由运行期负责。

**回归 `tests/test_composite_save_validation.py`（新增，52 项全绿）**：拼错名被拒且**不落盘** /
一次列出全部非法名 / 五种非法 `ma_cross`（`10_5`、`0_120`、`624_120`、`1_1`、`10_`）逐个被拒 /
权重非数字点名到因子 / `ma_cross10_120` 放行并回读一致 / **注册表每个 `composable` 因子都能保存**
（参数化全量）/ `directions` 落盘成 `bool` / 空名与空权重仍拒 / 同名覆盖不产生第二条 /
坏文件回 `{}` 且 **stderr 有警告**、缺文件则**不出声** / `is_engine_factor_name` 10 格真值表
（含 `pred`/`composite`）/ **引擎实际补出来的集合 == 保存放行的集合**（7 个名字逐个对撞）/
两条源码结构锁（区间只许在注册表一份、`save_composite` 必须调校验）。
相关组 `test_factor_registry* / test_engine_factor_adjfactor / test_engine_factor_frames_lazy /
test_signals_composite_branch / test_composite_ingest_comparison / test_composite_library_caliber /
test_score_coverage / test_engine_corporate_actions` **175 项全绿**（唯一 warning 是
`core/risk_model.py:172` 的既有空切片告警）。`py_compile` 通过。**未改**：注册表因子清单、
`ma_cross` 的 `1<=fast<slow<=500` 区间本身、`_validate_composite_for_universe` 的
`continue`（§1.44 已论证不改）、`GET /api/composites` 的返回形状。

**纪律 451**：**名字的合法性必须在「写入」处判定**。读侧只能报错，读侧的报错永远晚一步、
且报的是「引擎不认」而不是「你写错了」。判据：拿一个拼错的名字走完整条写入路径，
看它能不能落盘。
**纪律 452**：**解析规则（形状 + 区间）只能有一份实现**。两处各写一份正则，今天一致、
明天一致，直到有人只改一处——§1.44 的 JM 与这里的 `ma_cross` 是同一个病的两个实例。
**纪律 453**：**「读不出来」不许等同于「没有」**，尤其当调用方会拿这个「没有」去**覆盖**
数据时。降级返回空值必须同时输出一行可见告警，并说清这次降级的后果。

### 1.46 `core/panel_schema.py`：am20/turn20 的滚动结果取决于传入行序，docstring 还把 5 说成「与主链路同口径」（缺陷 JT）

`alpha_panel_to_engine_frame` 是 engine_gate / topn_portfolio 等「因子挖掘域回测」的**唯一**
panel → 引擎长表入口，它自己现算 `am20` / `turn20`。三处病：

1. **滚动结果取决于行序**（主病）。`out.groupby("code", sort=False)[col].transform(
   lambda s: s.rolling(...).mean())` 只在「同一 code 的行按日期升序」时才等于按日期滚动，
   而这条前提**上游没有任何一处保证**：`alphaagent/data/adapters/plugins/stock_daily_wide.py`
   的 `load()` 出口不排序（`sort_values`/`sort_index` 全零命中），四个调用方
   （`scripts/engine_gate_full_pool.py` / `probe_amount_q_gate.py` / `verify_engine_gate_metrics.py` /
   `alpha158_baseline.py`）也都不排序，`validate_alpha_panel` 只校验索引**层级名**、不校验单调性。
   **实测**（`D:\Quant\quant_ui\.temp\au_r17_sort.py`，2 票 × 30 日合成面板，`random_state=3`
   打乱行序）：`am20` **45/60 格数值变化**、最大相对差 **2.8%**，`turn20` 同样 45/60，
   **没有一个字报警**。更硬的旁证：`alphaagent/factor/metrics/tradable.py::_am20_yuan_wide`
   （`unstack("instrument")` 后按日期滚动，与行序**无关**）在同一份乱序面板上与本函数差
   2.8%，而两者 docstring 都自称「同口径」——乱序输入下这句「同口径」是假的。
2. **docstring 把 5 说成与主链路同口径**。原文「am20/turn20 按 code 滚动 20 日均值现算
   （**与 `_finalize_stock_df` 同 min_periods**）」，而 `core/data/panel.py:227-228` 与
   `core/fetcher/kline.py:139-140` 都是 `min_periods=15`，本函数是 **5**。实测（同脚本 ②）
   本函数首个非 NaN 行号 **4**（0-based），15 口径应为 **14** ⇒ 每个回测窗口的前 10 个交易日
   一处有 `am20`、一处没有。**两个数字都不该改**（主链路从库里拉全历史，15 只对应「上市不足
   15 天」；本函数拿到的是窗口切片，序列起点即窗口首日，用 15 会让每个窗口前 14 个交易日的
   `amount_q` 流动性门与 `am20` 因子整段无票可选），该改的是**把这句假声明写成真的**。
3. `asset_type` 参数**空转**（记录，不改行为）：函数体从未引用它，stock/etf/fund 的 amount
   都已归一化为元、`amount_mult` 恒 1.0 ⇒ 传什么值都不改变输出。这不是缺陷（当前口径确实
   一致），但参数名承诺了差异化 ⇒ docstring 里写明「当前不改变换算，只为自述口径与未来
   差异化保留」。

**修法**（`core/panel_schema.py`，+45 −3；`scripts/probe_gate_matrix.py` +5 −1）：
① 新增模块常量 `ROLLING_WINDOW = 20` / `ROLLING_MIN_PERIODS = 5`，并把「为什么这边是 5、
主链路那边是 15、以及两边都刻意」写进常量区注释（连「`tradable.py` 与
`probe_gate_matrix.py` 是按本口径复刻的，改这里必须同改那两处」一起写）；
② 在 `reset_index` 之后、任何滚动之前加行序守卫：`if not df["date"].is_monotonic_increasing:`
  → `print(..., file=sys.stderr)` 一行可见告警 → `df.sort_values(["code","date"], kind="stable")`。
  日期主序的 panel 天然满足 `is_monotonic_increasing` ⇒ **日常路径零成本**（实测
  `750,000` 行 `is_monotonic_increasing` **16.9 ms**，无条件 `sort_values` 则是 **85.8 ms**，
  占现函数 441 ms 的 **+19%**，所以只做条件排序）；`instrument` 主序（日期在内层）会被这条
  检查抓住。
③ 两处 `rolling(20, min_periods=5)` 换成常量引用；docstring 订正为「最短观测
  `ROLLING_MIN_PERIODS`，**这不是 `_finalize_stock_df` 的口径**（那边是 15）」并补 `asset_type` 说明。
④ `scripts/probe_gate_matrix.py` 的 `_build_frame` 有同一个病且更隐蔽：它**先滚动
  （102-104 行）、后排序（106 行）**，而 docstring 第 15 行写着「公式与
  `core.panel_schema.alpha_panel_to_engine_frame` 逐字一致」⇒ 探针复现不出引擎读数时
  会先怀疑引擎。改成排序在滚动之前，并顺手修掉一个连带陷阱：`is_st` 原本是**在重排之后**
  按下标贴 numpy 数组，重排一旦前移就会整列错位 ⇒ 先把 `is_st` 并进 `out` 再排序。

**回归** `tests/test_panel_schema_row_order.py`（**8 项全绿**）：打乱行序 `am20`/`turn20`/`close`
逐格相同（`assert_series_equal`）；`instrument` 主序同样相同；乱序输入必须在 stderr 出声
（含「缺陷 JT」字样）而有序输入**一个字都不许有**；与 `tradable._am20_yuan_wide` 在乱序输入上
`rtol=1e-12` 逐格相等；口径常量 `(20,5)` 且首个非 NaN 行号 `== ROLLING_MIN_PERIODS-1`、
非 NaN 计数 `== 20-5+1`；docstring 不许再出现「同 min_periods」；源码结构锁（函数体必须引用
两个常量、不许出现字面量 `rolling(20` / `min_periods=5)`）。
相关组（`test_panel_schema` / `test_engine_industry_map` / `test_pred_code_norm` /
`test_engine_gate_buffer_band` / `test_engine_st_mask` / `test_engine_corporate_actions`）
**67 项全绿**；`test_stock_daily_wide_units` 3 项仍红，原因是 worktree 内缺
`CNEquity/configs/cnequity.quant_dataset.toml`（既有环境失败，与本轮无关，`FileNotFoundError`
在 `cnequity/config/loader.py:265`）。`py_compile` 通过。

**未改**：`ROLLING_MIN_PERIODS` 的取值本身（5 与 15 都是刻意的，只订正文档）、
`core/data/panel.py` 与 `core/fetcher/kline.py` 的 15、`tradable._am20_yuan_wide` 的宽表实现
（它本来就与行序无关，现在才真正同口径）、`asset_type` 参数（保留签名）、
`validate_alpha_panel` 的校验范围（**故意**不在校验里加单调性要求：加了会让四个现役调用方
在没排序时直接抛错，而静默重排 + 一行告警是更合适的落点）。

**纪律 454**：**依赖行序的滚动必须自己保证行序**。`groupby(...).transform(rolling)` 的语义
是「按 DataFrame 现有行的顺序开窗」，不是「按日期开窗」；上游「通常会排序」不构成保证，
而这类错误的形状是「数值看着像对的、只是差了百分之几」——没有断言、没有告警，只有跨实现
对账时才露头。判据：把这个函数的输入 `sample(frac=1.0)` 重跑一遍，输出必须逐格相同。
**纪律 455**：**「与 X 同口径」是一句可证伪的断言，必须能逐字对上**。凡在 docstring 或
注释里写下这句话，就要能指出 X 的那一行常量；指不出来就是在给下一个人埋陷——
本仓库的 `min_periods` 就有 5 和 15 两个刻意的取值，而错的那句话恰好写在
`alphaagent` 侧唯一入口上。
**纪律 456**：**重排之前要把「按位置」的赋值全部做完**。`df[col] = numpy_array` 是**按下标**
贴的，一旦在它前面插进一次 `sort_values`/`reset_index`，整列就静默错位——`probe_gate_matrix.py`
的 `is_st` 正好卡在这个位置，本轮把它挪到排序之前才躲过去。

### 1.47 `backend/routers/strategy_pool.py`：失败只回一个裸布尔，前端读不到原因 ⇒ 移除失败静默（缺陷 JU）

全模块 135 行通读 + 前端消费侧逐行核对 + numpy/pandas 标量取证
（`.temp\au_r19_npscalar.py`、`tests\test_strategy_pool_router_payload.py`）。
十个端点都在入口挡 `if not configured(): return {"ok": False, "error": "PG 未配置"}`，
这一层的错误面是对的；问题出在**动作端点**上。

**病 1（活缺陷，本轮修）：三个端点只回裸布尔。** `add` / `full_delete` 失败时都带中文
`error`（且 `add` 还把异常 `repr` 塞进去），而 `remove` / `restore` / `trash/purge` 三处
是 `return {"ok": sp.xxx(name)}` ——**失败只说「没成」，不说为什么**。前端
`static/src/views/Pool.vue:161-176` 的失败分支是
`if (r && r.ok) ok++; else err = (r && r.error) || ''`，然后 `if (err) alert('移除失败：' + err)`：
`r.error` 缺键 ⇒ `err` 是**空串** ⇒ `if (err)` 恒假 ⇒ **点了「从配置池移除」，池子没变、
页面不报错、刷新后那行还在**，与「点漏了」在界面上完全同形。这是纪律 403 家族的又一实例，
只是这次缺的不是缺测值而是**失败原因**。

**病 2（latent，同轮一并收口）：`_clean_value` 的数值清洗作用在错的对象上。**
旧实现是「`float(v)` 能过就查 `nan`/`inf`，否则原样返回」，两处漏：

- **numpy 标量原样透传**：`np.int64` / `np.int32` / `np.bool_` **不是** Python
  `int`/`bool` 的子类，`json.dumps` 会直接 `TypeError: Object of type int64 is not JSON
  serializable` ⇒ 整条响应 500。实测 `np.float64` 恰好是 `float` 子类才一直侥幸没炸。
  **现网不可达**（`full_pool()`/`pool_rows()`/`trash_rows()` 的行都带字符串列，
  `iterrows` 出来是 object dtype，取值是 Python `int`/`bool`）⇒ 记 latent，
  触发条件是「将来某一列全是数值、行 dtype 不退化成 object」。
- **`pd.NaT` 被写成字符串 `"NaT"`**：它有 `isoformat`，分支在数值检查之前
  ⇒ 缺失的 `last_run_at` 会在页面上印出 `NaT` 三个字母（「读不出来」被印成一个具体值）。
  现网同样不可达（`last_run_at` 来自 `backtest_runs.created_at`，非空）。
- 顺带：`float(v)` 对**文本**也生效，`"nan"`/`"inf"` 这类字符串单元格会被洗成 `null`。

**修法**：`_clean_value` 改成按类型分派（`bool/np.bool_` → `bool`、`int/np.integer` →
`int`、`float/np.floating` → 有限性检查后 `float`、`not (v == v)` 兜 NaT/NaN 语义的标量、
最后才 `isoformat`），**字符串一律不做数值清洗**；三个动作端点在失败时补
`error`（`不在配置池: <名>` / `回收站中不存在: <名>`），成功分支保持
`{"ok": True}` / `{"ok": True, "moved_to_trash": False}` 原形（前端只读 `ok`/`error`，
不新增键）。注意 `bool` 必须先于 `int` 判——`isinstance(True, int)` 为真，走 `int` 分支会把
`ascending: true` 洗成 `1`，前端 `ascending === true` 立刻失效。

**回归**：`tests\test_strategy_pool_router_payload.py`（**48 项**）——12 格
`_clean_value` 类型真值表（含 `np.int64/np.int32/np.uint8/np.bool_/np.float64/np.float32/True/False`
逐个 `json.dumps` 通过）、5 格非有限数值、`pd.NaT → None` / `Timestamp → isoformat`、
5 格「文本 `nan`/`inf` 保持原样」、嵌套 dict/list 递归、`_clean_df` 空输入与
真实行形状全量序列化、三端点「失败必带 `error`」+「成功不带 `error`」双向锁、
`add`/`full-delete` 原因形状不变、五个端点 `PG 未配置` 形状不变、两条源码结构锁
（不许再出现 `return {"ok": sp.` 与旧 `np.isnan(f) or np.isinf(f)` 写法）。
相关组 `test_strategy_pool_router_payload + test_strategy_types + test_request_finite_guard`
**83 passed**；`backend.main` 导入通过（路由注册无环）。

**未改 / 记录在案**：`static/src/store/index.js:145-147` 的
`this.pool[p] = r.items || []` **把 `ok` / `error` 整个丢掉** —— PG 未配置时后端明明回了
`{"ok": false, "error": "PG 未配置", "items": []}`，页面却只是**显示空池**，
与「真的一策略都没有」同形（同族：README 里记的「读不出来 ≠ 没有」）。修它要动前端
bundle（构建必须走独立 worktree），本轮只记录，等下次因别的原因动前端时一起做。
另：同类「JSON 安全化」在 backend 有 6 份副本（`routers/stock.py:16`、
`qweave_runner.py:72`、`composite_factor_service.py:186`、`ic_significance_view.py:65`、
`stacking_ops_service.py:406/424`、`strategy_pool.py:36`），只是重复、不构成数值错误，
本轮不合并。

**纪律 457**：**失败原因不是可选的装饰**——动作端点回 `{"ok": bool}` 时，前端
`r.error || ''` 那条链会把「失败」与「没点到」折叠成同一屏；判据是「把 `ok` 改成 `false`，
页面上有没有任何一处文字跟着变」。
**纪律 458**：**JSON 清洗必须按类型分派，不许先 `float()` 再看值**——`float()` 对
numpy 标量、`NaT`、数字形态的字符串都"成功"，于是三类完全不同的东西走进同一条分支；
分派顺序还必须 `bool` 在 `int` 之前（`True` 是 `int` 的子类，顺序写错就把布尔洗成 1）。

### 1.48 AlphaAgent 因子驱动的模拟盘账户：建户 500、`_accounts` 幽灵属性、因子库从未落盘（缺陷 JV）

三条链路逐层取证：`core/paper/account.py` 建户校验 + 落盘、`backend/routers/paper.py`
的 alpha 分支、`core/paper/rebalance.py` 的因子回放出口，配合修前/修后探针
（`.temp\au_r20_alpha.py` / `.temp\au_r20_alpha_after.py`）与新回归
`tests\test_paper_alpha_account.py`（**13 项**）。

**病 1（活缺陷，堵死整条功能）：后加的白名单打死了先有的分支。**
`POST /api/paper/accounts` 的 alpha 分支是 `a350e8c3`（2026-08-25）加的，它给
`create_account` 穿了一个 `alpha_library=` 关键字；而 `create_account` 的形参表
（修前 13 个）里**从来没有这个参数**。白名单 `if strategy_type not in ("factor","event")`
是 `9c3fe758`（2026-08-31）**后加**的 ⇒ 前端 `Paper.vue:18-20/:283-286` 选完
AlphaAgent 因子点「建户」，必然依次撞两枪：
①`ValueError: strategy_type 仅支持 factor/event`；②即便放行，
`TypeError: create_account() got an unexpected keyword argument 'alpha_library'`。
而 `account_create` 只 `except ValueError` / `except OSError`
⇒ **FastAPI 500**，前端拿到的是「服务器错误」，看不出是校验问题。实测栈到
`backend/routers/paper.py:331`。
**校验的通过集合与被校验对象的实际取值域没有做过差集**——这是纪律家族里最贵的一种：
新写的守卫把**既有**合法输入判成非法，且因为报错发生在最外层，现场读起来像「功能没做」。

**病 2（活缺陷，写入即崩）：`paper_core._accounts` 与 `_override_factor` 都是幽灵。**
alpha 账户的运行参数（DSL 求值出来的 date×code 因子矩阵）修前走的是**隐式旁路**：
路由层把矩阵 `melt` 成 800 天全市场面板上的一列 `_alpha_<aid>`，再把列名塞进
`paper_core._accounts[aid]["_override_factor"]`。三重死因叠加：

- `_accounts` 这个模块属性**全仓只有这一处引用、没有任何定义** ⇒ 写入当场
  `AttributeError` ⇒ 500（与病 1 的表现完全同形，容易误诊成同一个 bug）；
- `_override_factor` **全仓没有任何读点** —— `_run_one_factor` 硬编码
  `factor=acc["factor"]`，而 `acc["factor"]` 存的是**因子库 id**（`fid_x`），
  引擎拿它当内置因子名去查，`factor_matrix.py:140-150` 直接
  `ValueError(missing_factor_message)`。即便 `_accounts` 存在，这一枪也躲不过；
- `run_paper_trade` 每次都重新 `list_accounts()`（`rebalance.py:43`）
  ⇒ 路由侧改的那个字典对它**完全不可见**，跨模块改内存态这条路本来就不通。

顺带一条性能账：`melt` 那条路把 `codes_map`/`all_codes`/`panel` 放在 for 里
**每个账户重拉一遍**同一份面板（N 个 alpha 账户 = N 次全市场面板加载），
只为了给每个账户各造一列。

**病 3（活缺陷，静默取错数）：`alpha_library` 从未落盘。**
候选库与正式库是**两个分开的库**，同名因子 id 可以同时存在。`alpha_library` 既不在
`create_account` 的 INSERT 列里、也不在 JSON 回退的 acc dict 里 ⇒ 用户选 production 库
建户，运行侧 `acc.get("alpha_library") or "candidate"` **永远读回 candidate**
⇒ **静默取到同名的另一个因子**，净值与回测不可对账，且现场没有任何一处报警。
这正是纪律「`return None` 式降级必须在调用处留可见告警」的反面：`.get(k, 默认)`
把「没存」和「存的就是默认值」折叠成同一个读数。

**修法**：不新建通道，把外部分数接到引擎**既成**的 `external_scores` 通道上。
`core/engine/config.py:278` 早就有这个形参（`:304` 声明、`:417` 透传），
`prepare.py:279/684` → `factors.py:363-395 _inject_pred_factor` 会把它
`reindex(index=close.index, columns=close.columns)` 注入成 `factors["pred"]`
（`factor_matrix.py:140-150` 缺列即报错）——**列名对齐天然成立**：引擎宽表列来自
`prepare.py:58 _long_to_wide_keys` 的 `flat["code"]` 原值，而 `_eval_alpha_factor`
走 `core/score_matrix.py:62 scores_to_engine_matrix` 输出 6 位纯代码、`bt_codes` 同源
`.split(".")[0].zfill(6)`，两端口径一致（已核，不需要额外的列名归一）。

四处改动：

1. `core/paper/account.py`：新增 `ALPHA_LIBRARIES = ("candidate","production")` +
   `ALPHA_DEFAULT_LIBRARY`（建户校验与运行侧读**共用这两个常量**，可枚举取值只有一处
   真源）；`create_account` 形参表末尾加 `alpha_library: str | None = None`；
   白名单补 `"alpha"`；alpha 段校验 `factor` 必填 + `alpha_library` 归一并查白名单；
   PG INSERT 补 `freq, risk_config, alpha_library` 三列（14 占位符 + `RETURNING id`）、
   JSON 回退 acc dict 同步补 `"alpha_library"`。
2. `core/paper/storage.py`：`_ensure_columns` 加 `("alpha_library", "VARCHAR(16)")`
   ——`_acc_row` 不白名单键、`list_accounts` 是 `SELECT *`，少了这一列存量库读回来就是 `None`。
3. `core/paper/rebalance.py`：`run_paper_trade(..., alpha_scores: dict[int, pd.DataFrame] | None)`
   → 循环内 `_scores = (alpha_scores or {}).get(int(acc["id"]))` → `_run_one` → 
   `_run_one_factor(..., alpha_scores=...)`；在 `try` **之前**判定
   `strategy_type == "alpha" and alpha_scores is None` → `_failed(..., "缺少外部分数矩阵…")`
   （**必须在调引擎之前**报，否则就是拿因子库 id 当引擎因子名硬跑 = 静默取错）；
   然后 `external_scores = alpha_scores`、`factor_name = "pred" if external_scores is not None
   else acc["factor"]`，`run_backtest(factor=factor_name, external_scores=external_scores, ...)`
   其余 kwarg 一律未动。
4. `backend/routers/paper.py`：`codes_map`/`all_codes`/`panel` 提到 for 外只拉一次；
   删掉 melt + `_accounts[` 整段；for 内 `lib = acc.get("alpha_library") or "candidate"`
   + `alpha_scores[aid] = _eval_alpha_factor(fid, lib, panel, start, end)`（`except` 记
   `{"id": aid, "error": "因子求值失败: …"}`，**不 `continue`**——循环体只剩这一句）；
   for 后一次性 `run_paper_trade(..., account_ids=list(alpha_scores), alpha_scores=alpha_scores)`。

**修后形状**（`.temp\au_r20_alpha_after.py` 实测）：A 段
`create_account(strategy_type="alpha", alpha_library="production")` 建户成功
`alpha_library='production'`；B 段端点返回
`strategy_type='alpha' / alpha_library='production' / factor='fid_y'`（不再 500）；
C1 段 `run_backtest` 收到 `factor='pred'` 且 `external_scores is scores`（**同一对象**，
未复制未重采样）；C2 段缺矩阵时 `run_backtest` **一次都没被调用**、
message = `AlphaAgent 因子账户缺少外部分数矩阵（factor=fid_z）：调用方必须经
run_paper_trade(alpha_scores={账户 id: date×code 矩阵}) 传入`。

**回归**：`tests\test_paper_alpha_account.py`（**13 项**）——alpha 建户放行 +
库别经 `_json_save` 落盘 + 省缺归一 candidate、`_ensure_columns` 列声明锁、
三条校验仍在（非法 `strategy_type` / 缺 `factor` / 非法 `alpha_library`）、
`_run_one_factor` 双向（有矩阵 ⇒ `factor='pred'` + 同对象透传；无矩阵 ⇒ 引擎零调用 +
message 含「外部分数矩阵」）、普通因子账户 `factor`/`external_scores` 一字不变、
`run_paper_trade` 按 id 分派矩阵（两个 alpha 各拿自己的、第三个 factor 账户拿 `None`
——串号会在这里炸）、两条源码结构锁（`backend/routers/paper.py` 去注释后不许出现
`_accounts[` / `_override_factor` / `.melt(`，且必须出现 `alpha_scores=`）。
相关组 `test_paper* + test_strategy_pool_router_payload` **189 passed / 2 skipped**；
`backend.main` 导入通过。

**未改 / 记录在案**：
`tests\test_paper_staleness.py:203` 有一条 `return _failed(` 的**精确计数锁**（原 `== 10`），
本轮新增第 11 处失败出口（缺矩阵），已改成 `>= 11` 并在原地写明理由——这条锁守的是
「失败必须有痕迹」，不是「调用点恰好有几个」，精确计数会在每次新增失败分支时误报。
另：前端 `Paper.vue` 的 alpha 分支本来就已就绪，本轮**只记录**、不动 `static/dist`
（构建必须走独立 worktree）。

**纪律 459**：**后加的校验必须回头验一遍它踩的是不是既有分支**——判据不是「新校验看起来
对不对」，而是「把它的通过集合与被校验对象在实际调用点传入的取值域做差集，差集非空就是
打死了既有功能」。本处 alpha 分支比白名单早 6 天，白名单把自家功能判成非法，报错却发生在
最外层（500），现场读起来像「功能没做」。
**纪律 460**：**写入一个跨层传递的键之前，先确认它有定义、且有读点**——
`paper_core._accounts` 全仓只有一处引用、零处定义（AttributeError），
`_override_factor` 有写点、零读点（写了等于没写）。**「写一个没人读的键」比崩溃更坏**：
崩溃至少出声，幽灵通道会让你以为参数已经传下去了。判据：跨层参数要么进函数签名，
要么在接收侧 grep 得到读点，否则就是幽灵。
**纪律 461**：**带「来源/库别」的字段必须与实体同一条 INSERT 落盘**——读侧
`.get(k, 默认)` 会把「没存」与「存的就是默认值」折叠成同一个读数：`alpha_library`
不落盘 ⇒ 用户选 production、运行时永远读 candidate ⇒ **静默取到同名的另一个因子**，
净值不可对账且无一处报警。凡 `X.get("k") or 默认` 出现，先问「这个键历史上有没有写进去过」。

---

### 1.49 `core/paper/details.py`：四条派生列的四种守卫写法，同一份缺值四个答案（缺陷 JW）

复核路径：`core/paper/details.py` 的四个读函数 + `backend/routers/paper.py:540/:545` 两个端点，
探针 `.temp\au_r21_details.py`（修前读数）与 `.temp\au_r21_jw_after.py`（修后读数），
新回归 `tests\test_paper_details_robust.py`（**51 项**）。相关组
`pytest tests -k "paper"` = **198 passed / 2 skipped**。

**病（同一个派生量没有唯一取值器）。** 页面上的两条派生列（`amount = shares × price`、
`name = code → 产品名`）在同一个文件里有四种写法，而它们对「缺值 / NaN / 空串 / 非数字」
给出**四个不同答案**：

| 分支 | 修前写法 | 缺值时的结果 |
|---|---|---|
| `account_orders_with_names` | `if sh is not None and px is not None` | `amount=None`（正确的一支） |
| 同函数 `fills_by_order` | 只判 `shares`，不判 `price` ⇒ `float(tr["price"])` | **`TypeError`**，被 `except Exception: fills_by_order = {}` **整表清空** |
| `account_trades_with_names` | `float(r["shares"]) * float(r["price"])`，零守卫 | **`TypeError` ⇒ `/api/paper/trades` 500**；`nan` 写成 `nan`，进 JSON 成非法字面量 `NaN` |
| `account_positions` JSON 回退 | 过滤 `p.get("shares", 0)`、排序 `p["shares"]` | **`KeyError`** / `-str` 抛 `TypeError`（同函数两套取键） |

一手读数（`.temp\au_r21_details.py`，同一构造行 `shares=None, price=10.0` 喂两个读者）：
`account_trades_with_names` **抛 `TypeError`**、`account_orders_with_names` 返 `None`
⇒ **同一份数据同一个量，两个接口两个答案**，而且一个 500、一个静默留空。

第二病（更贵的那个）：`fills_by_order` 的 `except: fills_by_order = {}` 把**半成功当整体失败**
——只要成交表里有一行 `price` 为空，**所有历史订单的股数回填一起丢**，页面上表现为
「这批老订单的 amount 全空」，而日志里一个字都没有。真实可达性：
`paper_trades.shares/price` 都是 `REAL NOT NULL`（DDL 层面写不进空值），但 `paper_orders.shares`
是 `storage.py:397` ALTER 追加的**可空列**、且历史订单本就早于该列 ⇒ 这条回填链路是**唯一**
给老订单补股数的路径，它的降级没有任何可见痕迹。

第三病：`_name_map()` 把四个池塞进**一个** `try`，任一 loader 抛异常就跳最外层
`except: return {}` ⇒ ①**已经建好的名字一起丢掉**；②页面上「名字整列为空」与
「这些代码本来就没名字」完全同形；③**一行日志都没有**。worktree 里现网可得真实现场：
`.temp\au_r21_namemap.py` 实测 `load_universe`/`load_tech` 抛 `FileNotFoundError`
（`D:\Quant\quant_ui\quant_data\panel\*.csv` 不存在）、`load_etf`/`load_fund` 返 0 行
⇒ 修前 `_name_map()` 返 `{}`、`stdout` **0 行**、明细表 `name` 整列为空而无人知晓。
（**注意**：「name 全空」本身不是缺陷——主仓库那份数据在，是环境；缺陷是**降级无痕**。）

**修法。**
1. `_finite(v)`：唯一数值收口——`None` / `bool` / 不可解析 / `±inf` / `NaN` → `None`，
   `0.0` 原样返回（纪律 403）；布尔单列一条（`True` 是 `int` 子类，会静默变成 1 股）。
2. `_amount_of(shares, price, *, require_positive=False)`：唯一金额算法，订单页与成交页共用；
   任一侧缺测 → `None`（不是 `0`——缺测是「不知道」，`0` 是「真的没有」）；
   订单页额外 `require_positive=True`（被拒的 `shares=0` 行不该算出 0 元成交额）。
3. `_shares_of(pos)`：持仓股数唯一口径，过滤与排序**同一把尺子**，坏值 → `0.0`（不用 `or`）。
4. `fills_by_order` 的逐行守卫改用 `_finite`（`price` 缺测就不再抛），
   `except` 改成**保留已回填的部分** + 打一行带条数的告警：
   `订单股数回填中断：… （已回填 N 条，其余订单 amount 为空）`。
5. `_name_map()` 改**逐池 try**（股票池 / 行业池 / ETF / 场外基金各自一格），失败打
   `代码名映射缺 <池>：<异常>`、缺列打「没有 code/name」，全部为空打
   `代码名映射为空（N/4 个池加载成功但一行都没取到）⇒ 明细表 name 列整列为空`。

**修后形状（`.temp\au_r21_jw_after.py` 实测）。** 真值表 17 格：`None/True/False/""/"abc"/[1]/{…}/
nan/inf/-inf/"nan"` → `None`；`0/0.0/"0.0"→0.0`、`"1e3"→1000.0`、`np.float64→原值`。
金额 9 格对称：`(None,10)/(100,None)/(nan,10)/(100,nan)/("abc",1)` 两个读者**都回 `None`**；
`(0,10)` 成交页 `0.0`、订单页 `None`（有意分歧，见 docstring）。持仓回退喂
`{"shares":"abc"}` / 缺键 / `nan` / `"0.0"` 四种坏行：**不抛**，只剩合法的 `100` 那条。
`_name_map()` 在本 worktree 现在输出 **3 行**（股票池 + 行业池两条 `FileNotFoundError`，
外加一行「映射为空 ⇒ name 列整列为空」）——同一份环境，修前 0 行。

**记录不改（复核后确认不构成缺陷或够不着）。**
- `snapshot_calendar` 的 `str(d)[:10]` 对 dict 不抛异常，只是把垃圾显示出来 ⇒ 记**显示问题**，不改。
- `_update_account_dates` 换介质写：已复核后果仅 `last_processed_date` 读数停住
  （`account_staleness` 的 `stale` 取 `last_snapshot`），且重放是整体重写、不会重复计价
  ⇒ 降为中低，只记录。
- `_add_order` 的 `"unique" in str(exc).lower()` 幂等判据：复核后**误判可达性弱**——
  只有列名里恰好含 `unique_` 时才会把真错误当幂等放过。三条实测异常
  （`column "unique_id" does not exist` / `table paper_orders has no column named unique_flag` /
  `duplicate key value violates unique constraint`）里**前两条**确实会被误判成幂等，
  但那种 DDL 差异在本仓不会出现 ⇒ **不足以当主缺陷**，只记录不改。

**纪律 462**：**局部失败必须局部降级，降级必须可见**——把 N 个数据源塞进一个
`try: … except: return {}`，等于让「一个源坏了」与「所有源都是空的」在盘上同形，而且
**已经成功的那部分也一起丢**；判据是「关掉其中一个源，另外几个的产物还在不在、屏幕上有没有一句话」。
**纪律 463**：**同一个派生量只许有一个取值器**——兄弟分支各写一套守卫（哪怕其中一套是对的）
等于没有守卫；判据是「把同一个缺值喂进去，所有分支必须回同一个答案」，做不到就说明守卫
散落在业务分支里，该收口成一个函数。

### 1.50 `core/sqldb.py` + `core/paper/storage.py`：模拟盘落库每条语句一个新连接，一次重放白花 11 秒（缺陷 JX）

**病症**：`core/paper/storage.py::_ex` / `_ex_id` 是模拟盘所有写操作的唯一出口
（`_add_order` / `_add_trade` / `_set_position` / `_add_snapshot` / `_add_event` /
`_update_account_dates` 全走它），修前**每条语句**都 `with pg.get_conn() as conn, conn.cursor() as cur`
——而 `pg.get_conn()` 每次 new 一个 `_ConnWrapper`、`__exit__` 立刻 `close()`，
`_connect()` 里还要重跑三条 PRAGMA（WAL / `busy_timeout=5000` / `synchronous=NORMAL`）。
一次 748 天重放要落 7~9 百条估值 + 上千条订单/成交/持仓/事件 ⇒ **≈2800 次「建连接 + 关连接」**。

**一手实测**（`.temp/au_r22_conn.py`，同 pragma 的临时库，N=2000 条 INSERT）：

| 写法 | 总耗时 | 每条 |
|---|---|---|
| 每条语句一次连接（修前） | 7444.8 ms | **3.722 ms** |
| 单连接、不显式事务 | 58.8 ms | 0.029 ms（126.6×） |
| 单连接 + 单事务（修后） | 6.8 ms | 0.003 ms（1088×） |

⇒ 纯连接开销 ≈ **10 秒/账户**，与 SQL 复杂度无关（同一条 INSERT 换个包装快 3 个数量级）。

**修法**（只改「怎么开连接」，一条 SQL 的语义都没动）：
- `core/sqldb.py` 新增 `transaction()` 上下文管理器：`_connect()` + `BEGIN` → yield 游标 →
  异常 `ROLLBACK`（吞 `sqlite3.Error`）后原样 `raise` / 正常 `COMMIT` / `finally close()`。
- `core/paper/storage.py` 新增 `batch_writes(label="落库")`：线程级 `threading.local()` 持有批游标，
  **嵌套调用直接复用最外层事务**；异常时 `print(f"[paper] {label}事务回滚（整段未提交，无半成品状态）：…")`
  再 re-throw（纪律 464）。
- `_ex` / `_ex_id` 开头检测线程内批游标：命中就 `cur.execute`（`_ex_id` 再 `cur.fetchone()`），
  否则保持原逐条连接行为 ⇒ **批外语义零变化**，批内才合并。
- 两条重放路径（事件腿 `:338`、因子腿 `:608`）各自把「清空 → 重放 → 估值 → 持仓 → 记事件 →
  推进日期」整段包一层。

**修后实测**（`.temp/au_r22_after.py`，走**真实** storage/details 函数而非裸 SQL，
2000 条估值 + 2000 条订单）：**16001.6 ms → 19.6 ms（818×）**、4.000 → 0.005 ms/条 ⇒
一次 748 天重放**省 ≈11.2 秒/账户**。

**边界（刻意留下）**：批内**只允许写**。`_q` 仍另开连接，因此**读不到本批未提交的行**——
重放段本身不读自己刚写的东西（已用 AST 结构锁钉住：每个 `with batch_writes(...)` 块内必含
`_add_snapshot`、必不含 `_q`）。想放宽这条边界就必须先证明某段读的是本批写入，否则会出现
「有的分支看得见、有的看不见」的半提交视图。

**顺带的正确性收益**：一段落库现在**要么全落、要么全不落**。修前「前 800 条估值写进去、
第 801 条抛错」会留下半成品账户状态（估值序列缺尾、持仓与快照不同步），下一次重放再叠加一遍。
异常仍被 `run_paper_trade :75-83` 的按账户 `try/except` 兜住并落失败事件（缺陷 OU），
不中断整批账户。

回归 `tests/test_paper_write_batch.py`（7 项：批内 N 条只开 1 个连接 / 批外仍每条一次（对照组）/
提交后另一连接可见 / 中途抛错行数归 0 且回滚可见 / 嵌套复用最外层 / `_ex_id` 批内自增 id /
两条重放路径的结构锁），`pytest -k paper` **205 passed / 2 skipped**。

**纪律 464**：**批量事务的回滚必须打印**——事务比逐条提交多出一个新的失败形态（整段作废），
而 `except: return {}` 式的静默会让「什么都没写」与「本来就该是空的」同形；判据是
「故意在批中间抛一次，屏幕上有几句话」。
**纪律 465**：**性能修复要先量「连接数」再谈 SQL**——写路径慢先数 `get_conn()` 调了几次
（`n_statement × 建连成本`），不要一上来优化语句本身；本例把 4000 条语句的连接成本从 16.0 s
压到 0.02 s，SQL 一个字没改。

---

## 2. 待修（按严重度）

> §1.3 / §1.4 已收掉原清单里的三条高危与两条中高（事件模块路径、`train_id`、
> 全量加载 single-flight、截断 `tool_calls`、`append_factor` 无锁），§1.6 收掉
> submit 每次重开因子库，§1.7 收掉冗余过滤前视，§1.8 收掉一字板判据（并证伪
> `max_swaps` 少仓），§1.9 收掉 DSR 冒名，§1.10 收掉明细写失败改道，§1.11 收掉原
> `[低]` 打包（退出码 / 硬编码路径 / 分片复用校验 / AGENTS.md 漂移）。剩下的两条：
> `[高]` 只报告（他人在途文件）；`[中]` 已实测量级（<0.1pp）并给出「不改」的依据，
> 不是未查。

### ~~[高] `core/paper/rebalance.py` 模拟盘持仓由成交回放累加，不施除权股数缩放~~ 已修（缺陷 ER，`9b088686`）→ 见 §3 复核表

> **状态订正（2026-12-13）**：本条原记「只报告，未动」，**已过期**。缺陷 ER 已落地并带回归，
> 复核记录在 `docs/alphaagent_effect_diagnosis_20261203.md` §70.69，本文档此前只漏了收口。
>
> 修法即原记的最小修复第二种：不自己维护 ratio 账，直接**消费引擎 `positions_history[-1]` 作股数真源**
> （`_align_shares_with_engine`，`core/paper/rebalance.py:168-207`），`avg_cost` 按同一 `factor`
> 反缩放保持「持股总成本」不变，`|factor-1| ≤ 1e-9` 时不动、不动不告警，动了几只就打一行
> `[paper] 持仓股数按引擎对齐 N 只（企业行为缩放，缺陷 ER）`。
>
> **本轮复核（两条落库路径都覆盖，非抽查）**：`_replay_event_positions` 的调用点全仓只有两处——
> 事件策略 `:342→:343` 与因子策略 `:608→:609`，**两处都紧跟 `_align_shares_with_engine`**；
> `_replay_event_positions` 无第三条调用点（`core/paper/*.py` + `backend/routers/paper.py` 全扫）。
> 回归 `tests/test_paper_position_shares.py`（`_align` 直测 10 转 10 加倍、`avg_cost` 反缩放、
> 无企业行为不动不告警、引擎缺该代码/股数为 0 不动）。

### [中] `core/risk_model.py` / `core/engine/simulate.py` 预算分子分母不同日 —— **已量化，量级不足，暂不改**

`pv` 用信号日收盘、成交用执行日开盘 ⇒ 买到的名义金额是 `pv·pct`，而实际成交后权重是
`pct·(open/close_{t-1})`，即偏差 ≈ `pct × 隔夜 gap`；同时 `sell_down_to_target` 的
「减到目标」与换手读数用的是同一套价，两处**同向**偏。最小修复是用开盘价重算 `pv_open`。

实测量级（2024-07-01~2024-12-31、125 个交易日、`keep_columns=("open","close","amount")`
命中 6 年全量缓存；`gap = open_t/close_{t-1}-1`，剔停牌与 `|gap|>11%`）：

| 样本 | n | mean | median | sd | p05 | p95 | \|gap\|>2% 占比 |
|---|---|---|---|---|---|---|---|
| 全池 | 622,874 | +0.0135% | +0.0000% | 1.573% | −1.72% | +2.03% | 8.94% |
| 流动性前 10% | 62,140 | −0.0471% | −0.1316% | 2.446% | −3.47% | +4.23% | 21.76% |

逐日**截面均值**序列（＝等权组合自身的隔夜 gap，也是 pv 的系统项）：全池 mean
**+0.043%/日（sd 1.08%）**、前 10% **−0.021%/日（sd 1.19%）** ⇒ 系统项在 125 天里
等价于 ±1%/日量级的随机数、长期均值贴 0；逐日**名间 sd** 中位 1.174% ⇒ 10 名等权组合的
离散项 ≈ `sd/√10` ≈ **0.37%**。

⇒ 单个目标权重（10% 档）的偏差量级 ≈ `10% × 1.6%` ≈ **0.16pp**，组合层（去均值后）
≤ 0.1pp；按单边换手 0.19/日折算，对成交额与成本的影响在 **10⁻³pp** 量级——比
8~11%/年的成本、比 `no_trade_band` 一档的效应（+5.9pp）小三个数量级以上，且
**pv 每天从实时估值重算，偏差不累积**。
**结论：不改**。理由不是「改不动」，而是改了要重标净值口径（§70.53 四窗基线整表作废、
全部存量读数标旧口径），换来的 <0.1pp 效应在噪声里（同口径 |z|<2 全是判不动）；
若将来确要做，按 §70.44/§70.52 的方式**只改预算基准那一行、A/B 四窗 + 差值序列 HAC**，
并显式标「新口径」，不换算旧数字。复现脚本 `.temp/probe_pv_open.py`（单次加载、只取 3 列、
自带缓存命中守卫，未命中即退出不重建）。

### ~~[低] 硬编码用户路径 / 退出码不区分失败 / 分片复用不校验 / 文档漂移~~ 已修 → §1.11

---

## 3. 已复核为「main 上已修」，不要再报

| 子 agent 旧分支结论 | main 实际状态 |
|---|---|
| `core/risk_model.py` `_standardize` 标准差又除样本数（critical） | 已是 `sd = np.sqrt(np.divide(sq, np.maximum(cnt-1,1.0)))`，**已修** |
| `core/engine/prepare.py` 基准 `o2o` 漏 `(1+r)`（critical） | 已是 `o2o = (1.0+o2o)*corp_ratio_mat - 1.0`，**已修**（且 `c2c` 同改） |
| `resolution.py` σ 仍由「几何年化 ÷ 算术夏普」反解（高） | 已有 `excess_sigma_ann(nav, bench)` + `resolution_stats(sigma_ann=...)`，**已修**（§70.57 落地） |
| `dsl/core/ast.py` 变量回溯死循环 | 已修（`c9318a6`）；但 `_prefilter.py` 副本未跟 ⇒ 本轮补（§1.2） |
| `core/paper/rebalance.py` 模拟盘持仓不施除权股数缩放（高，原 §2 待修） | 已修 `9b088686`（缺陷 ER / §70.69）：`_align_shares_with_engine` 用引擎 `positions_history[-1]` 作股数真源，两条落库路径都调用；回归 `tests/test_paper_position_shares.py`，**§2 那条已过期** |

---

## 4. 性能热点（按收益排序；本轮结项 ①③）

1. ~~**模拟盘每次执行全量重跑回测（O(N²)）** — 日频回放 N 天跑 N 次 `run_backtest`~~
   — **本条已过期（round 22 静态定案，代码里不存在 O(N²)）**：`core/paper/rebalance.py`
   全文只有两处 `run_backtest` 调用——事件腿 `:342-347`、因子腿 `:483`，都是**一次跑完整区间**
   （`res = run_backtest(panel=..., start=start_date, end=exec_ts...)`）；`run_paper_trade :28`
   的循环在**账户维度**（`for acc in accounts`，`:69`），两个 `for i, dt in enumerate(dates_out)`
   （`:360`/`:641`）是**读引擎结果落库**（`_add_snapshot`），不再触发引擎。原文「748 天 × 1~3s
   ≈ 12~37 分钟纯重复计算」没有代码依据；真实的重复成本是**面板载入**（每账户一次，走
   `load_data` 的 single-flight + LRU，§1.3 已修）与**落库连接开销**（第 3 项，本轮已修）。
2. ~~`FactorZoo.open` 每次 submit 重建~~ — **本轮已修（§1.6）**：`open_cached` 按文件戳复用，
   实测 1241ms → 0.37ms；`backend/services/factor_repository.py` 同轮改为共用该缓存。
3. ~~**逐行写库 / JSON 全量重写** — 每次新建 sqlite 连接（autocommit）~~ — **本轮已修（缺陷 JX）**：
   `_ex` / `_ex_id` 修前每条语句都 `pg.get_conn()` = 新连接 + 三条 PRAGMA。实测（`.temp/au_r22_conn.py`，
   本机 WAL / `synchronous=NORMAL`，2000 条 INSERT）：每条一次连接 **3.722 ms/条**、单连接不显式事务
   **0.029 ms（126.6×）**、单连接 + 单事务 **0.003 ms（1088×）**。走**真实 storage/details 函数**的
   复测（`.temp/au_r22_after.py`，2000 条估值 + 2000 条订单）：**16001.6 ms → 19.6 ms（818×）**、
   4.000 → 0.005 ms/条 ⇒ 一次 748 天重放（≈2800 条语句）**省 11.2 秒/账户**。修法：`core/sqldb.py`
   新增 `transaction()`（一个连接 + BEGIN/COMMIT/ROLLBACK，异常原样抛出），`core/paper/storage.py`
   新增 `batch_writes(label)`（线程级复用、嵌套共用最外层事务、回滚**可见打印**后 re-throw）；
   `_ex` / `_ex_id` 检测到线程内批连接就复用、否则保持原行为；两条重放路径的「清空 → 重放 → 估值 →
   持仓 → 记事件 → 推进日期」整段各包一层（`:338`/`:608`）。**批内只允许写**（读仍走 `_q` 另开
   连接，读不到本批未提交行）——重放段本身不读自己刚写的东西，已由结构锁钉住。语义副作用是好的
   那一侧：一段落库要么全落、要么全不落，不再出现「前 800 条估值写进去、第 801 条抛错」的半成品
   （异常照旧被 `run_paper_trade :75-83` 的按账户隔离兜住并落失败事件）。回归
   `tests/test_paper_write_batch.py`（7 项），`-k paper` 组 **205 passed / 2 skipped**。
4. ~~`load_data` 无 single-flight~~ — **本轮已修（§1.3）**：per-key 锁 + double-check + LRU 缓存。
5. **`core/paper/rebalance.py::_last_close` 逐持仓全 panel 布尔扫描** — 10 持仓 × 80 万行/账户/交易日。
   改法：`groupby("code")["close"].last()` 建一次 map。
6. ~~`core/engine/prepare.py` 8 列各做一次 `pivot()`~~ — **本轮已修（§1.13）**：`_pivot_columns`
   一次 `DataFrame.unstack` 替掉 8 次 `Series.unstack`，真实面板实测 **0.265s → 0.093s（2.85×）**、
   逐位相同。**§1.16 再往下走一步**：`unstack` 本身连同它的 `duplicated`/`sort_values`/`set_index`
   前置全删，改纯 numpy 散射，`_pivot_columns` **68.4ms → 30.9ms**、`prepare` 整段 **288→189ms**。
   **顺带订正这条的旧判断**：pivot 整段在真实面板上只占 **0.27s**，不是「回测主要耗时」。
   **§1.17–§1.20 再往下走三步**（selection 位次 / limit 纯 numpy / 入口筛选 / keys 建表），
   `run_backtest` 从 **353~359ms 降到 230~233ms（1.54×）**、`prepare` **189 → 120ms**，
   四次 A/B 全部 `nav max|diff| = 0.0`；此刻 `prepare` 仍占壁钟 **52.8%**，其中
   `_pivot_columns` 24.3ms 是最大单块。
   **§1.22 把「`_simulate` 占 32%」这条定性订正了一次**：profile 复测 `_simulate` 逐日循环
   cum 只有 **85ms**、`build_targets` 81 天合计 **37ms**（≈6.4ms 净自耗），真正可砍的大头在
   收尾段的 `_finalize_result`（`weight_history` 的 O(T×K) Python 循环，一笔 −93ms）。
   此后壁钟已无单块 >35ms，六个提交累计 **1.67×（−40%）**，明细见 §1.23。
   **§1.24 收掉最后一块单列 >25ms 的**：`_pivot_columns` 的列集裁决权从「每列各自 dropna
   + 调用方六次 `reindex`」收成「锚列一次裁决」，`run_backtest` 配对读数 **−17~21ms（1.11×）**，
   七笔全部 nav/`metrics`/`weight_history` 逐位相同。
   **§1.14 的 profile 把「大头在哪」彻底钉住**：3.03s 里 **1.61s（54%）** 是
   `factors.py::build_factor_frames` 在被丢弃的技术因子帧上做宽表 rolling，`simulate` 的逐日循环
   与阶段 1 准备都不在前两位 ⇒ 此前「大头在 simulate」的定性作废（该结论只在技术因子单因子
   回测里成立，因为那时因子帧是产品不是废料）。
11. ~~`factor_matrix` 无条件构建全部技术因子帧~~ — **本轮已修（§1.14）**：`factor="pred"` +
   外部分数时懒构建，`run_backtest` **1.841s → 0.847s（2.17×）**，nav 逐位相同。
   这个方向的剩余空间在 `simulate` 逐日循环（§4 第 1/5 项）与 rolling 本身的算法（宽表
   `rolling.mean` 走 `_apply_columnwise` 逐列 Python 循环，可换一次性 `numpy` 滑窗累加，
   仅对仍需要因子帧的技术因子单因子链路有意义）。
7. **`dsl/eval.py` 辅频按全宽 232 列 groupby + 每列一次 `merge_asof`** —1w 首建 ~127s。
8. **`stacking/model.py::ridge_fill` 在折内循环对 8M×56 全矩阵 `isfinite`+`where`** — 折间不变，
   提到循环外；`cumulative_subset_curve` 每 k×kind 全程重训（K=56×2 = 112 次）。
9. **`GET /api/alphaagent/factors` 全库无分页** — **已量化，判定暂不改**：`candidate` 库
   响应实测 **4.64MB / 28~31ms**（`registry` 1.90MB + `factors` 2.75MB，两者字段大量重叠），
   `production` 2 条 → 71KB、`removed` 16 条 → 470KB。前端只在**手动导出**（导出全部 JSON、
   复制单条 registry）里读 `registry`，表格渲染完全不碰它 ⇒ 真瓶颈是「4.6MB 全量过网 + 解析」，
   不是耗时。要真降需 `?include_registry=false` + 前端懒取 registry，而前端改动必须走
   独立 worktree 构建 `static/dist`（见 `AGENTS.md` 共享工作区纪律），改一次的成本 > 28ms 的收益
   ⇒ 记录在案，等下次因别的原因动前端时一起做。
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
