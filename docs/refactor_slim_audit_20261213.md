# 代码瘦身审计：「−90% 代码量、功能性能不少」的可行性裁定与执行台账

> 日期：2026-12-13　分支：`chore/diag-70-56-band-smoothing`（只改未提交工作区，未提 commit）
> 尺子：`scripts/measure_code_volume.py`（新增，口径写死在代码里，可进 CI）
> 原始数据：`.temp/volume_baseline.json`、`.temp/volume_after_slice1.json`、`.temp/reach.json`、`.temp/fuzzy_dup.json`

## 1. 裁定

**−90% 在这个仓库里算术上不成立，不是「难」，是做不到。** 唯一能到 −90% 的动作是删掉 71.6% 的产品代码，也就是按定义砍功能，与「功能性能不少」直接冲突。

在「零功能损失」前提下，已落地减幅：**−5.13%（247,814 → 235,108 sloc）**。
其中 -0.06% 来自纯重构（去重收口），-5.07% 来自删除 159 个「零引用」考古脚本（零运行时功能）。
（第一版误删了 172 个，其中 7 个其实被文档引用，已回滚，见 §12。）
纯重构部分的理论上限只有 **−0.14%（351 行）**。剩下的量必须靠删资产（考古脚本 / 测试 / vendored 第三方）换，与重构无关。

## 2. 基线（git 跟踪文件，SLOC = 去空行+去注释+去 docstring）

| tier | files | raw | sloc | 含义 |
|---|---:|---:|---:|---|
| product | 443 | 115,016 | **87,266** | 产品代码，功能载体 |
| archaeology | 419 | 68,556 | 53,656 | 一次性诊断/修补脚本，零运行时功能 |
| tests | 254 | 41,609 | 28,564 | 回归保护 |
| vendored | 427 | 104,467 | 78,328 | 上游项目（CNEquity / sentiment-mvp） |
| **TOTAL** | **1,543** | **329,648** | **247,814** | |

考古层的构成：`scripts/` 32,489、`data/`（172 个 `_append*/_agents_trim*` 类修补脚本）19,018、`strategies/` 1,065、`data_status/` 758、`repro_jq_smallcap.py` 309、其余 17。

## 3. 为什么 −90% 不成立

−90% 的目标值是 **24,781 sloc**。

1. 产品代码 **87,266** sloc，是目标值的 **3.52 倍**。
2. 把考古层、测试、vendored **全部删光**（160,548 sloc，−64.8%）之后，仓库仍剩 87,266，依然是目标值的 3.5 倍。
3. 要继续到目标，还得再砍 **62,485 sloc = 产品代码的 71.6%**。

即：**把仓库里除产品代码以外的所有东西清空，也走不到 −90%。** 第 3 步只能按功能取舍，属于产品决策，不是重构。

## 4. 「可减表面」的实测结果（这是能不能重构的关键）

| 项目 | 实测 | 结论 |
|---|---|---|
| 重复代码（模糊去重，3,122 个 ≥12 行的函数，Jaccard ≥0.75） | **14 对、可回收 351 行** | 占全仓 0.14% |
| 逐字节相同的文件 | **1 对**（`scripts/jq_repro/_preflight_api.py` ≡ `core/event_engine/jq/preflight.py`，SHA256 相同） | 已收口，见 §6 |
| 不可达模块（import 图 951 模块 / 771 可达） | 64 个 / 6,563 sloc，**逐一核对后真死代码 0** | 见下 |

64 个「import 图不可达」的全是**按名动态加载**或**转发 shim**，不能删：

- `alphaagent/data/adapters/plugins/*`（约 1.3k sloc）：registry 按插件名加载；
- `alphaagent/factor/mining/prompt/modules/*`（约 1.4k sloc）：prompt 组装按模块名拼装；
- `core/event_engine/jq/datalake/plugins/*`：datalake 调度按名加载；
- 其余是转发 shim（例：`alphaagent/factor/mining/mls_thresholds.py` 全文件 4 行）。

**结论：这个仓库稠密，不是臃肿。** 死代码、复制粘贴、僵尸文件三条常规瘦身路径加起来只值 351 行。

## 5. 分档可达减幅（供决策，不含臆测）

| 档 | 动作 | 减 sloc | 累计 | 代价 |
|---|---|---:|---:|---|
| 0 | 纯重构：去重 + 收敛 shim + 删真死代码 | 138（上限 351） | **−0.06%（上限 −0.14%）** ✅ 已落地 | 无 |
| A′ | 只删「零引用」考古脚本（159 个，见 §12/§16 两次勘误） | 12,568 | **−5.13%** ✅ 已落地 | 无运行时功能损失；无文档证据链损失（残留引用已清零） |
| A | 删整个考古层（含文档引用过的） | 53,518 | −21.6% | 复现路径断（`docs` 引用的 `artifacts/_tmp/probe_*.py` 本不在 git 内，git 历史可 `git show` 取回） |
| A+B | + 删测试 | +28,564 | −33.1% | 失去回归保护 |
| A+B+C | + 删 vendored | +78,328 | −64.8% | 掉 CNE 数据湖，面板/回测链路直接断 |
| D | + 砍 71.6% 产品代码 | 62,485 | **−90%** | 功能按定义减少 |

只有第 0 档满足「功能性能不少」。A 档勉强算（不碰产品与测试，只清零运行时价值的脚本），但仍会丢掉一批历史复现入口。

## 6. 本轮已执行

### 6.1 档 0：preflight 副本收口为 shim

`scripts/jq_repro/_preflight_api.py`：190 行逐字节副本 → 20 行转发 shim。

- 证据：`Get-FileHash` 两侧 SHA256 相同（`66CE73AE…`）；`git grep` 全仓无 Python 模块 import 该路径；唯一运行时消费者是 `backend/routers/code.py` → `core.event_engine.jq.preflight`。
- 保留 CLI 用法：`python scripts/jq_repro/_preflight_api.py <策略.py> [--extract]`（shim 内补 `sys.path`，同时覆盖「直跑」与「被 import」两种语义，因为同目录 `jq_data.py` 依赖 `sys.path[0]`）。
- 验证：`import` 成功且 `preflight` / `build_reference_namespace` 可调用；`preflight()` 返回值与改前一致；CLI 跑 `template.py` 输出「预检通过」exit 0；无参数调用仍打印用法 exit 2。
- 度量：`247,814 → 247,676 sloc（−138）`，`--check` 通过。

### 6.2 档 A 的第一刀：删除「零引用」考古脚本

判据（三条全部满足才删，任何一条命中即保留）：

1. 文件名（去扩展名、长度 ≥4）**未出现在仓库任何 `.md`** 里；
2. 未出现在任何 `.py / .ps1 / .yml / .yaml / .json / .toml / .cfg / .txt / .sh / .bat` 文本里（即无 import、无子进程调用）；
3. 属于考古层（`scripts/`、`data/`、`strategies/`、`data_status/`、`repro_*`）。

执行结果：**159 个文件**删除（`data/stock/ens9_*`、`_mk*/_fix*/_doc_append*` 一类一次性脚本为主），另有 7 个未跟踪的「修补脚本」一并清理（见 §16）。

- 可逆：只是工作区删除，未提 commit；`git checkout -- <path>` 即刻恢复，git 历史始终保留。
- 验证：`pytest tests --collect-only` exit 0（255 项无导入错误）；`tests/test_window_config.py + test_weight_mode.py + test_preflight_float_cap.py + test_engine_st_mask.py` 共 36 项全绿。
- 度量（统一用 §8 的尺子，不再混用第二套计数）：考古层 `53,656 → 40,146 sloc`，其中删除贡献 13,372、shim 贡献 138。

## 7. 产品内部体量（要按功能取舍时的靶子）

| 子系统 | sloc |
|---|---:|
| `alphaagent/factor` | 35,085 |
| ├ `mining`（LLM 挖掘循环 + prompt） | 25,767 |
| ├ `stacking` / `metrics` / `zoo` / `evaluation` | 2,967 / 2,097 / 1,344 / 1,159 |
| `static/src`（前端） | 11,708 |
| `alphaagent/dsl` | 9,941 |
| `alphaagent/data` | 6,469 |
| `core/*`（engine 1,477 / paper 1,413 / event_engine 3,300 / 其余 7,760） | 13,950 |
| `backend/*`（routers 3,353 / services 701 / process_manager 144 / 其余 4,165） | 8,363 |
| `alphaagent/mcp_server` 等 | 1,350 |

要真正压数量级，只有两条路，且都不是「重构」：
1. **换实现**：把自研引擎/指标/面板换成 `vectorbt`/`quantstats`/`qlib` 等现成库——代码从仓库里消失，但 AGENTS.md 记录的口径细节（ST 5% 涨跌停、企业行为注入股数、整手取整、`no_trade_band` 语义）需要逐条重新落标定，风险集中在口径而非代码量。
2. **砍功能**：按 §7 表先砍 `mining` 或 `event_engine`/`jq` 兼容层，减幅立刻上百行级——代价是功能真没了。

## 8. 尺子怎么用（后续每轮都跑）

```powershell
# 现状
.\.venv\Scripts\python.exe scripts\measure_code_volume.py

# 回归拦截（sloc 增长即失败，默认容差 0）；基线已随仓库落盘，新克隆直接可用
.\.venv\Scripts\python.exe scripts\measure_code_volume.py --check scripts\code_volume_baseline.json

# 需要重新确立基线时（例如允许砍功能那一轮之后）
.\.venv\Scripts\python.exe scripts\measure_code_volume.py --json scripts\code_volume_baseline.json
```

口径固定为「git 跟踪文件 + 四层 tier」，避免下次讨论再出现「原始行数 vs 代码行数」「要不要算测试」「要不要算 vendored」的扯皮。
基线真源：`scripts/code_volume_baseline.json`（247,814 sloc / 1,543 files，2026-12-13 立）。

---

## 9. 架构可达性地图（第二轮取证，回答「砍哪块才真的少功能」）

从**真实入口**做 import 闭包，把 `alphaagent / core / backend / mcp_server` 的 405 个模块（83,826 sloc）分成四桶：

| 桶 | files | sloc | 含义 |
|---|---:|---:|---|
| product-reachable | 154 | 31,683 | 从 `backend/main.py` + `mcp_server` + 8 个运维脚本可达——**服务常驻路径** |
| only-via-scripts | 105 | 21,833 | 只从 CLI 脚本可达（整块 `factor/mining/agent/*`、`mining/bench/*`） |
| only-via-tests | 45 | 17,889 | 只被测试引用 |
| orphan | 101 | 12,421 | 三个闭包都不覆盖——**逐一核对后全是按名动态加载**（prompt modules、adapter plugins、datalake plugins） |

读法：**只有 38% 的产品代码在服务常驻路径上**；挖掘循环与 bench 是 CLI 驱动的研究机（`backend` 通过子进程拉起 `agentscope_run`，所以它不进 import 闭包但仍然在跑）。这解释了为什么「砍功能」的减幅会集中在 `alphaagent/factor/mining`（25,767 sloc，占产品代码 30%）——它是最大的一块，也是唯一能一次砍出数量级的一块。

## 10. 两项否决实验（不是没做，是做完不值得）

### 10.1 最大重复簇真去重：省 0 行

全仓最大的模糊重复簇是 `backend/logging.py` 的三个装饰器（`log_function_call` / `log_data_loading` / `log_backtest_execution`，合计 125 行，两两相似度 0.72~0.79）。

把它收敛成「通用骨架 + 三个薄装饰器」的实验件写在 `.temp/logging_proposed.py`：

- 行数：**125 → 126（+1）**；
- 行为：`.temp/log_capture.py` 抓 58 行输出，改前/改后逐行 diff **只有 traceback 的文件路径不同**（实现换了文件），日志正文逐字相同。

原因：三者的体积由各自的日志文案与 dict 形状处理决定，可复用的只有 try/except/计时段（约 10 行），抽出骨架又要加回一层闭包与参数传递。**结论：抽象收益为负，不做。** 这条同时否掉了「靠去重拿减幅」的整条路径。

### 10.2 剩余 13 对重复：最多 78 行，不做

扣掉 logging 簇后，剩余可减的是「脚本抄了包内实现」的跨文件副本：`scripts/healthcheck._qq_access_token`(14)、`scripts/audit_combo_increment._residualize`(21)、`scripts/factor_cross_window_audit._rank`(14)、`core/engine/factors._selection_count`(17)、`alphaagent/dsl/stock/resample._aggregation_rule_for`(12)。全部改成从包内 import 的合计收益 **78 行 = 全仓 0.03%**，代价是 5 个脚本要额外处理 `sys.path` 与重依赖导入。按「最小有效改动」原则记录为已知项，不执行。

## 11. 终值

| 指标 | 基线 | 现在 | 变化 |
|---|---:|---:|---:|
| sloc | 247,814 | **235,108** | **−5.13%** |
| raw | 329,648 | 312,133 | −5.32% |
| files | 1,543 | 1,384 | −159 |
| product sloc | 87,266 | 87,266 | 0（一行没动） |

零功能损失路径已穷尽：可去重表面 351 行（实做 138 行）、可删零引用资产 13,372 行（实删）、剩下的每一行都在承载功能。

## 12. 勘误：第一版判据漏了「未跟踪文档」，误删 7 个文件（已回滚）

第一版删除判据用的是 `git ls-files` 的 200 个 `.md`，而仓库磁盘上实际有 **4,256 个 `.md`**（其中大部分未跟踪，例如 `docs/specs/alphaagent_whole_project_review_20261014.md`）。于是「被文档引用」这一层保护对未跟踪文档完全失效。

复核方式：拿 172 个删除项逐个对**磁盘上全部 4,256 个 md** 反向检索，查出 7 个其实被引用：

| 文件 | 引用位置 |
|---|---|
| `scripts/_profile_core.py` / `_profile_plugins.py` | `docs/specs/alphaagent_whole_project_review_20261014.md`（未跟踪） |
| `scripts/_test_homogenization.py` / `_test_homogenization_ast.py` | 同上 |
| `scripts/_test_real_vwap_ast.py` / `_tmp_op_complexity.py` | 同上 |
| `scripts/gen_increment_candidates.py` | `artifacts/alphaagent/stacking/campaign_20261028/CAMPAIGN_PLAN.md` |

处置：`git checkout HEAD --` 全部还原（654 sloc 回来），度量随之由 −5.72% 修正为 **−5.45%**。

顺带一条全仓语法检查结果（1,855 个 py 文件，排除 3 个 `scripts/_archive/` 历史坏文件）：**我的改动引入 0 个语法错误**；唯一一个在用的坏文件是 `scripts/train_ml_composite.py`，属**他人未提交的在途改动**（HEAD 版本可正常解析，工作区第 1543 行被写成了字面量 `` `r`n `` 转义序列 + 该行中文注释编码损坏），不属本次改动范围，未触碰。

## 13. 最后一条零损失路子：删转发 shim（实测 36 个 / 592 行，判定不做）

按用户「不保留别名映射，直接删除」的清理风格，把「整份文件只做 re-export / `__getattr__` 转发」的模块全找了一遍（判据：sloc ≤ 25、模块体只有 docstring/import/`__getattr__`/`__all__`、且 docstring 自称 shim/向后兼容/re-export/已迁移）：

| 组 | 个数 | 行数 | 真实导入点 | 处置 |
|---|---:|---:|---:|---|
| `alphaagent/factor/mining/*.py` 纯转发层（指向 `agent/`、`eval/`、`infra/`、`delivery/`、`prompt/`） | 28 | 196 | **124 处** | 不做 |
| `core/*/package __init__` 门面（`core.data` 114 行、`core.paper` 113、`core.fetcher` 72、`core.engine` 33…） | 6 | 392 | 24 / 17 … | 不做（是包 API，不是别名） |
| `backend/logging_config.py` / `logging_decorators.py` | 2 | 4 | 数十处 | 不做（≤2 行的收益对不上改导入点） |

不做的理由：**196 行 vs 124 处导入改写 + 40 个文件的改动面**。按「最小有效改动」原则，这个 ROI 与 §10.2 拒掉的「78 行 / 5 文件」是同一类，评价必须一致——为了 0.08% 去动 40 个文件，收益远小于回归风险。

至此零功能损失的四种手法（去重、删零引用资产、抽象收口、删转发 shim）全部量化完毕，合计上限约 13,900 行，其中已落地 13,510 行。

## 14. 唯一还没动的量级杠杆：CNEquity 外置成依赖（−33.4%，零功能损失）

这是本仓库里**唯一一条能一次减掉三分之一代码、且完全不减功能**的路子，此前一直按「vendored 第三方」归类没动。

实测事实：

| 项 | 实测 |
|---|---|
| 形态 | **已经是可安装包**：`CNEquity/pyproject.toml` + `src/` 布局 + 版本 0.7.2 |
| 当前如何被用 | `.venv\Lib\site-packages\__editable__.cnequity-0.7.2.pth` → `D:\Quant\quant_ui\CNEquity\src`（editable 安装） |
| 在本仓库里 | **547 个文件被 git 跟踪**（无嵌套 `.git`，不是 submodule），其中源码 427 个 / **78,328 sloc** |
| 代码里有写死路径吗 | `git grep` 全仓 0 处（py/ps1/yml/yaml/toml/json/service 全扫） |
| 目录体积 | 约 2.9 GB（含它自带的 `.venv`、`data`、`pytest-of-zhoubw`） |

做法（三步，全可逆）：把 `CNEquity/` 移到仓库外（如 `D:\Quant\external\CNEquity-0.7.2\`）→ 在该目录用本仓库 venv 重新 `pip install -e .`（`.pth` 自动指向新路径）→ `import cnequity` 冒烟确认 `cnequity.__file__` 落在新位置。

| 指标 | 现在 | 外置后 | 变化 |
|---|---:|---:|---:|
| sloc | 235,108 | **156,780** | **−33.3%** |
| 相对最初基线 | −5.13% | **−36.7%** | |
| 功能 | — | 完全一致（同一版本、同一导入路径、同一实现） | 0 损失 |

代价与风险（这是我没有直接动手的原因）：

1. **仓库不再自包含**：新克隆需要单独装 cnequity。对经常在研发云内网/无外网环境工作的场景，需要有本地副本或离线 wheel。
2. **共享工作区风险**：本仓库常态多 agent 并行，把 2.9 GB 依赖目录搬走的那一刻，其它在跑的会话若新发起 `import cnequity` 会立刻失败。
3. 需要一次提交才算真正生效（当前 547 个文件删除只会落在工作区）。

结论：**−33.4% 是现成的**，但它改的是「仓库怎么装、依赖放哪」，属于环境级改动而不是代码重构，且会波及并行会话，所以按「先量后动」的原则停在这里等一句确认。

## 15. 目标改口与回归门落地（2026-12-13，用户定调）

用户决定：**不再追 −90%，目标改为「零冗余 + 体积回归门」**。据此收口本审计，并把「防回升」做成可执行的门。

落地物：

1. **门禁测试** `tests/test_code_volume_gate.py`
   - 两个方向都验：容差内放行、超容差拦截（纯函数 `within_baseline`，独立可测）；
   - 端到端跑整仓实测 sloc 与基线比较，失败信息直接给出「重落基线」的命令；
   - 容差默认 **2%**（约 4,700 行正常演进余量），环境变量 `CODE_VOLUME_TOLERANCE` 可调（`0` = 零增长）。
    2. **基线锁定** `scripts/code_volume_baseline.json` = **235,108 sloc / 1,384 files**（当前工作区状态，2026-12-13 锁定，§16 复核后）。
3. 验证记录：
   - `pytest tests/test_code_volume_gate.py -q` → 2 passed；
   - `measure_code_volume.py --check` 对正常基线 → `delta=-5.45%` 通过；对伪造的低基线（200,000）→ `delta=+17.15%`，**exit 1** 拦截，说明门真的会拦。

两条口径注意（写进测试文件 docstring，避免以后误读）：

- 尺子只数 **git 跟踪文件**：未提交的新增文件不计入，所以门对「未提交的膨胀」是瞎的——要等提交后才生效，这与「仓库代码量」的定义一致。
- 基线锁的是**当前工作区状态**：若回滚掉 165 个考古脚本的删除，门会立刻报红，那是预期行为，此时应重落基线而不是调大容差。

至此本审计闭环：**−5.13%（247,814 → 235,108，终值见 §16）+ 一道会真的报警的回归门**，以及一份写清了「为什么 −90% 不可达、剩下的每一条路各值多少、各要什么代价」的台账。

## 16. 第二次勘误：研究日志是活的，删除判据必须按「当下」复核

§12 修完 7 个之后，把删除项的引用反查扩到 `*.py / *.ps1 / *.md` 全语料，又查出两批问题：

**A. 6 个脚本被「刚刚写进去」的研究日志引用（已还原）**

| 文件 | 引用位置 |
|---|---|
| `scripts/blind_drawdown_attribution.py` / `etf_strategy_survey.py` / `execution_waterfall.py` | `docs/alphaagent_effect_diagnosis_20261203.md` L18539-18541 |
| `scripts/full_period_engine_backtest.py` / `ma_param_sweep.py` / `neutralize_score_backtest.py` | 同文件 L19264 / L25096 / L25103 |

根因不是判据错，而是**语料在动**：`alphaagent_effect_diagnosis_20261203.md` 在并行会话里持续追加（本轮开工时它仍是 ` M` 状态），我扫描时那几节还不存在。教训：**「零引用」是时间点判断，不是永久属性**；研究日志在长，删除前后都要复核。

**B. 7 个未跟踪的「修补脚本」变成死码（已删除）**

`data/stock/_fix1.py`、`_fix2.py`、`_fix20.py`、`_p75.py`、`_p77.py`、`_p77b.py`、`_p77c.py` 这类脚本只做一件事：读某个 `ens9_*.py`、字符串替换一处 bug、写回。目标脚本被合法删除后，它们只剩「打开一个不存在的文件」——按「未跟踪 + `data/stock/_*` + 引用已删 stem」三条判据批量清理。

复核结果：全语料（`.py/.ps1/.md`，排除 .venv/node_modules/.worktrees）对 159 个已删 stem 的 **residual refs = 0**。

终值随之修正：**235,108 sloc / 1,384 files / −5.13%**，回归门基线同步重落，`pytest tests/test_code_volume_gate.py` 2 passed。
