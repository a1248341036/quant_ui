# quant_ui 项目指南

> 2026-09-28 瘦身：详细架构/流程/设计决策已迁移至 `docs/alphaagent_architecture.md`，
> 本文件只保留 agent 必须遵守的指令与高频速查。**改 AlphaAgent 模块前先读那份文档。**

## 多 Agent 共享工作区纪律（强制，永久生效）

本仓库常态是多 agent 共用同一工作区（D:\Quant\quant_ui），分支被并行 agent 频繁切换。分支纪律（新建分支→提交→merge）保护的是**已提交内容**，对工作区中他人**未提交**的改动零保护。以下三条禁止绕过：

1. **前端构建只用独立 worktree**：`npm run build` 的产物内容 = 当前检出分支。构建前 `git worktree add` 临时挂载包含目标提交的 worktree，在其中构建，再把 `static/dist` 拷回。禁止把共享工作区的构建产物直接当作线上 bundle——共享工作区检出哪个分支取决于"碰巧在哪个 agent 手里"，会出现"功能已提交已推送、页面却看不到"。
2. **禁止跨分支覆盖工作区文件**：`git checkout <branch> -- <path>` 会无警告、无条件覆盖工作区文件，禁止在共享工作区执行。需要其他分支的文件时，用 `git show <branch>:<path>` 导出到临时位置，或走临时 worktree。
3. **动共享工作区前先 `git status` 快照**：记录他人未提交文件清单；提交只 stage 自己的文件；恢复/清理/覆盖类操作不得触碰他人未提交文件。

## 代码搜索必须先带筛选（强制）

本仓库包含大量**大型数据产物**：`artifacts/`（JSON/parquet/npy 因子库、面板缓存、报告）、`logs/`（JSONL 轨迹）、`.venv/`、`static/node_modules/`、`CNEquity/`、`sentiment-mvp/` 等。**全量搜索会扫描这些目录，动辄数百毫秒甚至更久，且污染结果**。这是用户明确要求的硬性规则，任何搜索/匹配都必须先过滤。

- **搜索（grep/glob）必须带 `include` 参数**（如 `*.py` / `*.vue` / `*.ts` / `*.js` / `*.md`），只搜源码文件；禁止不带 include 的全仓 grep。
- **能限定 `path` 时就限定到源码目录**：`alphaagent/`、`backend/`、`core/`、`scripts/`、`static/src/`、`tests/`、`docs/`。
- 禁止无筛选扫描：`artifacts/`、`logs/`、`.venv/`、`node_modules/`、`CNEquity/`（除非明确要查数据产物/第三方库本身）。
- 查 DSL 算子/因子评估逻辑 → `alphaagent/dsl/`、`alphaagent/factor/`；查回测引擎 → `core/`；查前端 → `static/src/`；查 API → `backend/`。
- 文件读取（glob/read）同样先确认目标是否在源码目录；数据产物目录不得直接列目录全文。

## 统一配置中心纪律（强制，永久生效）

**所有可调阈值 / 开关 / 门槛数值必须收口到统一配置中心，禁止在业务逻辑里硬编码魔法数。**

- **唯一真源位置**：
  - `alphaagent/factor/mining/research_spec.py` 的 `DEFAULT_RESEARCH_SPEC`
    （研究/研报模式的门槛：`evaluation_policy` / `delivery_policy` / `report_policy` …）；
  - `alphaagent/factor/mining/memory/constants.py`（记忆层阈值/枚举，如 verdict 与 near-miss 线）；
  - `alphaagent/factor/mining/delivery/delivery_criteria.py`（候选/正式库交付门槛）。
  判定代码只允许 `.get(key, <默认>)` 回落，默认值必须与配置中心一致。
- **新增配置三件套缺一不可**：
  1. `DEFAULT_RESEARCH_SPEC` 里的默认值 **+ 说明性注释**：含义、单位、为什么取这个值、
     调大/调小的后果、影响的模式范围（研报模式专属的必须写明"仅研报模式"）；
  2. 校验函数（`build_run_research_spec` 内）里的类型与**范围约束**（`_bounded_number` /
     `_require_bool`），防止越界值静默生效；
  3. 判定处的 `.get(key, 默认)` 回落 + 单测覆盖（默认值、覆盖生效、越界被拒）。
- **判定侧读取路径**：优先随 **run gate** 传递（`agentscope_run._gate_state` →
  `set_run_gate` → `_dispatch._effective_report_policy`）。**禁止依赖工具对象上未赋值的属性**
  ——`self.report_policy` 全仓从未被赋值（恒为 `None`），2026-10-01 因此导致研报复现门槛
  被静默跳过（0 条 `report_fidelity_check` 日志），并让 `reproduce_min_*` 长期吃硬编码默认。
- **改阈值 = 改口径**：必须同步更新相关单测与 `docs/`，并在提交信息里写明"旧值 → 新值 + 理由"。

## Git 分支纪律（强制）

- **任何改动（代码/文档/配置/脚本）必须先从 `main` 新建分支再动手**（`feat/*`、`fix/*`、`chore/*`），**禁止直接在 `main` 上修改或提交**。
- **文档与开发分支放在一起，不单独建分支**：spec / review / 方案设计等文档直接提交在对应特性的开发分支上，严禁单独拉 `docs/*` 分支，避免产生无代码的孤岛分支。
- 会话开始时若发现当前在 `main`，先建分支再改动；一串相关改动共用一个主题分支，分支名体现内容。
- **合并前 OCR review（强制，2026-10-09 起；2026-10-20 补实操细则）**：任何功能/修复分支合并回
  `main` 之前必须先跑 review（用 `open-code-review` skill），critical/high 发现必须修复、medium 择
  实锤处理、low 过滤误报；修复与单测随分支提交。review 结果（发现数/修复情况/误报）在请求合并时
  一并汇报。**一轮制（2026-10-18 起）：只跑一轮，修改/修复后不再反复复验**。**喂对粒度是硬前提**，
  完整实测见 `docs/ocr_review_pitfalls.md`：
  - **从源头控制：提交尽量拆小**（一个提交只专注一件事，功能/测试/文档/修复分开提交）——整包改动
    大时先按逻辑切分成多个原子小提交再送审，既把单次 OCR 的上下文压进安全区间、避免大 diff 溢出，
    也便于逐提交 review 与回滚；从源头减小 diff 比事后靠 `--exclude`/分组省心（2026-10-22 用户定调）。
  - OCR 的 **plan 阶段**在「组内最大改动文件 ≥50 行」或「组内 2+ 文件改动合计 ≥100 行」时触发，
    单次可吃掉 16–30 万 token；两个阈值**不可配**（`PLAN_MODE_LINE_THRESHOLD` 不是环境变量，
    `ocr config` 无压缩相关键）。
  - 可用渠道里没有"窗口 ≥30 万 + 支持 tool-call + 够快"的组合：easycli/0731 = 200k，爆窗报
    **HTTP 500**；ark-glm 窗口够但 6–7 分钟/批且常预算耗尽；easycli/gemini 与 command-goat
    渠道直接 **HTTP 400**（不支持 tool-call）。
  - **成败取决于「单组体积」而非总 diff**：5 个小文件一组能跑通，改动 90+ 行的大文件单独成组
    必爆；`--exclude` 只影响分组、不影响 plan 阶段的输入量。先把大文件 `--exclude` 摘出去跑小文件
    组，大文件另跑或由宿主 agent 直接审。
  - 统一参数：`--effort low --timeout 7 --max-tokens 60000`（`--effort low` 把 2 轮压到 1 轮，
    这是滚雪球主因）；超 20 分钟仍无产出就停、转人工逐行评审，不反复重试。
  - 送审前先 `ocr delegate preview --from <base> --to <branch>`（1 秒、零 token）看清会分成哪几组、
    哪些文件被默认排除、哪些文件改动 ≥50 行。
  - **大改动（>2 文件或 >150 行）以宿主 agent 自审为主**，OCR 只跑小文件部分作补充视角——它确有
    独立价值（2026-10-20 抓到人工评审漏掉的 `apply_universe` 缺列回归），但必须喂到能消化的粒度。
- 分支完成后交由用户决定合并时机；不主动 push / merge 到 main。
- 多会话并行工作时注意：切分支前确认工作区干净；他人/其他会话的在途未提交改动不得卷入自己的提交（`git add` 精确到文件，禁用盲目 `git add -A`）。

## 目录结构（速查）

```
alphaagent/
├── core/           # 共享类型、路径常量、配置加载
├── data/           # 数据层：panel 构建 + CNE 数据湖适配器（插件化）
│   └── adapters/   # cnequity.py 入口 / registry.py 注册中心 / plugins/ 数据源插件
├── dsl/            # 因子表达式 DSL
│   ├── core/       # parser.py 解析器 + operators.py 算子库 + accel.py Numba JIT + chip_daily.py 筹码
│   └── stock/      # 股票专用：增量计算、resample、缓存
├── factor/         # 因子管理层
│   ├── evaluation/ # 冻结 profile 评估引擎 + 插件 transforms/metrics/rules
│   ├── mining/     # LLM 挖掘主循环（loop/tools/prompts/config/session/service/submit/research_spec/research_memory）
│   └── zoo/        # FactorZoo：因子库存储 + 相似度索引
└── __init__.py

backend/            # FastAPI 服务层 + routers/alphaagent.py
scripts/            # run_alphaagent.py / promote_candidates.py / dedup_candidate_factors.py 等
static/src/views/AlphaAgent.vue  # 前端页面：研究 / 因子实验室 / 因子库
artifacts/alphaagent/            # factorzoo（candidate_main/production_main 统一大库）/ research_specs / research_memory.db
logs/factor_mining/ui/           # 每次 Web run 的 JSONL 轨迹 + run_meta.json + steps.log（按 run_id 分目录）
```

## 常用命令

```powershell
# 启动后端（推荐：一键启动 Quant UI 后端 17891 + CNE dashboard 8787）
# 桌面快捷方式「Quant UI 启动.lnk」即运行本脚本
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_backend_with_sync.ps1

# 仅后端（若只需 API 不想起 CNE dashboard）
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 17891

# CLI 直接启动挖掘（默认 cne:// panel + production_main 统一大库）
.venv\Scripts\python.exe scripts\run_alphaagent.py

# 候选池重放晋升（把候选池已有因子重新走一遍修复后的两阶段链路）
.venv\Scripts\python.exe scripts\promote_candidates.py

# 定向重放（只重跑指定因子，不碰别家记录；这是验证口径改动的最低成本路径，见 docs §70.18）
.venv\Scripts\python.exe scripts\promote_candidates.py `
  --factors a,b,c --all --out artifacts\_tmp\replay.json

# 存量候选池按当前门槛重筛（缺省 dry-run，--apply 执行；门槛复用 DeliveryChecker，与提交路径零口径漂移）
.venv\Scripts\python.exe scripts\rescreen_candidate_pool.py --data-root . --apply

# 盲测段因子重测（默认 2026-01-01 起；盲测段是唯一诚实样本外，此命令是其正式用途）
.venv\Scripts\python.exe scripts\blind_test_factors.py

# ML 组合训练 + 门禁（默认命令，2026-11-22 起 gate 固定 --gate-amount-q 0）
.venv\Scripts\python.exe scripts\train_ml_composite.py --eval-mode tuning --isolation strict ^
  --modes technical fundamental --scheme ml --model both --label-days 5 ^
  --train-months 18 --step-months 6 --purge-days 5 --warmup-days 250 ^
  --max-corr 0.6 --split-models --blend-weight icir --include-ml-increment ^
  --no-write-pred --gate-top-n 10 --gate-amount-q 0

# 前端 dev
cd static && npm run dev
```

> **ML 门禁必须带 `--gate-amount-q 0`**（2026-11-22 定调）。引擎默认 `amount_q=0.2`
> 会剔除 am20 最低的 20%，而 ML 组合的 alpha 尾部正好全在这一档（top10 的 am20 中位
> 0.12~0.45 亿，全市场 20% 分位阈值约 0.5 亿）——不传该参数时门禁只能买到名次 12~98 的
> 次优票，超额夏普会被压到 0 附近。同口径实测（2025-01-27~2026-09-30、top10 日频、资本
> 10 万）：默认 -0.05 → `0.05` 时 1.24 → `0` 时 1.88。
> **代价**：该口径吃的是低流动性溢价，容量受限（10 万级可执行，100 万起步吃力，千万级不可行）。

> **重型 panel 重建一律分批**（2026-11-22 定调）。整份重建峰值 7~19GB，会把整机卡死；
> 用 `scripts\build_panel_cache_batched.py`：
> `--batch-days`（批越小峰值越低：20 天≈11GB，90 天≈14~19GB）、
> `--parts-dir`（保留分片，断了可续跑）、`--merge-only`（只重做合并）、
> `--low-priority`（BelowNormal，内存不变但前台不卡）。
> 合并阶段是 Polars 流式的，442 万行只用 4 秒 / 1.5GB。
> 缓存建好后同口径请求直接命中（3~4.5 秒），**建缓存时 start 取早于实际请求**
> （如训练要 2023-04-25 就建 2023-04-01），这样以后任何更晚的 start 都能命中。
> 注意 400 天回溯是刚性成本，分批切不掉它——想进一步降峰值需插件级流式落盘（未做）。

> **原型 / 诊断脚本的内存红线**（2026-11-29 定调，用户当场反馈"太卡了"）。
> 一次性分析脚本（`artifacts/**/xxx.py`、临时 `-c` 片段）是**最容易把整机卡死**的地方：
> 它们不像正式脚本那样盯着缓存命中，随手 `load_panel_from_cne(start=..., end=...)`
> 就会触发全量重建。**必须遵守**：
>
> 1. **`keep_columns` 必填**：只物化真正要用的列（`('close',)` / `('close','amount')`）。
>    不传 = 全量 232 列。注意 `keep_columns` 只是一个下界——加载器会自动补上
>    `is_trade/not_st/is_st/tot_cap/float_cap/industry_sw_l1/style_state` 等执行与
>    中性化必需列，实测 `('close','amount')` 会变成 32 列，这是正常的。
>    **市值列真名是 `tot_cap`（总市值）/ `float_cap`（流通市值）**，没有 `total_mv`
>    （写了会 KeyError）。
>    **`keep_columns` 参与缓存签名**（2026-11-29 实测）：多传一列（如加了 `open`/`turnover`）
>    就签名不匹配 → 触发全量重建，即使 start/end/funda 全对。固定用 `("close","amount")`，
>    缺的列让加载器自动补。
> 2. **`include_fundamentals` 必须对齐已有缓存的口径，不是一律 False**：
>    当前 6 年全历史缓存 `panel_v11_d0ce05c81aeb1493_all` 是 **`include_fundamentals=True`**
>    （2019-10-01~2026-11-30 / 232 列 / 819 万行 / 3.32GB parquet）。
>    **传 False 会签名不匹配 → 触发全量重建（十几分钟、峰值 14GB）**；
>    传 True + `keep_columns` 只取所需列才是最快路径：
>    ```python
>    load_panel_from_cne(start="2019-10-01", end="2026-11-24",
>                        include_fundamentals=True,
>                        keep_columns=("close", "amount"))   # 实测 5.3s / 峰值 2.27GB
>    ```
>    5 年以内的短窗口另有 `funda=False` 的小缓存（`7b41f8f2`、`2de64c4b` 等），
>    命中与否取决于 start/end 是否落在其覆盖区间内——**先看
>    `artifacts/panel/cache/*_all.meta.json` 里的 start/end/include_fundamentals，
>    再决定请求参数**，这比试错快得多。
> 3. **看到 `B-01: CNE panel 缓存未命中 → 全量重建` 这行立即 Ctrl-C / 杀 job**，
>    不要"等它跑完"——只要它开始重建，机器就已经在爬了。回头核对 meta.json 的
>    start/end/funda 三个字段，把请求参数改成能命中的形态。
> 4. **多个原型合成一个脚本一次加载**：面板加载每脚本都是固定成本（含 400 天回溯），
>    拆成 4 个脚本 = 4 遍加载；一个脚本里循环跑所有变体，结果一次打印。
> 5. **只读小样本先验证逻辑**：先用单个调仓日 / 3 天窗口把代码跑通，再放开全窗口。
> 6. `CNE panel 缓存写入失败: Unsupported cast from string to null` 是已知无害现象，
>    但它意味着**这一次已经白跑了一次全量重建**——出现它就应该回头补 `keep_columns`。
> 7. 长任务一律 `run_in_background` + 及时 `job_kill`，别让前台等 10 分钟以上；
>    回测/训练脚本本身也要评估峰值（`long_window_backtest` 全窗口 + fundamentals 属重型）。


> **ens9 策略族：研究结论 36 条、判据全表、现役交付见文档，不在本文件展开。**
> - 判据全表 **#44–#84** → `docs/ens9_pitfalls_index.md`（**动策略/交付/读回测数字前必读**）
> - 研究日志（降仓位/β对冲/ETF/转债/CTA/债券腿/多腿空间/㉘收口原文）→ `docs/ens9_research_log.md`
> - 现役 5 万交付（D/DF/F/E/A 五档 + 权重 + 逐年）→ `docs/ens9_leg5w_20261203.md`
>
> **三条代码红线（违反即静默出错，无一例外）**：
> 1. `run_backtest(position_scale=...)` 是唯一有效回撤控制路径。`<1` 时**必须**强制
>    `sell_down_to_target`（已内置，负责把超目标的持仓**减**下来）。
>    **2026-12-06 起买入段已修（§70.31 / 缺陷 DY）**：目标权重是「目标市值」语义，买入预算
>    无条件按 `pv*pct − 已持市值` 增量下单（股票腿、基金腿、`core/paper/rebalance.py` 三处同改），
>    不再「每天按 pv*pct 再买一次」。修复前默认口径下 `top_n=10` 实测名数 4.88、`现金不足` 906 次；
>    修复后 **9.84 名 / 456 次**（`top_n=20` → 19.68）。**权重层读数（早先记的 6.23×/0.6108/3.95
>    与 2.32×/0.1835/8.51）已作废**：那是探针把 `positions_history` 与全 panel 的日期错位配对的
>    产物（§70.34 / 缺陷 EA）；按 `nav.index` 重测是**最大权重/目标 1.02×、HHI 0.0891、名数 10.00**
>    ⇒ 标准等权满仓。⇒ **2026-12-06 之前的名数/净值读数一律是旧口径，不可与新数字同表比较。**
> 2. **禁止** `getattr(cfg,"position_scale",1.0) or 1.0`，也禁止 `risk.get("equity_weight",1.0) or 1.0`
>    ——会把 0.0（清仓）变成 1.0（满仓），本仓库已踩过两次。统一走
>    `core.paper.allocation.resolve_position_scale` / `_resolve_scale`。
> 3. 降仓位必须同时开 `reject_fallback=True` 并**核对实际仓位**（买不起一手会顺延补位；
>    实际仓位可低 5~9pp）。**不看实际仓位 = 风险承诺落空且不报错**，这两个参数必须成对验。
>
> **不要再试的方向（36 条已全部实测证伪，重复投入=浪费）**：5 类择时门 / 个股止损止盈 /
> 动态触发调仓 / QP 换手惩罚 / 持仓惯性 / 低 β 选股 / 组合内加权（`risk_parity` 在本仓库
> 实现已坏，静默退化为等权）/ ETF 动量轮动 / 转债低价轮动 / 期权 put spread（须做相位扫描）/
> 期货 CTA 时序与截面动量 / 多周期融合 / 固收腿靠久期 / 加腿同质化 / 提高分散度。
> **共同病根**：**收益来自风格（慢变量），回撤来自市场 β（快变量）**；凡需在**选股层**表达
> 的风险控制都必然同时改掉收益来源 ⇒ 损失 alpha。唯一例外是**组合外**削 β（空 IM，
> 门槛 ≈219 万；5 万/30 万/50 万全做不到，股指期货还有 50 万验资）。
>
> **5 万封闭结论**：缺口 16.79pp 是 **alpha 产能**（非折价/日程/杠杆/选资产/择时/缺腿/聚合）。
> 40/20 需 Calmar≥2，`波动/回撤` 由偏度定，唯一手段是组合外削 β。
## 整夜挖掘监控（`overnight_mining_monitor.v2.py`）

脚本在仓库外：`C:\Users\zhoubw\Desktop\quant\overnight_mining_monitor.v2.py`。

**后端一律无窗口启动**（2026-10-04 定调）：缺省用 `CREATE_NO_WINDOW` 拉起
`scripts/start_backend_with_sync.ps1`，launcher/uvicorn/CNE 输出重定向到
`C:\Users\zhoubw\Desktop\quant\logs\backend_console_<YYYYMMDD>.log`。

- 显式开关：`--backend-hidden`（缺省，等价于不传）；需要可见窗口时用 `--backend-console`。
- **为什么**（2026-10-04 实测两次）：独立控制台窗口被误关 = 后端被杀，monitor 空等约
  5 分钟；**重启会把已 stop 的 run 复活成 `running`**。无窗口启动消除这一整类事故。
- 标准调用：

```powershell
D:\Quant\quant_ui\.venv\Scripts\python.exe C:\Users\zhoubw\Desktop\quant\overnight_mining_monitor.v2.py `
  --repo D:\Quant\quant_ui --research-mode report --deadline 07:00 --max-turns 8 --backend-hidden
```

## 关键文档指针

- `docs/alphaagent_architecture.md` — 核心流程（启动链路/挖掘循环/三层约束/认知层升级/评估引擎/入库两阶段/候选库管理/因子中台/研究记忆）、评估档位推断、REST API 全表、关键设计决策、聚宽 JQ Shim 兼容层。**改这些模块前先读它。**
- `docs/specs/` — 各功能 spec（如 `alphaagent_mine_precheck_spec.md`、`alphaagent_prompt_contradictions_repair_spec_v2.md` 等）。
- 门槛数值唯一真源在代码：`delivery_criteria.DeliveryCriteria`（由 research_spec 注入），prompt 渲染（`to_prompt_text()`）同源，杜绝口径漂移。

### 效果诊断与缺陷索引（改判定/指标/准入门槛前必读）

- `docs/alphaagent_defect_index.md` — **102 个已定位缺陷**（编号 / 描述 / 最终状态 / 正文行号）
  ＋ **24 条复核问**。**生成物，不要手改**：正文改了跑
  `.venv\Scripts\python.exe scripts\gen_defect_index.py` 重新生成，
  `--check` 校验一致性。**写文档时别把两字母大写词（如 `IC`）放进表格首列**——
  索引生成器会把 `| **XX** |` 形状的表行当缺陷编号收进去。
- `docs/alphaagent_effect_diagnosis_20261203.md` — 诊断正文（14.1k 行，§1–§70.40）。
  **读之前先看索引**，别从第一行读。
- **判读任何净值差异之前，先做组合层随机零分布（§70.32，缺陷 DZ；2026-12-06）**：
  `scripts/probe_random_null.py --mode fixed`（固定随机排序，保留 NaN 掩码，
  可交易集合与真实臂逐日相同）才是**信号零分布**；`--mode day` 是**成本零分布**，
  只能量「全换手的代价」。实测 arm `default` / 2024H2 / 资本 10 万 / top_n=10：
  真实超额 −10.29%、零均值 **−10.75%（SD 18.03%）**、**p=0.475**；
  超额夏普 p=0.500；**年化 +52.42% vs 随机零均值 +51.64%（±30.63%）**
  ⇒ 「打平随机 10 只」是当前最强的一条结论：**long-only top-N 组合层没有可测的 edge**，
  而绝对收益基本就是等权小票池的 β。**报零分布必须同时报换手**
  （真实 0.173/日 vs 随机 0.015/日），否则读到的是费率。
  **限缩（§70.35 / 缺陷 EB）：这句只对「组合层」成立，信号层不成立。**
  同一份 val 分数实测 1 日截面 IC 中位 **+0.0722**、均值 +0.0592、75% 为正、
  HAC t=**+5.76**（5 日 +0.0885、t=+3.50）⇒ **排序是有信息的**；但信息几乎全在
  **负侧**：十分位里唯一与 IC 符号自洽且过噪声底的是 **D1（1 日 −0.20%/日，HAC t=−2.62）**，
  多头侧 D3~D10 全在 +0.00~+0.05%/日、**不单调**（D5 t=3.33、D7 t=2.72 反而大于 D10 t=1.05）。
  ⇒ **IC 显著 ≠ 可提取的多头 alpha**；货币化通道只有做空负侧 / 不持有负侧，本仓库无券源
  ⇒ 只有一个动作可用：**把「剔除最差十分位」当低换手过滤器**，等权持有其余（数百名），
  粗算毛超额 ≈ 0.20%/日 ÷ 10 ≈ +5%/年，换手远低于 top10 日频。
  **实测已做（§70.36）**：同一份分数、同窗口，「池减尾等权」（平均 **4437 名**）每日重排
  = 毛超额 **+5.46%/年**、单边换手 **3.0 倍/年**（top10 是 46 倍）、成本 0.53%、
  **净超额 +4.93%/年、HAC t=+2.34**——本项目第一个「|t|≥2 且为正」的组合层读数；
  半样本 2/2 同号（+5.71% t=3.43 / +4.12% t=1.12）。**但容量是硬约束**：
  4437 只 × 1 手（≈1000 元）⇒ 起步 **≈440~450 万**，10 万/5 万级做不了；
  且「先剔尾再选 top-N」不成立（幸存池 top10 +10.26%/年但 **t=+0.66**，名数不够照样测不出）。
  ⇒ 现役产品线的含义不变：**停止指望调好 top-10 多头赢过等权池**，成本层是唯一确定改善。
  复现：`artifacts\_tmp\probe_score_ic.py`（IC + 十分位画像 + 逐格 HAC t + 扣成本）、
  `artifacts\_tmp\probe_neg_side.py`（池减尾的换手/成本/半样本/幸存池 top-N）、
  `artifacts\_tmp\probe_neg_sweep.py`（切点扫描 + 名数阶梯）。
  **切点与名数已扫完（§70.37）**：剔最差 5%/10%/15%/20%/30% 五档**全部同号为正**，
  毛超额单调上升（+3.80%→+8.35%），但 t 从 **+2.66 掉到 +1.67**（代价跑得比信息快）
  ⇒ 信噪最优在 **q=5%**（净 +3.49%/年、换手 **1.7 倍/年**、t=+2.66），
  q 取 5%~15% 都在 t≥2 内；q=30% 净额最高（+6.97%）但已出可判读边界。
  **「过滤器 + top-N」正式作废**：N=10/50/100/200/500 五档毛超额 +7%~+13%/年（点估计不差），
  但换手 60→26 倍/年、成本 4.8%~10.8%/年 ⇒ 净 −4.4%~+4.5%、|t|≤0.42；
  且年化 SE 从 16.1pp（10 名）只降到 7.9pp（500 名）⇒ 要 |z|≥2 需 **≈1500 名**，
  而 1500 名时结构已退化成「池减尾」本身 ⇒ **中间没有甜点区**。
  **跨环境复核已做（§70.38）：12/12 格同号为正。** 同一口径换三个窗口重跑
  （`probe_neg_window.py`，面板 `panel_v11_3af83473db603745_all`，一份缓存覆盖 2023-04~2026-11）：
  2024H2 复现 +3.49/+4.90/+5.75%、t=+2.66/2.33/2.12；**盲测 holdout 2025-01~2026-09
  +2.23/+3.26/+4.15%、t=+2.94/2.61/2.51（最诚实的一窗）**；同窗口换模型 +2.69/+3.36/+3.45%、
  t=+3.49/2.58/1.99；**熊市 2023-04~2024-06 +3.34/+4.11/+4.46%、t=+4.63/3.77/3.01**。
  12 格中 11 格 t≥2（唯一例外 q=15% 那格的 +1.99）。效应量与窗口无关
  （q=10% 四窗 +3.3%~+4.9%，均值 ≈+3.9%/年；q=5% ≈+2.9%/年），而池等权年化跨 **+56.6% → −21.7%**
  ⇒ **不是 β 的残余，且在 β 最差的窗口里 t 最高**。名数 4200~4900、换手 1.7~5.6 倍/年、
  成本 0.31%~1.01%/年 四窗稳定。**容量结论不变（≈420~470 万）**，对 10 万级仍无执行含义。
  注意 `20260914_123346` 的 2023-04 窗口**可能是样本内**，只能读作连续性、不能读作 OOS。
- **成本是唯一符号已知的量（§70.32，缺陷 DZ）**：`scripts/probe_trade_cost.py` 做事后分账
  （`trades_detail.fee`）+ 零成本重跑毛/净分解。实测默认口径：单边换手 **46 倍/年**、
  费用 **4,282 元 = 资本 4.28%/0.512 年 ⇒ 8.36%/年**，毛超额 −6.85% → 净 −10.29%
  （**成本拖累 −3.44pp**）。`--grid` 里 `max_swaps=1` 把年化成本压到 **0.81%**（10 倍）、
  那一个半年窗口里毛超额无可测损失（**已被 §70.39 否证：它等于冻结组合**），
  但**改默认 = 改口径，须先跑正式 A/B**；现默认仍是「换手上限 = 无」。
  **开关已接进正式链路（§70.33，2026-12-06）**：`trading_config.GATE_MAX_SWAPS`（默认 0）
  + `research_spec` 范围校验（0~50）+ `engine_gate` 透传 + `train_ml_composite --gate-max-swaps`
  （落 `ruler.gate_max_swaps_arg`）；探针口径 A/B 两臂 = 成本 8.36%→0.81%（**确定量**）、
  净超额 −10.29%→−0.71%（**z=−0.21 vs −0.02，仍判不动**）⇒ **默认不动**，
  要改默认需 T≥2 年窗口上差值 |z|≥2 或三次不同窗口同向。
  **该欠账已补（§70.39，2026-12-06）：`max_swaps=1` 不是「只省钱」的旋钮，等于冻结组合。**
  两个 2 年窗口（2023-05~2025-04 / 2024-07~2026-06，484/467 天，分数 `20260914_123346`、
  面板 `panel_v11_3af83473db603745_all`）：默认臂换手 **0.196 / 0.097** 次、年成本
  **9.45% / 6.93%**、超额 **+23.80% / +24.53%**（z 只有 **+1.09 / +1.00**）；
  `swaps=1` 换手掉到 **0.001 / 0.004**（≈0.24 倍/年 ⇒ 两年只换个位数只票）、
  成本 → 0.04% / 0.29%，**超额 −1.73% / +9.03%（−25.52pp / −15.50pp，两窗同向为负）**。
  机制在 `core/selection.py:282-283`：`max_swaps>0` 的保留分支
  **不看当期全序名次**（buffer zone 看），一旦进过持仓就基本不再淘汰 ⇒
  稳态是「9 只陈票 + 每天试 1 只」。⇒ ①**§70.32「毛超额无可测损失」限定为
  「那一个半年窗口的偶然」**；②**报 `max_swaps` 必须同时报换手**（0.001 vs 0.196
  这一列就是全部信息），只报「成本 8.36%→0.81%」会读成免费降本；
  ③默认保持 **0**，理由升级为「`=1` 在两窗同向损失 15~26pp 超额，已出可忽略区间」；
  ④`swaps=2` 是唯一温和档（换手只降 17~24%、超额 **+8.66pp / +4.04pp** 两窗同号）
  但 z 仅 +1.37/+1.14 **判不动** ⇒ 只记为下一轮候选假设。
  ⑤同一批读数再次确认 DU：**2 年窗口上默认臂 z 也只有 +1.09/+1.00** ⇒ 拉长窗口
  在 2 年尺度仍救不回 |z|≥2。复现 `artifacts\_tmp\probe_swap_window.py`（2 分半/6 臂）。
  两条探针陷阱：`resolution_stats` **不返回** `excess_annual`（只有 `se_excess`/`z`，
  超额的正源是 `result["metrics"]["超额年化"]`；读错表现为「超额整列 nan 而 SE/z 有值」）；
  费用**不在 `trades`**（只有 num_hold/turnover/bought/sold），必须从 `trades_detail[*]["fee"]` 分账。
  **换手不是整手噪声**（93.2% 笔数金额 ≥ 单只目标一半、持仓日间重合 81.5%、同日自冲 0 组、
  最小下单额最多省 4%）⇒ 想降成本只能动换手上限/带宽/频率或信号衰减，别去修取整。
- **负侧产品的「缩池解锁容量」已实测否掉（§70.40，2026-12-06）**：想当然的路子是
  「先把池缩到流动性前 500 名，再剔最差 10% 等权持有其余」——容量从 449 万降到 45 万。
  第一轮（`artifacts\_tmp\probe_neg_liquid.py`，q=10%，两个 2 年窗口）**8/8 格同号为正、
  8/8 格 t≥2，且前 500 的净超额（+7.70% / +4.53%）比全池（+4.92% / +3.01%）还高**，
  看起来是大成功。**固定池对照一上就全塌**（`probe_neg_liquid_fixed.py`）：
  前 500 毛超额 **+9.19% → +3.94%**、**+6.16% → +0.83%**（净 +0.05%、**t=+0.03**），
  换手同步 8.4→3.9 / 9.0→4.2。⇒ 那个额外超额来自**每日重排流动性池**本身：
  `nlargest(N)` 不断把「刚放量、随后回落」的名字吸进基准，分数把它们剔掉，于是
  「超额」=「我没持有基准里那批刚放量的烂票」——**基准不可交易，没有对手盘**。
  更要命的是绝对侧：前 500 动态臂粗算 **−24.20%+7.70% ≈ −16.5%/年**（窗口一），
  窗口二 ≈ +33.3%；对照全池 ≈ +10.2% / +34.1%、固定前 500 ≈ +4.4% / +31.4%。
  **一条年化 −16.5% 的净值曲线不能靠「超额 +7.70%」洗白。**
  ⇒ 容量结论不变（≈420~470 万），N=500/1000/2000 三档都试过，不要再试。
  **两条新纪律**：①任何「受限池」实验**必须同时跑固定池对照**——受限池每日重算等于顺手
  引入一个「流动性排名时变」因子，自带超额、自带换手、不可交易；②**负侧类读数必须同时报
  「池等权年化」与粗算绝对收益**，只报超额会把 −16.5%/年 写成成功（全池四窗可信，正因
  池等权跨 +56.6%→−21.7% 而超额稳在 +3.3%~+4.9%；受限池恰好相反，超额跟着池一起动）。
  未验证假设（不是结论）：分数对**新放量名字**的判别力可能强于老名字，值得用
  「入池首 20 日」独立口径验证，但落地形态必须先解决不可交易基准问题。
- **交付门曾在做噪声分区（§70.21，缺陷 DQ；§70.22 已处置）**：`min_excess_annual=3%` /
  `min_excess_sharpe=0.5` 只有该量在 2 年裁决窗口内标准误的 **0.08 倍**（年化，/1SE）/
  **0.33 倍**（夏普，/2SE，按 1SE 算是 0.663）；151 个因子四角实测 `excess_sharpe`
  最大 **1.358**（生产口径 1.174），**没有一个触及自身 2SE 噪声底**（1.5~1.85）
  ⇒ 「19 个通过 / 132 个不通过」是噪声分区，不是质量分区。
  **2026-12-05 起三门（含 `max_drawdown`）全部降级为记录量**：四角通过数都是
  **151/151**，`engine_gate` 对单因子这批因子已无分辨力 ⇒ **单因子层没有裁决渠道**：
  stage_two（train IC/ICIR、val 保留比、截面相关）也在 7.16 年数据上数学不可能显著（DA/DB），
  **跨窗同号为正只能当必要条件过滤器**（符号翻面的因子不配进名单，但它没有判别力：
  全池 `P(OOS>0|val>0)=69.1%` vs 基线 `62.9%`、`p=0.148`，§70.23 / 缺陷 DS）
  ⇒ **能裁决的只有组合层实盘净值**。
  **改净值门的阈值之前先算 2SE**：`2·√((1+SR²/2)/T)`，T = `nav_days/244`。
  变精密的只有两条路——拉长裁决窗口（T 1.98→7.16 年把 2SE 从 1.51 降到 0.79）
  或提高持仓名数（降厚尾，不是加腿）。要恢复硬门：显式传数字即可（判据代码未删）。
- **门槛的方向装反了（§70.24，缺陷 DT；2026-12-05）**：历史所有单因子门都是**择优器**
  （`min_excess_annual` / `min_excess_sharpe` / `min_train_abs_ic` / `min_train_icir` /
  `max_drawdown`，都在问「最好的够不够好」），但数据只在相反方向支持：
  151 条实测（研究口径，置换 2000 次）**择优无依据**（秩相关全在 +0.23 上下，
  top20 OOS 均值 10.7~18.7%、`p=0.009~0.19`，且 top10 反而低于 top20），
  **否决有依据**（按 val 超额年化取底 20%，OOS 均值 **−6.80%** vs 全池 **+7.30%**、
  `p=0.0005`；超额夏普 0.0010、绝对夏普 0.0030、超额回撤 0.0015）。
  分层后否决力**只属 weekly**（底 20% −13.91%、`p=0.026`），monthly 无效（+9.98% vs +13.06%）；
  半样本 Q5−Q1 五次二分 10/10 同号（中位 +17pp），这是比 p 值更硬的读数。
  ⇒ **落点不是把否决器装成交付硬门**（那会变成「对 80% 无条件放行」的另一种噪声分区），
  而是**候选池 → ML 样本过滤**：weekly 因子按 val 分位数剔除底 20%，
  **必须用分位数不用绝对值**（0.30/3%/0.5 没有跨窗稳定的分位含义）。判据脚本：
  `scripts/factor_selector_power.py`（`--val/--oos`，带口径守卫，退出码 2 拒绝跨口径出判读）。
  **自伤记录**：第一版把「理论最优 top-k」当观测值喂置换检验，48 个组合全部报 `0.0005`
  ——「全表同一个 p」就是判据没有分辨力的指纹，已写成回归测试。
  **已落地**（`449cb1f`）：`alphaagent/factor/stacking/veto.py` + `train_ml_composite.py`
  的 `--veto-val-pool / --veto-quantile / --veto-freq`（不传池子 = 完全不生效）。
  阈值唯一真源是模块常量 `VETO_KEEP_QUANTILE=0.20` / `VETO_FREQ="weekly"` /
  `VETO_FIELD="excess_annual"`；缺字段一律保留（缺失 ≠ 差）。
  **验收看 ML 组合层净值，不看单因子通过数**；消融实验尚未跑，现状是「可执行 + 方向有据」，
  不是「已验证有效」。生产口径 OOS 池仍未跑（现有读数全是研究口径）。
  **另一个已否掉的猜想**：`promotion_status` 不卡 ML——`collect_factor_entries` 只跳过
  `dropped_from_ml`，38 条 `pending_recheck` 早就在训练池里（所以不要为「只有 1 条 promoted」
  去批量重放，那是 5~8 小时的无效功）。
- **「效果太差」的读数本身没有分辨力（§70.25，缺陷 DU / DV；2026-12-05）**：86 个历史 ML run
  实测 OOS IC 中位 **6.2%**（80/86 为正）、绝对年化中位 **+21.6%**、**超额中位 −4.4%（48/86 负）**
  ⇒ 主语不是信号，是组合与基准（等权池）。两个口径级病根：
  **DU：裁决窗口中位只有 0.50 年**，`SE(年化超额) = σ_ann/√T` 中位 **50.7pp**，
  **84/86（98%）的 |z|<2**（`σ_ann = annual_return/sharpe`）；唯二过噪声底的两条
  （`phase1_icir` z=−6.81、`retrain_20261017_r12inc` z=−3.49）**方向都是负的**，
  与 DT「只有否决方向有据」同构。历史上被记住的 `+213.7%` / `−79.5%` 全是
  **92~183 天净值的年化**（年化把半年噪声放大 √2）。
  ⇒ **判读前先算 z**：`alphaagent/factor/stacking/resolution.py`
  （`resolution_stats` / `format_line`，阈值 `MIN_ABS_Z=2.0` 为模块常量，改它=改口径），
  `train_ml_composite.py` 会自动打印「组合超额分辨率」并把 `report["judgement_resolution"]` 落盘，
  **它不参与 `passed`**。|z|<2 的读数**可以记录、不得裁决**。
  要变精密只有两条路：拉长窗口（T 0.25→1.62 年把 SE 压到十几 pp）或**提高持仓名数降 σ_ann**
  （名数中位 6.5 ⇒ σ_ann 25%~77%；σ=25% 时要 2SE 收到 10pp 需 T≈6.3 年，
  **靠等数据救不回来，名数是唯一可控项**）。
  **DV：ML 门禁固定按 `freq=daily` 调仓**——`train_ml_composite.py` 取
  `default_research_spec(args.modes[0])["delivery_policy"]["production"]["engine_gate"]`，
  标准命令 `--modes technical fundamental` ⇒ `freq="daily"`，**静默覆盖
  `trading_config.GATE_FREQ="weekly"`**（那个「门禁周频」默认值从没在 ML 链路上生效过）。
  分层实测（滑点 10bps）：daily 52 个 run 年成本中位 **10.2%**、超额中位 **−17.4%**（36/52 负）；
  weekly 32 个 **4.9% / +11.9%**；monthly 2 个 **1.6% / +3.7%**。同一 run 内改 label 期限
  （`split_models_icir_20261030`，1d/5d/20d 各 56 折组）多空日均价差 **0.194% / 0.514% / 0.961%**
  ⇒ **5d 标签的信息量是 1d 的 2.65 倍，而门禁付的是日频成本**。
  `Spearman(年成本, 超额年化)=−0.278`，48 个亏损 run 里成本能单独解释的只有 11 个（23%）
  ⇒ 成本是贡献项不是全部。
  **但频率效应在存量语料里与窗口长度共线，不能直接读成「日频必然吃亏」**：短窗（≤200 天）
  daily n=43 −18.49% vs weekly n=2 −14.81%（层内差 3.7pp）；长窗（>200 天）daily n=9 +0.66%
  vs weekly n=30 +11.87%（11.2pp）——weekly 的 30/32 是长窗、daily 的 43/52 是短窗。
  秩偏相关（控制 IC 与窗口天数）**+0.3755** 与裸相关 **+0.3760** 几乎相同，但共线性下
  偏相关不可读成因果。反直觉读数：**daily 的 IC 中位 7.04% 反而高于 weekly 的 3.87%**，
  超额却差 29pp ⇒ 与「信号不差、组合层吃亏」一致，也可能只是短窗把同一个 σ 年化放大。
  **所以处置不是「改成 weekly」**，而是 2026-12-05 新增的 `--gate-freq {daily,weekly,monthly}`
  （`91095ab`）：同一条命令、同一面板、同一窗口、**只改 freq** 跑受控 A/B，看
  `excess_annual` + `excess_sharpe` + 分辨率 z 三项（对比脚本 `artifacts/_tmp/probe_ab_freq.py`）。
  存量 86 个 run 做不到这件事——它们是不同时段、不同 universe、不同超参。
  另：这些 run 的 `excess_annual` 全是**零滑点毛值**（`SLIPPAGE_BPS=0.0`，表里的年成本是另算的估算）。
- **「挑最好的那个 run」没有校正层（§70.26–§70.27，缺陷 DW；2026-12-05）**：DU 只管「单条读数够不够
  分辨力」，而本项目实际是「跑一堆组合挑最好的」——**这个动作需要另一把尺子，全仓没有**。
  对标：`mlfinlab` 有 `deflated_sharpe_ratio` + `minimum_track_record_length`；`vectorbt` 有
  `returns.metrics.deflated_sharpe_ratio` + `approx_exp_max_sharpe`；`metriq`(2026) 有
  `expected_max_sharpe_ratio` + HAC 置信区间；`pyfolio` 只有贝叶斯画图；**`qlib` 同样没有**
  （所以「对标 qlib」是「不比它差」，不是「够用」）。
  公式（vectorbt 写法）：`E[max SR] ≈ mean_SR + σ_SR·[(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))]`，
  γ=0.5772；PSR 的正态分量在正态/零基准下**恒等于** `SR_ann·√T/√(1+SR_ann²/2)`，
  代 DB 的 `SR=0.0757`/`D=7.16` 得 `z=0.2025` 与 DB 记的 `t_agg=0.2023` 到小数点后三位一致
  ⇒ DSR 不是新判据，是把 DB 那根骨头接上了多重比较。
  86 个 run 实测（σ_SR 用实测离散度）：超额夏普 `σ_SR=0.8251`、`E[max SR]=2.1196`（2.57σ），
  最好的 `20261028_122353_icir_push` 是 **2.2643**（T=0.25y）⇒ PSR 0.869、**DSR 0.529**；
  绝对夏普更糟：`E[max]=3.2316` 而实测最大值只有 2.9511。**86 个 run 里 DSR≥0.95 的 0 个。**
  MinTRL（α=5%，对 SR*=0）：夏普 0.50→**10.83 年**、0.75→4.82 年、1.50→1.21 年、
  1.88→0.78 年；现有裁决窗口中位 0.50 年 ⇒ 连最乐观情形都差 0.28 年。
  已实现 `alphaagent/factor/stacking/significance.py`（零依赖，正态 CDF 用 `math.erf`、
  分位数用二分法；`DSR_CONFIDENCE=0.95` 为模块常量）+ 10 个测试。
  交接方式：**已接入 `train_ml_composite`**（`--dsr-trials / --dsr-sr-std / --dsr-mean-sharpe`，
  给了才算、打印「超额夏普显著性」、落 `report["judgement_significance"]`，仍不入 `passed`）。
  **PBO / CSCV 也已实现**（`alphaagent/factor/stacking/pbo.py`，6 tests）：`cscv(perf, blocks=16)`
  返回 `{pbo, n_splits, oos_rank_median, logits}`，阈值 `PBO_MAX_ACCEPTABLE=0.2`。
  两条实测纪律：①**OOS 名次必须按升序**（1 = 最差）才与 `λ≤0 ⇒ 中位以下` 自洽，写成
  「1 = 最好」会让「真有优势」的矩阵报 PBO=1.000（我自己踩过，已写成方向测试）；
  ②**PBO 自己的采样误差与它要检测的效应同量级**（纯噪声 T=256/M=8/S=8，40 种子：
  均值 0.418、极值 0.029~0.957、**20% 的种子给出 <0.2**）⇒ 报 PBO 必须同时报 `n_splits` 与 T，
  单次 `PBO<0.2` 不是证据。
  **PBO 现在跑不了真实数据**：`artifacts/alphaagent/stacking/*/nav.parquet` 一个都没有
  （`nav_out_path` 是 §70.25 之后才加的）⇒ 它需要「同一批期间 × 多套参数」，
  存量 86 个 run 是不同窗口/universe/超参（与 DV 的共线性同源）。下一个 run 起 `nav.parquet`
  自动落盘，DV 的 `--gate-freq`、DT 的 veto 消融、名数 5/10/20 这三组 A/B 天然就是它的输入矩阵
  ——**先跑 A/B，再算 PBO；不要用 PBO 替代 A/B**（PBO 判「择优流程稳不稳」，A/B 判「这一项改动
  的方向」）。**行为改变只有一条**：停止用「最好的那个 run」做决策；能动的三件事是减少试验次数
  （先定假设）、提高名数降 σ、把裁决窗口拉到年为单位并固定口径。
  旁证（不是缺陷）：20d 那 54 条 fold 有 15 条多空价差为负、9 条「IC 正价差负」，
  全在 `blind_*`/`holdout` 这种**窗口极短 + 20 日重叠标签**的 run 上；1d/5d 的 112 条 fold 零冲突
  —— 看到「IC 正价差负」先看 fold 的 `n_days`，别先怀疑指标实现。
- **`max_abs_corr` 有两把尺子、一条死门（§70.28，缺陷 DX；2026-12-05）**：三门降级后重放 3 条
  旧 `engine_gate_failed` 记录 ⇒ **1 条 promoted（正式库 1→2）**、2 条死在 `max_cs_corr`
  （0.4115 / 0.6071）。露出来的墙是相关性门，而它有两处口径问题：
  ①**stage_one（0.5）与 stage_two（0.4）量的是同一个数**——`submit.py:974`
  `similarity_report = production_similarity`，两层读同一 dict 同一键 ⇒
  `max_abs_corr ∈ [0.40,0.50)` 的因子 stage_one 必过、stage_two 必死（实测 **43/152 = 28.3%**
  落在该区间）。看到「stage_one 过、stage_two 死在 `max_cs_corr`」不是 bug。
  ②**参照集随库单调膨胀 ⇒ 交付资格含入库顺序**：Spearman(入库序位, `max_abs_corr`)=**+0.2142**，
  第一批 38 个中位 **0.2755** vs 后续三段 0.3720/0.3414/0.3776（+10pp）；候选池实测
  p25/中位/p75/p95 = 0.2937/0.3480/0.4039/0.4646、max 0.4985（复现：`artifacts/_tmp/probe_dx_corr.py`）。
  **防呆**：`≥0.50` 的 0/152 是**定义性**的（进库即说明当时 <0.5），不是「候选线宽松」的证据。
  **处置：阈值 0.40/0.50 不动**——与 DQ/DM 不同，这个数值有固定含义（0.40 ⇒ 共享截面方差 16%），
  冗余本身就该拦，不是分位刻度问题。只做三件：订正 `StageOneCorrelation` docstring（它量的是
  **正式库**口径，原文写「候选池」与实现不符）、`_detect_replacement` 的裸 `0.4` 收口成
  `REPLACEMENT_CORR_TRIGGER`、把死门写进纪律。**待用户定调的两个口径选项**：stage_one 改量候选池
  冗余（`candidate_similarity` 已算好但只作诊断），或两档合并成单档 0.40。
- **DV 结案：频率不是那个病根（§70.29，2026-12-05）**：受控 A/B 已跑（同命令同面板同窗口，
  只改 `--gate-freq`；两臂 `oos_ic` **逐位相同 0.07403572240048577** ⇒ 口径守卫通过，只动了一个变量）。
  | 项 | daily A | weekly B | B−A |
  |---|---|---|---|
  | 超额年化 | −8.78% | −10.03% | **−1.25pp** |
  | 超额夏普 | 0.0015 | −0.0651 | −0.0666 |
  | 平均名数 | 4.90 | 7.30 | +2.40 |
  | 最大回撤 | −13.33% | −11.70% | +1.63pp |
  | `SE(超额)` | 54.38pp | 53.80pp | −0.58pp |
  | **z** | **−0.16** | **−0.19** | — |
  ⇒ **两臂都判不动**（差值只有 SE 的 2.3%；要判读需 T≈7400 年），**且点估计方向与 DV 假设相反**
  （weekly 更差）。存量语料里 daily −17.4% vs weekly +11.9% 的频率效应是窗口/universe/超参共线
  的产物，受控条件下不复现。**处置：ML 门禁 freq 保持 spec 默认 `daily` 不动**，
  `--gate-freq` 留作记录口径。
  **订正（2026-12-05 深夜，§70.29 四 / §70.30）：名数不是资本约束的影子。** arm C（只把资本
  10 万 → 100 万）实测名数 **4.90 → 5.00**（拒单 906 → 893），资本 ×10 几乎不改名数；
  真正的绑定约束是**买入段不复用现金**——`core/engine/simulate.py:232-244` 默认
  `sell_down_to_target=False`，名单内的老持仓既不卖也不减，买入段却仍按 `budget = pv·pct`
  全额下单 ⇒ 名单前半截吃光现金，后半截 `lots=0` 记 `现金不足/预算过小`。同一份 scores、
  同一窗口，只开该开关：名数 **4.88 → 9.84**（100 万下也正好 9.84，与资本无关）、拒单 906 → 456。
  ⇒ **纪律：任何「名数 / 分散度 / 换手」敏感性实验必须显式开 `sell_down_to_target=True`
  （+`reject_fallback=True`）并记录这两个开关**，否则量到的是拒单抖动，不是被研究变量的效应。
  这与红线#1 是同一机制的两端（满仓目标下「重复买入吃光现金」，降仓目标下「重复买入顶回满仓」）。
  **订正（2026-12-06，§70.31 / 缺陷 DY）：本节量到的「开 `sell_down` 才到 9.84 名」是绕过 bug，
  不是口径选择。**买入段已改为**无条件**增量预算（`pv·pct − 已持市值`）⇒ 修复后 default 臂
  与修复前 `sell_down` 臂**逐项相同**（9.84 名 / 456 拒单 / +52.42% / −10.29% / 1.52 / −11.49%），
  `top_n=20` 也真的吃到 19.68 名。上述「必须显式开 `sell_down`」的纪律**作废**；
  **2026-12-06 之前的净值读数是旧口径（名数 4.88、吃不满 top_n）**，不可与新数字同表。
  复现：`artifacts/_tmp/probe_ab_freq.py <A>/report.json <B>/report.json`；
  run 目录 `artifacts/alphaagent/stacking/ab_freq_{A_daily,B_weekly}` 与 `ab_name_C_cap1m`（均含 `nav.parquet`）。
- **门禁 A/B 不必重训：2 分钟探针 + 10 臂执行矩阵（§70.30，2026-12-05）**：
  `scripts/probe_gate_matrix.py` 直接读 panel parquet 的 8 列 + 既有 `scores.parquet`
  复刻 `engine_gate.py:374-405` 的 `bt_kwargs` 调 `run_backtest`，**对 arm A 的 nav 最大偏差
  = 0.00e+00**（名数/拒单/年化/夏普/回撤逐项吻合）。此前每次口径实验都要白等 18 分钟训练。
  10 臂读数（同窗口 T=0.504y，全表 |z| ≤ 0.30）：名数 4.88 / 9.84 / 12.11 / 24.06 各档下
  `SE(超额)` 只在 48~56pp 徘徊、无单调趋势 ⇒ **提高名数降的是绝对侧尾部（夏普 1.47→1.71、
  回撤 −13.33%→−9.88%），降不了超额跟踪误差**（超额方差压在等权小票池的 β 差上）。
  ⇒ **DU 的「提高名数 = 唯一可控项」只对绝对口径成立**；点估计最好的一臂
  （`top_n=20 + 资本 100 万`：超额 −7.69%→−2.16%、超额夏普 0.031→0.167）z=−0.04 判不动，
  只能作为下一轮正式 A/B 的候选假设。
  **两条实现坑**：`scores.parquet` 的 `code` 是 6 位数字、引擎面板 `instrument` 是 `000001.SZ`
  （不对齐直接报「所选区间/股票池内没有数据」）；门禁读的是 `result["metrics"]`
  （含 `超额年化`/`超额夏普`），不是 `compute_metrics(nav)`。
- **买入段「整额预算」是硬错误：`top_n=10` 实际吃不满名数（§70.31，缺陷 DY；2026-12-06 已修）**：
  旧买入段 `budget = pv·pct` **不扣已持市值**（且只在 `sell_down_to_target=True` 时才扣），
  名单内老持仓每天被追买、现金在前半截吃光 ⇒ 名数 ≈ top_n/2、拒单 `现金不足` ≈ 7.3 次/日
  （`trades.num_hold` 4.88 / 拒单 906 → 修复后 9.84 / 456，这两项读 engine 自报值，与价格表无关）。
  **权重层的两组数字（修复前 6.23× / HHI 0.6108 / 名数 3.95、修复后 2.32× / 0.1835 / 8.51）
  已作废（§70.34 / 缺陷 EA）**：`probe_weight_drift.py` 把 `positions_history[i]` 与
  **全panel** 的 `close_wide.index[i]` 配对，而 `positions_history` 只有 val 窗口的 125 条
  ⇒ 第 i 天的持仓乘的是 2021 年价格、净值却来自 2024 年，除出来的不是权重。
  按 `nav.index` 重测的真实读数：**最大权重/目标 1.02×（p95 1.10×）、超配票数 0、
  HHI 0.0891（等权 10 名 = 0.10）、名数 10.00** ⇒ 修复后就是标准等权满仓组合，
  既无集中度问题也无「上涨漂移吃掉权重」问题。
  **修复**：股票腿、基金腿、`core/paper/rebalance.py` 三处买入预算**无条件**改为
  `pv·pct − 已持市值`（`budget<=0` 直接跳过、不记拒单）；`sell_down_to_target` 保留「只减仓」原义。
  **修复后同窗口读数**：default = 9.84 名 / 456 拒单 / +52.42% / 超额 −10.29% / 夏普 1.52 /
  −11.49%，且与修复前 `sell_down` 臂逐项相同（⇒ 满仓口径下减仓段本就冗余）；
  `n20_cap1m` 从 8.07 → **19.68 名**（不再需要 `reject_fallback` 凑数）。
  **超额变更差、绝对侧变好**（−7.69% → −10.29%，夏普 1.47 → 1.52）；z 仍 −0.21 判不动。
  **原「残留：最大权重 2.32×、`weight_band` 收窄需单独 A/B」已撤销**（那是上面那个错位探针的
  产物）：实测漂移只有 1.02×，远够不着 `weight_band` 的触发线（= 目标 + band = **2.5× 目标**），
  打开 `sell_down_to_target` 并把 band 从 0.15 扫到 0.00，读数逐位不变（§70.34）。
  复现：`artifacts\_tmp\probe_weight_true.py`（正确版）、`artifacts\_tmp\probe_trim_band.py`、
  `scripts\probe_gate_matrix.py`。
- **口径分叉的第一手读数（§70.19，2026-12-05）**：同一批 151 个因子、同一 val 窗口，
  「研究脚本 aq0/st_mask=False」非回撤门通过 **40/151**、超额中位 **+1.59%**；
  「生产交付 aq0.2/st_mask=True」只有 **19/151**、超额中位 **−11.48%**，名单交集 **11**。
  平均持仓名数 **4.5 → 3.6**（145/151 变少）。⇒ 看到「脚本里过得多、实盘没货」先查尺子：
  `scripts/engine_gate_full_pool.py --amount-q 0.2 --st-mask 1` 才是交付口径（逐位复现
  submit 读数，`sml_fsirev_atc3` +0.0534/−0.4567/0.987）。**默认参数的全池数字不得与
  registry 的 submit 值同表比较。**

**改动下列任一处之前，先过一遍索引里的 24 条复核问**（变更后极易再次踩坑）：

| 改动对象 | 高风险点（对应缺陷编号） |
|---|---|
| `excess_annual` / 年化口径 | 窗口长度是第一号放大器（AX / BD）；分母是 244 交易日不是日历天（BB） |
| `benchmark` 定义 | 等权池非指数，小票行情下基准被拉到年化 72%（BT）；`bench_metrics` 未落盘（BU） |
| `excess_sharpe` / 显著性判据 | 有解析上界 `t_max=√(2T)`，短窗口下数学上不可能显著（CS / BC）；对偏度不敏感（BO）；**86 个 run 实算 `t` 最大只有 +0.940，Bonferroni 阈值 3.440 > `t_max` 上界 2.308 ⇒ 结构上不可能显著（DA）**；**恒等式 `t_agg = SR·√D/√(1+SR²/2)` 与窗口切法无关，D 固定时「多跑实验」不增加统计功效（DB）—— 当前 `SR=0.0757`/`D=7.16` 年 ⇒ `t_agg=0.2023`，要显著需 `SR=0.68`（9.0 倍）或 474 年数据（66 倍）** |
| 准入门槛 | 必须同时检查 `folds`（CA）与基准公允性（BW）；新判据先验增量（CT）；`min4>0` 只在 92 子集上验过，全池中位从 +0.2248 掉到 +0.1229（CZ） |
| 任何 `run_engine_gate` 调用 | 必传 `ruler_source` + `ruler_extra{st_mask, materialize}`，否则口径不可追溯（CQ / CR / CE）；`gate.thresholds` 只落 6 个键，`min_window_days`/`min_folds`/`top_n`/`freq`/`amount_q` 全缺（CY）；**口径落库已修（DL，§70.10）：新增 `_gate_caliber_patch` 统一打包 `ruler`/`thresholds`/`diagnostics`，退出路径（`_eg_metrics_patch`，133 条走它）、val 入库段、test 入库段三处调用 ⇒ 从此每条记录带 `engine_gate_ruler` / `engine_gate_test_ruler`。但存量 133+1 条不回填（`ruler` 不可反推、`artifacts/` 不进 git），`engine_gate_ruler` 缺失即口径未知** |
| **跨来源对账数字前** | 先确认两边是同一把尺子：`materialize` 一维在 val 上差 **+23.8pp**、在 OOS 上差 **−22.9pp**（同一因子、`split_aware` vs `full`），**符号跟窗口翻**，不是常数偏移（§68.8）。根因已定论（**AJ**，§70）：`split_aware` 把 train/val/test 分段求值，段首 `min(window-1,段长)` 天历史被截断；实测「分段+带前置历史」与「全量物化」**逐点完全相同**（6/6 因子 0 行差）⇒ **分段没有任何防前视作用**，纯损伤；val 段 484 天里 20/152 因子过半天数不真实、1 个整段。**已修 `938bbf8`**（方案 C：删分段、一次全量求值，`_materialize_for_submit`），2026-12-05 之后两条链路（submit / 全池脚本）的差只剩 `st_mask` 一项——**跨 2026-12-05 的 registry 记录不可直接比较，先看 `ruler.materialize` 标签** |
| 换手 / 成本估算 | `avg_daily_turnover` 是**每次调仓单边换手**，非日均（BN）；成本第一驱动是年调仓次数（CD） |
| 回撤类门槛 | 选股层判别力弱，且 `max_drawdown=0.30` 落在支撑集之内（AM / AN）；**位置错但对象没错：方差分解窗口只解释 12.8%、因子之间 87.2%，跨窗 Spearman +0.251 —— 回撤是这批因子里样本外最稳的量，错的是阈值 0.30（val 的 p95 已是 −0.314，连 95 分位都过不了），不是「量了窗口」（DM，§70.11 已订正早期说法）。净贡献只有 3/151 且两窗互不相交；早期记的「42 倍」在盘产物里复现不出来，同窗口同口径是 6.3 倍**。**当前口径全池 n=151 的终局读数（§70.12/§70.13）：通过 26/151，`max_drawdown` 净挡 37 个，被单独挡下的超额中位 +22.00%（全 37 个正超额、月度胜率中位 0.591）而放行的 +29.74%；判定力全在 `excess_annual`+`excess_sharpe`（放行 63 个 63/63 正超额中位 +23.56% vs 挡下 88 个中位 −6.74%、仅 32/88 正）。「换成超额回撤」已被实测否掉（§70.13）：`abs(超额最大回撤)` 与超额年化 Spearman −0.7121，比绝对回撤 −0.5762 更反向（两者互相关 +0.7523，几乎同一件事）⇒ 任何「回撤≤阈值」在这批因子上就是「收益≥某值」。**val 段同口径补齐（§70.14，2026-12-05）后结论更硬：val 的 `abs(max_drawdown)` p5 = 0.3138 > 0.30 ⇒ 阈值落在 val 分布的左尾之外，val 只通过 5/151（回撤先卡掉 96%，别的门根本轮不到出手）；同一个 0.30 在 val 是「前 4%」、在 OOS 是「前 25%」，阈值没有跨窗稳定的分位含义。判别方向两窗一致：被回撤单独挡下的 val 35 个全正超额、中位 +22.55%（放行 5 个 +23.97%，差 1.4pp），OOS 37 个全正超额、中位 +22.00%（放行 +29.74%）。Plan B 的否证在两窗同向（val −0.7264 vs −0.6700，OOS −0.7121 vs −0.5762）。降级为记录后两窗通过率 40/151 与 63/151，**跨窗同时通过从 3 个变成 21 个且 21/21 两窗同号为正**（val 中位 +21.28% / OOS +29.98%），这正是「效果太差」在单因子交付层的直接解释；**但 21/21 是「两窗都过门」子集内的选择效应（§70.23 / 缺陷 DS：全池 `P(OOS>0|val>0)=69.1%` vs 基线 `62.9%`，`p=0.148`），只能读作「名单变长」，不能读作「名单变准」**。`abs(DD)` 跨窗 Spearman 本轮重算 +0.2510，与 DM 用旧盘产物测的 +0.2510 完全一致 ⇒ 回撤测量本身没问题，错的是刻度**。正解是回撤降级为记录、风险交下游仓位管理；`max_excess_drawdown` 字段（`7775dd4`）默认 `None` 仅作可选。**处置已实施（§70.15，2026-12-05 用户定调 B 档）：`EngineGateCriteria.max_drawdown` 默认由 0.30 改为 `None` ⇒ 门禁只记录不裁决**（回撤照算照落盘，`thresholds` 恒写 `None` 以便区分「没量」与「没超」；显式传 `0.30` 立刻恢复老口径，判据代码未删、双向测试锁死）；prompt 同步改渲染「回撤仅记录、不裁决」（四份黄金基线各 1 个变更块，同一行 +17 字符），前端表单留空 → spec 归一为 `None`（**空串被当 0 会把阈值变得更狠**，这是本路线唯一真陷阱），`GATE_MAX_DRAWDOWN=0.30` 保留为「恢复硬门时的参照值」而不再是默认。存量 registry 不回填，下一次 submit 或 `promote_candidates.py --all` 才会改写状态（**`rescreen_candidate_pool.py` 不跑引擎**，只重放候选池判据，纠正见 §70.16）；真实库那 22 条 `engine_gate_failed` 已按两窗实测重放（§70.16）：旧口径 0/21(val)、2/21(OOS)，新口径 3/21、8/21，**跨窗同时通过 2 个**（`conclvl_unstarted_diverge`、`sml_fsirev_atc3`）——死因是叠加的，单点修复不该期待大翻身。**降级后回撤的唯一去处是账户仓位**（`DEFAULT_RISK["equity_weight"]` 默认 `1.0` = 满仓 = 关；反推表与打开命令见 §70.17：`set_equity_weight.py --target-dd 0.20 --hist-dd 0.467 --account-id N --apply`，`reject_fallback` 须同时开并核对实际仓位）|
| **换手 / 持仓重叠门槛（已修）** | `min_daily_overlap` 名义是持仓重叠（BV：其实是相邻调仓重叠），实质是换手门槛且方向反了：被拒组换手 0.74、超额中位 +9.79%；留下的换手 0.28、超额 −4.52%（OOS，p=0.0037，净增量 21/151）。**已修 `e29a81a`（2026-12-05 05:30）：0.5 → 0**，现 `DEFAULT_RESEARCH_SPEC` 与 `trading_config.GATE_MIN_DAILY_OVERLAP` 都是 0.0，今天重跑 `hold_overlap` 出现 0 次。2026-12-05 补独立旁证（§70.11 七）：固定种子各取 20 个、0/10/20bps 三档滑点重跑，两组差额 +15.43 / +15.64 / +15.19pp **几乎不随滑点收窄**，被拒组 20bps 下超额中位仍 +8.85% ⇒ 修的是净 alpha 不是零滑点幻觉。**遗留两条真问题**：①本项目无独立成本核算层（成本塞在成交价里 ⇒ 成本与选股耦合，扫滑点时会改成交路径：`sml_insz_atc5z_ffz40_nema` 在 10bps 下超额反而 +4.66pp，20bps 拖累=10bps 的 1.945 倍。**已用事后分账补上（§70.32 / 缺陷 DZ）：`scripts/probe_trade_cost.py` 读 `trades_detail.fee` + 零成本重跑，实测默认口径年化成本 8.36%、成本拖累超额 −3.44pp；引擎本身仍未重构**）；②`avg_daily_turnover` 与实际成交量比中位仅 0.455（p10 2.52 / p90 24.89 单位/年）⇒ 用它估成本平均高估一倍、离散度 10 倍（BN 之外的第二层错位） |
| **单因子 val→OOS 排序** | 秩相关只有 +0.14~+0.22、符号一致 53~58%、top20 重叠 5/20（随机 2.6）、通过名单交集为空 ⇒ **单个窗口的 gate 排序没有样本外依据**；`min4` 当排名列在同口径下只买到 3.8pp 且两组都为负（§69.1 / §69.3）。**秩相关虽弱但方向可用，且只在「否决」一侧**（§70.24 / DT：底 20% 剔除在 weekly 有效、择优选顶无效） |
| **分箱塌缩 / `collapse_ratio` / `long_group_annual_excess_return`** | `collapse_ratio` 原先只在「已判不可用」分支返回，让两处写着 30% 的门槛实际生效于 50%（**DF**）；`annualized_long_group_excess_return` 用 `duplicates="drop"` + `rank(method="first")` 把常数簇伪造成十分位，100% 塌缩的因子报出 **59.3%**（**DG**）；前端「年化超额」排序列的 COALESCE 恒回退到该毛值量（0/152 有主键，**DH**）；「逐日 <10 组」与 stage_one 的 `decile_bins<8` 是两个不同口径（**DI**）；`GATED_SIGNAL`「每一次合法调用都必然塌缩」被候选池否证（4 塌缩 / 2 不塌缩，分水岭是下游 `WMA` 窗口，**DE**）——`_precheck` 已改为只拦「门控输出上一个跨时间平滑都没有」的结构必然情形，带平滑的降级为告警交 `collapse_ratio` 实测，静态判据不再替测量下结论（§67.3.1） |
| **任何新写的判据 / 检测器** | 必须测**反方向**失效（㉕）：GBK 字节有 9.2% 是合法 UTF-8（CV）；我自造的字符打分把 2 个正常文件判成 GBK，准备写坏（CW） |
| **定实验方案之前** | 先算 `t_max_theoretical = SR·√D/√(1+SR²/2)`（SR 用当前最好观测值、D 用数据覆盖年数）。小于 1.645 则这套方案无论怎么跑都不可能显著（DB）——本项目算出 1.4437 < 1.645，**在 7.16 年数据上数学不可能产出显著结论** |


## 依赖

见 `requirements-alphaagent.txt`：agentscope, openai, numba, jieba。