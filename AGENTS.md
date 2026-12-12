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

# 两个 run 的口径/读数做差并判读「能不能同表比」（§70.151；退出码 0=可比，2=口径不同）
.venv\Scripts\python.exe scripts\diff_run_caliber.py <runA> <runB>   # --list 列最近的 run

# 从落盘 nav.parquet 回算某个 run 的 σ/SE/z（§70.201；退出码 0=已出数，2=口径未知被拒）
.venv\Scripts\python.exe scripts\recompute_resolution.py <run|--all>   # 缺口径键即拒绝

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
> 缓存建好后同口径请求直接命中（3~4.5 秒），**建缓存时 start 取早于实际请求**
> （如训练要 2023-04-25 就建 2023-04-01），这样以后任何更晚的 start 都能命中。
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
>    **`keep_columns` 不参与缓存签名**（2026-12-13 订正，此前此处写「参与签名」与实现不符）：
>    真签名是 `cnequity._facet_signature(focus_facets)`，命中判定只比 **数据面签名 +
>    `start/end` + `include_fundamentals` + 请求列 ⊆ 缓存 schema 列名**（`_find_cached_panel`
>    的 ①②③ 三步）。所以往 `keep_columns` 里加一列**不会**触发重建——只要那份缓存
>    schema 里本来就有这一列（6 年全量 `..._all` 有 232 列，`open`/`turnover` 都在）。
>    真正会 miss 的是**请求列不在该缓存列集里**（典型是聚焦面缓存只存本面列）；缺的执行/
>    中性化必需列由加载器自动补，所以固定用 `("close","amount")` 仍然是最省事的写法，
>    但理由不是签名，是「少物化」。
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
> 动态触发调仓 / QP 换手惩罚 / 持仓惯性 / 低 β 选股 / 组合内加权（`risk_parity` 实现已修，
> 2026-12-13 见 `docs/audit_platform_20261213.md` §1.12——修前目标错+SLSQP 就地假收敛，静默退化
> 等权；**修好只说明当年那些读数不是代码缺陷，加权方向本身仍在本清单之列**）/
> ETF 动量轮动 / 转债低价轮动 / 期权 put spread（须做相位扫描）/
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
- **为什么**：独立控制台窗口被误关 = 后端被杀，monitor 空等 5 分钟；**重启会把已 stop 的
  run 复活成 `running`**。
- 标准调用：

```powershell
D:\Quant\quant_ui\.venv\Scripts\python.exe C:\Users\zhoubw\Desktop\quant\overnight_mining_monitor.v2.py `
  --repo D:\Quant\quant_ui --research-mode report --deadline 07:00 --max-turns 8 --backend-hidden
```

## 关键文档指针

- `docs/alphaagent_architecture.md` — 核心流程（启动链路/挖掘循环/三层约束/认知层升级/评估引擎/入库两阶段/候选库管理/因子中台/研究记忆）、评估档位推断、REST API 全表、关键设计决策、聚宽 JQ Shim 兼容层。**改这些模块前先读它。**
- `docs/disk_footprint_hygiene.md` — 磁盘占用卫生：真实占用口径（junction 会造成 124GB 假占用）、
  四类可回收项、周清理流程与工具（`disk_report.py` / `clean_panel_cache.py` / `log_archive.py` /
  `worktree.ps1`）、`git worktree remove` 留 junction 空壳等五个已踩的坑。**盘满或要做 worktree 前读它。**
- `docs/specs/` — 各功能 spec（如 `alphaagent_mine_precheck_spec.md`、`alphaagent_prompt_contradictions_repair_spec_v2.md` 等）。
- 门槛数值唯一真源在代码：`delivery_criteria.DeliveryCriteria`（由 research_spec 注入），prompt 渲染（`to_prompt_text()`）同源，杜绝口径漂移。

### 效果诊断与缺陷索引（改判定/指标/准入门槛前必读）

- `docs/alphaagent_defect_index.md` — **340 个已定位缺陷**（编号 / 描述 / 最终状态 / 正文行号）
  ＋ **24 条复核问**。**生成物，不要手改**：正文改了跑
  `.venv\Scripts\python.exe scripts\gen_defect_index.py` 重新生成，
  `--check` 校验一致性。**写文档时别把两字母大写词（如 `IC`）放进表格首列**——
  索引生成器会把 `| **XX** |` 形状的表行当缺陷编号收进去。缺陷状态注记写在标题括号里时
  **要留 `，YYYY-MM-DD 已修` 这个形状**（描述取标记之前的正文，标记后面那段日期只作注记）。
- **存量相似度体检把结论写死在代码里：「存量 similarity 恒 0、该判据已失效」在 137/152 条测到正相关的库里印了三份（§70.299，缺陷 PI，2026-12-13 已修）**：`scripts/orthogonality_parity_audit.py` 的 `stored_similarity_audit` 三处病。**病 1**：`note` 是一句**硬编码断言**（「候选入库时正式库为空 -> 存量 similarity 恒 0，不能作为重筛判决依据；rescreen 用它做 corr 判定 = 该判据对存量失效」），不读任何计数——盘上现存 **3 份**报告（`orthogonality_parity_20260925_122945/124205/125355.json`，n=3/35/35）**`all_zero` 全是 `False`** 却都带着这句话；今天的 `candidate_main` 152 条里 **137 条测到正相关**（min **0.0136** / 中位 **0.3573** / max **0.4985**）也照样印。**病 2**：`all_zero` 用 `(v or 0) == 0` 读 ⇒ `None` / 缺键 / `False` 全被折成 0，「一条都没测到」与「全部测到且都是 0」输出同一个 `True`，空库更直接 `all([]) == True`。**病 3**：段里没有分母，§70.288 那个「15 条哨兵」的结论在盘上无法复算。**处置**：唯一实现 `stored_similarity_readout(registry)` 逐条走 `delivery_checker.corr_readout`（**不再自己判 `0.0`**），`all_zero` 换三态 `measured_all_zero`（`n_measured == 0` 时只能 `None`），旧公式读数留档成 `declared_all_zero`；`note` 由 `_stored_note()` 从计数生成（空库 / 全没测到 / 测到且全 0 / 测到且可用四种话，把原因分布、分子分母、中位数写进同一句）；新增 `basis`/`measured_basis`/`n_measured`/`n_unmeasured`/`unmeasured_reasons`/`measured_min/p50/max`（真 `statistics.median`）与逐条 `pairs`（`stored_measured`/`stored_value`/`stored_unmeasured_reason`/`stored_basis`）。**修后同语料**：`candidate_main` **152 条 / 测到 137 / 未测到 15**（`legacy_zero_sentinel_no_neighbor`=15）、中位 0.3573 ⇒ note 变成「**137/152 条测到 … 存量 similarity 对这批名字可用**；不能作依据的只是那 15 条」；`production_main` **2 条 / 1 测到 0.3995 / 1 哨兵**（`m_comb_skew_std_kurt120_volg`，与 §70.288 逐条对齐）；空库修后 `measured_all_zero=None` 且明说「没有读数」。**未动**：阈值、`corr_readout` 裁决、两档门、盘上 3 份既有报告（`artifacts/` 不进 git 且早于本轮）⇒ §70.53 四窗基线不用重跑。回归 `tests/test_orthogonality_parity_stored.py`（**19 项**：三态判决 4 / 留档 2 / 缺段与坏条目 2 / 哨兵 2 / `bool` 非读数 1 / note 四态 3 / 分母与出处 3 / 源码结构锁 2），相关组 **156 项全绿**。**纪律 421**：**结论字符串不许写死**——凡是 `note`/`conclusion`/`verdict_text` 与读数同段并存，那句话必须由计数生成；判据是「把读数改成相反值，这句话会不会跟着变」，不变的就是装饰不是结论。**纪律 422**：**空集上的 `all()` / `any()` 不是判定**——`all([]) == True` 是语言默认值不是读数；聚合前先数分母，分母为 `0` 只能回第三态（`None`），`(v or 0)` 这类兜底在聚合里一律禁止。
- `docs/alphaagent_effect_diagnosis_20261203.md` — 诊断正文（39.7k 行，§1–§70.299）。
  **读之前先看索引**，别从第一行读。
- **样本外过拟合审计只有一个硬编码状态词：「一条都没审到」在 174 个 run 里被印成 68 次「无嫌疑」（§70.298，缺陷 PH，2026-12-13 已修）**：`run_summary.overfit_audit` 三处病同时错位。**病 1**：`"status": "partial"` 是写侧**硬编码字面量**，真语料 **174/174** 份同值 ⇒ 读不出信息、不在任何词表里、评分卡从不读（`run_metrics.py` 里 `status` 零命中）。**病 2**：`overfit_suspected` 发布形态是 `bool`，而它由 `matched_candidates` 是否非空决定能不能算 ⇒ **68/174（39.1%）空审计全部印「无嫌疑」**，归属 `no_val_coverage` **59**（`unique_val_evaluated == 0`，验证窗一次都没评过=结构性不可能审计）/ `ic_unmeasured` **6**（有 val 读数但表达式指纹没配上对：`1ecd976f8bb6` 192/1、`20260925_192327_bench_3e24df8` 133/1、`5a9487d7a2c2` 48/2、`b2f3c460fffe` 327/2、`bc0090d8255b` 37/3、`d27d37aab8c9` 66/1）/ `no_eval` **3**；机制在 `b2f3c460fffe` 可复现（2 条 `eval_on_val_set`，一条 `ok:false` 无 `split`、一条 `ok:true` 且 `summary.ic=0.0263`，训练侧评过 327 个表达式，却因验证侧表达式文本没拿到训练侧哈希伴侣而 0 匹配）。**病 3**：段里没有分母，`matched/unique_train_evaluated` 中位只有 **1.23%（p25 0.31%/max 11.8%）** ⇒ run 级结论建立在约 1% 覆盖上而盘上看不出来；`selection_bias_warning` 只数 `len(val_attempts) > 1`（104/70），名字里的 "bias" 既无测量也无次数。**处置**：新建唯一实现 `alphaagent/factor/mining/overfit_audit.py`（状态词表 **5 值可枚举** `audited/no_val_coverage/no_train_val_overlap/ic_unmeasured/no_eval`、`resolve_status` 顺序=先问能不能审再问审到没有、判决 **三态** `True/False/None`、出处 `status_source`=`run_summary`/`derived_from_counts`、`coverage_basis`/`verdict_criterion`/`thresholds` 随读数落盘、`finite_float`+`count_of` 两个收口——`bool` 不是读数、`0.0` 如实返回、计数量必须整值）；写侧换 `audit_row`+`audit_block`（判据一字未改，只拆 falsy 陷阱：`bool(train_ic and …)`/`not val_ic` 把真 `0.0` 当缺失、`NaN` 过 `isinstance(x,float)` 闸后所有比较为 `False` 印「无嫌疑」且 `round(val/train,6)` 写出 **非法严格 JSON**、`bool` 是 `int` 子类也能过闸、`|train_ic|=1e-9` 让 `ic_retention` 印 `50000000.0` ⇒ 新常量 `RETENTION_MIN_ABS_TRAIN_IC=1e-6`；IC 读不动的配对计入 `n_ic_unmeasured` 不再静默丢行）；读侧 `read_audit` **当场反推、不回填共享语料**，`run_metrics` 漏斗段从 `bool(oa.get("overfit_suspected", False))` 换成 `audit["overfit_suspected"]` 并新增 8 个键；`benchmark_agent_run.py` 由二分改**四路**（`是 [!]`/`否 [OK]`/`—（未审计到：status=…）`/`N/A（旧评分卡无此读数）`）。**修后同语料**：状态 `audited` **106** / `no_val_coverage` **59** / `ic_unmeasured` **6** / `no_eval` **3**（出处 174/174 反推），判决 `True` **30** / `False` **76** / `None` **68**，**30 个真阳性一个没被吞**；`matched_candidates` 618 行逐行对拍修前公式 **618/618 逐位相同（0 diff）** ⇒ 判据没动、动的是第三态；副本重算 scorecard 逐例吻合。**未动**：`min_train_abs_ic=0.02`/`min_val_abs_ic=0.015`/「衰减 90% 或符号翻转」、存量 174 份 `run_summary.json` 与 263 份 `scorecard.json` 不回填、`backend/alphaagent_service.py` 原样转发整段 ⇒ §70.53 四窗基线不用重跑。回归 `tests/test_overfit_audit_status.py`（**65 项**），相关组 **333 项全绿**（3 skip）。**纪律 419**：可能「没测到」的量不许用布尔量发布——布尔只有两格，缺测必然被折进其中一侧，这里折进了读者最愿意相信的「无嫌疑」；发布形态必须是三态＋可枚举状态词，且状态词要说清「为什么没测到」。**纪律 420**：结论字段与证据字段必须一起走——`overfit_suspected` 与 `matched_candidates` 同段并存，但读侧只读结论从不看证据长度，「证据为空」推不翻结论；判据是「拿掉证据字段后这条结论还能不能重算」，不能就必须读侧现算。
- **评分卡的漏斗是手抄白名单：16 个计数器只搬了 4 个，同一个「入库候选数」两个口径互相打脸（§70.297，缺陷 PG，2026-12-13 已修）**：`_parse_steps` 返回 **16 个计数器**（`stage_one_pass/fail`、`gate_pass/fail`、`gate_fail_after_store`、`stage_two_pass/fail`、`blind_pass/fail`、`review_pass/revise/reject/none`、`ortho_pass/fail/skip`、`promoted`），而 `generate_scorecard` 的 `"funnel"` 段是**手抄的 4 个键**⇒ 12 个在盘上一次都没出现。重算 174 份 `run_summary.json`（副本）取到的非零格：`blind_fail` **165** 个 run、`blind_pass` **83**、`gate_fail_after_store` **12**、`stage_two_fail` 11、`review_revise` 8、`stage_two_pass` 1——盲测段**没有分母**、入库后失败那一级整段空白。第二病（上一轮的量没出门）：§70.296 刚在 `run_summary.candidate_funnel` 里补的 `val_to_candidate_rate` / `candidate_to_production_rate` / `train_to_val_rate*` / `unique_val_*` / `auto_rescue`，评分卡**一个都没转发**（174 份重算 0/174，而 run_summary 里都在）。第三病（一个名字两个口径）：`headline.candidate_stored` 读 `m["stored_candidate"]`（**工具结果口径**）、`funnel.candidate_stored` 读 `candidate_funnel`（**提交记录口径**）⇒ 12 个 run `funnel ∈ {1,2}` 而 `headline == 0`（**不一致 12/174，100%**），那 12 个恰好就是 `gate_fail_after_store > 0` 的同一批（14 条记录在引擎门失败后入库、`gate_pass == 0` ⇒ 工具结果侧结构上数不到），于是 `cost_per_candidate_k_tokens = None` **174/174**，而这 12 个 run 每个都有实测 token（4,695.6 / 3,448.1 / 8,610.0 / 18,788.6 / 6,108.4 / 14,528.9 / 4,705.5 / 6,541.2 / 11,495.9 / 1,638.9 / 3,327.3 / 3,737.6 千 token/候选）。**处置**：`funnel` 改 `**_stage_block,` **整体摊开**（`_parse_steps` 加键自动到场）；唯一实现 `run_metrics.stored_record_counts(run_dir, summary=None)`（`bool`/非数/`nan`/`inf`/负数不是计数，`0` 如实返回，带 `*_source` = `submit_records` / `unmeasured`），评分卡漏斗、评分卡头条、`bench/extended_metrics.py` 成本段三处共用；**记录口径缺测**才退工具结果口径**并改出处**（`offline_tool_results`），修前的无条件 `or 0` 让「两个口径都没数到」与「真的一个都没入库」同形；`headline` 改成记录口径并同落 `candidate_stored_source` / `candidate_stored_self` / `production_stored`；成本段加 `cost_in_candidate_stored(_source)` / `cost_in_tokens_k`，`cost_per_candidate_k_tokens` / `cost_per_prod_k` 只在分母**正整数**时出数（修前 `prod` 分支拿候选数当正式库成本分母、`0.0` 冒充「免费」）。**修后同语料**：16 个计数器全部到场、候选链转发 **174/174**、头条与漏斗不一致 **0/174**（12 个候选 run 出处全 `submit_records`、候选数逐位相同）、`cost_per_candidate_k_tokens` 在那 12 个 run 上第一次出数，其余 162 个仍 `None`（**真的没有候选**，分母为 0 ⇒ 该指标不可定义，这是正确读数）。**未动**：存量 263 份 `scorecard.json` 一个不回填（`generate_scorecard` 会写进 run 目录、共享语料只读；且它们全早于 2026-12-09，无法证明写侧缺陷，只能在副本上重算取证）、16 个计数器的语义、`METRIC_SPECS` 阈值与 `det`、`bench/compare.py` 的 `_MOTHER_FUNNEL_FINGERPRINT`（只比 4 个键，比较器只需这 4 个）⇒ §70.53 四窗基线不用重跑。回归 `tests/test_scorecard_funnel_whitelist.py`（**34 项**：16 计数器逐个到场 / 派生量在场 / §70.296 链路转发 / `stored_record_counts` 的 7 格非法输入真值表 / 记录口径与回落 / 成本与头条共用口径 / token 缺测时成本 `None` / 三条源码结构锁），`tests/test_run_scorecard.py` 夹具按 §70.294 口径补 `split` 与 `expression_sha256`（**修前那条用例在没有本轮改动时也是红的**），相关组 **750 项全绿**（2 skip）。复现 `testtmp/_r55_verify.py`。**纪律 417**：中间层白名单是缺陷指纹——产出一侧有两套键（解析器 / 写入器）时转发段必须**整体摊开**，「我列了 4 个我关心的」会把新键静默挡在门外，而挡在门外的表现与「这个事件从来没发生」在盘上同形；**纪律 418**：同一个名字在两张表里各读一个母体时，要么改名、要么两张表都带出处——`headline=0` 与 `funnel=1` 并存 12 个 run，下游拿哪张表都能算出一个「合理」的率，错的那个不报错，只让成本效率永久为空。
- **候选漏斗最后一级三处病：幽灵键让「补交候选」结构性恒为 0、计数被写成 bool、比值跨母体（§70.296，缺陷 PF，2026-12-13 已修）**：
  `rescue_unsubmitted_promising` 读的是 `out.get("candidate")`，而 `delivery/submit.py` 只写
  `candidate_stored`（`stored=True` 在 L1821，其余五个出口 `candidate_stored=False`）⇒ 175 份
  `run_summary.json` 里 `candidate_stored` **int 175/175、bool 0 次**，那个键**永远不在场**，
  候选数结构性恒 `0`。第二病（同族，潜伏但可达）：调用处
  `if _rescue_stat.get("stored"): production_stored = True` 把 `sum(...)` 的 int 计数器**写成 bool**
  ⇒ N 次入库塌成 `True`，`val_to_production_rate` 的分子成了布尔量。第三病：`production_stored`
  数的是**提交记录**、`len(val_attempts)` 数的是**唯一表达式** ⇒ 比值可以 **>1**；真正同母体的
  那一级（候选 → 正式）**根本没有字段**。**真语料一手读数**：`production_stored` 直方图 `{0:175}`
  ⇒ 救援分支从未真跑（潜伏）；`val_to_production_rate` 115 个是数值且**全部 `0.0`**、60 个 `None`；
  `steps.log` 里 `auto_submit_rescue` **69 行 / 27 run**，`stored=False candidate=False` 69/69、
  `skipped=-` 69、`error=` 全是 `stage_one_failed:<判据>`（`avg_rebalance_side_turnover=1.54 > 0.53` 29 次、
  `icir` 11 次）；**12 个 run 有 14 条入库记录却没有任何率覆盖那一级**（新键
  `val_to_candidate_rate`：`cd579834a596` 2/90=0.0222、`2601a1d04e3e` 1/6=0.1667、
  `9bf3a9ad3df1` 1/1=1.0、`b2f3c460fffe` 1/2=0.5 …）。**处置**：唯一实现
  `agentscope_run.funnel_rate(numerator, denominator, digits=4)`（分母缺测/`0`/非有限/`bool` ⇒ `None`；
  分子真为 0 ⇒ `0.0`）+ 两条口径常量 `RATE_BASIS_RECORDS_PER_EXPR` / `RATE_BASIS_RECORD_TO_RECORD`；
  救援侧键名改真、日志不变；调用处四个 int 累加（`production_stored += _rescue_counts["production"]`）；
  漏斗三个率全部走 `funnel_rate` 且各带 `*_basis`、新增 `auto_rescue` 计数块。**判定/门槛一个没动**，
  存量 175 份 `run_summary.json` 不回填（`candidate` 不可反推，只能重跑）。回归
  `tests/test_funnel_candidate_caliber.py`（**20 项**：15 格真值表含 `(0,90)→0.0`、`(4,2)→2.0`、
  `(1,0)/(1,None)/(True,10)/NaN/inf → None`，四条源码结构锁）+ `test_auto_submit_rescue.py`（**7 项**，
  含新增「幽灵键不许被计数」），相关组 **35 项全绿**。**纪律 415**：计数字段与布尔字段不许共用一格
  （`True` 是 `int` 的子类，写错类型不报错、只让 N 塌成 1）；**纪律 416**：一个字段名被两个母体解读
  时，必须同时下发 `*_basis` 与同母体的上一级读数，否则不许发布这个数。
- **同一个「每 100k token 产出几个候选」有两个基座：输出基座乐观 10.7~71.8 倍（§70.295，缺陷 PE，2026-12-13 已修）**：
  `summary.token_factor_yield` 的分母是**输出 token**（`cand_stored / (output_k / 100.0)`），
  bench 可判定指标 `cost.cost_per_candidate_k_tokens` 的分母是**输入 + 输出**
  ⇒ 同一个 run 的两个数**不互为倒数**。真语料 139 个带 `usage_total` 的 run：输入/输出比
  p10 **7.10** / p50 **13.78** / p90 **38.18** / max **93.74**；12 个 `candidate_stored > 0`
  的 run 上两种基座差 **10.7×~71.8×**（`2601a1d04e3e` 0.02 vs 0.31、`cd579834a596` 0.01 vs 0.61、
  `fad2964dbf5f` 0.06 vs 2.34），而 `cost_per_candidate_k_tokens` 分别是 4,695.6 / 11,495.9 /
  1,638.9 千 token ⇒ **成本效率一直被读好了 1~2 个数量级**。第二病（同族）：bench 成本段
  `float(bm.get("output_k_tokens") or 0.0)` + `float(bm.get("input_k_tokens") or 0.0)` 把
  「token 没测到」折成 `0` ⇒ `cost_per_candidate_k_tokens = 0.0`（成本指标里最好的一格，
  纪律 403 第三实例）；`cost_of_first_pass_k_tokens` 用 `sum(空) = 0` 印出「首个过线候选
  免费」。**处置**：唯一实现 `run_metrics.token_yield_per_100k(cand, token_k)`（三态：分母
  缺测/非有限/`<=0` ⇒ `None`；候选真为 0 ⇒ `0.0`；`bool` 不是读数）+ 常量
  `TOKEN_YIELD_BASIS_TOTAL`/`TOKEN_YIELD_BASIS_OUTPUT`/`TOKEN_YIELD_DIGITS`；主键改总量基座，
  输出基座留档 `output_token_factor_yield`，并落 `token_factor_yield_basis` +
  `token_factor_yield_unmeasured`（`candidate_stored_unmeasured`/`tokens_unmeasured`/`tokens_zero`）；
  bench 成本段改三态（任一 token 侧 `None` ⇒ 两个 cost 指标 `None`），首过轮成本只在
  「首过轮及之前确有逐轮 `usage` 读数」时出数（13,971 条 `usage` 事件里 `input_tokens == 0`
  的 **0 条**）；`benchmark_agent_run.py` 把「输入+输出、与 bench 同源」印在读数的同一行。
  **修后同语料**：主键 **0.02 / 0.01 / 0.06** 与 `cost_per_candidate_k_tokens` 互为倒数
  （100/4695.6=0.0213、100/11495.9=0.0087、100/1638.9=0.061），两个量第一次互相印证。
  回归 `tests/test_token_yield_basis.py`（17 项，含两条源码结构锁），
  相关组（20 个 bench / run_metrics 测试文件）**345 项全绿**；一条既有用例按新口径改并写明倍数。
  **未动**：存量 174 份 `run_summary.json` / 263 份 `scorecard.json` 不回填（两基座都可现算）、
  `METRIC_SPECS` 的 `det: True` 与阈值、`cand_stored` 的 `bool` 覆写潜伏问题；判定链与门槛
  一个没动 ⇒ §70.53 四窗基线不用重跑。**纪律 413**：两个互为倒数的量必须能互相印证——拿一个的
  倒数去乘 100 必须落在另一个的舍入位上；**纪律 414**：派生率的分母是三态量时 `or 0.0` 必须换
  成第三态（成本/耗时/开销这类「越小越好」的指标上，缺测折成 0 等于把采集故障印成最好的成绩）。
- **「训练过线未提交」审计清单 3,876 条全是 null：读得出个数、读不出是谁（§70.293，缺陷 PC，2026-12-13 已修）**：
  `run_summary.json` 的 `unsubmitted_promising` 单条取的是 `r.get("arguments_raw")`，而 `tool_call_rows`
  上**没有这个键**（行上叫 `expression`，值来自解析后的 `multi_line_expr`）⇒ 174 份 run_summary 里
  **92 个 run / 3,876 条记录 100% `expression: null`**（面板只读 `len()` 所以一直显示得挺正常）。
  第二病：清单缺 `expression_sha256`/`icir`，而兜底补交按 `|ICIR|` 取名次 ⇒ 「为什么补交的是这 3 个」
  盘上不可复算。第三病：这个名字下并存**两个口径**且都没写执法线——写侧
  `verdict in TRAIN_PASS_VERDICTS`（只到**训练海选线**）实测 **618 / 406 / 394**，读侧 bench
  `passed`/`screen_rules` 链（评估引擎完整裁决）实测 **17 / 5 / 10**，同 run 差 **21~36 倍**，
  而 CLI 原句是「N 个训练过线因子被 LLM 遗漏」（把 618 读成浪费）。**处置**：唯一实现
  `agentscope_run.unsubmitted_promising_payload()`（`expression` → `arguments_raw` 回落，每条带
  `expression_sha256`/`verdict`/`train_ic`/`train_icir`/`criterion`）+ `UNSUBMITTED_PROMISING_CRITERION
  = "train_screen"` 逐条与顶层各落一次 + 缺表达式非零就告警（不许静默写 null）+ `_finite_number()`
  收口数值（`bool`/`NaN`/`inf` ⇒ `None`，`0.0` 如实返回）+ `benchmark_agent_run.py` 的「决策断层」
  一行改报口径名并注明「不等于通过交付门」。判定/门槛/`rescue` 默认值一个没动。存量 3,876 条不回填
  （无哈希，靠因子名猜会污染补交）。回归 `tests/test_unsubmitted_promising_payload.py`（25 项，
  含 14 格 `_finite_number` 真值表与两条源码结构锁）。**纪律 409**：审计清单必须能回答它存在的那个
  问题——拿它去干那件事（补交/复盘/追责），看缺哪个字段会卡住；写 `null` 不是省事，是把清单降级成
  计数器。**纪律 410**：同名并存两个口径时每个数都要自带执法线，并说清「N 倍差是口径不是错误」。
- **`summary.total_tokens` 是拿圆整值反推的：99.5% 的 run 与真值不等，还有一个 run 自相矛盾（§70.292，缺陷 PB，2026-12-13 已修）**：
  修前 `total_tokens = int((input_k_tokens + output_k_tokens) * 1000)`，而那两个 `*_k_tokens` 本身就是
  `round(tokens/1000, 1)` 的**展示值** ⇒ 拿一个量自己已被圆整过的发布形态反推它自己（真语料 187 个带
  `usage_total` 的 run 里 **186 个 99.5%** 落盘值与真值不等，|差| p50 **32** / max **97**，最坏
  `25d834932599` 印 3,162,100 而真值 3,162,003）。第二病更贵：缺 `usage_total` 时三个 token 字段与
  `llm_calls` 一起写 `0` ⇒ 58 个无 `usage_total` 的 run 里 57 个是**真没调用**（写 0 正确），但
  `13790110a0db` 有 `agent_thinking` + `assistant_message` 却印「0 次调用、0 token」——同一份文件
  自相矛盾。**处置**：唯一实现 `alphaagent/factor/mining/usage.py::run_token_totals(totals, events)` +
  `has_llm_activity()`（`LLM_ACTIVITY_EVENTS` 只认模型侧产物，`user_message`/`tool_results` 不算），
  三态各带具名出处 `source` = `usage_total` / `no_llm_calls`（真零）/ `usage_missing`（有活动没记录 ⇒
  四值全 `None`），键在场但读不动（`"nan"`/`inf`/负数/`bool`）走第三态；`compute_run_metrics` 落
  `input_tokens`/`output_tokens`/`total_tokens`/`tokens_source`，`input_k_tokens`/`output_k_tokens`/
  `llm_gen_minutes_est` 改从原始计数派生（缺测 `None`）；summary 段 `total_tokens` 直接取
  `m["total_tokens"]`、`output_k_tokens` 的 `or 0.0` 改三态、加 `tokens_measured`；跨 run 汇总新增
  `run_metrics.token_totals(rows)`（`wall_totals` 的兄弟，只累加有读数的行 + 报
  `n_token_measured`/`n_token_unmeasured`），`backend/routers/alphaagent.py` 与
  `scripts/alphaagent_metrics.py` 两处手搓 `sum(m["input_k_tokens"] …)` 收口到它。**诚实边界**：跨 174 个
  带 `run_summary.json` 的 run 真值 665,393,051 vs 旧反推 665,392,779（差 **−272**，相对 −4.1e-7）——
  汇总上误差双向抵消，这条缺陷的牙在**逐 run 读数与第三态**，不在总量。回归
  `tests/test_usage_token_totals.py`（**27 项**：真值表 / 端到端三态 / 跨 run 汇总 / 三条源码结构锁 /
  真语料三态不变式），相关组 pytest 全绿。**纪律 408**：一个量不许由**它自己已被圆整过的发布形态**
  反推——源记录里还有未圆整的值就必须读它，出处（`tokens_source`）要写进同一条记录。
- **summary.total_turns 一直是「模型调用次数」：字段名写着轮、值差 6.4 倍（§70.291，缺陷 PA，2026-12-13 已修）**：
  `generate_scorecard` 的 summary 段是 `s.get("turns_completed") or m.get("llm_calls") or 0` —— 三层错叠：
  ①`turns_completed` **没有任何写入点**（174 份 `run_summary.json` 键名普查里出现 **0 次**，全仓 grep 只命中
  这一处读点），回落分支不是兜底而是**唯一路径**（245/245）；②`llm_calls` 是「模型调用次数」，一轮里可以有多次；
  ③`or` 会把「量到了、就是 0 轮」换成调用次数。**真语料一手读数**（245 个有轨迹的 run 全带 `turn` 事件，
  同轮内多次工具调用同号）：真轮数 p25 **1** / p50 **5** / p75 **9** / max **13**，调用次数 p25 32 / p50 **57** /
  p75 90 / max **601**；两者相等 **3/245（1.2%）**、调用次数 ≥ 真轮数 3 倍的 **181/245（73.9%）**、
  比值 p50 **6.36**、max **85.86**（`30ebfd3802d0` 真轮数 7 而旧读数 601）。活消费点是
  `scripts/run_ablation_study.py:255` 的 `Turns` 列；`bench/extended_metrics.py` 早就有自己的真轮数
  `total_turns_observed = len(turns_seen)` ⇒ 同一个概念在仓里两把尺子。**处置**：唯一实现
  `_turn_ids()`（`bool`/`str`/负数/`None` 不是轮次编号）+ `turns_observed(events) -> int | None`（无 `turn`
  事件 ⇒ `None`，不是 0 轮）+ `resolve_total_turns(summary_turns, observed) -> (值, 出处)`（出处三值
  `summary_turns_completed`/`events_observed`/`unmeasured`，`NaN`/`inf`/非整数/bool/负数一次归位、`0` 如实返回），
  `compute_run_metrics` 落 `turns_observed`/`turns_source`，summary 段改成 `total_turns` + `turns_source` +
  **`llm_calls` 另列**（两个量不再共用一格），实时段 `new_live_state.turn_ids`/`observe_event`/
  `build_metrics_snapshot` 同口径（3 轮 × 4 次调用 ⇒ 离线与实时都是 `turns_observed=3`、`llm_calls=12`）；
  消费侧不用改（`cell_num(None)` 印 `—`）。回归 `tests/test_run_metrics_turns.py`（**29 项**：14 格
  `resolve_total_turns` 真值表 / 8 格 `turns_observed` 真值表 / 端到端三条 / 实时两条 / 两条源码结构锁 /
  一条真语料不变式「轮数 ≤ 调用次数」），相关组 pytest 全绿。**本轮可反推**：`turn` 事件就在盘上，
  `generate_scorecard` 重跑即得真值（`scripts/backfill_run_metrics.py` 走它）——但**没有**对共享语料回填
  （会写别人工作区的 `logs/`）。**纪律 406**：字段名承诺的**量纲**必须由那个量自己的源头提供，用另一个量
  顶替前先证「语料上两者相等」的比例（这里 3/245）；**纪律 407**：读侧回落分支如果 **100% 被走到**，
  那个键就是幽灵，缺陷不在回落、在「没人写它」——发现方式只有语料的键名普查。
- **失败原因是「判据名」还是「一整句话」：8 个判据被读成 191 个桶，盲测失败 285 条只数到 80（§70.290，缺陷 OZ，2026-12-13 已修）**：
  `fail_reasons` 在仓里有两个互斥**形状**，而只有读侧一个人在意：写侧
  `delivery_checker.stage_one_stats` 把「判据名+读数+门槛+说明」拼成一整句话
  （`avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly；…组合换手过高，实盘不可交付…)`、
  `decile_bins=5 < 8 (…)`、`decile_collapse_ratio=1.00 > 0.30 (…)`），读侧 `run_metrics._parse_steps`
  对它 `raw.split(",")` 再拿整片原文当桶名 ⇒ 句子里的逗号把一句话切成两半。**真语料一手读数**
  （245 个 run / 246 份 `steps.log`）：stage_one 侧 `fail=[...]` 原文 **191 个不同值**、
  `stage_one_fail_reasons` 直方图 **171 个桶**，而判据**只有 8 个**；`组合日单边换手过高，
  实盘不可交付)` 单独成一桶 **38 次**、`avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly`
  单独成一桶 5 次。第二病更贵：`blind_fail` 的判据是子串 `blind_test_failed`，命中的是
  `submit_result` 行里的 `skipped=blind_test_failed:<理由>`（**摘要行**，不是裁决行）⇒ 真值裁决
  **664 条 / 失败 285 条**只数到 **80**（漏 71.9%），且通过态**一条都没有**（没有分母）。
  **处置**：`delivery_checker.py` 新增 `REASON_TURNOVER_UNMEASURED` / `REASON_DECILE_BINS` /
  `REASON_DECILE_COLLAPSE` + `STAGE_ONE_STATS_REASONS`（**8 条判据名的唯一真源**，可枚举=可聚合），
  `reasons.append(...)` 只放裸名字；读数/门槛/句子搬进 `gate_notes: list[str]` 与
  `gate_numbers: dict`（两态都下发、`gate_numbers` 与子阶段**合并不覆盖**、通过态不许带拒绝文案），
  **裁决逐位不变**（`passed=len(reasons)==0` 一字未动）。读侧 `normalize_fail_reason()`
  （去引号 → 取前导标识符，覆盖 `名<门槛` / `名=读数 > 门槛 (...)` 三种写法 → 存量中文残句按
  换手/塌缩/分箱归位 → 认不出落 `unparsed_reason`，**不许静默丢弃**）+ `_split_fail_list()`
  **括号感知**切分，两处直方图共用 `_count_reasons()`；盲测判据换成 `"submit.blind_test |" in line`
  + `failed = (" passed=False") or ("fail=[")`，新增 `stage["blind_pass"]`，写侧同步补 `passed=`
  与 `fail_notes=`/`fail_numbers=`（裸 token 旁边就是尺子，纪律 388）；`alphaagent_metrics.py` 从
  `盲测拦={n}` 改成 `盲测={fail}/{fail+pass}`。**修后同语料**：`stage_one_fail_reasons` = **12 桶 / 599 条**
  （`icir 217, avg_daily_side_turnover 131, avg_rebalance_side_turnover 93, ic 79,
  decile_collapse_ratio 25, cs_autocorr 18, max_cs_corr 17, val_long_excess 11, coverage 3,
  val_abs_ic 3, decile_bins 1, val_retention 1`），`gate_fail_reasons` 修前修后都是干净
  **5 桶 / 58 条**；盲测 **285 / 377**（合计 662）与 `rglob` 真值 664/285/379 **逐条对齐**；
  `unparsed_reason` **0**。回归 `tests/test_run_metrics_reason_normalize.py`（**42 项**：
  19 格归一化真值表 / 括号感知切分 / 两态证据 / 同一判据三读数→一格 / 盲测三态 / 四条结构锁
  （`_parse_steps` **代码**里不许出现 `blind_test_failed`、两处直方图都走 `_count_reasons`、
  `reasons.append` 参数只能是裸标识符、`gate_notes.append` ≥4）/ 两条真语料不变式），
  相关组 **789 项全绿**（1 skip）；四处既有单测**改口径**（`test_decile_collapse_guard`×2、
  `test_submit_metrics_cache`、`test_engine_gate_buffer_band`、`test_alphaagent_metrics`）。**未动**：
  8 个判据阈值、`enforce_turnover_gate` 默认 `False`、`mcp_server::_gate_fails` 与
  `harness_mine::_flags` 的「名<门槛」写法（读侧归一化已覆盖其读数，修它们属形状统一而非读数修复）、
  存量 246 份 `steps.log` 与 registry `promotion_fail_reasons` 不回填、漏斗派生键一个没动
  ⇒ 只动读侧与日志形状，**§70.53 四窗基线不用重跑**。**纪律 404**：失败原因字段的第一职责是
  **可聚合**——取值必须来自一个模块级常量能完整枚举的集合，读数/门槛/说明是证据，不许混进同一个
  token（判据是 `len(set(直方图.keys()))` 是否等于判据数）；**纪律 405**：计数器的判据必须落在
  **裁决行**上，`skipped=`/`error=` 这类摘要行是裁决的下游产物，拿它数原始事件只会少于真值，
  而且天然没有分母。
- **缓存命中率算过三遍、第三态两个方向都有人站：174 个 run 里 36 个把「没测到」写成「命中率 0%」（§70.289，缺陷 OY，2026-12-12 已修）**：
  `cache_hit_rate` 在仓里被算过**三遍**，三处对同一个真实情况（**这一轮根本没调用模型**）给出互斥答案：
  读侧 `run_metrics.py:204`（scorecard / 报表）回 **`None`**，写侧
  `agentscope_run.py::_cache_hit_rate`（`usage_total` 事件 + `run_summary.json` 的 `usage` 块）与
  `infra/cli_stream.py:298`（逐调用 `usage` 事件）都回 **`0.0`**——而 `0.0` 是命中率**最差**的一格，
  这不是保守，是把缺测伪装成坏消息。**真语料一手读数**（只读 `run_summary.json` / `*.jsonl`）：
  带 `usage` 块的 run **174** 个，`calls=0` / `input_tokens=0` / `cache_hit_rate=0.0` 的 **36 个（20.7%）**、
  正读数的 138 个、**显式 `None` 的 0 个**（写侧返回类型就是 `float`，它**构造不出**第三态）；
  `usage_total` 事件 **13971** 条里 `input_tokens == 0` 的 **0 条**（事件路径上假零分支不可达=潜伏），
  `cache_hit_rate == 0.0` 的 105 条**全部** `input_tokens > 0`（真零，必须继续给 `0.0`）。
  于是同一个 run 两个答案：`run_summary.json` 写「命中率 0%」、同目录 scorecard 写「没测到」。
  **处置**：新建 `alphaagent/factor/mining/usage.py` 作**唯一实现**
  （`cache_hit_rate(totals) -> float | None`：`input_tokens` 缺测/0/非有限 ⇒ `None`；分母测到、分子测到
  为 0 ⇒ `0.0`；**分母测到而分子缺测 ⇒ `None`**（纪律 379 的比值版）；`_token_count()` 把
  `bool`/`None`/`NaN`/`inf`/负数/不可解析一次归位；`CACHE_RATE_DIGITS=4` 让保留位数成为具名口径），
  四处读点全改走它（`run_metrics.py` 的 scorecard 段与实时段、`agentscope_run._cache_hit_rate` 改成
  **只转发**、`cli_stream.py` 的逐调用事件）。读侧与前端本来就按三态写
  （`MetricsPanel.vue` 是 `== null ? '-'`，`AgentThread.vue` 用真值判断）⇒ 改成 `None` **显示中性**。
  回归 `tests/test_usage_cache_rate_three_state.py`（**31 项**：15 格三态真值表 / 三处 import 结构锁 /
  「不许第二次除法」结构锁 / 转发函数体只允许一行 / 真语料不变式），
  `test_usage_capture.py::test_cache_hit_rate_guard_zero_input` **改口径**（`== 0.0` → `is None`，
  并在用例里写明这是换到正确的一侧、真零仍回 `0.0`），相关组 **74 项全绿**（1 skip）。
  **顺带否证**：`coverage` vs `factor_coverage` 的读点偏好分歧在真实语料上**不是活缺陷**——
  `candidate_main` 152 条记录里 `factor_coverage` 在场 **0** 次、`coverage` 152/152（全 float）
  ⇒ `.get("factor_coverage", metrics.get("coverage"))` 与 `_lab_metric` 的「键不在就 continue」都正确回落，
  记**潜伏**（真坑是「旧键在场但为 `None`」，那时 `.get` 不回落、`_lab_metric` 会读成 `non_finite`）。
  **未动**：存量 36 个 `usage.cache_hit_rate=0.0` 不回填（不可反推）；`llm_calls`/`llm_gen_minutes_est`
  缺 `usage_total` 时仍写 0（58/245 个 run 逐个查过事件全是**真没调用**，只有 `13790110a0db` 一个
  有 `agent_thinking`+`assistant_message`+`tool_call_start` 却无 `usage_total` ⇒ 同文件自相矛盾，
  记**下一轮候选**）；阈值与判定链一个没动 ⇒ §70.53 四窗基线不用重跑。
  **纪律 401**：同一个比率的第三态必须**一起**统一，钉住旧行为的单测要跟着改并写明是改口径；
  **纪律 402**：读侧已经正确不构成写侧可以不正确的理由（判据是「同一个真实情况、同一个量，
  两处读出同一个答案」）；**纪律 403**：缺省值不许往坏侧落——「最差的一格」看着保守，
  实际上是把缺测伪装成坏消息，比缺测更难查。
- **「最不冗余」那个 0.0 在第三处读点上还活着，而撤销工具正靠它决定谁出库（§70.288，缺陷 OX，2026-12-13 已修）**：
  `max_abs_corr` 在仓里有**三处读点**：stage_one（候选门 0.50）、stage_two（正式门 0.40）、
  `scripts/audit_delivered_library.py`（**撤销正式库成员的唯一入口**，不可逆动作）。§70.282 修了产出方与
  两道门的读侧，**第三处没修**；§70.284 给第二份实现装了 `STAGE_TWO_CRITERIA` + `_criteria_gap()`，
  **第三份也没跟**。真实语料（`production_main` **2** 成员 / `candidate_main` **152** 条，只读 JSON）：
  `m_comb_skew_std_kurt120_volg` 的正式库那份 `similarity` 只有四键
  `{kind, basis, max_abs_corr: 0.0, top_neighbors: []}`（`similarity_recomputed_at=2026-12-04T22:21:34`，
  比 §70.282 早八天）⇒ 修前哨兵；它的**真值 0.39609629791842216** 就在候选池同一因子的记录里
  （`n_sample_rows=85678`、1 个邻居 `funda_ocfps_x_price_blend3p_cd5_ema3`），**离正式门 0.40 只差
  0.0039**，而工具输出的是 `0.0` —— 分布里**最好的一格**。第二病 `val_ic_retention` 读存档值不现算
  （2/2 成员不一致：`0.657000` vs `0.657036`、`1.198700` vs `1.198660`）；第三病指标只读
  `entry["metrics"]`，而存量记录**三种格式并存**（顶层有 / 只有 `ingest_metrics` / 只有
  `ingest_metrics` 且相似度重算过）⇒ 读空后每条门槛判 `None`，**假阳性会触发撤销**。
  **处置**：相关性改走唯一实现 `corr_readout()` + 新增 `_corr_readout_pair()`（正式库那份 `measured`
  就用它=交付口径，它是哨兵而候选池那份测到了就用后者，**来源回传** `delivered`/`candidate`/`None`）；
  `delivery_checker` 新增 `CORR_UNMEASURED_LEGACY_SENTINEL` + `_has_entries()`，`corr_readout()` 每个
  分支回**七个**键（含新键 `declared_value`）；**裁决逐位不变**（新理由不在 `_corr_strict_failure`
  名单里 ⇒ 两道门都是「放行但记录」，与 §70.282 同构）；审计侧新增 `_CRITERION_SOURCE`（10 条逐条
  声明）+ `_STAGE_ONE_EXTRA`（`val_sign_flip`）+ `_criteria_gap()`，**缺口非空时 `--revoke` `return 2`**，
  补 `n_days`（只记录：`min_eval_days=None`）与 `val_sign_flip`（`train_ic * val_ic <= 0`）两行，
  保留比现算（读不到才回落存档值并标 `archived`），结论分**合格 / 不合格 / 未测到（不作结论）**三档，
  通过但相关性没测到 ⇒ `passed=True` 而 `judged=False`、**不进撤销名单**。**修后同语料 dry-run**：
  判据覆盖 **10/10 缺口「无」**、`max_corr` **0.3961(candidate)**（修前 `0.0`）、
  `m_thtop1_capind_v20_ret5` **0.3995(delivered)**、结论「合格 1 / 不合格 1 / 未测到 0」，
  **撤销名单与修前一致**（0.3961 仍低于 0.40 的门）。**顺带否证**：`val_sign_flip` 与
  `factor_reviewer.py` 的 `1e-9` 守卫是**潜伏**的（正式库 0/2、候选池 0/152 条符号翻转；
  `|train_ic| < 1e-9` 的 0/152、区间 `[1e-12,1e-9)` 的 0）。回归
  `tests/test_audit_delivered_library.py`（**26 项**）+ `test_corr_three_state.py` 真值表按**有意分歧**
  补三格，相关组 **8 文件 261 项**全绿；`gen_defect_index.py --check` 329 编号一致。
  **未动**：正式库两个成员一个都没撤（dry-run，留给人决定）、阈值 0.40/0.50 与 §70.28 定调、
  `REPLACEMENT_CORR_TRIGGER=0.4`、`min_eval_days=None`、`StageOneStats` 的 `or` 双键回落、
  存量 15 条候选哨兵与 2 条正式库哨兵不回填（`unmeasured_reason` 不可反推）；只动读侧与一个离线工具
  ⇒ §70.53 四窗基线不用重跑。**纪律 398**：同一个量的**每一处**读点都要走唯一实现（判据是「grep 这个
  键名，每一处命中都要能指到同一个读者」，不是「主要的几处改了」）；**纪律 399**：**不可逆动作的判据里，
  「没测到」不许等同于「不合格」**——撤销/删除/降级只能由证伪的读数触发，缺测进第三档；
  **纪律 400**：工具输出的读数必须带出处（`0.3961(candidate)`，不是 `0.3961`）。
- **整夜监控面板只有两个真值，五种收尾全折成「空闲」，还顺手把「杀不掉」写成「已停止」（§70.287，缺陷 OW，2026-12-13 已修）**：
  `GET /overnight-monitor/status` 的状态词汇只有 `running`/`idle`：`_read_state()` 缺文件与坏 JSON
  **都** `return {"status":"idle"}`；`_proc_status()` 内存分支之外一律 `return "idle", None`
  ⇒ 持久化的 `completed`/`failed`/`stopped` 读回来也是 `idle`（而 `start_monitor()` 默认
  `restart_backend=True` 会在 spawn 后重启后端、`_current` 当场丢失，此后每次轮询都走这条兜底
  ⇒ 「这一轮跑完了没有」在面板上**没有答案**）；「在跑」的唯一证据是 pid 存在性（pid 复用即永久
  `running`）；`_write_state()` 整块覆盖写 + `stop_monitor()` 的 `_write_state("idle")` 会抹掉上一段
  `exit_code`/`finished_at`；kill 抛错时 `except` 里照样写 `stopped`（注释原文「杀不掉也把状态标记为
  stopped，避免前端误判」）。**真语料一手读数**：`overnight_monitor_state.json` 写着 `running`、
  `pid=42424`、`started_at==updated_at=2026-09-23T22:43:19`、**79.4 天零次写入**（`state_age_s=6862987`）、
  收尾键三个都不在、pid 今天不存在、配对日志有 3062 条事件却**没有退出行** ⇒ 修前读 `idle`、修后读
  `stale`+`process_gone_without_terminal_record`。**21 份 `overnight_monitor_2026*.log` 的结束方式**：
  deadline 10 / exit_other 5 / fast_fail 3 / 无退出行 3（日志里写得出 `已到 deadline(…)`、
  `停止请求: HTTP 200`、`已达 --max-runs=6`、`快速失败连续第 N 次`），状态文件那一侧只有一个 `idle`。
  顺带：`MONITOR_SCRIPT` 指向 v1（16362 B / 09-29），而 v2 早就在（31486 B / 10-20，多 6 个
  `--stall-*`/`--backend-hidden` 等开关）⇒ 面板启动的那一轮少了 stall 守护与无窗口启动。
  **处置**：状态词表升为 `running/starting/completed/failed/stopped/idle/stale/unknown`（`RUNNING_TOKENS`/
  `TERMINAL_TOKENS`/`TERMINAL_KEYS`）；`_read_state()` 缺文件 `{}`、读不动 `{"_error":…}`；
  `_write_state()` 改合并写并把上一段终态挪进 `last_terminal`；`_pid_liveness()` 回 `(alive, basis, note)`
  （`no_pid`/`psutil`/`psutil_create_time`/`pid_only`，创建时间对不上判死并注明「pid 已被其它进程复用」，
  量不到是 `None` 不是 `False`）；`_proc_status()` 统一回**键形状恒定**的 dict（含 `state_age_s`/`state_note`），
  死 pid → `stale`、量不到 → `unknown`、未知 token → `unknown_token:<原值>`；kill 失败改写
  `running`+`stop_error` 并回 `ok=False`；`_resolve_script()` 优先 v2、退回 v1 带 `warning`；
  `_tail_log()` 改有界二进制尾读；`get_status()` 补 `log_size`/`log_mtime`/`log_age_s`。
  前端同轮跟上：`statusLabel` 补 `stale`/`unknown`/`starting`，启动表单条件改
  **`!['running','starting']`**（修前 `stale`/`unknown`/`completed` 三态下按钮消失 = 面板变死路），
  新增 `stateNoteText`/`logAgeText`/`lastTerminal`+`terminalText()`/失联态「清理该记录」/legacy 提示。
  回归 `tests/test_overnight_monitor_state.py`（**45 项**，两条核心回归：退出码 0 的 `completed`
  **第二次轮询仍 `completed`**、kill 失败**不许**报 `stopped`）+ `test_alphaagent_smoke` 共 **74 项**全绿。
  **未动**：`restart_backend` 默认值（`AGENTS.md` 2026-10-04 定调）、`_active_runs()` 的 3 秒整表扫描、
  存量状态文件不回填（`finished_at` 不可反推）；只动监控读侧 ⇒ §70.53 四窗基线不用重跑。
  **纪律 395**：终态必须是持久态（把内存清空后重读一次，那个收尾还在不在）；
  **纪律 396**：「在跑」的判据必须自报依据与它排除不了什么（`pid_only` 排不掉 pid 复用）；
  **纪律 397**：失败的操作不许向上报告成功——「杀不掉也标成 stopped，避免前端误判」方向是反的，
  根因是事实层缺词，缺词就补词（`stop_failed_at`/`stop_error`），不要改事实。
- **代码身份采集了、印出来了，就是不进「能不能同表比」那套判据（§70.286，缺陷 OV，2026-12-13 已修）**：
  `_config_compare` 只逐轴比 `(research_spec_hash, research_mode)`，而代码身份在三条链路上早就在：
  `bench_meta.json` 的 `commit`/`dirty`、`ledger.csv` 两列、报告头的 `Commit:` 行。真实语料实测
  **284 个 run 目录只有 11 份 `bench_meta.json`**（273/284 = 96.1% 无任何代码标识），
  **274 份 `run_meta.json` 里带代码键的 0 份**；台账 8 行 **8 个不同 commit**、3 行 `dirty=True`、
  `config_hash` 全同一个 ⇒ 隔三个 commit 的两条 Δ 与同一份代码前后跑的两条 Δ 在表里完全同形。
  **处置**：新建 `alphaagent/core/code_identity.py`（stdlib-only，`backend/` 要 import）——
  `code_identity()` 现采、`code_identity_from_meta()` 读侧唯一实现（四套历史键名 + 哨兵归 `None`、
  永远返回四键）、`code_axis()`/`same_commit()`（短 sha ≥7 位前缀、更短不算证据）、
  `code_break()`/`format_code_note()` 三态带具名理由；写侧补两个出口（`AgentRun.code_meta`
  **构造期采一次**、`agentscope_run` 的 `**code_identity()`）；读侧三处接上（`compare_scorecards`
  的 `code_changed`/`code_note`、报告头改走唯一实现并加 `代码判据:`/`注意:` 两行、
  `get_metric_trend` 每行 + `format_trend_table` 的 `*` 标记与表尾比例）。**代码轴只标注不否决**：
  只落 `_config_compare()["code"]`，**不进** `matched`/`known`/`mismatched_axes`/`unknown_axes`
  ——第一版塞进 `unknown_axes` 当场让 273/284 的 `known` 全翻 `False`、`reason` 全变
  `identity_match_partial`（配置轴一个字没变而历史判读换说法）；另一半是「有用状态不可达」
  （代码每天在动，做成 INVALID 会让评测表整年清空）。**历史 8 条台账判定逐位不变**
  （`test_bench_config_identity.py` 26 项一行未改继续绿）。另加 `code_compared`：分组首行结构性
  没有对比对象，不许被算进「身份未测到」（第一版表尾就报出「1/2 行未测到」而那份 commit 明明在盘上）。
  只动判定与展示 ⇒ §70.53 四窗基线不用重跑；存量 273 个 run 与 8 行台账不回填（commit 不可反推）。
  回归 `tests/test_bench_code_identity.py`（31 项）；复现见正文。**纪律 392**：采集面存在 ≠ 判据读过它；
  **纪律 393**：新轴进既有判据默认落独立字段，不改老字段取值；**纪律 394**：`None` 只能有一个含义。
- **交付门的「val 保留比」读错了量纲：空窗第三态写了却从不可达（§70.280，缺陷 OP，2026-12-12 已修）**：
  `StageOneValRetention.run` 开头 `val_metrics.get("n_days") or val_metrics.get("n_instruments")` 用 `or`
  串了两个不同量纲的键：`n_days` 是去重叠后的**有效样本天数**（真实候选库 152 条：min 30 / p50 60 /
  max 1212），`n_instruments` 是**截面标的数**（24 条 evidence summary：4985 / **5388** / 5729），两者
  **同时出现在同一个 summary dict 里**（`funda_oqual_x_lhbuy_gate_t90` val 段 `n_days=484` +
  `n_instruments=5481`，11.3 倍；中位比值 **89.8 倍**）⇒ docstring 写的「val 空窗跳过」**两条死路**：
  ①量纲错配使 `int(...) == 0` 恒假；②`0` 是 falsy，`0 or n_instruments` 把判空窗用的读数自己丢掉。
  修前 `{"n_days": 0}` 与 `{"n_days": 0, "n_instruments": 5388}` 都落到 `fail=[val_ic_missing]`（空窗被
  当「缺 IC」拒，理由还指错地方）。第二病：那行裸 `int(n_days_val)` 遇 `NaN` 抛 `ValueError` 打断判定链、
  不给 `StageResult`。第三病：日志自带第二把尺子 `abs(val_ic or 0)/(train_ic or 1e-12)` —— val IC 缺失印
  `0.0`（「没测到」写成「保留比为 0」）、train IC 为 0 印 1e10 量级。**语料实测**：245 个 run 目录
  **100 条** `submit.val_retention`、失败 4（3×`val_abs_ic`、1×`val_retention`=0.445）、
  `val_ic_missing`/`val_sign_flip`/跳过 **0/0/0**；`retention` min 0.445 / p25 0.748 / p50 **0.815** /
  max 1.322、>1.0 的 8/100、`0.0` 0 条、>10 0 条 ⇒ 两个 `or` 分支**在语料里一次都没触发**，记
  **潜伏但可达**（`metrics.n_days` NaN 0/152、0 天 0/152 同此）。**同族第二处**：`_abs_ic` 修前
  `abs(float(v))` + `except (TypeError, ValueError)`，而 `float("nan")` 正常返回、`NaN` 与阈值比较恒
  `False` ⇒ **`NaN` 的 IC/ICIR/coverage/`max_abs_corr` 会静默通过该门**（语料非有限值 0/152、0/39）。
  **处置**：`VAL_DAY_KEYS=("n_days",)` + `day_count_of`（`bool`/`NaN`/`inf`/负数/不可解析/缺键 ⇒ `None`，
  `0` 如实返回）+ `val_retention_ratio`（`|v|/|t|`，近零分母 ⇒ `None`，不返回 0/天文数字）+
  `_finite_float`/`_abs_finite`/`_abs_ic` 三层（`bool` 先拒）覆盖 `StageOneStats` 的 IC/ICIR/coverage 与
  `StageTwoStats` 的 IC/ICIR/`val_long_excess`/`winsorized_abs_ic_decay`/`max_abs_corr`；
  `StageOneValRetention.run` 空窗返回 `passed=True` + `extra={"val_n_days":0,"skipped":"val_window_empty"}`
  （跳过要说出理由）、比值/阈值/天数同落 `extra`（纪律 347）、近零分母落
  `val_retention_unusable="train_ic_near_zero"`；`StageTwoStats.min_eval_days` 复用同一助手；`submit.py`
  三处（日志 + 盲测 `ic_retention` + 入库 `val_ic_retention`）收敛到同一助手，**可读输入上逐位不变**。
  **空窗不放行**：`stage_two` 自己的 `val_ic` 绝对下限仍在（新测试钉住）。**未动**：
  `similarity.get("max_abs_corr", 0.0)` 的缺键当 0（纪律 342 残留，牵动 §70.28 双档定调）、
  `factor_reviewer.py` 的第三份实现（自带 `1e-9` 近零守卫，与助手 `1e-12` 只差一个空档）、
  `BlindTestStage`、存量 152 条 `val_ic_retention` 不回填（只动判定与日志 ⇒ §70.53 四窗基线不用重跑）。
  回归 `tests/test_delivery_val_retention_days.py`（**37 项**：18 格真值表 / 保留比三态 13 / 空窗跳过 /
  `NaN` 不崩 / 八种 reason 语义 / `extra` 三键 / 近零分母 / stage_two 仍拦 / 两条源码结构锁 /
  真语料不变式「`max < 2000`」），等价性对照把 `{"n_days": 0}` 按「有意分歧」移出并写明两条死路，
  相关组 **11 文件 151 项**全绿；复现 `testtmp/_probe_op_submitlog.py`、`_probe_op_registry.py`、
  `_probe_op_ev2.py`。**纪律 377**：读值链不许用 `or` 做回落（`0`/`""` 是合法读数却被当缺失，且
  fallback 常是另一个量纲/另一个键）；**纪律 378**：注释里写的第三态必须有一条测试让它可达——判据
  不是「代码里有 `if n == 0`」，而是「喂进空窗输入能拿到那个 `StageResult`」。
- **盲测终审那条 IC 没有分母，661 条裁决只留分子；覆盖率那一格读了一个从不存在的键（§70.281，缺陷 OQ，2026-12-12 已修）**：
  盲测段（`test_start ~ resolved_test_end()`，约 20 个月）是**唯一诚实样本外**，它的 IC 是「去重叠后
  有效天数」上的截面均值（`cs_ic_summary` 的 `n_days`，`ic.py:284` 原样转发、`compute_ingest_metrics`
  也不裁），而 `submit.py` 的 `test_report` 白名单只抄 `range/ic/icir/rank_ic/coverage` **五个键**
  ⇒ 分母一路被切断：`BlindTestStage.run` 返回的 `StageResult` **连 `extra` 都没有**。
  语料实测（284 个 run 目录）**662 行日志、去重 661 条** `submit.blind_test` 裁决全部有有限
  `test_ic` 与 `retention`、**没有一条带天数**：`retention` min 0.0108 / p25 0.6775 / p50 0.7943 /
  max **8.4470**；`|test_ic|` p25 0.0041 / p50 **0.0140** 而绝对下限是 **0.015**
  ⇒ **366/661 = 55.4% 的裁决就压在这条线上**，判读它唯一需要的
  样本量三处都没有；**失败 285 条**（`[sign_flip,abs_ic]` 221 / `[abs_ic,retention]` 36 /
  `[abs_ic]` 19 / `[retention]` 7 / 三者 2）全是零标定；registry **152/152** 只有
  `test_ic_retention`（p50 0.6805、`<0.50` 16 条、`>1` 7 条），`test_n_days` 类四个候选键
  **全库 0 命中**。第二病：`test_report["coverage"] = test_metrics.get("factor_coverage")` ——
  `factor_coverage` 是**评估引擎 summary** 的名字，入库链路产出的键叫 `coverage`
  （152/152 条 `metrics.factor_coverage` 为 `null` 而 `metrics.coverage` 有值 0.9990）⇒ 661 条
  payload 那一格恒 `null`；同族第三处 `submit.stage_one_stats` 日志行同错。第三病：空窗
  （`n_days==0`，因子值全 NaN ⇒ `ic: NaN` / `n_days: 0` **不抛异常**）与评估崩溃（`test_metrics={}`）
  共用 `blind_test_ic_missing`，「基础设施坏了」被写成「因子没有 IC」。**处置**：`BlindTestStage`
  复用 `_finite_float`/`day_count_of`/`val_retention_ratio`（近零守卫仍 `1e-12`，与修前**逐位等价**），
  `extra` 六键在两态都下发，新理由 `blind_test_eval_error` / `blind_test_window_empty`
  （**裁决仍是拒绝 ⇒ 通过率零变化**，27 格 × 4 套门槛等价性钉住），`DeliveryChecker.blind_test`
  加 keyword-only `test_error=None`（`rescreen_candidate_pool.py` 零改动）；`submit.py` 四处：
  `coverage` 键改正两处、`test_report["n_days"]`、日志 `test_n_days=`、`reported["test_n_days"]`，
  **`delivery_check["blind_test"]` 形状一字未动**。回归 `tests/test_delivery_blind_test_days.py`
  （**53 项**：三理由 / 三态 / 27 格等价 / 两条源码结构锁 / 真语料取证），相关组 **12 文件 167 项** +
  提交交付组 **11 文件 219 项**全绿；复现 `testtmp/_probe_oq_blind.py`（日志行统计）、
  `_probe_oq_dedup.py`（去重与理由直方图）、`_probe_oq_final.py`（分位与 registry 对账）。
  **纪律 379**：分母必须与分子产在同一处、落进同一条记录（比值算对了但分母没出门，读起来与
  有分母的读数完全一样）；**纪律 380**：读键名必须去问产出方（同一个覆盖率在评估引擎叫
  `factor_coverage`、在入库链路叫 `coverage`，混用一次的效果是 8 个月日志那一列全 `null`，
  而且 `.get(k)` 本身静默）。**未动**：`StageTwoStats` 的 `max_abs_corr` 缺键当 0、
  `StageOneStats` 的 `or` 双键回落（同量纲同结论）、`factor_reviewer.py` 的第三份 `1e-9` 守卫、
  存量 661 条裁决（662 行日志）与 152 条 registry 不回填（`n_days` 不可反推）、盲测段没重跑任何因子
  ⇒ §70.53 四窗基线不用重跑。
- **门读的是 train 窗覆盖率、档案里存的是混合窗：11/152 条候选的存档值低于它自己过的那道门（§70.283，缺陷 OS，2026-12-13 已修）**：
  交付门的覆盖率与档案里那一格**不是同一个窗口上的读数**：门走
  `_ingest_metrics_cached(dataclasses.replace(stage_one_policy, val_end=ctx.train_end))`（**train 窗**），
  存档走 `_ingest_metrics_cached(stage_one_policy)`（`train_start~val_end`，152/152 条
  `eval_start=2020-01-01` / `eval_end=2024-12-31`）。比值型指标早就有窗口分解
  （`train_ic`/`train_icir`/`val_*`/`test_*` 152/152 齐），**`train_coverage` 存在 0/152** ⇒
  **11/152（7.2%）条候选的存档覆盖率低于它自己过的 0.85**（`m_regdays_v20_ret5` 0.2983、
  `m_t30r10_divdays` 0.2618、`m_unlock_v20_ret5` 0.4525、`m_expeps_v20_ret5` 0.4845、
  `m_expdays_v20_ret5` 0.4851、`m_btdays_v20_ret5` 0.5906、`m_dvttm_v20_ret5` 0.6658、
  `m_dtdays_v20_ret5` 0.7019、`m_wschg20_v20_ret5` 0.7185、`m_unlockdays_v20_ret5` 0.7674、
  `m_ssdays_v20_ret5` 0.8031），而**放它们过去的那一个数不在盘上任何地方**：
  **0/152 带 `resid_ic`**、**0/11 有 `submit.stage_one_stats` 日志行**（533 个 `.log` 0 命中）。
  第二病是证据在两层被吞：`submit.py` 只取 `.fail_reasons`、`DeliveryChecker.stage_one_stats`
  只 `extend` 子阶段 `fail_reasons`，`StageOneStats.run` 通过态**根本没有 `extra`** ⇒
  「本来就过」与「增量轨救援放行」在档案/日志/返回值里同形。第三病 `rescreen_candidate_pool.py`
  的 `_evidence` 用 `train_ic`/`train_icir`（train 窗）+ `coverage`（混合窗）拼一个 dict，
  而 docstring 写着「零口径漂移」——假的。**键名普查顺带定案**：152 条 `coverage` 152/152、
  `factor_coverage` **0/152**（前者出 `metrics/ic.py::_cs_ic_summary`，后者出
  `evaluation/plugins.py::cross_sectional_core`，两条链路各产一个名字 = 纪律 380 第二实例）。
  **顺带否证**：窗差**只翻覆盖率**——「headline `|ic|≥0.020` 但 train `|ic|<0.020`」= 0 行、
  「`|icir|≥0.28` 但 train `|icir|<0.28`」= 0 行。**处置**：`delivery_checker.py` 新增
  `COVERAGE_KEYS` + 唯一读数实现 `coverage_of(metrics) -> (value, key)`（按序找第一个**在场**
  的键、`_finite_float` 归位、**不用 `or` 回落**、键名与读数一起返回）；`StageOneStats.run`
  两态都下发 `gate_numbers`（`ic`/`icir`/`coverage`/`coverage_key`/三个门槛），救援路径再合
  `increment_track`/`raw_gate_failed`/`raw_ic`/`resid_ic`/`increment`；`stage_one_stats` 用
  `setdefault` 合并子阶段 `extra`（先写者优先）；`submit.py` 存档新增 `train_coverage`/
  `val_coverage`/`*_coverage_key`/`coverage_key`/`metrics_window`（含 `gate_window` 两个
  `caliber`）/`stage_one_precheck`，`delivery_check["stage_one"]["extra"]` **两个出口**都写；
  `rescreen_candidate_pool.py` 新增 `_coverage_evidence()`（先 `train_coverage`，读不到才回落
  并标 `blended_legacy`），普查行印 `覆盖率口径: blended_legacy=150`、明细行印
  `cov=值(键:口径)`。**裁决零变化**（语料 `coverage` 152/152 在场 ⇒ 读到的值逐位相同，
  dry-run「不通过 43 条」与修前一致）；两处**有意分歧**写进测试：`{"coverage":0.0,
  "factor_coverage":0.95}` 修前按 0.95 放行→修后拒，`{"coverage":None, ...}` 同理（纪律
  342/368/377），语料不可达但测试语料可达（`test_alphaagent_smoke` 的 `_m()` 就是单键形状）。
  回归 `tests/test_coverage_caliber.py`（**30 项**：`coverage_of` 15 格真值表 / 键名顺序锁 /
  测到 0 与显式 None 不许借第二键 / `factor_coverage`-only 照旧放行 / `<=0.85` 边界逐位不变 /
  两态 `extra` / 救援可见 / `setdefault` 先写者优先 / `submit.py` 两条结构锁
  （`"extra": stage_one_extra` 恰好 2 次）/ rescreen 六格口径 / 真语料不变式「口径必须可判定」），
  相关组 **314 项** + 关键字扫全 `tests/` **498 项**全绿；复现 `testtmp/_probe_os_cov.py`、
  `_probe_os_prod.py`、`_probe_os_logs.py`、`_probe_os_ic.py`、`_probe_os_window.py`（只读
  JSON/`.log`，不加载面板）。**纪律 384**：门比过的那个数必须就是档案里存的那个数
  （同窗口/同口径/同一个键）；**纪律 385**：比值的分子分母要同源（379），**比值的窗口也要
  同源**——`metrics_window` 这类「窗口主语」要比数本身更先落盘；**纪律 386**：只取
  `.fail_reasons` 的调用点会把「通过时的证据」整段丢掉，判据是「同一条记录里能不能分辨
  『本来就过』与『被救援放行』」。**未动**：`coverage` vs `factor_coverage` 的偏好分歧
  （`_dispatch.py`/`diagnostics`/`memory/schema.py`/`agentscope_run.py`/`factor_reviewer.py`
  各读各的、多数还偏好 `factor_coverage`）、`min_coverage=0.85` 与 `<=`/`<` 边界、
  `factor_reviewer.py` 的 `1e-9` 守卫、存量 152 条不回填（train 窗覆盖率不可反推）、没重跑任何
  因子 ⇒ §70.53 四窗基线不用重跑。
- **stage_two 的裁决没带尺子出门、第二份实现少写一行不需要代价（§70.284，缺陷 OT，2026-12-13 已修）**：
  交付最后一档 `StageTwoStats.run` 修前只回 `passed` + `fail_reasons`（裸 token），**十个判据的读数与
  门槛一个都不在返回值里** ⇒ `submit.py` 只能写 `{"passed","fail_reasons"}`（同 payload 的 stage_one
  早有 `extra`）、失败分支只并 `engine_gate` ⇒ 152 条 registry 里 `stage_two_gate` **0/152**、
  `delivery_check` **0/152**。取证：12 条 / **20 个** `promotion_fail_reasons` 混了**三种格式**
  （13 裸 token / 6 `name=value(thr x)` / 1 `engine_gate.x<y`）、**0/20 带门槛**；246 份 `steps.log`
  里 **16 行** `submit.stage_two`，失败 token **32 个只有 11 个（34.4%）同行有读数**（全是 `train_ic`，
  因为它恰是印出来的两个数之一），`train_icir`(10)/`max_cs_corr`(5)/`winsor`(4)/`val_long_excess`(2)
  **一次都没有数字**，带门槛 **0/16**。后果是**不可复算**：按今门槛复算 20 条里 **2 条与记录自己的数
  矛盾**（`a20_turnvol_yoy_cpxnp_tri_5d` 记 `train_ic` 而 `train_ic=0.037089>0.025`；
  `sml_fsirev_atc3` 记 `train_icir` 而 `train_icir=0.676145>0.30`）——不是当年判错，是**当年那版门槛
  没留下来**。第二病：`scripts/audit_promotion_consistency.py` 只按 **8 行** `_SPEC` 手工复算，
  **少了 `n_days` 与 `val_sign_flip`**，且读**存档的** `val_ic_retention` 而非重算（纪律 384）、
  把单边门槛写成 `abs_le`、把「相关没测到」注成「0.0 通过」。**诚实边界**：两版 dry-run 同为
  「全过 0 / 字段不全跳过 9 / 建议改 0」⇒ **今天零翻转**（`min_eval_days=None` 使 `n_days` 路不可达、
  存档 vs 重算保留比 **0/152 不一致**），本缺陷是**潜伏且不可见**，不是「改口径多放行 N 条」。
  **处置**：`delivery_checker.py` 新增 `STAGE_TWO_CRITERIA`（10 条判据名的**唯一真源**，阈值仍留
  `ProductionCriteria`）+ `_criterion_record(value, threshold, op, *, measured=None, **detail)`
  （`{"value","threshold","op","measured"}`，`threshold is None` 补 `disabled`，`measured` 缺省按
  `value is not None`）+ 局部 `note()` 覆盖**每个判据的每个分支**（通过/拒绝/跳过/未启用）+ 保留比子阶段
  整个留下并用 `setdefault` 合 `extra`（纪律 386）+ `extra["gate_numbers"]` **无条件**写；`submit.py`
  三层（payload `"extra": stage_two_extra` / 日志 `gate={名:读数}` / 失败分支 `metrics_patch` 并
  `"stage_two_gate"`）——结论与尺子落进同一条记录；审计侧引入 `STAGE_TWO_CRITERIA` +
  `_CRITERION_SOURCE`（10 条，逐条声明 `spec`/`derived`/`special`/`conditional`）+ `_criteria_gap()`
  **缺口非空就 `return 2` 拒绝 `--apply`**，保留比改**重算** `|val_ic|/|train_ic|` 并标
  `min_val_ic_retention_src`，补 `val_sign_flip` / `n_days<min_eval_days` 两行，`--apply` 加
  `ruler`/`criteria` 且理由串按 `len(STAGE_TWO_CRITERIA)` 计数（不再写死「8 条」）。
  回归 `tests/test_stage_two_gate_evidence.py`（**31 项**：两态判据表齐 / 四字段 / 门槛逐条等于
  `ProductionCriteria` / 三态（缺 IC 与 `NaN` ⇒ `value is None`+`measured False`；未启用 ⇒
  `threshold None`+`disabled`）/ **14 组失败矩阵的 token 归宿**（每个 token ∈ 判据名 ∪ `sub_reasons`
  ——唯一逻辑源的可执行版）/ 子阶段证据上传 / 第二份实现覆盖锁 + 缺一格即 `return 2` / `submit.py`
  结构锁），相关组 **250 项**全绿；顺带改绿 `test_stage_two_dual_ruler::test_none_disables_ruler_without_extra_noise`
  （原断言 `extra == {}`，改为**它的本意**：三个 `dual_ruler*` 键不许出现且 `mean_rho`/`k20` 必须
  `disabled`——不是放宽，是把「不许有噪音」与「不许有证据」分开）；复现 `testtmp/_probe_ot_*.py`、
  `_probe_ot_tokens.py`、`_old_audit.py`（新旧审计对跑）。**纪律 387**：判据名必须能从一个模块级常量
  完整枚举，第二份实现必须逐个声明怎么覆盖，**清单不齐就跑不起来**（分叉最贵的代价不是分叉，是
  不可见——`n_days`/`val_sign_flip` 少了一年多没人发现）；**纪律 388**：裁决必须随身携带它的尺子
  （读数/门槛/方向与结论同一条记录），裸 token 不是审计线索，是「我判过了，你别问」。
  **未动**：`min_eval_days=None`（改成数字会让 95/152 条因 `n_days<240` 掉线，另议）、
  `factor_reviewer.py` 第三份 `1e-9` 守卫、`StageOneStats` 的 `or` 双键回落、阶段二阈值与
  `REPLACEMENT_CORR_TRIGGER`、存量 12 条 reasons 与 16 行日志不回填（门槛不可反推）、没重跑任何因子
  ⇒ §70.53 四窗基线不用重跑。
- **冗余门的操作数是「没有可比对象」的哨兵：15/152 条候选凭一个 0.0 过门（§70.282，缺陷 OR，2026-12-12 已修）**：
  `max_abs_corr` 是两阶段交付里唯一判断「这个因子别人做过没有」的读数（候选门 0.50 / 正式门 0.40，
  两道都是「`>= 阈值` 才拒」），修前它有三条坍缩路径全把「一个可比对象都没有」写成数值零：
  `similarity._max_abs_corr_from_neighbors` 的 `max(vals) if vals else 0.0`、`submit.py` 手搓的
  `{"max_abs_corr": 0.0, "top_neighbors": []}`、读侧 `.get("max_abs_corr", 0)` 与正交召回的
  `(ortho.get("max_abs_corr") or 0)` ⇒ **`0.0 >= 0.40` 恒假，「没测到」等于「最不冗余」**。
  语料实测：候选 registry **152 条 `similarity` 全在**（`basis` 全 `sample_row_ids`），其中
  `max_abs_corr == 0.0` 的 **15 条（9.9%）`top_neighbors` 全为空**、`similarity` 只有
  `{kind,basis,max_abs_corr,top_neighbors}` 四个键（**连分母都没有**），且**全在入库序位 0–14**
  （`ov_gap_w20_q05_e3`…`funda_ocfps_x_price_blend3p_cd5_ema3`）；参照集本身就极小
  （`production_main` **2** 个成员 / `candidate_main` **0**）⇒ 空参照集是常态不是边角。
  有限值分布 p25 0.2931 / p50 0.3480 / p95 0.4716 / max 0.4985，`[0.40,0.50)` **43/152 = 28.3%**
  （与 §70.28 一致），哨兵那个 `0.0` 恰好是分布里**最好的一格**却毫无信息。日志侧反证：
  210 个 `.log` 去重后 **82 条 `submit.stage_one` 读数全有限**（p50 0.4036 / max 0.5685）、
  `0.0` **0 条** —— 哨兵与「测到 0」同形，连取证都取不到。第二病
  `_detect_replacement` 的 `float(...get("max_abs_corr", 0))`：缺键静默当 0、显式 `None` 直接
  `TypeError` 打断提交。第三病正交召回只有「尝试数」`compared_factors`，没有「测到数」。
  **处置**：产出方新增 `SIM_UNMEASURED_NO_NEIGHBOR / NO_SAMPLE_SUMMARY / NO_FINITE_CORR`
  + `similarity_unmeasured()`（`max_abs_corr: None` + 理由 + `n_compared`/`n_candidates`/
  `n_sample_rows`，键形状恒定），三条坍缩路径各给具名理由与分母；读侧唯一实现
  `delivery_checker.corr_readout()`（缺键 / 显式 None / 非数值 / 非法分母一次归位），两道门只读它；
  **裁决逐位不变**（测到 `>=` 照旧拒、非数值仍 fail-closed 并落 `max_cs_corr_unusable`、
  未测量放行但落 `max_cs_corr_unmeasured`），`_corr_extra` 让
  `test_stage_two_dual_ruler::test_none_disables_ruler_without_extra_noise` 的 `extra == {}` 一行未改继续绿；
  `submit.py` 日志加 `max_corr_unmeasured`/`_n_compared`/`_n_candidates`，`ingest.py` 门槛改
  `is not None and >=`，`_orthogonality_check` 补 `measured_pairs` 并删 `or 0`、`compared_factors`
  语义保持不动。回归 `tests/test_corr_three_state.py`（**31 项**）+ **19 文件 389 项全绿**
  （387 passed / 2 skipped）；复现 `testtmp/_probe_or_final.py`、`_probe_or_find3.py`、`_probe_or_zoos.py`
  （只读 JSON / `.log` / 索引，**不加载面板**）。**纪律 381**：距离/相似度类量不得用
  `max(x, default=0)` 或 `or 0` 兜底（0 在「越接近 0 越安全」的判据里是最宽松的一格）；
  **纪律 382**：门槛的「尝试数」与「测到数」必须分列；**纪律 383**：`>=` 型门槛的缺测默认值
  必须让缺测可见（别借合法读数搭便车）。**未动**：阈值 0.40/0.50 与 §70.28 的定调、
  `REPLACEMENT_CORR_TRIGGER=0.4`、`StageOneStats` 的 `or` 双键回落、`factor_reviewer.py` 的 `1e-9` 守卫、
  存量 15 条 registry 与 82 条日志不回填（`unmeasured_reason` 不可反推）、没重跑任何因子
  ⇒ §70.53 四窗基线不用重跑。
- **IC 的尺子换了两轮，读侧一格都没搬：页面唯一能读的显著性还是作废的 iid 版（§70.278，缺陷 ON，2026-12-12 已修）**：
  §70.244（NH）已把「IC 是否离开 0」从 `ic_ir·√n` 换成重叠感知的 HAC `z`，`_blended_oos_ic` 也把
  `z`/`z_iid`/`z_method`/`z_lags`/`n_eff_overlap`/`variance_inflation` 一起落了盘，**但三个消费点一个键都没搬**：
  `list_trainings` 只取 `ic_mean`/`ic_ir`（`n_days` 在库表那侧才有）、`get_training` 原样回块、
  `list_composite_factors` 多取一个 `n_days`，`format.js` 与两个面板连「显著性」这一列都没有
  ⇒ 读者唯一能自己算的量就是 `ic_ir·√n_days`，**正是被作废的那把 iid 尺子**。同语料两遍重算逐日截面 IC
  的四个持有周期：`z_iid`/`z_hac` = **10.05/9.13（ld1，1.21×）/ 12.42/8.33（ld3，2.22×）/
  15.32/5.96（ld10，6.62×）/ 9.86/2.63（ld20，14.09×）**，有效天数掉到 **7.2**；`√(n/h)` 那种代理
  **低估**真实膨胀（ld20 代理 2.67× vs 真实 14.09×）⇒ 「心算打个折」不是出路。存量 **0/97** 份 report 带 `z`
  ⇒ 修后首屏 97 行全落 `iid_only`，而修前排最前的几条是 `z_iid = 20.51 / 17.89 / 16.83`（ld5）。
  **处置**：唯一实现 `backend/ic_significance_view.py::ic_significance_readout`（键形状恒定；缺 `z_iid`
  才按 `ic_ir·√n_days` 反解并置 `z_iid_derived`；`n_days<=0` 不许反解；`bool`/`nan`/`inf` 都不是读数；
  `IC_MIN_ABS_Z=2.0` 同 `resolution.MIN_ABS_Z` 但**故意不 import** 以免 numba/pandas 进热路径；
  `verdict ∈ {significant, judged_flat, iid_only, unmeasured}` + `judged` + `note`），三个消费点全走它
  （**只新增 `oos_ic_sig` 键，原块逐位不改**）；读侧唯一实现 `format.js::icSignificanceText`
  （`z +5.96` / `z +1.70 判不动` / `iid z +7.60*` / `未测`，title 写明 HAC lags、有效天数、膨胀倍数与
  「`ICIR × √天数` 不可用于判读」），`MlOpsPanel` 加「显著性」列 + `icSigMix` 提示行（混态与全表未测各一句），
  `MlPanel` 加 headline 卡与库表列，组件只搬运。**数值一个没动、判定链一个没动** ⇒ §70.53 四窗基线不用重跑；
  存量 97 份 report 与 17 条库记录不回填（`z` 不可反推，只能重跑）。回归
  `tests/test_ic_significance_readside.py`（**17 项**，真跑 node 对账 + 三条结构锁 + 真语料不变式
  「带 `z` 的不许判成 `iid_only`」），相关组全绿；复现 `testtmp/probe_on_readout.py`、`probe_on_js.mjs`。
  **顺带修绿一条既有红测试**：`test_ml_blind_test_isolation` 的入库去重用例三份 report 都没带
  `label_days`，而 §70.273 之后「周期读不出」一律走 `caliber_unknown`（不覆盖）⇒ 它等
  `duplicate_inferior` 恒红，修法是补同口径 `label_days: 5`（恢复它的本意），不加断言绕过。
  **纪律 372**：尺子换掉之后必须清点**每一个读出这个量的地方**——产出侧换了、读侧没换，旧尺子就还在
  台面上，而且比修之前更危险（页面上只看得见作废的那个数）；**纪律 373**：第三态文案必须带「为什么
  不可判读」，一个光秃秃的 `*` 会被当脚注跳过；**纪律 374**：反解出来的量必须自报来源
  （`z_iid_derived`），否则下一个人分不清「落盘读数」与「现算近似」。
- **「低价过滤」那一格在真实语料上从未给出过读数，阈值还是写死的 10 元（§70.277，缺陷 OM，2026-12-12 已修）**：
  `stacking_ops_service._score_overview` 的低价过滤块与 §70.276 同源同写法：①`load_panel_from_cne(start=end=分数日)`
  + `p.xs(last)` ⇒ 面板只要比 pred 晚一天就整份取空，`KeyError` 被 `except` 吞成「不可判定」——
  真实语料（pred 最新分 **2026-11-27** / v11 面板止于 **2026-11-25**）**这一格从上线起恒为「未知」**，
  且 `latest_day_codes`/`latest_day_priced`/`filter_low_price_coverage`/`filter_low_price_priced`
  **四个键根本不存在**（不是 `None`）；②不传 `keep_columns` ⇒ 展示接口把 232 列全量物化（内存红线，
  且与主缓存 `include_fundamentals=True` 口径不一致）；③读数没有日期主语；④上界 `10.0` 写在判定里，
  而真源是 `core.trading_config.GATE_PRICE_CEILING`。读侧另有假零 `(…coverage ?? 0) * 100` ⇒ 缺测印
  **`0.0%`**。**修后同语料实测**：请求窗口 `2026-11-07~11-27`、`keep_columns=("close",)`、
  `filter_price_date=2026-11-25`、`latest_day_codes=2077` / `priced=2075`、`coverage=0.999`、
  `filter_low_price_share=0.999`（**2073/2075 只 ≤10 元，2 只越界**）、`filter_low_price=false`
  （价格分位 0.95/3.82/5.43/7.40/10.09）。**处置**：新增**价格窗口唯一实现**
  `_load_price_slice(day, columns=())`（`_latest_watchlist` 与 `_score_overview` 都改走它，服务里
  `load_panel_from_cne(` 只剩一处调用）+ `_low_price_ceiling()`（读不出/非有限/≤0 ⇒ `None` ⇒ 不判并留
  `filter_check_error`）+ 五个键**分支前先摆成 `None`**（键形状恒定，读侧不用猜）+ 新增
  `filter_low_price_share`/`filter_price_date`/`filter_price_note`/`filter_low_price_threshold`；
  读侧唯一实现 `format.js::lowPriceFilterText`（`已启用` / `未启用（2/2075 只 >10 元）` / `未测` + 分母与
  价格日 in `note`/`title`），`MlOpsPanel.vue` 只搬运，删掉「≤10 元」两处写死文案与 `?? 0` 兜底。
  **未动**：`GATE_PRICE_CEILING` 的值、引擎侧 `price_ceiling=0.0` 的「不启用低价池」、`signal_universe_mask`
  四道判据、`pool_size` 语义、`pred_demo` 与面板缓存、§70.53 四窗基线（只动读侧）。回归
  `tests/test_ops_low_price_filter.py`（**24 项**，含三条结构锁：`_score_overview` 里不许单日请求 /
  不许字面量 `10.0`、服务里 `load_panel_from_cne(` 只允许一处且不在 `_latest_watchlist`、
  `format.js` 助手是读侧唯一实现），相关组全绿；复现 `testtmp/probe_om_lowprice.py`。
  **纪律 370**：同一个量在同一个服务里只允许有一条取数链（第二条调用 = 第二次「单日请求/忘传
  `keep_columns`/吞异常」的机会）；**纪律 371**：布尔判定必须与它的比例同屏（`false` + `0.999`
  才是完整读数，365 的布尔版）。
- **最新名单的一手合计把「没有价」算成 0 元、把「不知道价」印成「买不起」（§70.276，缺陷 OL，2026-12-12 已修）**：
  `stacking_ops_service._latest_watchlist` 三病同源：①`load_panel_from_cne(start=end=分数日)` 只求
  那一天 ⇒ 面板比 pred 晚一天就整份取空（真实语料 pred 最新分 **2026-11-27**、共享 v11 面板止于
  **2026-11-25** ⇒ `xs(2026-11-27)` 抛 `KeyError` 被 `except` 吞成 `snap_panel=None`），而价格其实
  有 —— pred 的 2,077 个代码里 **2,075 个在 11-25 有收盘价**；②`total_lot_amount = fillna(0).sum()`
  把缺价印成 **`一手合计 0 元`**、部分缺价静默少算且无分母；③`affordable_700` 对 NaN 走
  `bool(... and ...)` ⇒ **False** ⇒ 整列印 **✗「买不起一手」**（不知道价 ≠ 买不起），且 `700` 是
  写在判定里的魔法数（违反统一配置中心纪律）。**修后同语料同日的实测**：`price_date=2026-11-25`
  （`price_note` 明写）、名单 10 只 `close_coverage=1.0`、一手合计 **4,490 元**
  （`lot_amount_priced=10`）、**8 ✓ / 2 ✗ / 0 未测**（逐只 623 ✓ 738 ✗ 374 ✓ 768 ✗ 262 ✓ 167 ✓
  506 ✓ 354 ✓ 333 ✓ 365 ✓）；修前同页是 **0 元 / 10 只全 ✗**。**处置**：常量
  `WATCHLIST_PRICE_LOOKBACK_DAYS=20`（窗口宽度，不是阈值；覆盖最长 9 天连休）+ `_price_day`
  取「≤ 分数日的最后一个交易日」并回传**实际用的那一天** + `_lot_block` 唯一实现（`total_lot_amount`
  一只都没价时是 **`None` 不是 0**，另给 `lot_amount_priced`/`lot_amount_unknown`/`close_coverage`
  /`lot_size`/`lot_budget`）+ 行内 `affordable_700` 改 **`affordable_lot` 三态**（`True`/`False`/
  `None`）+ 预算真源新增 `core/trading_config.WATCHLIST_LOT_BUDGET_YUAN = 700.0`（`_watchlist_lot_budget()`
  把读不出/非有限/≤0 折成 `None` ⇒ 不许再给 ✓/✗）+ 请求带 `keep_columns=("close","is_st")`
  （内存红线；`is_st` 缺了会静默不剔 ST）。读侧唯一实现 `format.js::watchlistLotText` /
  `affordableLotCell`，`MlOpsPanel.vue` 只搬运（列头跟着配置中心走，不再写死 700）。**未动**：
  `signal_universe_mask` 的板块/ST/停牌/低价四道判据与 `price_ceiling=0.0`、`pool_size` 语义、
  `pred_demo` 与面板缓存、§70.53 四窗基线（只动读侧）。**注意**：面板缓存 `v11→v12` 是今日 PIT
  修复 `a4a213c5` 的有意失效，与本缺陷无关，不要记成缺陷。回归
  `tests/test_ops_watchlist_price.py`（**27 项**，含「一只都没价 ⇒ `None` 不是 0」「预算读不出 ⇒
  全 `None`」「`_latest_watchlist` 请求的是窗口不是单日」三条结构锁），相关组全绿；
  复现 `testtmp/probe_ol_watchlist_final.py`（只读 parquet 切片 + monkeypatch 加载器，**不加载面板**）。
  **纪律 367**：读数的主语必须包含「在哪一天测的」（`price_date != score_date` 必须同屏印出）；
  **纪律 368**：缺测读数不许借道数值零值或布尔否定值（`fillna(0)` 造「免费」、`bool(NaN 比较)`
  造「买不起」，第三态必须在**产出方**成型）；**纪律 369**：展示层用到的每个阈值都必须在配置
  中心有名字（判定里的字面量 = 页面上的徽章没有可追溯口径）。
- **运营总览的「来源训练」按 mtime 猜、行数比拿两个母体相除（§70.275，缺陷 OJ，2026-12-12 已修）**：
  `stacking_ops_service._score_source_run()` 修前拿 `scores.parquet` 的 **mtime 最新**当「这份
  `pred_demo` 是哪个 run 推的」，再拿它的行数当 `rows_ratio` 分母。真实语料（pred 1,043,479 行 /
  586 天 / 2024-07-01~2026-11-27；`stacking/` 下 **51 份** `scores.parquet`）：mtime 最新的
  `20261211_200005` 自己的分数只到 **2024-12-23（236 天）**，与 pred 只重叠 **119/586 天
  （20.3%）**、(日期,代码) 对覆盖 **0.2473**、逐日超集 **0/119** —— 而页面印的 `0.896`
  = `1043479/1164403` 是两个不相交母体相除，看起来完全像「10% 被低价过滤掉」；同一处假
  provenance 还让训练历史把那个 2024 年的 run 高亮成 `current`。**两个元数据信号都不可用**：
  mtime 不可用（见上）；行数也只能排除不能确认（**34/51 行数小于 pred**，中位 608,377，
  但 `20261211_200005` 行数比 pred 还多仍然只覆盖 20.3% 的日期）。**最接近的那份也不是来源**：
  `20260914_123346` 对覆盖 0.8957 / 超集天数 0.2585（530/586），即 **74.1% 的共同天数里 pred
  含有它没打分的代码**、**10.43%（≈108,835 行）落在它从没产出的 (日期,代码) 对上** ⇒
  `pred_demo` 是**多源袋**，「来源训练」没有主语。**处置**：判据改实测两遍读 + 懒升级——
  第一遍只读 51 份 `date` 列（1.8 s）粗筛，第二遍才读 `code` 列（最大 4.6 M 行 ≈3.8 s/份），
  **一命中就停**（`PRED_SOURCE_CODE_TRIES=2`）；常量 `PRED_SOURCE_MIN_DATE_COV=0.5` /
  `MIN_PAIR_COV=0.95` / `MIN_SUBSET_FRAC=0.95` / `MAX_CANDIDATES=3`；新增 `_scores_files` /
  `_day_code_sets(path,want_code)` / `_pred_day_sets` / `_source_ok` / `_pred_source` +
  md5 缓存 `_score_source_run`（全量扫描 **7.75 s → 缓存 0.029 s**）。`_score_overview` 只在
  `source_rule=='single_source'` 时才给 `source_train_id`/`source_rows`/`rows_ratio`，且
  **行数比分母改成「同一批日期内的行数」**（`source_rows_in_range`），否则一律 `None`；
  `source_rule`/`source_note`/`source_candidates`/`source_n_scores_files` 三态下发。
  **同函数第二病**：低价过滤 `bool((low <= 10.0).all())` 在有价子集上算、却按 pred 侧只数说
  「全部 ≤10 元」⇒ 新增 `latest_day_priced`/`filter_low_price_coverage`/`filter_low_price_priced`，
  覆盖率 <`PRED_PRICE_MIN_COVERAGE=0.99` 时 `filter_low_price=None`（未知）并留
  `filter_check_error`。前端 `MlOpsPanel` 改三态 + 「为什么不可判定」行 + 「最接近的 run」行，
  股票数印「其中 k 只有收盘价」、低价过滤印有价子集读数；`source_train_id` 为空时**不点亮任何
  行**（修前会点亮那个 2024 年的 run）。回归 `tests/test_ops_pred_source.py`（**12 项**：真值表 /
  常量锁 / 无文件 / 窗口不相交 / 单一来源 / **分母只数同期行数** / **mtime 不是证据** / 部分覆盖 /
  懒升级 / 缓存 / 低价源码锁 / 真语料不变式），相关组 **109 项**全绿；复现
  `testtmp/probe_op_pred_source_final.py`、`probe_op_rows_floor.py`。
  **纪律 364**：判定「哪次 run 产生了这份产物」必须读数据本身（日期窗口/代码集合/行数分布），
  mtime/size/目录名只能当提示，**元数据永远不能成为主语**；**纪律 365**：比值必须有同母体的
  分母，母体不确定时**不给数**——一个可信的分母错位（`0.896`）比一个空值危害大得多；
  **纪律 366**：「不可判定」是一等结论，必须在 UI 占位（徽章 + 为什么 + 最接近的候选），
  不许用裸 `—` 混过去。**未动**：不过滤/不重排训练历史、`pred_demo` 一行未改、存量 51 份
  `scores.parquet` 与 97 份 report 不回填、只动读侧 ⇒ §70.53 四窗基线不用重跑；
  **低价过滤那半今天仍不可实测**（要说清取到价格的只数必须加载面板，属重型操作）⇒ 记结构缺口；
  `_latest_watchlist` 的 `total_lot_amount = fillna(0).sum()` 仍在，留作下一轮。
- **训练历史把 1/3/5/10/20 日的 OOS IC 并排成一列，读不出的还印成「持有5d」（§70.274，缺陷 OI，2026-12-12 已修）**：
  §70.273 修的是**库**那侧的跨周期比较（`overwrite` 判定 + 指纹），同一根骨头在 `MlOpsPanel`
  的「训练历史」上还在：它读的 `oos_ic_mean`/`oos_ic_ir` 同样由 `--label-days` 决定口径，
  而修前**连一列持有周期都没有**。真实语料（134 目录 / 97 份可读 report）按 mtime 倒序首屏
  10 行 `label_days = [5,5,无report,10,3,5,1,5,5,5]`，带 IC 的 9 行跨 **1/3/5/10 四种周期**，
  而**表内最大的 `ic=0.0958` 正是唯一那条 10 日**（第二名 0.0835 是 5 日）⇒ 页面读成
  「最好的训练是 0.0958」，实际是「那行预测 10 日后向收益」。全语料 `ld` 分布
  **5×90 / 20×4 / 10×1 / 3×1 / 1×1**（97 全可读），另有 **37 个目录没有 report**
  ⇒ 那些行的周期是第三态。第二病：`MlPanel.vue::paramSummary` 写
  `` `持有${t.label_days ?? 5}d` ``，首屏那条无 report 的 `20261206_133208` 就印
  **「持有5d」**——从未记录过的入参被显示成已知（纪律 212 的读侧版）。第三病（同族）：
  两处 `gate_passed ? '通过' : '未过'` 把 `report["gate"]` 缺失的 **2/97** 印成「未过」。
  **处置**：归一化只有一份实现 `alphaagent/core/label_horizon.py`（`_to_days`/`horizon_of`/
  `horizon_token`；布尔先挡、非整数不截断、读不出 ⇒ `None`，**绝不回落 5**；放 `core/`
  是因为 `alphaagent.factor.stacking.__init__` 会拖 numba/pandas 进 FastAPI 热路径），
  库侧 `_horizon_token`/`_horizon_of` 退为薄别名（指纹读数逐位不变）；`stacking_service`
  新增 `_train_horizon`（**args 优先**，§70.264 之后入参才随 run 落盘——本语料 97/97 无 `args`，
  故核心路径今天走顶层兜底，args 优先**潜伏但可达**）并下发
  `label_days`/`oos_ic_label_days`/`oos_ic_caliber`（纪律 359）；前端判据收进
  `format.js::horizonCell`（`compositeIcText` 与 `trainHorizonText` 都成它的文案壳）+
  `trainHorizonMixNote`（混口径与**全表都未知**各给一句，后者不许静默）+ `gateCell` 三态；
  `MlOpsPanel` 加「持有周期」列与橙色提示行，`MlPanel` 库表 Gate 与 `paramSummary` 改走同一实现。
  **排序那一半不是缺陷**：`list_trainings` 按 mtime 倒序（时间序不是质量序）⇒ 本缺陷纯在读侧，
  处置是加列加提示，**不过滤、不重排、不重新打分**（与 OH 的本质差别：那边周期驱动 `overwrite`
  决策会真的丢数据）。只动读侧 ⇒ §70.53 四窗基线不用重跑；存量 97 份不回填；37 个无 report
  目录保持 `status=unknown`；口径断层（2026-09-10→12-11 横跨 EC/ED 修复）照旧不可换算。
  回归 `tests/test_training_horizon_caliber.py`（**73 项**，真跑 node 对账 + 五条结构锁 +
  两条真语料不变式），相关组 **219 项**全绿；复现 `testtmp/probe_oi_train_horizon.py`。
  **纪律 361**：读读数前先答「它在什么口径上算的」，**读不出必须印未知**而不是印默认值；
  **纪律 362**：混口径检测器在「全表都未知」时也要说话（「只有一种口径」与「一处口径都没有」
  不是同一件事，双态实现会把后者静默）；**纪律 363**：同一判据跨语言/跨消费层时只能有一份
  逻辑源，另一侧要么薄包装要么只搬结果（304/309 的跨语言版）。

- **组合因子库把不同预测周期的 OOS IC 当成同一个数（§70.273，缺陷 OH，2026-12-12 已修）**：
  `compute_combo_fingerprint` 的身份只有「方案 + 特征集合 + 挖掘终点」，**没有 `label_days`**，
  而 `--label-days` 决定标签怎么造、重叠期与惩罚期 —— 同特征同终点只改持有周期的两次 run
  预测的不是同一个东西，在指纹里却同形。真实语料（97 份 `stacking/*/report.json`、96 份可读）：
  修前折出 **48 个指纹**，其中 **2 个横跨多种周期**（`eaecf6b398914b49` = ld `[5,5,20,5,5]`；
  `edd41a347c428517` = ld `[5,5,1,3,5,10,5]`），这两组内部 `ic_mean` 极差最大
  **0.0958−0.0536 = 0.0422（74%）** ⇒ 入库那条「IC 更高才覆盖」在拿两个量纲不同的数比大小。
  **但「跨周期比较系统性偏乐观」不成立**（按周期分组：ld5 n=90 中位 +0.0630 而 ld20 n=4 中位
  +0.0594、ld10 那份全语料最高）⇒ 正确结论是**不可比**，不是「减一个偏移量」。
  第二病：**0/17 条 `metrics_json` 带任何口径键**（`provenance` 有 `label_days` 17/17 但判定与
  展示都不读它）⇒ 页面上 17 个数并排在一列、一个字不说几日标签。第三病（今天的可见后果只有
  一条，但它在榜首）：线上库 17 条是 **5 日×16 + 20 日×1**，那唯一一条 20 日
  `cf_20261128_231423` 的 IC **0.0887 是全库最高**（第二名 0.08485）。
  **处置**：`_FP_VERSION=2` + `label_days` 进指纹（`ld=` 走三态 token，读不出自成一体）+
  `legacy_combo_fingerprint` 只用于找回存量；`_CALIBER_KEYS`/`_caliber_from_report`（**args 优先**，
  §70.264）/`_caliber_from_stored`（`caliber`→`provenance`→顶层，只填 `None` 槽）+ 落
  `metrics["caliber"]`；`compare_composite_quality` 五步（新端无 IC → 旧端无 IC 仍覆盖 →
  周期读不出 → 周期不同 → 同周期带符号比）、`caliber_match` 三态**与 decision 同一条记录**落库，
  `_INGEST_RULE` 改名 **`signed_ic_mean_same_horizon`**（⇒ 跨这天 `rule` 不可同表）；去重改
  「新指纹 OR 旧指纹」并逐候选比它**自己存的**周期（同指纹全属别的周期 ⇒ 记一条并另建条目）；
  `list_composite_factors` 下发 `label_days`/`caliber`，`format.js::compositeIcText` +
  `COMPOSITE_LIB_CALIBER_RULE='same_horizon'` 印 `20d` / 读不出印 `周期未知`（**不回落 5 日、
  不印 0**），`MlPanel.vue` 库表加「持有周期」列且只搬运。
  顺带修一个真会崩的次生缺陷：id 是**秒级**时间戳，不同周期各成一条后同一秒入库两条会
  `UNIQUE constraint failed: composite_factors.id`（本轮第一版就是这么崩的）⇒
  `_unique_entry_id` 撞号接 `_2`/`_3`。
  **诚实边界**：`combo_fp` 在 17 条里 3 个 `NULL` + 14 个互不相同 ⇒ 覆盖路径**触发 0 次**，
  跨周期覆盖记**潜伏但可达**（测试里已构造）；只动判定与展示 ⇒ §70.53 四窗基线不用重跑；
  存量 17 条不回填。另记一条**口径断层**：这 17 条跨 2026-09-10→12-06，横跨 EC/ED 引擎修复
  ⇒ 即使同周期，跨 12-06 的两侧也是两把尺子。回归
  `tests/test_composite_library_caliber.py`（**43 项**：身份 5 / 口径块 5 / 判定 8 / 入库 9 /
  读侧 5 / 真语料不变式 1，含 AST 结构锁「比较里没有 `abs`」与「真语料不许有指纹跨周期」），
  相关组 **126 项**全绿；复现 `testtmp/probe_oh_fingerprint.py`、`probe_oh_library.py`。
  **纪律 358**：身份字段必须覆盖**改变被比较量纲**的参数（指纹/缓存键/去重键少哪个语义参数，
  「同一条」就会跨两个量纲被比较）；**纪律 359**：三态（同口径/明确不同/读不出）必须与结论
  **落在同一条记录**里上报；**纪律 360**：把「重复」改成「不重复」的同时要检查 id/主键/文件名
  是不是按秒按天生成的，否则新行为一上线就撞键抛错。
- **「多样性增益」拿 20 日标签的单因子 IC 去减 5 日标签的组合 IC（§70.272，缺陷 OG，2026-12-12 已修）**：
  `MlPanel.vue` 那颗 `bestSingleIc()` 在**整张 `decay_table`** 上取 `Math.max(...ic_oos)`，再减
  `oos_ic_blended.ic_mean`。而 `--split-models` 下每行的 `ic_oos` 是按**它自己那个频段的 label
  节拍**算的（`decay_table(..., horizon_days=gr.label_days)`，调用处打 `row["frequency"]`），
  `oos_ic_blended` 却是融合后**统一节拍** ⇒ 拿 20 日标签的单因子 IC 去减 5 日标签的组合 IC。
  真实语料（97 份 report / 95 份带衰减表 / 3435 行，`frequency` 分布 `None` 2048 / `1d` 210 /
  `5d` 267 / `20d` 910，**0 份**把无键与具体频段混排）：**21/95 份是混节拍表**，其中 **16/95 份**
  的 argmax 落在非本 run 节拍（全是 `20d`），差距 **+0.0255 ~ +0.0522**
  （`split_models_ops_20261030_162908`：20d +0.1230 vs 5d +0.0708）。修后 **16/95 读数改变、
  **13/95 由负翻正**，全语料负占比 **90.5% → 76.8%**、中位 −0.0136 → −0.0097
  （「组合打不过最强单因子」多数仍成立，收回的是那 13 份被异节拍顶掉的）；**74/95 份无
  `frequency` 键（非 split run）读数逐位不变**。第二病：`max` 的候选母体（本语料 8~51 个）与
  该行 OOS 天数（`n_oos_days` 本语料 **0/3435 行**有，§70.261 之后才落）一个都不印；
  第三病：`gain >= 0 ? 'ic-pos' : 'ic-neg'` 对 `null` 恒 `false` ⇒ 算不出时印**空白 + 红**。
  **处置**：判据只在 `format.js::diversityGainText` + `GAIN_CALIBER_RULE='same_horizon'` 写一次
  （按 `frequency` 对齐 `label_days`；缺读数不进候选但计入母体；并列按名 tie-break；随读数下发
  `n_candidates`/`n_days`/`n_dropped`/`caliber`/`note`/`title`；算不出走 `未测` 且**不标红**），
  组件只搬 `diversityPick`，删掉 `bestSingleIc`/`diversificationGain`/已无引用的 `blendedIc`。
  **订正 §70.271 四、那条顺带记录**：那里猜「这是 max-vs-中位的口径题」，实测表明 max 没错
  ——错的是**取最大的池子装了两个节拍**，处置是收窄池子而不是换统计量。只动读侧 ⇒ §70.53 四窗
  基线不用重跑、存量不回填。回归 `tests/test_mlpanel_diversity_gain.py`（**15 项**，真跑 node
  对账 + 结构锁「不许再出现 `Math.max(...ics` / `bestSingleIc()` / `diversificationGain()`」+
  真语料不变式「无 `frequency` 的表必须 `single_horizon` 且 `n_dropped==0`」），相关组 **83 项**
  全绿；复现 `testtmp/probe_og_best_single_ic.py`、`probe_og_population.py`。
  **纪律 356**：相减的两个数必须同节拍/同层聚合——「A 比 B 多多少」先答两边是不是一把尺子；
  **纪律 357**：凡「挑出最好的那个」的读数，页面必须同屏给候选母体与每个候选的样本量。
- **「衰减对照 Top20」按 |IC| 挑、曲线峰值把后端口径丢掉（§70.271，缺陷 OF，2026-12-12 已修）**：
  `MlPanel.vue` 两处读侧自算，同一病根——**挑极值时既不看符号也不看母体**。
  ①`decayRows` 按 `Math.abs(b.ic_oos || 0)` 降序取前 20（纪律 302/307）⇒ 方向反掉的因子被当
  「最强」排到图最上面；真实语料（97 份 `stacking/*/report.json`、95 份带衰减表、3435 行）
  **`ic_oos < 0` 268 行（7.80%）**，按 |IC| 取前 20 时 **49/95 份的图里混进负 IC 行（130 行）**、
  **3/95 份被顶掉一个正 IC 行**（`ml_update_blind_20261108_171954` 用 −0.08287 的
  `b1c_mgnbuy_gate_lowto` 挤掉 +0.07148）；46/95 份本来就 ≤20 行。②`bestSubset` 自己
  `reduce` 取 max，**丢掉 §70.270 刚下发的 `subset_curve_summary`**（`best_z`/`best_n_days`/
  `inference`/`delta_best_vs_full`/`flags` 一个不印），且 `r.blended != null` 放过 `NaN`
  （JS 里 `NaN != null` 为真）⇒ 首行 NaN 时 reduce 恒返回它、页面印 `k=NaN`。**处置**：判据只在
  `format.js` 写一次——`pickDecayRows`（带符号降序、缺读数不进排序但计入母体、负行单列越负越前、
  并列按名 tie-break、真 0.0 保留、`caliber`/`note`/`title`）+ `subsetPeakText`（有 summary 就印
  k/IC/天数/z，`none_unpaired` 或 |z|<2 带 `*` 与告警；只有曲线则前端自算但标 `*`+告警+写明
  口径不同；无有限读数印「未测」）；组件只搬（`subsetPeak`/`decayPick`/`decayChartRows`），
  反向行 OOS 柱标红 `#e2705a`、块头印母体句。**诚实边界**：`|| 0` 那半本语料 0 缺失 ⇒ 潜伏但
  可达；曲线 NaN 格只有 1 份曲线 run 且无 NaN ⇒ 同样不可达；读侧改动 ⇒ §70.53 四窗基线不用
  重跑、存量不回填。回归 `tests/test_mlpanel_read_side.py`（**16 项**，真跑 node 对账 + 结构锁
  「组件里不许再现 `Math.abs(b.ic_oos` / `ic_oos || 0` / `b.blended > a.blended`」+ 真语料不变式
  「修后 Top20 里 0 条负 IC」），相关组 **80 项**全绿；复现 `testtmp/probe_of_decay_sort.py`。
  **纪律 354**：带符号的量（IC/超额/动量）取前 N 一律按代数值排，`abs()` 只许用于本身无方向的量；
  **纪律 355**：后端已把口径算好并下发时组件不许再算一遍——缺的正是 `n_days`/`z`/`inference`/
  `delta` 与告警位，判据是那几个键**有没有被读**（350 的加强版）。
- **「最优规模 k」是在 12 个点估计里挑出来的最大，而且那个「全量」不是报告里的全量（§70.270，缺陷 OE，2026-12-12 已修）**：
  `train_ml_composite.py` 的 ⑦b 块（`--subset-curve`）修前五行内联代码三个病：①`valid` 空而
  `risk_valid` 非空 ⇒ 引 `best['k']` 抛 `NameError`，**崩在一次 24 次重训的长跑末尾**；
  ②`r.get("blended") is not None` 放 `NaN` 过去 ⇒ `max()` 返回第一个元素，印伪造的
  「最优规模 k=1」；③`full = valid[-1]` 把「最大的有读数的 k」当全量。**最要命的是口径**：
  曲线 docstring 写「IC 统一口径 = 主训练 `_blended_oos_ic`」，但融合是**跨模型等权 `nanmean`**，
  报告 headline 走 `--blend-weight`（ICIR）+ 分数平滑 ⇒ 真实语料 `20260907_221540`（97 份里
  **唯一**跑过曲线的 run）全量 k=12 `blended` = **0.04215** vs 同 run `oos_ic_blended.ic_mean`
  = **0.03989**，**相对差 +5.65%**；而「最优 k=11 = 0.04857」对全量只高 **+0.00642**，
  当行没有 `n_days`、没有 HAC `z` ⇒ 噪声还是信号读不出来。本语料 0/12 行缺读数、0 次崩溃
  ⇒ 记**潜伏但可达**。**处置**：常量 `SUBSET_CURVE_BLEND_RULE` + 每行下发
  `blended_ic_ir`/`blended_z`/`blended_n_days`（`_ic` 拆出 `_ic_sig`，走
  `dataset.ic_significance`，**均值逐位不变**）+ 读侧唯一实现
  `model.summarize_subset_curve` / `format_subset_curve`（`_finite_num` 三态、`full_k` 按 k 最大、
  并列取小 k、`inference="none_unpaired"` 明写「未配对，不得据此删因子」）+ 两个 report 分支
  同键 `subset_curve_summary`。回归 `tests/test_subset_curve_summary.py`（**32 项**，含
  `NameError` 格与四条结构锁）+ 相关组 **181 项**全绿；复现 `testtmp/probe_oe_subset_curve.py`。
  **纪律 351**：多候选取极大前必须先答「每个候选项在几个样本上算的、峰值高出基线那截有没有
  分辨力」；**纪律 352**：两条融合口径必须各自带口径名、不许同表（同族 306/309/343）；
  **纪律 353**：长任务的读侧收尾不许裸引用条件分支里的变量，收尾必须对「一个读数都没有」有出口。
- **「衰减保留」那格印的是没有分母的平均：38/95 个 run 显示 >100%、最高 254%（§70.269，缺陷 OD，2026-12-12 已修）**：
  §70.261 把保留比算对了（`decay_usable` 三态 + 可读/全量两格），**但读侧没接**——
  `MlOpsPanel.vue` 训练历史那格写死 `t.decay_retention * 100`，无条件印全量均值、把
  `n_usable/n_total` 整格丢掉。真实语料（97 份 report，95 份带衰减表）：**38 份印 >100%**，
  2 份 `254%`（`ml_update_blind_20261108_*`，76 行，可读 **0/76**）、接着 164%/161%/160%/123%/116%；
  **95/95 的 `retention_usable_mean` 都是 `None`** ⇒ 这些数字今天一个都没有分母保护。
  **处置**：口径判据只在 `decay_retention_summary()` 里写一次（新增
  `display_caliber ∈ {usable, legacy_all_mean, none}`），后端只搬
  （`decay_retention_caliber`/`_unreadable_n`/`_not_measured_n`），前端唯一实现
  `format.js::decayRetentionText(row)` → `{text,title,warn}`：可读 ⇒ `85%（可读 70/76）`；
  旧口径 ⇒ `254%*` + 红色 + 标题写明「旧口径/可读 0/76/可能被单行近零分母放大」；算不出 ⇒ `未测`。
  **诚实边界**：数值零变化（今天 95/95 仍印全量均值，因为可读读数此前不存在），变的是
  「带不带分母与旧口径标记」；新 run 一有可读行就自动切可读子集。回归
  `tests/test_decay_retention_display.py`（**9 项**，含真跑 node 对账）+ 相关组 **120 项**全绿；
  复现 `testtmp/probe_od_decay_display.py`。**纪律 349**：读数算对了不等于修完了，第三态必须在
  **读侧**落地（谁印这个数谁负责选口径+印分母）；**纪律 350**：三态取值的判据只能由产出方给出
  （`display_caliber`），组件只搬运（同族 306/309）。
- **「因子贡献榜」的百分比没有分母（§70.268，缺陷 OC，2026-12-12 已修）**：
  `fit_predict_walkforward` 的 `ic_drop_rel = ic_drop / base_ic` 被当「该因子驱动的组合 IC 份额」
  用，而 `base_ic`（组合平均日频截面 IC）**从不落盘**（97 份 report / 3717 行带 `base_ic` **0 行**），
  守卫只有 `abs(base_ic) > 1e-12` ⇒ 反解分母最小的 6 组（`|base_ic|` 3.0e-3~9.5e-3）恰好就是
  比值最难看的：`20261028_101923/lgbm` **6.374（637%）**、`baseline_blind_20261030/lgbm` 4.589
  而其组合 IC 是**负**的（−0.0010，份额无符号语义）；全样本 `|rel|>1` **37 行**、`>2` **15 行**。
  同表第二病：置换后「一天 IC 都没测出」写成 `base_ic − 0.0`（= 该因子贡献全部 IC），聚合再
  写成 `ic_drop = 0.0` 并按它排序（没测到 = 零贡献）。**处置**：唯一实现
  `model.contribution_rel()` 三态 + 常量 `CONTRIB_REL_MIN_BASE_IC = 0.01`（1% 处分母自身相对
  标准误已 ≈100%）；行内下发 `base_ic` / `ic_drop_rel_usable` / `rel_note`
  （`ok`/`denominator_near_zero`/`denominator_negative`/`no_base_ic`/`ic_drop_missing`）/
  `n_perm_measured`/`n_folds`/`n_folds_no_perm`；缺值一律 `None`、均值只平均有读数的折、
  排序缺值排最后；控制台 Top5 对 `None` 印「未测到」并接 `_contrib_rel_note` 告警。
  **`ic_drop_rel` 数值逐位不变**、净值/训练链未动 ⇒ §70.53 四窗基线不用重跑；存量 64 份 report
  不回填。**纪律 347**：份额/占比必须随比值落盘分母，且「分母不能读」是第三态而非删行改数；
  **纪律 348**：派生读数里的「没测到」不许以 `0.0` 参与聚合与排序（要带参与样本数）。
  回归 `tests/test_stacking_contribution_rel.py`（**12 项**）+ 相关组 **109 项**全绿；
  复现 `testtmp/probe_oc_ic_drop_rel.py`、`testtmp/probe_oc_note.py`。
- **DT 否决的切点：`nan` 通过 `isinstance((int,float))` 门槛、并列由行序定（§70.267，缺陷 OB，2026-12-12 已修）**：
  修前 `veto.build_veto_set` 的门是 `isinstance(r.get(field),(int,float))`，而 `nan`/`inf` 是
  `float` 的实例、`True` 是 `int` 的实例 ⇒ 6/6 全通过，只有 `None` 被「缺失 ≠ 差」救下；
  `nan` 进 `sorted` 后比较恒 `False` ⇒ 切点交给输入顺序（构造 12 行含 2 个 `nan`、
  `q=0.20`：**打乱 20 次得 10 个不同剔除集合**，含「剔掉最好 +0.25、放过最差 −0.20」）；
  并列无 tie-break ⇒ docstring 的「可复现」实为「稳定」（稳定只保证同输入同输出）。
  上游真会给 `nan`（`compute_excess_metrics` 对齐点 <2 返回 `np.nan`、`engine_gate_full_pool.py:290`
  原样透传、`json.dump` 允许 `NaN`），但本机 **0 份池产物**、134 条 registry 非有限 **0**
  ⇒ 记**潜伏但可达**，不得写成「剔错了 N 个因子」。**处置**：`_sortable_value` 三态读值
  （`bool` 先判、`math.isfinite` 后判、真 `0.0` 保留）+ `veto_diagnostics`（唯一实现，
  一次产出 `n_rows/n_freq/n_usable/n_missing/missing_factors/n_cut/cut_value/tie_at_cut/vetoed/rule`）
  + 排序键 `(读数, 因子名)`；`train_ml_composite` 打印判定依据并把整份 diag 落
  `report["veto"]`（split/非 split 两处同键）。口径一个没动（`0.20`/`weekly`/`excess_annual`/
  向下取整/`n*q<1` 至少 1 个），有限值池上剔除集合与旧算法**逐位相同**。回归
  `tests/test_stacking_veto_quantile.py`（**23 项**）+ 相关组 **103 项**全绿；复现
  `testtmp/probe_ob_veto.py`。**纪律 345**：缺值检测不许靠 `isinstance((int,float))`；
  **纪律 346**：`sorted` 稳定 ≠ 可复现，取前/后 k 必须带确定性 tie-break 并落盘切点并列数。
- **部署对象的融合权重一次都没算过：card 里那份来自训练折（§70.266，缺陷 OA，2026-12-12 已修）**：
  §70.262 把「名义 ≠ 生效」补在**训练侧**（每折 `effective_weights`/`dropped`），但
  ①`meta["blend_effective_weights"]` 取的是 `fw_rows[-1]`，即**最后一折 OOS 窗口**的份额，
  而 served model 拟合吃的是「截至训练日全部有效行」⇒ 这个键描述**训练折**不是**部署对象**；
  ②推理侧真正决定份额的 `blend_group_scores_fixed` 逐日有限值归一**只返回融合值**、
  `predict_ml_composite` 只印名义权重 ⇒ 「哪几条腿在起作用、份额各多少」既不在控制台也不在磁盘。
  **真实语料**：4 份 `model_card.json` 带 `meta.blend_effective_weights` **0/4**、带 `blend_dropped`
  **0/4**，同目录 `report.json` 末折带 `effective_weights` **0/4**（三份早于 §70.262）⇒ 这 4 个部署
  对象今天**一条生效权重读数都没有**。诚实边界：不加载面板 ⇒ 给不出「部署权重与 card 差多少」的
  实测值，这是**结构缺口**不是已知错数（同现象在训练折已实测：20d 腿 12.6% 的日子零贡献）。
  **处置**：`blend_group_scores_fixed(..., diag=None)` + 唯一实现 `_blend_with_diag`（`num`/`den`
  各一次累加，结构锁钉住）一次遍历产出 `nominal_weights`/`effective_weights`/`leg_days_present`/
  `leg_days_contributing`/`n_rows`/`n_rows_no_leg`/`n_days`/`n_days_no_leg`/`zero_weight_legs`
  （**行数与天数是两个母体**，分别下发）；`predict_served(diag=)` 透传 + progress 多印
  「融合完成（实际生效）」；`predict_ml_composite` 新增 `_report_blend_diag`（`|生效−名义|>0.05`
  点名告警 + 无腿天数告警）并**每次写 pred 落 `<pred>_blend_diag.json` 侧车**，
  `summary` 加三键。**融合值逐位不变**（与旧手写公式 `np.nan_to_num` 对撞相等）。
  **未动**：card 的 `blend_effective_weights` 保留训练折原义（改语义会让存量 4 份不可比）、
  存量 card 与历史 pred 不回填、不重跑 `predict_ml_composite`（需面板）。
  回归 `tests/test_served_blend_diag.py`（**12 项**）+ 相关组 **111 项**全绿；复现
  `testtmp/probe_oa_blend_diag.py`。**纪律 343**：派生文件必须回答「描述的是部署对象还是某次
  训练折」，同键两义要么改名要么在部署那一次重算；**纪律 344**：逐日重归一的权重，部署侧读数
  只能由部署那一次算出（同族 335/340）。
  顺带**否证四个候选缺陷**（记在此处免得重跑）：空 `blend_weights` 不算死模型（`fit_served_model`
  回落等权）、推理侧已做市值中性化（`_group_matrix` 传 `size_neutral`）、blend/smooth 顺序两侧一致、
  `_paper_accounts` 的 `pnl_pct ×100` 不是双缩放（`core/paper/rebalance.py` 存的是比例）。
- **尺子被判失真后裁决权没收回：臂矩阵至今印着反解 σ 的 z（§70.265，缺陷 NZ，2026-12-12 已修）**：
  §70.57（EH）只把「`judgement_resolution` 里的 z 作废」，**没收回尺子**——
  `scripts/probe_gate_matrix.py::resolution()` 修前**从不传 `sigma_ann`** ⇒ 它印的 z 列走的正是
  被作废的「几何年化 ÷ 算术夏普」算路（4 份落盘净值实测 σ 反解/真值 = **3.29× / 3.98× / 158.04×**，
  随臂摆动 ⇒ 跨臂 z 等于每臂各用一个分母；`20261212_020929` 夏普 −0.002 把 σ 撑到 **2517.9%**）；
  而 `resolution_stats.judged` 修前只看 `|z|≥2`、**不看 σ 从哪来** ⇒ 构造同一份数据两套口径
  （`ann=0.50 / sharpe=1.0 / T=7 / excess=0.60`）反解说 **z=+3.17 可判读**、真 σ=1.0 说
  **z=+1.59 判不动**。第三处：z 的三态是 `None`，而打印守门写成 `np.isfinite(r["z"])`
  ⇒ **任一臂 `z=None` 时整张矩阵表抛 `TypeError`**，不是印 `-`（纪律 307 同族）。
  顺带一条死码：`st.get("excess_annual", nan)` 读的键**从不存在** ⇒ 恒 NaN 且调用侧从未使用。
  **处置**：`judged = z_usable and |z|≥MIN_ABS_Z`（`z_usable = sigma_source=="excess_series"`，
  独立键下发，`z`/`se_excess` 数值照给只收判读权）；`format_line` 对「反解 σ 且 |z|≥2」印
  「不可判读」；探针新增 `_num()` 三态助手 + `resolution(m, nav, bench)` 现算
  `excess_sigma_ann`，表格加 `σ(超额)`/`可判读` 两列、`z` 走 `None` 安全格式化、非
  `excess_series` 的臂打可见告警。**诚实边界**：4/4 份净值修前修后 `judged` 一致（全 False）
  ⇒ 判读翻转 **0**，修的是「换数据就会翻」的结构；`recompute_resolution` 本来就用真 σ 且
  缺 `sigma_source` 即拒绝出数，不动；存量 report 的 z 不回填、§70.30 十臂矩阵不重跑
  （该表 z 列作废，重算须用修后探针）。回归 `tests/test_stacking_resolution.py`（**19 项**，
  新增 5 项含结构锁）；相关组 **128 项**全绿。**纪律 341**：尺子被证明失真必须同时收回裁决权
  ——只标结论作废、不补 `judged` 条件，下一个人重跑就得到一份新的「可判读」；
  **纪律 342**：`.get("键", nan)` 读从不存在的键造的是**假读数**，先确认键在不在。
- **「一键复现命令」不保真：16 个身份参数从不打印，还把产物写回被复现目录（§70.263，缺陷 NX，2026-12-12 已修）**：
  `composite_factor_service._repro_command` 修前只印 5~7 个参数，`--train-months`/`--eval-mode`/
  `--step-months`/`--max-corr`/`--blend-weight`/`--split-models` 等 **16 个从不出现** ⇒ 照着跑吃的是
  脚本默认值（10 份带 `params.json` 的 run **10/10 是 `--train-months 18`**，默认 12）；`--isolation
  holdout` 是写死的字面量（脚本默认 `strict`）；`report.json` 里 `isolation`/`train_months`/
  `step_months`/`purge_days`/`max_corr`/`modes` 键 **0/97**、`params.json` 只有 **10/134** ⇒ 旧命令
  **不可反推**。**最狠一条**：`--out-dir` 指回被复现目录（库内那条是 `ab_embargo_E40` 本身）——
  一次「复现」就用默认参数覆盖掉那一臂的证据。**处置**：`_REPRO_VALUE_ARGS`/`_REPRO_FLAG_ARGS` 白名单 +
  `_repro_value`（params → report → 缺失进清单；`NaN` 当真值漏 ⇒ 纪律 307）+ `_repro_out_dir`
  一律 `<原名>_repro/` + 尾注 `# 未能还原（会按脚本默认跑）: …` + 入库落 `provenance["repro_unknown"]`；
  10 个 run 平均 **8.0 个** gap（合计 80）。存量 1 条入库记录与 97 份 report 不回填。**纪律 337**：
  「照着做就能重现」的判据是覆盖全部运行身份参数，不能还原的必须点名；**纪律 338**：复现/重跑
  不得写回证据目录，一律另开 `<原名>_repro/`。回归 `tests/test_composite_repro_command.py`（**19 项**，
  含「不许出现 `--isolation holdout` 字面量」「`--out-dir` 必经助手」两条结构锁）。
- **运行身份参数从不落盘：142 个 run 目录里能重建训练入参的只有 15 个（§70.264，缺陷 NY，2026-12-12 已修）**：
  §70.263 修好的是「复现命令不丢参」，但前提是**参数先存在某处**——`train_ml_composite` 跑完只落
  读数，**一个训练入参都不落**：**142 个 run 目录 / 101 份 `report.json`，带 `args` 的 0 份**；
  `modes`/`model`/`isolation`/`train_months`/`step_months`/`purge_days`/`warmup_days`/`decay_months`/
  `max_corr`/`n_seeds` **10 个身份键 0/101**（顶层只能还原 `label_days` 101、`mining_end` 101、
  `score_smooth` 93、`scheme` 80、`eval_mode` 66、`blend_weight` 25）；旁证 `params.json` 10 +
  `exec_params.json` 5 + `model_card.json` 26 ⇒ **真正能重建的只有 15/142（10.6%）**，按当前口径
  gap **均值 16.16**、range 6~20、合计 1632。**`model_card.json` 不能当 fallback 且有身份陷阱**：
  26 份里 **5 份 `source_run` ≠ 目录名**（`ab_freq_A_daily`→`20261205_195733` 等 A/B 臂）⇒ 拿它反推
  等于把主 run 参数记到别的臂上；`exec_params.json` 是门禁**执行**选择，不是训练入参。
  **处置**：`_report_args(args)`（`Path`→`str`、键按名排序、`_REPORT_ARGS_SKIP={"include_factors"}`
  因名单已落 `feature_names`）+ 首次写盘前赋值一次 `report["args"]`（`--llm-assist` 第二次写盘继承，
  结构锁 `count==1`）；`_repro_value` 取值链改 **params.json → `report["args"]` → report 顶层**
  （入参压过读数，形状坏退回顶层）。开销实测 **60 键 / 1295 B = +1.1%**；`llm_assist` 用显式
  白名单视图 ⇒ `args` 不进提示词。端到端（真实 `_parse_args()`）**gaps == []**，`--train-months 18`
  印 18（默认 12，这才是判据）。**存量 101 份不回填**（训练入参不可反推）⇒ gap 16.16 不变；
  纯新增元数据 ⇒ §70.53 四窗基线不用重跑。顺带修红一条既有结构锁（`test_fold_diag_computed_before_gate`
  拿全文首个 `n_folds=fold_diag["effective"]` 比位置，而 §70.241 的 `run_sensitivity_grid` 形参同名
  ⇒ 恒假，改成只在 `main()` 体内比）。**纪律 339**：「可以复现」的证据必须是随产物一起落盘的入参，
  靠外部旁证重建 ⇒ 覆盖率就是缺口率；**纪律 340**：旁证文件必须带身份校验才能当来源（先比
  `source_run`/指纹，不一致只能作说明；派生文件描述的是**部署对象**不是某次 run 的全量身份）。
  回归 `tests/test_composite_repro_command.py`（**28 项**，新增 9 项）+ 相关组 **86 项**全绿。
- **名义权重不是实际生效权重：一条腿在 12.6% 的样本外日子里权重归零（§70.262，缺陷 NW，2026-12-12 已修）**：
  `split_fusion.py::blend_group_scores` 逐日做「有限值加权归一」（`num += z*w`、`den += w`），
  某条腿当天分数全 NaN 时它的权重**根本不进分母**、剩下两腿被放大；而落盘的
  `fold_weights[i]["weights"]` 是**名义配比**，从来不是当天真正起作用的份额。**真实语料**
  （4 份带 `per_frequency` 的 `report.json`、10 个折权重行）名义键一个不缺，但各组样本外
  **覆盖天数**不同：`20261212_014911` 融合 119 天而 20d 组只有 **104 天** ⇒ 该腿在 **15/119 =
  12.6%** 的日子零贡献（`20261212_020929` 是 15/361 = 4.2%），而它在第二折的名义权重是
  **0.5464**（独占过半）⇒ 那 15 天另两腿被 `1/0.4536 = 2.20` 倍放大：「报告说这段以 20d 为主，
  实际有 12.6% 的日子完全不用 20d」。**三处静默**：`hist_rows<100` 直接 `continue`（一条记录
  都不留）、`icirs[key]=0.0`（「没测到」与「测到非正」同形）、`total<=1e-12` 一律写
  `all_icir_nonpositive`（**一条腿都没估出来时那个词是假读数**）。**处置**：每折新增
  `effective_weights`（`den_by_leg[k].mean()/den.mean()`，和为 1）+ `dropped`（`hist_rows<100` /
  `no_ic_days` / `zero_ic_dispersion` / `zero_weight` / `no_finite_score_in_fold`）+ `n_days`，
  `fallback` 拆成 `all_icir_missing` / `all_icir_nonpositive`；`groups.py::blend_weights` 同病同修
  （`icir_missing` + 同款拆词）。**融合值逐位不变**（`num`/`den` 表达式一行未改，结构锁钉住两处
  累加各一次；回归钉「腿在但全 NaN」与「直接删腿」`atol=1e-6` 相同 = 旧行为的等价性证明）；
  脚本每折打印接 `_blend_legs_note`（仅 `|名义−生效|>0.05` 或 `dropped` 非空时追加），
  served model 的 `meta` 加 `blend_effective_weights`/`blend_dropped`。**未动**：部署吃的是名义
  权重、报告读数是生效权重（要不要统一需单独 A/B）；`20261212_020929` 末折只有 1 个交易日
  （折边界问题，同族 §70.256）。只加读数、不改权重 ⇒ §70.53 四窗基线不用重跑。
  **纪律 335**：凡落盘「权重/占比/配比」必须说明它是**名义**还是**实际生效**，两者可能不等时
  （重归一/跳缺失/上限截断/整手取整）要把差值与成因随读数落盘；**纪律 336**：回落原因词必须能
  区分「没测到」与「测到但为零或负」，腿缺席不许写裸 `continue`（「我没记录」与「它不存在」
  在报告里同形）。回归 `tests/test_stacking_blend_legs.py`（**12 项**）。
- **保留比是两个不同长度窗口的均值之比，分母 1e-3 时放大成 109 倍（§70.261，缺陷 NV，2026-12-12 已修）**：
  `alphaagent/factor/stacking/dataset.py::decay_table` 的 `decay_ratio = ic_oos / ic_mining`
  两端窗口长度不同（mining 12 个月 ≈244 天 / OOS 是剩余全部），而**天数、截面宽度、均值的
  标准误从未落盘** ⇒ 分母落在 1e-3 量级时比值只是把噪声放大 1/|ic_mining| 倍。**真实语料**
  （97 份 `stacking/*/report.json`，95 份带衰减表，**3435 行**）：`decay_ratio` 中位 0.942 /
  p95 1.584 / **最大 109.827**，`|ratio|>5/10/50` = **65/42/11** 行，`|ic_mining|<0.01` 的
  **110 行**，负比值 0 行。**下游真在用的那个数**（`composite_factor_service` 的
  `decay_retention_mean` = 逐行等权平均）被单行打穿：`ml_update_blind_20261108_171954`
  均值 **2.5449**，其中 `t3_cold_trend80_mix_illiq60`（`ic_mining=6.56e-4`、`ratio=109.83`）
  **一条占掉 56.8%**，剔掉是 1.1145；`20261128_102434` 1.6373 → 0.8498，那一行
  `b2h_holder_avg_value_ind` 的 `ic_mining = −8.0e-4`（**分母为负**，比值 59.12 连符号含义都没有）。
  **处置**：`daily_spearman_ic_with_width` + `ic_significance(horizon_days=该因子的标签节拍)` 一次
  拿到 `n_days`/`z`(HAC)/`width_median`；新增三态 `decay_usable`（`None`=比值没算出 /
  `False`=算出但不可读 / `True`=可读）+ `decay_note`，两条判据都是模块常量——
  `MIN_DECAY_DAYS = 20`（12 个月 ≈244 交易日的 8%）与 `|mining_t| < resolution.MIN_ABS_Z`
  （复用 2.0，不另拍阈值；**自归一化**，没有「`|ic_mining|≥0.01` 才算数」这种人为线）；
  **降级只标记、不删行**，`decay_ratio` 逐位不变。汇总层新增唯一实现
  `decay_retention_summary(rows)` → `retention_all_mean`（旧口径）/ `retention_usable_mean` /
  `n_total` / `n_usable` / `n_unreadable` / `n_not_measured`，两个后端消费点改走它
  （旧键名字与语义不动 ⇒ 前端零改动），打印侧接 `_decay_note(row)`。
  **存量 95 个 run 的 `retention_usable_mean` 全是 `None`**（那天之前没有可读性读数，
  既不进「可读」也不进「不可读」母体）——这是诚实读数，不是缺失。只加读数、净值链与训练链
  一行未动 ⇒ §70.53 四窗基线不用重跑。**纪律 333**：比值类读数必须自带分母的可区分性检验，
  且两端天数与宽度随比值落盘（「保留比 109.83」与「1.10」在旧口径里同形）；
  **纪律 334**：比值型汇总必须同时给「可读子集均值」与「全量均值」两格并各带 `n`
  （一行分母近零能占掉整条均值一半，只给全量均值等于让分母噪声投票）。
  回归 `tests/test_stacking_decay_table.py`（**11 项**，含老三列与裸 `daily_spearman_ic`
  逐位相等 `rel=0,abs=0`、三条结构锁）。
- **入库优劣判定的两端都可以是假值：`abs(IC)` 让反向模型最容易被判「更好」（§70.250，缺陷 NK，2026-12-12 已修）**：
  `backend/composite_factor_service.py::save_composite_factor` 修前用
  `abs(float(...oos_ic_blended.ic_mean... or 0.0))` 比大小，两处病：①**缺值回落 0** ⇒「这次没
  算出 IC」与「IC 恰好为零」等价，且 0 恒落在「更差」那侧 ⇒ 没测过的 run 被写成
  `skipped_reason="duplicate_inferior"`（报告一次没发生的比较）；②**`abs()` 吃掉符号** ⇒ 组合
  分数是给 long-only top-N 用的，`ic_mean<0` 就是排序方向反了，而真实语料 `20260829_134634`
  的 `ic_mean=−0.1305`（`|IC|` **0.1305**）**大于库里全部 17 条正确方向条目**（最高 +0.0887）
  ⇒ 方向坏掉的模型反而最容易被判「更好」并覆盖掉它能找到的第一条正确条目。**量级**：97 份
  `stacking/*/report.json` 中 `ic_mean<0` **6 份（6.19%）**、缺失 **0**（今天没踩到纯属运气，
  非 ml 方案/门禁未跑时该块可为 `None`）；库内 17 条全正。**处置**：唯一实现
  `_ic_mean()`（块缺/键缺/`None`/非数值/`NaN`/`inf` ⇒ **`None`**，真零照原样返回 `0.0`）+
  `compare_composite_quality()`（三态 `decision` ∈ {`overwrite`,`skip`,`unknown`}、
  `reason` ∈ {`new_ic_higher`,`existing_ic_missing`,`duplicate_inferior`,`new_ic_missing`}）+
  `_INGEST_RULE="signed_ic_mean"`；**带符号比较**（反向 run 永不判更好），`unknown` **不许**
  落到「更差」那侧（自动入库返回 `skipped_reason="ic_missing"` + 可见告警，手工入库照旧覆盖
  但把 `comparison` 落库）。判定结果写 `metrics["ingest_comparison"]`（三条路径都带
  `comparison`）⇒ 从此能回答「这条为什么被覆盖 / 为什么被跳过」。行为边界 2026-12-12，
  存量 17 条不回填；**`duplicate_inferior` 语义已变**（从「|IC| 不大于」变成「有读数且代数值
  不更高」），跨这天的跳过记录不得再当「实测更差」引用。只动入库判定与返回字段，
  引擎/训练/净值链一行未动 ⇒ §70.53 四窗基线不用重跑。**纪律 301**：凡「A 比 B 好才覆盖」
  的判定先答**两端各有值没有**，任一端没值必须走第三态并带自己的原因词（`or 0` = 给每一端
  投假票，同族 243）；**纪律 302**：**择优/排序类比较不许对量取绝对值**——`abs()` 把「方向
  错了」变成「更强」，只在被比较的量本身无方向语义时可用（波动率/换手可以，IC/超额/动量
  不行）；**纪律 303**：判定结论必须与判定依据一起落库（`decision`+`reason`+两端取值+判据名），
  否则「为什么被覆盖」只在出错后才有人问（同族 292）。
  回归 `tests/test_composite_ingest_comparison.py`（**24 项**，tmp SQLite，含 9 种缺值形态与
  `abs(float(`/`ic_mean") or 0.0` 两个指纹的结构锁）。
- **实验室评审钩子自写一份门槛、并把缺值读成「达标」（§70.251，缺陷 NL，2026-12-12 已修）**：
  `backend/alphaagent_service.py::_lab_save_review_hook`（前端「因子实验室 → 保存到因子库」）
  修前自写 `0.015/0.25/0.85/0.6` 并注释「与 stage_one 对齐」，而唯一真源
  `CandidateCriteria` 是 **0.020/0.28/0.85/0.50** ⇒ **四项三项错、全漂向宽松**，同一条因子
  实验室拿 `approve`、走挖掘链路过不了 stage_one。**第二处更狠**：`float(metrics.get("ic") or 0)`
  一类取证据，`abs(nan) < x` 恒 `False` ⇒ 一份**根本没算出 IC** 的因子拿到 `approve` +
  「因子达到候选池门槛，建议入库」+ `review_status="approved"`；缺键则印出**伪造读数**
  `|IC|=0.0000 < 0.015`。**量级**：15 份 registry / 425 条带 metrics 记录 / 248 个 `factor_id`，
  落在漂移带的 **10 个**（旧 pass、真源 fail）；17 条记录三项指标为字面 `null`（会印 3 条假
  `0.0000`）；58 条缺 `similarity.max_abs_corr`（修前静默不判）。**但语料里
  `reviewer=="lab_auto_review"` 0 条、`source=="lab_save"` 0 条 ⇒ 潜伏但可达，不得写成
  「污染了 N 条」**。**处置**：`_lab_thresholds()`（`lru_cache` 包装 `CandidateCriteria`，读值
  不写字面量）、`_LAB_REVIEW_RULE="candidate_criteria"`（旧名 `lab_thresholds_v2` 在夸自己）、
  `_LAB_DISPLAY` 替掉显示名 if/else、`_lab_metric()` 三态（数值 / `non_finite` / `missing`，
  **真 `0.0` 原样返回**）、判定加第三态（无 issue 但**有量没测出** ⇒ `pending_review`，
  经 `normalize_review_status()` 落 `REVIEW_STATUS_PENDING`）、`evidence`/`evidence_used`/
  `evidence_missing` 随 verdict 落库。修后 0.018/0.26 ⇒ `reject`、`corr=0.55` ⇒ `revise`、
  NaN ⇒ `pending_review`。只动实验室评审钩子 ⇒ §70.53 四窗基线不用重跑，行为边界 2026-12-12。
  **纪律 304**：注释里写「与 X 对齐」的常量必须**直接用 X 那份对象**（把 X 的默认值改掉，
  这个常量的行为要跟着变），文字对齐不是对齐（同族 298）；**纪律 305**：`abs(x) < t` 之前先答
  「x 有没有值」——NaN 让所有比较恒 `False` ⇒ 缺值从「伪装成不达标」升级成「伪装成通过」；
  **纪律 306**：审阅/入库判定必须留第三态，且第三态要**能落库、能被读侧承接**。
  回归 `tests/test_lab_save_review_hook.py`（**35 项**，含「门槛必须等于 `CandidateCriteria`
  当前值」这条会跟着真源一起红的结构锁）。**记为潜在项（不动）**：
  `stacking_ops_service._paper_accounts` 的 `or 0` 同类写法，本地 0 个模拟盘账户 ⇒ 不可测。
- **下单表把「今天没有价格」读成 0 元，且 NaN 让整份订单 500（§70.252，缺陷 NM，2026-12-12 已修）**：
  `backend/routers/backtest.py::signal_orders` 修前价格全走真值回落
  （`float(it.get("close") or 0.0)` / `close_map.get(c, 0.0)` / `float(pos["avg_cost"] or 0.0)`
  / `px or None`），三处病：①**`float("nan")` 是真值**，`or 0.0` 拦不住 ⇒ NaN 进
  `int(capital * pct // (px * …) // lot)` 抛 `ValueError: cannot convert float NaN to integer`
  ⇒ **整条 `/api/signals/orders` 500**；②`inf` 躲过整数运算却进响应体，FastAPI 的 JSON 编码器
  （`allow_nan=False`）再抛 ⇒ 同样 500；③真缺值读成 **0 元** ⇒ 印
  `action="资金不足一手"` + `target_value: 0`，把「没价格」报成「钱不够」，`avg_cost` 缺值印
  `0.00` 成本。**可达性分两半**：实测到的只有持仓侧——现价补查把面板 `close` 原样塞进
  `close_map`，`pivot("close")` 对当日无行情（停牌/退市/未上市）给 NaN ⇒ 一只停牌持仓就让
  `close`/`pnl_pct`/`limit_price` 全是 NaN、整份订单 500（桩已复现）；名单条目侧的 NaN/inf
  **今天不可达**（`core/engine/result.py::latest_signals` 的 `valid` 掩码已要求
  `close_row.notna()`），且 α 面板 2026-11 整月逐日 5,216 只票 `close` NaN **0 只**
  ⇒ **不得写成「污染了 N 次下单」**。**处置**：`_finite_price()` 三态助手（缺键/`None`/非数值/
  NaN/inf/≤0 ⇒ `None`）成为唯一价格入口，`close_map` 只收有限正值（「键在不在」从此 =
  「有没有可用价格」），`_buy_shares` 收 `float | None`，无价格票印
  `action="价格缺失，未生成订单"` + `target_value/limit_price=None`，`avg_cost` 缺值印 `None`
  （前端 `fmt` 显示 `-`），响应新增 `unknown_price: [code…]`。**有限输入读数逐位不变**
  （2400/1200/800 股、24000.00、限价 10.2）。行为边界 2026-12-12，只动这条路由 ⇒ §70.53 四窗
  基线不用重跑。**纪律 307**：`or` 的真值语义**不是**缺值检测——`nan` 是真值、真 `0` 是假值，
  价格/数量/成本一律走三态助手，且下游凡做整数运算或写进 JSON 的必须在入口挡住非有限值
  （`int()` 与 JSON 编码器**都**抛 `ValueError`）；**纪律 308**：「这条路现在不可达」不是
  「不需要守护」——把可达性判据写进注释与文档，同时把不可达那侧也纳入三态，否则上游一改
  掩码就静默复活。回归 `tests/test_signal_orders_price_guard.py`（**23 项**，含
  `_finite_price` 11 组取值与「不许再出现 `or 0.0` 式价格读法」的结构锁）。
  复现 `testtmp/probe_nm_order_price.py` / `probe_nm_order_nan_backfill.py` /
  `probe_nm_panel_nan_close.py`。
- **响应体出界没人守卫：一个 NaN 就让整条请求 500（§70.253，缺陷 NN，2026-12-12 已修）**：
  Starlette 的 `JSONResponse.render` 走 `json.dumps(allow_nan=False)` ⇒ **响应体里一个
  `NaN`/`inf` 就抛 `ValueError` ⇒ 整条请求 500**；`np.int64`/`np.float32` 更早在
  `jsonable_encoder` 抛。修前**四份互不一致的实现**：`services.common.clean_records` 只看
  **顶层 `float`**（嵌套 `dict`/`list` 的 NaN、`np.float32(nan)`、`np.int64` 全漏）、
  `core/paper/storage._jsonable` 的 `np.floating → float(obj)` **提前返回**把
  `np.float32(nan)` 漏成 `nan`、`alphaagent_service` 内联单点、`strategy_types._jsonable`
  （**不是同类**：它是 `config_hash` 的哈希规范化，不动）。**12 条出口**裸
  `to_dict(orient="records")` 进响应（backtest 4 组 `holdings`/`trades` + `_compute_signals`
  的 `items`、alphaagent_service、lab_runner、ledger 3 处、sentiment），`ledger` 的 `summary`
  还 `float(eq[...].iloc[-1])` 把 NaN 直接抬出去。**可达性说实话**：缓存面板 203,480 行
  `close` NaN **0 个**、台账 CSV 本机不存在、`sentiment_ic_group.csv` 不存在 ⇒ 记作
  「12 条出口没守卫、4 份实现分叉」，**不是「坏了 N 次」**。**处置**：`core/jsonutil.py::json_safe`
  唯一真源（三态：数值原样 / 缺值 `None` / 认不出的类型原样返回；`pd.NaT` 是 `datetime`
  子类必须判在它**之前**）+ `backend/responses.py::SafeJSONResponse` 只重写 `render` +
  `backend/main.py` 用 `default_response_class` 收口**全部 138 条路由**（实测无一条路由自定
  `response_class`；真 app 打含 NaN 的路由得 **200 + `null`**，有限值原样）+ 三处实现收口成
  委托 + 12 条出口逐点包 `json_safe`、ledger 的 5 个 `float(...)` 换 `services._to_float`。
  **边界**（写进代码注释）：`jsonable_encoder` 在 `SafeJSONResponse` **之前**跑 ⇒ 出口挡不住
  `np.int64`/`np.float32`，那类必须在产生数据处挡；`to_dict(orient="records")` 产出的是
  python 原生 `int`/`float`/`Timestamp` ⇒ 对这 12 条出口 `NaN`/`inf` 就是**全部**危险类。
  **纪律 309**：同一清洗语义写了 N 份，**修一份等于没修**（漏的那份恰是最脏数据走的路），
  收口后必须留结构锁；**纪律 310**：出口守卫与入口守卫不是替代关系，必须各自实测
  「它挡不住什么」并把边界写进注释。回归 `tests/test_json_out_guard.py`（**28 项**，含
  「backend 里不许裸 `to_dict` 进响应」「不许路由自定 `response_class`」「两个别名函数体
  只许一句委托」三条结构锁）。复现 `testtmp/probe_nn_json_out.py`。
- **请求体数值形参一路放行 `NaN` / `inf`：5 个风险旋钮静默失效、整手取整直接崩（§70.254，缺陷 NO，2026-12-12 已修）**：
  `backend/` 下 **9 个文件 / 36 个请求模型 / 401 个注解字段**的数值形参全是裸 `float` /
  `float | None` / `list[float]`，而 pydantic **默认就放行 `NaN`/`inf`**（`allow_inf_nan=True`
  是出厂值，不是要打开的开关）⇒ 入口侧 `BacktestRequest` 的 **12 个 float 字段 × `nan`/`inf`
  = 24/24 全通过**，扩到同类模型共 **65 组「字段×非有限值」全部放行**（修后 0 放行 / 65 被拒）。
  引擎侧 11 个 case 三态：`capital`(nan/inf)/`slippage_bps`/`buy_cost` 崩在整手取整
  （`cannot convert float NaN to integer`）、`amount_q` 崩在分位；`sell_cost` 跑通但末值
  1.0748 ≠ 基线 1.0749、`price_ceiling`/`no_trade_band`/`position_scale`/`selection_pct`/
  `max_participation` **跑通且与基线逐位相同 = 旋钮彻底 no-op**（`abs(新−旧)/top_n ≤ nan` 恒
  `False` ⇒ 免调带被关掉、降仓位承诺落空、涨停判定失效，全都**不报错、净值照出**）。
  **处置**：`backend/validation.py::StrictRequestModel`（`ConfigDict(allow_inf_nan=False)`）一处
  基类收口 + **36 个模型改基类**（不是 83 处逐字段改，否则新增字段默认回到放行态，纪律 309）；
  `core/engine/config.py::non_finite_params/require_finite_params` 在 `run_backtest_config` 入口
  补第二道（门禁/探针/脚本直接构造 `BacktestConfig`，绕开请求体校验），报错**点名参数**
  `回测参数必须是有限数（…）：capital=nan`。补守卫前已确认**没有合法调用方拿 `inf`/`nan` 当哨兵**
  （`float("inf")`/`np.inf`/`math.inf` 只出现在统计代码）。**边界**：查询参数 `?capital=nan` 不在
  模型校验范围（本仓库数值全走请求体，暂不可达）；`price_ceiling=inf` 当「不设限」的写法从此抛错，
  请传 `None`。**纪律 311**：框架默认值不是安全默认值，有限性必须有**一次显式决定**且写在基类上；
  **纪律 312**：「跑通」是三种状态里最危险的一种，「跑通但结果不可信」的缺陷优先级排在「抛异常」之前；
  **纪律 313**：入口守卫与出口守卫不互替（本节守入口 / §70.253 守出口），各自在注释里写清
  「它挡不住什么」。回归 `tests/test_request_finite_guard.py`（**26 项**，含 AST 结构锁「每个请求模型
  必须经基类」「`allow_inf_nan=True` 只许出现在 validation.py」+ 框架层 422 + 引擎 ValueError）。
  **别 import `backend.main` 做这类测试**：它带访问门禁，补环境变量会把同会话其它测试一起打成 401
  （`test_json_out_guard` 的 NaN 真 app 用例实测被打红一次）；真 app 实测另存
  `testtmp/probe_no_realapp_422.py`。有限值路径逐位不变 ⇒ §70.53 四窗基线不用重跑。
- **成本率的分母是「初始资本」而不是「净值」：亏损窗低估、赚钱窗高估，融券费还把「没算」写成 0（§70.255，缺陷 NP，2026-12-12 已修）**：
  `core/cost_report.py::build_cost_report` 修前年成本 = `费用 / 初始资本 / 年数`，而同一份报告里的
  `年化收益`/`超额年化`/夏普全是**净值口径** ⇒ 两列只在净值不涨不跌时相等，「成本吃掉多少收益」
  直接相减会混进一项纯分母差。**量级**：本地落盘 `nav.parquet` 的 4 个 run，净值均值/起点 =
  **0.8722 / 1.0948 / 1.0948 / 1.1351** ⇒ 亏损窗历史列**低估** 1.147 倍、赚钱窗**高估**最多 1.135 倍
  （成本率因此与业绩耦合，跨窗口排名被净值涨跌污染）。**§70.53 四窗的年成本列
  （10.67/9.09/5.93/7.04%）是初始资本基、同表年化是净值基，且四窗没落盘 `nav_mean` ⇒ 不能换算，
  只能标「不同基、不换算」**（同族 §70.39/§70.46/§70.44 各成本列）。第二处病：`simulate` 恒返回
  `borrow_fee_total=0.0` + 装配层 `sim.get(...) or 0.0` ⇒ 现金/事件支路（**根本没有融券腿**）与
  「有融券但这一窗没付钱」同形，`fee_annual_pct_incl_borrow` **恒等于** `fee_annual_pct`
  （两列相等看不出是「免费」还是「没算」）。第三处：`nav_days or int(len(_turn))` ⇒ 换手分母在
  `nav_days=0` 时静默从「净值天数」变成「成交行数」。
  **处置**：`fee_annual_pct` 保持旧义（历史列不动）+ 新增 `fee_annual_pct_nav`（分母 = **平均净值**，
  与 `metrics` 收益率同基）+ `nav_mean` + `fee_cost_basis="initial_capital"`；融券费**三态**
  （`borrow_fee_total`/`borrow_available`/`fee_annual_pct_incl_borrow[_nav]`，`None`=没这条腿、
  `0.0`=算过且为零、非有限值也退回 `None`），引擎新增 `borrow_charged` 标志、两个装配点不再
  `or 0.0`；换手加 `turnover_den_source ∈ {nav_days, trade_rows}` + `turnover_days` + 退回时
  **一次**可见告警；前端那格修前写着「年成本（占净值）」却印初始资本基的数 ⇒ 改成两列都印、
  「其中融券费」改走三态；run 记录与 `history` 行同键下发，QuantStats 标题印
  `X%(占初始资本) / Y%(占净值)`。**最容易写错的一格**：`nav_s` 是 `sim["nav"]` 即
  **归一到 1.0 的倍数序列**，第一版直接传 `float(nav_s.mean())` 会让分母变成 ~1 元、成本率放大
  **5 个数量级** ⇒ 两个装配点都乘回 `capital`，并用「引擎真跑一遍、`fee_annual_pct_nav` 必须等于
  `fee_total/平均净值/年数`」钉死。**净值链一行未动**（只加读数键与标签）⇒ §70.53 四窗基线
  不用重跑，行为边界 2026-12-12。**纪律 314**：年化率必须带分母标签，且**只有同基才能相减**；
  **纪律 315**：「没有这条腿」与「测到零」必须分开（两列恒相等本身就是读数，要能区分「免费」与
  「没算」）；**纪律 316**：把归一净值当货币量是最容易犯的 5 个数量级错误——`nav` 进读数前先确认
  量纲，并用真跑一遍的比值测试钉住。回归 `tests/test_cost_report_denominator.py`（**23 项**，含
  「不许再出现 `borrow_fee_total ... or 0.0`」「`simulate` 出口必须带 `borrow_charged`」
  「`cost_report` 里不许复活 `nav_days or int(len(`」三条结构锁）；
  `tests/test_engine_cost_reporting.py` 的现金支路断言同步改三态。
- **扫描/滚动汇总的三个分母：缺值当失败、单点当零方差、不同母体一起排序（§70.256，缺陷 NQ，2026-12-12 已修）**：
  `core/walkforward.py::_aggregate` / `_rolling_summary` 修前一处病，扩散成三个读数：
  ①`win_rate = (windows["total"] > 0).mean()` —— `NaN` 比较恒 `False`、引擎「这一折不交易」
  给的 `total == 0.0` 也是 `False` ⇒ **没测到与平盘都被记成亏损票且都进分母**，而同行的
  `mean_sharpe` 走 pandas NaN 跳过（分母=有读数的折）⇒ 一行两列两个母体；②`std_total` /
  `std_sharpe` 在 `len(windows) <= 1` 时写 `0.0` ⇒「只有一折」与「所有折完全一致」同形，
  而这一页正是挑最稳参数用的；③`golden_cross_sweep` 逐字按 `mean_sharpe` 排序，而各组均值
  来自**不同数量的折** ⇒ 只测了 1/4 折的组合能靠那一折的点估计排第一。构造读数（+4%/−2%/
  平盘/没测到）：`win_rate` **0.25 → 0.50**；单折 `std_sharpe` **0.0 → None**；两臂排序
  （1 折夏普 3.0 vs 4 折各 1.0）修前把缺折臂排第一。**存量说实话**：本地落盘 `nav.parquet`
  只有 4 份，按 4 折等分代理切分 16 个折**全部有读数、0 平盘、0 没测** ⇒ 本语料读数逐位不变，
  记「潜伏但可达」（折窗不足 2 交易日 ⇒ `compute_metrics` 全 NaN；折内无成交 ⇒ 净值不动），
  **不得写成「历史扫描结果都错了」**。**处置**：`_measured`（`isfinite` 掩码，真 `0.0` 保留）+
  `_col_stat`（三态，单折 `std=None`）+ `_outcome_counts`（`win_rate = 赢/(赢+亏)`，平盘与
  没测到各自计数不进分母，无可裁决折 ⇒ `None`）；`_aggregate`/`_rolling_summary` 随行下发
  `n_total_measured`/`n_sharpe_measured`/`partial_measure`；排序改
  `["partial_measure","mean_sharpe","mean_total"]`/`[True,False,False]`/`na_position="last"`；
  前端 `format.js::winRateText/measureText` 替掉两处 `Math.round((r.win_rate||0)*100)`
  （`null` 印「未测」，有平盘/缺折时印 `50.0% (1/2)`），两张表各加一列「读数折」；
  `scripts/parameter_sweep.py` 的 Top10 加 `n_total_measured`。逐折行与净值链一行未动
  ⇒ §70.53 四窗基线不用重跑，行为边界 2026-12-12。**纪律 317**：汇总表的每个统计量都必须
  能回答「它是在几个样本上算的」，母体要么随行下发、要么不许出现在同一行；**纪律 318**：
  「没测到 / 测到且为零 / 测到且非零」三态在汇总层也必须保留，`(x > 0).mean()` 把前两态
  合并且方向恒为「更坏」；**纪律 319**：排序前先比母体，`partial_measure` 之前不许比点估计。
  回归 `tests/test_walkforward_fold_population.py`（**12 项**，含三条结构锁）；
  复现 `testtmp/probe_nq_win_rate.py`（构造 + 真实语料，不加载面板）。
- **「一年几天」前后端不一致：基准与策略读数同屏却被两套分母折年化（§70.257，缺陷 NR，2026-12-12 已修）**：
  前端 `store/index.js::calcSeriesMetrics` 用 **252** 折年化/夏普（`years=(n-1)/252`、
  `mean/sd*√252`），后端 `core/metrics.py::compute_metrics` 用 **244**，而三个页面把「基准年化」
  印在「年化收益」旁边等人相减 ⇒ 两个数不同基。**量级随窗口摆动**：§70.53 池等权列按两套分母，
  2024H2（125 天 / +70.50%）差 **+10.01pp**、467 天差 +0.54pp、3.1 年窗只差 0.09pp；真实落盘
  `nav.parquet` 4 份对撞 Δ +3.14/+4.05/−0.17pp，**夏普差比恒 `√(252/244)=1.0163`**（解析值）。
  同一行第三个病：`sd > 0 ? … : 0` ⇒ 价格恒定序列印夏普 **0**（=「测出来就是零」），后端是 `NaN`。
  后端自己还有两处 `/ 252.0`（引擎与事件引擎的融券日费率）⇒ 一年 244 个交易日只收标称年费率的
  **96.83%**（8% 实收 7.746%）；今天零行为变化（无融券腿，§70.255 `borrow_charged=False`），
  记「潜伏但可达」。**处置**：`core/metrics.py::TRADING_DAYS_PER_YEAR=244` 成唯一真源
  （`compute_metrics` 缺省值 + `core/cost_report.py` 改为引用，原来它自写一份 `244.0`）+
  融券两处改 `/ TRADING_DAYS_PER_YEAR` + 前端 `format.js::TRADING_DAYS_PER_YEAR` 与
  `seriesMetrics(points)`（`periods=len(rets)`、零方差/单点 `null`），`store.calcSeriesMetrics`
  保留方法名改成一行委托（3 个页面在用）。**没动、记账**：`core/portfolio.py::portfolio_vol(252)`
  （σ_p 决定仓位缩放，动它等于改策略，`test_vol_targeting` 也钉着 √252）、`evaluation/plugins.py:322`
  的 `252.0/hold`、两个 validate 脚本的 `√252`（ICIR 年化，单因子层无裁决渠道）。
  回归 `tests/test_frontend_bench_annualization.py`（**12 项**，含**真跑 node 逐位对账** JS 与
  `compute_metrics`（≤1e-12，无 node 自动跳过）+ 三条结构锁：前端不许 `Math.sqrt(252)`/`/ 252`、
  `core/**` 不许 `/ 252`、store 只许一行委托）；`test_engine_cost_reporting` 的 `fee_total` 严格
  `==` 改 `approx(rel=1e-12)`（买入预算按当期权益算 ⇒ 现金变 ⇒ 某几笔金额差 1 ULP）。
  **纪律 320**：「一年几天」是口径不是常数，年化分母必须收口成一份被前后端共同引用，展示层不许
  自己再算指标；**纪律 321**：「日费率 × 天数 ＝ 年费率」必须能被累加复现，写死 `/252` 那天就自证
  不了；**纪律 322**：同一屏可相减的两个数必须同基（「不同基、不换算」只能救旧列，救不了当场被
  相减的新列）。复现 `testtmp/probe_nr_annualization.py`（不加载面板）。
- **样本外读数要有「池对象」，不能只有标量（§70.239，缺陷 NC）**：`train_ml_composite` 的
  `_blended_oos_ic` **本来就是跨折池化**（按 `dts>=first_oos` 掩码一次算逐日截面相关），
  但只落三个数 ⇒ 无法重采样/切块/喂 PBO·DSR，且它的正确性依赖两个**没人校验**的前提
  （`stacked` 样本内为 NaN、`first_oos` 等于首折起点）。**处置**：新增
  `build_oos_pool` / `_pool_ic` / `oos_pool_summary` + `out_dir/oos_pool.parquet` +
  `report["oos_pool"]`（split 与非 split 两处都接），池列
  `date, code, score, fold_id, is_oos, train_end, gap_days, row_pos`；两折 OOS 重叠或
  `gap<1` 一律抛 `ValueError`（宁可跑失败，不许混入样本内行）。**实测**：默认命令
  （`--train-months 18`）池 620,368 行 / 123 天 / 1 折（切出 2）；`--train-months 6` 池
  1,826,011 行 / 365 天 / 3 折（切出 4）/ gap 全 20 ⇒ 池化 IC **+0.07732** vs 折均值
  **+0.07657**、池化 z +10.06 vs 折内 z 均值 +7.29；**默认口径池化值与旧标量逐位相同
  （0.07731502768805214）⇒ 本次修的是可审计性，不是抬高读数**。
  **`meets_3y` 在现行隔离口径下不可达**（tuning 面板止 2024-12-31、`mining_end` 不晚于
  2022-12-31 ⇒ 可用样本外上限 2.00 年），如实记账、不假装达标。
  **纪律 281**：定位读数问题先分三问——数值对不对 / 以什么形状存在 / 合法性由谁保证；
  「没有对象」≠「算错了」；池化 z 与折内 z **不可比大小**（`√n` 不同源）。
  回归 `tests/test_stacking_oos_pool.py`（**13 项**）。
- **样本重叠权重落地了，但在密集面板上近乎空转（§70.240，缺陷 ND）**：
  `stacking/model.py` 新增 `overlap_sample_weights(dates, codes, horizon)`（按 mlfinlab
  `get_av_uniqueness_from_t1` 语义：逐行取标签窗口内 `1/c_t` 的均值，`c_t` = 同代码在交易日槽位
  `t` 上覆盖的标签数，再均值归一到 1）+ `sample_weight_summary` + `--sample-weights`
  `{none,uniqueness}`，**缺省 `none`**；Ridge/LGBM 两个分支都走 `_fit_model`，权重全等时
  **不传** `sample_weight` ⇒ 与历史 run 逐位相同（回归锁）。**真实面板实测**（5,820,963 行 /
  1,273 天 / 5,304 只）：`horizon=5` 平均并发数 **4.988** ⇒ 独立观测上界只占行数 **20.0%**
  （`horizon=10` 为 10.0%），**但权重 p1~p75 全在 0.990~0.996、被放大 2 倍以上的行只占
  0.212%、被压到半权以下 0%** ⇒ 这个加权在稳态密集面板上**近似空转**，真正被区分的是窗口
  边缘 / 停牌 / 上市退市处。两个等效样本量**不同名、不可混读**：`n_eff_kish = (Σw)²/Σw²`
  （权重离散度，尺度无关，平权时 = 行数）vs `n_eff_overlap = 行数 / 平均并发数`（重叠上界，
  **是读数，加权改不了它**）；池化 IC 的 `n` 是**天数**（361）不是行数 ⇒ 这个 20% 不给 IC 的 z
  打折（§70.239 已说明池化 z 与折内 z 不可比大小）。**缺省不改**：加权会改
  `min_child_samples` 的语义（行数 vs 权重质量），且实测影响只在 0.2~0.4% 的行上 ⇒ 没有改
  缺省的统计与工程依据；A/B 未跑。性能：逐代码分组从 `c == code` 全数组掩码（O(n×n_codes)）
  改为 `pd.factorize` + 一次 `argsort` + `bounds` 切片：**230.8s → 1.7s（136×）、权重逐位相同**。
  **纪律 282**：声称「做了重叠加权」必须同时报权重分布（p99/max/被降权占比）与两个不同名的
  等效样本量；**纪律 283**：不许在逐组循环里用布尔掩码扫全数组，声称提速前必须证明逐位等价。
  回归 `tests/test_stacking_overlap_weights.py`（**16 项**）。
- **超参敏感性表此前根本不存在，「最好参数」是脚本手算的单点（§70.241，缺陷 NE）**：
  「这套参数是否过拟合」一直没有产品化读法——`probe_gate_matrix.py` 跑臂、`pbo.cscv` 算稳定性，
  两件事各写各的、跑在不同窗口/不同臂集 ⇒ 臂矩阵的 T/M 与 PBO 的 T/M 无关（两份口径），
  而**汇总表本身不存在**，只能看一列点估计凭感觉挑。**处置**：`stacking/pbo.py` 新增
  `_arm_stats`（`total/annual/sharpe/mdd`；`std==0` ⇒ `sharpe=None` 不写 0；`r≤-1` 判
  `bankrupt`，年化给 `None`；`DEFAULT_PERIODS_PER_YEAR=244`）/ `sensitivity_table`
  （→ `best/median/worst/sharpe_spread/pbo/n_arms_matches_pbo/duplicate_arms/note`，
  **两条硬校验**：`len(params)!=n_arms` 抛、`pbo_result["n_strategies"]!=n_arms` 抛——宁可跑失败，
  不许「表 10 臂、PBO 14 臂」）/ `format_sensitivity_line`（三行 + 「最好臂是 M 次取最大」这句
  不许删）；`train_ml_composite.py` 接 `--sensitivity-top-n` / `--sensitivity-bands`（**缺省不跑**，
  两个都空 ⇒ 历史 run 逐位不变），逐臂重跑 `run_engine_gate`（`ruler_source="ml_sensitivity"`）
  写 `sensitivity/<arm>.parquet`，再从各臂 `nav.parquet` 反推每日超额（`nav.pct_change() −
  bench.pct_change()`）拼成 `(T, M)`——**同一个矩阵对象既喂 `cscv` 又喂 `sensitivity_table`**。
  **真实语料首测**（run `20261212_020929`，2023-07-03~2024-12-31 / 366 期 / 6 臂
  =`top_n{5,10,20}×band{0.20,0.25}`）：最好 `n5_b0.20` 年化 **+6.51%** / 夏普 0.437 / 回撤 −18.79%，
  中位 `n10_b0.20` −0.30% / 0.054，最差 `n20_b0.20` −2.48% / −0.117；**夏普极差 0.554**、
  `best−median 0.383`、**PBO 0.621**（M=6、S=16、12,870 分法、OOS 名次中位 4）⇒ 六臂里挑参数≈抛硬币。
  三条必须一起读：①**参数敏感性 ≫ 效应量**（`top_n` 5→20 让超额年化走 8.99pp，而 §70.53 四窗
  z 只有 +0.43~+0.91 ⇒ 挑错一格大于整个 alpha 假设）；②**`no_trade_band` 是阶梯不是旋钮**
  （`floor(band·top_n)` ⇒ 实测 `n5_b0.20 = n5_b0.25`、`n10_b0.20 = n10_b0.25` **净值逐位相同**，
  6 臂只有 4 条独立净值；真被区分的是 `n20`：−2.48% vs **+4.05%**，一格 6.53pp）⇒ 新增
  `duplicate_arms` 分组并在人话里印「实际只有 4 条独立净值」，否则复制品会被当成独立臂去数 M
  虚高 PBO 分法数；③**PBO 不可跨 M/T 比大小**（§70.54 的 14 臂/747 期是 0.318，这里 6 臂/366 期
  是 0.621，不是变差——纯噪声 T=256/M=8/S=8 的均值就 0.418、极值 0.029~0.957）。
  **口径告警**：本次面板 `is_st` 全 0、无 ST 来源 ⇒ 引擎按 §70.44 告警降级（`exclude_st` 不生效），
  这些绝对数**不得**与 §70.53 四窗表同表比较；结论是三行读数的**形状**与网格方差，不是绝对数。
  **纪律 284**：**「调了一个参数」≠「换了一个策略」**——报网格前先证明网格点两两不同
  （逐位比净值序列，不是比参数值；阶梯旋钮/整手取整/`max(1,·)` 都会产生同一条曲线）；
  **纪律 285**：**敏感性是形状指标不是择优指标**——三行必须与 PBO **同一矩阵**输出（校验 M 并抛）
  且随表印出「最好臂是 M 次取最大」，一张没有 PBO 的最好臂读数等于两份口径。
  回归 `tests/test_stacking_sensitivity.py`（**20 项**）+ `tests/test_ml_sensitivity_grid.py`（**6 项**）。
- **墙钟「没测到」被读成「耗时 0 分钟」（§70.242，缺陷 NF）**：`wall_minutes` 是**三态**
  （分钟数 / `None`=没测到），但写侧两处 `else 0.0`（`run_metrics`、`bench/extended_metrics`
  的 `time_meta` —— 后者是 `ledger`/`trend` 的唯一上游）先把「带 `ts` 的事件不足 2 条」
  写成 0.0，读侧 `ledger` 的 `or 0.0`、`trend` 的 `or 0.0` + `f"{None:.0f}m"` 再接力变成
  「耗时 0 分钟」，两处跨 run 汇总各有一份逐字相同的 `sum(m["wall_minutes"] ...)`
  （写侧一给 `None` 立刻 `TypeError`，实测）。**263 份 `scorecard.json` 里
  `time_meta.wall_minutes` 恰为 `0.0` 的 32 份（12.2%）、正数 230、缺失 1；修后活算同批
  最近 60 个 run：`None` 7 个、`0.0` 0 个** ⇒ 那 32 个零全是「没测到」，本语料无真零跨度。
  **处置**：写侧改 `None`（**两个事件同 `ts` 仍给 0.0**——可测且为零 ≠ 测不到），
  `minutes_per_delivered` 加读数守卫，读侧透传/印 `—`，跨 run 汇总抽成**唯一实现**
  `run_metrics.wall_totals(rows, delivered)`（同时返回 `n_wall_measured`/`n_wall_unmeasured`，
  均值只在既有墙钟又有交付量的行上取）。**不是缺陷**：`summary.total_tokens` 的 83/263 个 `0`
  抽 25 条全部是真零（`llm_calls==0`），本次只去掉 `.get(k,0)` 兜底（0 命中），不得算成假零；
  `near_miss_count` 的 `or 0` 也不动（键恒存在、0 是真计数）。行为边界 2026-12-12，
  存量 32 份不回填；只动报表层 ⇒ §70.53 四窗基线不用重跑。**纪律 286**：零与没测到共用一条
  分母后，修写侧必须同批清点读侧与派生量（`else 0.0`/`or 0.0`/`get(k,0)`/`None / n`/
  `f"{None:.0f}"` 是同一族五个出口）；**纪律 287**：汇总函数按值判可测性，不许按真值判
  （`sum(x for x in xs if x)` 会丢掉真零、`sum(xs)` 会因一个 `None` 崩），并把「几条没测到」
  随结果返回。回归 `tests/test_wall_clock_unmeasured.py`（**16 项**）。
- **折间隔读数的「要求」不含折上生效的 purge，`--embargo-days` 可静默空转（§70.243，缺陷 NG）**：
  `fold_gap.required_days` 修前只取 `max(purge_days, label_days, embargo_days)`，而分频模式的折上
  实际 purge 是「最慢组标签期」（本仓库实测 **20 日**）⇒ ①读数把真要求 20 报成 **5**
  （`artifacts/alphaagent/stacking/` 两个带 `fold_gap` 的 run 都是 `required 5 / actual [20,20,…]`）；
  ②`satisfied` 是**构造恒真量**（非分频分支 `gap` 与 `required` 逐位相等，扫
  `embargo ∈ {0,3,5,20,40}` 五个值全 True）⇒ 这面旗子抓不到任何误配；③`--embargo-days 20`
  与 20 日组共存时 `max(20,20)=20` ⇒ **训练集逐折逐位相同**（已写成回归锁），拿这种两臂做
  「embargo 的 A/B」会得到「embargo 无影响」的假结论。**处置**：唯一实现
  `stacking/model.py::fold_gap_report`（`required = max(生效 purge, embargo)`，随读数返回
  `effective_purge_days` / `embargo_extra_days` / `embargo_noop`），脚本在分支前先算生效 purge
  （分频 = `max(purge_days, *group_label_days)`）并删掉内联重复；空转打可见告警、人话行印
  「生效 purge」。**训练集一行未动**（`walk_forward_splits`/`build_frequency_folds` 未改）
  ⇒ §70.53 四窗基线不用重跑；`required_days`/`satisfied` 语义跨 2026-12-12 改变，存量 2 run 不回填。
  **纪律 288**：「要求」与「实际」必须出自同一条构造链——实现于参数之外另加的东西（组标签期
  放宽 / `floor(band·top_n)` 阶梯 / 整手取整 / `max(1,·)`）必须计入 `required`，否则比较恒真；
  **纪律 289**：参数被更宽的既有约束吃掉时必须报「空转」（带 `*_noop` + `*_extra_*` 与可见告警）
  ——「我配了这个参数」≠「这个参数生效了」（纪律 250 同族）。
  回归 `tests/test_stacking_walkforward_embargo.py`（**25 项**，新增 8 项）。
- **日频 IC 的显著性把重叠标签当独立观测，`z` 被放大 1.8~2.5 倍（§70.244，缺陷 NH）**：
  `_pool_ic` / `_blended_oos_ic` 用 `z = mean/std·√n_days`，而 `--label-days h` 让相邻 h 个
  交易日的 IC 共享 h−1 天收益窗口 ⇒ 日频 IC 强正自相关，把每个交易日当独立观测即系统性
  放大。两个真实 run 同一批分数实测（h=1 是控制组，标签不跨日）：**h=1 VIF 1.18~1.23、
  z 几乎不动；h=5 lag1 +0.827 / VIF 3.3、z_iid +8.77 → HAC +4.84；h=10 lag1 +0.903 /
  VIF 6.4、z_iid +7.59 → HAC +3.00**。**处置**：唯一实现
  `stacking/dataset.py::ic_significance(ic, *, horizon_days)`，`z`=Bartlett-HAC
  （`lags=h−1`，**判读用这一格**）、`z_iid`=旧写法（**只对账**）、`ic_ir` 仍 `mean/std` 不变、
  `n_eff_overlap=n_days/h` 是读数不是除数（与 `n_eff_kish` 不同名不可混读）；
  `_pool_ic`/`_blended_oos_ic` 改为一行委托，5 处调用点穿 `horizon_days=args.label_days`，
  两个 z **跨 |z|=2 时打可见告警**。只动读数、训练/净值链未动 ⇒ §70.53 四窗不用重跑。
  **作废**：§70.239 引的「池化 z +10.06 / +7.49」是 iid，不得再当显著引用；
  `ic_mean`/`ic_ir`/`n_days` 逐位不变（回归锁住）。**不能精确回算存量 run 的新 z**——
  `oos_pool.parquet` 不带 label 列，复核要另取标签且成组门槛会改天数（361 vs 307），
  这是 P0-1 剩下的欠账。**纪律 290**：显著性的分母必须尊重样本重叠（`n_obs ≠ n_eff`，
  重叠倍数与 lag1 自相关随读数落盘）；**纪律 291**：换尺子时旧值必须留显式旧名、
  不许原地覆盖又不留痕，也不许旧名进判读路径，且两个口径跨判据线时必须打可见告警。
  回归 `tests/test_stacking_ic_significance.py`（**16 项**），含「脚本里不得再有第二份
  `mean/std·√n`」的结构锁。
- **逐日 IC 序列落盘，HAC 的 `z` 从此可逐位回算（§70.245，清 §70.244 的欠账）**：修前「回算
  `z`」做不到——`oos_pool.parquet` 只有分数没有标签，另取标签重新成组会改参与天数
  （同一批分数上 run 内 **361 天** vs 探针重算 **307 天**，`点估计逐位一致: False`）；
  问题不在算术，在**被算的那个对象没落盘**（纪律 281 第二问）。**处置**：`_pool_daily_ic` 抽成
  唯一实现（`_pool_ic` 一行委托，`daily_spearman_ic(` 全脚本只剩 3 处）+ `oos_pool_ic_frame`
  （`date, fold_id, ic, n_codes`，`fold_id=-1` 为池化行）+ `_write_oos_pool_ic` 在**两个 report
  分支各调一次**（分频 `blended_label` / 非分频 `dataset.label`，落盘与读数必须同一标签数组，
  已写成结构锁）+ `scripts/recompute_ic_significance.py <run|--all>`
  （**0=可审计 / 1=不一致 / 2=口径未知**，缺序列或缺 `label_days` 一律不出数）。
  **实测**（`ab_embargo_E40`，`label_days=5`）：从 5.4KB 的 parquet 单独回算，五个键与
  `report.json` 对到 `1e-9`，`n_days` **119 = 119**，`z=+4.6568`（HAC）vs `z_iid=+8.4204`
  ⇒ 放大 1.81 倍，与 §70.244 记的 h=5 倍数一致；VIF **3.2696** 与另一条路径的 3.29 同量级
  ⇒ 落盘对象带的是同一套物理。全语料 8 个 run：**可审计 1 / 不一致 0 / 口径未知 7**，存量不回填。
  只新增产物 + 只读 CLI，训练/折切/净值链一行未动 ⇒ §70.53 四窗不用重跑。
  **纪律 292**：凡要「回算」的读数必须先把它的**输入**落成产物——「重跑一遍能算出来」≠可审计
  （重跑会带新门槛/新成组边界/新数据版本，量出来的东西换了主语），且落盘对象要**按消费者取形**
  （存 `(date, fold_id, ic, n_codes)`，不是原始 `values/label` 两条大数组）；
  **纪律 293**：同一函数的两套输入（分频/非分频标签）必须**逐个分支**写落盘点，并让回归锁住
  「落盘与读数带同一个参数」。回归 `tests/test_oos_pool_ic_series.py`（**14 项**）。
- **首次「embargo 真的生效」的 A/B：点估计 +9.78pp、HAC t=+0.82，仍然判不动（§70.246）**：
  同代码同面板同窗口（OOS 2024-07-02~2024-12-31、124 个配对交易日），只改 `--embargo-days`
  （0 vs 40，两臂 `fold_gap.actual_min` 20 → 40、`embargo_noop=False` ⇒ 变量真的动了；
  **若按「+20 天差不多」用 `--embargo-days 20`，两臂训练集逐折逐位相同**，会得到「embargo
  无影响」的假结论——这正是 §70.243 那条纪律的第一次实战）。读数：池化 IC 0.074908 → 0.084232、
  超额年化 +12.04% → **+23.14%**（+9.78pp）、超额夏普 1.285 → 1.773；差值序列日均 +0.040093%、
  `SE(日)=0.049163%`、**HAC t=+0.82 ⇒ 判不动**。⇒ 40 日 embargo 只削掉 18 个月训练窗口的约 5%
  却让点估计走 9.78pp，与 §70.241「参数敏感性 ≫ 效应量」同构：**判读组合层读数前必须固定
  `train_months/step_months/purge/embargo` 四件套，跨这四件套的 `excess_annual` 不可同表**；
  要坐实这一维需 ≈740 个配对交易日（≈3 年），而诚实样本外上限是 2.00 年 ⇒ **在现有数据上永远
  判不动**，只作「不许跨口径比较」的理由记录。缺省 `--embargo-days` 仍为 0，无默认值改动。
  复现 `testtmp/embargo_ab.py`（守卫：两臂 nav 索引/`label_days`/`score_smooth`/`folds_effective`
  逐项相同、任一臂 `noop=True` 退 2、从不比较 `z`）。
- **ST 真源按 `__file__` 定根，worktree 里静默退化成「无 ST」，超额被高估 7.96pp（§70.247，缺陷 NI）**：
  `st_mask.dataset_dir()` 只认 `Path(__file__).parents[3]`，而 `.worktrees/<name>/CNEquity` **只有源码
  没有数据**（数据只在主检出）⇒ 返回 `None` ⇒ `st_row_mask()` 为 `None` ⇒ `_enrich_trade_flags` 回落
  CNE 面板 `is_st`（2018–2024 全 0，缺陷 EQ）⇒ 引擎按板块 10% 判涨跌停（ED）+ `exclude_st=True`
  一只也剔不掉（GG），**两条默认同时静默空转**，症状与「这批票本来没有 ST」在数值上同形
  （`is_st` 覆盖率 100%、值全 0）。这是 `is_st` 家族第五处静默降级。**四臂实测**（α 面板缓存
  4,339,326 行 / `is_st` 非零 2.9511% + `ab_embargo_E40/scores.parquet`，OOS 124 天）：
  A 真源+剔 +7.81% / 夏普 0.662、B 真源+不剔 +12.32%、C 零 ST+剔 **+15.77%**、
  D 零 ST+不剔 **+15.77%**（=上述 worktree run 的实际口径）⇒ **D−A = +7.96pp**（HAC L=5
  t=+0.70，判不动），**C−D 逐位为零 ⇒ `is_st` 全 0 时 `exclude_st` 是彻底 no-op**（GG 的机制实测）。
  **处置**：`_main_checkout_root()`（`git rev-parse --git-common-dir` 取主检出，进程级缓存）+
  `_data_roots()`（当前检出→主检出→`parents[1]`，去重保序）+ `_resolve_dataset_dir()` 逐根探测并
  打 INFO；`ALPHA_ST_MASK_PATH` 白名单放宽到任一候选根且**不进缓存**；`cnequity` 降级分支补
  `_warn_once_st()` 与 `panel.attrs["st_source"] ∈ {cne:stock_st, unavailable:cne_is_st}`。
  修后 worktree 内 `st_row_mask` **274,217 行 / 3.3413%**（§70.67 同量级）、面板 `is_st` 2023/2024
  从 0 变成 2.4871%/2.4266%。**存量怎么读**：主检出里跑的历史 run 不受影响；**§70.241
  （`20261212_020929`）与 §70.246（`ab_embargo_E0/E40`）的绝对数都在降级口径下测的**
  （偏乐观约 8pp 量级，与 §70.246 待测效应 9.78pp 同阶）⇒ 其「判不动」结论站得住但归因要改：
  **不是上游缺数据，是 worktree 的数据根指错了**；要正确口径的 embargo 效应必须重跑两臂。
  **纪律 294**：「本地有没有」要问两层——代码在不在、**数据在不在**（`__file__` 只保证前者，
  worktree/容器/只读检出里同一行代码会指向结构完整而数据为空的根）；**纪律 295**：降级态的读数
  必须带**来源标签**（`attrs["st_source"]`），否则它与「业务上本来为零」不可分辨。
  回归 `tests/test_st_mask_root_resolution.py`（**11 项**）。
- **复核 §70.246：embargo 效应在正确 ST 口径下仍判不动，且点估计跨池口径摆动 10pp（§70.248）**：
  不重训，用同一份自带真 `is_st` 的面板缓存（4,339,326 行 / 非零 2.9511%）× 两个 run 的
  `scores.parquet`，把「ST 口径（A 真源+剔 / D 零 ST+不剔）」与「池口径（P 全板交集 5,072 只 /
  R `board=main` 3,136 只 + `price_ceiling=10`）」两维各翻一次，124 个配对交易日：
  | 池 | ST 臂 | E0 超额 | E40 超额 | 差值 | HAC t |
  |---|---|---|---|---|---|
  | P | A | −8.02% | +7.81% | **+15.84pp** | +1.30 |
  | P | D | +9.53% | +15.77% | **+6.25pp** | +0.48 |
  | R | A | +13.29% | +22.92% | **+9.63pp** | +0.80 |
  | R | D | +17.07% | +33.39% | **+16.32pp** | +1.34 |
  ⇒ ①**四种组合 `|t|` 全 <1.4 ⇒ 判不动更硬**；②点估计摆 **+6.25~+16.32pp** 且方向不稳
  （P 池修 ST 让效应变大、R 池变小）⇒ **§70.246 的 +9.78pp 可以继续引用「判不动」、不得引用量级**；
  ③唯一稳定的是符号（E40 在 4/4 组合里更高）⇒ 记「方向有据、量级不可裁决」，同 §70.42 E 臂那档；
  ④**R 池降级臂未复现 run 报表**（+17.07/+33.39 vs `report.json` +12.04/+23.14，Δ +5.03/+10.25pp，
  脚本退出 2）：门禁 `n_codes_after_board=3301` vs 探针 3,136，差在池定义不在旋钮 ⇒
  **探针绝对水平不得与 `report.json` 或 §70.53 四窗表同表**（§70.247 四臂表的 D 臂同理）。
  **处置**：默认值一行未改（`--embargo-days` 仍 0）；**不再为这一维排重跑训练**——两臂 18 分钟 ×2
  换一个 `|t|<1.4` 不值，且坐实它需 ≈740 个配对交易日（≈3 年）而诚实样本外上限 2.00 年。
  **纪律 296**：「配对差值可比」≠「绝对水平可比」——A/B 探针的差值就是效应估计（即使池不同），
  但绝对超额不得跨池同表；脚本必须同时印「差值可读范围」与「守卫是否通过」，守卫失败只准读差值。
  **纪律 297**：点估计若随无关口径摆动近 10pp，它就不是效应量而是口径的指纹——报这类读数必须
  同时报摆动范围与口径组合数，禁止报单个数字。复现 `testtmp/embargo_ab_true_st.py`（P 池）、
  `testtmp/embargo_ab_run_caliber.py`（R 池，退出 2 属预期）；引擎/训练链一行未动。
- **财报 PIT 锚点两条链路差一天，467,380 个「票×日」提前一日读到财报（§70.249，缺陷 NJ）**：
  基本面这一族列有两条实现——离线 `data/panel.py::expand_quarterly_fundamentals_pit` 用
  `searchsorted(td, disc, side="right")`（严格次一日），CNE 插件 `plugins/fundamental.py` 用
  `join_asof(strategy="backward")` 且 polars 的 **`allow_exact_matches` 默认 True**（当日就用）；
  生产面板走插件 ⇒ 训练/回测/门禁的 `funda_*` 全是宽松口径。**量级**：curated 记录 1,074,151 条、
  落在交易日上的 ann_date **467,380（43.5116%）** ⇒ 受影响 (symbol, trade_date) **467,380 行 /
  6.6879%**（分母 ≈6,988,470）；只影响公告日那一格（次日两链路一致）⇒ 形状是「每票每期错位约
  1 个交易日」，方向**对策略有利**（前视）。**同族另外三处**：①asof 可回退到更老报告期
  （晚公告的更正/重述，实测 **1,178 行**违例）⇒ 加 `cum_max().over("symbol")`；②`start − 400d`
  一刀切砍掉慢披露/IPO 补披票的**种子行**（残留 **248 行**，例 `301503.SZ` 2023-03-23 用
  `2019-12-31` 应为 `2021-03-31`）⇒ 每票保留一行窗口外种子；③数据集缺失静默降级成整族 NaN
  ⇒ 改 `ValueError`（`ALPHA_FUNDAMENTAL_ALLOW_PARTIAL=1` 才放行）+ `attrs["funda_datasets_missing"]`；
  另把 curated 根改走 `core.paths.data_roots()`（与 §70.247 同一病根）。**处置**：显式
  `allow_exact_matches=same_day` + `ALPHA_FUNDAMENTAL_PIT_SAME_DAY=1` 复现旧口径 + `attrs["pit_anchor"]`；
  同日多期确定性 tie-break（取更晚报告期）+ `cum_max` 过滤；`_CACHE_SCHEMA_VERSION` **11 → 12**
  ⇒ 下一次生产面板请求触发**一次性全量重建**（≈10~20 分钟，走
  `build_panel_cache_batched.py --batch-days 20 --low-priority`）。**验收**：`scripts/audit_pit_fundamentals.py`
  A 数据面（26/37/16/37）/ B 第三方独立重算对账（`searchsorted(side="left")-1` + `running_max`；
  2023Q1 抽 200,000 行、2024 全程抽 300,000 行，违例均 **0**）/ C 存量实证（只记账：v11 缓存上
  2024 全年 400 个抽样公告日，可判 364、「公告当日已用新报告」**322（88.46%）**、「当日仍是旧报告」
  **0**、vintage 不可判 42）。**存量 v11 面板的 `funda_*` 不可换算、只能重跑**；§70.53/§70.241/§70.246
  /§70.248 的绝对水平带这条前视，但「判不动」的结论不受影响。**纪律 298**：同一语义的两条链路
  必须逐格对齐边界那一刻用不用（库默认值都在宽松那侧）；**纪律 299**：拿合取式当判据前先证明
  每个合取项在母体里取得到值（本轮第一版要求「当日=新 且 前一日=旧」，把 88.46% 读成 2.63%，
  缺失被当成否定）；**纪律 300**：按日期配对前先看 dtype（`datetime64[ms]` 与 `datetime.date`
  比较**静默返回空集**）。回归 `tests/test_pit_fundamental_anchor.py`（**10 项**）。
- `docs/alphaagent_maturity_gap_vs_oss_20261212.md` — 与 **qlib / mlfinlab / vectorbt /
  alphalens** 的能力差距盘点：P0 五项（真样本外池、`N_eff`（已落码）、embargo（已落码）、样本重叠权重（已落码）、
  敏感性表，前三项会改判读结论）、P1 六项工程差距（**P1-1 tear sheet 与 P1-3 PIT 审计均已落码**）、
  **四条已被本仓库实测否掉、不要以
  「对标」名义重开的方向**。补「新能力」之前先看这份。
- **单因子 tear sheet（P1-1，2026-12-12 已落码）**：`alphaagent/factor/evaluation/tear_sheet.py`
  （纯函数 `factor_tear_sheet`，不读文件、不加载面板、不 import 引擎）+ `scripts/factor_tear_sheet.py`
  （只 `pd.read_parquet` 指定列，缓存文件缺失退 **2**、**绝不回落全量加载**）。五块读数：分位前向收益
  （`mean`/`t_hac`/`n_dates`）、`monotonicity`（顶层，分位序号 vs 分位均值的 Spearman）、
  `spread`（top−bottom / top−middle）、逐日 IC 摘要、`turnover`（**成分重叠代理**，不是成交额换手）、
  `exposure`（行业前 3 + 对数市值；缺 `industry_sw_l1` 或 `tot_cap`/`float_cap` **任一** ⇒ 整块 `None`
  + `exposure_missing`，不许 0 顶替）。**三条口径红线**：①`t_hac` 的值就是
  `stacking.dataset.ic_significance(...)["z"]`（Bartlett-HAC，`lags=label_days-1`），**不是**
  `mean/std·√n`（模块里 `sqrt` 零命中、`daily_spearman_ic(` 一处，测试锁住「没有第二份显著性实现」）；
  ②`fwd_ret` 由**调用方**给且是**重叠标签**，模块不自己 shift（CLI 里 `close.shift(-h)/close-1`，
  屏与 JSON 都标「重叠标签」，`n_eff_overlap=n_days/label_days` 是读数不是样本量）；
  ③**`t_hac` 不作显著性裁决**：|t|≥2 也不等于「可以上实盘」，裁决渠道仍是组合层净值；
  本模块**不做中性化/残差 IC**（要走 `core/risk_model.py`）。回归 `tests/test_factor_tear_sheet.py`（**18 项**）。
- **「reviewer 通过率」有两个分母（§70.214，缺陷 MD）**：`factor_review` 事件流里同一个
  `verdict` 词由**三个裁决者**共用——`research_spec_metric_precheck`（纯规则、只会 `revise`、
  强制 `novelty=medium`、命中即**不调 LLM**）、`agentscope_factor_reviewer`(+`_repaired`)（模型，
  **唯一能 `approve`** 的一档）、`reviewer_parse_guard`（模型给不出可解析判定时的兜底 `reject`）。
  实测 91 run / 896 条 = **546 / 347 / 3**，于是 `approve 5/896 = 0.56%` 是错的分母
  ⇒ 真值是 **5/347 = 1.44%**（2.57 倍），`reject 71` 里有 3 条是格式故障不是否决，
  `novelty=medium` 546 条是被造的。读侧入口 `run_metrics.reviewer_activity()` →
  `extended_metrics.reviewer_activity` + `integrity.reviewer_*` → `v4_aggregates.reviewer_activity`
  → 面板「评估期裁决者」一行；`approve_rate_all_deciders` 只为与历史数字对账。
  **纪律 236/237/238**：输出词表 ≠ 主体身份，统计前先 grep 该字段**所有生产者**；
  规则与模型的联合否决率不是任何一个的否决率；短路（60.9% 的调用缺失）必须留下短路痕迹。
  回归 `tests/test_reviewer_decider_attribution.py`（12 项）。
- **「这条读数能不能和基线同表比」有三份判据（§70.215，缺陷 ME）**：同一个问题在 bench 里有三份
  实现——报告头用**裸 `config_hash` 字符串**比（两侧缺失时 `or "unknown"` ⇒ 恒印「一致」）、
  `compare_scorecards` 用 `(spec, mode)` **元组相等**（`None` 被当成一个取值 ⇒ 一侧缺 mode 就是
  「不同」，而 196/261 份记录没有 mode）、`trend` 的过滤与 Δ 分段各按裸字符串（跨哈希格式各成一段）。
  **实测**（261 份 `scorecard.json`）：`research_spec_hash` 有值 233、`research_mode` 有值仅 **65**、
  `config_hash` **189 份为空**；旧代码「报告头说一致、总评比说 INVALID」的实例 **18 对**（33,930 对里），
  形状都是**短哈希相同、spec 正文不同**（`d4da7818f564` 是 `bench_meta.json` 里写死的静态值）；
  与当前基线比则是 238 INVALID / 23 可比 → **215 / 46**，翻转 23 条全是「两侧零身份」的记录
  （旧闸门 `not matched and (curr_cfg or base_cfg)` 让它们永远 INVALID）；成对面上旧口径对那 189 份
  无哈希记录**两两都放行**（12,852/33,930 对旧「可比」新「不可比」，另有 2,708 对反向）。
  **处置**：`compare.py::_config_compare` 成为唯一判据——**逐轴**比较、`None`=未知进 `unknown_axes`、
  `matched` 只看可比轴、`known` 单独表示「有没有证据」、`reason` 六档
  （`identity_match`/`identity_match_partial`/`identity_mismatch`/`hash_match`/`hash_mismatch`/
  `identity_absent`）；INVALID 闸门改判 `known`；报告头**消费** `diff_res["config_identity"]`
  （印 `[一致]`/`[一致]（部分轴未知）`/`[不一致] (不可直接比)`/`[未知]` + `配置判据:` 证据行）；
  `trend` 改用 `same_config` / `config_group_key`（分组优先 spec hash——mode 本就在 spec 里）。
  **只动读侧**，引擎与净值链未碰 ⇒ §70.62 四窗基线不用重跑；**趋势表跨格式相邻处的 Δ 会新出现**
  （旧表那两处是段首）⇒ 读旧趋势表以本段为界。**纪律 239**：「同一个问题有几份判据」按**读侧出口**
  清点（grep 那份判定符号的每个出现处，一处一套 = N 份），收敛后报告头必须消费返回值；
  **纪律 240**：多值身份比较里**「未知」不是「不同」**——`matched`（证据说什么）与 `known`
  （有没有证据）必须分开，兜底字面量 `or "unknown"` 会把「不知道」渲染成「相同」（纪律 218 同族）。
  回归 `tests/test_bench_config_identity.py`（**26 项**：报告头与总评在 11 组元数据组合下永不矛盾、
  逐轴未知语义、无证据形状、跨格式 Δ 与过滤、身份哨兵 `-`/`unknown` 归未知）。
  **同一个判据链上第四个出口是身份哨兵**：`extended_metrics._time_meta_from_run` 在缺字段时把
  `config_hash` 合成成 `spec:<hash>|mode:<mode>`、缺项写 `-`/`unknown`，旧解析只挡 `spec=="-"`、
  `mode` 无条件采纳 ⇒ 一旦写出 `mode:unknown`，「不知道」会被当成可比值（两份 `unknown` 判相同、
  `unknown` 对 `report` 判不同，两向都错）。实测 261 份里 6 份 `spec:-|mode:<真模式>`、0 份
  `mode:unknown`（今天影响 0 条），现统一走 `_identity_value()` + `_IDENTITY_SENTINELS` 归一化。
- **`scripts/benchmark_agent_run.py --compare` 是「能不能同表比」的第五个出口（§70.216，缺陷 MF）**：
  ME 的 grep 只扫了 `alphaagent/` 内的判定符号，而**命令行入口里还有一份实现**，且这份更糟——
  旧 `compare_scorecards` **完全不判口径**就把两个 run 的读数相减并印 `[+]`/`[-]`，同时
  `.get(k, 0)` / `or 0` 把缺值印成零（`cognition.confirmed_ratio_pct` 当前 88/263 份是 `None`
  ⇒ 一直印 `0.0%`，读起来像「一次都没证实」），并把**百分点**套上百分比格式串
  （`语法自愈率 60.8%→68.3%` 印成 `+7.5%`，真实 `+7.5pp` / 相对 `+12.3%`）。实测 263 份
  `scorecard.json` 的 **34,453 对**两两组合按 ME 判据分档：身份全等 **374（1.09%）** /
  部分可比 **1,158（3.36%）** / 口径不同 **26,219（76.1%）** / 两侧无证据 **6,702（19.5%）**
  ⇒ 旧 CLI 给**全部 34,453 对**都印了方向，其中 **96.6% 是跨口径或未知口径的相减**。
  **处置**：`_metric_num` / `_cell` / `_pct_of` 三件套过缺值守卫（`None * 100` 会直接抛）、
  `_delta_text` 让单位跟量走（`pct` ⇒ `pp`）、`_comparability_line` **消费**
  `bench.compare.compare_scorecards` 的 `config_identity` 并把结果分**四态**
  （`match` / `partial`（可比轴相等但有轴无证据，照给差值 + `[~]`）/ `mismatch` / `unknown`），
  口径不可比时变动列印 `不可比`、无证据印 `口径未知`、**一行方向标记都不出现**；`--run` 与
  `--list` 的每一格同改。只动报表层，引擎/净值链未碰 ⇒ §70.62 基线不用重跑。
  **纪律 241**：清点「同一个判定有几份实现」时 **`scripts/` 下的 CLI / 报表函数与包内库函数
  同等计入**——漏掉脚本级复制，恰恰会漏掉在人话汇报里被引用的那一个。
  **纪律 242**：**跨口径相减之前先判口径**，且**差值单位必须跟量走**（百分比读数的差是 `pp`
  不是 `%`；`{fmt}.format(delta)` 复用值的格式串是这类错误的标准成因）；「能不能比」与
  「差值怎么印」是**两个**判断。回归 `tests/test_benchmark_agent_compare.py`（10 项）。
- **规则层把「没测过」读成「零」（§70.217，缺陷 MG）**：MD 把三个裁决者分开后，规则层那 546 条
  `revise` 的**依据**还没人看过——`_metric_precheck` 用 `float(x.get(k) or 0)` 读证据，
  于是「这条评估没算出 IC」与「IC 恰好等于 0」在每个比较里完全等价，而五个比较
  （`abs(IC)` / `abs(ICIR)` / `Coverage` / 保留比 / 符号一致性）都以「偏小 / 乘积非正」为不通过
  ⇒ **缺值一律落到不通过那一侧**，一次 val 评估最多伪造 5 条理由 + 一个 revise；同一个缺值还在
  保留比处取**相反**默认（`abs(val)/max(abs(train),1e-12)` ⇒ 分母贴 0 ⇒ **恒通过**）；
  规则层另外硬写 `novelty="medium"`（它手里没有任何新颖性证据），那个值随后又被 `review()`
  拿去和 `minimum_novelty` 比。**实测**（263 run / 33,734 条 `evaluate_factor(ok)`）：
  `train.ic` 缺 **640**、`train.icir` 711、`train.factor_coverage` 78、`val.ic` **0**、
  `summary` 为空 **421**（指标落在 `metrics.cross_sectional_core`）；自连接（读 `evaluate_factor`
  行内嵌的 `result["factor_review"]`，240 条）里 78 条 precheck **证据全完整**（`none` 78/78）
  ⇒ 伪造的**上限**是那 640 条训练侧评估，而不是被引用的 546 条（跨行对不上的 450 条不引用）。
  **处置**：`_num()` 三态读证据（数值 / 缺失 / 非数值都 **不抛**），先判「有没有」再判「达没达」；
  `checked`/`missing` 随 payload 与 `log_step` 落盘（`evidence_used` / `evidence_missing`）；
  保留比只在两侧都有值且 `abs(train_ic) >= 1e-9` 时算，符号一致性只在两侧都有值时判；
  `_precheck_summary()` 与 `_extract_eval_metrics` 同一把尺（`summary → metrics →
  cross_sectional_core`）；payload 改 `novelty: None` + `novelty_evidence`；晚闸抽成
  `_apply_novelty_gate()`——**两侧都给出合法档位才比较**，`None`/缺键/自由文本 ⇒ 不判。
  **行为变化**（跨 2026-12-10 不可同表）：证据不足的因子改由 LLM 审查（precheck 条数降、LLM 条数升）、
  「新颖性不足」的 revise 减少、真未达标照旧被拦。只动规则层 payload，引擎/净值链/阈值未碰
  ⇒ §70.62 四窗基线不用重跑。**纪律 243**：**「没测过」不是「零」也不是「最低档」**——
  `abs()/比较` 之前先答「这个量有没有值」，`or 0` 等于给每个未测项投一张「不通过」的票；
  **纪律 244**：同一个缺值不许在同一函数里取两个相反默认值（清点 `.get(k) or …` 与
  `max(…, 1e-12)`）；**纪律 245**：没有证据的维度不许打分——需要跨库/跨机制证据的量（如
  `novelty`），规则层只能给 `None` + 证据标记，读侧有 `none` 桶承接（§70.214 同族）。
  回归 `tests/test_metric_precheck_evidence.py`（18 项）。
- **注册了的指标读不到：读侧用手写块清单、写侧没人生产（§70.218，缺陷 MH）**：把
  `bench.compare.METRIC_SPECS` 的 27 个键逐个撞 306 份真实 `scorecard.json`，撞出两处
  结构性失读——①`_extract_metric` 的指标块是**手写白名单**（`funnel/summary/exploration/
  dynamics/quality/cost/process/integrity`），漏了 `cognition` ⇒ `dup_dead_end_rate`
  **306/306 份有值、306/306 读不到**（它是 `det: True`，本来要参与变好/变坏计数），
  而 `benchmark_agent_run.py` / `finalize_run.py` 等五处直接 `sc["cognition"]` 读得出来
  ⇒「CLI 有人话读数、指标表整列不存在」；同一份清单在 `trend.py` 的兜底分支里还有**第二份**
  （纪律 241）；②`tool_error_rate` 也是可判定栏但**306/306 ABSENT**——值早在
  `run_metrics.compute_run_metrics` 的 `bm` 里，`extended_metrics.process_block` 从来没透传
  （写侧无生产者，§70.200 缺陷 LC 同族）。**处置**：`compare.py` 新增 `_GROUP_PRIORITY`
  （只定先看谁）/ `_group_names(sc)`（凡 dict 值顶层块都是指标块，「优先序 + 其余字母序」）/
  `_NON_METRIC_BLOCKS`（只排 `time_meta` 与两个失败原因直方图，**不承担完整性责任**），
  `_extract_metric` 改成「headline → 全部指标块」；`trend.immediate_scorecard()` 顶层块全收；
  `process_block` 透传 `tool_error_rate` + 母体 `tool_error_result_n`；`run_metrics` 的
  `duplicate_known_dead_end / max(1, n_eval+n_submit)` 与 `m.get(...) or 0.0` 改成 `None`
  （0 次尝试 ≠ 撞死路率 0%，纪律 218）。**读数变化**：`dup_dead_end_rate` 306/306 变可读
  （对比/趋势表**新出一栏**，历史表以本段为界）；`tool_error_rate` 只对新 run 生效
  （存量要补跑 `scripts/backfill_run_metrics.py --limit N`，先 `--dry-run`）。
  **不是缺陷的空栏**（纪律 221）：`cost_per_candidate_k_tokens`（分母 0，262/262）、
  `cost_of_first_pass_k_tokens`（需 `passed=True` 的评估，全语料仅 1 份）、
  `temporal_stability`（旧 schema 无 `temporal_stability_n`，304/306）。只动报表层，
  引擎/净值链/阈值未碰 ⇒ §70.62 四窗基线不用重跑。**纪律 246**：**「注册了」不等于
  「交付了」**——`METRIC_SPECS`/登记表每加一格必须同时答「谁写 / 什么条件下写 / 读侧哪一格读」，
  清点是**每个键跑一次写侧 grep 计数 + 一次真实语料可读性普查**（`tool_error_rate` 三处都有
  字面量，仍然 0/306）；**纪律 247**：读侧的分组集合**不许手写**，指标块属 schema，
  跟着数据走，否则 schema 一加块整块静默消失且全绿；**纪律 248**：缺值口径有 N 个出口，
  写侧的 `max(1, 分母)` 与 `or 0.0` 与读侧的 `or 0` 同族，只修读侧等于把假零挪个位置。
  回归 `tests/test_bench_metric_readability.py`（**69 项**）。
- **门控消融「一次都没跑过」，读侧再把它印成 0 与 100%（§70.219，缺陷 MI）**：
  `_attach_ablation` 是唯一消融生产者，它要 `arguments["interaction"]["base_expr"]`，而这个键
  **永远拿不到**——`agentscope_tools` 四个调用面把 `args["interaction"]` 换成
  `lint_expression_interaction` 的规范化结果，`validate_interaction` 又把契约重建成**固定键集**，
  `base_expr` / `condition_expr` 不在集里 ⇒ 直接被丢（`_schema` 早声明了、提示词一直教模型填，
  两侧都不报错）。实测：306 份 `scorecard.json` 的 `cognition.ablation_*` 五格
  **306/306 恒 (0,0,0,0,0)**；轨迹里 `"ablation_check"` 作为键 **0 行 / 0 run**、`ablation_hint`
  **18,757 行 / 217 run**；门控+`ok`+模型给了 `base_expr` 的评估 **6,452 次全部只落 hint**；
  `ablation_check_enabled` 255/255 是 True（开关不是元凶）。**取证关键**：模型确实填了——
  `arguments_raw`（模型原始调用）16,584 行有非空 `base_expr`（同批还有被二次编码的键名，
  规范化层产不出这种东西 ⇒ 证明日志侧存的是原始调用）。读侧第二处：
  `ablation_coverage = … if required else 1.0` 让「一次门控评估都没发生」印成**覆盖率 100%**
  （存量 261 份 `1.0`、44 份 `null`，活算抽样 8 份全是 `0.0`）。**处置**：写侧
  `validate_interaction` 保留 `base_expr`/`condition_expr`（`_CONTRACT_EXPR_MAX_CHARS=4000`，
  信号描述的 200/300 档会切出语法不完整的 DSL 片段）；读侧三处出口——`run_metrics` 两个快照
  在 `ablation_verdicts` 为空时给 `None` 并新增 `cognition.ablation_source`
  （`observed`/`not_instrumented`）、`extended_metrics.ablation_coverage` 无门控评估时给 `None`
  并补 `ablation_required_n`/`ablation_covered_n`/`ablation_hinted_n`、`benchmark_agent_run.py`
  缺值印 `未测量（source=…）`。**存量 306 份不回填**（轨迹里没有 `ablation_check`，
  增量值不可反推）；行为边界 2026-12-10，跨界不可同表。只动报表层，引擎/净值链未碰
  ⇒ §70.62 基线不用重跑。**纪律 249**：**规范化层只许校验与裁剪、不许丢键**——重建成固定键集前
  必须点名该 dict 的**全部下游读者**，掉一个键等于凭空造一个假读数且不报错；
  **纪律 250**：**「参数里有」不等于「下游收到了」**——查契约字段是否生效要看**结果键**普查
  （`ablation_check` 有没有），不是看 `arguments_raw` 里有没有这个字段（本次正好相反：
  参数 16,584 有、结果 0 有，只看参数会得出「一切正常」）。
  回归 `tests/test_ablation_contract_passthrough.py`（**13 项**）。
- **三个「率」把「没发生」印成读数，另两个的分子分母根本不是同一母体（§70.220，缺陷 MJ）**：
  `extended_metrics` 的 `process` 块两处兜底都写成**成功态**——一次
  `prediction_check.verdict=="contradicted"` 都没有时写 `0.0`（读成「一条没违约」）、
  一次 `duplicate_known_dead_end` 建议都没发时写 `1.0`（读成「死路提示 100% 被遵循」），
  而后者在 `METRIC_SPECS` 里是 `det: True / higher_is_better: True` ⇒ 伪造的好读数直接计进
  「变好」栏。306 份 `scorecard.json`：`0.0`×107、`1.0`×124；抽 120 个 run **把读数与轨迹母体
  对齐**（`resolve_tool_result_rows`）后 `0.0` 的 **28/28**、`1.0` 的 **31/36** 母体为空
  ⇒ 同一个 `1.0` 有两种含义。**修掉兜底后暴露出第二层**：分子数「撞上已标记指纹的评估次数」、
  分母数「评估次数」，两者单位不同 ⇒ 比率破界，存量实测 `1.3252`、`-0.0748`、**`-14.4444`**，
  活算 60 个 run 立刻出现 `1.7` / `-1.25` / `-0.25`（纪律㉞：分子分母必须同源）。
  第三个是 `cost.budget_hit_rate`：`1.0 if cand_stored>0 else 0.0`，逐 run 只有一个观测、
  值与 `funnel.candidate_stored>0` 等价，全语料只有 0/1 两个取值、零消费者（按 §70.212 先例删键）。
  **处置**：母体为空 ⇒ `None`；**两个计数都降到「表达式」层**（结构指纹去重，分子⊆分母、
  值域由构造保证在 `[0,1]`）；母体随读数走（`*_contradicted_n` / `*_violation_n` /
  `dead_end_advisory_n` / `repeated_after_dead_end_n`）；删 `budget_hit_rate`。读侧不动
  （前端 `null` 已渲染 `-`，`_extract_metric` 缺值返回 `None`）。存量不回填、行为边界
  2026-12-10 跨界不可同表；只动报表层 ⇒ §70.62 四窗基线不用重跑。
  **纪律 251**：一个「率」必须同时给出**母体与计数单位**（评估次数 / 表达式数 / 轮次数），
  否则读表的人分不清「没发生」「发生且为零」「分子分母数的是两样东西」；
  **纪律 252**：字段名带 rate/率的量，**值域必须由构造保证在 `[0,1]`**——出现 `>1` 或 `<0`
  不是数据脏，是分子分母来自两条序列，`max(1, 分母)` 只会把不可能的值变成看起来正常的值。
  回归 `tests/test_process_rate_mother_population.py`（**16 项**）。
- **同一句「海选过线率」三个数，落盘那把还自带造出来的分母（§70.221，缺陷 MK）**：
  LX 修对了 `compute_run_metrics` 的阶段率、LM 补了读侧，但**生产端还有第二份实现**——
  `run_metrics.build_scorecard` 用老公式又算一遍并**覆盖**：`stage_one_yield = 入库候选数 /
  评过的表达式数`，分母三层兜底的最后一层是 `max(1, n_eval)`（**结构上保证分母 ≥1**）；
  `gate_survival = 正式库数 / 候选数`，`else 0.0`。而 `finalize_run._bench_subset`、`bench.py`
  台账、两个 ablation 脚本读的都是这份落盘值。同一个 run 于是有三个数（`2601a1d04e3e`）：
  落盘 `0.3`（1/335）、`headline` `0.0`（旧键名缺失的假零）、活算 `m["funnel"]` **`11.11`**
  （1 过线 / 9 次过线判定）。**实测**：306 份 `scorecard.json` 的 `funnel.stage_one_yield_pct`
  **306/306 全是数字、294 份是 `0.0`**（真实上界只到 1.39%），`gate_survival_pct` **306/306
  是 `0.0`**、`unique_train_evaluated == 1` 的 **84 份**（`max(1, 0)` 指纹）；抽 60 个 run 活算：
  落盘 **60/60 是 `0.0`**，而规范阶段率 **6/60 非零**（50.0 / 22.22 / 15.38 / 28.57 / **100.0** /
  50.0）、**22/60** 规范侧是 `None`（一次阶段判定都没发生）却被印成 `0.0`
  ⇒「海选过线率」整列表压在地板上，这是「效果太差」里最刺眼的一格。**处置**：`funnel` 两个率
  改成直接取 `m["funnel"]`（唯一真源）、母体随读数走（`stage_one_pass/fail`、`gate_pass/fail`、
  `stage_two_invocation_pct`、`unique_train_source` ∈ `offline`/`summary`/`absent`）、
  删掉 `max(1, n_eval)` 伪分母、旧口径换名保留（`candidate_store_rate_pct` /
  `candidate_to_production_pct`）、`summary` 三处假兜底（`token_factor_yield ... else 0.0`、
  `valid_attempt_ratio ... else 1.0`、`compute_utilization ... else 0.0`）改 `None`；
  `bench.py` 缺值印 `—`。**读数变化**：落盘「海选过线率」从 0.0~0.5% 变成 10%~100%，
  **不是模型变好，是把分母换回同一母体** ⇒ 跨 2026-12-10 的漏斗表不可同表；存量 306 份不回填
  （阶段计数不在 scorecard 里）；只动报表层 ⇒ §70.62 四窗基线不用重跑。
  **纪律 253**：**「同一个字面键名」不等于「同一个量」**——落库前把该键的**所有生产者**列成表
  （值 / 分子 / 分母 / 计数单位 / 母体怎么取），只要有两张表不同母体就必须给不同名字；
  **纪律 254**：**兜底不许改变可测性**——`max(1, X)` / `or 0` / `else 0.0` / `else 1.0` 四件套
  都会把「没测到」变成「测到了且为零/为好」，兜底只许给 `None` + 「为什么是 None」的来源标签，
  `else 1.0` 是其中唯一朝**好**的方向撒谎的，优先级最高。
  回归 `tests/test_funnel_rate_single_definition.py`（**10 项**）+ 相关 7 个文件共 **154 项**。
- **`summary` 四个「率」：母体为空印 1.0/0.0/0.1，真值 >1 被夹成 1.0（§70.222，缺陷 ML）**：
  MK 的处置清单第 5 条「三处假兜底改 `None`」**只写了文档、代码没动**（纪律 255 的来历）。
  306 份 `scorecard.json`：四个率**没有一份是 `None`**、`compute_utilization` `1.0`×176、
  `token_factor_yield` `0.0`×294、`valid_attempt_ratio` `1.0`×85、`wall_time_minutes` 恰好 `0.1`×33，
  而 `tool_minutes`/`output_k_tokens`/`n_tool_results` 在 `summary` 里 **306/306 缺失** ⇒ 读数无法复核。
  抽 80 run 活算：`compute_utilization` 真值 **42/80 大于 1**（最高 **2.542**，并行工具调用 ⇒ 逐次
  `elapsed_seconds` 累加 > 墙钟跨度）、`wall_minutes==0` **7/80**、`n_tool_results==0` **25/80**、
  `output_k==0` **25/80**。**处置**：`or 0.1` / `else 1.0` / `else 0.0` / `or 0.0` 四处假兜底改 `None`；
  **`compute_utilization` 换名 `tool_time_ratio` 并去掉 `min(1.0, ·)`**（名字带 utilization 就承诺
  `[0,1]`，而这个量构造上可以 >1 —— 纪律 253）；`cache_hit_rate` 的 `or 1` / `max(1, ·)` 两处伪分母
  改成 `input_tokens > 0` 才除；母体随读数落盘（`tool_minutes`/`output_k_tokens`/`n_tool_results`/
  `n_tool_errors`）。读侧三处保留旧键兜底（`_TOOL_TIME_KEYS`）、`benchmark_agent_run.py` 单 run 卡片
  与对比表标签改「工具耗时/墙钟 (>100% = 并行工具调用)」、`backend` 的 `total_cache_hit_rate`
  改 `_weighted_cache_hit_rate`（只对有读数的 run 加权）。存量不回填、跨界不可同表；
  只动报表层 ⇒ §70.62 四窗基线不用重跑。**纪律 255**：**文档里写「已修」必须与代码逐条对撞**
  ——把文档里每个「修前字面量」拿去 grep 代码，命中即文档在撒谎；写「已修」必须同时写
  回归测试文件名 + 项数。回归 `tests/test_summary_rate_mother_population.py`（**8 项**）+
  `tests/test_benchmark_agent_compare.py` 共 **129 项**，全仓 `pytest tests` exit 0。
- **submit 回执的终局裁决不是一等字段，92.2% 的确定性拒收被记成「评估未产出」（§70.223，缺陷 MM）**：
  `tool_results_*.json.gz`（461 文件）里 **193 条** submit dict 回执中，`stage_one_failed` 70 /
  `blind_test_failed` 59 / `offline_orthogonality_blocked` 49 = **178 条（92.2%）** 被存成
  `verdict=eval_error`「评估未产出」（一个「工具坏了」的语义），`failure_code` 落 `eval_failed`；
  记忆库于是 `eval_error 11710` 对 `rejected 86`。**根因链**：`submit.py` 每条拒收同时写
  `error` + `skipped_reason` → `ingestion.py:205` 把 `skipped_reason` 塞进 `error` →
  `schema._classify` 的 `if error:` ⇒ `eval_error` → `_failure_code` 的 `verdict=="eval_error"`
  短路在阶段分支**之前**（那个分支写得很对但**一次没执行过**）。**探针证明不是分叉**：
  `_classify` 与 `_rebuild_conclusion` 对同 193 条 **193/193 一致** ⇒ 两条路径抄的是同一条错规则。
  **后果**：`advisory` 死路查询只收 `rejected/revise_required/weak` ⇒ 这三类最常见的死法永不浮现；
  `VERDICT_WEIGHT` 把 `eval_error` 记 −0.2 vs `rejected` −1.0（负证据压 5 倍）。**处置**：新模块
  `submit_verdict.py`（纯 stdlib）持有**唯一裁决规则**——`derive_submit_verdict` 按「显式 verdict →
  stored/promoted → candidate_stored → review_status → 阶段（`verdict_stage`/`skipped_reason` 前缀/
  `promotion_status`）→ 只有 error ⇒ `eval_error` → 都没有 ⇒ `(None,None)`」；`submit` 变薄壳
  `return finalize_submit_payload(self._submit_impl(...))`，十个退出点一处未改、出口统一加印裁决；
  `_classify` 改读裁决词表、`_rebuild_conclusion` 变一行委托（重复分类器删除）、`_failure_code`
  阶段判定**挪到 `eval_error` 短路之前**；读侧四面全接：`loop.submit_record` 三键、`run_metrics`
  的 `last_submit`、`extended_metrics` 的 submit 行（本就 `res.get("verdict")`，修前 0/659 有值）、
  前端 `SUBMIT_STAGE_LABELS` + `AgentThread.vue` 三方法（删掉把「没出结论」说成「处理中」的字样）。
  **三态**：`{}` / `{"ok":True}` ⇒ `(None,None)`；无阶段只有 error 的 **138 条**跳步错误仍
  `eval_error`（回归锁住）。**行为边界 2026-12-11**：`verdict` / `failure_code` 分布跨此不可同表；
  存量不回填。只动写侧回执 + 报表读侧 ⇒ §70.62 四窗基线不用重跑。
  **纪律 256**：**「故障」与「有结论的拒收」不许共用一个词**——拒收路径同时写 `error` 与结论字段时，
  读侧必须先问「有没有结论」再问「有没有 error」。**纪律 257**：**裁决由写侧落盘、只算一次**——
  「两条读路径结论一致」**不是**正确性证据，只能证明它们抄的是同一份规则；本次正是 193/193 一致且
  全错。**纪律 258**：**重复实现要删掉、不要对齐**——逐行相同时「保持一致」的成本随每次改规则翻倍，
  删除后写成一行委托并在回归里锁「两者恒等」。
  回归 `tests/test_submit_verdict.py`（**50 项**）+ 相关 3 文件共 **102 项**，全仓 `pytest tests` exit 0。
- **bench 对比的「相对容差」不是对称的：零基线把「变了」读成「没变」（§70.224，缺陷 MN）**：
  `compare.py::compare_scorecards` 旧写法 `rel_delta = delta/abs(base) if abs(base)>1e-6 else 0.0`
  同时坏两件事——①**零基线强制成 0.0** ⇒ `abs(0)<=0.10` 恒真 ⇒ 判定恒「无变化」，
  「从 0 涨到 0.6」这种最大变化被印成没变且计数一次不加；②**分母只取 `|base|`** ⇒ 判定不满足
  反对称，同一对值换个顺序结论就翻（`0.174→0.0` 判改善、`0.0→0.174` 判无变化）。
  306 份 `scorecard.json` / 46,665 对 / 547,341 可比格实测：零基线被吞 **64,729 格 = 11.83%**、
  反对称违例 **117,330 格 = 21.44%**，总评迁移 **11,421 对 = 24.47%**（`REGRESSED→MOSTLY_IMPROVED`
  5,307 最多 ⇒ 旧实现**同时**伪造「变好」和「没变」）。被吞最多的是探索广度类
  （`dup_dead_end_rate` 8,372、六个覆盖率/熵各 7,879）——它们恰好最容易从 0 起步。
  **处置**：分母改 **`max(|base|,|curr|)`**（`_REL_BAND_EPS=1e-9` 只挡「两侧同在零尺度」），
  `rel_delta` 值域变 `[-1,1]`；`is_pp` 栏的绝对百分点带、`relative_tolerance=0.10`、
  `abs_tol_pp=1.5` **一字未改**（这不是调阈值）。**「零基线改走绝对带」的混合规则照样不对称**
  （`0→0.05` 判无变化、反向 −100% 判变化），必须用 (a,b) 的对称函数。代价写明：零基线附近
  相对带必然灵敏（`0→0.001` 也算 100%），压噪声只能换量纲、不能给分母塞 0。
  `trend.py` 的 Δ 用绝对阈值 `1e-4`（天然对称，不动）；`scripts/benchmark_agent_run.py --compare`
  方向判定全委托 `compare_scorecards` ⇒ 自动跟着修好。**行为边界 2026-12-11**：此前的
  「改进/退步计数」「总评」两列不可与新读数同表、历史报告文本不会自动更新；只动报表层
  ⇒ §70.62 四窗基线不用重跑。**纪律 259**：**容差带必须几何对称**——`f(a,b)` 与 `f(b,a)` 必须
  互为镜像，把反对称性写成值网格上的回归不变量比写一堆单点阈值用例更有分辨力（本次单点用例
  全绿，是这一条把它揪出来的）。**纪律 260**：**分母不许被兜底替换**——`… else 0.0` 用 0 顶替
  一个未定义的比率＝把「无定义」印成「零变化」（纪律 254 同族）。
  回归 `tests/test_bench_compare_band_symmetry.py`（**17 项**）+ 相关 3 文件共 **123 项**。
- **容差带的量纲配错了：0~1 的「率」套上 1.5 个百分点的带，两栏永远「无变化」（§70.225，缺陷 MO）**：
  `METRIC_SPECS` 把 `prediction_coverage`（`preds_count/total_evals`）与 `ablation_coverage`
  （`covered/required`）标成 `is_pp: True`，而两者的值域是 `[0,1]` ⇒ 绝对百分点带
  `abs_tol_pp=1.5` **比整条值域（1.0）还宽** ⇒ `|Δ| <= 1.5` 恒真 ⇒ 这两栏**结构上不可能**
  被判成变化，`det: True` 形同虚设。实测 263 份 scorecard：每键 34,191 个可比格里 `|Δ|>1.5`
  的 **0 个**；`prediction_coverage` 262 份有值（84 份 `0.0`、88 份 `1.0`），34,191 格里
  **15,045 对（44.0%）两 run 差一半以上全部判 `[=]`**；`ablation_coverage` 全语料只有 `0/1`
  两个取值 ⇒ 261 对 `|Δ|=1.0` 全判 `[=]`。口径可比的 1,532 对里 `prediction_coverage`
  有差异的 **1,037 格 1,037 格全 `[=]`**、`ablation_coverage` 9/9 同样；单点复现
  `0.0 → 1.0` 判 `[=]` 而同一行 `rel_delta=1.0`（报表印「`0 -> 1` / `+1` / `[=]`」）。
  **处置**：这两个键 `is_pp: True → False`（走对称相对带 10%），
  `relative_tolerance` / `abs_tol_pp` / `_REL_BAND_EPS` **一字未改**——这不是调阈值，是把量纲
  换回该量自己的；`stage_one_yield_pct` / `gate_survival_pct` 是真百分点（0~100），`is_pp`
  保持 True。修后全对集合里开始计数的格 `prediction_coverage` **15,129** /
  `ablation_coverage` **261**，1,532 对可比对里逐格改判 **521 格（34.0%）**，但**总评在这批
  语料上迁移 0 对**——本缺陷修的是逐栏读数，不是总评分布（别过度声明）。
  **行为边界 2026-12-11**：此前这两栏的判定列、以及计数/总评里由它们贡献的票不可与新读数同表；
  只动报表层 ⇒ §70.62 四窗基线不用重跑。**纪律 261**：**容差带的量纲必须与量的值域匹配**——
  带宽不得 ≥ 值域宽，否则该栏结构上不可能被判成变化（1.5 vs 1.0）。**纪律 262**：
  **`det: True` 的栏必须真能被判定**——给每个可判定栏配一条「满幅变化（`0 ↔ 1`）能被计数吗」
  的最小用例；普查时「0 格被判成变化」不等于「数据没差异」（本次 15,045 对差一半以上）。
  **同族已处置**（写侧假分母，见下一条 §70.226）。
  复现 `testtmp/mo4_probe.py` / `mo5_probe.py` / `mo6_probe.py`；
  回归 `tests/test_bench_rate_metric_band_domain.py`（**17 项**）+ 相关 2 文件共 **103 项**。
- **一次评估都没发生的 run 也在报「100% 重复」：写侧用 `max(1, 母体)` 造分母（§70.226，缺陷 MP）**：
  `extended_metrics` 的 `total_evals = max(1, len(eval_attempts))`、`struct_variety` 的
  `max(1, unique_expr_count)`、`fam_conc` 的 `else 0.0`，加上 `rep_attempt = 1.0 - eff_novelty`
  继承出来的假 0 ⇒ **空母体也算得出率**。263 份 scorecard 里 **84 份（31.9%）`n_eval==0`**
  （`n_eval==1` 是 0 份 ⇒ 分词边界干净），这 84 份**六栏全部印假值**（逐列 84/84）：
  `effective_novelty_rate 0.0` / **`repeat_attempt_rate 1.0`** / `structure_variety 0.0` /
  `prediction_coverage 0.0` / `no_interaction_rate 0.0` / `family_concentration 0.0`。
  最贵的是第二栏：它是 `det: True` **且** `higher_is_better: False` ⇒ 凭空出现的 `1.0` 直接
  投一票「退步」并把总评推向 `REGRESSED`——**「这个 run 什么都没干」被读成「它退步了」**。
  六列的众数就是假行（`0`×84 / `1`×84）⇒ 去掉假行才第一次看见真实分布。
  **处置**：分母回到 `len(eval_attempts)`；局部 `_rate(num, den)`（`den` 为 0 ⇒ `None`）统一
  六处除法；`rep_attempt` 只在 `eff_novelty is not None` 时算；母体随读数走
  （`exploration.eval_attempts_n / unique_expr_n / fingerprint_n`、
  `process.prediction_checked_n / prediction_eval_n`）；读侧两处假零一并改
  （`ledger.py` 的 `, 0.0` 默认、`scripts/bench.py` 的 `or 0.0`）。**母体非空时六栏取值一字未改**。
  读侧 `is not None` 过滤只挡住新记录、**挡不住存量 84 份落盘假零**（原写「中位数不再被
  假 0 拉低」是错的，纪律 255 命中 ⇒ 由 §70.228 处置；前端 `MetricsPanel.vue` 三处
  `!= null ? … : '-'`、`trend.py` Δ 两侧有值才算，这两处不受影响）
  ⇒ 存量 306 份不回填、行为边界 2026-12-11 跨界不可同表；
  只动报表层 ⇒ §70.62 四窗基线不用重跑。**纪律 263**：**分母为 0 是有信息的状态，不是待填的
  坑**——`max(1, 分母)` / `if 分母 else 0.0` 出现就地改 `None` + 母体计数；**纪律 264**：
  **修「假零」必须同时清点它的读侧兄弟**——写侧给 `None` 之后，读侧 `or 0.0` 会把它变回 0，
  等于把假零挪个位置（纪律 248）。复现 `testtmp/mp1_probe.py`；
  回归 `tests/test_bench_fake_denominator_mother_population.py`（**15 项**）+ 相关 8 文件共 **211 项**。
- **台账是 CSV：`bench ls` 把每一行都印成缺值（§70.227，缺陷 MQ）**：`load_ledger()` 走
  `csv.DictReader` ⇒ **每个单元格都是 `str`**（`"0.9577"`、`"0.0"`、空串＝缺值），而 `cmd_ls`
  两列守卫写的是 `isinstance(v, (int, float))` ⇒ 数值串全落 `else "—"` ⇒ 真实台账
  `artifacts/alphaagent/bench/ledger.csv` **8/8 行两列全印 `—`**（探针
  `testtmp/mp2_ledger_probe.py` 驱动同一个 `cmd_ls`），读起来像「每个 run 都一次没测过」。
  同一处还给 §70.221（MK）加的 `stage_one_yield_pct` 守卫判了死刑：**从落地那天起恒印 `—`**
  （纪律 255 的又一次命中）。**处置**：模块级 `_cell_num(v)`（`None`/bool ⇒ `None`、数值直转、
  字符串 `strip()` 后试 `float()`、空串与非数值串 ⇒ `None`），两处改走它，`--csv` 分支原样透传。
  **纪律 265**：**序列化边界会改类型，缺值守卫必须按值判**——`isinstance(v,(int,float))` 在
  CSV/JSON/HTTP 边界上是「永远缺值」，`or 0.0` 是「永远有值」，方向相反、同属假读数；
  清点口径：凡 `load_*` 返回 `dict[str,str]` 的地方逐个看守卫写的是类型还是值。
  回归 `tests/test_bench_ledger_cell_parse.py`（**12 项**）。
- **面板六格聚合把「一次都没测」平均成了「测出来是零」（§70.228，缺陷 MR）**：§70.226 只改了
  写侧，`metrics_overview` 读的是**落盘 scorecard**，历史那 84 份空母体假零还在文件里，
  而取样是手写推导 `if r["v4"][块][键] is not None`——假零是**合法的浮点数**，一个都挡不住。
  263 份 `schema_version==4` 按两种口径对撞：`mean_prediction_coverage` **0.6724 → 0.9897**
  （面板写「预测覆盖率 67%」，真值 99%）、`median_family_coverage` 18 → **24**、
  `median_facet_coverage` 9 → **11**、`median_effective_novelty_rate` 0.9187 → **0.9434**、
  `mean_unsubmitted_passing_rate` 0.0035 → **0.0052**；被剔除的 84 份**六个键全是 `0.0`**。
  **处置**：新增 `_v4_series(rows, 块, 键) -> (样本, 跳过数, 缺键数)`——`n_eval <= 0`（含缺失/
  `None`）先剔除，`bool`/非数值/缺键计 `n_absent`，六格全走它；新增
  `v4_aggregates.samples`（每格 `n_used` / `n_skipped_no_eval` / `n_absent`），键名一个没改、
  前端无需重建。**母体判据用 `n_eval` 而不是 §70.226 新加的 `eval_attempts_n`**——后者历史
  scorecard **263/263 不存在**，拿它当判据历史全部会被算成「有母体」；同批验证
  `unique_train_evaluated == 1` 的 12 份抽样 `n_eval` 全 0、`>1` 的 12 份全为正（最高 1627）。
  **未处置**：`trend.py` 的逐 run Δ 手里没有 `n_eval`，假零那侧照样参与 ⇒ 读跨 2026-12-11
  的趋势差值要留这个口子；前端不显示 `samples`；存量不回填。**纪律 266**：**跨 run 聚合必须
  先按母体筛样本、再算中位/均值**——`is not None` 只回答「这个键有没有值」，不回答「这个值
  该不该被平均」；写侧改 `None` 不会追溯修好历史假零（纪律 264 的第二次命中：假零有写侧与
  读侧两个家）。只动读侧聚合 ⇒ §70.62 四窗基线不用重跑。复现 `testtmp/mr6b_panel_agg_caliber.py`
  / `mr7_n_eval_vs_ute.py`；回归 `tests/test_backend_v4_aggregate_mother_population.py`（**8 项**）。
- **趋势表的 Δ 判定带是死的，而且是「这条读数算不算变了」的第二份判据（§70.230，缺陷 MT）**：
  `trend.get_metric_trend` 修前是 `delta = round(curr-prev, 4)` 再判 `abs(delta) < 1e-4`
  ⇒ `round` 之后 `|Δ|` 只能是 `0` 或 `≥1e-4`，**那条带结构上一次也没生效过**
  （`0.5 → 0.5001` 直接印 `[+]`）；同时它是对比表判据的第二份实现（纪律 239）——
  对比表按对称相对 10% 判、趋势表按绝对 `1e-4` 判 ⇒ 同一对读数两张表给相反答案：
  263 份 scorecard 里 `effective_novelty_rate` 的 177 个相邻 Δ 有 **160** 个改判、
  `operator_entropy` 152、`prediction_coverage` 128、`structure_variety` 113。
  **处置**：`compare.py` 新增公开 `classify_delta(spec, base_v, curr_v, *, rel_tol, abs_tol_pp)`
  作为**唯一实现**（返回 `{"verdict","delta","rel_delta","in_band"}`，**先用原始差值判带、
  再四舍五入用于显示**，任一侧缺值 ⇒ `verdict="-"`/`in_band=None`），`compare_scorecards`
  与 `trend.get_metric_trend` 都改成调它；趋势表删掉 `higher_good` 局部变量、
  表尾印出它用的带（`对称相对 10%` / `1.5 个百分点`）并写明「带内印 `[=]`（≠ 数值相同）」。
  **带宽与定义一字未改**（10%/1.5pp 是 §70.224/§70.225 定的，这不是调阈值）；
  全指标相邻 Δ 判定分布 `[=]` 2,073 → **3,054**、改判 **981 格（19.3%）**，两个方向都有
  （多数是把 0.01%~9% 抖动收回 `[=]`，少数是把小于显示精度的真实变化救出来）。
  **接受的一个后果**：整数计数（`family_coverage 16→15`，rel −6.25%）现在也落 `[=]`
  ——与对比表早就一致，原始 Δ 仍印在列里；要改灵敏度属于改口径，需单独 A/B。
  **订正 §70.224 的一句**：那里写「`trend.py` 的 Δ 用绝对阈值 `1e-4`（天然对称，不动）」
  只论证了**对称性**（纪律 259 那一维），漏了「带是死的」（262 那一维）与「第二份判据」
  （239 那一维）——同一份判据的三个维度要分别验。**行为边界 2026-12-11**：趋势表判定列
  跨此不可同表（对比表判定逻辑本身没变）；趋势表手里没有 `n_eval` 字段，但读值走
  `_extract_metric` 的母体闸门 `_mother_blocks` ⇒ §70.228 那 84 份假零**在读侧已被拦下**
  （实测空母体 run 在 12 个 `EVAL_SCOPED_METRICS` 上读出 0 格、`verdict` 全 `-`、Δ 跨过它们
  与「上一条有值」比）。
  只动读侧报表层 ⇒ §70.62 四窗基线不用重跑。**纪律 268**：**「先判带、再舍入」是顺序纪律**
  ——判据不许建在显示精度上，凡「舍入 + 阈值」相邻出现就要问「阈值是否大于舍入步长」；
  **纪律 269**：收敛重复判据时**必须让两个出口都调同一个函数并在回归里锁「两边恒等」**
  （端到端用例，不只是源码级防腐）。复现 `testtmp/mt1_probe_trend_band.py` /
  `mt2_probe_postfix.py`；回归 `tests/test_bench_trend_delta_band.py`（**26 项**）。
- **消融汇总表把「没测到」印成 0，还让整只 arm 从大表里静默消失（§70.231，缺陷 MU）**：
  两个消融脚本（`run_ablation_study.py` / `run_memory_ablation.py`）的
  `generate_ablation_summary` 是**两份各抄一遍**的 `scorecard.json` → 大表读侧，都写成
  `.get(k, 0)` / `or 0.0` / `round(cg.get("dup_dead_end_rate", 0) * 100, 1)` 外加
  `except Exception: continue`。`.get` 的默认值**只在键不存在时生效**，而写侧
  （§70.221/§70.222/§70.226）之后「键在、值 `None`」是常态 ⇒ `f"{None:.2f}/m"` 与
  `None * 100` 抛 `TypeError`，被 `except` 吞掉 ⇒ **整只 arm 从大表消失**（记忆层那份在
  循环里直接格式化，整张表崩）；`confirmed_ratio_pct or 0.0` 再把「空母体」印成 `0.0%`。
  真语料 19 份 scorecard（MK/MP 之前落盘）实测：**丢 arm 0 份**（今天只兑现 1 行假
  `0.0%`）——但写侧已经会给 `None`，「等下一批新 run 就复发」，按纪律 255 反向处理：
  **没现形不等于没坏**。**处置**：新增 `bench/cells.py`（`cell_num` / `cell_text` /
  `cell_pct`，缺值印 `—`）作为唯一真源，`scripts/bench.py::_cell_num` 改成它的别名
  （MQ 那把尺从此只有一份）；`run_ablation_study._arm_record` **取值不兜底**、聚合前
  `pd.to_numeric(errors="coerce")`（缺值 → NaN，mean 按「有读数那几份」算），
  `run_memory_ablation` 改为复用 `_arm_record`；坏文件打 `[跳过] <arm>: …` 到 stderr，
  不再静默丢行。**行为边界 2026-12-11**：两张消融表的缺值字形与 CSV 空格跨此不可同表
  （有值时逐位不变）。只动读侧 ⇒ §70.62 基线不用重跑。**纪律 270**：`.get(k, 默认)`
  **不是缺值守卫**，它只在键不存在时生效；凡 `.get(k, 0)` 与格式化相邻就要问「值可能是
  `None` 吗」；**纪律 271**：`except Exception: continue` 会把读侧崩溃翻译成
  「数据不存在」——报表循环的兜底必须留**可见痕迹**（跳过谁、为什么）。
  复现 `testtmp/mu1_probe_ablation_readside.py`；回归 `tests/test_ablation_summary_cells.py`
  （**17 项**）。
- **`bench score` 的单 run 报告把「没测到」的指标整行删掉（§70.232，缺陷 MV）**：
  `format_one_page_report(sc, base_sc=None)` 的单 run 分支写成
  `if val is not None: lines.append(...)` ⇒ **渲染层用「有没有值」决定「要不要有这一行」**，
  27 个注册指标里读者只能看见一部分，缺失没有任何痕迹（纪律 218）。同一函数的**对比分支**
  早就印 `N/A` ⇒ 同一件事两套渲染（纪律 239 的渲染版）。真语料 263 份 `schema_version==4`
  逐份真跑：修前印 **23 / 10 / 25** 栏（中位/最小/最大），**空母体的 84 份恒定只印 12 栏**
  （`_extract_metric` 母体闸门读成 `None`，渲染层再删行）；修后 **263/263 份都是 27 栏**，
  合计新露出 **1,987 格**。四栏恒缺里 `tool_error_rate` 是真缺（写侧无生产者，§70.218/MH），
  另三栏属「不是缺陷的空栏」（纪律 221）——但**不印 = 读者不知道这一栏存在**。
  **处置**：单 run 分支先取 `run_eval_mother`（与趋势表同一把尺，不另写一份），
  **遍历全部 `METRIC_SPECS`**，缺值分两态渲染：评估派生栏且 `mother_n == 0` ⇒
  `N/A（母体为空，来源 <src>）`（纪律 251），其余 ⇒ `N/A（未测）`；表尾印
  `注: N/27 栏没测到（逐栏标在上面的 N/A）；缺值不是零，不进任何均值与计数。`
  有读数的栏格式/数值一字未改（`0.0` 照常印 `0`）。**行为边界 2026-12-11**：`bench score`
  输出跨此不可逐字节比较（每份多出 4~15 行 `N/A`，有读数的行逐字节相同）；存量不回填；
  只动渲染层 ⇒ §70.62 四窗基线不用重跑。**纪律 272**：**「没测到」必须在版面上占一格**
  ——渲染层不许用 `if val is not None` 决定**要不要有这一行**，只许决定**这一行印什么**；
  登记表注册 N 个指标，单 run 报告就必须有 N 行（纪律 246 的读侧对应项）。**纪律 273**：
  **同一个函数里的两个分支不许对同一件事有两套渲染**——判据分叉给出相反结论，渲染分叉
  只让**一部分读者**看得见缺失。复现 `testtmp/mv6_probe_before_after.py`；
  回归 `tests/test_bench_score_unmeasured_visible.py`（**14 项**）。
- **同一个 IC 有三份读法，其中两份把「没测到」写成 `0.0`（§70.233，缺陷 MW）**：
  `bench/extended_metrics.py` 读 IC 是 `summ = summary or metrics` + `abs(... or 0.0)`，**不展开**
  `metrics.cross_sectional_core`；`factor_reviewer._precheck_summary` 展开 core 且缺值给 `None`
  （§70.217 修对的那份）；`tools/_dispatch.py` 5 处是 `core or summary`（**优先级相反**）。
  真语料 185 run / 41,256 条评估行：缺 `ic` **1,139 条（2.76%）**，其中 **342 条只是藏在
  `metrics.cross_sectional_core`**（海选轻筛 profile 只跑那一个 metric plugin ⇒ 顶层没有 `ic` 键），
  真缺 797；`mean_abs_ic` 在 **151/185 个 run** 被压低，放大中位 **1.023**、最高 **1.276**
  （最差 `4050b3b028dd` 0.0267→0.0340）；`max_abs_ic` 是滚动最大值 ⇒ 中位不变，但 245 份 run 里
  **60 份曲线首段印 `0.0`**。「假零污染 `saturation_turn`」**实测 0/245 改变** ⇒ 只记通道、
  不作声明（猜想也要过探针）。
  **处置**：新模块 `alphaagent/factor/mining/eval_evidence.py`（纯 stdlib）持有唯一视图——
  `eval_metric_view(payload)`（`summary` → 为空才 `metrics`，含 `cross_sectional_core` 就展开、
  顶层键优先）与 `eval_metric_num(payload, key)`（`None`/`bool`/非数值串 ⇒ `None`）；
  `_precheck_summary` 改成一行委托（删副本，纪律 258）；`extended_metrics` 五处收口
  （IC 读侧、`curr_max_ic: float|None`、curve 缺值 `None`、`saturation_turn` 判空、
  `_turn_stats` 只除已测份数 + `n_ic_measured`）并新增 `dynamics.ic_measured_n`；
  前端 `MetricsPanel.vue::getMetricVal` 两支先判 `== null` 再 `Number()`（`Number(null) === 0`
  会把 `None` 印回假零）。`_dispatch` 那 5 处**未收口**：优先级不可观测（57,489 行里
  `summary.ic` 与 core 同时存在 **0** 条）、缺值走 `log_step` 有痕，不属假零族。
  **行为边界 2026-12-11**：只动读侧 ⇒ §70.62 四窗基线不用重跑；存量 `mean_abs_ic` 是修前
  假零均值、不回填 ⇒ 该列跨此不可同表。**纪律 274**：同一个量的视图只许一份实现——写在 N 处
  就必有 N-1 处带私货（本次是 `or 0.0`，它把「藏起来了」和「没测到」一起判成零）；
  **纪律 275**：**「藏在子块里」不是「不存在」**，缺值判定必须在展开 schema 之后做。
  复现 `testtmp/mw1_probe_ic_reader.py` / `mw2_probe_precedence.py` / `mw3_probe_saturation.py`；
  回归 `tests/test_eval_metric_evidence_view.py`（**16 项**）。
- **加口径旋钮 / 动引擎调用点前**：`tests/test_caliber_knob_matrix.py` 定义了 27 个旋钮的
  **矩阵单点**（`KNOBS`）并扫全部 6 条引擎调用点（§70.187）。新增开关时在 `KNOBS` 加一行，
  漏传立刻红；别再为「这一个旋钮」单独写守卫（FB/FC/GG/KN 已经各写了一份，正是覆盖不全的原因）。
- **写「缓存会不会命中」这类判据前（§70.188，缺陷 KQ）**：必须与 loader 同尺——
  `scripts/promote_candidates.py::_funda_cache_would_hit` 是参考实现：单份缓存包含**两端**、
  起点同自然月容忍、右端 `_CACHE_MAX_STALE_DAYS`（3 天）容忍、区间取**实际**覆盖
  （`cnequity._cache_actual_range`）而不是 meta 声明值、`board_filter` 必须一致、无缓存失败关闭；
  请求区间取 `ctx.coverage_range()`（train ∪ val ∪ test），**别只用 `train_start`**——
  右端由 `resolved_test_end()` 每天在动。回归 `tests/test_promote_funda_cache_gate.py`。
- **动「建仓方向」前（§70.189，缺陷 KR）**：方向是**裁决输入**，不能拿被裁决窗口自己的数据挑。
  真源是 `submit.py::_gate_direction(metrics_train, metrics)`——优先 `metrics_train["ic"]`
  （train 符号，来源 `train_ic`），train 缺或非有限值才回落合并窗口并标 `pooled_ic`，
  两边都没有才 `default_positive`；`nan/inf/字符串` **不当 0.0**。来源随读数走：
  `ruler_extra["direction_source"]`（val / test 各一份）+ `log_step` 的 `direction_source`。
  研究口径 `plugins.topn_portfolio` 拿不到 train 窗口 ⇒ 标 `in_sample_ic` 并回传 `direction_ic`，
  调用方可传 `params["direction"]` 显式覆盖（标 `override`）；**改它的默认值要单独 A/B**。
  回归 `tests/test_gate_direction_source.py` / `tests/test_topn_portfolio_direction.py`。
- **读十分位口径的「年化超额」前（§70.190，缺陷 KS）**：`quantile_portfolio_metrics`
  `direction=None` 时用**被评估窗口自己**的全样本 RankIC 符号挑方向 ⇒ `top_group_*` 实际是
  `max(Q10,Q1)`、`long_side` 随之变。存量 1,755 条带 `rank_ic`+年化超额的记录里
  **467 条（26.6%）站在反向那一边**（均值 +7.10% vs +15.03%），而 `direction` / `*_source`
  落库 **0 条** ⇒ 那 26.6% 事后不可识别。现在三个键随读数返回并落库：
  `direction_source`（`in_sample_ic` / `override`）、`direction_ric`、`direction_ric_days`，
  全部 6 个返回分支都带；`_flatten_backtest_metrics` 搬到
  `excess_annual_quantile_direction_*`，且**只当**规范键来自 `quantile_top_group` 时才写
  `annualized_excess_return_direction_source`（纪律 89）。**默认值一字未改**
  （改它=改口径，要单独 A/B）；需要诚实样本外方向请传 `direction=sign(train 段 RankIC)`
  （与 KR 同一把尺，标 `override`）。**新增指标键要过两道门**——`_flatten` 造键 +
  `_compact_metrics` 白名单（浮点白名单 / 字符串透传），只改前者则「代码绿、库里 0 条」。
  回归 `tests/test_quantile_direction_source.py`（12 项）。
- **读「毛值十分组多头超额」（`long_group`）前（§70.191，缺陷 KT）**：这是
  `EXCESS_CALIBERS` 里第 4 个年化超额来源，`ingest.compute_ingest_metrics` 给
  `long_group_annual_excess_return` 定方向用的是**被评估窗口自己的 Pearson IC**
  （`IngestPolicy` 的 eval 窗口 = `train_start ~ val_end`，ingest 看不到 val 起点）
  ⇒ 与 KR/KS 同族，但连来源标签都没有：存量 861 条记录里方向键 **0 条**。
  现在三键随读数返回并落库（`long_group_annual_excess_direction` /
  `_direction_source` / `_direction_ic`），来源 ∈ `in_sample_ic`（默认）/
  `override`（调用方显式传，可自定名如 `train_ic`，`_ic` 留空）/ `ic_unavailable`
  （窗口 IC 非有限，沿用历史的 `-1`）。**默认读数一字未改**；有 `metrics_train` 的
  链路应传 `direction=sign(train IC)`（改那条调用链要单独 A/B）。
  `_flatten` 块⑥只在规范键来自 `long_group` 时才写
  `annualized_excess_return_direction_source`。**纪律 196**：带方向的量按
  `EXCESS_CALIBERS`/`RETURN_CALIBERS` **登记表逐行清点**，别按缺陷记忆清点。
  回归 `tests/test_long_group_direction_source.py`（6 项）。
- **方向标签「落库了但读侧一个字不显示」（§70.192，缺陷 KU）**：KR/KS/KT 三处把方向来源都写成
  落库键了，**读侧三层一个都没接**——`_flatten` 只给十分位/毛值十分组写过规范键
  （**优先级最高的 `engine_gate` / `topn_portfolio` 从来没写过**，它们的方向在
  `engine_gate_ruler` 与嵌套 dict 里）、`_portfolio_view` 的 `caliber` 表 6 个浮点字段里
  没有方向、前端连 `direction` 概念都没有（CSV 只有「超额年化/口径」）。⇒ 页面上
  「超额 +12%」是 Q10 多头还是 Q1 反向、是样本内挑的还是 train 段定的，一律看不出来。
  **处置**：`memory/constants.py` 新增 `DIRECTION_CALIBERS`（4 元组，行序 = `EXCESS_CALIBERS`
  行序，键是**点号路径**）+ `CANONICAL_DIRECTION_SOURCE_KEY` / `CANONICAL_DIRECTION_IC_KEY`；
  `_flatten` 新增 `_dig_path` + 块 ⑥b 按**登记表逐行**取值（缺键留空、`setdefault` 不抢已写值、
  中间层非 dict 不抛）；`_portfolio_view` 新增 `_portfolio_caliber_directions` + `caliber` 的
  `annualized_excess_return_direction_source/_direction_ic`（跟**超额选中的那个来源**走，
  纪律 91）+ `portfolio_directions`（各档方向各自留档）；前端 `metricDirection` + 因子库/研究总结
  两枚绿色标签 + CSV「超额方向」列（**缺键返回 `null`，旧记录不显示、不猜**）。
  **默认值一字未改**（`in_sample_ic` 仍是各档默认）⇒ §70.62 四窗基线不用重跑；存量 861 条仍
  不可回填（窗口 IC 没落库）。**纪律 198**：「写进库」≠「能被读到」——新增落库键必须点名读侧的
  三个消费面（DB 扁平键 / API 视图字段 / 前端与导出列）并逐个 grep 到命中，**只一处命中 = 半交付**。
  回归 `tests/test_portfolio_direction_view.py`（9 项）。
- **「绝对年化」那一列同样是方向调整量，方向标签一个字都没有（§70.193，缺陷 KV）**：KU 只接了
  超额那一列，紧挨着的 `annualized_return` 仍只有口径标签。而 `RETURN_CALIBERS` 三档拿的都是
  「**选中的那一侧**」收益 ⇒ `direction=-1` 时「组合年化 +30%」说的是最低分组/Q1。库内实测：
  带 `annualized_return` 的 **1,817** 条里 **1,755** 条有 `rank_ic`，其中 **467 条（25.7%）为负**
  ＝读数属反向侧，而带方向键的 **0 条**。**处置**：`constants.py` 新增
  `RETURN_DIRECTION_SOURCE_KEY` / `RETURN_DIRECTION_IC_KEY`；`_flatten` 块⑥b 从「只处理超额」
  改成**两列同一个循环**（按 `DIRECTION_CALIBERS` 登记表，两列**各跟自己的胜出来源**走，
  纪律 89/91）；`_compact_metrics` 两道门同时补；`_portfolio_view` 加年化侧镜像解析并进 `caliber`；
  前端因子库/研究总结各加年化方向标签、CSV 补「组合年化方向」「年化收益方向」两列（顺手把 KU
  漏掉的研究总结「年化超额方向」补上）。**顺带修 KU 的一个哑弹**：KU 兜底读的是 `annotated`
  （只含登记表键的新 dict）⇒ 库里**扁平形状**的方向键永远取不到（真实记录 400 条实测 0 命中），
  现改读 `metrics` + `_flat_text`。**默认值一字未改**（`in_sample_ic` 仍是各档默认）
  ⇒ §70.62 基线不用重跑；存量不可回填。**纪律 199**：同一个量的「另一列」不会自己继承标签——
  补任何方向/口径标签前先数「有几张登记表共用同一批来源路径」（`EXCESS_CALIBERS` 与
  `RETURN_CALIBERS` 是两张），有两张就必须循环两列。
  回归 `tests/test_portfolio_direction_view.py`（9 → **15 项**）。
- **优先级最高的那一档「从来没被读到过」：引擎腿的键名没人生产（§70.194，缺陷 KW）**：
  `_flatten_backtest_metrics` 取引擎腿找的是 `profile_metrics["engine_backtest"]`，而**全仓没有
  这个键的生产者**——提交路径写的是 `metrics["engine_gate"]`（`submit._eg_metrics_patch` /
  `enriched_metrics["engine_gate"]`），`engine_backtest` 只作为 **payload 顶层**存在，而
  `ingestion` 交进去的是 `result["metrics"]` ⇒ `eb_m` 恒空。后果：`excess_annual_engine_gate` /
  `annualized_return_engine_gate` **永远缺**（库内 68,584 条实测 `*_engine_gate` 扁平键 **0 条**、
  嵌套 `engine_gate` **0 条**），`EXCESS_CALIBERS`/`RETURN_CALIBERS` 第一优先级形同虚设，规范键
  只能落到 topn/quantile；且修前 `excess_annual_engine_gate` 还拿**门禁之前**的 `flat["excess_annual"]`
  顶包却挂 `engine_gate` 标签（纪律 89；该扁平键实测 **0 条**，删掉零覆盖损失）。
  **`③` 派生块第三处不一致**：`sharpe`/`max_drawdown` 有引擎腿、夹在中间的 `excess_sharpe` 没有，
  且三列**全无来源标签**（库内 1,808/1,805/1,817 条、带标签 0 条）。**处置**：引擎腿按
  `("engine_gate","engine_backtest")` 解析（`profile_metrics` 与 `metrics` 两处都试，旧形状兼容）；
  `excess_annual_engine_gate` 只认引擎腿；新增 `_pick_labelled`，四列（`sharpe`/`excess_sharpe`/
  `max_drawdown`/`daily_overlap`）改成「腿+标签」清点、`excess_sharpe` 补引擎腿、
  `_compact_metrics` 字符串门补四个 `*_source`。**挑选顺序与任何默认值一字未改**（纪律 90）
  ⇒ §70.62 基线不用重跑，存量不可回填；**唯一行为变化**是未来记录的规范键会按登记表落到
  `engine_gate`（这才是 DH 写下的意图）。**纪律 200**：登记表的第一行必须有「键名—生产者—
  落库键—读侧」四段证据链，只有表格顺序等于空头支票（这次三条死行被单测夹具照抄
  `_flatten` 的期望形状固化了：夹具用了 7 处并不存在的扁平 `excess_annual` 形状，已一并订正）。
  回归 `tests/test_memory_engine_leg_caliber.py`（15 项）。
  顺带修 **`scripts/gen_defect_index.py` 的状态列**：标题里的「，YYYY-MM-DD 已修」注记此前不进
  「最终状态」，`KQ~KW` 一族全显示 `—`（读起来像未处置）⇒ 新增 `_HDR_STATUS` 兜底（表格状态列
  仍优先），描述里不再重复日期。
- **验收守卫把「已修缺陷」的旧规格固化（§70.195，缺陷 KX）**：`test_backtest_archive_caliber.py::
  test_absent_field_means_unsupported` 拿 `long_short` / `short_n` / `short_cost_rate` / `analyze`
  当「对比端点不支持」的代表，而这四个正是 **KE（§70.180）+ KF（§70.181）修好的东西** ⇒ 该断言从
  修复落地那天起**永远红**，成为全仓唯一一条与任何人无关的失败（假红训练所有人忽略红）。**处置**：
  改成「结构差集 + 白名单」——`BacktestRequest.model_fields − CompareRequest.model_fields` 必须
  **恰好**等于 7 个单策略端点专有字段（`strategy` / alpha 三件套 / 复合策略三件套），并加
  `set(params) == set(CompareRequest.model_fields)` 的归档完备性锁。**纪律 202**：断言「端点不支持 X」
  时 X 不许写字段名，必须写成「两个声明的差集 + 白名单」——手写清单不只**会漏**（纪律 66/100），
  还会**过期**，而过期假红比漏测更贵。回归 `tests/test_backtest_archive_caliber.py`（12 项）。
- **删了私有函数、没删它的验收守卫（§70.196，缺陷 KY）**：`scripts/promote_candidates.py::_funda_cache_floor`
  由 **KQ（§70.188）** 换成 `_funda_cache_would_hit`（闸门必须与 loader 同尺），但
  `tests/test_promote_targeted_replay.py` 里四条 `test_funda_floor_*` 没跟着删 ⇒ 从那次提交起
  **一直是红的**（`AttributeError: has no attribute '_funda_cache_floor'`），是 KX 之后全仓仅剩的
  4 条假红。**处置**：先做「旧断言 → 新守卫」逐条映射（4/4 命中
  `tests/test_promote_funda_cache_gate.py`，新文件另有 6 条旧断言没有的判据），再从测试里删掉
  4 个用例 + 只服务它们的夹具与 `import json`（文件 10 → 6 项）。**纪律 203**：删私有函数 / 改函数名时
  `grep` 要连 `tests/` 一起清点；删除验收守卫前必须先做映射，映射不全只能改不能删——`AttributeError`
  型假红比断言失败更毒（它只说明对象不存在，读报告的人会顺手 skip 掉整条失败线）。
- **存量「组合年换手」既没标签也不进日频列（§70.197，缺陷 KZ）**：GQ（§70.119）把日频旧值
  标成 `annual_turnover_source=legacy_daily` 这件事**只在入库那一刻发生**——此前落库的
  1,817 条 `annual_turnover` 带 source 的 **0 条**（68,584 行库实测）⇒ 研究总结「组合年换手」
  拿到空 source ⇒ **不渲染「日频旧」角标**，`0.33` 被当年值读，weekly 口径差 ≈49 倍
  （真实成本 8.36%/年、单边 46 倍/年）。**回填可判**：GQ 之前唯一写入路径是
  `flat.setdefault("annual_turnover", qp.get("avg_daily_side_turnover"))`（`git show c920ea99`），
  值分布上界 1.7959（`>3` 为 0）也证明「全是日频」。**处置**：`constants.py` 加
  `LEGACY_TURNOVER_BACKFILL_KEY` / `LEGACY_DAILY_TURNOVER_CEILING=20.0`；`backfill.py` 加
  `_ensure_turnover_caliber_backfill`（`store_meta` 守卫，一次性）+ `backfill_turnover_caliber`
  （只加标签与 `daily_side_turnover`，**值一字不改**；超阀跳过不猜；`apply=False` 走**只读连接**，
  免得 `_open()` 顺手触发迁移）；`schema.py::_ensure_schema` 挂上去，**不升 `data_version`**。
  实测 0/0/0 → **1,817/1,817/1,817**、重跑幂等。**边界**：年换手**排序**不受影响也不该改
  （`_RECENT_SORT_EXPRS` 的 CASE 要求 `flag IS NULL`，日频值按设计视为缺值）。
  **纪律 204**：「写侧修复」≠「存量修复」——口径标签只在新写入时打，就必须配一次带守卫标记的
  幂等回填；回填的**前置条件是可判的写入路径**（多条来源就不可反推，只能留空标签，如
  `sharpe` / 收益方向）；安全阀写成「跳过 + 计数」，**错标签比空标签贵**。
  回归 `tests/test_memory_turnover_backfill.py`（7 项）。
- **派生四列「写进库了、页面还是裸数字」（§70.198，缺陷 LA）**：KW 把 `sharpe` / `excess_sharpe` /
  `max_drawdown` / `daily_overlap` 四列改成「腿 + 标签」清点并让 `_compact_metrics` 透传四个
  `*_source`，**读侧只接了一条腿**：`_PV_CALIBER_FIELDS` 没有 `excess_sharpe` 键（十分位组腿叫
  `top_group_excess_sharpe`）、`_PV_BLOCK_FIELDS` 没这个字段 ⇒ 超额夏普拿不到口径来源；
  `caliber` 只搬 sharpe / 回撤 / 换手三项，`daily_overlap` 连键都没有；而 `_derived` 只认**嵌套
  字典**（registry 形状），记忆层**摊平形状**（扁平 `键 + _source`）四格全是 None——库里有值有标签、
  页面是空的（400 条实测：修复前 0 格可读、修复后 1,200 格，标签 0 格＝存量不可回填）。
  **处置**：四档登记表各补 `excess_sharpe`；新增 `_derived_labelled` 做「口径块优先 → 扁平键 +
  其 `_source` 回落」，标签缺就留 None 不猜；`caliber` 补齐 `excess_sharpe` / `daily_overlap`
  的值与来源；研究总结四格加角标 + 悬停、CSV 补四列来源；因子库夏普悬停区分「有值无标签」与
  「没有读数」。**组内腿没有日重叠**（`overlap` 是空元组）⇒ 该格按缺值处理，不借别的来源顶包。
  **默认读数一字未改** ⇒ §70.62 基线不用重跑。**纪律 205**：写侧补标签后必须逐个数**四个消费面**
  （DB 扁平键 / API `caliber` / 前端表格 / 导出列），并分**两种形状**（registry 嵌套 / 记忆层扁平）
  ——「一处命中」看起来像已修，实际是半交付（本次 `excess_sharpe`、`daily_overlap` 是 0/4）。
  回归 `tests/test_derived_caliber_read_faces.py`（9 项）。
- **换手两个量：四张登记表有两张「一张都没接」（§70.199，缺陷 LB）**：GQ（§70.119）把
  `annual_turnover` 拆成年化规范键 + 日频旧键两张表，KZ（§70.197）补了存量标签，LA（§70.198）
  补了派生列——**换手自己仍四缺三**：`_portfolio_view` 的 `caliber` 只有口径块的
  `avg_daily_side_turnover`（库内嵌套 `quantile_portfolio` 换手 **0 条**、
  `annual_turnover_quantile_top_group` **0 条** ⇒ 对 1,817 条存量全空）；记忆层
  `annotate_metric_calibers` 只循环超额 / 年化两张表，**换手两张表一张没接**；因子库
  「日单边换手」只读 `portfolio_by_segment.avg_daily_side_turnover`（库内 **0 条**有值）。
  **风险不是洁癖**：排序（`advisory._RECENT_SORT_EXPRS`）按登记表 COALESCE、显示只读规范键
  ⇒ 带显式键而规范键为空的记录会「排序排上去了、格子是空的」。**处置**：`constants.py` 加
  `TURNOVER_LEGACY_DAILY_FLAG="daily_caliber"`（写侧 / 回填 / 读侧三处同一字面量）；标注侧按
  两张表补规范键 + 日频列标记守卫；`_portfolio_view` 新增 `_turnover_readout`（登记表点名 →
  扁平 `annual_turnover`+`_source` → 带标记才复用日频）+ `caliber` 五个键
  （`avg_daily_side_turnover` 原义不动）；因子库说明行 + CSV「组合年换手/换手口径」两列，
  存量值写明「日频旧值：键名说年、值是日，不可按年读」。**默认读数一字未改**
  ⇒ §70.62 基线不用重跑。**纪律 206**：同一个量有两张以上登记表时「写侧接了一张」等于接了一张，
  清点方式是 `grep '^[A-Z_]*CALIBERS'` 数表再逐张问「`caliber` 里有没有循环」，
  按缺陷记忆清点必漏。回归 `tests/test_turnover_read_faces.py`（15 项）。
- **日单边换手这一格：读侧一直在读、写侧从来没写（§70.200，缺陷 LC）**：LB 接上读侧时
  `_turnover_readout` 里那句 `_flat_text(metrics, "daily_side_turnover_source")` 看起来像
  「日频列口径已接上」，实测库里 `daily_side_turnover` **1,817** 条、`_source` **0 条**
  ——**读侧有消费者、写侧没有生产者**（`_flatten` 块④两条路径都只写值不写标签，
  `_compact_metrics` 字符串门也没有这个键）⇒ 那一格永远空着。**前端还差一层**：
  `CALIBER_SHORT` / `CALIBER_HINT` 没登记 `per_trading_day` / `per_rebalance` /
  `legacy_per_rebalance`（`ENGINE_TURNOVER_CALIBERS` 与存量键标记值），角标会原样显示英文。
  **处置**：`constants.py` 加 `DAILY_TURNOVER_SOURCE_KEY` / `CALIBER_PAYLOAD_LABEL`；
  `_flatten` 三处补标签（十分位腿 = `per_trading_day`，与登记表**同源取值**不手写字面量；
  payload ⇒ `payload`；存量复制 ⇒ `legacy_daily`；`setdefault` 不抢已写值）；`_compact_metrics`
  按规范键循环透传；前端补三个标签 + 研究总结日频半段带口径。**挑选顺序与阈值一字未改**
  （纪律 90）⇒ §70.62 基线不用重跑；存量不可回填（同日裁决：超额/年化存量按值相等反推
  **命中 0 条** ⇒ 维持「来源不可反推」，不再尝试）。**纪律 207**：读侧出现
  `_flat_text(键)` 时必须当场回答「谁写这个键」——只 grep 到读侧命中就当已修，是 LB 这类
  半交付的成因；清点方式是**对每个 `*_source` / `*_flag` 做一次写侧 grep 计数**，0 即恒空。
  **纪律 208**：前端口径映射不许手列名字，按登记表逐行断言（手列白名单必漏）。
  回归 `tests/test_turnover_daily_source.py`（13 项）。
- **准入选参的头条读数是跨口径混算（§70.203，缺陷 LG）**：`scripts/admit_ml_runs.py` 打出
  「干净池 n=23，净 alpha 中位 +5.55%」并被当成「项目真实 alpha 的可复现答案」，而那三个数字
  是 **94 个 run 的 `excess_annual` 直接排序取中位**——池里每一格来自不同时刻的引擎口径
  （ED 偏乐观 6.0~14.5pp、EC 偏悲观 0.75~6.13pp、EJ 换了基准估值边界，三个偏差都随窗口内
  送转/ST 分布摆动，**不能换算、只能重跑**）。写侧本有标签（`ruler["adjust_corporate_actions"]` /
  `["bench_basis_cash"]`，GN/EC/EJ），但**存量 94 个 run 里 `gate.ruler` 非空的只有 8 个、
  这 8 个一个都没落那两个键** ⇒ 带标签 **0/94**。**处置（只改读侧）**：`_caliber` 只从
  `gate.ruler` 白名单取证、缺键留空不按日期猜；`labeled` 要求复权与基准**两键同时在**；
  `caliber_label` 未知单独一档，报表加口径列 + 口径分布，池内多档或含未知就把头条改口成
  「**跨口径候选池 — 不是单一口径的答案**」并打出两条偏差量级；`--require-caliber` 只留带标签的
  run（**实测 94/94 全被剔除、退出码 1** ⇒ 要单口径答案只能重跑）。**纪律 214**：**候选池中位数
  不是答案**——把一组 run 压成一个数字发布前先答「池内读数是否同口径」；跨口径平均不是精度问题，
  是把**可识别的偏差**抹成**不可识别的噪声**。回归 `tests/test_admit_caliber_gate.py`（11 项）。
- **「这条读数有口径吗」有两个答案（§70.204，缺陷 LH）**：LG 只在 `admit_ml_runs.py` 一处落地，
  而同一个问题在 `recompute_resolution.py` 另有一份实现（2 键 + `v is None` 判据）⇒ 同一份
  `report.json` 一个说「带标签」、一个说「未知」（实测 `bench_basis_cash=None`：
  `labeled=True` vs `ok=False`），**分歧方向恰是把未知读成已知**。同族两处：`TRADING_DAYS_PER_YEAR`
  在 `resolution.py` 与脚本里各写一份 `244.0`（改一处使同一个 z 差 1.6%）；报表「净 alpha 中位」
  是 `sorted(x)[len//2]` = **上中位**（n=23 奇数故历史数字未变，偶数则偏高半格）。
  **处置**：新增 `alphaagent/factor/stacking/caliber.py` 单一真源
  （`ENGINE_CALIBER_KEYS` / `POOL_CALIBER_KEYS` / `DISPLAY_CALIBER_KEYS` /
  `BASELINE_BENCH_BASIS` / `BASELINE_ADJUST_CA` + `engine_caliber` / `caliber_label` /
  `baseline_mismatch`），判据统一为「键存在且值非 None」，两个脚本都改为 import；
  `admit._median` 取代上中位。**默认读数一字未改**（干净池仍 23/+5.55%、回算仍 8/8/88）。
  **纪律 215/216**：判据不是「写进哪个脚本」而是「谁是真源」——清点 `grep` 判定符号的**定义处**
  数量；统计量印成「中位」就必须是 `median`。回归 `tests/test_caliber_single_source.py`（15 项）。
- **「中位」这把尺子还有七处：上一轮只修了头条（§70.205，缺陷 LI）**：LH 只把 `admit_ml_runs.py`
  的**干净池头条**换成真 median，同一个 `sorted(x)[len(x)//2]` 在仓里还有 **7 处**，而每一处的
  字段名或前端标签都写着「中位」/「P50」：`admit` 状态表四行「净α中位」（同一张报表里两把尺子）、
  `night_summary_report.py::med = lambda a: a[len(a)//2] if a else 0.0`（`|IC|中位`/`ICIR中位`
  两列，**且空列表返回 0.0**——0 次评估的 run 会印成「实测为零」）、
  `backend/routers/alphaagent.py` 三枚 `median_effective_novelty_rate` / `median_facet_coverage` /
  `median_family_coverage`（前端「有效新颖率(中位)」「面覆盖数(中位)」「信号族覆盖(中位)」）、
  `run_metrics.median_retention`、`extended_metrics` 的 `max_corr_median` / `eval_latency_p50_s`
  （前端「单次耗时 P50(s)」）/ `gap_med`。**实测指纹**（同一份 94 run 语料）：状态表
  基准不合格 n=24 净α +3.23%→**+2.59%**、折数不足 n=10 −43.21%→**−48.32%**，而 n 为奇数的
  通过 23 / 两者都不合格 37 **逐位未变**（+5.55% / −16.47%）——这正是「n 奇数看不出、
  n 偶数静默偏高」的现场证据。**处置**：全部改 `statistics.median`（stdlib 即唯一约定）；
  `night_summary_report` 加 `_median`（空 → `None`）+ `_fmt_med`（`None` → `—`）；
  三个 int 字段用 `int(round(...))`（`int()` 截断会退化成下中位）。**记录不改**：`p90/p95/p10`
  用 `sorted(x)[int(n*q)]` 是**另一套分位数约定**，换它等于换定义，需单独定调。
  **纪律 217**：字段叫 `*median*`、标签写「(中位)」「P50」就必须来自 `statistics.median`，
  清点是 grep `def *_median` / `lambda` / `sorted(...)[len(...)//2]` **再按输出位置逐个回读侧**；
  **纪律 218**：「没有读数」不许印成「读数等于零」，空样本返回 `None` 并渲染 `—`
  （零吞掉同族：`0.0` 是实测值，缺值是缺值）。回归 `tests/test_median_helper_hygiene.py`
  （**14 项**：AST 扫 `alphaagent/backend/core/scripts` 零上中位 + 扫描器阴阳对照 + 数值/空值
  断言 + 状态表偶数行 + 四个字段源码锁 + 200 组随机样本与 stdlib 逐点一致）。
- **分位数有四套约定，同一张表里混着两套（§70.206，缺陷 LJ）**：LI 把 P50 换成真 median 后，
  **同一张表里的 P90/P95/P10 仍是另一把尺子**——`sorted(x)[int(len(x)*q)]`（截断近邻秩）在
  n 小时**退化成极值**：`extended_metrics` 的 `p95_lat`/`gap_p10`/`max_corr_p90`、
  `backfill_run_metrics` 的 `p25/median/p75`（**三个键同一行输出、各按各的尺子**）、
  `calibrate_slow_tier_thresholds.py` 的 `def q`（`v[min(n-1, round(q*(n-1)))]`，一次取单个元素）、
  `oos_validate_gate.py` 的 Q75 切点。n=5 时「P90」＝max、n=10 时「P95」＝max、「P10」＝min。
  **定调：全仓统一线性插值**（`np.percentile` 默认，已是多数派），新增
  `alphaagent/core/stats.py`（`percentile` / `median`，空样本 → `None`，与
  `statistics.median` 在 q=50 完全同值）。**实测指纹**（同一份最近 40 个 run）：
  `eval_latency_p95_s` 27/29 格变动、中位 0.82%、最大 **20.97%**（`ec32e8bab399` 40.63→32.11 s）；
  `p10_gap` 25/29 格变动、最大 **1923.7%**（`f9ac97b4b94a` n=7：0.018→**0.3549**）⇒
  **这两个字段的旧读数作废**（改前是「拿最小值当 P10」）；`max_corr_p90` 40/40 run
  `n_samples=0`（`novelty_max_corrs` 恒空）⇒ 本轮零变化，另案 §70.207。
  **默认口径只在报表现层**，§70.62 四窗引擎基线一字未动；**跨 2026-12-09 的
  `ext_metrics` / `backfill_report.json` 不可同表**。**纪律 219**：同一张表里的分位必须同一把
  尺子——清点是 grep `int(len(x)*q)` / `round(q*(n-1))` / `np.percentile` 三种形状**再回读侧**看
  它们有没有并排出现在同一 dict/同一表；**纪律 220**：小样本的分位必须是分位——n<1/q 时近邻秩
  就是 min/max，要么换插值、要么在输出里标 `n`。回归 `tests/test_percentile_convention.py`（25 项）。
- **「库内相关」那三格：读侧一直在读、写侧从来没写（§70.207，缺陷 LL）**：`extended_metrics`
  的 `library_novelty.max_corr_median` / `max_corr_p90` / `pct_above_0_4`（前端「库内相关中位」）
  长期印 `—`，不是「样本少」而是**消费了一个没有生产者的键**——只读 `submit_factor` 结果里的
  `production_similarity` / `similarity`，而 `submit.py` 里那是**局部变量**，40 run / 47 次提交
  实测带这两个键的 **0 条**。真源在**评估阶段**：`evaluate_factor` 的
  `similar_existing.max_abs_corr`（`_orthogonality_check` 对「正式库 + 候选库 + 统一大库 +
  候选注册表」抽样面板取最大 |Spearman|，**只在 `ok and passed` 上产出**）。⇒ 新增内部
  `_collect_novelty_corr(report, source)` 统一收样本并按来源计数（`eval_similar_existing` /
  `submit_similarity`（旧轨迹兼容）/ `absent` / `skipped` / `error` / `unparsable`），输出加
  `library_novelty.n_samples_by_source`，前端该格加悬停说明。**实测**（最近 40 run / 5,355 次评估，
  `passed` 55 次、全在 1 个 run）：修前 0/40 run 有样本 → 修后该 run **n=55、中位 0.5151、
  P90 0.6972、≥0.40 占 74.5%**。**两条限缩**：①母体是「过了训练筛的因子」（§70.28 候选池全体
  中位 0.3480，差异是选择效应不是库变脏）；②只有 1 个 run 有样本 ⇒ 现在还不是跨 run 趋势量。
  只动报表层，§70.62 四窗基线一字未动。**纪律 221**：「没有读数」必须能分清「样本没有」与
  「键没人写」——读侧每次 `res.get("某键")` 都要答「谁写、什么条件写、不写时挂什么」，
  并把这三种情况落进**来源计数**，只留一个 `n_samples` 等于把三件事压成同一个 `0`；
  **纪律 222**：**字段名里的样本母体要能被读到**——有条件抽样的统计量必须让读者看到条件
  （字段名/标签/随读数输出 `n` 与来源），「中位 0.51（n=55，仅过训练筛）」不是「中位 0.51」。
  回归 `tests/test_novelty_corr_source.py`（7 项）。
- **漏斗头条那两处「率」：键没人写，写出来又接错母体（§70.208，缺陷 LM）**：bench 头条
  `stage_one_yield_pct` / `gate_survival_pct`（前端「海选过线率」「实盘门存活率」）长期印
  `0.00%`（`backfill_report.json` 103/103 `CONSTANT_ZERO`），而 `funnel.stage_one_yield_pct`
  最大 1.39% ⇒ 两条互不相通的来源链。**两处根因叠在一起**：①读侧读的
  `funnel.stage_one_yield_pct` **生产端从来不写**（`run_metrics._parse_steps` 只写 8 个阶段
  计数键），`.get(...) or 0.0` 把缺键印成实测零；②第一版折算把分子取 `candidate_stored`
  （实测恒 0）、分母取去重表达式数（上万），**三样都不是「海选判过的次数」** ⇒ 修了读侧
  还是 0。**处置**：`_resolve_funnel_pct(fn, pct_key, num_keys, den_keys, ...)` 逐档点名自己的
  **分子键集/分母键集**（海选 `stage_one_pass`/`stage_one_pass+fail`、实盘门 `gate_pass`/
  `gate_pass+fail`、二阶段调用 `stage_two_*`/`stage_one_pass`），四档来源标签
  `base_pct`/`base_counts`/`self_counted`/`absent` 进 `headline.funnel_source`；`submits` 每条
  新增 `stage_one_passed`/`stage_two_passed`/`gate_passed`（`None`＝这档没跑 与 `False`＝跑了
  没过 必须分开）；新增 `stage_two_invocation_pct` + `dropped_before_stage_two`。
  **实测 245 run**：`0.00%/0.00%` → **13.41% / 0.00%（0/16 真零）/ 24.24% / 漏 50 次**。
  读侧三处 `None→0.0` 一并对齐（`ledger.py` 去 `or 0.0`、`benchmark_agent_run.py` 新增
  `_pct_text` 印 `N/A` 并加「任一侧为 None 整行 N/A」分支，否则 `format(None)` 直接抛）。
  **纪律 223**：写侧补上 ≠ 口径接对——新增一个「率」的分母必须能答「**分母里每个元素是否
  都真被这一阶段判过**」；**纪律 224**：修好一个「永远 0」之后必须重审它的读侧（`or 0.0`
  兜底 / `{:.1f}%` 直出 / `int()` 截断会同时变成假零或异常）。回归
  `tests/test_funnel_headline_source.py`（12 项）。
- **海选过线之后 75.8% 的因子静默蒸发（§70.209，缺陷 LX）**：245 run 的 `steps.log` 直方图
  `submit.stage_one` **492 次（过 66）**，而 `submit.review`/`stage_two`/`engine_gate`/
  `candidate_stored` **各 16 次** ⇒ 66 次过线里 **50 次（75.8%）在 `stage_one` 与 `review`
  之间消失**，日志一行都没有；`console.log` 里 22/26 命中 `orthogonality`/
  `OfflineOrthogonality`/`correlation_threshold`，payload 一律
  `skipped_reason=offline_orthogonality_failed:correlation_threshold`、
  `promotion_status=offline_orthogonality_blocked`。根因：`submit.py` 的
  `if orthogonality_hook is not None:` 分支**通过/拦截两个出口都只写 payload、不写 `log_step`**，
  而它是海选后第一个能退回的分支 ⇒ 漏斗每档率都读 `steps.log`，于是「没人走到二阶段」被读成
  「没人过海选」（与 LM 的母体错位叠加成 0.00%）；且 `delivery_check.stage_two` 是
  `{"passed": False, "fail_reasons": []}` ⇒ 下游看到「不过」但原因清单为空。
  **处置**：hook 调用后即 `log_step("submit.orthogonality", ..., passed=..., max_corr=..., ms=...)`；
  拦截分支额外写 `payload["delivery_check"]["orthogonality"]`；`_parse_steps` 新增
  `ortho_pass`/`ortho_fail` 与 `ortho_den`。**关键取舍：不往 `stage_two.fail_reasons` 塞这条
  原因**——`stage_two.passed=False` 的原义在这一刻是「还没跑」，塞进去等于伪造成「二阶段判它
  不合格」。**纪律 225**：每个 `return payload` 前都要有一行 `log_step`，判据是「它的出口会不会
  让后面某一档看起来没被调用过」，清点方式是拿步名直方图对代码返回分支；**纪律 226**：
  「没跑」不许写成「判它不过」——跳过必须在**自己的字段**上留痕，不许借下一阶段的
  `fail_reasons` 当垃圾桶（错标签比空标签贵）。存量 `ortho_den` 结构性为 0（当时没写日志、
  不可回填）⇒ **跨 2026-12-09 的漏斗率不可同表**；不碰引擎/净值链，§70.62 四窗基线一字未动。
- **32% 的提交结果根本不在 JSONL 里：写侧搬去另一个文件，读侧没人接（§70.210，缺陷 LY）**：
  `agentscope_run._emit` 在整条 `results` 序列化后超 **12,000 字节**时把 payload 外置成
  `artifacts_<stamp>/tool_results_<turn>_<sha1>.json.gz`、每行只留存根
  `{tool_call_id,name,elapsed_seconds,result_ref,result_sha256}` 并置
  `results_externalized=True`。而 `result_ref` **一个生产者、零消费者** ⇒ 所有离线读 JSONL
  的模块只看到 `result: None`（看起来像「工具没返回」，排查会被引到工具实现上去）。实测
  284 run / 59,160 行里外置 **461 行（0.8%）**、其中 `submit_factor` **193/602 = 32.1%**
  （`evaluate_factor` 263、训练/验证集评估各 4/1），工件 461/461 可读且 sha256 全吻合。
  **丢的不只 `result`**：存根是白名单重建的，`arguments_raw` 一起没了 ⇒ 461 行里表达式只存在
  于 `.gz`，按 `arguments_raw` 取 `factor_name`/表达式的读侧是「整条行消失」（连 `None` 都没有）。
  **处置**：新增 `alphaagent/factor/mining/toolresults.py::resolve_tool_result_rows`
  （相对 run 目录/绝对路径都吃、校验 sha256、**永不抛异常**，六档来源 `inline` /
  `external_ref` / `external_missing` / `external_hash_mismatch` / `external_unparsable` /
  `external_no_run_dir`），接上六个离线消费点：`extended_metrics`、`run_metrics`（工具普查 +
  错误/建议两处）、`memory/backfill`（两处）、`backend/alphaagent_service.py::_run_resume_context`
  （修「IC=None 状态: ok」）、`scripts/replay_anchor_on_run.py`（修 461 条表达式丢失）；
  来源计数进 `integrity.tool_result_source` / `m["tool_result_source"]`。**实时链路不碰**
  （`observe_event` 拿到的是外置前 payload）。**实测修复后**：95 run 的
  `library_novelty.n_samples` **96 → 333**、`stored_candidate` **0 → 15**、
  `dup_dead_end` +17、`tool_error_rate` +0.505、全语料 eval `ok` **+267**、submit
  `skipped_reason` **+193**，而 `n_eval`/`n_submit`/`n_tool_results` 逐位不变（丢的是内容不是行）。
  ⇒ **订正三条历史结论**：LL「submit 结果里带 `similarity` 的 0 条」（真实 64 条）、
  LL「只有 1 个 run 有库内相关样本」（真实 95 run 里 333 个样本）、LX「payload 里
  `orthogonality` 只 1 条 vs `submit_failures` 43 条」（外置行更易超线造成的来源不对齐；
  外置 payload 里 `max_abs_corr=0.9422/compared_factors=36` 证明正交门是真在拦，不是自我比较）。
  **跨 2026-12-09 的 `library_novelty` / `stored_candidate` / `tool_error_rate` 不可同表**；
  不动写侧阈值、不碰引擎/净值链，§70.62 四窗基线一字未动。**纪律 227**：`*_ref` / `*_path` /
  `*_file` 型键必须和普通字段一样做写侧/读侧双 grep（纪律 207 的迁移）——写侧 1 处、读侧 0 处
  即等于这份数据不存在，且比「键没人写」更毒（键在，`None` 看起来像工具没返回）；
  **纪律 228**：外置/裁剪的存根要**按字段逐个清点**，不能只数 payload——判据是「这一行换成
  存根后，下游还有哪些字段的消费面会静默变空/变少」，存根要么保留全部元数据、要么读侧提供
  统一读回器（本轮取后者）。回归 `tests/test_tool_result_externalized.py`（9 项）。
- **交付清单少了「引擎裁决」这一档，终局状态只写在没入库的那条出口上（§70.211，缺陷 LZ）**：
  `payload["delivery_check"]` 一直是三档（`blind_test` / `stage_one` / `stage_two`），实测 602 条
  submit 回执 `engine_gate` 覆盖 **0/602**，而 `scripts/ingest_original_arm_factors.py:122` 只读这个键
  ⇒ 那条链路的 gate 列恒 `None`；别的读侧（`promote_candidates.py` 等 5 处）只能绕到
  `payload.engine_backtest` 这个自由形状的顶层键去啃 ⇒ **同一条链路的四档，三档同形状、第四档不同源**。
  另一半更毒：`promotion_status` 只在**正交性拦截**那条出口上有值（实测 `None` 552 /
  `offline_orthogonality_blocked` 50）⇒ 真正写了 registry 状态的 112 条一条都读不到，有值的 50 条
  **恰恰是不入库的**。于是 LY 把 `candidate_stored` 从 0 修到 15 之后，`gate_pass` 仍是 0，
  「池里 15 条」被读成进展——而 `steps.log` 实测 `submit.engine_gate` **16 次全部 passed=False**，
  紧随其后 `submit.candidate_stored` **16 次**（候选先写盘、裁决后下，门判失败不阻断入库）
  ⇒ 真实生产入场 **0**。**处置**：`submit.py` 新增 `_eg_not_evaluated(reason)` +
  `_eg_delivery_entry(...)`，三处早期 `delivery_check` 字面量各带自己的「没跑到」原因
  （`blocked_at_stage_one_precheck` / `blocked_at_blind_test` / `blocked_before_engine_gate`），
  引擎回测算完（`_gate_caliber_patch` 之后、`write_candidate_registry` **之前**）用三态覆盖
  （`executed` / `disabled` / `not_evaluated`，`passed` 三值 `True`/`False`/`None`）；
  `promotion_status` 六条终局出口全写，字面量与 `set_candidate_promotion` 一致
  （`not_stored` / `pending` / `stage_two_failed` / `engine_gate_failed` /
  `production_ingest_failed` / `promoted`）。读侧：`run_metrics._parse_steps` 新增
  `gate_fail_after_store`（`submit.start` 处**重置**上一次裁决，防「这次没跑到」被上次的 `False` 污染，
  纪律 226），`extended_metrics` 每条 submit 增 `promotion_status`/`gate_status`/
  `gate_failed_after_store`、headline 增 `candidate_gate_failed`（与 `candidate_stored` **并排**）
  与 `promotion_status_counts`；`gate_passed` 优先读新档、旧轨迹回落 `engine_backtest`（不回填不猜，
  两者都无即 `None`＝没跑）。**实测**：245 run `gate_fail 16 / gate_fail_after_store 16 / promoted 0`
  （13 个 run 命中）；602 条回执里 15 条 `candidate_stored` **全部** `engine_backtest.passed=False`
  ⇒ 历史读数在新读侧下仍成立。**跨 2026-12-09 的 `promotion_status` / `candidate_gate_failed`
  分布不可同表**（入库后的终局在 552 条 `None` 里不可反推）；不碰引擎/净值链，§70.62 四窗基线一字未动。
  **纪律 229**：「有值可读」不等于「口径接对」——判据不是「这条链路上有没有数字」，而是
  「这个数字来自哪个来源、与它的三个兄弟档是否同形状同母体」，清点是**把 `delivery_check` 键集打出来
  数档数**（本次 `{blind_test,stage_one,stage_two}×472`，缺一档，而写侧有四段判定）；
  **纪律 230**：「存了」不等于「过了」——凡「先落盘再裁决」的链路，回执必须同时能回答「进没进池」
  与「最终什么状态」，只报前者等于把池里的尸体印成产能；清点是**数 `return payload` 的条数与
  `promotion_status` 的写入点条数**（本次 6 / 6）。回归 `tests/test_engine_gate_delivery_entry.py`（13 项）。
- **工具挂死 / 挖不动，先分清「慢」和「死循环」（§70.48–§70.51，缺陷 EE/EF/EG）**：
  DSL 结构分析的 `_resolve_var` 曾把环保护集合建在函数内部 ⇒ 遇到自引用赋值
  （`rot = EMA(rot, 15)`，全库 193/68,584 = 0.281%）**永久死循环**，`memory_search` /
  `compute_saturation` / `_saturation_block` / 因子诊断全部挂死，表现为「pytest 卡在 2%」
  「线程烧 CPU 20 分钟」。已修（`c9318a6`），全库分类 2.12s。`_split_binop` 的字符级
  正则也是 O(L²)，已换字面量集合（37~142 倍）。`mcp_server/tools.py::_panel_parquet`
  写死 `panel_v9_*` 而缓存早已是 v11 ⇒ `list_fields` 长期失效，已改为 `panel_v*` 发现
  （`47583a7`）。**定位手段**：看门狗线程 + `faulthandler.dump_traceback`，5 秒分得开。
- **判读任何净值差异之前，先做组合层随机零分布（§70.32/§70.35–§70.38，缺陷 DZ/EB）**：
  `scripts/probe_random_null.py --mode fixed` = **信号零分布**（固定随机排序、保留 NaN 掩码、
  可交易集合逐日同）；`--mode day` = **成本零分布**（只量「全换手的代价」）。**报零分布必须同时
  报换手**，否则读到的是费率。2024H2 / 资本 10 万 / top_n=10：`ab_freq_A_daily` 真实超额 −10.29%
  vs 零 −10.75%（SD 18.03%）、p=0.475、换手 0.173 vs 0.015/日；主力模型 `20260914_123346`
  **+43.93% vs −15.44%（SD 11.22%）、p=0.0000**、换手 0.203 vs 0.011 ⇒ ①探针**有分辨力**
  （阳性对照）；②「long-only top-N 组合层没有可测 edge」**只是单模型读数**（§70.45），
  `ab_freq_A_daily` 从此当**阴性对照**（新判据先在该模型上跑出不显著）。
  **信号层没有降级**：1 日截面 IC 中位 **+0.0722**（均值 +0.0592、75% 为正、HAC t=**+5.76**，
  5 日 +0.0885/t=+3.50）⇒ 排序有信息，但几乎全在**负侧**：D1 = −0.20%/日（t=−2.62），
  D3~D10 全在 +0.00~+0.05%/日且**不单调**（D5 t=3.33、D7 t=2.72 反大于 D10 t=1.05）
  ⇒ **IC 显著 ≠ 可提取的多头 alpha**，本仓库无券源 ⇒ 唯一可用动作是「不持有负侧」。
  **负侧产品已收口（§70.36–§70.42）**：全池剔最差 10% 等权持有其余（≈4400 名）＝净
  **+3.49%/年、换手 1.7 倍/年、t=+2.66**（本项目第一个 |t|≥2 且为正的组合层读数），
  **四窗 12/12 格同号为正**（盲测 holdout +2.23/+3.26/+4.15%、t=+2.94/2.61/2.51；熊市窗 t 最高
  +4.63；池等权年化跨 **+56.6% → −21.7%** ⇒ 不是 β 残余）；q=5% 信噪最优（t=+2.66），
  q 到 30% 净额最高（+6.97%）但掉出 t≥2。**「过滤器 + top-N」与「缩到流动性前 500」都已证伪**
  （后者靠每日重排流动性池伪造超额：固定池对照下 +9.19%→+3.94%、t=+0.03，绝对侧 −16.5%/年）。
  **容量硬约束 ≈420~470 万**（4400 只 × 1 手），10 万/5 万级仍无执行含义。
  复现：`artifacts\_tmp\probe_score_ic.py` / `probe_neg_side.py` / `probe_neg_sweep.py` /
  `probe_neg_window.py`，细节见正文 §70.35–§70.42。
- **成本是唯一符号已知的量（§70.32/§70.33/§70.39，缺陷 DZ）**：`scripts/probe_trade_cost.py`
  事后分账（`trades_detail.fee`）+ 零成本重跑毛/净分解。默认口径单边换手 **46 倍/年**
  （主力模型 62.8 倍）、费用 **8.36%/年**（主力模型 11.42%）、成本拖累 **−3.44pp**。
  **`max_swaps=1` 不是「只省钱」的旋钮，等于冻结组合**（§70.39）：两窗 484/467 天，换手
  0.196/0.097 → **0.001/0.004**、成本 9.45%/6.93% → 0.04%/0.29%，但超额 **−25.52pp / −15.50pp
  两窗同向为负**；机制在 `core/selection.py:282-283`（`max_swaps>0` 的保留分支不看当期全序名次
  ⇒ 稳态「9 只陈票 + 每天试 1 只」）。⇒ ①**报 `max_swaps` 必须同时报换手**（0.001 vs 0.196
  这一列就是全部信息），只报「成本 8.36%→0.81%」会读成免费降本；②默认保持 **0**；
  ③`swaps=2` 是唯一温和档（换手只降 17~24%、超额 +8.66/+4.04pp 两窗同号）但 z +1.37/+1.14
  **判不动**，只记候选假设。开关链路（§70.33）：`trading_config.GATE_MAX_SWAPS`（默认 0）+
  spec 范围校验（0~50）+ `engine_gate` 透传 + `train_ml_composite --gate-max-swaps`
  （落 `ruler.gate_max_swaps_arg`）。
  **换手不是整手噪声**（93.2% 笔数金额 ≥ 单只目标一半、持仓日间重合 81.5%、同日自冲 0 组、
  最小下单额最多省 4%）⇒ 降成本只能动换手上限/带宽/频率或信号衰减，别去修取整。
  两条探针陷阱：`resolution_stats` **不返回** `excess_annual`（超额正源是
  `result["metrics"]["超额年化"]`，读错表现为「超额整列 nan 而 SE/z 有值」）；费用**不在
  `trades`**，必须从 `trades_detail[*]["fee"]` 分账。复现 `artifacts\_tmp\probe_swap_window.py`。
- **免调带 `no_trade_band` 0.15 → 0.25（已改默认，§70.46，2026-12-06）**：语义是
  `|新成员−老成员|/top_n ≤ band` 就**整天不调**（`core/engine/simulate.py:199-208`）；
  top_n=10 时 0.15 ⇒ 换名 ≤1 只免调、0.25 ⇒ ≤2 只（band 实际是 `floor(band·top_n)` 阶梯）。
  四窗（含 3.1 年）实测：**12/12 个 band>0.15 的格子全部优于 0.15**，最长窗
  0.15→0.25 是 **超额 +8.53%→+14.43%、年成本 7.24%→6.78%**（**成本降、毛超额不降**），
  0.40 才开始用 alpha 换成本（+9.52% / 5.47%）；差值序列 HAC t 只有 +1.13~+1.75
  （`|t|≥2` 0/4 窗，SE 太大判不动）⇒ 走的是纪律⑨「**四个不同窗口同向**」那条通路。
  **与 `max_swaps` 不是同一个旋钮**（后者 `=1` 是冻结组合，§70.39）；本表 `swap1`
  毛超额 −16.16% 是同一件事的第三次复现。回退：显式传 `no_trade_band=0.15`（或 0.0）。
  **0.30/0.35 与分数平滑已否掉（§70.56）**：成本侧三旋钮全试完。
  **两条单模型限缩（补 §70.45 欠账）**：①**成本也是模型特定的**——主力模型
  `20260914_123346` 单边换手 **62.8 倍/年、年化成本 11.42%**，旧头条 46 倍/8.36% 属
  `ab_freq_A_daily`；②`--mode day`（成本零分布）在主力模型上也是 p=0.0000，且真实臂
  换手 **0.213/日 vs 零 0.907/日**（背 4 倍换手仍全指标胜出）。复现
  `scripts/probe_trade_cost.py --grid`、`probe_random_null.py --mode day`、
  `artifacts\_tmp\probe_band_window.py`；回归 `tests\test_engine_gate_no_trade_band.py`。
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
- **分数与「放量强度」强交互，且交互长在负侧（§70.41，2026-12-06）**：`spike = am20/am20.shift(20)−1`
  当日截面五分组、组内再按分数十分位，读数取**组内**前向超额（减掉放量组自己的 β）。
  两个 2 年窗口同向且单调：**D1 的负 alpha 随放量强度放大 5 倍**（Q1 −0.080/−0.066%/日
  t=−2.7/−2.2 ⇒ Q5 **−0.427/−0.298%/日 t=−8.2/−5.3**）；**D10 同样单调放大**
  （Q1 +0.005/+0.049 ⇒ Q5 **+0.133/+0.103%/日 t=+3.5/+3.2**，且 **D9 的 t 更高** +5.56/+2.86
  ⇒ 正侧可用档是次优十分位）；中间档 D3~D6 五组都在 0 附近抖动 ⇒ **只有两端被放大**。
  这同时解释了 §70.35（多头侧测不出）与 §70.40（动态池多出 5pp）：全池平均把交互稀释掉，
  它净值≈0，只在两端有效。**但它是宽截面读数，不能直接当信号**（Q5 的 D10 一天约 100 名，
  噪声被平均掉了；做成 top-10 方差会回升 + Q5 成员日换 ⇒ 换手吃掉一切）。
  **落地检验：把放量当 universe 过滤器会赔**（top10 vs 全池口径 +18.09%/+11.72%
  而全池 top10 是 +29.11%/+32.34%，因为放量池自带 −24pp/−12pp 的 β tilt）；
  **把放量当切点修正则赚**（见下一条）。复现 `artifacts\_tmp\probe_newsignificance.py`。
  **顺带证伪一个尺子猜想（同节二）**：宽截面探针的 HAC t（+2.14/+2.64）比引擎的
  `resolution_stats` z（+1.09/+1.00）大一倍，怀疑 `resolution.py` 把绝对 σ 当超额 σ 用；
  同臂同窗口对撞（`probe_du_ruler.py`，读 `res["bench"]`）实测 **σ比 0.74 / 1.01**
  （窗口一超额 σ 41.31% 反而 **大于** 绝对 σ 30.70%）⇒ **猜想死掉，DU 站得住**
  （两条独立尺子 +1.09/+1.00 与 +1.35/+1.48 都 <2）。纪律：**看到宽截面探针的 t 与引擎的 z
  不一致，先怀疑探针臂太干净**（无 lot 取整/拒单/参与率 ⇒ 超额序列更平滑，t 偏大约 1.5 倍），
  不要先怀疑 `resolution.py`。
- **负侧产品的刀刃该挪进放量池（§70.41 三，2026-12-06）**：既然负向 alpha 在放量组里浓度高 5 倍，
  §70.36 的「全池盲切 10%」就浪费了浓度。同口径（18bps、HAC L=5、同日全池等权基准）五臂两窗：
  A 全池剔 10% = 净 **+4.81%（t+5.08）/ +2.99%（t+2.70）**（复现 §70.36/§70.38，探针已校准）；
  **E 全池 10% + 放量池内再剔到 50% = +5.97%（t+4.57）/ +3.30%（t+2.24）**
  ⇒ **两窗都高于 A（+1.16pp / +0.31pp），t 仍 ≥2，容量只降 26~27 万（421/431 万 vs 448/457 万）**；
  B/C/D（只剔放量池内的尾、不碰老名字）净额都低于 A，但 **B 的 t 最高（+7.53/+3.96）**，
  换手仅 **0.9/1.4 倍/年**、成本 0.17%/0.25% ⇒ **单位风险效率最好、绝对收益最低**
  （「浓度 vs 名数」的清晰前沿，不是矛盾）。
  **判不动**：+1.16pp/+0.31pp 两窗同号但 |z| 远小于 2 ⇒ E **只能记为下一轮候选，不改默认**；
  要坐实需第三个同向窗口或在盲测段复跑。容量结论不变（≈420~450 万，对 10 万级仍无执行含义）。
  复现 `artifacts\_tmp\probe_neg_spike.py`（5 臂 × 2 窗，~45 秒）。
- **「切点挪进放量池」五窗裁决：判不动，负侧切法到此为止（§70.42，2026-12-06）**：
  §70.41 三的 E 臂（全池剔 10% + 放量池内再剔到 50%）扩到 5 窗，并**对差值序列
  `net_E − net_A` 做 HAC**（判改默认只能看这个，两臂各自的 t 比不了大小——它们几乎
  持同一批票，高 t 来自共享的池 β）。差值：**+1.16%(t+2.29) / +0.31%(+0.70) /
  +0.50%(+1.24) / +1.06%(+1.78) / −0.05%(−0.09)** ⇒ 4/5 同向但只有 1 窗过 |t|≥2，
  **最长的 3.1 年窗口也只有 +0.50%** ⇒ 窗口拉长救不回来（是效应量小，不是样本少）；
  且**效应在衰减**（最近 1.5 年恰好归零）⇒ **E 永久记为「方向有据、量级不可裁决」、
  不进改默认流程，也不该指望它以后自己变显著**。
  **B 臂（只剔放量池内的尾）的负向更硬**：5/5 窗为负、2 窗 |t|≥2（−3.36 / −2.71）、
  量级 −1.3~−2.4pp ⇒ 显著劣于全池剔尾。
  **机制（把 §70.41 一正确定位）**：负向 alpha 在放量池浓度高 5 倍，但放量池只有 20% 名数
  ⇒ **浓度 × 名数 ≈ 1.0** ⇒ 剔同样名数额度拿到的负 alpha 总量几乎相同；真只剔放量池
  会丢掉 Q1~Q4 里「浓度低但数量大」的尾，净额反掉 1.3~2.4pp。
  ⇒ **负侧产品的切法到此为止：A 臂（全池剔 10%）是现行最优，5 窗净超额 +2.99%~+4.81%、
  t 全 ≥2、容量 ≈450 万，不再改。** 复现 `artifacts\_tmp\probe_neg_spike2.py`（A/B/E × 5 窗，~70 秒）。
- **引擎从不复权：绝对年化被系统性低估（§70.43 定位 / §70.52 已修，缺陷 EC；2026-12-06）**：
  `core/engine/prepare.py:137` 是 `close = pivot("close")`，`adj_close`/`adjfactor` 在
  `core/engine/` **全目录 grep 零命中** ⇒ 除权除息/送转的 ex-date 跳空被当成真实亏损且永不回补。
  全样本调整事件 **28441** 个（占 (票,日) 0.644%），`gap = raw_ret − adj_ret` 均值 **−2.25%**、
  1% 分位 **−31.58%**、`|gap|>10%` 的送转类 **1549** 个（一次 10 转 10 在引擎眼里 = −50% 真亏）。
  等权全池年化被低估 **+2.92%/年（HAC t=+5.15）**（466 天累计 +73.28% vs +83.25%）。
  **修复（§70.52，已改默认 `adjust_corporate_actions=True`）**：**不要换成 `adj_close`**
  （买入价与估值价分属两套坐标，整手取整/最低佣金/参与率全部要重标定），正解是
  **只把企业行为注入股数**——除权日按 `r = adjfactor[t]/adjfactor[t−1]` 缩放 `positions`
  里的持股数（`core/engine/simulate.py` 每日开盘前），成交与估值继续走原始价，一条记账链。
  `div_cash_div` **不能**当现金入账：`pre_close` 已是除息后价，再加一次就双算（实测残差中位
  +1.2%，§70.52 一）。配套三处口径缺一不可：①基准 `o2o` 也乘 `r`（否则「总回报组合 vs
  未复权基准」的超额是假读数）；②涨跌停判定改用复权价（除权日不再被误判跌停，§70.44 记的
  1478 次误判）；③面板缺 `adjfactor` 时打印可见警告并退回旧口径（纪律⑭）。
  四窗 A/B（`band=0.25`、`slippage=0`）：**绝对年化 +1.02 / +2.82 / +8.98 / +6.02 pp，
  组合层超额 +0.75 / +3.39 / +6.13 / +5.76 pp，4/4 窗同向为正**；最长 3.1 年窗日差
  HAC **t=+2.17（绝对）/ +2.59（超额）**；换手与成本几乎不动（0.202→0.202、年成本 +0.02pp）
  ——这是「只改股数不改成交路径」的实现正确性旁证。
  **订正 §70.43 的一条结论**：「超额不受污染（±1.07%）」只对**宽截面分组**成立；
  **组合层 top-N 净值口径的超额也被低估**（4/4 同向、2/4 窗 |t|≥2），因为组合超配的正是
  送转/分红更密的名字。⇒ **存量 top-N 净额读数同时带两个反向偏差**：ED 偏乐观 6.0~14.5pp、
  EC 偏悲观 0.75~6.13pp，**都不能换算，只能重跑**。不受污染：§70.36–§70.42 池减尾等权系列
  （探针层截面前向收益，不做持仓/涨跌停判定）。复现 `artifacts\_tmp\probe_ec_engine.py`
  （四窗 A/B，~4 分钟）、`probe_adj_semantics.py`（复权语义取证）；
  回归 `tests/test_engine_corporate_actions.py`（4 项）。
- **口径修复后的唯一对账基线（§70.62，2026-12-06，缺陷 EJ 修完后）**：EC+ED+EJ 都修完后
  的四窗「当前生产默认」读数（主力模型、band 0.25、slippage 0、资本 10 万、top10 日频）。
  **基准已从 open-to-open 改为 close-to-close**（与净值同估值边界）：
  | 窗口 | 天数 | 年化 | 池等权(c2c) | 超额 | σ(超额) | SE | **z** | 夏普 | 回撤 |
  |---|---|---|---|---|---|---|---|---|---|
  | 2024H2 | 124 | +132.05% | +57.46% | +38.20% | 16.20% | 22.7% | **+1.68** | 2.724 | −9.24% |
  | 2023-05~2025-04 | 483 | +23.67% | −0.39% | +23.52% | 17.42% | 12.4% | **+1.90** | 0.788 | −37.94% |
  | 2024-07~2026-06 | 466 | +69.21% | +30.66% | +26.76% | 15.01% | 10.9% | **+2.46** | 1.969 | −21.95% |
  | 2023-05~2026-06 | 747 | +31.48% | +7.90% | +21.40% | 16.51% | 9.4% | **+2.27** | 1.033 | −37.94% |
  ⇒ 超额 **4/4 为正、`|z|≥2` 变成 2/4**（最长 3.07 年 z=+2.27）；绝对侧（年化/夏普/回撤）
  与旧口径**逐位相同**（`nav` 守卫 0.00e+00），变的只有 σ/SE/z 与「池等权」列。
  **与 §70.53 旧表的关系**：§70.53 那张表（z +0.45/+0.74/+1.02/+0.95、池等权
  +70.50/+0.46/+31.17/+8.43）是**基准 o2o 的旧口径，整列作废**，不得再与新表同表；
  不要换算（o2o 与净值的错位项 σ 32.84%/年、`corr(o2o,c2c)=+0.257`，短窗几何年化能差 13.8pp）。
  **此后对账规则**：2026-12-06 及以后与上表比；换面板或换模型必须重跑
  （`bench_metrics` 仍未落盘，旧 run 无法回算）。复现 `artifacts\_tmp\probe_ej_ab.py`；
  回归 `tests/test_engine_bench_basis.py`（4 项）。
- **`resolution_stats` 的 σ 曾是「几何年化 ÷ 算术夏普」，z 被放大 3.5 倍（§70.57，缺陷 EH；2026-12-06 已修）**：
  `gate.metrics["annual_return"]` 是几何、`["sharpe"]` 是算术，反解出的 σ 只在低波动时近似
  （实测同一批四臂 **24.0%/40.0%/73.6%/8.6%**，真值恒在 ~30%）⇒ **`report.json → judgement_resolution`
  里所有 z 一律作废**（§70.25 的 86 run 统计、§70.30 十臂矩阵、§70.39/§70.46 各表 z 列）；
  存量 run 无 `nav.parquet` 不能回算，只能重跑。**§70.25 里那两条过线读数（z=−6.81 / −3.49）
  不得再当「显著为负」引用**。**§70.53 的四窗表不受影响**（那张表走
  `probe_postfix.py::zscore()`，σ 与分子本来就同源于超额序列）。修复：`resolution.py` 新增
  `excess_sigma_ann(nav, bench)` + `resolution_stats(sigma_ann=...)`，`train_ml_composite` 读
  gate 落盘的净值算真 σ（读不到打可见告警再回退），`format_line` 标注 σ 来源。
  **新纪律㉞：分子与分母必须来自同一条序列**——凡要落「显著/不显著」，σ 必须从被检验的那条
  序列直接算，output 里标来源；报 z 前先与 `nav.parquet` 自算 σ 对账（纪律㉝的第一次实际命中）。
  副作用读数：`label_days` 扫描（ld 1/3/5/10）真实 z = **−1.84 / −0.50 / −0.23 / +0.11**，
  **整张表判不动**（原以为是 ld1 z=−2.19 显著有害）。复现 `artifacts\_tmp\recal_z.py`。
- **ridge 腿被「全特征有限」规则饿死：`--model both` 实际是 96% 手 LGBM（§70.58，缺陷 EI；2026-12-06 已修）**：
  `stacking/model.py` 的 ridge 腿要求**全部特征有限**才保留该行，56 个特征联合覆盖率
  `0.95⁵⁶≈4%` ⇒ ridge 折内 `n_train` 只有 lgbm 的 **4.2%**（76,975 vs 1,827,112），
  名义 Ridge+LGBM 集成、实际 95.8% 样本只有 LGBM 打分。**修复**：`ridge_fill()` —— 缺失填 **0**
  （截面 zscore 下 = 当日中位，有序数含义）+ 覆盖率门限 `RIDGE_MIN_FEATURE_COVERAGE=0.80`，
  `serve` 与训练同值同函数。**取证**（唯一变量；**lgbm 四折 `n_train`/IC 逐位相同** = 口径守卫）：
  ridge `n_train` 76,975→**1,817,644**、97,706→2,385,052、114,137→2,994,730、125,889→3,575,299；
  ridge IC **4/4 上升** 0.0474→0.0841 / 0.0611→0.0915 / 0.0295→0.0668 / 0.0571→0.0911
  （已与 lgbm 同量级）。净值层（469 天同窗）超额 **−6.29%→+6.56%**、绝对 −7.31%→+4.89%、
  夏普 −0.100→+0.311，差值 HAC **t=+1.66**、单臂 z 只有 ±0.23 ⇒ **净值层判不动**，
  该改的理由是「修实现缺陷 + 折内 IC 4/4 同向（宽截面 5,000 名 × 120 天读数）」，不是挑参数。
  **新纪律㉟**：任何「多腿/集成/both」开关先量各腿**实际样本覆盖**，报一条腿的 `n_train`
  必须同时报另一条腿的；**㊱** 跨臂 A/B 必须能指出一个「逐位相同」的守卫量，否则不可归因。
  复现 `artifacts\_tmp\ab_ridgefill.py`；run `20261206_133208`（新）/`20261206_121740`（对照）。
- **风格中性化降不了超额跟踪误差：`σ_excess` 不是风格 β 给的（§70.59，2026-12-06，假设已证伪）**：
  §70.53 卡在分母、§70.30 已堵死「提高名数」，于是试「选股前把 score 对池内风格暴露中性化」
  （`core/risk_model.build_exposures` 4 风格代理 + 申万一级哑变量共 34 列 → `neutralize` 逐日
  OLS 残差）。四窗两臂（臂 A z 与 §70.53 **逐位相同** = 口径守卫）：**`σ_excess` 四窗只变
  −0.6~+3.0pp，分子 −7.88~+4.14pp、差值 HAC `|t|≤0.57` ⇒ 四窗全判不动** ⇒ **假设证伪**。
  机制：超额方差来自**约 10 只票自身的特质离散**（`σ_excess` 35~43% 只比单票波动 45% 低一档），
  中性化改「选谁」改不了「被选中那批票有多散」。**结构性推论**：`σ≈37%` 时 T=3.07 年要 `z=2`
  需超额 **≥42.8pp/年**（现有的 2.1 倍），或窗口拉到 **9.5~13.7 年** ⇒ **在当前 σ 结构与数据右端下
  「显著为正的组合层超额」不可达，不是旋钮问题**。**新纪律㊲**：降跟踪误差类假设先做 σ 的方差
  分解（特质/风格/行业）再动分数；**㊳** 表里「Δσ」必须是 `σ_B−σ_A`，差值序列 σ 单列。
  复现 `artifacts\_tmp\probe_score_neutral.py`（四窗 × 两臂，~9 分钟）。
- **ST 免于 5% 涨跌停判定：`st_mask` 静默失效，超额被高估 6.0~14.5pp（§70.44，缺陷 ED；2026-12-06）**：
  `core/engine/prepare.py` 的 `st_mask` **只有一个来源**（CNE `trading_status`），而
  `_load_st_mask_for` 里 `except (CneUnavailable, Exception): return None` 把失败静默吞掉
  ⇒ 当前环境实测直接抛 `CneUnavailable: CNE trading_status 无数据` ⇒ `build_limit_flags`
  退化用板块 **10%** 判 ST 涨跌停（真实 **5%**）⇒ **引擎以为 ST 涨停还能买入、跌停还能卖出**。
  触发它的第 4 处在 `core/panel_schema.alpha_panel_to_engine_frame`：面板里 `is_st` **覆盖率 100%**
  （ST 占 (票,日) **2.9345%**）却从不带出 ⇒ 引擎拿不到本地表，只能去求取不到的远端源。
  **而策略恰好把 ST 买到 5.7 倍**：top10 买入命中 ST **13.66%**、持仓 ST 权重 **14.96%/14.79%**
  （池里 2.6%）、ST 贡献份额 **50.8%/40.0%**。四窗 A/B（同一份分数、只改 ST 判定）差值序列 HAC t =
  **−2.21 / −1.94 / −2.15 / −2.01**、超额被高估 **11.99 / 14.53 / 11.22 / 6.04 pp/年**
  （4/4 同号、3/4 |t|≥2、熊市窗也有 −6.04pp）⇒ **已改默认**（面板 `is_st` 优先 → CNE 后备 → 显式告警）。
  修复后四窗超额 **+12.13% / +15.56% / +17.17% / +5.57%**、HAC t **+0.74 / +0.78 / +0.91 / +0.43**
  ⇒ **正确口径下这四个窗口的超额全部判不动**，改它不是变好，是把此前的乐观读数收回去。
  **受污染读数**：所有**经引擎跑的 top-N 净值口径**超额（§70.39 的 +23.80/+24.53%、
  §70.30 的 10 臂矩阵、§70.25 那些组合层 z）一律偏乐观 6~14.5pp；
  **例外：§70.32 的 −10.29% 已实测复现**（探针补读 `is_st` 后逐位不变，2024H2 这个 6 个月
  子窗口里 ST 判定不是约束，ED 的量级来自 2 年窗累积的少数几天）⇒ **§70.32 不必换算**；
  **不受污染**：§70.36–§70.42 的**池减尾等权**系列（探针层截面前向收益，**不做涨跌停判定**）
  ⇒ **负侧产品的结论全部站得住**。顺带定案两条「不是缺陷」：`limit_down` 卖出口径本来就对
  （`core/execution.py:180/225` 有「跌停卖不出」，拒单里看得到 13/7/2/8 次，先前「传入却从不使用」
  是看漏 adapter 层）；除权日被误判跌停 1,478 次（占全部跌停标记 **24.4%**）但换成复权价后
  四窗**逐位无差异**（top10 只撞上 2/1 次）⇒ 只记录，等 EC 正解一起做。
  **新纪律**：①`return None` 式降级**必须在调用处留一行可见告警**；②对每个 mask/flag 变量先问
  「**本地表里有没有**」；③**先算超配倍数，再决定要不要细查那类的判定逻辑**。
  复现 `artifacts\_tmp\probe_ed_windows.py`（四窗 A/C + 差值 HAC，~55 秒）、
  `probe_st_ab.py`、`probe_st_contrib.py`、`probe_stmask_limit.py`、`probe_ed_after.py`；
  回归 `tests/test_engine_st_mask.py`。
- **ED 在 UI 链路上曾是空转：面板 `is_st` 在 2018–2024 全为 0（§70.67，缺陷 EQ；2026-12-06 已修）**：
  「列覆盖 100%」不等于「值覆盖」——`data/quant_dataset/<Y>/<Y>/day/stock_daily.parquet` 的 `is_st`
  在 **2018–2024 每年 `is_st=1` 行数为 0**（另有 5.2~7.8 万 NULL/年），`up_limit`/`down_limit`
  **同区间 100% NULL**（反推 ST 的路也堵死）⇒ `_st_mask_from_panel` 判据是「列存在且非 NaN」
  ⇒ **全 0 通过**、返回全 False 掩码、同时挡住 CNE 后备源 ⇒ 引擎对所有票按板块 **10%** 判限。
  ED 的四窗量级（6.0~14.5pp）是**直接读 α 面板缓存**（`panel_v11_3af83473db603745_all`，
  `is_st` 来自 Tushare `stock_st`）量出来的，**UI 页面链路拿不到那份标记**。
  **修复两处**：①`core/data/panel.py` 新增 `_backfill_is_st`（duckdb 列投影按 `(date,code)` 取
  `max(is_st)`，缓存目录 `QUANT_PANEL_CACHE_DIR` → 仓库根 → **上一层仓库根**），**接进
  `_load_panel_pg_parquet` 与 `cne_reader.load_stock_daily` 两条 loader**（纪律㊻ 横扫）；
  ②`prepare._st_mask_from_panel` 的退化判据从「有列」改成「**掩码里有 True**」，全 0 按缺值处理并
  打可见告警。**取证**：2023-06 / 2024-06 / 2025-06 的 ST 占比 **0→2.69% / 0→2.88% / 0→3.35%**
  （ST 名数 177/183/212），与 α 缓存逐点一致率 **1.000000**（配对 9.96w/9.68w/10.27w 行）；
  引擎入口 spy 实测 `is_st 分布 = {0: 408,741, 1: 8,694}`、掩码非退化、无告警。
  **覆盖边界**：α 缓存最早已到 **2019-10-08** ⇒ **2018-01~2019-10 仍无替代源**（会走告警 + 板块近似）。
  **三条新纪律**：㊼ 跨探针借参数前先对齐「换手 / 池等权 / 年化」三个指纹，**两臂逐位相同就是探针
  没接上变量的指纹**（本次 `probe_eq_ab.py` 因此作废，不得引用）；㊽ 「列覆盖」必须与「值覆盖」
  分开清点，`n_null` 与 `sum(x>0)` 同时报；㊾ 修完口径缺陷要问「**这条链路拿的是哪份素材**」，
  引擎拿不到本地表时会去求远端源，而远端源失败是静默的。
  复现 `artifacts\_tmp\probe_eq_verify.py` / `probe_eq_spy.py`；回归 `tests/test_panel_st_backfill.py`（7 项）。
- **EQ 的回填把「合并」写成「覆盖」，缓存右端之外静默清零（§70.78，缺陷 FA；2026-12-06 已修）**：
  `_backfill_is_st` 第一版直接 `merged["is_st"] = 缓存值`，两处错：①**语义错**——`is_st` 是二值事实，
  两个来源该取**并集**（谁说是 ST 就是 ST），覆盖会让「面板有标记、缓存缺格」的交易日被抹成非 ST
  （2026-06-01~12-04 面板独有 **229** 格、2026-01-01~06-30 **123** 格）；②**静默清零**——缓存右端
  （实测 `d0ce05c8` 到 2026-11-25）之外的交易日整列被写成 0，看起来「有值」实则「没数据」，
  且不再告警。**修法**：`own | cache` 布尔并集（先各自 `>0.5` 再 OR），并**按请求区间 vs 文件实际
  覆盖区间**判缺口、打可见告警（`缺陷 EQ`）——只要缓存没覆盖就告警，即使面板自带值为全 0
  （全 0 不可信，EQ 已证 2018–2024 恒为 0）。**被否掉的第三路**：想用 `up_limit` 反推 ST
  （`pct=5.0` 桶 100% 是 ST），但 `up_limit` 与 `is_st` **同寿命**（2026 都止于 2026-08-14、
  尾部 100% NULL），且板块带宽规则在 96.4 万非 ST 格里只多标 **184** 格 ⇒ 不引入，删掉死代码。
  **覆盖边界仍在**：缓存最右端之外、2018-01~2019-10 尾部无本地 ST 源，只能告警——真修是
  **重建面板缓存到 `end=2026-12-04`**（这是数据活，不是代码活）。
  **两条纪律**：53 多来源同义标记先定语义（**并集/交集/优先级**）再写代码，二值事实默认并集；
  54 「有值」必须与「覆盖」分开报——凡按时间区间拼接的外部数据，都要显式比 `请求区间 ⊂ 文件区间`，
  否则缺失会被写成合法取值。
  复现 `artifacts\_tmp\probe_eq_merge.py`（真实缓存并集 + 尾部告警）/ `probe_fa_span.py`；
  回归 `tests/test_panel_st_backfill.py`（7 项，含 `test_backfill_keeps_panel_own_st_flag`）。
- **页面/API 回测的调仓规则与交付门禁不是同一套（§70.79，缺陷 FB；2026-12-06 已修）**：
  `no_trade_band` / `buffer_ratio` 在 `backend/routers/backtest.py` 的请求模型里**一个字段都没有**
  （修前 grep 命中 **0**）⇒ 页面一直吃 `core/engine/config.py` 的 dataclass 默认 **0.0 / 0.0**
  （严格 top-N、每次重排），而交付门禁 `EngineGateCriteria:356-357` 与 docs 全部头条 A/B
  （`probe_ec_engine.BASE`）是 **0.50 / 0.25**。同族缺字段还有 `position_scale` / `max_swaps` /
  `reject_fallback` / `sell_down_to_target` / `weight_band`。
  **三窗实测（`probe_fb_band0.py`，只改 band）**：量产口径 vs 页面旧口径 年化
  **+14.41 / +3.76 / +3.21 pp**、年费率 **−0.83 / −1.75 / −1.11 pp**、换手
  0.211→0.202 / 0.107→0.089 / 0.154→0.137，**3/3 窗同向为正且毛超额都变高**（成本降、收益不降）；
  拒单 697/2697/4461 → 280/475/1378，名数几乎不变（9.94→9.62、10.00→9.90）⇒ 差别全在「换不换」
  不在「买不买得起」。差值 HAC t 只有 **+0.58~+1.66（0/3 窗 ≥2）** ⇒ 量级判不动，
  走纪律⑨「多窗同向」通路，与 §70.46 同性质；探针面板缺 `adjfactor`（EC 未生效），
  对高换手臂更不利 ⇒ 量级对 0.25 臂保守。
  **修复**：`core/trading_config.py` 新增 `BACKTEST_BUFFER_RATIO=0.50` /
  `BACKTEST_NO_TRADE_BAND=0.25` / `BACKTEST_SELL_DOWN_TO_TARGET=False`；两个请求模型补 7 个
  （对比页 4 个）字段；**6 条引擎调用点全部透传**（backtest/compare/quantstats × 股票/基金）；
  `core/fund_engine.py::run_fund_backtest` 补 `buffer_ratio` 并转交（ET 同族第二次）。
  **引擎 dataclass 默认仍 0.0/0.0 不动**——探针/回归靠它逐位复现旧口径，双口径是故意的。
  前端仍不暴露这些输入（本次只让默认值对齐）。
  **三条纪律**：58 双口径必须收口成配置中心常量 + 注释（谁该传哪个）；
  59 **只改默认值不传参 = 空转**（验收看调用点有没有带 kwarg，本条的 AST 结构守卫就是它）；
  60 「页面 = 生产」是断言，要能被 grep 证伪（修前命中数是 0）。
  回归 `tests/test_backtest_router_knobs.py`（6 项）。
- **同一回测页面的「参数扫描」分页跑的是另一套交易规则（§70.80，缺陷 FC；2026-12-06 已修）**：
  FB 只修了主回测/对比两个入口；`/api/backtest/sweep` 的 `factor` / `rolling` 两个模式走
  `core/walkforward.py`，而 `walk_forward_factor` / `rolling_train_test_factor` **连参数都没有**
  ⇒ 恒吃引擎默认 **0.0 / 0.0**，`grep no_trade_band core/walkforward.py` 修前命中 **0**。
  **两折实测（`probe_fc_wf.py`，2024 年切成上下半场，每折从零回测）**：band 0.25 vs 0.00 年化
  **−4.31pp / +14.17pp**（超额 −4.15pp / +17.56pp），**1/2 折为正、`|t|≥2` 0/2** ⇒ 量级不可裁决，
  但**方向随折翻**正说明「两套规则不可互换」；换手 0.196→0.175 / 0.217→0.209、拒单 565→266 /
  717→295、名数几乎不变（9.70→9.73、10.23→9.91）⇒ 差别全在「换不换」。
  **修复**：两个函数各加 `buffer_ratio` / `no_trade_band`，默认取配置中心常量，**三处引擎调用
  全部透传**（`rolling` 的**训练网格段与测试段都传**，只改测试段会变成「用 A 规则挑参数、
  用 B 规则报指标」）；`SweepRequest` 补两个字段并把值写进 `save_run(params=...)`（归档带口径标签）；
  `core/paper/rebalance.py` 因子回放补 `risk_config.buffer_ratio` / `no_trade_band` 两个入口但
  **默认仍 0.0**（`DEFAULT_RISK` 不加键，历史账户重放逐位不变）。
  **有意不统一**（不是缺陷）：`lab_runner.py` / `qweave_runner.py` /
  `alphaagent_service.py::backtest_factor` 是单因子探索沙箱（默认 `top_n=3`，0.5 缓冲位在小 N 下
  语义不同），保持引擎默认；`scripts/` 历史脚本靠 0.0 复现旧读数。
  **两条纪律**：61 「页面族」比「页面」大——修完一个入口的口径缺陷要把**同一路由族的所有入口**
  列出来逐一 grep 对齐；62 同一页面内相邻分页给出不同净值 = 缺陷，**不管哪个读数更好**
  （差值符号会翻，正因如此不能用「取高的那个」来选）。
  回归 `tests/test_walkforward_knobs.py`（6 项）。
- **`industry_cap` 在量产配置下几乎空转（§70.81，缺陷 FD；2026-12-06 已修）**：
  `core/selection.py` 里 `industry_cap` 有三条消费路径，修前只有 `rank_select` 的选股名单
  真的执行；**`build_targets` 的 `last_ordered`（`reject_fallback` 顺延队列）不看上限**，
  buffer zone 拉回的老持仓与 `max_swaps` 补位也不看。而量产配置恰好把这两条变成主路径
  （AGENTS 红线 3：`position_scale<1` 必须开 `reject_fallback`；FB 已把 `buffer_ratio`
  改成 0.50）⇒ **加了 `industry_cap` 和不加，净值逐位相同**（探针两窗各 12 个指标全一致，
  含换手/成本/净值）——参数有值、进日志、就是不生效。第二处：`top_pct` 的 `count` 用
  `len(ordered)`（已按上限收缩过的长度）当分母 ⇒ 双重收缩（10 只 / cap 2 / pct 0.5 返回 2 只）。
  **取证**（`probe_fd_cap.py`：`git show HEAD:core/selection.py` 载入修前实现当 legacy 臂，
  同分数同面板同窗，两臂都 `cap=2` + `reject_fallback=True` + `position_scale=0.6`）：
  修前 ≡ `cap=None`（逐位）；修后单行业最大名数均值 **3.00→2.28 / 3.20→2.39**、
  超 2 天数 **65.8%→30.0% / 82.3%→37.7%**；净值差 **+14.39pp（t+1.63）/ −7.79pp（t−1.34）**
  ⇒ 符号随窗翻、0/2 过 t，**判据是「参数必须生效」不是「改完更好」**。残余超限来自卖出端
  （`sell_down_to_target` 只减不零 + 跌停卖不出），**不在卖出端加硬约束**（会改掉它的语义）。
  **修复**：抽出 `PortfolioBuilder.industry_capped(ordered, limit_count=None)` 单一实现；
  `last_ordered` 走它；buffer/`max_swaps` 之后对 `chosen` 再收口一次（优先序 = 老持仓
  → 已过上限的全序）；`rank_select` 的分母改回 `len(candidates)` + `min(count, len(capped))`。
  **默认口径零影响**（`industry_cap=None` 走原样返回）⇒ §70.62 基线与 §70.53 四窗表不用重跑。
  **三条纪律**：63 参数「有值」≠「生效」，验收要跑「设 vs 不设」的 A/B，**读数一致即空转**；
  64 凡「从全序顺延补位」的地方都要问主队列的约束是否也在（补位只关心「还有没有货」）；
  65 别把两个旋钮塞进同一次改动（第一版直接改流入 buffer zone 的全序，读数变成
  +25.16pp/+1.51pp，混了「行业上限」与「免调带宽」两个效应，收窄后才干净）。
  回归 `tests/test_selection_industry_cap.py`（8 项）。
- **引擎选股从不排除 ST，而生产名单恒剔 ST（§70.109，缺陷 GG；2026-12-06 已修）**：
  `prepare.py` 的 `st_mask` 唯一消费者是 `build_limit_flags`（ST 的 5% 涨跌停带，ED 那处），
  选股侧从来不看它；而生产推分 `predict_ml_composite._apply_st_mask` **默认把 ST 分数置 NaN**
  ⇒ **回测页/交付门禁在实盘买不到的名字上建仓**（策略把 ST 买到 5.7 倍，见 ED）。
  四窗 A/B（同一份分数、只改可买集合，band 0.25）：超额差 **−29.19 / −12.22 / −18.13 /
  −13.86 pp**，**4/4 同号、最长 3.07 年窗 HAC t=−2.49（2/4 窗 |t|≥2）**，名数几乎不动
  （9.92→9.89）；**年化 A 臂与 §70.62 四窗逐位相同**（+132.05/+23.67/+69.21/+31.48%）
  ⇒ 口径守卫通过，只多了「ST 可买性」一个变量（超额列读 `metrics["超额年化"]`，
  **不与 §70.62 的 c2c 基准同表**）。剔除后残余超额 +8.66/+7.17/+5.42/−0.48%，**z 全 <1**
  ⇒ 这条修复不产生可裁决 alpha，只是把记在「alpha」名下的那部分收回去。
  **修复**：引擎 `exclude_st` 旋钮（`config.py` 形参 + `factor_matrix.py` 装配后单一落点置 NaN，
  与生产「score 置 NaN」同语义）+ `st_mask` 构造从 `if limit_flags:` **提出来**
  （否则「要剔 ST × 不要涨跌停」的调用方连标记都拿不到）+ `trading_config.BACKTEST_EXCLUDE_ST=True`
  作页面/门禁默认（**引擎 dataclass 仍 False，双口径故意**，同 FB/FC）+
  `BacktestRequest`/`CompareRequest`/`SweepRequest` 字段与 **6 条调用点**透传 +
  `engine_gate`/`ruler`/`research_spec`/`--gate-keep-st` 链路；
  `walkforward.engine_passthrough` 由 `fields()` 派生 ⇒ 自动获得（纪律 66 的红利）。
  **语义守卫**（`probe_gg_knob.py`，876 天三臂）：B（旋钮）vs C（手工掩分数）净值偏差
  **0.000e+00**、B vs A **3.384e-01** ⇒ 旋钮实现的就是那个口径且不是空转。
  **两条纪律**：76 「可买集合」类开关必须**同时**出现在「回测页/门禁」与「生产推分/实盘名单」
  两条链路（凡见 `_apply_*_mask` / `--keep-*` 先 grep 引擎侧）；77 「标记」与其「消费者」必须解耦
  ——mask 构造写进某个消费者的 `if` 里，第二个消费者出现时它会静默拿不到（纪律 75 的构造版）。
  回归 `tests/test_engine_exclude_st.py`（12 项）。
- **事件腿静默丢弃 4 个旋钮，`max_weight` 从没到过策略类（§70.110，缺陷 GH；2026-12-06 已修）**：
  `/api/backtest/attribution` 的 `AttributionRequest` 从主回测页照抄而来，于是带进 4 个事件腿
  做不到的旋钮。其中 **`max_weight` 是策略类的类属性**（`strategies.py:14/65`，由 `on_bar` 的
  `self.max_weight` 读取），**不在 `run_event_backtest` 签名里** ⇒ 输入框保存成功、归因表一位不变
  （纪律 63）；另 3 个 `amount_q`/`affordable`/`cash_mode` **结构性无对应物**（候选域由策略决定、
  只有现金账本一条撮合路），此前只有引擎里一行 stderr 告警（FH），**读数不带这条信息**。
  **修复**：`_event_strategy_with_knobs` 动态子类落地 `max_weight`（**不改原类**——`EVENT_STRATEGIES`
  来自用户临时模块，改类属性会污染下一次请求）+ `EVENT_LEG_UNSUPPORTED_KNOBS` 常量表**逐项原因**
  （纪律 73）+ `EVENT_LEG_APPLIED_KNOBS` 与引擎形参同源单测 + 响应新增 `caliber` **随读数走** +
  请求要了做不到时可见告警；策略类没有 `max_weight` 时按策略**逐个判**并进 `unsupported`。
  **语义守卫**（`probe_gh_event_knobs.py` 三臂）：覆盖值==类默认时净值偏差 **0.000e+00**、
  0.10 vs 0.30 = **4.765e-02** ⇒ 旋钮真能改组合且不是假阳性。**存量归因表无法回算，只能重跑**。
  **两条纪律**：78 同一字段名在两个分页上有两个含义 = 缺陷（复制请求模型到别的引擎必须逐字段
  回答「有没有落点」）；79 结构性不支持只能「显式不支持 + 随读数返回」，静默忽略的后果是用户
  会得出「这个旋钮没用」并据此改研究路线。
  回归 `tests/test_event_leg_knobs.py`（11 项）。
- **研究总结的「年化超额」一列混着三个量，且 `engine_backtest` 那条腿是死码（§70.111，缺陷 DH；2026-12-09 已修）**：
  `schema._flatten_backtest_metrics` 用 **`setdefault`** 决定胜者 ⇒ `quantile_portfolio`（十分位**组内**、
  不可交易）永远第一，`topn_portfolio` / `engine_backtest` 轮不到；而引擎腿写的是
  `m.get("excess_annual")`，插件真键是 **`annualized_excess_return`**（`plugins.py:412`）⇒ **恒为 None**。
  `setdefault` 还会被 `None` 占位把后来源全挡掉。**存量签名**（`memory_entries` 68,584 行）：
  规范键 1,817 条 / 只有毛值 `long_group_annual_excess_return` **861** 条 / `excess_annual` **0** /
  `*_source` **0** / 嵌套插件字典 **0**（落库当场压平）；375 条并存记录里规范键**恒高 8.99pp**（中位 2.65pp），
  候选库 131 条同时带两口径者 `gate − decile` **−14.49pp**、Spearman **+0.18**、符号不一致 **89/131**
  ⇒ 「按这一列排序」在两套口径间没有共同语言。
  另 **17 条爆表**（`|超额|` 最大 **2400%**、`mdd` 0.996、`sharpe` 4.3~5.5、同记录 `long_group` 同量级）
  是**短窗口年化放大**的退化读数，不是小数/百分数单位混用。
  **修复**：`constants.EXCESS_CALIBERS` / `RETURN_CALIBERS` 作**口径登记表单一真源**（名字+语义+优先级）
  → `_pick` 换掉 `setdefault`（**`is None` 判缺，0.0 是值**，AGENTS 红线 2）+ 三来源各写显式键 +
  `annualized_excess_return_source` 随读数落库（`payload` = 上游自带、不覆盖只补标签）+ 补活引擎腿 +
  `METRIC_SANITY_ABS_MAX=3.0` **只打 flag 不裁剪**；`_compact_metrics` 白名单与 `advisory._RECENT_SORT_EXPRS`
  的 COALESCE 链**全部从登记表派生**（手写第二份必漏第 N+1 个来源）；派生指标（sharpe/回撤/换手）
  **保持原优先级**只修 None 占位。**语义守卫**：新旧排序表达式可解析条数都是 **2303/68,584**、SQL 可用。
  **存量来源不可反推，只能重跑**；净值主体零影响（不碰 `run_backtest`/`run_engine_gate`）。
  **两条纪律**：80 同名列有多个生产者时**先建口径登记表再写落库与排序**；81 「`setdefault` 决定胜者」
  是缺陷形态（它同时表达「第一优先」与「先到先得」，还把「没给」与「给了 None」压成同一状态）。
  回归 `tests/test_memory_metric_caliber.py`（12 项）；复现 `artifacts/_tmp/probe_dh_guard.py`。
- **「组合年换手」这一格存的是**日频**单边换手，被当年值读，差 48 倍（§70.118，缺陷 GQ；2026-12-09 已修）**：
  `schema._flatten_backtest_metrics` 修前是 `("annual_turnover", qp.get("avg_daily_side_turnover"))`
  ——键名说「年换手」、值是**每次调仓的日频单边换手**，差 `244/holding_days`（top10 日频 ≈ **48.8 倍**）。
  生产者 `factor/metrics/portfolio.py:547-579` 里两个量本来都有：`avg_daily_side_turnover`（日频，
  stage_one 换手门的输入）与 `avg_rebalance_side_turnover`（每次调仓，成本口径），年化 =
  后者 × `244/holding_days`。**存量签名**（`memory_entries` 68,584 行）：带 `annual_turnover`
  **1,817** 条，全部落在 **0.0032~1.7959**（中位 0.33、p90 0.90、**`>5` 的 0 条**）、
  `daily_side_turnover`/`annual_turnover_quantile_top_group`/`*_source`/`*_flag` **全 0 条**
  ⇒ 整列都是日频且一条也标不出来。三处消费者全按年读（研究总结列 / 服务端排序 / CSV 导出），
  于是「因子几乎不换手」与 §70.32 的「单边 46 倍/年、费用 8.36%/年」正面矛盾。
  **修复**：`constants.TURNOVER_CALIBERS`（只收年化键）/ `DAILY_TURNOVER_CALIBERS`（日频键，
  含存量 `annual_turnover` 这个「名年实日」历史键）+ `TRADING_DAYS_PER_YEAR=244` 作单一真源 →
  `_annual_turnover_from_rebalance()` 折算（`side<0`、`hold<=0`、非有限一律 `None`；
  **缺 `holding_days` 宁可留空，不拿日频顶替**）→ 规范键只取年化值并写 `annual_turnover_source`，
  旧值原样保留 + `annual_turnover_flag=daily_caliber` + 进程内一次可见告警 → `_compact_metrics`
  白名单从两张登记表**派生** → 排序改读年化键（只在无来源时回落旧值）+ 新增 `daily_side_turnover` 键
  → 前端「日频旧」短标签/悬停说明/CSV 口径列（`metricCaliber` 增返 `flag`：
  超额那列的 `suspect` 是短窗爆表，换手这列是「名年实日」，**两列不能共用标记**）。
  净值主体零影响（不碰 `run_backtest`/`run_engine_gate`）⇒ §70.62 基线不重跑；
  **存量 1,817 条不可回算**（`holding_days` 写库时已压平，没有分母），要真年换手只能重跑。
  **两条纪律**：94 **键名里的单位必须与值的单位一致**——整列 max 1.80 而同项目成本分账说 46 倍/年，
  差一个数量级以上先怀疑单位、别先怀疑策略；95 「缺字段就退出」要**显式留空 + 告警**，
  不许拿相邻口径顶上去（与纪律①是一对）。
  回归 `tests/test_memory_turnover_caliber.py`（21 项）。
- **换手硬门拿「每次调仓」比「日均」门槛，低频档差一个持有期（§70.119，缺陷 GR；2026-12-09 已修）**：
  GQ 的同族第二处，错位长在**判据**而不是落库：`engine_gate` 的硬门与
  `backend/stacking_service.py` 的 `gate_daily_turnover` 都读
  `diag["avg_daily_turnover"] = mean(trades["turnover"])`，而 **`trades` 的行只出现在调仓日**
  （`core/engine/simulate.py:241 if t in exec_set`；免调日写一行 `turnover=0.0`，`:309`）
  ⇒ 量出来的是「每次调仓的单边换手」，比值恰是**持有期**。门槛一侧全是日频刻度
  （`turnover_thresholds_by_freq` daily 0.50 / weekly 0.65 / monthly 0.80）。
  **实测**（`probe_gr_turnover.py`，同一份分数同一 125 交易日窗口、band 0.25、只改 `freq`）：
  daily **0.1615 / 0.1615 = 1.00x**（**逐位相同，偏差 0.00e+00** ⇒ 改动对默认是 no-op，
  §70.62 基线不重跑）；weekly/10d **0.5336 / 0.1110 = 4.81x** ⇒ 拿 0.53 比 daily 档 0.50
  直接误判 `high_turnover`，真实日频只有门槛 **22%**，而门槛本意是「调仓太勤、成本扛不住」。
  daily 档 `per_reb ÷ per_day = 2.12x` 是因为 band 0.25 让 125 天里只有 **59 天**真调仓
  （免调日的 0 也在 trades 里，所以 per_day 的分母是交易日数不是行数）。
  **修复**：`constants.ENGINE_TURNOVER_CALIBERS` / `LEGACY_ENGINE_TURNOVER_KEY` 作单一真源
  （存量键「名日实调仓」**故意留在表外**）→ 算式抽成纯函数
  `engine_gate.turnover_caliber_diag(trades, n_days)` 一次算齐三个口径、`*_source` 只随真值写
  → 硬门改读 `avg_daily_side_turnover` 并把口径落 `thresholds.max_avg_daily_turnover_caliber`
  → 拿不到 `n_days` 时**留空 + 可见告警**，不拿每次调仓值顶日频（纪律 95）
  → `stacking_service` 规范键优先、退化时标 `per_rebalance_legacy`
  → `to_prompt_text()` 与 docstring 文案同口径（原文「调仓口径单边换手」是被证伪的前提）。
  **两条纪律**：96 **「日均」必须能对上分母**——键名带 `daily`/`avg`/`per_day` 的量，写库前
  问一句「分母是交易日数还是行数」；97 **默认档恰好相等 ≠ 没有缺陷**（GR 在 daily 是 no-op，
  「改完一位不差」既是守卫也最容易被读成「不用改」，验收要跑一档非默认参数看倍数关系）。
  存量 diagnostics 只有 legacy 键、不可回算只能重跑；回归 `tests/test_engine_gate_turnover_caliber.py`（13 项）。
- **换手读数的出口丢口径，跨 freq 比较读反方向（§70.120，缺陷 GS；2026-12-09 已修）**：
  GR 只修了**判据**（硬门）与**落库/建议**（`stacking_service`）两条链，legacy 键
  `avg_daily_turnover`（=**每次调仓**单边换手）在**读数出口**仍被当「换手」直读，共四处：
  `engine_gate_full_pool.py:307`（全池落盘）、`train_ml_composite.py:1342`（头条打印）、
  `select_ml_exec_params.py:185`（写 `exec_params.json`）、
  `compare_alpha158_vs_selfmining.py:72`（两臂对比表）。**单 run 无错，跨 freq 就量纲不同**：
  同一份分数同一窗口，legacy 读成「weekly ÷ daily = **3.30 倍**」（周频更费），
  日频口径是 **0.687 倍**（周频每天少换 31%）⇒ **方向相反**，`244/52 ≈ 4.7` 就是持有期本身。
  **修复**：读出口收口成 `engine_gate.turnover_fields(diag)`（三档原样取 + `turnover_caliber`
  标签 `per_trading_day` / `per_rebalance_legacy` / `unavailable`；缺值留 `None`、`0.0` 当值，
  并存键里**始终保留 legacy 键**给老读者）→ 四个出口全部改走它，`avg_daily_turnover` 从
  「默认读数」降级为「回溯读数」；`compare` 表**不再「缺日频就顶 legacy」**（纪律 91），
  而是两档各自成列。
  **第五处相反**：`analyze_overlap_slippage.py:149` 的 `avg_daily_turnover × n_yr`（52/244/12）
  **本来就配套**（量纲自洽 = 年换手），不动算式，只补注释 + 回归守卫——**改成日频键却继续乘
  `n_yr` 会让年成本低估 244/n_yr 倍，半修比不修更糟**。
  **两条纪律**：98 **口径标签必须随读数走，不是随文档走**（修完一处口径缺陷要横扫「谁在读这个
  键」，出口每多一个就多一次把旧口径带进下一轮比较的机会，纪律 61 的读数版）；
  99 **「配套的两个量」与「混装的两个量」要分开判**——判断依据不是键名，是这次运算有没有把量纲
  补齐（`每次调仓 × 年调仓次数` 配套；`每次调仓 vs 日频门槛` 混装）。
  本条不碰任何判定与净值 ⇒ §70.62 基线不重跑；存量产物只有 legacy 键、不可反算只能重跑；
  回归 `tests/test_turnover_outlet_labels.py`（15 项）。
- **因子层换手门拿「每次调仓」撞「日频」门槛，慢档被量纲误杀（§70.121，缺陷 GT；2026-12-09 已修）**：
  门槛表 `turnover_thresholds_by_freq` **一直是日频刻度**（daily 0.50 / weekly 0.65 / monthly 0.80），
  但 2026-10-04 的一次「按 label 持有期对齐」把**四个消费者**改成读 `avg_rebalance_side_turnover`
  （每次调仓）：`delivery_checker.stage_one_stats`（submit 路径）、`mcp_server.tools._gate_fails`、
  `harness_mine._flags`、以及 prompt 三处红线文案（`behavior_rules` ×2 / `data_calibration` /
  `turnover_budget`）⇒ **门槛没跟着改，等于丢掉一个持有期**。候选库实测（144 条双口径记录）：
  比值 `per_reb/per_day` 中位 **2.82**、p75 4.15、**最大 14.01**；频率分布 monthly 86 / weekly 55 /
  daily 3（**绝大多数在慢档**）；同一批记录「超门」结论相反者 **weekly 74/144（51.4%）、
  monthly 66、daily 63**；样本 `liq20_w097_tsm50` 日频 0.0489 vs 每次调仓 0.6853（**14 倍**）。
  **修复**：`delivery_criteria.daily_side_turnover(metrics, keys=...)` 单一判据出口（只读日频、
  返回 `(value, "per_trading_day"|"unavailable")`、拒 NaN/±inf、仅剩调仓口径时打**一次**可见告警）
  + 口径常量 `TURNOVER_GATE_METRIC` / `TURNOVER_GATE_CALIBER` / `TURNOVER_DIAGNOSTIC_METRIC`
  + 三处代码消费者全部改走它（`fail_reason` 指标名与判据同源，调仓口径以「诊断（不参与判定）」附后）
  + **「不可判定」统一按保守拒绝**（此前 `delivery_checker` 是「无数据不误伤 pass」、
  `harness_mine`/`tools` 是 fail ⇒ 同一个门在两个入口给出相反结论，纪律 61 的判据版）
  + prompt 三处文案改回日频并标注调仓口径仅诊断。
  **两条纪律**：100 **门槛是二元组（数值 + 单位）**，改口径必须两端一起改，验收方式是拿同一批记录
  跑两种口径看差异条数（差异条数 = 缺陷暴露面）；101 「这个门槛看起来太严」**不是换读数的理由**
  ——先问门槛表按哪个刻度定的，分档表本身就意味着慢档已放宽过一次（用「哪个更容易过」挑口径 =
  用结论反推判据）。
  `enforce_turnover_gate` 默认仍 `False`（2026-10-26 ML 终局）⇒ §70.62 基线不重跑；存量记录
  不可反算，只能重跑 `rescreen_candidate_pool.py`；回归 `tests/test_engine_gate_buffer_band.py`、
  `tests/test_turnover_passthrough.py`、`tests/test_submit_metrics_cache.py`、
  `tests/test_prompt_consistency_audit.py`。
- **模拟盘跑的是另一套调仓规则（§70.112，缺陷 GI；2026-12-09 已修）**：FB（§70.79）把回测页
  默认调仓规则对齐到量产口径 `buffer_ratio=0.50` / `no_trade_band=0.25`，模拟盘没跟上——
  `core/paper/storage.py::DEFAULT_RISK` 里**根本没有这两个键**（修前 10 个键），而三条读取路径
  都写成 `{**DEFAULT_RISK, **(acc.get("risk_config") or {})}`（`account.create_account` 建档时
  就把合并结果**存进** risk_config，`rebalance` 两处重放）⇒ **建档时就没有 ⇒ 存档永远不带
  ⇒ 每次重放恒回落 0.0/0.0**（严格 top-N 每次重排），而回测页/交付门禁是 0.50/0.25。
  **同一份参数两套规则，请求/存档/响应三方都不带这条信息**，唯一症状是两条净值曲线对不上
  （纪律 63 的静默版）。量级不用重测：FB 三窗只改 band 年化 **+14.41/+3.76/+3.21 pp**、
  年费率 −0.83/−1.75/−1.11 pp、拒单 697/2697/4461→280/475/1378，差值 HAC `|t|` 0/3 ⇒ 走
  纪律⑨「多窗同向」通路。**模拟盘侧无法回算**：本机 `list_accounts()` 返回 0 个账户，
  存量账户口径不可反推。
  **处置三条**（理由都不在「哪个读数更好」）：①`DEFAULT_RISK` 显式登记两键但**默认仍 0.0**
  ——模拟盘每次都「从起始日全量重放并整体重写状态」，改默认 = **重写已发出的历史成交**；
  ②**新账户**写入量产口径（`NEW_ACCOUNT_RISK_CALIBER`，合并顺序 `{**DEFAULT_RISK,
  **NEW_ACCOUNT_RISK_CALIBER, **risk_config}` ⇒ 显式值优先、`0.0` 是值）；
  ③`storage.risk_caliber()` 读**与撮合完全相同的合并顺序**，把
  `{buffer_ratio, no_trade_band, backtest_default, matches_backtest_default, differences}`
  挂到**每条账户读数**（`_acc_row`）与**每条重放返回**（`_run_one`，含 error/skipped/dry-run），
  不一致时打可见告警「该账户净值与同参数回测不可同表」；事件腿没有这两条规则 ⇒ 显式 `None`
  + 一句原因。参照值单一真源 `trading_config.BACKTEST_*`，`rebalance` 不再就地 `.get(k, 0.0)` 猜口径。
  **取证**：`artifacts/_tmp/probe_gi_before.py`（只读，AST 取 `DEFAULT_RISK` 键集合）
  `71b7035f` **10 键/两键全 False** → 工作区 **12 键/两键全 True**；新账户建档落库测试；
  `rebalance.py` 里必须出现 `buffer_ratio=caliber["buffer_ratio"]` 且不许复活
  `float(risk.get(...))` 写法。
  **两条纪律**：**82** `{**默认, **配置}` 合并出来的 dict 里**默认值就是口径**——新增一个
  「决定行为」的键必须同时显式登记默认值 + 把参照值指向配置中心，否则「缺键」会被读成
  「这个功能不存在」，且没有任何一处能 grep 到；**83** **重放式系统改默认 = 改历史**，
  要对齐新标准只能落在「新对象」（新账户/新 run），老对象只能**标口径 + 告警**。
  **残余**：前端建户表单仍不暴露这两个输入（`weight_band` / `max_swaps` 同族）。
  回归 `tests/test_paper_caliber.py`（现 15 项，GJ 又加了 5 项）。
- **模拟盘的可买集合与记账口径压根没接进引擎（§70.113，缺陷 GJ；2026-12-09 已修）**：
  `core/paper/` **全目录** grep `exclude_st` / `adjust_corporate_actions` / `bench_basis_cash`，
  修前命中 **0** ⇒ 模拟盘两条腿都吃 `core/engine/config.py` 的 dataclass 默认：
  **`exclude_st` 恰好是 `False`，而回测页/门禁是 `True`（GG，§70.109）⇒ 模拟盘在实盘买不到的
  名字上建仓**；另两项（`adjust_corporate_actions=True` / `bench_basis_cash="close"`）只是
  **「碰巧等于引擎默认」**——账户想把 `bench_basis_cash` 写成 `"open"` 复现旧读数时被静默丢弃
  （纪律 63），且下次谁动一次 dataclass 默认，模拟盘就静默漂移（GI 的形态）。
  **量级就是 GG 的四窗**（同引擎、同分数、只改可买集合）：超额差 **−29.19 / −12.22 / −18.13 /
  −13.86 pp**，4/4 同号、2/4 窗 `|t|≥2`（最长 3.07 年窗 HAC t=−2.49）；策略本身超配 ST 5.7 倍
  （ED）。**存量不可回算**：本机 paper store **0 个账户**（纪律 83）。
  **处置三条（与 GI 同构）**：①`DEFAULT_RISK` 登记三键，取值 = 引擎 dataclass 默认
  （历史重放逐位不变，登记的意义是可 grep + 可覆盖）；②`NEW_ACCOUNT_RISK_CALIBER` 随参照口径
  扩到 **5 键** ⇒ 新账户 `exclude_st=True`，与页面/门禁/生产名单同口径；③`risk_caliber()` 扩到
  5 键并**按类型比较**（新增 `_caliber_value`：布尔键不许被 `float()` 抹成 1.0、字符串键不许崩），
  `rebalance.py` 的告警改成遍历 `differences`（不再硬编码 `:.2f` 两个键，否则布尔/字符串会崩）。
  **参照值单一真源**：`trading_config` 新增 `BACKTEST_ADJUST_CORPORATE_ACTIONS=True` /
  `BACKTEST_BENCH_BASIS_CASH="close"`（此前这两项只在引擎 dataclass 里，paper 层无参照物）。
  **落点（纪律 59 的验收对象）**：因子腿 `run_backtest` 三个 kwarg 全部来自 `caliber`；事件腿
  `run_event_backtest` 显式传 `bench_basis=` / `adjust_corporate_actions=`（这两个形参**一直存在**，
  模拟盘从没传过）；事件腿**没有** `exclude_st` 落点（候选域 = 传入 `codes`）⇒ 按纪律 79
  **显式 unsupported + 逐项原因**随读数返回（`caliber.unsupported`）。
  **语义守卫**（`artifacts/_tmp/probe_gj_paper.py`，spy 替换 `core.engine.run_backtest`，
  不加载真面板）：A 历史账户 → 引擎收到 `False/True/close`、`match=False`；B 新账户 →
  `True/True/close`、`match=True`；C 显式老口径 → `False/False/"open"` ⇒ **`False` 与 `"open"`
  都是值**（AGENTS 红线 2 的字符串版）。
  顺带订正一条过期断言：`tests/test_walkforward_knobs.py` 原断言 `"no_trade_band" not in
  DEFAULT_RISK`（FC 时代写法），GI 登记两键后就过期了 —— 改成断言**取值仍是 0.0**。
  **两条纪律**：**84** 「页面族 = 回测页 + 门禁 + **模拟盘** + 参数扫描」，修可买集合/调仓口径
  必须**逐族 grep 落点**（GG 修了前两个，模拟盘才是唯一真花钱的链路）；**85** **「碰巧一致」不是
  口径**——靠「对方默认值刚好等于我的」维持的一致性，下次改默认必然静默漂移，凡这类项
  **要么显式传参、要么在配置中心立常量**。
  回归 `tests/test_paper_caliber.py`（15 项，GJ 新增 5 项）。
- **超额的分母没有留痕：基准口径不传、基准指标不落盘（§70.115，缺陷 GN；2026-12-09 已修）**：
  `run_engine_gate` 调 `run_backtest` 时**不传** `bench_basis_cash` / `adjust_corporate_actions`，
  靠引擎形参默认 `"close"` / `True`（GK 同族，纪律 85/86）；`eval_params` / `ruler` 里也没有这两个
  标签 ⇒ 改 `trading_config.BACKTEST_BENCH_BASIS_CASH` 对门禁零影响、归档答不上「超额相对哪个
  估值边界」。另一半：`run_engine_gate` 早就算好 `bench_metrics` 并返回，`submit._gate_caliber_patch`
  **一个键都没打包** ⇒ 实测 `factorzoo/candidate_main` 152 条里 `engine_gate` 133 条、
  `engine_gate_ruler` 11 条、**`engine_gate_bench_metrics` 0 条**、`ruler.bench_basis_cash` 0/11；
  `stacking/*/report.json` 96 份里 `gate` 94 份，`bench_metrics`/`ruler`/`eval_params` 各 8 份、
  `bench_basis_cash` 0/8（BU 只挂了 `bench_annual`，等于「只落分母的一个数字」）。
  **量级**：o2o→c2c 让 σ(超额) 差 **32.84%/年**、`corr=+0.257`、短窗几何年化差 **13.8pp**（§70.62），
  且不可换算 ⇒ 分母不可追溯的超额不可复核（同 DL / EH 性质）。
  **修复**：`policy` 副本后快照 raw 值 → 缺键回落 `trading_config.BACKTEST_*` → **显式进 `bt_kwargs`**；
  `eval_params` 无条件写两值 + `*_source`（`policy`/`config_center`）；`ruler` 同框加两键；
  `_gate_caliber_patch` 键表加 `("bench_metrics", "bench_metrics")`（前缀变体自动得 test 段键，
  `None`/`{}` 不写空键）。**默认值未变 ⇒ §70.62 基线不重跑**（回归断言缺键臂 == 显式默认值，
  5 项指标 + 基准总收益 0.0 偏差）；存量记录不回填，要看基准指标只能重跑。
  **两条纪律**：**88** ratio 型读数（超额/IR/Calmar/换手率/胜率）落盘时**分子与分母的口径与指标
  都要同框**，只落「分母的年化」不算（㉞ 的落盘版）；**89** `_gate_caliber_patch` 这类**打包器**的
  键表必须是显式登记表——DL 加 `ruler`、CY 加 `eval_params`、GN 加 `bench_metrics`，同一张表
  漏了三次，每次都表现成「数字都在、尺子丢了一半」。
  回归 `tests/test_engine_gate_bench_caliber.py`（10 项，含 kwargs 捕获与 `close` vs `open` 非空转）。
- **口径登记表只接了「落库 + 排序」，读侧仍跑手写回落链（§70.116，缺陷 GO；2026-12-10 已修）**：
  DH 把年化超额收口成 `EXCESS_CALIBERS` 登记表，接了两处——落库（每来源写显式键 + `*_source`）
  与**服务端排序**（`_RECENT_SORT_EXPRS` 从登记表派生 COALESCE）。**读侧没接**：研究总结的单元格
  和 CSV 导出各带一份 `entry.metrics?.annualized_excess_return ?? entry.metrics?.long_group_annual_excess_return`
  ⇒ 缺规范键就落到**最乐观那一档**（毛值十分组），界面从不显示来源。**同一列排序按一把尺子、
  显示按另一把**。存量（68,584 行）：`*_source` 覆盖 **0**、能显示但规范键为空 **486**、
  `long_group` 861、`excess_annual` 0、显式键组合只有 `{"long_group": 486}`。
  **修复**：`schema.annotate_metric_calibers`（按同一张登记表补规范键 + `_source`；`None` 才是缺值、
  `0.0` 是读数；规范键有值无标签标 `unknown`**不反推**；`|值|>3.0` 只打 `_flag=outlier` 不裁剪）
  接在 `_hydrate_entries` 的两个出口；前端 `metricCaliber` **只读规范键**（不再写第二条回落链，
  未登记标签原样透出）+ 常驻 `.summary-caliber-tag`（门禁/组合/组内/毛值/上游/未标）+ CSV 增
  「年化超额口径」列。**净值主体零影响 ⇒ §70.62 基线不重跑**；存量 1,817 条来源不可反推，
  只能标「未标」，**要真标签只能重跑**。
  **两条纪律**：**90** 一张口径登记表有**四个**消费者——落库、排序、**显示**、**导出**，四处
  接线同时写、各留一条回归（DH 只接了两处，最难发现的「排序≠显示」就活下来了）；
  **91** `?? <另一个口径的键>` 是口径混装的最小形态，回落链只允许在**同一口径内部**表达缺失。
  回归 `tests/test_memory_excess_caliber_read.py`（21 项，含白名单覆盖登记表、`0.0` 不吃、
  `unknown` 不冒充 `engine_gate`）。
- **因子库的「超额年化」根本不是策略读数（§70.117，缺陷 GP；2026-12-10 已修）**：
  `backend/alphaagent_service.py::_portfolio_view` **固定**从 `metrics.quantile_portfolio`
  取 `top_group_annualized_return/_excess_return/_sharpe` 摊平成因子库的
  「组合年化/超额年化/夏普」，而研究总结走 `EXCESS_CALIBERS`（`engine_gate` 优先）
  ⇒ **同一字段名在两处指两个量**：组内十分位**不可交易**（无整手/无拒单/无带宽），
  门禁是 `run_engine_gate` 真跑引擎。候选库 131 条同时带两口径：组内中位 **+7.50%**（129/131 为正）
  vs 引擎中位 **−9.35%**（40/131 为正），`engine − decile` 中位 **−16.47pp**、
  **89/131（67.9%）符号翻面**；单条样本 +15.22%→−3.53%、+30.76%→−5.58%、+29.59%→−32.16%。
  同族两处：`FactorLab.vue` 导出候选 JSON 把组内值写成规范键**不留来源**；CSV 列名是裸
  「超额年化」**无口径列**。**修复**：`_portfolio_caliber_blocks` 从登记表派生四档
  （顺序即优先级、`is None` 判缺、NaN 视同缺、派生指标不跨档混装）+ 三条读路径
  （candidate/production/detail）统一走 `annotate_metric_calibers` 落 `_source`/`_flag` +
  `portfolio_calibers{label:block}` 原样返回 + 前端「组合年化/超额年化」两列常驻口径标签
  与两列 CSV 口径列 + 实验室导出自报来源。**净值主体零影响 ⇒ §70.62 基线不重跑**；
  152 条里 133 条数字变（标签「门禁」）、15 条只有组内、4 条只有毛值。
  **两条纪律**：**92**「同一字段名由两个后端函数分别赋值」比「两个前端回落链」更深，
  修它必须落到**唯一事实源函数**；**93** 一个读数要带三样东西——值、**来源标签**、口径字典。
  回归 `tests/test_library_excess_caliber.py`（16 项）。
- **Brinson 归因同时踩两个口径坑（§70.68，缺陷 EP；2026-12-06 已修）**：`core/attribution.py`
  ①**位置错位**——`dates` 被 `dates[dates.isin(cal)]` 过滤，而 `weight_history` 仍按原位置配
  `dates`（`backtest.py` 只用长度相等做守卫）⇒ 任一「全池无行」的交易日都会让权重整体前移；
  同时 `close_mat[t0]/[t1]` 又用 `cal` 的位置去取，两个坐标系不同长 ⇒ 同样错位。
  **全程无异常、无告警**，输出一张看起来正常的归因表。②**未复权收益**——`rets = close[t1]/close[t0]−1`
  用原始价，除权月跳空被当真亏（EC 的同型漏项，纪律㊷）。**修复**：单一「label → 位置」坐标系
  （`dates` 原样保留，价格/因子 `reindex(index=dates)`，区间端点取「月内首个/末个有有效价的位置」）+
  与引擎同一套总回报换算 **`(1+ret)×r − 1`**（`r = adjfactor[t1]/adjfactor[t0]`，**不是 `ret·r`**，
  见缺陷 EM）；面板无 `adjfactor` 时打可见告警并按面板价算（qfq 回退路径无需换算）。
  **取证**（α 面板缓存 2024-05~07、8 只票、同一份权重两臂）：逐月 `max|Δcombo_ret|` =
  **+0.66% / +1.65% / +3.15%**，最大格 `600519.SH` 7 月 **raw −1.2705% vs 总回报 +1.8785%**；
  归因是**行业格**口径（一格 1~5 只票），单个事件在格内权重 20~100%，不像宽截面探针被平均掉
  ⇒ **存量归因读数不能换算、只能重跑**。**两条新纪律**：㊿「位置语义」与「标签语义」不许混用
  （两个序列长度相等是必要条件不是充分条件，中间夹 `isin/dropna/unique` 就是静默错位）；
  51 归因类派生报表必须与净值同口径，否则「三效应加总 ≈ 超额」这个唯一的可信度检查在除权月自动破掉。
  复现 `artifacts\_tmp\probe_ep_attr.py`；回归 `tests/test_attribution_ep.py`（8 项）。
- **模拟盘持仓股数不含企业行为，与净值口径互斥（§70.69，缺陷 ER；2026-12-06 已修）**：
  模拟盘账户是「每次从起始日整体重放引擎」——净值取自引擎 `nav`（总回报口径、含企业行为），
  持仓却从 `trades_detail` 逐笔还原（`_replay_event_positions`）。而除权除息/送转是引擎在
  除权日**开盘前直接缩放 `positions` 股数**（`core/engine/simulate.py:147`），**不产生成交记录**
  ⇒ 回放股数在除权后系统性偏小。合成面板实测（10 转 10、资本 10 万）：成交只有 **5000 股**、
  引擎最终 **10000 股** ⇒ 持仓表乘期末价得 **5.0 万**，而同一账户净值是 **10.0 万**，
  `Σ shares·close` 与 `market_value = equity − cash` 差一半，**全程无异常无告警**。
  **修复**：`_align_shares_with_engine()` —— 因子腿与事件腿两处在落库前用
  `positions_history[-1]` 校正股数，`avg_cost` 按同比例反缩放（保持持股总成本），
  修正只数打可见告警。**不给 `trades_detail` 补虚拟成交**（会污染笔数/换手/费用分账）。
  顺带删掉 `core/paper/rebalance.py` 的 `_compute_targets` / `_execute_rebalance`
  （213 行独立原始价撮合实现、`build_limit_flags` 还漏 `st_mask`、全仓零调用方的死代码）。
  **纪律**：51 的延伸——派生状态（持仓/明细/归因）必须能由 `equity = cash + Σ shares·close`
  反查净值；凡「重放成交量」得到持仓的地方，先问「这条链路上有没有**不产生成交**的状态变更」。
  回归 `tests/test_paper_position_shares.py`（7 项）。

- **场外基金净值把分红/折算跳空记成真实亏损（§70.70，缺陷 ES；2026-12-06 已修）**：
  面板 `FundNavAdapter.build_panel` 只拿**单位净值**（`fund_nav.parquet` 的 `nav` 同当
  `open`/`close`），而单位净值**不含分红**：现金分红是「净值下跌 + 份额不变」，份额折算同理
  ⇒ 每来一次分红净值掉一次且永不回补。全库**没有累计净值**（`data/fund/` 只有
  `fund_fee.*`/`fund_nav.parquet`/`fund_panel.parquet`/`fund.csv`），CNE 只存单位净值且
  「EM 只给最近两交易日」⇒ 历史全窗没法靠换素材解决，这是**缺陷 EC 在基金腿的同型漏项**
  （股票腿有 `adjfactor`，ETF 腿用腾讯 `qfqday` 前复权，基金腿两份都没有）。
  **修复**：`core/assets.py::repair_fund_nav_payouts` —— **在价格矩阵内做前复权**，
  命中日 `ratio = prev/close`、整条尾部 `np.cumprod(ratio)`（跳空后收益路径逐位保留）。
  判据是**双条件**：`ret <= -10%` **且** `ret <= -8σ60.shift(1)`（`FUND_PAYOUT_Z=8.0`、
  `FUND_PAYOUT_VOL_WINDOW=60`，模块常量，改它=改口径）——**真实暴跌会顶高基金自己的 σ60**，
  2015-07/2020-02/2024-08 实测 z<5 ⇒ 不会被当分红削掉。两条歧路都已排除：
  ①**不动份额**（股票腿缩 `positions` 股数那套）——`FUND_NAV_PROFILE` 是 `lot_size=1`、
  `limit_flags=False`、无参与率上限，价格改写不可能扰动成交路径，而 0.01 份精度加缩放
  只会引入取整误差；②**不做单格回填**（`mat.shift(1)`）——那会造出一次 −26% 的假暴跌。
  **取证**（14.97M 行 / 11,944 代码 / 2015-01~2026-12）：2019-10 起 1833×11,813 矩阵命中
  **2,217 次**、最大单日 **−47.8%**；等权买入持有 raw **+45.03%** → 修复后 **+53.02%**
  （736 只读数变化）；全历史 `ret<-10%` 6,540 次、折算指纹（`nav≈1.0`+跌>10%）119 次/86 只；
  同日聚集符合年末分红季（2026-11-03 有 18 只）。**读数边界：绝对收益仍是下界**——
  小额分红（<10% 或不到 8σ）不可识别；持久化正解是**存累计净值**（未做）。
  引擎侧 `prepare.py` 的「面板无 adjfactor」告警已按 `asset_type` 分叉（基金腿改打**提示**，
  不再说「净值会被低估」）。`core/updater.py::rebuild_fund_panel` 继承同一修复。
  **纪律**：㊷（总回报换算）在基金腿的落点；52 的延伸——凡按价格序列反推收益，
  都要问「这份价格里有没有**不体现在价格上**的持有人收益」。回归
  `tests/test_fund_nav_payout.py`（6 项）。

- **基金执行器签名漂移让整条场外基金回测 100% 不可用（§70.71，缺陷 ET；2026-12-06 已修）**：
  引擎 `core/engine/simulate.py:120-135` **无条件**把成本四参数（`spread_bps`/`min_commission`/
  `impact_coef`/`impact_vol`）塞进 `adapter_kwargs`、`:261-266` 又**无条件**透传
  `fallback_list`/`reject_fallback`，股票腿与 ETF 腿都跟进了（DY 那次三处同改），
  只有 `FundNavExecutionAdapter` 留在半路 ⇒ `run_fund_backtest` 在**第一个执行日**抛
  `TypeError: __init__() got an unexpected keyword argument 'spread_bps'`，补掉后立刻
  又抛 `execute_targets() got an unexpected keyword argument 'fallback_list'`。
  **不是读数偏差，是没有读数**：`backend/routers/backtest.py:405/:642/:1238` 三处
  universe 回测此前全走不通。**修复**：①成本四参数**接收并转交基类**但不参与定价
  （场外基金按净值申赎，成本只在申购费/赎回费阶梯），任一非零时打**可见告警**；
  ②补 `fallback_list`/`reject_fallback` 顺延补位（与股票腿同义：队列=chosen+候选全序不在
  `seen`/`targets` 的名字、买满 `len(targets)` 即停、等权 `Σpct/n`、**补位不记拒单**）；
  ③顺带把入口缺失的调仓旋钮透传（`position_scale`/`no_trade_band`/`max_swaps`/
  `reject_fallback`/`sell_down_to_target`/`weight_band`）——此前 AGENTS.md 红线 1 说的
  「唯一有效回撤控制路径」在场外基金上**没有入口**。合成探针：`position_scale` 1.0/0.6/0.0
  ⇒ 期末 nav 1.3868/1.2668/**1.0000**、名数 3.00/**4.59**/0.00（0.0 真是清仓，
  不是被 `or 1.0` 洗成满仓）。**纪律**：适配器接口必须与引擎调用约定**成对演进**——
  引擎每加一个无条件透传的 kwarg，三个适配器都要有**签名回归测试**兜住（本次「补上一个又
  冒出下一个」说明缺的是护栏，不是这一次的修复）。回归 `tests/test_fund_execution_adapter.py`
  （6 项，含 `run_fund_backtest` 端到端）。

- **场外基金腿把 25 个引擎旋钮静默丢弃，连 ET 那句「成本已忽略」告警都不可达（§70.108，缺陷 GF；2026-12-06 已修）**：
  `run_fund_backtest` 修前 **40 个形参**，`BacktestRequest` 暴露 **67 个字段**、其中 **58 个**
  是 `run_backtest` 能吃的口径旋钮 ⇒ 差集 **25 个**在基金 universe 上**没有位置**且**零告警**
  （成本四项 / `chandelier_*` / `adx_filter` / `regime_*` / `industry_cap` / `industry_neutral` /
  `risk_neutral` / `long_short` / `short_*` / `use_screener` / `screener_*` / `min_score` /
  `use_financial`）。pydantic 收下、存档里有值、**净值逐位不变**（纪律 63）⇒ 同一策略换资产类别
  在基金腿上是**静默的假比较**（纪律 62）。**ETF 腿对同类请求是直接报错的**（无成分行业映射），
  同一页面两种资产类别一个炸一个哑 = 纪律 104 的第三次命中。
  **更糟的一处**：ET 给 `FundNavExecutionAdapter` 写了「场外基金按净值申赎，成本四项已忽略」的
  告警，但入口没有这四个形参、路由按旧签名**整组不传** ⇒ **那段告警修前永远不可达**
  （参数有值 + 告警写好，合起来等于零：纪律 59 的告警版）。
  **修复**（披露，不补实现）：①成本四项接进 `run_fund_backtest` 并转交引擎（告警由此可达，
  `nav` 逐位不变是设计约束——基金按净值申赎，成本只走申赎费阶梯）；②新增
  `FUND_STOCK_ONLY_CALIBERS`（印花税两档 / `bench_basis_cash` / `adjust_corporate_actions`）
  作「基金腿结构上不吃」的唯一真源；③路由层 `_fund_leg_unsupported` 的候选集由**结构推导**
  （请求字段 ∩ `run_backtest` 形参 − 真正传下去的 kwargs − 上述常量），不是手挑清单 ⇒
  引擎加旋钮而基金腿没跟上，第二天就自己出现；④三处基金腿调用统一 `fund_kw = dict(...)`
  + 跑引擎**之前**告警；顺手补文件里缺失的 `import sys`（3 处 `file=sys.stderr` 但从未 import，
  只在两条降级分支上 NameError）。
  **为什么那 17 项走「披露」不走「补实现」**：`FundNavAdapter.build_panel` 产出
  `open == close == 净值`、**没有 high/low** ⇒ ATR ≡ 0、ADX 无定义；基金无申万映射、不能做空
  ⇒ 硬接会在退化量上造出假读数（纪律 105：说清是哪个量缺了，比强行接上更接近正确）。
  **默认口径零变化**（成本四项默认 0 ⇒ 无告警，披露对默认请求返回空）⇒ §70.62 基线与
  §70.53 四窗表**不用重跑**；存量基金腿 run 的读数仍有效（这些旋钮本来就没生效过）。
  **三条纪律**：73 「结构性不支持」要声明成常量表 + 逐项说明缺什么量，「未接」要被结构推导
  抓出来，两者都不许靠「默认值是 0」混过去；74 同一旋钮在不同资产类别上待遇必须一致
  （不许一个报错一个沉默）；75 告警写完要问「**有没有一条路能走到它**」——
  「适配器/下游负责告警」的设计必须验证上游真的把参数送下来了。
  复现 `artifacts\_tmp\probe_gf_fund_knobs.py` / `probe_gf_disclose.py`；
  回归 `tests/test_fund_leg_knob_disclosure.py`（21 项，含「完整候选集里吃不到的每个名字都必须有
  说明文案」的结构不变量）。

- **前瞻收益用未复权价，因子 IC/分组价差被企业行为污染（§70.72，缺陷 EU；2026-12-06 已修）**：
  `core/performance.py::forward_returns` = `close.shift(-h)/close − 1`，而 `close` 是
  `prep["close"]`（**未复权原始价**，EC 定的口径）⇒ 除权除息/送转的 ex-date 跳空被当成
  真实亏损，纯噪声地砸进「差组」。**这是 EC 在评价层的同型漏项、EP（归因）的同型第三处。**
  **取证**（α 面板缓存 2023-05~2026-06，748×5,337；`adjfactor` 变动占 (票,日) **0.6962%**）：
  前向收益差 `TR − raw` 均值 1 日 +0.0154% / 5 日 +0.0772% / **20 日 +0.2979%**
  （**恒为正**，后复权因子只累积）；20 日窗 **0.88% 的 (票,日) 被吃掉 5% 以上**。
  **IC 影响很小**（Δ 0.003、相对 <5%），但 **分组价差年化被高估 1.7~2.6pp**：
  1 日 +10.36%→+7.84%、5 日 +19.62%→+17.06%、20 日 +13.77%→+12.05%，三档同号；
  G1 的 5 日读数**由正翻负**（−0.0265%→+0.0683%）——G1 几乎整个由送转票的假亏损构成。
  **修复**：`total_return_close(close, adjfactor)`（`close × adjfactor` 换后复权坐标，
  窗口两端之比即含企业行为的总回报倍数，中间路径不参与）+ `forward_returns(...,
  adjfactor=None)`；`prepare.py` 新增导出 `"adjfactor"`（**水平**矩阵，与 `corp_ratio_mat`
  同源同处理），`factor_matrix.py` 透传给 **5 处** `factor_quality`/`screen_factors`
  调用，`screener._compute_fwd_returns` 复用**同一个** `total_return_close`（不复制实现）。
  **`adjfactor=None` 时逐位等于旧口径** ⇒ qfq 面板（UI 链路已含企业行为）、基金净值面板、
  `adjust_corporate_actions=False` 的读数与 2026-12-06 之前**可比**。
  入口已取证（spy 拦 `factor_quality`，合成面板 120×12 含 10 转 10）：
  `adjfactor is None = False`、`shape=(120,12)`、`prepare→factor_matrix→factor_quality` 通。
  **两条纪律**：①**同步率不是精度**——IC 的 Δ 小到可放过，但 `spread_pa` 把每格偏差**年化
  放大**一个数量级 ⇒ 判「要不要修」看下游怎么用它，不看单点数值；②改计价坐标**保持 NaN
  语义不变**（screener 那条仍用 `pct_change` 的 `pad`，一次只动一个变量）。
  **未做**：**因子本身仍用原始价**（动量/反转/波动率含 ex-date 跳空）——那是因子**定义**
  问题，改它会静默重写全库因子值、让存量 `scores.parquet`/registry 失效，得单独一轮重交付。
  `alphaagent/` 侧 ML 标签**本来就是 `adj_close`**（`alphaagent/data/panel.py:154`），无需改。
  复现 `artifacts\_tmp\probe_forward_tr.py`（全 A 三档 × 三因子）、`probe_eu_entry.py`（引擎入口）；
  回归 `tests/test_forward_return_total_return.py`（7 项）。

- **引擎内置因子用未复权价，动量/波动/突破被 ex-date 跳空污染（§70.73，缺陷 EV；2026-12-06 已修）**：
  `core/engine/factors.py::build_factor_frames` 的全部**价格派生因子**（`mom20`/`mom60`/`vol20`/
  `ma_cross5_10`…`ma_cross20_60`/`brk20`/基金腿 `mdd`/`sharpe`/`sortino`/`nav_stability`）
  直接吃 `close.pct_change(...)`，而 `close` 是**未复权原始价**（EC 定的口径）⇒ 一次
  **10 转 10 让 `mom20` 读出 −50%**：动量因子把它踢到最后、反转因子里吸到最前，`vol20` 被顶到
  分位顶端、`brk20` 假报跌破。**EC 在因子层的同型第四处**（EP 归因、EU 前瞻收益之后）。
  **取证**（α 面板缓存 2023-04~2026-11，864×5,370；`adjfactor` 变动 **0.6444%**）：
  `|差|>5%` 占比 **mom20 0.88% / mom60 2.59%**、符号翻转 0.83% / 1.60%、**十分位换组率中位
  3.20% / 7.00%（最大 42.7% / 51.3%）**，最大偏差格 `mom20` 2023-05-08 `300654.SZ`
  **+0.5567→+1.6647**、`mom60` 2026-06-22 `301319.SZ` **+3.8062→+5.9948**。
  **截面秩相关 0.9977 ≠ 安全**：top-N 动的是尾部名次，秩相关是全截面指标。
  **修复**：`build_factor_frames(..., adjfactor=None)` / `_ensure_ma_cross_factor(..., adjfactor=)`
  在 `close × adjfactor` 上算价格派生因子，**复用** `core.performance.total_return_close`
  （不复制算法）；量价与财务因子不动。三处入口透传：`factor_matrix._default_builder`（回测路径）、
  `result.latest_signals`（**预览路径，另一份独立实现**）、`config.factor_builder` 契约不变
  （自定义 builder 仍收 `(close, am20, turn20)`，语义不静默变）。`adjfactor=None` 逐位等于旧口径。
  入口已取证（spy 拦 `build_factor_frames`）：`adjfactor is not None`、引擎内 `mom20` 送转日为 0。
  **净值层 A/B 判不动**（两窗 × 两因子年化差 −0.24/+13.26/+0.75/−2.77 pp、HAC t −0.19/+1.38/
  +0.55/−0.23）⇒ **改的是「定义错了」，不是「效果变好」**：top-N 只用头部名次，而送转/大比例
  分红的票大量落在流动性尾部。**三条纪律**：①因子层改动的取证位置是**因子值**不是净值；
  ②秩相关对尾部不敏感，top-N 消费方看**换组率/换手**；③「改因子定义 = 全库重交付」只对
  `alphaagent/dsl` 那套因子库成立，`core/engine/factors.py` 不落交付物，改它是局部修复。
  **未做**：`composite` 的成分权重（`am20.rank + vol20.rank`）不变，只改 `vol20` 的坐标。
  复现 `artifacts\_tmp\probe_ev_factor_adj.py`（因子值层）、`probe_ev_engine.py`（两窗 A/B）；
  回归 `tests/test_engine_factor_adjfactor.py`（8 项）。

- **风险模型的截面 z 多除一次「名数」，风格暴露退化成三值变量（§70.74，缺陷 EW；2026-12-06 已修）**：
  `core/risk_model.py::_standardize` 原写 `sd = sqrt(sq/(cnt−1)) / cnt`（**标准差又除了一次名数**）
  ⇒ z 被放大 **cnt 倍**，紧随的 `_winsorize(±3)` 把 **99.9%** 的格子压成 ±3 ⇒ 暴露矩阵变成
  `{−3,0,+3}` 三值符号表，而 `neutralize`（风险中性化选股）、`factor_returns`（逐日截面 OLS）、
  `covariance_from_exposures`+`portfolio_risk_attribution`（风险归因）、面板 `style_state` 列
  （`state_conditional_ic` 分组键）**全部建在这个残骸上**。本项目第一处**纯数学实现错误**：
  下游全不报错、读数看着正常、被消费的量已无信息量。
  **取证**（α 缓存 864 日 × 5,370 票）：截尾占比 **99.93%~99.96% → 0.47%~2.11%**、单日截面
  取值数 **4~10 → 1,264~5,050**、`factor_returns` β 尺度差 **3.4~5.4 倍**（逐日相关仅
  0.75~0.95）、`neutralize(mom20)` 残差 **std 0.0874→0.0330、IC 均值 −0.0134→+0.0766（方向翻转）**、
  归因旧读数 `specific 0.963`+风格加总 <4%（新 `0.772` + 波动 0.098/换手 0.069/流动性 0.048）、
  `style_state` 驱动量 std **×3.65**、canonical 状态码 **10.09% 的交易日换码**（`2→1` 56 天）。
  **修复**：ddof=1 且不再除名数（`cnt≤1` 给 NaN、`sd<1e-12` 归一 1.0），`_winsorize` 不动
  （修好分母后它才是设计里的 3σ 剔除）；同链路顺手修收益坐标——归因原先硬取 `prep["o2o"]`
  而净值走 c2c（EJ 之后的同型漏项），新增 `result._risk_return_matrix(cfg, prep)`（现金支路 +
  close 基准 → c2c，权重连续支路仍 o2o）。**默认回测读数不变**（`risk_neutral` 默认 False，
  `_X_risk` 只在 `risk_neutral and industry_map` 时构建）；受影响的是风险中性化选股、风险归因、
  面板 `style_state`、三个分析脚本。**三条纪律**：①标准化写完立刻查 `std(z)≈1` 与「截尾后
  不同取值数」，比任何净值 A/B 都快；②`_winsorize` 这类压制器把上游错误变成静默错误
  （「99% 落在阈值上」是上游尺度错了，不是特征没区分度）；③派生状态列被跨模块消费时，
  它的定义错误=多处口径错误，按「全库重交付」对待。
  **未做**：面板缓存 `style_state` 仍是旧代码算的（需下一轮重建才生效）

- **`style_state` 的载体也用未复权价，4.85% 的交易日被贴上错误状态（§70.75，缺陷 EX；2026-12-06 已修）**：
  `style_state.py::_state_from_wide`（生产插件，面板 `style_state` 列由它算）与
  `scripts/rotation_phase1_validation.py::_style_beta_from_panel`（canonical 基准）都把
  `mom20`/`vol20`（两个风格暴露）和 `rets`（逐日横截面 OLS 因变量）建在**未复权 `close`** 上
  ⇒ 一次 10 转 10 在 `rets` 里就是一个 **−50% 的杠杆点**，被系统性归给 small / high-vol /
  low-value 三个暴露。**EC 在状态层的同型第五处**（EP 归因、EU 前瞻收益、EV 因子定义、EW 标准化之后）。
  这一列是 `state_conditional_ic` 的**分组键**。
  **取证**（α 缓存 864 日 × 5,370 票，两臂只差 `adjfactor` 一维）：`value_growth_spread`
  可比 842 天，std **0.003495 → 0.003458**（×0.989）、corr **+0.9932**、平均绝对偏差 1.99e-04、
  符号一致率 **0.9774**、**`mean(raw − fixed) = −1.51e-05`（单边，raw 恒低估 value−growth 差）**。
  状态码可比 743 天：**同码率 0.9515、换码 36 天**，raw `{1:68,2:473,3:13,4:189}` →
  fixed `{1:94,2:447,3:21,4:181}`；换码方向 `2→1` **27**、`4→3` **8**、`1→2` **1**
  ⇒ **35/36 单边「成长→价值」**，与那个负的偏差均值同向（**单边换码 = 系统偏差，双向 = 噪声**）。
  **量级比 EC 家族前四处小**（载体是市场级单序列 + 5,370 名宽截面把事件摊薄），
  但它动的是分组键，rotation / 状态持续期 / 切换点全部漂移；**不影响净值**（`style_state`
  不进 `core/engine/` 的选股成交路径）⇒ §70.62 四窗净值基线逐位不变。
  **修复**：`_state_from_wide(..., adjfactor=None)` 内 `px = total_return_close(close, adjfactor)`
  后三处价格派生量全用 `px`；载体构建抽成纯函数 `_style_carrier(px, …)`（**取证位置在因子值
  不在 NAV**）；`load()` 从 `swd` 透传 `adjfactor`、缺列打可见告警；canonical 脚本同改
  （生产插件与权威基准必须一起改，否则「一致率」这个检查项本身失效）。
  **两条纪律**：①一条素材缺陷要按「消费位点清单」逐个清点 —— **下次改价格坐标先 grep 出所有
  `close.pct_change` / `close/close.shift` 调用点**，逐条判「收益率」还是「价格水平」；
  ②**判据是「被消费的位置是不是分组键」，不是「偏差有多大」**（这里偏差只有 std 的 0.4%，
  门口效应把 0.4% 放大成 4.85% 换码率）。
  **未做**：面板缓存 `style_state` 列仍是旧代码算的（与 §70.74 叠加共两个原因），实测它与
  两臂同码率只有 **0.6245 / 0.6420** ⇒ 该列来自另一份 universe / 快照 / 更早一版 `build_exposures`，
  不可由当前代码复现，**须在下一轮面板重建时一起再生**；在此之前 rotation 读数不可引用。
  复现 `artifacts\_tmp\probe_ex_style.py`；回归 `tests/test_style_state_total_return.py`（6 项）。；
  `covariance_from_exposures` 的 `X_mean` 时序均值近似；`style_state.py` 的 `mom20`/`vol20`
  仍建在原始价上（EC 家族）。
  复现 `artifacts\_tmp\probe_ew_risk_std.py`（暴露/β/中性化/归因/`style_state` 五段）、
  `probe_ew_entry.py`（引擎入口，`risk_neutral=True` ⇒ 归因 9 项求和 1.000000）；
  回归 `tests/test_risk_model_standardize.py`（9 项）。

- **卖出印花税按一个常数收全价，减半之后每边多扣 0.0005（§70.76，缺陷 EY；2026-12-06）**：
  `core/trading_config.SELL_COST = 0.00125` 把两个法定项融成一个常数（佣金万2.5 + 印花税万10），
  而印花税**卖出单边**征收、**2023-08-28 起由万10 减半至万5** ⇒ `core/execution.py::_fee(amount, rate)`
  把 0.00125 当「卖出总费率」，**2023-08-28 之后的每一笔卖出多扣 0.0005**，而本仓库所有可信窗口
  都在 2023-05 之后。**它是记账错误不是参数选择**（费率由法定公告决定，与窗口/模型无关）。
  **必须逐日解析、不能整体改成 0.00075**：两个可信窗口从 2023-05-01 起，中间夹着
  **2023-05-01~2023-08-25 共 80 个交易日**仍是万10，一律按万5 记会**凭空给这 80 天多发收益**。
  **取证**（四窗 A/B，只改 `statutory_stamp_duty`，判据看差值序列 `excess_B − excess_A` 的 HAC t）：
  Δ年化/Δ超额 = **+5.96%（t+6.94）/ +3.02%（t+4.58）/ +2.80%（t+4.83）/ +2.31%（t+3.50）**
  （2024H2 / 2023-05~2025-04 / 2024-07~2026-06 / 2023-05~2026-06），年费率降 3.13/1.78/1.68/1.44pp、
  换手 0.209/0.195/0.091/0.139 ⇒ **换手越高影响越大，与换手严格成比例**；基准腿不含费用 ⇒
  `Δ超额 ≡ Δ年化`（表里两列逐位相同 = 对账旁证）。**4/4 同向、4/4 `|t|≥2`**，是本项目
  **第一个通过「差值序列 |t|≥2」的纯成本口径改动**。
  **「平铺万5」与「逐日解析」的实测差额**：两个 2024 年起的窗逐位相同，两个从 2023-05 起的窗
  各**多报 +0.85pp / +0.55pp**——正好是那 80 天万10 的钱 ⇒ **常数替换看起来更简单但会多假收益**。
  **修复**：`STAMP_DUTY_SCHEDULE = (("2008-09-19",0.0010),("2023-08-28",0.0005))` +
  `SELL_COMMISSION` / `stamp_duty_rate(date)` / `sell_cost_at(date)` / `sell_cost_series(dates, base)`
  （`base` 与 `SELL_COST` 差 >1e-12 就**原样返回标量**＝尊重显式钉死的费率，否则返回逐日 `np.array`；
  `SELL_COST` 保留 0.00125 降级为默认值 + 哨兵）；`execution.py` 新增 `sell_rate(exec_idx)`
  （数组按下标取、越界打可见告警并夹到最后一档），**三处卖出计费**（`execute_stop_losses` /
  `execute_targets` / `sell_down`）统一走它；`prepare.py` 在 `dates` 建好之后、**只对股票腿**
  （`profile.asset_type == "stock"`，ETF 免征 / 场外基金走申赎费阶梯 ⇒ 逐位不变）调
  `sell_cost_series`；`BacktestConfig.statutory_stamp_duty` 默认 **True**（正确记账才是默认）；
  `simulate.py` 权重连续路径（`use_cash=False`）的 `raw -= …sell·sell_cost` 原先会**广播整条数组**，
  改按 `t` 取标量。**两条纪律**：①费率是「时点 + 单边 + 法定」三件事，写成一个常数必然有一半时间错
  （本仓库已第 3 次：`SELL_COST`/`ETF_SELL_COST`/`min_commission` 合并下限）；②哨兵语义用
  **同一个文件里的先例**（`prepare.py` 的 ETF profile 常量替换也是拿常量当哨兵，纪律㊾）。
  **未做**：①§70.62 四窗基线是 EY **之前**的读数，旧表一律偏悲观 1.4~3.1pp/年，
  **不能与新数字同表、不能代数相加**（EC 偏悲观、ED 偏乐观，三偏差方向不同），要等下一次完整重跑；
  ②过户费（双边约 0.001%，按 62.8 倍换手 ≈0.13pp/年）未计入；③`min_commission` 下限作用在
  「佣金+印花税」合并费率上（法定上印花税无最低额，10 万/top10 单笔约 7.5 元 > 5 元下限
  ⇒ 当前不可达，资本降到 ~6.6 万以下会开始咬）；④`core/event_engine/context.py` 的
  `_component_fees=False` 分支仍用旧的合并常数（事件引擎不在现役净值路径上）。
  复现 `artifacts\_tmp\probe_ey_statutory.py`（四窗 A/B，~46 秒；**探针读数无 adjfactor，
  属 raw frame，不可与 §70.62/§70.53 表同表**）；回归 `tests/test_engine_stamp_duty.py`（7 项）。

- **三项法定费用被合成一个费率再套最低佣金，小额卖出单被系统性少收（§70.77，缺陷 EZ；2026-12-06）**：
  `core/execution.py::_fee(amount, rate) = max(amount·rate, min_commission)` 把「佣金（有 5 元
  最低额）+ 印花税（**无**最低额）」先加成一个全价费率再整体套下限 ⇒ 数学上等价于
  「**印花税也有 5 元最低额**」；而**过户费（双向 0.001%，无最低额）此前完全不在模型里**。
  两处都是**单边少收** ⇒ 成本被低估、净值被高估。**是记账错误不是参数选择**（三项费用的方向、
  有无下限、计费基数都由法规规定）。**两个机制同一个符号、但成因不同**：①最低额错位——
  卖出额 `a·(0.00025+duty) < 5`（前段 `a<6667` / 后段 `a<20000`）时旧式子只收 5 元；
  ②过户费漏计——恒 `a·1e-5`，与金额和下限都无关。**买入侧只有第二种机制**
  （买入无印花税，`max(a·0.00025,5)` 在 `a<20000` 时本来就对）。
  **取证一·解析式分账**（`probe_ez_fee.py`，直接逐笔重算 `trades_detail`，不跑第二遍回测）：
  Δ年费率 = **+1.17% / +1.40% / +0.39% / +0.93%**（四窗），均卖出额 11,961/9,634/15,376/10,630、
  触发最低额笔数占比 0.4%/2.8%/0.5%/2.5% ⇒ 量级由「换手 × 均卖出额」共同决定，不是常数偏移。
  **取证二·四窗真净值 A/B**（`probe_ez_ab.py`，~7 分钟；臂 A `statutory_fee_split=False`
  = 只带 EY 的合并口径，臂 B 默认）：
  Δ年化 = **−1.62%（t−3.15）/ −2.01%（t−3.60）/ −0.07%（t−0.16）/ −1.55%（t−2.18）**，
  Δ年费率 = +1.12/+1.30/+0.38/+0.83pp ⇒ **4/4 同向为负、3/4 窗 |t|≥2**，且 Δ年费率与取证一
  **逐窗吻合**（两条独立方法互证）。唯一不过线的是换手最低的 466 天窗（费率只差 0.38%）。
  **口径守卫放在基准上**（费用不进基准 ⇒ `bench` 最大偏差 `0.00e+00`），**不能放成交笔数**：
  两臂笔数差 0.1~0.3%（费用↑→现金↓→整手/预算边界的一两笔翻面，二阶效应），
  把守卫放错量会误判「探针没接上变量」。
  **修复**：`trading_config` 新增 `TRANSFER_FEE=1e-5` + `stamp_duty_series(dates, base)`
  （印花税**分量**，与 `sell_cost_series` 同一套哨兵语义，被钉死 ⇒ 返回 `0.0`）；
  `execution.py` 新增 `commission_rate/stamp_duty/transfer_fee` 三个 kwarg +
  `fee_split` 属性 + `_duty_at(exec_idx)` + `buy_fee`/`sell_fee`，**非分解时逐位走旧 `_fee`**
  （回退通路不是另写公式），三处卖出 + 一处买入统一换过去；`prepare.py` 用 `sell_cost_base`
  保存调用方原始入参（哨兵判断必须用它，不能被 `sell_cost_series` 的覆写污染——本条唯一
  容易写错的地方），并且**只在 `sell_cost_series` 真的返回数组时**才分解（调用方钉死费率 ⇒
  不分解、不叠过户费）；`simulate.py` 三个 kwarg**只在非 `FundNavExecutionAdapter` 时**注入
  （场外基金显式签名，§70.71 的 `TypeError` 教训），权重连续路径同步加过户费；
  `BacktestConfig.statutory_fee_split` 默认 **True**。
  **五条纪律**：①`max(amount·rate, floor)` 里的 `rate` 混了几项费用？它们各自有没有下限？
  （这是本仓库第 4 次踩同一类坑：`SELL_COST`/`ETF_SELL_COST`/`min_commission`/本条）；
  ②费用模型的分量数 = **法定项数**，合成会让「哪项被兜底」这类关键信息从代码里消失；
  ③新的执行器 kwarg 必须成对演进，引擎无条件透传的参数三个适配器都要有（本条的解法是**条件注入**）；
  ④解析式分账要能独立于 A/B 存在（40 秒给量级），**两者 Δ年费率逐窗吻合**才敢写「机制确定」；
  ⑤A/B 守卫要放「本来就该逐位相同」的量上，本条是基准、不是笔数。
  **未做**：①§70.62 四窗基线现同时带 EY(+1.4~3.1pp) 与 EZ(+0.4~1.4pp) 两项**同向**乐观偏差
  ⇒ 旧表整体乐观约 **1.8~4.5pp/年**，已在 §70.62 顶部加口径警告，**只能当旧口径参考、
  不得换算**；②过户费历史分段（沪市 2015 前按面值、深市 2022-04-29 前免收）未建模，
  所有可信窗口都在统一之后 ⇒ 单常数可辩护，假设已写进注释；③`core/paper/rebalance.py`
  的成本预估仍读标量 `sell_cost`（不进净值）；④`min_commission` 仍是全局常数 5 元（属参数）。
  复现 `artifacts\_tmp\probe_ez_fee.py` / `probe_ez_ab.py`；回归 `tests/test_engine_fee_split.py`
  （10 项，含「合并口径逐位等于旧式子」「显式钉死费率不分解」两条回退钉子）；
  `tests/test_engine_stamp_duty.py` 两处费率断言同步 0.00125/0.00075 → 0.00126/0.00076
  （多出的 0.00001 就是过户费，**印花税分量差额不变**）。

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
  `max_drawdown`，都在问「最好的够不够好」），而数据只在相反方向支持：151 条实测
  （研究口径、置换 2000 次）**择优无依据**（秩相关全在 +0.23 上下、top20 OOS 均值 10.7~18.7%、
  `p=0.009~0.19`，且 top10 反低于 top20），**否决有依据**（按 val 超额年化取底 20%，OOS 均值
  **−6.80%** vs 全池 **+7.30%**、`p=0.0005`；分层后只属 weekly：底 20% −13.91%/`p=0.026`）。
  半样本 Q5−Q1 五次二分 10/10 同号（中位 +17pp）比 p 值更硬。⇒ 落点不是把否决器装成交付硬门
  （那是「对 80% 无条件放行」的另一种噪声分区），而是**候选池 → ML 样本过滤**：weekly 因子按
  val **分位数**剔除底 20%（不用绝对值，0.30/3%/0.5 没有跨窗稳定的分位含义）。判据脚本
  `scripts/factor_selector_power.py`（带口径守卫，退出码 2 拒绝跨口径出判读）。
  **已落地**（`449cb1f`）：`alphaagent/factor/stacking/veto.py` + `--veto-val-pool /
  --veto-quantile / --veto-freq`（不传池子 = 完全不生效），阈值真源是模块常量
  `VETO_KEEP_QUANTILE=0.20` / `VETO_FREQ="weekly"` / `VETO_FIELD="excess_annual"`，
  缺字段一律保留（缺失 ≠ 差）。**验收看 ML 组合层净值，不看单因子通过数**；消融未跑，
  现状是「可执行 + 方向有据」，不是「已验证有效」。**自伤记录**：第一版把「理论最优 top-k」
  当观测值喂置换检验，48 个组合全报 `0.0005`——「全表同一个 p」就是判据没有分辨力的指纹，
  已写成回归测试。**已否掉的猜想**：`promotion_status` 不卡 ML（`collect_factor_entries` 只跳过
  `dropped_from_ml`，38 条 `pending_recheck` 早在训练池里）⇒ 别为「只有 1 条 promoted」去批量
  重放，那是 5~8 小时无效功。
- **「效果太差」的读数本身没有分辨力（§70.25，缺陷 DU；§70.29 结案 DV；2026-12-05）**：
  86 个历史 ML run 实测 OOS IC 中位 **6.2%**（80/86 正）、绝对年化中位 **+21.6%**、
  **超额中位 −4.4%（48/86 负）** ⇒ 主语不是信号，是组合与基准（等权池）。
  **DU：裁决窗口中位只有 0.50 年**，`SE(年化超额)=σ_ann/√T` 中位 **50.7pp**，**84/86（98%）
  |z|<2**；唯二过噪声底的两条（`phase1_icir` z=−6.81、`retrain_20261017_r12inc` z=−3.49）
  **方向都是负的**，与 DT「只有否决方向有据」同构。历史上被记住的 `+213.7%` / `−79.5%` 全是
  **92~183 天净值的年化**（年化把半年噪声放大 √2）。⇒ **判读前先算 z**：
  `alphaagent/factor/stacking/resolution.py`（`resolution_stats` / `format_line`，
  `MIN_ABS_Z=2.0` 是模块常量，改它=改口径），`train_ml_composite` 自动打印「组合超额分辨率」
  并落 `report["judgement_resolution"]`，**不入 `passed`**；|z|<2 的读数**可以记录、不得裁决**。
  要变精密只有两条路：拉长窗口（T 0.25→1.62 年把 SE 压到十几 pp）或**提高名数降 σ_ann**
  ——但后者只对绝对口径成立（见下条 §70.30），**靠等数据救不回来**。
  **DV 已结案：频率不是那个病根。** 受控 A/B（同命令同面板同窗，只改 `--gate-freq`；两臂
  `oos_ic` **逐位相同 0.07403572240048577** ⇒ 口径守卫通过，只动了一个变量）：
  | 项 | daily A | weekly B | B−A |
  |---|---|---|---|
  | 超额年化 | −8.78% | −10.03% | **−1.25pp** |
  | 超额夏普 | 0.0015 | −0.0651 | −0.0666 |
  | 平均名数 | 4.90 | 7.30 | +2.40 |
  | 最大回撤 | −13.33% | −11.70% | +1.63pp |
  | `SE(超额)` | 54.38pp | 53.80pp | −0.58pp |
  | **z** | **−0.16** | **−0.19** | — |
  ⇒ **两臂都判不动**（差值只有 SE 的 2.3%，要判读需 T≈7400 年），**且点估计方向与 DV 假设相反**
  （weekly 更差）⇒ 存量语料里 daily −17.4% vs weekly +11.9% 的频率效应是窗口/universe/超参
  共线的产物，受控条件下不复现。**处置：ML 门禁 freq 保持 spec 默认 `daily` 不动**，
  `--gate-freq` 留作记录口径。存量 run 的 `excess_annual` 全是**零滑点毛值**
  （`SLIPPAGE_BPS=0.0`，表里的年成本另算）。复现
  `artifacts/_tmp/probe_ab_freq.py <A>/report.json <B>/report.json`；run 目录
  `artifacts/alphaagent/stacking/ab_freq_{A_daily,B_weekly}` 与 `ab_name_C_cap1m`（含 `nav.parquet`）。
- **「挑最好的那个 run」没有校正层（§70.26–§70.27，缺陷 DW；2026-12-05）**：DU 管「单条读数够不够
  分辨力」，而本项目实际在做「跑一堆组合挑最好的」——**这个动作需要另一把尺子，全仓没有**。
  对标：`mlfinlab`/`vectorbt` 都有 `deflated_sharpe_ratio` + MinTRL，**`qlib` 没有**。公式：
  `E[max SR] ≈ mean_SR + σ_SR·[(1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e))]`，γ=0.5772；PSR 的正态分量
  在正态/零基准下**恒等于** `SR_ann·√T/√(1+SR_ann²/2)`，代 DB 的 `SR=0.0757`/`D=7.16` 得
  `z=0.2025` 与 DB 记的 `t_agg=0.2023` 到三位小数一致 ⇒ DSR 是把 DB 那根骨头接上多重比较。
  86 个 run 实测：超额夏普 `σ_SR=0.8251`、`E[max SR]=2.1196`，最好的
  `20261028_122353_icir_push`=**2.2643**（T=0.25y）⇒ PSR 0.869、**DSR 0.529**；绝对侧更糟
  （`E[max]=3.2316` > 实测最大 2.9511）。**86 个 run 里 DSR≥0.95 的 0 个。** MinTRL 夏普 0.50→**10.83 年**，裁决窗口中位 0.50 年。
  已实现 `pbo.py`（`cscv(perf, blocks=16)`→`{pbo,n_splits,oos_rank_median,logits}`，
  `PBO_MAX_ACCEPTABLE=0.2`）+ `significance.py`（`deflated_sharpe`，`DSR_CONFIDENCE=0.95`），
  已接入 `train_ml_composite`（`--dsr-trials/--dsr-sr-std/--dsr-mean-sharpe`）落
  `report["judgement_significance"]`，仍不入 `passed`。两条纪律：①**OOS 名次按升序**（1=最差），
  写反会让真有优势的矩阵报 PBO=1.000（已写成方向测试）；②**PBO 采样误差与待测效应同量级**
  （纯噪声 T=256/M=8/S=8、40 种子：均值 0.418、极值 0.029~0.957、**20% 给出 <0.2**）⇒ 报 PBO
  必须同时带 `n_splits` 与 T，单次 `PBO<0.2` 不是证据。
  **PBO 已跑上真实数据（§70.54，2026-12-06）**：不用重训，直接用「同窗口 × 同分数 × 一套超参网格」
  产出 `(T,M)` 日收益矩阵（2023-05~2026-06 / 747 期 / **14 臂** = `top_n{5,10,20} × band` / S=16 /
  12870 种分法）⇒ **绝对侧 PBO=0.482、OOS 名次中位 7（M=14 的随机中线就是 7.5）＝彻底抛硬币；
  超额侧 PBO=0.318、名次中位 5＝略优于随机但仍 1.6 倍于 0.20 线**。最好臂 `n5_b0.20`
  （+45.51%/超额 +34.18%/夏普 1.237）的 PSR=**0.985** 而 DSR=**0.555** ⇒ **判不动**；
  关键是 `mean_SR=+0.950`——14 臂夏普均值就有 0.95，绝对夏普的高位主要来自行情不是挑参数。
  尺子两向都验过：阳性 PBO=**0.000**、阴性 **0.594**、20 种子均值 0.454 ⇒ 不上当。口径守卫：
  `n10_b0.20` 复现 §70.53 的 748 天格。
  **先跑 A/B，再算 PBO；不要用 PBO 替代 A/B**（PBO 判「择优流程稳不稳」，A/B 判「这一项改动的方向」）。
  行为改变只有一条：停止用「最好的那个 run」做决策；能动的三件事是减少试验次数、提高名数降 σ、
  把裁决窗口拉到年为单位。复现 `probe_pbo_real.py`（~70 分钟单核）。

  **假设层 PBO 也已测（§70.55，2026-12-06）**：不重训，拿 45 份 `*/scores.parquet` 当**假设矩阵**，
  固定引擎口径两簇：A `2024-07~12`（T=118/M=32）绝对 **0.018**、超额 **0.023**；
  B `2025-01~2026-09`（T=371/M=10）绝对 **0.273**、超额 **0.423**；四组 DSR 全在 **0.585~0.633**。
  短窗「排名稳」是过拟合在窗内的持久性（A 最好臂 +319.61%/夏普 4.169 即 in-sample 铁证），
  且两簇都是各自 run 的 **val 窗** ⇒ 既不证明择优有效也不证明无效。**三条硬料**：①「86 run」不是
  独立试验——逐位相同者去重后 A **32→26**、B **10→7** ⇒ 报 PBO 必须同时报 **`N_eff`**，DSR 的
  `n_trials` 填 `N_eff`；②跨 run 超额**必须用固定基准**（各臂池不同）；③`open`/`close` 的 0 值出
  `inf` ⇒ 超额整列 `NaN`，等权基准先 `where(>0)` + `isfinite`。复现 `probe_pbo_hypo.py`（~12 分钟）。
  **`N_eff` 已落码（§70.237，2026-12-12）**：`significance.trial_fingerprint` /
  `count_effective_trials` + `deflated_sharpe(n_trials_effective=…)` + `--dsr-trials-n-eff`；
  实测 51 份 `scores.parquet` → **`n_eff`=42**（`[3,2,2,2,2,2,2,2]`）。**方向**：`E[max SR]` 随 `N`
  单调增 ⇒ 填目录数是**过头惩罚**（`E[max]` −0.062、DSR +0.01~+0.04），**8 组读数裁决翻转 0 次**
  ⇒ 修的是数值不是结论，**不许当「效果变好」引用**。
  **下一件该做的是「真样本外池」**（滚动训练 + 只在盲测/未来段打分），不是再挑一个 run。

- **`max_abs_corr` 有两把尺子、一条死门（§70.28，缺陷 DX；2026-12-05）**：三门降级后重放 3 条旧
  `engine_gate_failed` 记录 ⇒ **1 条 promoted**、2 条死在 `max_cs_corr`（0.4115 / 0.6071）。
  ①**stage_one（0.5）与 stage_two（0.4）量的是同一个数**——`submit.py:974`
  `similarity_report = production_similarity`，两层读同一 dict 同一键 ⇒
  `max_abs_corr ∈ [0.40,0.50)` 的因子 stage_one 必过、stage_two 必死（实测 **43/152 = 28.3%**
  落在该区间）；看到「stage_one 过、stage_two 死在 `max_cs_corr`」不是 bug。
  ②**参照集随库单调膨胀 ⇒ 交付资格含入库顺序**：Spearman(入库序位, `max_abs_corr`)=**+0.2142**，
  第一批 38 个中位 **0.2755** vs 后续三段 0.3720/0.3414/0.3776；候选池实测 p25/中位/p75/p95 =
  0.2937/0.3480/0.4039/0.4646（复现 `artifacts/_tmp/probe_dx_corr.py`）。**防呆**：`≥0.50` 的
  0/152 是**定义性**的（进库即说明当时 <0.5），不是「候选线宽松」的证据。
  **处置：阈值 0.40/0.50 不动**——这个数值有固定含义（0.40 ⇒ 共享截面方差 16%），冗余本身就该
  拦，不是分位刻度问题。只做三件：订正 `StageOneCorrelation` docstring（它量的是**正式库**口径，
  原文写「候选池」与实现不符）、`_detect_replacement` 的裸 `0.4` 收口成
  `REPLACEMENT_CORR_TRIGGER`、把死门写进纪律。**待定调的两个口径选项**：stage_one 改量候选池
  冗余（`candidate_similarity` 已算好但只作诊断），或两档合并成单档 0.40。
- **门禁 A/B 不必重训：2 分钟探针 + 10 臂执行矩阵（§70.30，2026-12-05）**：
  `scripts/probe_gate_matrix.py` 直接读 panel parquet 的 8 列 + 既有 `scores.parquet` 复刻
  `engine_gate.py:374-405` 的 `bt_kwargs` 调 `run_backtest`，**对 arm A 的 nav 最大偏差
  = 0.00e+00**（名数/拒单/年化/夏普/回撤逐项吻合）⇒ 口径实验不必白等 18 分钟训练。
  10 臂读数（同窗口 T=0.504y，全表 |z| ≤ 0.30）：名数 4.88/9.84/12.11/24.06 各档下
  `SE(超额)` 只在 48~56pp 徘徊、无单调趋势 ⇒ **提高名数降的是绝对侧尾部（夏普 1.47→1.71、
  回撤 −13.33%→−9.88%），降不了超额跟踪误差**（超额方差压在等权小票池的 β 差上）；
  点估计最好的一臂（`top_n=20 + 资本 100 万`：超额 −7.69%→−2.16%、超额夏普 0.031→0.167）
  z=−0.04 判不动，只作下一轮正式 A/B 的候选假设。**名数也不是资本约束的影子**：arm C
  （只把资本 10 万→100 万）实测名数 **4.90 → 5.00**（拒单 906 → 893）⇒ 真正的绑定约束是
  买入段预算（见下一条 DY）。**纪律：任何「名数/分散度/换手」敏感性实验必须记录
  `sell_down_to_target` 与 `reject_fallback` 两个开关**，否则量到的是拒单抖动，不是被研究变量的
  效应。两条实现坑：`scores.parquet` 的 `code` 是 6 位数字、引擎面板 `instrument` 是 `000001.SZ`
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
| 回撤类门槛 | 选股层判别力弱，且 `max_drawdown=0.30` 落在支撑集**之外**（val 的 p95 已是 −0.314，连 95 分位都过不了）；位置错但对象没错：跨窗 Spearman +0.2510，回撤是本批因子里样本外最稳的量（DM / §70.11 订正「42 倍」→ 同窗口同口径 6.3 倍）。`abs(超额最大回撤)` 与超额年化 Spearman −0.7121，比绝对回撤 −0.5762 更反向（两者互相关 +0.7523）⇒ 任何「回撤≤阈值」在这批因子上就是「收益≥某值」（§70.13）。**处置已实施（§70.15）：`EngineGateCriteria.max_drawdown` 默认 0.30 → `None`（只记录不裁决）**，显式传 0.30 立刻恢复老口径、判据代码未删；prompt 同步改渲染「回撤仅记录」，前端留空 → 归 `None`（**空串被当 0 会把阈值变得更狠**）；`GATE_MAX_DRAWDOWN=0.30` 只作恢复硬门时的参照值；存量 registry 不回填，`rescreen_candidate_pool.py` 不跑引擎。降级后两窗通过率 40/151 与 63/151，跨窗同时通过 3 → 21 且 21/21 两窗同号为正，**但那是选择效应（DS：全池 `P(OOS>0|val>0)=69.1%` vs 62.9%、`p=0.148`），只能读作「名单变长」不是「名单变准」** |
| **换手 / 持仓重叠门槛（已修）** | `min_daily_overlap` 名义是持仓重叠（BV：其实是相邻调仓重叠），实质是换手门槛且方向反了：被拒组换手 0.74、超额中位 +9.79%；留下的换手 0.28、超额 −4.52%（OOS，p=0.0037）。**已修 `e29a81a`：0.5 → 0**（`DEFAULT_RESEARCH_SPEC` 与 `trading_config.GATE_MIN_DAILY_OVERLAP` 都是 0.0）。独立旁证（§70.11 七）：固定种子各 20 个、0/10/20bps 三档，两组差额 +15.43/+15.64/+15.19pp **几乎不随滑点收窄** ⇒ 修的是净 alpha 不是零滑点幻觉。**遗留**：①成本塞在成交价里 ⇒ 成本与选股耦合（扫滑点会改成交路径：`sml_insz_atc5z_ffz40_nema` 在 10bps 下超额反 +4.66pp），**已用事后分账补上（§70.32 / DZ）**，引擎本身仍未重构；②`avg_daily_turnover` 与实际成交量比中位仅 0.455（p90 24.89）⇒ 用它估成本平均高估一倍、离散度 10 倍 |
| **单因子 val→OOS 排序** | 秩相关只有 +0.14~+0.22、符号一致 53~58%、top20 重叠 5/20（随机 2.6）、通过名单交集为空 ⇒ **单个窗口的 gate 排序没有样本外依据**；`min4` 当排名列在同口径下只买到 3.8pp 且两组都为负（§69.1 / §69.3）。**秩相关虽弱但方向可用，且只在「否决」一侧**（§70.24 / DT：底 20% 剔除在 weekly 有效、择优选顶无效） |
| **分箱塌缩 / `collapse_ratio` / `long_group_annual_excess_return`** | `collapse_ratio` 原先只在「已判不可用」分支返回，让两处写着 30% 的门槛实际生效于 50%（**DF**）；`annualized_long_group_excess_return` 用 `duplicates="drop"` + `rank(method="first")` 把常数簇伪造成十分位，100% 塌缩的因子报出 **59.3%**（**DG**）；前端「年化超额」排序列的 COALESCE 恒回退到该毛值量（0/152 有主键，**DH**）；「逐日 <10 组」与 stage_one 的 `decile_bins<8` 是两个不同口径（**DI**）；`GATED_SIGNAL`「每一次合法调用都必然塌缩」被候选池否证（4 塌缩 / 2 不塌缩，分水岭是下游 `WMA` 窗口，**DE**）——`_precheck` 已改为只拦「门控输出上一个跨时间平滑都没有」的结构必然情形，带平滑的降级为告警交 `collapse_ratio` 实测，静态判据不再替测量下结论（§67.3.1） |
| **任何新写的判据 / 检测器** | 必须测**反方向**失效（㉕）：GBK 字节有 9.2% 是合法 UTF-8（CV）；我自造的字符打分把 2 个正常文件判成 GBK，准备写坏（CW） |
| **定实验方案之前** | 先算 `t_max_theoretical = SR·√D/√(1+SR²/2)`（SR 用当前最好观测值、D 用数据覆盖年数）。小于 1.645 则这套方案无论怎么跑都不可能显著（DB）——本项目算出 1.4437 < 1.645，**在 7.16 年数据上数学不可能产出显著结论** |


## 依赖

见 `requirements-alphaagent.txt`：agentscope, openai, numba, jieba。
