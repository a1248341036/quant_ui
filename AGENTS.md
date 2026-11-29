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


> **回撤控制只有一条有效路径：降策略仓位**（2026-11-29 落地，全量实测见
> `docs/drawdown_gate_research_20261129.md`）。5 类内部择时门（指数均线/市场宽度/
> 风格动量/模型健康/成交额收缩）、4 种加权方式（逆波动/最小方差/低波子集）、
> 行业集中度上限、分批建仓——**全部劣于"同幅度直接降仓位"**，别再试。
>
> 1. **引擎参数**：`run_backtest(position_scale=...)`，`1.0` = 满仓（默认，历史口径
>    逐位不变）。模拟盘走账户 `risk_config["equity_weight"]`，经
>    `core.paper.allocation.resolve_position_scale` 透传。
> 2. **反推工具**：`scripts\set_equity_weight.py --target-dd 0.15`（想最多亏 15% 该配
>    多少仓位），`--account-id N --apply` 写进账户，`--list` 查现状。
> 3. **实现红线**：`position_scale < 1` 时**必须**强制 `sell_down_to_target`（代码已
>    内置）。默认关闭时买入段按 `pv*pct` 全额下单、不扣已有市值，每次调仓重复买入，
>    仓位一路顶回 100%（实测 0.5 档仍是 99.9% 仓位）。
> 4. **禁止写 `getattr(cfg, "position_scale", 1.0) or 1.0`**（也不许写
>    `risk.get("equity_weight", 1.0) or 1.0`）——那个写法会把 0.0（清仓）变成 1.0
>    （满仓），本仓库已踩过两次。统一走 `resolve_position_scale` / `_resolve_scale`。
> 5. **容量陷阱（5 万本金必读）**：`top20 + 5 万` 每票仅 2500 元，降 scale 后大量标的
>    买不起一手 → 实际仓位比目标低 5~9pp（top20/0.7 实际只有 64.6%），年化按实际
>    仓位缩水，看着像"机制变差"。**开 `reject_fallback` 后回到 71.8%**（见第 6 条）；
>    不开补位时才需要「降仓位同时降 top_n」的旧结论。
> 6. **解药是 `reject_fallback=True`（拒单顺延补位）**：买不起一手时按候选全序顺延
>    下一只，直到买满目标只数。模拟盘 `DEFAULT_RISK` 已默认开；引擎默认仍 False
>    （保持历史回测逐位可比）。top20/0.7：实际仓位 64.6%→71.8%，6 年 18.39%→22.18%、
>    夏普 1.012→**1.104**（全场最高），OOS 6.48%→10.98%。满仓时几乎无影响。
>    **降仓位但不看实际仓位 = 风险承诺落空且不报错**，这两个参数必须成对验。
> 7. **完整仓位曲线（集合竞价口径，2026-11-30 实测，全量见
>    `docs/ens9_position_curve_20261130.md`）**：`ens9` + top10 + monthly +
>    **集合竞价**（`spread_bps=0`）+ `reject_fallback`，scale 0.4→1.0：
>
>    | scale | 年化 | 夏普 | 回撤 | Calmar | 半区差 | 换手 |
>    |---|---|---|---|---|---|---|
>    | 0.4 | 16.83% | 1.532 | −19.56% | 0.861 | 1.91pp | 4.15x |
>    | 0.5 | 22.07% | 1.562 | −25.25% | 0.874 | 1.97pp | 5.26x |
>    | 0.6 | 27.01% | 1.576 | −28.90% | 0.935 | 3.86pp | 6.24x |
>    | 0.7 | 32.25% | 1.583 | −33.22% | 0.971 | 3.92pp | 7.29x |
>    | **0.8** | **38.86%** | **1.630** | **−37.26%** | 1.043 | **3.80pp** | 8.32x |
>    | 0.9 | 43.22% | 1.635 | −40.70% | 1.062 | 7.56pp | 9.11x |
>    | 1.0 | 47.35% | 1.639 | −38.62% | 1.226 | 26.68pp | 9.54x |
>
>    三个反直觉结论（这三点比上面的数字重要）：
>    ① **回撤对 scale 不单调**：1.0 的 −38.62% 比 0.9 的 −40.70% **更小**。因为不同
>       scale 下每次调仓买卖数量不同 → 受容量/一手/拒单顺延约束的订单不同 →
>       **实际持仓组合并不相同**，不是同一组合的等比缩放。**别把 `position_scale`
>       当精确回撤刻度尺**，要留 0.1 粒度以上的安全边际（目标 30% 就配 0.55 而非 0.63）。
>    ② **Calmar 单调递增、满仓最高（1.226）**，降仓位有**超线性损耗**（现金拖累 +
>       交易次数少导致信号生效时只吃到一部分）。**降仓位不是免费的风险管理。**
>    ③ **降仓位真正买到的是可预测性**：半区差（前三年 vs 后三年年化）从满仓的
>       **26.68pp** 压到 scale≤0.8 的 **3.80pp**。这才是 `position_scale` 的真实作用——
>       它把"结果的不确定性"按**超比例**缩小，而不只是按比例缩小回撤。对要做资金
>       规划、承受不了"某个三年只有 29%"的人，这一列比 Calmar 更有决策价值。
>
>    反推（目标回撤→scale，线性插值仅作数量级参考）：20%→0.41、25%→0.50、
>    30%→0.63、35%→0.74、40%→1.00。**推荐 `scale=0.8`**（38.86%/1.630/−37.26%，
>    半区差 3.80pp），在所有维度全面优于现行的 `bag`+连续竞价（30.02/1.001/−41.70）。
>    **6/6 年为正，三档年度排序完全一致**（2024 最好、2026 最差）→ scale 只改幅度
>    不改形状，没有一年因降仓位由正转负。
>    另：**集合竞价把满仓 `ens9` 从 41.09%（连续竞价）抬到 47.35%，+6.26pp**，
>    与 `bag` 的 +6.06pp 一致，独立复现了"价差是第一成本项"。

> **为什么"降仓位"是唯一有效路径：收益与回撤不同源**（2026-11-30 归因，全量见
> `docs/ens9_drawdown_attribution_20261130.md`）。这不是经验总结，是三组独立检验
> 指向的**结构性事实**：
>
> - **收益来自风格，慢变量**：风格中性化后 ens9 41.09% → 5.72%，即收益 86% 来自
>   「低流动性 + 低换手 + 低波 + 反动量」溢价（见 `docs/ens9_risk_attribution_20261130.md`）。
> - **回撤来自市场 beta，快变量**：5 个最大回撤区间 **bench 全部大跌**
>   （−10.36%~−29.30%），风格多空 **3/5 为正**；**最大回撤 −39.10% 期间风格是
>   +4.66% 顺风**、bench −29.30%，余下约 10pp 是 2024 年 1–2 月小微盘流动性踩踏。
>   **"风格反转导致回撤"被证伪。** 最近一次回撤（2026-09~11，−18.46%）结构相同：
>   风格 +11.10% 顺风、bench −17.96%，是市场下跌不是策略失效。
> - **风格动量预警完全无效**：按风格多空 20 日均值分档，策略后续 20 日收益
>   **不单调**（中间档最好 4.78%/胜率 73.0%，两端最差 1.34%/2.90%），
>   最低档→最高档差异 +1.56pp 且**符号随组合符号定义翻转**，是纯噪声。
>   独立复现了本节"5 类择时门全败"，但机制解释现在清楚了。
>
> **推论（三条，改策略前必读）**：
> ① 降仓位有效，是因为它按比例削减 beta，而 **beta 是回撤的全部来源**；
> ② **风格择时必然失败**，因为风格不驱动回撤——不是"技巧不够好"，是监控了
>    与回撤无关的变量，无论怎么调阈值都不会有预测力；
> ③ **"同回撤下提收益"没有免费路径**：给定仓位下改任何组合构造（个股止损止盈、
>    分批建仓、动态触发调仓、QP 换手惩罚）都只是在**特质那 5.72%** 里做文章，
>    天花板很低；要突破必须引入新的 alpha 来源。
> - **个股止损已实测证伪**（2026-11-30，`docs/ens9_stock_stop_loss_20261130.md`）。
>   引擎现成的 Chandelier/ATR 追踪止损（`chandelier_mult`，默认 0 关闭，
>   `period` 默认 22，**无需改代码**）扫 1.5/2.0/2.5/3.0/4.0 五档，**逐年胜率 0/6 全败**：
>   回撤从 −39.10% 降到 −15.89%（改善 23.2pp），但年化从 41.09% 掉到 14.39%
>   （−26.7pp），**Calmar 1.051 → 0.905**（越紧越差，mult=1.5 年化仅 0.02%）。
>   **换手反而从 9.50x 降到 5.82x** —— 不是交易更优，是止损触发后资金长期停在现金。
>   2024 年是决定性反例：1–2 月踩踏被扫出、9–10 月暴力反弹不在场，
>   基线 +91.1% → 止损版 −16.1%。**结论：β 是恒定的暴露量，只能用恒定仓位系数缩放
>   （`position_scale`），不能用状态依赖的开关去切换** —— 这是"降仓位优于一切择时门"
>   在个股层面的再次应验。已证伪方向累计 **9 条**，共同病根都是"让暴露不恒定"。
> **风险监控该盯 bench 与流动性状态（全市场成交额、指数均线、微盘股拥挤度），
> 不是风格因子动量**；但看懂后也不该拿它择时，而是直接用它标定仓位高低。
> 另注：`build_exposures` 返回布局实测为 **(T, 股票数, 暴露数)** ＝ `(1731, 5460, 35)`，
> docstring 的 "T, K, P" 里 K/P 含义有歧义，按 (T, K, P) 取 `X[t, k, :]` 会报广播错误，
> 正确写法是 `X[t, :, k]`。

> **年化天花板与三个反直觉结论**（2026-11-29 第二轮实证，全量见
> `docs/combo_optimization_research_20261129.md`）。用户问"年化还能不能更高"，
> 穷举后答案是：**除补位外没有免费午餐，30%（6 年）/12~16%（OOS）已接近上限**。
>
> 1. **成本是最大单项拖累：8.03pp/年**（零成本 38.05% → 真实 30.02%）。
>    券商最低佣金 5 元**只占 0.26pp**（与"小资金佣金贵"的直觉相反），
>    **价差+滑点+冲击占 7.83pp**。想提年化，杠杆在执行质量而非佣金。
> 2. **换手降不下来**：monthly 30.02% / semiannual（3、9 月）6.25% / weekly 14.75%。
>    5 日标签信号衰减极快，月度换手是买 alpha 的必要支出，降频会毁掉 alpha。
> 3. **流动性过滤是负优化**：`amount_q` 0→0.5 年化 30.02%→13.21%，即使把价差假设
>    从 22bp 降到 15bp 也救不回来。alpha 集中在低流动性小盘尾部，与 ML 门禁必须
>    `--gate-amount-q 0` 同一结论。
> 4. **不要跨通道挑最优分数，但要等权平均全部通道**：`pred_long6y*` 同族 7 个
>    通道 6 年年化散在 11.5%~40.2%，而彼此 rank 相关 0.78~0.99 —— 这么大的离散度
>    只能来自噪声。IC 排序与年化排序**无关**（IC 最高的 v2ens 年化倒数第三）。
>    生产用的 `long6y_bag`（30.02%）**并非因为质量更好**：它只在 2021 赢一次
>    （+138.6% vs 融合 65.9%），复利下吞掉其余 6 年；剔除 2021 后它只剩 15.99%。
>    **正解是 `ens9`＝9 通道等权 pct rank 平均（零参数，无拟合自由度）**：
>    6 年 41.09%/夏普 1.472/回撤 −39.10%（bag 30.02/1.001/−41.70），滚动 3 年窗口
>    胜 5/6（中位 +17.33pp）、2 年窗口胜 5/8，**所有败窗口无一例外都含 2021 年**
>    ——这是"极端年被押中/被稀释"的形状，不是过拟合的随机散布。
>    落地配置 **`ens9` + `position_scale=0.8`（连续竞价）**：32.76%/1.429/−37.51%，
>    （**换成集合竞价后同一档是 38.86%/1.630/−37.26%、半区差 3.80pp**，见上文
>    「完整仓位曲线」第 7 条与 `docs/ens9_position_curve_20261130.md`；
>    集合竞价满仓更是 47.35%。下方若出现 41.09%，均为连续竞价口径。）
>    三项全面优于现行，且前后两个半区年化几乎相同（30.83% vs 35.96%，而 s1.0 是
>    28.92% vs 52.97%）——`scale<1` 锁定仓位路径，可预测性远高于满仓。
>    通道文件 `data/stock/pred_ens9.parquet`（gitignore 内），生成脚本
>    `artifacts/alphaagent/stacking/build_ens9.py`，全量见
>    `docs/channel_ensemble_20261130.md`。
>    **判据分水岭是参数自由度**：挑最优（选 max）＝多重比较偏差；`max_swaps` 要选 k
>    ＝分半 2/4 胜、证伪；等权平均不选任何东西＝滚动 5/6 胜、通过。
>    **但 ens9 的超额来自风格倾斜，不是特质 alpha**（2026-11-30 归因，全量见
>    `docs/ens9_risk_attribution_20261130.md`）。风格中性化（4 风格 + 31 行业
>    逐期截面 OLS 取残差）后：**ens9 5.72% vs bag 8.48%，被反超 −2.76pp**；
>    中性化代价 ens9 −35.38pp / bag −21.54pp，**ens9 对风格依赖高 64%**
>    （style-only R² 0.392 vs 0.272；IC 中性化后 0.0502 vs 0.0536 也被反超）。
>    四个风格暴露方向与 bag 完全相同（低流动性 + 反动量 + 低波 + 低换手），
>    只是 ens9 **每一项都更重**（暴露差最大 0.039）。含义有三条，切生产前必读：
>    ① **切 ens9 = 加大低流动性/低换手敞口**，风格顺风更高、逆风跌更快；
>    ② **不要线性外推 41.09%**，中性化后的 5.72% 才是"风格归零"的下限参考，
>       真实结果落在 5.72%~41.09% 之间，取决于风格是否延续；
>    ③ **必须配风格监控**（liquidity 与 turnover 的 20 日收益），两者同时转负
>       且持续时，实际回撤会显著超过 −37.51% 的历史参考值。
>    另注：**风格溢价不是假收益** —— A 股低流动性溢价长期可交易（见本节第 3 条
>    "流动性过滤是负优化"），中性化是风险管理工具，不是"真 alpha 检测器"。
>    准确表述是"ens9 不提供新收益来源，只提供同一来源的更大敞口"。
> 5. **不要把单一 OOS 窗口当选择依据**：OOS 只有 23 个月，10 笔成交的差异就能造成
>    10pp 年化差（`buffer_ratio` 的教训）。判据必须是**逐年胜率与最差年**。
>    `buffer_ratio` 因此保留默认 0.0 —— 它只在 OOS 那两年有效，前五年≈0。
> 6. **提高分散度不是改进，是换押注**：2021 年（+138.6%）几乎决定全部 6 年收益。
>    top10→top20 系统性放弃这一年的爆发力（−44.6~−52.5pp），换来 2025/26 的
>    +5.7/+6.5pp。选 top_n 等于选"押爆发年还是押结构年"，用夏普与年化/回撤比判断，
>    不要用单一年化。

> **降成本：改策略全败，改执行通道成功（集合竞价）**（2026-11-29 第三轮实证，全量见
> `docs/cost_reduction_search_20261129.md`）。用户要求"在尽量不损失收益的情况下降低成本"。
>
> 1. **改策略的六条路全部证伪，别再试**：日频 rank 平滑（20 日省 33% 费用但年化
>    −12.38pp）、持仓惯性（本月 w + 上月 1−w，w=0.5 六年代价持平但逐年
>    −47.9/+28.3pp、所有 w<1 回撤从 −41.7% 恶化到 −48~−53%）、价格过滤（≥3 元省
>    0.8%/年费用但年化 −3.05pp，≥15 元直接 0 持仓）、`buffer_ratio`、`no_trade_band`、
>    降频（semiannual 6.25%）。**共同病根：它们都在削弱"票从第 369 名跳到前 10 名"
>    的即时信息**。
> 2. **换手 88% 已是市场最优**：相邻月 top10 只重叠 1.21 只、新进票上月平均排 369 名、
>    被踢出的掉到 476 名。说明该信号的**衰减速度与交易成本已经平衡**——多换少换都亏。
> 3. **连续竞价口径下 22bp 是 tick 下限**：持仓中位价 5.19 元、等权平均 1 tick =
>    **22.6bp**，而回测 `spread_bps=22` 等价于吃满 0.97 个 tick。**别再说"把价差压到
>    10bp 能省 3.28pp"，10bp < 1 tick，不可执行**。
> 4. **正解是集合竞价，能拿回 6pp**：`core/engine/simulate.py:156-157` 是
>    `sig=prev`（前一日收盘算信号）+ `open_mat[t]`（次日开盘成交）。A 股 9:15–9:25
>    集合竞价是**统一价撮合、无买卖价差**，撮合价就是 `open` —— 所以集合竞价执行的
>    建模就是 `spread_bps=0`。实测 6 年 **30.02% → 36.08%（+6.06pp）**、夏普
>    1.001→1.146、5 万本金 6 年 **23.9 万 → 31.3 万（+7.45 万，+31%）**，
>    且**逐年 7/7 年为正**（最差年 +0.21pp、中位 +4.92pp），通过稳定性判据。
>    做法：9:15–9:20 挂涨停价买 / 跌停价卖，成交价仍为撮合价；单笔 5000 元对集合竞价
>    成交量 300~900 万只有 0.06~0.17% 参与率。
> 5. **成本阶梯实测（10.19pp 拆到底，别再用直觉算佣金）**：全免 40.20% →
>    +佣金税 37.79%（**−2.41pp / 23.7%**）→ +价差 22bp 31.45%（**−6.34pp / 62.2%**）
>    → +滑点 5bp 30.23%（−1.22pp / 12.0%）→ +冲击 0.2 为生产口径 30.02%（−0.22pp / 2.1%）。
>    **买卖价差是第一因（62%），税费第二（24%），冲击可忽略（2%）。**
>    **佣金"最低 5 元放大 4 倍"是错的**：实测 6 年费用 15711 元，取消最低值只降到
>    14524 元（**仅省 8% / 0.20pp**）——本金从 5 万涨到 23.9 万后单笔已 1~2.4 万元，
>    费率早过门槛。真正能省的是**费率**：机构档万 0.8 无最低 → 1641 元、年化 +1.9pp
>    （30.02%→32.26%），属券商议价而非策略优化。印花税卖出万 10（约 1.1pp）无人能免。
> 6. **给 5 万级小资金回测时 `impact_coef` 应设 0**：单笔 5000 元 / ADV 3 亿 =
>    参与率 0.0017%，6 年影响仅 −0.23pp（每年 0.04pp），纯误差。同理仓库默认
>    `SLIPPAGE_BPS = 0.0`，回测传 5bp 是额外保守假设。
> 7. **换手 10.9 倍/年不是成本"主因"，是放大器**：`净收益 ≈ 换手倍数 ×(单位毛收益 −
>    单位成本)`。三档频次实测单位成本一致（0.71/0.65/0.59 pp 每倍换手），故成本只随
>    换手线性放大，与"调仓频次"无直接关系。**降单位成本不损失 alpha；降换手会掉 alpha**
>    ——这是"改执行通道成功、改策略全败"的根本原因。
>    频次对照（同信号）：月频 换手 10.9 倍 毛 37.79% 净 30.02% 成本占毛 20.6%；
>    周频 换手 30.0 倍 毛 34.36% 净 14.75% 成本占毛 **57.1%**（每次换手更少 63.4% vs
>    90.6%，但次数多 4 倍，且毛收益更低——双输）；半年频 换手 1.9 倍 毛 7.37% 净 6.25%。

> **端口约定**：Quant UI 后端固定 **17891**；CNE dashboard **8787**。历史上 AGENTS.md 曾写 8000，已废弃 —— 一律以 `scripts/start_backend_with_sync.ps1` 为准。

## 整夜挖掘监控（`overnight_mining_monitor.v2.py`）

脚本在仓库外：`C:\Users\zhoubw\Desktop\quant\overnight_mining_monitor.v2.py`。

**后端一律无窗口启动**（用户 2026-10-04 定调）：该脚本自 2026-10-04 起**缺省**用
`CREATE_NO_WINDOW` 拉起 `scripts/start_backend_with_sync.ps1`，并把 launcher/uvicorn/CNE 输出
重定向到 `C:\Users\zhoubw\Desktop\quant\logs\backend_console_<YYYYMMDD>.log`。

- 显式开关：`--backend-hidden`（缺省，等价于不传）；需要可见窗口时用 `--backend-console`。
- **为什么**（2026-10-04 实测两次）：原先 `CREATE_NEW_CONSOLE` 会留一个独立控制台窗口，
  误关该窗口 = 后端被杀 → monitor 要空等约 5 分钟才发现并重拉；且**后端重启会把已 stop 的
  run 复活成 `running`**，害得下一段 monitor 白等（需再 stop 一次才清掉）。无窗口启动同时
  消除了"窗口被误关"这一整类事故。
- 标准调用：

```powershell
D:\Quant\quant_ui\.venv\Scripts\python.exe C:\Users\zhoubw\Desktop\quant\overnight_mining_monitor.v2.py `
  --repo D:\Quant\quant_ui --research-mode report --deadline 07:00 --max-turns 8 --backend-hidden
```

## 关键文档指针

- `docs/alphaagent_architecture.md` — 核心流程（启动链路/挖掘循环/三层约束/认知层升级/评估引擎/入库两阶段/候选库管理/因子中台/研究记忆）、评估档位推断、REST API 全表、关键设计决策、聚宽 JQ Shim 兼容层。**改这些模块前先读它。**
- `docs/specs/` — 各功能 spec（如 `alphaagent_mine_precheck_spec.md`、`alphaagent_prompt_contradictions_repair_spec_v2.md` 等）。
- 门槛数值唯一真源在代码：`delivery_criteria.DeliveryCriteria`（由 research_spec 注入），prompt 渲染（`to_prompt_text()`）同源，杜绝口径漂移。

## 依赖

见 `requirements-alphaagent.txt`：agentscope, openai, numba, jieba。