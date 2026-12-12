# AlphaAgent 效果诊断 · 缺陷索引与复核清单

> **本文件由 `scripts/gen_defect_index.py` 从
> [`alphaagent_effect_diagnosis_20261203.md`](alphaagent_effect_diagnosis_20261203.md)
> 机械抽取生成，不要手改。** 文档改了重跑脚本即可，索引永不失同步
> （这是缺陷 CQ「注释表与实现差 2 个值」的直接对策）。

当前收录：**340 个缺陷编号**、**24 条复核问**。

## 怎么用这张表

1. **查一个编号** → 下表给出描述与最终状态；行号可跳正文细节。
2. **同一个编号出现多行** = 后续章节修正了前文。表里取**最后一行**的状态
   （最新结论），描述取**第一行**（原始定义）。正文可能有被推翻的旧结论，
   以最后一行为准。
3. **状态列**出现「已推翻 / 已作废 / 已修正」= 我之前的**判断**被数据推翻，
   不是代码缺陷。这类条目同样要保留 —— 它们是复核清单的来源。
4. 状态列出现「已修」后面跟提交号 = 该缺陷已闭环，可 `git show <号>` 复核。

## 缺陷全表

| 编号 | 描述 | 最终状态 | 正文 |
|---|---|---|---|
| **AB** | 撤销不回灌 zoo | 已修（两个新脚本） | [:L4426](alphaagent_effect_diagnosis_20261203.md#L4426) |
| **AC** | 正式库指标位置三种格式，审计整块 or 回落 | 已修（_deep_merge） | [:L4424](alphaagent_effect_diagnosis_20261203.md#L4424) |
| **AD** | tradable_depth_excess 漏补（2/152） | 已修（回填 151/152） | [:L4425](alphaagent_effect_diagnosis_20261203.md#L4425) |
| **AE** | promoted_at 不随重写更新 | 待修 | [:L4427](alphaagent_effect_diagnosis_20261203.md#L4427) |
| **AF** | engine_gate_full_pool.py 只输出 JSON、不写 registry | 部分修复：不写 registry 照旧，但结果现在带 ruler 可追溯 | [:L4614](alphaagent_effect_diagnosis_20261203.md#L4614) |
| **AG** | promote_candidates.py 不传 rebalance_freq | 已修 + 单测 | [:L4613](alphaagent_effect_diagnosis_20261203.md#L4613) |
| **AH** | amount_q 全池脚本默认 0.0、submit 默认 0.2 | 标签层已堵（报实际生效值），配置层仍两套 | [:L4615](alphaagent_effect_diagnosis_20261203.md#L4615) |
| **AI** | ST mask 只在 submit 侧 | 待修 | [:L4616](alphaagent_effect_diagnosis_20261203.md#L4616) |
| **AJ** | 分段物化 vs 全量物化 | 已修 938bbf8。分段求值不提供前视保护（§70.3 实测 6/6 逐点相同），代价是段首 min(window-1, 段长) 天值不真实（20/152 因子过半，1 个整段），后果是 ±23pp 且方向随窗口翻（§70.5）。按 §70.7 方案 C 实施：删掉分段、一次全量求值，两处 ruler 标签改 full，测试断言反转（新 tests/test_submit_materialize.py 9 passed） | [:L4617](alphaagent_effect_diagnosis_20261203.md#L4617) |
| **AK** | §32.5 把 36.5pp 归因为「panel 窗口衰减」 | 已更正 | [:L4618](alphaagent_effect_diagnosis_20261203.md#L4618) |
| **AL** | engine_gate 用「每次调仓换手」比「日均换手门槛」 | 本节省略修正；命名问题降级为「可读性缺陷」 | [:L4769](alphaagent_effect_diagnosis_20261203.md#L4769) |
| **AM** | max_drawdown = 0.30 落在 val 窗口 dd 支撑集之外 | 仅对 38 个 pending_recheck 成立。 全池通过率 4.0%，门槛落在 p10 之下——极严，但方向正确。§34 标题的「恒假门槛」是过度概括 | [:L4768](alphaagent_effect_diagnosis_20261203.md#L4768) |
| **AN** | 回撤类指标在选股层无 OOS 判别力（与算法无关） | 改为「判别力弱」：全池 AUC 0.5462 / Spearman +0.1243，优于随机但弱于收益类（0.6162） | [:L4896](alphaagent_effect_diagnosis_20261203.md#L4896) |
| **AO** | §34.8 的推荐 (b) 无效 | 维持，但理由要限定：38 子集上的 0.4517 本身不可信，全池未测；保留「不作门槛」的结论 | [:L4897](alphaagent_effect_diagnosis_20261203.md#L4897) |
| **AP** | — | 探针样本偏差：拿 pending_recheck 这类已被上游筛过的子集做「门槛有效性」判断，会得出与全池相反的结论（AUC 0.4517 vs 0.5462、Spearman −0.10 vs +0.12）。任何「门槛该不该改」的评估必须用全池，不能用子集 | [:L4977](alphaagent_effect_diagnosis_20261203.md#L4977) |
| **AQ** | 历史 registry 数字无 ruler，无法判断当年口径 | 已记录；回填不可行（信息已丢失），只能靠重跑来重建基线 | [:L5148](alphaagent_effect_diagnosis_20261203.md#L5148) |
| **AR** | 一次性诊断脚本硬编码 direction=1，负 IC 因子方向反 | r36_ruler_ab.py 已修；r34_pending_rescan.py 不修（38 子集零负 IC，不影响已有结论） | [:L5231](alphaagent_effect_diagnosis_20261203.md#L5231) |
| **AS** | direction 取训练期 IC，\ | 已记录；min_train_abs_ic=0.025 部分覆盖，engine_gate_failed 22 个里仍有 1 个漏网 | [:L5232](alphaagent_effect_diagnosis_20261203.md#L5232) |
| **AT** | enforce_nav_gates=False（2026-10-22~12-05）让负超额组合合法进库 | 已修（bbe1716）；6 周窗口内 8 个 run 判错；历史入库组合未回溯审计 | [:L5330](alphaagent_effect_diagnosis_20261203.md#L5330) |
| **AU** | ML 训练 run 不落盘 gate_amount_q / gate_top_n / gate_capital | 已修（本轮）：session_start 补 7 字段 | [:L5331](alphaagent_effect_diagnosis_20261203.md#L5331) |
| **AV** | ML gate 调用无 ruler，与单因子 submit 口径混淆 | 已修（本轮）：ruler_source="ml_gate" + 5 项 extra | [:L5332](alphaagent_effect_diagnosis_20261203.md#L5332) |
| **AW** | 同窗口不同采样/拆分方式 OOS 超额跨度 27pp，但采样方式不入档 | 已记录；ruler_extra["eval_mode"] 部分覆盖，采样对齐方式尚未入档 | [:L5333](alphaagent_effect_diagnosis_20261203.md#L5333) |
| **AX** | excess_annual 在 <365 天窗口上被放大 2–4 倍，53% 的历史 run 落在 <7 个月窗口 | 已标记（ruler.window_days / short_window）；硬门/换指标未做 | [:L5469](alphaagent_effect_diagnosis_20261203.md#L5469) |
| **AY** | strict 模式 train_start=mining_end + train_months=18 ⇒ 第一折 OOS 只剩 183 天，第二折空转 | 已记录；方案 A/B/C 待用户定 | [:L5470](alphaagent_effect_diagnosis_20261203.md#L5470) |
| **AZ** | 「2 折滚动」事件与「实际 1 折有效」不一致，事件流不报空转折 | 已记录；total_folds 应区分「生成折数」与「有效折数」 | [:L5471](alphaagent_effect_diagnosis_20261203.md#L5471) |
| **BA** | --help 对 help= 里的裸 % 无防护，一个百分号即让整页帮助崩成 traceback；py_compile 与训练跑都测不出 | 已修（aea934c，改汉字表述）；通用规矩：argparse help 的 % 写 %% | [:L5597](alphaagent_effect_diagnosis_20261203.md#L5597) |
| **BB** | 前期文档把年化指数写成 250/日历天，实际是 244/交易日数；两者差 46%（183 天例） | 已订正（本节）；结论不变，公式表述已改 | [:L5598](alphaagent_effect_diagnosis_20261203.md#L5598) |
| **BC** | min_excess_sharpe=0.5 在 183 天窗口上检验力仅 50%，误判率 27.5%，通过率与纯噪声不可区分（p=0.38） | 已量化；换判据方案见 §41.6，未落地 | [:L5727](alphaagent_effect_diagnosis_20261203.md#L5727) |
| **BD** | gate 指标只存点估计，不存 n（交易日数）/ T（年数），无法回算置信区间 | 已记录；ruler 已有 window_days（§40.5），缺 nav_days 与 excess_sharpe 的 SE | [:L5728](alphaagent_effect_diagnosis_20261203.md#L5728) |
| **BE** | 净值序列不落盘，report.json 只有点估计 ⇒ 历史 run 无法按新口径回算，换判据必须全量重跑 | 已量化（88 个 run 零个存 nav）；修复方案见 §42.4，未落地 | [:L5812](alphaagent_effect_diagnosis_20261203.md#L5812) |
| **BF** | 20260905_173343/report.json 以 GBK 写盘，UTF-8 读取崩；扫库脚本若用 try/except 会静默漏掉 | 已定位；未清洗 | [:L5813](alphaagent_effect_diagnosis_20261203.md#L5813) |
| **BG** | submit.py:1195 只搬 engine_gate_result["metrics"]，ruler/diagnostics/thresholds 全丢 ⇒ 133 条 gate 记录零口径标注 | 已修；存量不可回填 | [:L5887](alphaagent_effect_diagnosis_20261203.md#L5887) |
| **BH** | 既有测试失败是 11 个而非 10 个（漏跑 submit 组）；turnover_gate_limit 分档后三个测试未同步 | 已核实来源；测试未修 | [:L5914](alphaagent_effect_diagnosis_20261203.md#L5914) |
| **BI** | engine_gate.py:269 门控读类默认值（恒 False）而非调用方 policy ⇒ enforce_turnover_gate=True 传了不生效 | 已修（3bb45b1） | [:L5973](alphaagent_effect_diagnosis_20261203.md#L5973) |
| **BJ** | 换手门回落值用 DeliveryCriteria.defaults().turnover_gate_limit，读它自己的 freq（weekly）⇒ policy["freq"]="monthly" 也拿 0.65，分档形同虚设 | 已修（3bb45b1）；21 个 run 为实证 | [:L5974](alphaagent_effect_diagnosis_20261203.md#L5974) |
| **BK** | 既有测试失败真实基线 13 个（我连续两轮报 10、11）；病根是「把跑过的文件当全部」 | 已修（32f5eb1）；方法已记入 §43.7 | [:L5975](alphaagent_effect_diagnosis_20261203.md#L5975) |
| **BL** | 两次语义变更（2026-10-20 增量轨 / 2026-10-26 换手门默认关闭）均未同步受影响测试，且默认关闭让断言静默失效 | 已修（32f5eb1）；检查项已记入 §43.9 | [:L5976](alphaagent_effect_diagnosis_20261203.md#L5976) |
| **BM** | 换手门在 ML 链路 85 个 run 上 0 次拦截：开着的 8 个月分档错位、关着的 7 周完全不判 | 前半由 3bb45b1 修；后半是 2026-10-26 口径选择，需单独决定 | [:L6094](alphaagent_effect_diagnosis_20261203.md#L6094) |
| **BN** | 指标命名与语义不符（avg_daily_turnover 实为 per-rebalance），误导诊断十余轮 | 未修；建议改名或加 turnover_basis 标签 | [:L6095](alphaagent_effect_diagnosis_20261203.md#L6095) |
| **BO** | excess_sharpe 对偏度不敏感，系统性偏袒左尾厚的组合（13/85 实测，100% 单向）⇒ 这是 §41「检验力 50%」的机制解释，不是噪声问题 | 未修；excess_profile 已提供代理字段，需改准入判据 | [:L6175](alphaagent_effect_diagnosis_20261203.md#L6175) |
| **BP** | 6 个 ML run 的 thresholds 三项俱全却 fail_reasons=[]，因 enforce_nav_gates=False 整段跳过（AT 的实测受害者，时间窗 2026-11-08~11-28 完全吻合） | AT 已修（bbe1716）；本节补上量化：ML 链路 6 个 | [:L6176](alphaagent_effect_diagnosis_20261203.md#L6176) |
| **BQ** | gate.passed 无版本标记：存量 47 个 passed=True 里 30 个（63.8%） 按当前 nav 门槛应 fail，因 AT 窗口内 nav 门整段跳过 | 未修；bbe1716 只影响新 run，存量不可回填 | [:L6283](alphaagent_effect_diagnosis_20261203.md#L6283) |
| **BR** | report.json 缺 policy 快照（enforce_nav_gates/freq/amount_q 等判定条件未存），导致判据口径不可追溯 | 已修：ruler 追加 enforce_nav_gates / enforce_turnover_gate / max_avg_daily_turnover 三键（_build_ruler，延迟 import EngineGateCriteria），25 个 ruler 单测锁定；存量 88 个 report 不可回填 | [:L6284](alphaagent_effect_diagnosis_20261203.md#L6284) |
| **BS** | 我自己的重裁脚本漏 abs()（dd > max_dd 应为 abs(dd) > max_dd），首次把 max_drawdown 失败数误报为 0 | 已修（本节内）；方法教训记入 §46.5 | [:L6285](alphaagent_effect_diagnosis_20261203.md#L6285) |
| **BT** | benchmark 是合格池等权收益而非市值加权指数，小票行情下基准被拉到年化 72%，导致 excess_annual 系统性偏负（主评估窗口 33/85 个 run 受影响，超额中位 −17.48%；同策略在公允基准下 +9.18%） | 未修；三条修法见 47.7 | [:L6411](alphaagent_effect_diagnosis_20261203.md#L6411) |
| **BU** | bench_metrics 在 result.py:113 算出但 train_ml_composite 未落库，88 个 report.json 零个有基准信息，基准强度 8 个月无人核算 | 已修：run_engine_gate 返回值追加 bench_metrics（含 年化收益 等全套），ruler 同步加 bench_annual；train_ml_composite 的 "gate": gate_result 是整体赋值故自动带上；4 个新单测含恒等式验证 (1+annual)/(1+excess) == 1+bench；存量不可回填 | [:L6412](alphaagent_effect_diagnosis_20261203.md#L6412) |
| **BV** | daily_overlap 命名误导：实为「相邻调仓的持仓重合率」（topn_selection_overlap），不是「与基准的持仓重合」。与 BN（avg_daily_turnover）、max_drawdown 同属「从名字推断语义」类的第三次踩坑 | 未改名；已在 §48.3 注明真实语义 | [:L6515](alphaagent_effect_diagnosis_20261203.md#L6515) |
| **BW** | §47.4 把 bench<20% 当「基准公允」，混入 bench<0 的躲跌 run，得出「策略有效 +9.18%」的错误结论；真实 FAIR 子集 −3.44%（全样本）/ +1.18%（≥2025） | 已修（本节 + scripts/audit_bench_fairness.py）；§47.4 原文保留作对照 | [:L6516](alphaagent_effect_diagnosis_20261203.md#L6516) |
| **BX** | 88 个 stacking run 的实验设计存在系统性混杂：freq 与窗口一一对应（19 个窗口里 18 个只含单一 freq），amount_q/top_n/模型族同样随批次整体变动，导致任何跨批次比较都在比较批次而非参数 | 未修；需按 §49.5 做 12-run 矩阵 | [:L6627](alphaagent_effect_diagnosis_20261203.md#L6627) |
| **BY** | §48.2 用 freq 分组得出「daily 灾难 / weekly 有效」，控制窗口后不成立（唯一同窗口对照 daily +0.66% vs weekly −7.43%，n=1 vs n=1） | 已修（本节）；§48.2 原文保留作对照 | [:L6628](alphaagent_effect_diagnosis_20261203.md#L6628) |
| **BZ** | --train-months 18（默认值）导致 folds=1，8 个 run 的 OOS IC 中位 −0.031（1/8 为正）、净 alpha −48%，却被当作「策略失效」的证据；folds>=2 的 317 条记录 IC 中位 +0.0683、84/86 为正 | 已修：默认 18 → 12（638 天里 550 → 366，剩 88 → 272 天，折数 1 → 2，年化指数 4.14 → 1.34）。§50.3 同时订正两处原文错误（min_oos_months 默认 12 不是 6、且只告警不改折生成）。新增 tests/test_train_ml_defaults.py（5 个守卫：默认值、训练窗≥折长、help 无裸 %） | [:L6775](alphaagent_effect_diagnosis_20261203.md#L6775) |
| **CA** | 准入门槛无折数下限：EngineGateCriteria 不检查 folds，folds=1 的 run 可以和 folds=11 的 run 用同一套 thresholds 通过裁决 | None = None；run_engine_gate(..., n_folds=...)；四态裁决 ①None不检查 ②n_folds<min → insufficient_folds ③>= 通过 ④配了但没传 → folds_unknown（不静默通过，同 BI 教训）；ruler/thresholds 同时记 n_folds+min_folds；train_ml_composite 传 len(folds)；5 个新单测，合计 34 passed。默认 None 保持单因子链路向后兼容（它没有 fold 概念） | [:L6776](alphaagent_effect_diagnosis_20261203.md#L6776) |
| **CB** | §49.4 把 folds=1 的 8 个 run 的崩溃读成「选股方向反了」，实际是单折 + 29~63 个交易日样本导致 IC 估计不可靠；同窗口多折的 IC 是 +0.1099 | 已修（§50.4）；§49.4 原文保留作对照 | [:L6777](alphaagent_effect_diagnosis_20261203.md#L6777) |
| **CC** | 两类污染（基准口径、折数不足）叠在同一批 run 上：FAIR & folds=1 n=10 净 −48.32%，FAIR & folds≥2 n=23 净 +5.55%，差 53.87pp；全样本中位 −3.44% 因此比干净池低 8.99pp | 已定位；修法 1 已做、修法 2 半做、修法 3 未做 | [:L6890](alphaagent_effect_diagnosis_20261203.md#L6890) |
| **CD** | 换手率对净 alpha 的影响被系统性低估：phase1_smooth15 换手 0.3629 → 成本 2.83%、净 −1.43%（毛 +1.40%）；对照 weekly 中位换手 0.4907 → 成本 3.83%。换手 0.49→0.30 可让净 alpha +2pp，超过多数参数调整的收益 | 未做；建议在下一轮 A/B 里加 buffer_ratio / no_trade_band 两档 | [:L6891](alphaagent_effect_diagnosis_20261203.md#L6891) |
| **CE** | 历史 88 个 report 的 gate.ruler 全是空 {}：window_start/window_end/freq/amount_q/enforce_* 一个都没有。任何按「口径标签」分组的分析在这批数据上都做不了，只能靠 gate.window（恰好有）和 gate.freq（恰好有） | 已定位；修法 = 新 run 起会带 ruler，老 run 不可回溯 | [:L7030](alphaagent_effect_diagnosis_20261203.md#L7030) |
| **CF** | 口径开关（ST mask / amount_q / freq）使同一因子同一窗口的 excess_annual spread 中位 19.66pp、p90 35.77pp、max 63.49pp，是判定门槛 3pp 的 6.55 倍；每档 vs V0 有 14~18/86 个符号翻转；m_instft_v20_ret5 从 V0 −17.71% 到某档 +39.87% | 已实测（86/152）；修法 3 条均未落地 | [:L7276](alphaagent_effect_diagnosis_20261203.md#L7276) |
| **CG** | 但「约 2/3 因子超额为负」是真实分布（V0 21/86 正、最好档 V1 31/86 正），不能把「效果太差」全部归因于测量 | 已实测；结论需与 CF 同时报告，单报任一方都会误导 | [:L7277](alphaagent_effect_diagnosis_20261203.md#L7277) |
| **CH** | §53.4 第 4 项「移植 qlib EnhancedIndexingOptimizer」方向错误；QP 换手惩罚在 docs/ens9_research_log.md:122 与 AGENTS.md 已列入「已证伪 36 条」，三重证据封死（对偶于持仓惯性 / 方向指向 semiannual −21.68pp 悬崖 / 作用域只有 5.72% 方差） | 已修正（作废） | [:L7364](alphaagent_effect_diagnosis_20261203.md#L7364) |
| **CI** | 污染双向性：folds=1 的短窗口使年化指数达 4.14，产出 excess_sharpe = +2.2643、净 α +189.89%，是全表最亮数字；es > 1.2 的 7 个 run 0 个通过准入，干净池 23 个全部 ≤ 1.2。按夏普排序选 run 会 100% 选中污染样本 | 已实测；min_folds>=2 已能拦住（3e4b829），但「按夏普排序」这类人工流程无强制约束 | [:L7473](alphaagent_effect_diagnosis_20261203.md#L7473) |
| **CJ** | §41.4 正文写「85 个 run 里 excess_sharpe > 1.2 的只有 4 个」，实际 86 个里 7 个（漏算 3、总数错 1）。此前已发现未修，本轮修 | 已修正 | [:L7474](alphaagent_effect_diagnosis_20261203.md#L7474) |
| **CK** | §54.8 修法 1「min_excess_annual 改四档全 > 0」不成立：四档全过的上限是 19/89（V2 最差档），比 V0（21/89）更严但不更合理；且 Pearson( | 已作废（本节） | [:L7636](alphaagent_effect_diagnosis_20261203.md#L7636) |
| **CL** | §54 把 spread 整体归因为「口径不确定性」，实际主因是频率错配：monthly 因子 spread 中位 0.2325 是 weekly 0.1310 的 1.77 倍；spread 应重新定义为「频率稳健性」指标 | 已修正（§57.7） | [:L7637](alphaagent_effect_diagnosis_20261203.md#L7637) |
| **CM** | V0（当前探针口径：自身 freq + ST 开 + aq 0.2）是四档里 >0 最少的口径之一（21/89），比强制 weekly（V3, 32/89）和关 ST mask（V1, 31/89）都差 10~11 个因子 | 已实测，根因未定（ST mask 过严？还是因子声明的 freq 不可信？） | [:L7638](alphaagent_effect_diagnosis_20261203.md#L7638) |
| **CN** | §57.7「spread 小 = 频率稳健 = 好，应优先选 spread 小的因子」方向反了：spread<0.15 的 30 个因子 V0 中位 −0.1627、仅 3/30 为正，是所有分档里最差；机理是 spread 与 max4 的 Spearman +0.6513、与 min4 +0.0003——spread 由「最好那一档」驱动，大 spread 意味着「有一口径能起来」 | 已推翻（本节） | [:L7744](alphaagent_effect_diagnosis_20261203.md#L7744) |
| **CO** | §57.4 对「四档全过」的作废结论只对「当硬门」成立；作为筛子它是最强的一条（7 个 passers 的 V0 中位 +0.2248 vs V0>0 组 +0.0982，2.29 倍） | 已修正（§58.5） | [:L7745](alphaagent_effect_diagnosis_20261203.md#L7745) |
| **CP** | V0 vs mean4 Pearson +0.9405 ⇒ V0 单点读数与四档平均几乎等价；§57.5「V0 是最差口径」的表述需限定为「V0 的通过率最低」，不是「V0 的读数最差」 | 已修正 | [:L7746](alphaagent_effect_diagnosis_20261203.md#L7746) |
| **CQ** | 可追溯元数据「有基建、有设计、没人用」 | — | [:L7909](alphaagent_effect_diagnosis_20261203.md#L7909) |
| **CR** | materialize 硬报成 full 也是「名字骗人」 | — | [:L7923](alphaagent_effect_diagnosis_20261203.md#L7923) |
| **CS** | ／ 成因 ／ 口径污染（enforce_nav_gates=False 持续 44 天，缺陷 AT） ／ 统计功效不足（窗口太短，缺陷 CS） ／ | — | [:L8138](alphaagent_effect_diagnosis_20261203.md#L8138) |
| **CT** | §60.7 第 3 项作废（缺陷 CT） | — | [:L8340](alphaagent_effect_diagnosis_20261203.md#L8340) |
| **CU** | 索引能抓到 18 条 | 掩盖文档缺口 | [:L8592](alphaagent_effect_diagnosis_20261203.md#L8592) |
| **CV** | UTF-8 文件能读 | 漏掉 1 个 run | [:L8590](alphaagent_effect_diagnosis_20261203.md#L8590) |
| **CW** | 「UTF-8 字多」判 UTF-8 | 准备写坏 2 个正常文件 | [:L8591](alphaagent_effect_diagnosis_20261203.md#L8591) |
| **CY** | gate.thresholds 只落盘 6 个门槛 | — | [:L8772](alphaagent_effect_diagnosis_20261203.md#L8772) |
| **CZ** | 把 92 子集的极值当成了总体水平 —— min4>0 组 V0 中位高估 10.2pp（+0.2248 → +0.1229），且「min4>0 等价于 spread 小」方向说反。具体三处： | — | [:L8952](alphaagent_effect_diagnosis_20261203.md#L8952) |
| **DA** | gate 的判定在固定窗口下由参数噪声决定（窗内 es std 0.5053 ≈ 门槛 0.5） | — | [:L9155](alphaagent_effect_diagnosis_20261203.md#L9155) |
| **DB** | 把「多做实验」当成增加统计功效的手段 | — | [:L9398](alphaagent_effect_diagnosis_20261203.md#L9398) |
| **DC** | 池里存着当前代码无法求值的表达式（threshold=0.9 越界） | 未修（记录在案）：待决策「静默跳过 or 报错」 | [:L9545](alphaagent_effect_diagnosis_20261203.md#L9545) |
| **DE** | GATED_SIGNAL「每一次合法调用都必然塌缩」被候选池否证（4 塌缩 / 2 不塌缩），静态预检两个方向都错 | 已修：_precheck 改为只拦「门控输出上一个跨时间平滑都没有」的结构必然情形，带平滑的降级为告警交 collapse_ratio 实测（§67.3.1）；同时更正 operators.py 两处算子文档、behavior_rules.py 第 14 条 prompt 红线、test_mining_skills.py 一处 docstring 里的同一句全称断言。机制仍未确认，§67.3 里我原先编的 2^W 解释已就地更正为「未解释」 | [:L9540](alphaagent_effect_diagnosis_20261203.md#L9540) |
| **DF** | collapse_ratio 只在「已判不可用」分支返回 ⇒ 两处写着 30% 的门槛实际生效于 50% | 已修（c1e6c99）：成功分支也返回 collapse_ratio；tests/test_decile_collapse_ratio_contract.py 5 个契约测试 | [:L9541](alphaagent_effect_diagnosis_20261203.md#L9541) |
| **DG** | annualized_long_group_excess_return 用 duplicates="drop" + rank(method="first") 把常数簇伪造成十分位，报出 59.3% | 已修（c1e6c99）：加塌缩检测，collapse_ratio>0.5 或 k < n_deciles 即返回 nan；6 个测试 | [:L9542](alphaagent_effect_diagnosis_20261203.md#L9542) |
| **DH** | 前端「年化超额」列 COALESCE 恒回退到毛值十分组多头超额（0/152 有主键） | 已修（§70.111，2026-12-09）：根因不是前端排序列，而是 schema._flatten_backtest_metrics 用 setdefault 决定胜者（十分位组内口径永远第一、None 还会占位挡住后来源）、引擎腿键名写成 excess_annual（插件真键 annualized_excess_return）恒为 None 形同死码。改 constants.EXCESS_CALIBERS/RETURN_CALIBERS 口径登记表作单一真源 + _pick（is None 判缺）+ 三来源显式键 + *_source 随读数落库 + 补活引擎腿 + 爆表只标记不裁剪；_compact_metrics 白名单与 advisory 排序链均从登记表派生；回归 tests/test_memory_metric_caliber.py 12 项 | [:L9544](alphaagent_effect_diagnosis_20261203.md#L9544) |
| **DI** | collapse_ratio 的「10 组」与 stage_one 的「8 组」是两个口径，文案混用 | 已部分修（20b95ae）：_collapse_hint 同时点名两个口径，不再把逐日组数推成「stage_one 必然失败」；两个阈值的统一属口径决策，未动 | [:L9543](alphaagent_effect_diagnosis_20261203.md#L9543) |
| **DJ** | 主分支上挂着 3 个红测试 | — | [:L9930](alphaagent_effect_diagnosis_20261203.md#L9930) |
| **DL** | 交付落盘丢掉口径标签：submit.py:1373-1379 把 ruler 写进 test_report，但 :1396-1401 只取 .get("metrics") 入库 ⇒ registry 的 engine_gate / engine_gate_test 各只有 9 个指标，没有窗口/频率/top_n/amount_q/st_mask/materialize | 已修（§70.10，2026-12-05）：根因比原记录更窄也更严重——不是单纯「忘了写」，而是三条退出路径与入库路径不是同一段代码。实测 candidate_main 152 条里 engine_gate 覆盖 133、engine_gate_ruler 覆盖 0、engine_gate_test 覆盖 0；production_main 那 1 条 ingest_metrics.engine_gate / _test 都有、两个 ruler 都没有。133 条走的是 set_candidate_promotion(metrics_patch=_eg_metrics_patch(...))，而该函数只打包真值；入库路径的 test 段也只搬 .get("metrics")，把已写好 ruler 丢掉。修法：新增纯函数 _gate_caliber_patch(gate, prefix=...) 统一打包 ruler/thresholds/diagnostics，退出路径、val 入库段、test 入库段三处调用 ⇒ 从此每条记录都带尺子。存量 133+1 条不回填（ruler 不可从 9 个数字反推、按时间戳推得到的是混合口径、artifacts/ 不进 git 无法 revert），处置是让「不知道」可查询：engine_gate_ruler 缺失 = 口径未知。顺带发现并修正一条过期测试（test_eg_patch_none_and_empty 仍断言 AA 修复前的 is None），新增 3 条锁 | [:L9546](alphaagent_effect_diagnosis_20261203.md#L9546) |
| **DM** | GATE_MAX_DRAWDOWN = 0.30 是绝对阈值，位置错在支撑集之外：val 中位回撤 −0.4669、p95 已是 −0.314，连 95 分位都过不了；OOS 中位 −0.3576、p75 −0.301 | 已定量、未改默认（§70.11，2026-12-05）。三条实测结论：①我原来那句「量的不是因子而是窗口」说过头了——方差分解窗口只解释 12.8%、因子之间 87.2%，跨窗 Spearman +0.2510，回撤其实是这批因子里样本外最稳的量（比 excess_annual 的 +0.14~+0.22 还高），错的是阈值位置不是被量的对象；②净贡献只有 3/151，且两窗这 3 个互不相交；③它也不是当时的主约束——hold_overlap 才是（那份产物里 OOS 净增量 21/151，被它拒的 119 个超额中位 +9.79%、留下的 32 个 −4.52%，p=0.0037），但那条门槛已在 e29a81a（2026-12-05 05:30）关掉，我读的是它关掉前三小时的快照（§70.11 七已订正；该结论本身由本轮滑点实验独立验证：20bps 下差额不缩，仍 +15.2pp）。另外原记录的「42 倍」在盘产物里复现不出来（V0 OOS 产物已不在盘，同窗口同口径给 6.3 倍）。处置见 §70.11 六：先并入 AF 的八格重跑（滑点 0/10/20bps × aq 0/0.2 × 两窗口）再定阈值；excess_annual 净贡献为 0（被 excess_sharpe 吞，φ=+0.63/+0.69）也应一并摘 | [:L9547](alphaagent_effect_diagnosis_20261203.md#L9547) |
| **DN** | 增量轨免死通道在数据层不可用：resid_ic / increment 全池 152 条 152 条皆为 None ⇒ StageOneStats._increment_track 永远返回 missing_metrics，该分支从未生效；只有 harness_mine.py --increment / harness_submit.py 会算，submit 与 promote_candidates.py 都不传 increment_metrics | 已定（不接入 submit，保持 research-only）：§70.19 七定量——剔除反号后真实产能只有 2 条（liq20_w097_tsm50、vp_corr_x_roe_grouprank，增量比 0.338/0.383 刚过 0.30 线），而接入要多做一次 leave-one-out 组合残差化，抓住主链路 8~12 分钟/因子的重放成本。符号判据（DP）已先修好并留在研究侧；救回率若显著上升再按「先修 DP、再通电」顺序接 | [:L11556](alphaagent_effect_diagnosis_20261203.md#L11556) |
| **DO** | min_eval_days 默认 None ⇒ delivery_checker 的 n_days 下界从不生效 | √n 的论证；本轮补 151 条配对实测——n_days 与跨窗同号性 Spearman −0.0258（无分辨力），且 ≥120 门槛保留组两窗同号为正率 0.246 低于剔除组 0.456 ⇒ 开门只会更差。字段保留供显式开启 | [:L11772](alphaagent_effect_diagnosis_20261203.md#L11772) |
| **DP** | 增量轨用 abs() 抹掉符号一致性：raw_ic 与 resid_ic 反号（组合吃光信号、残差变反向噪声）时仍判通过 ⇒ 实测 43 条达标里 20 条反号、13 条是救援条目，DN 一旦通电等于导入噪声 | 已修（2026-12-05：_increment_track 增 raw*resid<0 ⇒ increment:resid_ic_sign_flip，harness_mine._increment_flags 同口径，阈值未动；存量 152 条无 resid_ic 故零影响） | [:L11738](alphaagent_effect_diagnosis_20261203.md#L11738) |
| **DQ** | 交付门两个净值阈值（min_excess_annual=3% / min_excess_sharpe=0.5）各自只有该量在 2 年裁决窗口内标准误的 0.08 倍 / 0.33 倍；151 个因子四角实测 excess_sharpe 最大 1.358，无一触及自身 2SE 噪声底（1.5~1.85） ⇒ 通过与不通过是噪声分区，不是质量分区 | 已修（处置落地）：三门降级为记录量，1e0677f；降级后四角 151/151，裁决移交 stage_two + 跨窗同号性 | [:L11900](alphaagent_effect_diagnosis_20261203.md#L11900) |
| **DR** | 持久化覆盖与「唯一真源」静默分叉：artifacts/alphaagent/research_specs/technical_monthly.json（2026-10-26 存）把 min_coverage / min_cs_autocorr / min_val_ic_retention 全设 0.0 并关掉 blind_test，而 fundamental 档无此覆盖 ⇒ 同 label 20d 的两档实际口径不同，该档 2026-10-26 之后的 run 没有盲测读数；拿 effective_research_spec 与文档「唯一真源」对账时表现为测试长期红 | 已定位（可见化）：两条测试改断言 default_research_spec，新增分叉守卫；是否清覆盖 / 是否强制显式确认 blind_test=false 待用户定调（§70.22 七） | [:L11999](alphaagent_effect_diagnosis_20261203.md#L11999) |
| **DS** | 「跨窗同号为正」被当作准入判据引用，实际判别力 p=0.148（69.1% vs 基线 62.9%）；「21/21」是过门子集内的选择效应 | 已定位（§70.23），判据脚本化并降级为必要条件过滤器；措辞纠正 | [:L12188](alphaagent_effect_diagnosis_20261203.md#L12188) |
| **DT** | 单因子门槛全部是「择优器」，而数据只在「否决」方向有支撑：全池底 20% OOS 均值 −6.80% vs 全池 +7.30%（p=0.0005），top20 择优 p=0.05~0.19、top10 不比 top20 更好；分层后否决力只属 weekly（底 20% −13.91%，p=0.026），monthly 无效 | 已定位（§70.24）；落点定为 ML 候选样本过滤（分位数），不进交付硬门；生产口径与组合层验收待跑 | [:L12314](alphaagent_effect_diagnosis_20261203.md#L12314) |
| **DU** | 组合层裁决窗口中位只有 0.50 年，年化超额的 SE 中位 50.7pp ⇒ 86 个 run 里 84 个（98%）的 \ | 已定位并落地判据（resolution.py，只标分辨率不改通过） | [:L12388](alphaagent_effect_diagnosis_20261203.md#L12388) |
| **DV** | ML 门禁固定按 freq=daily 调仓（来自 default_research_spec("technical")，静默覆盖 trading_config.GATE_FREQ="weekly"），而 5 日标签的多空日均价差是 1 日的 2.65 倍、日频年成本中位 10.2% ⇒ 日频 run 超额中位 −17.4% vs 周频 +11.9%，但两者与窗口长度共线（短窗层内差 3.7pp / 长窗 11.2pp）⇒ 不可辨识 | 受控 A/B 已跑（§70.29）：判不动（两臂 z −0.16/−0.19，差值 1.25pp 是 SE 54pp 的 2.3%），且点估计方向相反（weekly 超额 −1.25pp、超额夏普 −0.0666）。⇒ 不改 freq，--gate-freq 留作记录口径。附带钉死一条（§70.29 四已订正）：top_n=10 在 10 万资本下实际只持 4.9 名，根因是买入段不复用现金（sell_down_to_target=False）而不是资本——资本 ×10 只到 5.00 名，开 sell_down 才到 9.84 名（§70.30） | [:L12389](alphaagent_effect_diagnosis_20261203.md#L12389) |
| **DW** | 「跑 N 个 run 挑最好的」没有多重比较校正：PSR/DSR/MinTRL 全缺，最好读数 2.264 与零假设下 E[max SR]=2.120（N=86）同量级，校正后 DSR 只有 0.529，86 个 run 里 DSR≥0.95 的 0 个 | 两个判据都已实现（significance.py 10 tests + pbo.py 6 tests），只当记录量、不入 passed；DSR 已接入 train_ml_composite（--dsr-trials）；PBO 缺数据（零个 nav.parquet），下一批 A/B run 落盘后即可跑 | [:L12611](alphaagent_effect_diagnosis_20261203.md#L12611) |
| **DX** | max_abs_corr 的 stage_one（0.5）与 stage_two（0.4）量的是同一份 similarity.max_abs_corr ⇒ [0.40,0.50) 必死（实测 43/152 = 28.3% 落在该区间）；参照集随库单调膨胀 ⇒ 交付资格含入库顺序（Spearman +0.2142，第一批中位 0.2755 vs 后续 0.34~0.38）；StageOneCorrelation docstring 写的「候选池」与实现不符；_detect_replacement 有裸 0.4 | 阈值不动（这是真冗余控制，不是噪声分区）；已订正 docstring、常量收口、死门写进纪律；两档合并或 stage_one 改量候选池冗余留待用户定调 | [:L12783](alphaagent_effect_diagnosis_20261203.md#L12783) |
| **DY** | 买入段按 pv·pct 整额下单、不扣已持市值（且只在 sell_down_to_target=True 时扣），名单内老持仓被逐日追买、现金在前半截吃光 ⇒ top_n=10 实测单票权重达目标的 6.23 倍（62%）、HHI 0.6108（等效 1.6 只票）、有效名数 3.95、拒单 现金不足 906 次（≈7.3/日），与资本无关（资本 ×10 只到 5.00 名） | 已修（§70.31）：股票腿、基金腿、core/paper/rebalance.py 三处买入预算无条件改为 pv·pct − 已持市值，budget<=0 跳过且不记拒单；sell_down_to_target 只保留减仓义。修复后 default = 9.84 名 / HHI 0.1835 / 456 拒单 / 夏普 1.52 / 回撤 −11.49%，与修复前 sell_down 臂逐项相同；top_n=20 吃到 19.68 名。超额由 −7.69% 变 −10.29%（集中度曾贡献 β，z 仍 −0.21 判不动）。⇒ 2026-12-06 之前的全部净值读数一律降级为旧口径参考。残留：满仓不减仓时最大权重仍达目标 2.32 倍，weight_band=0.15 的绝对比例语义过宽，收窄需单独 A/B；core/paper 修复尚未用真实模拟盘回放验证 | [:L13086](alphaagent_effect_diagnosis_20261203.md#L13086) |
| **DZ** | 成本没有独立核算层 + 换手没有预算：费率塞在成交价里（core/execution.py 的 px×(1±slippage)、cash -= amount+fee）⇒ ①扫滑点会改成交路径，成本与选股耦合；②净值上分不清 alpha 与成本。而 max_swaps 默认 0（无上限）+ freq=daily ⇒ 实测单边换手 46 倍/年、年化成本 8.36%、成本拖累超额 −3.44pp | 已量化为记录量，默认不动（§70.32）：新增 scripts/probe_trade_cost.py（事后分账 + 毛/净分解 + 换手溯源 + --grid）与 scripts/probe_random_null.py（组合层置换检验）；max_swaps=1 实测把年化成本压到 0.81% 且毛 alpha 无可测损失，但改默认 = 改口径，必须先跑正式 A/B（DV 那种同命令单变量形态）再定；在此之前所有净值读数仍是「换手上限 = 无」的口径 | [:L13238](alphaagent_effect_diagnosis_20261203.md#L13238) |
| **EA** | 持仓权重探针的日期错位 —— §70.31 全部权重读数作废，weight_band 残留关闭 | — | [:L13394](alphaagent_effect_diagnosis_20261203.md#L13394) |
| **EB** | 分数有信息，但信息几乎全在负侧 —— §70.32「排序无可测信息」只能限缩到组合层 | — | [:L13520](alphaagent_effect_diagnosis_20261203.md#L13520) |
| **EC** | 引擎全程用原始价，不做复权：core/engine/prepare.py:137 是 close = pivot("close")，adj_close/adjfactor 在 core/engine/ 全目录 grep 零命中 ⇒ 除权除息 / 送转的 ex-date 跳空被当成真实亏损且永不回补。全样本调整事件 28464 个（占 (票,日) 的 0.644%），gap = raw_ret − adj_ret 均值 −2.25%、1% 分位 −31.58%、 | 已定位，未改口径（§70.43）：组合层 top10 年化被低估 +2.29pp / +9.01pp（两窗同向）、夏普 1.43→1.49 / 3.15→3.47、窗口二最大回撤 −20.10%→−19.71%。机制确定（记账错误，不是随机效应）但量级随窗口内送转分布不稳（2.29 vs 9.01）⇒ 所有绝对年化/夏普/回撤读数一律是下界。超额读数不受影响：组内基准下 D1/D10 差 ≤1.07%、Q5 D1 差 ≤0.56% ⇒ §70.35 / §70.41 的负侧结论不受污染。修复不能简单换成 adj_close（会破坏整手取整与现金一致性），正解是在除权日按 adjfactor 调持股数 + div_cash_div 入现金，属改口径、须独立 A/B | [:L13239](alphaagent_effect_diagnosis_20261203.md#L13239) |
| **ED** | ST 免于 5% 涨跌停判定：st_mask 静默失效 + 策略 ST 超配 5.7 倍：core/engine/prepare.py:215 的 st_mask 只从 CNE trading_status 取（_load_st_mask_for），而 except (CneUnavailable, Exception) 把失败静默吞掉 ⇒ 当前环境实测直接抛 CneUnavailable: CNE trading_status 无数据 ⇒ build_limit_flags 退化用板块 10% 判 ST 涨跌停 ⇒ 引擎以为 ST 涨停还能买入、跌停还能卖出。面板本身有 is_st（覆盖率 100%、ST 占 (票,日) 2.9345%），但 alpha_panel_to_engine_frame 从不带出该列（ENGINE_PANEL_OPTIONAL 无 is_st）⇒ 引擎拿不到。而 top10 组合 ST 持仓权重 14.96% / 14.79%（池里只有 2.6%，超配 ≈5.7×）、买入命中 ST 13.66% | ≥2）⇒ 改默认。修复后四窗超额 +12.13% / +15.56% / +17.17% / +5.57%、HAC t +0.74 / +0.78 / +0.91 / +0.43 ⇒ 旧口径下那点「超额」全部落在噪声里 | [:L13240](alphaagent_effect_diagnosis_20261203.md#L13240) |
| **EE** | AST 解析器把 re.match 放在字符级热循环里（O(L²)，且藏两个语义 bug） | — | [:L14965](alphaagent_effect_diagnosis_20261203.md#L14965) |
| **EF** | 自引用变量赋值让结构分析死循环（内存检索 / 因子诊断挂死） | — | [:L15008](alphaagent_effect_diagnosis_20261203.md#L15008) |
| **EG** | list_fields 的缓存发现规则过期 ⇒ 工具永久失效 | — | [:L15065](alphaagent_effect_diagnosis_20261203.md#L15065) |
| **EH** | resolution_stats 的 σ 是「几何年化 ÷ 算术夏普」，混合口径把 z 放大 3.5 倍（2026-12-06，已修） | — | [:L15553](alphaagent_effect_diagnosis_20261203.md#L15553) |
| **EI** | ridge 腿被「全特征有限」规则饿死，--model both 实际是 96% 手 LGBM | — | [:L15620](alphaagent_effect_diagnosis_20261203.md#L15620) |
| **EJ** | 基准取「开盘对开盘」而净值取「收盘对收盘」——超额 σ 被撑大 2.27 倍、z 被压掉一半（2026-12-06，已修） | — | [:L15773](alphaagent_effect_diagnosis_20261203.md#L15773) |
| **EK** | 事件驱动引擎（core/event_engine/runner.py）的基准是开盘对开盘，而它的净值按收盘估值——EJ 的第二处；回测页 / 聚宽复现 / 模拟盘的超额口径同错（2026-12-06，已修） | — | [:L15997](alphaagent_effect_diagnosis_20261203.md#L15997) |
| **EL** | 事件驱动引擎完全没有企业行为处理（core/event_engine/ 内 adjfactor 零命中）——除权除息跳空被当成真实亏损，EC 的同型未修点（2026-12-06，已修，见 §70.65） | — | [:L15998](alphaagent_effect_diagnosis_20261203.md#L15998) |
| **EM** | 除权除息记账的基准侧把「收益率」与「调整倍数」直接相乘（ret·r），事件日误差恒为 r−1（4/4 窗单向、HAC t +2.90~+6.51），基准被系统性低估/高估，组合层超额被压低 1.9~4.8pp（2026-12-06，已修） | — | [:L16055](alphaagent_effect_diagnosis_20261203.md#L16055) |
| **EN** | 引擎面板（core.data.load_panel）默认前复权且 _finalize_stock_df 丢掉 adjfactor/is_st ⇒ EC/EL/ED 在 UI 回测路径上静默失效、且价格不是可交易价（整手/最小额 feasibility 错 3 倍）、不可复现；两条链路数字不可比（2026-12-06，已修） | — | [:L16150](alphaagent_effect_diagnosis_20261203.md#L16150) |
| **EO** | is_st / adjfactor 的第三、第四条链路（2026-12-06） | — | [:L16178](alphaagent_effect_diagnosis_20261203.md#L16178) |
| **EP** | Brinson 归因的两处口径错误（位置错位 + 未复权收益）（2026-12-06） | — | [:L16311](alphaagent_effect_diagnosis_20261203.md#L16311) |
| **EQ** | is_st 在 2018–2024 全为 0，ED 的 5% 判限在 UI 链路上整体空转 | — | [:L16231](alphaagent_effect_diagnosis_20261203.md#L16231) |
| **ER** | 模拟盘持仓股数不含企业行为，与净值口径互斥（2026-12-06） | — | [:L16393](alphaagent_effect_diagnosis_20261203.md#L16393) |
| **ES** | 场外基金净值的分红/折算跳空被当成真实亏损（2026-12-06） | — | [:L16449](alphaagent_effect_diagnosis_20261203.md#L16449) |
| **ET** | 基金执行器签名漂移，整条场外基金回测 100% 不可用（2026-12-06） | — | [:L16540](alphaagent_effect_diagnosis_20261203.md#L16540) |
| **EU** | 前瞻收益用未复权价，IC/分组价差被企业行为污染（2026-12-06） | — | [:L16609](alphaagent_effect_diagnosis_20261203.md#L16609) |
| **EV** | 引擎内置因子用未复权价，动量/波动/突破因子被 ex-date 跳空污染（2026-12-06） | — | [:L16723](alphaagent_effect_diagnosis_20261203.md#L16723) |
| **EW** | 风险模型的截面 z 多除一次「名数」，风格暴露退化成三值变量（2026-12-06） | — | [:L16835](alphaagent_effect_diagnosis_20261203.md#L16835) |
| **EX** | style_state 的载体也用未复权价，约 4.9% 的交易日被贴上错误状态（2026-12-06） | — | [:L16964](alphaagent_effect_diagnosis_20261203.md#L16964) |
| **EY** | 卖出印花税按一个常数收全价，减半之后每边多扣 0.0005（2026-12-06） | — | [:L17115](alphaagent_effect_diagnosis_20261203.md#L17115) |
| **EZ** | 三项法定费用被合成一个费率再套最低佣金，小额卖出单被系统性少收（2026-12-06） | — | [:L17286](alphaagent_effect_diagnosis_20261203.md#L17286) |
| **FA** | EQ 的回填用缓存「覆盖」面板 ST 标记，并在缓存右端之外静默清零（2026-12-06） | — | [:L17498](alphaagent_effect_diagnosis_20261203.md#L17498) |
| **FB** | 页面/API 回测的调仓规则与交付门禁、文档基线不是同一套（2026-12-06） | — | [:L17596](alphaagent_effect_diagnosis_20261203.md#L17596) |
| **FC** | walk-forward / 参数扫描分页跑的是另一套交易规则（2026-12-06） | — | [:L17715](alphaagent_effect_diagnosis_20261203.md#L17715) |
| **FD** | industry_cap 在量产配置下几乎空转（2026-12-06） | — | [:L17844](alphaagent_effect_diagnosis_20261203.md#L17844) |
| **FE** | 行业字典的键空间与覆盖率双错，industry_cap 退化成「全组合 2 只」（2026-12-06） | — | [:L17964](alphaagent_effect_diagnosis_20261203.md#L17964) |
| **FF** | POST /api/sweep 读了请求模型里从未声明的字段，「参数稳健性」页四个模式全 500（2026-12-06） | — | [:L18101](alphaagent_effect_diagnosis_20261203.md#L18101) |
| **FG** | 回测归档只记「选股输入」不记「执行口径」，两条不同净值的 run 带同一个 params（2026-12-06） | — | [:L18304](alphaagent_effect_diagnosis_20261203.md#L18304) |
| **FH** | 代码面板 9 个参数里 5 个到不了引擎，其中 2 个是全仓不存在的概念（2026-12-06） | — | [:L18403](alphaagent_effect_diagnosis_20261203.md#L18403) |
| **FI** | 11 个 CLI 开关「进了 help、能被解析、全脚本零引用」（2026-12-06） | — | [:L18537](alphaagent_effect_diagnosis_20261203.md#L18537) |
| **FJ** | 代码面板的「研究窗口」比请求的短，58/158 个因子的 IC 各打在各自长度上（2026-12-06） | — | [:L18657](alphaagent_effect_diagnosis_20261203.md#L18657) |
| **FK** | 预热修复没有自检——warmup_days 不够时 FJ 会静默回潮，且朴素自检（is_not_null）恒报 0（2026-12-06） | — | [:L18758](alphaagent_effect_diagnosis_20261203.md#L18758) |
| **FL** | 同一页面的「跑回测」与「QuantStats 报告」跑的是两套回测（2026-12-06） | — | [:L18839](alphaagent_effect_diagnosis_20261203.md#L18839) |
| **FM** | 报告文件名的「口径指纹」是手写白名单，换池/换分位/开关限价都写同一个文件（2026-12-06） | — | [:L19008](alphaagent_effect_diagnosis_20261203.md#L19008) |
| **FN** | 归档快照是手挑的 20 键白名单，14 个真旋钮改了净值却不进记录（2026-12-06） | — | [:L19144](alphaagent_effect_diagnosis_20261203.md#L19144) |
| **FO** | 对比页缺 12 个引擎旋钮（决策面 ≠ 执行面） | 已修（fix/compare-endpoint-caliber；12 字段 + 股票腿 12 项 / 基金腿 3 项透传 + industry_map 判据补齐 + ETF risk_neutral 前置拒绝；回归 tests/test_compare_router_knobs.py 6 项，默认口径与修前逐项相同） | [:L19464](alphaagent_effect_diagnosis_20261203.md#L19464) |
| **FP** | 自报的隔离口径没有人核对：主力模型的「tuning 隔离」是标签，不是事实（缺陷 FP） | — | [:L24772](alphaagent_effect_diagnosis_20261203.md#L24772) |
| **FQ** | 判定线段的「缺键」被读成「调参」：新旧阈值键没有清点（缺陷 FQ） | — | [:L24868](alphaagent_effect_diagnosis_20261203.md#L24868) |
| **FR** | 模拟盘 regime_scale=0.0 被 or 0.5 抹成半仓（or 家族第三次） | 已修（fix/weight-mode-exposure；新增 allocation.resolve_regime_scale + DEFAULT_REGIME_SCALE parity 守卫，rebalance.py 因子腿改走 resolver，同族 slippage_bps 两处改显式 None 判定；默认口径与修前逐位相同，回归 tests/test_paper_regime_scale.py 7 项） | [:L19562](alphaagent_effect_diagnosis_20261203.md#L19562) |
| **FS** | 预测分数文件被重写成 3 天区间，ML 策略「从不交易」，NaN 指标被当策略跑输 | 已修（fix/weight-mode-exposure；store.backup_pred_if_shrinking 写入侧备份 + factors._inject_pred_factor 覆盖率告警 PRED_MIN_DAY_COVERAGE=0.5 + 数据合并修复 1,043,479 行/586 天；回归 tests/test_pred_coverage_guard.py 8 项） | [:L19719](alphaagent_effect_diagnosis_20261203.md#L19719) |
| **FT** | latest_signals：DataFrame 真值歧义崩 + 排序方向与取头尾不自洽（反向净值不报错） | 已修（.to_numpy().any()；sort_values(ascending=ascending) + head/tail；回归 tests/test_latest_signals_direction.py 5 项） | [:L19720](alphaagent_effect_diagnosis_20261203.md#L19720) |
| **FU** | 自检脚本被基金因子 KeyError 打断，12 个检查段从未跑过；后端未启即 traceback；字面量市值断言 | 已修（两处 types 过滤 + API 段 health 预检 + 市值断言改派生值；修后 223 通过 / 0 失败） | [:L19721](alphaagent_effect_diagnosis_20261203.md#L19721) |
| **FV** | short_n or top_n/long_n 把「不要空腿」抹成满额对冲；ordered_sel[-0:] 取整条全序；buy_cost/sell_cost/slippage_bps or 默认 让零成本 A/B 空转；warmup_days or 400 让「不预热」失效 | 已修（4 处 is None 判定 + short_count > 0 切片守卫；默认口径逐位不变；回归 tests/test_zero_semantic_fallbacks.py 10 项含 6 项结构守卫） | [:L19776](alphaagent_effect_diagnosis_20261203.md#L19776) |
| **FW** | 参数扫描请求模型 16 个字段 vs 引擎 70 个：position_scale/max_swaps/industry_cap/weight_mode 等 44 个旋钮在扫描与页面上不可达，「唯一有效回撤控制」做不了 A/B | 已修（fix/weight-mode-exposure；engine_passthrough 从 dataclasses.fields(BacktestConfig) 派生白名单，未知/冲突键显式抛错；SweepRequest.engine_overrides + 3 处引擎调用点全部透传 + 归档写入口径；tests/test_engine_override_passthrough.py 10 项，含 3 个调用点的 AST 结构守卫；默认 {} ⇒ 净值逐位不变） | [:L19866](alphaagent_effect_diagnosis_20261203.md#L19866) |
| **FX** | 向量化支路（cash_mode=False / long_short=True）用「收缩后可投名数 ≥ 请求名数」当硬门：industry_cap / gate 一收缩就整条腿静默空仓（nav 恒 1.0、无成交、无拒单、无告警），与现金支路「有几只持几只」语义相反；同时该支路丢弃 weight_mode / max_weight 且无任何提示 | 已修（默认路径逐位不变；vec/cap1 由恒 1.0 → 79.082 并持 2 只，cash/* 四臂与 ls/equal/vec/equal 全部逐位复现；多空腿凑不齐保留跳过但告警；两个丢弃的旋钮改打每进程一次告警；tests/test_engine_vector_thin_universe.py 8 项） | [:L19977](alphaagent_effect_diagnosis_20261203.md#L19977) |
| **FY** | 主回测/对比/quantstats 三个入口共用的请求模型只有 54 / 42 个字段，缺 13 个真实引擎旋钮（整套 vol-target、weight_mode、selection_mode/selection_pct、min/max_positions，以及 EC/EJ/「印花税拆分」三个口径的回退口）；pydantic 默认 extra="ignore" ⇒ 显式传这些键被静默丢弃，既不改净值也不告警 | 已修（两个模型各补 13 字段、默认值从引擎 dataclass 派生 ⇒ 默认口径逐位零影响；新增 ENGINE_ROUTE_EXCLUDED 12 项带理由；6 个调用点股票腿 13 / 基金腿 9 全员透传；7 臂活性实测全部改变读数；tests/test_backtest_router_engine_fields.py 9 项） | [:L20073](alphaagent_effect_diagnosis_20261203.md#L20073) |
| **FZ** | 向量化支路（cash_mode=False / long_short=True）的成本式只扣 buy_cost/sell_cost+过户费，slippage_bps/spread_bps/min_commission/impact_coef 四项静默失效且不告警（ETF 档默认 spread=2bps/min_commission=5元 就在这四项里）⇒ 同分数同面板下改成本参数净值逐位不变（合成面板 Δ=0.000e+00），而同支路的 weight_mode/max_weight 早已有告警（FX）。已修：滑点+点差按每边线性费率进成本（_side_cost，默认 0 时逐位不变），最低佣金/冲击成本因缺「整手」「成交额/ADV」两个量退化为可见告警 | 已修（fix/vector-weights） | [:L20158](alphaagent_effect_diagnosis_20261203.md#L20158) |
| **GA** | 向量化支路（cash_mode=False / long_short=True）两处执行约束静默失效：①多头收益按已投资毛额归一化（(rr*hold).sum()/hold.sum()）⇒ position_scale 恒等价满仓（0.5 与 1.0 逐位相同），AGENTS 红线 1「唯一有效回撤控制路径」在该支路空转；②prepare.py 的涨跌停标记只在 use_cash and limit_flags 时计算 ⇒ 该支路 limit_up/limit_down 恒为 None，limit_flags=True 与 False 净值 Δ=0.000e+00（现金支路同面板 Δ=−2.16e−01）。已修：多头收益取 Σ(w_i·r_i)（现金占比自然保留）、标记按 limit_flags 生成、涨停档留现金且已持有保持原仓、跌停卖不出保持原仓次日恢复；默认口径（limit_flags=False）np.array_equal 逐位不变 | 已修（fix/vector-weights2） | [:L20254](alphaagent_effect_diagnosis_20261203.md#L20254) |
| **GB** | 权重向量支路把「持有」写成「卖出」（缺陷 GB） | — | [:L20256](alphaagent_effect_diagnosis_20261203.md#L20256) |
| **GC** | positions_history 一个键两种单位：权重支路把「权重」当「股数」写出去（缺陷 GC） | — | [:L20326](alphaagent_effect_diagnosis_20261203.md#L20326) |
| **GD** | 权重支路的 cash_history 存的是权益，不是现金（缺陷 GD） | — | [:L20412](alphaagent_effect_diagnosis_20261203.md#L20412) |
| **GE** | 权重向量支路上四族功能旋钮静默失效（chandelier_mult / regime_adx+regime_scale / vol_target_annual 等 / max_swaps）：有值、进 cfg、无告警、净值逐位不变；且 regime_adx 离开 adx_filter 时连现金支路也不生效 | 已修（_VECTOR_DEAD_KNOBS 单一来源 + 只报被显式请求的旋钮；prepare.py 补「缺 adx_filter」告警；两支路净值逐位不变为设计约束，生产默认 cash_mode=True 零变化；tests/test_engine_vector_dead_knobs.py 17 项） | [:L20585](alphaagent_effect_diagnosis_20261203.md#L20585) |
| **GF** | 场外基金腿把 25 个引擎旋钮静默丢弃（成本四项 / chandelier_* / regime_* / adx_filter / min_score / industry_* / long_short / screener_* …）：有值、进存档、净值逐位不变、零告警；且缺陷 ET 写的「成本已忽略」告警因入口无此形参而永远不可达 | 已修（成本四项接进 run_fund_backtest 并转交 ⇒ ET 告警可达；新增 FUND_STOCK_ONLY_CALIBERS 声明股票专用口径；路由层 _fund_leg_unsupported 由结构推导披露，三处基金腿调用统一 fund_kw + 跑引擎前告警；顺手补缺失的 import sys；默认口径零变化；tests/test_fund_leg_knob_disclosure.py 21 项） | [:L20691](alphaagent_effect_diagnosis_20261203.md#L20691) |
| **GG** | 引擎选股从不排除 ST（is_st 只喂 5% 涨跌停判定），而生产推分 predict_ml_composite._apply_st_mask 默认把 ST 分数置 NaN ⇒ 回测页/交付门禁在实盘买不到的名字上建仓；四窗超额差 −29.19/−12.22/−18.13/−13.86 pp、4/4 同号、最长窗 HAC t=−2.49；且 st_mask 的构造长在 if limit_flags: 里，「要剔 ST × 不要涨跌停」的调用方连标记都拿不到 | 已修（引擎 exclude_st 旋钮 + factor_matrix 单一落点置 NaN + st_mask 构造与消费者解耦 + trading_config.BACKTEST_EXCLUDE_ST=True 作页面/门禁默认（引擎 dataclass 仍 False，双口径故意）+ 6 条路由调用点透传 + engine_gate/spec/--gate-keep-st 链路；语义守卫 B≡C 偏差 0.000e+00、B≠A 3.384e-01；剔除后残余超额四窗 z 全 <1；tests/test_engine_exclude_st.py 12 项） | [:L20805](alphaagent_effect_diagnosis_20261203.md#L20805) |
| **GH** | 事件腿（Brinson 归因入口）静默丢弃 4 个旋钮：max_weight 其实是策略类的类属性、不在 run_event_backtest 签名里 ⇒「输入框改了、归因表一位不变」；amount_q/affordable/cash_mode 结构性无对应物且读数不带这条信息（amount_q 的 stderr 告警不进落盘结果） | 已修（_event_strategy_with_knobs 动态子类落地 max_weight（不改原类）+ EVENT_LEG_UNSUPPORTED_KNOBS 常量表逐项原因 + EVENT_LEG_APPLIED_KNOBS 与引擎形参同源单测 + 响应新增 caliber 随读数走 + 请求要了做不到时可见告警；语义守卫 覆盖==默认 0.000e+00 / 0.10 vs 0.30 = 4.765e-02；存量归因表无法回算只能重跑；tests/test_event_leg_knobs.py 11 项） | [:L20898](alphaagent_effect_diagnosis_20261203.md#L20898) |
| **GI** | 模拟盘 DEFAULT_RISK 里没有 buffer_ratio / no_trade_band ⇒ {默认, 存档} 恒缺键 ⇒ 每次重放回落 0.0/0.0（严格 top-N 每次重排），而回测页/交付门禁默认 0.50/0.25（缺陷 FB/FC 已对齐）；同一份参数两套规则，且请求/存档/响应三方都不带这条信息，唯一症状是两条净值曲线对不上 | 已修：DEFAULT_RISK 显式登记两键（默认仍 0.0——重放式系统改默认=改历史）+ NEW_ACCOUNT_RISK_CALIBER 只对新账户写入量产口径 + storage.risk_caliber() 把生效口径与「是否与回测页一致」挂到每条账户读数与每条重放返回（含 error/skipped/dry-run），不一致打可见告警；参照值单一真源 trading_config.BACKTEST_*；事件腿显式 None + 原因；回归 tests/test_paper_caliber.py 10 项 | [:L21114](alphaagent_effect_diagnosis_20261203.md#L21114) |
| **GJ** | core/paper/ 对 exclude_st / adjust_corporate_actions / bench_basis_cash grep 命中 0 ⇒ 模拟盘吃引擎 dataclass 默认：exclude_st=False 与回测页/门禁的 True（GG）相反 ⇒ 模拟盘在实盘买不到的名字上建仓（GG 四窗超额差 −29.19/−12.22/−18.13/−13.86pp，4/4 同号、2/4 窗 abs(t)≥2）；另两项只是「碰巧等于引擎默认」，账户显式写 False/"open" 时被静默丢弃（纪律 63） | 已修：DEFAULT_RISK 登记三键（默认 = 引擎 dataclass 默认，历史重放逐位不变）+ NEW_ACCOUNT_RISK_CALIBER 随参照口径扩到 5 键（新账户 exclude_st=True）+ risk_caliber() 按类型比较并随读数返回 + trading_config 新增 BACKTEST_ADJUST_CORPORATE_ACTIONS/BACKTEST_BENCH_BASIS_CASH 作单一真源 + 因子腿三 kwarg / 事件腿两 kwarg 显式透传（事件腿 exclude_st 记进 unsupported）；取证 artifacts/_tmp/probe_gj_paper.py 三臂；回归 tests/test_paper_caliber.py 15 项 | [:L21223](alphaagent_effect_diagnosis_20261203.md#L21223) |
| **GK** | run_engine_gate 缺键回落读 EngineGateCriteria() 类默认（spec 渲染副本），不是配置中心常量 BACKTEST_BUFFER_RATIO / BACKTEST_NO_TRADE_BAND（FB 定的量产口径唯一真源）⇒ 改配置中心对门禁零影响（探针 D 臂空转），两处 0.50/0.25 靠碰巧相等维持（纪律 85）；同一处还有一条不可达的字面 0.0 or 0.0 作第三份口径；eval_params / ruler 原先只在 policy 显式带键时才留痕；submit.py 用单个键名当整包合并哨兵 | 已修：回落真源换配置中心 + 删死代码 + eval_params/ruler 无条件留痕并标 config_center/policy + submit.py 无条件 overlay + 评估插件显式传参；取证 artifacts/_tmp/probe_gk_gate_defaults.py（五臂，A≡B、D≡E 修前不成立/修后 0.0 偏差）；回归 tests/test_engine_gate_caliber_defaults.py（8 项） | [:L21313](alphaagent_effect_diagnosis_20261203.md#L21313) |
| **GL** | 口径对比器把「窗口」「读数」「旋钮」装在同一格，第一次用就会判「什么都不同」（缺陷 GL） | — | [:L24449](alphaagent_effect_diagnosis_20261203.md#L24449) |
| **GM** | 诚实样本外池用满：3.34 年全池 z=+2.27（缺陷 GM） | — | [:L24705](alphaagent_effect_diagnosis_20261203.md#L24705) |
| **GN** | run_engine_gate 不传 bench_basis_cash / adjust_corporate_actions（靠引擎形参默认「碰巧一致」，GK 同族），eval_params / ruler 也没有基准口径标签 ⇒ 改配置中心对门禁零影响、归档答不上「超额相对哪个估值边界」；submit._gate_caliber_patch 不打包 bench_metrics ⇒ 注册表 133 条 engine_gate 记录的基准指标覆盖 0、ruler.bench_basis_cash 覆盖 0（缺陷 BU 的另一半：只挂了年化） | 已修：两口径显式传参 + 配置中心回落 + eval_params/ruler 留痕并标来源 + _gate_caliber_patch 加 bench_metrics（前缀变体自动带 test 段）；默认值未变 ⇒ 基线不重跑；回归 tests/test_engine_gate_bench_caliber.py（10 项，含 kwargs 捕获与 close vs open 非空转） | [:L21381](alphaagent_effect_diagnosis_20261203.md#L21381) |
| **GO** | DH 修了年化超额的落库与排序，但读侧（研究总结单元格 + CSV 导出两份手写回落链 ?? long_group_annual_excess_return）仍把「毛值十分组」渲染成「年化超额」，且界面从不显示来源 ⇒ 排序（登记表 COALESCE）与显示（手写链）是两套口径；存量 68,584 行里 *_source 覆盖 0、能显示但规范键为空 486 条、long_group 861 条 | 已修：annotate_metric_calibers 接在两个 hydrate 出口（补齐规范键 + 来源 + unknown + outlier flag，只读不改库）+ 前端 metricCaliber 只读规范键并常驻口径标签 + CSV 增「年化超额口径」列；净值主体零影响 ⇒ 基线不重跑，存量来源不可反推只能重跑；回归 tests/test_memory_excess_caliber_read.py（21 项） | [:L21457](alphaagent_effect_diagnosis_20261203.md#L21457) |
| **GP** | _portfolio_view 固定读十分位组内口径 ⇒ 因子库的「超额/年化/夏普」与交付门禁、研究总结是两套口径同一个名字（131/131 条两口径并存，中位差 −16.47pp、67.9% 符号翻面）；写侧 FactorLab 导出不带来源，导出口 CSV 列名是裸「超额年化」 | 已修：口径块从 EXCESS_CALIBERS / RETURN_CALIBERS 派生（顺序即优先级、is None 判缺、NaN 视同缺、派生指标不跨档混装）+ 三条读路径统一走 annotate_metric_calibers 落 _source/_flag + portfolio_calibers 四档原样返回 + 前端两列常驻口径标签与两列 CSV 口径列 + 实验室导出自报来源；净值主体零影响 ⇒ 基线不重跑；回归 tests/test_library_excess_caliber.py（16 项） | [:L21556](alphaagent_effect_diagnosis_20261203.md#L21556) |
| **GQ** | _flatten_backtest_metrics 的 ("annual_turnover", qp.get("avg_daily_side_turnover")) 把日频单边换手写进「年换手」键，差 244/holding_days（top10 日频 ≈ 48.8 倍）；存量 1,817 条全部落在 0.0032~1.7959（>5 的 0 条、中位 0.33），而成本分账是 46 倍/年、8.36%/年 ⇒ 用户读成「因子几乎不换手」，与研究总结的换手排序、CSV 导出、§70.32 成本结论三处互相矛盾 | 已修：TURNOVER_CALIBERS / DAILY_TURNOVER_CALIBERS / TRADING_DAYS_PER_YEAR=244 作单一真源 + _annual_turnover_from_rebalance 折算（缺 holding_days 留空不顶替）+ 规范键只收年化值并标 annual_turnover_source、旧值打 daily_caliber 并喊一次告警 + _compact_metrics 从登记表派生存两套单位 + 排序改读年化键并新增 daily_side_turnover 键 + 前端短标签「日频旧」/悬停说明/CSV 口径列；净值主体零影响 ⇒ §70.62 基线不重跑；存量 1,817 条不可回算（分母已丢）只能重跑；回归 tests/test_memory_turnover_caliber.py（21 项） | [:L21671](alphaagent_effect_diagnosis_20261203.md#L21671) |
| **GR** | engine_gate 的换手硬门与 stacking_service.gate_daily_turnover 都读 diag["avg_daily_turnover"] = mean(trades.turnover)，而 trades 行只在调仓日 ⇒ 拿「每次调仓」比日频门槛（weekly 档差 4.81 倍，0.5336 比 daily 门槛 0.50 直接误判 high_turnover，真实日频 0.111 只有门槛 22%）；daily 档恰好逐位相等（偏差 0.00e+00）故长期未被发现 | 已修：ENGINE_TURNOVER_CALIBERS / LEGACY_ENGINE_TURNOVER_KEY 单一真源 + turnover_caliber_diag 纯函数一次算齐三个口径（*_source 只随真值写）+ 硬门改读日频键并把口径写进 thresholds.max_avg_daily_turnover_caliber + 缺 n_days 时留空告警不顶替（纪律 95）+ stacking_service 规范键优先/退化标 per_rebalance_legacy + prompt 与 docstring 文案同口径订正；默认（daily）口径零影响 ⇒ §70.62 基线不重跑；存量 diagnostics 只有 legacy 键、不可回算只能重跑；回归 tests/test_engine_gate_turnover_caliber.py（13 项） | [:L21773](alphaagent_effect_diagnosis_20261203.md#L21773) |
| **GS** | GR 只修了判据与落库两条链，legacy 键 avg_daily_turnover（= 每次调仓单边换手）在四个读数出口仍被当「换手」直读（全池落盘 / 训练头条 / 执行参数选择 / α158 对比表）⇒ 跨 freq 比较时拿两种刻度同表：实测同一份分数、同一窗口，legacy 读成「周频 3.30 倍」，日频口径是 0.69 倍，方向相反；第五处 analyze_overlap_slippage 的 × n_yr 本来就配套 | 已修：engine_gate.turnover_fields(diag) 单一读出口（三档原样 + turnover_caliber 标签，缺值留空、0.0 当值、保留 legacy 键向后兼容）+ 四个出口全部改走它 + 第五处补注释与回归守卫（防「改成日频键却继续乘 n_yr」）+ 兼容 shim 导出；不碰任何判定与净值，§70.62 基线不重跑；存量产物只有 legacy 键、不可反算只能重跑；回归 tests/test_turnover_outlet_labels.py（15 项） | [:L21844](alphaagent_effect_diagnosis_20261203.md#L21844) |
| **GT** | 因子层换手硬门的四个消费者（stage_one 预检 / MCP 自检 / 宿主挖掘自检 / prompt 三处文案）把每次调仓口径 avg_rebalance_side_turnover 与日频刻度门槛表 turnover_thresholds_by_freq（daily 0.50 / weekly 0.65 / monthly 0.80）直接比较，等于丢掉一个持有期：实测 144 条双口径记录比值中位 2.82、最大 14.01，周频档上 74/144（51.4%） 结论相反（monthly 66、daily 63），且 fail_reason 文案还宣称判据自洽 | 已修：delivery_criteria.daily_side_turnover() 单一口径出口（只读 avg_daily_side_turnover，返回 (value, caliber)，拒 NaN/inf，仅剩调仓口径时打一次可见告警）+ 口径常量 TURNOVER_GATE_METRIC / TURNOVER_GATE_CALIBER / TURNOVER_DIAGNOSTIC_METRIC + 三处代码消费者全部改走它（delivery_checker / mcp_server.tools._gate_fails / harness_mine._flags）+ 「不可判定」三处统一为保守拒绝 + prompt 三处文案改成日频并标注调仓口径仅诊断；enforce_turnover_gate 默认仍 False ⇒ §70.62 基线不重跑；回归 tests/test_engine_gate_buffer_band.py、tests/test_turnover_passthrough.py、tests/test_submit_metrics_cache.py、tests/test_prompt_consistency_audit.py | [:L21953](alphaagent_effect_diagnosis_20261203.md#L21953) |
| **GU** | 基金腿「结构性不吃」登记表 FUND_STOCK_ONLY_CALIBERS 漏掉缺陷 GG 新增的 exclude_st：它既不在表里也不进 run_fund_backtest 形参，于是 ①基金 universe 上 exclude_st=False 会打通用兜底文案「基金腿入口未接这个旋钮」（把结构性不适用报成漏项，纪律 63/79）②既有完整性守卫 test_every_unextendable_knob_has_a_reason 在 main 上持续为红（['exclude_st']） | 已修：登记表增补 exclude_st 并写明理由（基金面板无 is_st 列、传下去只会触发缺陷 EQ 的掩码降级告警、基金无 ST 概念）；_FUND_KNOB_NOTES 不重复登记；回归 tests/test_fund_leg_knob_disclosure.py 新增两向守卫（test_exclude_st_is_stock_only_not_a_gap、test_stock_only_table_is_not_stale），连同既有完整性不变量 23 项全绿；零净值影响，§70.62 基线不重跑 | [:L22025](alphaagent_effect_diagnosis_20261203.md#L22025) |
| **GV** | _pick 只认 is None，而插件腿失败时显式写 NaN 占位、评估链路到处是 pandas NaN：①引擎腿不可用时规范键 annualized_excess_return / annualized_return 落成 NaN、*_source 仍标 engine_gate，把 topn/quantile 的有效读数整条挡掉（纪律 81 第二次命中）②_metrics_json 裸 json.dumps 默认 allow_nan=True，NaN/±inf 写成字面量 NaN/Infinity，严格解析器与 JS JSON.parse 整条记录失败（存量 5 条 ct_* 记录已带 "resid_ic": NaN） | 已修：新增 _is_missing（None/NaN/±inf 是缺，0.0/False/"" 不是）并铺满 _flatten_backtest_metrics 全部判缺点；新增 _json_safe 递归净化 + _metrics_json 改 allow_nan=False，非有限数落 null；口径优先级与净值主体零影响（§70.62 基线不重跑）；回归 tests/test_memory_metric_nan.py（10 项，含严格 JSON 解析与 0.0/False 两向守卫）；存量 5 条坏 JSON 只能等同 id 重写时净化，不可反算 | [:L22097](alphaagent_effect_diagnosis_20261203.md#L22097) |
| **GW** | 题干「建议基础字段」有两个生产者（内置题库顶层 suggested_fields、研报抽取 primary.spec_requirements.fields），三个消费点各自直接读顶层键 ⇒ 研报题字段全部读空（实测 196 题：顶层 0/196、嵌套 162/196）：①classify_question_fields 返回三空列表，_question_fields_eligible 走 known==0 → True，字段门 196/196 无条件放行（行情-only 档本应拦 34 道纯基本面题，实测 0）②缺列告警永不触发③复现题面从不渲染「建议字段」。同族漏项：_COLUMN_FAMILY_PREFIXES 手挑 13 族而面板有 40+ 族，rc_/ac_/fsi_/ann_/reg_ 等未登记族的字段只能进「无法判定」 | 已修：新增 question_suggested_fields 唯一读取口（四形态归一 + $/@ 归一 + 字符串不拆字符）并铺满三个消费点；classify_question_fields 补通用族确认（首段+_ 命中即可用，未命中不判缺）；「空即可用列 → 不判定」契约保持不变；口径与净值主体零影响（§70.62 基线不重跑）；回归 tests/test_question_field_resolver.py（12 项）＋ tests/test_question_queue.py 改走唯一读取口 | [:L22179](alphaagent_effect_diagnosis_20261203.md#L22179) |
| **GX** | tests/test_panel_cache_sentinels.py 的「完整面板」夹具手写 13 列，真源 _FUNDAMENTAL_SENTINEL_COLUMNS 已 14 列（rc_eps_y）⇒ 完整面板被判残缺、四项哨兵测试红，且「新增哨兵立刻被校验」的契约在 rc_eps_y 入源时没有任何测试变红（守卫已失效而无人知） | 已修：夹具列集合从真源派生；新增 test_fixture_covers_every_declared_sentinel + 按真源参数化的 test_every_declared_sentinel_is_enforced（新增哨兵免改测试）；口径零影响（纯测试）；回归 tests/test_panel_cache_sentinels.py（24 项绿） | [:L22223](alphaagent_effect_diagnosis_20261203.md#L22223) |
| **GY** | st_mask.dataset_dir() 的 ALPHA_ST_MASK_PATH 白名单写死 <repo>/CNEquity，而仓库内合法 ST 数据位置不止该目录（另一路回填 _backfill_is_st 的搜索顺序含仓库根与上層仓库根）⇒ 落在仓库内其它位置的路径被静默拒绝、st_row_mask fail-open、引擎退回板块 10% 判涨跌停（即 ED 的乐观偏差通道），而环境变量明明设置了；tests/test_cne_trade_flags.py 4 项红（夹具数据集在 tmp_path 下） | 已修：白名单边界改为仓库根（含等号），越界仍返回 None + 可见告警（「不在仓库目录 %s 内」）；夹具显式 monkeypatch _repo_root 去掉环境偶然性；新增三态回归（仓库内非 CNEquity 放行 / 仓库外拒绝 / 等于根放行）；默认部署与 §70.62 四窗基线逐位不变 | [:L22275](alphaagent_effect_diagnosis_20261203.md#L22275) |
| **GZ** | 三条结构守卫钉住写法的影子而非结构：len(main)==68（旋钮计数字面量，55→68→69 每轮手改）、assert "engine_kw" in targets（拿变量名当判据，基金腿本来叫 fund_kw）、源码抠串 engine_overrides=req.engine_overrides（GG 后是 {...} 合并字面量）⇒ 4 项红在「写法变了」而不是「口径分叉」，红绿灯不再携带口径信息 | 已修：改为真源派生（BacktestRequest.model_fields ∩ run_backtest 形参，含 <50 塌缩自检）、AST 字典字面量判据（_dict_literal_before，覆盖 {...} 形状）、AST 关键字+ 展开判据；口径零影响（纯测试），实测两入口 69 键、对称差空 | [:L22330](alphaagent_effect_diagnosis_20261203.md#L22330) |
| **HA** | 一批测试量的是夹具/环境而非被测逻辑，四种形态：①test_depth_curve 的 amount（元/日）被当 am20（20 日均值）用，量级差 1000 倍 ⇒ 掩码恒 False、depth_curve_tradable 返回 None；②用例依赖未入库产物（data/pred_demo.parquet 悬空链接、tech_universe_sw.csv 缺）⇒ 红在「本机没这个文件」；③test_ortho_reports_top_similar_factors 注释写「存秩」而代码存裸 close，与汇总口径的 spearman_ic/_sampled_pearson_vs_rows 不同量纲 ⇒ max_abs_corr=0.043 vs 断言 >0.9；④test_cold_track 直接给 dsl.eval_factor 赋两参数桩且不还原 ⇒ 跨模块污染 test_engine_preview 3 项（单跑皆绿） | 已修：①从 GATE_MIN_AM20_YUAN 派生；②自造 external_scores / 按加载器真源判跳过；③夹具改 groupby(level="datetime").rank(pct=True)（与 DSL RANK 同量纲）；④改 module 作用域 autouse fixture 保存-还原。口径零影响（纯测试），整份套件 exit 0 | [:L22393](alphaagent_effect_diagnosis_20261203.md#L22393) |
| **HB** | backend/stacking_service.py 三处用 float(params.get("max_corr") or 0.6) 拼命令行，--max-corr 的合法值 0.0（abs(corr) > max_corr 判据下 = 只留约 1 个因子）被当「没给」吃掉 ⇒ params.json 记 0.0、子进程收 0.6，口径不一致且无法从产物复盘；同形态含 --purge-days（0 = 不做 purge）与 --warmup-days（0 = 不吃前置历史） | 已修：新增 _num(params, key, default)，只在 None / 空串（含全空白）回落，0.0 与 "0" 原样透传；三处调用点 × 三键全改；k 保持原样（0 无意义且下游已钳制）；回归 tests/test_stacking_service_params.py（3 项，含 monkeypatch Popen 截获命令行）；默认部署逐位不变 | [:L22451](alphaagent_effect_diagnosis_20261203.md#L22451) |
| **HC** | 「沪深主板/科创/创业/北交所」前缀判据在仓库里有四处手写副本，backend/services/common.py::build_codes 的 startswith(("300","301","688","689")) 漏 302（面板实测 302 段 864 行）⇒「剔除科创/创业」开关对创业板新段完全失效；scripts/push_pred_scores.py 注释写了 302 而集合没体现 | 已修：新增 core/boards.py 唯一真源（四档前缀表 + norm6/board_of/is_mainboard/resolve_boards/filter_codes/mainboard_mask，判不出返回 None），stacking_ops_service / push_pred_scores / services/common / core.data.panel / cnequity 适配器全部改为薄别名或从真源派生；build_codes 的排除分支改用 board_of ⇒ 302 段（约 864 行）从此被正确剔除；回归 tests/test_boards.py（15 项，含跨模块单源守卫与 302 判定） | [:L22503](alphaagent_effect_diagnosis_20261203.md#L22503) |
| **HD** | run_engine_gate 的候选域是 scores.unstack() 的全部列，没有任何板块过滤，而生产侧（周名单 _is_mainboard / 推分 --board main / 回测页 exclude_kechuang）全是主板口径 ⇒ 门禁量的是「交付不出去的组合」：同分数四窗前 10 名里 40~60% 非主板，换成主板池后超额四窗同向变动 4.17~5.53pp（HAC t +0.22~+0.72，量级判不动，名数/换手几乎不变） | 已修：trading_config.GATE_BOARD="main"（三件套之一）+ EngineGateCriteria.board 由 fields() 派生 + research_spec 取值校验（合法值从 boards.BOARD_SETS 派生）+ engine_gate._filter_codes_by_board 唯一落点（空池报错）+ ruler{board,boards,n_codes_after_board} 随读数落盘 + train_ml_composite --gate-board（同时落 gate_board_arg 与生效值）；--gate-board all 逐位复现旧口径；回归 tests/test_boards.py（含「设 vs 不设必须不同」与口径进 ruler 的结构守卫） | [:L22588](alphaagent_effect_diagnosis_20261203.md#L22588) |
| **HE** | 因子库/研究总结的组合层四项指标里，「换手」在 engine_gate 口径下没有对应物：run_engine_gate 的换手落在同级 diagnostics，而读侧只查 metrics ⇒ 131/152（86.2%）候选行出现「超额＝引擎组合净值、换手＝十分位组内宽截面」的混表（纪律 91）；存量 133 条 engine_gate_diagnostics 覆盖 0，无法回填 | 已修：_PV_CALIBER_FIELDS["engine_gate"] 登记 turnover_alt="engine_gate_diagnostics"（键名从 ENGINE_TURNOVER_CALIBERS 派生，不手写第二份）+ _portfolio_caliber_blocks 增加同级字典解析；写侧键名由 _gate_caliber_patch 产物在单测里钉死；缺 diagnostics 时回落仍带来源标签；回归 tests/test_portfolio_view_turnover_caliber.py（7 项，含 0.0 是值、两种嵌套形态） | [:L22669](alphaagent_effect_diagnosis_20261203.md#L22669) |
| **HF** | 交付门禁自 HD 起默认 GATE_BOARD="main"，而模拟盘执行的生产分数通道（predict_ml_composite → pred_demo.parquet → paper 因子回放）两个环节都不过滤板块：pred_demo 最后一日 2,077 只里 435 只非主板（20.9%）、区间并集 739 只（25.1%）⇒ 门禁读数与模拟盘净值不是同一个可买集合，且差的这批是 20% 涨跌停带 | ≥2（判据是「参数生效」，不是「改完更好」）；回归 tests/test_pred_board_caliber.py（11 项） | [:L22767](alphaagent_effect_diagnosis_20261203.md#L22767) |
| **HG** | pred 覆盖守卫只量总占比、只打 stderr：缺头段 281 天照样过门（缺陷 HG） | — | [:L24960](alphaagent_effect_diagnosis_20261203.md#L24960) |
| **HH** | pred 读取侧不认 .SZ 后缀：整份分数静默变全 NaN（缺陷 HH） | — | [:L25042](alphaagent_effect_diagnosis_20261203.md#L25042) |
| **HI** | 模拟盘 DEFAULT_RISK["amount_q"] 与回测页默认都是 trading_config.AMOUNT_Q=0.2，而生产 ML 门禁按 AGENTS 定调用 --gate-amount-q 0（该 flag 默认 None）；predict_ml_composite 三个掩码里没有流动性过滤 ⇒ pred_demo 保留着低流动性尾部，模拟盘每天把模型 top10 里那一档剔掉（2025 截面：保留域 top10 与全序 top10 重合 0/10、头名第 11 名），而 PAPER_CALIBER_KEYS 无此键 ⇒ 差异结构性不可见 | ≥2（判据是口径可见性，不是改完更好）；回归 tests/test_paper_amount_q_caliber.py（13 项） | [:L22872](alphaagent_effect_diagnosis_20261203.md#L22872) |
| **HJ** | core/engine/simulate.py 的基准判据只有 valid_close[prev] & valid_close[t]（全池等权），而选股候选掩码是七项与（含 ~isnan(fmat[sig])，即 exclude_st / board / min_am20_yuan 收窄后的可买集合）⇒ 分子可买、分母全池。板块走 codes 收窄时（门禁/模拟盘形态 C）量级 −0.32~−2.12pp；走分数掩码时（形态 D）−0.96~−9.70pp，最长 3.07 年窗超额由 −3.82% 变 +0.36%（符号翻面） | 已修（加性）：simulate.py 新增 bench_candidates（判据 elig_c & ~isnan(fmat[prev])，两支路同步）；result.py 同名序列 + bench_candidates_metrics（缺则 None）；engine_gate.bench_scope_diag() 并列报两套分母与 delta_pp，落 diag["bench_scope_compare"] 与 ruler["bench_annual_candidates"/"bench_scope_delta_pp"]；既有 bench/nav/metrics 一行未动（存量读数逐位不变）；回归 tests/test_engine_bench_scope.py（7 项）；复现 artifacts\_tmp\probe_hj_engine.py（4 窗 × 3 形态）、probe_hj_bench_scope.py（宽截面普查） | [:L22982](alphaagent_effect_diagnosis_20261203.md#L22982) |
| **HK** | HJ 的 bench_candidates 判据只有 elig_c & ~isnan(fmat[prev])，漏了引擎自己的流动性收窄（~isnan(am20)、am20 >= nanquantile(am20, amount_q)、turn > 0），而 amount_q 引擎默认 0.2 ⇒ 「分母」只收到分数那一半。四窗实测两个分量符号相反：am20/turn 一档 +0.15~+6.94pp（8/8 正），amount_q 一档 −3.48~−6.93pp（8/8 负）；生产口径（q=0）下候选基准高于全池 ⇒ §70.135 表的「候选基准 / 候选超额」两列作废（nav、全池基准、全池超额不受影响） | 已修：simulate.py 新增 _liquidity_buyable() 单一实现（判据 116），两条支路的 bench_candidates 与选股块共用同一 am_thr（np.nanquantile( 全文件只剩 1 处）；刻意不含 同日执行约束与择时门（写进 docstring）；bench/nav/metrics 一行未动；bench_scope_diag() 与 ruler 增 candidates_scope 标签（纪律 79）；回归 tests/test_engine_candidate_bench_liquidity.py（7 项）；复现 artifacts\_tmp\probe_hk_candidate_bench.py（4 窗 × 2 臂 × amount_q {0, 0.2}） | [:L23086](alphaagent_effect_diagnosis_20261203.md#L23086) |
| **HL** | 现金支路的成本只在 trades_detail（按日表缺列），权重支路（cash_mode=False / long_short=True）按权重向量撮合、不产逐笔成交 ⇒ 下游一切 Σ trades_detail.fee 事后分账在该支路恒为 0：净值已扣佣金/印花税/滑点/点差，读数却报年成本 0.00%（实测 B 臂 5.86% → 0.00%，净值比零成本臂低 4.4pp）。融券费另需单列，否则与成交费汇总时双算 | 已修：simulate.py 两支路统一发 trades[*]["fee"]（元；权重支路乘当期权益，另留 fee_pct 比例列）+ _fee_since() 单一取数实现（纪律 116）+ borrow_fee_total 单列；result.py 新增 result["cost"]（fee_total/fee_annual_pct/fee_annual_pct_incl_borrow/fee_days/branch/fee_basis + 口径说明，纪律 79）；nav/metrics 逐位不变（四臂末净值与修前完全相同）；回归 tests/test_engine_cost_reporting.py（6 项）；复现 artifacts\_tmp\probe_hl_cost.py | [:L23179](alphaagent_effect_diagnosis_20261203.md#L23179) |
| **HM** | §70.137 落地的 result["cost"]（两支路成本读数）没有任何消费者：/api/backtest/backtest、/api/backtest/compare、backtest_archive.save_run(summary)、QuantStats 报告全部不带 ⇒ 页面与历史 run 都读不到年成本/融券费，只能靠「再跑一遍零成本对照相减」；对比页缺成本列 ⇒ 高换手策略被系统性高估。修前 grep -c 'res\["cost"\]' backend/routers/backtest.py = 0 | 已修：新增 _cost_payload（NaN/inf→None + 口径标签原样 + 缺列显式 available=False），单策略响应/对比 items/QuantStats 标题三处接上，归档 summary 落 fee_annual_pct/fee_basis/cost_available（历史 run 可区分「没测」与「为零」）；回归 tests/test_backtest_router_cost.py（7 项）；复现 artifacts\_tmp\probe_hm_payload.py | [:L23270](alphaagent_effect_diagnosis_20261203.md#L23270) |
| **HN** | HM 落地的 cost 仍无前端消费者（修前 grep -c 'fee_annual_pct' static/src/ = 0）；且前端指标单位表是手抄件：超额年化/夏普/超额夏普 漏登记（头条超额印成 0.32）、卡玛 误当百分比（1.23 印成 123.00%）、历史详情用 num() 全量渲染（43.21% 印成 0.4321） | 已修：format.js 收口成 classifyKey 单一判据 + 显式登记补齐 + 后缀兜底；History 详情改 metricText、列表新增「年成本」列（缺列显示「未测」）；Backtest 新增成本卡（含支路口径与 available 说明）；回归 tests/test_frontend_metric_format.py（7 项，键集由真实函数调用生成）；复现 artifacts\_tmp\probe_hn_format.mjs / probe_hn_vue.cjs | [:L23360](alphaagent_effect_diagnosis_20261203.md#L23360) |
| **HO** | 成本读数（HL→HM→HN 三修才到页面）从不带换手：cost 无换手键、归档 summary 无换手键、前端无换手位 ⇒ 页面把 max_swaps=1 的年成本 0.04% 印成「降本成功」（§70.39 已证那是冻结组合，超额两窗 −25.52pp / −15.50pp）。合成四臂实测冻结臂成本 −2.78pp 同时换手 −35%（40.56×→26.48×） | 已修：引擎 cost 汇总 trades.turnover（分母=净值天数，年化×244）+ turnover_available；归档 summary（主回测 + 对比页）落换手；format.js::turnoverText + 回测页成本卡「年换手」格 + 历史页「年成本」列内联换手；回归 tests/test_cost_turnover.py（5 项）；复现 artifacts\_tmp\probe_ho_turnover.py / probe_ho_fmt.mjs | [:L23451](alphaagent_effect_diagnosis_20261203.md#L23451) |
| **HP** | 成本/换手只做在主回测页：/backtest/sweep 的 factor/event/rolling/rolling_event 四种折叠表全部只有毛指标，/backtest/attribution 响应无 cost 键，事件腿结果里连 cost 段都没有 ⇒ 同一读数两条引擎上一个带成本、一个不带（纪律 139/141） | 已修：新增 core/cost_report.py 单一实现（含 label_branch 口径标签、缺列不补 0）；主引擎与事件引擎共用；walkforward 的 _cost_cols/_mean_col + _metrics_row 一行接线覆盖四个折叠函数、_aggregate/_rolling_summary/空结果列清单同步；归因响应补 cost；前端扫描/滚动汇总表 + 逐窗口明细新增「均值年成本 / 均值换手」并改中文表头；回归 tests/test_cost_report_walkforward.py（18 项）；复现 artifacts\_tmp\probe_hp_sweep.py | [:L23602](alphaagent_effect_diagnosis_20261203.md#L23602) |
| **HQ** | cost.fee_annual_pct 是百分数（引擎侧已 ×100），而 Backtest.vue 用 pct()、History.vue::costText 用 n*100 ⇒ 年成本显示 100 倍（默认口径 8.15% 印成 815.00%），所有降本实验的起点读数是假的 | 已修：format.js::feeAnnualText（百分数口径、缺列「未测」，全仓唯一实现）+ 两个视图改调它 + 单测锁死「视图里不得再 ×100」「feeAnnualText 只有一份」；复现 artifacts\_tmp\probe_hp_cost_unit.py | [:L23603](alphaagent_effect_diagnosis_20261203.md#L23603) |
| **HR** | QuantStats 报告标题对 fee_annual_pct 再乘 100（backend/routers/backtest.py:2083/2085）⇒ 报告第一行成本读数放大 100 倍；HQ 的静态守卫只扫前端两个视图，把「页面对了」当成「没人乘 100」（纪律 144） | 已修：标题直接格式化百分数 + 新增 test_no_backend_rescales_fee_annual_pct（4 个后端文件参数化）；回归 22 项 | [:L23672](alphaagent_effect_diagnosis_20261203.md#L23672) |
| **HS** | 实盘推分 _apply_low_price_floor 默认只留当日 close ≤ 10 元的票，而引擎/门禁/回测页/扫描/模拟盘没有任何价格约束（core/ grep min_price / price_floor / 低价 修前命中 0）⇒ raw top10 的 97.8% 被掩掉、top10 重合度中位 0.000、0/530 天一致；三窗 A/B 超额 −38.04/−5.59/−5.87 pp（HAC abs(t) 0.33~0.93，判不动但同号）（纪律 145/146/147） | 已修：trading_config.GATE_PRICE_CEILING=10.0 + 引擎 price_ceiling（默认 0.0 双口径）+ factor_matrix 单一落点 + 门禁 bt_kwargs/ruler + EngineGateCriteria 字段 + spec 范围校验 + 推分 default=None + 三个请求模型与 6 个调用点；语义守卫 B≡C（0.000e+00）、B≠A（6.865e-01）；回归 tests/test_engine_price_ceiling.py（11 项） | [:L23794](alphaagent_effect_diagnosis_20261203.md#L23794) |
| **HU** | 模拟盘因子回放没有选股池价格上界（git grep price_ceiling HEAD -- core/paper = 0），而页面/门禁/实盘推分默认 10.0 元 ⇒ 同一份因子表达式，页面买不到的票模拟盘照买；PAPER_CALIBER_KEYS 缺登记 ⇒ 差异永远报不出来（纪律 123/145/148） | 已修：口径表登记 + 参照真源 GATE_PRICE_CEILING + DEFAULT_RISK 保持 0.0（存量逐位不变）+ 新账户 10.0 + rebalance 从 caliber 透传 + ETF 例外 0.0 + 3 处老断言同步；回归 tests/test_paper_price_ceiling.py（13 项） | [:L23874](alphaagent_effect_diagnosis_20261203.md#L23874) |
| **HV** | 硬换手上限 max_swaps 在页面（BacktestRequest）、门禁（bt_kwargs）都有入口，模拟盘因子回放连键都没有（DEFAULT_RISK 无此键、run_backtest 不传）⇒ 账户存档写 max_swaps 静默无效；而 max_swaps=1 等于冻结组合（§70.39 两窗超额 −25.52/−15.50pp），是「有 A/B 实证会改读数」的旋钮（纪律 63/123） | 已修：口径表登记 + 参照真源 GATE_MAX_SWAPS + DEFAULT_RISK 保持 0（存量为入口缺失，非分叉）+ rebalance 从 caliber 透传；同时新增 tests/test_paper_knob_parity.py 把三路对表固化成结构守卫，23 个刻意不接的旋钮逐条写理由；回归 test_paper_max_swaps.py（10 项）+ test_paper_knob_parity.py（9 项） | [:L23967](alphaagent_effect_diagnosis_20261203.md#L23967) |
| **HW** | 「模拟盘 == 回测」的唯一机器判据 verify_paper_backtest_alignment.py 手挑 5 个 kwarg 跑对照臂，而模拟盘链路按口径表传 8 个 ⇒ 守卫自身不带口径，DEFAULT_RISK 与引擎默认分叉时会把「不成立的对齐」报成 PASS（纪律 102/144 的守卫版） | 已修：storage.engine_caliber_kwargs() 从 PAPER_CALIBER_KEYS ∩ run_backtest 形参 派生整份口径 kwarg，脚本改为 caliber_kw 并删除手挑的 amount_q（否则重复关键字 TypeError），输出新增「对照口径键数 / 与回测页默认一致」两列；回归 tests/test_paper_alignment_guard.py（14 项） | [:L24033](alphaagent_effect_diagnosis_20261203.md#L24033) |
| **HX** | core/engine/simulate.py 用 float(getattr(cfg, "weight_band", 0.15) or 0.0) 读减仓容差带 ⇒ None（最常见的「没配」）被吃成 0.0（一超目标就卖，最严档），与声明默认 0.15 方向相反且静默；0.15 只在键缺失时生效。页面/门禁/模拟盘三条链路传 float，默认口径净值未被污染，但探针/脚本/walkforward 透传把 None 传下去就会读到反向口径 | 已修：抽出 _resolve_weight_band(cfg) 作唯一读取入口（None→0.15、0.0→0.0、键缺失→0.15），调用点改为 helper；回归 tests/test_engine_weight_band_default.py（6 项，含 AST 单读路径守卫） | [:L24114](alphaagent_effect_diagnosis_20261203.md#L24114) |
| **HY** | run_engine_gate 的 eval_params 真源是手挑的 _RESULT_AFFECTING 十四元组，从 policy 取键 ⇒ max_swaps（§70.39 冻结组合）、exclude_st（GG 13.86~29.19pp）、price_ceiling（HS 97.8% 掩码）、warmup_days 四个真旋钮从不进归档；缺键路径 continue 让回落口径连键都没有（GK 只补了一半）。同一张清单已补过三次（GK/GN/HY） | 已修：新增 build_eval_params(bt_kwargs, …) 从实际喂给引擎的 kwargs 派生留痕（_ENGINE_NON_CALIBER_KEYS 只排除喂数据的输入），*_source 用写回前的 policy 快照判定，0/False 原样保留；回归 tests/test_engine_gate_eval_params.py（8 项，含「bt_kwargs 新键自动留痕」的 AST 结构守卫） | [:L24211](alphaagent_effect_diagnosis_20261203.md#L24211) |
| **HZ** | HS 给股票腿加 price_ceiling 时没给基金腿披露表 _FUND_KNOB_NOTES 补行 ⇒ 结构推导型守卫 test_every_unextendable_knob_has_a_reason 在 main 上恒红（红的是数据不是守卫） | 已修：补 price_ceiling → 「单位净值语义不成立」并加回归说明；tests/test_fund_leg_knob_disclosure.py 23 项全绿 | [:L24260](alphaagent_effect_diagnosis_20261203.md#L24260) |
| **IA** | gate["ruler"] 的引擎旋钮是七行手写（GG/HD/HS/GK/GN/EC 各补一次），新增旋钮不会自动进归档，而 rollup/统计脚本读的是 ruler | 已修：从 eval_params 派生（只补缺键、保 bench_basis_cash 别名）+ AST 结构守卫；tests/test_engine_gate_eval_params.py 9 项、门禁相关 81 项全绿 | [:L24309](alphaagent_effect_diagnosis_20261203.md#L24309) |
| **IB** | 归档记的是费用参数，扣的钱是费用生效值（缺陷 IB） | — | [:L24375](alphaagent_effect_diagnosis_20261203.md#L24375) |
| **JA** | 最终分数矩阵的覆盖没人量：长窗口因子前 1.35 年全空，引擎一条告警都不打（缺陷 JA） | — | [:L25125](alphaagent_effect_diagnosis_20261203.md#L25125) |
| **JB** | 「最新名单」这条链路一个可买集合开关都没有：ST 超配 2.6 倍、真隔夜单直接照着它下单（缺陷 JB） | — | [:L25218](alphaagent_effect_diagnosis_20261203.md#L25218) |
| **JC** | 名单链路的股票池是字面量实参：默认池一半的票被静默剔掉（缺陷 JC） | — | [:L25287](alphaagent_effect_diagnosis_20261203.md#L25287) |
| **JD** | 名单的「日期主语」与「分数主语」不是同一个截面（缺陷 JD） | — | [:L25360](alphaagent_effect_diagnosis_20261203.md#L25360) |
| **JE** | 组合分支对 None 取 dict：「按当前组合刷新」从 d8cdbfa7 起一直 500（缺陷 JE） | — | [:L25427](alphaagent_effect_diagnosis_20261203.md#L25427) |
| **JF** | 名单链路的行情源是停更的陈面板，且没有任何新鲜度校验（缺陷 JF） | — | [:L25486](alphaagent_effect_diagnosis_20261203.md#L25486) |
| **JL** | 名单链路漏了可买集合的第三个开关：名单票 86% 在实盘口径之外（缺陷 JL） | — | [:L25577](alphaagent_effect_diagnosis_20261203.md#L25577) |
| **JM** | 下拉框里两个池名是同一个池：「全部股票」实际是 1800 只指数成分（缺陷 JM） | — | [:L25698](alphaagent_effect_diagnosis_20261203.md#L25698) |
| **JN** | 池名的真源在后端，下拉框各自手写：页面根本选不到全A口径（缺陷 JN） | — | [:L25801](alphaagent_effect_diagnosis_20261203.md#L25801) |
| **JO** | 模拟盘能建「全部A股」的户，建完每跑必报「未知股票池」（缺陷 JO） | — | [:L25913](alphaagent_effect_diagnosis_20261203.md#L25913) |
| **JP** | 套件里有一条常红测试，等于该守卫一直失效（缺陷 JP） | — | [:L26041](alphaagent_effect_diagnosis_20261203.md#L26041) |
| **JQ** | 池名的真源收口了 Web，脚本里还留着三份手写副本（缺陷 JQ） | — | [:L26061](alphaagent_effect_diagnosis_20261203.md#L26061) |
| **JR** | 绩效报告脚本跑在另一份面板上：1800 只 / 无 adjfactor / 无 is_st（缺陷 JR） | — | [:L26135](alphaagent_effect_diagnosis_20261203.md#L26135) |
| **JY** | 选出几只没人说：请求名数凑不满时两条链路都静默（缺陷 JY） | — | [:L26184](alphaagent_effect_diagnosis_20261203.md#L26184) |
| **JZ** | 读数不带口径：60 个旋钮里哪几个真生效，回测响应一个字都不说（缺陷 JZ） | — | [:L26260](alphaagent_effect_diagnosis_20261203.md#L26260) |
| **KA** | 对比页整页恒 404：路由装饰器从来没存在过 | 2026-12-08 已修 | [:L26367](alphaagent_effect_diagnosis_20261203.md#L26367) |
| **KB** | 支路静默：caliber 说「已启用」，权重向量支路里那 8 个旋钮一行实现都没有（缺陷 KB） | — | [:L26485](alphaagent_effect_diagnosis_20261203.md#L26485) |
| **KC** | 口径画像在同一个路由族里长了两套 | 2026-12-08 已修 | [:L26569](alphaagent_effect_diagnosis_20261203.md#L26569) |
| **KD** | 后端四个入口都随读数返回口径，前端一个字都不显示 | 2026-12-08 已修 | [:L26687](alphaagent_effect_diagnosis_20261203.md#L26687) |
| **KE** | 同一个策略名在两个入口不是同一条策略：对比页静默丢弃六个旋钮 + 单策略页丢策略表定义 | 2026-12-09 已修 | [:L26773](alphaagent_effect_diagnosis_20261203.md#L26773) |
| **KF** | analyze 在对比页只有引擎收得到，读数里没有因子质量 | 2026-12-09 已修 | [:L26859](alphaagent_effect_diagnosis_20261203.md#L26859) |
| **KL** | 「参数稳健性」分页跑的不是主回测页那条策略 | 2026-12-09 已修 | [:L26898](alphaagent_effect_diagnosis_20261203.md#L26898) |
| **KM** | 实时信号页「先取名次、再没有掩码」：与实盘名单差 8/10（缺陷 KM） | — | [:L26985](alphaagent_effect_diagnosis_20261203.md#L26985) |
| **KN** | 「参数稳健性」的事件两个模式：16 个旋钮有值、进了归档、没进引擎 | 2026-12-09 已修 | [:L27090](alphaagent_effect_diagnosis_20261203.md#L27090) |
| **KO** | 「最新名单」这一格只掩板块：不剔 ST/停牌、不送口径，且是第四份掩码实现 | 2026-12-09 已修 | [:L27195](alphaagent_effect_diagnosis_20261203.md#L27195) |
| **KP** | 缓存命中判定信 meta.json 的「请求区间」，请求贴着数据右端会白物化 15GB | 2026-12-09 已修 | [:L27307](alphaagent_effect_diagnosis_20261203.md#L27307) |
| **KQ** | 候选重放的「缓存会命中吗」闸门把二维区间坍缩成一维地板，放行后照样付一次 14GB 重建 | 2026-12-09 已修 | [:L27529](alphaagent_effect_diagnosis_20261203.md#L27529) |
| **KR** | 引擎回测的「建仓方向」用被裁决窗口自己的 IC 符号挑，同一条记录的 val 段两个超额可能反号 | 2026-12-09 已修 | [:L27635](alphaagent_effect_diagnosis_20261203.md#L27635) |
| **KS** | 十分位口径的「建仓方向」是拿被评估窗口自己挑的，而这条信息一个字都没落库 | 2026-12-09 已修 | [:L27732](alphaagent_effect_diagnosis_20261203.md#L27732) |
| **KT** | 毛值十分组多头超额的方向也是拿被评估窗口自己挑的，同样一个字没落库 | 2026-12-09 已修 | [:L27836](alphaagent_effect_diagnosis_20261203.md#L27836) |
| **KU** | 方向标签落库了，读侧一个字都不显示 | 2026-12-09 已修 | [:L27955](alphaagent_effect_diagnosis_20261203.md#L27955) |
| **KV** | 「绝对年化」那一列同样是方向调整量，方向标签一个字都没有 | 2026-12-09 已修 | [:L28078](alphaagent_effect_diagnosis_20261203.md#L28078) |
| **KW** | 优先级最高的那一档「从来没被读到过」——引擎腿的键名没人生产 | 2026-12-09 已修 | [:L28162](alphaagent_effect_diagnosis_20261203.md#L28162) |
| **KX** | 验收守卫把「已修缺陷」的旧规格固化：唯一一条常红、且红得没意义 | 2026-12-09 已修 | [:L28269](alphaagent_effect_diagnosis_20261203.md#L28269) |
| **KY** | 删了私有函数，没删它的验收守卫：promote_candidates 四条断言常红 | 2026-12-09 已修 | [:L28339](alphaagent_effect_diagnosis_20261203.md#L28339) |
| **KZ** | 存量「组合年换手」既没标签也不进日频列：GQ 只对新写入生效 | 2026-12-09 已修 | [:L28420](alphaagent_effect_diagnosis_20261203.md#L28420) |
| **LA** | 派生四列「写进库了，页面还是裸数字」：口径标签止步于数据库 | 2026-12-09 已修 | [:L28506](alphaagent_effect_diagnosis_20261203.md#L28506) |
| **LB** | 换手两个量：四张登记表有两张「一张都没接」 | 2026-12-09 已修 | [:L28571](alphaagent_effect_diagnosis_20261203.md#L28571) |
| **LC** | 日单边换手这一格：读侧一直在读、写侧从来没写 | 2026-12-09 已修 | [:L28634](alphaagent_effect_diagnosis_20261203.md#L28634) |
| **LD** | 存量 96 个 run 的组合层 z 一条都不能引用：回算没有工具、口径不可判 | 2026-12-09 已修 | [:L28708](alphaagent_effect_diagnosis_20261203.md#L28708) |
| **LE** | 「折数」数的是切出来的折，不是出过读数的折：min_folds>=2 长期可以被 1 折 run 绕过 | 2026-12-09 已修 | [:L28817](alphaagent_effect_diagnosis_20261203.md#L28817) |
| **LG** | 准入选参的头条读数是跨口径混算：池里 94 个 run 带口径标签的 0 个 | 2026-12-09 已修 | [:L28982](alphaagent_effect_diagnosis_20261203.md#L28982) |
| **LH** | 「这条读数有口径吗」有两个答案：同一份 report 在两个工具里一个带标签、一个未知 | 2026-12-09 已修 | [:L29051](alphaagent_effect_diagnosis_20261203.md#L29051) |
| **LI** | 「中位」这把尺子还有七处：上一轮只修了头条 | 2026-12-09 已修 | [:L29140](alphaagent_effect_diagnosis_20261203.md#L29140) |
| **LJ** | 分位数有四套约定，同一张表里混着两套 | 2026-12-09 已修 | [:L29221](alphaagent_effect_diagnosis_20261203.md#L29221) |
| **LL** | 「库内相关」那个格子：读侧一直在读，写侧从来没写 | 2026-12-09 已修 | [:L29315](alphaagent_effect_diagnosis_20261203.md#L29315) |
| **LM** | 漏斗头条那两处「率」：读的键没人写，写出来又接错母体 | 2026-12-09 已修 | [:L29462](alphaagent_effect_diagnosis_20261203.md#L29462) |
| **LX** | 海选过线之后，75.8% 的因子在这里静默蒸发 | 2026-12-09 已修 | [:L29591](alphaagent_effect_diagnosis_20261203.md#L29591) |
| **LY** | 32% 的提交结果根本不在 JSONL 里：写侧搬去另一个文件，读侧从来没人接 | 2026-12-09 已修 | [:L29695](alphaagent_effect_diagnosis_20261203.md#L29695) |
| **LZ** | 交付清单少了「引擎裁决」这一档，终局状态只写在没入库的那条出口上 | 2026-12-09 已修 | [:L29836](alphaagent_effect_diagnosis_20261203.md#L29836) |
| **MA** | 两个指标格子的「母体」被删在成功路径上：时间稳定度读不到、Reviewer Lift 恒 None（缺陷 MA/MB，2026-12-09 已修） | — | [:L29945](alphaagent_effect_diagnosis_20261203.md#L29945) |
| **MC** | reviewer 的 896 条裁决全都没有「哪一次」的标签 | 2026-12-09 已修 | [:L30049](alphaagent_effect_diagnosis_20261203.md#L30049) |
| **MD** | 同一个 revise 有两个裁决者，而读侧一个裁决都没读 | 2026-12-10 已修 | [:L30154](alphaagent_effect_diagnosis_20261203.md#L30154) |
| **ME** | 「能不能同表比」有三份判据，任取两条都会得到相反答案 | 2026-12-10 已修 | [:L30258](alphaagent_effect_diagnosis_20261203.md#L30258) |
| **MF** | benchmark_agent_run.py --compare 是「能不能同表比」的第五个出口，还顺手把缺值印成零、把百分点印成百分比 | 2026-12-10 已修 | [:L30395](alphaagent_effect_diagnosis_20261203.md#L30395) |
| **MG** | 规则层把「没测过」读成「零」，一次估值最多伪造 5 条 revise 理由与一个假的新颖性 | 2026-12-10 已修 | [:L30454](alphaagent_effect_diagnosis_20261203.md#L30454) |
| **MH** | 注册了的指标读不到：读侧用手写块清单、写侧没人生产 | 2026-12-10 已修 | [:L30552](alphaagent_effect_diagnosis_20261203.md#L30552) |
| **MI** | 门控消融「一次都没跑过」：契约规范化把 base_expr 丢了，读侧再把它印成 0 与 100% | 2026-12-10 已修 | [:L30667](alphaagent_effect_diagnosis_20261203.md#L30667) |
| **MJ** | 三个「率」把「没发生」印成读数，另两个的分子分母根本不是同一母体 | 2026-12-10 已修 | [:L30763](alphaagent_effect_diagnosis_20261203.md#L30763) |
| **MK** | 同一句「海选过线率」三个数：落盘那把量的是另一个母体，还自带一个造出来的分母 | 2026-12-10 已修 | [:L30868](alphaagent_effect_diagnosis_20261203.md#L30868) |
| **ML** | summary 四个「率」：母体为空时印 1.0 / 0.0 / 0.1，真值大于 1 时被夹成 1.0 | 2026-12-11 已修 | [:L30990](alphaagent_effect_diagnosis_20261203.md#L30990) |
| **MM** | submit 回执的终局裁决从来不是一等字段：92.2% 的确定性拒收被记成「评估未产出」 | 2026-12-11 已修 | [:L31100](alphaagent_effect_diagnosis_20261203.md#L31100) |
| **MN** | bench 对比的「相对容差」不是对称的：零基线把「变了」读成「没变」，交换基线还会翻面 | 2026-12-11 已修 | [:L31227](alphaagent_effect_diagnosis_20261203.md#L31227) |
| **MO** | 容差带的量纲配错了：0~1 的「率」套上 1.5 个百分点的带，两栏永远「无变化」 | 2026-12-11 已修 | [:L31353](alphaagent_effect_diagnosis_20261203.md#L31353) |
| **MP** | 一次评估都没发生的 run 也在报「100% 重复」：写侧用 max(1, 母体) 造分母 | 2026-12-11 已修 | [:L31490](alphaagent_effect_diagnosis_20261203.md#L31490) |
| **MQ** | 台账是 CSV：bench ls 把每一行都印成缺值 | 2026-12-11 已修 | [:L31621](alphaagent_effect_diagnosis_20261203.md#L31621) |
| **MR** | 面板的六格聚合把「一次都没测」平均成了「测出来是零」 | 2026-12-11 已修 | [:L31673](alphaagent_effect_diagnosis_20261203.md#L31673) |
| **MS** | 对比表与趋势表仍在读那 84 份「假零」：母体判据在 scorecard 里根本不存在 | 2026-12-11 已修 | [:L31747](alphaagent_effect_diagnosis_20261203.md#L31747) |
| **MT** | 趋势表的 Δ 判定带是死的，而且是「这条读数算不算变了」的第二份判据 | 2026-12-11 已修 | [:L31855](alphaagent_effect_diagnosis_20261203.md#L31855) |
| **MU** | 消融汇总表把「没测到」印成 0，还让整只 arm 从大表里静默消失 | 2026-12-11 已修 | [:L32009](alphaagent_effect_diagnosis_20261203.md#L32009) |
| **MV** | bench score 的单 run 报告把「没测到」的指标整行删掉 | 2026-12-11 已修 | [:L32107](alphaagent_effect_diagnosis_20261203.md#L32107) |
| **MW** | 同一个 IC 有三份读法，其中两份把「没测到」写成 0.0：mean_abs_ic 被稀释、曲线首段造假零 | 2026-12-11 已修 | [:L32189](alphaagent_effect_diagnosis_20261203.md#L32189) |
| **MX** | 前端指标卡的 Δ 判据是第三份实现，而且那条容差带一次也没生效过 | 2026-12-11 已修 | [:L32291](alphaagent_effect_diagnosis_20261203.md#L32291) |
| **MY** | 逐 run 行是母体闸门的第四个出口：空母体假零与破界率一直印在面板卡片上 | 2026-12-11 已修 | [:L32396](alphaagent_effect_diagnosis_20261203.md#L32396) |
| **MZ** | 率域闸门只装在面板一个出口：同一格面板印 -、bench score 印 -14.44 | 2026-12-12 已修 | [:L32502](alphaagent_effect_diagnosis_20261203.md#L32502) |
| **NA** | 多重比较的试验数只有「跑了几次」一种填法：N_eff 无处可填，DSR 被过头惩罚 | 2026-12-12 已修 | [:L32600](alphaagent_effect_diagnosis_20261203.md#L32600) |
| **NB** | 训练折只有 purge、没有 embargo：--purge-days 一个人扛了两个语义 | 2026-12-12 已修 | [:L32710](alphaagent_effect_diagnosis_20261203.md#L32710) |
| **NC** | 样本外读数没有可审计的池对象（2026-12-12，已修） | — | [:L32818](alphaagent_effect_diagnosis_20261203.md#L32818) |
| **ND** | —— 训练样本按行等权：重叠标签被当成独立观测，且这件事此前没有任何读数，2026-12-12 已修 | — | [:L32928](alphaagent_effect_diagnosis_20261203.md#L32928) |
| **NE** | —— 超参敏感性表根本不存在，「最好参数」是脚本手算出来的单点，2026-12-12 已修 | — | [:L33045](alphaagent_effect_diagnosis_20261203.md#L33045) |
| **NF** | 墙钟「没测到」被读成「耗时 0 分钟」 | — | [:L33132](alphaagent_effect_diagnosis_20261203.md#L33132) |
| **NG** | 折间隔读数的「要求」不含折上生效的 purge，--embargo-days 因此可以静默空转，2026-12-12 已修 | — | [:L33205](alphaagent_effect_diagnosis_20261203.md#L33205) |
| **NH** | 日频 IC 的显著性把重叠标签当独立观测，z 被放大 1.8~2.5 倍，2026-12-12 已修 | — | [:L33291](alphaagent_effect_diagnosis_20261203.md#L33291) |
| **NI** | ST 真源按 __file__ 定位，worktree 里静默退化成「无 ST」，超额被高估 7.96pp，2026-12-12 已修 | — | [:L33554](alphaagent_effect_diagnosis_20261203.md#L33554) |
| **NJ** | 财报 PIT 锚点两条链路差一天（allow_exact_matches 默认 True），467,380 个「票×日」提前一日读到财报，2026-12-12 已修 | — | [:L33803](alphaagent_effect_diagnosis_20261203.md#L33803) |
| **NK** | 入库优劣判定的两端都可以是假值：abs(IC) 让反向模型最容易被判「更好」 | 2026-12-12 已修 | [:L33958](alphaagent_effect_diagnosis_20261203.md#L33958) |
| **NL** | 实验室评审钩子自写一份门槛、并把缺值读成「达标」 | 2026-12-12 已修 | [:L34079](alphaagent_effect_diagnosis_20261203.md#L34079) |
| **NM** | 下单表把「今天没有价格」读成 0 元，且 NaN 让整份订单 500 | 2026-12-12 已修 | [:L34184](alphaagent_effect_diagnosis_20261203.md#L34184) |
| **NN** | 响应体出界没人守卫：一个 NaN 就让整条请求 500，而「没有读数」本该印 null | 2026-12-12 已修 | [:L34248](alphaagent_effect_diagnosis_20261203.md#L34248) |
| **NO** | 请求体数值形参一路放行 NaN / inf：阈值判断静默失效、整手取整直接崩 | 2026-12-12 已修 | [:L34324](alphaagent_effect_diagnosis_20261203.md#L34324) |
| **NP** | 成本率的分母是「初始资本」而不是「净值」：亏损窗低估、赚钱窗高估，融券费还把「没算」写成 0 | 2026-12-12 已修 | [:L34446](alphaagent_effect_diagnosis_20261203.md#L34446) |
| **NQ** | 扫描/滚动汇总的三个分母：缺值当失败、单点当零方差、不同母体一起排序 | 2026-12-12 已修 | [:L34538](alphaagent_effect_diagnosis_20261203.md#L34538) |
| **NR** | 一年按几个交易日折算：前端 252、后端 244，基准与策略读数同屏不可相减 | 2026-12-12 已修 | [:L34636](alphaagent_effect_diagnosis_20261203.md#L34636) |
| **NS** | regime 的暖机期被当成「震荡市」：21.82% 的行没测到，却全被计进 range_pct 并改写因子权重 | 2026-12-12 已修 | [:L34724](alphaagent_effect_diagnosis_20261203.md#L34724) |
| **NT** | 胜率的分母把平盘日当亏损；顺带否证「基准再平衡溢价」猜想 | 2026-12-12 已修 | [:L34877](alphaagent_effect_diagnosis_20261203.md#L34877) |
| **NU** | 逐日截面 IC 把「2 只票的一天」算成 ／IC／=1.0，且整个读数层没有截面宽度 | 2026-12-12 已修 | [:L34979](alphaagent_effect_diagnosis_20261203.md#L34979) |
| **NV** | 保留比是两个不同长度窗口的均值之比：分母 1e-3 时放大成 109 倍，天数与宽度从未落盘 | 2026-12-12 已修 | [:L35077](alphaagent_effect_diagnosis_20261203.md#L35077) |
| **NW** | 名义权重不是实际生效权重：一条腿在 12.6% 的样本外日子里权重归零 | 2026-12-12 已修 | [:L35179](alphaagent_effect_diagnosis_20261203.md#L35179) |
| **NX** | 一键复现命令不保真：16 个身份参数从不打印，还把产物写回被复现的目录 | 2026-12-12 已修 | [:L35265](alphaagent_effect_diagnosis_20261203.md#L35265) |
| **NY** | 运行身份参数从不落盘：142 个 run 目录里能重建训练入参的只有 15 个 | 2026-12-12 已修 | [:L35360](alphaagent_effect_diagnosis_20261203.md#L35360) |
| **NZ** | 尺子被判定失真之后，它的裁决权还留在原地：臂矩阵至今印着反解 σ 的 z | 2026-12-12 已修 | [:L35451](alphaagent_effect_diagnosis_20261203.md#L35451) |
| **OA** | 部署对象的融合权重一次都没算过：model_card 里那份来自训练折，推理侧读数从未落盘 | 2026-12-12 已修 | [:L35560](alphaagent_effect_diagnosis_20261203.md#L35560) |
| **OB** | DT 否决的切点是点估计排出来的：nan 通过门槛、并列由行序定，同一批数字给出不同名单 | 2026-12-12 已修 | [:L35645](alphaagent_effect_diagnosis_20261203.md#L35645) |
| **OC** | 「因子贡献榜」的百分比没有分母：组合平均 IC 落到 0.004 时，一个噪声因子被印成驱动了 637% 的组合 IC | 2026-12-12 已修 | [:L35734](alphaagent_effect_diagnosis_20261203.md#L35734) |
| **OD** | 「衰减保留」那格印的是没有分母的平均：38/95 个 run 显示 >100%，最高 254% | 2026-12-12 已修 | [:L35839](alphaagent_effect_diagnosis_20261203.md#L35839) |
| **OE** | 「最优规模 k」是在 12 个点估计里挑出来的最大，且那个「全量」不是报告里的全量 | 2026-12-12 已修 | [:L35921](alphaagent_effect_diagnosis_20261203.md#L35921) |
| **OF** | 「衰减对照 Top20」是按 ／IC／ 挑的、曲线峰值把后端口径丢掉了 | 2026-12-12 已修 | [:L36038](alphaagent_effect_diagnosis_20261203.md#L36038) |
| **OG** | 「多样性增益」拿 20 日标签的单因子 IC 去减 5 日标签的组合 IC | 2026-12-12 已修 | [:L36179](alphaagent_effect_diagnosis_20261203.md#L36179) |
| **OH** | 组合因子库把不同预测周期的 OOS IC 当成同一个数 | 2026-12-12 已修 | [:L36314](alphaagent_effect_diagnosis_20261203.md#L36314) |
| **OI** | 训练历史把 1/3/5/10/20 日的 OOS IC 并排成一列，读不出的还印成「持有5d」 | 2026-12-12 已修 | [:L36510](alphaagent_effect_diagnosis_20261203.md#L36510) |
| **OJ** | 运营总览的「来源训练」是猜的：最新写入的那份分数被当成主体，行数比是两个母体相除 | 2026-12-12 已修 | [:L36648](alphaagent_effect_diagnosis_20261203.md#L36648) |
| **OL** | 最新名单的一手合计把「没有价」算成 0 元、把「不知道价」印成「买不起」 | 2026-12-12 已修 | [:L36820](alphaagent_effect_diagnosis_20261203.md#L36820) |
| **OM** | 「低价过滤」那一格在真实语料上从未给出过读数，且它的阈值是写死的 10 元 | 2026-12-12 已修 | [:L36952](alphaagent_effect_diagnosis_20261203.md#L36952) |
| **ON** | IC 的尺子算好了却没接到任何一格：页面上唯一能读的显著性还是作废的 iid 版 | 2026-12-12 已修 | [:L37072](alphaagent_effect_diagnosis_20261203.md#L37072) |
| **OO** | headline 卡的三个数都印错了主语：没跑过门禁的印「未过」、退化折当有效折、两个母体拿斜杠拼成比值 | 2026-12-12 已修 | [:L37186](alphaagent_effect_diagnosis_20261203.md#L37186) |
| **OP** | 交付门的「val 保留比」读错了量纲：空窗第三态写了却从不可达，日志还自带第二把尺子 | 2026-12-12 已修 | [:L37326](alphaagent_effect_diagnosis_20261203.md#L37326) |
| **OQ** | 盲测终审那条 IC 没有分母，661 条裁决只留分子；覆盖率那一格读了一个从不存在的键 | 2026-12-12 已修 | [:L37459](alphaagent_effect_diagnosis_20261203.md#L37459) |
| **OR** | 冗余门的操作数是「没有可比对象」的哨兵：15/152 条候选凭一个 0.0 过门 | 2026-12-12 已修 | [:L37571](alphaagent_effect_diagnosis_20261203.md#L37571) |
| **OS** | 门读的是 train 窗覆盖率、档案里存的是混合窗：11/152 条候选的存档值低于它自己过的那道门 | 2026-12-13 已修 | [:L37718](alphaagent_effect_diagnosis_20261203.md#L37718) |
| **OT** | stage_two 的裁决没有带尺子出门，第二份实现少写一行不需要代价 | 2026-12-13 已修 | [:L37855](alphaagent_effect_diagnosis_20261203.md#L37855) |
| **OU** | 模拟盘：成功有痕、失败无痕，一条停了 34 个交易日的净值曲线与当天同形 | 2026-12-13 已修 | [:L38001](alphaagent_effect_diagnosis_20261203.md#L38001) |
| **OV** | 代码身份被采集、被印出来，就是不进「能不能同表比」那套判据 | 2026-12-13 已修 | [:L38140](alphaagent_effect_diagnosis_20261203.md#L38140) |
| **OW** | 监控面板只有两个真值：五种收尾全折成「空闲」，还顺手把「杀不掉」写成「已停止」 | 2026-12-13 已修 | [:L38251](alphaagent_effect_diagnosis_20261203.md#L38251) |
| **OX** | 「最不冗余」那个 0.0 在第三处读点上还活着，而撤销工具正靠它决定谁出库 | 2026-12-13 已修 | [:L38399](alphaagent_effect_diagnosis_20261203.md#L38399) |
| **OY** | 缓存命中率算过三遍、第三态两个方向都有人站：174 个 run 里 36 个把「没测到」写成「命中率 0%」 | 2026-12-12 已修 | [:L38521](alphaagent_effect_diagnosis_20261203.md#L38521) |
| **OZ** | 失败原因是「判据名」还是「一整句话」：8 个判据被读成 191 个桶，盲测失败 285 条只数到 80 | 2026-12-13 已修 | [:L38639](alphaagent_effect_diagnosis_20261203.md#L38639) |
| **PA** | summary.total_turns 一直是「模型调用次数」：字段名写着轮、值差 6.4 倍 | 2026-12-13 已修 | [:L38747](alphaagent_effect_diagnosis_20261203.md#L38747) |
| **PB** | summary.total_tokens 是拿圆整值反推的：99.5% 的 run 与真值不等，还有一个 run 自相矛盾 | 2026-12-13 已修 | [:L38825](alphaagent_effect_diagnosis_20261203.md#L38825) |
| **PC** | 「未提交过线」审计清单 3,876 条全是 null：清单读得出个数、读不出是谁 | 2026-12-13 已修 | [:L38914](alphaagent_effect_diagnosis_20261203.md#L38914) |
| **PD** | 「训练窗评过多少个表达式」有两份实现、两个母体：174 个配对 run 里 171 个读数不等 | 2026-12-13 已修 | [:L38993](alphaagent_effect_diagnosis_20261203.md#L38993) |
| **PE** | 同一个「每 100k token 产出几个候选」有两个基座，输出基座乐观 10.7~71.8 倍 | 2026-12-13 已修 | [:L39125](alphaagent_effect_diagnosis_20261203.md#L39125) |
| **PF** | 候选漏斗最后一级的三处病：幽灵键、计数被写成 bool、跨母体比值 | 2026-12-13 已修 | [:L39210](alphaagent_effect_diagnosis_20261203.md#L39210) |
| **PG** | 评分卡的漏斗是一张手抄白名单：16 个计数器只搬了 4 个，同一个「入库候选数」两个口径互相打脸 | 2026-12-13 已修 | [:L39331](alphaagent_effect_diagnosis_20261203.md#L39331) |
| **PH** | 样本外过拟合审计只有一个硬编码状态词：「一条都没审到」在 174 个 run 里被印成 68 次「无嫌疑」 | 2026-12-13 已修 | [:L39456](alphaagent_effect_diagnosis_20261203.md#L39456) |
| **PI** | 存量相似度体检把结论写死在代码里：「存量 similarity 恒 0、该判据已失效」在 137/152 条测到正相关的库里印了三份 | 2026-12-13 已修 | [:L39574](alphaagent_effect_diagnosis_20261203.md#L39574) |

## 复核清单（§36.7）

每一条都来自一次真实踩坑。改动**判定 / 指标 / 准入门槛 / 口径**相关代码前
逐条过一遍。

- ① 这个统计量的分母是全池还是某个已被筛选的子集？
- ② 这个子集的筛选条件里，有没有用到我正在评估的那个变量（pending_recheck 的构成就与 engine_gate 历史相关）？
- ③ 把同一指标在全池上重算一遍，符号变不变？
- ⑥ 这个改动能不能用在历史数据上——你验证过历史产物里有回算所需的原始序列吗？
- ⑦ 这个改动有没有默认关闭的开关？如果有，我验过「打开之后」的行为吗？
- ⑧ 这个指标的名字和它的算法一致吗？我是从源码确认的，还是从名字推断的？
- ⑨ 两个应该同号的指标异号时，我确认过它是「分布特征」还是「计算 bug」吗？方向是否单向？
- ⑩ 这个「超额」是相对什么算的？那个基准在当前窗口的年化是多少？
- ⑪ 我筛「干净样本」时，筛掉的是噪声还是筛掉了不同性质的子集？
- ⑫ 我这个结论的自变量，和我分组的那个变量，是不是同一件事？
- ⑬ 这个 OOS 结论是在几折上得出的？OOS 一共多少个交易日？
- ⑭ 我这个「干净子集」是剔了哪几类污染？剔完之后还剩多少个独立样本？
- ⑮ 我这个「窗口」用的是哪个字段？仓库里有没有另一个也叫窗口的字段？
- ⑯ 我说「本项目缺 X、成熟项目有 X」时，是搜过对方代码，还是搜过自己的记忆？
- ⑰ 我把这个数字当成「这个因子的性质」还是「这个因子在这个口径下的读数」？
- ⑱ 我给的这个「该做什么」的建议，项目里的「已证伪方向清单」里有没有？
- ⑲ 我发现「某些样本被系统性压低」之后，有没有查「另一些样本被系统性抬高」？
- ⑳ 我把这个差异叫「噪声」的时候，验证过它真的是噪声吗？
- ㉑ 我提出的这个新指标，我验证过它的方向吗——而不是只验证过它的机制？
- ㉒ 我加的这套元数据 / 基建，N 个调用点里几个真的传了？
- ㉓ 我这个判据，在当前的样本量下有没有可能给出正确的答案——它的上界是多少？
- ㉔ 我提出的这个新判据，在现有的『干净子集』上会不会是冗余的？
- ㉕ 我这个判据有反方向的失败模式吗？两个方向我都测过吗？
- ㉖ 我这个判据是不是只在某个特定下游接法下成立？

> **编号缺口（文档自身问题，不是抽取遗漏）**：
> ④ ⑤ 在正文里从未作为清单条目出现。
> §42.7 标题写「对 §36.7 清单的补充 / 本轮再加一问」，
> 但正文直接写成 ⑥，跳过了 ④ ⑤。引用这些编号时须注明「文档无此条」。

## 数据来源

- 文档：`docs/alphaagent_effect_diagnosis_20261203.md`
- 抽取规则：表格行 `| XX | 描述 | ... |`（3/4/5 列）+ 行内 `缺陷 XX`；
  复核问按「§36.7 清单第 N 问」小节标题定位圈号后取正文（不依赖行首格式）
- 生成命令：`.venv\Scripts\python.exe scripts\gen_defect_index.py`
- 校验命令：`.venv\Scripts\python.exe scripts\gen_defect_index.py --check`
