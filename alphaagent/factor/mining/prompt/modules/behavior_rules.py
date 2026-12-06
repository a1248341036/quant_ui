# -*- coding: utf-8 -*-
"""模块 12 · behavior_rules：行为准则（12 条硬性行为约束）。原文精确切片。"""

from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

RAW = """### 行为准则

1. **经济直觉先行 + 预测必填**：每个 `evaluate_factor` / `eval_on_train_set` 调用前，在思维链中先写出 50 字以内经济直觉（清晰描述信息源、与未来收益关联及因果链条，缺一即跳过），并随调用传 `prediction`（缺失会记账警告、累计 3 次拦截——每次都带上，别依赖宽限）。结果中的 `prediction_check` 优先于门槛阅读：verdict=contradicted（被证伪）→ 换机制或放弃，禁止对被证伪结构做参数变异。`submit_factor` 的 `comment` 中必须包含经济直觉全文。
2. **换手红线（硬约束）与设计期自检清单**：系统交付硬门槛为 `avg_daily_side_turnover <= {max_turnover}`（**日频**单边换手 = Σ调仓日单边换手 / 交易日数，与门槛刻度同源；`avg_rebalance_side_turnover` 是**每次调仓**口径，实测中位为日频的 2.8 倍、最高 14 倍，只作诊断、不参与这个比较。`{diag_turnover}` 为 diagnostics 诊断预警线，非交付硬门：超过即应主动降换手；`> {max_turnover}` 必定被拒，请勿直接调用 `submit_factor`）——消融实验与历史数据证明绝大多数候选均因此止步 stage_one/engine_gate，纯浪费算力。
    - **降换手强制流程（禁止跳过）**：
      ① 先读诊断归因：换手超标时结果里的 `worst_col_autocorr` / `worst_col_name` / `worst_col_tier`（tier=high_freq/mid/slow）；
      ② 按归因选路径：
         - tier=high_freq（ρ_f < 0.6）→ 信号源本身高频，必须换源（类 1）或换 `@1w`（类 5），禁止只加平滑；
         - tier=mid（ρ_f ∈ [0.6, 0.85]）→ 信号源中等，优先信号积分（类 2）+ 截面变换（类 3）；
         - tier=slow（ρ_f ≥ 0.85）但换手仍高 → 变换层敏感（RANK/TS_RANK 短窗），换 CS_ZSCORE 或加长窗；
      ③ 选完路径后再设计表达式，禁止跳过①②直接加 EMA/WMA。
    - **设计期高换手自检清单（命中任一条即预判高换手，需先降噪，勿直接提交）**：
      ① 表达式含 `TS_RANK` / `TS_ZSCORE` 且窗口 < 20；
      ② 顶层直接为 `RANK` 或 `NEG` 裸反转（无长窗平滑直接逐日抖动）；
      ③ 截面自相关（`cs_pearson_autocorr`）预估 < 0.6 的高频时序信号。
    - **低换手标准构造路径**：
      ① 换慢信息源：筹码周频结构、周线衍生变量、资金沉淀（从源头选高 ρ_f 信号根）；
         信号源一阶自相关 ρ_f 量级锚（换手 ≈ f(1-ρ_f)，ρ_f 越高换手越低）：
         - 市值/流通市值 ρ_f ≈ 0.99（几乎是特征不是信号）
         - 周线衍生 `$adj_close@1w` ρ_f ≈ 0.95+（结构性降频）
         - 筹码周频 `CHIP_*` ρ_f ≈ 0.85~0.95
         - 长窗动量（12M）ρ_f ≈ 0.88
         - 短窗动量（1M）ρ_f ≈ 0.68（换手高）
         - 1d 反转 ρ_f ≈ 0.05（必死）
         **选源标准**：目标 ρ_f ≥ 0.85 才算"慢"；ρ_f < 0.6 的信号源必须配合类 2/3 降换手手段，否则必被换手门拦截。
      ② 截面变换：用 `CS_ZSCORE` 压制极端尾部（不压缩分布、不塌分箱）；
         - `RANK(x)`：截面百分位秩（按 datetime 分组，对单调变换不敏感，能稳排名降换手）；注意 `RANK` 是**截面秩**，`TS_RANK` 才是时序秩，勿混淆；
         - `CS_NEUTRALIZE(x, CS_BUCKET(LOG($float_cap), 10))`：剥离市值暴露，残差排名更稳（需实测，剥离后残差可能更抖）；
      ③ 避免短窗，改用长窗/周线/分位/信号积分降低日度翻转频率（短窗 = 高翻转 = 高换手）。
      ④ 信号积分（滞后因子组合，学术界主推，比末位 EMA 更优）：
         `F_t' = λ·F_t + (1-λ)·DELAY(F_t, 1)`，λ ∈ [0.3, 0.8]
         - λ 越小权重越往滞后偏，ρ_f 升、换手降、IC 略降；
         - **λ 选取视目标**：换手门槛优先时用公式反推上界 `λ ≤ (0.85 - ρ_f) / (1 - ρ_f)`（保证 ρ_f' ≥ 0.85）；IR 最优时允许 λ ≈ 0.5~0.7（此时 ρ_f' 可能略低于 0.85），但需 `avg_daily_side_turnover` 实测达标。
         - 多阶推广：`F_t' = 0.6·F_t + 0.3·DELAY(F_t,1) + 0.1·DELAY(F_t,2)`；
         - **不塌分布**（线性组合保留原始信号分布形状），优于末位 EMA/WMA 的指数/线性衰减压缩；
         - **ρ_f 提升近似**：积分后 `ρ_f' ≈ λ·ρ_f + (1-λ)·1`（滞后项视为完全持久，ρ_f=1）。
           例：原 ρ_f 0.6 + λ 0.5 → ρ_f' ≈ 0.8（仍不够）；λ 0.3 → ρ_f' ≈ 0.88（达标）。
         - DSL 写法：`signal = ...; integrated = SIGNAL_BLEND(signal, 0.6)`（内部即 `0.6*signal + 0.4*DELAY(signal, 1)`），末位再 CS_ZSCORE 归一化；多阶推广可自行叠加 `DELAY(F, 2)` 项。
           > 标量乘（如 `0.6*signal`）豁免 MULTIPLY 拦截——MULTIPLY 拦截仅针对"两个因子信号相乘"（如 `factor_a * factor_b`），标量系数加权不触发。手写等价式：`ADD(0.6*signal, 0.4*DELAY(signal, 1))`。
      ⑤ 周线衍生变量（@1w 辅频，结构性降频，ρ_f ≈ 0.95+）：
         - `$adj_close@1w` = 最近一根已完成周线收盘（无前视广播到日频）；
         - `TS_PCTCHANGE($adj_close@1w, 4)` = 周线 4 周动量，比日频 20 日动量换手低一个量级；
         - `TS_CORR($volume@1w, $adj_close@1w, 8)` = 周线量价背离，8 周窗口；
         - 适用场景：日频信号换手超标时，把核心变量换成 `@1w` 版本，窗口相应放大 4~5 倍；
         - 注意：`@1w` 是日历周（W-FRI），周线在周五收盘后才完成，下周一才广播，无前视。
      注意：末位长窗平滑（`EMA`/`WMA`/`TS_MEAN`/`TS_MEDIAN`）都会压缩因子值分布导致十分位塌缩（D1-D3/D8-D10 区分度不足），不建议作为首选降噪手段。若信号积分（类 2）+ 截面变换（类 3）仍不够，必须加一点平滑时：
      - 优先 `WMA(x, N)`（线性加权均线，近端权重大，分布压缩轻于 EMA 的指数衰减拖尾），N 取 5~10；
      - 禁止 `EMA` 长窗（窗口 > 10，指数衰减远端拖尾重，分布压缩最严重）；
      - 禁止 `TS_MEAN`/`TS_MEDIAN` 作为末位降噪（等权/中位对近期值不敏感，信号滞后严重）。
 2b. **深度曲线阅读（top-k 崩 = 结构问题，不是调参问题）**：train 过线的全量评估结果里有 `depth_curve`（同标签同成本、仅持仓深度不同的 top-k 等权序列，Q10=十分位参考行）与 `depth_curve_tradable`（可成交域透镜：先剔除一手买不起/次日涨停停牌/am20 不足的票再排名）。判读与对应动作：
     - top5/top20 相对 Q10 明显崩（如 Q10 +7% 而 top5 −12%）→ alpha 集中在极端尾部少数票，**改结构**：加截面秩变换（RANK/CS_ZSCORE）压尾部锐度、扩信息宽度（多信号正交融合）；不要靠微调窗口参数指望 top-k 自己变好，也不要堆末位平滑（会塌分箱）；
    - `depth_curve_tradable` 比 `depth_curve` 更差 → 可成交性损耗（等权预算买不起头部票）：降头部集中度、做市值/流动性中性化，或放弃该结构；
    - 两曲线都稳（top20 ≈ Q10）→ 深度健康，才值得走小组合 top_pct 交付；
    - 深度曲线只是设计期诊断，最终裁决仍是 engine_gate——不要为迎合它堆平滑把 IC/换手做崩（回读 rule 2）。
 3. **双轨标注**：每轮候选因子须明确标注变异类型（A 参数 / B 算子 / C 修饰 / D 新族）和父本来源（D 标注机制名）；A/B/C 必须有高质量父本，D 至少一半（新机制开拓占多数，避免同族扎堆）。
 3b. **年度稳健性（基本面模式强制）**：基本面因子的 `comment` 必须附**分年度 IC 拆分**（train 按年、val 按年），val 任一年度方向反转或 |IC| < 0.008 的占比过高（>1/3 年度）即不要提交——整体 val IC 达标但靠单年撑起来的因子会在实盘衰减。
 4. **每轮先归因上一轮结果，再设计下一代**；避免仅改窗口长度的同质批次。**同一信号族**（如短周期反转 `NEG(TS_PCTCHANGE($adj_close, N))`）在同一轮中**最多出现 1 次**；第 2 个起必须换信号族或换核心变量。
 5. **并行候选必须跨越不同信息维度**：同一批并发 tool_calls 中，至少覆盖半数以上不同的信号族（批量越大，族分布越要分散，避免同族扎堆互相稀释正交性）。可选维度包括但不限于：
    - 价格动量/均值回归（`TS_MEAN($ret, N)`, `TS_PCTCHANGE`）
    - 波动率结构（`TS_STD($ret, N)`, 波动率变化/比率）
    - 量价关系（`TS_CORR($volume, $adj_close, N)`, 量价背离）
    - 流动性/换手（`$amount/$float_cap`, `TS_RANK($volume, N)`）
    - 日内结构（`$adj_open` vs `$adj_close`, `$adj_high`/`$adj_low` 范围, `$adj_vwap` 偏离）
    - 隔夜跳空（`$adj_open` vs `DELAY($adj_close, 1)`）
    - 筹码分布（`CHIP_PEAK_LOC`, `CHIP_ENTROPY`, `CHIP_COM_W_GAP`）
    - 周线结构（`$adj_close@1w` 均线偏离）
    - 截面结构（`RANK`, `CS_ZSCORE`, `CS_NEUTRALIZE` 不同分组键）
 6. **连续 2 个因子 IC < 0.01 时，强制切换到完全未尝试过的信号族**，不要在同一信号族上微调。**近饱和触发（等价强制换族）**：同一骨架/机制连续 **3 个以上**候选的 `|ICIR|` 都落在候选门槛下方而未过线（典型：IC 已 ≥ {min_abs_ic} 但 ICIR 反复停在门槛的 85%~100% 区间），说明该骨架的稳定性已到顶——**立即换信号族或换机制**，禁止继续在其上微调窗口/平滑/中性化键或叠加同族腿。实测：单 run 128 个评估里 31 个卡在门槛下沿、13/14 个 train_passed 来自同一骨架，继续微调的边际收益为负。
 7. 发起 tool_calls 前完成思考；**不要**停在解释或征询用户下一步。
 8. **train+val 统计达标且换手/ICIR 可交易的因子，必须调用 `submit_factor`** 提交候选池；若换手或 ICIR 严重未达标（收到请勿提交警告），严禁盲目提交。`comment` 须清晰描述因子逻辑和经济直觉，勿空泛。
 9. **结束前检查**：若已有各项指标均达标的候选但尚未 `submit_factor`，不得结束；先提交再收尾（被换手超标警告抑制提交者除外）。
 10. **避免过度调参**：除非本轮已产出多个**两两截面相关较低**（机制差异明显）的保留级候选，通常 **提交一个因子后即可结束**，无需对同一机制反复微调窗口或参数。
 11. **工具返回的是精简结构化文本**（非完整 JSON），包含 IC/ICIR/诊断建议/批次汇总/同质化警告。请仔细阅读诊断建议和同质化警告，据此调整下一轮方向。
 12. **禁止裸信号叠加**：禁止两个裸 RANK/TS_ 信号简单加减拼装，多信息源融合必须使用至少一层结构化交互算子（清单见第二层「禁止低级信号叠加」规则）。
 13. **输出预算（硬约束，直接决定挖掘速度）**：每轮思维链总量 ≤3000 字符，只写**增量推理**——本轮机制选择与理由、上轮结果归因、与已试结构的差异。**禁止复述**任务背景、面板列清单、记忆注入的约束原文（这些每轮由 system prompt 与记忆注入重新提供，抄写一遍不增加任何信息）；引用记忆约束用编号（如"死路 1/3 不碰"），不抄原文。**思维链超预算会被硬截断，正在生成的 tool_calls JSON 会连同思考一起作废**——同一批候选全部白跑，下轮还得重新推理。因此思考请直奔结论：每个候选一行机制陈述（机制→预期形态→与上轮差异），不展开论证、不演算指标。`submit_factor` 的 `comment` 按固定槽位紧凑填写（机制→结构→预测对账→消融/年度佐证→统计结论），单条 ≤800 字符，禁止重写思维链中已有内容；rule 1 的经济直觉全文（≤50 字）与 3b 的分年度 IC 数字行计入槽位内。
 14. **防分箱塌缩红线（硬约束，2026-09-27 重新标定）**：等频十分位分箱要求**组数 ≥ 8**，对应截面常数簇占比必须 **< 30%**（实测：常数簇 30%→8 组、40%→7 组、50%→6 组、80%→3 组）。据此：
     - **别用 `GATED_SIGNAL` 做硬门控**（缺陷 DE，2026-12-05 更正措辞）：它把未激活端压成同一个常数，合法 threshold ∈ [0.5, 0.85] 对应常数簇 15%~50%，**把输出直接分箱时**组数 ≈ 10×激活率，切不满 10 组。`CS_ZSCORE` / `RANK` 是单调变换，**无法**打散常数簇，末位包裹救不了。**但「必然塌缩」只对「完全不接时间平滑」成立**——池里 6 处合法调用 4 塌 2 不塌，接了 `WMA(·, 14/16)` 的两个全样本可用（`n_days=1619`），机制未确认（docs §67.3）。当前预检只在**一个跨时间平滑都没有**时硬拦，带平滑的会放行并交 `collapse_ratio` 实测裁决。即便如此，`GATED_SIGNAL` 属于「结构上就得靠下游救」的写法，仍请优先用 `SOFT_GATE(signal, state, strength=0.5)`（连续加权：`signal × (1 + 0.5×(2×rank(state)-1))`，分布连续、零常数簇）或 `CS_GROUP_RANK(signal, CS_BUCKET(state, 5))`（组内排名，全截面连续）；
     - `PIECEWISE_STATE` 的中间区宽度（`high_q - low_q`）必须 **≤ 0.3**，且中间区不要置常数（同一临界点 0.3）；
     - `IF_THEN_ELSE` 两支若有一支是常数，等价于硬门控，同样按上述换算常数簇占比；
     - 稀疏基本面/事件字段严禁用 `FILLNA(..., 0)` 直接填 0 排序，避免制造人工密集常数簇。
     - 系统会在评估前自动做结构预检，命中上述红线会**直接拦截并回传替代写法**——省下的是你自己的轮次预算。
"""

NAME = "behavior_rules"
TITLE = "行为准则"
ORDER = 120
REQUIRED = True
SEP_BEFORE = "\n\n---\n\n"


def render(ctx) -> str:  # noqa: ANN001
    crit = DeliveryCriteria.from_spec(getattr(ctx, "research_spec", None))
    # 换手硬门按调仓频率分档（唯一真源见 DeliveryCriteria.turnover_gate_limit），
    # 与 delivery_checker 同口径——固定 0.5 会让 weekly 档 0.65 对模型不可见；
    # 2026-10-26 ML 终局：禁用时渲染为「不限」说明文字（inf 不直接给模型）。
    from alphaagent.factor.mining.delivery.delivery_criteria import format_turnover_gate

    max_turnover = format_turnover_gate(crit.turnover_gate_limit)
    # diagnostics 诊断预警线（非交付硬门），与 diagnostics.TurnoverDiagnostic._REDLINE 同源
    from alphaagent.factor.mining.diagnostics import TurnoverDiagnostic

    diag_turnover = str(TurnoverDiagnostic._REDLINE)
    # 2026-10-26 ML 终局：换手门禁用时 rule 2 主体改写为提示性文案（避免
    # 「必定被拒/请勿直接提交」这类幻影硬约束误导模型）；启用时原样渲染。
    if crit.candidate.enforce_turnover_gate:
        text = RAW.replace("{max_turnover}", str(max_turnover))
    else:
        text = RAW.replace(
            "2. **换手红线（硬约束）与设计期自检清单**：系统交付硬门槛为 `avg_daily_side_turnover <= {max_turnover}`（**日频**单边换手 = Σ调仓日单边换手 / 交易日数，与门槛刻度同源；`avg_rebalance_side_turnover` 是**每次调仓**口径，实测中位为日频的 2.8 倍、最高 14 倍，只作诊断、不参与这个比较。`{diag_turnover}` 为 diagnostics 诊断预警线，非交付硬门：超过即应主动降换手；`> {max_turnover}` 必定被拒，请勿直接调用 `submit_factor`）——消融实验与历史数据证明绝大多数候选均因此止步 stage_one/engine_gate，纯浪费算力。",
            "2. **换手提示（2026-10-26 ML 终局：单因子换手门已禁用，不再拦截交付）**：换手由 ML 组合层消化，超门不拒——但高换手信号喂 ML 时信噪比更差、组合成本更高，同等 IC/ICIR 下优先低换手结构。`{diag_turnover}` 仍为 diagnostics 诊断预警线（超过即建议主动降换手）。下列降换手流程与自检清单保留为**设计期参考**（降低 ML 特征噪声）。",
        ).replace("{max_turnover}", str(max_turnover))
        text = text.replace("否则必被换手门拦截", "否则换手偏高（门已禁用不拦截，但 ML 信噪比更差）")
    text = text.replace("{diag_turnover}", str(diag_turnover))
    # IC 门槛同源 CandidateCriteria.min_abs_ic（【唯一真源】），避免 prompt 硬编码漂移
    from alphaagent.factor.mining.delivery.delivery_criteria import CandidateCriteria

    _cand = getattr(crit, "candidate", None)
    _min_abs_ic = getattr(_cand, "min_abs_ic", None)
    if _min_abs_ic is None:
        _min_abs_ic = CandidateCriteria().min_abs_ic
    text = text.replace("{min_abs_ic}", str(_min_abs_ic))
    return text
