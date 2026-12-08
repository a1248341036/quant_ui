/**
 * AlphaAgent 页面纯函数工具集
 *
 * 从原 static/src/views/AlphaAgent.vue 单体组件中抽出：
 * 只做数据变换/格式化，不持有状态、不发请求，供各子组件与 store 复用。
 */

export function emptyUsage() {
  return { calls: 0, input_tokens: 0, output_tokens: 0, cache_input_tokens: 0, cache_creation_input_tokens: 0 }
}

export function addUsage(total, event) {
  return {
    calls: (total.calls || 0) + 1,
    input_tokens: (total.input_tokens || 0) + Number(event.input_tokens || 0),
    output_tokens: (total.output_tokens || 0) + Number(event.output_tokens || 0),
    cache_input_tokens: (total.cache_input_tokens || 0) + Number(event.cache_input_tokens || 0),
    cache_creation_input_tokens: (total.cache_creation_input_tokens || 0) + Number(event.cache_creation_input_tokens || 0),
  }
}

export function usageFromEvents(events) {
  let total = emptyUsage()
  for (const event of events || []) {
    if (event.event === 'usage_total') total = { ...total, ...event }
    else if (event.event === 'usage') total = addUsage(total, event)
  }
  return total
}

/**
 * 最近一次 metrics_snapshot 事件（挖掘循环在每个 usage / tool_results 节点
 * 发射的实时指标：墙钟/评估/提交/入库/晋升/thinking 体量/最近一次提交结果）。
 */
export function latestMetricsSnapshot(events) {
  for (let i = (events || []).length - 1; i >= 0; i--) {
    if (events[i].event === 'metrics_snapshot') return events[i]
  }
  return null
}

export function parseArgs(raw) {
  if (!raw) return {}
  try { return typeof raw === 'string' ? JSON.parse(raw) : raw } catch (e) { return {} }
}

export function dynamicThinking(text, prefix = '思考') {
  const value = String(text || '').replace(/```[\s\S]*?```/g, '').replace(/\s+/g, ' ').trim()
  if (!value) return prefix + '…'
  const clean = value.replace(/^#+\s*/, '').replace(/^[-*]\s*/, '')
  return prefix + ' · ' + (clean.length > 140 ? clean.slice(0, 140) + '…' : clean)
}

export function fmt4(v) {
  const n = Number(v)
  return isNaN(n) ? String(v) : Math.abs(n) < 1 ? n.toFixed(4) : n.toFixed(2)
}

export function fmtNum(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—'
  return Number(v).toFixed(4)
}

export function toolLabel(name) {
  return ({
    evaluate_factor: 'Profile 评估',
    eval_on_train_set: '训练集评估',
    eval_on_val_set: '验证集评估',
    submit_factor: '提交因子',
  }[name] || name || '工具')
}

export function reviewLabel(verdict) {
  return ({ approve: '允许提交', revise: '需要修订', reject: '拒绝提交' }[verdict] || '拒绝提交')
}

export function memoryVerdictLabel(verdict) {
  return ({
    production_approved: '正式入库',
    candidate_approved: '候选保留',
    validated: '验证有效',
    train_passed: '训练过线',
    promising: '训练过线（旧名）',
    cold_approved: '冷轨残差过门',
    cold_dead: '冷轨死亡',
    near_miss: '接近达标',
    rejected: '明确否定',
    revise_required: '评审需修订',
    blocked_ortho: '正交拦截',
    blocked_no_escape: '无逃逸通道',
    blocked_coupled: '耦合拦截',
    blocked_structural_wall: '结构墙',
    verified_mechanism: '机制验证',
    verified_no_signal: '验证无信号',
    clarified: '疑点澄清',
    converged: '夜段收口',
    archive: '归档',
    dead_end_archive: '死路归档',
    weak: '证据不足',
    eval_error: '评估失败',
  }[verdict] || '待评估')
}

// 缺陷 MM（§70.223）：submit 回执的阶段标签。后端唯一真源是
// `alphaagent/factor/mining/submit_verdict.py::SUBMIT_STAGE_LABELS`（词表完全一致），
// 前端只做展示，不再从 `skipped_reason` 文本里猜。
export const SUBMIT_STAGE_LABELS = {
  stage_one: '初筛未过',
  blind_test: '盲测未过',
  orthogonality: '正交超标',
  review: '评审拒收',
  stage_two: '精筛未过',
  engine_gate: '回测未过',
  ingest: '入库失败',
}

// 每个 verdict 的一句话语义（筛选栏 tooltip / 详情解释共用）
export const VERDICT_SEMANTICS = {
  production_approved: '已通过精筛并正式入库（最终产物）',
  validated: '验证集评估通过，方向一致',
  candidate_approved: '已进入候选池，待精筛/回测门禁',
  train_passed: '训练段通过海选线（|IC|≥0.02 且 ICIR>0.2），非质量结论',
  promising: '训练段通过海选线（旧名，2026-10-01 更名为 train_passed）',
  near_miss: 'IC 距海选线不足 20%，可微调窗口后重评',
  revise_required: 'Reviewer 建议结构性改造后再评估（建议，非否决）',
  rejected: '被明确否定：Reviewer 硬拒或提交门槛全败',
  weak: '证据不足：指标全线低于海选线（最常见的日常失败）',
  eval_error: '评估未产出：面板缺列/超时/参数错（没算出来 ≠ 被否定）',
  cold_approved: '冷门赛道残差过门（spec M1 §3.3：val 残差 IC≥0.02 且拥挤相关<0.3）——仅通过独立信息门，未走 stage_one/正交/换手/engine_gate，不算达标，不进正向集合',
  cold_dead: '冷门赛道死亡：no_alpha / data_gap / underpowered 三标签；data_gap 与 underpowered 属可重试方向',
  blocked_ortho: '入库前墙：与库内已有因子相关性超上限，被正交墙拦截',
  blocked_no_escape: '正交墙兜底后残差化逃逸通道不存在（无正交化逃逸路径）',
  blocked_coupled: '入库前墙：与其他族/因子结构性耦合，被耦合墙拦截',
  blocked_structural_wall: '结构性边界（ICIR 墙等），非抽样运气，参数扫描无解',
  verified_mechanism: '机制验证成立（排除伪信号 / 确认机制结构），不构成新入库（夜间研究归档结论）',
  verified_no_signal: '机制已验证、评估已跑完，确认无独立信号（夜间研究归档结论）',
  clarified: '疑点澄清：确认为已知现象 / 非管线缺陷（如真实行业中性特征）',
  converged: '整段研究收口归档：结论聚合条目（夜段收官 / 审计汇总）',
  archive: '过程归档：判定 / 执行 / 审计核验类条目',
  dead_end_archive: '死路归档：方向存证防复投（已知死路清单）',
}

export function metricLabel(key) {
  return ({
    ic: 'IC',
    icir: 'ICIR',
    rank_ic: 'RankIC',
    factor_coverage: '覆盖率',
    coverage: '覆盖率',
    long_group_annual_excess_return: '多头年化超额',
    winsorized_abs_ic_decay: '截尾IC衰减',
    annualized_return: '年化收益',
    annualized_excess_return: '年化超额',
    sharpe: '夏普',
    excess_sharpe: '超额夏普',
    max_drawdown: '最大回撤',
    annual_turnover: '年换手',
    daily_overlap: '日重叠',
    monotonicity: '单调性',
  }[key] || key)
}

// 提取分位组合（纯多头）指标，供展示与导出复用；无数据返回 null
export function quantilePortfolioMetrics(result) {
  const qp = result?.metrics?.quantile_portfolio
  if (!qp || typeof qp !== 'object' || qp.available === false) return null
  const num = v => (v == null || Number.isNaN(Number(v))) ? null : Number(v)
  return {
    top_group_annualized_return: num(qp.top_group_annualized_return),
    top_group_annualized_excess_return: num(qp.top_group_annualized_excess_return),
    top_group_sharpe: num(qp.top_group_sharpe),
    top_group_excess_sharpe: num(qp.top_group_excess_sharpe),
    top_group_max_drawdown: num(qp.top_group_max_drawdown),
    n_groups: qp.n_groups,
    direction: qp.direction,
    long_side: qp.long_side,
  }
}

export function formatMetricValue(value) {
  // 对象/数组（如 prediction_check 的 verdict/expected/actual）JSON 序列化，
  // 避免 String(object) 渲染成 [object Object]
  if (typeof value === 'object' && value !== null) {
    try {
      return JSON.stringify(value)
    } catch (e) {
      return String(value)
    }
  }
  const n = Number(value)
  return isNaN(n) ? String(value) : Math.abs(n) < 1 ? n.toFixed(4) : n.toFixed(2)
}

export function formatBacktestMetric(value, type) {
  const n = Number(value)
  if (isNaN(n)) return '—'
  if (type === 'pct') {
    // 百分比格式：0.1234 → 12.34%
    return (n * 100).toFixed(2) + '%'
  } else if (type === 'ratio') {
    // 比率格式：1.234 → 1.23
    return n.toFixed(2)
  } else {
    // 默认格式
    return Math.abs(n) < 1 ? n.toFixed(4) : n.toFixed(2)
  }
}

export function labelShort(col) {
  if (!col) return '—'
  const map = {
    label_1d_open_to_open: '1d O2O',
    label_1d_close_to_close: '1d C2C',
    label_10d_close_to_close: '10d C2C',
    label_20d_close_to_close: '20d C2C',
  }
  return map[col] || col.replace('label_', '')
}

export function freqShort(freq) {
  // 展示为具体交易日节奏：daily=每 1 个交易日；weekly=每周五（名义 5 天）；
  // monthly=自然月一次（名义约 20 天，实际随月份 19~23 浮动）——精确口径见 freqCadence
  return { daily: '1天', weekly: '5天', monthly: '≈20天' }[freq] || freq || '—'
}

export function freqCadence(freq) {
  return {
    daily: '门禁调仓节奏：每日调仓（间隔 1 个交易日）',
    weekly: '门禁调仓节奏：每周五信号、次日开盘调仓（名义每 5 个交易日，节假日顺延）',
    monthly: '门禁调仓节奏：每月末信号、次月初调仓（自然月一次，约 20 个交易日，随节假日浮动）',
  }[freq] || '门禁调仓频率'
}

export function freqSourceHint(source) {
  return {
    recorded: '',
    run_spec: '',
    derived_run_spec: '（按所在 run 的门禁配置回填）',
    derived: '（按评估标签推导）',
  }[source] ?? '（按所在 run 的门禁配置回填）'
}

/** 「年化超额 / 年化收益」的口径短标签（缺陷 GO）。 */
// 真源在后端 registry：`alphaagent/factor/mining/memory/constants.py` 的
// EXCESS_CALIBERS / RETURN_CALIBERS（顺序即优先级）。这里只做「来源标签 → 两个汉字」
// 的展示映射；**未登记的标签原样透出**，新增口径不会被这一层吞掉（手挑白名单必漏
// 第 N+1 个来源，所以别把这里写成唯一真相）。
export const CALIBER_SHORT = {
  engine_gate: '门禁',
  topn_portfolio: '组合',
  quantile_top_group: '组内',
  long_group: '毛值',
  payload: '上游',
  legacy_daily: '日频旧',
  // 缺陷 LC（§70.200）：引擎执行换手的两档标签由 `ENGINE_TURNOVER_CALIBERS` 生产
  // （`engine_gate.turnover_caliber_diag` 直接落 `*_source`），此前这里没登记
  // ⇒ 「日单边换手」/年换手的口径角标会原样显示成 `per_trading_day` 英文字面量。
  per_trading_day: '日均',
  per_rebalance: '每次',
  legacy_per_rebalance: '每次旧',
  unknown: '未标',
}

// 悬停说明：同一列里这几个量差着十几 pp，读之前必须知道这一格是谁。
export const CALIBER_HINT = {
  engine_gate: '引擎组合净值超额（含成本/拒单/整手，与交付门禁、实盘名单同口径）',
  topn_portfolio: 'top-N 组合净值超额（含成本；名数与调仓频率由 profile 决定）',
  quantile_top_group: '十分位组内超额（宽截面、无整手/拒单，不能当组合净值读）',
  long_group: '毛值十分组多头组超额（无成本，最乐观；只有 submit ingest 指标提供）',
  payload: '上游 payload 直接给的值，口径未登记',
  legacy_daily: '存量记录的换手旧口径：键名说「年换手」，值其实是**日频**单边换手（缺陷 GQ），年化约 ×244/持有天数，不能当年值读',
  per_trading_day: '每个**交易日**的单边执行换手（= Σ调仓日单边换手 / 交易日数，非调仓日记 0；交付门槛口径）',
  per_rebalance: '每个**调仓日**的单边执行换手均值（只统计真正调仓的日子，成本口径）',
  legacy_per_rebalance: '存量键 `avg_daily_turnover`：名字说「日均」，实际是**每次调仓**的单边换手（缺陷 GR），不能当日频门槛读',
  unknown: '存量记录：值在口径登记表之前落库，来源不可反推（要标签需重跑）',
}

export function caliberShort(source) {
  if (!source) return ''
  return CALIBER_SHORT[source] || String(source)
}

export function caliberHint(source) {
  if (!source) return ''
  return CALIBER_HINT[source] || `口径标签 ${source} 未在前端登记（后端已落点，按原样展示）`
}

/** 从一条记录里取出「某规范指标」的值 + 口径标签 + 可疑标记。
 * 读侧已由后端 `annotate_metric_calibers` 按登记表补齐（缺陷 GO），所以这里**只读规范键**，
 * 不再自己写一条 `?? long_group_annual_excess_return` 的回落链——那条手写链会让「毛值
 * 十分组」和「引擎组合净值」在同一列长得一样，且排序（服务端按登记表）与显示（前端按
 * 手写链）用的是两套口径。
 */
export function metricCaliber(metrics, canonical = 'annualized_excess_return') {
  const m = metrics || {}
  const raw = m[canonical]
  if (raw === null || raw === undefined || raw === '') return null
  const value = Number(raw)
  if (!Number.isFinite(value)) return null
  const source = m[canonical + '_source'] || ''
  return {
    value,
    source,
    short: caliberShort(source),
    hint: caliberHint(source),
    flag: m[canonical + '_flag'] || '',
    suspect: m[canonical + '_flag'] === 'outlier',
  }
}

// ── 方向标签（缺陷 KU，docs §70.192）─────────────────────────────────────────
// 「年化超额」这一列里混着三档符号约定不同的量：交付门禁用 **train 段** IC 定方向
// （KR，诚实样本外），十分位与毛值十分组用**被评估窗口自己**的 IC 抽更好的那一边
// （KS/KT，in-sample）。不带方向标签，`+12%` 到底是「多头组」还是「反向的空头组」、
// 是样本内挑的还是 train 定的，页面上一律看不出来（KS 存量 1,755 条里 467 条 = 26.6%
// 站在反向那一边）。这里只做「来源标签 → 两个汉字」的展示映射，**未登记原样透出**。
export const DIRECTION_SHORT = {
  train_ic: 'train',
  in_sample_ic: '窗内',
  pooled_ic: '合并',
  override: '显式',
  default_positive: '默认多',
  ic_unavailable: 'IC缺',
}

export const DIRECTION_HINT = {
  train_ic: '方向取训练段 IC 的符号（交付门禁口径，诚实样本外）',
  in_sample_ic: '方向取被评估窗口自己的 IC 符号——样本内挑「更好的那一边」，读数因此偏乐观',
  pooled_ic: '训练段缺 IC，回落合并窗口的 IC 符号',
  override: '调用方显式传入方向（例如 sign(train IC)，与门禁同一把尺子）',
  default_positive: '两侧都没有可用 IC，按「正向」处理',
  ic_unavailable: '窗口 IC 非有限值，沿用历史默认方向（读数方向不可信）',
}

export function directionShort(source) {
  if (!source) return ''
  return DIRECTION_SHORT[source] || String(source)
}

export function directionHint(source) {
  if (!source) return ''
  return DIRECTION_HINT[source] || `方向来源 ${source} 未在前端登记（后端已落点，按原样展示）`
}

/** 取出「这个年化超额的方向是怎么定的」。缺键就返回 null —— **不猜默认值**。
 *
 * 键由写侧落库（`annualized_excess_return_direction_source`，后端 `_flatten` 按
 * `DIRECTION_CALIBERS` 登记表补齐）；2026-12 之前的存量记录**没有**这个键，
 * 那时方向不可反推，显示空比显示「窗内」更诚实。
 */
export function metricDirection(metrics, canonical = 'annualized_excess_return') {
  const m = metrics || {}
  const source = m[canonical + '_direction_source']
  if (!source) return null
  const ic = Number(m[canonical + '_direction_ic'])
  return {
    source,
    short: directionShort(source),
    hint: directionHint(source) + (Number.isFinite(ic) ? `；定号 IC=${ic.toFixed(4)}` : ''),
    ic: Number.isFinite(ic) ? ic : null,
  }
}

export function statusLabel(status) {
  return ({ starting: '准备中', running: '运行中', stopping: '停止中', completed: '已完成', failed: '失败', interrupted: '已中断' }[status] || status || '未开始')
}

export function formatTime(value) {
  if (!value) return ''
  const d = new Date(value)
  if (isNaN(d.getTime())) return String(value).slice(0, 16).replace('T', ' ')
  const pad = n => String(n).padStart(2, '0')
  return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes())
}

export function fmtTime(iso) {
  const t = Date.parse(iso || '')
  if (!Number.isFinite(t)) return '—'
  const d = new Date(t)
  const p = n => String(n).padStart(2, '0')
  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) +
         ' ' + p(d.getHours()) + ':' + p(d.getMinutes())
}

export function runTitle(run) {
  if (run.title) return run.title.slice(0, 64)
  if (run.user_message) return run.user_message.slice(0, 32)
  return '因子研究任务 ' + String(run.run_id || '').slice(0, 8)
}

export function formatTokens(value) {
  const n = Number(value || 0)
  return n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1) + 'k' : String(n)
}

export function icClass(v) {
  if (v == null) return ''
  return v >= 0 ? 'ic-pos' : 'ic-neg'
}

export function toolResultMessage(row, key) {
  const result = row.result || {}
  const summary = result.summary || result.metrics?.cross_sectional_core || {}
  const args = parseArgs(row.arguments_raw || '')
  const profile = result.profile?.profile_id || args.profile_id || ''
  const topn = result.metrics?.topn_portfolio
  const engineBt = result.engine_backtest
  const metrics = [
    profile ? 'Profile ' + profile : '',
    summary.ic != null ? 'IC ' + fmt4(summary.ic) : '',
    summary.rank_ic != null ? 'RankIC ' + fmt4(summary.rank_ic) : '',
    summary.icir != null ? 'ICIR ' + fmt4(summary.icir) : '',
    summary.factor_coverage != null ? 'Coverage ' + fmt4(summary.factor_coverage) : '',
    result.metrics?.long_group_annual_excess_return != null ? '多头年化超额 ' + fmt4(result.metrics.long_group_annual_excess_return) : '',
    result.metrics?.winsorized_abs_ic_decay != null ? '截尾IC衰减 ' + fmt4(result.metrics.winsorized_abs_ic_decay) : '',
    result.stored != null ? 'stored ' + result.stored : '',
    result.candidate_stored ? '候选池已保存' : '',
    result.candidate_state ? '状态 ' + result.candidate_state : '',
    result.rebalance_freq ? '调仓 ' + result.rebalance_freq : '',
    result.rule_results?.length ? '规则 ' + result.rule_results.filter(x => x.passed).length + '/' + result.rule_results.length : '',
  ].filter(Boolean)

  // 构建完整引擎回测展示数据（evaluate 的 topn_portfolio 或 submit 的 engine_backtest）
  let backtest = null
  if (engineBt) {
    const m = engineBt.metrics || {}
    backtest = {
      freq: engineBt.freq || 'daily',
      top_n: engineBt.top_n || 30,
      direction: engineBt.direction || 1,
      annual: m.annual_return,
      excess: m.excess_annual,
      sharpe: m.sharpe,
      drawdown: m.max_drawdown,
      overlap: m.daily_overlap,
      winRate: m.win_rate,
      gateReasons: engineBt.fail_reasons || [],
    }
  } else if (topn && typeof topn === 'object' && topn.available !== false) {
    backtest = {
      freq: topn.rebalance || 'daily',
      top_n: topn.top_n || 30,
      direction: topn.direction || 1,
      annual: topn.annualized_return,
      excess: topn.annualized_excess_return,
      sharpe: topn.sharpe,
      drawdown: topn.max_drawdown,
      overlap: topn.daily_overlap,
      winRate: topn.win_rate,
      byFreq: topn.by_freq || null,
      gateReasons: [],
    }
  }

  return {
    key: key + '-' + (row.tool_call_id || row.name || Math.random()),
    kind: 'tool_result',
    name: row.name || 'tool',
    factorName: args.factor_name || '',
    expression: args.multi_line_expr || '',
    ok: result.ok !== false || result.candidate_stored === true,
    elapsed: row.elapsed_seconds != null ? Number(row.elapsed_seconds).toFixed(1) : '',
    metrics,
    backtest,
    text: result.error || result.skipped_reason || '',
  }
}

// 思考链文本超限截断阈值：历史会话卡顿主因是 thinking 全量文本（每条约 2 万字符）
// 直接渲染进 DOM。超过阈值的只把预览放进 DOM，完整文本保留在 full 字段，
// 用户主动"展开全文"时才渲染（减少默认 DOM 文本量 10 倍以上）。
export const THINK_PREVIEW_LIMIT = 2000

function thinkingMessage(key, kind, label, text) {
  const full = String(text || '')
  const long = full.length > THINK_PREVIEW_LIMIT
  return {
    key,
    kind,
    label,
    text: long ? full.slice(0, THINK_PREVIEW_LIMIT) + '\n…（已截断，展开查看全部）' : full,
    full: long ? full : '',
    long,
  }
}

/** ML 组合（stacking）事件 → 一句话文案（防御性：后端未来若走 SSE 发射 ml_* 事件时复用） */
export function mlEventText(event) {
  const name = String(event.event || '').replace(/^ml_/, '')
  const msg = event.message || event.content || ''
  const detail = []
  if (event.n_recommended != null) detail.push(`推荐 ${event.n_recommended} 个`)
  if (event.n_hit != null) detail.push(`命中 ${event.n_hit}`)
  if (event.reused) detail.push('复用锁定推荐')
  if (event.status) detail.push(event.status)
  const suffix = detail.length ? '（' + detail.join(' · ') + '）' : ''
  return 'ML 组合 · ' + name + (msg ? '：' + msg : '') + suffix
}

// 事件流 → 会话时间线消息（纯函数；跳过心跳/usage 等内部事件）

// 内部事件集合：进事件数组但不渲染成时间线消息
const INTERNAL_EVENTS = new Set(['heartbeat', 'stream_start', 'usage', 'reviewer_usage', 'usage_total'])

export function isInternalEvent(event) {
  return INTERNAL_EVENTS.has(event?.event)
}

// 倒序扫描（不复制数组）取最后一条非内部事件——供"当前活动"文案用。
// 长会话 events 数百条时，旧实现的 [...events].reverse().find() 每次事件都 O(n) 复制。
function lastActionEvent(events) {
  for (let i = (events || []).length - 1; i >= 0; i--) {
    if (!isInternalEvent(events[i])) return events[i]
  }
  return {}
}

/**
 * 将单个事件映射为时间线消息并追加到 out（增量路径与全量重建共用同一映射）。
 * 每条消息盖唯一 _uid（= 追加时的 out.length）：v-for key 用它而不是数组下标，
 * 时间线增量追加时老消息的 key 不漂移，Vue 能复用 DOM 节点而不是全量重渲染。
 */
export function pushTimelineMessage(out, event) {
  if (isInternalEvent(event)) return
  const key = event.ts || ''
  const push = (msg) => { msg._uid = out.length; out.push(msg) }
  if (event.event === 'user_message') {
    push({ key, kind: 'user', text: event.content || '' })
  } else if (event.event === 'agent_thinking') {
    push(thinkingMessage(key, 'thinking', '思考摘要', event.content || ''))
  } else if (event.event === 'assistant_tool_call') {
    const args = parseArgs(event.arguments_raw)
    push({ key, kind: 'tool_call', name: event.name || 'tool', factorName: args.factor_name || '', expression: args.multi_line_expr || '', text: event.arguments_raw || '' })
  } else if (event.event === 'assistant_message') {
    push({ key, kind: 'assistant', text: event.content || '' })
  } else if (event.event === 'assistant') {
    if (event.reasoning) push(thinkingMessage(key + '-r', 'thinking', '思考摘要', event.reasoning))
    if (event.content) push({ key: key + '-a', kind: 'assistant', text: event.content })
    for (const call of event.tool_calls || []) {
      const args = parseArgs(call.function?.arguments || '')
      push({ key: key + '-t-' + (call.id || call.function?.name || ''), kind: 'tool_call', name: call.function?.name || call.name || 'tool', factorName: args.factor_name || '', expression: args.multi_line_expr || '', text: call.function?.arguments || '' })
    }
  } else if (event.event === 'tool_results') {
    for (const result of event.results || []) push(toolResultMessage(result, key))
  } else if (event.event === 'run_summary') {
    const tools = event.tool_calls || {}
    push({ key, kind: 'system', text: '运行总结 · 工具调用 ' + (tools.count || 0) + ' 次 · 成功 ' + (tools.ok || 0) + ' 次' })
  } else if (event.event === 'session_start') {
    push({ key, kind: 'system', text: '会话开始 · ' + (event.model || '-') })
  } else if (event.event === 'session_end') {
    push({ key, kind: 'system', text: '会话结束 · ' + (event.reason || '-') })
  } else if (event.event === 'research_memory_retrieved') {
    push({ key, kind: 'system', text: `动态检索长期记忆 ${event.entry_count || 0} 条` })
  } else if (event.event === 'nudge') {
    push({ key, kind: 'system', text: 'Agent 继续推进研究' })
  } else if (event.event === 'continuation_queued') {
    push({ key, kind: 'system', text: '已追加指令，等待当前模型调用或工具批次结束后继续' })
    push({ key: key + '-user', kind: 'user', text: event.content || '' })
  } else if (event.event === 'continuation_accepted') {
    push({ key, kind: 'system', text: 'Agent 已接收追加指令，开始下一轮研究' })
  } else if (event.event === 'continuation_started') {
    push({ key, kind: 'system', text: '已从这段研究历史恢复上下文，继续新的 Agent 回合' })
    push({ key: key + '-user', kind: 'user', text: event.content || '' })
  } else if (event.event === 'branch_started') {
    push({ key, kind: 'system', text: '已从此处新建分支，分支会继承此前研究上下文' })
    push({ key: key + '-user', kind: 'user', text: event.content || '' })
  } else if (event.event === 'reviewer_start') {
    push({ key, kind: 'system', text: 'FactorReviewer 开始独立审查候选因子' })
  } else if (event.event === 'reviewer_thinking') {
    push(thinkingMessage(key, 'reviewer_thinking', 'FactorReviewer 审查中', event.content || ''))
  } else if (event.event === 'reviewer_message') {
    push({ key, kind: 'assistant', text: 'FactorReviewer：' + (event.content || '') })
  } else if (event.event === 'factor_review') {
    push({
      key,
      kind: 'review',
      verdict: event.verdict || 'reject',
      novelty: event.novelty || 'low',
      canonical: event.canonical_form || '未分类',
      reasons: Array.isArray(event.reasons) ? event.reasons : [],
      changes: Array.isArray(event.required_changes) ? event.required_changes : [],
    })
  } else if (event.event && event.event.startsWith('ml_')) {
    // ML 组合（stacking）事件：默认展示为系统消息，语义来自 event.message / content
    push({ key, kind: 'system', text: mlEventText(event) })
  }
}

// 全量重建（会话加载/切换时用）；运行中的增量追加走 store.appendEvent → pushTimelineMessage
export function buildTimeline(events) {
  const out = []
  for (const event of events || []) pushTimelineMessage(out, event)
  return out
}

// 头部"当前活动"一行文案（取最后一个有效事件）
export function computeCurrentActivity(status, pendingMessages, events) {
  if (status === 'stopping') return '正在停止 Agent…'
  if (pendingMessages) return '已排队 ' + pendingMessages + ' 条追加指令，等待当前步骤结束…'
  if (!(events || []).length) return '正在加载数据并初始化 Agent…'
  const last = lastActionEvent(events)
  if (last.event === 'session_start') return '研究会话已建立 · 模型 ' + (last.model || '当前模型')
  if (last.event === 'research_memory_retrieved') return '已按最新进展检索 ' + (last.entry_count || 0) + ' 条研究记忆'
  if (last.event === 'agent_thinking') return dynamicThinking(last.content)
  if (last.event === 'assistant_tool_call') {
    const args = parseArgs(last.arguments_raw)
    const name = last.name || '研究工具'
    const factor = args.factor_name ? ' · ' + args.factor_name : ''
    return '调用 ' + name + factor
  }
  if (last.event === 'tool_results') {
    const names = (last.results || []).map(x => x.name).filter(Boolean)
    const unique = [...new Set(names)]
    return '已完成 ' + (unique.length ? unique.join('、') : '工具调用') + ' · 正在比较结果'
  }
  if (last.event === 'assistant_message') return dynamicThinking(last.content, 'Agent 输出')
  if (last.event === 'reviewer_start') return 'FactorReviewer 正在独立审查候选的新颖性与稳健性'
  if (last.event === 'reviewer_thinking') return dynamicThinking(last.content, 'FactorReviewer 审查')
  if (last.event === 'reviewer_message') return dynamicThinking(last.content, 'FactorReviewer 输出')
  if (last.event === 'nudge') return 'Agent 正在根据当前结果继续推进研究'
  return last.event ? '事件：' + last.event : '正在研究…'
}

// 打字行动画文案
export function computeLiveActivity(events, currentActivityValue) {
  if (!(events || []).length) return '正在加载数据并初始化 Agent…'
  const last = lastActionEvent(events)
  const turn = last.turn != null ? ' [Turn ' + (last.turn + 1) + ']' : ''
  if (last.event === 'llm_request') return '正在调用模型 · ' + (last.model || '') + ' · 上下文 ' + (last.message_count || '?') + ' 条消息' + turn
  if (last.event === 'assistant') {
    const tcs = last.tool_calls || []
    if (tcs.length) {
      const names = tcs.map(c => { try { const args = JSON.parse(c.function?.arguments || '{}'); return c.function?.name + (args.factor_name ? '(' + args.factor_name + ')' : '') } catch(e) { return c.function?.name || '' } }).filter(Boolean)
      return '发起工具调用: ' + names.join(', ') + turn
    }
    if (last.reasoning) return dynamicThinking(last.reasoning, '思考') + turn
    if (last.content) return dynamicThinking(last.content, '输出') + turn
    return '等待模型响应…' + turn
  }
  if (last.event === 'tool_results') {
    const results = last.results || []
    const ok = results.filter(r => r.ok).length
    return '工具执行完毕 · ' + ok + '/' + results.length + ' 通过' + turn
  }
  if (last.event === 'session_start') return '会话已建立 · 模型 ' + (last.model || '')
  if (last.event === 'research_memory_retrieved') return '已检索 ' + (last.entry_count || 0) + ' 条研究记忆'
  if (last.event === 'nudge') return '继续推进研究（未达最低工具调用轮数）'
  if (currentActivityValue) return currentActivityValue
  return '正在研究…'
}

// 汇总历史列表要展示的指标（train/val IC、夏普等）
export function labSummary(results) {
  const train = results?.train_screen?.metrics?.cross_sectional_core || {}
  const val = results?.validation?.metrics?.cross_sectional_core || {}
  const qp = quantilePortfolioMetrics(results?.validation) || quantilePortfolioMetrics(results?.train_screen) || {}
  return {
    train_ic: train.ic,
    train_icir: train.icir,
    val_ic: val.ic,
    val_icir: val.icir,
    sharpe: qp.top_group_sharpe,
    annualized_return: qp.top_group_annualized_return,
    annualized_excess_return: qp.top_group_annualized_excess_return,
    passed: Object.values(results || {}).some(r => r.ok && r.passed),
  }
}
