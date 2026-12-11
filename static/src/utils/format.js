/**
 * 格式化工具函数 — 从原 index.html methods 提取
 */

export function today() {
  return new Date().toISOString().slice(0, 10);
}

export function fmt(x, d) {
  if (x == null || x === '') return '-';
  const n = Number(x);
  return Number.isFinite(n)
    ? n.toLocaleString('zh-CN', { minimumFractionDigits: d ?? 2, maximumFractionDigits: d ?? 2 })
    : String(x);
}

export function pct(x) {
  if (x == null || x === '') return '-';
  const n = Number(x);
  return Number.isFinite(n) ? (n * 100).toFixed(2) + '%' : '-';
}

export function sign(x) {
  return x == null ? '' : (x > 0 ? 'pos' : (x < 0 ? 'neg' : ''));
}

export function stock(code, name, names) {
  const nm = name || (names && names[code]) || '';
  return nm ? `${code} ${nm}` : (code || '-');
}

export function num(v) {
  if (v == null || v === '') return '-';
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(4) : String(v);
}

export function fmtAmt(x) {
  if (x == null) return '-';
  const a = Math.abs(x);
  if (a >= 1e8) return (x / 1e8).toFixed(2) + '亿';
  if (a >= 1e4) return (x / 1e4).toFixed(0) + '万';
  return fmt(x, 0);
}

export function fmtVol(x) {
  if (x == null) return '-';
  const a = Math.abs(x);
  if (a >= 1e4) return (x / 1e4).toFixed(1) + '万手';
  return fmt(x, 0) + '手';
}

/**
 * 指标键分类表 —— 决定「这个数字怎么读」的唯一真源（缺陷 HN / §70.139）。
 *
 * 键名来源：`core/metrics.py::compute_metrics` / `compute_excess_metrics`
 * （引擎 `metrics` 字典）与 QuantStats 报告键。**新增指标必须在这里登记**：
 * `tests/test_frontend_metric_format.py` 会把本文件的三个集合与 Python 侧实际
 * 落库的键名逐项对照，漏登记即测试失败 —— 手挑字段必然漏第 N+1 个（纪律 102）。
 *
 * 三类的语义差别就是「单位」：
 *  - PCT：小数口径（0.3214 ⇒ 32.14%）。收益/波动/回撤/胜率/超额 都属此类；
 *  - RATIO：倍数口径（1.234 ⇒ 1.234）。**卡玛是 年化/|最大回撤| 的倍数，不是百分比**，
 *    把它放进 PCT 会把 1.23 读成 123.00%（修复前就是这个错）；
 *  - INT：笔数/月数，整数。
 */
const PCT_KEYS = new Set([
  '总收益', '年化收益', '年化波动', '最大回撤', '胜率',
  '超额年化', '超额收益', '超额收益最大回撤', '累计超额', '超额最大回撤',
  '月度超额胜率', '月度超额均值', '月度超额中位', '超额最差月',
  '策略收益', '策略年化收益', '基准收益', '策略波动率', '基准波动率',
  'long_group_annual_excess_return',
]);

// 缺陷 NT（§70.259）：胜率的**母体**随行下发，天数/月数都是整数计数。
const INT_KEYS = new Set(['盈利次数', '亏损次数', '覆盖月数',
  '裁决日数', '平盘日数', '月度平盘数']);

const RATIO_KEYS = new Set([
  '夏普', '超额夏普', '卡玛',
  '阿尔法', '贝塔', '夏普比率', '索提诺比率', '信息比率',
  '日均超额收益', '超额收益夏普比率',
]);

// 后缀兜底：显式表漏登记时的第二道网。判据只看键名的语义后缀，不看具体名字。
const PCT_SUFFIX = ['收益', '年化', '波动', '回撤', '胜率', '超额', '率'];
const RATIO_SUFFIX = ['夏普', '卡玛', '比率', '阿尔法', '贝塔'];

function classifyKey(k) {
  if (PCT_KEYS.has(k)) return 'pct';
  if (INT_KEYS.has(k)) return 'int';
  if (RATIO_KEYS.has(k)) return 'ratio';
  const name = String(k || '');
  for (const s of PCT_SUFFIX) if (name.endsWith(s)) return 'pct';
  for (const s of RATIO_SUFFIX) if (name.endsWith(s)) return 'ratio';
  return 'raw';
}

export function metricText(k, v) {
  switch (classifyKey(k)) {
    case 'pct': return pct(v);
    case 'int': return fmt(v, 0);
    case 'ratio': {
      const n = Number(v);
      return Number.isFinite(n) ? n.toFixed(3) : '-';
    }
    default: return fmt(v);
  }
}

export function numOrNull(x) {
  if (x == null || x === '') return null;
  const n = Number(x);
  return Number.isFinite(n) ? n : null;
}

/**
 * 年换手（单边，倍/年）。缺陷 HO（§70.140）：成本读数必须与换手同屏 ——
 * `max_swaps=1` 能把年成本 9.45% 压到 0.04%，靠的是把组合冻结
 * （换手 0.196→0.001/日），只看成本会把「不交易」读成「降本成功」。
 * 缺列（`turnover_available === false`，HM 之前归档的 run）显示「未测」，
 * 不得落成 0.0×（纪律 134：结构性缺列 ≠ 换手为零）。
 */
export function turnoverText(x) {
  const n = numOrNull(x);
  return n === null ? '未测' : n.toFixed(1) + '×';
}

/**
 * 年成本（占初始资本，`%`）。缺陷 HQ（§70.141 一）：`cost.fee_annual_pct` 在引擎侧
 * 已经**乘过 100**（`core/cost_report.py`：`fee_total / capital / years * 100.0`，
 * 实测 1.015 表示 1.015%），而两个页面都当成小数又过一次 `pct()`（×100）
 * ⇒ 页面上的年成本被放大 **100 倍**（8.15% → 815.00%）。
 *
 * 单位定义只留这一处（纪律 138）：引擎给百分数、页面按百分数印，任何地方都不得
 * 再乘 100。缺列一律「未测」，不得落成 0.00%（纪律 134）。
 */
export function feeAnnualText(x) {
  const n = numOrNull(x);
  return n === null ? '未测' : n.toFixed(2) + '%';
}

export function toNum(x) {
  const n = numOrNull(x);
  return n === null ? 0 : n;
}

/**
 * 跨折胜率（缺陷 NQ / §70.256）。
 *
 * 修前页面写 `Math.round((r.win_rate||0)*100) + '%'`：`win_rate` 在引擎侧是
 * **可裁决折**上的比例（平盘与没测到的折都不进分母），一个可裁决折都没有时为
 * `null` ⇒ `null||0` 把它印成 **`0%`**，与「每折都亏」同形（纪律 307 同族）。
 *
 * 这里的三态：
 *  - `null`/`undefined` ⇒ 「未测」；
 *  - 有值 ⇒ 百分比，并在**存在此消彼长的折**时把母体一起印出来
 *    （`50.0% (1/2)`：2 个可裁决折里 1 胜），否则读者无法判断
 *    「75%」是 4 折里 3 胜还是 3 折里 2 胜之外的什么。
 */
export function winRateText(rate, row) {
  const n = numOrNull(rate);
  if (n === null) return '未测';
  const txt = (n * 100).toFixed(1) + '%';
  const decisive = numOrNull(row && (row.win_n + row.loss_n));
  const missing = numOrNull(row && row.unmeasured_n) || 0;
  const ties = numOrNull(row && row.tie_n) || 0;
  if (decisive === null) return txt;
  return (missing > 0 || ties > 0) ? `${txt} (${numOrNull(row.win_n)}/${decisive})` : txt;
}

/** 「这一组的均值是在几折上算的」——`4/4` 或 `1/4`（缺陷 NQ）。 */
export function measureText(row) {
  if (!row) return '-';
  const n = numOrNull(row.n_windows);
  const m = numOrNull(row.n_total_measured);
  if (n === null || m === null) return '-';
  return `${m}/${n}`;
}

/**
 * 「衰减保留」那一格（缺陷 OD / §70.269）。
 *
 * 修前组件里无条件印全量均值、丢掉「可读行 / 总行」这个分母。真实语料
 * （97 份 stacking report.json、95 份带衰减表）38 份印出超过 100%（最高 254%），
 * 而其来源只是一行分母近零的比值；95 份存量 report 的可读子集均值全是 null。
 *
 * 三态按后端下发的 decay_retention_caliber（判据只在 Python 侧写一次）：
 *  - usable ⇒ 印可读子集均值 + (n_usable/n)；
 *  - legacy_all_mean ⇒ 只能印全量均值，带星号与「旧口径」标题，并印出可读行数；
 *  - none / 字段缺 ⇒ 「未测」（不得落成 0%，纪律 307 同族）。
 */
export function decayRetentionText(row) {
  if (!row) return { text: '未测', title: '', warn: false };
  const usable = numOrNull(row.decay_retention_usable);
  const all = numOrNull(row.decay_retention);
  const nUsable = numOrNull(row.decay_retention_usable_n) ?? 0;
  const nTotal = numOrNull(row.decay_retention_n);
  const nUnreadable = numOrNull(row.decay_retention_unreadable_n) ?? 0;
  const nNotMeasured = numOrNull(row.decay_retention_not_measured_n) ?? 0;
  const denom = nTotal === null ? '' : `${nUsable}/${nTotal}`;
  const caliber = row.decay_retention_caliber;
  if (caliber === 'usable' && usable !== null) {
    return {
      text: `${(usable * 100).toFixed(0)}%（可读 ${denom}）`,
      title: `可读子集均值 ${usable.toFixed(4)}（${denom} 行有可读性读数）`
        + (all !== null ? `；全量均值 ${all.toFixed(4)}（旧口径，含分母近零的行）` : ''),
      warn: false,
    };
  }
  if (all === null) {
    return { text: '未测', title: '衰减表里没有可算出的比值', warn: false };
  }
  const parts = [
    `旧口径：全量均值 ${all.toFixed(4)}；不可读 ${nUnreadable} 行`
      + (denom ? `，可读 ${denom}` : ''),
  ];
  if (nNotMeasured > 0) parts.push(`另有 ${nNotMeasured} 行没有可读性读数（不参与均值）`);
  parts.push('该值可能被单行的近零分母放大，不能读成「保留了 N% 的 IC」');
  return {
    text: `${(all * 100).toFixed(0)}%*`,
    title: parts.join('；'),
    warn: true,
  };
}

/**
 * 一年按几个交易日折算 —— **唯一真源在 Python 侧**（`core/metrics.py::TRADING_DAYS_PER_YEAR`
 * = 244，`core/cost_report.py` 同值）。缺陷 NR / §70.257：本文件此前没有这个常量，
 * `store/index.js::calcSeriesMetrics` 用 **252** 自己算基准年化与基准夏普，而后端
 * `compute_metrics` 用 **244** 算策略年化与夏普 ⇒ 同一屏上「基准年化」与「年化收益」
 * 分母不同，人眼相减得到的「超额」里混着一项 252/244 = 1.0328 的纯放大器差
 * （2024H2 那种 +70% 的半年窗，年化差 **约 +9.9pp**；3.1 年窗只有 9bp）。
 * 改这里必须同时改 Python 那两处，`tests/test_frontend_bench_annualization.py` 会逐位对账。
 */
export const TRADING_DAYS_PER_YEAR = 244;

/**
 * 净值/指数序列的基础指标 —— 与后端 `core/metrics.py::compute_metrics` **同一套分母**
 * （缺陷 NR / §70.257）。
 *
 * 修前（`store/index.js::calcSeriesMetrics`）三处与后端不同：
 *  1. 年数 `(n-1)/252` ⇒ 指数 `252/(n-1)`，后端是 `244/(n-1)` ⇒ 年化被放大 3.28% 的指数；
 *  2. 夏普 `mean/sd*√252`，后端是 `mean/sd*√244` ⇒ 基准夏普比策略夏普高 1.63%；
 *  3. `sd > 0 ? ... : 0` ⇒ 零方差（价格恒定的停牌序列）写成 **0**，与「夏普测出来就是 0」
 *     同形（纪律 318：三态不许在展示层塌成两态）；后端 `compute_metrics` 给的是 `NaN`。
 *
 * 返回 `null` 表示**没测到**（点数不足/非有限），调用方用 `pct()`/`fmt()` 印 `-`。
 */
export function seriesMetrics(points) {
  if (!points || points.length < 2) return null;
  const v = points.map(p => +p.value);
  if (!v.every(x => Number.isFinite(x))) return null;
  const n = v.length;
  const rets = [];
  for (let i = 1; i < n; i++) rets.push(v[i] / v[i - 1] - 1);
  const total = v[n - 1] / v[0] - 1;
  const periods = rets.length;  // 后端用 len(rets)，不是 len(nav)
  const annual = periods > 0 && total > -1
    ? Math.pow(1 + total, TRADING_DAYS_PER_YEAR / periods) - 1
    : null;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  // 只有 1 个收益（2 个点）时 ddof=1 的样本标准差没有定义 —— 后端 `rets.std(ddof=1)`
  // 给 NaN（未测），这里必须同形，不许靠 `max(1, n-1)` 的除零保护把它变成 0。
  const sd = rets.length > 1
    ? Math.sqrt(rets.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / (rets.length - 1))
    : null;
  const vol = sd === null ? null : sd * Math.sqrt(TRADING_DAYS_PER_YEAR);
  const sharpe = vol !== null && vol > 0 ? (mean * TRADING_DAYS_PER_YEAR) / vol : null;
  let peak = v[0], mdd = 0;
  for (const x of v) { if (x > peak) peak = x; const dd = x / peak - 1; if (dd < mdd) mdd = dd; }
  return { total, annual, vol, sharpe, mdd, n_days: n };
}

export function sortCompare(x, y, dir) {
  const nx = numOrNull(x), ny = numOrNull(y);
  if (nx !== null && ny !== null) return (nx - ny) * dir;
  if (x == null && y == null) return 0;
  if (x == null) return 1;
  if (y == null) return -1;
  return String(x).localeCompare(String(y), 'zh-Hans-CN') * dir;
}
