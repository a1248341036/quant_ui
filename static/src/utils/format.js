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

/** 「衰减对照」图默认取几行（与组件标题里的 Top20 同一个数）。 */
export const DECAY_TOP_N = 20;

/**
 * 「衰减对照 Top20」挑哪几行（缺陷 OF / §70.271）。
 *
 * 修前组件写 `rows.sort((a, b) => Math.abs(b.ic_oos || 0) - Math.abs(a.ic_oos || 0))`，
 * 两个病：
 *  1. **对量值取绝对值做排序**（纪律 302）：方向反掉的因子（OOS IC < 0）绝对值也可以很大，
 *     于是「排序方向错了的因子」被当成「最强的因子」排到图的最上面，且图上没有任何区分。
 *     真实语料（97 份 stacking report.json、95 份带衰减表、3435 行）：`ic_oos < 0` 的行
 *     **268 行（7.80%）**，按 |IC| 取前 20 时有 **49/95 份**的图里混进负 IC 行（合计 130 行），
 *     **3/95 份**直接被顶掉一个正 IC 行（`ml_update_blind_20261108_171954` 用 −0.08287 的
 *     `b1c_mgnbuy_gate_lowto` 挤掉了本来在末位的 +0.07148）。
 *  2. **`|| 0` 当真值回落**（纪律 307）：`null`/缺键/`NaN` 全部变成 0 参与排序，
 *     「没测到」与「测到就是 0」同形；本语料 3435 行读数齐全，这一条是潜伏项。
 *
 * 本函数是唯一实现：按**带符号** `ic_oos` 降序取前 `topN` 行，缺读数不参与排序但计入母体，
 * `ic_oos < 0` 的行**单列**（`negative_rows`，越负越靠前），并列按因子名 tie-break
 * （纪律 346：`sort` 稳定 ≠ 可复现）。
 */
export function pickDecayRows(rows, topN = DECAY_TOP_N) {
  const list = Array.isArray(rows) ? rows : [];
  const positive = [];
  const negative = [];
  let missing = 0;
  for (const r of list) {
    const v = numOrNull(r && r.ic_oos);
    if (v === null) { missing += 1; continue; }
    (v < 0 ? negative : positive).push({ row: r, v });
  }
  const byName = (a, b) => String((a.row && a.row.name) || '')
    .localeCompare(String((b.row && b.row.name) || ''), 'zh-Hans-CN');
  positive.sort((a, b) => (b.v - a.v) || byName(a, b));
  negative.sort((a, b) => (a.v - b.v) || byName(a, b));
  const n = Math.max(0, Math.floor(Number(topN)) || 0);
  const top = positive.slice(0, n).map(x => x.row);
  const negatives = negative.map(x => x.row);
  const nUsable = positive.length + negative.length;
  const parts = [];
  if (!list.length) {
    parts.push('衰减表为空');
  } else {
    parts.push(`共 ${list.length} 个因子：按带符号 OOS IC 取前 ${Math.min(n, positive.length)}`);
    if (negatives.length) {
      parts.push(`另有 ${negatives.length} 个方向为负（OOS IC < 0），已单列标红、不参与 Top 排名`);
    }
    if (missing) parts.push(`${missing} 个没有 OOS IC 读数（未测，不当 0 排序）`);
  }
  const title = [
    `按 ic_oos 带符号降序取前 ${n} 行（缺陷 OF：修前按 |ic_oos| 排序，`
      + '方向反掉的因子会被当成最强的排到最前）',
    `母体：${list.length} 个因子 / 有读数 ${nUsable} / 未测 ${missing} / 方向为负 ${negatives.length}`,
  ];
  if (negatives.length) {
    title.push('方向为负：' + negatives.map(r => r && r.name).filter(Boolean).join('、'));
  }
  return {
    rows: top,
    negative_rows: negatives,
    n_total: list.length,
    n_usable: nUsable,
    n_positive: positive.length,
    n_negative: negatives.length,
    n_missing: missing,
    top_n: n,
    caliber: list.length ? 'signed_ic_oos' : 'empty',
    note: parts.join('；'),
    title: title.join('；'),
  };
}

/**
 * 「累积子集曲线的 IC 峰值」那句话（缺陷 OF / §70.271）。
 *
 * 修前组件自己 `valid.reduce((a, b) => (b.blended > a.blended ? b : a))` 取最大，两个病：
 *  1. **丢掉后端刚算好的口径**（§70.270 的 `subset_curve_summary`）：`best_z`、`best_n_days`、
 *     `inference="none_unpaired"`、`flags`、`delta_best_vs_full` 一个都不印 ⇒ 页面上的
 *     「IC 峰值 k=11：0.04857」既没有样本天数也没有分辨力，读者无法判断它是信号还是
 *     12 个点估计里的最大值。
 *  2. **`!= null` 放过 NaN**（JS 里 `NaN != null` 为真）：`blended` 若是 `NaN`，
 *     `b.blended > a.blended` 恒 `false` ⇒ reduce 恒返回首元素 ⇒ 页面印
 *     `k=NaN：blended NaN`。
 *
 * 三态：有后端口径 ⇒ 用后端；只有曲线（早于 §70.270 的 run）⇒ 前端自算但**带星号 +
 * 可见告警 + 标题写明口径不同**；曲线里一个有限 `blended` 都没有 ⇒ 「未测」。
 */
export function subsetPeakText(report) {
  const rep = report || {};
  const curve = Array.isArray(rep.subset_curve) ? rep.subset_curve : [];
  const summary = rep.subset_curve_summary;
  const fmtIc = v => (v === null ? '未测' : v.toFixed(5));
  if (summary && typeof summary === 'object') {
    const bestK = numOrNull(summary.best_k);
    const bestIc = numOrNull(summary.best_ic);
    const nDays = numOrNull(summary.best_n_days);
    const z = numOrNull(summary.best_z);
    const fullIc = numOrNull(summary.full_ic);
    const delta = numOrNull(summary.delta_best_vs_full);
    const flags = Array.isArray(summary.flags) ? summary.flags : [];
    if (bestK === null || bestIc === null) {
      return {
        text: 'IC 峰值未测',
        title: `后端读数：caliber=${summary.caliber ?? '未知'}`
          + (flags.length ? `；flags=${flags.join(',')}` : '')
          + '；这一轮没有任何 k 拿到 IC 读数。',
        warn: false,
      };
    }
    const unpaired = summary.inference === 'none_unpaired';
    const weak = z === null || flags.includes('best_z_below_2');
    const bits = [];
    bits.push(`k=${bestK}：${bestIc.toFixed(5)}`);
    bits.push(nDays === null ? '天数未测' : `${nDays} 天`);
    bits.push(z === null ? 'z 未测' : `z=${z.toFixed(2)}`);
    const title = [
      `后端口径 caliber=${summary.caliber ?? '未知'}`
        + (summary.blend_rule ? `（融合规则 ${summary.blend_rule}）` : ''),
      `全量 k=${summary.full_k ?? '—'}：${fmtIc(fullIc)}`
        + (delta === null ? '' : `，峰值 − 全量 = ${delta >= 0 ? '+' : ''}${delta.toFixed(5)}`),
      unpaired
        ? '未配对检验（inference=none_unpaired）：只能记录，不得据此删因子'
        : '已带配对检验',
      flags.length ? `flags=${flags.join(',')}` : '',
    ].filter(Boolean);
    return {
      text: bits.join(' · ') + (unpaired || weak ? '*' : ''),
      title: title.join('；'),
      warn: unpaired || weak,
    };
  }
  // ── 回落：早于 §70.270 的 run，只有曲线 ──
  const cand = curve
    .map(r => ({ k: numOrNull(r && r.k), ic: numOrNull(r && r.blended) }))
    .filter(x => x.ic !== null);
  if (!cand.length) {
    return {
      text: curve.length ? 'IC 峰值未测（曲线没有 IC 读数）' : '',
      title: curve.length ? '曲线每一行的 blended 都不是有限数（未测 ≠ 0）' : '',
      warn: false,
    };
  }
  cand.sort((a, b) => (b.ic - a.ic) || ((a.k ?? 0) - (b.k ?? 0)));
  const best = cand[0];
  return {
    text: `k=${best.k ?? '—'}：${best.ic.toFixed(5)}*`,
    title: '此 run 早于 §70.270：没有后端口径读数，峰值由前端按 blended 最大值自算'
      + '（跨模型等权 nanmean 融合），与报告 headline（--blend-weight / 分数平滑）不是同一口径，'
      + '且没有天数与 z；只能记录，不得据此删因子。',
    warn: true,
  };
}

export const GAIN_CALIBER_RULE = 'same_horizon';

/**
 * 「多样性增益」这一格（缺陷 OG / §70.272）。
 *
 * 修前组件写 `Math.max(...rows.map(r => r.ic_oos))` 当「最强单因子」，再减去
 * `oos_ic_blended.ic_mean` 当「组合比最强单因子多赚了多少」。三个病：
 *  1. **跨 label 节拍混排**（纪律 352）：`--split-models` 下 `decay_table` 的每一行是
 *     **按它所属频段自己的 label 节拍**算的（`horizon_days=gr.label_days`），而
 *     `oos_ic_blended` 是**融合后统一节拍**（`forward_return_label(panel, label_days)`）
 *     ⇒ 拿 20 日标签的单因子 IC 去减 5 日标签的组合 IC。真实语料（97 份 report、
 *     95 份带衰减表、3435 行）：**21/95 份**是混节拍表，其中 **16/95 份**的 argmax 落在
 *     非本 run 节拍（全部是 20d），差距 **+0.0255 ~ +0.0522**（如
 *     `split_models_ops_20261030_162908` label_days=5，20d 行 +0.1230 vs 5d 行 +0.0708）
 *     ⇒ 增益被系统性地多减掉 2.5~5.2pp；限定同节拍后 **21 份里 12 份符号翻转**、
 *     负占比从 **90.5%（95 份）降到 38.1%**（中位 −0.0136 → +0.0006）。
 *  2. **母体不落**（纪律 351）：「最强」是 N 个点估计里挑出来的最大，N 随 run 从 8 到 51
 *     不等，而页面一个字都不说；单行能拿到几天也一样不说（`n_oos_days` 本语料
 *     **0/3435 行**有，属 §70.261 之后才落的新键）。
 *  3. **缺值被画成「负增益」**：`diversificationGain >= 0 ? 'ic-pos' : 'ic-neg'` 对 `null`
 *     恒为 `false` ⇒ 算不出时印一个空白 + 红色。
 *
 * 本函数是唯一实现：节拍按 `frequency` 对齐本 run 的 `label_days`（无 `frequency` 键 =
 * 非 split run，全部行本来就同节拍）；缺读数不进候选但计入母体；并列按因子名 tie-break
 * （纪律 346）；算不出走第三态（`gain: null` + `text: '未测'`），**不落成 0、也不标红**。
 */
export function diversityGainText(report) {
  const rep = report || {};
  const rows = Array.isArray(rep.decay_table) ? rep.decay_table : [];
  const blended = numOrNull(rep.oos_ic_blended && rep.oos_ic_blended.ic_mean);
  const labelDays = numOrNull(rep.label_days);
  const cand = rows
    .map(r => ({
      name: String((r && r.name) || ''),
      ic: numOrNull(r && r.ic_oos),
      freq: r && typeof r.frequency === 'string' ? r.frequency : null,
      nDays: numOrNull(r && r.n_oos_days),
    }))
    .filter(x => x.ic !== null);
  const empty = {
    blended, best: null, bestName: '', gain: null, text: '', note: '',
    title: '', warn: false, caliber: GAIN_CALIBER_RULE, n_candidates: 0,
    n_days: null, n_rows: rows.length, n_usable: cand.length, n_dropped: 0,
  };
  if (!cand.length) {
    return {
      ...empty,
      text: rows.length ? '未测' : '',
      caliber: 'no_reading',
      title: rows.length
        ? `衰减表 ${rows.length} 行没有一行的 ic_oos 是有限数（未测 ≠ 0，纪律 307）`
        : '这份 report 没有衰减表，最强单因子无从比较',
    };
  }
  const withFreq = cand.filter(x => x.freq !== null);
  let pool = cand;
  let sameKey = null;
  let dropped = 0;
  let caliber = 'single_horizon';
  if (withFreq.length) {
    if (labelDays === null || !Number.isInteger(labelDays)) {
      return {
        ...empty,
        caliber: 'unknown_horizon',
        text: '未测',
        warn: true,
        title: `衰减表按频段分节拍（${[...new Set(withFreq.map(x => x.freq))].join('/')}），`
          + `但这份 report 没有可用的整数 label_days ⇒ 无法判断哪一档与组合同节拍，不给读数`,
      };
    }
    sameKey = `${labelDays}d`;
    pool = cand.filter(x => x.freq === sameKey);
    dropped = cand.length - pool.length;
    caliber = pool.length ? GAIN_CALIBER_RULE : 'no_same_horizon';
    if (!pool.length) {
      const bands = {};
      for (const x of cand) bands[x.freq] = (bands[x.freq] || 0) + 1;
      return {
        ...empty,
        caliber: 'no_same_horizon',
        n_dropped: dropped,
        text: '未测',
        warn: true,
        title: `衰减表 ${cand.length} 行分属 ${Object.keys(bands).join('/')} 三档节拍，`
          + `没有一行与组合的 ${sameKey} 同节拍 ⇒ 「最强单因子」不成立，不给读数`,
      };
    }
  }
  pool.sort((a, b) => (b.ic - a.ic) || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  const best = pool[0];
  const gain = blended === null ? null : blended - best.ic;
  const tail = [];
  if (dropped) {
    const bands = {};
    for (const x of cand) if (x.freq !== sameKey) bands[x.freq] = (bands[x.freq] || 0) + 1;
    tail.push(`已排除 ${dropped} 条异节拍读数（${Object.keys(bands).map(k => `${k}×${bands[k]}`).join('/')}）`);
  }
  const note = `；${pool.length} 个${sameKey ? `同节拍 ${sameKey} ` : ''}候选中的最大者`
    + (best.nDays === null ? '；该行天数未测' : `；该行 ${best.nDays} 天`)
    + (tail.length ? `；${tail.join('；')}` : '');
  const title = [
    sameKey
      ? `口径 ${GAIN_CALIBER_RULE}：只比 ${sameKey} 节拍的单因子（融合口径 = 统一节拍 ${sameKey}）`
      : '口径 ' + caliber + '：这份 report 的衰减表没有 frequency 键（非 --split-models），'
        + '全部行与本 run 同一节拍',
    `母体 ${pool.length} 个候选（衰减表 ${rows.length} 行，其中 ${cand.length} 行有 ic_oos 读数）`,
    best.nDays === null
      ? '该行 OOS 天数未落盘（§70.261 之前的老 run），分辨力不可判'
      : `该行 OOS 有效 ${best.nDays} 天`,
    best.name ? `最大者：${best.name}` : '',
    '「最强单因子」是 N 个点估计里挑出来的最大，期望随 N 上升 ⇒ 这个差值是带母体的读数，不是无偏的 alpha 份额',
  ].filter(Boolean);
  return {
    blended,
    best: best.ic,
    bestName: best.name,
    gain,
    text: gain === null ? '未测' : `${gain >= 0 ? '+' : ''}${gain.toFixed(4)}`,
    note,
    title: title.join('；'),
    warn: gain === null || dropped > 0,
    caliber,
    n_candidates: pool.length,
    n_days: best.nDays,
    n_rows: rows.length,
    n_usable: cand.length,
    n_dropped: dropped,
  };
}

export const COMPOSITE_LIB_CALIBER_RULE = 'same_horizon';

/**
 * 持有周期那一格的**唯一判据**（缺陷 OH §70.273 / OI §70.274 共用）。
 *
 * 两个页面读的是同一个概念：`label_days` 决定「这个 IC 是按几日标签算的」，也就是两个 IC
 * 能不能同列比大小。三态：读得出且是正整数 ⇒ 印 `20d`；读不出（缺键 / `null` / 非数值 /
 * `NaN` / `inf` / 0 / 负数）⇒ 印 `周期未知` 且带告警，**不回落 5 日、不印 0**
 * （纪律 307/349）。文案由调用方给，判据只写这一份（纪律 309/350）。
 *
 * @param {*} raw `label_days` 原值
 * @param {{unknown: string, known: (h: number) => string}} spec 两种状态的标题文案
 * @returns {{ text: string, horizon: number|null, title: string, warn: boolean }}
 */
function horizonCell(raw, spec) {
  // `Number(true) === 1` ⇒ 布尔必须先挡掉，否则 `label_days: true` 会被读成「1 日」
  // （Python 侧 `horizon_token` 同样把 bool 判成未知，两侧口径必须一致）。
  const horizon = typeof raw === 'boolean' ? null : numOrNull(raw);
  if (horizon === null || !Number.isInteger(horizon) || horizon <= 0) {
    return { text: '周期未知', horizon: null, warn: true, title: spec.unknown };
  }
  return { text: `${horizon}d`, horizon, warn: false, title: spec.known(horizon) };
}

/**
 * 「组合因子库」那一列的 OOS IC（缺陷 OH / §70.273）。
 *
 * 修前 `MlPanel.vue` 的库表把 `c.oos_ic` 直接印在 `OOS IC` 一列里，而这一列里躺着**不同
 * 预测周期的读数**：`oos_ic_blended.ic_mean` 的标签由 `--label-days` 决定，5 日与 20 日不是
 * 同一把尺子（§70.272 实测同一批因子差 0.0255~0.0522）。真实库（17 条）里恰好
 * **1 条 `label_days=20`（IC 0.0887，全库最高）** 与 16 条 5 日条目（最高 0.08485）并排
 * ⇒ 看上去「库里最好的组合是那条 0.0887」，而它预测的是 20 日前向收益。
 *
 * 本函数是唯一实现：周期读得出就印 `持有 5d`，读不出印 `周期未知` 且带告警（第三态，
 * 不是「5 日」也不是 0，纪律 307/349）；IC 本身仍用调用方的 `fmtNum` 印，避免第二份格式化。
 *
 * @returns {{ text: string, horizon: number|null, title: string, warn: boolean }}
 */
export function compositeIcText(row) {
  const r = row || {};
  const raw = r.label_days !== undefined && r.label_days !== null
    ? r.label_days
    : (r.caliber && r.caliber.label_days);
  const ic = numOrNull(r.oos_ic);
  const smooth = numOrNull(r.caliber && r.caliber.score_smooth);
  const cell = horizonCell(raw, {
    unknown: '这条入库记录没有可用的持有周期读数（`label_days`）'
      + '⇒ 这个 OOS IC 与别的条目可能不是同一把尺子，不能并排比大小'
      + '（存量条目的 `metrics_json` 里没有口径块；口径键写于 §70.273 之后）'
      + (ic === null ? '；该条目本身也没有 OOS IC 读数（未测 ≠ 0）' : ''),
    known: h => `持有 ${h} 日标签上的 OOS 混合池化 IC 均值`
      + (ic === null ? '（该条目没有 IC 读数，未测 ≠ 0）' : '')
      + '；与不同 `label_days` 的条目不可比（融合窗口重叠度与横截面分散度都不同，'
      + `口径 ${COMPOSITE_LIB_CALIBER_RULE}）`
      + (smooth !== null && smooth !== h ? `；分数平滑窗口 ${smooth} 日` : ''),
  });
  return cell;
}

export const TRAIN_HORIZON_RULE = 'same_horizon';

/**
 * 「训练历史」那一格的持有周期（缺陷 OI / §70.274）。
 *
 * `MlOpsPanel.vue` 的训练历史表把每次训练的 `oos_ic_mean` / `oos_ic_ir` 平铺在一列，而
 * `--label-days` 是逐 run 的入参：真实语料（`stacking/` 97 份 report）里 90 份是 5 日、
 * 4 份 20 日、各 1 份 1/3/10 日。页面修前连一列周期都没有，`MlPanel.vue` 的
 * `paramSummary` 更直接 `t.label_days ?? 5` ⇒ 老 run 读不出时**印成「持有5d」**（把
 * 「不知道」伪装成已知，纪律 212）。判据只在 `horizonCell` 写一次，本函数只给文案。
 *
 * @returns {{ text: string, horizon: number|null, title: string, warn: boolean }}
 */
export function trainHorizonText(row) {
  const r = row || {};
  const raw = r.label_days !== undefined && r.label_days !== null
    ? r.label_days
    : r.oos_ic_label_days;
  const ic = numOrNull(r.oos_ic_mean);
  return horizonCell(raw, {
    unknown: '这条训练没有可用的持有周期读数（`report.args.label_days` 与顶层 '
      + '`label_days` 都读不出）⇒ 它的 OOS IC 与别的行可能不是同一把尺子，不能并排比大小'
      + '。不回落 5 日：脚本默认值不等于这条老 run 当年的入参（§70.264 之前不落 args）'
      + (ic === null ? '；该行也没有 OOS IC 读数（未测 ≠ 0）' : ''),
    known: h => `这条训练的 OOS IC / ICIR 按 ${h} 日前向标签计算`
      + (ic === null ? '（该行没有 IC 读数，未测 ≠ 0）' : '')
      + `；与不同 label_days 的行不可同列比大小（口径 ${TRAIN_HORIZON_RULE}）`,
  });
}

/**
 * 训练历史表的「混口径」提示（纪律 357：凡「挑出最好的那个」的读数，页面必须同屏给出
 * 母体与口径）。全表同一口径时返回空串，由调用方决定不渲染。
 *
 * @returns {{ text: string, warn: boolean, horizons: number[], n_unknown: number, n_rows: number }}
 */
export function trainHorizonMixNote(rows) {
  const list = Array.isArray(rows) ? rows : [];
  const seen = new Set();
  let unknown = 0;
  for (const r of list) {
    const cell = trainHorizonText(r);
    if (cell.horizon === null) unknown += 1;
    else seen.add(cell.horizon);
  }
  const horizons = [...seen].sort((a, b) => a - b);
  if (horizons.length === 0 && unknown === 0) {
    return { text: '', warn: false, horizons, n_unknown: 0, n_rows: list.length };
  }
  if (horizons.length === 0) {
    // 全表都读不出周期：不是「一种口径」，是「一处口径都没有」。
    return {
      text: `表内 ${list.length} 行的持有周期全部读不出`
        + ` ⇒ OOS IC / ICIR 无法横向比较（口径 ${TRAIN_HORIZON_RULE}）`,
      warn: true,
      horizons,
      n_unknown: unknown,
      n_rows: list.length,
    };
  }
  if (horizons.length === 1 && unknown === 0) {
    return { text: '', warn: false, horizons, n_unknown: 0, n_rows: list.length };
  }
  const names = horizons.map(h => `${h}d`);
  if (unknown > 0) names.push(`未知×${unknown}`);
  return {
    text: `表内混有 ${horizons.length + (unknown > 0 ? 1 : 0)} 种持有周期（${names.join(' / ')}）`
      + ` ⇒ OOS IC / ICIR 不可同列比大小（口径 ${TRAIN_HORIZON_RULE}）`,
    warn: true,
    horizons,
    n_unknown: unknown,
    n_rows: list.length,
  };
}

/**
 * 「Gate」那一格的三态（缺陷 OI 的次生病 / §70.274）。
 *
 * 两个面板修前都是 `t.gate_passed ? '通过' : '未过'`：门**根本没跑**（`report["gate"]` 缺失，
 * 真实语料 97 份里 2 份）印成「未过」，把「没测」读成「没通过」（纪律 307/349）。
 * 唯一实现，两处都搬这一份。
 *
 * 读法是两级：训练行由后端摊平成 `gate_passed`；report 详情里门在 `gate.passed`
 * 嵌一层（`MlPanel` 的 headline 卡读的就是它，缺陷 OO / §70.279 之前那一处漏改）。
 *
 * @returns {{ text: string, state: 'passed'|'failed'|'missing', title: string, warn: boolean }}
 */
export function gateCell(row) {
  const r = row || {};
  const nested = (r.gate && typeof r.gate === 'object') ? r.gate.passed : undefined;
  const raw = r.gate_passed !== undefined ? r.gate_passed : nested;
  if (raw === true || raw === false) {
    return raw
      ? { text: '通过', state: 'passed', warn: false, title: '样本外门禁已跑，通过' }
      : { text: '未过', state: 'failed', warn: false, title: '样本外门禁已跑，未通过' };
  }
  return {
    text: '未测',
    state: 'missing',
    warn: true,
    title: '这条训练没有门禁读数（`report["gate"]` 缺失或没有 `passed` 键）'
      + '⇒ 是「没跑过门禁」，不是「没通过」（未测 ≠ 未过）',
  };
}

/**
 * 「折数」那一格：**有效折数**才是 OOS IC 的样本量（缺陷 OO / §70.279）。
 *
 * 修前页面直接印 `report["folds"]`，那是**切出来的折数**——`walk_forward_splits` 在数据
 * 右端会切出退化折（OOS 只有 1 个交易日、标签未成熟、`skipped` 不出任何预测）。真实语料
 * 97 份 report 里 **38 份**的切出折数高于有效折数（30 份是 2→1），而 `min_folds>=2`
 * 这条准入线要剔除的**正是**这一档（§50.3：folds=1 的折级 IC 中位 −0.0310、1/8 为正）。
 *
 * 判据与 `alphaagent/core/fold_counts.py` 同源，后端随详情下发 `fold_counts`；
 * 本函数只搬运 + 排版，`effective` 缺席一律印「未测」而不是回落成切出折数。
 *
 * @param {{fold_counts?: object}} row report 详情（带 `fold_counts`）
 * @returns {{ text: string, effective: number|null, generated: number|null,
 *             source: string, warn: boolean, title: string }}
 */
export function foldCountsText(row) {
  const r = row || {};
  const c = (r.fold_counts && typeof r.fold_counts === 'object') ? r.fold_counts : {};
  const eff = numOrNull(c.effective);
  const fromLegacy = c.generated === undefined || c.generated === null;
  const gen = fromLegacy ? numOrNull(r.n_folds) : numOrNull(c.generated);
  const source = c.source ? String(c.source) : (gen === null ? 'none' : 'generated');
  const srcNote = source === 'effective'
    ? '训练时数出来并落盘的 `folds_effective`'
    : (source === 'derived'
      ? '由盘上的逐折条目（`skipped` / `n_oos`）事后反推，判据与训练侧同源'
      : (fromLegacy && gen !== null
        ? '只有旧字段 `n_folds`（切出折数），**有效折数未知**'
        : (source === 'generated' ? '只有切出折数，**有效折数未知**' : '连切出折数都读不出')));
  const why = c.note === 'derived_mismatch_generated'
    ? '（逐折条目数与 `report["folds"]` 对不上 ⇒ 反推被拒，宁可印未测）'
    : '';
  const tail = `${srcNote}${why}`;
  if (eff === null) {
    return {
      text: gen === null ? '折数未测' : `${gen} 折（有效未测）`,
      effective: null,
      generated: gen,
      source,
      warn: true,
      title: `有效折数读不出：${tail}。有效折数才是 OOS IC 的样本量；`
        + '切出折数含不出任何 OOS 预测的退化折（未测 ≠ 0）',
    };
  }
  const over = gen !== null && gen > eff;
  return {
    text: over ? `有效 ${eff} 折（切出 ${gen}）` : `有效 ${eff} 折`,
    effective: eff,
    generated: gen,
    source,
    warn: over,
    title: over
      ? `有效折数 ${eff} < 切出折数 ${gen}：差额是退化折（OOS 只有 1 个交易日或标签未成熟，`
        + '没有任何 OOS 预测）。OOS IC 的样本量是有效折数；准入门槛 `min_folds>=2` '
        + `要剔除的正是「切出 2 折、实际 1 折」这一档。来源：${tail}`
      : `有效折数 ${eff}（切出 ${gen === null ? '未知' : gen}）。来源：${tail}`,
  };
}

/**
 * headline 卡「特征 · 折数」：**两个计数，不是一个比值**（缺陷 OO / §70.279）。
 *
 * 修前是 `(feature_names||[]).length / folds` —— 分母是切出折数，且用 `/` 把两个不同
 * 母体的数拼成比值形状（12 个特征除以 2 折没有含义）。现在分开写，折数走
 * `foldCountsText` 的三态。
 *
 * @param {{feature_names?: string[], fold_counts?: object}} report
 * @returns {{ text: string, nFeatures: number|null, fold: object, warn: boolean, title: string }}
 */
export function featureFoldText(report) {
  const r = report || {};
  const names = Array.isArray(r.feature_names) ? r.feature_names : null;
  const nf = names === null ? null : names.length;
  const fold = foldCountsText(r);
  const fText = nf === null ? '特征数未测' : `${nf} 特征`;
  return {
    text: `${fText} · ${fold.text}`,
    nFeatures: nf,
    fold,
    warn: fold.warn,
    title: `${nf === null ? '没有 `feature_names`' : `入选特征 ${nf} 个`}；`
      + `折数：${fold.title}`,
  };
}


/**
 * 「OOS IC 有多显著」那一格（缺陷 ON / §70.278）。
 *
 * 修前两个面板只把 `oos_ic_mean` / `oos_ic_ir` 平铺在列里，把后端已经算好的重叠感知
 * `z` 整块丢掉 ⇒ 读者唯一能自己算的显著性量是 `ic_ir·√n_days`，而那正是**被作废的
 * iid 尺子**（`label_days>1` 时日 IC 强自相关，实测 `z_iid/z_hac` 在 1/3/10/20 日
 * 分别是 1.10 / 1.49 / 2.57 / 3.75 倍，过不过 2 这条线会翻转）。
 *
 * 唯一实现：判据只在后端（`backend/ic_significance_view.py`）产一次，本函数只搬运 +
 * 排版，四态一一对应 `verdict`：
 *   `significant` → `z +5.96`（有 HAC z 且在噪声外）
 *   `judged_flat` → `z +1.60 判不动`
 *   `iid_only`    → `iid z 7.60*`（**不判读**：重叠未校正，`*` + 告警）
 *   `unmeasured`  → `未测`（未测 ≠ 0 也 ≠ 不显著）
 *
 * @param {{oos_ic_sig?: object}} row 训练行 / 库条目 / report 详情（都带 `oos_ic_sig`）
 * @returns {{ text: string, verdict: string, judged: boolean, warn: boolean, title: string }}
 */
export function icSignificanceText(row) {
  const r = row || {};
  const s = (r.oos_ic_sig && typeof r.oos_ic_sig === 'object') ? r.oos_ic_sig : {};
  const z = numOrNull(s.z);
  const zIid = numOrNull(s.z_iid);
  const nDays = numOrNull(s.n_days);
  const vif = numOrNull(s.variance_inflation);
  const nEff = numOrNull(s.n_eff_overlap);
  const lags = numOrNull(s.z_lags);
  const method = s.z_method ? String(s.z_method) : (z === null ? null : 'hac');
  const nText = nDays === null ? '天数未知' : `${nDays} 天`;
  const vifText = vif === null ? '' : `、方差膨胀 ${vif.toFixed(2)}×`;
  const base = `${nText}${vifText}`;
  if (z !== null) {
    const judged = Math.abs(z) >= 2;
    const head = `z ${z >= 0 ? '+' : ''}${z.toFixed(2)}`;
    return {
      text: judged ? head : `${head} 判不动`,
      verdict: s.verdict || (judged ? 'significant' : 'judged_flat'),
      judged,
      warn: !judged,
      title: `重叠感知（HAC/Bartlett${method ? `，${method}` : ''}`
        + `${lags === null ? '' : `，lags=${lags}`}）显著性：${head}`
        + (nEff === null ? '' : `，有效样本 ≈${nEff.toFixed(1)} 天`)
        + `；${base}`
        + '。判读只认这个数，不认 `ICIR × √天数`（后者是 iid 假设，'
        + '`label_days>1` 时系统性偏大）',
    };
  }
  if (zIid !== null) {
    return {
      text: `iid z ${zIid >= 0 ? '+' : ''}${zIid.toFixed(2)}*`,
      verdict: 'iid_only',
      judged: false,
      warn: true,
      title: `这条记录没有重叠感知的 z（§70.244 之前落的盘）⇒ 只能给出内部一致假设下的`
        + ` z = ICIR × √天数 = ${zIid.toFixed(2)}（${nText}）`
        + (s.z_iid_derived ? '，由 `ic_ir·√n_days` 反解' : '')
        + '。**这不是可判读的显著性**：日 IC 序列在 `label_days>1` 时强自相关，'
        + '同一语料实测真实 HAC z 只有它的 1/1.1 ~ 1/3.8，过不过 2 会翻转'
        + '（标记 `*`，不参与「显著 / 不显著」的任何判断）',
    };
  }
  return {
    text: '未测',
    verdict: 'unmeasured',
    judged: false,
    warn: true,
    title: '这条记录连 `ic_ir` / `n_days` 都没有 ⇒ 显著性**未测**'
      + '（未测 ≠ 不显著，也 ≠ 0；纪律 348）',
  };
}

/**
 * 「最新名单」头部那句话：一手合计 + **分母**（缺陷 OL / §70.276）。
 *
 * 修前后端是 `fillna(0).sum()`，页面上 `{{ fmt(total_lot_amount) }} 元` 于是把
 * 「10 只全都没有收盘价」印成「一手合计 0 元」（缺价 ≠ 免费），部分缺价时则静默少算。
 * 现在唯一实现读三样：合计、有价只数、总数；一只都没价 ⇒ 印「未测」而不是 0。
 *
 * @returns {{ text: string, state: 'full'|'partial'|'none', warn: boolean, title: string }}
 */
export function watchlistLotText(w) {
  const o = w || {};
  const total = o.total_lot_amount;
  const priced = o.lot_amount_priced;
  const n = Array.isArray(o.items) ? o.items.length : null;
  const priceDate = o.price_date || null;
  const dateNote = priceDate && o.score_date && priceDate !== o.score_date
    ? `价格取 ${priceDate}`
    : '价格与分数同日';
  if (typeof total !== 'number' || !Number.isFinite(total)) {
    return {
      text: '一手合计 未测',
      state: 'none',
      warn: true,
      title: '一只都没有可用的收盘价 ⇒ 既算不出合计，也不知道要多少钱'
        + '（缺价 ≠ 0 元，修前这里印的是「0 元」）',
    };
  }
  const money = total.toLocaleString('zh-CN', { maximumFractionDigits: 0 });
  if (typeof priced === 'number' && typeof n === 'number' && priced < n) {
    return {
      text: `一手合计 ${money} 元（只含 ${priced}/${n} 只有价的）`,
      state: 'partial',
      warn: true,
      title: `${n - priced} 只没有收盘价，它们的一手金额没有计入合计`
        + ` ⇒ 真实总额比这个数大；${dateNote}`,
    };
  }
  return {
    text: `一手合计 ${money} 元`,
    state: 'full',
    warn: false,
    title: `${typeof n === 'number' ? n : '?'} 只全部有价；${dateNote}`,
  };
}

/**
 * 「≤预算元/手」那一格的三态（缺陷 OL 的第三病 / §70.276）。
 *
 * 修前 `it.affordable_700 ? '✓' : '✗'`：后端把 NaN 价算成 `False`，页面于是把
 * 「不知道价」印成「买不起一手」。三态：`true` ✓ / `false` ✗ / `null` 未测（不标红）。
 *
 * @returns {{ text: string, state: 'ok'|'bad'|'unknown', cls: string, title: string }}
 */
export function affordableLotCell(it, budget) {
  const v = (it || {}).affordable_lot;
  const b = typeof budget === 'number' ? budget : null;
  if (v === true) {
    return {
      text: '✓', state: 'ok', cls: 'badge ok',
      title: b === null ? '一手金额不超过预算' : `一手金额 ≤ ${b} 元`,
    };
  }
  if (v === false) {
    return {
      text: '✗', state: 'bad', cls: 'badge bad',
      title: b === null ? '一手金额超过预算' : `一手金额 > ${b} 元`,
    };
  }
  return {
    text: '未测', state: 'unknown', cls: 'badge warn',
    title: '这只没有收盘价 ⇒ 是「不知道一手多少钱」，不是「买不起」',
  };
}

/**
 * 「低价过滤」那一格的三态（缺陷 OM / §70.277）。
 *
 * 修前组件里自算：`filter_low_price === true` → 已启用、`=== false` → 未启用、其余「未知」，
 * 阈值 `≤10 元` 与「全部 ≤10 元」两处文案都写死在模板里，覆盖率缺失还会印成 `0.0%`
 * （`(coverage ?? 0) * 100`）。
 *
 * 现在判据只在这里写一次，阈值/价格日/有价只数全部来自后端下发：
 * - `filter_low_price === true`  ⇒ 有价子集**全部** ≤ 上界（低价池生效）
 * - `filter_low_price === false` ⇒ 存在 >上界 的票，并给出「几只 / 几只」的分母
 * - `filter_low_price === null`  ⇒ 未测（价格取不到 / 覆盖率不足 / 上界读不出），
 *   **不许**用裸 `—` 混过去，也不许把有价子集读数当成结论（纪律 366）。
 *
 * @returns {{ text: string, state: 'ok'|'bad'|'unknown', cls: string, note: string, title: string }}
 */
export function lowPriceFilterText(score) {
  const s = score || {};
  const ceil = typeof s.filter_low_price_threshold === 'number'
    && Number.isFinite(s.filter_low_price_threshold)
    ? s.filter_low_price_threshold : null;
  const limit = ceil === null ? '上界' : `≤${ceil} 元`;
  const ceilText = ceil === null ? '上界' : `${ceil} 元`;
  const nPriced = typeof s.latest_day_priced === 'number' ? s.latest_day_priced : null;
  const nAll = typeof s.latest_day_codes === 'number' ? s.latest_day_codes : null;
  const share = typeof s.filter_low_price_share === 'number'
    && Number.isFinite(s.filter_low_price_share) ? s.filter_low_price_share : null;
  const cov = typeof s.filter_low_price_coverage === 'number'
    && Number.isFinite(s.filter_low_price_coverage) ? s.filter_low_price_coverage : null;
  const priceDate = s.filter_price_date || null;
  const dateNote = s.filter_price_note || (priceDate ? `价格取 ${priceDate}` : '价格日期未知');
  const basis = nPriced === null
    ? ''
    : `（有价 ${nPriced}${nAll === null ? '' : `/${nAll}`} 只${cov === null ? '' : `，覆盖 ${(cov * 100).toFixed(1)}%`}）`;

  if (s.filter_low_price === true) {
    return {
      text: '已启用', state: 'ok', cls: 'badge ok',
      note: basis,
      title: `最新日有价子集全部 ${limit}（低价池生效）；${dateNote}`,
    };
  }
  if (s.filter_low_price === false) {
    const above = nPriced !== null && share !== null
      ? Math.round(nPriced * (1 - share)) : null;
    const ratio = above !== null && nPriced
      ? `（${above}/${nPriced} 只 >${ceilText}）` : '';
    return {
      text: `未启用${ratio}`, state: 'bad', cls: 'badge bad',
      note: basis,
      title: `存在高于 ${ceilText} 的票 ⇒ 低价池没有把这个池子完全过滤；`
        + `${share === null ? '' : `≤上界的占有价子集 ${(share * 100).toFixed(1)}%；`}${dateNote}`,
    };
  }
  const why = s.filter_check_error || s.filter_price_note
    || '价格取不到或上界读不出 ⇒ 不下结论';
  return {
    text: '未测', state: 'unknown', cls: 'badge warn',
    note: `${why}`,
    title: `不知道低价过滤是否生效（缺价 ≠ 没过滤）；${dateNote}`,
  };
}

export function sortCompare(x, y, dir) {
  const nx = numOrNull(x), ny = numOrNull(y);
  if (nx !== null && ny !== null) return (nx - ny) * dir;
  if (x == null && y == null) return 0;
  if (x == null) return 1;
  if (y == null) return -1;
  return String(x).localeCompare(String(y), 'zh-Hans-CN') * dir;
}
