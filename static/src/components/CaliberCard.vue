<template>
  <div class="card caliber-card">
    <h3>口径画像<span class="muted">　{{ headline }}</span></h3>
    <p class="muted">{{ intro }}</p>

    <!-- 未知形状：只渲染能认的字段，不猜键名（缺陷 KD / §70.179） -->
    <template v-if="!known">
      <p class="warn">口径画像形状是 <code>{{ schema || '（缺 schema）' }}</code>，本页只认 <code>caliber/v1</code>；
        下面只显示腿与支路，其余字段请以接口返回为准，不要按本页猜键名。</p>
    </template>

    <template v-else>
      <div class="cal-row">
        <span class="cal-k">池</span>
        <span class="cal-v">{{ cal.universe || '—' }}</span>
        <span class="cal-k">腿</span>
        <span class="cal-v">{{ cal.leg_label || cal.leg || '—' }}<span v-if="cal.leg && cal.leg_label" class="muted">（{{ cal.leg }}）</span></span>
      </div>
      <div class="cal-row">
        <span class="cal-k">支路</span>
        <span class="cal-v">{{ branchText }}</span>
        <span class="cal-k">请求可表达规则</span>
        <span class="cal-v">{{ cal.n_rules ?? '—' }} 项<span class="muted">（显式 {{ cal.n_explicit ?? '—' }} 项）</span></span>
      </div>

      <div v-if="forcedRows.length" class="cal-block">
        <h4 class="muted">本腿改写了这些旋钮（请求值 ≠ 实际值）</h4>
        <div class="table-wrap"><table>
          <tr><th>旋钮</th><th>请求</th><th>实际生效</th><th>原因</th></tr>
          <tr v-for="f in forcedRows" :key="'f' + f.name">
            <td class="mono">{{ f.name }}</td>
            <td>{{ f.requestedText }}</td>
            <td>{{ f.appliedText }}</td>
            <td class="cal-reason">{{ f.reason }}</td>
          </tr>
        </table></div>
      </div>

      <div v-if="unsupportedRows.length" class="cal-block">
        <h4 class="muted">这些旋钮本腿做不到（请求里给了也不会生效）</h4>
        <div class="table-wrap"><table>
          <tr><th>旋钮</th><th>说明</th></tr>
          <tr v-for="u in unsupportedRows" :key="'u' + u.name">
            <td class="mono">{{ u.name }}</td>
            <td class="cal-reason">{{ u.reason }}</td>
          </tr>
        </table></div>
      </div>

      <p v-if="!forcedRows.length && !unsupportedRows.length" class="muted">
        本腿没有改写任何旋钮，也没有做不到的旋钮 —— 请求怎么写就怎么跑。
      </p>

      <details v-if="ruleRows.length" class="cal-details">
        <summary>逐项生效值（{{ ruleRows.length }} 项，默认值也列出来）</summary>
        <div class="table-wrap"><table>
          <tr><th>旋钮</th><th>生效值</th><th>来源</th></tr>
          <tr v-for="r in ruleRows" :key="'r' + r.name">
            <td class="mono">{{ r.name }}</td>
            <td>{{ r.valueText }}</td>
            <td>
              <span v-if="!r.delivered" class="warn">未传给引擎（本腿做不到，见上表）</span>
              <template v-else>
                已传给引擎<span class="muted"> · {{ r.explicit ? '请求显式设置' : '吃模型默认' }}</span>
              </template>
            </td>
          </tr>
        </table></div>
      </details>

      <p class="muted cal-foot">
        未随本腿交付：{{ notDeliveredText }}；
        引擎有但本请求模型表达不了：{{ engineOnlyText }}。
      </p>
    </template>
  </div>
</template>

<script>
/**
 * 口径画像渲染器（缺陷 KD / §70.179）。
 *
 * 后端四个读入口（/backtest、/backtest/compare、/backtest/quantstats、
 * /backtest/attribution）自 §70.175–§70.178 起都随读数返回同一个形状（caliber/v1），
 * 修复前页面一个字都不显示 —— 用户只能看到净值，看不到「这套净值由哪套规则产生」，
 * 于是把「ETF 腿关掉了 ST 剔除」「基金腿做不到 max_swaps」这类事实全读完都发现不了。
 *
 * 一个渲染器覆盖全部入口（纪律 104）：形状变了只改这里；`schema` 不认识时
 * 只渲染腿/支路并显式告警，绝不按已知键名硬猜（纪律 176）。
 */
const KNOWN_SCHEMA = 'caliber/v1'
const BRANCH_TEXT = {
  cash: '现金账本支路（逐笔撮合）',
  vector: '权重向量支路（无整手/无最低佣金/无成交额占比）',
}

function text(v) {
  if (v === null || v === undefined) return '—'
  if (typeof v === 'boolean') return v ? '开' : '关'
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return String(v)
    if (Number.isInteger(v)) return String(v)
    return String(Number(v.toFixed(6)))
  }
  if (typeof v === 'object') return JSON.stringify(v)
  return String(v)
}

export default {
  name: 'CaliberCard',
  props: {
    caliber: { type: Object, default: null },
  },
  computed: {
    cal() { return this.caliber || {} },
    schema() { return this.cal.schema || '' },
    known() { return this.schema === KNOWN_SCHEMA },
    headline() {
      if (!this.cal.leg_label && !this.cal.leg) return ''
      const parts = [this.cal.leg_label || this.cal.leg]
      if (this.cal.branch) parts.push(BRANCH_TEXT[this.cal.branch] || this.cal.branch)
      return '· ' + parts.join(' · ')
    },
    intro() {
      return '这一页的净值与指标由下列规则产生：本腿改写了什么、哪些旋钮本腿做不到、'
        + '每一项拿到的生效值。默认值也算「生效值」，别把「没改」读成「没开」。'
    },
    branchText() {
      if (!this.cal.branch) return '—'
      return BRANCH_TEXT[this.cal.branch] || this.cal.branch
    },
    forcedRows() {
      const f = this.cal.forced || {}
      return Object.keys(f).sort().map(name => {
        const it = f[name] || {}
        return {
          name,
          requestedText: text(it.requested),
          appliedText: text(it.applied),
          reason: it.reason || '本腿改写了该旋钮（未给原因）',
        }
      })
    },
    unsupportedRows() {
      const u = this.cal.unsupported || {}
      return Object.keys(u).sort().map(name => ({ name, reason: text(u[name]) }))
    },
    ruleRows() {
      const r = this.cal.rules || {}
      return Object.keys(r).sort().map(name => {
        const it = r[name] || {}
        return {
          name,
          valueText: text(it.value),
          explicit: !!it.explicit,
          delivered: it.delivered !== false,
        }
      })
    },
    notDeliveredText() {
      const list = this.cal.not_delivered || []
      return list.length ? `${list.length} 项（${list.join('、')}）` : '0 项'
    },
    engineOnlyText() {
      const only = this.cal.engine_only || {}
      const n = Object.keys(only).length
      return n ? `${n} 项` : '0 项'
    },
  },
}
</script>

<style scoped>
.caliber-card { font-size: 13px; }
.cal-row { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; margin-bottom: 6px; }
.cal-k { color: var(--muted); font-size: 12px; min-width: 96px; }
.cal-v { font-variant-numeric: tabular-nums; }
.cal-block { margin-top: 12px; }
.cal-block h4 { margin: 0 0 6px; font-size: 12px; font-weight: 600; }
.cal-reason { white-space: normal; line-height: 1.55; color: var(--text); }
.cal-details { margin-top: 12px; border: 1px solid var(--line); border-radius: 9px; padding: 8px 10px; }
.cal-details summary { cursor: pointer; font-size: 12px; color: var(--muted); user-select: none; }
.cal-details table { margin-top: 8px; }
.cal-foot { margin-top: 12px; line-height: 1.6; }
</style>
