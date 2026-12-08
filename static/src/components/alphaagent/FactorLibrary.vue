<template>
  <div class="lib-panel">
    <div class="lib-head">
      <div class="lib-tabs">
        <button :class="{active: lib.library==='production'}" @click="switchLibrary('production')">正式因子库</button>
        <button :class="{active: lib.library==='candidate'}" @click="switchLibrary('candidate')">候选因子库</button>
        <button :class="{active: lib.library==='removed'}" @click="switchLibrary('removed')">已删除因子库</button>
      </div>
      <div class="lib-cat-tabs" v-if="false" hidden>
        <!-- 统一大库（2026-09-03）：模式页签退役——两模式共享同一物理库，类别过滤由 facet 筛选取代 -->
        <button v-for="m in agent.researchModes" :key="m.value"
                :class="{active: lib.category===m.value}"
                @click="switchCategory(m.value)">{{ m.label }}</button>
      </div>
      <div class="lib-cat-tabs" title="按数据面筛选（后端 facets 标签）">
        <button :class="{active: !lib.facet}" @click="switchFacet('')">全部</button>
        <button v-for="f in agent.focusFacetOptions" :key="f.key"
                :class="{active: lib.facet===f.key}"
                @click="switchFacet(f.key)">{{ f.label }}</button>
        <button :class="{active: lib.facet==='融合'}" @click="switchFacet('融合')">融合</button>
      </div>
      <span class="lib-count" v-if="lib.data">{{ lib.data.n_factors || 0 }} 个因子</span>
      <button class="lib-export-json" @click="exportAllJSON" :disabled="!lib.data?.factors?.length"
              :title="'导出当前' + libTitle + '全部 ' + (lib.data?.n_factors || 0) + ' 个因子的 registry 和结果到 JSON'">
        导出{{ libTitle }}JSON
      </button>
      <button class="lib-refresh" @click="loadFactors">刷新</button>
    </div>
    <div v-if="lib.error" class="lib-error">{{ lib.error }}</div>
    <div v-if="lib.loading" class="lib-loading">加载中…</div>
    <div v-if="lib.data && !lib.data.factors?.length && !lib.loading" class="lib-empty">
      {{ lib.emptyText }}
    </div>
    <div class="lib-toolbar">
      <span class="lib-toolbar-label">数据面</span>
      <button class="lib-facet-btn" :class="{active: !lib.facetFilter}"
              @click="lib.facetFilter = ''" title="显示全部数据面">全部</button>
      <button v-for="opt in agent.focusFacetOptions" :key="opt.key"
              class="lib-facet-btn" :class="{active: lib.facetFilter === opt.key}"
              :title="opt.hint" @click="lib.facetFilter = lib.facetFilter === opt.key ? '' : opt.key">
        {{ opt.label }}
      </button>
      <button class="lib-facet-btn fusion" :class="{active: lib.facetFilter === '融合'}"
              title="跨数据面融合因子（触及 ≥2 个数据面）"
              @click="lib.facetFilter = lib.facetFilter === '融合' ? '' : '融合'">融合</button>
      <span class="lib-toolbar-label" style="margin-left:12px">调仓</span>
      <button class="lib-facet-btn" :class="{active: !lib.freqFilter}"
              @click="lib.freqFilter = ''" title="显示全部调仓频率">全部</button>
      <button class="lib-facet-btn" :class="{active: lib.freqFilter === 'weekly'}"
              title="每周五信号、次日起仓（名义每 5 个交易日；短周期档默认）"
              @click="lib.freqFilter = lib.freqFilter === 'weekly' ? '' : 'weekly'">5天</button>
      <button class="lib-facet-btn" :class="{active: lib.freqFilter === 'daily'}"
              title="每日调仓（间隔 1 个交易日）"
              @click="lib.freqFilter = lib.freqFilter === 'daily' ? '' : 'daily'">1天</button>
      <button class="lib-facet-btn" :class="{active: lib.freqFilter === 'monthly'}"
              title="每月末调仓一次（自然月，约 20 个交易日；慢信号档默认）"
              @click="lib.freqFilter = lib.freqFilter === 'monthly' ? '' : 'monthly'">≈20天</button>
      <span class="lib-toolbar-label" style="margin-left:auto">按加入时间导出</span>
      <input type="date" v-model="lib.exportStart">
      <span class="lib-range-sep">~</span>
      <input type="date" v-model="lib.exportEnd">
      <button class="lib-export-all" @click="exportLibraryByTime"
              :title="'将导出 ' + (libExportRows?.length || 0) + ' 个因子'">
        导出 CSV（{{ libExportRows?.length || 0 }}）
      </button>
    </div>
    <table v-if="lib.data?.factors?.length" class="lib-table">
      <thead>
        <tr>
          <th v-for="c in lib.columns" :key="c.key"
              :class="{ sortable: c.sortable, active: lib.sortKey === c.key }"
              @click="c.sortable && toggleLibSort(c.key)"
              :title="c.sortable ? '点击排序' : ''">
            {{ c.key === 'created_at' && lib.library === 'removed' ? '删除时间' : c.label }}<span v-if="lib.sortKey === c.key">{{ lib.sortDir > 0 ? ' ▲' : ' ▼' }}</span>
          </th>
          <th></th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="f in libFactorsSorted" :key="f.factor_id">
          <td class="lib-fid" @click="showFactorDetail(f)" :title="f.factor_id">{{ f.name }}
            <span v-if="f.gate_scope === 'ic_icir_only'" class="lib-gate-tag"
                  title="该因子在统计门槛全关（仅按 IC/ICIR 判定）的口径下入库">仅IC/ICIR</span>
          </td>
          <td class="lib-facets" :title="(f.facets || []).join(' + ')">
            <span v-if="f.is_fusion" class="lib-facet-tag fusion" :title="'跨面融合：' + (f.facets || []).join(' + ')">融</span>
            <span class="lib-facet-text">{{ f.facets_label || '—' }}</span>
          </td>
          <td :class="icClass(f.train_ic)">{{ formatMetricValue(f.train_ic ?? '—') }}</td>
          <td :class="icClass(f.val_ic)">{{ formatMetricValue(f.val_ic ?? '—') }}</td>
          <td :class="icClass(f.metrics?.ic)"><strong>{{ formatMetricValue(f.metrics?.ic) }}</strong></td>
          <td>{{ formatMetricValue(f.metrics?.icir) }}</td>
          <td :class="{neg: (retCaliber(f)?.value ?? 0) < 0}">
            {{ formatMetricValue(retCaliber(f)?.value ?? '—') }}<span
              v-if="retCaliber(f)?.short" class="lib-caliber-tag"
              :class="{ suspect: retCaliber(f).suspect }"
              :title="retCaliber(f).hint">{{ retCaliber(f).short }}</span><span
              v-if="retDirection(f)"
              class="lib-caliber-tag lib-direction-tag"
              :title="retDirection(f).hint">{{ retDirection(f).short }}</span>
          </td>
          <td :class="{neg: (excessCaliber(f)?.value ?? 0) < 0}">
            {{ formatMetricValue(excessCaliber(f)?.value ?? '—') }}<span
              v-if="excessCaliber(f)?.short" class="lib-caliber-tag"
              :class="{ suspect: excessCaliber(f).suspect }"
              :title="excessCaliber(f).hint">{{ excessCaliber(f).short }}</span><span
              v-if="excessDirection(f)"
              class="lib-caliber-tag lib-direction-tag"
              :title="excessDirection(f).hint">{{ excessDirection(f).short }}</span>
          </td>
          <td :title="sharpeHint(f)">{{ formatMetricValue(f.sharpe ?? '—') }}</td>
          <td class="lib-time" :title="(lib.library==='removed' && f.created_at) ? '原加入时间 ' + f.created_at : ''">{{ lib.library === 'removed' ? fmtTime(f.removed_at) : fmtTime(f.created_at) }}</td>
          <td class="lib-freq">
            <span v-if="f.rebalance_freq" class="lib-freq-tag"
                  :class="'freq-' + f.rebalance_freq"
                  :title="freqCadence(f.rebalance_freq) + freqSourceHint(f.freq_source)">
              {{ freqShort(f.rebalance_freq) }}</span>
            <span v-else class="lib-freq-missing" title="该条目没有频率记录，也无法从评估标签推导">—</span>
          </td>
          <td class="lib-label" :title="f.label_col">{{ labelShort(f.label_col) }}</td>
          <td><span class="lib-status" :class="'status-' + f.status">{{ f.status }}</span></td>
          <td class="lib-review" :title="f.review_reasons">{{ f.review_reasons || '—' }}</td>
          <td class="lib-uid" :title="f.factor_uid || '无 uid（正式库条目未带 registry 记录且名称为空）'">{{ f.factor_uid || '—' }}</td>
          <td class="lib-actions">
            <button class="lib-export" @click.stop="exportOne(f)" title="复制该因子的完整 registry JSON">{{ lib.exportCopied === f.factor_id ? '✓' : '导出' }}</button>
            <template v-if="lib.library !== 'removed'">
              <button class="lib-backtest" @click.stop="$emit('backtest', f)">回测</button>
              <button class="lib-del" @click="confirmDelete(f)">删除</button>
            </template>
          </td>
        </tr>
      </tbody>
    </table>

    <!-- 因子详情弹窗 -->
    <Teleport to="body">
      <div v-if="factorDetail" class="factor-modal-overlay" @click="factorDetail = null">
        <div class="factor-modal" @click.stop>
          <div class="factor-modal-head">
            <strong>{{ factorDetail.name }}</strong>
            <code>{{ factorDetail.factor_id }}</code>
            <code v-if="factorDetail.factor_uid" class="factor-modal-uid">{{ factorDetail.factor_uid }}</code>
            <button class="factor-modal-close" @click="factorDetail = null">×</button>
          </div>
          <div class="factor-modal-body">
            <div class="factor-modal-section">
              <label>表达式</label>
              <pre class="factor-modal-expr">{{ factorDetail.expr }}</pre>
            </div>
            <div class="factor-modal-section" v-if="segmentRows.length">
              <label>三阶段表现</label>
              <table class="factor-seg-table">
                <thead>
                  <tr><th>指标</th><th>Train</th><th>Val</th><th>盲测</th></tr>
                </thead>
                <tbody>
                  <tr v-for="row in segmentRows" :key="row.label">
                    <td class="seg-label">{{ row.label }}</td>
                    <td :class="icClass(row.train)">{{ row.train ?? '—' }}</td>
                    <td :class="icClass(row.val)">{{ row.val ?? '—' }}</td>
                    <td :class="icClass(row.test)">{{ row.test ?? '—' }}</td>
                  </tr>
                </tbody>
              </table>
              <div class="factor-seg-note">{{ segmentNote }}</div>
            </div>
            <div class="factor-modal-meta">
              <span>状态: {{ factorDetail.status }}</span>
              <span>有限值: {{ factorDetail.finite_count }}</span>
              <span>创建: {{ formatTime(factorDetail.created_at) }}</span>
            </div>
            <div class="factor-modal-section" v-if="lib.library === 'removed' && factorDetail.removed_at">
              <label>删除信息</label>
              <table class="factor-seg-table">
                <tbody>
                  <tr><td class="seg-label">删除时间</td><td>{{ formatTime(factorDetail.removed_at) }}</td></tr>
                  <tr><td class="seg-label">删除来源</td><td>{{ factorDetail.removed_from === 'production' ? '正式因子库' : '候选因子库' }}</td></tr>
                  <tr><td class="seg-label">删除原因</td><td>{{ factorDetail.removed_reason || '—' }}</td></tr>
                </tbody>
              </table>
            </div>
            <details class="factor-modal-section">
              <label>Registry 记录</label>
              <pre class="factor-modal-registry">{{ JSON.stringify(factorDetail.registry_entry || factorDetail.metrics, null, 2) }}</pre>
            </details>
          </div>
        </div>
      </div>
    </Teleport>

    <!-- 删除因子弹窗：填写删除原因（必填），归档进已删除因子库 -->
    <Teleport to="body">
      <div v-if="deleteTarget" class="factor-modal-overlay" @click="closeDelete()">
        <div class="factor-modal factor-modal-sm" @click.stop>
          <div class="factor-modal-head">
            <strong>删除因子</strong>
            <code>{{ deleteTarget.name }}</code>
            <button class="factor-modal-close" @click="closeDelete()">×</button>
          </div>
          <div class="factor-modal-body">
            <div class="factor-modal-section">
              <label>删除原因 <em class="required">（必填，将记录到已删除因子库）</em></label>
              <textarea v-model="deleteReason" class="delete-reason-input" rows="3"
                placeholder="例如：与 vsi_ilw20_dbl_ema3 相关性 0.95，冗余淘汰" @keydown.enter.exact.prevent="doDelete()"></textarea>
              <div v-if="deleteError" class="delete-reason-error">{{ deleteError }}</div>
              <div v-if="deleteBusy" class="delete-reason-busy">删除中…</div>
            </div>
          </div>
          <div class="factor-modal-foot">
            <button class="factor-modal-btn" @click="closeDelete()">取消</button>
            <button class="factor-modal-btn factor-modal-btn-danger" :disabled="deleteBusy" @click="doDelete()">确认删除</button>
          </div>
        </div>
      </div>
    </Teleport>
  </div>
</template>

<script>
import { api } from '../../utils/api.js'
import { agentStore } from '../../store/alphaagent.js'
import { downloadCsv } from '../../utils/export.js'
import { formatMetricValue, formatTime, fmtTime, labelShort, icClass, freqShort, freqCadence, freqSourceHint,
         metricCaliber, caliberShort, caliberHint, metricDirection } from '../../utils/alphaagent.js'

export default {
  name: 'FactorLibrary',
  emits: ['backtest'],
  data() {
    return {
      agent: agentStore,
      lib: {
        library: 'production',
        category: 'technical',
        facet: '',
        facetFilter: '',
        freqFilter: '',
        data: null,
        loading: false,
        error: '',
        exportCopied: '',
        sortKey: 'created_at',
        sortDir: -1,
        exportStart: '',
        exportEnd: '',
        columns: [
          { key: 'name', label: '名称', sortable: true },
          { key: 'facets', label: '数据面', sortable: true },
          { key: 'train_ic', label: 'Train IC', sortable: true },
          { key: 'val_ic', label: 'Val IC', sortable: true },
          { key: 'test_ic', label: '盲测 IC', sortable: true },
          { key: 'test_ic_retention', label: '盲测保留', sortable: true },
          { key: 'ic', label: '全区间 IC', sortable: true },
          { key: 'icir', label: 'ICIR', sortable: true },
          { key: 'annualized_return', label: '组合年化', sortable: true },
          { key: 'annualized_excess_return', label: '超额年化', sortable: true },
          { key: 'sharpe', label: '夏普', sortable: true },
          { key: 'created_at', label: '加入时间', sortable: true },
          { key: 'rebalance_freq', label: '调仓', sortable: true },
          { key: 'label_col', label: 'Label', sortable: true },
          { key: 'status', label: '状态', sortable: true },
          { key: 'review', label: 'Reviewer 意见', sortable: false },
          { key: 'factor_uid', label: '中台 ID', sortable: false },
        ],
      },
      factorDetail: null,
      // 删因弹窗（填写必填删除原因）
      deleteTarget: null,
      deleteReason: '',
      deleteBusy: false,
      deleteError: '',
    }
  },
  computed: {
    segmentRows() {
      const d = this.factorDetail
      if (!d) return []
      const pbs = (d.metrics && d.metrics.portfolio_by_segment) || {}
      const seg = k => pbs[k] || {}
      const n = v => (v === null || v === undefined || !Number.isFinite(Number(v))) ? null : Number(v)
      const pct = v => (n(v) === null ? null : (n(v) * 100).toFixed(1) + '%')
      const r4 = v => (n(v) === null ? null : n(v).toFixed(4))
      const rows = [
        { label: 'IC', train: r4(d.train_ic), val: r4(d.val_ic), test: r4(d.test_ic) },
        { label: 'ICIR', train: r4(d.train_icir), val: r4(d.val_icir), test: r4(d.test_icir) },
        { label: 'IC 保留比', train: null, val: pct(d.val_ic_retention), test: pct(d.test_ic_retention) },
        { label: '多头年化', train: pct(seg('train').top_group_annualized_return), val: pct(seg('val').top_group_annualized_return), test: pct(seg('test').top_group_annualized_return) },
        { label: '多头超额年化', train: pct(seg('train').top_group_annualized_excess_return), val: pct(seg('val').top_group_annualized_excess_return), test: pct(seg('test').top_group_annualized_excess_return) },
        { label: '多头夏普', train: r4(seg('train').top_group_sharpe), val: r4(seg('val').top_group_sharpe), test: r4(seg('test').top_group_sharpe) },
        { label: '多头最大回撤', train: pct(seg('train').top_group_max_drawdown), val: pct(seg('val').top_group_max_drawdown), test: pct(seg('test').top_group_max_drawdown) },
        { label: '日单边换手', train: pct(seg('train').avg_daily_side_turnover), val: pct(seg('val').avg_daily_side_turnover), test: pct(seg('test').avg_daily_side_turnover) },
      ]
      const egVal = (d.metrics && d.metrics.engine_gate) || {}
      const egTest = (d.metrics && d.metrics.engine_gate_test) || {}
      if (egVal.annual_return !== undefined || egTest.annual_return !== undefined) {
        rows.push(
          { label: '引擎净值年化(含成本)', train: null, val: pct(egVal.annual_return), test: pct(egTest.annual_return) },
          { label: '引擎净值超额年化', train: null, val: pct(egVal.excess_annual), test: pct(egTest.excess_annual) },
          { label: '引擎净值夏普', train: null, val: r4(egVal.sharpe), test: r4(egTest.sharpe) },
          { label: '引擎净值最大回撤', train: null, val: pct(egVal.max_drawdown), test: pct(egTest.max_drawdown) },
        )
      }
      return rows.filter(r => r.train !== null || r.val !== null || r.test !== null)
    },
    segmentNote() {
      const d = this.factorDetail
      if (!d) return ''
      const pbs = d.metrics && d.metrics.portfolio_by_segment
      // 优先从 portfolio_by_segment 读实际 holding_days（与回测口径一致），
      // 缺失时回退到 label_col 名称中提取的数字，最终兜底 1。
      let hold = null
      if (pbs) {
        for (const seg of ['train', 'val', 'test']) {
          const hd = pbs[seg] && pbs[seg].holding_days
          if (hd !== null && hd !== undefined && Number.isFinite(Number(hd))) {
            hold = Number(hd)
            break
          }
        }
      }
      if (hold === null) {
        hold = (String(d.label_col || '').match(/\d+/) || ['1'])[0]
      }
      const base = `多头组合：Q10 分组、无成本、持有 ${hold} 天；引擎净值为含成本调仓回测`
      // 缺陷 LB（§70.199）：换手这一格在因子库此前只读 `portfolio_by_segment.avg_daily_side_turnover`，
      // 而该键在库内 **0 条**记录里有值 ⇒ 「日单边换手」永远空着。后端 `caliber` 现在回传
      // 摊平的 `annual_turnover` + 标签 + `daily_caliber` 标记，这里把「组合年换手」补一行文字，
      // 存量值明确写「日频旧值，不可按年读」（GQ/KZ 的语义，差 ≈244/持有天数 倍）。
      const turn = metricCaliber(d.metrics, 'annual_turnover')
      const legacy = d.metrics && d.metrics.annual_turnover_flag === 'daily_caliber'
      const turnClause = turn
        ? `；组合年换手 ${turn.value.toFixed(4)} 单边/年` +
          (legacy ? '（存量日频旧值：键名说年、值是日，不可按年读）'
                  : (turn.short ? `（口径 ${turn.short}）` : '（来源未登记）'))
        : ''
      const note = pbs ? base : base + '（该因子早于三段组合指标入库，组合收益行不可用，IC 行完整）'
      return note + turnClause
    },
    libTitle() {
      return this.lib.library === 'production' ? '正式库' : this.lib.library === 'removed' ? '已删除库' : '候选库'
    },
    libEmptyText() {
      if (this.lib.data?.error === 'library_not_initialized') return '因子库尚未初始化，请在挖掘流程中启用因子提交。'
      return this.lib.library === 'removed'
        ? '暂无已删除因子。删除候选/正式库因子时会归档到此处。'
        : '暂无因子。'
    },
    libFactorsFaceted() {
      const facet = this.lib.facetFilter
      const freq = this.lib.freqFilter
      const fs = this.lib.data?.factors || []
      return fs.filter(f => {
        if (freq) {
          if (f.rebalance_freq !== freq) return false
        }
        if (!facet) return true
        const facets = f.facets || []
        if (facet === '融合') {
          return typeof f.is_fusion === 'boolean' ? f.is_fusion : facets.length >= 2
        }
        return facets.includes(facet)
      })
    },
    libFactorsSorted() {
      const fs = this.libFactorsFaceted
      const key = this.lib.sortKey
      if (!key) return fs
      const dir = this.lib.sortDir
      const val = (f) => {
        switch (key) {
          case 'name': return String(f.name || '').toLowerCase()
          case 'label_col': return String(f.label_col || '')
          case 'status': return String(f.status || '')
          case 'rebalance_freq': return String(f.rebalance_freq || '')
          case 'facets': return String(f.facets_label || '')
          case 'created_at': { const t = Date.parse(this.lib.library === 'removed' ? f.removed_at : f.created_at); return Number.isFinite(t) ? t : -Infinity }
          default: {
            const raw = key === 'ic' ? f.metrics?.ic : key === 'icir' ? f.metrics?.icir : f[key]
            const v = parseFloat(raw)
            return Number.isFinite(v) ? v : -Infinity
          }
        }
      }
      return [...fs].sort((a, b) => {
        const x = val(a), y = val(b)
        return (x < y ? -1 : x > y ? 1 : 0) * dir
      })
    },
    libExportRows() {
      const s = this.lib.exportStart ? new Date(this.lib.exportStart + 'T00:00:00').getTime() : null
      const e = this.lib.exportEnd ? new Date(this.lib.exportEnd + 'T23:59:59').getTime() : null
      if (!s && !e) return this.libFactorsSorted
      return this.libFactorsFaceted.filter(f => {
        const t = Date.parse(this.lib.library === 'removed' ? (f.removed_at || '') : (f.created_at || ''))
        if (!Number.isFinite(t)) return false
        if (s && t < s) return false
        if (e && t > e) return false
        return true
      })
    },
  },
  watch: {
    // 研究模式列表异步到达后修正类别（对齐原 loadResearchModes 中的 lib.category 兜底）
    'agent.researchModes': {
      immediate: true,
      handler(modes) {
        if (!modes?.length) return
        if (!modes.some(m => m.value === this.lib.category)) this.lib.category = modes[0].value
      },
    },
  },
  mounted() {
    this.loadFactors()
  },
  methods: {
    formatMetricValue,
    formatTime,
    fmtTime,
    labelShort,
    freqShort,
    freqCadence,
    freqSourceHint,
    icClass,
    // 组合层口径标签（缺陷 GP）：值来自后端 `_portfolio_view`，那里已按
    // memory/constants 的口径登记表选了「引擎净值优先」那一档并带 `_source`。
    // 这里只负责把标签显示出来——**不再自己写回落链**（手写链 = 第二套口径）。
    retCaliber(f) {
      return metricCaliber(f?.metrics, 'annualized_return')
    },
    excessCaliber(f) {
      return metricCaliber(f?.metrics, 'annualized_excess_return')
    },
    // 缺陷 KU（§70.192）：超额的方向是谁定的（train 段 IC / 窗口自己 / 显式覆盖）。
    // 缺键返回 null ⇒ 旧记录（2026-12 之前）不显示任何方向标签，不猜。
    excessDirection(f) {
      return metricDirection(f?.metrics, 'annualized_excess_return')
    },
    // 缺陷 KV（§70.193）：**绝对年化那一列同样是方向调整量**——`direction=-1` 时
    // 「组合年化 +30%」是最低分组/Q1 的收益，不是高分侧。与超额同一份素材，
    // 但跟着年化自己选中的来源走（两列的胜出来源可能不同档）。
    retDirection(f) {
      return metricDirection(f?.metrics, 'annualized_return')
    },
    sharpeHint(f) {
      const src = f?.metrics?.sharpe_source
      if (src) return `夏普口径：${caliberHint(src)}`
      // 缺陷 LA（§70.198）：有值但没标签 ≠ 没有读数——存量记录在口径登记表之前落库，
      // 来源不可反推（KW 之后的记录才有 `sharpe_source`），两种情形必须分开说。
      if (f?.metrics?.sharpe != null) {
        return '夏普口径未标（该条目在口径登记表之前落库，来源不可反推，要标签需重跑）'
      }
      return '夏普：该条目没有引擎净值/top-N 净值/十分位组内读数'
    },
    async loadFactors() {
      this.lib.loading = true
      this.lib.error = ''
      this.lib.data = null
      try {
        const facetQ = this.lib.facet ? '&facet=' + encodeURIComponent(this.lib.facet) : ''
        this.lib.data = await api('/api/alphaagent/factors?library=' + this.lib.library + '&category=' + this.lib.category + facetQ + '&t=' + Date.now())
      } catch (e) {
        this.lib.error = e.message
      } finally {
        this.lib.loading = false
      }
    },
    switchFacet(f) {
      this.lib.facet = f
      this.loadFactors()
    },
    switchLibrary(lib) {
      this.lib.library = lib
      this.lib.facetFilter = ''
      this.loadFactors()
    },
    switchCategory(cat) {
      this.lib.category = cat
      this.lib.facetFilter = ''
      this.loadFactors()
    },
    toggleLibSort(key) {
      if (this.lib.sortKey === key) {
        this.lib.sortDir = -this.lib.sortDir
      } else {
        this.lib.sortKey = key
        this.lib.sortDir = key === 'created_at' ? -1 : 1
      }
    },
    exportLibraryByTime() {
      const rows = this.libExportRows || []
      if (!rows.length) {
        alert('所选时间范围内没有因子')
        return
      }
      const cols = ['加入时间', 'factor_id', '中台ID', '名称', '数据面', '融合', '调仓频率', '研究档位', '准入状态', '审查判定',
                    'Train IC', 'Val IC', '盲测 IC', '盲测保留', '全区间 IC', 'ICIR', 'RankIC', 'Coverage',
                    '组合年化', '组合年化口径', '组合年化方向', '超额年化', '超额年化口径', '超额方向', '夏普', '组合年换手', '换手口径', 'val保留比', 'val多头超额',
                    'Label', 'Expr']
      const num = v => (v === null || v === undefined || Number.isNaN(Number(v))) ? '' : Number(v)
      const data = rows.map(f => [
        this.fmtTime(f.created_at), f.factor_id, f.factor_uid || '', f.name,
        (f.facets || []).join('+'), f.is_fusion ? '是' : '',
        f.rebalance_freq ? (freqShort(f.rebalance_freq) + '/' + f.rebalance_freq) : '', f.research_mode || '',
        f.promotion_status || f.status, f.review_verdict || '',
        num(f.train_ic), num(f.val_ic), num(f.test_ic), num(f.test_ic_retention),
        num(f.metrics?.ic), num(f.metrics?.icir),
        num(f.metrics?.rank_ic), num(f.metrics?.factor_coverage),
        num(f.annualized_return), caliberShort(f.metrics?.annualized_return_source),
        // 缺陷 KV（§70.193）：年化那一列的方向也要导出——`direction=-1` 时这一格是
        // 最低分组/Q1 的收益，不带方向的历史 CSV 读起来像「高分侧赚了这么多」。
        f.metrics?.annualized_return_direction_source || '',
        num(f.annualized_excess_return), caliberShort(f.metrics?.annualized_excess_return_source),
        // 缺陷 KU（§70.192）：导出的表也要带「方向谁定的」——只带口径标签的话，
        // 「+12% 是 Q10 多头还是 Q1 反向」在 CSV 里同样不可分辨。
        f.metrics?.annualized_excess_return_direction_source || '',
        num(f.sharpe),
        // 缺陷 LB（§70.199）：换手值与口径一起导出。「日频旧」必须写成可见文字，
        // 否则 CSV 里那个 0.33 会被当成「年换手 0.33 倍」（真实 46 倍/年，差 ≈244/持有天数）。
        num(f.metrics?.annual_turnover),
        f.metrics?.annual_turnover_flag === 'daily_caliber'
          ? '日频旧(不可按年读)'
          : caliberShort(f.metrics?.annual_turnover_source),
        num(f.val_ic_retention), num(f.val_long_excess),
        f.label_col || '', f.expr || '',
      ])
      downloadCsv(
        'factors_' + this.lib.library + '_' +
        (this.lib.exportStart || 'all') + '_' + (this.lib.exportEnd || 'all') + '.csv',
        cols, data,
      )
    },
    exportAllJSON() {
      const data = this.lib.data
      if (!data || !data.factors?.length) return
      const payload = {
        exported_at: new Date().toISOString(),
        library: data.library,
        root: data.root,
        n_factors: data.n_factors,
        factors: data.factors,
        registry: data.registry,
      }
      const text = JSON.stringify(payload, null, 2)
      const blob = new Blob([text], { type: 'application/json;charset=utf-8' })
      const a = document.createElement('a')
      a.href = URL.createObjectURL(blob)
      a.download = 'factors_' + this.lib.library + '_' +
                   new Date().toISOString().slice(0, 10) + '.json'
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(a.href)
    },
    async exportOne(factor) {
      const reg = this.lib.data?.registry
      let entry = null
      if (reg && typeof reg === 'object') {
        entry = reg[factor.factor_id] || null
      }
      if (!entry) {
        // fallback: 从 factors 列表找 extra
        const f = (this.lib.data?.factors || []).find(x => x.factor_id === factor.factor_id)
        entry = f?.extra || f || factor
      }
      const text = JSON.stringify(entry, null, 2)
      try {
        await navigator.clipboard.writeText(text)
      } catch (_) {
        const ta = document.createElement('textarea')
        ta.value = text
        document.body.appendChild(ta)
        ta.select()
        document.execCommand('copy')
        document.body.removeChild(ta)
      }
      this.lib.exportCopied = factor.factor_id
      setTimeout(() => { this.lib.exportCopied = '' }, 2000)
    },
    async showFactorDetail(f) {
      try {
        this.factorDetail = await api('/api/alphaagent/factors/' + encodeURIComponent(f.factor_id) + '?library=' + this.lib.library + '&category=' + this.lib.category + '&t=' + Date.now())
      } catch (e) {
        this.lib.error = e.message
      }
    },
    confirmDelete(f) {
      this.deleteTarget = f
      this.deleteReason = ''
      this.deleteError = ''
      this.deleteBusy = false
    },
    closeDelete() {
      if (this.deleteBusy) return
      this.deleteTarget = null
      this.deleteReason = ''
      this.deleteError = ''
    },
    async doDelete() {
      if (!this.deleteTarget) return
      const reason = this.deleteReason.trim()
      if (!reason) {
        this.deleteError = '请填写删除原因（必填）'
        return
      }
      this.deleteError = ''
      this.deleteBusy = true
      const f = this.deleteTarget
      try {
        await api('/api/alphaagent/factors/' + encodeURIComponent(f.factor_id)
          + '?library=' + this.lib.library + '&category=' + this.lib.category
          + '&reason=' + encodeURIComponent(reason),
          { method: 'DELETE' })
        this.deleteTarget = null
        this.deleteReason = ''
        this.deleteBusy = false
        this.loadFactors()
      } catch (e) {
        this.deleteBusy = false
        this.deleteError = e.message
      }
    },
  },
}
</script>
