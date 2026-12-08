<template>
  <main class="agent-main research-summary-page">
    <header class="agent-header">
      <div class="agent-title">
        <span class="agent-orb">✦</span>
        <div>
          <h1>研究总结</h1>
          <p class="agent-subtitle">所有试过的因子状态与指标</p>
        </div>
      </div>
      <div class="header-actions">
        <button class="summary-refresh-btn" :disabled="exporting" @click="exportSummary"
                title="导出当前筛选（状态）下的全部条目，按当前列排序（跨页全量）">
          {{ exporting ? '导出中…' : '导出 CSV' }}
        </button>
        <button class="summary-refresh-btn" :disabled="loading" @click="refresh">刷新</button>
      </div>
    </header>

    <div class="agent-thread">
      <div class="summary-panel">
        <div class="summary-panel-head">
          <h3>研究记忆因子一览</h3>
        </div>
        <div class="summary-filter-bar" v-if="agent.summaryTotal || loading">
          <button
            class="verdict-filter-btn"
            :class="{ active: !agent.summaryVerdictFilter }"
            @click="agent.setSummaryVerdictFilter('')"
          >全部 <b>{{ agent.summaryAllCount }}</b></button>
          <button
            v-for="verdict in verdictOrder"
            :key="verdict"
            class="verdict-filter-btn"
            :class="['memv-' + verdict, { active: agent.summaryVerdictFilter === verdict }]"
            :title="verdictSemantics[verdict] || ''"
            @click="agent.setSummaryVerdictFilter(verdict)"
          >
            <span class="summary-verdict-dot" :class="'memv-' + verdict"></span>
            {{ memoryVerdictLabel(verdict) }}
            <b>{{ summaryVerdictCounts[verdict] || 0 }}</b>
          </button>
        </div>
        <div v-if="!agent.summaryEntries.length && !loading" class="normal-mode-empty">暂无研究记忆</div>
        <div v-else-if="!agent.summaryEntries.length && loading" class="normal-mode-empty">加载中…</div>
        <div v-else-if="summaryFiltered.length" class="summary-table-wrap">
          <table class="summary-table">
          <thead>
            <tr>
              <th @click="agent.setSummarySort('factor_name')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'factor_name' }">
                因子名称 <span class="sort-ind" v-if="agent.summarySortKey === 'factor_name'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('verdict')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'verdict' }">
                状态 <span class="sort-ind" v-if="agent.summarySortKey === 'verdict'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('stage')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'stage' }">
                阶段 <span class="sort-ind" v-if="agent.summarySortKey === 'stage'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th title="产出通道：harness冷门 / harness挖掘 / harness研报 / agentscope挖掘 / agentscope研报（按 verdict / last_run_id 批次名 / 研究模式推导，纯展示，不回扫）">
                产出通道
              </th>
              <th @click="agent.setSummarySort('train_ic')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'train_ic' }"
                  title="train 窗口 IC（海选/门槛判定口径）；老条目无分窗口记录时回退显示原 IC">
                训练IC <span class="sort-ind" v-if="agent.summarySortKey === 'train_ic'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('val_ic')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'val_ic' }"
                  title="val 窗口（2023~2024）IC；盲测前置拦截的因子未算 val，显示 —">
                验证IC <span class="sort-ind" v-if="agent.summarySortKey === 'val_ic'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('test_ic')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'test_ic' }"
                  title="盲测段（2025+）IC，提交时现算；未走过提交的因子显示 —。悬停单元格看保留比">
                盲测IC <span class="sort-ind" v-if="agent.summarySortKey === 'test_ic'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('icir')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'icir' }">
                ICIR <span class="sort-ind" v-if="agent.summarySortKey === 'icir'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('coverage')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'coverage' }">
                覆盖率 <span class="sort-ind" v-if="agent.summarySortKey === 'coverage'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th title="截面 lag-1 自相关（换手代理）：低于 0.18 的因子排名日度变化过快，交易成本吃掉 alpha，海选自动拦截">
                换手 <span class="summary-facet-hint">ⓘ</span>
              </th>
              <th @click="agent.setSummarySort('annualized_excess_return')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'annualized_excess_return' }"
                  title="年化超额（一列多口径，角标标出每格的实际口径）：门禁=引擎组合净值（与交付门禁/实盘名单同口径）· 组合=top-N 净值 · 组内=十分位组内（不可交易）· 毛值=毛值十分组（无成本，最乐观）· 未标=存量记录来源不可反推。排序走服务端登记表，按「可交易组合净值优先」，所以这一列排序≠同一把尺子">
                年化超额 <span class="sort-ind" v-if="agent.summarySortKey === 'annualized_excess_return'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('sharpe')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'sharpe' }">
                夏普 <span class="sort-ind" v-if="agent.summarySortKey === 'sharpe'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('excess_sharpe')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'excess_sharpe' }">
                超额夏普 <span class="sort-ind" v-if="agent.summarySortKey === 'excess_sharpe'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('annualized_return')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'annualized_return' }">
                年化收益 <span class="sort-ind" v-if="agent.summarySortKey === 'annualized_return'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('max_drawdown')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'max_drawdown' }">
                最大回撤 <span class="sort-ind" v-if="agent.summarySortKey === 'max_drawdown'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('annual_turnover')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'annual_turnover' }" title="组合层年化单边换手（= 每次调仓单边换手 × 244/持有天数）。存量旧记录这一格存的是**日频**单边换手，会标「日频旧」并按日值显示——两者差约 244/持有天数 倍，不能同年值比大小">
                组合年换手 <span class="sort-ind" v-if="agent.summarySortKey === 'annual_turnover'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('daily_overlap')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'daily_overlap' }">
                日重叠 <span class="sort-ind" v-if="agent.summarySortKey === 'daily_overlap'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('monotonicity')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'monotonicity' }">
                单调性 <span class="sort-ind" v-if="agent.summarySortKey === 'monotonicity'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th @click="agent.setSummarySort('attempts')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'attempts' }">
                评估次数 <span class="sort-ind" v-if="agent.summarySortKey === 'attempts'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th>
                调仓 <span class="summary-facet-hint" title="门禁调仓节奏（具体交易日）：1天=每日；5天=每周五；≈20天=自然月一次（随节假日浮动）。入库新因子/评估记忆为真实记录；老条目按所在 run 的门禁配置或评估标签推导（hover 单元格见口径）。">ⓘ</span>
              </th>
              <th>
                数据面 <span class="summary-facet-hint" title="触及的数据面（×连接 = 跨数据源组融合因子）">ⓘ</span>
              </th>
              <th>拒绝原因</th>
              <th @click="agent.setSummarySort('updated_at')" :class="{ sortable: true, 'sort-active': agent.summarySortKey === 'updated_at' }">
                更新时间 <span class="sort-ind" v-if="agent.summarySortKey === 'updated_at'">{{ agent.summarySortOrder === 1 ? '▲' : '▼' }}</span>
              </th>
              <th title="因子中台 ID：跨候选库/正式库/研究记忆的唯一标识（由因子名确定性派生）">中台 ID</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="entry in summaryFiltered" :key="entry.id" @click="agent.memoryDetail = entry" class="summary-row">
              <td class="summary-name" :title="entry.factor_name">{{ entry.factor_name || 'unnamed' }}</td>
              <td><span class="summary-verdict-tag" :class="'memv-' + entry.verdict">{{ memoryVerdictLabel(entry.verdict) }}</span></td>
              <td class="summary-stage" :title="'指标来自该评估阶段（单因子无 OOS：盲测段对挖掘循环锁死，防多重检验污染）'">{{ stageLabel(entry.stage) }}</td>
              <td class="summary-stage" title="产出通道（按 verdict / last_run_id 批次名 / 研究模式推导）">{{ sourceLabel(entry) }}</td>
              <td :class="icClass(trainIc(entry))" :title="icWindowHint(entry, 'train')">{{ formatMetricValue(trainIc(entry) ?? '—') }}</td>
              <td :class="icClass(valIc(entry))" :title="icWindowHint(entry, 'val')">{{ formatMetricValue(valIc(entry) ?? '—') }}</td>
              <td :class="icClass(entry.metrics?.test_ic)" :title="blindIcHint(entry)">{{ formatMetricValue(entry.metrics?.test_ic ?? '—') }}</td>
              <td>{{ formatMetricValue(entry.metrics?.icir ?? '—') }}</td>
              <td>{{ formatMetricValue(entry.metrics?.coverage ?? entry.metrics?.factor_coverage ?? '—') }}</td>
              <td :class="{ neg: (entry.metrics?.cs_pearson_autocorr ?? 1) < 0.18 }">{{ formatMetricValue(entry.metrics?.cs_pearson_autocorr ?? '—') }}</td>
              <td :class="{ neg: (excessCaliber(entry)?.value ?? 0) < 0 }" :title="excessHint(entry)">
                {{ formatMetricValue(excessCaliber(entry)?.value ?? '—') }}
                <span v-if="excessCaliber(entry)?.short" class="summary-caliber-tag"
                      :class="{ suspect: excessCaliber(entry)?.suspect }">{{ excessCaliber(entry).short }}</span>
                <span v-if="excessDirection(entry)" class="summary-caliber-tag summary-direction-tag"
                      :title="excessDirection(entry).hint">{{ excessDirection(entry).short }}</span>
              </td>
              <td :class="{ neg: (entry.metrics?.sharpe ?? 0) < 0 }" :title="derivedHint(entry, 'sharpe', '夏普')">
                {{ formatMetricValue(entry.metrics?.sharpe ?? '—')
                }}<span v-if="derivedCaliber(entry, 'sharpe')?.short" class="summary-caliber-tag"
                        :title="derivedHint(entry, 'sharpe', '夏普')">{{ derivedCaliber(entry, 'sharpe').short }}</span>
              </td>
              <td :class="{ neg: (entry.metrics?.excess_sharpe ?? 0) < 0 }" :title="derivedHint(entry, 'excess_sharpe', '超额夏普')">
                {{ formatMetricValue(entry.metrics?.excess_sharpe ?? '—')
                }}<span v-if="derivedCaliber(entry, 'excess_sharpe')?.short" class="summary-caliber-tag"
                        :title="derivedHint(entry, 'excess_sharpe', '超额夏普')">{{ derivedCaliber(entry, 'excess_sharpe').short }}</span>
              </td>
              <td :class="{ neg: (entry.metrics?.annualized_return ?? 0) < 0 }">{{ formatMetricValue(entry.metrics?.annualized_return ?? '—')
                }}<span v-if="retDirection(entry)" class="summary-caliber-tag summary-direction-tag"
                      :title="retDirection(entry).hint">{{ retDirection(entry).short }}</span></td>
              <td :class="{ neg: (entry.metrics?.max_drawdown ?? 0) > 0 }" :title="derivedHint(entry, 'max_drawdown', '最大回撤')">
                {{ formatMetricValue(entry.metrics?.max_drawdown ?? '—')
                }}<span v-if="derivedCaliber(entry, 'max_drawdown')?.short" class="summary-caliber-tag"
                        :title="derivedHint(entry, 'max_drawdown', '最大回撤')">{{ derivedCaliber(entry, 'max_drawdown').short }}</span>
              </td>
              <td :title="turnoverHint(entry)">
                {{ formatMetricValue(turnoverCaliber(entry)?.value ?? '—') }}
                <span v-if="turnoverCaliber(entry)?.short" class="summary-caliber-tag"
                      :class="{ suspect: turnoverCaliber(entry)?.suspect }">{{ turnoverCaliber(entry).short }}</span>
              </td>
              <td :title="derivedHint(entry, 'daily_overlap', '日重叠')">
                {{ formatMetricValue(entry.metrics?.daily_overlap ?? '—')
                }}<span v-if="derivedCaliber(entry, 'daily_overlap')?.short" class="summary-caliber-tag"
                        :title="derivedHint(entry, 'daily_overlap', '日重叠')">{{ derivedCaliber(entry, 'daily_overlap').short }}</span>
              </td>
              <td>{{ formatMetricValue(entry.metrics?.monotonicity ?? '—') }}</td>
              <td class="summary-attempts">{{ entry.attempts || 1 }}</td>
              <td class="summary-freq">
                <span v-if="entry.rebalance_freq" class="lib-freq-tag"
                      :class="'freq-' + entry.rebalance_freq"
                      :title="freqCadence(entry.rebalance_freq) + freqSourceHint(entry.freq_source)">
                  {{ freqShort(entry.rebalance_freq) }}</span>
                <span v-else class="summary-freq-missing" title="无频率记录（run 目录已清理且未入库）">—</span>
              </td>
              <td class="summary-facets" :title="(entry.facets || []).join(' + ')">
                <span v-if="entry.is_fusion" class="summary-fusion-tag">融合</span>
                <span class="summary-facet-text">{{ facetText(entry) }}</span>
              </td>
              <td class="summary-reason" :title="entry.conclusion">{{ entry.conclusion || entry.error || '—' }}</td>
              <td class="summary-time">{{ formatTime(entry.updated_at) }}</td>
              <td class="summary-uid" :title="entry.factor_uid || '存量条目无 uid（迁移前已删除）'">{{ entry.factor_uid || '—' }}</td>
            </tr>
          </tbody>
        </table>
        </div>
        <div v-if="!summaryFiltered.length && agent.summaryEntries.length" class="normal-mode-empty">没有匹配的因子</div>
        <div v-if="agent.summaryTotalPages > 1" class="summary-pagination">
          <button
            class="page-btn"
            :disabled="agent.summaryPage <= 1 || agent.summaryLoading"
            @click="agent.setSummaryPage(agent.summaryPage - 1)"
          >‹</button>
          <template v-for="(p, i) in pageList" :key="i">
            <span v-if="p === '…'" class="page-ellipsis">…</span>
            <button
              v-else
              class="page-btn"
              :class="{ active: p === agent.summaryPage }"
              :disabled="agent.summaryLoading"
              @click="agent.setSummaryPage(p)"
            >{{ p }}</button>
          </template>
          <button
            class="page-btn"
            :disabled="agent.summaryPage >= agent.summaryTotalPages || agent.summaryLoading"
            @click="agent.setSummaryPage(agent.summaryPage + 1)"
          >›</button>
          <input
            class="page-jump-input"
            v-model="pageJump"
            type="number"
            min="1"
            :max="agent.summaryTotalPages"
            :disabled="agent.summaryLoading"
            title="输入页码后回车跳转"
            @keyup.enter="jumpToPage"
            @blur="pageJump = ''"
          />
          <span class="page-info">共 {{ agent.summaryTotal }} 条 · 第 {{ agent.summaryPage }} / {{ agent.summaryTotalPages }} 页</span>
        </div>
      </div>

      <!-- 盲测结果（单因子的真实 OOS）：人看的样本外检验，刻意不进 agent 记忆 -->
      <div class="summary-panel">
        <div class="summary-panel-head">
          <h3>盲测结果（2025+ 真实样本外）</h3>
          <span class="summary-facet-hint" title="盲测段对挖掘循环锁死，结果不回流 agent 记忆（防多重检验）。保留比 = 盲测 IC / 参考段 IC。">
            ⓘ
          </span>
        </div>
        <div v-if="agent.blindTestLoading" class="normal-mode-empty">加载盲测报告中…</div>
        <div v-else-if="agent.blindTestError" class="normal-mode-empty">
          盲测面板不可用：{{ agent.blindTestError }}（重启后端后刷新本页可修复）
        </div>
        <template v-else>
          <div v-for="bt in blindReports" :key="bt.run_ts" class="blind-test-block">
            <div class="blind-test-head">
              {{ bt.run_ts }} · 窗口 {{ bt.report?.test_window?.start }} ~ {{ bt.report?.test_window?.end }}
              （{{ bt.report?.test_window?.trading_days }} 个交易日）
            </div>
            <table class="summary-table blind-test-table">
              <thead>
                <tr>
                  <th>因子</th><th>库</th><th>参考 IC</th><th>盲测 IC</th><th>保留比</th><th>盲测 ICIR</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="f in bt.factors" :key="bt.run_ts + f.factor_id">
                  <td class="summary-name">{{ f.name }}</td>
                  <td>{{ (f.library || '').replace('candidate_', '').replace('production_', '') }}</td>
                  <td :class="icClass(f.ref_ic)">{{ formatMetricValue(f.ref_ic ?? '—') }}</td>
                  <td :class="icClass(f.test_ic)">{{ formatMetricValue(f.test_ic ?? '—') }}</td>
                  <td :class="{ neg: (f.ic_retention_vs_ref ?? 1) < 0.3 }">
                    {{ f.ic_retention_vs_ref != null ? (f.ic_retention_vs_ref * 100).toFixed(0) + '%' : '—' }}
                  </td>
                  <td>{{ formatMetricValue(f.test_icir ?? '—') }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div v-if="blindPendingCount" class="blind-test-head">
            另有 {{ blindPendingCount }} 次盲测运行未产出报告（进行中或已失败，完成后刷新可见）
          </div>
          <div v-if="!blindReports.length" class="normal-mode-empty">
            还没有已完成的盲测报告（跑 scripts/blind_test_factors.py 生成）
          </div>
        </template>
      </div>
    </div>

    <!-- 长期记忆详情弹窗 -->
    <memory-detail-modal />
  </main>
</template>

<script>
import '../../styles/alphaagent.css'
import { agentStore, summaryView } from '../../store/alphaagent.js'
import { api } from '../../utils/api.js'
import { downloadCsv } from '../../utils/export.js'
import MemoryDetailModal from './MemoryDetailModal.vue'
import {
  formatTime, memoryVerdictLabel, VERDICT_SEMANTICS,
  formatMetricValue, icClass, freqShort, freqCadence, freqSourceHint,
  metricCaliber, caliberShort, metricDirection,
} from '../../utils/alphaagent.js'

export default {
  name: 'ResearchSummary',
  components: {
    'memory-detail-modal': MemoryDetailModal,
  },
  data() {
    return {
      agent: agentStore,
      loading: false,
      exporting: false,
      pageJump: '',
      // 研究总结筛选档严格按交付阶段口径（2026-10-26）：夜段归档/冷轨等
      // 模式性档位已在服务端排除（stage_not/verdict_not），此处不再列出
      verdictOrder: [
        'production_approved',
        'validated',
        'candidate_approved',
        'train_passed',
        'promising',
        'near_miss',
        'revise_required',
        'rejected',
        'weak',
        'eval_error',
      ],
    }
  },
  computed: {
    summaryVerdictCounts() {
      return summaryView.counts.value
    },
    /** verdict → 一句话语义（Options API methods 只收函数，对象必须走 computed） */
    verdictSemantics() {
      return VERDICT_SEMANTICS
    },
    summaryFiltered() {
      return summaryView.filtered.value
    },
    /** 最新一份盲测报告的因子明细（ref IC vs 盲测 IC 对比） */
    blindReports() {
      const reports = (this.agent.blindTest && this.agent.blindTest.reports) || []
      const latest = reports.find(r => r.report && Array.isArray(r.report.factors)) || null
      if (!latest) return []
      return [{
        run_ts: latest.run_ts,
        report: latest.report,
        factors: latest.report.factors || [],
      }]
    },
    /** 未产出报告的盲测运行数（进行中/失败） */
    blindPendingCount() {
      const reports = (this.agent.blindTest && this.agent.blindTest.reports) || []
      return reports.filter(r => !r.report).length
    },
    totalPages() {
      return this.agent.summaryTotalPages
    },
    /** 页码列表：首尾常驻 + 当前页 ±1，间隙用 … 占位 */
    pageList() {
      const total = this.totalPages
      const cur = this.agent.summaryPage
      if (total <= 7) return Array.from({ length: total }, (_, i) => i + 1)
      const pages = [1]
      const lo = Math.max(2, cur - 1)
      const hi = Math.min(total - 1, cur + 1)
      if (lo > 2) pages.push('…')
      for (let p = lo; p <= hi; p++) pages.push(p)
      if (hi < total - 1) pages.push('…')
      pages.push(total)
      return pages
    },
  },
  mounted() {
    this.refresh()
    this.agent.loadBlindTest()
  },
  methods: {
    formatTime,
    memoryVerdictLabel,
    formatMetricValue,
    icClass,
    freqShort,
    freqCadence,
    freqSourceHint,
    facetText(entry) {
      const facets = entry.facets || []
      if (!facets.length) return '—'
      // 与记忆 family 口径一致：跨数据源组融合用 × 连接，单面/同组用 +
      return entry.is_fusion ? facets.join('×') : facets.join('+')
    },
    /** train 窗口 IC：新条目走 train_ic；老条目回退原 IC（非 val/submit 记录的 ic 即评估窗口 IC） */
    trainIc(entry) {
      const m = entry.metrics || {}
      if (m.train_ic != null) return m.train_ic
      return (entry.stage !== 'val' && entry.stage !== 'submit_factor') ? (m.ic ?? null) : null
    },
    /** val 窗口 IC：submit 上报的 val_ic，或 val 段评估记录的原 IC */
    valIc(entry) {
      const m = entry.metrics || {}
      if (m.val_ic != null) return m.val_ic
      return entry.stage === 'val' ? (m.ic ?? null) : null
    },
    icWindowHint(entry, which) {
      const v = which === 'train' ? this.trainIc(entry) : this.valIc(entry)
      if (v == null) return '无该窗口 IC 记录'
      const m = entry.metrics || {}
      return m[which === 'train' ? 'train_ic' : 'val_ic'] != null
        ? (which === 'train' ? 'train 窗口 IC' : 'val 窗口 IC')
        : '回退自该评估记录的窗口 IC'
    },
    blindIcHint(entry) {
      const m = entry.metrics || {}
      if (m.test_ic == null) return '未走过提交（盲测段对挖掘循环锁死，提交时才现算）'
      const ret = m.test_ic_retention
      return ret != null ? `盲测保留比 ${(ret * 100).toFixed(0)}%（vs train IC）` : '盲测段 IC（2025+）'
    },
    /** 「年化超额」这一格的值 + 口径标签（缺陷 GO）。
     *
     * 读侧已由后端 `annotate_metric_calibers` 按口径登记表补齐规范键与 `_source`，
     * 所以这里**只读规范键**——原来那条 `?? long_group_annual_excess_return` 手写回落链
     * 会让「毛值十分组」和「引擎组合净值」在同一列长得一模一样（存量 486 条只有毛值），
     * 而服务端排序按登记表把两者混在一把尺子上。
     */
    excessCaliber(entry) {
      return metricCaliber(entry.metrics, 'annualized_excess_return')
    },
    excessHint(entry) {
      const c = this.excessCaliber(entry)
      if (!c) return '该条目没有年化超额读数（多数评估段不算组合净值）'
      const parts = [c.hint || '口径未登记']
      if (c.suspect) parts.push('⚠ |超额| > 300%/年：短窗口年化把几天涨幅放大，属退化读数，不能当超额读')
      return parts.join('；')
    },
    /** 「这个年化超额的方向是谁定的」（缺陷 KU，docs §70.192）。
     *
     * 三档年化超额的**符号约定不同**：交付门禁取 train 段 IC（KR，诚实样本外），
     * 十分位与毛值十分组取被评估窗口自己的 IC（KS/KT，样本内抽「更好的那一边」，
     * 读数因此偏乐观；KS 存量 1,755 条里 467 条 = 26.6% 实为反向组）。
     * 键由写侧落库、后端按 `DIRECTION_CALIBERS` 登记表补规范键；2026-12 之前的
     * 存量记录**没有**这个键 ⇒ 返回 null，不显示、不猜（方向不可反推）。
     */
    excessDirection(entry) {
      return metricDirection(entry.metrics, 'annualized_excess_return')
    },
    /** 「年化收益」这一格的方向（缺陷 KV，§70.193）。
     *
     * 绝对年化与超额取的是**同一侧**的收益，`direction=-1` 时那一侧是最低分组/Q1
     * ⇒ 不带标签的「年化 +30%」会被读成「高分侧赚了 30%」。存量 1,817 条带年化的
     * 记录里 467 条（25.7%）站在反向那一边，带方向键的 0 条 ⇒ 旧记录返回 null。
     */
    retDirection(entry) {
      return metricDirection(entry.metrics, 'annualized_return')
    },
    /** 「组合年换手」这一格的值 + 口径标签（缺陷 GQ）。
     *
     * 后端 `_flatten_backtest_metrics` 已经把这个键的两套单位分开了：
     * 规范键 `annual_turnover` 现在只放「年化单边换手」（每次调仓单边换手 × 244/持有天数），
     * 存量记录的日频旧值保留原值但带 `annual_turnover_flag = daily_caliber`。
     * 所以这里只读规范键，不自己写 `?? daily_side_turnover` 的回落链——那会让
     * 「日 0.19」和「年 46」在同一列长得一模一样，差着 244 倍。
     */
    turnoverCaliber(entry) {
      const c = metricCaliber(entry.metrics, 'annual_turnover')
      if (!c) return null
      // flag 与 suspect 在这里重新定义：超额那列的 suspect 是 |值|>300% 的短窗退化读数，
      // 换手这列的「可疑」是「名字说年、值说日」（缺陷 GQ）——两列口径不同，不能共用标记。
      return { ...c, legacyDaily: c.flag === 'daily_caliber', suspect: c.flag === 'daily_caliber' }
    },
    turnoverHint(entry) {
      const c = this.turnoverCaliber(entry)
      if (!c) return '该条目没有组合换手读数（多数评估段不算组合净值）'
      const parts = []
      if (c.suspect) {
        parts.push('⚠ 存量旧口径：这一格存的是**日频**单边换手（键名说年、值说日），'
          + '年化约 ×244/持有天数，不能当年换手读；要真年换手需重跑落库')
      } else {
        parts.push('年化单边换手（每次调仓单边换手 × 244/持有天数）；口径：'
          + (c.hint || caliberShort(c.source) || '未登记'))
      }
      const daily = entry.metrics?.daily_side_turnover
      if (daily != null) {
        // 缺陷 LC（§70.200）：日频这一列同样有口径（十分位腿 per_trading_day / 存量
        // legacy_daily / 上游 payload），只贴裸数字等于把三种来源写成同一个量。
        const dsrc = entry.metrics?.daily_side_turnover_source
        parts.push(`同记录的日频单边换手 ${daily}`
          + `（口径：${dsrc ? (caliberShort(dsrc) || dsrc) : '未标'}）`)
      }
      return parts.join('；')
    },
    /** 派生四列（夏普 / 超额夏普 / 最大回撤 / 日重叠）的值 + 口径标签（缺陷 LA，§70.198）。
     *
     * 后端的写侧（缺陷 KW）早已把这四列的 `*_source` 随读数落库、`_portfolio_view`
     * 也把它们摊进 `caliber`，但这个页面四格一直只渲染**裸数字**：同一列里
     * `engine_gate`（引擎净值，含成本/拒单/整手）、`topn_portfolio`（top-N 净值）、
     * `quantile_top_group`（十分位组内，无整手/无拒单）是三个不同的量，差着成本，
     * 不带标签读不出这一格是谁（纪律 91/198 同族——写进库 ≠ 能被读到）。
     * 缺 `_source` 返回 null ⇒ 存量记录不显示角标、不猜（与 KU/KV/KZ 同一条规则）。
     */
    derivedCaliber(entry, canonical) {
      return metricCaliber(entry.metrics, canonical)
    },
    derivedHint(entry, canonical, label) {
      const c = this.derivedCaliber(entry, canonical)
      if (!c) return `${label}：该条目没有组合层读数（多数评估段不算组合净值）`
      if (!c.source) {
        return `${label}：口径未标（该条目在口径登记表之前落库，来源不可反推，要标签需重跑）`
      }
      return `${label}口径：${c.hint || caliberShort(c.source)}`
    },
    stageLabel(stage) {
      // 指标来自挖掘循环内的评估段；盲测段（真正的 OOS）刻意不回流记忆，防止多重检验污染
      // evaluate_factor=独立评估工具调用；submit_factor=提交链路；full=全窗口评估；
      // night_summary=夜间 harness 直驱会话的研究结论归档（conclusion/metrics 是夜段汇总，非逐因子 IC）
      return {
        train: '训练段',
        val: '验证段',
        test: '盲测段',
        evaluate_factor: 'Profile 评估',
        submit_factor: '提交链路',
        full: '全窗口',
        night_summary: '夜段归档',
      }[stage] || stage || '—'
    },
    sourceLabel(entry) {
      // 产出通道推导（2026-10-26 用户定调）：harness冷门 / harness挖掘 / harness研报 /
      // agentscope挖掘 / agentscope研报 / harness·夜段归档。纯展示派生，不回扫、不改数据。
      // 区分信号：verdict=cold_*（冷轨铁证）、stage=night_summary、last_run_id 批次名
      //（harness 导入批次含 'harness' 或 night20 前缀；agentscope 为 12hex/overnight_*）。
      const v = entry.verdict
      if (v === 'cold_approved' || v === 'cold_dead') return 'harness·冷门'
      if (entry.stage === 'night_summary') return 'harness·夜段归档'
      const mode = entry.research_mode || ''
      const isReport = mode.startsWith('report')
      const rid = entry.last_run_id || ''
      const isHarness = rid.includes('harness') || /^night20/.test(rid)
      if (isHarness) return isReport ? 'harness·研报' : 'harness·挖掘'
      if (rid) return isReport ? 'agentscope·研报' : 'agentscope·挖掘'
      return '—'
    },
    async refresh() {
      this.loading = true
      try {
        await agentStore.loadSummaryPage()
      } finally {
        this.loading = false
      }
    },
    /** 导出当前筛选（状态）/排序下的全部条目：后端单次 limit 上限 500，循环取全量 */
    async exportSummary() {
      if (this.exporting) return
      this.exporting = true
      try {
        const pageSize = 500
        const out = []
        let offset = 0
        for (;;) {
          const params = new URLSearchParams({
            limit: String(pageSize),
            offset: String(offset),
            sort: this.agent.summarySortKey,
            dir: String(this.agent.summarySortOrder),
            t: String(Date.now()),
          })
          if (this.agent.summaryVerdictFilter) params.set('verdict', this.agent.summaryVerdictFilter)
          const payload = await api('/api/alphaagent/research-memory?' + params.toString())
          const entries = payload.entries || []
          out.push(...entries)
          const total = payload.total || out.length
          offset += entries.length
          if (!entries.length || out.length >= total) break
        }
        if (!out.length) {
          alert('当前筛选下没有可导出的条目')
          return
        }
        const num = v => (v === null || v === undefined || Number.isNaN(Number(v))) ? '' : Number(v)
        const cols = ['更新时间', '因子名称', '中台ID', '状态', '阶段', '训练IC', '验证IC', '盲测IC', 'ICIR', '覆盖率', '换手(截面自相关)',
                      '年化超额', '年化超额口径', '年化超额方向', '夏普', '夏普口径', '超额夏普', '超额夏普口径',
                      '年化收益', '年化收益方向', '最大回撤', '最大回撤口径', '组合年换手', '组合年换手口径',
                      '日重叠', '日重叠口径', '单调性',
                      '评估次数', '调仓', '研究档位', '数据面', '结论/拒绝原因', 'run_id']
        const data = out.map(e => [
          formatTime(e.updated_at), e.factor_name || '', e.factor_uid || '',
          memoryVerdictLabel(e.verdict), this.stageLabel(e.stage),
          num(this.trainIc(e)), num(this.valIc(e)), num(e.metrics?.test_ic),
          num(e.metrics?.icir),
          num(e.metrics?.coverage ?? e.metrics?.factor_coverage),
          num(e.metrics?.cs_pearson_autocorr),
          num(this.excessCaliber(e)?.value),
          this.excessCaliber(e)?.source || '',
          this.excessDirection(e)?.source || '',
          num(e.metrics?.sharpe), this.derivedCaliber(e, 'sharpe')?.source || '',
          num(e.metrics?.excess_sharpe), this.derivedCaliber(e, 'excess_sharpe')?.source || '',
          num(e.metrics?.annualized_return),
          this.retDirection(e)?.source || '',
          num(e.metrics?.max_drawdown), this.derivedCaliber(e, 'max_drawdown')?.source || '',
          num(this.turnoverCaliber(e)?.value),
          this.turnoverCaliber(e)?.source || '',
          num(e.metrics?.daily_overlap), this.derivedCaliber(e, 'daily_overlap')?.source || '',
          num(e.metrics?.monotonicity), e.attempts || 1,
          e.rebalance_freq || '', e.research_mode || '',
          this.facetText(e), e.conclusion || e.error || '', e.last_run_id || '',
        ])
        const suffix = this.agent.summaryVerdictFilter ? '_' + this.agent.summaryVerdictFilter : ''
        const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '')
        downloadCsv(`research_summary${suffix}_${ts}.csv`, cols, data)
      } catch (e) {
        alert('导出失败: ' + (e.message || e))
      } finally {
        this.exporting = false
      }
    },
    /** 手动输入页码跳转：钳制到 1..totalPages，非法输入忽略 */
    async jumpToPage() {
      const p = parseInt(this.pageJump, 10)
      this.pageJump = ''
      if (!Number.isFinite(p)) return
      const target = Math.min(Math.max(p, 1), this.agent.summaryTotalPages || 1)
      await this.agent.setSummaryPage(target)
    },
  },
}
</script>
