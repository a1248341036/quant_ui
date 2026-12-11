<template>
  <div class="ml-ops">
    <div class="card">
      <div class="card-head">
        <h3>ML 组合运营</h3>
        <button class="ghost" type="button" :disabled="loading" @click="load">
          <span v-if="loading" class="spinner"></span>{{ loading ? '加载中…' : '刷新' }}
        </button>
      </div>
      <p v-if="error" class="err left">{{ error }}</p>

      <template v-if="ops">
        <!-- ── 周节奏四卡 ── -->
        <div class="cards">
          <div class="metric">
            <div class="label">分数截止日</div>
            <div class="value">{{ ops.score?.date_max || '—' }}</div>
          </div>
          <div class="metric">
            <div class="label">覆盖股票 / 天数</div>
            <div class="value">{{ ops.score?.n_codes ?? '—' }} / {{ ops.score?.days ?? '—' }}</div>
          </div>
          <div class="metric">
            <div class="label">下次分数更新（周五收盘后）</div>
            <div class="value">{{ ops.weekly_rhythm?.next_score_update || '—' }}</div>
          </div>
          <div class="metric">
            <div class="label">下次调仓（周一开盘）</div>
            <div class="value">{{ ops.weekly_rhythm?.next_rebalance || '—' }}</div>
          </div>
        </div>

        <!-- ── 生效分数 ── -->
        <div class="card sub">
          <h4>当前生效分数</h4>
          <p v-if="ops.score?.error" class="err left">分数概况加载失败：{{ ops.score.error }}</p>
          <table v-else-if="ops.score?.exists">
            <tbody>
              <tr>
                <th>来源训练</th>
                <td>
                  <template v-if="ops.score.source_rule === 'single_source'">
                    {{ ops.score.source_train_id }}<span class="muted">（同期 {{ ops.score.source_rows_in_range?.toLocaleString() ?? '—' }} 行全池分数 · 行数比 {{ ops.score.rows_ratio ?? '—' }}）</span>
                  </template>
                  <template v-else>
                    <span class="badge warn">不可判定</span><span v-if="typeof ops.score.source_n_scores_files === 'number'" class="muted">（{{ ops.score.source_n_scores_files }} 份 scores.parquet 全部核对过）</span>
                  </template>
                </td>
              </tr>
              <tr v-if="ops.score.source_note">
                <th>{{ ops.score.source_rule === 'single_source' ? '判定依据' : '为什么不可判定' }}</th>
                <td :class="ops.score.source_rule === 'single_source' ? '' : 'warn-text'">{{ ops.score.source_note }}</td>
              </tr>
              <tr v-if="ops.score.source_candidates?.length > 1">
                <th>最接近的 run</th>
                <td class="muted">
                  <span v-for="(c, i) in ops.score.source_candidates.slice(1)" :key="c.train_id">
                    <template v-if="i"> · </template>{{ c.train_id }} 覆盖 {{ (c.pair_coverage * 100).toFixed(1) }}%
                  </span>
                </td>
              </tr>
              <tr><th>日期覆盖</th><td>{{ ops.score.date_min }} ~ {{ ops.score.date_max }}（{{ ops.score.days }} 个交易日）</td></tr>
              <tr><th>股票数</th><td>{{ ops.score.n_codes }} 只 / 最新日 {{ ops.score.latest_day_codes ?? '—' }} 只（其中 {{ ops.score.latest_day_priced ?? '—' }} 只有收盘价）</td></tr>
              <tr>
                <th>低价过滤（≤{{ ops.score.filter_low_price_threshold ?? '?' }} 元）</th>
                <td>
                  <span :class="lowPrice.cls">{{ lowPrice.text }}</span>
                  <span v-if="lowPrice.note" class="muted">　{{ lowPrice.note }}</span>
                  <div v-if="lowPrice.state === 'unknown'" class="warn-text" style="margin-top:2px">
                    {{ lowPrice.title }}
                  </div>
                </td>
              </tr>
            </tbody>
          </table>
          <p v-else class="muted">pred_demo.parquet 不存在——先完成一次训练并推送分数</p>
        </div>

        <!-- ── 最新名单 ── -->
        <div class="card sub">
          <h4>最新主板名单 <span class="muted">（{{ ops.watchlist?.score_date }} · 池 {{ ops.watchlist?.pool_size }} 只 · {{ lotHeadline.text }}）</span></h4>
          <p v-if="ops.watchlist?.price_note" class="muted" style="margin:2px 0 0">{{ ops.watchlist.price_note }}</p>
          <table v-if="ops.watchlist?.items?.length">
            <thead><tr><th>#</th><th>代码</th><th>分数</th><th>收盘</th><th>一手金额</th><th>≤{{ ops.watchlist?.lot_budget ?? '?' }}元/手</th></tr></thead>
            <tbody>
              <tr v-for="it in ops.watchlist.items" :key="it.code">
                <td>{{ it.rank }}</td>
                <td><b>{{ it.code }}</b></td>
                <td>{{ it.score.toFixed(4) }}</td>
                <td>{{ it.close ?? '—' }}</td>
                <td>{{ it.lot_amount ?? '—' }}</td>
                <td><span :class="affordableCell(it).cls" :title="affordableCell(it).title">{{ affordableCell(it).text }}</span></td>
              </tr>
            </tbody>
          </table>
          <p v-else class="muted">暂无可出名单</p>
          <p v-if="lotHeadline.warn" class="warn-text" style="margin-top:4px">{{ lotHeadline.title }}</p>
          <p class="muted" style="margin-top:6px">执行：周一开盘按序每只一手；无创业板/科创板权限，本表仅含沪深主板。</p>
        </div>

        <!-- ── 模拟盘对照 ── -->
        <div class="card sub">
          <h4>模拟盘对照</h4>
          <p v-if="ops.paper_accounts?.[0]?.error" class="err left">模拟盘读取失败：{{ ops.paper_accounts[0].error }}</p>
          <table v-else-if="ops.paper_accounts?.length">
            <thead><tr><th>账户</th><th>池/频率/TopN</th><th>状态</th><th>权益</th><th>累计盈亏</th><th>持仓</th><th>起始日</th></tr></thead>
            <tbody>
              <tr v-for="a in ops.paper_accounts" :key="a.id">
                <td>#{{ a.id }} {{ a.name }}</td>
                <td>{{ a.universe }} · {{ a.freq }} · {{ a.top_n }}</td>
                <td>{{ a.status }}</td>
                <td>{{ fmt(a.equity) }}</td>
                <td :class="(a.pnl ?? 0) >= 0 ? 'pos' : 'neg'">{{ fmt(a.pnl) }}（{{ a.pnl_pct ?? 0 }}%）</td>
                <td>{{ a.n_positions ?? '—' }}</td>
                <td>{{ a.start_date || '—' }}</td>
              </tr>
            </tbody>
          </table>
          <p v-else class="muted">无 pred 因子驱动的模拟盘账户</p>
        </div>

        <!-- ── 训练历史 ── -->
        <div class="card sub">
          <h4>训练历史 <span class="muted">（详见 AlphaAgent → ML 组合面板）</span></h4>
          <table v-if="ops.trainings?.length">
            <thead><tr><th>训练</th><th>方案</th><th :title="'特征数 · 有效折数（OOS 真正用上的折）。切出折数含退化折（没有一条 OOS 预测），有效折数才是 OOS IC 的样本量；读不出印「有效未测」，不回落切出折数'">特征 · 折</th><th :title="'这条训练的 OOS IC / ICIR 是按几日的前向标签算的（`--label-days`）。不同持有周期的 IC 不是同一把尺子，不可同列比大小；读不出印「周期未知」，不回落 5 日'">持有周期</th><th>OOS IC</th><th>ICIR</th><th :title="'IC 有没有离开 0：只认重叠感知的 HAC z；带 * 的 iid z（= ICIR × √天数）是 iid 假设下的读数，label_days>1 时系统性偏大，不参与判读'">显著性</th><th :title="'保留比 = 样本外 IC / 挖掘段 IC。可读子集优先；带 * 的是旧口径全量均值（含分母近零的行，>100% 不代表增强）'">衰减保留</th><th>Gate</th><th>状态</th></tr></thead>
            <tbody>
              <tr v-for="t in ops.trainings" :key="t.train_id" :class="{ current: t.train_id === ops.score?.source_train_id }">
                <td>{{ t.train_id }}</td>
                <td>{{ t.scheme_label || t.scheme || '—' }}</td>
                <td
                  :class="{ neg: foldCell(t).warn }"
                  :title="foldCell(t).title"
                >{{ t.n_features ?? '—' }} · {{ foldCell(t).text }}</td>
                <td
                  :class="{ neg: horizonCell(t).warn }"
                  :title="horizonCell(t).title"
                >{{ horizonCell(t).text }}</td>
                <td>{{ num(t.oos_ic_mean) }}</td>
                <td>{{ num(t.oos_ic_ir) }}</td>
                <td
                  :class="{ neg: icSig(t).warn }"
                  :title="icSig(t).title"
                >{{ icSig(t).text }}</td>
                <td
                  :class="{ neg: decayRetention(t).warn }"
                  :title="decayRetention(t).title"
                >{{ decayRetention(t).text }}</td>
                <td><span :class="gateCell(t).state === 'passed' ? 'badge ok' : 'badge'" :title="gateCell(t).title">{{ gateCell(t).text }}</span></td>
                <td>{{ t.status }}</td>
              </tr>
            </tbody>
          </table>
          <p v-if="icSigMix.text" class="muted warn-line">{{ icSigMix.text }}</p>
          <p v-if="horizonMix.text" class="muted warn-line">{{ horizonMix.text }}</p>
          <p v-else-if="!ops.trainings?.length" class="muted">暂无训练记录</p>
          <p v-else class="muted">训练记录按落盘时间倒序；同一持有周期才可横向比 IC。</p>
        </div>
      </template>
    </div>
  </div>
</template>

<script>
import { api } from '../../utils/api.js'
import {
  decayRetentionText, foldCountsText, gateCell as gateCellOf, icSignificanceText,
  trainHorizonMixNote, trainHorizonText, affordableLotCell, watchlistLotText, lowPriceFilterText,
} from '../../utils/format.js'

export default {
  name: 'MlOpsPanel',
  data() {
    return { ops: null, loading: false, error: '' }
  },
  computed: {
    /** 表里混了几种持有周期的提示（缺陷 OI / §70.274；纪律 357 的读侧落地）。 */
    horizonMix() {
      return trainHorizonMixNote(this.ops?.trainings || [])
    },
    /**
     * 「显著性」那一列的整表提示（缺陷 ON / §70.278）。全表一列都没有 HAC `z` 时必须说话：
     * 那种情况下每个格子都是 `iid z …*`，读者很容易把 `*` 当成脚注而不是「不可判读」。
     */
    icSigMix() {
      const rows = this.ops?.trainings || []
      const cells = rows.map(r => icSignificanceText(r))
      const withHac = cells.filter(c => c.verdict === 'significant' || c.verdict === 'judged_flat').length
      const iidOnly = cells.filter(c => c.verdict === 'iid_only').length
      if (!rows.length) return { text: '', warn: false }
      if (withHac > 0) {
        return {
          text: `表内 ${withHac}/${rows.length} 行有重叠感知 z（可判读），`
            + `${iidOnly} 行只有 iid z（带 *，不参与判读）`,
          warn: false,
        }
      }
      if (iidOnly > 0) {
        return {
          text: `表内 ${iidOnly}/${rows.length} 行只有 iid z（= ICIR×√天数，带 *）：`
            + '这些 run 落在 §70.244 之前，落盘时没有重叠感知的显著性'
            + ' ⇒ 本列**判不动**，不能读成「显著」也不能读成「不显著」',
          warn: true,
        }
      }
      return { text: `表内 ${rows.length} 行都没有 IC 显著性读数（未测 ≠ 不显著）`, warn: true }
    },
    /** 「最新名单」头部那句话走唯一实现（缺陷 OL / §70.276：合计必须带分母）。 */
    lotHeadline() {
      return watchlistLotText(this.ops?.watchlist || {})
    },
    /** 「低价过滤」三态走唯一实现（缺陷 OM / §70.277：阈值与分母都来自后端下发）。 */
    lowPrice() {
      return lowPriceFilterText(this.ops?.score || {})
    },
  },
  mounted() { this.load() },
  methods: {
    async load() {
      this.loading = true
      this.error = ''
      try {
        this.ops = await api('/api/alphaagent/stacking/ops')
      } catch (e) {
        this.error = '加载失败: ' + e.message
      } finally {
        this.loading = false
      }
    },
    fmt(v) {
      return v == null ? '—' : Number(v).toLocaleString(undefined, { maximumFractionDigits: 2 })
    },
    num(v) {
      return v == null ? '—' : Number(v).toFixed(4)
    },
    /** 「衰减保留」那一格走唯一实现（缺陷 OD / §70.269）。 */
    decayRetention(row) {
      return decayRetentionText(row)
    },
    /** 「持有周期」那一格走唯一实现（缺陷 OI / §70.274）。 */
    horizonCell(row) {
      return trainHorizonText(row)
    },
    /**
     * 「特征 · 折」那一格走唯一实现（缺陷 OO / §70.279）。修前印 `n_features / n_folds`：
     * 分母是**切出折数**，真语料 38/97 份高于有效折数（36 份 2→1、2 份 3→2），
     * 且用 `/` 把两个不同母体的计数拼成比值形状。
     */
    foldCell(row) {
      return foldCountsText(row)
    },
    /** 「Gate」那一格走唯一实现（未测 ≠ 未过）。 */
    gateCell(row) {
      return gateCellOf(row)
    },
    /** 「显著性」那一格走唯一实现（缺陷 ON / §70.278：不认 `ICIR×√天数`）。 */
    icSig(row) {
      return icSignificanceText(row)
    },
    /** 「≤预算元/手」那一格走唯一实现（缺陷 OL / §70.276：没价 ≠ 买不起）。 */
    affordableCell(it) {
      return affordableLotCell(it, this.ops?.watchlist?.lot_budget)
    },
  },
}
</script>

<style scoped>
.ml-ops .card-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.ml-ops .card.sub { margin-top: 14px; }
.ml-ops h4 { margin: 0 0 8px; font-size: 14px; }
.ml-ops table { width: 100%; border-collapse: collapse; font-size: 13px; }
.ml-ops th, .ml-ops td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--border, #e5e7eb); }
.ml-ops thead th { color: var(--muted, #6b7280); font-weight: 600; font-size: 12px; }
.ml-ops tr.current td { background: var(--accent-weak, rgba(59,130,246,.08)); }
.ml-ops .badge { display: inline-block; padding: 1px 8px; border-radius: 10px; font-size: 12px; background: var(--muted-weak, #f3f4f6); }
.ml-ops .badge.ok { color: #047857; background: rgba(16,185,129,.12); }
.ml-ops .badge.bad { color: #b91c1c; background: rgba(239,68,68,.12); }
.ml-ops .badge.warn { color: #b45309; background: rgba(245,158,11,.14); }
.ml-ops .warn-text { color: #b45309; }
.ml-ops .pos { color: #047857; }
.ml-ops .neg { color: #b91c1c; }
.ml-ops .left { text-align: left; }
/* 混口径提示行：不是错误，但比正文更重要（§70.274）。 */
.ml-ops .warn-line { color: #b45309; margin: 6px 0 0; font-size: 12px; }
</style>
