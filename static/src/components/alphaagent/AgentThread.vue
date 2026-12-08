<template>
  <main class="agent-main">
    <header class="agent-header">
      <div class="agent-title">
        <span class="agent-orb">✦</span>
        <div>
          <h1>{{ agent.current ? runTitle(agent.current) : 'AlphaAgent 研究助手' }}</h1>
          <p v-if="agent.current" class="agent-subtitle">
            {{ statusLabel(agent.current.status) }} · {{ agent.events.length }} 条事件
          </p>
          <p v-else class="agent-subtitle">让 Agent 自主提出、评估和筛选因子</p>
        </div>
      </div>
      <div class="header-actions">
        <div class="mode-toggle">
          <button :class="{active: agent.agentMode==='research'}" @click="agent.switchAgentMode('research')">研究</button>
          <button :class="{active: agent.agentMode==='normal'}" @click="agent.switchAgentMode('normal')">普通</button>
          <!-- 研报档（research_mode=report）：与左两个按钮语义不同（它们切视图，本按钮 pin 启动
               档位），故加竖线区分 + 独立激活色。pin 后启动/默认研究都按 report 档走。 -->
          <button
            class="mode-report-btn"
            :class="{active: agent.reportPinned}"
            :disabled="agent.agentBusy"
            :title="agent.reportPinned
              ? '已选研报档：先按课题机制复现一个忠实因子，通过后再围绕该机制单维发散。再点一次取消，回到按数据面自动定档'
              : '选研报档启动：复现阶段喂机制卡、发散阶段用研报 RAG（点选后填课题或直接▶默认研究）'"
            @click="agent.toggleReportMode()"
          >研报</button>
        </div>
        <!-- 当前会话档位 chip：从 run 的 research_mode 来，Commands/脚本起的 report run 也能看出档位 -->
        <span v-if="agent.currentModeLabel" class="usage-chip mode-chip"
              :title="'当前会话研究档位（run 的 research_spec.research_mode）'">
          档位 · {{ agent.currentModeLabel }}
        </span>
        <span v-if="agent.agentBusy" class="activity-line"><i></i>{{ agent.currentActivity }}</span>
        <!-- 基础挖掘指标大盘 Chip -->
        <span v-if="agent.liveMetrics" class="usage-chip live-metrics"
              :title="liveMetricsTooltip(agent.liveMetrics)">
          ⏱ {{ agent.liveMetrics.wall_minutes }}m
          · 评估 {{ agent.liveMetrics.n_eval }}<template v-if="agent.liveMetrics.n_eval_val">+{{ agent.liveMetrics.n_eval_val }}val</template>
          · 提交 {{ agent.liveMetrics.n_submit }}
          · <span :class="{ 'lm-highlight': agent.liveMetrics.stored_candidate > 0 }">入库 {{ agent.liveMetrics.stored_candidate }}</span>
          · <span :class="{ 'lm-gold': agent.liveMetrics.stored_production > 0 }">晋升 {{ agent.liveMetrics.stored_production }}</span>
          · 思维链 {{ agent.liveMetrics.thinking_k_chars }}K
          <template v-if="agent.liveMetrics.n_tool_errors"> · <em class="lm-err">错 {{ agent.liveMetrics.n_tool_errors }}</em></template>
          <template v-if="agent.liveMetrics.dup_dead_end"> · <em class="lm-warn">死路 {{ agent.liveMetrics.dup_dead_end }}</em></template>
        </span>
        <!-- 最新提交与裁决动态独立 Chip（杜绝文本黏连与截断） -->
        <span v-if="agent.liveMetrics?.last_submit" class="usage-chip live-last-submit"
              :title="lastSubmitTooltip(agent.liveMetrics.last_submit)">
          <i class="last-submit-icon">🎯</i>
          <span class="last-submit-factor">{{ agent.liveMetrics.last_submit.factor }}</span>
          <span class="last-submit-sep">：</span>
          <span class="last-submit-verdict" :class="submitVerdictClass(agent.liveMetrics.last_submit)">
            {{ formatSubmitVerdict(agent.liveMetrics.last_submit) }}
          </span>
        </span>
        <span v-if="agent.usage.calls" class="usage-chip" title="本次 Agent 模型调用累计 usage">
          ↑ {{ formatTokens(agent.usage.input_tokens) }} · ↓ {{ formatTokens(agent.usage.output_tokens) }}
          <em v-if="agent.usage.cache_input_tokens">缓存 {{ formatTokens(agent.usage.cache_input_tokens) }}<template v-if="agent.usage.cache_hit_rate"> · 命中 {{ (agent.usage.cache_hit_rate * 100).toFixed(0) }}%</template></em>
          <em v-else>缓存未返回</em>
        </span>
        <span v-if="agent.current" class="live-status" :class="'live-' + agent.current.status">
          <i></i>{{ statusLabel(agent.current.status) }}
        </span>
        <button v-if="agent.canStopAgent" class="stop-btn" @click="agent.stopAgent">停止</button>
      </div>
    </header>

    <div ref="thread" class="agent-thread" @scroll="onThreadScroll">
      <div v-if="agent.agentMode==='normal' && !agent.events.length" class="normal-mode-panel">
        <h3>研究记忆（{{ agent.researchMemoryTotal }} 个）</h3>
        <p class="normal-mode-desc">查看和清理历史评估记忆。删除后 Agent 不再参考对应条目。</p>
        <div v-if="!agent.researchMemory.length && !agent.researchMemoryLoading" class="normal-mode-empty">暂无研究记忆</div>
        <div v-else-if="!agent.researchMemory.length" class="normal-mode-empty">加载中…</div>
        <div v-for="entry in agent.researchMemory" :key="entry.id" class="memory-entry-row">
          <div class="memory-entry-main" @click="agent.memoryDetail = entry">
            <strong>{{ entry.factor_name || 'unnamed' }}</strong>
            <span class="memory-verdict-tag" :class="'memv-' + entry.verdict">{{ memoryVerdictLabel(entry.verdict) }}</span>
            <small>{{ formatTime(entry.updated_at) }}</small>
          </div>
          <button class="memory-del-btn" title="删除此条目" @click.stop="agent.deleteMemoryEntry(entry)">×</button>
        </div>
        <div v-if="agent.researchMemoryHasMore" class="normal-mode-load-more">
          <button class="load-more-btn" :disabled="agent.researchMemoryLoading" @click="agent.loadMoreResearchMemory()">
            {{ agent.researchMemoryLoading ? '加载中…' : '加载更多（剩余 ' + (agent.researchMemoryTotal - agent.researchMemory.length) + ' 条）' }}
          </button>
        </div>
      </div>

      <div v-else-if="!agent.events.length" class="welcome">
        <div class="welcome-orb">✦</div>
        <h2>开始一次因子研究</h2>
        <p>描述你想研究的方向，或者让 Agent 自己探索。它会实时展示思考摘要、工具调用和评估结果。</p>
        <div class="suggestions">
          <button @click="agent.useSuggestion('从价量、动量和反转方向自主挖掘候选因子，并在训练集和验证集上检验。')">价量与动量</button>
          <button @click="agent.useSuggestion('重点研究成交量异常、流动性和波动率收缩，要求控制极端值和覆盖率。')">成交量与波动率</button>
          <button @click="agent.useSuggestion('检查已有因子库中的研究空白，提出不重复的 A 股日频因子。')">寻找研究空白</button>
        </div>
      </div>

      <!-- 渲染窗口：只把最近 visibleCount 条消息放进 DOM。长会话（51min+，数百条）
           全量渲染是卡顿主因之一；更早的消息按需展开。 -->
      <div v-if="hiddenCount > 0" class="load-more-btn-wrap" style="text-align:center">
        <button class="load-more-btn" @click="visibleCount += 300">
          展开更早的 {{ hiddenCount }} 条消息
        </button>
      </div>

      <div v-for="message in visibleTimeline" :key="message._uid" class="message-row" :class="'message-' + message.kind">
        <button v-if="message.text" class="msg-copy-btn" title="复制内容" @click="copyMessage(message.text)">⧉</button>
        <div v-if="message.kind === 'user'" class="user-bubble">{{ message.text }}</div>

        <div v-else-if="message.kind === 'assistant'" class="assistant-message">
          <div class="avatar agent-avatar">✦</div>
          <div class="message-body">
            <div class="message-author">AlphaAgent</div>
            <div class="message-text">{{ message.text }}</div>
          </div>
        </div>

        <details v-else-if="message.kind === 'thinking'" class="thinking-card">
          <summary><span class="thinking-icon">◌</span> {{ message.label }}<template v-if="message.long"> · <em class="think-trunc">{{ message.full.length }} 字符</em></template></summary>
          <pre>{{ message.text }}</pre>
          <div v-if="message.long" class="think-expand-row">
            <button class="think-expand-btn" @click="expandThinking(message)">展开全文</button>
            <button class="think-copy-btn" @click="copyMessage(message.full)" title="复制完整思考文本">复制全文</button>
          </div>
        </details>

        <details v-else-if="message.kind === 'tool_call'" class="tool-card">
          <summary>
            <span class="tool-icon">⚙</span>
            <span>{{ toolLabel(message.name) }}<b v-if="message.factorName"> · {{ message.factorName }}</b></span>
            <span class="tool-state">调用中 / 已提交</span>
          </summary>
          <div v-if="message.expression" class="tool-expression">{{ message.expression }}</div>
          <pre>{{ message.text }}</pre>
        </details>

        <div v-else-if="message.kind === 'tool_result'" class="result-card">
          <div class="result-head">
            <span class="result-icon" :class="{ bad: !message.ok }">{{ message.ok ? '✓' : '×' }}</span>
            <strong>{{ toolLabel(message.name) }}</strong>
            <strong v-if="message.factorName" class="result-factor">{{ message.factorName }}</strong>
            <span class="result-time" v-if="message.elapsed">{{ message.elapsed }}s</span>
          </div>
          <div v-if="message.expression" class="result-expression">{{ message.expression }}</div>
          <div class="result-metrics" v-if="message.metrics.length">
            <span v-for="metric in message.metrics" :key="metric">{{ metric }}</span>
          </div>
          <!-- 完整引擎回测结果 -->
          <details v-if="message.backtest" class="result-backtest">
            <summary>完整引擎回测 · {{ message.backtest.freq }} · TopN {{ message.backtest.top_n }} · 方向 {{ message.backtest.direction === 1 ? '多' : '空' }}</summary>
            <div class="backtest-metrics">
              <span :class="{neg: message.backtest.annual < 0}">年化 {{ pct(message.backtest.annual) }}</span>
              <span :class="{neg: message.backtest.excess < 0}">超额 {{ pct(message.backtest.excess) }}</span>
              <span>夏普 {{ fmt(message.backtest.sharpe) }}</span>
              <span :class="{neg: message.backtest.drawdown < -0.2}">回撤 {{ pct(message.backtest.drawdown) }}</span>
              <span>重合率 {{ fmt(message.backtest.overlap) }}</span>
              <span>胜率 {{ pct(message.backtest.winRate) }}</span>
            </div>
            <div v-if="message.backtest.byFreq" class="backtest-freq-grid">
              <div v-for="(f, freq) in message.backtest.byFreq" :key="freq" class="backtest-freq-item">
                <strong>{{ freq }}</strong>
                <span :class="{neg: f.annualized_return < 0}">年化 {{ pct(f.annualized_return) }}</span>
                <span :class="{neg: f.annualized_excess_return < 0}">超额 {{ pct(f.annualized_excess_return) }}</span>
                <span>夏普 {{ fmt(f.sharpe) }}</span>
                <span>重合 {{ fmt(f.daily_overlap) }}</span>
              </div>
            </div>
            <div v-if="message.backtest.gateReasons?.length" class="backtest-gate">
              <span class="backtest-gate-label">门禁未通过：</span>
              <span v-for="r in message.backtest.gateReasons" :key="r" class="backtest-gate-reason">{{ r }}</span>
            </div>
          </details>
          <div v-if="message.text" class="result-note">{{ message.text }}</div>
        </div>

        <details v-else-if="message.kind === 'reviewer_thinking'" class="thinking-card reviewer-card">
          <summary><span class="thinking-icon">◌</span> FactorReviewer 审查中<template v-if="message.long"> · <em class="think-trunc">{{ message.full.length }} 字符</em></template></summary>
          <pre>{{ message.text }}</pre>
          <div v-if="message.long" class="think-expand-row">
            <button class="think-expand-btn" @click="expandThinking(message)">展开全文</button>
            <button class="think-copy-btn" @click="copyMessage(message.full)" title="复制完整思考文本">复制全文</button>
          </div>
        </details>

        <div v-else-if="message.kind === 'review'" class="review-card" :class="'review-' + message.verdict">
          <div class="review-head">
            <strong>FactorReviewer</strong>
            <span>{{ reviewLabel(message.verdict) }}</span>
            <em>{{ message.novelty }} 新颖性</em>
          </div>
          <div class="review-canonical">{{ message.canonical }}</div>
          <ul v-if="message.reasons.length">
            <li v-for="reason in message.reasons" :key="reason">{{ reason }}</li>
          </ul>
          <div v-if="message.changes.length" class="review-changes">下一步：{{ message.changes.join('；') }}</div>
        </div>

        <div v-else class="system-message">
          <span>{{ message.text }}</span>
        </div>
      </div>

      <div v-if="agent.agentBusy" class="typing-row">
        <div class="avatar agent-avatar">✦</div>
        <div class="typing"><i></i><i></i><i></i></div>
        <span>{{ agent.liveActivity }}</span>
      </div>
    </div>

    <div class="composer-wrap" :class="{ collapsed: agent.composerCollapsed }">
      <template v-if="!agent.composerCollapsed">
        <div v-if="agent.error" class="composer-error">{{ agent.error }}</div>
        <div v-if="agent.agentBusy" class="activity-bar"><i></i><span>{{ agent.currentActivity }}</span></div>
        <div class="composer">
          <textarea
            v-model="agent.form.user_message"
            :disabled="agent.current?.status === 'stopping'"
            rows="3"
            :placeholder="composerPlaceholder"
            @keydown.ctrl.enter.prevent="agent.sendMessage"
            @keydown.meta.enter.prevent="agent.sendMessage"
          ></textarea>
          <div class="composer-bottom">
            <div v-if="agent.agentMode==='research'" class="composer-options">
              <div class="mode-switch" role="tablist" aria-label="评估档位">
                <span class="mode-auto-badge" :class="{ 'mode-report': agent.reportPinned }" :title="agent.effectiveModeHint">
                  {{ agent.effectiveModeLabel }}
                </span>
                <button class="threshold-btn" :class="{ active: agent.showThresholdModal }" :disabled="agent.agentBusy" title="编辑当前档位的挖掘/入库/回测门槛（保存后全链路生效）" @click="agent.openThresholdModal">{{ agent.researchSpecCustom ? '门槛·已改' : '门槛' }}</button>
              </div>
              <span class="composer-label-hint" :title="'本次评估使用的 label 列，随数据面组合自动切换'">{{ agent.form.label_col }}</span>
              <span class="cfg-opt-divider" aria-hidden="true"></span>
              <label class="composer-date">训练 <input v-model="agent.form.train_start" type="date" :disabled="agent.agentBusy" class="composer-date-input"> → <input v-model="agent.form.train_end" type="date" :disabled="agent.agentBusy" class="composer-date-input"></label>
              <label class="composer-date">验证 <input v-model="agent.form.val_start" type="date" :disabled="agent.agentBusy" class="composer-date-input"> → <input v-model="agent.form.val_end" type="date" :disabled="agent.agentBusy" class="composer-date-input"></label>
              <button
                class="cfg-adv-toggle"
                :class="{ open: showAdvanced }"
                title="调仓频率 / 并行评估数 / 种群批量筛选等高级参数"
                @click="showAdvanced = !showAdvanced"
              >⚙ 高级<span class="cfg-adv-arrow">{{ showAdvanced ? '▴' : '▾' }}</span></button>
            </div>
            <div v-if="agent.agentMode==='research' && showAdvanced" class="composer-options composer-options-adv">
              <label class="composer-date" title="交付门禁的调仓频率：影响 engine_gate 回测与实盘可交易性判定；默认随档位（短周期=weekly，慢信号=monthly）">调仓 <select v-model="agent.form.rebalance_freq" :disabled="agent.agentBusy" class="composer-date-input" @change="agent.syncInferredMode()">
                <option value="">自动</option>
                <option value="daily">日</option>
                <option value="weekly">周</option>
                <option value="monthly">月</option>
              </select></label>
              <label class="composer-date" title="每轮并行评估数（train/val 同时算多少个因子）；上限受机器 CPU/内存约束。每轮候选总数在「门槛」弹窗的搜索策略里配置">并发 <select v-model.number="agent.form.max_parallel_eval" :disabled="agent.agentBusy" class="composer-date-input">
                <option :value="6">×6</option>
                <option :value="12">×12</option>
                <option :value="16">×16</option>
                <option :value="24">×24</option>
              </select></label>
              <label class="composer-date" title="种群批量筛选：每轮一次参数网格扫描（propose_population）；关闭则仅单点迭代">种群 <select v-model.number="agent.form.population_max" :disabled="agent.agentBusy" class="composer-date-input">
                <option :value="0">关</option>
                <option :value="12">×12</option>
                <option :value="24">×24</option>
                <option :value="36">×36</option>
              </select></label>
            </div>
            <div v-if="agent.agentMode==='research'" class="facet-panel" title="数据面聚焦：多选后 Agent 优先探索所选面的因子与跨面融合（选中非价量面会自动载入对应列族）">
              <div class="facet-panel-head">
                <span class="facet-label">数据面</span>
                <span v-if="!(agent.form.focus_facets || []).length" class="facet-hint">未选 = 不限（Agent 自主探索）</span>
                <span v-else-if="(agent.form.focus_facets || []).length >= 2" class="facet-hint fusion">已聚焦 {{ (agent.form.focus_facets || []).length }} 面，可跨面融合</span>
                <span v-else class="facet-hint">单面聚焦：表达式应触及该面列族</span>
                <button v-if="(agent.form.focus_facets || []).length" class="facet-clear" :disabled="agent.agentBusy" @click="agent.form.focus_facets = []">清除</button>
              </div>
              <div class="facet-chips">
                <button
                  v-for="f in agent.focusFacetOptions"
                  :key="f.key"
                  class="facet-chip"
                  :class="{ active: (agent.form.focus_facets || []).includes(f.key) }"
                  :disabled="agent.agentBusy"
                  :title="f.hint"
                  @click="agent.toggleFocusFacet(f.key)"
                >{{ f.label }}</button>
              </div>
            </div>
            <div v-if="agent.agentMode==='research'" class="board-filter-panel" title="板块过滤：剔除后该板块股票不参与因子评估与入库（投资者准入要求）">
              <span class="board-filter-label">剔除板块</span>
              <label class="board-check"><input type="checkbox" v-model="agent.form.exclude_bse" :disabled="agent.agentBusy"> 北交所</label>
              <label class="board-check"><input type="checkbox" v-model="agent.form.exclude_kechuang" :disabled="agent.agentBusy"> 科创板</label>
              <label class="board-check"><input type="checkbox" v-model="agent.form.exclude_chinext" :disabled="agent.agentBusy"> 创业板</label>
            </div>
            <div class="composer-actions">
              <button v-if="agent.agentMode==='research'" class="spec-toggle" :class="{ active: agent.showResearchSpec }" :disabled="agent.agentBusy" @click="agent.showResearchSpec = !agent.showResearchSpec">研究规范</button>
              <button v-if="agent.agentMode==='research' && !agent.current" class="spec-toggle quick-start-btn" :disabled="agent.agentBusy" @click="agent.startDefaultResearch" title="使用默认研究规范和提示词立即启动">▶ 默认研究</button>
              <button class="composer-collapse-btn" title="收起对话框" @click="agent.composerCollapsed = true">▾</button>
              <button class="send-btn" :disabled="agent.current?.status === 'stopping' || !agent.form.user_message.trim()" @click="agent.sendMessage" :title="composerActionTitle">
                <span>{{ agent.agentBusy || agent.current ? '↵' : '↑' }}</span>
              </button>
            </div>
          </div>
        </div>
        <div v-if="agent.showResearchSpec" class="research-spec-editor">
          <div class="research-spec-head">
            <strong>ResearchSpec · {{ agent.effectiveModeLabel }}</strong>
            <div>
              <span v-if="agent.researchSpecCustom" class="research-spec-custom" title="该模式门槛文件已自定义保存，运行/晋升全链路生效">已自定义</span>
              <span v-if="agent.researchSpecDirty" class="research-spec-dirty" title="当前 JSON 与已保存门槛不一致">未保存</span>
              <span v-if="agent.specError" class="research-spec-error">{{ agent.specError }}</span>
              <span v-if="agent.specSavedAt" class="research-spec-saved" title="已写入该模式门槛文件">已保存 {{ formatTime(agent.specSavedAt) }}</span>
              <button title="保存当前 JSON 为该模式的门槛文件（全链路生效）" :disabled="agent.agentBusy || agent.researchSpecSaving" @click="agent.saveResearchSpec">
                {{ agent.researchSpecSaving ? '保存中…' : '保存门槛' }}
              </button>
              <button title="删除该模式门槛文件并恢复注册表默认" :disabled="agent.agentBusy" @click="agent.resetResearchSpec">恢复默认</button>
              <button class="research-spec-close" title="关闭研究规范" aria-label="关闭研究规范" @click="agent.showResearchSpec = false">×</button>
            </div>
          </div>
          <textarea v-model="agent.researchSpecText" :disabled="agent.agentBusy" spellcheck="false" aria-label="ResearchSpec JSON"></textarea>
        </div>
        <p class="composer-hint">AgentScope 实时事件 · 训练集评估 · 验证集检验 · FactorZoo 提交</p>
      </template>
      <button v-else class="composer-expand-bar" title="展开对话框" @click="agent.composerCollapsed = false">
        <span>输入消息…</span>
        <span class="composer-expand-arrow">▴</span>
      </button>
    </div>
  </main>
</template>

<script>
import { agentStore } from '../../store/alphaagent.js'
import { fmt, pct } from '../../utils/format.js'
import {
  runTitle, statusLabel, formatTokens, formatTime,
  toolLabel, reviewLabel, memoryVerdictLabel,
  SUBMIT_STAGE_LABELS,
  THINK_PREVIEW_LIMIT,
} from '../../utils/alphaagent.js'

export default {
  name: 'AgentThread',
  data() {
    return {
      agent: agentStore,
      showAdvanced: false,
      // 时间线渲染窗口大小：默认只渲染最近 150 条，向上按需展开
      visibleCount: 150,
    }
  },
  computed: {
    timeline() {
      return agentStore.timeline
    },
    visibleTimeline() {
      const all = agentStore.timeline
      return all.length > this.visibleCount ? all.slice(all.length - this.visibleCount) : all
    },
    hiddenCount() {
      return Math.max(0, agentStore.timeline.length - this.visibleCount)
    },
    composerPlaceholder() {
      if (agentStore.agentBusy) return '向当前 Agent 追加研究指令…（Ctrl/⌘ + Enter）'
      if (agentStore.current) return '从当前历史会话继续研究…（Ctrl/⌘ + Enter）'
      return '告诉 AlphaAgent 你想研究什么…（Ctrl/⌘ + Enter 发送）'
    },
    composerActionTitle() {
      if (agentStore.agentBusy) return '追加到当前研究会话'
      if (agentStore.current) return '从当前历史会话继续'
      return '启动研究'
    },
  },
  watch: {
    // store 发出滚动请求后执行实际滚动（store 不持有 DOM）
    'agent.scrollTick'() {
      this.$nextTick(() => this.scrollThread(agentStore.scrollForce))
    },
  },
  methods: {
    fmt,
    pct,
    runTitle,
    statusLabel,
    formatTokens,
    formatTime,
    toolLabel,
    reviewLabel,
    memoryVerdictLabel,
    onThreadScroll() {
      const el = this.$refs.thread
      if (!el) return
      agentStore.stickToBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 100
    },
    scrollThread(force = false) {
      const el = this.$refs.thread
      if (!el || (!force && !agentStore.stickToBottom)) return
      el.scrollTop = el.scrollHeight
    },
    async copyMessage(text) {
      try {
        await navigator.clipboard.writeText(String(text || ''))
      } catch (e) {
        const ta = document.createElement('textarea')
        ta.value = String(text || '')
        ta.style.cssText = 'position:fixed;left:-9999px'
        document.body.appendChild(ta)
        ta.select()
        document.execCommand('copy')
        document.body.removeChild(ta)
      }
    },
    expandThinking(message) {
      if (!message || !message.long) return
      // 展开 = 把完整文本替换进 DOM；再次点击收回为预览（text 无 full 冗余）。
      message.text = message.text === message.full ? message.text.slice(0, THINK_PREVIEW_LIMIT) + '\n…（已截断，展开查看全部）' : message.full
    },
    liveMetricsTooltip(m) {
      if (!m) return ''
      const lines = [
        '【实时挖掘指标概览】',
        `• 墙钟耗时：${m.wall_minutes || 0} 分钟`,
        `• 因子评估：训练段 ${m.n_eval || 0} 次${m.n_eval_val ? ` / 验证段 ${m.n_eval_val} 次` : ''}`,
        `• 提交审核：提交 ${m.n_submit || 0} 次 · 候选入库 ${m.stored_candidate || 0} · 正式晋升 ${m.stored_production || 0}`,
        `• 思维链量：${m.thinking_k_chars || 0} K 字符`,
      ]
      if (m.n_tool_errors) lines.push(`• 工具错误：${m.n_tool_errors} 次`)
      if (m.dup_dead_end) lines.push(`• 死路提醒：${m.dup_dead_end} 次`)
      return lines.join('\n')
    },
    lastSubmitTooltip(sub) {
      if (!sub) return ''
      const stage = SUBMIT_STAGE_LABELS[sub.verdict_stage] || ''
      const res = this.formatSubmitVerdict(sub)
      return `【最新提交因子】\n• 因子名称：${sub.factor || '—'}\n• 裁决结果：${res}${
        stage ? `\n• 卡在：${stage}` : ''
      }${sub.promotion_status ? `\n• 推广状态：${sub.promotion_status}` : ''}`
    },
    formatSubmitVerdict(sub) {
      if (!sub) return '未出结论'
      // 缺陷 MM（§70.223）：终局裁决走 verdict / verdict_stage 两个字段（后端唯一真源），
      // skipped_reason 只作旧轨迹（无 verdict）的兼容回落。
      const verdict = String(sub.verdict || '')
      const stage = String(sub.verdict_stage || '')
      if (verdict === 'production_approved') return '正式晋升'
      if (verdict === 'candidate_approved') return '入候选池'
      if (verdict === 'eval_error') return '评估未产出'
      if (verdict === 'revise_required') return '需改造'
      if (verdict === 'rejected') return SUBMIT_STAGE_LABELS[stage] || '未通过'
      const raw = String(sub.skipped || '')
      if (raw.includes('offline_orthogonality_failed')) return '正交超标'
      if (raw.includes('correlation_threshold')) return '正交超标'
      if (raw.includes('blind_test_failed')) return '盲测未过'
      if (raw.includes('stage_one_failed')) return '初筛未过'
      if (raw.includes('stage_two_failed')) return '精筛未过'
      if (raw.includes('engine_gate_failed')) return '回测未过'
      if (raw.includes('production_ingest_failed')) return '入库失败'
      if (raw.includes('candidate_stored')) return '入候选池'
      if (raw.includes('promoted')) return '正式晋升'
      if (raw === 'rejected') return '未通过'
      if (raw) return raw.length > 20 ? raw.slice(0, 18) + '…' : raw
      return '未出结论'
    },
    submitVerdictClass(sub) {
      if (!sub) return ''
      const verdict = String(sub.verdict || '')
      if (verdict === 'production_approved' || verdict === 'candidate_approved') return 'verdict-ok'
      if (verdict === 'rejected' || verdict === 'eval_error') return 'verdict-err'
      if (verdict === 'revise_required') return 'verdict-warn'
      const raw = String(sub.skipped || '')
      if (raw.includes('failed') || raw.includes('rejected') || raw.includes('error')) return 'verdict-err'
      return 'verdict-warn'
    },
  },
}
</script>
