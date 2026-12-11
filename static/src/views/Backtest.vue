<template>
  <div class="hold-tabs" style="margin-bottom:14px">
    <button :class="{active: btSub==='bt'}" @click="btSub='bt'">基础回测</button>
    <button :class="{active: btSub==='sweep'}" @click="btSub='sweep'">参数稳健性</button>
  </div>

  <!-- 基础回测 -->
  <template v-if="btSub==='bt'">
    <div class="card">
      <h3>回测参数</h3>
      <div class="form-section">
        <div class="form-section-title">标的与策略</div>
        <div class="form-grid">
          <label class="field"><span>股票池</span><select v-model="bt.universe"><option>科技TMT</option><option>全A主板</option><option>全部A股</option><option>沪深300+中证500+中证1000</option><option>ETF</option><option>场外基金</option></select></label>
          <label class="field wide" v-if="!bt.useAlphaFactor"><span>策略</span><strategy-select v-model="bt.strategy" :strategies="store.strategies" placeholder="选择策略"></strategy-select></label>
          <label class="field wide" v-if="bt.useAlphaFactor"><span>AlphaAgent 因子</span>
            <select v-model="bt.alphaFactorId" @change="onAlphaFactorChange">
              <option value="">— 选择因子 —</option>
              <option v-for="f in alphaFactors" :key="f.factor_id" :value="f.factor_id">{{f.name}} (IC={{fmt(f.metrics?.ic, 3)}}, ICIR={{fmt(f.metrics?.icir, 3)}})</option>
            </select>
          </label>
          <label class="field" v-if="bt.useAlphaFactor"><span>因子库</span><select v-model="bt.alphaLibrary" @change="loadAlphaFactors"><option value="production">正式库</option><option value="candidate">候选库</option></select></label>
          <label class="field-check" v-if="bt.useAlphaFactor" style="grid-column:auto"><input type="checkbox" v-model="bt.alphaAscending"> 因子取低值（ascending）</label>
          <label class="field"><span>TopN</span><select v-model.number="bt.top_n"><option v-for="n in [1,2,3,5,8,10]" :value="n">{{n}}</option></select></label>
          <label class="field"><span>初始资金</span><input type="number" v-model.number="bt.capital" step="1000"></label>
          <label class="field"><span>基准</span>
            <select v-model="bt.bench">
              <option>等权股票池</option>
              <option v-for="i in store.indices" :value="i.name">{{i.name}}</option>
            </select>
          </label>
        </div>
        <div class="form-check-row" style="margin-top:8px">
          <label class="field-check"><input type="checkbox" v-model="bt.useAlphaFactor" @change="onAlphaToggle"> 使用 AlphaAgent 因子（DSL 因子库）</label>
          <span class="muted" v-if="bt.useAlphaFactor && alphaFactorExpr">表达式: {{alphaFactorExpr}}</span>
        </div>
      </div>
      <div class="form-section">
        <div class="form-section-title">时间与频率</div>
        <div class="form-grid">
          <label class="field"><span>频率</span><select v-model="bt.freq"><option value="monthly">月频</option><option value="weekly">周频</option></select></label>
          <label class="field"><span>开始</span><input type="date" v-model="bt.start"></label>
          <label class="field"><span>结束</span><input type="date" v-model="bt.end"></label>
          <label class="field"><span>预热天数</span><select v-model.number="bt.warmup_days"><option :value="0">关闭</option><option :value="120">120 天</option><option :value="400">400 天</option><option :value="9999">全量</option></select></label>
        </div>
      </div>
      <div class="form-section">
        <div class="form-section-title">过滤条件</div>
        <div class="form-grid">
          <label class="field-check"><input type="checkbox" v-model="bt.exclude"> 剔除科创/创业</label>
          <label class="field-check"><input type="checkbox" v-model="bt.affordable"> 一手过滤</label>
          <label class="field"><span>成交额分位</span><input type="number" v-model.number="bt.amount_q" step="0.05" min="0" max="1"></label>
          <label class="field"><span>信号阈值</span><input type="number" v-model.number="bt.min_score" step="0.01" placeholder="留空不启用"></label>
        </div>
      </div>
      <div class="form-section">
        <div class="form-section-title">组合构建</div>
        <div class="form-check-row">
          <label class="field-check"><input type="checkbox" v-model="bt.long_short"> 多空对冲（多头 TopN + 空头最弱 N 只，模拟融券）</label>
          <label class="field-check"><input type="checkbox" v-model="bt.neutral"> 行业中性化选股</label>
          <label class="field-check"><input type="checkbox" v-model="bt.risk_neutral"> 风险中性化（风格+行业）</label>
          <label class="field-check"><input type="checkbox" v-model="bt.analyze"> 因子质量分析（IC/分组/多空价差）</label>
          <label class="field-check"><input type="checkbox" v-model="bt.use_financial"> 财务因子（ROE/PB/EP 等）</label>
        </div>
        <div class="form-grid" style="margin-top:10px">
          <label class="field"><span>空头只数</span><input type="number" v-model.number="bt.short_n" min="1" max="20" :disabled="!bt.long_short"></label>
          <label class="field"><span>融券年化费率%</span><input type="number" v-model.number="bt.short_rate" step="0.5" min="0" :disabled="!bt.long_short"></label>
          <label class="field"><span>每行业上限</span><input type="number" v-model.number="bt.industry_cap" min="0" max="5" placeholder="0=不限"></label>
        </div>
      </div>
      <div class="form-actions">
        <p class="err left" v-if="btError">{{btError}}</p>
        <button class="primary" @click="runBacktest" :disabled="btRunning"><span v-if="btRunning" class="spinner"></span>{{btRunning ? '回测中…' : '跑回测'}}</button>
      </div>
    </div>
    <div v-if="btResult">
      <div class="row" style="justify-content:flex-end; gap:8px">
        <button class="ghost" @click="genReport" :disabled="reportLoading"><span v-if="reportLoading" class="spinner"></span>{{reportLoading ? '生成中…' : 'QuantStats 绩效报告'}}</button>
      </div>
      <div class="cards">
        <div class="metric" v-for="(v,k) in btResult.metrics" :key="k"><div class="label">{{k}}</div><div class="value" :class="sign(v)">{{metricText(k,v)}}</div></div>
      </div>
      <div class="cards" v-if="store.benchInfo.metrics">
        <div class="metric"><div class="label">基准 {{store.benchInfo.name}} 总收益</div><div class="value" :class="sign(store.benchInfo.metrics.total)">{{pct(store.benchInfo.metrics.total)}}</div></div>
        <div class="metric"><div class="label">基准年化</div><div class="value" :class="sign(store.benchInfo.metrics.annual)">{{pct(store.benchInfo.metrics.annual)}}</div></div>
        <div class="metric"><div class="label">基准夏普</div><div class="value">{{fmt(store.benchInfo.metrics.sharpe, 2)}}</div></div>
        <div class="metric"><div class="label">基准最大回撤</div><div class="value" :class="sign(store.benchInfo.metrics.mdd)">{{pct(store.benchInfo.metrics.mdd)}}</div></div>
      </div>
      <div class="card"><h3>资金曲线（策略 vs 基准）</h3><div id="btEquity" class="chart"></div></div>
      <div class="card" v-if="btResult.cost">
        <h3>交易成本<span class="muted" v-if="btResult.cost.branch"> · 撮合支路 {{costBranch(btResult.cost.branch)}}</span></h3>
        <div class="cards" v-if="btResult.cost.available !== false">
          <!-- 缺陷 NP（§70.255）：成本率有两个基。`fee_annual_pct` 的分母是**初始
               资本**（修前这里标着「占净值」，而右边的收益/超额是净值口径 ⇒ 读者
               会把两者当成同基相减）；与收益同基的是 `fee_annual_pct_nav`。两个都
               印，且只在有值时印净值那一列。 -->
          <div class="metric"><div class="label">年成本（占初始资本）</div><div class="value neg">{{feeAnnualText(btResult.cost.fee_annual_pct)}}</div></div>
          <div class="metric" v-if="costNavPct(btResult.cost) !== null"><div class="label">年成本（占净值）</div><div class="value neg">{{feeAnnualText(costNavPct(btResult.cost))}}</div></div>
          <!-- 缺陷 HO（§70.140）：成本必须与换手同屏，否则「冻结组合」被读成「降本成功」。 -->
          <div class="metric"><div class="label">年换手（单边）</div><div class="value">{{turnoverText(btResult.cost.turnover_annual)}}</div></div>
          <div class="metric" v-if="borrowShare(btResult.cost) !== null"><div class="label">其中融券费</div><div class="value neg">{{feeAnnualText(borrowShare(btResult.cost))}}</div></div>
          <div class="metric"><div class="label">费用合计</div><div class="value">{{fmtAmt(btResult.cost.fee_total)}}</div></div>
        </div>
        <p class="muted" v-if="btResult.cost.available === false">{{btResult.cost.note}}</p>
        <p class="muted" v-if="btResult.cost.fee_basis_note">{{btResult.cost.fee_basis_note}}</p>
      </div>

      <!-- 口径画像（缺陷 KD / §70.179）：净值、成本、换手都在这页上，但它们由哪套规则产生
           修前一个字都没显示 —— 用户只能看到数字，看不到「本腿改写了什么」「哪些旋钮本腿
           做不到」。后端 §70.175–§70.178 已让四个入口随读数返回同一形状，这里渲染它。 -->
      <caliber-card v-if="btResult.caliber" :caliber="btResult.caliber" />
      <div class="card"><h3>月度收益热力图</h3><div id="btMonthly" class="chart heatmap"></div><p class="muted">按回测净值计算；首月和末月按实际区间统计，年度列为月度收益复合值。</p></div>
      <div class="card"><h3>回撤</h3><div id="btDraw" class="chart small"></div></div>
      <div class="card" v-if="btResult.factor_quality">
        <h3>因子质量分析（未来 20 日收益 · Spearman IC / 5 分组）</h3>
        <div class="cards">
          <div class="metric"><div class="label">IC 均值</div><div class="value" :class="sign(btResult.factor_quality.ic?.mean_ic)">{{fmt(btResult.factor_quality.ic?.mean_ic, 4)}}</div></div>
          <div class="metric"><div class="label">ICIR</div><div class="value">{{fmt(btResult.factor_quality.ic?.icir, 3)}}</div></div>
          <div class="metric"><div class="label">t 值</div><div class="value">{{fmt(btResult.factor_quality.ic?.t_stat, 2)}}</div></div>
          <div class="metric"><div class="label">IC>0 占比</div><div class="value">{{pct(btResult.factor_quality.ic?.win_rate)}}</div></div>
          <div class="metric"><div class="label">多空价差（年化）</div><div class="value" :class="sign(btResult.factor_quality.direction_adjusted?.spread)">{{pct(btResult.factor_quality.direction_adjusted?.spread)}}</div></div>
        </div>
        <div class="grid" style="grid-template-columns:1.6fr 1fr">
          <div><h4 class="muted">逐日 IC</h4><div id="btIc" class="chart small"></div></div>
          <div>
            <h4 class="muted">5 分组平均前瞻收益</h4>
            <div class="table-wrap"><table><tr><th>分组</th><th>平均前瞻收益</th></tr>
            <tr v-for="g in btResult.factor_quality.group?.groups || []" :key="g.group">
              <td>第 {{g.group}} 组</td><td :class="sign(g.mean_fwd_ret)">{{pct(g.mean_fwd_ret)}}</td></tr></table></div>
          </div>
        </div>
      </div>
      <div class="card" v-if="btResult.risk_attribution">
        <h3>风险归因（期末持仓 · 风险贡献）</h3>
        <p class="muted">风格/行业因子 + specific 残差的组合风险占比，识别收益来源与集中度。</p>
        <div class="table-wrap"><table>
          <tr><th>因子</th><th>风险贡献%</th></tr>
          <tr v-for="(item,i) in sortedRiskAttr()" :key="i">
            <td>{{item[0]}}</td><td>{{pct(item[1])}}</td>
          </tr>
        </table></div>
      </div>
      <div class="card" v-if="btResult.brinson && btResult.brinson.summary && btResult.brinson.summary.length">
        <h3>行业归因（Brinson · 月度 vs 股票池等权基准）</h3>
        <div class="table-wrap"><table>
          <tr><th>行业</th><th>配置效应%</th><th>选择效应%</th><th>交互%</th><th>合计%</th><th>组合均权</th><th>基准均权</th></tr>
          <tr v-for="(s,i) in btResult.brinson.summary" :key="i">
            <td>{{s.industry}}</td><td>{{pct(s.allocation)}}</td><td>{{pct(s.selection)}}</td><td>{{pct(s.interaction)}}</td><td>{{pct(s.total)}}</td><td>{{fmt(s.avg_combo_weight)}}</td><td>{{fmt(s.avg_bench_weight)}}</td>
          </tr>
        </table></div>
      </div>
      <div class="grid" style="grid-template-columns:1fr 1fr">
        <div class="card"><h3>持仓明细</h3>
          <div style="overflow-x:auto"><table><tr><th>代码</th><th>名称</th><th>方向</th><th>权重%</th><th>价格</th><th>市值</th></tr>
          <tr v-for="h in btResult.holdings" :key="h.code"><td>{{stock(h.code, h.name)}}</td><td>{{h.name||'-'}}</td><td>{{h.direction||'多'}}</td><td>{{fmt(h.weight_pct)}}</td><td>{{fmt(h.price)}}</td><td>{{fmt(h.market_value)}}</td></tr></table></div>
        </div>
        <div class="card"><h3>调仓记录</h3>
          <div style="overflow-x:auto"><table><tr><th>日期</th><th>信号日</th><th>持仓数</th><th>换手</th></tr>
          <tr v-for="(t,i) in btResult.trades" :key="i"><td>{{t.date.slice(0,10)}}</td><td>{{t.signal_date.slice(0,10)}}</td><td>{{t.num_hold}}</td><td>{{fmt(t.turnover)}}</td></tr></table></div>
        </div>
      </div>
    </div>
    <div v-else class="card"><div class="empty">设置参数后点击「跑回测」查看净值、回撤、持仓与调仓结果</div></div>
  </template>

  <!-- QuantStats 弹窗 -->
  <div v-if="reportHtml" class="modal" @click.self="reportHtml=''">
    <div class="modal-box">
      <div class="row"><h3>QuantStats 绩效报告</h3><button class="ghost" @click="reportHtml=''">关闭</button></div>
      <!-- 报告也是读数，它同样要能自报口径（缺陷 KD）：修前这条链路一个字段都不带，
           导出的 HTML 只能看出「哪个股票池/哪段时间」，看不出「哪套交易规则」。 -->
      <div v-if="reportCaliber" style="max-height:240px; overflow:auto">
        <caliber-card :caliber="reportCaliber" />
      </div>
      <iframe :srcdoc="reportHtml" style="width:100%; height:calc(100vh - 220px); border:0; background:#fff; border-radius:10px"></iframe>
    </div>
  </div>

  <!-- 参数稳健性 -->
  <template v-if="btSub==='sweep'">
    <div class="card">
      <h3>参数稳健性 / Walk-forward</h3>
      <p class="muted">把时间轴切成多个连续窗口独立回测，看策略跨窗口的指标分布。判断依据：均值夏普、胜率、最差窗口——单段收益高但窗口间波动大的组合通常是过拟合信号。</p>
      <div class="form-grid">
        <label class="field"><span>模式</span><select v-model="sweep.mode">
          <option value="event">双均线金叉参数扫描</option>
          <option value="factor">因子策略 walk-forward</option>
          <option value="rolling">滚动训练-测试（因子）</option>
          <option value="rolling_event">滚动训练-测试（双均线）</option>
        </select></label>
        <label class="field"><span>起点</span><input type="date" v-model="sweep.start"></label>
        <label class="field"><span>终点</span><input type="date" v-model="sweep.end"></label>
        <label class="field"><span>窗口数</span><select v-model.number="sweep.folds">
          <option v-for="n in [2,3,4,6]" :value="n">{{n}}</option>
        </select></label>
        <template v-if="sweep.mode==='event' || sweep.mode==='rolling_event'">
          <label class="field"><span>短期均线</span><input v-model="sweep.shortList" placeholder="3,5,8,10,13"></label>
          <label class="field"><span>长期均线</span><input v-model="sweep.longList" placeholder="10,20,30,60"></label>
          <label class="field"><span>持仓数</span><select v-model.number="sweep.top_n">
            <option v-for="n in [1,2,3,5]" :value="n">{{n}}</option>
          </select></label>
        </template>
        <template v-else>
          <label class="field wide"><span>策略</span><strategy-select v-model="sweep.strategy" :strategies="store.strategies" placeholder="选择策略"></strategy-select></label>
        </template>
      </div>
      <div class="form-actions">
        <button class="primary" @click="runSweep" :disabled="sweepRunning">
          <span v-if="sweepRunning" class="spinner"></span>{{sweepRunning ? '扫描中（约 1-2 分钟）…' : '运行扫描'}}
        </button>
      </div>
      <p class="err left" v-if="sweepError">{{sweepError}}</p>
    </div>

    <template v-if="sweepResult">
      <div class="card" v-if="sweepResult.mode!=='rolling' && sweepResult.mode!=='rolling_event' && sweepResult.summary && sweepResult.summary.length">
        <h3>参数组合汇总 <span class="muted">（点击表头排序）</span></h3>
        <div class="table-wrap"><table>
          <tr>
            <th class="sortable" @click="sortSweep('short')">短期{{swArrow('short')}}</th>
            <th class="sortable" @click="sortSweep('long')">长期{{swArrow('long')}}</th>
            <th class="sortable" @click="sortSweep('mean_sharpe')">均值夏普{{swArrow('mean_sharpe')}}</th>
            <th class="sortable" @click="sortSweep('median_sharpe')">中位夏普{{swArrow('median_sharpe')}}</th>
            <th class="sortable" @click="sortSweep('std_sharpe')">夏普std{{swArrow('std_sharpe')}}</th>
            <th class="sortable" @click="sortSweep('mean_total')">均值收益{{swArrow('mean_total')}}</th>
            <th class="sortable" @click="sortSweep('worst_total')">最差窗口{{swArrow('worst_total')}}</th>
            <th class="sortable" @click="sortSweep('win_rate')">胜率{{swArrow('win_rate')}}</th>
            <th class="sortable" @click="sortSweep('n_total_measured')">读数折{{swArrow('n_total_measured')}}</th>
            <th class="sortable" @click="sortSweep('mean_mdd')">均值回撤{{swArrow('mean_mdd')}}</th>
            <!-- 缺陷 HP（§70.141）：净额高不代表赚得多，也可能是「几乎不交易」。
                 成本与换手必须与净值同屏（纪律 139），否则这一页选出来的参数
                 可能正是把组合冻住的那一组（§70.39 的 `max_swaps=1`）。 -->
            <th class="sortable" @click="sortSweep('mean_fee_annual_pct')">均值年成本{{swArrow('mean_fee_annual_pct')}}</th>
            <th class="sortable" @click="sortSweep('mean_turnover_annual')">均值换手(单边/年){{swArrow('mean_turnover_annual')}}</th>
          </tr>
          <tr v-for="(r,i) in sortedSweep()" :key="i">
            <td>{{r.short}}</td><td>{{r.long}}</td>
            <td>{{fmt(r.mean_sharpe)}}</td><td>{{fmt(r.median_sharpe)}}</td>
            <td>{{fmt(r.std_sharpe)}}</td><td>{{pct(r.mean_total)}}</td>
            <td>{{pct(r.worst_total)}}</td><td>{{winRateText(r.win_rate, r)}}</td>
            <td>{{measureText(r)}}</td>
            <td>{{pct(r.mean_mdd)}}</td>
            <td>{{feeAnnualText(r.mean_fee_annual_pct)}}</td>
            <td>{{turnoverText(r.mean_turnover_annual)}}</td>
          </tr>
        </table></div>
      </div>

      <div class="card" v-if="(sweepResult.mode==='rolling' || sweepResult.mode==='rolling_event') && sweepResult.summary && sweepResult.summary.length">
        <h3>滚动训练-测试汇总</h3>
        <div class="table-wrap"><table>
          <tr><th>窗口数</th><th>已训练窗口</th><th>均值夏普</th><th>中位夏普</th><th>胜率</th><th>读数折</th><th>均值收益</th><th>最差窗口</th><th>最好窗口</th><th>均值年成本</th><th>均值换手(单边/年)</th></tr>
          <tr v-for="(r,i) in sweepResult.summary" :key="i">
            <td>{{r.n_windows}}</td><td>{{r.trained_windows}}</td>
            <td>{{fmt(r.mean_sharpe)}}</td><td>{{fmt(r.median_sharpe)}}</td>
            <td>{{winRateText(r.win_rate, r)}}</td>
            <td>{{measureText(r)}}</td>
            <td>{{pct(r.mean_total)}}</td><td>{{pct(r.worst_total)}}</td><td>{{pct(r.best_total)}}</td>
            <td>{{feeAnnualText(r.mean_fee_annual_pct)}}</td>
            <td>{{turnoverText(r.mean_turnover_annual)}}</td>
          </tr>
        </table></div>
      </div>

      <div class="card" v-if="sweepResult.param_history && sweepResult.param_history.length">
        <h3>滚动训练-测试：逐窗口参数选择</h3>
        <p class="muted">每个测试窗口用之前全部历史选参（按训练夏普），再跑当前窗口做样本外验证。</p>
        <div class="table-wrap"><table>
          <tr><th>窗口</th><th>训练起点</th><th>训练终点</th><th>测试起点</th><th>测试终点</th><th>选中参数</th><th>训练夏普</th></tr>
          <tr v-for="(p,i) in sweepResult.param_history" :key="i">
            <td>{{p.fold}}</td><td>{{p.train_start}}</td><td>{{p.train_end}}</td>
            <td>{{p.test_start}}</td><td>{{p.test_end}}</td>
            <td>{{p.chosen_top_n ? 'TopN='+p.chosen_top_n : 'MA '+p.chosen_short+'/'+p.chosen_long}}</td>
            <td>{{p.train_sharpe == null ? '-' : fmt(p.train_sharpe)}}</td>
          </tr>
        </table></div>
      </div>

      <div class="card" v-if="sweepResult.heatmap && sweepResult.heatmap.length">
        <h3>均值夏普热力图</h3>
        <div class="table-wrap"><table>
          <tr><th>short \ long</th><th v-for="c in sweepResult.heatmap_cols" :key="c">{{c}}</th></tr>
          <tr v-for="row in sweepResult.heatmap" :key="row.short">
            <td>{{row.short}}</td>
            <td v-for="c in sweepResult.heatmap_cols" :key="c">{{fmt(row[c], 2)}}</td>
          </tr>
        </table></div>
      </div>

      <div class="card" v-if="sweepResult.windows && sweepResult.windows.length">
        <h3>逐窗口明细</h3>
        <div class="table-wrap"><table>
          <tr><th v-for="c in windowCols()" :key="c">{{windowColLabel(c)}}</th></tr>
          <tr v-for="(w,i) in sweepResult.windows" :key="i">
            <td v-for="c in windowCols()" :key="c">{{fmtCell(c, w[c])}}</td>
          </tr>
        </table></div>
      </div>
    </template>
    <div v-if="!sweepResult" class="card"><div class="empty">设置参数后运行扫描</div></div>
  </template>
</template>

<script>
import { store } from '../store/index.js'
import { api, getTradingDefaults, getWindowDefaults } from '../utils/api.js'
import { fmt, pct, sign, stock, metricText, sortCompare, fmtAmt, turnoverText, feeAnnualText, numOrNull, winRateText, measureText } from '../utils/format.js'
import { today } from '../utils/format.js'
import { renderLine, renderMonthlyHeatmap } from '../utils/charts.js'

export default {
  name: 'Backtest',
  data() {
    return {
      store,
      bt: { universe: '科技TMT', strategy: '低换手冷门', top_n: 3, capital: 100000, freq: 'monthly', start: '2026-02-02', end: today(), exclude: true, affordable: true, amount_q: 0.2, min_score: null, warmup_days: 400, long_short: false, neutral: false, risk_neutral: false, use_financial: false, short_n: 3, short_rate: 8.6, industry_cap: 0, analyze: false, bench: '沪深300', useAlphaFactor: false, alphaFactorId: '', alphaLibrary: 'production', alphaAscending: false },
      btSub: 'bt',
      btResult: null,
      btRunning: false,
      btError: '',
      reportHtml: '',
      // QuantStats 报告的口径画像（缺陷 KD）：报告与回测页同一形状，同一渲染器。
      reportCaliber: null,
      reportLoading: false,
      alphaFactors: [],
      alphaFactorExpr: '',
      sweep: { mode: 'event', start: '2023-01-03', end: today(), folds: 4,
               shortList: '3,5,8,10,13', longList: '10,20,30,60', top_n: 3,
               strategy: '双均线多头 5/20' },
      sweepResult: null,
      sweepRunning: false,
      sweepError: '',
      sweepSort: { key: 'mean_sharpe', dir: 'desc' },
    };
  },
  async mounted() {
    const d = await getTradingDefaults();
    if (d && d.capital) this.bt.capital = d.capital;
    const w = await getWindowDefaults();
    if (w && w.bt_start) this.bt.start = w.bt_start;
  },
  watch: {
    'bt.strategy'(name) {
      this.applyBtStrategyDefaults();
    },
    'bt.bench'() { if (this.btResult) this.renderBacktest(); },
    'bt.universe'(universe) {
      store.reloadStrategiesForUniverse(universe);
    },
    btSub(v) {
      this.$nextTick(() => {
        if (v === 'bt' && this.btResult) this.renderBacktest();
      });
    },
  },
  methods: {
    today,
    fmt,
    pct,
    sign,
    metricText,
    fmtAmt,
    turnoverText,
    feeAnnualText,
    // 缺陷 NQ（§70.256）：胜率的分母是「可裁决折」，缺值不许落成 0%。
    winRateText,
    measureText,
    /**
     * 成本读数（缺陷 HM 的后端 → HN 的前端消费者，§70.139）。
     *
     * 两条硬约束都在这里落地：
     *  - `branch` 决定「fee 含不含滑点」（现金支路 `explicit_fees_only`，权重/多空支路
     *    已把点差+滑点折进净值 ⇒ 两列绝对量级不可比），所以口径必须显示在读数旁边（纪律 79/131）；
     *  - `available === false` 是「结构性没这列」，不是「成本为零」（纪律 134）。
     */
    costBranch(branch) {
      if (branch === 'cash_lots') return '现金账本（逐笔配对，费用为显式费用）';
      if (branch === 'vector_weight') return '权重向量（点差与滑点已折进净值）';
      return branch || '未知';
    },
    /**
     * 与收益同基的年成本（缺陷 NP / §70.255）：分母是平均净值。
     * 缺值（老记录、或引擎没给 `nav_mean`）返回 `null` 让那一格不显示——
     * 不许用 `fee_annual_pct` 顶替（那就又变回初始资本口径了）。
     */
    costNavPct(cost) {
      const v = numOrNull(cost && cost.fee_annual_pct_nav);
      return v;
    },
    /**
     * 融券费占比（缺陷 NP / §70.255）：三态。`borrow_available === false` ⇒ 这条
     * 支路压根没有融券腿，返回 `null`（不印 0；修前靠 `Number(null) === 0` 的巧合
     * 把「没算」混进「算了是零」）。
     */
    borrowShare(cost) {
      if (!cost || cost.borrow_available === false) return null;
      const incl = numOrNull(cost.fee_annual_pct_incl_borrow);
      const base = numOrNull(cost.fee_annual_pct);
      if (incl === null || base === null) return null;
      const d = incl - base;
      return d > 1e-12 ? d : null;
    },
    stock(code, name) { return stock(code, name, store.names); },
    applyBtStrategyDefaults() {
      const s = store.strategies.find(x => x.name === this.bt.strategy) || {};
      this.bt.long_short = !!s.long_short;
      this.bt.short_n = s.short_n || 3;
      this.bt.short_rate = Math.round(((s.short_cost_rate || 0) * 100) * 10) / 10;
      this.bt.min_score = (s.min_score != null ? s.min_score : null);
    },
    // 回测页与「QuantStats 绩效报告」必须用同一份请求体（缺陷 FL / §70.90）。
    // 报告按钮此前自己拼一个 18 键白名单，漏掉 min_score / analyze 与 AlphaAgent 三件套
    // ⇒ 因子模式下页面跑的是 AlphaAgent 因子、报告跑的是 `bt.strategy` 那条单策略，
    // 同一页面两个按钮给出两套信号。后端另有一份平行实现（见后端注释）。
    buildBacktestPayload() {
      const payload = {
        ...this.bt,
        exclude_kechuang: this.bt.exclude,
        industry_neutral: this.bt.neutral,
        short_cost_rate: (this.bt.short_rate || 0) / 100,
        industry_cap: this.bt.industry_cap > 0 ? this.bt.industry_cap : null,
        min_score: (this.bt.min_score === '' || this.bt.min_score == null) ? null : Number(this.bt.min_score),
        analyze: !!this.bt.analyze,
      };
      // AlphaAgent 因子模式：传 alpha_factor_id，策略字段留空
      if (this.bt.useAlphaFactor && this.bt.alphaFactorId) {
        payload.alpha_factor_id = this.bt.alphaFactorId;
        payload.alpha_library = this.bt.alphaLibrary || 'production';
        payload.alpha_ascending = this.bt.alphaAscending;
        payload.strategy = '';
      } else {
        delete payload.alpha_factor_id;
        delete payload.alpha_library;
        delete payload.alpha_ascending;
      }
      return payload;
    },
    async runBacktest() {
      this.btRunning = true; this.btError = '';
      try {
        const payload = this.buildBacktestPayload();
        const ctrl = new AbortController();
        const timer = setTimeout(() => ctrl.abort(), 300000);
        let r;
        try {
          r = await api('/api/backtest', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: ctrl.signal });
        } finally { clearTimeout(timer); }
        if (r.error) { this.btError = r.error; return; }
        this.btResult = r;
        this.$nextTick(async () => this.renderBacktest());
      } catch (e) {
        this.btError = (e && e.name === 'AbortError')
          ? '回测超时（300 秒）。AlphaAgent 因子需从 CNE 数据湖加载面板，首次可能较慢。'
          : '回测失败: ' + (e && e.message ? e.message : e);
      } finally { this.btRunning = false; }
    },
    async loadAlphaFactors() {
      try {
        const r = await api(`/api/backtest/alpha-factors?library=${this.bt.alphaLibrary || 'production'}`);
        this.alphaFactors = r.factors || [];
      } catch (e) {
        this.alphaFactors = [];
      }
    },
    onAlphaToggle() {
      if (this.bt.useAlphaFactor && !this.alphaFactors.length) {
        this.loadAlphaFactors();
      }
      if (!this.bt.useAlphaFactor) {
        this.alphaFactorExpr = '';
      }
    },
    onAlphaFactorChange() {
      const f = this.alphaFactors.find(x => x.factor_id === this.bt.alphaFactorId);
      this.alphaFactorExpr = f ? f.expr : '';
    },
    async renderBacktest() {
      const nav = this.btResult.nav;
      const series = [
        { name: '策略资金', dates: nav.map(x => x.date), values: nav.map(x => +(x.value * this.bt.capital).toFixed(2)) },
      ];
      const bs = await store.benchSeries(this.btResult, this.bt, this.bt.start, this.bt.end);
      if (bs.points.length) {
        series.push({ name: bs.name, dates: bs.points.map(x => x.date), values: bs.points.map(x => +(x.value * this.bt.capital).toFixed(2)), dash: true });
        store.benchInfo = { name: bs.name, metrics: store.calcSeriesMetrics(bs.points) };
      } else {
        store.benchInfo = { name: '', metrics: null };
      }
      renderLine('btEquity', series);
      renderMonthlyHeatmap('btMonthly', nav);
      const dd = this.btResult.drawdown;
      renderLine('btDraw', [{ name: '回撤', dates: dd.map(x => x.date), values: dd.map(x => +(x.value * 100).toFixed(2)), fill: true }]);
      const ic = this.btResult.factor_quality;
      if (ic && ic.ic_series) {
        renderLine('btIc', [{ name: 'IC', dates: ic.ic_series.map(x => x.date), values: ic.ic_series.map(x => +(x.ic || 0).toFixed(4)) }]);
      }
    },
    async genReport() {
      this.reportLoading = true;
      try {
        // 与「运行回测」同一份请求体（缺陷 FL / §70.90）：此前这里是手写白名单，
        // 复合因子/AlphaAgent 因子/成本四项/analyze 全被丢掉，报告跑的是另一套信号。
        const payload = this.buildBacktestPayload();
        const r = await api('/api/backtest/quantstats', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
        if (r.error) { alert(r.error); return; }
        this.reportCaliber = r.caliber || null;
        this.reportHtml = r.html;
      } catch (e) { alert('生成报告失败: ' + e.message); }
      finally { this.reportLoading = false; }
    },
    async runSweep() {
      this.sweepRunning = true; this.sweepError = ''; this.sweepResult = null;
      try {
        const body = {
          mode: this.sweep.mode, start: this.sweep.start, end: this.sweep.end || today(),
          folds: this.sweep.folds, top_n: this.sweep.top_n,
          // 股票池与预热（缺陷 FF）：后端 `sweep()` 读 req.universe / req.warmup_days，
          // 不传就用后端默认；显式带上，免得「参数稳健性」与主回测跑在不同池上。
          universe: this.bt.universe, warmup_days: this.bt.warmup_days,
          exclude_kechuang: this.bt.exclude,
        };
        if (this.sweep.mode === 'event' || this.sweep.mode === 'rolling_event') {
          body.short_list = this.sweep.shortList.split(',').map(x => parseInt(x.trim(), 10)).filter(Number.isFinite);
          body.long_list = this.sweep.longList.split(',').map(x => parseInt(x.trim(), 10)).filter(Number.isFinite);
        } else {
          body.strategy = this.sweep.strategy;
        }
        const r = await api('/api/sweep', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
        if (r.error) { this.sweepError = r.error; return; }
        this.sweepResult = r;
      } catch (e) {
        this.sweepError = e.message || String(e);
      } finally {
        this.sweepRunning = false;
      }
    },
    windowCols() {
      if (!this.sweepResult || !this.sweepResult.windows || !this.sweepResult.windows.length) return [];
      // 缺陷 HP（§70.141）：逐窗口明细同样带成本与换手。`cost_available` 是布尔标记，
      // 不直接展示（由 `fmtCell` 决定该列显示「未测」还是数值）。
      const want = ['short','long','fold','start','end','n_days','chosen_top_n','chosen_freq','chosen_short','chosen_long','trained','total','annual','sharpe','mdd','calmar','win_rate','fee_annual_pct','turnover_annual','end_nav'];
      return want.filter(k => k in this.sweepResult.windows[0]);
    },
    /**
     * 逐窗口明细的表头（缺陷 HP）：修前直接印英文字段名（`total` / `mdd` / `win_rate`），
     * 与同页其它表格的中文表头不一致，读者得靠猜。「成本」与「换手」两列还自带单位，
     * 单位必须写在表头上（纪律 138：单位是读数的一部分）。
     */
    windowColLabel(c) {
      const map = {
        short: '短期', long: '长期', fold: '窗口', start: '起点', end: '终点',
        n_days: '天数', chosen_top_n: '选中TopN', chosen_freq: '选中频率',
        chosen_short: '选中短期', chosen_long: '选中长期', trained: '已训练',
        total: '区间收益', annual: '年化', sharpe: '夏普', mdd: '最大回撤',
        calmar: '卡玛', win_rate: '胜率',
        fee_annual_pct: '年成本(占资本)', turnover_annual: '换手(单边/年)',
        end_nav: '期末净值',
      };
      return map[c] || c;
    },
    sortedSweep() {
      const rows = (this.sweepResult?.summary || []).slice();
      const key = this.sweepSort.key;
      const dir = this.sweepSort.dir === 'asc' ? 1 : -1;
      return rows.sort((a, b) => sortCompare(a[key], b[key], dir));
    },
    sortSweep(key) {
      if (this.sweepSort.key === key) {
        this.sweepSort.dir = this.sweepSort.dir === 'asc' ? 'desc' : 'asc';
      } else {
        this.sweepSort.key = key;
        this.sweepSort.dir = (key === 'short' || key === 'long') ? 'asc' : 'desc';
      }
    },
    swArrow(key) {
      return this.sweepSort.key === key ? (this.sweepSort.dir === 'asc' ? '↑' : '↓') : '';
    },
    sortedRiskAttr() {
      const o = this.btResult && this.btResult.risk_attribution || {};
      return Object.entries(o).sort((a,b) => Math.abs(b[1]) - Math.abs(a[1]));
    },
    fmtCell(c, v) {
      // 缺陷 HP（§70.141）：成本/换手两列**先判缺列**——`null` 打印「未测」而不是 `-`，
      // 这样「引擎没上报」与「该窗口恰好为 0」在页面上长得不一样（纪律 134）。
      if (c === 'fee_annual_pct') return this.feeAnnualText(v);
      if (c === 'turnover_annual') return this.turnoverText(v);
      if (v == null) return '-';
      if (['total','annual','mdd'].includes(c)) return this.pct(v);
      if (c === 'win_rate') return (v * 100).toFixed(0) + '%';
      if (['sharpe','calmar','end_nav','n_days'].includes(c)) return this.fmt(v, 2);
      return v;
    },
  },
}
</script>
