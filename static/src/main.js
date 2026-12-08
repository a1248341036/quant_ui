import { createApp } from 'vue'
import * as echarts from 'echarts'

import App from './App.vue'
import './style.css'
import { startVersionWatch } from './versionWatch'

// 把 echarts 挂到 window 上，使 utils/charts.js 可以直接使用
window.echarts = echarts

// 注册全局组件
import StrategySelect from './components/StrategySelect.vue'
import CodeEditor from './components/CodeEditor.vue'
// 口径画像渲染器（缺陷 KD / §70.179）：四个读入口共用同一个形状，全局注册一次，
// 每个页面写 `<caliber-card :caliber="..." />` 即可，避免各页各写一套文案（纪律 104）。
import CaliberCard from './components/CaliberCard.vue'

const app = createApp(App)
app.component('strategy-select', StrategySelect)
app.component('code-editor', CodeEditor)
app.component('caliber-card', CaliberCard)
app.mount('#app')

startVersionWatch()
