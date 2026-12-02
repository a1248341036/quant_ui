# -*- coding: utf-8 -*-
"""§28 块插进项目 AGENTS.md（v2，压缩版），落盘 <= 65142 字节。"""
import io

F = 'AGENTS.md'
raw = open(F, 'rb').read()
crlf = b'\r\n' in raw
nl = '\r\n' if crlf else '\n'
lines = raw.decode('utf-8').split(nl)
print('原 %d 字节 / %d 行 / crlf=%s' % (len(raw), len(lines), crlf))

assert lines[410].startswith('>    5 万本金三档定位'), lines[410][:40]
assert lines[435].startswith('> 4. **不要跨通道挑最优分数'), lines[435][:40]
assert lines[455].startswith('>    来源，只提供同一来源的更大敞口'), lines[455][:40]

NEW4 = [
    '> 4. **正解是 `ens9`＝9 通道等权 pct rank 平均（零参数）**：`pred_long6y*` 同族 7 通道',
    '>    年化 11.5~40.2% 而彼此 rank 相关 0.78~0.99 ⇒ 离散度只能来自噪声；`long6y_bag`(30.02%)',
    '>    只在 2021 赢一次（+138.6% vs 65.9%），剔 2021 只剩 15.99%。ens9：6 年 41.09%/1.472/',
    '>    −39.10%，滚动 3 年胜 5/6、2 年胜 5/8，败窗口全含 2021。通道 `data/stock/pred_ens9.parquet`，',
    '>    脚本 `artifacts/alphaagent/stacking/build_ens9.py`。**判据分水岭是参数自由度**：',
    '>    挑 max＝多重比较偏差；等权平均不选任何东西＝通过。**但超额来自风格倾斜不是特质 alpha**',
    '>    （中性化后 5.72%、风格依赖高 64%，详见上文「为什么降仓位是唯一有效路径」）。',
]

BLOCK = [
    '',
    '> **㉘ 40/20 收口：后 10 条证伪（27–36）+ 判据 #44–#61（2026-12-03）**',
    '> 权威全量 `docs/ens9_leg5w_20261203.md` §22–§31；下单表 `docs/ens9_exec_checklist_20261203.md`。',
    '>',
    '> **交付＝三档菜单**：cap20 **26.19%/−19.99%/1.498/年化差 3.32**；**推荐单腿≤40%',
    '> 23.21%/−18.00%/1.551/1.73/8 腿/最差完整年 +6.45%**；≤35% 20.47%/−16.39/1.249/0.65/5 腿。',
    '> 三档 6/6 完整年为正、ETF+A股、5 万整手可买、无杠杆无特殊权限（§31 板块审计：主板 74.9%）。',
    '> 推荐权重 `eq.3999 dlv.3789 cmd.1242 gold.0262 soy.0195 bond.0184 nq.0178 b5.0101`。',
    '> 新证伪：ETF 轮动（mom-L 尖点 L20 36.70→L25 8.60）｜自动腿发现（1637→24 全 0 权重）｜',
    '> 聚合算子（median 最差年转负、trim1 年化差 +66%）｜归位日程｜低波/PPI 族｜纯 ETF 池重搜。',
    '>',
    '> **判据**：#44 DD 上限不可跨 regime｜#45 折价高于该腿历史年化会翻 `SH` 符号｜#46 headline 须',
    '> 有代码无关重实现+≥2 seed｜#47 组合评估用真实调仓日程（`DF@w`=日频归位，低估年化 1.2~1.5pp）｜',
    '> #48/#51/#55/#56 权重须与腿名/日程/折价成对存取并逐腿核对（`DISC.get(k,0)`=静默打折陷阱）｜',
    '> #49 只认 ≥1000 起始扫描，须报"多少可行起始优于 incumbent"+上包络+中位+跨度｜#50 半区差用',
    '> 等长中位切分、报年化差+后半 DD｜#52 重估资产加腿过五档前瞻折价敏感性｜#53 前沿分自由/约束两版｜',
    '> #57 回撤约束下弹性≈0.21 ⇒ 放宽假设到不了 40%，先判"有无第二条 alpha 腿"｜#58 LOF/QDII 先查',
    '> 制度存续期+申赎（`164/161/162/501` 强制查退市表），有清盘计划移出池｜#59 回看期须有 ≥5 相邻值',
    '> 平台，否则只报"该族无稳定边缘"｜#60 重建腿与存档腿 corr≥0.98 才可绝对对比，<0.90 视为两条腿｜',
    '> #61 交付组合必须报板块权限五档占比，不可买 >40% 须改口径重报。',
    '>',
    '> **5 万封闭结论**：缺口 16.79pp 是 **alpha 产能**（非折价/日程/杠杆/选资产/择时/缺腿/聚合）。',
    '> 40/20 需 Calmar≥2，`波动/回撤` 由偏度定，唯一手段是组合外削 β（门槛 ≈219 万）。',
    '> 5 万档：回撤≤20% → 20.47%；年化≥26.19% → −19.99%；不可兼得，中间无插值。',
]

out = lines[:410] + lines[419:435] + NEW4 + lines[456:]
k = next(i for i, L in enumerate(out) if L.startswith('## 整夜挖掘监控'))
out = out[:k] + BLOCK + out[k:]

# 可选行：超预算时按优先顺序丢弃（值小者先丢）
OPTIONAL = [
    '> 新证伪：ETF 轮动（mom-L 尖点 L20 36.70→L25 8.60）｜自动腿发现（1637→24 全 0 权重）｜',
    '> 聚合算子（median 最差年转负、trim1 年化差 +66%）｜归位日程｜低波/PPI 族｜纯 ETF 池重搜。',
    '> 权威全量 `docs/ens9_leg5w_20261203.md` §22–§31；下单表 `docs/ens9_exec_checklist_20261203.md`。',
    '> 5 万档：回撤≤20% → 20.47%；年化≥26.19% → −19.99%；不可兼得，中间无插值。',
    '>    （中性化后 5.72%、风格依赖高 64%，详见上文「为什么降仓位是唯一有效路径」）。',
]
for opt in OPTIONAL:
    txt = nl.join(out)
    if len(txt.encode('utf-8')) <= 65142:
        break
    idx = [i for i, L in enumerate(out) if L == opt]
    assert idx, opt[:30]
    out = out[:idx[0]] + out[idx[0] + 1:]
    print('  丢弃可选行：%s' % opt[:34])

txt = nl.join(out)
data = txt.encode('utf-8')
print('新 %d 字节 / %d 行 / FFFD=%d' % (len(data), len(out), txt.count('\ufffd')))
assert len(data) <= 65142, '超出：%d（多 %d）' % (len(data), len(data) - 65142)
assert txt.count('㉘ 40/20') == 1
io.open(F, 'w', encoding='utf-8', newline=nl).write(txt)
r2 = open(F, 'rb').read()
print('落盘 %d 字节  crlf=%s  FFFD=%d' % (len(r2), b'\r\n' in r2, r2.decode('utf-8').count('\ufffd')))
