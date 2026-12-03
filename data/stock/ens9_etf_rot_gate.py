# -*- coding: utf-8 -*-
"""§BX ETF 多因子轮动 + 走弱期择时（外部调研唯一未机械测试的机制）

背景：§17 只测过纯动量轮动（mom120/250 top2/top3，无择时），`cross` 池 Calmar 上限 0.447。
网上同期最有名的「七星 ETF 轮动」报 33.9% / −17.1%（Calmar 1.98），但 2021-2023 只有
+7/+2/+7%，且作者自标"护栏校验前"。差别在两个机制：
  ① 多因子打分（动量 + 低波 + 与其他持仓的低相关），不是纯动量；
  ② 走弱期择时（指数跌破短均线 → 切换到防御资产）。

口径：t 日收盘算信号、t+1 收盘成交；成本按 L1 换手 × 5bp/边（ETF 往返 10bp，保守 2 倍）；
日收益 |r|>25% 置 0（akshare 未复权，份额拆分伪装成暴跌，不能 clip）。
"""
import pandas as pd, numpy as np

TD = 252.0
SIDE = 0.0005          # 单边 5bp
d = pd.read_parquet('data/etf/etf_panel.parquet',
                    columns=['date', 'code', 'close'])
d['date'] = pd.to_datetime(d['date'])
d['code'] = d['code'].astype(str)
d = d.drop_duplicates(['date', 'code'])
px = d.pivot(index='date', columns='code', values='close').sort_index()
px = px.apply(pd.to_numeric, errors='coerce')
ret = px.pct_change(fill_method=None)
ret = ret.where(ret.abs() <= 0.25, 0.0)

CAND = ['510300', '510500', '159915', '512880', '512690', '515220',
        '513100', '518880', '512890', '159985', '511260', '511010',
        '515450', '515020', '510060']
CAND = sorted(set(CAND))
BENCH = '510300'
DEFEND = ['511260', '511010', '518880']
have = [c for c in CAND if c in px.columns and px[c].notna().sum() > 900]
print('可用候选 %d: %s' % (len(have), ' '.join(have)))
bench = px[BENCH].dropna()
print('基准 %s: %s ~ %s, %d 日' % (BENCH, bench.index[0].date(),
                                  bench.index[-1].date(), len(bench)))
start = max(px[c].dropna().index[0] for c in have)
idx = px.index[px.index >= start]
P = px.loc[idx, have]
R = ret.loc[idx, have].fillna(0.0)
Pv = P.values
Rv = R.values
n = len(idx)
print('回测窗口 %s ~ %s, %d 日' % (idx[0].date(), idx[-1].date(), n))
ma10 = px[BENCH].rolling(10).mean().reindex(idx).values
bg = px[BENCH].reindex(idx).values
OFF = bg < ma10
print('走弱日占比 %.1f%%' % (np.nanmean(OFF) * 100))
NH = len(have)
DEFN = [have.index(c) for c in DEFEND if c in have]


def zs(v):
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def run(mom, volw, corrw, topn, step, gate):
    hold = np.zeros(NH)
    r = np.zeros(n)
    turn = 0.0
    hist = []
    for t in range(60, n - 1):
        if (t - 60) % step == 0:
            if gate and OFF[t]:
                new = np.zeros(NH)
                if DEFN:
                    new[DEFN[0]] = 1.0
                else:
                    new[0] = 1.0
            else:
                sco = np.zeros(NH)
                for k in mom:
                    if t - k < 0:
                        continue
                    sco = sco + zs(Pv[t] / Pv[t - k] - 1.0)
                if volw:
                    v = np.nanstd(Rv[max(0, t - 20):t], axis=0)
                    sco = sco - volw * zs(v)
                if corrw and len(hist) >= 30:
                    L = min(60, len(hist))
                    hr = np.asarray(hist[-L:], float)
                    cs = np.zeros(NH)
                    for j in range(NH):
                        rr = Rv[t - L:t, j]
                        sx, sy = rr.std(), hr.std()
                        cs[j] = np.corrcoef(rr, hr)[0, 1] if sx > 0 and sy > 0 else 0.0
                    cs = np.nan_to_num(cs)
                    sco = sco - corrw * zs(cs)
                top = np.argsort(-sco)[:topn]
                new = np.zeros(NH)
                new[top] = 1.0 / topn
            turn += 0.5 * np.abs(new - hold).sum() * 2.0
            hold = new
        r[t + 1] = float(hold @ Rv[t + 1])
        hist.append(r[t + 1])
    seg = r[61:]
    nv = np.cumprod(1.0 + seg)
    nvb = np.concatenate([[1.0], nv])
    years = len(seg) / TD
    net = (nv[-1] ** (1.0 / years) - 1) * 100 - turn * SIDE / years * 100
    dd = float((nvb / np.maximum.accumulate(nvb) - 1).min() * 100)
    vol = float(seg.std() * np.sqrt(TD) * 100)
    return net, dd, (net / vol if vol > 0 else 0.0), (net / abs(dd) if dd else 0.0), vol, turn / years


GRID = []
for topn in (1, 2, 3):
    for step in (5, 21):
        for gate in (False, True):
            for mom, volw, corrw in (((20, 60), 0.0, 0.0), ((20, 60), 1.0, 0.0),
                                     ((20, 60), 1.0, 0.5), ((60,), 1.0, 0.5),
                                     ((20,), 0.0, 0.0), ((20, 60, 120), 1.0, 0.5)):
                GRID.append((topn, step, gate, mom, volw, corrw))
print()
print('§BX 网格 %d 组（t 算分 t+1 收盘成交，L1 换手 × 单边 5bp）' % len(GRID))
print('%30s %9s %8s %7s %7s %7s %7s' % ('配置', '年化净', '回撤', '夏普', 'Calmar', '波动', '年换手'))
rows = []
for topn, step, gate, mom, volw, corrw in GRID:
    net, dd, shp, cal, vol, tr = run(mom, volw, corrw, topn, step, gate)
    tag = 'top%d/%s%s/mom%s%s' % (topn, 'W' if step == 5 else 'M',
                                  '/GATE' if gate else '',
                                  '+'.join(map(str, mom)),
                                  '/lv%.1f' % volw if volw else '')
    rows.append((cal, net, dd, shp, vol, tr, tag))
    print('%30s %9.2f %8.2f %7.3f %7.3f %7.2f %7.2f' % (tag, net, dd, shp, cal, vol, tr))

rows.sort(reverse=True)
print()
print('前 10 名按 Calmar：')
for cal, net, dd, shp, vol, tr, tag in rows[:10]:
    print('  %-30s 年化 %7.2f  回撤 %7.2f  夏普 %6.3f  Calmar %6.3f' % (tag, net, dd, shp, cal))
print()
print('判据：需 Calmar > 1.290 才够资格当第二条 alpha 腿（本项目纯 ETF 多腿组合）。')
ok = [r for r in rows if r[0] > 1.290]
print('达标 %d / %d 组' % (len(ok), len(rows)))
print('§BX done')
