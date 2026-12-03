# -*- coding: utf-8 -*-
"""§BY §BX 的验证轮：择时门配对检验 + 头部配置的路径稳定性 + mom20 参数锐度

§BX 报的 top1/M/mom20 = 36.70/-22.82/Calmar 1.608 是 72 格里挑最大，直接引用即多重比较偏差。
本脚本做三件事：
  ① 择时门（GATE）去留的**配对**检验：24 对同配置对比，看是不是 24/24 全面更差；
  ② 头部 8 组的逐年 + 等长半区年化差(727/727) + 后半段 DD + 最差年；
  ③ mom20 参数锐度：L=10/15/20/25/30/40，如果是尖点就是噪声。
判据：能进组合的前提是「逐年胜率 + 半区年化差 ≤3 + 最差年 > 0」三者同时过。
"""
import pandas as pd, numpy as np

TD = 252.0
SIDE = 0.0005
d = pd.read_parquet('data/etf/etf_panel.parquet', columns=['date', 'code', 'close'])
d['date'] = pd.to_datetime(d['date'])
d['code'] = d['code'].astype(str)
d = d.drop_duplicates(['date', 'code'])
px = d.pivot(index='date', columns='code', values='close').sort_index()
px = px.apply(pd.to_numeric, errors='coerce')
ret = (px.pct_change(fill_method=None)).where(
    (px.pct_change(fill_method=None)).abs() <= 0.25, 0.0)

CAND = sorted(set(['510300', '510500', '159915', '512880', '512690', '515220',
                   '513100', '518880', '512890', '159985', '511260', '511010',
                   '515450', '515020', '510060']))
have = [c for c in CAND if c in px.columns and px[c].notna().sum() > 900]
start = max(px[c].dropna().index[0] for c in have)
idx = px.index[px.index >= start]
P = px.loc[idx, have]
R = ret.loc[idx, have].fillna(0.0)
Pv, Rv = P.values, R.values
n, NH = len(idx), len(have)
ma10 = px['510300'].rolling(10).mean().reindex(idx).values
OFF = px['510300'].reindex(idx).values < ma10
DEFN = [have.index(c) for c in ['511260', '511010', '518880'] if c in have]
YC = idx.year.to_numpy()
YU = np.unique(YC)
YM = [YC == k for k in YU]
NDAY = [int(m.sum()) for m in YM]
FULL = [i for i in range(len(YU)) if NDAY[i] >= 60]
print('窗口 %s ~ %s, %d 日, %d 腿, 走弱日 %.1f%%' % (
    idx[0].date(), idx[-1].date(), n, NH, np.nanmean(OFF) * 100))


def zs(v):
    v = np.asarray(v, float)
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def run(mom, volw, topn, step, gate):
    hold = np.zeros(NH)
    r = np.zeros(n)
    turn = 0.0
    for t in range(60, n - 1):
        if (t - 60) % step == 0:
            if gate and OFF[t]:
                new = np.zeros(NH)
                new[DEFN[0] if DEFN else 0] = 1.0
            else:
                sco = np.zeros(NH)
                for k in mom:
                    if t - k >= 0:
                        sco = sco + zs(Pv[t] / Pv[t - k] - 1.0)
                if volw:
                    sco = sco - volw * zs(np.nanstd(Rv[max(0, t - 20):t], axis=0))
                top = np.argsort(-sco)[:topn]
                new = np.zeros(NH)
                new[top] = 1.0 / topn
            turn += 0.5 * np.abs(new - hold).sum() * 2.0
            hold = new
        r[t + 1] = float(hold @ Rv[t + 1])
    return r, turn


def stats(r, turn):
    seg = r[61:]
    nv = np.cumprod(1.0 + seg)
    nvb = np.concatenate([[1.0], nv])
    years = len(seg) / TD
    gross = (nv[-1] ** (1.0 / years) - 1) * 100
    net = gross - turn * SIDE / years * 100
    dd = float((nvb / np.maximum.accumulate(nvb) - 1).min() * 100)
    vol = float(seg.std() * np.sqrt(TD) * 100)
    # 等长半区（首尾各半，按段落索引对齐到 idx[61:] 的日期）
    dts = idx[61:]
    yc = dts.year.to_numpy()
    N1 = len(seg) // 2
    a1 = (np.prod(1 + seg[:N1]) ** (TD / N1) - 1) * 100
    a2 = (np.prod(1 + seg[N1:]) ** (TD / (len(seg) - N1)) - 1) * 100
    nv2 = nvb[N1:]
    dd2 = float((nv2 / np.maximum.accumulate(nv2) - 1).min() * 100)
    yl = []
    full = []
    for i, y in enumerate(np.unique(yc)):
        m = yc == y
        ix = np.flatnonzero(m)
        if ix.size == 0:
            continue
        yl.append((y, (np.prod(1 + seg[ix]) - 1) * 100))
        if ix.size >= 60:
            full.append(yl[-1][1])
    return net, dd, (net / vol if vol else 0), (net / abs(dd) if dd else 0), \
        abs(a1 - a2), dd2, (min(full) if full else float('nan')), yl


# ① 择时门配对检验
print()
print('=== ① 择时门（走弱日切防御）配对检验 ===')
print('%30s %9s %9s %8s' % ('配置', '无门年化', '有门年化', '差'))
pairs = []
for topn in (1, 2, 3):
    for step in (5, 21):
        for mom, volw in (((20, 60), 0.0), ((20, 60), 1.0), ((60,), 1.0),
                          ((20,), 0.0), ((20, 60, 120), 1.0)):
            r0, t0 = run(mom, volw, topn, step, False)
            r1, t1 = run(mom, volw, topn, step, True)
            s0 = stats(r0, t0)
            s1 = stats(r1, t1)
            pairs.append(s1[0] - s0[0])
            tag = 'top%d/%s/mom%s%s' % (topn, 'W' if step == 5 else 'M',
                                        '+'.join(map(str, mom)),
                                        '/lv%.1f' % volw if volw else '')
            print('%30s %9.2f %9.2f %+8.2f' % (tag, s0[0], s1[0], s1[0] - s0[0]))
gp = np.array(pairs)
print('→ 门有效 %d / %d 对，平均差 %+.2f pp，最好 %+.2f，最差 %+.2f' % (
    (gp > 0).sum(), len(gp), gp.mean(), gp.max(), gp.min()))

# ② 头部配置的路径稳定性
print()
print('=== ② 头部配置路径稳定性（等长半区 %d/%d）===' % (n // 2, n - n // 2))
CANDS = [((20,), 0.0, 1, 21), ((20,), 0.0, 3, 5), ((20,), 0.0, 2, 21),
         ((60,), 1.0, 1, 21), ((60,), 1.0, 2, 5), ((20, 60), 0.0, 3, 5),
         ((20,), 0.0, 3, 21), ((20, 60, 120), 1.0, 3, 21)]
print('%26s %8s %8s %7s %7s %8s %9s %10s' % (
    '配置', '年化', '回撤', '夏普', 'Calmar', '年化差', '后半DD', '最差完整年'))
keep = {}
for mom, volw, topn, step in CANDS:
    r, t = run(mom, volw, topn, step, False)
    net, dd, shp, cal, hd, dd2, wy, yl = stats(r, t)
    tag = 'top%d/%s/mom%s%s' % (topn, 'W' if step == 5 else 'M',
                                '+'.join(map(str, mom)),
                                '/lv%.1f' % volw if volw else '')
    keep[tag] = (net, dd, shp, cal, hd, dd2, wy, yl)
    print('%26s %8.2f %8.2f %7.3f %7.3f %8.2f %9.2f %10.2f' % (
        tag, net, dd, shp, cal, hd, dd2, wy))

print()
for tag in ['top1/M/mom20', 'top3/W/mom20']:
    if tag in keep:
        net, dd, shp, cal, hd, dd2, wy, yl = keep[tag]
        print('%-26s 逐年: %s' % (tag, '  '.join('%d %+7.2f' % (y, v) for y, v in yl)))

# ③ mom20 参数锐度
print()
print('=== ③ mom 单一回看期锐度（top1/M，volw=0）===')
print('%10s %9s %8s %7s %7s' % ('L', '年化', '回撤', '夏普', 'Calmar'))
for L in (5, 10, 15, 20, 25, 30, 40, 60, 90):
    r, t = run((L,), 0.0, 1, 21, False)
    net, dd, shp, cal, hd, dd2, wy, yl = stats(r, t)
    print('%10d %9.2f %8.2f %7.3f %7.3f' % (L, net, dd, shp, cal))

print()
print('=== ③b top3/M 的锐度（更分散，看是否同形状）===')
for L in (5, 10, 15, 20, 25, 30, 40, 60, 90):
    r, t = run((L,), 0.0, 3, 21, False)
    net, dd, shp, cal, hd, dd2, wy, yl = stats(r, t)
    print('%10d %9.2f %8.2f %7.3f %7.3f  年化差 %5.2f  最差完整年 %+6.2f' % (
        L, net, dd, shp, cal, hd, wy))
print()
print('§BY done')
