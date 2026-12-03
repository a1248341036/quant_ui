# -*- coding: utf-8 -*-
"""§58 「改时点错配」可行性实测

问题：能不能找到与 eq 回撤时点错配的腿，把 Calmar 从 1.31 抬到 2.0？

数据：
  - eq 腿（ens9 top10）日收益：data/stock/_r5o_legs.parquet
  - 商品期货 85 个连续合约：data/futures/fut_main.parquet（2005~2026-12-02）
  - ETF 全池：data/etf/etf_panel.parquet

判据（四个一起看，不能只看 corr）：
  1. corr(eq)                       —— 相关低是必要条件不是充分条件
  2. eq 五大回撤窗口内累计收益        —— 「错配」的定义：eq 亏的时候它不亏
  3. 自身 年化/回撤/Calmar
  4. 两腿组合 eq(1-w)+cand(w) 的 Calmar 提升（w=10/20/30%）

注意：期货连续合约有换月跳空，|r|>15% 置 0（同 ETF 的 |r|>25% 处理）。
      期货收益按保证金计，但这里先按「名义敞口」算组合，最后单独讨论资金效率。
"""
import pandas as pd, numpy as np, warnings, os
warnings.filterwarnings('ignore')
TD = 252.0

# ---------- eq 腿 ----------
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
IDX = R.index
eq = R['eq'].values.astype(float)
print("=== eq 腿 ===")
print("  %s ~ %s   %d 日  年化 %.2f%%  回撤 %.2f%%" % (
    IDX.min().date(), IDX.max().date(), len(IDX),
    ((1+eq).prod()**(TD/len(eq))-1)*100, ((1+eq).cumprod()/np.maximum.accumulate((1+eq).cumprod())-1).min()*100))


def stats(r):
    nv = np.cumprod(1+r)
    ann = (nv[-1]**(TD/len(r))-1)*100
    dd = ((nv/np.maximum.accumulate(nv))-1).min()*100
    vol = r.std(ddof=1)*np.sqrt(TD)*100
    return ann, dd, vol, (ann/abs(dd) if dd < 0 else np.nan), ((1+r).prod()**(TD/len(r))-1)


# ---------- eq 五大回撤窗口 ----------
def dd_windows(r, top=5):
    nv = np.cumprod(1+r)
    run = np.maximum.accumulate(nv)
    under = nv/run - 1
    wins = []
    i = 0
    n = len(r)
    while i < n:
        if under[i] < -0.005:
            j = i
            peak_i = i-1 if i > 0 else 0
            while j < n and under[j] < 0:
                j += 1
            trough = i + int(np.argmin(under[i:j]))
            wins.append((peak_i, trough, min(j, n-1), float(under[trough])))
            i = j
        else:
            i += 1
    wins.sort(key=lambda x: x[3])
    return wins[:top]


EQW = dd_windows(eq, 5)
print("\n=== eq 五大回撤窗口 ===")
for k, (a, b, c, d) in enumerate(EQW, 1):
    print("  #%d  %s~%s  谷底 %s  幅度 %.2f%%  长 %d 日" % (
        k, IDX[a].date(), IDX[c].date(), IDX[b].date(), d*100, c-a+1))


def in_windows(r):
    out = []
    for a, b, c, d in EQW:
        out.append((np.prod(1+r[a:c+1])-1)*100)
    return out


# ---------- 候选腿 ----------
F = pd.read_parquet('data/futures/fut_main.parquet')
F['date'] = pd.to_datetime(F['date'])
F = F.sort_values(['symbol', 'date'])

cands = {}
for sym, g in F.groupby('symbol'):
    s = g.set_index('date')['close'].astype(float)
    s = s[~s.index.duplicated()]
    r = s.pct_change()
    r = r.where(r.abs() <= 0.15, 0.0)          # 换月跳空清理
    r = r.reindex(IDX).fillna(0.0)
    if (r != 0).sum() < 200:                    # 窗口内有效交易日太少则跳过
        continue
    nm = g['name_ex'].iloc[0]
    cands['FUT:' + nm] = r.values

# ETF 候选：窗口内历史够长、流动性够
E = pd.read_parquet('data/etf/etf_panel.parquet', columns=['date', 'code', 'close', 'amount'])
E['date'] = pd.to_datetime(E['date'])
e0, e1 = IDX.min(), IDX.max()
E = E[(E['date'] >= e0) & (E['date'] <= e1)]
for cd, g in E.groupby('code'):
    g = g.sort_values('date')
    if len(g) < len(IDX)*0.85:
        continue
    s = g.set_index('date')['close'].astype(float)
    r = s.pct_change()
    r = r.where(r.abs() <= 0.25, 0.0)
    r = r.reindex(IDX).fillna(0.0)
    cands['ETF:' + str(cd)] = r.values

print("\n候选腿数: 期货 %d + ETF %d = %d" % (
    sum(1 for k in cands if k.startswith('FUT:')), sum(1 for k in cands if k.startswith('ETF:')), len(cands)))

# ---------- 评分 ----------
rows = []
for nm, r in cands.items():
    if np.allclose(r, 0):
        continue
    ann, dd, vol, cal, geo = stats(r)
    cr = float(np.corrcoef(eq, r)[0, 1])
    wr = in_windows(r)
    rows.append(dict(name=nm, ann=ann, dd=dd, vol=vol, calmar=cal, corr=cr,
                     win_ret=float(np.mean(wr)), win_min=float(np.min(wr)),
                     w1=wr[0], w2=wr[1], w3=wr[2], w4=wr[3], w5=wr[4]))
S = pd.DataFrame(rows)

# 两腿组合
def combo_cal(r, w):
    x = (1-w)*eq + w*r
    _, dd, _, cal, _ = stats(x)
    return cal, dd


for w in (0.10, 0.20, 0.30):
    S['cal_w%.0f' % (w*100)] = [combo_cal(cands[n], w)[0] for n in S['name']]
    S['dd_w%.0f' % (w*100)] = [combo_cal(cands[n], w)[1] for n in S['name']]

BASE_CAL, BASE_DD, _, _, _ = stats(eq)
print("\neq 单腿 Calmar %.3f / 回撤 %.2f%%" % (BASE_CAL, BASE_DD))

S['lift'] = S['cal_w20'] - BASE_CAL
S = S.sort_values('lift', ascending=False)

pd.set_option('display.width', 250)
pd.set_option('display.max_rows', 60)
cols = ['name', 'ann', 'dd', 'vol', 'calmar', 'corr', 'win_ret', 'win_min',
        'cal_w10', 'cal_w20', 'cal_w30', 'dd_w20', 'lift']
print("\n=== 按「两腿组合 w=20% 的 Calmar 提升」排序 top 40 ===")
print(S[cols].head(40).round(3).to_string(index=False))

print("\n=== 按 corr 最低排序 top 15（看纯低相关能否带来提升）===")
print(S.sort_values('corr')[cols].head(15).round(3).to_string(index=False))

print("\n=== 判据核对 ===")
print("  Calmar 2.00 需要 w=20%% 时 cal_w20 >= 2.00 : %d 个候选达标" % (S['cal_w20'] >= 2.0).sum())
print("  cal_w30 >= 2.00 : %d 个" % (S['cal_w30'] >= 2.0).sum())
print("  最优 cal_w20 = %.3f (%s)" % (S['cal_w20'].max(), S.loc[S['cal_w20'].idxmax(), 'name']))
print("  最优 cal_w30 = %.3f (%s)" % (S['cal_w30'].max(), S.loc[S['cal_w30'].idxmax(), 'name']))

S.to_csv('data/stock/_r5xae_cand.csv', index=False, encoding='utf-8')
print("\n候选明细已存 data/stock/_r5xae_cand.csv (%d 行)" % len(S))
print("58 done")
