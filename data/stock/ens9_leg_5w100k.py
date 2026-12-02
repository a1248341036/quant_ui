# -*- coding: utf-8 -*-
"""第 5q 轮：5 万可执行口径下的多腿组合前沿（eq + cb_etf + cmd + gold + bond5 + nq）。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import CASH_YR, ipo_pp, cb_pp, div_pp

TD = 252.0
CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date'] = pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date'] = pd.to_datetime(et['date'])
dates = R.index


def leg(f, c, clip=None):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float)
    r = s.pct_change()
    if clip:
        r = r.clip(-clip, clip)
    px = (1 + r.fillna(0)).cumprod()
    return px.pct_change(fill_method=None).reindex(dates).fillna(0.0)


R['cb_etf'] = leg(x, 'sh511380').values
R['gold'] = leg(et, 'sh518880').values
R['bond'] = leg(et, 'sh511260').values
R['bond5'] = leg(et, 'sh511010').values
R['nq'] = leg(x, 'sh513100', 0.21).values
r_cash = (1 + CASH_YR) ** (1 / TD) - 1
yrs = dates.year.to_numpy()
uks = np.unique(yrs)
n = len(dates)


def met(r):
    nav = np.cumprod(1 + r)
    ann = nav[-1] ** (TD / n) - 1
    sd = r.std(ddof=1)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    y = np.array([np.prod(1 + r[yrs == k]) - 1 for k in uks])
    return dict(ann=ann * 100, sh=r.mean() / sd * np.sqrt(TD), vol=sd * np.sqrt(TD) * 100,
                dd=dd * 100, cal=ann / abs(dd), worst=y.min() * 100,
                pos=int((y > 0).sum()), half=abs((np.prod(1 + r[yrs <= uks[3]]) - 1)
                                                  - (np.prod(1 + r[yrs > uks[3]]) - 1)) * 100)


def inc_of(eqw, with_cb_ipo=True):
    pp = ipo_pp(CAP, eqw, 'main') + div_pp(eqw) + (cb_pp(CAP) if with_cb_ipo else 0.0)
    return (1 + pp / 100) ** (1 / TD) - 1


def prow(w, r, tag=''):
    m = met(r)
    return ('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' %
            (tag, m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['worst'], m['half'], m['pos']))


HDR = '%-42s%7s%7s%7s%8s%8s%8s%6s' % ('配置', '年化', '夏普', '波动', '回撤', 'Calmar', '最差年', '半区')

# ---------- §A 单腿画像 ----------
print('=' * 118)
print('§A 2020-11-25~2026-11-24（%d 日）单腿画像（含收入项前）' % n)
print(HDR)
for k in ('eq', 'cb', 'cb_etf', 'cmd', 'gold', 'bond', 'bond5', 'nq'):
    print(prow(None, R[k].values, k))

# ---------- §B 5 万可执行网格 ----------
eqs = [round(0.20 + 0.05 * i, 2) for i in range(9)]          # .20-.60
cbs = [0.0, 0.10, 0.15]
cmds = [0.0, 0.05, 0.10, 0.15, 0.20]
golds = [round(0.05 * i, 2) for i in range(7)]               # 0-.30
bonds = [round(0.05 * i, 2) for i in range(7)]               # 0-.30
nqs = [0.0, 0.10, 0.20, 0.30, 0.40]

rows = []
for a in eqs:
    for b in cbs:
        for c in cmds:
            for d in golds:
                for e in bonds:
                    for f in nqs:
                        tot = a + b + c + d + e + f
                        if tot > 1.0001:
                            continue
                        cash = 1.0 - tot
                        r = (a * R['eq'].values + b * R['cb_etf'].values + c * R['cmd'].values
                             + d * R['gold'].values + e * R['bond5'].values + f * R['nq'].values
                             + cash * r_cash)
                        r = r + inc_of(a)
                        m = met(r)
                        rows.append(dict(eq=a, cb=b, cmd=c, gold=d, bond=e, nq=f, cash=cash, **m))
G = pd.DataFrame(rows)
print()
print('=' * 118)
print('§B 5 万可执行网格：%d 组（cb 用 511380 转债 ETF 代 转债权限, 防御腿用 511010, cmd<=0.20）' % len(G))
print(HDR)


def lab(r):
    return 'eq%.2f cb%.2f cmd%.2f gold%.2f bond%.2f nq%.2f' % (r['eq'], r['cb'], r['cmd'], r['gold'], r['bond'], r['nq'])


print('-- B1 Calmar 前 10 --')
for _, r in G.nlargest(10, 'cal').iterrows():
    print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['worst'], r['half'], r['pos']))
print('-- B2 回撤<=20 且 最差年>=0 且 半区<=30，按年化前 10 --')
A = G[(G['dd'] >= -20) & (G['worst'] >= 0) & (G['half'] <= 30)]
print('   合格 %d 组' % len(A))
for _, r in A.nlargest(10, 'ann').iterrows():
    print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['worst'], r['half'], r['pos']))
print('-- B3 回撤<=20（不设最差年/半区门），按年化前 10 --')
B = G[G['dd'] >= -20]
print('   合格 %d 组；其中 最差年>=0 且 半区<=30 的 %d 组' % (len(B), len(A)))
for _, r in B.nlargest(10, 'ann').iterrows():
    print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['worst'], r['half'], r['pos']))
print('-- B4 年化>=40 档 --')
C = G[G['ann'] >= 40]
print('   %d / %d 组' % (len(C), len(G)))
if len(C):
    for _, r in C.nlargest(6, 'cal').iterrows():
        print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['worst'], r['half'], r['pos']))

# ---------- §C 前瞻 nq=6% ----------
mu = R['nq'].mean()
fwd_r = lambda r, f: r + r['nq'] * ((f / TD) - mu) if False else None
print()
print('=' * 118)
print('§C 前瞻：nq 折到 6%/年（纳指窗口 12.9% 含 2023-24 AI 泡沫）')
G2 = G.copy()
for col in ('ann', 'sh', 'vol', 'dd', 'cal', 'worst', 'half', 'pos'):
    G2[col] = np.nan
new = []
for _, r in G.iterrows():
    w = dict(eq=r['eq'], cb=r['cb'], cmd=r['cmd'], gold=r['gold'], bond=r['bond'], nq=r['nq'], cash=r['cash'])
    rr = (w['eq'] * R['eq'].values + w['cb'] * R['cb_etf'].values + w['cmd'] * R['cmd'].values
          + w['gold'] * R['gold'].values + w['bond'] * R['bond5'].values + w['nq'] * R['nq'].values
          + w['cash'] * r_cash)
    rr = rr + w['nq'] * ((0.06 / TD) - mu) + inc_of(w['eq'])
    m = met(rr); m.update(w); new.append(m)
G2 = pd.DataFrame(new)
print(HDR)
print('-- C1 Calmar 前 8 --')
for _, r in G2.nlargest(8, 'cal').iterrows():
    print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['worst'], r['half'], r['pos']))
print('-- C2 回撤<=20 且 最差年>=0 且 半区<=30，按年化前 8 --')
A2 = G2[(G2['dd'] >= -20) & (G2['worst'] >= 0) & (G2['half'] <= 30)]
print('   合格 %d 组' % len(A2))
for _, r in A2.nlargest(8, 'ann').iterrows():
    print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['worst'], r['half'], r['pos']))
print('-- C3 年化>=40 档: %d / %d 组' % ((G2['ann'] >= 40).sum(), len(G2)))

# ---------- §D 收入项拆解 & bond vs bond5 ----------
print()
print('=' * 118)
print('§D 收入项拆解（5 万，仅主板）与防御腿对照')
print('%-28s%8s%8s%8s%8s' % ('项', 'pp/年', '', '', ''))
for tag, v in (('打新（主板, eq=W）', None),):
    pass
for eqw in (0.20, 0.30, 0.40, 0.50, 0.60):
    print('eq=%.2f  打新 %.2fpp + 股息 %.2fpp + 转债打新 %.2fpp = %.2fpp' %
          (eqw, ipo_pp(CAP, eqw, 'main'), div_pp(eqw), cb_pp(CAP),
           ipo_pp(CAP, eqw, 'main') + div_pp(eqw) + cb_pp(CAP)))
print()
best = G.nlargest(1, 'cal').iloc[0]
print('Calmar 最优组 %s 的收入项敏感性：' % lab(best))
for wcb in (True, False):
    rr = (best['eq'] * R['eq'].values + best['cb'] * R['cb_etf'].values + best['cmd'] * R['cmd'].values
          + best['gold'] * R['gold'].values + best['bond'] * R['bond5'].values + best['nq'] * R['nq'].values
          + best['cash'] * r_cash) + inc_of(best['eq'], with_cb_ipo=wcb)
    print(prow(None, rr, '  含转债打新' if wcb else '  不含转债打新'))
print()
print('防御腿 head-to-head（其余权重固定 eq%.2f cb%.2f cmd%.2f gold%.2f nq%.2f，防御腿 0.15）' % (best['eq'], best['cb'], best['cmd'], best['gold'], best['nq']))
for nm in ('bond', 'bond5'):
    rest = 1.0 - 0.15 - (best['eq'] + best['cb'] + best['cmd'] + best['gold'] + best['nq'])
    rr = (best['eq'] * R['eq'].values + best['cb'] * R['cb_etf'].values + best['cmd'] * R['cmd'].values
          + best['gold'] * R['gold'].values + 0.15 * R[nm].values + best['nq'] * R['nq'].values
          + max(rest, 0.0) * r_cash) + inc_of(best['eq'])
    print(prow(None, rr, '  ' + nm))
G.to_parquet('data/stock/_r5q_grid.parquet')
print()
print('网格已存 data/stock/_r5q_grid.parquet')
