# -*- coding: utf-8 -*-
"""§E 诚实新账户口径：无转债权限（cb_pp=0）+ 纳指前瞻 6%/年。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import CASH_YR, ipo_pp, div_pp
TD = 252.0; CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date'] = pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date'] = pd.to_datetime(et['date'])
dates = R.index
def leg(f, c, clip=None):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float); r = s.pct_change()
    if clip: r = r.clip(-clip, clip)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold'] = leg(et, 'sh518880').values; R['bond'] = leg(et, 'sh511260').values
R['bond5'] = leg(et, 'sh511010').values; R['nq'] = leg(x, 'sh513100', 0.21).values
r_cash = (1 + CASH_YR) ** (1 / TD) - 1
yrs = dates.year.to_numpy(); uks = np.unique(yrs); n = len(dates)
def met(r):
    nav = np.cumprod(1 + r); ann = nav[-1] ** (TD / n) - 1; sd = r.std(ddof=1)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    y = np.array([np.prod(1 + r[yrs == k]) - 1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), worst=y.min()*100, pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc_of(eqw):
    pp = ipo_pp(CAP, eqw, 'main') + div_pp(eqw)
    return (1 + pp/100)**(1/TD) - 1
def lab(r):
    return 'eq%.2f cmd%.2f gold%.2f bond%.2f nq%.2f' % (r['eq'], r['cmd'], r['gold'], r['bond'], r['nq'])
HDR = '%-38s%7s%7s%7s%8s%8s%8s%6s' % ('配置', '年化', '夏普', '波动', '回撤', 'Calmar', '最差年', '半区')
mu = R['nq'].mean()
rows = []
for a in [round(0.20+0.05*i,2) for i in range(9)]:
    for c in [0.0,0.05,0.10,0.15,0.20]:
        for d in [round(0.05*i,2) for i in range(7)]:
            for e in [round(0.05*i,2) for i in range(7)]:
                for f in [0.0,0.10,0.20,0.30,0.40]:
                    tot = a+c+d+e+f
                    if tot > 1.0001: continue
                    cash = 1.0-tot
                    rr = (a*R['eq'].values + c*R['cmd'].values + d*R['gold'].values
                          + e*R['bond5'].values + f*R['nq'].values + cash*r_cash)
                    rr = rr + f*((0.06/TD)-mu) + inc_of(a)
                    m = met(rr); m.update(dict(eq=a,cmd=c,gold=d,bond=e,nq=f,cash=cash)); rows.append(m)
G = pd.DataFrame(rows)
print('='*112)
print('§E 诚实新账户口径（无转债权限 cb_pp=0 + 纳指前瞻 6%%）：%d 组' % len(G))
print(HDR)
print('-- E1 Calmar 前 8 --')
for _, r in G.nlargest(8,'cal').iterrows():
    print('%-38s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r),r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['worst'],r['half'],r['pos']))
A = G[(G['dd']>=-20)&(G['worst']>=0)&(G['half']<=30)]
print('-- E2 回撤<=20 且 最差年>=0 且 半区<=30（%d 组），按年化前 8 --' % len(A))
for _, r in A.nlargest(8,'ann').iterrows():
    print('%-38s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r),r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['worst'],r['half'],r['pos']))
print('-- E3 年化>=40: %d / %d 组' % ((G['ann']>=40).sum(), len(G)))
# 用满 DD 预算的推荐档：DD 最接近 -20 且 Calmar 最高
A2 = G[(G['dd']>=-20)]
print('-- E4 回撤<=20 全档，按 Calmar 前 5（用满预算且比率最高）--')
for _, r in A2.nlargest(5,'cal').iterrows():
    print('%-38s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f %d/7' % (lab(r),r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['worst'],r['half'],r['pos']))
