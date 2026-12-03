# -*- coding: utf-8 -*-
"""第 5r 轮 §F：现金腿换成 511360 短融 + 加入红利低波/豆粕，诚实口径（无转债权限、纳指 6%）。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import CASH_YR, ipo_pp, div_pp
TD = 252.0; CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date'] = pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date'] = pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date'] = pd.to_datetime(cd['date'])
dates = R.index
def leg(f, c, clip=None):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float); r = s.pct_change()
    if clip: r = r.clip(-clip, clip)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold'] = leg(et, 'sh518880').values; R['bond5'] = leg(et, 'sh511010').values
R['nq'] = leg(x, 'sh513100', 0.21).values
R['soy'] = leg(cd, 'sz159985').values; R['dlv'] = leg(cd, 'sh512890', 0.21).values
R['sb'] = leg(cd, 'sh511360').values
r_cash = (1 + CASH_YR) ** (1 / TD) - 1
yrs = dates.year.to_numpy(); uks = np.unique(yrs); n = len(dates); mu = R['nq'].mean()
def met(r):
    nav = np.cumprod(1 + r); ann = nav[-1] ** (TD / n) - 1; sd = r.std(ddof=1)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    y = np.array([np.prod(1 + r[yrs == k]) - 1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=sd*np.sqrt(TD)*100/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc_of(eqw):
    return (1 + (ipo_pp(CAP, eqw, 'main') + div_pp(eqw))/100)**(1/TD) - 1
def lab(w):
    return 'eq%.2f cmd%.2f gold%.2f b5%.2f nq%.2f dlv%.2f soy%.2f' % (
        w['eq'], w['cmd'], w['gold'], w['bond5'], w['nq'], w['dlv'], w['soy'])
def run(fwd=None, cashleg='sb'):
    out = []
    for a in [round(0.20+0.05*i,2) for i in range(7)]:
        for c in [0.0,0.05,0.10,0.15,0.20]:
            for d in [round(0.05*i,2) for i in range(6)]:
                for e in [round(0.05*i,2) for i in range(7)]:
                    for f in [0.0,0.10,0.20,0.30]:
                        for g in [0.0,0.05,0.10,0.15]:
                            for h in [0.0,0.05,0.10]:
                                tot = a+c+d+e+f+g+h
                                if tot > 1.0001: continue
                                rest = 1.0-tot
                                rr = (a*R['eq'].values + c*R['cmd'].values + d*R['gold'].values
                                      + e*R['bond5'].values + f*R['nq'].values + g*R['dlv'].values
                                      + h*R['soy'].values + rest*R[cashleg].values)
                                if fwd is not None:
                                    rr = rr + f*((fwd/TD)-mu)
                                m = met(rr + inc_of(a))
                                m.update(dict(eq=a,cmd=c,gold=d,bond5=e,nq=f,dlv=g,soy=h,rest=rest))
                                out.append(m)
    return pd.DataFrame(out)
HDR = '%-42s%7s%7s%7s%8s%8s%7s%8s%6s' % ('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区')
def report(tag, G, nsh=8):
    print(); print('=' * 122); print('%s：%d 组（余额给 511360 短融 2.24%%，无转债打新）' % (tag, len(G))); print(HDR)
    print('-- Calmar 前 %d --' % nsh)
    for _, r in G.nlargest(nsh, 'cal').iterrows():
        print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['ratio'], r['worst'], r['half'], r['pos']))
    A = G[(G['dd']>=-20)&(G['worst']>=0)&(G['half']<=30)]
    print('-- 回撤<=20 且 最差年>=0 且 半区<=30（%d 组），按年化前 %d --' % (len(A), nsh))
    for _, r in A.nlargest(nsh, 'ann').iterrows():
        print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['ratio'], r['worst'], r['half'], r['pos']))
    print('-- 年化>=40 档: %d / %d' % ((G['ann']>=40).sum(), len(G)))
    print('-- 夏普最高 3 --')
    for _, r in G.nlargest(3, 'sh').iterrows():
        print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['ratio'], r['worst'], r['half'], r['pos']))
    print('-- 波动/回撤 最高 3 --')
    for _, r in G.nlargest(3, 'ratio').iterrows():
        print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f %d/7' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['ratio'], r['worst'], r['half'], r['pos']))
    return G
G1 = report('§F1 纳指窗口口径', run(fwd=None))
G2 = report('§F2 纳指前瞻 6%/年（诚实）', run(fwd=0.06))
G1.to_parquet('data/stock/_r5s_grid_w.parquet'); G2.to_parquet('data/stock/_r5s_grid_f.parquet')
