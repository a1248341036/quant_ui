# -*- coding: utf-8 -*-
"""第 5u 轮定稿：拆分置 0 修正 + 5 万可执行腿 + 短融现金，双口径全网格。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import CASH_YR, ipo_pp, cb_pp, div_pp
TD = 252.0; CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date'] = pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date'] = pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date'] = pd.to_datetime(cd['date'])
dates = R.index
def leg(f, c, split=0.25):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float); r = s.pct_change()
    r = r.where(r.abs() <= split, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold'] = leg(et, 'sh518880'); R['bond5'] = leg(et, 'sh511010'); R['bond'] = leg(et, 'sh511260')
R['nq'] = leg(x, 'sh513100'); R['soy'] = leg(cd, 'sz159985')
R['dlv'] = leg(cd, 'sh512890'); R['sb'] = leg(cd, 'sh511360')
yrs = dates.year.to_numpy(); uks = np.unique(yrs); n = len(dates); mu = R['nq'].mean()
def met(r):
    nav = np.cumprod(1 + r); ann = nav[-1] ** (TD / n) - 1; sd = r.std(ddof=1)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    y = np.array([np.prod(1 + r[yrs == k]) - 1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc_of(eqw, cbi):
    pp = ipo_pp(CAP, eqw, 'main') + div_pp(eqw) + (cb_pp(CAP) if cbi else 0.0)
    return (1 + pp/100)**(1/TD) - 1
def lab(w):
    return 'eq%.2f cmd%.2f gold%.2f b5%.2f nq%.2f dlv%.2f soy%.2f' % (
        w['eq'], w['cmd'], w['gold'], w['bond5'], w['nq'], w['dlv'], w['soy'])
def run(fwd, cbi):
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
                                rr = (a*R['eq'].values + c*R['cmd'].values + d*R['gold'].values
                                      + e*R['bond5'].values + f*R['nq'].values + g*R['dlv'].values
                                      + h*R['soy'].values + (1.0-tot)*R['sb'].values)
                                if fwd is not None: rr = rr + f*((fwd/TD)-mu)
                                m = met(rr + inc_of(a, cbi))
                                m.update(dict(eq=a,cmd=c,gold=d,bond5=e,nq=f,dlv=g,soy=h,rest=round(1.0-tot,4)))
                                out.append(m)
    return pd.DataFrame(out)
HDR = '%-40s%7s%7s%7s%8s%8s%7s%8s%6s' % ('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区')
def report(tag, G):
    print(); print('=' * 122); print('%s：%d 组' % (tag, len(G))); print(HDR)
    A = G[(G['pos']==7)&(G['worst']>=0)&(G['half']<=30)]
    B = A[A['dd']>=-20]
    for S, nm in ((A,'7/7+最差年>=0+半区<=30'), (B,'  再加 回撤<=20')):
        print('-- %s：%d 组，按 Calmar 前 5 --' % (nm, len(S)))
        for _, r in S.nlargest(5,'cal').iterrows():
            print('%-40s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['ratio'], r['worst'], r['half']))
        print('-- 同集合 按年化前 3 --')
        for _, r in S.nlargest(3,'ann').iterrows():
            print('%-40s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f' % (lab(r), r['ann'], r['sh'], r['vol'], r['dd'], r['cal'], r['ratio'], r['worst'], r['half']))
    print('-- 年化>=40 档：%d / %d' % ((G['ann']>=40).sum(), len(G)))
    return G
G1 = report('§G1 纳指窗口口径（17.58%/年）+ 无转债打新', run(None, False))
G2 = report('§G2 纳指窗口口径 + 含转债打新', run(None, True))
G3 = report('§G3 纳指前瞻 6%/年 + 无转债打新（最诚实）', run(0.06, False))
for t, G in (('w0', G1), ('w1', G2), ('f0', G3)):
    G.to_parquet('data/stock/_r5u_%s.parquet' % t)
print()
print('done, grids saved _r5u_{w0,w1,f0}.parquet')
