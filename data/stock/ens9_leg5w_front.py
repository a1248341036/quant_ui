# -*- coding: utf-8 -*-
"""第 5w 轮补 2：回撤<=20 前沿定向搜索（eq 抬到 0.40~0.60，用 oil/ind 换回撤）。"""
import pandas as pd, numpy as np, sys, itertools
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
dates=R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index()
    s=s[~s.index.duplicated()].astype(float); r=s.pct_change()
    r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold']=leg(et,'sh518880'); R['b5']=leg(et,'sh511010')
R['nq']=leg(x,'sh513100'); R['soy']=leg(cd,'sz159985'); R['dlv']=leg(cd,'sh512890')
R['sb']=leg(cd,'sh511360'); R['oil']=leg(c5,'sz162411'); R['ind']=leg(c5,'sz164824')
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc(ew):
    pp=ipo_pp(CAP, ew, 'main')+div_pp(ew)
    return (1+pp/100)**(1/TD)-1
out=[]
for eq,oil,ind,gold,nq,soy,dlv in itertools.product(
        [0.40,0.45,0.50,0.55],[0,.05,.10,.15,.20],[0,.05,.10,.15],
        [0,.10,.20],[0,.10,.20,.30],[0,.10],[0,.10]):
    tot=eq+oil+ind+gold+nq+soy+dlv
    if tot>1.0001: continue
    r=(eq*R['eq'].values+oil*R['oil'].values+ind*R['ind'].values+gold*R['gold'].values
       +nq*R['nq'].values+soy*R['soy'].values+dlv*R['dlv'].values+(1-tot)*R['sb'].values)
    m=met(r+inc(eq)); m.update(dict(eq=eq,oil=oil,ind=ind,gold=gold,nq=nq,soy=soy,dlv=dlv)); out.append(m)
G=pd.DataFrame(out); G.to_parquet('data/stock/_r5w_front.parquet')
HDR='%-46s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区')
def lab(r):
    return 'eq%.2f oil%.2f ind%.2f gold%.2f nq%.2f soy%.2f dlv%.2f'%(
        r['eq'],r['oil'],r['ind'],r['gold'],r['nq'],r['soy'],r['dlv'])
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)]
print('总组 %d；7/7+最差年>=0+半区<=30：%d'%(len(G),len(A)))
for lim in (-20,-18,-15,-12):
    S=A[A['dd']>=lim]
    print(); print('-- 回撤<=%d%%：%d 组，按年化前 5 --'%(abs(lim),len(S))); print(HDR)
    for _,r in S.nlargest(5,'ann').iterrows():
        print('%-46s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(lab(r),r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
    print('  -- 同集合 按 Calmar 前 3 --')
    for _,r in S.nlargest(3,'cal').iterrows():
        print('%-46s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(lab(r),r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
print(); print('-- 年化>=40 且 回撤<=20：%d / %d'%(((G['ann']>=40)&(G['dd']>=-20)).sum(),len(G)))
