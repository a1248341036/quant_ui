# -*- coding: utf-8 -*-
"""§BH 风格腿前瞻折价敏感性：515020(银行) / 515220(煤炭) 折到 6% 与 4% 后 27.64 还剩多少"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
def rd(p):
    d=pd.read_parquet(p)
    if 'date' in d.columns: d['date']=pd.to_datetime(d['date'])
    return d
fs=[rd(p) for p in ['data/etf/_cross_etf_sina.parquet','data/etf/_bond_gold_sina.parquet',
    'data/etf/_leg_cand_sina.parquet','data/etf/_leg_cand5w.parquet','data/etf/_leg_cand5w2.parquet',
    'data/etf/_style_legs.parquet']]
pool=pd.concat([f[['date','code','close']] for f in fs]).drop_duplicates(['date','code'])
CODE={'gold':'sh518880','b5':'sh511010','nq':'sh513100','dlv':'sh512890','soy':'sz159985',
 'bond':'sh511260','sb':'sh511360','oil':'sz162411','oil2':'sz161129','oil3':'sz162719',
 'oil4':'sh501018','ind':'sz164824','oil5':'sz160416','gz':'sh511020'}
def legmat(code):
    g=pool[pool['code']==code].sort_values('date')
    s=g.set_index('date')['close'].astype(float); s=s[s.index.duplicated()==False]
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
z=np.load('data/stock/_frontier_hd3_style.npz')
legs=list(z['legs']); w=z['cap20']
N=len(legs)
C={'eq':pd.Series(R['eq'].values,index=idx),'cmd':pd.Series(R['cmd'].values,index=idx)}
for k,code in CODE.items(): C[k]=legmat(code)
for k in legs:
    if k not in C: C[k]=legmat(k)
DF=np.column_stack([C[k].values for k in legs])
MU=DF.mean(0); I={k:i for i,k in enumerate(legs)}
oils=[I[k] for k in legs if k.startswith('oil')]
YC=idx.year.to_numpy(); YU=np.unique(YC); YM=[YC==k for k in YU]; N1=len(idx)//2
INC={round(float(e),3):(1+(ipo_pp(CAP,float(e),'main')+div_pp(float(e)))/100)**(1/TD)-1 for e in np.arange(0,1.0001,0.05)}
KS=sorted(INC)
def incL(e):
    e=min(max(float(e),0.0),1.0)
    lo=max([k for k in KS if k<=e]); hi=min([k for k in KS if k>=e])
    return INC[lo] if lo==hi else INC[lo]+(e-lo)/(hi-lo)*(INC[hi]-INC[lo])
def report(tag,r_fwd):
    v=np.zeros(N)
    OM=float(np.mean([MU[i] for i in oils]))
    for i in oils: v[i]=0.05/TD-MU[i]
    for k in ('nq','spx','de','nky','hst','china','ind'):
        if k in I: v[I[k]]=0.06/TD-MU[I[k]]
    if 'gold' in I: v[I['gold']]=0.03/TD-MU[I['gold']]
    if r_fwd is not None:
        for k in ('sh515020','sh515220'): v[I[k]]=r_fwd/TD-MU[I[k]]
    pr=DF@w+incL(w[I['eq']])+float(w@v)
    nv=np.cumprod(1+pr)
    dd=float((nv/np.maximum.accumulate(nv)-1).min()*100)
    ann=float((nv[-1]**(TD/len(pr))-1)*100)
    wy=min(float(nv[YM[i]][-1]/(nv[YM[i]][0]/(1+pr[YM[i]][0]))-1)*100 for i in range(len(YU)))
    a1=(nv[N1-1]**(TD/N1)-1)*100; a2=((nv[-1]/nv[N1-1])**(TD/(len(pr)-N1))-1)*100
    print('%-28s 年化 %7.2f  回撤 %8.2f  前半年化 %7.2f  年化差 %5.2f  最差年 %+7.3f'%(tag,ann,dd,a1,abs(a1-a2),wy))
print('§BH cap20 解（年化差<=3 口径）的前瞻敏感性')
print('  权重: '+' '.join('%s%.4f'%(legs[i],w[i]) for i in range(N) if w[i]>0.005))
print('  银行515020 历史年化 %.2f%% / 煤炭515220 历史年化 %.2f%%'%(MU[I['sh515020']]*TD*100,MU[I['sh515220']]*TD*100))
for tag,r in (('保持历史均值',None),('两腿折 8%/年',0.08),('两腿折 6%/年',0.06),('两腿折 4%/年',0.04),('两腿折 0%/年',0.0)):
    report(tag,r)
print()
print('§BH done')
