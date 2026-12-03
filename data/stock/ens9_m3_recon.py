# -*- coding: utf-8 -*-
"""§T 对账：M3 在 §12 管线与 §S 管线下的差异定位"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
x=pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et=pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date']=pd.to_datetime(et['date'])
cd=pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date']=pd.to_datetime(cd['date'])
c5=pd.read_parquet('data/etf/_leg_cand5w.parquet'); c5['date']=pd.to_datetime(c5['date'])
c6=pd.read_parquet('data/etf/_leg_cand5w2.parquet'); c6['date']=pd.to_datetime(c6['date'])
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
M=np.column_stack([L[k].values for k in LEGS]); MU=M.mean(axis=0)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]
OILMU=float(np.mean([MU[j] for j in OILS]))
print('各油气腿日均收益×252（算术年化）: '+' '.join('%s=%.2f%%'%(LEGS[j],MU[j]*TD*100) for j in OILS))
print('油气算术均值 = %.2f%%/年  ⇒ 折到 5%% 的日增量 = %.6f'%(OILMU*TD*100, 0.05/TD-OILMU))
print('nq 算术均值 %.2f%%/年'%(MU[LEGS.index('nq')]*TD*100))
W=np.load('data/stock/_final_M3.npy')
oilw=sum(W[j] for j in OILS)
print('M3: 油气总权重 %.3f, nq %.3f, gold %.3f, 权重和 %.4f'%(oilw,W[LEGS.index('nq')],W[LEGS.index('gold')],W.sum()))
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
def shrink1(W,of,nf):
    o=sum(W[j] for j in OILS)
    s=o*(of/TD-OILMU)
    if nf is not None: s=s+W[LEGS.index('nq')]*(nf/TD-MU[LEGS.index('nq')])
    return s
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return ann*100,r.mean()/sd*np.sqrt(TD),sd*np.sqrt(TD)*100,dd*100,ann/abs(dd),y.min()*100,int((y>0).sum()),\
           abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100
print()
print('%-42s%7s%7s%7s%8s%8s%8s%6s'%('口径','年化','夏普','波动','回撤','Calmar','最差年','半区'))
for tag,of,nf in (('历史口径（无折价）',OILMU,None),('油气5% (§12管线)',0.05,None),
                  ('油气5% + nq6% (§12管线)',0.05,0.06)):
    r=M@W+inc1(W[LEGS.index('eq')])+shrink1(W,of,nf)
    a,sh,v,dd,cal,wo,po,ha=full(r)
    print('%-42s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f'%(tag,a,sh,v,dd,cal,wo,ha))
    print('    日增量平移均值 = %.6f (=%.2f%%/年 拖累)'%(shrink1(W,of,nf).mean(), shrink1(W,of,nf).mean()*TD*100))
