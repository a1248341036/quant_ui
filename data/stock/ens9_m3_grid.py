# -*- coding: utf-8 -*-
"""§U 唯一权威管线：M3 多腿前瞻网格（油气/纳指/黄金/标普）+ REIT 等权篮子对照"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb','spx']
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
x=pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et=pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date']=pd.to_datetime(et['date'])
cd=pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date']=pd.to_datetime(cd['date'])
c5=pd.read_parquet('data/etf/_leg_cand5w.parquet'); c5['date']=pd.to_datetime(c5['date'])
c6=pd.read_parquet('data/etf/_leg_cand5w2.parquet'); c6['date']=pd.to_datetime(c6['date'])
nl=pd.read_parquet('data/etf/_new_legs.parquet'); nl['date']=pd.to_datetime(nl['date'])
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
L['spx']=leg(nl,'sh513500')
M=np.column_stack([L[k].values for k in LEGS]); MU=M.mean(axis=0)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]
OILMU=float(np.mean([MU[j] for j in OILS]))
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
def shift(W,legname,f_ann):
    """把某腿的年化前瞻从历史算术均值平移过去（f_ann 为百分数；f_ann=None 表示不动）"""
    if f_ann is None: return 0.0
    if legname=='OIL':
        return sum(W[j] for j in OILS)*((f_ann/100.0)/TD-OILMU)
    j=LEGS.index(legname); return W[j]*((f_ann/100.0)/TD-MU[j])
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return ann*100,r.mean()/sd*np.sqrt(TD),sd*np.sqrt(TD)*100,dd*100,ann/abs(dd),y.min()*100,int((y>0).sum()),\
           abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100
W=np.load('data/stock/_final_M3.npy')
if len(W)==16:
    W=np.append(W,0.0)
print('M3 权重长度',len(W),'和 %.4f'%W.sum())
print('油气算术均值 %.2f%%/年；nq %.2f%%；gold %.2f%%；spx %.2f%%'%(
    OILMU*TD*100,MU[LEGS.index('nq')]*TD*100,MU[LEGS.index('gold')]*TD*100,MU[LEGS.index('spx')]*TD*100))
print()
print('%-46s%7s%7s%7s%8s%8s%8s%6s'%('口径','年化','夏普','波动','回撤','Calmar','最差年','半区'))
def run(tag,W_,fwd):
    r=M@W_+inc1(W_[LEGS.index('eq')])
    for k,f in fwd.items(): r=r+shift(W_,k,f)
    a,sh,v,dd,cal,wo,po,ha=full(r)
    print('%-46s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f'%(tag,a,sh,v,dd,cal,wo,ha))
    return a,dd,cal
run('M3 全历史（无折价）',W,{})
run('M3 油气5%',W,{'OIL':5.0})
run('M3 油气5% + nq6%  ← §12 定稿',W,{'OIL':5.0,'nq':6.0})
print('-'*98)
for g in (9.0,6.0,3.0,0.0):
    run('M3 油气5 + nq6 + 黄金%.0f%%'%g,W,{'OIL':5.0,'nq':6.0,'gold':g})
W2=dict(zip(LEGS,W)); W2['gold']=W2['gold']-0.10; W2['spx']=0.10
W2v=np.array([W2[k] for k in LEGS])
print('-'*98)
run('M3s gold-10 换 spx10（油气5+nq6+spx6）',W2v,{'OIL':5.0,'nq':6.0,'spx':6.0})
run('M3s 同上 + 黄金6%',W2v,{'OIL':5.0,'nq':6.0,'spx':6.0,'gold':6.0})
run('M3s 同上 + 黄金3%',W2v,{'OIL':5.0,'nq':6.0,'spx':6.0,'gold':3.0})
print()
print('§U 杠杆核对（f=2.30%，k 取质押回购上限 1.14）')
for tag,W_,fwd in (('M3 双折价',W,{'OIL':5.0,'nq':6.0}),
                   ('M3 全历史',W,{}),
                   ('M3s 双折价+spx',W2v,{'OIL':5.0,'nq':6.0,'spx':6.0})):
    a,dd,cal=run(tag,W_,fwd)
    for k in (1.14,1.20,1.30):
        ak=k*a-(k-1)*2.30; dk=k*dd
        print('      x%.2f -> %6.2f%% / %7.2f%%  %s'%(k,ak,dk,'双过' if ak>=40 and abs(dk)<=20 else ''))
