# -*- coding: utf-8 -*-
"""§M 前沿定稿：三档最高年化配置的完整权重与逐年/分半/删腿核对"""
import pandas as pd, numpy as np, sys, json
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0; F=2.30
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
c6 = pd.read_parquet('data/etf/_leg_cand5w2.parquet');     c6['date']=pd.to_datetime(c6['date'])
dates=R.index
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
M=np.column_stack([L[k].values for k in LEGS])
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]
MU=M.mean(axis=0); OILMU=float(np.mean([MU[j] for j in OILS]))
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
def shrink1(W,of,nf):
    o=sum(W[j] for j in OILS)
    s=o*(of/TD-OILMU)
    if nf is not None: s=s+W[LEGS.index('nq')]*(nf/TD-MU[LEGS.index('nq')])
    return s
G=pd.read_parquet('data/stock/_r5w2_rand.parquet')
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)&(G['dd'].abs()<=20.0)].reset_index(drop=True)
def full(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD),vol=sd*np.sqrt(TD)*100,dd=dd*100,
                cal=ann/abs(dd),worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100, y=y)
def pick(of,nf,topn=80):
    approx=A['ann'].values+A['w'].apply(lambda W: shrink1(W,of,nf)).values*TD*100
    sc=A.assign(ap=approx).sort_values('ap',ascending=False).head(topn)
    best=None
    for _,row in sc.iterrows():
        W=row['w']; r=M@W+inc1(W[LEGS.index('eq')])+shrink1(W,of,nf)
        m=full(r); m['W']=W
        if abs(m['dd'])<=20 and m['pos']>=7 and m['worst']>=0:
            if best is None or m['ann']>best['ann']: best=m
    return best
P={}
for tag,of,nf in (('M0 油气0%',0.0,None),('M1 窗口 油气历史',OILMU*TD,None),('M2 油气5%',0.05,None),('M3 双折价',0.05,0.06)):
    b=pick(of,nf); P[tag]=b
    w=b['W']
    print('='*100); print(tag)
    print('  权重 '+' '.join('%s=%.3f'%(LEGS[j],w[j]) for j in range(len(LEGS)) if w[j]>=0.004))
    print('  年化%.2f 夏普%.3f 波动%.2f 回撤%.2f Calmar%.3f 波动/DD%.3f 最差年%.2f 正年%d/7 半区差%.2f'%(
        b['ann'],b['sh'],b['vol'],b['dd'],b['cal'],b['vol']/abs(b['dd']),b['worst'],b['pos'],b['half']))
    print('  逐年 '+' '.join('%d:%6.1f%%'%(k,v*100) for k,v in zip(uks,b['y'])))
    np.save('data/stock/_final_%s.npy'%tag.split()[0],w)
print('='*100)
print('§N 加 1.14 倍杠杆（质押回购 2.30%，ann_k = k*ann-(k-1)*f，dd_k = k*dd）')
for tag in P:
    b=P[tag]
    for k in (1.00,1.14,1.382):
        ak=k*b['ann']-(k-1)*F; dk=k*b['dd']
        print('  %-10s x%.3f -> 年化 %6.2f%%  回撤 %7.2f%%'%(tag,k,ak,dk))
