# -*- coding: utf-8 -*-
"""§Y §W 附近的局部搜索：最大化全折价年化，约束 |DD|<=20 且 最差年>0"""
import pandas as pd, numpy as np, sys, itertools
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
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[s.index.duplicated()==False].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
M=np.column_stack([L[k].values for k in LEGS]); MU=M.mean(axis=0)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]; OILMU=float(np.mean([MU[j] for j in OILS]))
SHIFT=np.zeros(len(LEGS)); SHIFT[OILS]=0.05/TD-OILMU
SHIFT[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]
SHIFT[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def score(w):
    r=M@w+inc1(w[LEGS.index('eq')])+w@SHIFT
    nav=np.cumprod(1+r)
    if nav[-1]<=0 or not np.isfinite(nav[-1]): return None
    ann=nav[-1]**(TD/n)-1
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    sd=r.std(ddof=1)
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/sd*np.sqrt(TD),worst=y.min()*100,
                pos=int((y>0).sum()),cal=ann/abs(dd),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100, w=w.copy())
def ok(m,worst_pos=True,half_cap=None):
    if m is None: return False
    if abs(m['dd'])>20.0: return False
    if worst_pos and m['worst']<=0: return False
    if half_cap is not None and m['half']>half_cap: return False
    return True
seeds={
 'W   §13.3 定稿':[0.392,0.092,0.059,0.102,0.009,0.074,0.009,0.007,0.0,0.055,0.015,0.034,0.023,0.119,0.0,0.010],
 'V3  前沿#3':[0.392,0.078,0.024,0.042,0.029,0.164,0.007,0.004,0.017,0.010,0.005,0.032,0.044,0.073,0.065,0.014],
 'V2  前沿#2':[0.369,0.022,0.036,0.044,0.034,0.196,0.123,0.025,0.021,0.014,0.030,0.005,0.006,0.012,0.027,0.035],
 'V6  前沿#6':[0.379,0.063,0.029,0.067,0.016,0.032,0.089,0.083,0.012,0.016,0.039,0.026,0.0,0.131,0.0,0.015],
}
print('§Y1 种子（全折价口径）')
best=None
for tag,v in seeds.items():
    w=np.array(v,float); w=w/w.sum(); m=score(w)
    print('  %-14s 年化%6.2f 回撤%7.2f 夏普%.3f 最差年%+6.2f 正年%d/7 半区%6.2f  %s'%(
        tag,m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half'],'合格' if ok(m) else '不合格'))
    if ok(m) and (best is None or m['ann']>best['ann']): best=m; bt=tag
print()
print('§Y2 坐标式局部搜索（步长 0.020→0.005→0.002，两两搬移，保 Σw=1）')
cur=best; curtag=bt
rng=np.random.default_rng(20261203)
for step in (0.020,0.010,0.005,0.002):
    improved=True; rounds=0
    while improved and rounds<60:
        improved=False; rounds+=1
        for i,src in enumerate(range(len(LEGS))):
            for j,dst in enumerate(range(len(LEGS))):
                if src==dst or cur['w'][src]<step: continue
                w=cur['w'].copy(); w[src]-=step; w[dst]+=step
                m=score(w)
                if ok(m) and m['ann']>cur['ann']+1e-9:
                    cur=m; improved=True
    print('  步长 %.3f 后：年化%6.2f 回撤%7.2f 夏普%.3f 最差年%+6.2f 正年%d/7 半区%6.2f'%(
        step,cur['ann'],cur['dd'],cur['sh'],cur['worst'],cur['pos'],cur['half']))
print()
print('§Y3 定稿（全折价口径，约束 最差年>0 且 |DD|<=20）')
print('  年化%.2f%% / 夏普%.3f / 回撤%.2f%% / Calmar%.3f / 最差年%+.2f%% / 正年%d/7 / 半区%.2f'%(
    cur['ann'],cur['sh'],cur['dd'],cur['cal'],cur['worst'],cur['pos'],cur['half']))
print('  '+' '.join('%s%.3f'%(k,v) for k,v in zip(LEGS,cur['w']) if v>=0.004))
w=cur['w']
print()
print('§Y4 该权重的六档前瞻敏感性')
for tag,o,nf,g in (('全历史不折价',OILMU*TD,None,None),('只折油气5',5.0,None,None),
                   ('油气5+nq6',5.0,6.0,None),('油气5+nq6+gold3',5.0,6.0,3.0),
                   ('油气3+nq4+gold1',3.0,4.0,1.0),('全折到0',0.0,0.0,0.0)):
    S=np.zeros(len(LEGS)); S[OILS]=(o/100.0)/TD-OILMU
    if nf is not None: S[LEGS.index('nq')]=(nf/100.0)/TD-MU[LEGS.index('nq')]
    if g is not None: S[LEGS.index('gold')]=(g/100.0)/TD-MU[LEGS.index('gold')]
    r=M@w+inc1(w[LEGS.index('eq')])+w@S; nav=np.cumprod(1+r)
    ann=nav[-1]**(TD/n)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    print('  %-20s 年化%6.2f 回撤%7.2f Calmar%6.3f 最差年%+6.2f'%(tag,ann*100,dd*100,ann/abs(dd),y.min()*100))
np.save('data/stock/_final_W2.npy',w)
