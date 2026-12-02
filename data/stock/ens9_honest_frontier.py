# -*- coding: utf-8 -*-
"""§V 诚实前沿：所有高收益腿全部折价后，无杠杆 |DD|<=20% 的年化上限"""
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
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]; OILMU=float(np.mean([MU[j] for j in OILS]))
SHIFT=np.zeros(len(LEGS))   # 每腿的日增量平移（在 Σw=1 下与权重线性）
SHIFT[OILS]=0.05/TD-OILMU
SHIFT[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]
SHIFT[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
print('每腿日增量平移（×252 折年化）:')
for j,k in enumerate(LEGS):
    if abs(SHIFT[j])>1e-9: print('  %-6s %+7.2f%%/年'%(k,SHIFT[j]*TD*100))
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
C=pd.read_parquet('data/stock/_r5w2_rand.parquet')
print('候选 %d 组'%len(C))
Wc=np.stack(C['w'].to_numpy()).astype(float)
Wc=np.nan_to_num(Wc)
tot=Wc.sum(axis=1); ok=np.abs(tot-1.0)<1e-6
Wc=Wc[ok]; print('Σw=1 的候选 %d 组'%len(Wc))
lin=M@np.ones(len(LEGS))  # dummy
base_mean=M.mean(axis=0)
approx=(Wc@base_mean)+(Wc@SHIFT)+inc1(np.clip(Wc[:,LEGS.index('eq')],0,0.5)).mean()
order=np.argsort(-approx)[:400]
print('取近似前 400 组做精确重算（全部折价口径）')
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r)
    if nav[-1]<=0: return None
    ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD),vol=sd*np.sqrt(TD)*100,dd=dd*100,cal=ann/abs(dd),
                worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
out=[]
for i in order:
    w=Wc[i]
    r=M@w+inc1(w[LEGS.index('eq')])+w@SHIFT
    m=full(r)
    if m is None: continue
    m['W']=w; out.append(m)
T=pd.DataFrame([{k:v for k,v in m.items() if k!='W'} for m in out]); T['W']=[m['W'] for m in out]
T=T[np.abs(T['dd'])<=20.0].sort_values('ann',ascending=False)
print('|DD|<=20 且 Σw=1 的合格配置 %d 组'%len(T))
print()
print('%-4s%7s%7s%7s%8s%8s%8s%6s%6s'%('#','年化','夏普','波动','回撤','Calmar','最差年','正年','半区'))
for i in range(min(12,len(T))):
    m=T.iloc[i]
    print('%-4d%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6d%6.2f'%(i+1,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['worst'],m['pos'],m['half']))
    print('     '+' '.join('%s%.3f'%(k,v) for k,v in zip(LEGS,m['W']) if v>=0.004))
np.save('data/stock/_final_honest.npy',T.iloc[0]['W'])
print()
print('§V 关键对照：')
print('  5v定稿（A套）在全部折价口径下：')
W5=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],dtype=float)
r=M@W5+inc1(0.20)+W5@SHIFT; m=full(r)
print('    年化%.2f 夏普%.3f 波动%.2f 回撤%.2f Calmar%.3f 最差年%.2f 正年%d/7 半区%.2f'%(
    m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['worst'],m['pos'],m['half']))
bf=Wc[np.argmax((Wc@base_mean))]  # 参考
print('  5v定稿（无折价，作对照）：')
r=M@W5+inc1(0.20); m0=full(r)
print('    年化%.2f 回撤%.2f Calmar%.3f'%(m0['ann'],m0['dd'],m0['cal']))
