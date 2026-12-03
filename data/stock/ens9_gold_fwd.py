# -*- coding: utf-8 -*-
"""§S M3 的黄金前瞻敏感性 + spx 替换检验（判据 #37/#38）"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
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
for k,c in (('spx','sh513500'),('reit','sh508005')): L[k]=leg(nl,c)
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
M=np.column_stack([L[k].values for k in L]); KEYS=list(L.keys())
MU=M.mean(axis=0)
def r_for(w,fwd):
    """fwd: dict leg->annual forward, 用 (fwd/TD - MU) 平移该腿"""
    r=M@np.array([w.get(k,0.0) for k in KEYS])
    for k,f in fwd.items():
        if k in KEYS: r=r+w.get(k,0.0)*((f/100.0)/TD-MU[KEYS.index(k)])
    e=w.get('eq',0.0)
    pp=ipo_pp(CAP,e,'main')+div_pp(e)
    return r+(1+pp/100)**(1/TD)-1
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return ann*100,r.mean()/sd*np.sqrt(TD),sd*np.sqrt(TD)*100,dd*100,ann/abs(dd),y.min()*100,int((y>0).sum()),\
           abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100
M3=dict(eq=0.385,cmd=0.004,gold=0.234,b5=0.011,nq=0.019,soy=0.018,bond=0.109,oil=0.045,oil2=0.016,
        oil3=0.042,oil4=0.033,oil5=0.007,ind=0.048,gz=0.024,sb=0.004)
M3s=dict(M3); M3s['gold']=0.134; M3s['spx']=0.10
print('§S1 M3 的黄金前瞻敏感性（其余腿按历史；油气/纳指暂不折价，单看黄金这一项）')
print('%-30s%7s%7s%7s%8s%8s%8s%6s'%('黄金前瞻','年化','夏普','波动','回撤','Calmar','最差年','半区'))
for f in (None,9.0,6.0,3.0,0.0):
    tag='黄金按历史 12.45%%' if f is None else '黄金 %.1f%%/年'%f
    fwd={} if f is None else {'gold':f}
    a,sh,v,dd,cal,wo,po,ha=full(r_for(M3,fwd))
    print('%-30s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f'%(tag,a,sh,v,dd,cal,wo,ha))
print()
print('§S2 M3 三档联合前瞻（油气5% + 纳指6% + 黄金各自档位）')
print('%-30s%7s%7s%7s%8s%8s%8s%6s'%('口径','年化','夏普','波动','回撤','Calmar','最差年','半区'))
for gf,gt in ((None,'黄金按历史'),(9.0,'黄金9%'),(6.0,'黄金6%'),(3.0,'黄金3%')):
    fwd={'oil':5.0,'nq':6.0}
    if gf is not None: fwd['gold']=gf
    a,sh,v,dd,cal,wo,po,ha=full(r_for(M3,fwd))
    print('%-30s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f'%('油气5+nq6+'+gt,a,sh,v,dd,cal,wo,ha))
print()
print('§S3 同口径下 gold0.134+spx0.10 是否更好（spx 前瞻 6%）')
for gf,gt in ((None,'黄金按历史'),(6.0,'黄金6%'),(3.0,'黄金3%')):
    fwd={'oil':5.0,'nq':6.0,'spx':6.0}
    if gf is not None: fwd['gold']=gf
    a,sh,v,dd,cal,wo,po,ha=full(r_for(M3s,fwd))
    print('%-30s%7.2f%7.3f%7.2f%8.2f%8.3f%8.2f%6.2f'%('M3s 油气5+nq6+spx6+'+gt,a,sh,v,dd,cal,wo,ha))
