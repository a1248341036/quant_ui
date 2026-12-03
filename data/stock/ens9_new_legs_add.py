# -*- coding: utf-8 -*-
"""§Q 新腿增量测试：把最好的几只加进 B0(5v定稿) 和 M3"""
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
for k,c in (('spx','sh513500'),('mj','sz159509'),('loc','sz159972'),('zf','sz159650'),('gg','sh511520'),
            ('c30','sh511090'),('ctz','sh511180'),('reit','sh508005'),('reit2','sz180601')): L[k]=leg(nl,c)
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD),vol=sd*np.sqrt(TD)*100,dd=dd*100,cal=ann/abs(dd),
                worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def show(tag,w):
    tot=sum(w.values()); r=sum(v*L[k].values for k,v in w.items() if k in L)+(1-tot)*L['sb'].values
    pp=ipo_pp(CAP,w.get('eq',0.0),'main')+div_pp(w.get('eq',0.0)); r=r+(1+pp/100)**(1/TD)-1
    m=full(r)
    print('%-30s%7.2f%7.3f%7.2f%8.2f%8.3f%8.3f%8.2f%6.2f'%(tag,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['vol']/abs(m['dd']),m['worst'],m['half']))
    return m
B0=dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10)
M3=dict(eq=0.385,cmd=0.004,gold=0.234,b5=0.011,nq=0.019,soy=0.018,bond=0.109,oil=0.045,oil2=0.016,
        oil3=0.042,oil4=0.033,oil5=0.007,ind=0.048,gz=0.024,sb=0.004)
print('%-30s%7s%7s%7s%8s%8s%8s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
base_b=show('B0 基线（5v定稿）',B0)
print('-'*100)
for k in ('spx','mj','loc','zf','gg','c30','ctz','reit','reit2'):
    for wt in (0.10,0.20):
        w={kk:vv*(1-wt) for kk,vv in B0.items()}; w[k]=wt
        m=show('B0 + %s %.2f'%(k,wt),w)
print('-'*100)
base_m=show('M3 基线（双折价上限）',M3)
print('-'*100)
for k in ('spx','loc','zf','gg','c30','ctz','reit'):
    for wt in (0.10,):
        # 从 gold 里扣，保持总仓位
        w=dict(M3); g=w['gold']
        if g<wt: continue
        w['gold']=g-wt; w[k]=w.get(k,0.0)+wt
        show('M3 -gold%.2f +%s'%(wt,k),w)
