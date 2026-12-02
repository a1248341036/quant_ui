# -*- coding: utf-8 -*-
"""§P 未测资产族体检：REITs / 超长久期债 / 信用债 ETF"""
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
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r)
    if nav[-1]<=0: return None
    ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD) if sd>0 else 0.0,vol=sd*np.sqrt(TD)*100 if sd>0 else 0.0,
                dd=dd*100,cal=ann/abs(dd) if dd<0 else np.nan,worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
nm=nl.drop_duplicates('code').set_index('code')['name']
print('§P1 新候选单腿画像（窗口 2020-11-25~2026-11-24，split 置零）')
print('%-11s%-14s%7s%7s%7s%8s%8s%7s%5s%7s%7s'%('代码','名称','年化','夏普','波动','回撤','Calmar','最差年','正年','半区','相关eq'))
rows=[]
for c in nl['code'].unique():
    r=leg(nl,c); live=(r!=0).sum()
    if live<300: continue
    m=full(r.values)
    if m is None or not np.isfinite(m['ann']): continue
    m['code']=c; m['name']=nm[c]; m['live']=live
    m['corr']=np.corrcoef(r.values,L['eq'].values)[0,1]
    rows.append(m)
T=pd.DataFrame(rows).sort_values('cal',ascending=False)
for _,m in T.iterrows():
    print('%-11s%-14s%7.2f%7.3f%7.2f%8.2f%8.3f%7.2f%5d%7.2f%7.3f'%(
        m['code'],str(m['name'])[:13],m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['worst'],m['pos'],m['half'],m['corr']))
T.to_parquet('data/stock/_new_leg_prof.parquet',index=False)
