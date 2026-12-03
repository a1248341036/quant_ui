# -*- coding: utf-8 -*-
"""§R 决定性检验：REIT 等权篮子（去挑樱桃）+ M3+spx 前瞻折价"""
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
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD),vol=sd*np.sqrt(TD)*100,dd=dd*100,cal=ann/abs(dd),
                worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
# ---- REIT 等权篮子（每日对当日有价的 REIT 等权，避免挑樱桃）
reits=[c for c in nl['code'].unique() if c.startswith('sh508') or c.startswith('sz180')]
P=nl[nl['code'].isin(reits)].pivot_table(index='date',columns='code',values='close',aggfunc='last').sort_index()
pr=P.pct_change(fill_method=None); pr=pr.where(pr.abs()<=0.25,0.0)
pr=pr.reindex(idx)
avail=pr.notna(); cnt=avail.sum(axis=1)
r_reit=((pr.fillna(0).sum(axis=1))/cnt.replace(0,np.nan)).fillna(0.0)
m=full(r_reit.values)
print('§R1 REIT 等权篮子（%d 只，逐日等权，不复权）'%len(reits))
print('  年化%.2f 夏普%.3f 波动%.2f 回撤%.2f Calmar%.3f 最差年%.2f 正年%d/7 半区%.2f'%(
    m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['worst'],m['pos'],m['half']))
print('  逐年 '+' '.join('%d:%6.1f%%'%(k,(np.prod(1+r_reit.values[yrs==k])-1)*100) for k in uks))
print('  平均可用只数 %.1f（2021 年只有 %d 只起）'%(cnt.reindex(idx).mean(), cnt.reindex(idx).iloc[:250].max()))
eq=R['eq']
print('  corr(REIT篮子, eq) = %+.3f'%np.corrcoef(r_reit.values,eq.values)[0,1])
