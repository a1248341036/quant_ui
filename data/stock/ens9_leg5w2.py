# -*- coding: utf-8 -*-
"""第 5w 补：白银/原油族单腿画像 + 加入 B0 的定向测试。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
c6 = pd.read_parquet('data/etf/_leg_cand5w2.parquet');     c6['date']=pd.to_datetime(c6['date'])
dates=R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index()
    s=s[~s.index.duplicated()].astype(float); r=s.pct_change()
    r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold']=leg(et,'sh518880'); R['b5']=leg(et,'sh511010')
R['nq']=leg(x,'sh513100'); R['soy']=leg(cd,'sz159985'); R['dlv']=leg(cd,'sh512890')
R['sb']=leg(cd,'sh511360'); R['oil']=leg(c5,'sz162411'); R['ind']=leg(c5,'sz164824')
NEW2={'ag':'sz161226','oil2':'sz161129','oil3':'sz162719','oil4':'sh501018','oil5':'sz160416'}
for k,c in NEW2.items(): R[k]=leg(c6,c)
# 历史覆盖率检查
for k in NEW2:
    nz=(R[k]!=0).sum(); print('%-5s 非零日 %4d / 1454'%(k,nz))
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
HDR='%-6s%8s%7s%7s%8s%8s%8s%8s%6s'%('腿','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','正年')
print(); print('§Z1 商品新腿画像'); print(HDR)
for k in ('ag','oil','oil2','oil3','oil4','oil5'):
    m=met(R[k].values)
    print('%-6s%8.2f%7.3f%7.2f%8.2f%8.3f%8.3f%8.2f%6d'%(k,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['ratio'],m['worst'],m['pos']))
print(); print('§Z2 相关性')
print('%-6s%7s%7s%7s%7s%7s%7s%7s'%('腿','eq','cmd','nq','gold','oil','dlv','soy'))
for k in ('ag','oil2','oil3','oil4','oil5'):
    print('%-6s'%k+''.join('%7.3f'%np.corrcoef(R[k],R[o])[0,1] for o in ['eq','cmd','nq','gold','oil','dlv','soy']))
B0=dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10)
def inc(ew):
    pp=ipo_pp(CAP,ew,'main')+div_pp(ew); return (1+pp/100)**(1/TD)-1
def show(tag,w):
    tot=sum(w.values())
    r=sum(v*R[k].values for k,v in w.items())+(1-tot)*R['sb'].values
    m=met(r+inc(w.get('eq',0)))
    print('%-40s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(tag,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['ratio'],m['worst'],m['half']))
print(); print('§Z3 在 B0/新前沿上逐腿加入'); print('%-40s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
show('B0 基线', B0)
for k in ('ag','oil2','oil3','oil4','oil5'):
    for wt in (0.05,0.10,0.15):
        w={kk:vv*(1-wt) for kk,vv in B0.items()}; w[k]=wt
        show('B0 + %s %.2f'%(k,wt), w)
TOP=dict(eq=0.40,oil=0.20,gold=0.10,nq=0.30)
print(); print('§Z4 在 34.04 前沿上用 ag/oil2 替换 oil'); 
show('TOP 原样 eq.40 oil.20 gold.10 nq.30', TOP)
for k in ('ag','oil2','oil3'):
    w=dict(TOP); del w['oil']; w[k]=0.20
    show('TOP: oil.20 -> %s.20'%k, w)
    w2=dict(TOP); del w2['oil']; w2[k]=0.10; w2['oil']=0.10
    show('TOP: oil.20 -> oil.10 %s.10'%k, w2)
