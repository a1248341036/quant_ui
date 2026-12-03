# -*- coding: utf-8 -*-
"""第 5w 补4：TOP1/TOP2 的删腿、分半、权重敏感性。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0; F=2.30
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
G=pd.read_parquet('data/stock/_r5w2_rand.parquet')
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)&(G['crit']>=(40.0-F)/20.0)].copy().sort_values('ann',ascending=False)
W1=A.iloc[0]['w']; W2=A.iloc[1]['w']
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
c6 = pd.read_parquet('data/etf/_leg_cand5w2.parquet');     c6['date']=pd.to_datetime(c6['date'])
dates=R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index()
    s=s[~s.index.duplicated()].astype(float); r=s.pct_change(); r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')):
    L[k]=leg(c6,c)
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), crit=(ann*100-F)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def build(w):
    tot=float(np.sum(w)); r=np.zeros(n)
    for j,k in enumerate(LEGS):
        if w[j]<=0: continue
        r=r+w[j]*L[k].values
    if tot<1: r=r+(1-tot)*L['sb'].values
    pp=ipo_pp(CAP,float(w[0]),'main')+div_pp(float(w[0]))
    return r+(1+pp/100)**(1/TD)-1
HDR='%-46s%7s%7s%7s%8s%8s%8s%6s'
def pr(tag,w):
    m=met(build(w)); k=(40.0-F)/(m['ann']-F)
    print('%-46s%7.2f%7.2f%7.3f%8.2f%8.2f%8.2f%6.2f'%(tag,m['ann'],m['dd'],m['crit'],k,abs(m['dd'])*k,m['worst'],m['half']))
print('%-46s%7s%7s%7s%8s%8s%8s%6s'%('配置','年化','回撤','crit','所需k','k后回撤','最差年','半区'))
pr('TOP1 原样', W1); pr('TOP2 原样', W2)
print()
print('§F TOP1 删腿（删掉后其余等比补 sb）')
for j,k in enumerate(LEGS):
    if W1[j]<0.02 and k!='eq': continue
    w=W1.copy(); w[j]=0.0
    pr('TOP1 - %s(%.3f)'%(k,W1[j]), w)
print()
print('§G TOP2 删腿')
for j,k in enumerate(LEGS):
    if W2[j]<0.02 and k!='eq': continue
    w=W2.copy(); w[j]=0.0
    pr('TOP2 - %s(%.3f)'%(k,W2[j]), w)
print()
print('§H 油气族合并为一条腿（4 只 LOF 视作同源，权重相加）')
oilw=sum(W1[j] for j,k in enumerate(LEGS) if k.startswith('oil'))
print('  油气合计 %.3f（4 只 LOF）'%oilw)
w=W1.copy()
for j,k in enumerate(LEGS):
    if k in ('oil2','oil3','oil4','oil5'): w[j]=0.0
w[LEGS.index('oil')]=oilw
pr('TOP1 合并为 oil 单腿', w)
print()
print('§I 分半段')
for tag,w in (('TOP1',W1),('TOP2',W2),('5v定稿',np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0.0]))):
    r=build(w)
    for i,m in ((1,np.asarray(dates)<pd.Timestamp('2023-11-24')),(2,np.asarray(dates)>=pd.Timestamp('2023-11-24'))):
        rr=r[m]; nav=np.cumprod(1+rr); ann=nav[-1]**(TD/len(rr))-1
        dd=(nav/np.maximum.accumulate(nav)-1).min()
        print('  %-8s 半%d 年化%7.2f 回撤%8.2f'%(tag,i,ann*100,dd*100))
print()
print('§J 逐年')
for tag,w in (('TOP1',W1),('TOP2',W2)):
    r=build(w); print('  %-6s'%tag+' '.join('%d:%6.1f%%'%(kk,(np.prod(1+r[yrs==kk])-1)*100) for kk in uks))
