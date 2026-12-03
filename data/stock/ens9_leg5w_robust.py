# -*- coding: utf-8 -*-
"""第 5w 轮稳健性：oil 腿前瞻折价、权重边界、分半段、删腿检验。"""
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
dates=R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index()
    s=s[~s.index.duplicated()].astype(float); r=s.pct_change()
    r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold']=leg(et,'sh518880'); R['b5']=leg(et,'sh511010')
R['nq']=leg(x,'sh513100'); R['soy']=leg(cd,'sz159985'); R['dlv']=leg(cd,'sh512890')
R['sb']=leg(cd,'sh511360'); R['oil']=leg(c5,'sz162411'); R['ind']=leg(c5,'sz164824')
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
mu_oil=R['oil'].mean(); mu_nq=R['nq'].mean()
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc(ew):
    pp=ipo_pp(CAP, ew,'main')+div_pp(ew); return (1+pp/100)**(1/TD)-1
def build(w, fwd_oil=None, fwd_nq=None):
    tot=sum(w.values())
    r=sum(v*R[k].values for k,v in w.items())+(1-tot)*R['sb'].values
    if fwd_oil is not None and 'oil' in w: r=r+w['oil']*((fwd_oil/TD)-mu_oil)
    if fwd_nq  is not None and 'nq'  in w: r=r+w['nq'] *((fwd_nq/TD)-mu_nq)
    return r+inc(w.get('eq',0.0))
HDR='%-52s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区')
def pr(tag,w,**kw):
    m=met(build(w,**kw))
    print('%-52s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(tag,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['ratio'],m['worst'],m['half']))
TOP=dict(eq=0.40,oil=0.20,gold=0.10,nq=0.30)
print('='*118); print('§X1 定稿 vs 新前沿（含打新+股息，无转债打新）'); print(HDR)
pr('5v 定稿 eq.20 cmd.15 gold.05 b5.05 nq.30 dlv.15 soy.10',
   dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10))
pr('W 新前沿 eq.40 oil.20 gold.10 nq.30', TOP)
print()
print('§X2 oil 前瞻折价（历史 21.52%/年 → 前瞻各档）'); print(HDR)
for fo in (0.0,0.05,0.10,0.15,None):
    pr('eq.40 oil.20 gold.10 nq.30  oil前瞻=%s'%('历史' if fo is None else '%.0f%%'%(fo*100)), TOP, fwd_oil=fo)
print('  -- 同时把 nq 折到 6%/年（最诚实双折价） --')
for fo in (0.0,0.05,None):
    pr('eq.40 oil.20 gold.10 nq.30  oil=%s nq=6%%'%('历史' if fo is None else '%.0f%%'%(fo*100)), TOP, fwd_oil=fo, fwd_nq=0.06)
print()
print('§X3 权重边界（oil 0.15~0.30，eq 0.35~0.45）'); print(HDR)
for eq_ in (0.35,0.40,0.45,0.50):
    for oil_ in (0.10,0.15,0.20,0.25,0.30):
        rest=1-eq_-oil_-0.30
        if rest < -1e-9: continue
        w=dict(eq=eq_,oil=oil_,nq=0.30)
        if rest>0: w['gold']=round(rest,4)
        pr('eq%.2f oil%.2f nq0.30 gold%s'%(eq_,oil_,'%.2f'%rest if rest>0 else '-'), w)
print()
print('§X4 删腿检验（从 TOP 删一条，其余等比补 sb）'); print(HDR)
pr('TOP 原样', TOP)
for k in ('oil','nq','gold','eq'):
    w={kk:v for kk,v in TOP.items() if kk!=k}
    pr('TOP - %s'%k, w)
print()
print('§X5 分半段独立画像（前半 2020-11~2023-11 / 后半 2023-11~2026-11）')
def halfmet(r, mask):
    rr=r[mask]; nav=np.cumprod(1+rr); ann=nav[-1]**(TD/len(rr))-1
    sd=rr.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    return ann*100, rr.mean()/sd*np.sqrt(TD), dd*100
m1=np.asarray(dates)<pd.Timestamp('2023-11-24'); m2=~m1
for tag,w in (('TOP',TOP),('5v定稿',dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10))):
    r=build(w)
    for i,m in ((1,m1),(2,m2)):
        a,s,d=halfmet(r,m); print('%-10s 半%d 年化%7.2f 夏普%6.3f 回撤%8.2f'%(tag,i,a,s,d))
print()
print('§X6 逐年收益')
for tag,w in (('TOP',TOP),('5v定稿',dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10))):
    r=build(w)
    print('%-8s'%tag + ' '.join('%d:%6.1f%%'%(k,(np.prod(1+r[yrs==k])-1)*100) for k in uks))
