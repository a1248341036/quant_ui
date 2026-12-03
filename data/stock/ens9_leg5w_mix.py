# -*- coding: utf-8 -*-
"""第 5w 补2：含 5 只油气腿 + ind/gz 的随机搜索，目标改为 (a-f)/d 达标且所需杠杆最小。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0; F=2.30; TH=(40.0-F)/20.0
rng=np.random.default_rng(20261204)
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
R['gold']=leg(et,'sh518880'); R['b5']=leg(et,'sh511010'); R['bond']=leg(et,'sh511260')
R['nq']=leg(x,'sh513100'); R['soy']=leg(cd,'sz159985'); R['dlv']=leg(cd,'sh512890')
R['sb']=leg(cd,'sh511360'); R['oil']=leg(c5,'sz162411'); R['ind']=leg(c5,'sz164824')
R['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')):
    R[k]=leg(c6,c)
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
M=np.column_stack([R[k].values for k in LEGS])
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
# 收入项查表（eq 权重 0~0.50 步长 0.0025）
GW=np.arange(0,0.5001,0.0025)
GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc_vec(eqw): return GI[np.clip(np.searchsorted(GW,eqw),0,len(GW)-1)]
ieq=LEGS.index('eq'); icmd=LEGS.index('cmd')
res=[]; B=4000; tot_n=0
while tot_n<300000:
    W=rng.dirichlet(np.ones(len(LEGS)),size=B)
    ok=(W[:,ieq]<=0.45)&(W[:,icmd]<=0.20)
    W=W[ok]
    if not len(W): continue
    tot_n+=len(W)
    Rm=M@W.T
    Rm=Rm+inc_vec(W[:,ieq])[None,:]
    nav=np.cumprod(1+Rm,axis=0)
    ann=nav[-1]**(TD/n)-1; sd=Rm.std(axis=0,ddof=1)
    dd=(nav/np.maximum.accumulate(nav,axis=0)-1).min(axis=0)
    m1=np.prod(1+Rm[yrs<=uks[3]],axis=0)-1; m2=np.prod(1+Rm[yrs>uks[3]],axis=0)-1
    half=np.abs(m1-m2)*100
    pos=np.zeros(len(W),int); worst=np.full(len(W),9.9)
    for k in uks:
        yk=np.prod(1+Rm[yrs==k],axis=0)-1
        pos+=(yk>0); worst=np.minimum(worst,yk*100)
    for i in range(len(W)):
        res.append((ann[i]*100, sd[i]*np.sqrt(TD)*100, dd[i]*100, worst[i], pos[i], half[i], W[i]))
print('total',tot_n)
G=pd.DataFrame(res,columns=['ann','vol','dd','worst','pos','half','w'])
G['crit']=(G['ann']-F)/G['dd'].abs()
G['k']=(40.0-F)/(G['ann']-F)
G['ddk']=G['dd'].abs()*G['k']
G.to_parquet('data/stock/_r5w2_rand.parquet')
def wl(w): return ' '.join('%s%.2f'%(LEGS[i],w[i]) for i in range(len(LEGS)) if w[i]>=0.015)
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)].copy()
OK=A[A['crit']>=TH]
print('候选 %d；crit>=%.3f 的 %d 组'%(len(A),TH,len(OK)))
print()
print('%-62s%7s%7s%7s%8s%8s%8s%6s'%('配置','年化','回撤','(a-f)/d','所需k','k后回撤','最差年','半区'))
for _,r in OK.sort_values('ann',ascending=False).head(15).iterrows():
    print('%-62s%7.2f%7.2f%7.3f%8.3f%8.2f%8.2f%6.2f'%(wl(r['w'])[:62],r['ann'],r['dd'],r['crit'],r['k'],r['ddk'],r['worst'],r['half']))
print()
print('-- 回撤<=20 集合按年化前 8 --')
D=A[A['dd']>=-20]; print('  %d 组'%len(D))
for _,r in D.nlargest(8,'ann').iterrows():
    print('%-62s%7.2f%7.2f%7.3f%8.3f%8.2f%8.2f%6.2f'%(wl(r['w'])[:62],r['ann'],r['dd'],r['crit'],r['k'],r['ddk'],r['worst'],r['half']))
print()
print('-- crit 最高前 6 --')
for _,r in A.nlargest(6,'crit').iterrows():
    print('%-62s%7.2f%7.2f%7.3f%8.3f%8.2f%8.2f%6.2f'%(wl(r['w'])[:62],r['ann'],r['dd'],r['crit'],r['k'],r['ddk'],r['worst'],r['half']))
print()
print('-- 无杠杆直接双过：%d 组'%(((G['ann']>=40)&(G['dd']>=-20)).sum()))
