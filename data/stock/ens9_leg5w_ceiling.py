# -*- coding: utf-8 -*-
"""第 5w 收口：无杠杆下 回撤<=20% 能拿到的最高年化（窗口 / 油气5% / 双折价）"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0; F=2.30
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
c6 = pd.read_parquet('data/etf/_leg_cand5w2.parquet');     c6['date']=pd.to_datetime(c6['date'])
dates=R.index
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
M=np.column_stack([L[k].values for k in LEGS])
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]
MU=M.mean(axis=0); OILMU=np.mean([MU[j] for j in OILS])
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc_vec(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
def shrink(W,of,nf):
    o=np.zeros(len(W))
    for j in OILS: o=o+W[:,j]
    s=o*(of/TD-OILMU)
    if nf is not None: s=s+W[:,LEGS.index('nq')]*(nf/TD-MU[LEGS.index('nq')])
    return s
G=pd.read_parquet('data/stock/_r5w2_rand.parquet')
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)&(G['dd'].abs()<=20.0)].reset_index(drop=True)
print('窗口内 回撤<=20%% 的合格候选 %d 组'%len(A))
def full(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD),vol=sd*np.sqrt(TD)*100,dd=dd*100,
                cal=ann/abs(dd),worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def run(tag,of,nf,topn=60):
    approx=A['ann'].values+shrink(np.vstack(A['w'].values),of,nf)*TD*100
    sc=A.assign(ap=approx).sort_values('ap',ascending=False).head(topn)
    out=[]
    for _,row in sc.iterrows():
        W=row['w']
        r=M@W+inc_vec(np.array([W[LEGS.index('eq')]]))[0]+shrink(np.array([W]),of,nf)[0]
        m=full(r); m['w']=W; out.append(m)
    D=pd.DataFrame([{k:v for k,v in m.items() if k!='w'} for m in out])
    D['idx']=range(len(D))
    D=D[(D['dd'].abs()<=20)&(D['pos']>=7)&(D['worst']>=0)].sort_values('ann',ascending=False)
    print()
    print('%s  → 满足 回撤<=20%% 的 %d 组；最高年化：'%(tag,len(D)))
    print('  %-58s%7s%7s%7s%8s%8s%8s'%('配置','年化','夏普','回撤','Calmar','波动/DD','最差年'))
    for _,r2 in D.head(4).iterrows():
        W=out[int(r2['idx'])]['w']
        lab=' '.join('%s%.2f'%(LEGS[j],W[j]) for j in range(len(LEGS)) if W[j]>=0.02)
        print('  %-58s%7.2f%7.3f%7.2f%8.3f%8.3f%8.2f'%(lab[:58],r2['ann'],r2['sh'],r2['dd'],r2['cal'],r2['vol']/abs(r2['dd']),r2['worst']))
    return D
run('§M1 窗口口径（油气按历史）',0.0,None) if False else None
run('§M1 窗口口径（油气按历史）',OILMU*TD,None)
run('§M2 油气 5%/年',0.05,None)
run('§M3 油气 5% + nq 6%',0.05,0.06)
