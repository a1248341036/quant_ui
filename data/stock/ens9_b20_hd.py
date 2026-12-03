# -*- coding: utf-8 -*-
"""§BI 用 §BD 同一口径算 B20 / B18 / A套 / 新27.04 的年化差，判定"要不要为路径稳定性留 B20" """
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
def rd(p):
    d=pd.read_parquet(p)
    if 'date' in d.columns: d['date']=pd.to_datetime(d['date'])
    return d
fs=[rd(p) for p in ['data/etf/_cross_etf_sina.parquet','data/etf/_bond_gold_sina.parquet',
 'data/etf/_leg_cand_sina.parquet','data/etf/_leg_cand5w.parquet','data/etf/_leg_cand5w2.parquet']]
pool=pd.concat([f[['date','code','close']] for f in fs]).drop_duplicates(['date','code'])
OLD=['eq','cmd','gold','b5','nq','dlv','soy','bond','sb','oil','oil2','oil3','oil4','ind','oil5','gz']
CODE={'gold':'sh518880','b5':'sh511010','nq':'sh513100','dlv':'sh512890','soy':'sz159985',
 'bond':'sh511260','sb':'sh511360','oil':'sz162411','oil2':'sz161129','oil3':'sz162719',
 'oil4':'sh501018','ind':'sz164824','oil5':'sz160416','gz':'sh511020'}
def legmat(code):
    g=pool[pool['code']==code].sort_values('date')
    s=g.set_index('date')['close'].astype(float); s=s[s.index.duplicated()==False]
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return ((1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)).values
C={'eq':pd.Series(R['eq'].values,index=idx).values,'cmd':pd.Series(R['cmd'].values,index=idx).values}
for k,code in CODE.items(): C[k]=legmat(code)
DF=np.column_stack([C[k] for k in OLD]); MU=DF.mean(0)
I={k:i for i,k in enumerate(OLD)}
oils=[I[k] for k in OLD if k.startswith('oil')]; OM=float(MU[oils].mean())
SHh=np.zeros(16); SHf=np.zeros(16)
for i in oils: SHh[i]=0.05/TD-MU[i]; SHf[i]=0.05/TD-MU[i]
SHh[I['nq']]=0.06/TD-MU[I['nq']]; SHh[I['gold']]=0.03/TD-MU[I['gold']]
SHf[I['nq']]=0.06/TD-MU[I['nq']]; SHf[I['gold']]=0.03/TD-MU[I['gold']]
SHf[I['ind']]=0.06/TD-MU[I['ind']]
YC=idx.year.to_numpy(); YU=np.unique(YC); YM=[YC==k for k in YU]; N1=len(idx)//2
INC={round(float(e),3):(1+(ipo_pp(CAP,float(e),'main')+div_pp(float(e)))/100)**(1/TD)-1 for e in np.arange(0,1.0001,0.05)}
KS=sorted(INC)
def incL(e):
    e=min(max(float(e),0.0),1.0)
    lo=max([k for k in KS if k<=e]); hi=min([k for k in KS if k>=e])
    return INC[lo] if lo==hi else INC[lo]+(e-lo)/(hi-lo)*(INC[hi]-INC[lo])
def rep(name,w,sh):
    w=np.asarray(w,float); w=w/w.sum()
    pr=DF@w+incL(w[I['eq']])+float(w@sh); nv=np.cumprod(1+pr)
    dd=float((nv/np.maximum.accumulate(nv)-1).min()*100); ann=float((nv[-1]**(TD/len(pr))-1)*100)
    wy=min(float(nv[YM[i]][-1]/(nv[YM[i]][0]/(1+pr[YM[i]][0]))-1)*100 for i in range(len(YU)))
    a1=(nv[N1-1]**(TD/N1)-1)*100; a2=((nv[-1]/nv[N1-1])**(TD/(len(pr)-N1))-1)*100
    ys=np.array([np.prod(1+pr[YM[i]])-1 for i in range(len(YU))])
    print('%-22s 年化 %6.2f  回撤 %7.2f  前半年化 %6.2f  后半年化 %6.2f  年化差 %5.2f  最差年 %+7.3f  正年 %d/%d'%(
        name,ann,dd,a1,a2,abs(a1-a2),wy,(ys>0).sum(),len(ys)))
    return ann,dd,abs(a1-a2)
print('§BI 同口径（折价: hist=油气+nq+黄金 / fwd=再+ind）')
print('%30s %s'%('','hist口径'.ljust(58)+'fwd口径'))
names=[]
for nm,f in (('B20','_final_B20.npy'),('B18','_final_B18.npy'),('A套5v','_final_M3.npy'),
             ('新27.04(cap20)','__dd20__'),('新25.33(cap18)','__dd18__')):
    fp=Path('data/stock')/f
    if f.startswith('__'):
        z=np.load('data/stock/_frontier_dd20.npz'); w=z['cap20' if f=='__dd20__' else 'cap18']
    else:
        if not fp.exists(): print(nm,'缺文件'); continue
        w=np.load(fp)
        if len(w)!=16: print(nm,'维度',len(w),'跳过'); continue
    print('--- %s ---'%nm)
    rep(nm+'  hist',w,SHh)
    rep(nm+'  fwd ',w,SHf)
print()
print('§BI done')
