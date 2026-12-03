# -*- coding: utf-8 -*-
"""§BJ 再平衡频率敏感性：此前全部前沿都是 `DF @ w`（隐含每日归位到 w）。
真实引擎只有固定日程（core/engine/prepare.py:193-203，月度）。5 条腿月度漂移后
权重会跑偏，27.04 里有多少是"每日免费归位"幻觉？
"""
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
 'oil4':'sh501018','ind':'sz164824','oil5':'sh160416','gz':'sh511020'}
def legmat(code):
    g=pool[pool['code']==code].sort_values('date')
    s=g.set_index('date')['close'].astype(float); s=s[s.index.duplicated()==False]
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return ((1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)).values
C={'eq':pd.Series(R['eq'].values,index=idx).values,'cmd':pd.Series(R['cmd'].values,index=idx).values}
for k,code in CODE.items(): C[k]=legmat(code)
DF=np.column_stack([C[k] for k in OLD]); MU=DF.mean(0); I={k:i for i,k in enumerate(OLD)}
oils=[I[k] for k in OLD if k.startswith('oil')]
SHh=np.zeros(16); SHf=np.zeros(16)
for i in oils: SHh[i]=0.05/TD-MU[i]; SHf[i]=0.05/TD-MU[i]
for sh,d in ((SHh,(('nq',0.06),('gold',0.03))),(SHf,(('nq',0.06),('gold',0.03),('ind',0.06)))):
    for k,r in d: sh[I[k]]=r/TD-MU[I[k]]
YC=idx.year.to_numpy(); YU=np.unique(YC); YM=[YC==k for k in YU]; N1=len(idx)//2
INC={round(float(e),3):(1+(ipo_pp(CAP,float(e),'main')+div_pp(float(e)))/100)**(1/TD)-1 for e in np.arange(0,1.0001,0.05)}
KS=sorted(INC)
def incL(e):
    e=min(max(float(e),0.0),1.0)
    lo=max([k for k in KS if k<=e]); hi=min([k for k in KS if k>=e])
    return INC[lo] if lo==hi else INC[lo]+(e-lo)/(hi-lo)*(INC[hi]-INC[lo])
MONTH=pd.Series(idx).dt.to_period('M').values
def nav_daily(w,sh):
    """口径 A：每日归位到 w（历史全部前沿用的就是这个）"""
    return np.cumprod(1+DF@w+incL(w[I['eq']])+float(w@sh))
def nav_rebal(w,sh,every):
    """口径 B：每 every 个交易日归位到 w，期间权重按各腿净值漂移。
    收入项与折价项按常数 C 每日摊（与口径 A 完全同口径，只是不再每日重置权重）。"""
    n=len(idx); nv=np.ones(n); u=w.copy()
    C=incL(w[I['eq']])+float(w@sh)
    for t in range(n):
        if t%every==0:
            u=w.copy()
        r=float(u@DF[t])
        nv[t]=nv[t-1]*(1+r+C) if t else (1+r+C)
        if r>-1:
            u=u*(1+DF[t])/(1+r)
    return nv
def rep(tag,nv,pr):
    nv=np.asarray(nv); 
    dd=float((nv/np.maximum.accumulate(nv)-1).min()*100); ann=float((nv[-1]**(TD/len(nv))-1)*100)
    a1=(nv[N1-1]**(TD/N1)-1)*100; a2=((nv[-1]/nv[N1-1])**(TD/(len(nv)-N1))-1)*100
    wy=min(float(nv[YM[i]][-1]/(nv[YM[i]][0]/(1+pr[YM[i]][0]))-1)*100 for i in range(len(YU)))
    print('  %-26s 年化 %6.2f  回撤 %7.2f  前半年化 %6.2f  年化差 %5.2f  最差年 %+7.3f'%(tag,ann,dd,a1,abs(a1-a2),wy))
print('§BJ 再平衡频率：每日归位 vs 月度归位 vs 买入持有')
print('（收入项在每个归位点一次性计入；段内权重按各腿净值漂移）')
for nm,f,sh_tag in (('新解 cap20','__c20__','fwd'),('B20','_final_B20.npy','hist'),('A套M3','_final_M3.npy','hist')):
    if f.startswith('__'):
        w=np.load('data/stock/_frontier_dd20.npz')['cap20']
    else:
        w=np.load('data/stock/'+f)
    w=np.asarray(w,float); w=w/w.sum()
    sh = SHf if sh_tag=='fwd' else SHh
    print('--- %s（折价口径 %s）---'%(nm,sh_tag))
    print('  有效腿(>0.5%%): '+' '.join('%s %.4f'%(OLD[i],w[i]) for i in range(16) if w[i]>0.005))
    pr=DF@w+incL(w[I['eq']])+float(w@sh)
    rep('A 每日归位',nav_daily(w,sh),pr)
    for ev,label in ((21,'B 月度归位'),(63,'C 季度归位'),(252,'D 年度归位')):
        nv=nav_rebal(w,sh,ev)
        # 近似 pr 用于最差年分母：用日频 pr 即可
        rep(label,nv,pr)
print()
print('§BJ done')
