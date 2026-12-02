# -*- coding: utf-8 -*-
"""§X 扣换手成本后的净收益（三套配置）"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
x=pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et=pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date']=pd.to_datetime(et['date'])
cd=pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date']=pd.to_datetime(cd['date'])
c5=pd.read_parquet('data/etf/_leg_cand5w.parquet'); c5['date']=pd.to_datetime(c5['date'])
c6=pd.read_parquet('data/etf/_leg_cand5w2.parquet'); c6['date']=pd.to_datetime(c6['date'])
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
M=np.column_stack([L[k].values for k in LEGS]); MU=M.mean(axis=0)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]; OILMU=float(np.mean([MU[j] for j in OILS]))
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return ann*100,r.mean()/sd*np.sqrt(TD),sd*np.sqrt(TD)*100,dd*100,ann/abs(dd),y.min()*100,int((y>0).sum()),\
           abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100
C=pd.read_parquet('data/stock/_r5w2_rand.parquet')
print('§X1 换手成本口径')
print('  股票腿：monthly 9.54 倍换手 × 0.34pp/倍 =  %.2fpp/年（每单位权重）'%(9.54*0.34))
print('  ETF  腿：月频归位漂移约 1.5%%/月 => 0.18 倍换手/年 × 0.34pp = %.2fpp/年（每单位权重）'%(0.18*0.34))
COST_EQ=9.54*0.34/100.0; COST_ET=0.18*0.34/100.0
def cost(w):
    return w[LEGS.index('eq')]*COST_EQ+(1.0-w[LEGS.index('eq')])*COST_ET
def show(tag,w,fwdS):
    r=M@w+inc1(w[LEGS.index('eq')])+w@fwdS
    a,sh,v,dd,cal,wo,po,ha=full(r)
    c=cost(w)*100; anet=(1+a/100-c/100)**(1.0)-1
    print('%-28s 毛%6.2f%% 成本%5.2fpp 净%6.2f%% 回撤%7.2f%% 净Calmar%6.3f 最差年%+6.2f 正年%d/7 半区%6.2f'%(
        tag,a,c,a-c,dd,(a-c)/abs(dd),wo,po,ha))
    return a-c
S0=np.zeros(len(LEGS))
S_full=np.zeros(len(LEGS)); S_full[OILS]=0.05/TD-OILMU
S_full[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]; S_full[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
S_oil=np.zeros(len(LEGS)); S_oil[OILS]=0.05/TD-OILMU
WA=np.zeros(len(LEGS)); 
for k,v in dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10).items(): WA[LEGS.index(k)]=v
WA[LEGS.index('sb')]=0.0
WB=np.array([0.392,0.092,0.059,0.102,0.009,0.074,0.009,0.007,0.0,0.055,0.015,0.034,0.023,0.119,0.0,0.010])
WM3=np.load('data/stock/_final_M3.npy')
print()
print('§X2 三套配置：毛 vs 净（A/B 用全折价口径，C 用 §12 定稿口径）')
r=[]
r.append(('A 5v定稿（全折价）',show('A 5v定稿（全折价）',WA,S_full)))
r.append(('B §W 稳健前沿（全折价）',show('B §W 稳健前沿（全折价）',WB,S_full)))
r.append(('C §12 M3（油气5+nq6）',show('C §12 M3（油气5+nq6）',WM3,S_full)))
print()
print('§X3 A/B/C 在各自最优口径下的净值（含成本与收入项）')
print('  A：a=%.2f%%；B：%.2f%%；C：%.2f%%'%(r[0][1],r[1][1],r[2][1]))
print()
print('§X4 回撤预算的价格（净口径）')
netA=r[0][1]; netB=r[1][1]
print('  A 净 %.2f%% / 回撤 -9.25%%  →  B 净 %.2f%% / 回撤 -19.80%%'%(netA,netB))
print('  多承担 10.55pp 回撤，多买到 %.2fpp 年化 ⇒ 汇率 %.3f pp年化/pp回撤'%(netB-netA,(netB-netA)/10.55))
print('  按此汇率从 A 做到 40%%：需要回撤 %.1f%%（不可行）'%(9.25+(40-netA)/((netB-netA)/10.55)))
