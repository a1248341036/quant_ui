# -*- coding: utf-8 -*-
"""§W 诚实前沿定稿：全折价口径下 年化最高且最差年>0 的配置 + 5万下单表"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
NAME={'eq':'ens9 top10 成分股','cmd':'159980/159981 商品ETF','gold':'518880 黄金ETF','b5':'511010 国债ETF5Y',
 'nq':'513100 纳指ETF','dlv':'512890 红利低波','soy':'159985 豆粕ETF','bond':'511260 十年国债ETF',
 'oil':'162411 华宝油气','oil2':'161129 易方达原油','oil3':'162719 广发石油','oil4':'501018 南方原油',
 'oil5':'160416 华安石油','ind':'164824 印度基金','gz':'511020 活跃国债','sb':'511360 短融ETF'}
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
SHIFT=np.zeros(len(LEGS)); SHIFT[OILS]=0.05/TD-OILMU
SHIFT[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]
SHIFT[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return ann*100,r.mean()/sd*np.sqrt(TD),sd*np.sqrt(TD)*100,dd*100,ann/abs(dd),y,y
Wq=dict(eq=0.392,cmd=0.092,gold=0.059,b5=0.102,nq=0.009,dlv=0.074,soy=0.009,bond=0.007,
        oil2=0.055,oil3=0.015,oil4=0.034,oil5=0.023,ind=0.119,sb=0.010)
w=np.array([Wq.get(k,0.0) for k in LEGS]); print('权重和 %.4f'%w.sum())
r=M@w+inc1(w[LEGS.index('eq')])+w@SHIFT
a,sh,v,dd,cal,Y,_=full(r)
print('§W 诚实前沿定稿（油气5% + nq6% + gold3%，无杠杆）')
print('  年化 %.2f%% / 夏普 %.3f / 波动 %.2f%% / 回撤 %.2f%% / Calmar %.3f'%(a,sh,v,dd,cal))
print('  最差年 %+.2f%% / 正年 %d/7 / 半区差 %.2f'%(Y.min()*100,int((Y>0).sum()),
      abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100))
print('  逐年 '+' '.join('%d:%+7.2f%%'%(k,Y[i]*100) for i,k in enumerate(uks)))
print()
print('  %-24s%-8s%8s%11s'%('腿','代码','权重','5万元'))
for j in np.argsort(-w):
    if w[j]<0.004: continue
    print('  %-24s%-8s%8.3f%10.0f 元'%(NAME[LEGS[j]],LEGS[j],w[j],w[j]*CAP))
print('  %-24s%-8s%8.3f%10.0f 元'%('合计','—',w.sum(),w.sum()*CAP))
print()
print('§W 六档前瞻敏感性（同一组权重）')
print('%-40s%7s%8s%8s'%('口径','年化','回撤','Calmar'))
for tag,o,nf,g in (('全历史（不折价）',OILMU*TD,None,None),('只折油气5%',5.0,None,None),
                   ('折油气5+nq6',5.0,6.0,None),('折油气5+nq6+gold3',5.0,6.0,3.0),
                   ('更保守：油气3+nq4+gold1',3.0,4.0,1.0),('极端：油气0+nq0+gold0',0.0,0.0,0.0)):
    S=np.zeros(len(LEGS)); S[OILS]=(o/100.0)/TD-OILMU
    if nf is not None: S[LEGS.index('nq')]=(nf/100.0)/TD-MU[LEGS.index('nq')]
    if g is not None: S[LEGS.index('gold')]=(g/100.0)/TD-MU[LEGS.index('gold')]
    rr=M@w+inc1(w[LEGS.index('eq')])+w@S
    aa,ss,vv,ddd,cc,_,_=full(rr)
    print('%-40s%7.2f%8.2f%8.3f'%(tag,aa,ddd,cc))
