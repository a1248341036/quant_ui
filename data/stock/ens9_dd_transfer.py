# -*- coding: utf-8 -*-
"""§AG 回撤为什么不能迁移：逐年拆解 + eq 单腿基准"""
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
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[s.index.duplicated()==False].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')): L[k]=leg(c6,c)
M=np.column_stack([L[k].values for k in LEGS]); MU=M.mean(axis=0)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]; OILMU=float(np.mean([MU[j] for j in OILS]))
S_full=np.zeros(len(LEGS)); S_full[OILS]=0.05/TD-OILMU
S_full[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]; S_full[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
WA=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],float)
WW=np.array([0.392,0.092,0.059,0.102,0.009,0.074,0.009,0.007,0,0.055,0.015,0.034,0.023,0.119,0,0.010])
B20=np.load('data/stock/_final_B20.npy'); B18=np.load('data/stock/_final_B18.npy')
wE=np.zeros(16); wE[0]=1.0
def r_of(w): return M@w+inc1(w[LEGS.index('eq')])+w@S_full
def st(w):
    r=r_of(w); nav=np.cumprod(1+r)
    ann=nav[-1]**(TD/n)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),
                worst=y.min()*100,pos=int((y>0).sum()),y=y),r
print('§AG1 逐年收益与逐年最大回撤（%）')
print('%-10s%8s%9s%9s%9s%9s%9s'%('配置','全段年化','全段DD','前段DD','后段DD','最差年','正年'))
n3=int((yrs<=uks[3]).sum())
for tag,w in (('eq 单腿',wE),('A 5v',WA),('§W',WW),('B18',B18),('B20',B20)):
    m,r=st(w)
    nav=np.cumprod(1+r)
    ddF=((nav[:n3]/np.maximum.accumulate(nav[:n3]))-1).min()*100
    ddB=((nav[n3:]/np.maximum.accumulate(nav[n3:]))-1).min()*100
    print('%-10s%8.2f%9.2f%9.2f%9.2f%9.2f%6d/7'%(tag,m['ann'],m['dd'],ddF,ddB,m['worst'],m['pos']))
print()
print('§AG2 逐年明细（收益 / 年内最大回撤）')
hdr='%-10s'%'配置'+''.join('%18s'%k for k in uks); print(hdr)
for tag,w in (('eq 单腿',wE),('A 5v',WA),('§W',WW),('B18',B18),('B20',B20)):
    m,r=st(w); nav=np.cumprod(1+r); row='%-10s'%tag
    for k in uks:
        sel=yrs==k
        if sel.sum()<5: row+='%18s'%'—'; continue
        rr=r[sel]; nv=np.cumprod(1+rr)
        row+='%9.1f/%7.1f'%((nv[-1]-1)*100,(nv/np.maximum.accumulate(nv)-1).min()*100)
    print(row)
print()
print('§AG3 前段/后段优化解的逐年形状（看 OOS DD 失效发生在哪一年）')
d=Path('data/stock')
for tag,f in (('前段优化解 _oos_best_A','_oos_best_A.npy'),('后段优化解 _oos_best_B','_oos_best_B.npy')):
    p=d/f
    if not p.exists(): print('  %s 不存在'%tag); continue
    w=np.load(p); m,r=st(w); nav=np.cumprod(1+r)
    print('  %s 全段年化%.2f DD%.2f 夏普%.3f 正年%d/7'%(tag,m['ann'],m['dd'],m['sh'],m['pos']))
    print('    权重 '+''.join('%s%.3f '%(k,v) for k,v in zip(LEGS,w) if v>=0.004))
    line='    逐年 '
    for k in uks:
        sel=yrs==k
        if sel.sum()<5: line+='%s:— '%k; continue
        rr=r[sel]; nv=np.cumprod(1+rr)
        line+='%s:%+.0f%%/DD%.0f%% '%(k,(nv[-1]-1)*100,(nv/np.maximum.accumulate(nv)-1).min()*100)
    print(line)
print()
print('§AG4 eq 单腿的半段表现（判断"全压股票"到底有多好/多险）')
for lab,sl in (('前段',np.arange(n)<n3),('后段',np.arange(n)>=n3)):
    r=r_of(wE)[sl]; nav=np.cumprod(1+r); nn=len(r)
    print('  eq %s：年化%.2f%% DD%.2f%% 夏普%.3f 波动%.2f%%'%(lab,(nav[-1]**(TD/nn)-1)*100,
        (nav/np.maximum.accumulate(nav)-1).min()*100,r.mean()/r.std(ddof=1)*np.sqrt(TD),r.std(ddof=1)*np.sqrt(TD)*100))
