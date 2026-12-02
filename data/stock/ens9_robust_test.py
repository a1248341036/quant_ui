# -*- coding: utf-8 -*-
"""§Z 对 §Y 局部最优的三项反脆弱检验：半样本外 / 去腿 / 安全边际"""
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
SHIFT=np.zeros(len(LEGS)); SHIFT[OILS]=0.05/TD-OILMU
SHIFT[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]
SHIFT[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def r_of(w): return M@w+inc1(w[LEGS.index('eq')])+w@SHIFT
def met(r,sl=None):
    if sl is None: sl=np.ones(len(r),bool)
    rr=r[sl]; yy=yrs[sl]; nn=len(rr)
    if nn<60: return None
    nav=np.cumprod(1+rr); ann=nav[-1]**(TD/nn)-1
    sd=rr.std(ddof=1)
    return dict(ann=ann*100,dd=(nav/np.maximum.accumulate(nav)-1).min()*100,
                sh=rr.mean()/sd*np.sqrt(TD),cal=ann/abs((nav/np.maximum.accumulate(nav)-1).min()))
WY=np.load('data/stock/_final_W2.npy')
W=np.load('data/stock/_final_M3.npy')
WW=np.array([0.392,0.092,0.059,0.102,0.009,0.074,0.009,0.007,0,0.055,0.015,0.034,0.023,0.119,0,0.010])
print('§Z1 半样本外（前3年 vs 后3年，同一组权重两边都算，看形状是否稳定）')
print('%-22s%26s%26s'%('','前段 2020-11~2023-11','后段 2023-11~2026-11'))
print('%-22s%9s%9s%8s%9s%9s%8s'%('配置','年化','回撤','夏普','年化','回撤','夏普'))
n3=int((yrs<=uks[3]).sum()); sl1=np.arange(n)<n3; sl2=~sl1
for tag,w in (('§Y 局部最优',WY),('§W 稳健前沿',WW),('§12 M3',W),('A 5v定稿',np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0]))):
    r=r_of(w); a=met(r,sl1); b=met(r,sl2)
    print('%-22s%9.2f%9.2f%8.3f%9.2f%9.2f%8.3f'%(tag,a['ann'],a['dd'],a['sh'],b['ann'],b['dd'],b['sh']))
print()
print('§Z2 去腿（§Y 局部最优只有 5 条腿，逐条剔掉看回撤依赖谁）')
base=met(r_of(WY))
print('  完整：年化%.2f 回撤%.2f 夏普%.3f'%(base['ann'],base['dd'],base['sh']))
for j,k in enumerate(LEGS):
    if WY[j]<0.01: continue
    w=WY.copy(); w[j]=0.0
    if w.sum()<0.3: continue
    w=w/w.sum()
    m=met(r_of(w))
    print('  剔 %-5s(%.3f→并入其余)：年化%6.2f 回撤%7.2f 夏普%.3f  Δ年化%+6.2f ΔDD%+6.2f'%(
        k,WY[j],m['ann'],m['dd'],m['sh'],m['ann']-base['ann'],m['dd']-base['dd']))
print()
print('§Z3 安全边际：把 DD 约束收紧到 18/16/14，年化掉多少')
def search(cap,worst_pos=True,half_cap=None):
    seeds=[WY,WW,np.array([0.369,0.022,0.036,0.044,0.034,0.196,0.123,0.025,0.021,0.014,0.030,0.005,0.006,0.012,0.027,0.035]),
           np.array([0.379,0.063,0.029,0.067,0.016,0.032,0.089,0.083,0.012,0.016,0.039,0.026,0,0.131,0,0.015])]
    def ok(w):
        m=met(r_of(w))
        if m is None or abs(m['dd'])>cap: return None
        if worst_pos:
            r=r_of(w); y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
            if y.min()<=0: return None
            m['worst']=y.min()*100
            m['pos']=int((y>0).sum())
            m['half']=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100
            if half_cap is not None and m['half']>half_cap: return None
        return m
    best=None
    for s in seeds:
        s=s/s.sum(); m=ok(s)
        if m and (best is None or m['ann']>best['ann']): best=m; bestw=s.copy()
    if best is None: return None,len(LEGS)
    cur=best; curw=bestw
    for step in (0.020,0.010,0.005,0.002):
        imp=True; rd=0
        while imp and rd<50:
            imp=False; rd+=1
            for i in range(len(LEGS)):
                for j in range(len(LEGS)):
                    if i==j or curw[i]<step: continue
                    w=curw.copy(); w[i]-=step; w[j]+=step; m=ok(w)
                    if m and m['ann']>cur['ann']+1e-9: cur=m; curw=w; imp=True
    return cur,curw
for cap,worst,hl in ((20.0,True,None),(20.0,True,8.0),(18.0,True,None),(16.0,True,None),(14.0,True,None)):
    m,w=search(cap,worst,hl)
    if m is None: print('  cap|DD|<=%.0f 无解'%cap); continue
    nleg=int((w>=0.004).sum())
    print('  |DD|<=%.0f%s：年化%6.2f 回撤%7.2f 夏普%.3f Calder%6.3f 最差年%+6.2f 正年%d/7 半区%6.2f  腿数%d'%(
        cap,'+最差年>0' if worst else '',m['ann'],m['dd'],m['sh'],m['ann']/abs(m['dd']),
        m.get('worst',0),m.get('pos',0),m.get('half',0),nleg))
    if cap==20.0 and hl is None: np.save('data/stock/_final_W3.npy',w)
