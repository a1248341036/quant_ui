# -*- coding: utf-8 -*-
"""§AE 真样本外：只用半段优化，在另一半上考（双向）"""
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
INS=np.arange(n)<int((yrs<=uks[3]).sum())
def r_of(w): return M@w+inc1(w[LEGS.index('eq')])+w@S_full
def met(w,sl):
    r=r_of(w)[sl]; yy=yrs[sl]; nn=len(r)
    if nn<60: return None
    nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    ann=nav[-1]**(TD/nn)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    uk=np.unique(yy); mid=len(uk)//2
    y=np.array([np.prod(1+r[yy==k])-1 for k in uk])
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),cal=ann/abs(dd),
                worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yy<=uk[mid]])-1)-(np.prod(1+r[yy>uk[mid]])-1))*100)
def climb(seeds,sl,cap=20.0,hcap=6.0,steps=(0.020,0.010,0.005,0.002)):
    def ok(w):
        if w[LEGS.index('soy')]>0.20+1e-12: return None
        m=met(w,sl)
        if m is None or abs(m['dd'])>cap or m['worst']<=0 or m['half']>hcap: return None
        return m
    best=None; bw=None
    for s in seeds:
        s=np.asarray(s,float); s=s/s.sum(); m=ok(s)
        if m and (best is None or m['ann']>best['ann']): best=m; bw=s.copy()
    if best is None: return None,None
    for step in steps:
        imp=True; rd=0
        while imp and rd<80:
            imp=False; rd+=1
            for i in range(len(LEGS)):
                for j in range(len(LEGS)):
                    if i==j or bw[i]<step-1e-12: continue
                    w=bw.copy(); w[i]-=step; w[j]+=step; m=ok(w)
                    if m and m['ann']>best['ann']+1e-9: best=m; bw=w; imp=True
    return best,bw
WA=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],float)
B20=np.load('data/stock/_final_B20.npy'); B18=np.load('data/stock/_final_B18.npy')
WW=np.array([0.392,0.092,0.059,0.102,0.009,0.074,0.009,0.007,0,0.055,0.015,0.034,0.023,0.119,0,0.010])
rng=np.random.default_rng(2026)
rand=[rng.dirichlet(np.ones(16)*0.45) for _ in range(400)]
print('§AE 真样本外：只用一半优化（优化器看不见另一半），到另一半上考')
print()
for name,sl_opt,sl_tst in (('前段优化 → 后段考',INS,~INS),('后段优化 → 前段考',~INS,INS)):
    m,w=climb([WA,B20,B18,WW]+rand,sl_opt)
    if w is None: print('%s：训练段无解'%name); continue
    tr=met(w,sl_opt); te=met(w,sl_tst)
    print('%s'%name)
    print('   训练段：年化%6.2f 回撤%7.2f 夏普%.3f 半区%6.2f'%(tr['ann'],tr['dd'],tr['sh'],tr['half']))
    print('   测试段：年化%6.2f 回撤%7.2f 夏普%.3f 最差年%+6.2f 正年%d/7 半区%6.2f'%(
        te['ann'],te['dd'],te['sh'],te['worst'],te['pos'],te['half']))
    print('   权重 '+' '.join('%s%.3f'%(k,v) for k,v in zip(LEGS,w) if v>=0.004))
    print('   Σw=%.4f'%w.sum())
    print()
print('§AE 对照：不参与优化的固定权重，在同一测试段上的表现')
n3=int((yrs<=uks[3]).sum()); sl1=INS; sl2=~INS
print('%-16s%20s%20s%20s'%('配置','前段年化/回撤/夏普','后段年化/回撤/夏普','全段年化/回撤'))
for tag,w in (('B20（样本内）',B20),('B18',B18),('§W',WW),('A 5v',WA)):
    a=met(w,sl1); b=met(w,sl2); c=met(w,np.ones(n,bool))
    print('%-16s%8.2f/%7.2f/%.3f%9.2f/%7.2f/%.3f%9.2f/%7.2f'%(tag,a['ann'],a['dd'],a['sh'],b['ann'],b['dd'],b['sh'],c['ann'],c['dd']))
