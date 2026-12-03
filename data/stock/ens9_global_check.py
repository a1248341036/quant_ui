# -*- coding: utf-8 -*-
"""§AO 全局性检验：1000 随机起点 × 局部搜索，验证 26.08(cap20) / 40.63(cap36) 是否局部最优"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
def rd(p): d=pd.read_parquet(p); d['date']=pd.to_datetime(d['date']); return d
x=rd('data/etf/_cross_etf_sina.parquet'); et=rd('data/etf/_bond_gold_sina.parquet')
cd=rd('data/etf/_leg_cand_sina.parquet'); c5=rd('data/etf/_leg_cand5w.parquet')
c6=rd('data/etf/_leg_cand5w2.parquet')
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[s.index.duplicated()==False].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
SPEC={'eq':(R,'eq'),'cmd':(R,'cmd'),'gold':(et,'sh518880'),'b5':(et,'sh511010'),'bond':(et,'sh511260'),
 'nq':(x,'sh513100'),'soy':(cd,'sz159985'),'dlv':(cd,'sh512890'),'sb':(cd,'sh511360'),
 'oil':(c5,'sz162411'),'ind':(c5,'sz164824'),'gz':(c5,'sh511020'),
 'oil2':(c6,'sz161129'),'oil3':(c6,'sz162719'),'oil4':(c6,'sh501018'),'oil5':(c6,'sz160416')}
DF=pd.DataFrame({k:(SPEC[k][0][SPEC[k][1]].values if SPEC[k][1] in ('eq','cmd') else leg(*SPEC[k]).values)
                 for k in LEGS},index=idx)
M=DF.to_numpy(); MU=DF.mean().to_dict()
oils=[k for k in LEGS if k.startswith('oil')]; OILMU=float(np.mean([MU[k] for k in oils]))
SH={k:0.0 for k in LEGS}
for k in oils: SH[k]=0.05/TD-OILMU
SH['nq']=0.06/TD-MU['nq']; SH['gold']=0.03/TD-MU['gold']
SHV=np.array([SH[k] for k in LEGS]); yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def inc(e): return (1+(ipo_pp(CAP,e,'main')+div_pp(e))/100)**(1/TD)-1
def met(w):
    r=M@w+inc(w[0])+w@SHV; nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=(nav[-1]**(TD/n)-1)*100,dd=(nav/np.maximum.accumulate(nav)-1).min()*100,worst=y.min()*100)
def local(w0,cap,steps=(0.02,0.008,0.003)):
    def ok(w):
        if w.min()<-1e-12: return None
        m=met(w)
        return None if (m is None or abs(m['dd'])>cap or m['worst']<=0) else m
    w=np.asarray(w0,float); w=w/w.sum(); best=ok(w)
    if best is None: return None,None
    bw=w.copy()
    for st in steps:
        imp=True; g=0
        while imp and g<40:
            imp=False; g+=1
            for i in range(16):
                if bw[i]<st-1e-12: continue
                for j in range(16):
                    if i==j: continue
                    t=bw.copy(); t[i]-=st; t[j]+=st; m=ok(t)
                    if m and m['ann']>best['ann']+1e-9: best=m; bw=t; imp=True
    return best,bw
rng=np.random.default_rng(20261203)
z=np.load('data/stock/_frontier_exact.npz')
for cap,known in ((20,26.08),(36,40.63),(18,24.63)):
    w0=z['cap%d'%cap]
    res=[]
    for k in range(1000):
        a=rng.dirichlet(np.ones(16)*rng.choice([0.25,0.5,1.0]))
        m,w=local(a,float(cap))
        if m: res.append(m['ann'])
    res=np.array(res)
    print('cap=%2d 已知解 %.2f | 1000随机起点：可行 %d 个，最好 %.2f，中位 %.2f，超已知解的 %d 个'%(
        cap,known,len(res),res.max() if len(res) else -1,np.median(res) if len(res) else -1,int((res>known+0.05).sum())))
    print('        分位: p50=%.2f p90=%.2f p99=%.2f p99.9=%.2f'%(np.percentile(res,50),np.percentile(res,90),
        np.percentile(res,99),np.percentile(res,99.9)) if len(res)>10 else '')
