# -*- coding: utf-8 -*-
"""§AN 前沿重跑+落盘+双实现互校（一套矩阵法、一套 pandas 逐步法）"""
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
SHV=np.array([SH[k] for k in LEGS])
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def income_cont(e): return (1+(ipo_pp(CAP,e,'main')+div_pp(e))/100)**(1/TD)-1
def metM(w):   # 实现 A：矩阵法
    r=M@w+income_cont(w[0])+w@SHV; nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=(nav[-1]**(TD/n)-1)*100,dd=(nav/np.maximum.accumulate(nav)-1).min()*100,
                sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100,y=y)
def metP(w):   # 实现 B：pandas 逐步
    r=pd.Series(0.0,index=idx)
    for i,k in enumerate(LEGS):
        if abs(w[i])>1e-15: r=r+DF[k]*w[i]
    r=r+income_cont(w[0])+float(w@SHV)
    nav=(1+r).cumprod(); y=r.index.year
    yy=pd.Series({k:float((1+r[y==k]).prod()-1) for k in np.unique(y)})
    uk=np.unique(y); mid=len(uk)//2
    return dict(ann=(nav.iloc[-1]**(TD/len(r))-1)*100,dd=(nav/nav.cummax()-1).min()*100,
                sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),worst=yy.min()*100,pos=int((yy>0).sum()),
                half=abs(float((1+r[y<=uk[mid]]).prod()-1)-float((1+r[y>uk[mid]]).prod()-1))*100)
def climb(seeds,cap):
    def ok(w):
        if w.min()<-1e-12: return None
        m=metM(w)
        return None if (m is None or abs(m['dd'])>cap or m['worst']<=0) else m
    best=None; bw=None
    for s in seeds:
        s=np.asarray(s,float); s=s/s.sum(); m=ok(s)
        if m and (best is None or m['ann']>best['ann']): best=m; bw=s.copy()
    if best is None: return None,None
    for step in (0.025,0.010,0.005,0.002):
        imp=True; rdn=0
        while imp and rdn<70:
            imp=False; rdn+=1
            for i in range(len(LEGS)):
                if bw[i]<step-1e-12: continue
                for j in range(len(LEGS)):
                    if i==j: continue
                    w=bw.copy(); w[i]-=step; w[j]+=step; m=ok(w)
                    if m and m['ann']>best['ann']+1e-9: best=m; bw=w; imp=True
    return best,bw
WA=np.zeros(16); 
for k,v in dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10).items(): WA[LEGS.index(k)]=v
B20=np.load('data/stock/_final_B20.npy'); B18=np.load('data/stock/_final_B18.npy')
WE=np.zeros(16); WE[0]=1.0
rng=np.random.default_rng(1234)
rand=[rng.dirichlet(np.ones(16)*0.5) for _ in range(400)]
out={}; prev=None
print('§AN 前沿重跑（含精确权重落盘 + 双实现互校）')
print('%6s%9s%9s%8s%9s%5s%8s%8s%10s'%('cap','年化A','年化B','差','回撤','正年','半区','腿数','权重和'))
for cap in (10,12,14,16,18,20,22,25,28,32,36,40):
    m,w=climb([WA,B20,B18,WE]+rand+([] if prev is None else [prev]),float(cap))
    if w is None: print('%6d      无解'%cap); continue
    assert abs(w.sum()-1.0)<1e-9 and w.min()>=-1e-12, 'cap%d 权重非法 Σw=%.10f min=%.3f'%(cap,w.sum(),w.min())
    prev=w; out[cap]=w
    a=metM(w); b=metP(w)
    print('%6d%9.2f%9.2f%8.3f%9.2f%3d/7%8.2f%8d%10.6f'%(cap,a['ann'],b['ann'],abs(a['ann']-b['ann']),
        a['dd'],a['pos'],a['half'],int((w>=0.004).sum()),w.sum()))
    print('       '+''.join('%s%.3f '%(k,v) for k,v in zip(LEGS,w) if v>=0.004))
np.savez('data/stock/_frontier_exact.npz',**{('cap%d'%k):v for k,v in out.items()})
print()
print('§AN2 落盘 data/stock/_frontier_exact.npz，档位 %s'%sorted(out.keys()))
