# -*- coding: utf-8 -*-
"""§AB 加入半区差约束后再搜，并留 DD 安全边际"""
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
def met2(w,sl=None):
    r=r_of(w)
    yy=yrs if sl is None else yrs[sl]
    if sl is not None: r=r[sl]
    nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    nn=len(r); ann=nav[-1]**(TD/nn)-1
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    uk=np.unique(yy); mid=len(uk)//2
    y=np.array([np.prod(1+r[yy==k])-1 for k in uk])
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),
                cal=ann/abs(dd),worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yy<=uk[mid]])-1)-(np.prod(1+r[yy>uk[mid]])-1))*100)
def ok(w,cap,hcap,soycap=None):
    if soycap is not None and w[LEGS.index('soy')]>soycap: return None
    m=met2(w)
    if m is None or abs(m['dd'])>cap or m['worst']<=0 or m['half']>hcap: return None
    return m
def climb(seeds,cap,hcap,soycap=None):
    best=None; bw=None
    for s in seeds:
        s=np.asarray(s,float); s=s/s.sum(); m=ok(s,cap,hcap,soycap)
        if m and (best is None or m['ann']>best['ann']): best=m; bw=s.copy()
    if best is None: return None,None
    for step in (0.020,0.010,0.005,0.002):
        imp=True; rd=0
        while imp and rd<80:
            imp=False; rd+=1
            for i in range(len(LEGS)):
                for j in range(len(LEGS)):
                    if i==j or bw[i]<step-1e-12: continue
                    w=bw.copy(); w[i]-=step; w[j]+=step; m=ok(w,cap,hcap,soycap)
                    if m and m['ann']>best['ann']+1e-9: best=m; bw=w; imp=True
    return best,bw
WA=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],float)
rng=np.random.default_rng(11)
rand=[rng.dirichlet(np.ones(16)*0.45) for _ in range(400)]
print('§AB 加半区差约束 + soy 单腿上限 0.20，留 DD 安全边际')
print('%6s%6s%6s%9s%9s%9s%8s%9s%6s%8s%6s'%('DDcap','半区cap','soycap','年化','实际DD','夏普','Calmar','最差年','正年','半区','腿数'))
out={}
for cap in (20.0,):
    for hcap in (6.0,8.0):
        for soycap in (0.20,):
            m,w=climb([WA]+rand,cap,hcap,soycap)
            if m is None:
                print('%6.0f%6.0f%6s      无解'%(cap,hcap,'0.20' if soycap else '-'))
                continue
            nl=int((w>=0.004).sum())
            print('%6.0f%6.0f%6s%9.2f%9.2f%9.3f%8.3f%9.2f%6d%8.2f%6d'%(cap,hcap,'0.20' if soycap else '-',
                  m['ann'],m['dd'],m['sh'],m['cal'],m['worst'],m['pos'],m['half'],nl))
            print('      '+' '.join('%s%.3f'%(k,v) for k,v in zip(LEGS,w) if v>=0.004))
            out[(cap,hcap,soycap)]=(m,w)
print()
key=(20.0,8.0,0.20)
if key in out:
    m,w=out[key]; np.save('data/stock/_final_W4.npy',w)
    print('§AB 候选定稿（DD<=20, 半区<=8, soy<=0.20）：年化%.2f 回撤%.2f 夏普%.3f Calmar%.3f 最差年%+.2f 正年%d/7 半区%.2f'%(
        m['ann'],m['dd'],m['sh'],m['cal'],m['worst'],m['pos'],m['half']))
    n3=int((yrs<=uks[3]).sum()); sl1=np.arange(n)<n3; sl2=~sl1
    a=met2(w,sl1); b=met2(w,sl2)
    print('  半样本外：前段 %.2f%%/DD%.2f%%/夏普%.3f  后段 %.2f%%/DD%.2f%%/夏普%.3f'%(
        a['ann'],a['dd'],a['sh'],b['ann'],b['dd'],b['sh']))
    print('  六档前瞻敏感性：')
    for tag,o,nf,g in (('不折价',OILMU*TD,None,None),('油气5',5.0,None,None),('油气5+nq6',5.0,6.0,None),
                       ('油气5+nq6+gold3',5.0,6.0,3.0),('全折到0',0.0,0.0,0.0)):
        S=np.zeros(len(LEGS)); S[OILS]=(o/100.0)/TD-OILMU
        if nf is not None: S[LEGS.index('nq')]=(nf/100.0)/TD-MU[LEGS.index('nq')]
        if g is not None: S[LEGS.index('gold')]=(g/100.0)/TD-MU[LEGS.index('gold')]
        r=M@w+inc1(w[LEGS.index('eq')])+w@S; nav=np.cumprod(1+r)
        ann=nav[-1]**(TD/n)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
        y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
        print('    %-18s 年化%6.2f 回撤%7.2f 最差年%+6.2f'%(tag,ann*100,dd*100,y.min()*100))
    print('  逐年 '+' '.join('%d:%+7.2f%%'%(k,(np.prod(1+r_of(w)[yrs==k])-1)*100) for k in uks))
    print('  去腿检验：')
    base=met2(w)
    for j in range(len(LEGS)):
        if w[j]<0.01: continue
        ww=w.copy(); ww[j]=0.0; ww=ww/ww.sum(); mm=met2(ww)
        print('    剔 %-5s(%.3f)：年化%6.2f(Δ%+6.2f) 回撤%7.2f(Δ%+6.2f) 夏普%.3f'%(
            LEGS[j],w[j],mm['ann'],mm['ann']-base['ann'],mm['dd'],mm['dd']-base['dd'],mm['sh']))
