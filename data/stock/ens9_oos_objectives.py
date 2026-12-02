# -*- coding: utf-8 -*-
"""§AF 哪种优化目标能迁移？五种目标做双向半段样本外"""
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
n3=int((yrs<=uks[3]).sum()); INS=np.arange(n)<n3
def r_of(w): return M@w+inc1(w[LEGS.index('eq')])+w@S_full
def met(w,sl):
    r=r_of(w)[sl]; yy=yrs[sl]; nn=len(r)
    nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    ann=nav[-1]**(TD/nn)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yy==k])-1 for k in np.unique(yy)])
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),
                cal=ann/abs(dd) if dd!=0 else 0.0,worst=y.min()*100,pos=int((y>0).sum()))
OBJ={
 'max 年化 s.t. DD<=20 & 最差年>0': lambda m: m['ann'] if (abs(m['dd'])<=20.0 and m['worst']>0) else -1e9,
 'max 夏普（无约束）':               lambda m: m['sh'],
 'max Calmar（无约束）':             lambda m: m['cal'],
 'max 年化（无约束）':               lambda m: m['ann'],
 'max min(年化, DD<=20 罚)':         lambda m: m['ann']-50*max(0,abs(m['dd'])-20.0),
}
def climb(seeds,sl,objf,steps=(0.025,0.010,0.005,0.002)):
    def sc(w):
        if w[LEGS.index('soy')]>0.30+1e-12: return -1e9
        m=met(w,sl)
        return -1e9 if m is None else objf(m)
    best=-1e18; bw=None
    for s in seeds:
        s=np.asarray(s,float); s=s/s.sum(); v=sc(s)
        if v>best: best=v; bw=s.copy()
    for step in steps:
        imp=True; rd=0
        while imp and rd<60:
            imp=False; rd+=1
            for i in range(len(LEGS)):
                for j in range(len(LEGS)):
                    if i==j or bw[i]<step-1e-12: continue
                    w=bw.copy(); w[i]-=step; w[j]+=step; v=sc(w)
                    if v>best+1e-9: best=v; bw=w; imp=True
    return bw
WA=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],float)
WW=np.array([0.392,0.092,0.059,0.102,0.009,0.074,0.009,0.007,0,0.055,0.015,0.034,0.023,0.119,0,0.010])
B20=np.load('data/stock/_final_B20.npy'); B18=np.load('data/stock/_final_B18.npy')
EQ16=np.ones(16)/16.0
EQ_MAIN=np.zeros(16); 
for k,v in dict(eq=0.40,cmd=0.16,dlv=0.13,soy=0.10,nq=0.10,ind=0.11).items(): EQ_MAIN[LEGS.index(k)]=v
rng=np.random.default_rng(31)
rand=[rng.dirichlet(np.ones(16)*0.5) for _ in range(250)]
seeds=[WA,WW,B20,B18,EQ_MAIN,EQ16]+rand
print('§AF 五种优化目标的双向半段样本外（训练段 → 测试段年化）')
print('%-30s%10s%10s%10s%10s%8s'%('优化目标','前段训练','→后段考','后段训练','→前段考','平均OOS'))
rows=[]
for name,f in OBJ.items():
    wA=climb(seeds,INS,f); wB=climb(seeds,~INS,f)
    trA=met(wA,INS); teA=met(wA,~INS); trB=met(wB,~INS); teB=met(wB,INS)
    oos=(teA['ann']+teB['ann'])/2
    rows.append((name,trA['ann'],teA['ann'],trB['ann'],teB['ann'],oos,wA,wB,teA,teB))
    print('%-30s%10.2f%10.2f%10.2f%10.2f%8.2f'%(name,trA['ann'],teA['ann'],trB['ann'],teB['ann'],oos))
print()
print('§AF 各目标 OOS 的逐年健康度（正年数 / 最差年 / 回撤）')
for name,trA,teA_,trB,teB_,oos,wA,wB,mA,mB in rows:
    print('  %-30s 后段考 正年%d/7 最差年%+6.2f DD%7.2f | 前段考 正年%d/7 最差年%+6.2f DD%7.2f'%(
        name,mA['pos'],mA['worst'],mA['dd'],mB['pos'],mB['worst'],mB['dd']))
print()
print('§AF 固定权重对照（不优化，两个方向都在两个半段上算）')
for tag,w in (('B20 样本内最优',B20),('B18',B18),('§W',WW),('A 5v定稿',WA),
              ('6腿手工等权(eq40/cmd16/dlv13/soy10/nq10/ind11)',EQ_MAIN),('16腿全等权',EQ16)):
    a=met(w,INS); b=met(w,~INS); c=met(w,np.ones(n,bool))
    print('  %-46s 前%6.2f 后%6.2f 全%6.2f | 全DD%7.2f 全夏普%.3f'%(tag,a['ann'],b['ann'],c['ann'],c['dd'],c['sh']))
print()
best=max(rows,key=lambda r:r[5])
print('§AF 迁移最好的目标：%s（平均OOS %.2f%%）'%(best[0],best[5]))
print('  前段解 '+''.join('%s%.3f '%(k,v) for k,v in zip(LEGS,best[6]) if v>=0.004))
print('  后段解 '+''.join('%s%.3f '%(k,v) for k,v in zip(LEGS,best[7]) if v>=0.004))
np.save('data/stock/_oos_best_A.npy',best[6]); np.save('data/stock/_oos_best_B.npy',best[7])
