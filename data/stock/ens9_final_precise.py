# -*- coding: utf-8 -*-
"""§AD 精确定稿：重搜并保存 Σw=1 的精确权重，再出净收益与下单表"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
NAME={'eq':'ens9 top10 成分股','cmd':'159980有色/159981能化','gold':'518880 黄金ETF','b5':'511010 国债ETF5Y',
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
def r_of(w,S=None): return M@w+inc1(w[LEGS.index('eq')])+(w@(S_full if S is None else S))
def met(w,sl=None,S=None):
    r=r_of(w,S); yy=yrs if sl is None else yrs[sl]
    if sl is not None: r=r[sl]
    nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    nn=len(r); ann=nav[-1]**(TD/nn)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    uk=np.unique(yy); mid=len(uk)//2
    y=np.array([np.prod(1+r[yy==k])-1 for k in uk])
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),cal=ann/abs(dd),
                worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yy<=uk[mid]])-1)-(np.prod(1+r[yy>uk[mid]])-1))*100)
def ok(w,cap,hcap):
    if w[LEGS.index('soy')]>0.20+1e-12: return None
    m=met(w)
    if m is None or abs(m['dd'])>cap or m['worst']<=0 or m['half']>hcap: return None
    return m
def climb(seeds,cap,hcap):
    best=None; bw=None
    for s in seeds:
        s=np.asarray(s,float); s=s/s.sum(); m=ok(s,cap,hcap)
        if m and (best is None or m['ann']>best['ann']): best=m; bw=s.copy()
    if best is None: return None,None
    for step in (0.020,0.010,0.005,0.002):
        imp=True; rd=0
        while imp and rd<80:
            imp=False; rd+=1
            for i in range(len(LEGS)):
                for j in range(len(LEGS)):
                    if i==j or bw[i]<step-1e-12: continue
                    w=bw.copy(); w[i]-=step; w[j]+=step; m=ok(w,cap,hcap)
                    if m and m['ann']>best['ann']+1e-9: best=m; bw=w; imp=True
    return best,bw
WA=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],float)
rng=np.random.default_rng(11)
rand=[rng.dirichlet(np.ones(16)*0.45) for _ in range(400)]
def cost(w): return (w[LEGS.index('eq')]*9.54*0.34+(1-w[LEGS.index('eq')])*0.18*0.34)
FINAL={}
for tag,cap,hcap in (('B20',20.0,6.0),('B18',18.0,6.0),('B18b',18.0,8.0)):
    m,w=climb([WA]+rand,cap,hcap)
    w=np.maximum(w,0.0); w=w/w.sum()
    m2=met(w)
    FINAL[tag]=(w,m2)
    print('§AD1 %s  Σw=%.6f  |  毛年化%.2f 回撤%.2f 夏普%.3f Calmar%.3f 最差年%+.2f 正年%d/7 半区%.2f'%(
        tag,w.sum(),m2['ann'],m2['dd'],m2['sh'],m2['cal'],m2['worst'],m2['pos'],m2['half']))
    print('   '+' '.join('%s%.4f'%(k,v) for k,v in zip(LEGS,w) if v>1e-6))
    np.save('data/stock/_final_%s.npy'%tag,w)
print()
for tag in ('B20','B18'):
    w,m=FINAL[tag]; c=cost(w)/100.0
    net=m['ann']-cost(w)
    print('§AD2 %s 净口径：毛%.2f − 成本%.2fpp = 净%.2f%%  DD%.2f%%  净Calmar%.3f'%(tag,m['ann'],cost(w),net,m['dd'],net/abs(m['dd'])))
    print('  5 万元下单表：')
    for j in np.argsort(-w):
        if w[j]<1e-6: continue
        print('     %-28s%-10s  %.4f  %8.0f 元'%(NAME[LEGS[j]],LEGS[j],w[j],w[j]*CAP))
    print()
print('§AD3 B20 六档前瞻敏感性')
w,m=FINAL['B20']
for tag,o,nf,g in (('不折价',OILMU*TD,None,None),('油气5',5.0,None,None),('油气5+nq6',5.0,6.0,None),
                   ('油气5+nq6+gold3（定稿）',5.0,6.0,3.0),('油气3+nq4+gold1',3.0,4.0,1.0),('全折到0',0.0,0.0,0.0)):
    S=np.zeros(len(LEGS)); S[OILS]=(o/100.0)/TD-OILMU
    if nf is not None: S[LEGS.index('nq')]=(nf/100.0)/TD-MU[LEGS.index('nq')]
    if g is not None: S[LEGS.index('gold')]=(g/100.0)/TD-MU[LEGS.index('gold')]
    mm=met(w,None,S); print('   %-24s 年化%6.2f 回撤%7.2f Calmar%6.3f 最差年%+6.2f'%(tag,mm['ann'],mm['dd'],mm['cal'],mm['worst']))
print()
print('§AD4 半样本外（B20 与 B18）')
n3=int((yrs<=uks[3]).sum()); sl1=np.arange(n)<n3; sl2=~sl1
for tag in ('B20','B18'):
    w,_=FINAL[tag]; a=met(w,sl1); b=met(w,sl2)
    print('   %s 前段 %.2f%%/DD%.2f%%/夏普%.3f   后段 %.2f%%/DD%.2f%%/夏普%.3f'%(tag,a['ann'],a['dd'],a['sh'],b['ann'],b['dd'],b['sh']))
print()
print('§AD5 回撤预算标价（全折价、净口径）')
wA=np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0],float); wA=wA/wA.sum()
mA=met(wA); netA=mA['ann']-cost(wA)
print('   A 5v定稿：毛%.2f 成本%.2f 净%.2f DD%.2f'%(mA['ann'],cost(wA),netA,mA['dd']))
for tag in ('B20','B18'):
    w,m=FINAL[tag]; net=m['ann']-cost(w)
    ddd=abs(m['dd'])-abs(mA['dd'])
    print('   → %s 净%.2f DD%.2f：Δ年化%+.2fpp / Δ回撤%+.2fpp = %.3f pp/pp'%(tag,net,m['dd'],net-netA,ddd,(net-netA)/ddd))
    if tag=='B20':
        need=abs(mA['dd'])+(40-netA)/((net-netA)/ddd)
        print('      按此汇率把 A 推到 40%% 需回撤 %.1f%%'%need)
