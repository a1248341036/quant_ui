# -*- coding: utf-8 -*-
"""第 5w 补3：打印 TOP 配置全权重 + 独立重算验证 + 油气族前瞻折价。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0; F=2.30
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
G=pd.read_parquet('data/stock/_r5w2_rand.parquet')
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)&(G['crit']>=(40.0-F)/20.0)].copy()
print('§A TOP15 全权重（crit>=1.885，按年化降序）')
for i,(_,r) in enumerate(A.sort_values('ann',ascending=False).head(15).iterrows()):
    w=r['w']
    print('#%02d ann%.2f dd%.2f crit%.3f k%.3f ddk%.2f worst%.2f half%.2f'%(
        i+1,r['ann'],r['dd'],r['crit'],r['k'],r['ddk'],r['worst'],r['half']))
    print('    ' + ' '.join('%s=%.3f'%(LEGS[j],w[j]) for j in range(len(LEGS)) if w[j]>=0.005))
W=A.sort_values('ann',ascending=False).iloc[0]['w']
np.save('data/stock/_r5w2_top1.npy', W)
# ---- 独立重算 ----
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
c6 = pd.read_parquet('data/etf/_leg_cand5w2.parquet');     c6['date']=pd.to_datetime(c6['date'])
dates=R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index()
    s=s[~s.index.duplicated()].astype(float); r=s.pct_change(); r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
L={}; L['eq']=R['eq']; L['cmd']=R['cmd']
L['gold']=leg(et,'sh518880'); L['b5']=leg(et,'sh511010'); L['bond']=leg(et,'sh511260')
L['nq']=leg(x,'sh513100'); L['soy']=leg(cd,'sz159985'); L['dlv']=leg(cd,'sh512890')
L['sb']=leg(cd,'sh511360'); L['oil']=leg(c5,'sz162411'); L['ind']=leg(c5,'sz164824'); L['gz']=leg(c5,'sh511020')
for k,c in (('oil2','sz161129'),('oil3','sz162719'),('oil4','sh501018'),('oil5','sz160416')):
    L[k]=leg(c6,c)
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), crit=(ann*100-F)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def build(w, fwd=None):
    """fwd: dict leg->forward annual return"""
    tot=float(np.sum(w)); r=np.zeros(n)
    for j,k in enumerate(LEGS):
        if w[j]<=0: continue
        v=L[k].values
        if fwd and k in fwd: v = v + (fwd[k]/TD - L[k].mean())
        r = r + w[j]*v
    if tot<1: r = r + (1-tot)*L['sb'].values
    pp=ipo_pp(CAP,float(w[0]),'main')+div_pp(float(w[0])); inc=(1+pp/100)**(1/TD)-1
    return r+inc
m=met(build(W)); print('\n§B 独立重算（应复现 29.58/-14.22/1.918）')
print('年化%.2f 夏普%.3f 波动%.2f 回撤%.2f Calmar%.3f crit%.3f 最差年%.2f 正年%d 半区%.2f'%(
    m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['crit'],m['worst'],m['pos'],m['half']))
print('加权油气合计 %.3f；年化%.2f 回撤%.2f'%(sum(W[j] for j,k in enumerate(LEGS) if k.startswith('oil')),m['ann'],m['dd']))
print('\n§C 油气族前瞻折价（油气族整体记 fwd）')
for fo in (None,0.15,0.10,0.05,0.0):
    fd=None if fo is None else {k:fo for k in LEGS if k.startswith('oil')}
    mm=met(build(W,fd)); k=(40.0-F)/(mm['ann']-F)
    print('  油气前瞻%-6s 年化%7.2f 回撤%7.2f crit%6.3f 所需k%6.3f k后回撤%6.2f 最差年%6.2f 半区%6.2f'%(
        '历史' if fo is None else '%.0f%%'%(fo*100),mm['ann'],mm['dd'],mm['crit'],k,abs(mm['dd'])*k,mm['worst'],mm['half']))
print('\n§D 逐年收益（历史口径）')
r=build(W)
print('  '+' '.join('%d:%6.1f%%'%(kk,(np.prod(1+r[yrs==kk])-1)*100) for kk in uks))
print('\n§E 加杠杆后（质押回购 2.30%）')
for k in (1.382,1.50,1.14):
    a=met(build(W))['ann']*k-(k-1)*F; d=abs(met(build(W))['dd'])*k
    print('  x%.3f → 年化%7.2f 回撤%7.2f %s'%(k,a,d,'双过' if a>=40 and d<=20 else ''))
