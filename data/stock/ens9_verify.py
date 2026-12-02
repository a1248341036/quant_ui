# -*- coding: utf-8 -*-
"""§AL 独立复核：用完全不同的实现重算头条数字（pandas 逐步，不用矩阵乘）"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
BASE=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
def rd(p): d=pd.read_parquet(p); d['date']=pd.to_datetime(d['date']); return d
x=rd('data/etf/_cross_etf_sina.parquet'); et=rd('data/etf/_bond_gold_sina.parquet')
cd=rd('data/etf/_leg_cand_sina.parquet'); c5=rd('data/etf/_leg_cand5w.parquet')
c6=rd('data/etf/_leg_cand5w2.parquet')
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[s.index.duplicated()==False].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
# —— 独立实现：用 DataFrame 拼，逐列加权，不碰 np.column_stack ——
d=pd.DataFrame(index=idx)
d['eq']=R['eq'].values; d['cmd']=R['cmd'].values
for k,c,f in (('gold','sh518880',et),('b5','sh511010',et),('bond','sh511260',et),('nq','sh513100',x),
              ('soy','sz159985',cd),('dlv','sh512890',cd),('sb','sh511360',cd),('oil','sz162411',c5),
              ('ind','sz164824',c5),('gz','sh511020',c5),('oil2','sz161129',c6),('oil3','sz162719',c6),
              ('oil4','sh501018',c6),('oil5','sz160416',c6)):
    d[k]=leg(f,c).values
# —— 折价偏移：独立重算 MU / OILMU ——
MU={k:float(d[k].mean()) for k in BASE}
oils=[k for k in BASE if k.startswith('oil')]
OILMU=float(np.mean([MU[k] for k in oils]))
SHIFT={k:0.0 for k in BASE}
for k in oils: SHIFT[k]=0.05/TD-OILMU
SHIFT['nq']=0.06/TD-MU['nq']; SHIFT['gold']=0.03/TD-MU['gold']
print('§AL0 独立重算的折价偏移（年化%）')
for k in ('oil','nq','gold'): print('   %-5s %8.2f%%/年'%(k,SHIFT[k]*TD*100))
print('   OILMU=%.6f  等价油气族历史年化 %.2f%%'%(OILMU,(1+OILMU)**TD*100-100))
# —— 收入项：独立重算 ——
def build(w):
    eqw=w.get('eq',0.0)
    inc=(1+(ipo_pp(CAP,eqw,'main')+div_pp(eqw))/100)**(1/TD)-1
    r=pd.Series(0.0,index=idx)
    for k,v in w.items():
        if abs(v)>1e-15: r=r+d[k]*v
    sh=sum(v*SHIFT[k] for k,v in w.items())
    return r+inc+sh
def metric(r,label):
    nav=(1+r).cumprod()
    assert np.isfinite(nav.iloc[-1]) and nav.iloc[-1]>0, label+' NAV 非法'
    nn=len(r); ann=nav.iloc[-1]**(TD/nn)-1
    dd=(nav/nav.cummax()-1).min()
    sh=r.mean()/r.std(ddof=1)*np.sqrt(TD)
    yrs=r.index.year
    y=pd.Series({k:float((1+r[yrs==k]).prod()-1) for k in np.unique(yrs)})
    uk=np.unique(yrs); mid=len(uk)//2
    h1=float((1+r[yrs<=uk[mid]]).prod()-1); h2=float((1+r[yrs>uk[mid]]).prod()-1)
    return dict(ann=ann*100,dd=dd*100,sh=sh,worst=y.min()*100,pos=int((y>0).sum()),
                half=abs(h1-h2)*100,yr=y)
D20=dict(eq=0.40,cmd=0.10,dlv=0.20,soy=0.12,ind=0.16)
D20['b5']=1.0-sum(D20.values())
print()
print('§AL1 复核（独立实现 vs 文档值）')
print('%-34s%9s%9s%9s%9s%6s%8s'%('配置','年化','回撤','夏普','最差年','正年','半区'))
CASES=[
 ('A 5v 定稿 (eq.20 cmd.15 gold.05 b5.05 nq.30 dlv.15 soy.10)',
   {'eq':0.20,'cmd':0.15,'gold':0.05,'b5':0.05,'nq':0.30,'dlv':0.15,'soy':0.10},
   (15.93,-9.83,1.409,None,6,7.55)),
 ('B20 (npy 权重)', None, (25.88,-19.99,1.815,0.00,7,5.89)),
 ('§AH 20%档 (eq.40 cmd.10 dlv.20 soy.12 ind.16 +剩余b5)', D20, (26.52,-19.99,1.835,0.01,7,16.90)),
 ('eq 单腿', {'eq':1.0}, (52.00,-44.40,1.667,-1.33,6,None)),
]
B20w=None
for lab,w,exp in CASES:
    if w is None:
        v=np.load('data/stock/_final_B20.npy')
        w={k:float(v[i]) for i,k in enumerate(BASE)}; B20w=w
    s=sum(w.values())
    if abs(s-1.0)>1e-6: print('!! %s Σw=%.6f 不为 1'%(lab,s))
    m=metric(build(w),lab)
    print('%-34s%9.2f%9.2f%9.3f%9.2f%4d/7%8.2f'%(lab[:34],m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half']))
    if exp:
        e=exp
        flag=[]
        if abs(m['ann']-e[0])>0.05: flag.append('年化差%.2f'%(m['ann']-e[0]))
        if abs(m['dd']-e[1])>0.05: flag.append('回撤差%.2f'%(m['dd']-e[1]))
        if e[2] is not None and abs(m['sh']-e[2])>0.005: flag.append('夏普差%.3f'%(m['sh']-e[2]))
        print('                                   文档值 %8.2f%9.2f%9.3f%9s%4d/7%8s   %s'%(
            e[0],e[1],e[2],('%.2f'%e[3]) if e[3] is not None else '—',e[4],
            ('%.2f'%e[5]) if e[5] is not None else '—', '✓一致' if not flag else '⚠ '+' '.join(flag)))
print()
print('§AL2 B20 逐年复核（独立实现）')
m=metric(build(B20w),'B20')
for k,v in m['yr'].items(): print('   %d  %+7.2f%%'%(k,v*100))
print()
print('§AL3 内部自洽断言')
r20=build(D20)
assert abs(sum(D20.values())-1.0)<1e-9
assert r20.notna().all(), '存在 NaN'
assert (r20.abs()<0.30).all(), '存在异常日收益'
print('   Σw=1 ✓  无 NaN ✓  单日|r|<30%% ✓  最长连续下跌 %d 日'%int((r20<0).astype(int).groupby((r20>=0).cumsum()).sum().max()))
