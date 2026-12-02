# -*- coding: utf-8 -*-
"""§AJ 危机窗口检验：这些腿在 B20 的 5 个最大回撤窗口里到底涨不涨"""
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
c6=rd('data/etf/_leg_cand5w2.parquet'); sty=rd('data/etf/_style_legs.parquet')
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
B20=np.load('data/stock/_final_B20.npy')
base=M@B20+inc1(B20[0])+B20@S_full
nav=np.cumprod(1+base)
# 找 5 个最大回撤窗口
ddser=nav/np.maximum.accumulate(nav)-1
order=np.argsort(ddser); picked=[]
for i in order:
    if all(abs(i-j)>25 for j in picked): picked.append(int(i))
    if len(picked)>=5: break
picked.sort()
GRP=[('红利',['红利']),('低波',['低波','低波动']),('价值',['价值']),('央企国企',['央企','国企','中特估','国资']),
     ('银行',['银行']),('大盘宽基',['上证50','沪深300','A50','中证A']),('中小盘宽基',['中证500','中证1000','中证2000','创业板']),
     ('港股',['恒生','港股','H股']),('科技芯片',['芯片','科技','半导体','科创']),('金融非银',['证券','保险','非银'])]
name_of={c:sty[sty['code']==c]['name'].iloc[0] for c in sty['code'].unique()}
def basket(kws):
    codes=[c for c,nm in name_of.items() if any(k in str(nm) for k in kws)]
    if len(codes)<3: return None
    sub=sty[sty['code'].isin(codes)]
    piv=sub.pivot_table(index='date',columns='code',values='close').sort_index()
    rr=piv.pct_change(fill_method=None); rr=rr.where(rr.abs()<=0.25,0.0)
    w=rr.notna().astype(float); w=w.div(w.sum(axis=1),axis=0)
    return (rr.fillna(0)*w).sum(axis=1).reindex(idx).fillna(0.0)
print('§AJ1 B20 的 5 个最大回撤窗口')
for i in picked:
    peak=int(np.argmax(nav[:i+1]))
    print('   谷底 %s (%.2f%%) ← 峰 %s'%(idx[i].strftime('%Y-%m-%d'),ddser[i]*100,idx[peak].strftime('%Y-%m-%d')))
WINS=[]
for i in picked:
    peak=int(np.argmax(nav[:i+1])); WINS.append((peak,i))
print()
print('§AJ2 各腿/篮子在这 5 个窗口里的累计收益（%）—— 正数才是真对冲')
print('%-14s'%'腿/篮子'+''.join('%14s'%('%s~%s'%(idx[p].strftime('%y%m'),idx[t].strftime('%y%m'))) for p,t in WINS))
rows=[('eq','eq股票',base*0)]
for nm,kws in GRP:
    br=basket(kws)
    if br is None: continue
    rr=br.values
    line='%-14s'%nm
    for p,t in WINS:
        seg=np.cumprod(1+rr[p:t+1]); line+='%14.2f'%((seg[-1]-1)*100)
    print(line)
for k in ('dlv','soy','ind','cmd','nq','gold','bond'):
    rr=L[k].values; line='%-14s'%k
    for p,t in WINS:
        seg=np.cumprod(1+rr[p:t+1]); line+='%14.2f'%((seg[-1]-1)*100)
    print(line)
print()
print('§AJ3 加 10% 权重（从 B20 按比例让出）后的全段指标')
def st(r):
    nv=np.cumprod(1+r); nn=len(r)
    return ((nv[-1]**(TD/nn)-1)*100,(nv/np.maximum.accumulate(nv)-1).min()*100,
            r.mean()/r.std(ddof=1)*np.sqrt(TD),
            np.array([np.prod(1+r[yrs==k])-1 for k in uks]))
a0=st(base)
print('%-14s%9s%9s%8s%10s%10s'%('配置','年化','回撤','夏普','最差年','2024DD'))
nv24=np.cumprod(1+base[yrs==2024])
print('%-14s%9.2f%9.2f%8.3f%10.2f%10.2f'%('基准B20',a0[0],a0[1],a0[2],a0[3].min()*100,
      (nv24/np.maximum.accumulate(nv24)-1).min()*100))
for nm,kws in GRP:
    br=basket(kws)
    if br is None: continue
    w=B20*0.90
    r=M@w+inc1(w[0])+w@S_full+0.10*br.values
    a=st(r); nv=np.cumprod(1+r[yrs==2024])
    print('%-14s%9.2f%9.2f%8.3f%10.2f%10.2f'%(nm,a[0],a[1],a[2],a[3].min()*100,
          (nv/np.maximum.accumulate(nv)-1).min()*100))
