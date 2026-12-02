# -*- coding: utf-8 -*-
"""§BP 定稿解（月度 cap20，_frontier_m_old.npz）逐年画像 + 下单表"""
import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve() / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
def rd(p):
    d=pd.read_parquet(p)
    if 'date' in d.columns: d['date']=pd.to_datetime(d['date'])
    return d
fs=[rd(p) for p in ['data/etf/_cross_etf_sina.parquet','data/etf/_bond_gold_sina.parquet',
 'data/etf/_leg_cand_sina.parquet','data/etf/_leg_cand5w.parquet','data/etf/_leg_cand5w2.parquet']]
pool=pd.concat([f[['date','code','close']] for f in fs]).drop_duplicates(['date','code'])
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','sb','oil','oil2','oil3','oil4','ind','oil5','gz']
CODE={'gold':'sh518880','b5':'sh511010','nq':'sh513100','dlv':'sh512890','soy':'sz159985',
 'bond':'sh511260','sb':'sh511360','oil':'sz162411','oil2':'sz161129','oil3':'sz162719',
 'oil4':'sh501018','ind':'sz164824','oil5':'sz160416','gz':'sh511020'}
NAME={'eq':'ens9 top10 等权（A股 10 只）','cmd':'159980有色/159981能化','gold':'518880 黄金',
 'b5':'511010 国债5年','nq':'513100 纳指','dlv':'512890 红利低波','soy':'159985 豆粕',
 'bond':'511260 十年国债','sb':'511360 短融','oil':'162411 华宝油气','oil2':'161129 国泰商品',
 'oil3':'162719 广发石油','oil4':'501018 南方原油','ind':'164824 印度基金',
 'oil5':'160416 华安石油','gz':'511020 活跃国债'}
def legmat(code):
    g=pool[pool['code']==code].sort_values('date')
    s=g.set_index('date')['close'].astype(float); s=s[s.index.duplicated()==False]
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0).values
N=len(LEGS)
DF=np.column_stack([pd.Series(R['eq'].values,index=idx).values,
  pd.Series(R['cmd'].values,index=idx).values]+[legmat(CODE[k]) for k in LEGS[2:]])
MU=DF.mean(0); I={k:i for i,k in enumerate(LEGS)}
oils=[I[k] for k in LEGS if k.startswith('oil')]
SHh=np.zeros(N); SHf=np.zeros(N)
for i in oils: SHh[i]=0.05/TD-MU[i]; SHf[i]=0.05/TD-MU[i]
for sh in (SHh,SHf):
    sh[I['nq']]=0.06/TD-MU[I['nq']]; sh[I['gold']]=0.03/TD-MU[I['gold']]
SHf[I['ind']]=0.06/TD-MU[I['ind']]
YC=idx.year.to_numpy(); YU=np.unique(YC); YM=[YC==k for k in YU]; N1=len(idx)//2
INC={round(float(e),3):(1+(ipo_pp(CAP,float(e),'main')+div_pp(float(e)))/100)**(1/TD)-1
     for e in np.arange(0.0,1.0001,0.05)}
KS=sorted(INC)
def incL(e):
    e=min(max(float(e),0.0),1.0)
    lo=max([k for k in KS if k<=e]); hi=min([k for k in KS if k>=e])
    return INC[lo] if lo==hi else INC[lo]+(e-lo)/(hi-lo)*(INC[hi]-INC[lo])
per=pd.Series(idx).dt.to_period('M').values
WM=np.zeros_like(DF); W=np.ones((len(idx),N))
for t in range(len(idx)):
    W[t]=(1.0+DF[t]) if (t==0 or per[t]!=per[t-1]) else W[t-1]*(1.0+DF[t])
    WM[t]=W[t]-1.0
SEGS=[]; t=0
while t<len(idx):
    u=t
    while u+1<len(idx) and per[u+1]==per[t]: u+=1
    SEGS.append((t,u)); t=u+1
def navpath(w,sh):
    C=incL(w[I['eq']])+float(w@sh); nv=np.ones(len(idx)); cur=1.0
    for a,b in SEGS:
        sg=WM[a:b+1]@w; k=np.arange(1,b-a+2)
        nv[a:b+1]=cur*(1.0+sg)*(1.0+C)**k; cur=nv[b]
    return nv
def detail(w,sh,tag):
    nv=navpath(w,sh); prv=np.concatenate([[1.0],nv])[:-1]; pr=nv/prv-1.0
    dd=float((nv/np.maximum.accumulate(nv)-1).min()*100)
    ann=float((nv[-1]**(TD/len(nv))-1)*100)
    a1=(nv[N1-1]**(TD/N1)-1)*100; a2=((nv[-1]/nv[N1-1])**(TD/(len(nv)-N1))-1)*100
    nv2=nv[N1:]; dd2=float((nv2/np.maximum.accumulate(nv2)-1).min()*100)
    ys=[(YU[i],(nv[YM[i]][-1]/(nv[YM[i]][0]/(1+pr[YM[i]][0]))-1)*100,int(YM[i].sum())) for i in range(len(YU))]
    print('--- %s ---'%tag)
    print('  年化 %.2f%%  回撤 %.2f%%  前半年化 %.2f%%  后半年化 %.2f%%  年化差 %.2f  后半段DD %.2f%%'%(
        ann,dd,a1,a2,abs(a1-a2),dd2))
    print('  逐年: '+' | '.join('%d %+7.2f%%(%d日)'%(y,v,n) for y,v,n in ys))
    return ann,dd
z=np.load('data/stock/_frontier_m_old.npz'); w=z['cap20']; w=w/np.asarray(w,float).sum()
print('§BP 定稿解画像（月度 cap20）')
print('权重: '+'  '.join('%s %.4f'%(LEGS[i],w[i]) for i in range(N) if w[i]>0.003))
print()
detail(w,SHf,'月度归位 · fwd 折价（定稿）')
detail(w,SHh,'月度归位 · hist 折价（对齐旧 27.04）')
print()
print('5 万下单表（>0.3% 的腿）')
rows=[(LEGS[i],w[i],w[i]*CAP) for i in range(N) if w[i]>0.003]
rows.sort(key=lambda x:-x[2]); tot=0
for k,wt,amt in rows:
    print('  %-6s %-26s %6.2f%%  %9.0f 元'%(k,NAME[k],wt*100,amt)); tot+=amt
print('  现金 %.0f 元（%.2f%%）'%(CAP-tot,(CAP-tot)/CAP*100))
print()
print('§BP done')
