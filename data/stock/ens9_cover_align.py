# -*- coding: utf-8 -*-
"""§AQ 覆盖期对齐检验：短覆盖通道 fillna(0) = 隐式降仓位（判据#47）"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
TD=252.0
CH=['ens9','long6y','long6y_bag','long6y_blend','long6y_nost','long6y_tm17','long6y_tm19',
    'long6y_v2','long6y_v2b','long6y_v2bag','long6y_v2ens','long20_6y','long20',
    'esblend','essplit','esuni','tm12','bag1','bag5','bag5ns']
print('§AQ1 各通道预测文件的覆盖期（这决定了混合是否可比）')
print('%-16s%12s%12s%8s%10s'%('通道','起','止','天数','唯一日期'))
cov={}
for c in CH:
    p='data/stock/pred_%s.parquet'%c
    if not Path(p).exists(): continue
    d=pd.read_parquet(p)[['date','code','score']]
    d['date']=pd.to_datetime(d['date'])
    cov[c]=(d['date'].min(),d['date'].max(),d['date'].nunique())
    print('%-16s%12s%12s%8d%10d'%(c,d['date'].min().date(),d['date'].max().date(),len(d),d['date'].nunique()))
full=[c for c in cov if cov[c][2]>1400]
print()
print('全覆盖通道（唯一日期>1400）%d 个: %s'%(len(full),full))
D=pd.read_parquet('data/stock/_chan_legs.parquet')
print()
print('§AQ2 陷阱演示：为什么短覆盖通道会伪造"回撤改善"')
print('  通道 %-14s 首个非零日 %s  零收益日占比 %.1f%%'%('bag5',
      D['bag5'][D['bag5']!=0].index.min().date(),100*(D['bag5']==0).mean()))
print('  ⇒ 用 fillna(0) 混合时，bag5 在 2021-2024 期间贡献 0 波动',
      '= 那段期间等效于把资金放进现金，回撤自然小。这不是分散化。')
print()
print('§AQ3 只在全覆盖通道上做组合层分散（对齐窗口）')
t0=max(cov[c][0] for c in full); D2=D.loc[D.index>=t0]
print('  对齐窗口 %s 起，%d 个交易日'%(t0.date(),len(D2)))
def st(r):
    nav=(1+r).cumprod(); n=len(r); y=r.index.year
    ann=(nav.iloc[-1]**(TD/n)-1)*100; dd=(nav/nav.cummax()-1).min()*100
    yy=pd.Series({k:float((1+r[y==k]).prod()-1) for k in np.unique(y)})
    uk=np.unique(y); mid=len(uk)//2
    return dict(ann=ann,dd=dd,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),worst=yy.min()*100,
                pos=int((yy>0).sum()),half=abs(float((1+r[y<=uk[mid]]).prod()-1)-float((1+r[y>uk[mid]]).prod()-1))*100)
print('%-36s%9s%9s%8s%9s%6s%8s'%('配置','年化','回撤','夏普','最差年','正年','半区'))
S={}
for c in full: S[c]=st(D2[c])
for c in full:
    m=S[c]; print('%-36s%9.2f%9.2f%8.3f%9.2f%4d/7%8.2f'%('  '+c,m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half']))
print()
COMBOS=[('ens9 单通道',['ens9']),
        ('全部全覆盖 12 通道等权',full),
        ('v2bag 单通道',['long6y_v2bag']),
        ('ens9+v2bag 各半',['ens9','long6y_v2bag']),
        ('ens9+v2bag+long6y',['ens9','long6y_v2bag','long6y']),
        ('ens9+v2bag+long20_6y',['ens9','long6y_v2bag','long20_6y']),
        ('ens9+v2bag+bag+blend',['ens9','long6y_v2bag','long6y_bag','long6y_blend']),
        ('v2bag+v2+v2b+v2ens',['long6y_v2bag','long6y_v2','long6y_v2b','long6y_v2ens']),
        ('ens9+long20_6y',['ens9','long20_6y'])]
for lab,ns in COMBOS:
    ns=[c for c in ns if c in D2.columns]
    if not ns: continue
    m=st(D2[ns].mean(axis=1) if len(ns)>1 else D2[ns[0]])
    print('%-36s%9.2f%9.2f%8.3f%9.2f%4d/7%8.2f'%(lab+' [%d]'%len(ns),m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half']))
print()
print('§AQ4 判据#5 的真正检验：这些通道的回撤是不是同一个回撤')
navb=(1+D2['ens9']).cumprod(); bdd=navb/navb.cummax()-1; w=bdd.idxmin(); i=list(D2.index).index(w)
r40=[]; 
for c in full:
    pre=float((1+D2[c].iloc[max(0,i-40):i+1]).prod()-1)*100
    r40.append((c,pre))
print('  ens9 最深回撤 %s (%.2f%%)，前 40 日各通道表现：'%(w.date(),bdd.min()*100))
for c,v in sorted(r40,key=lambda x:-x[1]): print('     %-16s %+8.2f%%'%(c,v))
print('  ⇒ 全部为负，最好的是 %.2f%% ⇒ %s'%(max(v for _,v in r40),
      '没有任何通道在这个窗口里提供对冲' if max(v for _,v in r40)<0 else '存在正收益通道'))
