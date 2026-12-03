# -*- coding: utf-8 -*-
"""§L5 折溢价腿的持仓归因与流动性稳健性"""
import pandas as pd, numpy as np
TD=252.0
px=pd.read_parquet('data/etf/_lof_px2.parquet'); nv=pd.read_parquet('data/etf/_lof_nav.parquet')
px['date']=pd.to_datetime(px['date']); nv['date']=pd.to_datetime(nv['date'])
_px0=pd.read_parquet('data/etf/_lof_px.parquet'); nm=_px0.drop_duplicates('code').set_index('code')['name']
KW=('定开','封闭','持有','一年','两年','三年','五年','六个月','九个月','定期')
bad=[c for c in nm.index if any(k in str(nm[c]) for k in KW)]
P=px.pivot_table(index='date',columns='code',values='close',aggfunc='last').sort_index()
A=px.pivot_table(index='date',columns='code',values='amount',aggfunc='last').sort_index()
N=nv.pivot_table(index='date',columns='code',values='nav',aggfunc='last').sort_index()
dates=P.index.intersection(N.index); P=P.loc[dates]; N=N.loc[dates]; A=A.reindex(dates)
pr=P.pct_change(fill_method=None); pr=pr.where(pr.abs()<=0.25,0.0).fillna(0.0)
prem=(P/N-1.0).where((P/N-1.0).abs()<=0.60)
keep=[c for c in P.columns if c not in bad and not c.startswith('sh506') and not c.startswith('sh501')]
Pk,Nk,prk,premk,Ak=P[keep],N[keep],pr[keep],prem[keep],A[keep]
listed=premk.notna().cumsum()>=20
mstart=set(pd.Series(dates,index=dates).groupby([dates.year,dates.month]).first().values)
def bt(N_top,maxprem,thr):
    liq=Ak.rolling(20,min_periods=10).mean()>=thr
    rets=[]; w={}; hold=[]
    for i,d in enumerate(dates):
        if i==0: rets.append(0.0); continue
        if d in mstart:
            e=liq.iloc[i-1]&listed.iloc[i-1]; p=premk.iloc[i-1]
            cand=p[e&(p<=maxprem)].dropna(); sel=list(cand.nsmallest(N_top).index)
            w={c:1.0/len(sel) for c in sel} if sel else {}
            for c in sel: hold.append(c)
        r=sum(wt*float(prk.iloc[i].get(c,0.0)) for c,wt in w.items()) if w else 0.0
        rets.append(r-(0.0006 if (d in mstart and w) else 0.0))
    return np.array(rets),hold
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/len(r))-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    return ann*100,(r.mean()/sd*np.sqrt(TD) if sd>0 else 0.0),dd*100,(ann/abs(dd) if dd<0 else np.nan)
print('§L5a 流动性门槛稳健性（top3, 溢价率<=-1%）')
print('%-14s%8s%7s%8s%8s%10s'%('成交额门槛','年化','夏普','回撤','Calmar','持仓月数'))
for thr in (1e6,5e6,2e7,1e8):
    r,hold=bt(3,-0.01,thr); a,s,d,c=met(r)
    print('%-14s%8.2f%7.3f%8.2f%8.3f%10d'%('%.0f万'%(thr/1e4),a,s,d,c,len(hold)/3))
r,hold=bt(3,-0.01,1e6)
from collections import Counter
cnt=Counter(hold); print()
print('§L5b 持仓频次前 20（共 %d 个持仓-月，%d 只不同标的）'%(len(hold),len(cnt)))
for c,k in cnt.most_common(20): print('  %-10s %-16s %4d 次'%(c,str(nm.get(c,''))[:16],k))
oil=[c for c in cnt if c in ('sz162411','sz161129','sz162719','sh501018','sz160416')]
print('  油气族占持仓月比重 %.1f%%'%(100*sum(cnt[c] for c in oil)/len(hold)))
qdii=[c for c in cnt if any(k in str(nm.get(c,'')) for k in ('原油','油气','石油','纳斯达克','标普','美国','美元','全球','海外','恒生','香港','中概','德国','日经','法国','印度','越南'))]
print('  名字像跨境/QDII 的标的占持仓月比重 %.1f%%'%(100*sum(cnt[c] for c in qdii)/len(hold)))
