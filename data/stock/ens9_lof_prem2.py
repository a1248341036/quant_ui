# -*- coding: utf-8 -*-
"""第 5w 补6c：LOF 折溢价——剔除封闭/定开（无每日赎回通道，折价不收敛）"""
import pandas as pd, numpy as np, sys
TD=252.0
px=pd.read_parquet('data/etf/_lof_px2.parquet'); nv=pd.read_parquet('data/etf/_lof_nav.parquet')
px['date']=pd.to_datetime(px['date']); nv['date']=pd.to_datetime(nv['date'])
_px0=pd.read_parquet('data/etf/_lof_px.parquet'); nm=_px0.drop_duplicates('code').set_index('code')['name']

KW=('定开','封闭','持有','一年','两年','三年','五年','六个月','九个月','定期')
bad_codes=[c for c in nm.index if any(k in str(nm[c]) for k in KW)]
print('名称含封闭/定开关键词的 LOF: %d / %d'%(len(bad_codes),len(nm)))
print('  例:', ', '.join('%s(%s)'%(c,nm[c]) for c in bad_codes[:8]))
print('  506xxx/501xxx 数量: %d'%len([c for c in nm.index if c.startswith('sh506') or c.startswith('sh501')]))
P=px.pivot_table(index='date',columns='code',values='close',aggfunc='last').sort_index()
A=px.pivot_table(index='date',columns='code',values='amount',aggfunc='last').sort_index()
N=nv.pivot_table(index='date',columns='code',values='nav',aggfunc='last').sort_index()
dates=P.index.intersection(N.index); P=P.loc[dates]; N=N.loc[dates]; A=A.reindex(dates)
pr=P.pct_change(fill_method=None); pr=pr.where(pr.abs()<=0.25,0.0).fillna(0.0)
prem=(P/N-1.0).where((P/N-1.0).abs()<=0.60)
keep=[c for c in P.columns if c not in bad_codes and not c.startswith('sh506') and not c.startswith('sh501')]
print('剔除后 LOF %d 只'%len(keep))
Pk,Nk,prk,premk,Ak=P[keep],N[keep],pr[keep],prem[keep],A[keep]
is_sh=np.array(pd.Index(keep).str.startswith('sh'))
G=pd.DataFrame(np.where(is_sh,Nk/Pk-1.0,Nk.shift(-1)/Pk-1.0),index=Pk.index,columns=Pk.columns)
SIG=premk.shift(1); liq=Ak.rolling(20,min_periods=10).mean()>=1e6
listed=premk.notna().cumsum()>=20
print()
print('§L2b 纯折价赎回套利（剔除封闭/定开；信号=昨日溢价率；赎回费1.5%+佣金2bp）')
print('%-8s%10s%12s%9s%10s%12s'%('阈值','信号笔数','平均单笔净','胜率','年化机会','累计总收益假设'))
for TH in (0.02,0.03,0.04,0.05,0.08):
    net=(G-0.0152).where(SIG<=-TH).where(liq)
    s=net.stack()
    if len(s)==0: print('%-8s 无'%('%.0f%%'%(TH*100))); continue
    print('%-8s%10d%11.3f%%%8.1f%%%10.1f%12.1f%%'%('%.0f%%'%(TH*100),len(s),s.mean()*100,(s>0).mean()*100,
        len(s)/(len(dates)/TD), s.sum()*100/len(s)*min(len(s)/(len(dates)/TD),50)))
print()
print('§L3b 折溢价择时（剔除封闭/定开；月度调仓）')
mstart=set(pd.Series(dates,index=dates).groupby([dates.year,dates.month]).first().values)
def bt(N_top,maxprem,cost=0.0003):
    rets=[]; w={}
    for i,d in enumerate(dates):
        if i==0: rets.append(0.0); continue
        if d in mstart:
            e=liq.iloc[i-1]&listed.iloc[i-1]; p=premk.iloc[i-1]
            cand=p[e&(p<=maxprem)].dropna(); sel=list(cand.nsmallest(N_top).index)
            w={c:1.0/len(sel) for c in sel} if sel else {}
        r=sum(wt*float(prk.iloc[i].get(c,0.0)) for c,wt in w.items()) if w else 0.0
        rets.append(r-(2*cost if (d in mstart and w) else 0.0))
    return np.array(rets)
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/len(r))-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    return ann*100,(r.mean()/sd*np.sqrt(TD) if sd>0 else 0.0),dd*100,(ann/abs(dd) if dd<0 else np.nan)
print('%-24s%8s%7s%8s%8s'%('配置','年化','夏普','回撤','Calmar'))
best=None
for N_top in (3,5,10):
    for mp in (0.0,-0.01,-0.02):
        r=bt(N_top,mp); a,s,d,c=met(r)
        print('%-24s%8.2f%7.3f%8.2f%8.3f'%('top%d 溢价率<=%.0f%%'%(N_top,mp*100),a,s,d,c))
        if c==c and (best is None or c>best[0]): best=(c,N_top,mp,r)
print('  最优 Calmar %.3f (top%d mp%.2f)'%best[:3])
r_all=pd.Series(best[3],index=dates); r_all.to_frame('r').to_parquet('data/stock/_lof_prem_ret.parquet')
R=pd.read_parquet('data/stock/_r5o_legs.parquet'); idx=R.index
r_lof=r_all.reindex(idx).fillna(0.0)
def leg(f,c):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=0.25,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx).fillna(0.0)
x=pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et=pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date']=pd.to_datetime(et['date'])
cd=pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date']=pd.to_datetime(cd['date'])
R['gold']=leg(et,'sh518880'); R['b5']=leg(et,'sh511010'); R['nq']=leg(x,'sh513100')
R['soy']=leg(cd,'sz159985'); R['dlv']=leg(cd,'sh512890'); R['sb']=leg(cd,'sh511360')
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def full(r):
    r=np.asarray(r); nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
    sd=r.std(ddof=1); dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,sh=r.mean()/sd*np.sqrt(TD),vol=sd*np.sqrt(TD)*100,dd=dd*100,
                cal=ann/abs(dd),worst=y.min()*100,pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
print()
print('§L4 相关性: '+' '.join('%s=%+.3f'%(k,np.corrcoef(R[k].values,r_lof.values)[0,1]) for k in ('eq','cmd','gold','nq','dlv','soy')))
m=full(r_lof.values)
print('  LOF 腿: 年化%.2f 夏普%.3f 波动%.2f 回撤%.2f Calmar%.3f 最差年%.2f 正年%d 半区%.2f'%(
    m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['worst'],m['pos'],m['half']))
print('  逐年: '+' '.join('%d:%6.1f%%'%(k,(np.prod(1+r_lof.values[yrs==k])-1)*100) for k in uks))
sys.path.insert(0,'artifacts/alphaagent/stacking')
from ens9_income import ipo_pp,div_pp
CAP=50000.0; B0=dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10)
R['lof']=r_lof.values
def show(tag,w):
    tot=sum(w.values()); r=sum(v*R[k].values for k,v in w.items() if k in R)+(1-tot)*R['sb'].values
    pp=ipo_pp(CAP,w.get('eq',0.0),'main')+div_pp(w.get('eq',0.0)); r=r+(1+pp/100)**(1/TD)-1
    mm=full(r); print('%-24s%7.2f%7.3f%7.2f%8.2f%8.3f%8.3f%8.2f%6.2f'%(
        tag,mm['ann'],mm['sh'],mm['vol'],mm['dd'],mm['cal'],mm['vol']/abs(mm['dd']),mm['worst'],mm['half']))
print()
print('%-24s%7s%7s%7s%8s%8s%8s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
show('B0 基线',B0)
for wt in (0.05,0.10,0.15):
    w={k:v*(1-wt) for k,v in B0.items()}; w['lof']=wt; show('B0 + lof %.2f'%wt,w)
