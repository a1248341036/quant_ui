# -*- coding: utf-8 -*-
"""§AP 通道级多腿：每个预测通道独做一条 top10 等权月频腿，在组合层分散
   （判据#5：非重叠崩塌的混合有效；分数层融合会抹掉时点差异）"""
import pandas as pd, numpy as np, warnings, sys
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()))
from alphaagent.data.adapters.cnequity import load_panel_from_cne
TD=252.0
CH=['ens9','long6y','long6y_bag','long6y_blend','long6y_nost','long6y_tm17','long6y_tm19',
    'long6y_v2','long6y_v2b','long6y_v2bag','long6y_v2ens','long20_6y','long20',
    'esblend','essplit','esuni','tm12','bag1','bag5','bag5ns']
CH=[c for c in CH if Path('data/stock/pred_%s.parquet'%c).exists()]
print('通道 %d: %s'%(len(CH),CH), flush=True)
P=load_panel_from_cne(start='2019-10-01',end='2026-11-24',include_fundamentals=True,
                      keep_columns=('close','amount'))
P=P.reset_index()
P['code']=P['instrument'].astype(str).str.split('.').str[0]
sub=P[['datetime','code','close','is_trade','not_st']].copy()
CP=sub.pivot_table(index='datetime',columns='code',values='close').sort_index()
TR=sub.pivot_table(index='datetime',columns='code',values='is_trade').sort_index().fillna(0)
NS=sub.pivot_table(index='datetime',columns='code',values='not_st').sort_index().fillna(0)
del P,sub
CP=CP.loc[:,CP.notna().sum()>300]
TR=TR.reindex(columns=CP.columns).fillna(0); NS=NS.reindex(columns=CP.columns).fillna(0)
RET=CP.pct_change(fill_method=None); RET=RET.where(RET.abs()<=0.25,0.0)
idx=CP.index
print('价格矩阵 %s  %s~%s'%(CP.shape,idx[0].date(),idx[-1].date()), flush=True)
first=pd.Series(idx,index=idx).groupby([idx.year,idx.month]).first()
RB=[d for d in sorted(first.values)]
print('调仓 %d 次'%len(RB), flush=True)
TOPN=10
def chan_r(name):
    d=pd.read_parquet('data/stock/pred_%s.parquet'%name)[['date','code','score']]
    d['date']=pd.to_datetime(d['date']); d['code']=d['code'].astype(str).str.split('.').str[0]
    S=d.pivot_table(index='date',columns='code',values='score').reindex(columns=CP.columns)
    out=[]
    for k,rb in enumerate(RB):
        if rb not in S.index: continue
        ok=(TR.loc[rb]>0)&(NS.loc[rb]>0)
        sc=S.loc[rb].where(ok).dropna()
        if len(sc)<TOPN*3: continue
        pk=sc.nlargest(TOPN).index
        nxt=RB[k+1] if k+1<len(RB) else idx[-1]
        seg=RET.loc[(RET.index>rb)&(RET.index<=nxt),pk].fillna(0.0)
        out.append(seg.mean(axis=1))
    r=pd.concat(out).sort_index() if out else pd.Series(0.0,index=idx)
    return r.reindex(idx).fillna(0.0)
def st(r):
    nav=(1+r).cumprod(); n=len(r); y=r.index.year
    ann=(nav.iloc[-1]**(TD/n)-1)*100; dd=(nav/nav.cummax()-1).min()*100
    yy=pd.Series({k:float((1+r[y==k]).prod()-1) for k in np.unique(y)})
    uk=np.unique(y); mid=len(uk)//2
    return dict(ann=ann,dd=dd,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),worst=yy.min()*100,
                pos=int((yy>0).sum()),half=abs(float((1+r[y<=uk[mid]]).prod()-1)-float((1+r[y>uk[mid]]).prod()-1))*100,yr=yy)
R={}
for c in CH:
    try: R[c]=chan_r(c)
    except Exception as e: print('  跳过',c,repr(e)[:60], flush=True)
print()
print('§AP1 各通道单独 top10 等权月频（未扣成本；同口径横向可比，绝对值≠引擎）')
print('%-16s%9s%9s%8s%9s%6s%8s%10s'%('通道','年化','回撤','夏普','最差年','正年','半区','corr(ens9)'))
base=R['ens9']
for c in CH:
    if c not in R: continue
    m=st(R[c]); cr=1.0 if c=='ens9' else R[c].corr(base)
    print('%-16s%9.2f%9.2f%8.3f%9.2f%4d/7%8.2f%10.3f'%(c,m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half'],cr))
D=pd.DataFrame(R); D.to_parquet('data/stock/_chan_legs.parquet')
print()
print('§AP2 组合层分散：N 条腿等权（这里只测等权，不搜索，避免过拟合）')
def comb(names):
    r=D[names].mean(axis=1); return st(r)
print('%-34s%9s%9s%8s%9s%6s%8s'%('配置','年化','回撤','夏普','最差年','正年','半区'))
m=st(base); print('%-34s%9.2f%9.2f%8.3f%9.2f%4d/7%8.2f'%('ens9 单通道',m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half']))
for lab,names in (
   ('全部 20 通道等权',list(D.columns)),
   ('含 v2 族 11 个',[c for c in D.columns if 'v2' in c or c in ('ens9','long6y')]),
   ('ens9+long6y',['ens9','long6y']),
   ('ens9+v2ens',['ens9','long6y_v2ens']),
   ('ens9+long20_6y',['ens9','long20_6y']),
   ('ens9+bag5',['ens9','bag5']),
   ('3 通道 ens9/v2ens/long6y',['ens9','long6y_v2ens','long6y']),
   ('4 通道 +long20_6y',['ens9','long6y_v2ens','long6y','long20_6y']),
   ('6 通道',['ens9','long6y_v2ens','long6y','long20_6y','bag5','esuni']),
   ):
    names=[c for c in names if c in D.columns]
    if len(names)<2: continue
    m=comb(names)
    print('%-34s%9.2f%9.2f%8.3f%9.2f%4d/7%8.2f'%(lab+' [%d]'%len(names),m['ann'],m['dd'],m['sh'],m['worst'],m['pos'],m['half']))
print()
print('§AP3 回撤时点是否错开（判据#5 的真正检验）')
navb=(1+base).cumprod(); bdd=navb/navb.cummax()-1; w=bdd.idxmin(); i=list(base.index).index(w)
print('  ens9 最深回撤点 %s (%.2f%%)，考察前后 40 日'%(w.date(),bdd.min()*100))
print('%-16s%13s%13s'%('通道','回撤前40日%','回撤后40日%'))
for c in CH:
    if c not in R: continue
    pre=float((1+R[c].iloc[max(0,i-40):i+1]).prod()-1)*100
    post=float((1+R[c].iloc[i:i+41]).prod()-1)*100
    print('%-16s%13.2f%13.2f'%(c,pre,post))
