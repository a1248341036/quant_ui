# -*- coding: utf-8 -*-
"""§AI A股风格族等权篮子：找 2024 年的反向腿（判据#41：先看篮子）"""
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
sty=pd.read_parquet('data/etf/_style_legs.parquet'); sty['date']=pd.to_datetime(sty['date'])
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
# 按族分组（用名称关键词）
GRP=[('红利',['红利']),('低波',['低波','低波动']),('价值',['价值']),('质量/基本面',['质量','基本面']),
     ('央企国企',['央企','国企','中特估','国资']),('银行',['银行']),('大盘宽基',['上证50','沪深300','A50','中证A']),
     ('中小盘宽基',['中证500','中证1000','中证2000','创业板']),('港股',['恒生','港股','H股']),
     ('消费医药',['消费','医药','白酒','医疗']),('周期资源',['煤炭','有色','钢铁','电力','石油','能源']),
     ('金融非银',['证券','保险','非银']),('科技芯片',['芯片','科技','半导体','科创','人工智能','通信'])]
def basket(mask_names):
    codes=[c for c,n in zip(sty['code'].unique(),[sty[sty['code']==c]['name'].iloc[0] for c in sty['code'].unique()])
           if any(k in str(n) for k in mask_names)]
    if not codes: return None,[]
    sub=sty[sty['code'].isin(codes)]
    piv=sub.pivot_table(index='date',columns='code',values='close').sort_index()
    rr=piv.pct_change(); rr=rr.where(rr.abs()<=0.25,0.0)
    # 只在当日有数据的腿上等权（避免"面世即全仓"前视）
    w=rr.notna().astype(float); w=w.div(w.sum(axis=1),axis=0)
    br=(rr.fillna(0)*w).sum(axis=1)
    return br.reindex(idx).fillna(0.0), codes
def stats(r,name):
    nav=np.cumprod(1+r); nn=len(r)
    ann=nav[-1]**(TD/nn)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(name=name,ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),
                worst=y.min()*100,pos=int((y>0).sum()),y=y)
req=leg= L['eq']
base_r=M@B20+inc1(B20[0])+B20@S_full
def mk(w): return M@w+inc1(w[0])+w@S_full
print('§AI1 各族等权篮子（重采样到统一日历，只算有数据的腿）')
print('%-12s%5s%9s%9s%8s%8s%8s%8s%8s%8s'%('族','只数','年化','回撤','夏普','2021','2022','2023','2024','corr(eq)'))
cands={}
for nm,kws in GRP:
    br,codes=basket(kws)
    if br is None or len(codes)<3: continue
    s=stats(br,nm); c=float(np.corrcoef(br.values,L['eq'].values)[0,1])
    cands[nm]=br
    print('%-12s%5d%9.2f%9.2f%8.3f%8.1f%8.1f%8.1f%8.1f%9.3f'%(nm,len(codes),s['ann'],s['dd'],s['sh'],
        s['y'][1]*100,s['y'][2]*100,s['y'][3]*100,s['y'][4]*100,c))
print()
bs=stats(base_r,'B20')
y24b=bs['y'][4]*100
print('§AI2 把 B20 的 10%% 权重按比例让给该篮子：Δ年化 / ΔDD / 2024年收益 / 2024年内DD')
print('%-12s%9s%9s%9s%9s%9s'%('族','Δ年化','新DD','ΔDD','2024收益','2024DD'))
print('%-12s%9s%9s%9.2f%9.2f%9.2f'%('（基准B20）','—',bs['dd'],y24b,
    (np.cumprod(1+base_r[yrs==2024])/np.maximum.accumulate(np.cumprod(1+base_r[yrs==2024]))-1).min()*100))
for nm,br in cands.items():
    w=B20*0.90
    r=M@w+inc1(w[0])+w@S_full+0.10*br.values
    s=stats(r,nm); r24=r[yrs==2024]; nv=np.cumprod(1+r24)
    d24=(nv/np.maximum.accumulate(nv)-1).min()*100
    print('%-12s%9.2f%9.2f%9.2f%9.2f%9.2f'%(nm,s['ann']-bs['ann'],s['dd'],s['dd']-bs['dd'],s['y'][4]*100,d24))
print()
print('§AI3 若某族有效，把它作为第 7 腿重搜（DD<=20, 半区<=6）')
