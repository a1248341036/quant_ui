# -*- coding: utf-8 -*-
"""第 5w 补5：诚实前瞻口径（油气 5%/年、nq 6%/年）下的最省杠杆配置。
两段式：先用近似排序（年化减去油气超额），再对 top400 精确重算。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import ipo_pp, div_pp
TD=252.0; CAP=50000.0; F=2.30
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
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
M=np.column_stack([L[k].values for k in LEGS])
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]
GW=np.arange(0,0.5001,0.0025)
GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc_vec(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
# 每条腿的历史算术均值（日）
MU=M.mean(axis=0)
def adjust(W, oilfwd, nqfwd):
    """把油气族与 nq 的日超额收益替换为前瞻水平"""
    D=W.copy()
    of = np.zeros(len(W))
    for j in OILS: of=of+W[:,j]
    adj = of*(oilfwd/TD - MU[OILS[0]]) if False else of*0
    shift = of*((oilfwd/TD) - np.mean([MU[j] for j in OILS])) if oilfwd is not None else of*0
    sq = W[:,LEGS.index('nq')]*((nqfwd/TD)-MU[LEGS.index('nq')]) if nqfwd is not None else 0
    return shift+sq
G=pd.read_parquet('data/stock/_r5w2_rand.parquet')
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)].reset_index(drop=True)
print('候选', len(A))
for name, of, nf in (('§K1 油气5% nq历史', 0.05, None), ('§K2 油气5% nq6%', 0.05, 0.06), ('§K3 油气0% nq历史', 0.0, None)):
    shift = adjust(np.vstack(A['w'].values), of, nf)
    approx = A['ann'].values + shift*TD*100
    sc = pd.DataFrame({'idx':A.index, 'approx':approx, 'dd':A['dd'].values, 'half':A['half'].values})
    sc['acrit']=(sc['approx']-F)/sc['dd'].abs()
    sc=sc.sort_values('acrit',ascending=False).head(400)
    res=[]
    for _,row in sc.iterrows():
        W=A.loc[row['idx'],'w']
        r=M@W + inc_vec(np.array([W[LEGS.index('eq')]]))[0]
        r=r+adjust(np.array([W]), of, nf)[0]
        nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1
        dd=(nav/np.maximum.accumulate(nav)-1).min()
        y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
        half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100
        res.append((ann*100, dd*100, (ann*100-F)/abs(dd*100), y.min()*100, int((y>0).sum()), half, W))
    D=pd.DataFrame(res,columns=['ann','dd','crit','worst','pos','half','w'])
    D=D[(D['pos']>=7)&(D['worst']>=0)&(D['half']<=30)]
    D['k']=(40.0-F)/(D['ann']-F); D['ddk']=D['dd'].abs()*D['k']
    D=D[D['crit']>=1.885].sort_values('ann',ascending=False)
    print(); print('%s：crit>=1.885 的 %d 组'%(name,len(D)))
    print('%-62s%7s%7s%7s%8s%8s%8s'%('配置','年化','回撤','crit','所需k','k后回撤','半区'))
    for _,r in D.head(6).iterrows():
        w=r['w']; lab=' '.join('%s%.2f'%(LEGS[j],w[j]) for j in range(len(LEGS)) if w[j]>=0.02)
        print('%-62s%7.2f%7.2f%7.3f%8.3f%8.2f%8.2f'%(lab[:62],r['ann'],r['dd'],r['crit'],r['k'],r['ddk'],r['half']))
    if len(D)==0: print('  （无）')
