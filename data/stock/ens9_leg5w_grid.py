# -*- coding: utf-8 -*-
"""第 5w 轮补：新腿 ind/oil/gz 在 5v 定稿与高收益前沿上的定向网格。"""
import pandas as pd, numpy as np
TD = 252.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x  = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date']=pd.to_datetime(cd['date'])
c5 = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date']=pd.to_datetime(c5['date'])
dates = R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index()
    s=s[~s.index.duplicated()].astype(float); r=s.pct_change()
    r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold']=leg(et,'sh518880'); R['b5']=leg(et,'sh511010'); R['bond']=leg(et,'sh511260')
R['nq']=leg(x,'sh513100'); R['soy']=leg(cd,'sz159985'); R['dlv']=leg(cd,'sh512890')
R['sb']=leg(cd,'sh511360'); R['oil']=leg(c5,'sz162411'); R['ind']=leg(c5,'sz164824')
R['gz']=leg(c5,'sh511020')
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates)
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
BASES = {
 'B0 5v定稿':        dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10),
 'H0 高收益前沿':     dict(eq=0.40,gold=0.20,nq=0.30,soy=0.10),
 'H1 均衡':          dict(eq=0.30,cmd=0.10,gold=0.10,b5=0.05,nq=0.25,dlv=0.10,soy=0.10),
}
def compose(w):
    tot=sum(w.values())
    return sum(v*R[k].values for k,v in w.items())+(1.0-tot)*R['sb'].values
HDR='%-62s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区')
msgs=[]
out=[]
for bn, B in BASES.items():
    for wi in [0,.05,.10,.15,.20,.25]:
        for wo in [0,.05,.10,.15,.20]:
            for wg in [0,.05,.10,.15]:
                extra = wi+wo+wg
                if extra>=0.6: continue
                w={k:v*(1-extra) for k,v in B.items()}
                if wi: w['ind']=wi
                if wo: w['oil']=wo
                if wg: w['gz']=wg
                m=met(compose(w)); m.update(dict(base=bn,ind=wi,oil=wo,gz=wg)); out.append(m)
G=pd.DataFrame(out)
G.to_parquet('data/stock/_r5w_grid.parquet')
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)]
for nm,S in (('7/7+最差年>=0+半区<=30',A),('再加 回撤<=20',A[A['dd']>=-20]),('再加 回撤<=12',A[A['dd']>=-12])):
    print(); print('-- %s：%d 组，按 Calmar 前 6 --'%(nm,len(S))); print(HDR)
    for _,r in S.nlargest(6,'cal').iterrows():
        print('%-62s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(
            '%s ind%.2f oil%.2f gz%.2f'%(r['base'],r['ind'],r['oil'],r['gz']),
            r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
    print('  -- 同集合 按年化前 4 --')
    for _,r in S.nlargest(4,'ann').iterrows():
        print('%-62s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(
            '%s ind%.2f oil%.2f gz%.2f'%(r['base'],r['ind'],r['oil'],r['gz']),
            r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
print(); print('-- 年化>=40 且 回撤<=20：%d / %d'%(((G['ann']>=40)&(G['dd']>=-20)).sum(),len(G)))
print('-- 全局 max 年化(不限回撤)：'); 
for _,r in G.nlargest(3,'ann').iterrows():
    print('%-62s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(
        '%s ind%.2f oil%.2f gz%.2f'%(r['base'],r['ind'],r['oil'],r['gz']),
        r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
