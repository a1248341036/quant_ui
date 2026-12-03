# -*- coding: utf-8 -*-
"""§AK 决定性检验：把 13 个风格族篮子加进腿集，重跑前沿——能否整体外推？"""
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
GRP=[('s_hongli',['红利']),('s_dibo',['低波','低波动']),('s_jiazhi',['价值']),('s_yangqi',['央企','国企','中特估','国资']),
     ('s_yinhang',['银行']),('s_dapan',['上证50','沪深300','A50','中证A']),('s_xiaopan',['中证500','中证1000','中证2000','创业板']),
     ('s_hk',['恒生','港股','H股']),('s_keji',['芯片','科技','半导体','科创']),('s_jinrong',['证券','保险','非银']),
     ('s_xiaofei',['消费','医药','白酒','医疗']),('s_zhouqi',['煤炭','有色','钢铁','电力','石油','能源']),
     ('s_zhiliang',['质量','基本面'])]
name_of={c:sty[sty['code']==c]['name'].iloc[0] for c in sty['code'].unique()}
def basket(kws):
    codes=[c for c,nm in name_of.items() if any(k in str(nm) for k in kws)]
    if len(codes)<3: return None
    sub=sty[sty['code'].isin(codes)]
    piv=sub.pivot_table(index='date',columns='code',values='close').sort_index()
    rr=piv.pct_change(fill_method=None); rr=rr.where(rr.abs()<=0.25,0.0)
    w=rr.notna().astype(float); w=w.div(w.sum(axis=1),axis=0)
    return (rr.fillna(0)*w).sum(axis=1).reindex(idx).fillna(0.0)
EXT=[]
for nm,kws in GRP:
    br=basket(kws)
    if br is None: print('跳过',nm); continue
    L[nm]=br; EXT.append(nm)
LEGS=BASE+EXT; NL=len(LEGS)
M=np.column_stack([L[k].values for k in LEGS]); MU=M.mean(axis=0)
OILS=[j for j,k in enumerate(LEGS) if k.startswith('oil')]; OILMU=float(np.mean([MU[j] for j in OILS]))
S=np.zeros(NL); S[OILS]=0.05/TD-OILMU
S[LEGS.index('nq')]=0.06/TD-MU[LEGS.index('nq')]; S[LEGS.index('gold')]=0.03/TD-MU[LEGS.index('gold')]
GW=np.arange(0,0.5001,0.0025); GI=np.array([(1+(ipo_pp(CAP,g,'main')+div_pp(g))/100)**(1/TD)-1 for g in GW])
def inc1(e): return GI[np.clip(np.searchsorted(GW,e),0,len(GW)-1)]
yrs=idx.year.to_numpy(); uks=np.unique(yrs); n=len(idx)
def r_of(w): return M@w+inc1(w[0])+w@S
def met(w):
    r=r_of(w); nav=np.cumprod(1+r)
    if not np.isfinite(nav[-1]) or nav[-1]<=0: return None
    ann=nav[-1]**(TD/n)-1; dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100,dd=dd*100,sh=r.mean()/r.std(ddof=1)*np.sqrt(TD),worst=y.min()*100,
                pos=int((y>0).sum()),half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def pad(w16):
    w=np.zeros(NL); w[:16]=w16[:16]; return w
def climb(seeds,cap):
    def ok(w):
        m=met(w)
        return None if (m is None or abs(m['dd'])>cap or m['worst']<=0) else m
    best=None; bw=None
    for s in seeds:
        s=np.asarray(s,float); s=s/s.sum(); m=ok(s)
        if m and (best is None or m['ann']>best['ann']): best=m; bw=s.copy()
    if best is None: return None,None
    for step in (0.025,0.010,0.005):
        imp=True; rd_=0
        while imp and rd_<60:
            imp=False; rd_+=1
            for i in range(NL):
                if bw[i]<step-1e-12: continue
                for j in range(NL):
                    if i==j: continue
                    w=bw.copy(); w[i]-=step; w[j]+=step; m=ok(w)
                    if m and m['ann']>best['ann']+1e-9: best=m; bw=w; imp=True
    return best,bw
OLD={10:17.50,12:18.94,14:20.06,16:21.21,18:24.63,20:26.52}
B20=pad(np.load('data/stock/_final_B20.npy'))
WA=pad(np.array([0.20,0.15,0.05,0.05,0.30,0.15,0.10,0,0,0,0,0,0,0,0,0]))
w20=pad(np.array([0.40,0.10,0,0,0,0.20,0.12,0,0,0,0,0,0,0.16,0,0]))
rng=np.random.default_rng(7)
rand=[rng.dirichlet(np.ones(NL)*0.4) for _ in range(350)]
print('§AK 加入 13 个风格族篮子后重跑前沿（%d 腿）'%NL)
print('%8s%10s%10s%9s%9s%5s%8s'%('DD上限','旧前沿','新前沿','Δ年化','实际DD','正年','半区'))
prev=None
for cap in (10,12,14,16,18,20):
    seeds=[B20,WA,w20]+rand+([] if prev is None else [prev])
    m,w=climb(seeds,float(cap))
    if m is None: print('%8.0f%10.2f       无解'%(cap,OLD[cap])); continue
    prev=w
    ext=sum(w[16:])
    print('%8.0f%10.2f%10.2f%+9.2f%9.2f%3d/7%8.2f   %s'%(cap,OLD[cap],m['ann'],m['ann']-OLD[cap],m['dd'],m['pos'],m['half'],
        ('风格腿合计%.3f'%ext) if ext>0.004 else '风格腿权重≈0'))
    top=sorted([(v,k) for v,k in zip(w,LEGS) if v>=0.004],reverse=True)[:8]
    print('        '+''.join('%s%.2f '%(k,v) for v,k in top))
