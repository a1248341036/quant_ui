# -*- coding: utf-8 -*-
"""第 5w 轮：扩腿族（能源/贵金属/化工/更多海外宽基），随机权重搜索抬 `波动/回撤`。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import ipo_pp, div_pp
TD = 252.0; CAP = 50000.0
rng = np.random.default_rng(20261203)

R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x   = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date'] = pd.to_datetime(x['date'])
et  = pd.read_parquet('data/etf/_bond_gold_sina.parquet');  et['date'] = pd.to_datetime(et['date'])
cd  = pd.read_parquet('data/etf/_leg_cand_sina.parquet');   cd['date'] = pd.to_datetime(cd['date'])
c5  = pd.read_parquet('data/etf/_leg_cand5w.parquet');      c5['date'] = pd.to_datetime(c5['date'])
dates = R.index
def leg(f, c, split=0.25):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float); r = s.pct_change()
    r = r.where(r.abs() <= split, 0.0)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold'] = leg(et,'sh518880'); R['b5'] = leg(et,'sh511010'); R['bond'] = leg(et,'sh511260')
R['nq'] = leg(x,'sh513100');    R['soy'] = leg(cd,'sz159985')
R['dlv'] = leg(cd,'sh512890');  R['sb'] = leg(cd,'sh511360')
NEW = {'oil':'sz162411','chem':'sz159981','mtl':'sz159980','dax':'sh513030',
       'nky':'sh513520','ind':'sz164824','hsi':'sz159920','kw':'sh513050','gz':'sh511020'}
for k,c in NEW.items(): R[k] = leg(c5,c)

yrs = dates.year.to_numpy(); uks = np.unique(yrs); n = len(dates)
def met(r):
    nav = np.cumprod(1+r); ann = nav[-1]**(TD/n)-1; sd = r.std(ddof=1)
    dd = (nav/np.maximum.accumulate(nav)-1).min()
    y = np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)

HDR='%-6s%8s%7s%7s%8s%8s%8s%8s%6s'%('腿','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','正年')
print('='*82); print('§W1 新腿单腿画像（2020-11-25~2026-11-24，拆分置0）'); print(HDR)
for k in ['oil','chem','mtl','dax','nky','ind','hsi','kw','gz']:
    m = met(R[k].values)
    print('%-6s%8.2f%7.3f%7.2f%8.2f%8.3f%8.3f%8.2f%6d'%(k,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['ratio'],m['worst'],m['pos']))
print()
print('§W2 与核心腿相关性')
print('%-6s%7s%7s%7s%7s%7s%7s'%('腿','eq','cmd','nq','dlv','soy','gold'))
for k in ['oil','chem','mtl','dax','nky','ind','hsi','kw','gz']:
    print('%-6s'%k + ''.join('%7.3f'%np.corrcoef(R[k],R[o])[0,1] for o in ['eq','cmd','nq','dlv','soy','gold']))

# ---------- 随机权重搜索 ----------
BASE = dict(eq=0.20, cmd=0.15, gold=0.05, b5=0.05, nq=0.30, dlv=0.15, soy=0.10)
def compose(w):
    tot = sum(w.values())
    r = sum(v*R[k].values for k,v in w.items()) + (1.0-tot)*R['sb'].values
    return r
def show(tag, w):
    m = met(compose(w))
    print('%-52s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(tag,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['ratio'],m['worst'],m['half']))
print(); print('='*118); print('§W3 在 5v 定稿上逐腿加入（其余等比缩放）'); print('%-52s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
show('5v 定稿 B0', BASE)
best = []
for k in ['oil','chem','mtl','dax','nky','ind','hsi','kw','gz']:
    for wt in (0.05,0.10,0.15):
        w = {kk: vv*(1-wt) for kk,vv in BASE.items()}; w[k] = wt
        show('B0 + %s %.2f'%(k,wt), w)

LEGS = ['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','chem','mtl','dax','nky','ind','hsi','kw','gz']
M = np.column_stack([R[k].values for k in LEGS] + [R['sb'].values])
KEYS = LEGS + ['sb']
CAPS = dict(eq=0.45, cmd=0.20)
print(); print('='*118); print('§W4 随机权重搜索 200000 组（eq<=0.45, cmd<=0.20，含 sb 余量）')
res = []
B = 4000; total = 0
while total < 200000:
    W = rng.dirichlet(np.ones(len(KEYS)), size=B)
    ok = (W[:,KEYS.index('eq')] <= CAPS['eq']) & (W[:,KEYS.index('cmd')] <= CAPS['cmd'])
    W = W[ok]
    if len(W) == 0: continue
    total += len(W)
    Rm = M @ W.T                      # (n, k)
    nav = np.cumprod(1+Rm, axis=0)
    ann = nav[-1]**(TD/n)-1
    sd = Rm.std(axis=0, ddof=1)
    dd = (nav/np.maximum.accumulate(nav,axis=0)-1).min(axis=0)
    half = []
    m1 = np.prod(1+Rm[yrs<=uks[3]], axis=0)-1; m2 = np.prod(1+Rm[yrs>uks[3]],axis=0)-1
    half = np.abs(m1-m2)*100
    pos = np.zeros(len(W), int); worst = np.full(len(W), 9.9)
    for k in uks:
        yk = np.prod(1+Rm[yrs==k],axis=0)-1
        pos += (yk>0); worst = np.minimum(worst, yk*100)
    for i in range(len(W)):
        res.append((ann[i]*100, Rm[:,i].mean()/sd[i]*np.sqrt(TD), sd[i]*np.sqrt(TD)*100, dd[i]*100,
                    ann[i]/abs(dd[i]) if dd[i]<0 else 0.0, (sd[i]*np.sqrt(TD)*100)/abs(dd[i]*100),
                    worst[i], pos[i], half[i], W[i]))
print('total', total)
G = pd.DataFrame(res, columns=['ann','sh','vol','dd','cal','ratio','worst','pos','half','w'])
G.to_parquet('data/stock/_r5w_rand.parquet')
def wl(w):
    return ' '.join('%s%.2f'%(KEYS[i], w[i]) for i in range(len(KEYS)) if w[i] >= 0.02)
A = G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)]
for nm, S in (('7/7+最差年>=0+半区<=30', A), ('再加 回撤<=20', A[A['dd']>=-20]), ('再加 回撤<=12', A[A['dd']>=-12])):
    print('-- %s：%d 组'%(nm, len(S)))
    print('%-58s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
    for _, r in S.nlargest(5,'cal').iterrows():
        print('%-58s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(wl(r['w'])[:58],r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
    print('  -- 同集合 按年化前 3 --')
    for _, r in S.nlargest(3,'ann').iterrows():
        print('%-58s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f'%(wl(r['w'])[:58],r['ann'],r['sh'],r['vol'],r['dd'],r['cal'],r['ratio'],r['worst'],r['half']))
print('-- 年化>=40 且 回撤<=20：%d / %d'%(((G['ann']>=40)&(G['dd']>=-20)).sum(), len(G)))
print('done')
