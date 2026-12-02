# -*- coding: utf-8 -*-
"""第 5t 轮：纠正份额拆分处理（clip 留假跌 -> 置 0），并重跑关键口径。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'artifacts' / 'alphaagent' / 'stacking'))
from ens9_income import CASH_YR, ipo_pp, div_pp
TD = 252.0; CAP = 50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date'] = pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date'] = pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date'] = pd.to_datetime(cd['date'])
dates = R.index
def leg(f, c, split=None):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float)
    r = s.pct_change()
    if split is None: split = 0.25
    n0 = int((r.abs() > split).sum())
    r = r.where(r.abs() <= split, 0.0)          # 拆分日收益置 0（真复权）
    px = (1 + r.fillna(0)).cumprod()
    return px.pct_change(fill_method=None).reindex(dates).fillna(0.0), n0
def legc(f, c, cap=0.21):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float); r = s.pct_change()
    c0 = int((r.abs() > cap).sum()); r = r.clip(-cap, cap)
    px = (1 + r.fillna(0)).cumprod()
    return px.pct_change(fill_method=None).reindex(dates).fillna(0.0), c0
print('== 拆分日计数（|r|>25% 的次数）与两种处理差异')
for src, c, nm in ((x,'sh513100','nq'),(x,'sh513500','spx'),(cd,'sh512890','dlv'),
                   (x,'sh513030','dax'),(x,'sh513520','nky'),(et,'sh518880','gold'),
                   (et,'sh511010','bond5'),(et,'sh511260','bond')):
    a, n = leg(src, c); b, m = legc(src, c)
    ra = np.prod(1+a.values)**(TD/len(a))-1; rb = np.prod(1+b.values)**(TD/len(b))-1
    print('%-6s splitdays=%d clipdays=%d  年化: 置0 %6.2f%%   clip21 %6.2f%%  差 %+5.2fpp' % (nm, n, m, ra*100, rb*100, (ra-rb)*100))
R['gold'], _ = leg(et, 'sh518880'); R['bond'], _ = leg(et, 'sh511260')
R['bond5'], _ = leg(et, 'sh511010'); R['nq'], _ = leg(x, 'sh513100')
R['soy'], _ = leg(cd, 'sz159985'); R['dlv'], _ = leg(cd, 'sh512890')
R['sb'], _ = leg(cd, 'sh511360')
R['nq_clip'], _ = legc(x, 'sh513100')
r_cash = (1 + CASH_YR) ** (1 / TD) - 1
yrs = dates.year.to_numpy(); uks = np.unique(yrs); n = len(dates); mu = R['nq'].mean()
def met(r):
    nav = np.cumprod(1 + r); ann = nav[-1] ** (TD / n) - 1; sd = r.std(ddof=1)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    y = np.array([np.prod(1 + r[yrs == k]) - 1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=sd/np.sqrt(TD)/abs(dd), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc_of(eqw):
    return (1 + (ipo_pp(CAP, eqw, 'main') + div_pp(eqw))/100)**(1/TD) - 1
print()
print('== 腿画像（拆分置 0 修正后）')
print('%-8s%8s%7s%7s%8s%8s%8s%8s' % ('腿','年化','夏普','波动','回撤','Calmar','波动/DD','最差年'))
for k in ('eq','cmd','gold','bond','bond5','nq','soy','dlv','sb'):
    m = met(R[k].values)
    print('%-8s%8.2f%7.3f%7.2f%8.2f%8.3f%8.3f%8.2f %d/7' % (k, m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['ratio'], m['worst'], m['pos']))
print()
print('== 关键配置复核（修正后）')
print('%-40s%7s%7s%7s%8s%8s%7s%8s%6s' % ('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
def show(tag, w, fwd=None, cashleg='sb', cbi=False, retall=False):
    tot = sum(w.values()); rest = max(1.0-tot, 0.0)
    rr = sum(v*R[k].values for k, v in w.items()) + rest*R[cashleg].values
    if fwd is not None: rr = rr + w.get('nq',0.0)*((fwd/TD)-mu)
    rr = rr + (inc_of(w.get('eq',0.0)) if cbi else 0.0)
    m = met(rr)
    print('%-40s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f %d/7' % (tag, m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['ratio'], m['worst'], m['half'], m['pos']))
    return m
BASE = {'eq':0.20,'cmd':0.20,'gold':0.15,'bond5':0.25,'nq':0.20}
show('5q B1 (窗口, 无转债打新)', BASE, cbi=False)
show('5q B1 + 转债打新', BASE, cbi=True)
D = {'eq':0.20,'cmd':0.20,'gold':0.15,'bond5':0.00,'nq':0.20,'dlv':0.15,'soy':0.10}
show('5s 稳健最优 (窗口)', D, cbi=False)
show('5s 稳健最优 (窗口, +转债打新)', D, cbi=True)
show('5s 稳健最优 (nq6%)', D, fwd=0.06, cbi=False)
E = {'eq':0.20,'cmd':0.10,'gold':0.15,'bond5':0.10,'nq':0.20,'dlv':0.15,'soy':0.10}
show('5s F2最优 (nq6%)', E, fwd=0.06, cbi=False)
F = {'eq':0.20,'cmd':0.20,'gold':0.25,'bond5':0.00,'nq':0.10,'dlv':0.15,'soy':0.10}
show('5s 半区最优 (nq6%)', F, fwd=0.06, cbi=False)
print()
print('== 高低年化档（窗口, 无转债打新）')
G1 = {'eq':0.40,'cmd':0.15,'gold':0.05,'bond5':0.00,'nq':0.30,'dlv':0.00,'soy':0.10}
show('DD<=20 年化最优', G1, cbi=False)
G2 = {'eq':0.40,'cmd':0.20,'gold':0.20,'bond5':0.10,'nq':0.10}
show('5q E2 (nq6% 稳健档, 短融现金)', G2, fwd=0.06, cbi=False)
