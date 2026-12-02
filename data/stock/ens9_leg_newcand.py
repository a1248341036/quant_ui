# -*- coding: utf-8 -*-
"""第 5r 轮：新候选腿能杏把「波动/回撤」抬过 0.951（5 万可执行）。"""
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
def leg(f, c, clip=None):
    s = f[f['code'] == c].set_index('date')['close'].sort_index()
    s = s[~s.index.duplicated()].astype(float); r = s.pct_change()
    if clip: r = r.clip(-clip, clip)
    return (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
R['gold'] = leg(et, 'sh518880').values; R['bond'] = leg(et, 'sh511260').values
R['bond5'] = leg(et, 'sh511010').values; R['nq'] = leg(x, 'sh513100', 0.21).values
R['soy'] = leg(cd, 'sz159985').values                 # 豆粕 ETF
R['hst'] = leg(cd, 'sh513180', 0.21).values           # 恒生科技
R['dlv'] = leg(cd, 'sh512890', 0.21).values           # 红利低波（分红除权已 clip）
R['nf'] = leg(cd, 'sh512400', 0.21).values            # 有色金属
R['sb'] = leg(cd, 'sh511360').values                  # 短融
R['b30'] = leg(cd, 'sh511090').values                 # 30 年国债（2023-06 起，之前填 0）
r_cash = (1 + CASH_YR) ** (1 / TD) - 1
yrs = dates.year.to_numpy(); uks = np.unique(yrs); n = len(dates)
def met(r):
    nav = np.cumprod(1 + r); ann = nav[-1] ** (TD / n) - 1; sd = r.std(ddof=1)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    y = np.array([np.prod(1 + r[yrs == k]) - 1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=sd*np.sqrt(TD)*100/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def inc_of(eqw):
    return (1 + (ipo_pp(CAP, eqw, 'main') + div_pp(eqw))/100)**(1/TD) - 1

print('=' * 122)
print('§A 新候选腿画像（2020-11-25~2026-11-24，%d 日）' % n)
print('%-14s%7s%7s%7s%8s%8s%7s%8s%6s' % ('腿', '年化', '夏普', '波动', '回撤', 'Calmar', '波动/DD', '最差年', '正年'))
for k in ('eq','cmd','gold','bond','bond5','nq','soy','hst','dlv','nf','sb','b30'):
    m = met(R[k].values)
    print('%-14s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f   %d/7' % (k, m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['ratio'], m['worst'], m['pos']))

print()
print('§B 与 eq 的相关（全窗口）')
for k in ('cmd','gold','bond','bond5','nq','soy','hst','dlv','nf','sb','b30'):
    print('  %-6s %+.3f' % (k, np.corrcoef(R[k].values, R['eq'].values)[0, 1]))
print('§B2 豆粕与各腿相关')
for k in ('eq','cmd','gold','bond5','nq','hst','nf','sb'):
    print('  soy-%-6s %+.3f' % (k, np.corrcoef(R['soy'].values, R[k].values)[0, 1]))

BASE = {'eq':0.20,'cmd':0.20,'gold':0.15,'bond5':0.25,'nq':0.20}
def build(w):
    tot = sum(w.values())
    r = sum(v*R[k].values for k, v in w.items())
    r = r + max(1.0-tot, 0.0)*r_cash + inc_of(w.get('eq', 0.0))
    return r
print()
print('=' * 122)
print('§C 基准（5q B1 最优组）')
m = met(build(BASE))
print('%-46s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f   %d/7' % ('BASE eq.20 cmd.20 gold.15 bond5.25 nq.20',
      m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['ratio'], m['worst'], m['pos']))
print()
print('§D 单腿替换扫描：把某腿权重的一部分换成新腿（新腿权重 0.05~0.30）')
print('%-40s%7s%7s%7s%8s%8s%7s%8s%6s' % ('变体','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
best = []
for new in ('soy','hst','dlv','nf','sb','b30'):
    for src in ('bond5','gold','nq','cmd'):
        for wnew in (0.05, 0.10, 0.15, 0.20):
            w = dict(BASE)
            if w[src] < wnew: continue
            w[src] = round(w[src]-wnew, 4); w[new] = wnew
            m = met(build(w))
            best.append((m['cal'], '-%s.%.2f+%s.%.2f' % (src, wnew, new, wnew), m))
for cal, tag, m in sorted(best, key=lambda t: -t[0])[:18]:
    print('%-40s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f' % (tag, m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['ratio'], m['worst'], m['half']))
print()
print('§E 加腿（不替换，从现金让出，权重 0.05~0.20）')
print('%-40s%7s%7s%7s%8s%8s%7s%8s%6s' % ('变体','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区'))
best2 = []
for new in ('soy','hst','dlv','nf','sb','b30'):
    for wnew in (0.05, 0.10, 0.15, 0.20, 0.25):
        tot = sum(BASE.values()) + wnew
        if tot > 1.0001: continue
        w = dict(BASE); w[new] = wnew
        m = met(build(w)); best2.append((m['cal'], '+%s.%.2f' % (new, wnew), m))
for cal, tag, m in sorted(best2, key=lambda t: -t[0])[:14]:
    print('%-40s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f' % (tag, m['ann'], m['sh'], m['vol'], m['dd'], m['cal'], m['ratio'], m['worst'], m['half']))
