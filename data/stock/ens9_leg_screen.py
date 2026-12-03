# -*- coding: utf-8 -*-
"""§BE 未扫资产类筛选：REITs(101) + LOF(359) + 风格/行业ETF(501)

预声明规则（不看最优、不挑最好）：
  ① 覆盖率 >= 99.8%（判据 #47）
  ② 单腿年化 > 3% 且 回撤 > -40%（排除结构性下行标的）
  ③ 与 eq 的日收益相关 |corr| < 0.30（真正的分散化候选）
  ④ 5 万可买：单价 <= 100 元/份（一手 <= 10000 元）
输出按 corr 升序的表，供后续固定规则选腿。不做任何最优化挑选。
"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from pathlib import Path

TD = 252.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
idx = R.index
eq = R['eq']


def load(p):
    d = pd.read_parquet(p)
    if 'date' in d.columns:
        d['date'] = pd.to_datetime(d['date'])
    return d


def ret_frame(df, name):
    out = {}
    px = {}
    for code, g in df.groupby('code'):
        g = g.sort_values('date')
        s = g.set_index('date')['close'].astype(float)
        s = s[s.index.duplicated() == False]
        r = s.pct_change()
        r = r.where(r.abs() <= 0.25, 0.0)
        rr = (1 + r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(idx)
        out[code] = rr
        px[code] = float(s.iloc[-1])
    F = pd.DataFrame(out)
    cov = F.notna().mean()
    F = F.fillna(0.0)
    return F, cov, px


rows = []
for p, tag in (('data/stock/_new_legs.parquet', 'REIT'),
               ('data/etf/_style_legs.parquet', 'STYLE'),
               ('data/stock/_lof_px.parquet', 'LOF'),
               ('data/stock/_lof_px2.parquet', 'LOF2')):
    fp = Path(p)
    if not fp.exists():
        print('缺文件', p)
        continue
    df = load(fp)
    print('%s  %s  %d 行 %d 只' % (tag, p, len(df), df['code'].nunique()))
    F, cov, px = ret_frame(df, tag)
    for c in F.columns:
        if cov[c] < 0.998:
            continue
        r = F[c]
        nv = (1 + r).cumprod()
        ann = (nv.iloc[-1] ** (TD / len(r)) - 1) * 100
        dd = (nv / nv.cummax() - 1).min() * 100
        cor = float(r.corr(eq))
        rows.append(dict(tag=tag, code=c, cov=cov[c] * 100, ann=ann, dd=dd,
                         corr=cor, px=px[c]))
    del df, F
S = pd.DataFrame(rows)
S.to_parquet('data/stock/_leg_screen.parquet')
print()
print('通过覆盖率门槛 %d 只' % len(S))
for tag, g in S.groupby('tag'):
    print('  %-6s %4d 只' % (tag, len(g)))
print()
ok = S[(S['ann'] > 3) & (S['dd'] > -40) & (S['px'] <= 100)]
print('满足 ①②④ 的 %d 只（按 |corr| 升序前 40）' % len(ok))
print('%8s %6s %5s %8s %8s %8s %7s' % ('code', 'tag', 'cov', '年化', '回撤', 'corr', '价'))
for _, r in ok.reindex(ok['corr'].abs().sort_values().index).head(40).iterrows():
    print('%8s %6s %5.1f %8.2f %8.2f %+8.3f %7.3f' % (
        r['code'], r['tag'], r['cov'], r['ann'], r['dd'], r['corr'], r['px']))
print()
print('§BE done -> data/stock/_leg_screen.parquet')
