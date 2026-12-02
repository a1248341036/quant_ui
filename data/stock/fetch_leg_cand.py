# -*- coding: utf-8 -*-
"""第 5r 轮候选腿抓取：豆粕/30年国债/短融/政金债/恒生科技/红利低波/有色。"""
import pandas as pd, numpy as np, akshare as ak
from pathlib import Path
CAND = {
    'sz159985': '豆粕ETF',      'sh511090': '30年国债ETF', 'sh511360': '短融ETF',
    'sh511520': '政金债ETF',    'sh513180': '恒生科技ETF', 'sh512890': '红利低波ETF',
    'sh512400': '有色金属ETF',  'sh511010': '国债ETF5年',
}
out = Path('data/etf/_leg_cand_sina.parquet')
frames = []
for code, name in CAND.items():
    try:
        df = ak.fund_etf_hist_sina(symbol=code)
        df['code'] = code; df['date'] = pd.to_datetime(df['date'])
        df = df[['code', 'date', 'close']].sort_values('date')
        frames.append(df)
        s = df.set_index('date')['close'].astype(float)
        r = s.pct_change()
        print('%-12s %-14s %5d rows  %s~%s  max|r|=%.4f  on %s' % (
            code, name, len(df), s.index.min().date(), s.index.max().date(),
            r.abs().max(), r.abs().idxmax().date()))
    except Exception as e:
        print('%-12s %-14s FAIL %s' % (code, name, e))
d = pd.concat(frames, ignore_index=True)
d.to_parquet(out)
print('saved', out, d.shape, sorted(d['code'].unique()))
