# -*- coding: utf-8 -*-
"""第 5w 轮候选腿抓取：能源/贵金属/化工/更多海外宽基，目标抬`波动/回撤`。"""
import pandas as pd, akshare as ak
from pathlib import Path
CAND = {
    'sh161129': '原油LOF',   'sz162411': '华宝油气',  'sh161226': '白银LOF',
    'sz159981': '能源化工ETF','sz159980': '有色期货ETF',
    'sh513030': '德国30ETF', 'sh513520': '日经225ETF', 'sz164824': '印度基金LOF',
    'sz159920': '恒生ETF',   'sh513050': '中概互联ETF',
    'sh510500': '中证500ETF', 'sh512100': '中证1000ETF','sz159915': '创业板ETF',
    'sh588000': '科创50ETF', 'sh511020': '活跃国债ETF',
}
out = Path('data/etf/_leg_cand5w.parquet')
frames = []
for code, name in CAND.items():
    try:
        df = ak.fund_etf_hist_sina(symbol=code)
        df['code'] = code; df['date'] = pd.to_datetime(df['date'])
        df = df[['code','date','close']].sort_values('date')
        s = df.set_index('date')['close'].astype(float)
        r = s.pct_change()
        big = r[r.abs() > 0.25]
        frames.append(df)
        print('%-10s %-14s %5d rows %s~%s max|r|=%.4f on %s  big=%d' % (
            code, name, len(df), s.index.min().date(), s.index.max().date(),
            r.abs().max(), (r.abs().idxmax().date() if r.abs().max()==r.abs().max() else '-'), len(big)))
    except Exception as e:
        print('%-10s %-14s FAIL %s' % (code, name, e))
if frames:
    d = pd.concat(frames, ignore_index=True)
    d.to_parquet(out)
    print('saved', out, d.shape, sorted(d['code'].unique()))
