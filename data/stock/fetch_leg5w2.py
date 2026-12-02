# -*- coding: utf-8 -*-
"""第 5w 补：sina 接口抓白银/原油等商品腿（161226/161129 已确认可抓）。"""
import pandas as pd, akshare as ak
CAND = {'sz161226':'国投白银LOF','sz161129':'易方达原油LOF','sz162719':'广发石油LOF',
        'sh501018':'南方原油','sz160416':'华安石油','sh513350':'油气ETF','sh513030':'德国30(对照)'}
rows=[]; log=[]
for c,n in CAND.items():
    try:
        d=ak.fund_etf_hist_sina(symbol=c)
        if d is None or len(d)<100: log.append('%s %s rows too few'%(c,n)); continue
        d=d[['date','close']].copy(); d['code']=c; d['date']=pd.to_datetime(d['date'])
        d['close']=pd.to_numeric(d['close'],errors='coerce'); d=d.dropna().sort_values('date')
        r=d['close'].pct_change(); big=int((r.abs()>0.25).sum())
        log.append('%s %-13s rows=%5d %s~%s max|r|=%.4f big=%d'%(
            c,n,len(d),d['date'].min().date(),d['date'].max().date(),r.abs().max(),big))
        rows.append(d)
    except Exception as e:
        log.append('%s %s FAIL %s'%(c,n,type(e).__name__))
if rows:
    out=pd.concat(rows,ignore_index=True)
    out.to_parquet('data/etf/_leg_cand5w2.parquet',index=False)
    print('saved',out.shape,sorted(out['code'].unique()))
print('\n'.join(log))
