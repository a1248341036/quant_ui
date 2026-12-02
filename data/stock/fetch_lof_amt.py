# -*- coding: utf-8 -*-
"""补抓 LOF 场内成交额（流动性过滤必需）。"""
import akshare as ak, pandas as pd, sys
lst=ak.fund_etf_category_sina(symbol='LOF基金'); codes=list(lst['代码'])
rows=[]
for i,c in enumerate(codes):
    try:
        d=ak.fund_etf_hist_sina(symbol=c)
        if d is None or len(d)<60: continue
        cols={'date':'date','close':'close','amount':'amount','volume':'volume'}
        d=d[[k for k in cols if k in d.columns]].copy()
        d['code']=c; d['date']=pd.to_datetime(d['date'])
        for k in ('close','amount','volume'):
            if k in d.columns: d[k]=pd.to_numeric(d[k],errors='coerce')
        rows.append(d.dropna(subset=['date','close']))
    except Exception:
        pass
    if (i+1)%60==0: print('  %d/%d'%(i+1,len(codes))); sys.stdout.flush()
out=pd.concat(rows,ignore_index=True)
out.to_parquet('data/etf/_lof_px2.parquet',index=False)
print('saved',out.shape,sorted(out.columns))
