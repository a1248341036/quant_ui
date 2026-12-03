# -*- coding: utf-8 -*-
"""抓全部 LOF 的场内日线与场外单位净值（折溢价套利研究）。"""
import akshare as ak, pandas as pd, time, sys
out_px=[]; out_nav=[]; log=[]
try:
    lst=ak.fund_etf_category_sina(symbol='LOF基金')
except Exception as e:
    print('list FAIL',e); sys.exit(1)
codes=list(lst['代码']); names=dict(zip(lst['代码'],lst['名称']))
print('LOF 数量',len(codes)); sys.stdout.flush()
for i,c in enumerate(codes):
    raw=c[2:]
    # 场内价格
    try:
        d=ak.fund_etf_hist_sina(symbol=c)
        if d is not None and len(d)>60:
            d=d[['date','close']].copy(); d['code']=c; d['date']=pd.to_datetime(d['date'])
            d['close']=pd.to_numeric(d['close'],errors='coerce')
            out_px.append(d.dropna())
        else: log.append('%s px rows少'%c)
    except Exception as e:
        log.append('%s px %s'%(c,type(e).__name__))
    # 场外净值
    try:
        n=ak.fund_open_fund_info_em(symbol=raw, indicator='单位净值走势')
        if n is not None and len(n)>60:
            n=n.rename(columns={'净值日期':'date','单位净值':'nav'})[['date','nav']].copy()
            n['code']=c; n['date']=pd.to_datetime(n['date'])
            n['nav']=pd.to_numeric(n['nav'],errors='coerce')
            out_nav.append(n.dropna())
        else: log.append('%s nav rows少'%c)
    except Exception as e:
        log.append('%s nav %s'%(c,type(e).__name__))
    if (i+1)%40==0: print('  %d/%d'%(i+1,len(codes))); sys.stdout.flush()
px=pd.concat(out_px,ignore_index=True); nv=pd.concat(out_nav,ignore_index=True)
px['name']=px['code'].map(names); nv['name']=nv['code'].map(names)
px.to_parquet('data/etf/_lof_px.parquet',index=False)
nv.to_parquet('data/etf/_lof_nav.parquet',index=False)
print('px',px.shape,'codes',px['code'].nunique(),'| nav',nv.shape,'codes',nv['code'].nunique())
print('两者都有的 code 数', len(set(px['code'])&set(nv['code'])))
print('失败 %d 条：'%len(log)); print('\n'.join(log[:25]))
