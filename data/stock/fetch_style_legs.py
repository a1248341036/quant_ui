# -*- coding: utf-8 -*-
"""抓 A 股风格/红利/央企/银行族 ETF —— 目标是找到 2024 年那种年份的反向腿"""
import pandas as pd, numpy as np, akshare as ak, time, re
lst=None
for sym in ('ETF基金','封闭式基金'):
    try:
        d=ak.fund_etf_category_sina(symbol=sym)
        print(sym,len(d)); lst=d if lst is None else pd.concat([lst,d],ignore_index=True)
    except Exception as e:
        print(sym,'失败',e)
lst=lst.drop_duplicates(subset=['代码'])
print('全表 %d 只'%len(lst))
KW=['红利','低波','价值','质量','基本面','央企','国企','中特估','银行','自由现金流','上证50','沪深300','中证500','中证1000','中证2000','创业板50','科创50','消费','医药','证券','白酒','煤炭','有色','钢铁','电力','军工','芯片','恒生','港股']
sel=[]
for _,r in lst.iterrows():
    nm=str(r['名称'])
    if any(k in nm for k in KW): sel.append((str(r['代码']),nm))
print('命中关键词 %d 只'%len(sel))
for c,n in sel: print('   ',c,n)
frames=[]; fail=[]
for c,n in sel:
    try:
        df=ak.fund_etf_hist_sina(symbol=c)
        if df is None or len(df)<250: fail.append((c,n,'rows')); continue
        df=df.copy(); df['code']=c; df['name']=n
        cols=['date','code','name','close']+(['amount'] if 'amount' in df.columns else [])
        frames.append(df[cols])
    except Exception as e:
        fail.append((c,n,str(e)[:30]))
    time.sleep(0.12)
if frames:
    D=pd.concat(frames,ignore_index=True); D['date']=pd.to_datetime(D['date'])
    D.to_parquet('data/etf/_style_legs.parquet',index=False)
    print('落盘 %d 行 × %d 只'%(len(D),D['code'].nunique()))
    print('失败 %d：%s'%(len(fail),fail[:8]))
else:
    print('全失败',fail[:10])
