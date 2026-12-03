# -*- coding: utf-8 -*-
"""抓取未测过的资产族：公募 REITs + 超长久期/信用债 ETF"""
import pandas as pd, numpy as np, akshare as ak, time, json
rows=[]
# 1) REITs 名单：封闭式基金分类
try:
    lst=ak.fund_etf_category_sina(symbol='封闭式基金')
    print('封闭式基金 %d 行'%len(lst)); print(lst.head(3).to_string())
    for _,r in lst.iterrows():
        rows.append((str(r['代码']), str(r['名称'])))
except Exception as e:
    print('封闭式基金失败:',e)
# 2) 显式债券 ETF
extra=[('sh511090','30年国债ETF'),('sh511180','城投债ETF'),('sz159650','政金债ETF'),
       ('sh511520','政金债券ETF'),('sh511070','5年地方债ETF'),('sz159972','5年地方债ETF'),
       ('sh511030','公司债ETF'),('sz159649','国开债ETF'),('sh511100','科创债ETF'),
       ('sh513500','标普500ETF'),('sh513650','标普500ETF2'),('sz159509','纳指科技ETF'),
       ('sh518800','黄金ETF2'),('sz159934','黄金ETF3'),('sh511880','银华日利')]
have={c for c,_ in rows}
for c,n in extra:
    if c not in have: rows.append((c,n))
print('候选 %d 只'%len(rows))
frames=[]; fail=[]
for c,n in rows:
    try:
        df=ak.fund_etf_hist_sina(symbol=c)
        if df is None or len(df)<100: fail.append((c,n,'rows<%d'%len(df))); continue
        df=df.copy(); df['code']=c; df['name']=n
        frames.append(df[['date','code','name','close','amount']] if 'amount' in df.columns else df[['date','code','name','close']])
        print('  ok %-10s %-16s %5d 行 %s~%s'%(c,n,len(df),str(df['date'].iloc[0])[:10],str(df['date'].iloc[-1])[:10]))
    except Exception as e:
        fail.append((c,n,str(e)[:40]))
    time.sleep(0.15)
D=pd.concat(frames,ignore_index=True)
D['date']=pd.to_datetime(D['date'])
D.to_parquet('data/etf/_new_legs.parquet',index=False)
print('落盘 %d 行 × %d 只 -> data/etf/_new_legs.parquet'%(len(D),D['code'].nunique()))
print('失败 %d 只: %s'%(len(fail),fail[:10]))
