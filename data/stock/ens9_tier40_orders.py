# -*- coding: utf-8 -*-
"""§AR 40%档 5万下单表（整手残差再分配，等价 reject_fallback）"""
import pandas as pd, numpy as np, warnings, sys
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()))
from alphaagent.data.adapters.cnequity import load_panel_from_cne
CAP=50000.0; W_EQ=0.708; W_SOY=0.274; TOPN=10
d=pd.read_parquet('data/stock/pred_ens9.parquet')[['date','code','score']]
d['date']=pd.to_datetime(d['date']); last=d['date'].max()
P=load_panel_from_cne(start='2026-11-01',end='2026-11-24',include_fundamentals=True,
                      keep_columns=('close','amount')).reset_index()
P['code']=P['instrument'].astype(str).str.split('.').str[0]
P['datetime']=pd.to_datetime(P['datetime'])
day=P[P['datetime']==P['datetime'].max()].set_index('code')
ok=day[(day['is_trade']>0)&(day['not_st']>0)]
sc=d[d['date']==last].set_index('code')['score']
cand=sc.reindex(ok.index).dropna().nlargest(18)
picks=[]
for c in cand.index:
    p=float(ok.loc[c,'close']); lot=round(p*100,0)
    if 200<=lot<=CAP*W_EQ/TOPN*1.6: picks.append((c,p,lot))
    if len(picks)>=TOPN+4: break
picks=picks[:TOPN+4]
budget=CAP*W_EQ
print('§AR2 40%%档（40.63%%/−35.98%%）5万下单表 — 目标 eq %.1f%%=%.0f元 / soy %.1f%%=%.0f元'%(
    W_EQ*100,budget,W_SOY*100,CAP*W_SOY))
print('  单票目标 %.0f 元；取整手后残差再分配给分数靠前的（等价 reject_fallback？否——')
print('  同权重下用「加手到最便宜的先」，避免打乱权重太多）')
lots=[0]*len(picks); used=0.0
# 第一轮：等额取整
for i,(c,p,lot) in enumerate(picks[:TOPN]):
    k=int((budget/TOPN)//lot); lots[i]=k; used+=k*lot
# 残差再分配：按「加一手后偏离目标最小」贪心
resid=budget-used
order=sorted(range(TOPN),key=lambda i:picks[i][2])
while True:
    done=True
    for i in order:
        if lots[i]>0 and resid>=picks[i][2] and lots[i]<=(budget/TOPN/picks[i][2])*2+2:
            lots[i]+=1; resid-=picks[i][2]; done=False
            if resid<picks[order[0]][2]: break
    if done or resid<picks[order[0]][2]: break
print()
print('%3s %-8s %8s %8s %10s %8s %8s'%('#','代码','收盘','目标元','实际元','权重','一手'))
eq_used=0.0
for i in range(TOPN):
    c,p,lot=picks[i]; real=lots[i]*lot; eq_used+=real
    print('%3d %-8s %8.2f %8.0f %10.0f %7.2f%% %8.0f'%(i+1,c,p,budget/TOPN,real,100*real/CAP,lot))
print('%3s %-8s %8s %8s %10.0f %7.2f%%'%('','股票合计','','',eq_used,100*eq_used/CAP))
e=pd.read_parquet('data/etf/_leg_cand_sina.parquet'); e['date']=pd.to_datetime(e['date'])
sp=e[e['code']=='sz159985'].sort_values('date'); spx=float(sp.iloc[-1]['close']); sl=round(spx*100,0)
sln=int((CAP*W_SOY)//sl); soy_used=sln*sl
print('%3s %-8s %8.2f %8.0f %10.0f %7.2f%% %8.0f  (%s)'%('11','159985豆粕',spx,CAP*W_SOY,soy_used,
      100*soy_used/CAP,sl,sp.iloc[-1]['date'].date()))
tot=eq_used+soy_used
print()
print('§AR3 总计投入 %.0f 元（%.1f%%），余现金 %.0f 元（%.1f%%）'%(tot,100*tot/CAP,CAP-tot,100*(CAP-tot)/CAP))
print('  目标股票仓位 %.1f%% → 实际 %.1f%%（整手损耗 %.1fpp）'%(W_EQ*100,100*eq_used/CAP,W_EQ*100-100*eq_used/CAP))
print('  目标豆粕仓位 %.1f%% → 实际 %.1f%%'%(W_SOY*100,100*soy_used/CAP))
print()
print('  ⇒ 有效股票仓位 %.1f%%（目标 70.8%%），年化按比例约 %.1f%%（原 40.63%%）'%(
    100*eq_used/CAP, 40.63*((eq_used/CAP)/W_EQ)))
print('  ⇒ 回撤同步缩小到约 %.1f%% —— 整手损耗在这个档位是"降仓位"，不是"亏钱"'%(
    -35.98*((eq_used/CAP)/W_EQ)))
print()
print('  ⚠️ 这一档 71%% 押小微盘 top10 + 27%% 豆粕，**没有低波/债券/黄金腿**——')
print('     加任何一条低波腿都上不到 40%。这就是 40%% 年化的真实样子。')
