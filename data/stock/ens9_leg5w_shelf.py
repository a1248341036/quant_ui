# -*- coding: utf-8 -*-
"""§12 收口：无杠杆 20% 回撤预算下的年化上限 + 5 万可执行清单"""
import pandas as pd, numpy as np, sys
from pathlib import Path
sys.path.insert(0,str(Path('.').resolve()/'artifacts'/'alphaagent'/'stacking'))
TD=252.0; CAP=50000.0
LEGS=['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','oil2','oil3','oil4','oil5','ind','gz','sb']
NAME={'eq':'ens9 top10 成分股组合','cmd':'159980/159981 商品ETF(不采信,见注)','gold':'518880 黄金ETF',
 'b5':'511010 国债ETF(5年)','nq':'513100 纳指ETF','dlv':'512890 红利低波ETF','soy':'159985 豆粕ETF',
 'bond':'511260 十年国债ETF','oil':'162411 华宝油气','oil2':'161129 易方达原油','oil3':'162719 广发石油',
 'oil4':'501018 南方原油','oil5':'160416 华安石油','ind':'164824 印度基金','gz':'511020 活跃国债ETF',
 'sb':'511360 短融ETF'}
W3=np.load('data/stock/_final_M3.npy'); W2=np.load('data/stock/_final_M2.npy'); W1=np.load('data/stock/_final_M1.npy')
def table(W,tag,ann,dd):
    print('%s：年化 %.2f%% / 回撤 %.2f%%'%(tag,ann,dd))
    print('  %-22s%-8s%9s%12s'%('腿','代码','权重','5万元'))
    for j in np.argsort(-W):
        if W[j]<0.004: continue
        print('  %-22s%8s%9.3f%11.0f 元'%(NAME[LEGS[j]],LEGS[j],W[j],W[j]*CAP))
    print('  %-30s%9.3f%11.0f 元'%('合计',W.sum(),W.sum()*CAP))
print('='*70)
table(W3,'§M3 双折价定稿（油气5% + 纳指6%，不依赖商品/美股观点）',24.48,-19.82)
print(); table(W2,'§M2 单折价（仅油气5%，纳指按历史）',27.50,-19.81)
print(); table(W1,'§M1 窗口口径（油气按历史，仅作上界参考）',33.25,-19.76)
print()
print('§O 杠杆核对（f=2.30%）：')
for tag,a,d,k in (('M3 双折价',24.48,-19.82,1.14),('M2 油气5%',27.50,-19.81,1.14),('M1 窗口',33.25,-19.76,1.14)):
    print('  %-10s x%.2f -> %6.2f%% / %7.2f%%  %s'%(tag,k,k*a-(k-1)*2.30,k*d,'双过' if (k*a-(k-1)*2.30>=40 and abs(k*d)<=20) else '未过'))
