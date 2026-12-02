# -*- coding: utf-8 -*-
"""第 5w 轮定标：正确的杠杆达标判据 (年化-f)/回撤 >= (40-f)/20，最大化"能达标且所需倍数最小"。"""
import pandas as pd, numpy as np
F = 2.30
TH = (40.0-F)/20.0      # 1.885
rnd = pd.read_parquet('data/stock/_r5w_rand.parquet')
fr  = pd.read_parquet('data/stock/_r5w_front.parquet')
gr  = pd.read_parquet('data/stock/_r5w_grid.parquet')
KEYS = ['eq','cmd','gold','b5','nq','dlv','soy','bond','oil','chem','mtl','dax','nky','ind','hsi','kw','gz','sb']
def wlab(w):
    return ' '.join('%s%.2f'%(KEYS[i],w[i]) for i in range(len(KEYS)) if w[i]>=0.02)
rows=[]
for _,r in rnd.iterrows():
    rows.append((r['ann'], r['dd'], r['sh'], r['ratio'], r['worst'], r['pos'], r['half'], wlab(r['w'])))
for _,r in fr.iterrows():
    lab='eq%.2f oil%.2f ind%.2f gold%.2f nq%.2f soy%.2f dlv%.2f'%(r['eq'],r['oil'],r['ind'],r['gold'],r['nq'],r['soy'],r['dlv'])
    rows.append((r['ann'],r['dd'],r['sh'],r['ratio'],r['worst'],r['pos'],r['half'],lab))
for _,r in gr.iterrows():
    rows.append((r['ann'],r['dd'],r['sh'],r['ratio'],r['worst'],r['pos'],r['half'],
                 '%s ind%.2f oil%.2f gz%.2f'%(r['base'],r['ind'],r['oil'],r['gz'])))
G=pd.DataFrame(rows, columns=['ann','dd','sh','ratio','worst','pos','half','lab'])
B0=dict(eq=0.20,cmd=0.15,gold=0.05,b5=0.05,nq=0.30,dlv=0.15,soy=0.10)
def add(lab, d):
    w={k:v for k,v in d.items()}; tot=sum(w.values())
    if tot<1: w['sb']=round(1-tot,4)
    return rows.append if False else rows.__iadd__([(np.nan,np.nan,np.nan,np.nan,np.nan,0,np.nan,lab)])
NAMED = {
 '5v 定稿':            (21.08,-9.25,1.807,1.181,0.10,7,6.94),
 'B0+oil.10':          (21.62,-9.20,1.843,1.191,0.60,7,9.22),
 'B0+ind.10':          (19.46,-7.84,1.716,1.366,0.79,7,1.82),
 'B0+ind.05+oil.05+gz.15':(17.72,-6.74,1.848,1.343,0.82,7,5.94),
 'B0+ind.10+gz.10':    (17.58,-7.01,1.733,1.371,0.87,7,2.31),
}
for k,v in NAMED.items(): rows.append((v[0],v[1],v[2],v[3],v[4],v[5],v[6],k))
G=pd.DataFrame(rows, columns=['ann','dd','sh','ratio','worst','pos','half','lab'])
A=G[(G['pos']>=7)&(G['worst']>=0)&(G['half']<=30)].copy()
A['crit']=(A['ann']-F)/A['dd'].abs()
A['k']=(40.0-F)/(A['ann']-F)
A['dd_k']=A['dd'].abs()*A['k']
print('候选 %d；判据阈值 crit >= %.3f'%(len(A),TH))
OK=A[(A['crit']>=TH)].copy()
print('满足 40/-20 可加杠杆的候选：%d'%len(OK))
print()
print('%-58s%7s%7s%8s%8s%8s%8s%6s'%('配置','年化','回撤','(a-f)/dd','所需k','k后回撤','最差年','半区'))
for _,r in OK.sort_values('ann',ascending=False).head(15).iterrows():
    print('%-58s%7.2f%7.2f%8.3f%8.3f%8.2f%8.2f%6.2f'%(r['lab'][:58],r['ann'],r['dd'],r['crit'],r['k'],r['dd_k'],r['worst'],r['half']))
print()
print('-- 同上按所需倍数 k 升序前 10（同 ann 排序，用于看最省杠杆） --')
for _,r in OK.sort_values('k').head(10).iterrows():
    print('%-58s%7.2f%7.2f%8.3f%8.3f%8.2f%8.2f%6.2f'%(r['lab'][:58],r['ann'],r['dd'],r['crit'],r['k'],r['dd_k'],r['worst'],r['half']))
print()
print('-- crit 最高的 10 个（未必年化 40，但最省资金） --')
for _,r in A.sort_values('crit',ascending=False).head(10).iterrows():
    print('%-58s%7.2f%7.2f%8.3f%8.3f%8.2f%8.2f%6.2f'%(r['lab'][:58],r['ann'],r['dd'],r['crit'],r['k'],r['dd_k'],r['worst'],r['half']))
