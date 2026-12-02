# -*- coding: utf-8 -*-
"""第 5v：新最优腿组合的杠杆阶梯 + 最终答案表。"""
import pandas as pd, numpy as np, sys
from pathlib import Path
ROOT = Path('.').resolve(); sys.path.insert(0, str(ROOT/'artifacts'/'alphaagent'/'stacking'))
from ens9_income import CASH_YR, ipo_pp, cb_pp, div_pp
TD=252.0; CAP=50000.0
R = pd.read_parquet('data/stock/_r5o_legs.parquet')
x = pd.read_parquet('data/etf/_cross_etf_sina.parquet'); x['date']=pd.to_datetime(x['date'])
et = pd.read_parquet('data/etf/_bond_gold_sina.parquet'); et['date']=pd.to_datetime(et['date'])
cd = pd.read_parquet('data/etf/_leg_cand_sina.parquet'); cd['date']=pd.to_datetime(cd['date'])
dates=R.index
def leg(f,c,split=0.25):
    s=f[f['code']==c].set_index('date')['close'].sort_index(); s=s[~s.index.duplicated()].astype(float)
    r=s.pct_change(); r=r.where(r.abs()<=split,0.0)
    return (1+r.fillna(0)).cumprod().pct_change(fill_method=None).reindex(dates).fillna(0.0)
L={'eq':R['eq'],'cmd':R['cmd'],'gold':leg(et,'sh518880'),'bond5':leg(et,'sh511010'),
   'nq':leg(x,'sh513100'),'soy':leg(cd,'sz159985'),'dlv':leg(cd,'sh512890'),'sb':leg(cd,'sh511360')}
yrs=dates.year.to_numpy(); uks=np.unique(yrs); n=len(dates); mu=L['nq'].mean()
def met(r):
    nav=np.cumprod(1+r); ann=nav[-1]**(TD/n)-1; sd=r.std(ddof=1)
    dd=(nav/np.maximum.accumulate(nav)-1).min()
    y=np.array([np.prod(1+r[yrs==k])-1 for k in uks])
    return dict(ann=ann*100, sh=r.mean()/sd*np.sqrt(TD), vol=sd*np.sqrt(TD)*100, dd=dd*100,
                cal=ann/abs(dd), ratio=(sd*np.sqrt(TD)*100)/abs(dd*100), worst=y.min()*100,
                pos=int((y>0).sum()),
                half=abs((np.prod(1+r[yrs<=uks[3]])-1)-(np.prod(1+r[yrs>uks[3]])-1))*100)
def build(w, fwd=None, cbi=False):
    tot=sum(w.values())
    rr=sum(v*L[k].values for k,v in w.items())+(1.0-tot)*L['sb'].values
    if fwd is not None: rr=rr+w.get('nq',0.0)*((fwd/TD)-mu)
    pp=ipo_pp(CAP,w['eq'],'main')+div_pp(w['eq'])+(cb_pp(CAP) if cbi else 0.0)
    return rr+((1+pp/100)**(1/TD)-1)
HDR='%-46s%7s%7s%7s%8s%8s%7s%8s%6s'%('配置','年化','夏普','波动','回撤','Calmar','波动/DD','最差年','半区')
def show(tag,r):
    m=met(r); print('%-46s%7.2f%7.3f%7.2f%8.2f%8.3f%7.3f%8.2f%6.2f %d/7'%(
        tag,m['ann'],m['sh'],m['vol'],m['dd'],m['cal'],m['ratio'],m['worst'],m['half'],m['pos'])); return m
WINX={'eq':0.20,'cmd':0.15,'gold':0.05,'bond5':0.05,'nq':0.30,'dlv':0.15,'soy':0.10}
WINM={'eq':0.20,'cmd':0.10,'gold':0.15,'bond5':0.10,'nq':0.30,'dlv':0.15,'soy':0.05}
FWDM={'eq':0.20,'cmd':0.10,'gold':0.20,'bond5':0.15,'nq':0.10,'dlv':0.15,'soy':0.10}
KK={'eq':0.20,'cmd':0.15,'gold':0.05,'bond5':0.20,'nq':0.30,'dlv':0.10,'soy':0.00}
print('='*130); print('§H 最终答案表（拆分置 0 修正 + 短融现金 + 三条新腿）'); print(HDR)
show('① Calmar 王（窗口口径, 无转债打新）', build(WINX))
show('② 同上 + 转债打新（有权限）', build(WINX, cbi=True))
show('③ Calmar 王（前瞻 nq 6%）', build(WINX, fwd=0.06))
show('④ 半区差最小候选（窗口）', build(WINM))
show('⑤ 前瞻口径 Calmar 最优', build(FWDM, fwd=0.06))
show('⑥ 含转债打新的 Calmar 最高（窗口）', build(KK, cbi=True))
print()
print('§I 杠杆阶梯（新 Calmar 王 ①）')
base=build(WINX); r_pl=(1+0.023)**(1/TD)-1; r_mg=(1+0.055)**(1/TD)-1
for Lv in (1.0,1.5,1.7,1.9,2.0):
    show('  质押回购 2.30%% x%.2f'%Lv, Lv*base-(Lv-1)*r_pl)
for Lv in (1.9,2.0):
    show('  融资融券 5.50%% x%.2f'%Lv, Lv*base-(Lv-1)*r_mg)
print()
print('§J 同样阶梯（前瞻 nq 6%% ③）')
base3=build(WINX, fwd=0.06)
for Lv in (1.0,1.5,1.9,2.0,2.2,2.4):
    show('  质押回购 2.30%% x%.2f'%Lv, Lv*base3-(Lv-1)*r_pl)
print()
print('§K 无杠杆下的回撤-年化前沿（窗口, 7/7+最差年>=0+半区<=30）')
G=pd.read_parquet('data/stock/_r5u_w0.parquet')
A=G[(G['pos']==7)&(G['worst']>=0)&(G['half']<=30)]
for lim in (10,12,15,18,20,25,30,40,100):
    B=A[A['dd']>=-lim]
    if not len(B): print('  回撤<=%3d%%  无解'%lim); continue
    r=B.nlargest(1,'ann').iloc[0]
    print('  回撤<=%3d%%  年化 %.2f%% / Calmar %.3f / 半区差 %.2f / eq%.2f cmd%.2f gold%.2f b5%.2f nq%.2f dlv%.2f soy%.2f'%(
        lim,r['ann'],r['cal'],r['half'],r['eq'],r['cmd'],r['gold'],r['bond5'],r['nq'],r['dlv'],r['soy']))
