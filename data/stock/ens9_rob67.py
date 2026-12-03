# -*- coding: utf-8 -*-
"""§60c alpha158 因子腿 —— 修正版（rob65 有致命 bug：reindex 后 ffill 把尾部收益复读 60 倍）

修正三条：
  1. 日期一律取【交集】，绝不 ffill 收益序列；
  2. eq 按【日期切片】而非按位置切片，保证与因子序列逐日对齐；
  3. 先用已知事实校验：STD30 的 bin10 在 1603 日上累计应 ≈ +415.57%（算术 +31.51%/年）。
"""
import pandas as pd, numpy as np, glob, os, warnings
warnings.filterwarnings('ignore')

TD = 252.0
BASE = sorted([p for p in glob.glob('data/qweave/alpha158*') if os.path.isdir(p)],
              key=lambda p: os.path.getsize(os.path.join(p, 'quantile_returns.parquet')))[-1]
print("数据集:", BASE)

qr = pd.read_parquet(os.path.join(BASE, 'quantile_returns.parquet'))
qr['date'] = pd.to_datetime(qr['date'])
BIN_HI = int(qr.bin.max())

piv10 = qr[qr.bin == BIN_HI].pivot_table(
    index='date', columns='factor', values='mean_ret_1', aggfunc='last').sort_index()
piv1 = qr[qr.bin == 1].pivot_table(
    index='date', columns='factor', values='mean_ret_1', aggfunc='last').sort_index()
print("bin%d 面板 %s  %s ~ %s" % (BIN_HI, piv10.shape, piv10.index[0].date(), piv10.index[-1].date()))

# ---------- 校验：STD30 bin10 全样本累计 ----------
s = piv10['STD30'].dropna()
print("\n[校验] STD30 bin%d 全样本: n=%d 累计 %+.2f%% 算术年化 %+.2f%%  (预期 +415.57%% / +31.51%%)" % (
    BIN_HI, len(s), (np.prod(1 + s) - 1) * 100, s.mean() * 252 * 100))

# ---------- eq 与 all_eq，按日期 ----------
L = pd.read_parquet('data/stock/_r5o_legs.parquet')
eq = L['eq'].astype(float)
eq.index = pd.to_datetime(eq.index)
print("[eq] %s ~ %s  n=%d" % (eq.index[0].date(), eq.index[-1].date(), len(eq)))

import pyarrow.parquet as pq, datetime
tb = pq.read_table('data/pg_parquet/stock_daily.parquet',
                   columns=['ts_code', 'trade_date', 'close', 'amount', 'adj_factor'],
                   filters=[('trade_date', '>=', datetime.date(2019, 10, 1))])
d = tb.to_pandas(); del tb
d['td'] = pd.to_datetime(d['trade_date']).values.astype('datetime64[ns]')
d = d[d.ts_code.str[:3].isin(('60', '000', '001', '002', '003'))]
d['cadj'] = d['close'].astype('float64') * d['adj_factor'].astype('float64')
pv = d.pivot_table(index='td', columns='ts_code', values='cadj', aggfunc='last')
av = d.pivot_table(index='td', columns='ts_code', values='amount', aggfunc='last')
R = pv.pct_change(); R = R.where(R.abs() <= 0.25, 0.0)
ALLEQ = R.where(av > 1.0e3).mean(axis=1).rename('all_eq')
del d, pv, av, R
print("[all_eq] %s ~ %s  n=%d" % (ALLEQ.index[0].date(), ALLEQ.index[-1].date(), len(ALLEQ)))

# ---------- 交集 ----------
COM = piv10.index.intersection(eq.index).intersection(ALLEQ.index)
print("\n[交集] %d 日  %s ~ %s" % (len(COM), COM[0].date(), COM[-1].date()))
EQ = eq.reindex(COM).values
AL = ALLEQ.reindex(COM).values
print("[交集校验] corr(eq, all_eq) = %+.3f  (应 0.7 左右，若≈0 说明对齐又错了)" %
      np.corrcoef(EQ, AL)[0, 1])

eqn = np.cumprod(1 + EQ); und = eqn / np.maximum.accumulate(eqn) - 1
wins = []; i = 0
while i < len(EQ):
    if und[i] < -0.005:
        j = i; pk = max(i - 1, 0)
        while j < len(EQ) and und[j] < 0:
            j += 1
        wins.append((pk, i + int(np.argmin(und[i:j])), min(j, len(EQ) - 1))); i = j
    else:
        i += 1
wins.sort(key=lambda x: float(und[x[1]])); EQW = wins[:5]
print("[eq 五大回撤窗口] " + " | ".join(
    "%s~%s %+.2f%%" % (COM[a].date(), COM[c].date(),
                       (np.prod(1 + EQ[a:c + 1]) - 1) * 100) for a, b, c in EQW))


def st(r):
    nv = np.cumprod(1 + r)
    a = (nv[-1] ** (TD / len(r)) - 1) * 100
    dd = ((nv / np.maximum.accumulate(nv)) - 1).min() * 100
    vol = float(np.std(r, ddof=1) * np.sqrt(TD) * 100)
    return a, dd, vol, (a / abs(dd) if dd < 0 else np.nan)


def yearly(r):
    sr = pd.Series(r, index=COM)
    return sr.groupby(COM.year).apply(lambda x: (np.prod(1 + x) - 1) * 100)


# ---------- 逐因子 ----------
rows = []
for fac in piv10.columns:
    v = piv10[fac].reindex(COM)
    if v.notna().sum() < len(COM) * 0.9:
        continue
    r = v.fillna(0.0).values          # 交集内偶发缺失才补 0，不做 ffill
    v1 = piv1[fac].reindex(COM).fillna(0.0).values
    a, dd, vol, cal = st(r)
    yr = yearly(r)
    full = [y for y in yr.index if y not in (2020, 2026)]
    rows.append(dict(fac=fac, ann=a, dd=dd, vol=vol, cal=cal,
                     corr_eq=float(np.corrcoef(EQ, r)[0, 1]),
                     corr_all=float(np.corrcoef(AL, r)[0, 1]),
                     ls_ann=a - st(v1)[0],
                     win=float(np.mean([(np.prod(1 + r[x[0]:x[2] + 1]) - 1) * 100 for x in EQW])),
                     posy=int((yr > 0).sum()), nyr=len(yr),
                     worst_full=float(yr[full].min()) if full else np.nan))

S = pd.DataFrame(rows)
print("\n### 60c.1 %d 个因子（bin%d 多头）总览" % (len(S), BIN_HI))
print("  年化 中位 %.2f%%  max %.2f%%  min %.2f%%" % (S.ann.median(), S.ann.max(), S.ann.min()))
print("  Calmar 中位 %.3f  max %.3f" % (S['cal'].median(), S['cal'].max()))
print("  corr(eq)   中位 %+.3f  max %+.3f  min %+.3f" % (
    S.corr_eq.median(), S.corr_eq.max(), S.corr_eq.min()))
print("  corr(all_eq) 中位 %+.3f" % S.corr_all.median())
print("  ⇒ 对照 eq 单腿: 年化 51.08%% / Calmar 1.149 / corr(eq)=1")

print("\n### 60c.2 按 Calmar top12（能否替换 eq 当主腿）")
print("  %-10s %8s %9s %7s %8s %9s %8s %8s %7s" % (
    "factor", "年化", "回撤", "波动", "Calmar", "corr(eq)", "corr全A", "正年", "最差完年"))
for _, x in S.sort_values('cal', ascending=False).head(12).iterrows():
    print("  %-10s %7.2f%% %8.2f%% %6.2f%% %8.3f %+9.3f %+8.3f %5d/%d %+7.2f%%" % (
        x.fac, x.ann, x.dd, x.vol, x['cal'], x.corr_eq, x.corr_all, x.posy, x.nyr, x.worst_full))

print("\n### 60c.3 年化 > eq(51.08%%) 且 Calmar > eq(1.149) 的因子")
hi = S[(S.ann > 51.08) & (S['cal'] > 1.149)].sort_values('cal', ascending=False)
print("  个数 %d / %d" % (len(hi), len(S)))
for _, x in hi.iterrows():
    print("  %-10s 年化 %7.2f%% 回撤 %8.2f%% Calmar %.3f corr(eq) %+.3f 正年 %d/%d 最差完年 %+.2f%%" % (
        x.fac, x.ann, x.dd, x['cal'], x.corr_eq, x.posy, x.nyr, x.worst_full))

print("\n### 60c.4 corr(eq) 分布（判据 #76 门槛 0.45）")
print(S.corr_eq.describe().to_string())
print("  corr(eq) < 0.45 的个数: %d / %d" % ((S.corr_eq < 0.45).sum(), len(S)))
print("  ⇒ A 股多头因子腿若真与 eq 同源，corr 应集中在 0.5~0.9；若集中在 0.3~0.7 属同一 beta 族")

print("\n### 60c.5 与 eq 回撤窗口内表现（越低越好，错配腿应>0）")
for _, x in S.sort_values('cal', ascending=False).head(8).iterrows():
    print("  %-10s eq回撤窗口内平均 %+7.2f%%" % (x.fac, x.win))

S.to_csv('data/stock/_r5xaq_alpha158_fix.csv', index=False, encoding='utf-8')
print("\n67 done")
