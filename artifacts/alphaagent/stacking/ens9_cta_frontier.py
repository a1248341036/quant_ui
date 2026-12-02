"""ROUND 5k-3: 商品截面反转 × 仓位 × 打新 的完整前沿，检验 40%/20% 是否可达。

两步近似（明确标注，因为只缓存了 s0.8 的 NAV）：
1. 仓位用「日收益线性缩放 + 剩余现金计息」建模：s=1 是 s0.8 NAV 的 1/0.8 倍口径，
   即 total = s * (w*rev + (1-w)*ens9) + (1-s)*cash。这是**近似**，
   不是引擎重跑（引擎在不同 scale 下实际持仓不同，见 position_curve 文档的非单调性）。
2. 打新按绝对 pp 平移（与仓位解耦）：主板股票 +2.00pp、转债 +1.56pp，合计 +3.56pp。
3. 现金端用 511880 实测 1.449%/年。

判据：年化 >= 40% 且 |回撤| <= 20%。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STACK = ROOT / "artifacts" / "alphaagent" / "stacking"
sys.path.insert(0, str(STACK))

NAV_CACHE = ROOT / "data" / "stock" / "ens9_base_s08.parquet"
FUT = ROOT / "data" / "futures" / "fut_main.parquet"
OUT = ROOT / "data" / "stock" / "_r5k_frontier.txt"

CASH_YR = 0.01449
IPO_PP = 2.00 + 1.56      # 主板股票打新 + 转债打新（绝对 pp，与仓位解耦）
COST_ROUND = 4e-4
MIN_VOL_LOT = 50_000
START, END = "2020-11-24", "2026-11-24"

lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    lines.append(msg)


def metrics(nav: pd.Series) -> dict:
    nav = nav.dropna()
    ret = nav.pct_change().dropna()
    yrs = len(nav) / 252.0
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    vol = ret.std() * math.sqrt(252)
    dd = (nav / nav.cummax() - 1).min()
    yearly = nav.groupby(nav.index.year).apply(
        lambda s: s.iloc[-1] / s.iloc[0] - 1 if len(s) > 1 else np.nan)
    return dict(年化=ann * 100, 夏普=ann / vol if vol > 0 else np.nan,
                波动=vol * 100, 回撤=dd * 100,
                Calmar=(ann * 100) / abs(dd * 100) if dd else np.nan,
                最差年=yearly.min() * 100, 正年=int((yearly > 0).sum()))


# ---------------------------------------------------------------- 反转腿
raw = pd.read_parquet(FUT)
raw["ex"] = raw["name_ex"].str.split(":").str[0]
comm = raw[(raw["ex"] != "cffex") & (raw["date"] >= START) & (raw["date"] <= END)]
close = comm.pivot(index="date", columns="symbol", values="close")
volm = comm.pivot(index="date", columns="symbol", values="volume")
keep = [c for c in close.columns
        if volm[c].mean() >= MIN_VOL_LOT and close[c].notna().mean() >= 0.5]
close = close[keep]
r = close.pct_change()

LOOK, K, HOLD, VT = 250, 20, 5, 0.15     # 反转最优档（§A 的全网格最优点）
mom = close / close.shift(LOOK) - 1
rk = mom.rank(axis=1, pct=True)
n_act = mom.notna().sum(axis=1).replace(0, np.nan)
frac = (K / n_act).clip(upper=0.5)
w = pd.DataFrame(0.0, index=rk.index, columns=rk.columns)
w = w.mask(rk.le(frac.values[:, None]), 1.0)      # 反转：长输家
w = w.mask(rk.ge((1 - frac).values[:, None]), -1.0)  # 空赢家
w = w.where(mom.notna(), 0.0)
w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0)
cond = pd.DataFrame(np.repeat((np.arange(len(w)) % HOLD == 0)[:, None],
                              w.shape[1], axis=1), index=w.index, columns=w.columns)
w = w.where(cond, np.nan).ffill().fillna(0.0)
hist = (w.shift(1) * r).sum(axis=1).rolling(60, min_periods=40).std() * math.sqrt(252)
w = w.mul((VT / hist.shift(1).clip(lower=0.02)).clip(upper=3.0), axis=0).fillna(0.0)
rev = ((w.shift(1).fillna(0.0) * r.shift(-1)).sum(axis=1)
       - (w - w.shift(1)).abs().sum(axis=1).fillna(0.0) * COST_ROUND).iloc[:-1]

ens9 = pd.read_parquet(NAV_CACHE)["nav"]
ce = pd.concat([rev.rename("rev"), ens9.pct_change().rename("ens9")], axis=1).dropna()
log(f"反转腿 L={LOOK} k={K} hold={HOLD} vt={VT:.0%}；重叠 {len(ce)} 日；"
    f"corr = {ce['rev'].corr(ce['ens9']):+.3f}")
m_rev = metrics((1 + ce["rev"]).cumprod())
log(f"反转腿单独: 年化 {m_rev['年化']:.2f}% / 夏普 {m_rev['夏普']:.3f} / "
    f"回撤 {m_rev['回撤']:.2f}% / Calmar {m_rev['Calmar']:.3f}")

cash_r = CASH_YR / 252.0
log(f"\n打新绝对加成 +{IPO_PP:.2f}pp；现金端 {CASH_YR:.3%}/年")

# ---------------------------------------------------------------- 前沿
log()
log("=" * 118)
log("§A 仓位 s × 反转权重 w 前沿（含打新与现金）")
log("=" * 118)
log(f"{'s':>5s} {'w':>5s} | {'年化':>8s} {'夏普':>7s} {'波动':>7s} {'回撤':>8s} "
    f"{'Calmar':>7s} {'最差年':>8s} | 两判据")
rows = []
for s in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2):
    for wr in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
        ret = s * ((1 - wr) * ce["ens9"] + wr * ce["rev"]) + (1 - s) * cash_r
        nav = (1 + ret).cumprod()
        m = metrics(nav)
        ann = m["年化"] + IPO_PP          # 打新按绝对 pp 平移
        cal = ann / abs(m["回撤"])
        ok = (ann >= 40) and (abs(m["回撤"]) <= 20)
        rows.append(dict(s=s, w=wr, 年化=ann, 夏普=m["夏普"], 波动=m["波动"],
                         回撤=m["回撤"], Calmar=cal, 最差年=m["最差年"], ok=ok))
        log(f"{s:5.2f} {wr:5.2f} | {ann:7.2f}% {m['夏普']:7.3f} {m['波动']:6.2f}% "
            f"{m['回撤']:7.2f}% {cal:7.3f} {m['最差年']:7.2f}% | "
            f"{'★ 双过' if ok else ''}")
df = pd.DataFrame(rows)

log()
log("=" * 118)
log("§B 结论查表")
log("=" * 118)
log(f"Calmar 最高的 6 组:")
log(df.nlargest(6, "Calmar")[["s", "w", "年化", "回撤", "Calmar", "最差年"]]
    .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

log(f"\n年化 >= 40% 且回撤最小的配置:")
sub = df[df["年化"] >= 40]
if len(sub):
    log(sub.nlargest(3, "回撤")[["s", "w", "年化", "回撤", "Calmar"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
log(f"\n回撤 <= 20% 且年化最高的配置:")
sub2 = df[df["回撤"].abs() <= 20]
if len(sub2):
    log(sub2.nlargest(3, "年化")[["s", "w", "年化", "回撤", "Calmar"]]
        .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

log(f"\n双判据通过组数: {int(df['ok'].sum())} / {len(df)}")
if df["ok"].any():
    log(df[df["ok"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# 沿 Calmar 最优点看是否随 s 单调（判断是不是纯噪声）
log("\n沿 w=0.30 的 s 扫描（看 Calmar 是否单峰）：")
log(df[df["w"] == 0.30][["s", "年化", "回撤", "Calmar", "最差年"]]
    .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
log("\n沿 s=0.8 的 w 扫描：")
log(df[df["s"] == 0.8][["w", "年化", "回撤", "Calmar", "夏普"]]
    .to_string(index=False, float_format=lambda v: f"{v:.3f}"))

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nlog -> {OUT}")

