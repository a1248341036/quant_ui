"""ROUND 5k-2: 商品期货「反转」方向 —— 截面动量 12 组全负且正年 0/7，
反手测反转（长输家 / 空赢家），并加调仓频率控制成本。

动机：§B 的截面动量在 4 个 lookback x 3 个 k 上全负，L>=60 的 9 组正年 0/7。
如此一致的反向不是噪声 —— 若真是系统性反向，反手就是 alpha。
中国商品期货的短期截面反转是有文献支持的（与美股截面动量相反）。

同时给「调仓频率」旋钮，因为截面反转的换手极高，日频重排会被成本吃干。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FUT = ROOT / "data" / "futures" / "fut_main.parquet"
NAV_CACHE = ROOT / "data" / "stock" / "ens9_base_s08.parquet"
OUT = ROOT / "data" / "stock" / "_r5k_rev.txt"

START, END = "2020-11-24", "2026-11-24"
COST_ROUND = 4e-4
MIN_VOL_LOT = 50_000
VOL_TARGET = 0.15

lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    lines.append(msg)


def metrics(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 30:
        return {}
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
                最差年=yearly.min() * 100, 正年=int((yearly > 0).sum()),
                总年=len(yearly), 逐年=yearly)


def half_gap(nav: pd.Series) -> float:
    nav = nav.dropna()
    h = len(nav) // 2
    a = nav.iloc[:h].iloc[-1] / nav.iloc[:h].iloc[0] - 1
    b = nav.iloc[h:].iloc[-1] / nav.iloc[h:].iloc[0] - 1
    return abs(a - b) * 100


def show(tag: str, nav: pd.Series) -> dict:
    m = metrics(nav)
    if not m:
        log(f"{tag}: <too short>")
        return {}
    log(f"{tag} | 年化 {m['年化']:6.2f}% | 夏普 {m['夏普']:.3f} | 波动 {m['波动']:5.2f}% "
        f"| 回撤 {m['回撤']:7.2f}% | Calmar {m['Calmar']:.3f} | 最差年 {m['最差年']:6.2f}% "
        f"| 正年 {m['正年']}/{m['总年']} | 半区差 {half_gap(nav):6.2f}pp")
    return m


def to_nav(ret: pd.Series) -> pd.Series:
    return (1 + ret.fillna(0)).cumprod()


# ---------------------------------------------------------------- data
raw = pd.read_parquet(FUT)
raw["ex"] = raw["name_ex"].str.split(":").str[0]
comm = raw[(raw["ex"] != "cffex") &
           (raw["date"] >= START) & (raw["date"] <= END)]
close = comm.pivot(index="date", columns="symbol", values="close")
volm = comm.pivot(index="date", columns="symbol", values="volume")
nd = close.shape[0]
keep = [c for c in close.columns
        if volm[c].mean() >= MIN_VOL_LOT and close[c].notna().mean() >= 0.5]
close = close[keep]
log(f"池 {close.shape[1]} 合约 / {nd} 日 / {close.index.min().date()}~{close.index.max().date()}")
r = close.pct_change()


def _finish(w: pd.DataFrame, vol_target: float | None = VOL_TARGET,
            cost: float = COST_ROUND) -> tuple[pd.Series, float]:
    w = w.fillna(0.0)
    hist = (w.shift(1) * r).sum(axis=1).rolling(60, min_periods=40).std() * math.sqrt(252)
    hist = hist.shift(1)
    if vol_target is not None:
        w = w.mul((vol_target / hist.clip(lower=0.02)).clip(upper=3.0), axis=0)
    w = w.fillna(0.0)
    w_prev = w.shift(1).fillna(0.0)
    port = (w_prev * r.shift(-1)).sum(axis=1)
    turn = (w - w.shift(1)).abs().sum(axis=1).fillna(0.0)
    port = port - turn * cost
    return port.iloc[:-1], float(turn.sum())


def xs_ret(look: int, k: int, hold: int, reverse: bool,
           vol_target: float | None = VOL_TARGET,
           cost: float = COST_ROUND) -> tuple[pd.Series, float]:
    """截面动量/反转。hold = 每隔多少交易日重排一次权重（期间权重不变）。"""
    mom = close / close.shift(look) - 1
    rk = mom.rank(axis=1, pct=True)
    n_act = mom.notna().sum(axis=1).replace(0, np.nan)
    frac = (k / n_act).clip(upper=0.5)
    long_mask = rk.ge((1 - frac).values[:, None])
    short_mask = rk.le(frac.values[:, None])
    if reverse:
        long_mask, short_mask = short_mask, long_mask
    w = pd.DataFrame(0.0, index=rk.index, columns=rk.columns)
    w = w.mask(long_mask, 1.0).mask(short_mask, -1.0)
    w = w.where(mom.notna(), 0.0)
    gross = w.abs().sum(axis=1).replace(0, np.nan)
    w = w.div(gross, axis=0)
    if hold > 1:
        # 只在每 hold 日更新一次，其余日期沿用上一次的权重
        mask = np.zeros(len(w), dtype=bool)
        mask[::hold] = True
        cond = pd.DataFrame(np.repeat(mask[:, None], w.shape[1], axis=1),
                            index=w.index, columns=w.columns)
        w = w.where(cond, np.nan).ffill().fillna(0.0)
    return _finish(w, vol_target, cost)


# ---------------------------------------------------------------- §A 反转
log()
log("=" * 100)
log("§A 截面反转（长输家 / 空赢家）× 调仓频率")
log("=" * 100)
log("hold=1 日频重排（成本最重）, hold=5 周频, hold=20 月频；vol_target=15%")
best = None
for hold in (1, 5, 20):
    log(f"\n-- hold={hold} 日 --")
    for look in (5, 10, 20, 60, 120, 250):
        for k in (5, 10, 20):
            ret, turn = xs_ret(look, k, hold, reverse=True)
            tag = f"REV L={look:3d} k={k:2d} hold={hold:2d} 换手{turn:6.1f}x"
            m = show(tag, to_nav(ret))
            if m and (best is None or m["Calmar"] > best[0]):
                best = (m["Calmar"], look, k, hold, to_nav(ret), ret)

log(f"\n反转最优: L={best[1]} k={best[2]} hold={best[3]}  Calmar {best[0]:.3f}")

# ---------------------------------------------------------------- §B 对照：动量
log()
log("=" * 100)
log("§B 同参数对照（动量方向），验证「反转优于动量」不是同一批噪声")
log("=" * 100)
for hold in (5, 20):
    for look in (20, 60, 250):
        ret_m, _ = xs_ret(look, 10, hold, reverse=False)
        ret_v, _ = xs_ret(look, 10, hold, reverse=True)
        mm = metrics(to_nav(ret_m))
        mv = metrics(to_nav(ret_v))
        log(f"hold={hold:2d} L={look:3d} k=10 | 动量 年化 {mm['年化']:7.2f}% 夏普 {mm['夏普']:+.3f} "
            f"| 反转 年化 {mv['年化']:7.2f}% 夏普 {mv['夏普']:+.3f} "
            f"| 差 {mv['年化'] - mm['年化']:+7.2f}pp")

# ---------------------------------------------------------------- §C 逐年
log()
log("=" * 100)
log("§C 反转最优档逐年")
log("=" * 100)
m_b = metrics(best[4])
log("反转 逐年: " + " / ".join(f"{y}:{v*100:+.1f}%" for y, v in m_b["逐年"].items()))
ens9 = pd.read_parquet(NAV_CACHE)["nav"]
m_e = metrics(ens9)
log("ens9 逐年: " + " / ".join(f"{y}:{v*100:+.1f}%" for y, v in m_e["逐年"].items()))

# ---------------------------------------------------------------- §D 组合
log()
log("=" * 100)
log("§D 与 ens9 组合")
log("=" * 100)
ce = pd.concat([best[5].rename("rev"), ens9.pct_change().rename("ens9")],
               axis=1).dropna()
rho = ce["rev"].corr(ce["ens9"])
log(f"重叠 {len(ce)} 日, corr = {rho:+.3f}")
for w in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
    show(f"w_rev={w:4.0%}", to_nav((1 - w) * ce["ens9"] + w * ce["rev"]))

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nlog -> {OUT}")
