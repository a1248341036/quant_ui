# -*- coding: utf-8 -*-
"""ens9 + 期权保护（protective put / collar）——5 万账户唯一可用的「组合外削 beta」工具。

## 为什么开这一条

第 16~19 条已封死：选股层改不动回撤（⑬）、执行层已用满（集合竞价）、
资产族换到 ETF/转债都降不了 `波动/回撤`（⑰⑲）。
唯一通过全部判据的 β 对冲被 **IM 一手 120 万名义 → 需 ≈219 万账户** 挡住。

**但期权买方不受名义约束**：买 1 张 500ETF 期权 = 10000 份 × ~6 元 ≈ 6 万名义，
权利金仅 2~4%（1200~2400 元）。**5 万账户完全买得起。**
这是「在组合外削掉 beta」在 5 万档的唯一实现路径，此前从未测算。

## 关键对照（决定这条值不值得做）

  ens9 s0.8 无保护      38.86% / -37.26% / Calmar 1.043
  ens9 s0.4 降仓位      16.83% / -19.56% / Calmar 0.861   ← 5 万现有的「低回撤」答案

**判据：若「s0.8 + 保护」在回撤 ≈-20% 时的年化 > 19.2%（s0.4 加打新/现金端后的值），
期权保护就是真改进；否则不如直接降仓位。** 这个门槛很低，值得一试。

## 口径（诚实优先）

- 净值来自**真引擎**：ens9 + top10 + monthly + 集合竞价 + `reject_fallback`。
- 期权价格用 **Black-Scholes**（r=0）按**实际 250 日已实现波动**定价，
  IV = 已实现波动 × `iv_mult`（默认 1.10，即隐含波动比已实现高 10%；
  再测 1.25 作压力档）。**这是模型价不是盘口价**，边界里必须写明。
- 权利金从 **s0.8 的闲置现金**支付（s0.8 实际仓位约 86%，有 ~14% 现金），
  不改股票暴露 → 不会因为买期权而少买股票。
- 每日按剩余期限 mark-to-market（不是到期才结算），所以回撤路径是真实的。
- 滚动：每月首个交易日换月，名义 = 当日净值。
- collar 变体：买 put + 卖 call（同期限），用 call 权利金抵 put 成本。

## 变量

  行权价 K ∈ {100% 平值, 95%, 90%, 85%, 80%}（相对开仓时净值）
  iv_mult ∈ {1.10, 1.25}
  collar：卖 call 于 K_c = 115% / 110%（仅对 90/95 put 测）
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.data.panel import load_pred_scores
from core.engine import run_backtest

FULL = ("2020-11-24", "2026-11-24")
CAP = 50000.0
BASE = dict(
    capital=CAP, warmup_days=25, amount_q=0.0, max_participation=0.10,
    limit_flags=True, reject_fallback=True, min_commission=5.0,
    freq="monthly", spread_bps=0.0, slippage_bps=5.0, impact_coef=0.2,
    top_n=10,
)


# ---------------------------------------------------------------- BS
def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_put(S: float, K: float, T: float, sig: float) -> float:
    if T <= 0 or sig <= 0:
        return max(K - S, 0.0)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / sq
    return K * _ncdf(-(d1 - sq)) - S * _ncdf(-d1)


def bs_call(S: float, K: float, T: float, sig: float) -> float:
    if T <= 0 or sig <= 0:
        return max(S - K, 0.0)
    sq = sig * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * sig * sig * T) / sq
    return S * _ncdf(d1) - K * _ncdf(d1 - sq)


# ---------------------------------------------------------------- metrics
def metrics(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 30:
        return {}
    ret = nav.pct_change().dropna()
    yrs = len(nav) / 252.0
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    vol = ret.std() * math.sqrt(252)
    sharpe = ann / vol if vol > 0 else np.nan
    dd = (nav / nav.cummax() - 1).min()
    yearly = nav.groupby(nav.index.year).apply(
        lambda s: s.iloc[-1] / s.iloc[0] - 1 if len(s) > 1 else np.nan)
    return dict(年化=ann * 100, 夏普=sharpe, 波动=vol * 100, 回撤=dd * 100,
                Calmar=(ann * 100) / abs(dd * 100) if dd else np.nan,
                最差年=yearly.min() * 100, 正年=int((yearly > 0).sum()),
                总年=len(yearly), 逐年=yearly)


# ---------------------------------------------------------------- overlay
def protect(nav: pd.Series, k_put: float, iv_mult: float,
            k_call: float | None = None, tenor: int = 1) -> pd.Series:
    """买入全额名义 put（可选同时卖出 call），权利金从闲置现金支付。"""
    nav = nav.copy()
    idx = nav.index
    # 已实现波动（年化，250 日滚动，至少 60 日）
    ret = nav.pct_change()
    sig = ret.rolling(250, min_periods=60).std() * math.sqrt(252)
    sig = sig.bfill().fillna(0.25).clip(0.10, 1.20)

    # 换月日：每月首个交易日
    key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()

    delta = np.zeros(len(idx))          # 期权组合对净值的「水平」贡献
    pos = {d: i for i, d in enumerate(idx)}
    carry = 0.0                         # 已到期各期的累计贡献

    for j, d0 in enumerate(roll):
        i0 = pos[d0]
        if j + 1 < len(roll):
            i1 = pos[roll[j + 1]]
        else:
            i1 = len(idx) - 1
        if i1 <= i0:
            continue
        N = nav.iloc[i0]
        if N <= 0:
            continue
        s = float(sig.iloc[i0])
        iv = s * iv_mult
        days = (idx[i1] - idx[i0]).days or 30
        T_full = days / 365.0
        # 开仓时权利金（净付出）：付出现金、换来等值期权，净财富不变
        prem = bs_put(1.0, k_put, T_full, iv) * N
        recv = 0.0
        if k_call is not None:
            recv = bs_call(1.0, k_call, T_full, iv) * N
        for i in range(i0, i1 + 1):
            T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
            S = nav.iloc[i] / N
            v = bs_put(S, k_put, T_rem, iv) * N
            if k_call is not None:
                v -= bs_call(S, k_call, T_rem, iv) * N
            delta[i] = carry + (v - prem + recv)   # 水平贡献，不是增量
        carry = delta[i1]
    out = nav + pd.Series(delta, index=idx)
    return out


def main() -> int:
    print("加载面板（命中缓存配方）...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel
    ens = load_pred_scores(channel="ens9")
    if ens is None or ens.empty:
        print("ens9 缺失", flush=True)
        return 1

    print("跑引擎取净值（s0.8 / s1.0）...", flush=True)
    res = run_backtest(
        ef, codes=[str(c) for c in ens.columns], factor="pred",
        ascending=False, start=FULL[0], end=FULL[1],
        external_scores=ens, position_scale=0.8, **BASE)
    nav = res["nav"]
    print("  baseline s0.8 净值 %d 日  %s ~ %s"
          % (len(nav), nav.index[0].date(), nav.index[-1].date()), flush=True)
    b = metrics(nav)
    print("  基线: %.2f%% / 夏普 %.3f / 波动 %.2f%% / 回撤 %.2f%% / Calmar %.3f"
          % (b["年化"], b["夏普"], b["波动"], b["回撤"], b["Calmar"]), flush=True)

    rows = []
    for tenor in (1, 3, 6, 12):
      for iv_mult in (1.10, 1.25):
        for k in (1.00, 0.95, 0.90, 0.85, 0.80):
            for kc in (None, 1.15):
                if kc is not None and k not in (0.95, 0.90):
                    continue
                p = protect(nav, k, iv_mult, kc, tenor)
                m = metrics(p)
                if not m:
                    continue
                tag = ("put%3.0f%%" % (k * 100)) if kc is None else \
                      ("put%3.0f/call%3.0f" % (k * 100, kc * 100))
                rows.append(dict(tenor=tenor, iv=iv_mult, 保护=tag, **{x: m[x] for x in
                            ("年化", "夏普", "波动", "回撤", "Calmar",
                             "最差年", "正年", "总年")}))
                print("  %2dM iv=%.2f %-18s 年化 %6.2f%% 夏普 %5.3f 波动 %5.2f%% "
                      "回撤 %7.2f%% Calmar %5.3f 最差年 %6.2f%% 正年 %d/%d"
                      % (tenor, iv_mult, tag, m["年化"], m["夏普"], m["波动"], m["回撤"],
                         m["Calmar"], m["最差年"], m["正年"], m["总年"]),
                      flush=True)

    df = pd.DataFrame(rows)
    out = Path("data/stock/ens9_option_protection.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print("\n落盘 %s (%d 行)" % (out, len(df)), flush=True)

    # ---- 判据：回撤 <= -22% 里年化最高的
    ok = df[df["回撤"] >= -22.0]
    print("\n########## 判据：回撤 <= -22%% 的档位 ##########", flush=True)
    if len(ok):
        t = ok.sort_values("年化", ascending=False).head(8)
        for _, r in t.iterrows():
            print("  %2dM iv=%.2f %-18s 年化 %6.2f%% 回撤 %7.2f%% Calmar %5.3f 最差年 %6.2f%%"
                  % (r["tenor"], r["iv"], r["保护"], r["年化"], r["回撤"], r["Calmar"], r["最差年"]),
                  flush=True)
        print("\n  对照 s0.4 降仓位（+打新/现金端）：年化 19.2%% / 回撤 -19.56%%"
              " / Calmar 0.98", flush=True)
        win = ok[ok["年化"] > 19.2]
        print("  跑赢 s0.4 的档位：%d 个" % len(win), flush=True)
    else:
        print("  无档位达到 -22% 回撤", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
