# -*- coding: utf-8 -*-
"""ens9 + 指数期权保护（诚实版）——put 买在真实基准上，不是买在组合上。

## 与 ens9_option_protection.py 的区别（关键）

上一版把 put 直接买在**组合净值**上，等效于"存在一个以本组合为标的的期权"——
现实中没有。真实可买的是**指数期权**：
  - 中证1000 股指期权 MO：乘数 100 元/点，一手名义 ≈ 60 万 → **5 万账户买不了**；
  - 500ETF 期权（510500）/ 300ETF 期权：一手 = 10000 份，名义 5~7 万，**5 万可买**。
所以标的必然是 ETF/指数，与组合之间存在两层损耗：
  ① **β 缺口**：组合对中证1000 β=0.547 → 覆盖组合需要 `1/β ≈ 1.83 倍`名义，
     权利金也同步放大 1.83 倍；
  ② **基差风险**：R²=0.288 → 组合跌幅里只有约 29% 能被指数涨跌解释，
     剩下 71% 是特质/风格，**指数 put 一分钱不赔**。

## 口径

- 标的 = 引擎返回的 `bench`（中证1000）日收盘。
- 每期开仓：`units = mult × nav[t0] / bench[t0]`，行权价 `K = k × bench[t0]`。
- 权利金与每日 mark 都用 BS，`iv = 基准已实现波动 × iv_mult`（基准波动远高于
  组合波动，这是成本的真相）。
- `mult` 扫描 1.0（等名义）/ 1.83（β 匹配）/ 2.5（过度对冲压力档）。
- 权利金从 s0.8 的闲置现金支付。

## 判据

`s0.8 + 打新/现金端(+2.4pp)` 的年化需 ≥40% 且回撤 ≤20%。
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.data.panel import load_pred_scores
from core.engine import run_backtest
from ens9_option_protection import BASE, FULL, bs_call, bs_put, metrics

UNCOUNTED = 2.4      # 打新 +2.0 + 现金端 +0.4


def protect_index(nav: pd.Series, bench: pd.Series, k_put: float,
                  iv_mult: float, mult: float, tenor: int = 3,
                  k_call: float | None = None) -> pd.Series:
    """put 买在基准指数上，名义 = mult × 组合净值。返回调整后组合净值。"""
    idx = nav.index
    b = bench.reindex(idx).ffill()
    ret = b.pct_change()
    sig = ret.rolling(250, min_periods=60).std() * math.sqrt(252)
    sig = sig.bfill().fillna(0.25).clip(0.10, 1.50)

    key = idx.year * 100 + ((idx.month - 1) // tenor + 1)
    roll = pd.Series(idx, index=idx).groupby(key).first().tolist()
    pos = {d: i for i, d in enumerate(idx)}

    delta = np.zeros(len(idx))
    carry = 0.0
    for j, d0 in enumerate(roll):
        i0 = pos[d0]
        i1 = pos[roll[j + 1]] if j + 1 < len(roll) else len(idx) - 1
        if i1 <= i0:
            continue
        B0 = float(b.iloc[i0])
        N = float(nav.iloc[i0])
        if B0 <= 0 or N <= 0:
            continue
        units = mult * N / B0                   # 期权"份数"（每份对应 1 点指数）
        iv = float(sig.iloc[i0]) * iv_mult
        days = (idx[i1] - idx[i0]).days or 30
        T_full = days / 365.0
        prem = bs_put(1.0, k_put, T_full, iv) * B0 * units
        recv = 0.0
        if k_call is not None:
            recv = bs_call(1.0, k_call, T_full, iv) * B0 * units
        for i in range(i0, i1 + 1):
            T_rem = max((idx[i1] - idx[i]).days, 0) / 365.0
            S = float(b.iloc[i]) / B0
            v = bs_put(S, k_put, T_rem, iv) * B0 * units
            if k_call is not None:
                v -= bs_call(S, k_call, T_rem, iv) * B0 * units
            delta[i] = carry + (v - prem + recv)
        carry = delta[i1]
    return nav + pd.Series(delta, index=idx)


def main() -> int:
    print("加载面板...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))
    ef = panel_to_engine_frame(panel, asset_type="stock")
    ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    ef = ef.dropna(subset=["code"])
    del panel
    ens = load_pred_scores(channel="ens9")
    res = run_backtest(ef, codes=[str(c) for c in ens.columns], factor="pred",
                       ascending=False, start=FULL[0], end=FULL[1],
                       external_scores=ens, position_scale=0.8, **BASE)
    nav, bench = res["nav"], res["bench"]
    b0 = metrics(nav)
    print("基线 s0.8: %.2f%% / 夏普 %.3f / 波动 %.2f%% / 回撤 %.2f%% / Calmar %.3f "
          "/ 最差年 %.2f%% / 正年 %d/%d"
          % (b0["年化"], b0["夏普"], b0["波动"], b0["回撤"], b0["Calmar"],
             b0["最差年"], b0["正年"], b0["总年"]), flush=True)
    bret = bench.pct_change()
    print("基准波动 %.2f%%（组合 %.2f%%，比值 %.2f → 这是期权成本的真正乘数）"
          % (bret.std() * math.sqrt(252) * 100, b0["波动"],
            (bret.std() * math.sqrt(252) * 100) / b0["波动"]), flush=True)

    rows = []
    for mult in (1.0, 1.83, 2.5):
        for tenor in (1, 3, 6):
            for ivm in (1.10, 1.25, 1.40):
                for k in (1.00, 0.95, 0.90, 0.85):
                    p = protect_index(nav, bench, k, ivm, mult, tenor)
                    if (p <= 0).any():
                        print("  [skip] mult=%4.2f %dM put%3.0f iv=%.2f 净值归零"
                              % (mult, tenor, k * 100, ivm), flush=True)
                        continue
                    m = metrics(p)
                    if not m:
                        continue
                    rows.append(dict(mult=mult, tenor=tenor, iv=ivm,
                                      strike=k * 100,
                                     **{x: m[x] for x in ("年化", "夏普",
                                        "波动", "回撤", "Calmar", "最差年",
                                        "正年", "总年")}))
    df = pd.DataFrame(rows)
    out = Path("data/stock/ens9_index_put.parquet")
    df.to_parquet(out, index=False)
    print("\n落盘 %s (%d 行)\n" % (out, len(df)), flush=True)

    # 只看 iv=1.25（保守）档，按 Calmar 排
    for ivm in (1.10, 1.25, 1.40):
        sub = df[df["iv"] == ivm].sort_values("Calmar", ascending=False).head(6)
        print("──── iv_mult=%.2f 的 Top6（按 Calmar）────" % ivm, flush=True)
        for _, r in sub.iterrows():
            print("  mult=%4.2f %dM put%3.0f  年化 %6.2f%% (+2.4=%.2f%%) "
                  "夏普 %5.3f 回撤 %7.2f%% Calmar %5.3f 最差年 %6.2f%% 正年 %d/%d"
                  % (r["mult"], r["tenor"], r["strike"], r["年化"],
                     r["年化"] + UNCOUNTED, r["夏普"], r["回撤"], r["Calmar"],
                     r["最差年"], r["正年"], r["总年"]), flush=True)
        print(flush=True)

    print("########## 目标判据：年化(含+2.4) >= 40% 且 回撤 <= -20% ##########",
          flush=True)
    hit = df[(df["年化"] + UNCOUNTED >= 40.0) & (df["回撤"] >= -20.0)]
    if len(hit):
        for _, r in hit.sort_values("Calmar", ascending=False).iterrows():
            print("  [OK] mult=%4.2f %dM put%3.0f iv=%.2f  年化 %.2f%% 回撤 %.2f%% "
                  "Calmar %.3f 最差年 %.2f%% 正年 %d/%d"
                  % (r["mult"], r["tenor"], r["strike"], r["iv"],
                     r["年化"] + UNCOUNTED, r["回撤"], r["Calmar"],
                     r["最差年"], r["正年"], r["总年"]), flush=True)
        print("\n  达标 %d 组" % len(hit), flush=True)
    else:
        print("  0 组达标", flush=True)
        best = df.loc[(df["年化"] + UNCOUNTED - 2.0 * df["回撤"].abs()).idxmax()]
        print("  最优折中：mult=%.2f %dM put%.0f iv=%.2f → %.2f%% / %.2f%%"
              % (best["mult"], best["tenor"], best["strike"], best["iv"],
                 best["年化"] + UNCOUNTED, best["回撤"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
