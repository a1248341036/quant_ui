"""第 5n 轮 v4：v3 的「+4.27pp」是不是再平衡频率红利？

v3 结果：把 s0.8 的现金从 511880(1.449%) 换成 511260 十年国债(3.68%)，
s=0.40 档得 21.10%/−18.79%，比同档纯现金版 16.83%/−19.56% 高 **+4.27pp**。
拆开来只有 0.6×(3.68−1.449)=**+1.34pp** 来自票息，剩下 **+2.9pp 必然来自再平衡**。

再平衡溢价是真东西，但它对频率极敏感、且依赖股票均值回复。本脚本扫四档频率：
monthly / quarterly / semiannual / annual / buy-and-hold（买入后不再平衡）。
若溢价只在 monthly 出现，则它是频率红利而非可交易 edge（与第 ⑩⑪ 条同源）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "stock" / "_r5n_v4.txt"
LEG_CACHE = ROOT / "data" / "etf" / "_bond_gold_sina.parquet"
CASH_YR = 0.01449
S_BASE = 0.8

log_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def metrics(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 250:
        return {}
    r = nav.pct_change().dropna()
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    dd = float((nav / nav.cummax() - 1).min())
    yr = nav.groupby(nav.index.year).apply(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    half = len(nav) // 2
    h1 = nav.iloc[half] / nav.iloc[0] - 1
    h2 = nav.iloc[-1] / nav.iloc[half] - 1
    return dict(ann=ann * 100, vol=vol * 100, shp=(r.mean() * 252) / vol if vol > 0 else 0.0,
                dd=dd * 100, calmar=(ann * 100) / abs(dd * 100), worst=yr.min() * 100,
                halfdiff=abs(h1 - h2) * 100, yr=yr, ratio=vol * 100 / abs(dd * 100))


def two_leg(r_eq: pd.Series, r_cash: pd.Series, s: float, freq: str) -> pd.Series:
    """两腿月度/季度/半年/年度再平衡；freq='hold' = 买入后不再平衡。"""
    df = pd.concat({"e": r_eq, "c": r_cash}, axis=1).fillna(0.0)
    per = {"monthly": "M", "quarterly": "Q", "semiannual": "2Q", "annual": "Y"}[freq] \
        if freq != "hold" else None
    key = df.index.to_period(per).to_numpy() if per else None
    ev = np.zeros(len(df))
    ev[0] = s
    cv = np.zeros(len(df))
    cv[0] = 1 - s
    for i in range(1, len(df)):
        ev[i] = ev[i - 1] * (1 + df["e"].iloc[i])
        cv[i] = cv[i - 1] * (1 + df["c"].iloc[i])
        if per is not None and key[i] != key[i - 1]:
            tot = ev[i] + cv[i]
            ev[i], cv[i] = tot * s, tot * (1 - s)
    return pd.Series(ev + cv, index=df.index)


def main() -> int:
    log("=" * 104)
    log("第 5n 轮 v4：+4.27pp 的来源分解 —— 票息 还是 再平衡溢价？")
    log("=" * 104)

    bdf = pd.read_parquet(ROOT / "data" / "stock" / "ens9_base_s08.parquet")
    bdf.index = pd.to_datetime(bdf.index)
    base = bdf["nav"].sort_index()
    r_base = base.pct_change().fillna(0.0)
    r_cash513 = pd.Series(CASH_YR / 252.0, index=base.index)
    r_eq = (r_base - (1 - S_BASE) * r_cash513) / S_BASE

    legs = pd.read_parquet(LEG_CACHE)
    b260 = legs[legs["code"] == "sh511260"].set_index("date")["close"].sort_index()
    r_bond = b260.pct_change().reindex(base.index).fillna(0.0)

    s_grid = (0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.80)

    for freq, label in (("monthly", "月度"), ("quarterly", "季度"),
                        ("semiannual", "半年"), ("annual", "年度"), ("hold", "不再平衡")):
        log(f"\n【再平衡频率 = {label}】现金放十年国债 ETF")
        log(f"{'s':>5}{'年化':>8}{'夏普':>7}{'波动':>8}{'回撤':>8}{'Calmar':>8}{'最差年':>8}{'半区差':>7}")
        for s in s_grid:
            m = metrics(two_leg(r_eq, r_bond, s, freq))
            if not m:
                continue
            log(f"{s:>5.2f}{m['ann']:>7.2f}%{m['shp']:>7.3f}{m['vol']:>7.2f}%{m['dd']:>7.2f}%"
                f"{m['calmar']:>8.3f}{m['worst']:>7.2f}%{m['halfdiff']:>7.2f}")

    log("\n【对照：现金放 511880（1.449%），同 s 网格 · 月度】")
    log(f"{'s':>5}{'年化':>8}{'回撤':>8}{'Calmar':>8}")
    for s in s_grid:
        m = metrics(two_leg(r_eq, r_cash513, s, "monthly"))
        if m:
            log(f"{s:>5.2f}{m['ann']:>7.2f}%{m['dd']:>7.2f}%{m['calmar']:>8.3f}")

    # 票息分解：把债券腿的收益换成常数 3.68%/yr，再平衡照做
    log("\n【分解：把债券腿换成「固定 3.68%/yr 无波动」→ 只剩票息 + 再平衡，没有债券自身波动】")
    r_flat = pd.Series(0.0368 / 252.0, index=base.index)
    log(f"{'s':>5}{'真实债券 年化':>14}{'常数3.68% 年化':>16}{'债券自身波动贡献':>18}")
    for s in (0.30, 0.40, 0.50, 0.60, 0.80):
        a = metrics(two_leg(r_eq, r_bond, s, "monthly"))
        b = metrics(two_leg(r_eq, r_flat, s, "monthly"))
        if a and b:
            log(f"{s:>5.2f}{a['ann']:>13.2f}%{b['ann']:>15.2f}%{a['ann']-b['ann']:>17.2f}")

    log("\n【结论判据】")
    log("  · 若各频率年化接近（差 <1pp）⇒ 票息是真收益，可执行；")
    log("  · 若只有月度显著更高 ⇒ 是频率红利，与第 ⑩⑪ 条同源，不可当 edge。")

    OUT.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n[written] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
