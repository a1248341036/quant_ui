"""第 5n 轮 v3：把"闲置现金"从 511880(1.449%) 换成国债 ETF，并做 s × bond 二维前沿。

v2 的两处修正：
  ① `delever_ann` 的守卫写成 `tgt <= PC_DD[0]`，而负数越负越小 → 全部落到 16.83% 兜底。
     改为按绝对值比较。
  ② v2 的混合口径是"在 s0.8 的整条 NAV 上叠一层腿"，隐含 **再平衡溢价** 与
     **现金被挤占** 两件事混在一起。本版把它拆清楚：

       base  = s·r_eq + (1−s)·r_cash           (s=0.8, r_cash=511880 1.449%/yr)
       swap  = s·r_eq + (1−s)·r_bond           ← 只把现金换个更贵的货币/债（零新增风险敞口）
       blend = m·base + (1−m)·r_bond           ← v2 的口径（腿吃的是整条 NAV）

     `swap` 才是「免费」的那一档：股票敞口一动没动；`blend` 会把股票敞口一起压低，
     所以它的对照基准是"等回撤纯降仓位"，两列不可混谈。

数据：`data/etf/_bond_gold_sina.parquet`（新浪 ETF 日线，不复权 → 有分红的债券 ETF
收益被低估，方向偏保守）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "stock" / "_r5n_v3.txt"
LEG_CACHE = ROOT / "data" / "etf" / "_bond_gold_sina.parquet"

CASH_YR = 0.01449  # 511880 实测
S_BASE = 0.8

LEGS = {
    "sh511010": "国债ETF(5年)",
    "sh511260": "十年国债ETF",
    "sh518880": "黄金ETF",
}

# 集合竞价 + reject_fallback 实测仓位曲线（docs/ens9_position_curve_20261130.md）
PC_SCALE = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
PC_ANN = np.array([16.83, 22.07, 27.01, 32.25, 38.86, 43.22, 47.35])
PC_DD = np.array([19.56, 25.25, 28.90, 33.22, 37.26, 40.70, 38.62])  # 绝对值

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
                pos=int((yr > 0).sum()), ny=len(yr), halfdiff=abs(h1 - h2) * 100,
                yr=yr, ratio=vol * 100 / abs(dd * 100))


def delever_ann(dd: float) -> float:
    """同回撤下「纯降仓位」的年化（仓位曲线线性插值，绝对值口径）。"""
    t = abs(dd)
    if t <= PC_DD[0]:
        return float(PC_ANN[0])
    if t >= PC_DD[-1]:
        return float(PC_ANN[-1])
    for i in range(len(PC_DD) - 1):
        if PC_DD[i] <= t <= PC_DD[i + 1]:
            f = (t - PC_DD[i]) / (PC_DD[i + 1] - PC_DD[i])
            return float(PC_ANN[i] + f * (PC_ANN[i + 1] - PC_ANN[i]))
    return float(np.nan)


def mrebal(rets: dict[str, pd.Series], weights: dict[str, float], index) -> pd.Series:
    """月度再平衡的多腿 NAV。"""
    df = pd.DataFrame({k: v.reindex(index) for k, v in rets.items()}).fillna(0.0)
    month = df.index.to_period("M").to_numpy()
    vals = {k: np.zeros(len(df)) for k in weights}
    for k, w in weights.items():
        vals[k][0] = w
    for i in range(1, len(df)):
        for k in weights:
            vals[k][i] = vals[k][i - 1] * (1 + df[k].iloc[i])
        if month[i] != month[i - 1]:
            tot = sum(vals[k][i] for k in weights)
            for k, w in weights.items():
                vals[k][i] = tot * w
    return pd.Series(sum(vals[k] for k in weights), index=df.index)


def main() -> int:
    log("=" * 104)
    log("第 5n 轮 v3：闲置现金 → 国债 ETF；以及 s × bond 二维前沿")
    log("=" * 104)

    bdf = pd.read_parquet(ROOT / "data" / "stock" / "ens9_base_s08.parquet")
    bdf.index = pd.to_datetime(bdf.index)
    base = bdf["nav"].sort_index()
    r_base = base.pct_change().fillna(0.0)
    r_cash = pd.Series(CASH_YR / 252.0, index=base.index)
    # 反解纯股票腿：base = s·r_eq + (1−s)·r_cash
    r_eq = (r_base - (1 - S_BASE) * r_cash) / S_BASE

    m0 = metrics(base)
    log(f"\nbase s0.8 {base.index[0].date()}~{base.index[-1].date()} {len(base)} 日："
        f"{m0['ann']:.2f}% / 夏普 {m0['shp']:.3f} / 回撤 {m0['dd']:.2f}% / "
        f"Calmar {m0['calmar']:.3f} / 波动÷回撤 {m0['ratio']:.3f} / 最差年 {m0['worst']:.2f}%")
    log(f"  反解股票腿：{metrics(pd.Series(np.cumprod(1 + r_eq), index=base.index))['ann']:.2f}%"
        f" / 回撤 {metrics(pd.Series(np.cumprod(1 + r_eq), index=base.index))['dd']:.2f}%")

    legs = pd.read_parquet(LEG_CACHE)
    r_leg: dict[str, pd.Series] = {}
    for code in LEGS:
        s = legs[legs["code"] == code].set_index("date")["close"].sort_index()
        r_leg[code] = s.pct_change().reindex(base.index).fillna(0.0)

    # ---------- §A 现金替换：股票敞口完全不动 ----------
    log("\n【§A 把 s0.8 里那 20% 现金从 511880(1.449%) 换成债券 ETF（股票敞口不动）】")
    log(f"{'换成':<16}{'年化':>8}{'夏普':>7}{'波动':>8}{'回撤':>8}{'Calmar':>8}"
        f"{'波动÷回撤':>9}{'最差年':>8}{'半区差':>7}{'Δ年化':>8}")
    log(f"{'（现状 511880）':<16}{m0['ann']:>7.2f}%{m0['shp']:>7.3f}{m0['vol']:>7.2f}%"
        f"{m0['dd']:>7.2f}%{m0['calmar']:>8.3f}{m0['ratio']:>9.3f}{m0['worst']:>7.2f}%"
        f"{m0['halfdiff']:>7.2f}{0.0:>+8.2f}")
    for code, name in LEGS.items():
        nav = mrebal({"eq": r_eq, "cash": r_leg[code]},
                     {"eq": S_BASE, "cash": 1 - S_BASE}, base.index)
        m = metrics(nav)
        log(f"{name:<16}{m['ann']:>7.2f}%{m['shp']:>7.3f}{m['vol']:>7.2f}%{m['dd']:>7.2f}%"
            f"{m['calmar']:>8.3f}{m['ratio']:>9.3f}{m['worst']:>7.2f}%{m['halfdiff']:>7.2f}"
            f"{m['ann']-m0['ann']:>+8.2f}")

    # ---------- §B s × bond 二维前沿：现金全部用十年国债 ----------
    log("\n【§B 现金全部放十年国债 ETF：s × (1−s) 前沿】")
    log(f"{'s':>5}{'年化':>8}{'夏普':>7}{'波动':>8}{'回撤':>8}{'Calmar':>8}{'波动÷回撤':>9}"
        f"{'最差年':>8}{'半区差':>7}{'等回撤纯降仓':>12}{'增益':>8}")
    rows = []
    for s in (0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0):
        nav = mrebal({"eq": r_eq, "cash": r_leg["sh511260"]},
                     {"eq": s, "cash": 1 - s}, base.index)
        m = metrics(nav)
        ref = delever_ann(m["dd"])
        log(f"{s:>5.2f}{m['ann']:>7.2f}%{m['shp']:>7.3f}{m['vol']:>7.2f}%{m['dd']:>7.2f}%"
            f"{m['calmar']:>8.3f}{m['ratio']:>9.3f}{m['worst']:>7.2f}%{m['halfdiff']:>7.2f}"
            f"{ref:>11.2f}%{m['ann']-ref:>+8.2f}")
        rows.append((s, m, ref))

    ok = [r for r in rows if abs(r[1]["dd"]) <= 20.0]
    if ok:
        best = max(ok, key=lambda x: x[1]["ann"])
        log(f"  ⇒ 「回撤≤20%」档最优 s={best[0]:.2f}：**{best[1]['ann']:.2f}% / "
            f"回撤 {best[1]['dd']:.2f}% / Calmar {best[1]['calmar']:.3f} / "
            f"最差年 {best[1]['worst']:.2f}% / 半区差 {best[1]['halfdiff']:.2f}**")
        log(f"     等回撤纯降仓位（现金仍 511880）只有 {best[2]:.2f}% ⇒ **增益 {best[1]['ann']-best[2]:+.2f}pp**")

    # ---------- §C 逐年 ----------
    log("\n【§C 逐年：base s0.8 / 现金换十年国债 s0.8 / s0.5 / s0.45】")
    variants = {"base_s0.8": base}
    for s in (0.8, 0.5, 0.45):
        variants[f"bond_s{s}"] = mrebal({"eq": r_eq, "cash": r_leg["sh511260"]},
                                        {"eq": s, "cash": 1 - s}, base.index)
    log(f"{'年':>6}" + "".join(f"{k:>13}" for k in variants))
    for y in sorted(set(m0["yr"].index)):
        cells = []
        for nav in variants.values():
            yy = nav[nav.index.year == y]
            cells.append(f"{(yy.iloc[-1]/yy.iloc[0]-1)*100:>12.1f}%")
        log(f"{y:>6}" + "".join(cells))

    # ---------- §D 判据 ----------
    log("\n【§D 判据与边界】")
    log("  ① §A 是**零新增风险敞口**的改动（股票仓位一动没动），只要 ① 系数为正就该做；")
    log("  ② §B 的增益必须与「等回撤纯降仓位」比，否则等于拿降仓位冒充 alpha；")
    log("  ③ 债券腿的风险是**久期 + 信用 + 赎回踩踏**：2022-11 与 2024-09 都出现过")
    log("     长债单月 −1.5%~−2%，2026 样本内没经历，实盘要按最大 −5% 留余量；")
    log("  ④ 新浪数据不复权，511260/511010 有分红 ⇒ 真实收益略高于本表（方向偏保守）。")

    OUT.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n[written] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
