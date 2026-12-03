# -*- coding: utf-8 -*-
"""第 5o 轮：把全部资产腿放进同一个组合空间，问清

    「5 万本金、无期权无期货权限的可执行集合里，年化 40% + 回撤 20% 是否存在？」

口径：恒定目标权重、日频归位（对 Calmar 最宽松的上界写法）+ §F 月频复核。
腿集合（全部 5 万股票账户可直接买入）：
  eq    ens9 满仓股票腿（由 ens9_base_s08 反解 r_eq = (r_base − 0.2·r_cash)/0.8）
  cb    可转债低价周频 top30（无评级过滤 = 诚实口径，10bp）
  cmd   商品期货截面反转（L=250, k=20, hold=5，多空各 50% 名义）
  gold  518880 黄金 ETF
  bond  511260 十年国债 ETF
  cash  511880 货币 ETF（1.449%/年）

收入项由 ens9_income 唯一真源注入（打新 ∝ 股票腿、股息 ∝ 股票腿、转债打新绝对金额）。
现金票息已含在 r_cash 里，不重复加 cash_pp。

输出：§A 各腿画像 / §B 相关矩阵 / §C 粗网格 / §D 细网格前沿 / §E 三问三答 / §F 月频复核 / §G 闭包代数
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "artifacts" / "alphaagent" / "stacking"))
from ens9_income import CASH_YR, ipo_pp, cb_pp, div_pp  # noqa: E402

CAP = 50_000.0
BOARDS = "main"
S0 = 0.8
TD = 252.0
NAMES = ["eq", "cb", "cmd", "gold", "bond", "cash"]

BASE = ROOT / "data" / "stock" / "ens9_base_s08.parquet"
CB = ROOT / "data" / "cb" / "cb_daily.parquet"
FUT = ROOT / "data" / "futures" / "fut_main.parquet"
ETF = ROOT / "data" / "etf" / "_bond_gold_sina.parquet"


def metrics(r) -> dict:
    r = np.asarray(r, dtype=float)
    if r.size < 60 or r.std() == 0:
        return {}
    nav = np.cumprod(1 + r)
    n = r.size
    ann = nav[-1] ** (TD / n) - 1
    vol = r.std(ddof=1) * np.sqrt(TD)
    dd = float((nav / np.maximum.accumulate(nav) - 1).min())
    half = n // 2
    a = np.prod(1 + r[:half]) - 1
    b = np.prod(1 + r[half:]) - 1
    yrs = pd.Series(r, index=DATES).groupby(DATES.year).apply(lambda x: np.prod(1 + x) - 1)
    return dict(ann=ann * 100, sharpe=r.mean() / r.std(ddof=1) * np.sqrt(TD),
                vol=vol * 100, dd=dd * 100, calmar=ann / abs(dd) if dd else np.nan,
                ratio=vol / abs(dd) if dd else np.nan,
                worst=yrs.min() * 100, pos=int((yrs > 0).sum()), ny=len(yrs),
                halfgap=abs(a - b) * 100)


HDR = (f"{'配置(eq/cb/cmd/gold/bond/cash)':<28} {'年化':>7} {'夏普':>6} {'波动':>6} "
       f"{'回撤':>8} {'Calmar':>6} {'波/回撤':>6} {'最差年':>7} {'正年':<5} {'半区差':>8}")


def prow(w, m) -> str:
    tag = "/".join(f"{x:.2f}".rstrip("0").rstrip(".") if x else "0" for x in w)
    return (f"{tag:<28} {m['ann']:>7.2f} {m['sharpe']:>6.3f} {m['vol']:>6.2f} "
            f"{m['dd']:>8.2f} {m['calmar']:>6.3f} {m['ratio']:>6.3f} "
            f"{m['worst']:>7.2f} {m['pos']}/{m['ny']:<3} {m['halfgap']:>8.2f}")


# ---------------------------------------------------------------- legs
def build_cb(dates: pd.DatetimeIndex, top_n: int = 30) -> np.ndarray:
    d = pd.read_parquet(CB)
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] >= dates[0] - pd.Timedelta(days=30)]
    px = d.pivot_table(index="date", columns="code", values="close").sort_index()
    vv = d.pivot_table(index="date", columns="code", values="volume").sort_index()
    px = px.reindex(px.index.union(dates)).ffill().reindex(dates)
    vv = vv.reindex(vv.index.union(dates)).ffill().reindex(dates)
    rets = px.pct_change(fill_method=None).fillna(0.0)
    per = pd.Series(dates, index=dates).groupby(dates.to_period("W-FRI")).max()
    rebal = set(per.values)
    w = None
    out = np.zeros(len(dates))
    for i in range(1, len(dates)):
        if w is None:
            c, v = px.iloc[i - 1], vv.iloc[i - 1]
            sel = c[(c > 0) & (v > 0)].sort_values().index[:top_n]
            w = pd.Series(1.0 / len(sel), index=sel)
            continue
        ri = rets.iloc[i].reindex(w.index).fillna(0.0)
        if dates[i - 1] in rebal:
            c, v = px.iloc[i - 1], vv.iloc[i - 1]
            sel = c[(c > 0) & (v > 0)].sort_values().index[:top_n]
            nw = pd.Series(1.0 / len(sel), index=sel)
            allc = w.index.union(nw.index)
            turn = float((nw.reindex(allc, fill_value=0.0)
                          - w.reindex(allc, fill_value=0.0)).abs().sum()) / 2.0
            out[i] = float((nw * ri.reindex(nw.index).fillna(0.0)).sum()) - turn * 0.0010
            w = nw * (1 + ri.reindex(nw.index).fillna(0.0))
        else:
            out[i] = float((w * ri).sum())
            w = w * (1 + ri)
        w = w / w.sum()
    return out


def build_cmd(dates: pd.DatetimeIndex, L: int = 250, k: int = 20,
              hold: int = 5, cost_bp: float = 1.5) -> np.ndarray:
    d = pd.read_parquet(FUT)
    d["date"] = pd.to_datetime(d["date"])
    px = d.pivot_table(index="date", columns="symbol", values="close").sort_index()
    px = px.reindex(px.index.union(dates)).ffill().sort_index()
    rets = px.pct_change(fill_method=None)
    mom = px / px.shift(L) - 1.0
    pos = {dt: i for i, dt in enumerate(px.index)}
    out = np.zeros(len(dates))
    w = None
    for i in range(1, len(dates)):
        ri = rets.iloc[pos[dates[i]]]
        if w is not None:
            out[i] = float((w * ri.reindex(w.index).fillna(0.0)).sum())
        if i % hold == 0:
            m = mom.iloc[pos[dates[i - 1]]].dropna()
            m = m[np.isfinite(m)]
            if len(m) >= 3 * k:
                lo, hi = m.nsmallest(k).index, m.nlargest(k).index
                nw = pd.concat([pd.Series(0.5 / k, index=lo),
                                pd.Series(-0.5 / k, index=hi)])
                turn = 1.0 if w is None else float(
                    nw.sub(w.reindex(nw.index.union(w.index)).fillna(0.0),
                           fill_value=0.0).abs().sum())
                out[i] -= turn * cost_bp / 1e4
                w = nw
    return out


def main() -> None:
    global DATES
    base_df = pd.read_parquet(BASE)
    base_df.index = pd.to_datetime(base_df.index)
    r_base = base_df["nav"].sort_index().pct_change().dropna()
    DATES = r_base.index
    dates = DATES
    r_cash = (1 + CASH_YR) ** (1 / TD) - 1
    r_eq = (r_base - (1 - S0) * r_cash) / S0

    print("=" * 138)
    print(f"第 5o 轮 · 组合空间闭包 | 窗口 {dates[0].date()} ~ {dates[-1].date()} "
          f"({len(dates)} 日) | 本金 {CAP:,.0f} 元 | 打新权限 {BOARDS}")
    print("=" * 138)

    etf = pd.read_parquet(ETF)
    etf["date"] = pd.to_datetime(etf["date"])

    def etf_leg(code: str) -> np.ndarray:
        s = etf[etf["code"] == code].set_index("date")["close"]
        return s.pct_change(fill_method=None).reindex(dates).fillna(0.0).to_numpy()

    R = pd.DataFrame({"eq": r_eq.to_numpy(), "cb": build_cb(dates),
                      "cmd": build_cmd(dates), "gold": etf_leg("sh518880"),
                      "bond": etf_leg("sh511260"),
                      "cash": np.full(len(dates), r_cash)}, index=dates)
    Rm = R.to_numpy()
    T = len(dates)

    print("\n§A 各腿独立画像（同窗口、单腿满仓；bond/cash 的费率已在净值里）")
    print(HDR)
    for k in NAMES:
        m = metrics(Rm[:, NAMES.index(k)])
        if not m:                      # 现金腿零波动，单列
            print(f"{k + ' (1.00)':<28} {CASH_YR * 100:>7.2f} {'—':>6} {0.0:>6.2f} "
                  f"{0.0:>8.2f} {'—':>6} {'—':>6} {0.0:>7.2f} 7/7  {0.0:>8.2f}")
            continue
        tag = f"{k} (1.00)"
        print(f"{tag:<28} {m['ann']:>7.2f} {m['sharpe']:>6.3f} {m['vol']:>6.2f} "
              f"{m['dd']:>8.2f} {m['calmar']:>6.3f} {m['ratio']:>6.3f} "
              f"{m['worst']:>7.2f} {m['pos']}/{m['ny']:<3} {m['halfgap']:>8.2f}")

    print("\n§B 相关矩阵（日收益，现金腿为常数故不在表内）")
    print(R.drop(columns=["cash"]).corr().round(3).to_string())

    inc_cache: dict[float, float] = {}

    def income(s_eq: float) -> float:
        key = round(s_eq, 4)
        if key not in inc_cache:
            pp = ipo_pp(CAP, s_eq, BOARDS) + cb_pp(CAP) + div_pp(s_eq)
            inc_cache[key] = (1 + pp / 100.0) ** (1 / TD) - 1
        return inc_cache[key]

    def scan(grid_weights: list[tuple]) -> pd.DataFrame:
        recs = []
        for w in grid_weights:
            wa = np.asarray(w, dtype=float)
            m = metrics(Rm @ wa + income(wa[0]))
            if not m:
                continue
            m.update({f"w_{k}": wa[i] for i, k in enumerate(NAMES)})
            m["w"] = tuple(wa)
            recs.append(m)
        return pd.DataFrame(recs)

    # -------------------------------------------------- §C 粗网格 0.1
    n = 10
    coarse = [tuple(np.array(c) / n) for c in
              itertools.product(range(n + 1), repeat=len(NAMES)) if sum(c) == n]
    dc = scan(coarse)
    print(f"\n§C 粗网格 {len(dc)} 组（步长 0.10，权重和 = 1，非负）")
    live = dc[(dc["vol"] >= 8.0) & (dc["ann"] >= 10.0)]
    for tag, sub in [
        ("§C1 有效组合（波动≥8%、年化≥10%）Calmar 最高 6 组",
         live.sort_values("calmar", ascending=False).head(6)),
        ("§C2 回撤 ≤20% 档 · 年化最高 6 组",
         dc[dc["dd"].abs() <= 20.0].sort_values("ann", ascending=False).head(6)),
        ("§C3 年化 ≥40% 档 · 回撤最小 6 组",
         dc[dc["ann"] >= 40.0].sort_values("dd", ascending=False).head(6)),
    ]:
        print(f"\n{tag}")
        print(HDR)
        for _, r in sub.iterrows():
            print(prow(r["w"], r))

    # -------------------------------------------------- §D 细网格 0.05
    fine: list[tuple] = []
    for eq in np.arange(0.20, 0.61, 0.05):
        for cb in (0.0, 0.05, 0.10):
            for cmd in np.arange(0.0, 0.21, 0.05):
                for gold in np.arange(0.0, 0.46, 0.05):
                    for bond in np.arange(0.0, 0.31, 0.05):
                        rest = 1.0 - (eq + cb + cmd + gold + bond)
                        if rest < -1e-9:
                            continue
                        fine.append((round(eq, 2), round(cb, 2), round(cmd, 2),
                                     round(gold, 2), round(bond, 2), round(max(rest, 0), 2)))
    df = scan(fine)
    print(f"\n§D 细网格 {len(df)} 组（eq 0.20~0.60 / 其余 0.05 步长）")

    ok = df[df["dd"].abs() <= 20.0]
    print(f"\n§D1 回撤 ≤20% 档 · 年化最高 10 组（共 {len(ok)} 组满足）")
    print(HDR)
    for _, r in ok.sort_values("ann", ascending=False).head(10).iterrows():
        print(prow(r["w"], r))

    rob = ok[(ok["worst"] >= 0) & (ok["halfgap"] <= 30.0)]
    print(f"\n§D2 回撤 ≤20% + 最差年≥0 + 半区差≤30 档 · 年化最高 10 组（共 {len(rob)} 组）")
    print(HDR)
    for _, r in rob.sort_values("ann", ascending=False).head(10).iterrows():
        print(prow(r["w"], r))

    hi = df[df["ann"] >= 40.0]
    print(f"\n§D3 年化 ≥40% 档 · 回撤最小 8 组（共 {len(hi)} 组满足）")
    print(HDR)
    for _, r in hi.sort_values("dd", ascending=False).head(8).iterrows():
        print(prow(r["w"], r))

    # -------------------------------------------------- §E 三问
    print("\n" + "=" * 138)
    print("§E 三问三答")
    print("=" * 138)
    bcal = live.sort_values("calmar", ascending=False).iloc[0]
    print(f"① 有效组合 Calmar 上限 = {bcal['calmar']:.3f}"
          f"（{prow(bcal['w'], bcal).split()[0] if False else '/'.join(f'{x:.2f}' for x in bcal['w'])}）"
          f" → 年化 {bcal['ann']:.2f}% / 回撤 {bcal['dd']:.2f}% / 夏普 {bcal['sharpe']:.3f}")
    if len(ok):
        b = ok.sort_values("ann", ascending=False).iloc[0]
        print(f"② 回撤 ≤20% 时年化上限 = {b['ann']:.2f}%"
              f"（回撤 {b['dd']:.2f}% / 夏普 {b['sharpe']:.3f} / Calmar {b['calmar']:.3f}"
              f" / 最差年 {b['worst']:.2f}% / 半区差 {b['halfgap']:.2f}pp）"
              f"  距 40% 差 {40 - b['ann']:.2f}pp")
    if len(rob):
        b = rob.sort_values("ann", ascending=False).iloc[0]
        print(f"   稳健子集（最差年≥0 且半区差≤30）上限 = {b['ann']:.2f}%"
              f"（回撤 {b['dd']:.2f}% / 夏普 {b['sharpe']:.3f} / Calmar {b['calmar']:.3f}"
              f" / 最差年 {b['worst']:.2f}% / 半区差 {b['halfgap']:.2f}pp）")
    if len(hi):
        b2 = hi.sort_values("dd", ascending=False).iloc[0]
        print(f"③ 年化 ≥40% 时回撤下限 = {b2['dd']:.2f}%"
              f"（年化 {b2['ann']:.2f}% / Calmar {b2['calmar']:.3f}）"
              f"  距 20% 差 {abs(b2['dd']) - 20:.2f}pp")
    both = df[(df["dd"].abs() <= 20.0) & (df["ann"] >= 40.0)]
    print(f"④ 同时满足两大门槛的组数 = {len(both)} / {len(df)}")

    # -------------------------------------------------- §F 月频复核
    print("\n§F 月频复核（月末归位 + 每次换手计 15bp，验证日频归位没有抬高结果）")
    cands = []
    if len(ok):
        cands.append(("②年化最高", ok.sort_values("ann", ascending=False).iloc[0]["w"]))
    if len(rob):
        cands.append(("D2 稳健最高", rob.sort_values("ann", ascending=False).iloc[0]["w"]))
    cands.append(("C3 40%档最小回撤",
                  dc[dc["ann"] >= 40.0].sort_values("dd", ascending=False).iloc[0]["w"]))
    cands.append(("§C1 Calmar 最高", bcal["w"]))
    print(HDR)
    for tag, w in cands:
        wa = np.asarray(w, dtype=float)
        mm = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max().values
        mset = set(pd.DatetimeIndex(mm))
        cur = wa.copy()
        out = np.zeros(T)
        for i in range(T):
            if i > 0:
                out[i] = float(cur @ Rm[i])
                gross = cur * (1 + Rm[i])
                cur = gross / gross.sum()
            if dates[i] in mset and i + 1 < T:
                turn = float(np.abs(wa - cur).sum())
                out[i] -= turn * 0.0015
                cur = wa.copy()
        out += income(wa[0])
        print(prow(wa, metrics(out)) + "   <- 月频+15bp")

    # -------------------------------------------------- §G 代数
    print("\n§G 闭包代数：Calmar = 夏普 × 波动/回撤")
    have = float(live["sharpe"].max())
    print(f"{'波/回撤':>8} {'Calmar=2.0 所需夏普':>22} {'现有最高夏普':>12} {'还需提高':>10}")
    for rt in [round(float(ok['ratio'].max()), 3), 0.903, 0.735, 0.617, 0.580,
               0.599, 0.543, 0.502, 0.454, 0.793]:
        print(f"{rt:>8.3f} {2.0 / rt:>22.3f} {have:>12.3f} {(2.0 / rt) / have - 1:>9.1%}")
    print("\n注：现有最高夏普取「有效组合（波动≥8%、年化≥10%）」网格最大值；")
    print("    波/回撤 4~6 行是历史各资产族实测（股/债/商品/转债/ETF），末行为 β 对冲态。")


if __name__ == "__main__":
    DATES = pd.DatetimeIndex([])
    main()
