# -*- coding: utf-8 -*-
"""第 5p 轮：给第 5o 轮的多腿空间补上「跨境 ETF」腿，并把网格向量化。

第 5o 轮结论：5 条低相关正夏普腿（eq/cb/cmd/gold/bond）把 Calmar 抬到 1.709~1.740，
已超过 β 对冲态的 1.609，且 5 万零权限门槛可执行。缺口 = 夏普还需 +18.7%。

本轮动机：⑰ 只否证了「ETF 动量轮动」（用 1622 只 ETF 挑高波趋势票），
**从未把跨境 ETF 当成一条独立腿放进组合**。纳指/标普/日经/德国四类 QDII 与 A 股
相关性极低、各自夏普 0.8~0.9，是 5 万账户唯一买得到的「真·外部 beta」。

同时补 511010（5 年国债）/ 511380（转债 ETF）两条低波腿作为对照。

口径与 5o 完全一致：恒定目标权重日频归位 + 收入项；§F 做月频+15bp 复核。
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

BASE = ROOT / "data" / "stock" / "ens9_base_s08.parquet"
CBC = ROOT / "data" / "cb" / "cb_daily.parquet"
FUT = ROOT / "data" / "futures" / "fut_main.parquet"
ETFS = ROOT / "data" / "etf" / "_bond_gold_sina.parquet"
XETF = ROOT / "data" / "etf" / "_cross_etf_sina.parquet"
LEGC = ROOT / "data" / "stock" / "_r5o_legs.parquet"

CROSS = {"sh513100": "纳指ETF", "sh513500": "标普500", "sh513520": "日经225",
         "sh513030": "德国30"}
EXTRA = {"sh511010": "国债ETF(5年)", "sh511380": "转债ETF"}


# ---------------------------------------------------------- 向量化指标
def vmetrics(X: np.ndarray, years: np.ndarray) -> dict:
    T = X.shape[1]
    nav = np.cumprod(1.0 + X, axis=1)
    ann = nav[:, -1] ** (TD / T) - 1
    sd = X.std(axis=1, ddof=1)
    vol = sd * np.sqrt(TD)
    sharpe = np.divide(X.mean(axis=1), sd, out=np.zeros_like(sd), where=sd > 0) * np.sqrt(TD)
    dd = (nav / np.maximum.accumulate(nav, axis=1) - 1.0).min(axis=1)
    half = T // 2
    a = np.prod(1.0 + X[:, :half], axis=1) - 1.0
    b = np.prod(1.0 + X[:, half:], axis=1) - 1.0
    yr = np.stack([np.prod(1.0 + X[:, years == y], axis=1) - 1.0
                   for y in np.unique(years)], axis=1)
    return dict(ann=ann * 100, sharpe=sharpe, vol=vol * 100, dd=dd * 100,
                calmar=np.where(dd != 0, ann / np.abs(np.where(dd == 0, 1, dd)), np.nan),
                ratio=np.where(dd != 0, vol / np.abs(np.where(dd == 0, 1, dd)), np.nan),
                worst=yr.min(axis=1) * 100, pos=(yr > 0).sum(axis=1), ny=yr.shape[1],
                halfgap=np.abs(a - b) * 100)


HDR = (f"{'配置':<44} {'年化':>7} {'夏普':>6} {'波动':>6} {'回撤':>8} "
       f"{'Calmar':>6} {'波/回撤':>6} {'最差年':>7} {'正年':<6} {'半区差':>8}")


def prow(w, tag_map, r) -> str:
    tag = " ".join(f"{tag_map[i]}{w[i]:.2f}".replace(".00", "")
                   for i in range(len(w)) if w[i] > 1e-9)
    return (f"{tag:<44} {r['ann']:>7.2f} {r['sharpe']:>6.3f} {r['vol']:>6.2f} "
            f"{r['dd']:>8.2f} {r['calmar']:>6.3f} {r['ratio']:>6.3f} "
            f"{r['worst']:>7.2f} {int(r['pos'])}/{int(r['ny']):<4} {r['halfgap']:>8.2f}")


# ---------------------------------------------------------- 腿构造
def fetch_cross() -> pd.DataFrame:
    import akshare as ak
    if XETF.exists():
        return pd.read_parquet(XETF)
    frames = []
    for code, name in {**CROSS, **EXTRA}.items():
        df = ak.fund_etf_hist_sina(symbol=code)
        df["code"] = code
        df["name"] = name
        frames.append(df[["date", "code", "name", "close"]])
        print(f"  fetched {code} {name}: {len(df)} rows")
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out.to_parquet(XETF, index=False)
    return out


def build_cb(dates: pd.DatetimeIndex, top_n: int = 30) -> np.ndarray:
    d = pd.read_parquet(CBC)
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"] >= dates[0] - pd.Timedelta(days=30)]
    px = d.pivot_table(index="date", columns="code", values="close").sort_index()
    vv = d.pivot_table(index="date", columns="code", values="volume").sort_index()
    px = px.reindex(px.index.union(dates)).ffill().reindex(dates)
    vv = vv.reindex(vv.index.union(dates)).ffill().reindex(dates)
    rets = px.pct_change(fill_method=None).fillna(0.0)
    rebal = set(pd.Series(dates, index=dates).groupby(dates.to_period("W-FRI")).max().values)
    w, out = None, np.zeros(len(dates))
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
    out, w = np.zeros(len(dates)), None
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
    base_df = pd.read_parquet(BASE)
    base_df.index = pd.to_datetime(base_df.index)
    r_base = base_df["nav"].sort_index().pct_change().dropna()
    dates = r_base.index
    r_cash = (1 + CASH_YR) ** (1 / TD) - 1
    r_eq = (r_base - (1 - S0) * r_cash) / S0

    print("=" * 150)
    print(f"第 5p 轮 · 多腿空间 + 跨境 ETF | 窗口 {dates[0].date()} ~ {dates[-1].date()} "
          f"({len(dates)} 日) | 本金 {CAP:,.0f} 元")
    print("=" * 150)

    if LEGC.exists():
        R = pd.read_parquet(LEGC)
        print(f"腿缓存命中 {LEGC.name}")
    else:
        print("构造基础腿（首次约几分钟）…")
        R = pd.DataFrame({"eq": r_eq.to_numpy(), "cb": build_cb(dates),
                          "cmd": build_cmd(dates)}, index=dates)
        R.to_parquet(LEGC)

    print("拉取跨境 / 补充 ETF …")
    etf = pd.read_parquet(ETFS)
    etf["date"] = pd.to_datetime(etf["date"])
    xf = fetch_cross()

    def leg(frame: pd.DataFrame, code: str) -> np.ndarray:
        s = frame[frame["code"] == code].set_index("date")["close"].sort_index()
        s = s[~s.index.duplicated()]
        return s.pct_change(fill_method=None).reindex(dates).fillna(0.0).to_numpy()

    def leg_clip(frame: pd.DataFrame, code: str, cap: float = 0.21) -> np.ndarray:
        """份额拆分日（513100 2022-01-14 −80.45%、513500 2022-03-30 −49.18%）
        在未复权价里会伪装成暴跌，必须 clip ±21% 后重建。"""
        s = frame[frame["code"] == code].set_index("date")["close"].sort_index()
        s = s[~s.index.duplicated()].astype(float)
        r = s.pct_change().clip(-cap, cap).fillna(0.0)
        px = (1 + r).cumprod()
        return px.pct_change(fill_method=None).reindex(dates).fillna(0.0).to_numpy()

    R["gold"] = leg(etf, "sh518880")
    R["bond"] = leg(etf, "sh511260")
    R["cash"] = r_cash
    R["bond5"] = leg(xf, "sh511010")
    R["nq"] = leg_clip(xf, "sh513100")
    R["spx"] = leg_clip(xf, "sh513500")
    R["nky"] = leg_clip(xf, "sh513520")
    R["dax"] = leg_clip(xf, "sh513030")
    R["cb_etf"] = leg(xf, "sh511380")
    R = R.fillna(0.0)

    names = list(R.columns)
    Rm = R.to_numpy()
    T = len(dates)
    years = dates.year.to_numpy()

    print("\n§A 各腿独立画像")
    print(HDR)
    for k in names:
        j = names.index(k)
        if Rm[:, j].std() == 0:
            print(f"{k:<44} {CASH_YR * 100:>7.2f} {'—':>6} {0.0:>6.2f} {0.0:>8.2f}"
                  f" {'—':>6} {'—':>6} {0.0:>7.2f} 7/7    {0.0:>8.2f}")
            continue
        m = vmetrics(Rm[:, [j]].T, years)
        r = {kk: np.atleast_1d(vv)[0] for kk, vv in m.items()}
        print(prow([1.0], [k + " "], r))

    print("\n§B 与 eq 的相关 / 各腿夏普")
    ce = R.drop(columns=["cash"]).corr()["eq"].round(3)
    print(ce.to_string())

    # ------------------------------------------------------ 网格
    inc_cache: dict[float, float] = {}

    def income(s_eq: float) -> float:
        key = round(s_eq, 4)
        if key not in inc_cache:
            pp = ipo_pp(CAP, s_eq, BOARDS) + cb_pp(CAP) + div_pp(s_eq)
            inc_cache[key] = (1 + pp / 100.0) ** (1 / TD) - 1
        return inc_cache[key]

    # 欧股/日经与纳指高度相关，先验只用 nq 一条作为「外部 beta」代表
    risk = ["eq", "cb", "cmd", "gold", "bond", "nq"]
    ridx = [names.index(k) for k in risk]

    grids = {
        "eq": np.arange(0.20, 0.61, 0.05),
        "cb": np.array([0.0, 0.10]),
        "cmd": np.arange(0.0, 0.21, 0.05),
        "gold": np.arange(0.0, 0.36, 0.05),
        "bond": np.arange(0.0, 0.31, 0.05),
        "nq": np.arange(0.0, 0.41, 0.10),
    }
    combos, cashw = [], []
    for vals in itertools.product(*[grids[k] for k in risk]):
        s = sum(vals)
        if s > 1.0 + 1e-9:
            continue
        combos.append(vals)
        cashw.append(round(1.0 - s, 2))
    W = np.array(combos, dtype=float)
    print(f"\n§C 网格 {len(W)} 组（eq/cmd/gold/bond 步长 0.05，cb/nq 步长 0.10，余下入现金）")

    Rr = Rm[:, ridx]
    cw = np.array(cashw)
    CH = 4000
    recs = []
    for i0 in range(0, len(W), CH):
        w = W[i0:i0 + CH]
        X = w @ Rr.T + np.outer(cw[i0:i0 + CH], np.full(T, r_cash))
        inc = np.array([income(x[0]) for x in w])
        m = vmetrics(X + inc[:, None], years)
        m["cw"] = cw[i0:i0 + CH]
        recs.append(pd.DataFrame(m))
    df = pd.concat(recs, ignore_index=True)
    for j, k in enumerate(risk):
        df[f"w_{k}"] = W[:, j]

    def wvec(i: int) -> list:
        r = df.iloc[i]
        return [r["w_" + k] for k in risk] + [r["cw"]]

    tmap = ["eq", "cb", "cmd", "gold", "bond", "nq", "cash"]

    def show(tag: str, sub: pd.DataFrame, n: int = 8) -> None:
        print(f"\n{tag}")
        print(HDR)
        for i, r in sub.head(n).iterrows():
            print(prow(wvec(i), tmap, r))

    live = df[(df["vol"] >= 8.0) & (df["ann"] >= 10.0)]
    show("§C1 有效组合 Calmar 最高 8 组", live.sort_values("calmar", ascending=False))
    ok = df[df["dd"].abs() <= 20.0]
    show(f"§C2 回撤≤20% 档 · 年化最高 8 组（共 {len(ok)}）",
         ok.sort_values("ann", ascending=False))
    rob = ok[(ok["worst"] >= 0) & (ok["halfgap"] <= 30.0)]
    show(f"§C3 回撤≤20% + 最差年≥0 + 半区差≤30 · 年化最高 8 组（共 {len(rob)}）",
         rob.sort_values("ann", ascending=False))
    hi = df[df["ann"] >= 40.0]
    show(f"§C4 年化≥40% 档 · 回撤最小 8 组（共 {len(hi)}）",
         hi.sort_values("dd", ascending=False))

    print("\n" + "=" * 150)
    print("§D 三问三答")
    print("=" * 150)
    bc = live.sort_values("calmar", ascending=False).index[0]
    r = df.loc[bc]
    print(f"① 有效组合 Calmar 上限 = {r['calmar']:.3f} → 年化 {r['ann']:.2f}% / "
          f"回撤 {r['dd']:.2f}% / 夏普 {r['sharpe']:.3f} / 波回比 {r['ratio']:.3f} / "
          f"最差年 {r['worst']:.2f}% / 半区差 {r['halfgap']:.2f}pp")
    if len(ok):
        b = ok.sort_values("ann", ascending=False).iloc[0]
        print(f"② 回撤≤20% 时年化上限 = {b['ann']:.2f}%（回撤 {b['dd']:.2f}% / 夏普 "
              f"{b['sharpe']:.3f} / Calmar {b['calmar']:.3f} / 最差年 {b['worst']:.2f}% / "
              f"半区差 {b['halfgap']:.2f}pp）  距 40% 差 {40 - b['ann']:.2f}pp")
    if len(rob):
        b = rob.sort_values("ann", ascending=False).iloc[0]
        print(f"   稳健子集上限 = {b['ann']:.2f}%（回撤 {b['dd']:.2f}% / 夏普 "
              f"{b['sharpe']:.3f} / Calmar {b['calmar']:.3f} / 最差年 {b['worst']:.2f}% / "
              f"半区差 {b['halfgap']:.2f}pp）")
    if len(hi):
        b2 = hi.sort_values("dd", ascending=False).iloc[0]
        print(f"③ 年化≥40% 时回撤下限 = {b2['dd']:.2f}%（年化 {b2['ann']:.2f}%）"
              f"  距 20% 差 {abs(b2['dd']) - 20:.2f}pp")
    both = df[(df["dd"].abs() <= 20.0) & (df["ann"] >= 40.0)]
    print(f"④ 同时满足两大门槛 = {len(both)} / {len(df)}")

    # ------------------------------------------------------ 月频复核
    print("\n§E 月频复核（月末归位 + 换手 15bp）")
    print(HDR)
    cands = []
    if len(ok):
        cands.append(("②年化最高", ok.sort_values("ann", ascending=False).index[0]))
    if len(rob):
        cands.append(("③稳健最高", rob.sort_values("ann", ascending=False).index[0]))
    cands.append(("①Calmar最高", bc))
    if len(hi):
        cands.append(("④40%档", hi.sort_values("dd", ascending=False).index[0]))
    mset = set(pd.Series(dates, index=dates).groupby(dates.to_period("M")).max().values)
    for tag, i in cands:
        wa = np.array(wvec(i), dtype=float)
        full = np.zeros(len(names))
        for j, k in enumerate(risk):
            full[names.index(k)] = wa[j]
        full[names.index("cash")] = wa[-1]
        cur = full.copy()
        out = np.zeros(T)
        for t in range(T):
            if t > 0:
                out[t] = float(cur @ Rm[t])
                g = cur * (1 + Rm[t])
                cur = g / g.sum()
            if dates[t] in mset and t + 1 < T:
                out[t] -= float(np.abs(full - cur).sum()) * 0.0015
                cur = full.copy()
        out += income(full[names.index("eq")])
        m = vmetrics(out[None, :], years)
        print(prow(wa, tmap, {kk: np.atleast_1d(vv)[0] for kk, vv in m.items()}) + "  <- 月频+15bp")

    # ------------------------------------------------------ 前瞻情景
    print("\n§F 前瞻情景：跨境腿只按「结构性收益」计（去掉窗口估值抬升）")
    print("   历史上 nq 的 12.99%/年里有相当部分来自 2020-2026 纳指估值抬升；")
    print("   前瞻取 6%/年（≈ 盈利增长 + 股息，不给倍数扩张），波动与相关性不变。")
    print(HDR)
    Rf = R.copy()
    for _fwd in (0.06, 0.04):
        base = Rf["nq"].to_numpy()
        Rf["nq"] = (_fwd / TD) + (base - base.mean())
        Rr2 = Rf[risk].to_numpy()
        best_i, best_v = None, -9e9
        for i0 in range(0, len(W), CH):
            w = W[i0:i0 + CH]
            X = w @ Rr2.T + np.outer(cw[i0:i0 + CH], np.full(T, r_cash))
            inc = np.array([income(x[0]) for x in w])
            m2 = vmetrics(X + inc[:, None], years)
            ok2 = (np.abs(m2["dd"]) <= 20.0) & (m2["vol"] >= 8.0) & (m2["ann"] >= 5.0)
            if ok2.any():
                idx = np.where(ok2)[0]
                j = idx[np.argmax(m2["ann"][idx])]
                if m2["ann"][j] > best_v:
                    best_v = m2["ann"][j]
                    best_i = i0 + j
        # 重算该组完整指标
        wv = W[best_i]
        X = (wv @ Rr2.T) + np.full(T, r_cash) * cw[best_i] + income(wv[0])
        m3 = {kk: np.atleast_1d(vv)[0] for kk, vv in vmetrics(X[None, :], years).items()}
        wa = list(wv) + [cw[best_i]]
        print(prow(wa, tmap, m3) + f"  <- nq 前瞻 {_fwd * 100:.0f}%/年")

    # ------------------------------------------------------ 杠杆
    print("\n§G 杠杆刻度：Calmar 已达标，40%/20% 缺的是倍数不是比率")
    print("   融资成本两档：国债 ETF 质押式回购 ~2.30%/年（无 50 万门槛），")
    print("   融资融券 ~5.50%/年（门槛 50 万，5 万拿不到）。")
    print(f"{'配置':<44}{'倍数/成本':>12}{'年化':>8}{'夏普':>7}{'波动':>7}{'回撤':>8}{'Calmar':>7}{'':>7}{'最差年':>7}{'':<6}")
    pick = [("Calmar最高", bc),
            ("稳健DD<=20%", rob.sort_values("ann", ascending=False).index[0] if len(rob) else bc),
            ("激进DD<=20%", ok.sort_values("ann", ascending=False).index[0])]
    for tag, i in pick:
        wa = np.array(wvec(i), dtype=float)
        full = np.zeros(len(names))
        for j, k in enumerate(risk):
            full[names.index(k)] = wa[j]
        full[names.index("cash")] = wa[-1]
        X0 = (full @ Rm.T) + income(full[names.index("eq")])
        for rb in (0.0230, 0.0550):
            for L in (1.0, 1.25, 1.5, 2.0, 2.10, 2.30):
                rl = L * X0 - (L - 1.0) * ((1 + rb) ** (1 / TD) - 1)
                m = {kk: np.atleast_1d(vv)[0] for kk, vv in vmetrics(rl[None, :], years).items()}
                flag = "  <<< 双过" if (m["ann"] >= 40.0 and abs(m["dd"]) <= 20.0) else ""
                tag2 = " ".join(f"{tmap[j]}{wa[j]:.2f}".replace(".00", "")
                                for j in range(len(wa)) if wa[j] > 1e-9)
                print(f"{tag2:<44}x{L:.2f} rb{rb*100:.1f}%{m['ann']:>8.2f}{m['sharpe']:>7.3f}"
                      f"{m['vol']:>7.2f}{m['dd']:>8.2f}{m['calmar']:>7.3f}{'':>7}"
                      f"{m['worst']:>7.2f}  {int(m['pos'])}/{int(m['ny'])}{flag}")


if __name__ == "__main__":
    main()
