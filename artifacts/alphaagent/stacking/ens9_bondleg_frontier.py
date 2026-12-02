"""第 5n 轮：给 ens9 加「债券/黄金」低相关腿，看能否抬高 波动/回撤。

动机（前 24 条证伪之后的最后一个空格子）：
  ⑰ 试的是 ETF 池（A 股行业主题 + 跨境 + 黄金），但**从来没试过把国债当对冲腿**。
  国债对股票的 beta 是负的（避险），且 511010/511260 在普通股票账户里直接能买，
  无 50 万验资门槛 —— 这是 5 万账户唯一碰得到的「负相关资产」。

口径：
  base = ens9 集合竞价 s0.8 nav（含 20% 现金利息）。
  混合 = (1-w)·base + w·leg，w ∈ [0, 0.7]，日频复利、月度再平衡（月初调回目标权重）。
  leg 数据 = 新浪 ETF 日线（不复权，511090/511260 有分红 → 收益被略微低估，对空头腿影响中性）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "stock" / "_r5n.txt"
LEG_CACHE = ROOT / "data" / "etf" / "_bond_gold_sina.parquet"

LEGS = {
    "sh511010": "国债ETF(5年)",
    "sh511260": "十年国债ETF",
    "sh511090": "30年国债ETF",
    "sh511220": "城投债ETF",
    "sh518880": "黄金ETF",
}

log_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def fetch_legs() -> pd.DataFrame:
    if LEG_CACHE.exists():
        return pd.read_parquet(LEG_CACHE)
    import akshare as ak

    frames = []
    for code, name in LEGS.items():
        try:
            df = ak.fund_etf_hist_sina(symbol=code)
            df["code"] = code
            df["name"] = name
            frames.append(df[["date", "code", "name", "close"]])
            print(f"  {code} {name}: {len(df)} 行", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  {code} FAIL {exc!r}", flush=True)
    m = pd.concat(frames, ignore_index=True)
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["code", "date"])
    LEG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    m.to_parquet(LEG_CACHE, index=False)
    return m


def metrics(nav: pd.Series) -> dict:
    nav = nav.dropna()
    r = nav.pct_change().dropna()
    if len(r) < 250:
        return {}
    n = len(nav)
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    shp = (r.mean() * 252) / vol if vol > 0 else 0.0
    dd = float((nav / nav.cummax() - 1).min())
    # 逐年
    yr = nav.groupby(nav.index.year).apply(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    half = n // 2
    h1 = nav.iloc[half] / nav.iloc[0] - 1
    h2 = nav.iloc[-1] / nav.iloc[half] - 1
    return dict(ann=ann, vol=vol, shp=shp, dd=dd, calmar=ann / abs(dd) if dd else np.nan,
                worst=yr.min(), pos=int((yr > 0).sum()), ny=len(yr),
                halfdiff=abs(h1 - h2) * 100, yrs=yrs, yr=yr)


def blend(base: pd.Series, leg: pd.Series, w: float) -> pd.Series:
    """月度再平衡的两腿组合。"""
    df = pd.concat({"b": base, "l": leg}, axis=1).dropna()
    rb = df["b"].pct_change().fillna(0.0)
    rl = df["l"].pct_change().fillna(0.0)
    # 月度再平衡：每月第一个交易日把权重打回 (1-w, w)
    month = df.index.to_period("M")
    new_month = month != np.roll(month, 1)
    new_month[0] = True
    b_val = np.zeros(len(df))
    l_val = np.zeros(len(df))
    b_val[0], l_val[0] = 1 - w, w
    for i in range(1, len(df)):
        b_val[i] = b_val[i - 1] * (1 + rb.iloc[i])
        l_val[i] = l_val[i - 1] * (1 + rl.iloc[i])
        if new_month[i]:
            tot = b_val[i] + l_val[i]
            b_val[i], l_val[i] = tot * (1 - w), tot * w
    return pd.Series(b_val + l_val, index=df.index)


def main() -> int:
    log("=" * 78)
    log("第 5n 轮：债券 / 黄金腿能否抬高「波动/回撤」")
    log("=" * 78)

    base_df = pd.read_parquet(ROOT / "data" / "stock" / "ens9_base_s08.parquet")
    base_df.index = pd.to_datetime(base_df.index)
    base = base_df["nav"].sort_index()
    log(f"\nbase ens9 s0.8: {base.index[0].date()} ~ {base.index[-1].date()} / {len(base)} 日")
    m0 = metrics(base)
    log(f"  {m0['ann']*100:.2f}% 夏普 {m0['shp']:.3f} 波动 {m0['vol']*100:.2f}% "
        f"回撤 {m0['dd']*100:.2f}% Calmar {m0['calmar']:.3f} "
        f"波动/回撤 {m0['vol']/abs(m0['dd']):.3f}")

    legs = fetch_legs()
    log("\n【腿的自身属性（同窗口）】")
    log(f"{'leg':<16}{'年化':>9}{'夏普':>8}{'波动':>9}{'回撤':>9}{'ρ(base)':>10}{'样本起':>12}")
    leg_stats: dict[str, tuple[pd.Series, dict, float]] = {}
    for code, name in LEGS.items():
        sub = legs[legs["code"] == code].set_index("date")["close"].sort_index()
        sub = sub[(sub.index >= base.index[0]) & (sub.index <= base.index[-1])]
        if len(sub) < 250:
            log(f"{code:<16} 样本不足 {len(sub)}，跳过")
            continue
        mm = metrics(sub)
        rb = sub.pct_change().reindex(base.index).fillna(0.0)
        rbase = base.pct_change()
        rho = float(np.corrcoef(rbase, rb)[0, 1])
        leg_stats[code] = (sub, mm, rho)
        log(f"{name:<16}{mm['ann']*100:>8.2f}%{mm['shp']:>8.3f}{mm['vol']*100:>8.2f}%"
            f"{mm['dd']*100:>8.2f}%{rho:>10.3f}{str(sub.index[0].date()):>12}")

    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    for code, (sub, mm, rho) in leg_stats.items():
        name = LEGS[code]
        log(f"\n【{name}】w = 该腿在总资产中的权重（月度再平衡）")
        log(f"{'w':>5}{'年化':>9}{'夏普':>8}{'波动':>9}{'回撤':>9}{'Calmar':>8}{'波动/回撤':>10}"
            f"{'最差年':>9}{'半区差':>8}")
        best = None
        for w in grid:
            nav = blend(base, sub, w)
            m = metrics(nav)
            if not m:
                continue
            ratio = m["vol"] / abs(m["dd"])
            log(f"{w:>5.1f}{m['ann']*100:>8.2f}%{m['shp']:>8.3f}{m['vol']*100:>8.2f}%"
                f"{m['dd']*100:>8.2f}%{m['calmar']:>8.3f}{ratio:>10.3f}"
                f"{m['worst']*100:>8.2f}%{m['halfdiff']:>7.2f}")
            if best is None or m["calmar"] > best[1]:
                best = (w, m["calmar"], m)
        if best:
            log(f"  ⇒ 最优 w={best[0]:.1f} Calmar {best[1]:.3f}（基线 {m0['calmar']:.3f}）")

    # 双腿组合：债券 + 黄金各占一半
    if "sh511260" in leg_stats and "sh518880" in leg_stats:
        log("\n【双腿：十年国债 + 黄金 各占 w/2】")
        b = leg_stats["sh511260"][0]
        g = leg_stats["sh518880"][0]
        log(f"{'w':>5}{'年化':>9}{'夏普':>8}{'波动':>9}{'回撤':>9}{'Calmar':>8}{'波动/回撤':>10}")
        for w in grid:
            if w == 0:
                continue
            nav1 = blend(base, b, w / 2)
            nav = blend(nav1, g, w / 2)
            m = metrics(nav)
            if not m:
                continue
            log(f"{w:>5.1f}{m['ann']*100:>8.2f}%{m['shp']:>8.3f}{m['vol']*100:>8.2f}%"
                f"{m['dd']*100:>8.2f}%{m['calmar']:>8.3f}{m['vol']/abs(m['dd']):>10.3f}")

    log("\n【判据】")
    log("  目标 Calmar 2.0（年化40% / 回撤20%）。")
    log("  混合只会把年化往腿的收益率拉，所以要看的是 Calmar 与 波动/回撤 是否抬升。")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n[written] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
