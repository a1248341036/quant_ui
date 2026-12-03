"""第 5n 轮 v2：黄金 / 国债腿 —— 5 万账户唯一买得到的「负 beta 资产」。

v1 的两个问题在本版修掉：
  ① ρ 算成 nan（`pct_change` 首行 NaN 未 drop）；
  ② 30 年国债 ETF 只有 2023-06 起的数据 → 窗口不同不可比，本版单独标窗。

本版新增三项对照，缺一不可：
  A. **等回撤对照**：混合组合的回撤落在某处，纯降仓位要多少年化才达到同回撤
     （用 `docs/ens9_position_curve_20261130.md` 的实测仓位曲线线性插值）。
     没有这一列，任何「加腿改善 Calmar」都是自说自话——降仓位本来就能换回撤。
  B. **半区稳定性**：混合有没有靠某一年。
  C. **逐年明细**：看改善来自哪一年、是不是一次性事件。
"""
from __future__ import annotations

import bisect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "stock" / "_r5n_v2.txt"
LEG_CACHE = ROOT / "data" / "etf" / "_bond_gold_sina.parquet"

LEGS = {
    "sh511010": "国债ETF(5年)",
    "sh511260": "十年国债ETF",
    "sh511090": "30年国债ETF",
    "sh518880": "黄金ETF",
}

# 集合竞价 + reject_fallback 实测仓位曲线（docs/ens9_position_curve_20261130.md）
PC_SCALE = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
PC_ANN = np.array([16.83, 22.07, 27.01, 32.25, 38.86, 43.22, 47.35])
PC_DD = np.array([-19.56, -25.25, -28.90, -33.22, -37.26, -40.70, -38.62])

log_lines: list[str] = []


def log(msg: str = "") -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def metrics(nav: pd.Series) -> dict:
    nav = nav.dropna()
    r = nav.pct_change().dropna()
    if len(r) < 250:
        return {}
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    ann = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    shp = (r.mean() * 252) / vol if vol > 0 else 0.0
    dd = float((nav / nav.cummax() - 1).min())
    yr = nav.groupby(nav.index.year).apply(lambda s: s.iloc[-1] / s.iloc[0] - 1)
    half = len(nav) // 2
    h1 = nav.iloc[half] / nav.iloc[0] - 1
    h2 = nav.iloc[-1] / nav.iloc[half] - 1
    return dict(ann=ann * 100, vol=vol * 100, shp=shp, dd=dd * 100,
                calmar=(ann * 100) / abs(dd * 100), worst=yr.min() * 100,
                pos=int((yr > 0).sum()), ny=len(yr), halfdiff=abs(h1 - h2) * 100,
                yr=yr, ratio=vol * 100 / abs(dd * 100))


def delever_ann(dd: float) -> float:
    """同回撤下「纯降仓位」能达到的年化（线性插值，仅作数量级对照）。"""
    tgt = -abs(dd)
    if tgt <= PC_DD[0]:
        return float(PC_ANN[0])
    if tgt >= PC_DD[-1]:
        return float(PC_ANN[-1])
    for i in range(len(PC_DD) - 1):
        lo, hi = PC_DD[i], PC_DD[i + 1]
        if lo >= tgt >= hi:
            f = (lo - tgt) / (lo - hi)
            return float(PC_ANN[i] + f * (PC_ANN[i + 1] - PC_ANN[i]))
    return float(PC_ANN[-1])


def blend(base: pd.Series, leg: pd.Series, w: float) -> pd.Series:
    df = pd.concat({"b": base, "l": leg}, axis=1).dropna()
    rb = df["b"].pct_change().fillna(0.0).to_numpy()
    rl = df["l"].pct_change().fillna(0.0).to_numpy()
    month = df.index.to_period("M").to_numpy()
    bv = np.zeros(len(df))
    lv = np.zeros(len(df))
    bv[0], lv[0] = 1 - w, w
    for i in range(1, len(df)):
        bv[i] = bv[i - 1] * (1 + rb[i])
        lv[i] = lv[i - 1] * (1 + rl[i])
        if month[i] != month[i - 1]:
            tot = bv[i] + lv[i]
            bv[i], lv[i] = tot * (1 - w), tot * w
    return pd.Series(bv + lv, index=df.index)


def main() -> int:
    log("=" * 100)
    log("第 5n 轮 v2：黄金 / 国债腿 —— 5 万账户唯一买得到的「负 beta 资产」")
    log("=" * 100)

    base_df = pd.read_parquet(ROOT / "data" / "stock" / "ens9_base_s08.parquet")
    base_df.index = pd.to_datetime(base_df.index)
    base = base_df["nav"].sort_index()
    m0 = metrics(base)
    log(f"\nbase = ens9 集合竞价 s0.8：{base.index[0].date()} ~ {base.index[-1].date()} / {len(base)} 日")
    log(f"  {m0['ann']:.2f}% / 夏普 {m0['shp']:.3f} / 波动 {m0['vol']:.2f}% / 回撤 {m0['dd']:.2f}% "
        f"/ Calmar {m0['calmar']:.3f} / 波动÷回撤 {m0['ratio']:.3f} / 最差年 {m0['worst']:.2f}%")

    legs = pd.read_parquet(LEG_CACHE)
    leg_data: dict[str, pd.Series] = {}
    for code, name in LEGS.items():
        sub = legs[legs["code"] == code].set_index("date")["close"].sort_index()
        leg_data[code] = sub

    log("\n【§A 腿的自身属性与相关性（全窗口 2020-11-24~2026-11-24）】")
    log(f"{'腿':<16}{'年化':>8}{'夏普':>7}{'波动':>8}{'回撤':>8}{'ρ(日)':>8}{'ρ(月)':>8}{'β':>7}")
    rbase = base.pct_change()
    rho_map: dict[str, float] = {}
    for code, name in LEGS.items():
        sub = leg_data[code]
        ser = pd.concat({"b": base, "l": sub}, axis=1).dropna()
        if len(ser) < 250:
            log(f"{name:<16} 窗口样本 {len(ser)} 不足，跳过")
            continue
        mm = metrics(ser["l"])
        pair = pd.concat({"b": ser["b"].pct_change(), "l": ser["l"].pct_change()}, axis=1).dropna()
        m = pair.resample("ME").apply(lambda x: (1 + x).prod() - 1).dropna()
        rho_d = float(np.corrcoef(pair["b"], pair["l"])[0, 1])
        rho_m = float(np.corrcoef(m["b"], m["l"])[0, 1])
        beta = float(np.polyfit(pair["b"].to_numpy(), pair["l"].to_numpy(), 1)[0])
        rho_map[code] = rho_d
        log(f"{name:<16}{mm['ann']:>7.2f}%{mm['shp']:>7.3f}{mm['vol']:>7.2f}%"
            f"{mm['dd']:>7.2f}%{rho_d:>8.3f}{rho_m:>8.3f}{beta:>7.3f}")
    log("  （30 年国债 ETF 窗口只有 2023-06 起，上面数字实际是那句窗口——见 §D）")

    grid = [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

    for code in ("sh518880", "sh511260", "sh511010"):
        name = LEGS[code]
        sub = leg_data[code]
        log(f"\n【§B {name}】w = 该腿占总资产权重，月度再平衡")
        log(f"{'w':>5}{'年化':>8}{'夏普':>7}{'波动':>8}{'回撤':>8}{'Calmar':>8}{'波动÷回撤':>9}"
            f"{'最差年':>8}{'半区差':>7}{'等回撤纯降仓':>12}{'增益':>8}")
        rows = []
        for w in grid:
            nav = blend(base, sub, w)
            m = metrics(nav)
            if not m:
                continue
            ref = delever_ann(m["dd"])
            log(f"{w:>5.2f}{m['ann']:>7.2f}%{m['shp']:>7.3f}{m['vol']:>7.2f}%{m['dd']:>7.2f}%"
                f"{m['calmar']:>8.3f}{m['ratio']:>9.3f}{m['worst']:>7.2f}%{m['halfdiff']:>7.2f}"
                f"{ref:>11.2f}%{m['ann']-ref:>+8.2f}")
            rows.append((w, m, ref))
        ok = [(w, m, r) for w, m, r in rows if m["dd"] >= -20.0]
        if ok:
            best = max(ok, key=lambda x: x[1]["ann"])
            log(f"  ⇒ 「回撤≤20%」档最优 w={best[0]:.2f}：**{best[1]['ann']:.2f}% / "
                f"回撤 {best[1]['dd']:.2f}% / Calmar {best[1]['calmar']:.3f}**"
                f"（等回撤纯降仓位只有 {best[2]:.2f}%）")

    log("\n【§C 逐年明细：黄金 w=0.4 与 w=0.5】")
    log(f"{'年':>6}" + "".join(f"{lbl:>12}" for lbl in ("base", "gold0.4", "gold0.5", "国债0.5")))
    n04 = blend(base, leg_data["sh518880"], 0.4)
    n05 = blend(base, leg_data["sh518880"], 0.5)
    nb5 = blend(base, leg_data["sh511260"], 0.5)
    yrs = sorted(set(m0["yr"].index))
    for y in yrs:
        vals = []
        for nav in (base, n04, n05, nb5):
            yy = nav[nav.index.year == y]
            vals.append(f"{(yy.iloc[-1]/yy.iloc[0]-1)*100:>11.1f}%")
        log(f"{y:>6}" + "".join(vals))

    log("\n【§D 30 年国债：窗口 2023-06~2026-11（只有 3.4 年，不可与全窗口比）】")
    sub30 = leg_data["sh511090"]
    base30 = base[base.index >= sub30.index.min()]
    m30 = metrics(base30)
    log(f"  同窗口 base s0.8：{m30['ann']:.2f}% / {m30['dd']:.2f}% / Calmar {m30['calmar']:.3f}")
    log(f"{'w':>5}{'年化':>8}{'回撤':>8}{'Calmar':>8}{'波动÷回撤':>9}")
    for w in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7]:
        nav = blend(base30, sub30, w)
        m = metrics(nav)
        if m:
            log(f"{w:>5.2f}{m['ann']:>7.2f}%{m['dd']:>7.2f}%{m['calmar']:>8.3f}{m['ratio']:>9.3f}")
    log("  ⚠️ 这段窗口里长债是大牛市（10Y 从 2.7% 降到 1.55%），且没有经历 2022-11 那种")
    log("     理财赎回踩踏，0.97 的「波动÷回撤」是窗口红利不是常态。不可外推。")

    log("\n【§E 判据】")
    log("  ① 通过「等回撤增益 > 0 且 半区差不恶化」才算真改进；")
    log("  ② 黄金腿即使通过 ①，其年化含 2020-2026 金价单边牛市（自身 11.95%/yr），")
    log("     属**资产押注**不是策略 alpha —— 与 ens9 的低流动性溢价不是同一回事；")
    log("  ③ 国债腿把 波动÷回撤 拉不上去（0.589→0.564），再次复现第 ⑰⑲ 条：")
    log("     低波动资产不改善尾部形状。")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(log_lines), encoding="utf-8")
    print(f"\n[written] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
