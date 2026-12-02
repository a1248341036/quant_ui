"""ROUND 5k: 商品期货 CTA 趋势跟踪 —— 5 万本金唯一无验资门槛的衍生品族。

背景：已证伪 21 条方向全在「A 股股票多头 / 转债 / ETF / 期权」四个族内，且
`波动/回撤` 全部锁在 0.45~0.79。商品期货是唯一没碰过的族，且是 5 万能执行的
唯一衍生品（股指期货/国债期货/ETF 期权全要 50 万验资，商品期货无门槛）。

口径与已知偏差（结论须与之匹配）：
1. 数据 = Sina 主力连续（未做前复权拼接）。换月时近月->远月价差被计入收益 =>
   对多头注入系统性负漂移（中国商品长期贴水）。无法分离 => 绝对年化一律报区间，
   结论只押在「与 ens9 的相关性 / 危机期行为 / Calmar 增量」上，这三项对
   ±2pp/年 的 roll 偏差稳健。§D 给 roll 敏感性带。
2. T+1：t 日收盘出信号，t+1 日收益兑现。与 ens9 回测同口径。
3. 剔除 cffex（股指/国债期货，50 万验资，5 万不可执行）。
4. 成本：换手 x COST_ROUND（往返，按名义）。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
STACK = ROOT / "artifacts" / "alphaagent" / "stacking"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STACK))

FUT = ROOT / "data" / "futures" / "fut_main.parquet"
NAV_CACHE = ROOT / "data" / "stock" / "ens9_base_s08.parquet"
OUT = ROOT / "data" / "stock" / "_r5k.txt"

START, END = "2020-11-24", "2026-11-24"
COST_ROUND = 4e-4          # 往返 4bp（商品期货手续费远低于股票，含 2 边滑点）
MIN_VOL_LOT = 50_000       # 日均成交手数门槛
VOL_TARGET = 0.15
L_GRID = (20, 60, 120, 250)
ROLL_BAND = (-0.02, 0.0, 0.02)   # 年化 roll 拖累假设（对多空对称系统近似噪声）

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
    sharpe = ann / vol if vol > 0 else np.nan
    dd = (nav / nav.cummax() - 1).min()
    yearly = nav.groupby(nav.index.year).apply(
        lambda s: s.iloc[-1] / s.iloc[0] - 1 if len(s) > 1 else np.nan)
    return dict(年化=ann * 100, 夏普=sharpe, 波动=vol * 100, 回撤=dd * 100,
                Calmar=(ann * 100) / abs(dd * 100) if dd else np.nan,
                最差年=yearly.min() * 100, 正年=int((yearly > 0).sum()),
                总年=len(yearly), 逐年=yearly)


def half_gap(nav: pd.Series) -> float:
    nav = nav.dropna()
    h = len(nav) // 2
    a = nav.iloc[:h].iloc[-1] / nav.iloc[:h].iloc[0] - 1
    b = nav.iloc[h:].iloc[-1] / nav.iloc[h:].iloc[0] - 1
    return abs(a - b) * 100


def show(tag: str, nav: pd.Series, extra: str = "") -> dict:
    m = metrics(nav)
    if not m:
        log(f"{tag}: <too short>")
        return {}
    log(f"{tag} | 年化 {m['年化']:6.2f}% | 夏普 {m['夏普']:.3f} | 波动 {m['波动']:5.2f}% "
        f"| 回撤 {m['回撤']:7.2f}% | Calmar {m['Calmar']:.3f} | 最差年 {m['最差年']:6.2f}% "
        f"| 正年 {m['正年']}/{m['总年']} | 半区差 {half_gap(nav):6.2f}pp {extra}")
    return m


# ================================================================ §A 数据与池
log("=" * 100)
log("§A 数据与可交易池")
log("=" * 100)

raw = pd.read_parquet(FUT)
raw["ex"] = raw["name_ex"].str.split(":").str[0]
log(f"全量 {raw.shape[0]:,} 行 / {raw['symbol'].nunique()} 合约 / "
    f"{raw['date'].min().date()}~{raw['date'].max().date()}")
log(f"交易所分布:\n{raw.groupby('ex')['symbol'].nunique().to_string()}")

comm = raw[raw["ex"] != "cffex"].copy()
log(f"\n剔除 cffex（股指/国债，需 50 万验资）后：{comm['symbol'].nunique()} 个商品合约"
    f"（原 {raw[raw['ex'] == 'cffex']['symbol'].nunique()} 个被剔）")

win = comm[(comm["date"] >= START) & (comm["date"] <= END)]
stats = win.groupby("symbol").agg(
    n=("date", "size"), v_med=("volume", "median"), v_mean=("volume", "mean"),
    first=("date", "min"), last=("date", "max"))
stats["cov"] = stats["n"] / win["date"].nunique()
stats = stats.sort_values("v_mean", ascending=False)
log(f"\n窗口 {START}~{END} 共 {win['date'].nunique()} 个交易日")
log(f"覆盖率分布: >=90% 的 {int((stats['cov'] >= 0.9).sum())} 个, "
    f">=50% 的 {int((stats['cov'] >= 0.5).sum())} 个")
log("\n流动性前 25（按日均成交手数）:")
log(stats.head(25).to_string(float_format=lambda v: f"{v:.3f}"))

pool = stats[(stats["v_mean"] >= MIN_VOL_LOT) & (stats["cov"] >= 0.5)]
log(f"\n可交易池（日均成交>={MIN_VOL_LOT:,} 手 且 覆盖率>=50%）：{len(pool)} 个")
log(str(pool.index.tolist()))

close = win.pivot(index="date", columns="symbol", values="close")
vol_m = win.pivot(index="date", columns="symbol", values="volume")
close = close[[c for c in pool.index if c in close.columns]]
vol_m = vol_m[close.columns]
# 数据质量：单日涨跌幅异常（换月拼接 + 脏点）
r_all = close.pct_change()
log(f"\n单日收益分布: |r| 中位 {r_all.abs().stack().median()*100:.2f}%, "
    f"99 分位 {r_all.abs().stack().quantile(0.99)*100:.2f}%, "
    f"最大 {r_all.abs().max().max()*100:.2f}%")
big = r_all.abs().stack().sort_values(ascending=False).head(10)
log("最大 10 个单日跳动（多为换月拼接，非真实收益）:")
for (d, s), v in big.items():
    log(f"  {d.date()} {s:6s} {v*100:7.2f}%")

# ================================================================ §B CTA 引擎
log()
log("=" * 100)
log("§B CTA 趋势跟踪（时序动量 + 波动率目标化，T+1）")
log("=" * 100)


def _finish(w: pd.DataFrame, r: pd.DataFrame, cost: float,
            vol_target: float | None) -> pd.Series:
    """w 为目标权重（已含方向），按已实现组合波动归一化到 vol_target，T+1 结算。"""
    w = w.fillna(0.0)
    # 组合已实现波动的因果估计（只用到 t-1 及之前）
    hist = (w.shift(1) * r).sum(axis=1).rolling(60, min_periods=40).std() * math.sqrt(252)
    hist = hist.shift(1)
    scale = 1.0
    if vol_target is not None:
        scale = (vol_target / hist.clip(lower=0.02)).clip(upper=3.0)
    w = w.mul(scale, axis=0).fillna(0.0)
    w_prev = w.shift(1).fillna(0.0)          # t 日收盘成交，t+1 日持有
    port = (w_prev * r.shift(-1)).sum(axis=1)
    turn = (w - w.shift(1)).abs().sum(axis=1).fillna(0.0)
    port = port - turn * cost
    return port.iloc[:-1]                     # 末行 r.shift(-1) 为 NaN


def cta_returns(look: int, vol_target: float | None = VOL_TARGET,
                cost: float = COST_ROUND, lev_cap: float = 2.0,
                long_only: bool = False, short_only: bool = False) -> pd.Series:
    """时序动量：每个合约按自身 look 日动量符号定方向，逆波动加权。"""
    r = close.pct_change()
    sig = np.sign(close - close.shift(look))
    if long_only:
        sig = sig.clip(lower=0)
    if short_only:
        sig = sig.clip(upper=0)
    rv = r.rolling(60, min_periods=40).std() * math.sqrt(252)
    rv = rv.shift(1).clip(lower=0.05, upper=1.50)
    n_act = sig.notna().sum(axis=1).replace(0, np.nan)
    w = (sig / rv / n_act.values[:, None]).clip(-lev_cap, lev_cap)
    return _finish(w, r, cost, vol_target)


def xs_returns(look: int, k: int = 10, vol_target: float | None = VOL_TARGET,
               cost: float = COST_ROUND) -> pd.Series:
    """截面动量：按 look 日收益横截面排序，多前 k 空后 k，段内等权。"""
    r = close.pct_change()
    mom = close / close.shift(look) - 1
    rk = mom.rank(axis=1, pct=True)
    n_act = mom.notna().sum(axis=1).replace(0, np.nan)
    frac = (k / n_act).clip(upper=0.5)
    w = pd.DataFrame(0.0, index=rk.index, columns=rk.columns)
    w = w.mask(rk >= 1 - frac.values[:, None], 1.0)
    w = w.mask(rk <= frac.values[:, None], -1.0)
    w = w.where(mom.notna(), 0.0)
    gross = w.abs().sum(axis=1).replace(0, np.nan)
    w = w.div(gross, axis=0)
    return _finish(w, r, cost, vol_target)


def to_nav(ret: pd.Series, start_val: float = 1.0) -> pd.Series:
    return (1 + ret.fillna(0)).cumprod() * start_val


log(f"池 {close.shape[1]} 个合约 / {close.shape[0]} 日 / vol_target={VOL_TARGET:.0%} / "
    f"往返成本 {COST_ROUND*1e4:.0f}bp")

best = None
for look in L_GRID:
    ret = cta_returns(look)
    nav = to_nav(ret)
    m = show(f"CTA L={look:3d} 多空", nav)
    if m and (best is None or m["Calmar"] > best[0]):
        best = (m["Calmar"], look, nav, ret)

log(f"\n最优 L={best[1]}（Calmar {best[0]:.3f}）")

log("\n方向分解（用最优 L）:")
for tag, kw in (("仅多头", dict(long_only=True)), ("仅空头", dict(short_only=True))):
    ret = cta_returns(best[1], **kw)
    show(f"CTA L={best[1]:3d} {tag}", to_nav(ret))

log("\nvol_target 扫描（L=%d）:" % best[1])
for vt in (0.10, 0.15, 0.20, 0.25):
    show(f"CTA L={best[1]:3d} vt={vt:.0%}", to_nav(cta_returns(best[1], vol_target=vt)))

log("\n截面动量（多前 k 空后 k，与 §B 时序动量是不同机制）:")
xs_best = None
for look in L_GRID:
    for k in (5, 10, 20):
        ret = xs_returns(look, k=k)
        m = show(f"XS L={look:3d} k={k:2d}", to_nav(ret))
        if m and (xs_best is None or m["Calmar"] > xs_best[0]):
            xs_best = (m["Calmar"], look, k, to_nav(ret), ret)
if xs_best:
    log(f"\n截面最优 L={xs_best[1]} k={xs_best[2]}（Calmar {xs_best[0]:.3f}）")

# ================================================================ §C 逐年
log()
log("=" * 100)
log("§C 逐年表现（最优 L）")
log("=" * 100)
cta_ret = best[3]
m_cta = metrics(best[2])
log("CTA 逐年: " + " / ".join(f"{y}:{v*100:+.1f}%" for y, v in m_cta["逐年"].items()))
ens9 = pd.read_parquet(NAV_CACHE)["nav"]
m_e = metrics(ens9)
log("ens9 逐年: " + " / ".join(f"{y}:{v*100:+.1f}%" for y, v in m_e["逐年"].items()))

# ================================================================ §D 相关性
log()
log("=" * 100)
log("§D 与 ens9 的相关性 / 危机期行为 / roll 敏感性")
log("=" * 100)
ce = pd.concat([cta_ret.rename("cta"), ens9.pct_change().rename("ens9")],
               axis=1).dropna()
log(f"重叠 {len(ce)} 日（{ce.index.min().date()}~{ce.index.max().date()}）")
log(f"全样本 corr(cta, ens9) = {ce['cta'].corr(ce['ens9']):+.3f}")
log(f"滚动 250 日 corr: 中位 {ce['cta'].rolling(250).corr(ce['ens9']).median():+.3f}, "
    f"范围 [{ce['cta'].rolling(250).corr(ce['ens9']).min():+.3f}, "
    f"{ce['cta'].rolling(250).corr(ce['ens9']).max():+.3f}]")

# 危机期：ens9 最大回撤区间的分段
nav_e = ens9.loc[ce.index]
dd_series = nav_e / nav_e.cummax() - 1
peak_dates, trough_dates = [], []
in_dd = False
for i, (d, v) in enumerate(dd_series.items()):
    if v < -1e-9 and not in_dd:
        peak_dates.append(d); in_dd = True
    elif v >= -1e-9 and in_dd:
        trough_dates.append(d); in_dd = False
if in_dd:
    trough_dates.append(dd_series.index[-1])
episodes = []
for p, t in zip(peak_dates, trough_dates):
    seg = dd_series.loc[p:t]
    if len(seg) < 20:
        continue
    episodes.append((seg.min(), seg.idxmin(), p, t))
episodes.sort()
log("\nens9 最深 5 个回撤区间的 CTA 同期表现:")
for depth, low, p, t in episodes[:5]:
    c = ce.loc[p:t, "cta"]
    e = ce.loc[p:t, "ens9"]
    log(f"  {p.date()}~{t.date():} ens9 {depth*100:7.2f}% (低点 {low.date()}) "
        f"| 同期 ens9 累计 {(1+e).prod()-1:8.2%} | CTA 累计 {(1+c).prod()-1:+8.2%}")

log("\nroll 拖累敏感性（对 CTA 年化线性扣除，结论看 Calmar 与相关性是否翻向）:")
for drag in ROLL_BAND:
    n2 = to_nav(cta_ret - drag / 252.0)
    show(f"CTA roll {drag*1e2:+.0f}pp/年", n2)

# ================================================================ §E 组合
log()
log("=" * 100)
log("§E 与 ens9 组合（5 万固定本金，w 从 ens9 再配置到 CTA）")
log("=" * 100)
log(f"基线 ens9 s0.8: 年化 {m_e['年化']:.2f}% / 回撤 {m_e['回撤']:.2f}% / "
    f"Calmar {m_e['Calmar']:.3f}")

rows = []
for w in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50):
    comb = (1 - w) * ce["ens9"] + w * ce["cta"]
    nav_c = to_nav(comb)
    m = show(f"w_cta={w:4.0%}", nav_c)
    if m:
        rows.append(dict(w=w, **{k: m[k] for k in
                                ("年化", "夏普", "波动", "回撤", "Calmar", "最差年", "正年")}))
df = pd.DataFrame(rows)
log("\n汇总:")
log(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# 三种口径的“最优 w”是否一致（稳定性判据）
log("\n稳定性判据（挑 w 才知道是否过拟合，这里只看曲线形状是否单峰且宽）:")
log(f"Calmar 峰在 w={df.loc[df['Calmar'].idxmax(), 'w']:.0%}，"
    f"年化峰在 w={df.loc[df['年化'].idxmax(), 'w']:.0%}，"
    f"回撤最优在 w={df.loc[df['回撤'].idxmax(), 'w']:.0%}"
    f"（回撤是负数，越大越好）")

log("\n准入判据（新资产族进组合的最低门槛）：")
sa, sb = m_e["夏普"], m_cta["夏普"]
rho = ce["cta"].corr(ce["ens9"])
log(f"  ens9 夏普 S_a = {sa:.3f}, CTA 夏普 S_b = {sb:.3f}, corr = {rho:+.3f}")
log(f"  混入后组合夏普不降的充要条件是 S_b > rho * S_a = {rho*sa:+.3f}")
log(f"  本次 S_b = {sb:.3f} => {'通过' if sb > rho*sa else '不通过'}")

# 达标检查
log("\n两判据（年化>=40% 且 |回撤|<=20%）逐 w 判定:")
for _, r in df.iterrows():
    ok_a = r["年化"] >= 40
    ok_d = abs(r["回撤"]) <= 20
    log(f"  w={r['w']:4.0%}: 年化 {r['年化']:.2f}% {'PASS' if ok_a else 'fail'}"
        f" | 回撤 {r['回撤']:.2f}% {'PASS' if ok_d else 'fail'}"
        f" => {'★ 双过' if (ok_a and ok_d) else '未同时过'}")

# ================================================================ §F 5万可执行性
log()
log("=" * 100)
log("§F 5 万可执行性（合约最小单位是硬约束）")
log("=" * 100)
last = close.iloc[-1].dropna()
# 保证金按 12%（交易所+期货公司加收），乘数用真实合约乘数表
MULT = {"RB": 10, "HC": 10, "I": 100, "J": 100, "JM": 60, "RU": 10, "BU": 10,
        "FU": 10, "SP": 10, "AG": 15, "AU": 1000, "CU": 5, "AL": 5, "ZN": 5,
        "PB": 5, "NI": 1, "SN": 1, "SS": 5, "M": 10, "Y": 10, "P": 10, "A": 10,
        "B": 10, "C": 10, "CS": 10, "JD": 10, "L": 5, "V": 5, "PP": 5, "EG": 10,
        "EB": 5, "PG": 20, "TA": 5, "MA": 10, "FG": 20, "SA": 20, "UR": 20,
        "SF": 5, "SM": 5, "ZC": 100, "CF": 5, "CY": 5, "SR": 10, "OI": 10,
        "RM": 10, "AP": 10, "CJ": 5, "PK": 5, "LH": 16, "SI": 5, "LC": 1,
        "AO": 20, "BR": 5, "PX": 5, "SH": 30, "PR": 15}
def base(sym: str) -> str:
    s = sym.rstrip("0")
    return s


log("主力合约名义价值与 1 手保证金（保证金按 12%）：")
log(f"{'合约':6s} {'最新价':>9s} {'乘数':>6s} {'名义(万)':>9s} {'保证金(元)':>10s} {'5万占比':>8s}")
margins = []
for sym in last.index:
    b = base(sym)
    mult = MULT.get(b)
    if mult is None:
        continue
    notional = last[sym] * mult
    marg = notional * 0.12
    margins.append((sym, last[sym], mult, notional / 1e4, marg, 50000 / marg))
margins.sort(key=lambda x: x[4])
for sym, px, mult, nt, marg, ratio in margins:
    log(f"{sym:6s} {px:9.1f} {mult:6d} {nt:9.2f} {marg:10.0f} {ratio:8.2f}x")
log(f"\n可在 5 万账户内开 1 手的合约数: {sum(1 for m in margins if m[4] <= 50000)} / {len(margins)}")
log(f"1 手保证金中位 {np.median([m[4] for m in margins]):.0f} 元 "
    f"=> 5 万最多同时持有约 {int(50000 / np.median([m[4] for m in margins]))} 手")

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"\nlog -> {OUT}")
