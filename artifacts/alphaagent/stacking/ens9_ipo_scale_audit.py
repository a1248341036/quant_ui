# -*- coding: utf-8 -*-
"""5m：打新收益的 (资产规模 × 仓位) 二维曲面 + 三项收入的正确合成。

发现的三个系统性高估（都来自 5i 脚本的 `sim_board(sub, shares_per_ipo, ...)` 口径）：

1. **额度算错了 3 倍**：5i 用固定 `shares_per_ipo`（2500 / 5000 股），但真实额度是
   `floor(该市场持仓市值/1万)×1000 股`（沪）/ `floor(/5000)×500 股`（深）。
   `5000 股/只` 需要 **每个市场各 5 万市值 = 10 万账户**，却标成「5 万本金」。
   ⇒ 5j/5k 的「全板块 +13.28pp」实际是 10 万账户的数；5 万账户只有 **4.68pp**。

2. **打新 pp 随 position_scale 缩放**：额度 ∝ 日均持仓市值 ⇒ `打新 pp ∝ scale`
   （阶梯线性，见曲面表）。5k 前沿把它当常数（`IPO_PP=2.00`）加到每一档，
   **系统性高估低仓位档**，越低仓位高估越多。

3. **转债打新是绝对金额不是百分比**：信用申购、顶格额度与市值无关 ⇒ 每年约 780 元，
   对 5 万账户是 1.56pp，对 62 万账户只有 **0.13pp**。5k 前沿把 1.56pp 加进了 62 万级
   的组合里，高估 12 倍。

输出 data/stock/_r5m_ipo_surface.csv + data/stock/_r5m_ipo_sample.parquet（复用缓存）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import akshare as ak

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 80)

LO = pd.Timestamp("2022-09-19")
HI = pd.Timestamp("2026-11-24")
CASH_YR, DIV_YR = 0.01449, 0.0029
CB_IPO_YUAN = 780.0          # 转债打新：信用申购，绝对金额（5万账户实测 1.56pp × 5万）
CACHE = Path("data/stock/_r5m_ipo_sample.parquet")
SURF = Path("data/stock/_r5m_ipo_surface.csv")

# ---------------- 1. 样本（带缓存） ----------------
if CACHE.exists():
    m = pd.read_parquet(CACHE)
else:
    a = ak.stock_new_ipo_cninfo()
    a["上市日期"] = pd.to_datetime(a["上市日期"], errors="coerce")
    a = a.rename(columns={"证劵代码": "code"})
    a["code"] = a["code"].astype(str).str.zfill(6)
    b = ak.stock_xgsr_ths()
    b = b.rename(columns={"股票代码": "code", "上市日期": "ldate"})
    b["code"] = b["code"].astype(str).str.zfill(6)
    b["ldate"] = pd.to_datetime(b["ldate"], errors="coerce")
    bb = b[["code", "ldate", "发行价", "首日收盘价"]].rename(
        columns={"发行价": "px_raw", "首日收盘价": "c1_raw"})
    m = a.merge(bb, on="code", how="inner")
    m["d"] = m["上市日期"].fillna(m["ldate"])
    m = m[(m["d"] >= LO) & (m["d"] <= HI)].copy()
    m["rate"] = pd.to_numeric(m["上网发行中签率"], errors="coerce")
    m["cap_wan"] = pd.to_numeric(m["网上申购上限"], errors="coerce")
    m["px"] = pd.to_numeric(m["px_raw"], errors="coerce")
    m["c1"] = pd.to_numeric(m["c1_raw"], errors="coerce")
    m = m.dropna(subset=["rate", "cap_wan", "px", "c1"])
    m = m[(m["rate"] > 0) & (m["cap_wan"] > 0) & (m["px"] > 0)].copy()

    def side(code):
        c = str(code)
        return "SH" if c.startswith(("60", "68")) else ("SZ" if c.startswith(("00", "30")) else "BJ")

    def board(code):
        c = str(code)
        if c.startswith("68"):
            return "科创板(50万)"
        if c.startswith("30"):
            return "创业板(10万)"
        if c.startswith(("60", "00")):
            return "主板(0门槛)"
        return "北交所(50万)"

    m["side"] = m["code"].map(side)
    m["board"] = m["code"].map(board)
    m = m[m["side"].isin(["SH", "SZ"])].copy()
    m[["code", "d", "rate", "cap_wan", "px", "c1", "side", "board"]].to_parquet(
        CACHE, index=False)

m["gain_pct"] = m["c1"] / m["px"] - 1
yrs = (HI - LO).days / 365.25
print("=" * 100)
print("A. 样本  %s ~ %s  %d 只（沪深，剔除北交所规则差异）" % (LO.date(), HI.date(), len(m)))
print("=" * 100)
print(m.groupby(["board", "side"]).size().unstack(fill_value=0).to_string())
print("中签率 中位 %.4f%%   首日涨幅 中位 %+.1f%%   破发 %.1f%%"
      % (m["rate"].median(), m["gain_pct"].median() * 100, (m["gain_pct"] < 0).mean() * 100))


def ipo_pp(cap, scale, boards, sh_frac=0.5):
    """(资产规模, 仓位) 下的打新 pp/年。额度按真实规则取整并按申购上限截断。"""
    mv = cap * scale
    quota = {"SH": np.floor(mv * sh_frac / 1e4) * 1000,
             "SZ": np.floor(mv * (1 - sh_frac) / 5e3) * 500}
    sub = m[m["board"].isin(boards)]
    q = np.minimum(sub["side"].map(quota).values, sub["cap_wan"].values * 1e4)
    gain = q * (sub["rate"].values / 100.0) * (sub["c1"].values - sub["px"].values)
    return float(gain.sum()) / yrs / cap * 100


BOARDS = {"main": ["主板(0门槛)"],
          "b10w": ["主板(0门槛)", "创业板(10万)"],
          "ball": ["主板(0门槛)", "创业板(10万)", "科创板(50万)"]}

print()
print("=" * 100)
print("B. 打新 pp/年 曲面（行=资产规模，列=position_scale；全板块 = 需 50 万权限）")
print("=" * 100)
caps = [50_000, 100_000, 200_000, 500_000, 620_000, 1_000_000, 2_000_000]
scales = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]
recs = []
for cp in caps:
    for sc in scales:
        recs.append(dict(cap=cp, scale=sc,
                         main=ipo_pp(cp, sc, BOARDS["main"]),
                         b10w=ipo_pp(cp, sc, BOARDS["b10w"]),
                         ball=ipo_pp(cp, sc, BOARDS["ball"])))
surf = pd.DataFrame(recs)
surf.to_csv(SURF, index=False, encoding="utf-8-sig")

for key, label in (("main", "仅主板（5万可达）"), ("b10w", "主板+创业板（10万）"),
                   ("ball", "全板块（50万）")):
    print("\n[%s]" % label)
    piv = surf.pivot(index="cap", columns="scale", values=key).round(2)
    piv.index = ["%.0f万" % (c / 1e4) for c in piv.index]
    print(piv.to_string())

print("\n同一资产规模内，打新 pp / scale=1.0 的比值（检验是否线性于仓位）：")
for cp in (50_000, 620_000):
    row = surf[surf.cap == cp].set_index("scale")["ball"]
    print("  %.0f万: %s" % (cp / 1e4, (row / row.loc[1.0]).round(3).tolist()))

print()
print("=" * 100)
print("C. 三项收入的正确合成")
print("=" * 100)
print("打新 pp 随 scale 缩放；转债打新是绝对金额 %.0f 元/年（pp = %.0f/资产）" % (CB_IPO_YUAN, CB_IPO_YUAN))
print("现金 %.3f%% × (1−s)；股息 %.2f%% × s" % (CASH_YR * 100, DIV_YR * 100))

BASE = {1.0: (47.35, -38.62), 0.8: (38.86, -37.26), 0.6: (27.01, -28.90),
        0.4: (16.83, -19.56)}


def income(cap, s, boards="main"):
    ipo = ipo_pp(cap, s, BOARDS[boards])
    cb = CB_IPO_YUAN / cap * 100
    cash = (1 - s) * CASH_YR * 100
    div = s * DIV_YR * 100
    return ipo, cb, cash, div


for cap, boards, tag in ((50_000, "main", "5 万账户 · 仅主板（真实可达）"),
                         (620_000, "ball", "62 万账户 · 全板块（CTA 腿门槛）")):
    print("\n--- %s ---" % tag)
    print("%6s %9s %9s %7s %7s %7s %7s %9s %9s" %
          ("scale", "基线年化", "基线回撤", "打新", "转债", "现金", "股息", "修正年化", "Calmar"))
    for s, (b_ann, b_dd) in BASE.items():
        ipo, cb, cash, div = income(cap, s, boards)
        ann = b_ann + ipo + cb + cash + div
        print("%6.1f %9.2f %9.2f %7.2f %7.2f %7.2f %7.2f %9.2f %9.3f" %
              (s, b_ann, b_dd, ipo, cb, cash, div, ann, ann / abs(b_dd)))

print()
print("=" * 100)
print("D. 结论")
print("=" * 100)
print("1. 「打新 +13.28pp」是 10 万账户（每股各 5 万市值）的数，不是 5 万。5 万全板块 4.68pp。")
print("2. 打新 pp 阶梯线性于 position_scale —— 5k 前沿把它当常数，低仓位档高估最多。")
print("3. 转债打新是绝对金额：5 万账户 1.56pp，62 万账户 0.13pp —— 前沿里加错了 12 倍。")
print("4. 因此「回撤≤20% 档年化 20.97%」不成立；5 万账户在 s0.4 只能做主板打新。")
