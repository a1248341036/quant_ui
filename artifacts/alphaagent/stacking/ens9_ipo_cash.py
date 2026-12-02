# -*- coding: utf-8 -*-
"""5i 步骤 3：打新收益本地实测 —— 5 万市值逐只 IPO 期望收益，按年汇总折算 pp/年。
数据：stock_new_ipo_cninfo（中签率 + 网上申购上限）+ stock_xgsr_ths（发行价/首日收盘）。
口径：期望中签股数 = 申购股数 × 中签率；每股收益 = 首日收盘 - 发行价（破发为负）。
额度规则：沪/深 每 1 万元市值 = 1000 股申购额度，且受该 IPO「网上申购上限」约束。
输出 data/stock/r5i_ipo.parquet + 文本报告。
"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import akshare as ak

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)

LO = pd.Timestamp("2022-09-19")
HI = pd.Timestamp("2026-11-24")
CAP = 50_000.0

# ---------- 1. 拉数据 ----------
a = ak.stock_new_ipo_cninfo()
a["上市日期"] = pd.to_datetime(a["上市日期"], errors="coerce")
a["申购日期"] = pd.to_datetime(a["申购日期"], errors="coerce")
a = a.rename(columns={"证劵代码": "code"})
a["code"] = a["code"].astype(str).str.zfill(6)

b = ak.stock_xgsr_ths()
b = b.rename(columns={"股票代码": "code", "上市日期": "ldate"})
b["code"] = b["code"].astype(str).str.zfill(6)
b["ldate"] = pd.to_datetime(b["ldate"], errors="coerce")

m = a.merge(b[["code", "ldate", "发行价", "首日收盘价", "首日涨跌幅", "是否破发"]],
            on="code", how="inner", suffixes=("", "_x"))
m["d"] = m["上市日期"].fillna(m["ldate"])
m = m[(m["d"] >= LO) & (m["d"] <= HI)].copy()
m["rate"] = pd.to_numeric(m["上网发行中签率"], errors="coerce")
m["cap_wan"] = pd.to_numeric(m["网上申购上限"], errors="coerce")   # 万股
m["px"] = pd.to_numeric(m["发行价"], errors="coerce")
m["c1"] = pd.to_numeric(m["首日收盘价"], errors="coerce")
m = m.dropna(subset=["rate", "cap_wan", "px", "c1"])
m = m[(m["rate"] > 0) & (m["cap_wan"] > 0) & (m["px"] > 0)]
m["gain_pct"] = m["c1"] / m["px"] - 1

print("=" * 78)
print("A. 样本")
print("=" * 78)
print("窗口 %s ~ %s，可用 IPO %d 只" % (LO.date(), HI.date(), len(m)))
print("按上市年份：")
print(m.groupby(m["d"].dt.year).size().to_string())
print("中签率(%%) 分位：min %.4f p25 %.4f 中位 %.4f p75 %.4f max %.4f"
      % (m["rate"].min(), m["rate"].quantile(.25), m["rate"].median(),
         m["rate"].quantile(.75), m["rate"].max()))
print("首日涨幅分位：min %+.1f%% p25 %+.1f%% 中位 %+.1f%% p75 %+.1f%% max %+.1f%%"
      % (m["gain_pct"].min() * 100, m["gain_pct"].quantile(.25) * 100,
         m["gain_pct"].median() * 100, m["gain_pct"].quantile(.75) * 100,
         m["gain_pct"].max() * 100))
print("破发(首日收盘<发行价) 占比 %.1f%%"
      % ((m["gain_pct"] < 0).mean() * 100))

# ---------- 2. 额度与期望收益 ----------
# 情景一：5 万全押单一市场（额度 5000 股/只，受上限约束）—— 上界
# 情景二：沪深各 2.5 万（每只 2500 股额度）—— 现实
# 情景三：保守 2 万市值（额度 2000 股）
def sim(shares_per_ipo, label):
    q = np.minimum(shares_per_ipo, m["cap_wan"].values * 1e4)
    r = m["rate"].values / 100.0
    exp_shares = q * r
    gain = exp_shares * (m["c1"].values - m["px"].values)
    out = pd.DataFrame({"d": m["d"].values, "q": q, "exp_shares": exp_shares,
                        "gain": gain})
    out["y"] = out["d"].dt.year
    by_y = out.groupby("y")["gain"].sum()
    yrs = (HI - LO).days / 365.25
    tot = float(gain.sum())
    print("\n[%s] 每只额度 %d 股（上限约束后中位 %.0f 股）" % (label, shares_per_ipo, np.median(q)))
    print("  累计期望收益 %.0f 元 / %.2f 年 => 年均 %.0f 元 => 对 5 万净值 %.2f pp/年"
          % (tot, yrs, tot / yrs, tot / yrs / CAP * 100))
    print("  逐年：" + "  ".join("%d:%+.0f元" % (y, v) for y, v in by_y.items()))
    return tot / yrs / CAP * 100

print()
print("=" * 78)
print("B. 打新期望收益（5 万本金）")
print("=" * 78)
e_hi = sim(5000, "情景一 5 万全押单市场（上界）")
e_mid = sim(2500, "情景二 沪深各 2.5 万（现实）")
e_lo = sim(2000, "情景三 2 万市值（保守）")

# ---------- 3. 敏感性：中签率整体 ×0.5 / ×2 ----------
print()
print("=" * 78)
print("C. 敏感性（中签率整体缩放，情景二基准）")
print("=" * 78)
base_rate = m["rate"].values.copy()
for k in (0.5, 1.0, 1.5, 2.0):
    m["rate"] = base_rate * k
    v = sim(2500, "rate x%.1f" % k)
m["rate"] = base_rate

# ---------- 4. 板块拆分：5 万新账户只有主板权限 ----------
def board(c):
    c = str(c).zfill(6)
    if c.startswith("688"):
        return "科创板(需50万+2年)"
    if c.startswith(("300", "301")):
        return "创业板(需10万+2年)"
    if c.startswith(("8", "920", "430")):
        return "北交所(需50万+2年)"
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003")):
        return "主板(无门槛)"
    return "其他"

m["board"] = m["code"].map(board)
print()
print("=" * 78)
print("E. 板块拆分（关键：5 万新账户只能打主板）")
print("=" * 78)
tab = m.groupby("board").agg(
    n=("code", "size"),
    rate=("rate", "median"),
    gain=("gain_pct", "median"),
    pos=("gain_pct", lambda s: (s > 0).mean() * 100),
)
tab["gain"] = tab["gain"] * 100
print(tab.round(3).to_string())
print("\n主板首日涨幅分位：min %+.2f%% 中位 %+.2f%% max %+.2f%%"
      % (m[m.board == "主板(无门槛)"]["gain_pct"].min() * 100,
         m[m.board == "主板(无门槛)"]["gain_pct"].median() * 100,
         m[m.board == "主板(无门槛)"]["gain_pct"].max() * 100))


def sim_board(sub, shares_per_ipo, label):
    q = np.minimum(shares_per_ipo, sub["cap_wan"].values * 1e4)
    r = sub["rate"].values / 100.0
    gain = q * r * (sub["c1"].values - sub["px"].values)
    yrs = (HI - LO).days / 365.25
    tot = float(gain.sum())
    print("  %-26s n=%3d 累计%.0f元 年均%.0f元 = %+.2f pp/年  (逐年 %s)"
          % (label, len(sub), tot, tot / yrs, tot / yrs / CAP * 100,
             " ".join("%d:%+.0f" % (y, v) for y, v in
                      pd.DataFrame({"y": sub["d"].dt.year.values, "g": gain})
                      .groupby("y")["g"].sum().items())))
    return tot / yrs / CAP * 100


print("\n按权限可达性重算（沪深各 2.5 万 = 每只 2500 股额度）：")
r_all = sim_board(m, 2500, "全板块(不可达)")
r_main = sim_board(m[m.board == "主板(无门槛)"], 2500, "仅主板(5万可达)")
r_main_hi = sim_board(m[m.board == "主板(无门槛)"], 5000, "仅主板/5万单市场(上界)")
r_10w = sim_board(m[m.board.isin(["主板(无门槛)", "创业板(需10万+2年)"])], 5000,
                  "主板+创业板(需10万)")
r_50w = sim_board(m, 5000, "含科创板/北交所(需50万)")

print()
print("=" * 78)
print("F. 结论")
print("=" * 78)
print("打新 pp/年（5 万本金）：")
print("  含全部板块（需 50 万权限）：%+.2f" % r_50w)
print("  主板+创业板（需 10 万）：   %+.2f" % r_10w)
print("  仅主板（5 万新账户可达）：  %+.2f ~ %+.2f" % (r_main, r_main_hi))
print("现金端（511880 实测 1.449%%，s0.8 的 20%% 现金）：+%.2f pp/年" % (1.449 * 0.20))
print("=> 5 万账户合计 +%.2f ~ %+.2f pp/年（此前假设 +2.40）"
      % (r_main + 1.449 * 0.20, r_main_hi + 1.449 * 0.20))
print("注：样本窗口内 2022 全年与 2023 大部分 IPO 未进 cninfo 索引（2023 仅 14 只），"
      "覆盖以 2024-2026 为主，属收益上档。")
