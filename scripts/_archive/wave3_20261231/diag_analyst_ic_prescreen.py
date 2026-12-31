"""分析师列（rc_）候选因子 val 段（2023-2024）月频 rank-IC 预筛。

只读缓存面板，不跑完整 harness；探索性预筛允许用 val 段（2023-2024），
test 段（2025+）不在此消费。口径：月频采样、label_20d、非 ST。
"""
import numpy as np
import pandas as pd

CACHE = r"artifacts\panel\cache\panel_v11_3af83473db603745_all.parquet"
COLS = [
    "datetime", "instrument", "close", "not_st", "is_trade",
    "label_20d_close_to_close", "rc_eps_y", "rc_pe_y", "rc_rating",
    "rc_days_since", "rc_cnt_90d", "rc_pe_y", "amount", "float_cap",
    "mgn_short_sell_vol", "inst_ratio", "th_inst_count",
]
print("loading cache …")
df = pd.read_parquet(CACHE, columns=COLS)
df = df[(df["is_trade"] == 1) & (df["not_st"] == 1)]
df = df[df["datetime"] <= "2024-12-31"]
print("rows", len(df), df["datetime"].min(), df["datetime"].max())


def pivot(col):
    return df.pivot_table(index="datetime", columns="instrument", values=col, aggfunc="last").sort_index()


P = {c: pivot(c) for c in COLS[2:]}

close = P["close"]
fwd20 = P["label_20d_close_to_close"]

factors = {}
# 1) 预期盈利收益率（分析师预期 E/P）
factors["rc_ep"] = P["rc_eps_y"] / close
# 2) 预期 P/E 低（便宜）
factors["rc_pe_inv"] = -P["rc_pe_y"]
# 3) 研报新鲜度（越新越好）
factors["rc_fresh"] = -P["rc_days_since"]
# 4) 覆盖热度变化（60 交易日）
cnt = P["rc_cnt_90d"].rolling(60, min_periods=1).mean()
factors["rc_cover_chg"] = cnt - cnt.shift(60)
# 5) 评级水平（分数越高越乐观：2=买入）
factors["rc_rating"] = P["rc_rating"]
# 6) 融券卖出压力（负向）
amt_ma = P["amount"].rolling(20, min_periods=5).mean()
factors["short_press"] = -(P["mgn_short_sell_vol"].rolling(20, min_periods=5).mean() / amt_ma)
# 7) 机构持仓变化（60 日）
factors["inst_chg"] = P["inst_ratio"] - P["inst_ratio"].shift(60)
# 8) 调研热度变化（60 日）
th = P["th_inst_count"].rolling(20, min_periods=1).mean()
factors["th_heat_chg"] = th - th.shift(60)

# 月频采样：每月最后一个交易日
month_ends = close.index.to_series().groupby(close.index.to_period("M")).max()

rows = []
for name, f in factors.items():
    ics = []
    for me in month_ends:
        if me not in f.index or me not in fwd20.index:
            continue
        x = f.loc[me].dropna()
        y = fwd20.loc[me].reindex(x.index).dropna()
        common = x.index.intersection(y.index)
        if len(common) < 200:
            continue
        x, y = x[common], y[common]
        ics.append(x.rank().corr(y.rank()))
    s = pd.Series(ics).dropna()
    if len(s) < 10:
        rows.append((name, len(s), np.nan, np.nan))
        continue
    rows.append((name, len(s), s.mean(), s.mean() / s.std() * np.sqrt(12)))

print("%-14s %4s %8s %8s" % ("factor", "n_m", "IC_mean", "ICIR_ann"))
for name, n, ic, icir in rows:
    print("%-14s %4d %8.4f %8.3f" % (name, n, ic, icir))
