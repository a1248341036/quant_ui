"""数据面盘点：全历史覆盖的未用列候选因子 val 段（2023-2024）月频 rank-IC 预筛。

只读 6y 缓存；探索用 val 段，test 段（2025+）不消费。
"""
import numpy as np
import pandas as pd

CACHE = r"artifacts\panel\cache\panel_v11_d0ce05c81aeb1493_all.parquet"
COLS = [
    "datetime", "instrument", "close", "not_st", "is_trade",
    "label_20d_close_to_close", "amount", "float_cap", "turnover_rate",
    "inst_ratio", "inst_fund_ratio", "inst_fund_mv", "inst_insurance_mv",
    "inst_qfii_mv", "inst_trust_mv", "inst_broker_mv", "inst_social_security_mv",
    "mgn_short_sell_vol", "mgn_balance", "mgn_buy",
    "th_inst_count", "th_top10_pct", "exp_net_profit", "exp_revenue",
    "holder_avg_value", "div_days_to_ex", "unlock_days_to_next",
    "ds_delay_days", "ff_medium_net", "bt_premium_wavg",
]
print("loading cache …")
df = pd.read_parquet(CACHE, columns=COLS)
df = df[(df["is_trade"] == 1) & (df["not_st"] == 1)]
print("rows", len(df), df["datetime"].min(), df["datetime"].max())
# 训练窗（2020-2022）与 val 窗（2023-2024）覆盖率
for w, lo, hi in [("train 20-22", "2020-01-01", "2022-12-31"), ("val 23-24", "2023-01-01", "2024-12-31")]:
    d = df[(df["datetime"] >= lo) & (df["datetime"] <= hi)]
    cov = {c: round(d[c].notna().mean(), 3) for c in COLS[5:]}
    print(w, "coverage:", {k: v for k, v in cov.items() if v > 0.05})


def pivot(col):
    return df.pivot_table(index="datetime", columns="instrument", values=col, aggfunc="last").sort_index()


P = {c: pivot(c) for c in COLS[2:]}
fwd20 = P["label_20d_close_to_close"]

def chg(p, n=60):
    return p - p.shift(n)

def rma(p, n=20):
    return p.rolling(n, min_periods=max(2, n // 4)).mean()

factors = {
    # 机构持仓细分（季频 → 用 60 日差分近似季度变化）
    "inst_ratio_chg": chg(P["inst_ratio"]),
    "inst_fund_ratio_chg": chg(P["inst_fund_ratio"]),
    "inst_ins_mv_chg": chg(P["inst_insurance_mv"]),
    "inst_qfii_mv_chg": chg(P["inst_qfii_mv"]),
    "inst_trust_mv_chg": chg(P["inst_trust_mv"]),
    "inst_social_mv_chg": chg(P["inst_social_security_mv"]),
    "inst_broker_mv_chg": chg(P["inst_broker_mv"]),
    # 调研
    "th_heat_chg": chg(rma(P["th_inst_count"])),
    "th_top10_chg": chg(rma(P["th_top10_pct"])),
    # 两融
    "mgn_bal_ratio_chg": chg(P["mgn_balance"] / P["float_cap"]),
    "mgn_buy_ratio": rma(P["mgn_buy"]) / rma(P["amount"], 20),
    "short_press": -(rma(P["mgn_short_sell_vol"]) / rma(P["amount"], 20)),
    # 资金流中单净流入（未用）
    "ff_med_ratio": rma(P["ff_medium_net"]) / rma(P["amount"], 20),
    # 大宗折价
    "bt_prem": rma(P["bt_premium_wavg"], 60),
    # 分红临近（除息日历）
    "div_near": -(P["div_days_to_ex"].clip(upper=40)),
    # 解禁临近
    "unlock_near": -(P["unlock_days_to_next"].clip(upper=60)),
    # 披露延迟（越拖越差）
    "ds_delay": P["ds_delay_days"],
    # 股东户均市值
    "holder_avg_value": P["holder_avg_value"],
}

month_ends = P["close"].index.to_series().groupby(P["close"].index.to_period("M")).max()
print("%-20s %4s %8s %8s" % ("factor", "n_m", "IC_mean", "ICIR_ann"))
for name, f in factors.items():
    ics = []
    for me in month_ends:
        ts = pd.Timestamp(me)
        if ts not in f.index or ts not in fwd20.index or ts < pd.Timestamp("2023-01-01") or ts > pd.Timestamp("2024-12-31"):
            continue
        x = f.loc[ts].replace([np.inf, -np.inf], np.nan).dropna()
        y = fwd20.loc[ts].reindex(x.index).dropna()
        common = x.index.intersection(y.index)
        if len(common) < 200:
            continue
        ics.append(x[common].rank().corr(y[common].rank()))
    s = pd.Series(ics).dropna()
    if len(s) < 10:
        print("%-20s %4d  (insufficient months)" % (name, len(s)))
        continue
    print("%-20s %4d %8.4f %8.3f" % (name, len(s), s.mean(), s.mean() / s.std() * np.sqrt(12)))
