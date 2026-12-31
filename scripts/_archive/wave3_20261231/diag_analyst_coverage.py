"""诊断：分析师列（rc_/ac_）在各训练窗口的覆盖率（6y 全量缓存）。"""
import polars as pl

lf = pl.scan_parquet(r"artifacts\panel\cache\panel_v11_d0ce05c81aeb1493_all.parquet")
cols = ["rc_eps_y", "rc_pe_y", "rc_rating", "rc_days_since", "rc_cnt_90d", "ac_eps_fy", "is_trade"]
df = lf.select(["datetime"] + cols).collect()
tr = df.filter(pl.col("is_trade") == 1)
windows = [
    ("2021-04-01", "2022-12-31"),
    ("2023-01-01", "2024-12-31"),
    ("2025-01-01", "2026-11-24"),
]
for lo, hi in windows:
    y1, m1, d1 = map(int, lo.split("-"))
    y2, m2, d2 = map(int, hi.split("-"))
    d = tr.filter(
        (pl.col("datetime") >= pl.date(y1, m1, d1)) & (pl.col("datetime") <= pl.date(y2, m2, d2))
    )
    print(lo, hi, "rows", d.height, {c: round(d[c].null_count() / d.height, 3) for c in cols[:-1]})
