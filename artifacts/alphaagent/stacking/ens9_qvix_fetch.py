# -*- coding: utf-8 -*-
"""第 5 轮 步骤1：抓 500ETF 期权 QVIX 全历史，与各指数实现波动做校准对比。

目的：第 20 条（期权保护）的成本假设是 `iv = bench 实现波动 x 1.10`，
这是 BS 模型价不是盘口价（边界②）。QVIX 是真实的期权隐含波动率指数，
用它替换掉那个假设，就能把边界②从推测变成实测。

关键待答问题：
  A. QVIX 的量级到底是多少？(45% 看着偏高，需核对是否口径/单位问题)
  B. QVIX 相对「中证1000 实现波动」和「中证500 实现波动」的比值是多少？
     如果比值 < 1.10，说明我第 4 轮的假设是保守的（好事）；
     如果比值 > 1.10，说明我低估了权利金（要修正结论）。
  C. put 买在 510500 上、组合基准是中证1000 —— 这个标的错配有多大？

输出：data/stock/qvix500.parquet + 校准打印
"""
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT = "data/stock/qvix500.parquet"


def fetch_qvix():
    import akshare as ak

    df = ak.index_option_500etf_qvix()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    s = pd.to_numeric(df["close"], errors="coerce")
    s = s.where(s > 1.0)  # 0 / NaN 都是缺失
    return s.dropna().rename("qvix")


def realized_vol(close: pd.Series, win=20):
    r = close.pct_change()
    return r.rolling(win, min_periods=max(5, win // 4)).std() * np.sqrt(252)


def bench_close():
    """中证1000 收盘（与第 4 轮一致的数据源：本地 510500 日线 + 中证1000 由引擎 bench）

    这里只需要量级校准，用 akshare 直接取指数日线；失败则退回面板缓存。
    """
    import akshare as ak

    out = {}
    for code, name in (("000852", "csi1000"), ("000905", "csi500")):
        try:
            df = ak.index_zh_a_hist(symbol=code, period="daily",
                                    start_date="20200101", end_date="20261231")
            df["日期"] = pd.to_datetime(df["日期"])
            out[name] = df.set_index("日期")["收盘"].astype(float).sort_index()
            print("[OK] index_zh_a_hist %s rows=%d" % (code, len(out[name])))
        except Exception as e:  # noqa: BLE001
            print("[ERR] index_zh_a_hist %s %s %s" % (code, type(e).__name__, str(e)[:100]))
    return out


def main():
    q = fetch_qvix()
    q.to_frame().to_parquet(OUT)
    print("\n=== QVIX 500ETF ===")
    print("rows=%d  %s ~ %s" % (len(q), q.index[0].date(), q.index[-1].date()))
    print("分位: min %.2f  p5 %.2f  p25 %.2f  median %.2f  p75 %.2f  p95 %.2f  max %.2f"
          % (q.min(), q.quantile(.05), q.quantile(.25), q.median(),
             q.quantile(.75), q.quantile(.95), q.max()))
    print("\n逐年中位 IV (%):")
    print((q.groupby(q.index.year).median()).round(2).to_string())

    px = bench_close()
    print("\n=== QVIX vs 实现波动 (20日日频, 年化%) ===")
    rows = []
    for name, close in px.items():
        rv = realized_vol(close)
        j = pd.concat([q, rv.rename("rv")], axis=1).dropna()
        if j.empty:
            print("[skip] %s 无重叠" % name)
            continue
        ratio = (j["qvix"] / 100.0) / j["rv"]
        print("\n%s: 重叠 %d 日  %s ~ %s" % (name, len(j), j.index[0].date(), j.index[-1].date()))
        print("  QVIX 中位 %.2f%%  实现波动中位 %.2f%%" %
              (j["qvix"].median(), j["rv"].median() * 100))
        print("  比值 iv/rv: 中位 %.3f  p5 %.3f  p25 %.3f  p75 %.3f  p95 %.3f  >1.10 占比 %.1f%%"
              % (ratio.median(), ratio.quantile(.05), ratio.quantile(.25),
                 ratio.quantile(.75), ratio.quantile(.95), (ratio > 1.10).mean() * 100))
        rows.append((name, ratio.median(), ratio.quantile(.75)))

    if rows:
        print("\n=== 结论候选：iv 溢价倍数 ===")
        for name, med, p75 in rows:
            print("  %-8s 中位 %.3f  p75 %.3f  -> 第4轮用的 1.10 是%s"
                  % (name, med, p75, "保守" if med < 1.10 else "偏乐观"))

    if len(px) == 2:
        a, b = px["csi1000"], px["csi500"]
        ra, rb = a.pct_change(), b.pct_change()
        jj = pd.concat([ra.rename("a"), rb.rename("b")], axis=1).dropna()
        print("\n=== 标的错配：中证1000 vs 中证500 日收益 ===")
        print("  corr %.3f  beta(1000~500) %.3f  年化波动 %.2f%% vs %.2f%%"
              % (jj["a"].corr(jj["b"]),
                 np.polyfit(jj["b"], jj["a"], 1)[0],
                 jj["a"].std() * np.sqrt(252) * 100,
                 jj["b"].std() * np.sqrt(252) * 100))


if __name__ == "__main__":
    main()
