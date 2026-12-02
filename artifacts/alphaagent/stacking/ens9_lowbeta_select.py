# -*- coding: utf-8 -*-
"""5 万本金版的 β 削减：不靠期货，靠选股层二次排序（先做零成本估算）。

## 为什么需要这条

`ens9_beta_hedge.py` 已证明「对冲 β 把夏普从 1.63 提到 2.27」，但 IM 一手
≈ 120 万名义 / 14.4 万保证金，**5 万本金一手都开不了**。那条路只能作为
"资金充足时的上界"，对 5 万账户不可执行。

于是问题变成：**5 万本金下能否零成本削减 β？**

思路：β 削减不一定占用额外资金 —— **在候选池里换一批低 β 的票就行**。
`ens9` 打分决定"买哪一批"（保住风格 alpha），在 top-N 候选里再按个股 β
二次排序，优先买 β 低的。零资金、零额外成本（换手不变，只是换人）。

## 本脚本 = 先算，不烧回测

用 6 年 panel 算每票 250 日滚动 β（对中证1000），逐月看：

1. `ens9` top10 的实际 β —— **如果已经很低，这条路就没空间**（低波风格
   本身就隐含低 β，归因已证实 ens9 是低波倾斜）；
2. top30 / top50 里 β 最低 10 只能低到多少；
3. 那些票的 `ens9` 分数比 top10 差多少（**这是代价**）。

## 判据（三条同时满足才值得跑回测）

- ① 候选池 β 跨度够大：top50 的 β (p90−p10) ≥ 0.4，说明有得选；
- ② 低 β 组 β 比 top10 **低 ≥0.15**（幅度够大回撤才按 β 缩得动）；
- ③ 低 β 组 ens9 分数 ≥ top10 均分的 **85%**（代价可接受）。

β 用向量化滚动均值算（`cov = E[r·rb] − E[r]E[rb]`），不用逐回归。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd

from alphaagent.data.adapters import cnequity as cne

BETA_WIN = 250
BENCH = "sh000852"


def rolling_beta() -> pd.DataFrame:
    print("加载面板...", flush=True)
    panel = cne.load_panel_from_cne(
        start="2019-10-01", end="2026-11-24", include_fundamentals=True,
        keep_columns=("close", "amount"))

    print("  透视 adj_close...", flush=True)
    close = panel["adj_close"].unstack("instrument").sort_index()
    close = close.loc[:, ~close.columns.duplicated()]
    n, k = close.shape
    print(f"  宽表 {n} 天 × {k} 只，行数 {panel.shape[0]}", flush=True)
    del panel

    r = close.pct_change(fill_method=None).astype("float32")
    del close

    idx = pd.read_parquet("data/stock/index.parquet")[["date", "code", "close"]]
    idx["date"] = pd.to_datetime(idx["date"]).dt.normalize()
    idx = idx[idx["code"] == BENCH].set_index("date")["close"].sort_index()
    b = idx.pct_change().reindex(r.index).astype("float32")

    print(f"  滚动 {BETA_WIN} 日 beta（向量化）...", flush=True)
    w = BETA_WIN
    mb = b.rolling(w, min_periods=int(w * 0.8)).mean()
    vb = (b * b).rolling(w, min_periods=int(w * 0.8)).mean() - mb * mb
    mr = r.rolling(w, min_periods=int(w * 0.8)).mean()
    mrb = r.mul(b, axis=0).rolling(w, min_periods=int(w * 0.8)).mean()
    beta = (mrb - mr.mul(mb, axis=0)).div(vb, axis=0)
    # panel 的 instrument 不是裸 6 位代码（引擎侧同样要 str.extract），
    # 必须先把 beta 的列名规整成 6 位，否则 score.code.map(beta) 会全 NaN。
    codes = beta.columns.astype(str).str.extract(r"(\d{6})", expand=False)
    beta.columns = codes.to_numpy()
    beta = beta.loc[:, ~pd.Index(beta.columns).duplicated()]
    print(f"  beta 列数 {beta.shape[1]}，样例 {list(beta.columns[:3])}", flush=True)
    return beta


def main() -> int:
    beta = rolling_beta()

    d = pd.read_parquet("data/stock/pred_ens9.parquet")[["date", "code", "score"]]
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = d["code"].astype(str).str.extract(r"(\d{6})", expand=False)
    d = d.dropna(subset=["code"])

    # 每月最后一个有分数的交易日 = 实际调仓日近似
    d = d.sort_values("date")
    month_end = d.groupby(d["date"].dt.to_period("M"))["date"].max()
    d = d[d["date"].isin(set(month_end.values))]
    print(f"\n调仓日 {d['date'].nunique()} 个（每月末），进入分析", flush=True)

    rows = []
    for dt, g in d.groupby("date"):
        if dt not in beta.index:
            continue
        bb = beta.loc[dt]
        g = g.copy()
        g["beta"] = g["code"].map(bb)
        g = g.dropna(subset=["beta", "score"])
        if len(g) < 50:
            continue
        g = g.sort_values("score", ascending=False).reset_index(drop=True)

        top10 = g.head(10)
        rec = dict(date=dt, n=len(g),
                   top10_beta=top10["beta"].mean(),
                   top10_score=top10["score"].mean(),
                   pool_beta_p10=g.head(50)["beta"].quantile(0.10),
                   pool_beta_p90=g.head(50)["beta"].quantile(0.90))
        for pool in (30, 50, 100):
            sub = g.head(pool).nsmallest(10, "beta")
            rec[f"low{pool}_beta"] = sub["beta"].mean()
            rec[f"low{pool}_score"] = sub["score"].mean()
            rec[f"low{pool}_rank"] = sub.index.to_numpy().mean() + 1
        rows.append(rec)

    a = pd.DataFrame(rows)
    print(f"有效调仓日 {len(a)}", flush=True)

    print("\n########## ens9 top10 的 beta 水平 ##########", flush=True)
    print("  均值 %.3f  中位 %.3f  p10 %.3f  p90 %.3f  （全样本策略 beta 实测 0.547）"
          % (a["top10_beta"].mean(), a["top10_beta"].median(),
             a["top10_beta"].quantile(.1), a["top10_beta"].quantile(.9)), flush=True)

    print("\n########## 候选池 beta 离散度（top50）##########", flush=True)
    span = a["pool_beta_p90"] - a["pool_beta_p10"]
    print("  p10 %.3f  p90 %.3f  跨度 均值 %.3f  中位 %.3f"
          % (a["pool_beta_p10"].mean(), a["pool_beta_p90"].mean(),
             span.mean(), span.median()), flush=True)

    print("\n########## 低 beta 10 只 vs top10 ##########", flush=True)
    print("  %-10s %9s %9s %11s %11s %9s"
          % ("候选池", "beta", "Δbeta", "ens9分数", "分数保留率", "平均名次"), flush=True)
    t10b, t10s = a["top10_beta"].mean(), a["top10_score"].mean()
    print("  %-10s %9.3f %9s %11.4f %11s %9s"
          % ("top10(基准)", t10b, "—", t10s, "100%", "1-10"), flush=True)
    summary = {}
    for pool in (30, 50, 100):
        bb = a[f"low{pool}_beta"].mean()
        ss = a[f"low{pool}_score"].mean()
        rk = a[f"low{pool}_rank"].mean()
        summary[pool] = dict(dbeta=bb - t10b, keep=ss / t10s)
        print("  %-10s %9.3f %+9.3f %11.4f %10.1f%% %9.0f"
              % (f"top{pool}低β10", bb, bb - t10b, ss, ss / t10s * 100, rk), flush=True)

    print("\n########## 判据 ##########", flush=True)
    print("  ① top50 beta 跨度 ≥ 0.40：实测 %.3f → %s"
          % (span.mean(), "过" if span.mean() >= 0.40 else "不过"), flush=True)
    for pool in (30, 50, 100):
        c2 = summary[pool]["dbeta"] <= -0.15
        c3 = summary[pool]["keep"] >= 0.85
        print("  %-10s ② Δbeta ≤ −0.15：%+.3f %s   ③ 分数保留 ≥85%%：%.1f%% %s  => %s"
              % (f"top{pool}", summary[pool]["dbeta"], "过" if c2 else "不过",
                 summary[pool]["keep"] * 100, "过" if c3 else "不过",
                 "值得回测" if (c2 and c3) else "封死"), flush=True)

    print("\n########## 逐年 top10 beta（看是否稳定）##########", flush=True)
    a["year"] = a["date"].dt.year
    for y, g in a.groupby("year"):
        print("  %d  top10 beta %.3f   top50跨度 %.3f   top50低β10 Δbeta %+.3f"
              % (y, g["top10_beta"].mean(),
                 (g["pool_beta_p90"] - g["pool_beta_p10"]).mean(),
                 g["low50_beta"].mean() - g["top10_beta"].mean()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
