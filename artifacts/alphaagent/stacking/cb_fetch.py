# -*- coding: utf-8 -*-
"""拉全量可转债日线 → data/cb/cb_daily.parquet。

## 为什么做这件事（本轮的判断）

前 18 条证伪全在「A 股股票多头」这一个资产族内。该族的多头组合
`波动/回撤` 被锁在 0.66~0.80（由 A 股单边下跌 + 小微盘流动性踩踏的分布形状决定），
而 Calmar 2.0 在 β 对冲最优态（`波动/回撤`=0.793）下要求夏普 2.53。

**可转债是不同的分布形状**：债底给下界、股性给上界 → 收益正偏 → `波动/回撤` 天然更高。
且转债无印花税（股票成本里占 1.1pp）、T+0、1 手约 1000 元 → 5 万可持 20+ 只，可执行。

## 数据源

akshare（Tushare token 2026-12 已失效，akshare 免 token 可用）：
- `bond_zh_cov()`            上市/待上市转债一览（含正股代码、转股价，快照）
- `bond_zh_hs_cov_daily(sym)` 单只转债日线 OHLCV

代码 → 交易所前缀：`11xxxx` → sh，`12xxxx` → sz。

## 落盘

`data/cb/cb_daily.parquet`  columns = [code, date, open, high, low, close, volume]
`data/cb/cb_basic.parquet`  来自 bond_zh_cov 的快照

断点续跑：每 50 只落一次临时 parquet，已存在的 code 跳过。
"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd

OUT = Path("data/cb")
OUT.mkdir(parents=True, exist_ok=True)
DAILY = OUT / "cb_daily.parquet"
BASIC = OUT / "cb_basic.parquet"
TMP = OUT / "_parts"
TMP.mkdir(exist_ok=True)


def _prefix(code: str) -> str:
    return "sh" if code.startswith("11") else "sz"


def fetch_basic() -> pd.DataFrame:
    import akshare as ak
    df = ak.bond_zh_cov()
    df = df.rename(columns={
        "债券代码": "code", "债券简称": "name", "正股代码": "stk_code",
        "转股价": "conv_price", "正股价": "stk_price", "债现价": "price",
        "转股溢价率": "premium", "发行规模": "issue_size",
        "信用评级": "rating", "上市时间": "list_date",
    })
    keep = [c for c in ["code", "name", "stk_code", "conv_price", "stk_price",
                        "price", "premium", "issue_size", "rating", "list_date"]
            if c in df.columns]
    df = df[keep].copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    df.to_parquet(BASIC, index=False)
    return df


def fetch_one(code: str) -> pd.DataFrame | None:
    import akshare as ak
    for attempt in range(3):
        try:
            d = ak.bond_zh_hs_cov_daily(symbol=f"{_prefix(code)}{code}")
            if d is None or d.empty:
                return None
            d = d.copy()
            d["code"] = code
            d["date"] = pd.to_datetime(d["date"])
            return d[["code", "date", "open", "high", "low", "close", "volume"]]
        except Exception:
            if attempt == 2:
                print(f"  [fail] {code} {traceback.format_exc().splitlines()[-1][:100]}",
                      flush=True)
                return None
            time.sleep(1.0 + attempt)
    return None


def main() -> int:
    print("拉转债一览 ...", flush=True)
    basic = fetch_basic()
    print(f"  basic {basic.shape}", flush=True)

    # 已抓过的 code
    done: set[str] = set()
    frames: list[pd.DataFrame] = []
    if DAILY.exists():
        old = pd.read_parquet(DAILY)
        frames.append(old)
        done = set(old["code"].astype(str).unique())
        print(f"  已有 {len(done)} 只 / {len(old)} 行", flush=True)
    for p in sorted(TMP.glob("part_*.parquet")):
        d = pd.read_parquet(p)
        frames.append(d)
        done |= set(d["code"].astype(str).unique())

    todo = [c for c in basic["code"].tolist() if c not in done]
    print(f"  待抓 {len(todo)} 只", flush=True)

    buf: list[pd.DataFrame] = []
    t0 = time.time()
    for i, code in enumerate(todo, 1):
        d = fetch_one(code)
        if d is not None:
            buf.append(d)
        if i % 50 == 0:
            if buf:
                pd.concat(buf, ignore_index=True).to_parquet(
                    TMP / f"part_{int(time.time())}.parquet", index=False)
                buf = []
            el = time.time() - t0
            print(f"  {i}/{len(todo)}  {el/60:.1f}min  eta {el/i*(len(todo)-i)/60:.1f}min",
                  flush=True)
        time.sleep(0.05)

    if buf:
        frames.append(pd.concat(buf, ignore_index=True))
    for p in sorted(TMP.glob("part_*.parquet")):
        frames.append(pd.read_parquet(p))
    all_df = pd.concat(frames, ignore_index=True).drop_duplicates(["code", "date"])
    all_df = all_df.sort_values(["date", "code"]).reset_index(drop=True)
    all_df.to_parquet(DAILY, index=False)
    print(f"\n完成：{all_df['code'].nunique()} 只 / {len(all_df)} 行 / "
          f"{all_df['date'].min().date()} ~ {all_df['date'].max().date()}", flush=True)
    print(f"落盘 {DAILY}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
