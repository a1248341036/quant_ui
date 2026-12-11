#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""财报 PIT 对账：把「财报实际可得日 vs 面板使用日」算成可审计的读数。

**为什么需要**（P1-3，§70.249 / 缺陷 NJ）：项目里有两条独立的基本面 PIT 展开路径——
① 离线 `alphaagent/data/panel.py` → `fundamental.expand_quarterly_fundamentals_pit`
   （`np.searchsorted(side="right")` ⇒ 严格次一交易日生效）；
② CNE 适配器插件 `alphaagent/data/adapters/plugins/fundamental.py`
   （`join_asof(backward)`）。
两套实现的锚点约定此前不一致（②的 `allow_exact_matches` 默认 True ⇒ 公告当日即用），
而**生产训练面板走的是②**。本脚本用**与两条路径都无关**的第三方算法（pandas
`merge_asof(allow_exact_matches=False)`）重算「某交易日允许看到的最新报告期」，
再与插件输出逐行对账，把「有没有前视」变成 `n_mismatch` 计数。

三段检查：
- A 数据面：curated 根解析到哪、四个声明数据集是否都在。
- B 口径对账：插件展开 vs 独立重算，逐 (symbol, trade_date) 比 `end_date`。
- C 存量实证：抽样公告日，数存量缓存里「公告当日已经用了新报告」的行数
  （口径修复前的历史产物，只作量级记账，不回填）。

退出码：0 = 全部通过；1 = B 段发现违例；2 = 数据面缺失无法对账。
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

DATASETS = {
    "balancesheet": "funda_total_assets",
    "income": "funda_net_profit",
    "cashflow": "funda_ocf",
    "fina_indicator": "funda_roe",
}


def _plugin():
    from alphaagent.data.adapters.plugins import fundamental

    return fundamental


def check_data_face() -> tuple[bool, dict]:
    """A 段：curated 根 + 四个数据集是否都在。"""
    fundamental = _plugin()
    root = Path(fundamental._curated_root())
    files = {
        ds: (len(sorted((root / ds).rglob("*.parquet"))) if root.is_dir() else 0)
        for ds in DATASETS
    }
    absent = [ds for ds, n in files.items() if n == 0]
    print("[A] curated 根 =", root)
    for ds, n in files.items():
        print(f"    {ds:16s} parquet 文件 {n}")
    if absent:
        print(f"    [FAIL] 缺数据集 {absent} ⇒ 这些 funda_* 列会整族为 NaN")
    return not absent, {"root": str(root), "files": files, "absent": absent}


def _independent_expected(records: pd.DataFrame, dates: list) -> pd.DataFrame:
    """独立重算「某日允许看到的最新报告期」。

    `records` 列 = symbol/end_date/ann_date（多版本已按最早公告去重）。
    锚点严格晚一天：``searchsorted(side="left") - 1`` ⇒ 只认 ``ann_date < 当日``。
    这条算法与生产的两条实现都无关（numpy 逐票 searchsorted，不是 join_asof，
    也不是 polars/numpy 的 searchsorted right），用来做第三方对账。
    """
    days = pd.to_datetime(sorted(set(pd.to_datetime(dates)))).values.astype(
        "datetime64[ns]"
    )
    rows = []
    for sym, g in records.groupby("symbol", sort=True):
        # 同一 ann_date 可能一次披露多期（IPO 招股书把历史年报一起公开）
        # ⇒ 当日可见的最新报告期 = ann_date 之前的 end_date 累积最大值，不是某一行的值
        g = g.sort_values(["ann_date", "end_date"])
        ann = g["ann_date"].values.astype("datetime64[ns]")
        end = g["end_date"].values.astype("datetime64[ns]")
        running_max = np.maximum.accumulate(end)
        pos = np.searchsorted(ann, days, side="left") - 1
        ok = pos >= 0
        if not ok.any():
            continue
        rows.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "date": days[ok],
                    "end_date": running_max[pos[ok]],
                }
            )
        )
    if not rows:
        return pd.DataFrame(columns=["symbol", "date", "end_date"])
    return pd.concat(rows, ignore_index=True)


def check_caliber(start: str, end: str, max_rows: int) -> tuple[bool, dict]:
    """B 段：插件展开 vs 独立重算，逐 (symbol, trade_date) 比报告期。"""
    fundamental = _plugin()
    pdf = fundamental.load("fundamental", start=start, end=end)
    anchor = pdf.attrs.get("pit_anchor", "unknown")
    used = pd.DataFrame(pdf)[["ts_code", "trade_date", "end_date"]].rename(
        columns={"ts_code": "symbol", "trade_date": "date"}
    )
    used["date"] = pd.to_datetime(used["date"])
    used = used.dropna(subset=["end_date"])

    recs = []
    for ds in DATASETS:
        raw = fundamental._read_curated(ds).select(["symbol", "end_date", "ann_date"])
        recs.append(raw.to_pandas())
    rec = (
        pd.concat(recs)
        .dropna(subset=["ann_date"])
        .sort_values(["symbol", "end_date", "ann_date"])
        .drop_duplicates(["symbol", "end_date"], keep="first")
    )
    rec["end_date"] = pd.to_datetime(rec["end_date"])
    rec["ann_date"] = pd.to_datetime(rec["ann_date"])

    sample = used if len(used) <= max_rows else used.sample(max_rows, random_state=0)
    expected = _independent_expected(rec, sample["date"].tolist())
    merged = sample.merge(
        expected, on=["symbol", "date"], how="left", suffixes=("_used", "_exp")
    ).dropna(subset=["end_date_exp"])
    mismatch = merged[merged["end_date_used"] != merged["end_date_exp"]]

    print(
        f"[B] PIT 锚点 = {anchor}；抽样 {len(sample):,} 行（全量 {len(used):,}）"
        f"；可比 {len(merged):,} 行"
    )
    print(f"    报告期不一致（对账违例）：{len(mismatch):,}")
    if len(mismatch):
        print(mismatch.head(10).to_string())
    return len(mismatch) == 0, {
        "pit_anchor": anchor,
        "n_sampled": int(len(sample)),
        "n_compared": int(len(merged)),
        "n_mismatch": int(len(mismatch)),
    }


def _visible_value_index(records: pd.DataFrame) -> dict:
    """逐票构造「某日严格可见的最新报告期**取值**」查询表（numpy，与生产实现无关）。

    返回 ``symbol -> (ann_ns, value, best_idx)``：``ann_ns`` 已按 ``(ann_date, end_date)``
    升序；``best_idx[i]`` = 下标 ``≤ i`` 中 ``end_date`` 最大的那一行（同等则取最后一行）。
    查某日：``pos = searchsorted(ann_ns, day, "left") - 1``；``pos >= 0`` 时可见值 =
    ``value[best_idx[pos]]``。严格晚一天内建在这里（``side="left"`` 排除当日公告）。
    """
    out: dict = {}
    for sym, g in records.groupby("symbol", sort=True):
        g = g.sort_values(["ann_date", "end_date"])
        ann = g["ann_date"].values.astype("datetime64[ns]")
        end = g["end_date"].values.astype("datetime64[ns]")
        val = g["value"].values.astype(float)
        running_max = np.maximum.accumulate(end)
        at_max = np.where(end == running_max, np.arange(len(end)), -1)
        best_idx = np.maximum.accumulate(at_max)
        out[sym] = (ann, val, best_idx)
    return out


def check_cached_panel(panel: Path, sample_n: int) -> tuple[bool | None, dict]:
    """C 段：抽样公告日，数存量缓存里「公告当日已用新报告」的行数。

    只读、只抽样：按 row group 扫 `datetime / instrument / funda_total_assets` 三列，
    只收集样本 (票, 日) 的值。判据是**单值三态**——公告当日面板值
    ① 等于新报告值 ⇒ 当日用了未来信息；② 等于「严格口径下当日可见值」⇒ 口径正确；
    ③ 两者都不是 ⇒ 数据 vintage 不同，不可判定（不投任何一票）。
    """
    if not panel.exists():
        print(f"[C] 跳过：{panel} 不存在")
        return None, {"skipped": "panel cache missing"}
    import pyarrow.parquet as pq

    fundamental = _plugin()
    df = (
        fundamental._select_and_rename(
            fundamental._read_curated("balancesheet"), fundamental._BALANCE_COLS
        )
        .select(["symbol", "end_date", "ann_date", "funda_total_assets"])
        .drop_nulls(["ann_date", "funda_total_assets"])
        .sort(["symbol", "end_date", "ann_date"])
        .unique(subset=["symbol", "end_date"], keep="first")
        .rename({"funda_total_assets": "value"})
        .to_pandas()
    )
    df["ann_date"] = pd.to_datetime(df["ann_date"])
    df["end_date"] = pd.to_datetime(df["end_date"])
    lookup = _visible_value_index(df)

    t = pq.read_table(panel, columns=["datetime"]).column("datetime").to_pylist()
    cal = [d.date() if isinstance(d, dt.datetime) else d for d in t]
    cal_set = set(cal)

    df["prev_val"] = df.groupby("symbol")["value"].shift(1)
    cand = df[
        df["ann_date"].dt.date.isin(cal_set)
        & df["prev_val"].notna()
        & (df["prev_val"] != df["value"])
    ]
    if cand.empty:
        print("[C] 跳过：没有可判定的公告日样本")
        return None, {"skipped": "no candidate"}
    cand = cand.sample(min(sample_n, len(cand)), random_state=0)

    events = []
    for r in cand.itertuples():
        sym = str(r.symbol)
        day = r.ann_date.date()
        ann, val, best = lookup.get(sym, (None, None, None))
        if ann is None:
            continue
        pos = np.searchsorted(ann, np.datetime64(day, "ns"), side="left") - 1
        if pos < 0:
            continue  # 该公告之前没有任何可见记录 ⇒ 无对照
        visible = float(val[best[pos]])
        if abs(visible - float(r.value)) <= 1e-6 * max(1.0, abs(float(r.value))):
            continue  # 新旧两期同值 ⇒ 当日不可分辨，不投票
        events.append((sym, day, float(r.value), visible))

    want = {(sym, d) for sym, d, _n, _o in events}

    hits: dict[tuple[str, dt.date], float] = {}
    pf = pq.ParquetFile(panel)
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(
            rg, columns=["datetime", "instrument", "funda_total_assets"]
        )
        for dt_, ins_, v in zip(
            tbl.column("datetime").to_pylist(),
            tbl.column("instrument").to_pylist(),
            tbl.column("funda_total_assets").to_pylist(),
        ):
            day = dt_.date() if isinstance(dt_, dt.datetime) else dt_
            if (ins_, day) in want:
                hits[(ins_, day)] = v

    judged = same_day = strict_ok = vintage_diff = 0
    for sym, d, new_val, old_val in events:
        v_today = hits.get((sym, d))
        if v_today is None:
            continue
        judged += 1
        tol_new = 1e-6 * max(1.0, abs(new_val))
        tol_old = 1e-6 * max(1.0, abs(old_val))
        if abs(v_today - new_val) <= tol_new:
            same_day += 1
        elif abs(v_today - old_val) <= tol_old:
            strict_ok += 1
        else:
            # 缓存里的值既不是当期也不是「当日应可见」那一期 ⇒ 数据 vintage 不同，不可判定
            vintage_diff += 1
    ratio = same_day / judged if judged else 0.0
    print(
        f"[C] 存量缓存实证：抽样公告日 {len(events):,} 个、可判定 {judged:,} 个、"
        f"「公告当日已用新报告」{same_day:,} 个（{ratio:.2%}）、"
        f"「当日仍是旧报告」{strict_ok:,} 个、vintage 不同不可判定 {vintage_diff:,} 个"
    )
    print(
        "    口径修复前的历史产物，只记账不回填；v12 起新面板按严格次一日展开。"
        "注意分母是**可判定样本**，不是全部公告日。"
    )
    return ratio == 0.0, {
        "n_events_sampled": len(events),
        "n_judged": judged,
        "n_same_day": same_day,
        "n_strict_ok": strict_ok,
        "n_vintage_diff": vintage_diff,
        "same_day_ratio": ratio,
    }


def _default_panel() -> Path:
    env = (os.environ.get("ALPHA_PANEL_CACHE_DIR") or "").strip()
    if env:
        root = Path(env)
    else:
        from alphaagent.core.paths import ARTIFACTS_DIR

        root = ARTIFACTS_DIR / "panel" / "cache"
    cands = sorted(Path(root).glob("panel_v*_*_all.parquet"))
    return cands[-1] if cands else Path(root) / "missing.parquet"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="财报 PIT 可得日 vs 使用日对账")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--panel", default=None, help="存量面板缓存 parquet（C 段）")
    ap.add_argument("--c-samples", type=int, default=300)
    ap.add_argument("--skip-cache", action="store_true")
    args = ap.parse_args(argv)

    ok_a, _info_a = check_data_face()
    if not ok_a:
        print("\n结论：数据面缺失，无法对账（退出 2）")
        return 2

    ok_b, info_b = check_caliber(args.start, args.end, args.max_rows)
    info_c = {}
    if not args.skip_cache:
        panel = Path(args.panel) if args.panel else _default_panel()
        _, info_c = check_cached_panel(panel, args.c_samples)

    print("\n结论：")
    print("  A 数据面 " + ("通过" if ok_a else "失败"))
    print(
        "  B 口径对账 "
        + ("通过" if ok_b else "违例 {} 行".format(info_b["n_mismatch"]))
    )
    if "same_day_ratio" in info_c:
        print("  C 存量实证 当日使用比例 {:.2%}（只记账）".format(info_c["same_day_ratio"]))
    return 0 if ok_b else 1


if __name__ == "__main__":
    raise SystemExit(main())
