"""分批重建 panel 缓存（低内存版）。

为什么：整份重建峰值 7~10GB，用户机器会卡到无法使用。分批把峰值压到每批的
规模（约 2~4GB），代价是总时间变长（每批都要带一段回溯窗口重复构建）。

做法：
  1. 把 [start, end] 按 BATCH_DAYS 切成若干段；
  2. 每段构建 [seg_start - WARMUP_DAYS, seg_end]，裁回 [seg_start, seg_end]，
     补 is_trade/not_st、做板块过滤，写成一个临时 parquet，随后释放内存；
  3. 全部段完成后，用 pyarrow 流式读取各临时文件、按 row group 追加写入最终
     缓存文件（原子替换），峰值内存只与单个 batch 相当；
  4. 写 .meta.json（口径与 cnequity._save_cached_panel 一致，保证能命中）。

用法：
  python scripts/build_panel_cache_batched.py [--start 2023-04-01] [--end 2026-11-30]
         [--batch-days 90] [--warmup-days 400]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alphaagent.data.adapters import cnequity as cne  # noqa: E402


def _board_filter(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return panel
    inst = panel.index.get_level_values("instrument").astype(str)
    excluded: list[str] = []
    if cne._exclude_bse_enabled():
        excluded += list(cne.BSE_PREFIXES)
    if cne._exclude_kechuang_enabled():
        excluded += ["688", "689"]
    if cne._exclude_chinext_enabled():
        excluded += ["300", "301"]
    if excluded:
        mask = inst.str.startswith(tuple(excluded))
        if mask.any():
            panel = panel.loc[~mask]
    return panel


def _board_filter_polars(df: "Any") -> "Any":
    """Polars 原生板块过滤，与 _board_filter 口径一致。"""
    import polars as pl

    if df.is_empty():
        return df
    excluded: list[str] = []
    if cne._exclude_bse_enabled():
        excluded += list(cne.BSE_PREFIXES)
    if cne._exclude_kechuang_enabled():
        excluded += ["688", "689"]
    if cne._exclude_chinext_enabled():
        excluded += ["300", "301"]
    if excluded:
        cond = pl.any_horizontal([pl.col("instrument").cast(pl.Utf8).str.starts_with(p) for p in excluded])
        df = df.filter(~cond)
    return df


def _enrich_trade_flags_polars(df: "Any") -> "Any":
    """Polars 原生补充 is_trade / is_st / not_st（复用 st_mask 单一真源）。"""
    import polars as pl

    if "volume" in df.columns:
        is_trade_null = ("is_trade" not in df.columns) or (int(df["is_trade"].is_not_null().sum()) == 0)
        if is_trade_null:
            df = df.with_columns(
                (pl.col("volume").fill_null(0.0) > 0.0).cast(pl.Int8).alias("is_trade")
            )

    st_arr = None
    try:
        from alphaagent.factor.metrics.st_mask import st_row_mask

        # 仅构造 0 列 MultiIndex 索引框架（< 2MB/批）复用单一真源，避免把整张宽表转 pandas
        idx = pd.MultiIndex.from_arrays(
            [pd.to_datetime(df["datetime"].to_numpy()), df["instrument"].to_numpy()],
            names=["datetime", "instrument"],
        )
        stub = pd.DataFrame(index=idx)
        mask = st_row_mask(stub)
        if mask is not None:
            st_arr = mask.astype("int8")
        del stub, idx
    except Exception as exc:  # noqa: BLE001 — 与 cne._enrich_trade_flags 同 fail-open 策略
        print("ST 标记计算失败（回落 panel is_st）: %s: %s" % (type(exc).__name__, exc), flush=True)

    if st_arr is not None:
        df = df.with_columns([
            pl.Series("is_st", st_arr, dtype=pl.Int8),
            pl.Series("not_st", (1 - st_arr).astype("int8"), dtype=pl.Int8),
        ])
    else:
        not_st_null = ("not_st" not in df.columns) or (int(df["not_st"].is_not_null().sum()) == 0)
        if not_st_null:
            if "is_st" in df.columns:
                df = df.with_columns(
                    (1 - pl.col("is_st").fill_null(0).cast(pl.Int8)).cast(pl.Int8).alias("not_st")
                )
            else:
                df = df.with_columns(pl.lit(1, dtype=pl.Int8).alias("not_st"))
    return df


def _recompute_labels_global_polars(src_path: Path, dst_path: Path) -> None:
    """合并后按全局有序 (datetime, instrument) 重算 ret 与全部前瞻 label_*。

    背景（2026-12-19 P0 缺陷）：分批构建按 --batch-days 20 切分且无右端 buffer，
    批内 shift(-k) 在每个分片右端被截断，导致生产 panel_v13_a01b92b4ca0d58f3_all
    实测 label_20d 非空率 0.0%、label_10d 18.0%、label_5d 53.2%、label_1d 82.7%。
    做法：仅读 4 列（datetime, instrument, adj_close, adj_open）全局重算 6 列（~300MB），
    再逐 row-group 回写至 dst_path（峰值 < 1.5GB，零重跑插件）。
    """
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq

    from alphaagent.data.panel import CLOSE_TO_CLOSE_LABEL_HOLD_DAYS, close_to_close_label_name

    label_cols = [
        "ret",
        "label_1d_open_to_open",
        *(close_to_close_label_name(d) for d in CLOSE_TO_CLOSE_LABEL_HOLD_DAYS),
    ]
    key_df = (
        pl.read_parquet(str(src_path), columns=["datetime", "instrument", "adj_close", "adj_open"])
        .sort(["datetime", "instrument"])
    )

    def _fwd(col: str, entry_shift: int, exit_shift: int, out_name: str) -> pl.Expr:
        entry = pl.col(col).cast(pl.Float64).shift(-entry_shift).over("instrument")
        exit_ = pl.col(col).cast(pl.Float64).shift(-exit_shift).over("instrument")
        denom = pl.when(entry != 0.0).then(entry).otherwise(None)
        return ((exit_ - entry) / denom).cast(pl.Float32).alias(out_name)

    prev_c = pl.col("adj_close").cast(pl.Float64).shift(1).over("instrument")
    ret_denom = pl.when(prev_c != 0.0).then(prev_c).otherwise(None)
    recomp = key_df.select([
        pl.col("datetime"),
        pl.col("instrument"),
        (((pl.col("adj_close").cast(pl.Float64) - prev_c) / ret_denom).cast(pl.Float32)).alias("ret"),
        _fwd("adj_open", 1, 2, "label_1d_open_to_open"),
        *[
            _fwd("adj_close", 1, d + 1, close_to_close_label_name(d))
            for d in CLOSE_TO_CLOSE_LABEL_HOLD_DAYS
        ],
    ])
    del key_df

    pf = pq.ParquetFile(str(src_path))
    orig_names = list(pf.schema_arrow.names)
    # 必须以整份 ParquetFile 的权威 schema 作为目标 schema（不能拿 rg_0 推断，
    # 否则早期全空的 ind_*/ac_* 列会被推断为 Null 并在后续 row-group 被 cast 丢空）。
    target_schema = pf.schema_arrow
    for col_name in label_cols:
        idx_f = target_schema.get_field_index(col_name)
        if idx_f >= 0:
            target_schema = target_schema.set(idx_f, pa.field(col_name, pa.float32()))
        else:
            target_schema = target_schema.append(pa.field(col_name, pa.float32()))
    writer = pq.ParquetWriter(str(dst_path), target_schema, compression="snappy")
    try:
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            pl_rg = pl.from_arrow(tbl)
            del tbl
            drop_cols = [c for c in label_cols if c in pl_rg.columns]
            if drop_cols:
                pl_rg = pl_rg.drop(drop_cols)
            pl_rg = pl_rg.join(recomp, on=["datetime", "instrument"], how="left")
            out_cols = list(target_schema.names)
            out_tbl = pl_rg.select(out_cols).to_arrow()
            del pl_rg
            if out_tbl.schema != target_schema:
                out_tbl = cne._align_table_to_schema(out_tbl, target_schema)
            writer.write_table(out_tbl)
            del out_tbl
    finally:
        writer.close()
        del recomp
        gc.collect()


def _segments(start: pd.Timestamp, end: pd.Timestamp, days: int):
    cur = start
    while cur <= end:
        seg_end = min(cur + pd.Timedelta(days=days - 1), end)
        yield cur, seg_end
        cur = seg_end + pd.Timedelta(days=1)


# ── 分片复用校验 + 原子落盘（审计 §2 的两条低危缺陷）──────────────────────────
# 缺陷 1：修前说「复用已有分片」的唯一依据是 `out.exists()`。改了 --start/--end/
#   --batch-days/--warmup-days 之后，第 i 个分片覆盖的已不是新的 seg_s~seg_e，却照样
#   被复用 ⇒ 最终缓存的日期区间与 meta.json 声明的对不上，而且**不报错**（缺的日期
#   要么少行、要么整段来自别的区间）。现在每个分片旁边落一份 .partmeta.json，
#   复用前逐字段比对；没有 sidecar 的旧分片退化成读 parquet 自己的日期范围来核对。
# 缺陷 2：合并产物是 os.replace 原子替换，而 .meta.json 是 write_text（先截断再写）。
#   崩在这两步之间会留下「新 parquet + 旧 meta」的配对，-loader 拿旧 start/end 去命中
#   新数据。现在先删旧 meta（缺失=未命中，安全侧），再原子替换 parquet，最后原子写
#   meta——任何时刻中断都不会出现「meta 与新数据配对」。
PART_META_SUFFIX = ".partmeta.json"


def _part_meta_path(part: Path) -> Path:
    return part.with_name(part.name + PART_META_SUFFIX)


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _part_actual_range(part: Path) -> tuple[str | None, str | None]:
    """读分片自身的数据日期范围（只扫 datetime 一列）；读不动回 (None, None)。"""
    try:
        import polars as _pl

        row = (
            _pl.scan_parquet(str(part))
            .select(
                _pl.col("datetime").min().alias("lo"),
                _pl.col("datetime").max().alias("hi"),
            )
            .collect()
            .row(0)
        )
        lo = pd.Timestamp(row[0]).date().isoformat() if row[0] is not None else None
        hi = pd.Timestamp(row[1]).date().isoformat() if row[1] is not None else None
        return lo, hi
    except Exception:  # noqa: BLE001
        return None, None


def _part_reusable(part: Path, seg_s: pd.Timestamp, seg_e: pd.Timestamp,
                   warmup_days: int) -> tuple[bool, str]:
    """判断已有分片能否复用；返回 (可否, 理由) —— 理由要能打印出来。"""
    if not part.is_file():
        return False, "分片不存在"
    want = {"start": seg_s.date().isoformat(), "end": seg_e.date().isoformat(),
            "warmup_days": int(warmup_days)}
    mp = _part_meta_path(part)
    if mp.is_file():
        try:
            got = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            got = None
        if not isinstance(got, dict):
            return False, "分片 sidecar 读不动"
        diff = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
        if diff:
            # 旧口径分片覆盖的是别的区间 ⇒ 必须重建，否则合并出来的缓存缺日期
            return False, "区间/warmup 已变（%s）" % ", ".join(
                "%s: %r→%r" % (k, a, b) for k, (a, b) in diff.items()
            )
        return True, "sidecar 一致"
    # 没有 sidecar（本改动之前建的分片）：拿数据自己的日期范围核对右端与左端。
    lo, hi = _part_actual_range(part)
    if lo is None:
        return False, "无 sidecar 且读不出日期范围"
    if lo != want["start"] or hi != want["end"]:
        return False, "无 sidecar 且实际区间 %s~%s ≠ 目标 %s~%s" % (
            lo, hi, want["start"], want["end"],
        )
    return True, "按实际日期范围核对通过（无 sidecar）"


class _MemMonitor:
    """后台采样：进程峰值 RSS + 系统最低可用内存。

    只看批次结束时的瞬时 RSS 会严重低估（构建期峰值是结束时的 2~4 倍），
    所以用采样线程记录真实峰值，同时记录系统 available（含可回收缓存，
    比 "FreePhysicalMemory" 更能反映真实压力）。
    """

    def __init__(self, proc: psutil.Process, interval: float = 1.0):
        self.proc = proc
        self.interval = interval
        self.peak_rss = 0.0
        self.global_peak_rss = 0.0
        self.min_avail = 1e9
        self._stop = False
        self._t = None

    def _run(self):
        import time as _t

        while not self._stop:
            try:
                cur_rss = self.proc.memory_info().rss / 1e9
                self.peak_rss = max(self.peak_rss, cur_rss)
                self.global_peak_rss = max(self.global_peak_rss, cur_rss)
                self.min_avail = min(self.min_avail, psutil.virtual_memory().available / 1e9)
            except Exception:
                pass
            _t.sleep(self.interval)

    def start(self):
        import threading

        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop = True
        if self._t:
            self._t.join(timeout=2)

    def take(self):
        """取一次峰值并归零（用于逐批统计）。"""
        rss, self.peak_rss = self.peak_rss, 0.0
        return rss


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-04-01")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--batch-days", type=int, default=90)
    ap.add_argument("--warmup-days", type=int, default=400)
    ap.add_argument("--include-fundamentals", action="store_true", default=True,
                    help="包含基本面插件（当前分批构建始终启用；保留显式开关以兼容标准命令）")
    ap.add_argument("--parts-dir", default=None,
                    help="临时分片目录；给出且分片已存在时跳过该批（断点续跑）")
    ap.add_argument("--merge-only", action="store_true",
                    help="只做合并（分片需已由 --parts-dir 提供）")
    ap.add_argument("--low-priority", action="store_true",
                    help="进程优先级降为 BelowNormal，避免抢占前台应用（内存不变，但系统更跟手）")
    ap.add_argument("--min-avail-gb", type=float, default=8.0,
                    help="每批开始前要求的最小系统可用内存(GB)；不足则等待（默认 8）")
    ap.add_argument("--max-wait-min", type=float, default=180.0,
                    help="单批最多等待多久(分钟)，超时则照常执行（默认 180）")
    ap.add_argument("--engine", choices=("polars", "pandas"), default="polars",
                    help="构建引擎：polars（L2 低内存，默认）/ pandas（L1 兼容回退）")
    ap.add_argument("--plugin-warmup-mode", choices=("auto", "full"), default="auto",
                    help="L3 回溯下沉：auto（按插件需要，默认）/ full（全部插件拉长 warmup_days）")
    ap.add_argument("--core-margin-days", type=int, default=15,
                    help="L3 auto 模式下核心行情插件向前多取的自然日数（供 ret 前日计算，默认 15）")
    ap.add_argument("--cne-root", default=None, help="可选覆盖 CNEquity 根目录")
    ap.add_argument("--cne-config", default=None, help="可选覆盖 CNEquity 配置文件路径")
    ap.add_argument("--out-path", default=None, help="可选指定最终产物路径（避免覆盖生产缓存）")
    args = ap.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    segs = list(_segments(start, end, args.batch_days))
    proc = psutil.Process()
    if args.low_priority:
        try:
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            print("进程优先级已降为 BelowNormal", flush=True)
        except Exception as exc:  # noqa: BLE001
            print("设置优先级失败（忽略）: %s" % exc, flush=True)
    print("区间 %s ~ %s，共 %d 批，每批 %d 天，回溯 %d 天（engine=%s, warmup_mode=%s, core_margin=%dd）"
          % (start.date(), end.date(), len(segs), args.batch_days, args.warmup_days,
             args.engine, args.plugin_warmup_mode, args.core_margin_days), flush=True)

    from alphaagent.data.adapters.registry import resolve_plugin_starts

    registry = cne.get_registry()
    sig = cne._facet_signature(None)
    path = Path(args.out_path) if args.out_path else cne._cache_path(args.start, True, sig)
    # 预设置 style_state 的最大结束日，使首次触发时一次分块算完并供所有批次复用（<100KB 常驻）
    try:
        from alphaagent.data.adapters.plugins import style_state as _ss_mod

        _ss_mod.set_end_hint(end.date().isoformat())
    except Exception:  # noqa: BLE001
        pass
    mon = _MemMonitor(proc)
    mon.start()
    tmpdir = Path(args.parts_dir) if args.parts_dir else Path(
        tempfile.mkdtemp(prefix="panelbatch_", dir=str(cne._CACHE_ROOT)))
    tmpdir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    columns: list[str] | None = None
    # 续跑时列基准必须取自**已有分片**：否则新批以自身列为准，与旧分片列集合
    # 不一致，合并时会报 "schema lengths differ"。
    existing = sorted(tmpdir.glob("part_*.parquet"))
    if existing:
        import polars as _pl

        # 分片是**扁平**写的（index 两列也是普通列），作为列基准时必须剔掉它们，
        # 否则后续 df[columns] 会把 datetime/instrument 当数据列插入，
        # 再 reset_index 就与索引层同名冲突（cannot insert instrument, already exists）。
        columns = [c for c in _pl.scan_parquet(str(existing[0])).collect_schema().names()
                   if c not in cne._CACHE_INDEX_COLS]
        print("沿用已有分片列基准: %d 列（来自 %s）" % (len(columns), existing[0].name), flush=True)
    t_all = time.time()

    try:
        for i, (seg_s, seg_e) in enumerate(segs, 1):
            out = tmpdir / ("part_%03d.parquet" % i)
            if args.merge_only:
                if not out.is_file():
                    raise FileNotFoundError(
                        "--merge-only 要求分片齐全，缺 %s（该分片对应 %s~%s）"
                        % (out.name, seg_s.date(), seg_e.date())
                    )
                parts.append(out)
                print("[%d/%d] %s~%s 复用已有分片（merge-only，不校验）"
                      % (i, len(segs), seg_s.date(), seg_e.date()), flush=True)
                continue
            reusable, why = _part_reusable(out, seg_s, seg_e, args.warmup_days)
            if reusable:
                parts.append(out)
                print("[%d/%d] %s~%s 复用已有分片（%s）"
                      % (i, len(segs), seg_s.date(), seg_e.date(), why), flush=True)
                continue
            if out.exists():
                # 复用判据否决时必须说出来：静默重建会让「为什么这一批跑了两遍」无从追。
                print("[%d/%d] %s~%s 重建分片：%s"
                      % (i, len(segs), seg_s.date(), seg_e.date(), why), flush=True)
            build_s = max(start, seg_s - pd.Timedelta(days=args.warmup_days))
            active_plugins = [p for p in registry.list_plugins() if p.name != "etf_bars"]
            plugin_starts = resolve_plugin_starts(
                active_plugins,
                seg_start=seg_s.date().isoformat(),
                global_start=start.date().isoformat(),
                warmup_days=args.warmup_days,
                core_margin_days=args.core_margin_days,
                mode=args.plugin_warmup_mode,
            )
            eff_build_s = min(plugin_starts.values()) if plugin_starts else build_s.date().isoformat()
            # 内存闸：每批要吃掉 2~4GB（新引擎）或 8~14GB（旧引擎），若系统可用内存不足就等。
            waited = 0.0
            while True:
                avail = psutil.virtual_memory().available / 1e9
                if avail >= args.min_avail_gb or waited >= args.max_wait_min * 60:
                    if waited > 0:
                        print("    等待 %.0f 分钟后开始（当前可用 %.1fGB）" % (waited / 60, avail), flush=True)
                    break
                if waited == 0.0:
                    print("    可用内存 %.1fGB < 阈值 %.1fGB，等待中…" % (avail, args.min_avail_gb), flush=True)
                time.sleep(30)
                waited += 30
            t0 = time.time()
            # 写新分片前先删旧 sidecar：若这次写盘中断，留下的就是「半截 parquet +
            # 无 sidecar」，下次会走实际日期范围核对并重建，而不是复用半截文件。
            _part_meta_path(out).unlink(missing_ok=True)
            if args.engine == "polars":
                import polars as _pl

                pl_df, _failed = registry.build_panel_polars(
                    start=eff_build_s, end=seg_e.date().isoformat(),
                    cne_root=args.cne_root, cne_config=args.cne_config,
                    universe_mask=False, include_fundamentals=True, asset_type="stock",
                    include_columns=None, plugin_starts=plugin_starts,
                )
                pl_df = _enrich_trade_flags_polars(pl_df)
                pl_df = _board_filter_polars(pl_df)
                pl_df = pl_df.filter(
                    (_pl.col("datetime") >= _pl.lit(seg_s.to_pydatetime()).cast(_pl.Datetime("ms")))
                    & (_pl.col("datetime") <= _pl.lit(seg_e.to_pydatetime()).cast(_pl.Datetime("ms")))
                )
                n_rows = int(pl_df.height)
                n_cols = len([c for c in pl_df.columns if c not in cne._CACHE_INDEX_COLS])
                if columns is None:
                    columns = [c for c in pl_df.columns if c not in cne._CACHE_INDEX_COLS]
                pl_df.write_parquet(str(out), compression="snappy")
                del pl_df
            else:
                df = registry.build_panel(
                    start=eff_build_s, end=seg_e.date().isoformat(),
                    cne_root=args.cne_root, cne_config=args.cne_config,
                    universe_mask=False, include_fundamentals=True, asset_type="stock",
                    include_columns=None, plugin_starts=plugin_starts,
                )
                cne._enrich_trade_flags(df)
                df = _board_filter(df)
                dts = df.index.get_level_values("datetime")
                df = df[(dts >= seg_s) & (dts <= seg_e)]
                n_rows = int(len(df))
                n_cols = len(list(df.columns))
                if columns is None:
                    columns = list(df.columns)
                cne._write_panel_parquet_chunked(df, str(out), 200_000)
                del df
            _write_json_atomic(_part_meta_path(out), {
                "start": seg_s.date().isoformat(),
                "end": seg_e.date().isoformat(),
                "warmup_days": int(args.warmup_days),
                "build_start": eff_build_s,
                "engine": args.engine,
                "warmup_mode": args.plugin_warmup_mode,
                "rows": n_rows,
                "columns": n_cols,
            })
            parts.append(out)
            peak = mon.take()
            print("[%d/%d] %s~%s 构建自 %s: %d 行, %d 列, %.1fs, 峰值RSS %.2fGB"
                  % (i, len(segs), seg_s.date(), seg_e.date(), eff_build_s,
                     n_rows, n_cols, time.time() - t0, peak), flush=True)
            gc.collect()
            # Arrow/jemalloc 会把释放的内存留在自己的池里（RSS 高水位不回落），
            # 逐批累积后表现为"峰值远超预期"。每批结束强制归还给系统。
            try:
                import pyarrow as _pa

                _pa.default_memory_pool().release_unused()
            except Exception:
                pass

        # 流式合并：用 Polars 的 lazy scan + sink_parquet，自动做类型协调
        # （vertical_relaxed）且不把整份数据读进内存。
        # 之前用 pyarrow ParquetWriter 手工对齐 schema 很脆：各批 dtype 会在
        # 「全 NaN 列 → null / string」这类边界上不一致，强转直接报
        # Unsupported cast from string to null。
        import polars as pl

        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_final = tempfile.mkstemp(dir=str(path.parent), prefix=".panel.", suffix=".parquet.tmp")
        os.close(fd)
        lf = pl.concat([pl.scan_parquet(str(p)) for p in parts], how="diagonal_relaxed")
        lf.sink_parquet(tmp_final, compression="snappy")
        # 全局重算 ret / 前瞻 label_*（根治分批右端截断导致 label_20d 全空）
        fd2, tmp_relabelled = tempfile.mkstemp(dir=str(path.parent), prefix=".panel.", suffix=".relabel.tmp")
        os.close(fd2)
        try:
            _recompute_labels_global_polars(Path(tmp_final), Path(tmp_relabelled))
            os.replace(tmp_relabelled, tmp_final)
        except Exception:
            Path(tmp_relabelled).unlink(missing_ok=True)
            raise
        rows = int(pl.scan_parquet(tmp_final).select(pl.len()).collect().item())
        columns = list(pl.scan_parquet(tmp_final).collect_schema().names())
        # 顺序很重要：先删旧 meta（缺失 ⇒ loader 视为未命中，安全侧），再原子替换
        # parquet，最后原子写新 meta。任何时刻中断都不会出现「旧 meta 配新数据」。
        meta_path = cne._meta_path(path)
        meta_path.unlink(missing_ok=True)
        os.replace(tmp_final, path)

        meta = {
            "schema": cne._CACHE_SCHEMA_VERSION, "signature": sig, "focus_facets": None,
            "include_fundamentals": True, "board_filter": cne._board_filter_flag(),
            "start": args.start, "end": args.end,
            "columns": len(columns or []), "rows": int(rows),
            "parts": len(parts),
        }
        _write_json_atomic(meta_path, meta)
        print("完成: %s  行=%d 列=%d 用时=%.1fs  进程峰值RSS %.2fGB  系统最低可用 %.2fGB"
              % (path.name, rows, len(columns or []), time.time() - t_all,
                 mon.global_peak_rss, mon.min_avail), flush=True)
        return 0
    finally:
        mon.stop()
        if args.parts_dir:
            print("分片保留在: %s（可用于 --merge-only 重试）" % tmpdir, flush=True)
        else:
            shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
