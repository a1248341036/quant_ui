"""On-demand stdio JSONL resident evaluator for AlphaAgent RSI mining.

Design goals:
- Zero background daemon / zero Windows service / zero autostart.
- Lazy-loads panel_v13_37d1a7e0d0db550e_all (strictly <= eval_end <= 2024-12-31)
  only on the first non-dry-run eval_batch.
- Evaluates the 9 active production_main factors once and caches their float32
  vectors (~22 MB each) + log1p(|float_cap|) + prev-day index map.
- Uses Windows PeekNamedPipe polling on the main thread (no blocking stdin thread
  that can deadlock with numpy/numba imports on Windows).
- Signals recycle=true after --max-batches so RSS stays bounded over long nights.
- Exits cleanly (code 0) on shutdown command, stdin EOF, or --idle-timeout.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from alphaagent.factor.mining.rsi.policy import assert_visible_window


def _artifacts_root() -> Path:
    override = os.environ.get("QUANT_ARTIFACTS_ROOT", "").strip()
    if override:
        return Path(override)
    if not (REPO_ROOT / "artifacts" / "panel" / "cache").is_dir() and REPO_ROOT.parent.name == ".worktrees":
        return REPO_ROOT.parent.parent
    return REPO_ROOT


ARTIFACTS_ROOT = _artifacts_root()
DEFAULT_PANEL = ARTIFACTS_ROOT / "artifacts" / "panel" / "cache" / "panel_v13_37d1a7e0d0db550e_all.parquet"
DEFAULT_MATRIX_META = ARTIFACTS_ROOT / "artifacts" / "panel" / "cache" / "panel_v13_37d1a7e0d0db550e_all.matrix.json"
DEFAULT_PROD_REGISTRY = (
    ARTIFACTS_ROOT / "artifacts" / "alphaagent" / "factorzoo" / "production_main" / "mining_delivered_registry.json"
)

LABEL_MAP = {
    1: "label_1d_close_to_close",
    5: "label_5d_close_to_close",
    10: "label_10d_close_to_close",
    20: "label_20d_close_to_close",
}


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _safe_float(v: Any) -> float | None:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _ic_stats(ic_days: Any, mask: Any) -> tuple[float | None, float | None]:
    import numpy as np

    vals = np.asarray(ic_days, dtype=np.float64)[np.asarray(mask, dtype=bool)]
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return None, None
    m = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    ir = (m / sd) if sd > 1e-12 else 0.0
    return round(m, 6), round(ir, 4)


def _rolling_chain_stats(
    values: Any,
    prev_idx: Any,
    window: int = 20,
    min_periods: int = 10,
    with_std: bool = False,
) -> Any:
    """Per-instrument trailing rolling mean/std using the previous-row index chain."""
    import numpy as np

    a = np.asarray(values, dtype=np.float64)
    pidx = np.asarray(prev_idx, dtype=np.int32)
    n = len(a)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    s = np.zeros(n, dtype=np.float64)
    ss = np.zeros(n, dtype=np.float64) if with_std else None
    cnt = np.zeros(n, dtype=np.int32)
    cur = np.arange(n, dtype=np.int32)
    nxt = np.empty(n, dtype=np.int32)
    for _ in range(int(window)):
        active = cur >= 0
        if not active.any():
            break
        active_pos = np.flatnonzero(active)
        idx = cur[active_pos]
        vals = a[idx]
        fin = np.isfinite(vals)
        if fin.any():
            pos = active_pos[fin]
            v = vals[fin]
            s[pos] += v
            if with_std:
                ss[pos] += v * v
            cnt[pos] += 1
        nxt[active] = pidx[idx]
        nxt[~active] = -1
        cur, nxt = nxt, cur
    good = cnt >= int(min_periods)
    if good.any():
        if with_std:
            m = s[good] / cnt[good]
            v = ss[good] / cnt[good] - m * m
            np.maximum(v, 0.0, out=v)
            out[good] = np.sqrt(v)
        else:
            out[good] = s[good] / cnt[good]
    return out


def _cs_zscore_clip(col: Any, bounds: Any, clip: float = 3.0, min_count: int = 30) -> Any:
    """Daily cross-sectional standardize + clip to [-clip, clip], returning float32."""
    import numpy as np

    arr = np.asarray(col, dtype=np.float64)
    out = np.full(len(arr), np.nan, dtype=np.float32)
    for st, en in zip(bounds[:-1], bounds[1:]):
        st_i = int(st)
        en_i = int(en)
        seg = arr[st_i:en_i]
        fin = np.isfinite(seg)
        cnt = int(fin.sum())
        if cnt < int(min_count):
            continue
        vals = seg[fin]
        m = float(vals.mean())
        sd = float(vals.std())
        if not math.isfinite(sd) or sd <= 1e-12:
            z = np.zeros(cnt, dtype=np.float64)
        else:
            z = (vals - m) / sd
            np.clip(z, -float(clip), float(clip), out=z)
        out_seg = out[st_i:en_i]
        out_seg[fin] = z.astype(np.float32, copy=False)
    return out


def compute_style_residual_metrics(
    f_rz: Any,
    y: Any,
    style_z: Any,
    bounds: Any,
    train_mask: Any,
    val_mask: Any,
) -> dict[str, Any]:
    """Neutralize f_rz against compact style_z per day and report IC/style R^2."""
    import numpy as np
    from alphaagent.factor.metrics_fast import rank_ic_days

    defaults: dict[str, Any] = {
        "neut_train_ic": None,
        "neut_val_ic": None,
        "neut_icir": None,
        "style_r2": 0.0,
        "ic_drop_pct": None,
        "style_dominated": False,
    }
    f = np.asarray(f_rz, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    b = np.asarray(bounds, dtype=np.int64)
    if f.ndim != 1 or yy.ndim != 1 or len(f) == 0 or len(yy) != len(f):
        return defaults
    if b.ndim != 1 or len(b) < 2:
        return defaults
    sz = np.asarray(style_z)
    if sz.ndim == 1:
        sz = sz.reshape(-1, 1)
    if sz.ndim != 2 or sz.shape[0] != len(f):
        return defaults
    k = int(sz.shape[1])
    n_days = len(b) - 1
    resid_full = np.full(len(f), np.nan, dtype=np.float64)
    day_r2: list[float] = []
    for d in range(n_days):
        st = int(b[d])
        en = int(b[d + 1])
        if en <= st + 1:
            continue
        x_seg = f[st:en]
        valid = np.isfinite(x_seg)
        if k > 0:
            z_seg = np.asarray(sz[st:en], dtype=np.float64)
            if valid.any():
                valid &= np.all(np.isfinite(z_seg), axis=1)
        cnt = int(valid.sum())
        if cnt < 60:
            continue
        xv = x_seg[valid]
        if k > 0:
            zv = z_seg[valid]
            design = np.empty((cnt, k + 1), dtype=np.float64)
            design[:, 0] = 1.0
            design[:, 1:] = zv
            try:
                coef, *_ = np.linalg.lstsq(design, xv, rcond=None)
                resid = xv - design @ coef
            except np.linalg.LinAlgError:
                continue
        else:
            resid = xv - float(np.mean(xv))
        var_x = float(np.var(xv))
        if math.isfinite(var_x) and var_x > 1e-24:
            r2 = 1.0 - float(np.var(resid)) / var_x
            if not math.isfinite(r2):
                r2 = 0.0
            day_r2.append(max(0.0, min(1.0, r2)))
        else:
            day_r2.append(0.0)
        seg_resid = resid_full[st:en]
        seg_resid[valid] = resid

    raw_ic_days = rank_ic_days(f, yy, b, 30)
    raw_train_ic, _ = _ic_stats(raw_ic_days, train_mask)
    neut_ic_days = rank_ic_days(resid_full, yy, b, 30)
    neut_train_ic, neut_icir = _ic_stats(neut_ic_days, train_mask)
    neut_val_ic, _ = _ic_stats(neut_ic_days, val_mask)
    style_r2 = max(0.0, min(1.0, round(float(np.mean(day_r2)), 4))) if day_r2 else 0.0
    ic_drop_pct = None
    if raw_train_ic is not None and abs(raw_train_ic) > 1e-12 and neut_train_ic is not None:
        ic_drop_pct = round(
            (abs(raw_train_ic) - abs(neut_train_ic)) / abs(raw_train_ic) * 100.0, 2
        )
    style_dominated = bool(
        style_r2 >= 0.50
        and ic_drop_pct is not None
        and ic_drop_pct > 50.0
        and (neut_train_ic is None or abs(neut_train_ic) < 0.015)
    )
    return {
        "neut_train_ic": neut_train_ic,
        "neut_val_ic": neut_val_ic,
        "neut_icir": neut_icir,
        "style_r2": style_r2,
        "ic_drop_pct": ic_drop_pct,
        "style_dominated": style_dominated,
    }


def _win_stdin_poll_line(buf: bytearray, timeout_s: float) -> tuple[str, str | None]:
    """Non-blocking line read from stdin pipe on Windows using PeekNamedPipe.

    Returns ("line", text), ("eof", None), or ("timeout", None).
    """
    nl = buf.find(b"\n")
    if nl >= 0:
        raw = bytes(buf[:nl])
        del buf[: nl + 1]
        return ("line", raw.decode("utf-8", errors="replace").strip())

    if os.name != "nt":
        import select

        r, _, _ = select.select([sys.stdin.buffer], [], [], max(0.0, timeout_s))
        if not r:
            return ("timeout", None)
        chunk = os.read(sys.stdin.fileno(), 65536)
        if not chunk:
            return ("eof", None)
        buf.extend(chunk)
        return _win_stdin_poll_line(buf, 0.0)

    import msvcrt

    kernel32 = ctypes.windll.kernel32
    handle = msvcrt.get_osfhandle(sys.stdin.fileno())
    deadline = time.monotonic() + max(0.0, timeout_s)
    avail = ctypes.c_uint32(0)
    while True:
        ok = kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None)
        if not ok:
            # Pipe closed / broken (EOF) or non-pipe handle fallback.
            err = ctypes.GetLastError()
            if err in (109, 232, 233):  # ERROR_BROKEN_PIPE / NO_DATA / PIPE_NOT_CONNECTED
                if buf:
                    raw = bytes(buf)
                    buf.clear()
                    return ("line", raw.decode("utf-8", errors="replace").strip())
                return ("eof", None)
            line = sys.stdin.buffer.readline()
            if not line:
                return ("eof", None)
            return ("line", line.decode("utf-8", errors="replace").strip())
        if avail.value > 0:
            to_read = min(int(avail.value), 65536)
            chunk = os.read(sys.stdin.fileno(), to_read)
            if not chunk:
                return ("eof", None)
            buf.extend(chunk)
            nl = buf.find(b"\n")
            if nl >= 0:
                raw = bytes(buf[:nl])
                del buf[: nl + 1]
                return ("line", raw.decode("utf-8", errors="replace").strip())
            continue
        if time.monotonic() >= deadline:
            return ("timeout", None)
        time.sleep(0.05)


def _dry_run_eval(
    items: list[dict[str, Any]],
    label_days: int,
    reject_style_dominated: bool = False,
) -> list[dict[str, Any]]:
    import hashlib

    out: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        expr = str(item.get("expr") or "")
        name = str(item.get("name") or f"cand_{i}")
        h = int(hashlib.sha256(expr.encode("utf-8")).hexdigest()[:8], 16)
        train_ic = round(((h % 97) - 48) / 1000.0, 6)
        val_ic = round((((h >> 4) % 97) - 48) / 1000.0, 6)
        corr = round((h % 55) / 100.0, 4)
        size_corr = round((((h >> 8) % 81) - 40) / 100.0, 4)
        style_r2 = round((((h >> 12) % 91) + 5) / 100.0, 4)
        neut_train_ic = round(train_ic * (1.0 - style_r2) * 0.8, 6)
        neut_val_ic = round(val_ic * (1.0 - style_r2) * 0.8, 6)
        neut_icir = round(neut_train_ic * 8.0, 4)
        ic_drop_pct = round(style_r2 * 100.0, 2)
        style_dominated = bool(((h >> 12) % 4) == 0)
        thr = 0.025 if label_days >= 20 else 0.020
        fails: list[str] = []
        if abs(train_ic) < thr:
            fails.append("train_ic")
        if corr >= 0.40:
            fails.append("max_prod_corr")
        if style_dominated and reject_style_dominated:
            fails.append("style_dominated")
        out.append({
            "index": item.get("index", i),
            "name": name,
            "expr": expr,
            "label_days": label_days,
            "passed": len(fails) == 0,
            "fails": fails,
            "train_ic": train_ic,
            "train_icir": round(train_ic * 8.0, 4),
            "val_ic": val_ic,
            "val_icir": round(val_ic * 8.0, 4),
            "icir": round(train_ic * 8.0, 4),
            "winsor_decay": round((h % 15) / 100.0, 4),
            "coverage": 0.95,
            "max_prod_corr": corr,
            "size_corr": size_corr,
            "mean_rho": round((h % 45) / 100.0, 4),
            "sign_flip": bool(train_ic * val_ic < 0),
            "neut_train_ic": neut_train_ic,
            "neut_val_ic": neut_val_ic,
            "neut_icir": neut_icir,
            "style_r2": style_r2,
            "ic_drop_pct": ic_drop_pct,
            "style_dominated": style_dominated,
            "dry_run": True,
        })
    return out


class ResidentContext:
    """Lazy-loaded panel & cached production vectors with bounded LRU column cache.

    When max_cached_cols > 0 (default 40), only core skeleton columns (~12 cols) +
    style/label/prod_z float32 vectors stay resident; expression columns are loaded
    on demand from parquet via _row_mask + _sort_perm and evicted O(1) via OrderedDict.
    Set max_cached_cols=0 to restore legacy eager full-panel loading.
    """

    def __init__(
        self,
        eval_end: str,
        panel_path: Path,
        matrix_meta: Path,
        prod_registry: Path,
        max_cached_cols: int = 40,
    ) -> None:
        self.eval_end = assert_visible_window(eval_end)
        self.panel_path = panel_path
        self.matrix_meta = matrix_meta
        self.prod_registry = prod_registry
        self.max_cached_cols = max(0, int(max_cached_cols))
        self.loaded = False
        self.panel = None
        self._index = None
        self._row_mask = None
        self._sort_perm = None
        self._available_cols: set[str] = set()
        self._col_cache: OrderedDict[str, Any] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_evictions = 0
        self.dates = None
        self.bounds = None
        self.train_day_mask = None
        self.val_day_mask = None
        self.tradable = None
        self.tradable_day_counts = None
        self.log_cap = None
        self.prev_idx = None
        self.style_z = None
        self.style_names: list[str] = []
        self.labels: dict[int, Any] = {}
        self.prod_z: dict[str, Any] = {}
        self.prod_vecs: dict[str, Any] = {}
        self.load_seconds = 0.0

    def _align_raw_col(self, arr: Any) -> Any:
        import numpy as np

        if self._row_mask is not None:
            arr = arr[self._row_mask]
        if self._sort_perm is not None:
            arr = arr[self._sort_perm]
        if hasattr(arr, "dtype") and arr.dtype == np.float64:
            arr = arr.astype(np.float32, copy=False)
        return arr

    def _ensure_columns(self, needed: list[str], *, protected: set[str] | None = None) -> list[str]:
        """Load missing columns from parquet in one batched call and apply LRU eviction."""
        import pyarrow.parquet as pq

        wanted = []
        seen: set[str] = set()
        for raw_c in needed:
            c = str(raw_c).lstrip("$").strip()
            if not c or c in seen or c not in self._available_cols:
                continue
            seen.add(c)
            wanted.append(c)

        missing = []
        for c in wanted:
            if c in self._col_cache:
                self._col_cache.move_to_end(c)
                self.cache_hits += 1
            else:
                missing.append(c)

        if missing:
            tbl = pq.read_table(self.panel_path, columns=missing)
            for i, c in enumerate(missing):
                arr = tbl.column(i).to_numpy(zero_copy_only=False)
                self._col_cache[c] = self._align_raw_col(arr)
                self.cache_misses += 1
            del tbl

        keep_set = set(protected or ()) | set(wanted)
        if self.max_cached_cols > 0 and len(self._col_cache) > self.max_cached_cols:
            for k in list(self._col_cache.keys()):
                if len(self._col_cache) <= self.max_cached_cols:
                    break
                if k in keep_set:
                    continue
                self._col_cache.pop(k, None)
                self.cache_evictions += 1
        return wanted

    def _frame_for_expr(self, expr: str) -> Any:
        import pandas as pd
        from alphaagent.dsl.eval import referenced_column_names

        if self.max_cached_cols == 0 and self.panel is not None:
            return self.panel
        refs = [str(c).lstrip("$").strip() for c in (referenced_column_names(expr) or [])]
        present = self._ensure_columns(refs, protected=set(refs))
        cols = {c: self._col_cache[c] for c in present}
        return pd.DataFrame(cols, index=self._index, copy=False)

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        t0 = time.perf_counter()
        import gc
        import numpy as np
        import pandas as pd
        import pyarrow.parquet as pq
        from alphaagent.dsl import eval_factor
        from alphaagent.dsl.eval import referenced_column_names

        dead_cols: set[str] = set()
        if self.matrix_meta.is_file():
            mj = json.loads(self.matrix_meta.read_text(encoding="utf-8"))
            dead_cols = set(mj.get("all_nan_columns") or [])

        pf = pq.ParquetFile(self.panel_path)
        all_names = pf.schema_arrow.names
        live_names = [c for c in all_names if c not in dead_cols]
        self._available_cols = {c for c in live_names if c not in ("datetime", "instrument")}

        core_candidates = (
            "datetime",
            "instrument",
            "is_trade",
            "not_st",
            "float_cap",
            "amount",
            "ret",
            "turnover_rate_f",
            "turnover_rate",
            *LABEL_MAP.values(),
        )
        if self.max_cached_cols == 0:
            keep_cols = live_names
        else:
            keep_cols = [c for c in core_candidates if c in live_names]
            # Preserve schema order uniqueness
            keep_cols = list(dict.fromkeys(keep_cols))

        tbl = pq.read_table(self.panel_path, columns=keep_cols)
        df = tbl.to_pandas(types_mapper=None)
        del tbl

        dt = pd.to_datetime(df["datetime"])
        mask = (dt <= pd.Timestamp(self.eval_end)).to_numpy(dtype=bool)
        if not bool(mask.all()):
            self._row_mask = mask
            df = df.loc[mask].copy()
            dt = dt.loc[mask]
        else:
            self._row_mask = None
        df["datetime"] = dt
        df["_orig_pos"] = np.arange(len(df), dtype=np.int32)
        # Sort by (datetime, instrument) for contiguous daily bounds required by metrics_fast.
        df = df.sort_values(["datetime", "instrument"], kind="mergesort")
        self._sort_perm = df.pop("_orig_pos").to_numpy(dtype=np.int32)
        df = df.set_index(["datetime", "instrument"])
        self._index = df.index

        # Downcast float64 columns to float32 to minimize RAM.
        for col in df.columns:
            if df[col].dtype == np.float64:
                df[col] = df[col].astype(np.float32, copy=False)

        idx_dt = df.index.get_level_values(0).to_numpy()
        change = np.flatnonzero(idx_dt[1:] != idx_dt[:-1]) + 1
        # metrics_fast expects 1D bounds of length n_days + 1: [0, c1, c2, ..., n].
        bounds = np.concatenate(([0], change, [len(idx_dt)])).astype(np.int64)
        starts = bounds[:-1]
        ends = bounds[1:]

        day_vals = pd.DatetimeIndex(idx_dt[starts])
        self.dates = day_vals
        self.bounds = bounds
        self.train_day_mask = day_vals <= pd.Timestamp("2022-12-31")
        self.val_day_mask = (day_vals >= pd.Timestamp("2023-01-01")) & (day_vals <= pd.Timestamp(self.eval_end))

        n = len(df)
        is_trade = (
            df["is_trade"].to_numpy(dtype=np.float32, copy=False) > 0.5
            if "is_trade" in df.columns
            else np.ones(n, dtype=bool)
        )
        not_st = (
            df["not_st"].to_numpy(dtype=np.float32, copy=False) > 0.5
            if "not_st" in df.columns
            else np.ones(n, dtype=bool)
        )
        tradable = is_trade & not_st
        self.tradable = tradable
        self.tradable_day_counts = np.array(
            [int(tradable[st:en].sum()) for st, en in zip(starts, ends)], dtype=np.int64
        )

        if "float_cap" in df.columns:
            fc = df["float_cap"].to_numpy(dtype=np.float32, copy=False)
            with np.errstate(invalid="ignore"):
                lc = np.log1p(np.abs(fc)).astype(np.float32)
            lc[~np.isfinite(lc)] = np.nan
            self.log_cap = lc
        else:
            self.log_cap = None

        # Precompute previous-row index per instrument for O(n) rank autocorrelation.
        codes = pd.Categorical(df.index.get_level_values(1)).codes
        tmp = pd.DataFrame({"code": codes, "pos": np.arange(n, dtype=np.int32)})
        prev_pos = tmp.groupby("code", sort=False)["pos"].shift(1).fillna(-1).to_numpy(dtype=np.int32)
        del tmp, codes
        self.prev_idx = prev_pos

        # Precompute compact float32 daily cross-sectional z-scored style proxies.
        style_cols: list[Any] = []
        self.style_names = []

        def _add_style(name: str, raw_vec: Any) -> None:
            z = _cs_zscore_clip(raw_vec, bounds)
            if np.isfinite(z).any():
                style_cols.append(z)
                self.style_names.append(name)

        if "float_cap" in df.columns:
            fc_raw = df["float_cap"].to_numpy(dtype=np.float64, copy=False)
            with np.errstate(invalid="ignore"):
                size_vec = np.log1p(np.maximum(fc_raw, 0.0))
            size_vec[~np.isfinite(size_vec)] = np.nan
            _add_style("size", size_vec)
            del size_vec, fc_raw
        if "amount" in df.columns:
            amount_raw = df["amount"].to_numpy(dtype=np.float64, copy=False)
            amount_mean = _rolling_chain_stats(amount_raw, prev_pos, 20, 10, False)
            with np.errstate(invalid="ignore"):
                liq_vec = np.log1p(np.maximum(amount_mean, 0.0))
            liq_vec[~np.isfinite(liq_vec)] = np.nan
            _add_style("liquidity", liq_vec)
            del amount_raw, amount_mean, liq_vec
        if "ret" in df.columns:
            ret_raw = df["ret"].to_numpy(dtype=np.float64, copy=False)
            vol_vec = _rolling_chain_stats(ret_raw, prev_pos, 20, 10, True)
            _add_style("volatility", vol_vec)
            del ret_raw, vol_vec
        tcol = "turnover_rate_f" if "turnover_rate_f" in df.columns else (
            "turnover_rate" if "turnover_rate" in df.columns else None
        )
        if tcol is not None:
            turn_raw = df[tcol].to_numpy(dtype=np.float64, copy=False)
            turn_mean = _rolling_chain_stats(turn_raw, prev_pos, 20, 10, False)
            _add_style("turnover", turn_mean)
            del turn_raw, turn_mean
        if style_cols:
            self.style_z = np.column_stack(style_cols).astype(np.float32, copy=False)
        else:
            self.style_z = np.empty((n, 0), dtype=np.float32)
        del style_cols

        for days, col in LABEL_MAP.items():
            if col in df.columns:
                arr = df[col].to_numpy(dtype=np.float64, copy=True)
                arr[~tradable] = np.nan
                self.labels[days] = arr

        # Cache compact float32 cross-sectional rank-zscored vectors (~22 MB each) one at a time.
        self.prod_z: dict[str, Any] = {}
        self.log_cap_z = None

        def _rank_zscore_day_f32(arr: Any) -> Any:
            s_arr = pd.Series(arr.astype(np.float64, copy=False))
            out = np.full(len(arr), np.nan, dtype=np.float32)
            for st, en in zip(starts, ends):
                seg = arr[st:en]
                fin = np.isfinite(seg)
                cnt = int(fin.sum())
                if cnt < 30:
                    continue
                vals = seg[fin]
                order = np.argsort(vals, kind="mergesort")
                ranks = np.empty(cnt, dtype=np.float64)
                ranks[order] = np.arange(1, cnt + 1, dtype=np.float64)
                # Average ties
                svals = vals[order]
                i0 = 0
                while i0 < cnt:
                    i1 = i0 + 1
                    while i1 < cnt and svals[i1] == svals[i0]:
                        i1 += 1
                    if i1 - i0 > 1:
                        avg = 0.5 * (i0 + 1 + i1)
                        ranks[order[i0:i1]] = avg
                    i0 = i1
                ranks -= ranks.mean()
                sd = ranks.std()
                if sd > 1e-12:
                    ranks /= sd
                out_seg = out[st:en]
                out_seg[fin] = ranks.astype(np.float32, copy=False)
            del s_arr
            return out

        self._rank_zscore_fn = _rank_zscore_day_f32

        if self.log_cap is not None:
            self.log_cap_z = _rank_zscore_day_f32(self.log_cap)
            self.log_cap = None

        # Release skeleton DataFrame before loading production factor columns in lazy mode.
        if self.max_cached_cols > 0:
            del df
            gc.collect()
            self.panel = None
        else:
            self.panel = df

        if self.prod_registry.is_file():
            reg = json.loads(self.prod_registry.read_text(encoding="utf-8"))
            for pname, meta in reg.items():
                ef = meta.get("expression_file", "")
                ep = (ARTIFACTS_ROOT / ef) if ef else None
                if not ep or not ep.is_file():
                    continue
                expr = ep.read_text(encoding="utf-8").strip()
                try:
                    frame = self._frame_for_expr(expr)
                    s = eval_factor(expr, frame, operator_monitor=False)
                    vec = s.to_numpy(dtype=np.float64, copy=True)
                    del s, frame
                    vec[~tradable] = np.nan
                    self.prod_z[pname] = _rank_zscore_day_f32(vec)
                    del vec
                except Exception as exc:
                    sys.stderr.write(f"[resident_probe] warn prod factor {pname} failed: {exc}\n")
                    sys.stderr.flush()
            # Clear temporary production columns so daytime RSS starts near skeleton floor.
            if self.max_cached_cols > 0:
                self._col_cache.clear()
                self.cache_hits = 0
                self.cache_misses = 0
                self.cache_evictions = 0

        self.loaded = True
        gc.collect()
        self.load_seconds = round(time.perf_counter() - t0, 2)
        mode_lbl = f"lazy(max_cols={self.max_cached_cols})" if self.max_cached_cols > 0 else "eager(all)"
        shape_str = (
            f"({n}, {len(self._available_cols)})" if self.max_cached_cols > 0 else str(self.panel.shape)
        )
        sys.stderr.write(
            f"[resident_probe] loaded panel shape={shape_str} mode={mode_lbl} "
            f"days={len(bounds) - 1} prod_cached={len(self.prod_z)} eval_end={self.eval_end} in {self.load_seconds}s\n"
        )
        sys.stderr.flush()

    def _ensure_preranked(self) -> None:
        return

    def _stats(self, ic_days: Any, mask: Any) -> tuple[float | None, float | None]:
        import numpy as np

        vals = ic_days[mask]
        vals = vals[np.isfinite(vals)]
        if len(vals) < 10:
            return None, None
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        ir = (m / sd) if sd > 1e-12 else 0.0
        return round(m, 6), round(ir, 4)

    def eval_batch(
        self,
        items: list[dict[str, Any]],
        label_days: int,
        *,
        reject_style_dominated: bool = False,
    ) -> list[dict[str, Any]]:
        self.ensure_loaded()
        self._ensure_preranked()
        import numpy as np
        from alphaagent.dsl import eval_factor
        from alphaagent.factor.metrics_fast import (
            pearson_ic_days,
            rank_ic_days,
            winsorize_days,
            zscore_days,
        )

        y = self.labels.get(label_days)
        if y is None:
            raise ValueError(f"label_days={label_days} not available in panel")

        bounds = self.bounds
        tmask = self.train_day_mask
        vmask = self.val_day_mask
        tradable = self.tradable
        prev_idx = self.prev_idx
        valid_prev = prev_idx >= 0
        thr = 0.025 if label_days >= 20 else 0.020

        out: list[dict[str, Any]] = []
        for i, item in enumerate(items):
            expr = str(item.get("expr") or "")
            name = str(item.get("name") or f"cand_{i}")
            idx = item.get("index", i)
            t1 = time.perf_counter()
            try:
                frame = self._frame_for_expr(expr)
                s = eval_factor(expr, frame, operator_monitor=False)
                del frame
                f = s.to_numpy(dtype=np.float64, copy=True)
                if len(f) != len(y):
                    raise ValueError(f"length_mismatch:{len(f)}!={len(y)}")
                f[~np.isfinite(f)] = np.nan
                f[~tradable] = np.nan

                # Zero / constant-cluster fraction to detect FILLNA(..., 0) cheating.
                fin = np.isfinite(f)
                n_fin = int(fin.sum())
                zero_frac = round(float((fin & (f == 0.0)).sum()) / max(n_fin, 1), 4)
                day_cov = np.array(
                    [
                        (float(fin[st:en].sum()) / cnt) if cnt > 0 else 0.0
                        for st, en, cnt in zip(bounds[:-1], bounds[1:], self.tradable_day_counts)
                    ],
                    dtype=np.float64,
                )
                coverage = round(float(np.mean(day_cov[tmask | vmask])), 4) if np.any(tmask | vmask) else 0.0

                ic_days = rank_ic_days(f, y, bounds, 30)
                train_ic, train_icir = self._stats(ic_days, tmask)
                val_ic, val_icir = self._stats(ic_days, vmask)

                # Winsor decay on Pearson IC (train window).
                raw_p = pearson_ic_days(f, y, bounds, 30)
                raw_pm, _ = self._stats(raw_p, tmask)
                f_win = f.copy()
                winsorize_days(f_win, bounds, 0.01, 0.99)
                win_p = pearson_ic_days(f_win, y, bounds, 30)
                win_pm, _ = self._stats(win_p, tmask)
                del f_win
                if raw_pm is not None and win_pm is not None:
                    winsor_decay = round(max(0.0, abs(raw_pm) - abs(win_pm)), 4)
                else:
                    winsor_decay = None

                # Exact-Spearman fast path: rank-zscore candidate ONCE, then linear Pearson vs cached rank-zscore prod/cap.
                f_rz = self._rank_zscore_fn(f).astype(np.float64, copy=False)

                style_metrics = compute_style_residual_metrics(
                    f_rz, y, self.style_z, bounds, tmask, vmask
                )

                max_prod_corr: float | None = None
                max_prod_name = None
                n_prod_checked = 0
                for pname, pz in self.prod_z.items():
                    c_days = pearson_ic_days(f_rz, pz.astype(np.float64, copy=False), bounds, 30)
                    cm, _ = self._stats(c_days, tmask)
                    if cm is not None:
                        n_prod_checked += 1
                        if max_prod_corr is None or abs(cm) > max_prod_corr:
                            max_prod_corr = abs(cm)
                            max_prod_name = pname
                if max_prod_corr is not None:
                    max_prod_corr = round(max_prod_corr, 4)

                # Signed Spearman correlation vs log1p(|float_cap|).
                size_corr = None
                if self.log_cap_z is not None:
                    sc_days = pearson_ic_days(f_rz, self.log_cap_z.astype(np.float64, copy=False), bounds, 30)
                    size_corr, _ = self._stats(sc_days, tmask)

                # Day-to-day Spearman rank autocorrelation proxy for turnover.
                f_prev = np.full(len(f_rz), np.nan, dtype=np.float64)
                f_prev[valid_prev] = f_rz[prev_idx[valid_prev]]
                rho_days = pearson_ic_days(f_rz, f_prev, bounds, 30)
                mean_rho, _ = self._stats(rho_days, tmask)
                del f_prev, f_rz

                fails: list[str] = []
                if train_ic is None or not math.isfinite(train_ic):
                    fails.append("invalid_train_ic")
                elif abs(train_ic) < thr:
                    fails.append("train_ic")
                if coverage < 0.50:
                    fails.append("low_coverage")
                if zero_frac >= 0.30:
                    fails.append("const_cluster")
                if n_prod_checked == 0:
                    fails.append("prod_registry_unavailable")
                elif max_prod_corr is not None and max_prod_corr >= 0.40:
                    fails.append("max_prod_corr")
                if winsor_decay is not None and winsor_decay > 0.15:
                    fails.append("winsor_decay")
                if style_metrics["style_dominated"] and reject_style_dominated:
                    fails.append("style_dominated")

                sign_flip = bool(
                    train_ic is not None and val_ic is not None and (train_ic * val_ic < 0)
                )
                out.append({
                    "index": idx,
                    "name": name,
                    "expr": expr,
                    "label_days": label_days,
                    "passed": len(fails) == 0,
                    "fails": fails,
                    "train_ic": train_ic,
                    "train_icir": train_icir,
                    "val_ic": val_ic,
                    "val_icir": val_icir,
                    "icir": train_icir,
                    "winsor_decay": winsor_decay,
                    "coverage": coverage,
                    "zero_frac": zero_frac,
                    "max_prod_corr": max_prod_corr,
                    "max_prod_name": max_prod_name,
                    "size_corr": size_corr,
                    "mean_rho": mean_rho,
                    "sign_flip": sign_flip,
                    "neut_train_ic": style_metrics["neut_train_ic"],
                    "neut_val_ic": style_metrics["neut_val_ic"],
                    "neut_icir": style_metrics["neut_icir"],
                    "style_r2": style_metrics["style_r2"],
                    "ic_drop_pct": style_metrics["ic_drop_pct"],
                    "style_dominated": style_metrics["style_dominated"],
                    "eval_s": round(time.perf_counter() - t1, 3),
                })
            except Exception as exc:
                out.append({
                    "index": idx,
                    "name": name,
                    "expr": expr,
                    "label_days": label_days,
                    "passed": False,
                    "fails": ["eval_error"],
                    "eval_error": f"{type(exc).__name__}: {exc}",
                    "neut_train_ic": None,
                    "neut_val_ic": None,
                    "neut_icir": None,
                    "style_r2": 0.0,
                    "ic_drop_pct": None,
                    "style_dominated": False,
                    "eval_s": round(time.perf_counter() - t1, 3),
                })
        return out


def _get_rss_mb() -> float | None:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    parser = argparse.ArgumentParser(description="On-demand stdio JSONL resident evaluator")
    parser.add_argument("--eval-end", default="2024-12-31")
    parser.add_argument("--panel", default=str(DEFAULT_PANEL))
    parser.add_argument("--matrix-meta", default=str(DEFAULT_MATRIX_META))
    parser.add_argument("--prod-registry", default=str(DEFAULT_PROD_REGISTRY))
    parser.add_argument("--idle-timeout", type=float, default=600.0)
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--max-cached-cols", type=int, default=40)
    parser.add_argument("--dry-run-protocol", action="store_true")
    parser.add_argument("--reject-style-dominated", action="store_true")
    args = parser.parse_args(argv)

    eval_end = assert_visible_window(args.eval_end)
    ctx = ResidentContext(
        eval_end=eval_end,
        panel_path=Path(args.panel),
        matrix_meta=Path(args.matrix_meta),
        prod_registry=Path(args.prod_registry),
        max_cached_cols=int(args.max_cached_cols),
    )

    _emit({
        "event": "ready",
        "pid": os.getpid(),
        "eval_end": eval_end,
        "dry_run": bool(args.dry_run_protocol),
        "reject_style_dominated": bool(args.reject_style_dominated),
        "max_batches": int(args.max_batches),
        "max_cached_cols": int(args.max_cached_cols),
        "idle_timeout": float(args.idle_timeout),
        "rss_mb": _get_rss_mb(),
    })

    buf = bytearray()
    batches = 0
    last_activity = time.monotonic()

    while True:
        remaining = float(args.idle_timeout) - (time.monotonic() - last_activity)
        if remaining <= 0:
            _emit({"event": "bye", "reason": "idle_timeout", "batches": batches})
            return 0
        kind, line = _win_stdin_poll_line(buf, min(remaining, 1.0))
        if kind == "eof":
            return 0
        if kind == "timeout":
            continue
        if not line:
            continue
        last_activity = time.monotonic()
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"ok": False, "error": f"invalid_json: {exc}"})
            continue

        req_id = req.get("id")
        cmd = req.get("cmd")
        if cmd == "ping":
            _emit({
                "id": req_id,
                "ok": True,
                "pong": True,
                "loaded": ctx.loaded,
                "batches": batches,
                "max_cached_cols": ctx.max_cached_cols,
                "cached_cols": len(ctx._col_cache),
                "cache_hits": ctx.cache_hits,
                "cache_misses": ctx.cache_misses,
                "cache_evictions": ctx.cache_evictions,
                "rss_mb": _get_rss_mb(),
            })
            continue
        if cmd == "shutdown":
            _emit({"id": req_id, "ok": True, "bye": True, "batches": batches})
            return 0
        if cmd == "eval_batch":
            t0 = time.perf_counter()
            items = list(req.get("candidates") or [])
            label_days = int(req.get("label_days", 20))
            try:
                if req.get("eval_end"):
                    req_end = assert_visible_window(req["eval_end"])
                    if req_end != eval_end:
                        raise ValueError(f"eval_end_mismatch:{req_end}!={eval_end}")
                if args.dry_run_protocol:
                    results = _dry_run_eval(
                        items, label_days,
                        reject_style_dominated=bool(args.reject_style_dominated),
                    )
                else:
                    results = ctx.eval_batch(
                        items, label_days,
                        reject_style_dominated=bool(args.reject_style_dominated),
                    )
                batches += 1
                recycle = args.max_batches > 0 and batches >= args.max_batches
                _emit({
                    "id": req_id,
                    "ok": True,
                    "results": results,
                    "batches": batches,
                    "batch_s": round(time.perf_counter() - t0, 3),
                    "load_s": ctx.load_seconds,
                    "rss_mb": _get_rss_mb(),
                    "recycle": recycle,
                })
            except Exception as exc:
                _emit({
                    "id": req_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "trace_tail": traceback.format_exc()[-600:],
                    "rss_mb": _get_rss_mb(),
                })
            continue
        _emit({"id": req_id, "ok": False, "error": f"unknown_cmd: {cmd!r}"})


if __name__ == "__main__":
    raise SystemExit(main())
