"""Alpha158 基线对照：把成熟开源基线放进本项目自己的交付口径里量。

## 为什么要做

`docs/alphaagent_effect_diagnosis_20261203.md` §14.6 有一张「Qlib / Alphalens /
RD-Agent 结构对比」表，但那是**定性**对照，没有任何实测数字。回答「和市面上成熟
项目比还有哪些可提升」必须有实测量级，否则「效果太差」这个判断没有参照系。

## 做法

1. 从 `qlib.contrib.data.loader.Alpha158DL.get_feature_config()` 取 158 个**公开
   表达式**（qlib 0.9.7），它们是纯 qlib 语法、不含任何本项目私有信息；
2. 用 qlib 自己的 cython 算子 `qlib.data._libs.rolling`（`rolling_slope` /
   `rolling_rsquare` / `rolling_resi`）保证数值与 qlib 原生计算逐位对齐；
3. 把表达式在本项目的 CNE panel 上求值，得到 158 个因子值；
4. **用与 151 个自研候选完全相同的 `run_engine_gate` 口径**评估
   （`amount_q=0.0` / `enforce_nav=True` / `capital=100000` / `top_n=5` /
   `selection_pct=0.001` / 2023-01-01~2024-12-31）；
5. 与 `_engine_gate_full152_aq0.json`（自研 151 个）逐指标对比。

**关键点**：Alpha158 是「价量短周期」家族，与 trex 的纯技术子集 67 个可比；
与基本面因子不可比。对比只在同族内做。

## 用法

    python scripts/alpha158_baseline.py --limit 5 --no-resume --out _a158_smoke.json
    python scripts/alpha158_baseline.py --out _alpha158_baseline.json
    python scripts/alpha158_baseline.py --val-start 2025-01-01 --val-end 2026-11-30 \
        --end 2026-11-30 --out _alpha158_baseline_oos.json
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PANEL = ROOT / "artifacts/panel/cache/panel_v11_d0ce05c81aeb1493_all.parquet"
DEFAULT_OUT = ROOT / "_alpha158_baseline.json"

# 复用 engine_gate_full_pool 的 panel 加载与必需列定义，避免两套加载逻辑漂移
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine_gate_full_pool import BASE_COLS, _load_panel  # noqa: E402


# ---------------------------------------------------------------- wide frame

class Wide:
    """(date × instrument) 宽表容器 + 表达式求值。

    表达式语法 == qlib 原生语法：
        $close / $volume ...           列引用
        Ref(x,n) Mean/Std/Sum/Min/Max/Quantile/Rank/IdxMax/IdxMin(x,n[,q])
        Corr/Cov(x,y,n) Slope/Rsquare/Resi(x,n)
        Greater/Less/Abs/Log(x[,y])    elementwise
    数值语义与 qlib 一致：所有 rolling 用 min_periods=1；
    IdxMax/IdxMin 返回 argmax()+1 / argmin()+1（窗口内 1-indexed）。
    """

    def __init__(self, panel: pd.DataFrame) -> None:
        self.panel = panel
        dt = pd.to_datetime(panel.index.get_level_values("datetime")).to_numpy()
        self.dates, self.date_codes = np.unique(dt, return_inverse=True)
        inst = pd.Series(panel.index.get_level_values("instrument")).astype("category")
        self.insts = np.asarray(inst.cat.categories)
        self.inst_codes = inst.cat.codes.to_numpy()
        self.n_rows = len(panel)
        # 行 → (date_pos, inst_pos) 的扁平索引
        self._flat = self.date_codes.astype(np.int64) * len(self.insts) + self.inst_codes
        self._raw: dict[str, pd.DataFrame] = {}
        self._cache: dict[str, pd.DataFrame] = {}

    # -------- 列
    def col(self, name: str) -> pd.DataFrame:
        if name in self._raw:
            return self._raw[name]
        vals = self.panel[name].to_numpy(dtype=np.float64)
        grid = np.full((len(self.dates), len(self.insts)), np.nan)
        grid.ravel()[self._flat] = vals
        df = pd.DataFrame(grid, index=self.dates, columns=self.insts)
        self._raw[name] = df
        return df

    # -------- 对齐回 panel 行序
    def to_array(self, wide: pd.DataFrame) -> np.ndarray:
        return wide.to_numpy(dtype=np.float64).ravel()[self._flat]

    def to_wide(self, arr: np.ndarray) -> pd.DataFrame:
        grid = np.full(len(self.dates) * len(self.insts), np.nan)
        grid[self._flat] = arr
        return pd.DataFrame(grid.reshape(len(self.dates), len(self.insts)),
                            index=self.dates, columns=self.insts)

    # -------- 求值
    def eval(self, expr: str) -> pd.DataFrame:
        if expr in self._cache:
            return self._cache[expr]
        code = expr.replace("$", "C_")
        tree = ast.parse(code, mode="eval")
        out = self._ev(tree.body)
        if not isinstance(out, pd.DataFrame):
            # 常量表达式：广播成宽表
            out = pd.DataFrame(
                np.full((len(self.dates), len(self.insts)), float(out)),
                index=self.dates, columns=self.insts,
            )
        self._cache[expr] = out
        return out

    def _ev(self, node: ast.AST):
        import operator as _op
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            nm = node.id
            if nm.startswith("C_"):
                return self.col(nm[2:])
            raise NameError(f"未知标识符 {nm}")
        if isinstance(node, ast.UnaryOp):
            v = self._ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            raise NotImplementedError("一元算子")
        if isinstance(node, ast.BinOp):
            a, b = self._ev(node.left), self._ev(node.right)
            fn = {ast.Add: _op.add, ast.Sub: _op.sub, ast.Mult: _op.mul,
                  ast.Div: _op.truediv, ast.Pow: _op.pow}.get(type(node.op))
            if fn is None:
                raise NotImplementedError(f"二元算子 {type(node.op).__name__}")
            return fn(a, b)
        if isinstance(node, ast.Compare):
            # qlib: $close > Ref($close,1) 得 bool，Mean 后即「上涨天数占比」。
            # NaN 参与比较得 False（与 numpy 一致，也与 qlib 的 pandas 行为一致）。
            left = self._ev(node.left)
            out = None
            for op, comp in zip(node.ops, node.comparators):
                right = self._ev(comp)
                fn = {ast.Gt: _op.gt, ast.Lt: _op.lt, ast.GtE: _op.ge,
                      ast.LtE: _op.le, ast.Eq: _op.eq, ast.NotEq: _op.ne}.get(type(op))
                if fn is None:
                    raise NotImplementedError(f"比较算子 {type(op).__name__}")
                piece = fn(left, right)
                piece = np.asarray(piece, dtype=np.float64) if not isinstance(piece, pd.DataFrame) \
                    else piece.astype(np.float64)
                out = piece if out is None else (out * piece)
                left = right
            return out
        if isinstance(node, ast.Call):
            fname = node.func.id if isinstance(node.func, ast.Name) else None
            args = [self._ev(a) for a in node.args]
            return self._call(fname, args)
        raise NotImplementedError(f"AST 节点 {type(node).__name__}")

    def _call(self, fname: str | None, args: list):
        from qlib.data._libs.rolling import rolling_resi, rolling_rsquare, rolling_slope

        if fname is None:
            raise NotImplementedError("非具名函数调用")

        if fname == "Ref":
            df, n = args
            return df.shift(int(n))

        if fname in ("Mean", "Std", "Sum", "Max", "Min", "Quantile", "Rank"):
            df, n = args[0], int(args[1])
            r = df.rolling(n, min_periods=1, axis=0)
            if fname == "Mean":
                return r.mean()
            if fname == "Std":
                return r.std()
            if fname == "Sum":
                return r.sum()
            if fname == "Max":
                return r.max()
            if fname == "Min":
                return r.min()
            if fname == "Quantile":
                # qlib: rolling(N, min_periods=1).quantile(qscore)
                return df.rolling(n, min_periods=1, axis=0).quantile(float(args[2]))
            # Rank: percentileofscore(window, window[-1], kind='rank')/100
            # = (count_less + 0.5*count_equal) / count_nonnan
            # 向量化实现：rolling.apply 逐列回调要 130s，此处用滑动窗口一次算完
            from numpy.lib.stride_tricks import sliding_window_view

            arr = df.to_numpy(dtype=np.float64)
            n_rows, n_cols = arr.shape
            out = np.full((n_rows, n_cols), np.nan)
            pad = np.full((n - 1, n_cols), np.nan)
            padded = np.vstack([pad, arr]) if n > 1 else arr
            win = sliding_window_view(padded, n, axis=0)  # (n_rows, n_cols, n) view
            chunk = 400  # 控制 (chunk, n) 布尔临时数组的内存
            for lo in range(0, n_cols, chunk):
                hi = min(lo + chunk, n_cols)
                w = win[:, lo:hi, :]
                last = w[:, :, -1]
                cnt = np.sum(~np.isnan(w), axis=2)
                lt = np.sum(w < last[:, :, None], axis=2)
                eq = np.sum(w == last[:, :, None], axis=2)
                # scipy percentileofscore(kind='rank'): (2*lt + eq + (1 if eq>0 else 0))*50/n
                with np.errstate(invalid="ignore", divide="ignore"):
                    pct = (2.0 * lt + eq + (eq > 0)) * 50.0 / cnt / 100.0
                bad = np.isnan(last) | (cnt == 0)
                out[:, lo:hi] = np.where(bad, np.nan, pct)
            return pd.DataFrame(out, index=df.index, columns=df.columns)

        if fname in ("IdxMax", "IdxMin"):
            df, n = args[0], int(args[1])
            which = "argmax" if fname == "IdxMax" else "argmin"

            def _app(a: np.ndarray) -> float:
                if np.all(np.isnan(a)):
                    return np.nan
                return float(getattr(np, which)(a) + 1)

            return df.rolling(n, min_periods=1, axis=0).apply(_app, raw=True)

        if fname in ("Corr", "Cov"):
            x, y, n = args[0], args[1], int(args[2])
            r = x.rolling(n, min_periods=1, axis=0)
            return r.corr(y) if fname == "Corr" else r.cov(y)

        if fname in ("Slope", "Rsquare", "Resi"):
            df, n = args[0], int(args[1])
            fn = {"Slope": rolling_slope, "Rsquare": rolling_rsquare,
                  "Resi": rolling_resi}[fname]

            def _apply_col(s: pd.Series) -> pd.Series:
                v = s.to_numpy(dtype=np.float64)
                out = np.full(v.shape, np.nan)
                # qlib 对整条序列调用 cython（内部处理 NaN 与窗口边界）
                try:
                    out = np.asarray(fn(v, n), dtype=np.float64)
                except Exception:  # noqa: BLE001
                    for i in range(len(v)):
                        lo = max(0, i - n + 1)
                        seg = v[lo:i + 1]
                        if np.isnan(seg).any() or len(seg) < 2:
                            continue
                        out[i] = float(fn(seg, len(seg))[-1])
                return pd.Series(out, index=s.index)

            res = df.apply(_apply_col, axis=0)
            if fname == "Rsquare":
                # qlib: 零方差窗口置 NaN
                sd = df.rolling(n, min_periods=1, axis=0).std()
                res = res.mask(np.isclose(sd, 0.0, atol=2e-05))
            return res

        if fname == "Greater":
            a, b = args
            return np.maximum(a, b)
        if fname == "Less":
            a, b = args
            return np.minimum(a, b)
        if fname == "Abs":
            return np.abs(args[0])
        if fname == "Log":
            return np.log(args[0])
        if fname == "Sign":
            return np.sign(args[0])
        raise NotImplementedError(f"未实现算子 {fname}")


# ---------------------------------------------------------------- 方向判定

def direction_from_ic(wide: Wide, arr: np.ndarray, label_col: str,
                      t_start: str, t_end: str,
                      min_names: int = 30, min_days: int = 40) -> tuple[int, float]:
    """用 train 段的截面 rank IC 符号定方向。

    Alpha158 在 qlib 里是喂给 LightGBM、由模型自己学方向的；本项目 151 个自研
    候选的 direction 则来自挖掘过程的 train IC。基线若不复现这一步，就等于给
    它随机翻符号——第一版冒烟把 5 个因子全部算成 -76%~-22% 超额，就是这个原因。
    """
    fac = wide.to_wide(arr)
    lab = wide.col(label_col)
    mask = (fac.index >= pd.Timestamp(t_start)) & (fac.index <= pd.Timestamp(t_end))
    f = fac.loc[mask].to_numpy(dtype=np.float64)
    labw = lab.reindex(index=fac.index)
    l = labw.loc[mask].to_numpy(dtype=np.float64)
    ics: list[float] = []
    for i in range(f.shape[0]):
        a, b = f[i], l[i]
        m = np.isfinite(a) & np.isfinite(b)
        if int(m.sum()) < min_names:
            continue
        ra = pd.Series(a[m]).rank().to_numpy()
        rb = pd.Series(b[m]).rank().to_numpy()
        if ra.std() == 0 or rb.std() == 0:
            continue
        ics.append(float(np.corrcoef(ra, rb)[0, 1]))
    if len(ics) < min_days:
        return 1, float("nan")
    mean_ic = float(np.mean(ics))
    return (1 if mean_ic >= 0 else -1), mean_ic


# ---------------------------------------------------------------- eval loop

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--end", default="2025-12-31")
    ap.add_argument("--val-start", default=None)
    ap.add_argument("--val-end", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="只跑这些因子名，逗号分隔")
    ap.add_argument("--amount-q", type=float, default=0.0)
    ap.add_argument("--enforce-nav", type=int, default=1, choices=(0, 1))
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--label-col", default="label_5d_close_to_close")
    ap.add_argument("--freq", default="weekly")
    args = ap.parse_args()

    from qlib.contrib.data.loader import Alpha158DL

    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate
    from alphaagent.factor.mining.research_spec import DEFAULT_RESEARCH_SPEC
    from alphaagent.factor.window_config import (
        DEFAULT_TRAIN_END,
        DEFAULT_TRAIN_START,
        DEFAULT_VAL_END,
        DEFAULT_VAL_START,
    )
    from core.panel_schema import alpha_panel_to_engine_frame

    fields, names = Alpha158DL.get_feature_config()
    pairs = list(zip(names, fields))
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        pairs = [p for p in pairs if p[0] in want]
        miss = want - {p[0] for p in pairs}
        if miss:
            raise SystemExit(f"--only 里有未知名: {sorted(miss)}")
    if args.limit:
        pairs = pairs[: args.limit]

    out_path = Path(args.out)
    print(f"[1/5] Alpha158 表达式 {len(pairs)} 个", flush=True)

    print("[2/5] 载入 panel ...", flush=True)
    t0 = time.time()
    panel = _load_panel(list(BASE_COLS) + [args.label_col], args.end)
    print(f"      {len(panel)} 行 (%.1fs)" % (time.time() - t0), flush=True)

    print("[3/5] 构造 engine_frame ...", flush=True)
    t0 = time.time()
    eframe = alpha_panel_to_engine_frame(panel, asset_type="stock")
    print(f"      {len(eframe)} 行 (%.1fs)" % (time.time() - t0), flush=True)

    wide = Wide(panel)
    print(f"      宽表 {len(wide.dates)} 日 × {len(wide.insts)} 只", flush=True)

    val_start = str(args.val_start or DEFAULT_VAL_START)
    val_end = str(args.val_end or DEFAULT_VAL_END)
    print(f"      val 窗口 {val_start} ~ {val_end}", flush=True)

    eg_spec = dict(((DEFAULT_RESEARCH_SPEC.get("delivery_policy") or {})
                    .get("production") or {}).get("engine_gate") or {})

    done: dict[str, dict] = {}
    if out_path.exists() and not args.no_resume:
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("rows") or []:
                if r.get("ok"):
                    done[r["factor"]] = r
            print(f"      续跑：已有 {len(done)} 个", flush=True)
        except Exception:  # noqa: BLE001
            pass

    print(f"[4/5] 逐因子求值 + engine_gate（amount_q={args.amount_q}）...\n", flush=True)
    rows: list[dict] = list(done.values())
    for i, (nm, expr) in enumerate(pairs, 1):
        if nm in done:
            continue
        t1 = time.time()
        rec: dict = {"factor": nm, "expr": expr, "freq": args.freq,
                     "direction": 1, "label_col": args.label_col,
                     "promotion_status": "alpha158_baseline"}
        try:
            t_eval = time.time()
            w = wide.eval(expr)
            arr = wide.to_array(w)
            t_eval = time.time() - t_eval
            n_finite = int(np.isfinite(arr).sum())
            rec["n_finite"] = n_finite
            rec["t_eval"] = round(t_eval, 2)
            if n_finite < 1000:
                rec.update({"ok": False, "error": f"insufficient_finite:{n_finite}"})
                rows.append(rec)
                print(f"  [{i:3d}/{len(pairs):3d}] {nm:<14} 跳过 finite={n_finite}", flush=True)
                continue
            # 方向按 train 段 IC 符号定（与自研候选同一口径）
            direction, train_ic = direction_from_ic(
                wide, arr, args.label_col, str(DEFAULT_TRAIN_START), str(DEFAULT_TRAIN_END))
            rec["direction"] = direction
            rec["train_ic"] = float(train_ic) if np.isfinite(train_ic) else None
            pol = {**eg_spec, "amount_q": args.amount_q,
                   "enforce_nav_gates": bool(args.enforce_nav),
                   "freq": args.freq}
            r = run_engine_gate(panel, arr, val_start=val_start, val_end=val_end,
                                direction=direction, policy=pol, engine_frame=eframe,
                                ruler_source="baseline",
                                # 缺陷 CR：外部因子集对照，本脚本不置 ST mask
                                # （全文件无 _st_mask_values 调用）、物化方式为
                                # 全量（直接对整段 panel 求值，无分段）。
                                ruler_extra={"st_mask": False, "materialize": "full",
                                             "external_set": "alpha158"})
            m = r.get("metrics") or {}
            d = r.get("diagnostics") or {}
            rec.update({
                "ok": True,
                "passed": r.get("passed"),
                "fail_reasons": r.get("fail_reasons") or [],
                "excess_annual": m.get("excess_annual"),
                "annual_return": m.get("annual_return"),
                "excess_sharpe": m.get("excess_sharpe"),
                "sharpe": m.get("sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "avg_names": d.get("avg_num_hold"),
                "avg_invested_ratio": d.get("avg_invested_ratio"),
                "n_rejections": d.get("n_rejections"),
            })
            rows.append(rec)
            print("  [%3d/%3d] %-14s 超额=%+.4f 回撤=%+.4f 仓位=%.3f %s %.1fs"
                  % (i, len(pairs), nm[:14], rec["excess_annual"] or 0.0,
                     rec["max_drawdown"] or 0.0, rec["avg_invested_ratio"] or 0.0,
                     "PASS" if rec["passed"] else "fail", time.time() - t1), flush=True)
        except Exception as e:  # noqa: BLE001
            rec.update({"ok": False, "error": f"{type(e).__name__}: {e}"})
            rows.append(rec)
            print(f"  [{i:3d}/{len(pairs):3d}] {nm:<14} 失败 {type(e).__name__}: {e}", flush=True)
        finally:
            wide._cache.clear()  # 每个因子算完清缓存，控内存
            out_path.write_text(json.dumps(
                {"val_start": val_start, "val_end": val_end,
                 "amount_q": args.amount_q, "rows": rows},
                ensure_ascii=False, indent=1, default=float), encoding="utf-8")

    ok = [r for r in rows if r.get("ok")]
    print(f"\n[5/5] 完成：{len(ok)} 成功 / {len(pairs)} 总计 -> {out_path}", flush=True)
    if ok:
        ex = [r["excess_annual"] for r in ok if r.get("excess_annual") is not None]
        dd = [r["max_drawdown"] for r in ok if r.get("max_drawdown") is not None]
        if ex:
            exs = sorted(ex)
            print("      超额年化 中位 %+.4f / 均值 %+.4f / 正超额 %d/%d (%.0f%%)"
                  % (np.median(ex), np.mean(ex), sum(1 for v in ex if v > 0), len(ex),
                     100 * sum(1 for v in ex if v > 0) / len(ex)), flush=True)
        if dd:
            print("      最大回撤 中位 %+.4f / 最差 %+.4f" % (np.median(dd), min(dd)), flush=True)
        print("      passed %d/%d" % (sum(1 for r in ok if r["passed"]), len(ok)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())