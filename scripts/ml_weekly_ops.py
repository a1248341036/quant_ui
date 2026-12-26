#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ML 周更一条龙（周五晚）：训练 → 出名单 → 风格暴露归因 → 漂移台账 → 通知。

分工边界：本脚本只负责**周五晚**这一段；周一开盘执行由既有计划任务
QuantUIPaperRun + scripts/paper_offline_run.py 兜底（core.paper 对同一 exec_date
幂等），不在此重复。

  [1/5] train   : train_ml_composite.py（透传 --train-args；--skip-train 可跳过，
                  直接用最新 stacking run 复跑名单/归因）
  [2/5] 推送    : predict_ml_composite --channel demo 增量覆盖 pred_demo.parquet
                  （备份+失败回滚；模拟盘/周一执行走此通道 → 新训练 ML 自动接入）
  [3/5] 名单    : 取该 run scores.parquet 最新截日 Top-N（--top-n，缺省 20），
                  写 data/stock/ml_weekly_list_<runid>.md/.csv——**只读快照供人工核对**，
                  模拟盘实际执行走 pred_demo.parquet 因子通道，不依赖此文件
  [4/5] 归因    : 复用 analyze_ml_score_exposure 的画像函数算本 run 平均风格暴露
                  → 追加 artifacts/alphaagent/stacking/exposure_ledger.jsonl
  [5/5] 通知    : ops_notify；与台账上一条对比，任一风格 |Δ暴露| ≥ --drift-threshold
                  （缺省 0.05，量纲=截面相关系数差；调大更迟钝/调小更敏感）→ level=warn

失败语义：训练 rc!=0、推送/名单/归因/台账任一异常 → error 通知 + 非零退出
（周五晚计划任务失败必须可感知）。不设训练 timeout——训练时长方差大，
武断上限会误杀（OCR 2026-10-20 建议采纳部分）。

用法：
  python scripts/ml_weekly_ops.py                          # 全链
  python scripts/ml_weekly_ops.py --skip-train             # 复跑名单/归因（不重训）
  python scripts/ml_weekly_ops.py --train-args "--model both --scheme ml"
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
import traceback
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
STACKING_DIR = ROOT / "artifacts" / "alphaagent" / "stacking"
DATA_DIR = ROOT / "data" / "stock"
EXPOSURE_LEDGER = STACKING_DIR / "exposure_ledger.jsonl"

if (sys.stdout is not None and sys.stdout.encoding
        and sys.stdout.encoding.lower() not in ("utf-8", "utf8")):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

# 复用 risk-attribution 归因脚本的画像实现（零口径漂移）；panel 加载器留在模块级
# 便于单测替换合成面板
from alphaagent.data.adapters.cnequity import load_panel_from_cne  # noqa: E402

# 可买板块集合的默认值只认配置中心（缺陷 HF；纪律 116：同一判据不留第二份副本）。
from core import trading_config as _trading_config  # noqa: E402

_BOARD_DEFAULT = str(_trading_config.GATE_BOARD)


class _TeeStream:
    """stdout/stderr 实时双写到日志文件；原流为 None（pythonw）时只写日志。"""

    def __init__(self, orig, fh):
        self._orig, self._fh = orig, fh

    def write(self, s):
        if self._orig is not None:
            try:
                self._orig.write(s)
                self._orig.flush()
            except Exception:
                pass
        self._fh.write(s)
        self._fh.flush()
        return len(s)

    def flush(self):
        if self._orig is not None:
            try:
                self._orig.flush()
            except Exception:
                pass
        self._fh.flush()

    def __getattr__(self, name):
        if self._orig is None:
            raise AttributeError(name)
        return getattr(self._orig, name)


def _open_run_log(log_file: str | None = None) -> Path:
    path = (Path(log_file) if log_file else
            ROOT / "logs" /
            f"ml_weekly_ops_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStream(sys.stdout, fh)
    sys.stderr = _TeeStream(sys.stderr, fh)
    return path


def _log_tail(log_path: Path | None, max_chars: int = 250) -> str:
    if not log_path:
        return ""
    try:
        return Path(log_path).read_text(encoding="utf-8", errors="replace").strip()[-max_chars:]
    except OSError:
        return ""


def _fail_body(msg: str, log_path: Path | None) -> str:
    if not log_path:
        return msg
    tail = _log_tail(log_path)
    return f"{msg}\n日志: {log_path}" + (f"\n尾: {tail}" if tail else "")


def _exec_merged(cmd: list[str], log_path: Path | None) -> int:
    """合并子进程 stderr→stdout；有 log_path 时逐行写入并 echo 原 stdout。"""
    if not log_path:
        return subprocess.run(cmd, stderr=subprocess.STDOUT).returncode
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    out = getattr(proc, "stdout", None)
    if isinstance(out, bytes):
        out = out.decode("utf-8", errors="replace")
    if isinstance(out, str) and out:
        base_out = getattr(sys.stdout, "_orig", sys.stdout)
        with open(log_path, "a", encoding="utf-8") as fh:
            for line in out.splitlines(keepends=True):
                fh.write(line)
                fh.flush()
                if base_out is not None:
                    try:
                        base_out.write(line)
                        base_out.flush()
                    except Exception:
                        pass
    return proc.returncode


def _notify(args: argparse.Namespace, title: str, body: str, level: str = "info") -> None:
    """统一通知出口：未配置/未合并（ImportError）/发送失败一律不抛出。"""
    if not getattr(args, "notify", True):
        return
    try:
        import ops_notify

        ops_notify.send(title, body, level=level)
    except ImportError:
        print(f"[notify-skip] ops_notify 不在当前分支（随 feat/overnight-finalize "
              f"合并后生效）: {title}")
    except Exception as exc:  # noqa: BLE001
        print(f"通知失败（忽略）: {exc}")


def latest_stacking_run(stacking_dir: Path = STACKING_DIR) -> tuple[str, Path] | None:
    """扫 stacking 目录，返回最新一个带 scores.parquet 的 (run_id, 路径)。"""
    if not stacking_dir.is_dir():
        return None
    for d in sorted((x for x in stacking_dir.iterdir() if x.is_dir()), reverse=True):
        scores = d / "scores.parquet"
        if scores.is_file():
            return d.name, scores
        # OCR 2026-10-20：无 scores 的目录（训练中断/--no-write-pred）要留痕，
        # 否则会静默回退到更旧 run，名单/台账基于过期数据生成而无预警
        print(f"[warn] stacking 目录 {d.name} 无 scores.parquet，跳过（可能训练中断）")
    return None


def build_list(scores_path: Path, top_n: int = 20) -> tuple[pd.DataFrame, str]:
    """长表 date/code/score → 最新截日 Top-N（剔 NaN，score 降序）。"""
    df = pd.read_parquet(scores_path)
    latest = str(pd.Timestamp(df["date"].max()).date())
    sub = (df[df["date"] == df["date"].max()]
           .dropna(subset=["score"])
           .nlargest(top_n, "score")[["code", "score"]]
           .reset_index(drop=True))
    return sub, latest


def write_list(top: pd.DataFrame, latest_date: str, run_id: str,
               out_dir: Path = DATA_DIR) -> Path:
    """名单落盘（md 为主，csv 同名备用）。返回 md 路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / f"ml_weekly_list_{run_id}.md"
    lines = [f"# ML 周更名单：{run_id}（截日 {latest_date}，Top {len(top)}）", "",
             "| # | code | score |", "|---|---|---|"]
    for i, r in top.iterrows():
        lines.append(f"| {i + 1} | {r['code']} | {float(r['score']):.4f} |")
    lines += ["", "> 只读快照供人工核对；模拟盘执行走 pred_demo 因子通道，周一开盘由 "
              "QuantUIPaperRun / paper_offline_run 兜底执行。"]
    md.write_text("\n".join(lines), encoding="utf-8")
    top.to_csv(out_dir / f"ml_weekly_list_{run_id}.csv", index=False, encoding="utf-8-sig")
    return md


def exposure_snapshot(scores_path: Path, window: int = 20) -> dict:
    """本 run 的平均风格暴露画像（复用 analyze_ml_score_exposure 的函数，只读）。"""
    import analyze_ml_score_exposure as amx
    from core.risk_model import build_exposures

    score_w = amx._load_score_wide(scores_path)
    d0, d1 = score_w.index.min(), score_w.index.max()
    pad_front = timedelta(days=max(45, window * 2))
    panel = load_panel_from_cne(start=str((d0 - pad_front).date()), end=str(d1.date()),
                                include_fundamentals=False)
    mats = amx.build_style_matrices(panel, window)
    close = mats["close"]
    ind_map = amx._industry_map_from_panel(panel)
    codes = list(close.columns)
    X, names = build_exposures(
        close.values, mats["am20"].values, mats["turn20"].values,
        mom20=mats["mom20"].values, vol20=mats["vol20"].values,
        industry_map=ind_map or None, codes=codes,
    )
    n_style = sum(1 for n in names if not n.startswith("ind_"))
    dates = close.index
    S = score_w.reindex(index=dates, columns=codes).values.astype(float)
    score_mask = np.isfinite(S).sum(axis=1) >= 50
    profile = amx.exposure_profile(S, X, dates, names, n_style, score_mask)
    coef = profile["coef"].mean()
    # OCR 2026-10-20：NaN 不能进台账（json 会写出非法 NaN 字面量，且漂移比对
    # 会静默失效）——非有限值剔除并留痕
    exposure: dict[str, float] = {}
    for n in names[:n_style]:
        v = float(coef[n])
        if np.isfinite(v):
            exposure[n] = round(v, 4)
        else:
            print(f"[warn] 风格 {n} 暴露为 NaN（有效截面不足），已从台账剔除")
    return {
        "style_exposure": exposure,
        "r2_style": round(float(profile["r2_style"].mean()), 4),
        "n_days": int(profile["r2_style"].shape[0]),
    }


def load_exposure_ledger(path: Path = EXPOSURE_LEDGER) -> list[dict]:
    try:
        raw = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for ln in raw:
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
    return out


def append_exposure_ledger(entry: dict, path: Path = EXPOSURE_LEDGER) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def compute_drift(new_exp: dict[str, float],
                  prev_exp: dict[str, float] | None) -> dict[str, float]:
    """周间风格暴露漂移：仅对两期共有的风格取差；无上一期 → 空（首跑不告警）。"""
    if not prev_exp:
        return {}
    return {k: round(new_exp[k] - prev_exp[k], 4) for k in new_exp.keys() & prev_exp.keys()}


def run_train(args: argparse.Namespace, log_path: Path | None = None) -> int:
    cmd = [sys.executable, str(SCRIPTS / "train_ml_composite.py")]
    if args.train_args:
        cmd += shlex.split(args.train_args)
    print(f"$ {' '.join(cmd[1:])}", flush=True)
    try:
        return _exec_merged(cmd, log_path)
    except OSError as exc:  # 脚本缺失/解释器不可用 → 非零码走 error 通知路径
        print(f"训练启动失败: {exc}")
        return 127


def push_scores_to_demo(run_id: str, run_path: Path, args: argparse.Namespace,
                        log_path: Path | None = None) -> str:
    """把最新 run 的 served model 分数增量推送到生产 pred_demo.parquet。

    模拟盘/周一执行走 pred_demo 因子通道——没有这一步，新训练的 ML
    不会自动被使用（此前靠手工 predict，2026-11-29 补上闭环）。

    语义：备份（字节复制）→ predict 增量（start=现通道最大日期+1）→
    失败回滚备份并抛异常（走 error 通知）。--no-push 可显式跳过。
    """
    demo = DATA_DIR / "pred_demo.parquet"
    served = run_path / "served_model.joblib"
    if not served.is_file():
        raise FileNotFoundError(f"run {run_id} 无 served_model.joblib（未固化 serving？）")
    bak = demo.with_name(demo.stem + ".bak-mlpush-" +
                         pd.Timestamp.now().strftime("%Y%m%d-%H%M%S") + ".parquet")
    if demo.is_file():
        shutil.copyfile(demo, bak)
        old = pd.read_parquet(demo, columns=["date"])
        start = str((pd.Timestamp(old["date"].max()).normalize()
                     + pd.Timedelta(days=1)).date())
    else:
        start = str((pd.Timestamp.now() - pd.Timedelta(days=800)).date())
    end = str(pd.Timestamp.now().date())
    cmd = [sys.executable, str(SCRIPTS / "predict_ml_composite.py"),
           "--model", str(served), "--start", start, "--end", end,
           "--channel", "demo",
           # 缺陷 HF（§70.133）：推分与门禁/回测页同一套可买板块集合（默认取
           # `trading_config.GATE_BOARD`，不在这里写第二份字面量）。显式传 `all`
           # 可复现 12-09 之前的全板池 pred。
           "--board", str(getattr(args, "pred_board", None) or _BOARD_DEFAULT)]
    print(f"$ {' '.join(cmd[1:])}", flush=True)
    rc = _exec_merged(cmd, log_path)
    if rc != 0:
        if bak.is_file():
            shutil.copyfile(bak, demo)
            print(f"[rollback] pred_demo 已回滚到 {bak.name}")
        raise RuntimeError(f"predict 推送失败 rc={rc}")
    return f"{start}~{end}"


def main() -> int:
    ap = argparse.ArgumentParser(description="ML 周更一条龙（详见模块头注释）")
    ap.add_argument("--skip-train", action="store_true",
                    help="跳过训练，直接用最新 stacking run 复跑名单/归因")
    ap.add_argument("--train-args", default="", help="train_ml_composite 附加参数（shlex 透传）")
    ap.add_argument("--top-n", type=int, default=20, help="名单条数（缺省 20）")
    ap.add_argument("--pred-board", default=None,
                    help=f"推分可买板块集合（缺省={_BOARD_DEFAULT}，与门禁/回测页同源；"
                         "all=全板池，仅用于复现旧口径）")
    ap.add_argument("--window", type=int, default=20, help="风格暴露滚动窗口（交易日）")
    ap.add_argument("--drift-threshold", type=float, default=0.05,
                    help="风格暴露周间漂移告警阈值（截面相关差；缺省 0.05）")
    ap.add_argument("--no-notify", dest="notify", action="store_false", default=True)
    ap.add_argument("--no-push", dest="push", action="store_false", default=True,
                    help="跳过 predict→pred_demo 推送（缺省推送，闭环模拟盘因子通道）")
    ap.add_argument("--log-file", default=None,
                    help="运行日志文件路径（缺省 logs/ml_weekly_ops_<时间戳>.log）")
    args = ap.parse_args()

    orig_out, orig_err = sys.stdout, sys.stderr
    log_path: Path | None = None
    try:
        log_path = _open_run_log(args.log_file)

        if not args.skip_train:
            rc = run_train(args, log_path=log_path)
            if rc != 0:
                print(f"[abort] 训练失败 rc={rc}")
                _notify(args, "ML 周更失败",
                        _fail_body(f"训练阶段非零退出 rc={rc}", log_path), level="error")
                return rc

        run = latest_stacking_run()
        if run is None:
            print("[abort] artifacts/alphaagent/stacking 下没有带 scores.parquet 的 run")
            _notify(args, "ML 周更失败",
                    _fail_body("stacking 下没有带 scores.parquet 的 run", log_path),
                    level="error")
            return 1
        run_id, scores = run
        print(f"stacking run: {run_id}")

        if args.push:
            try:
                pushed = push_scores_to_demo(run_id, STACKING_DIR / run_id, args,
                                             log_path=log_path)
                print(f"pred_demo 已更新（增量 {pushed}）")
            except Exception as exc:  # noqa: BLE001
                print(f"[abort] 分数推送失败: {type(exc).__name__}: {exc}")
                _notify(args, "ML 周更失败",
                        _fail_body(f"pred_demo 推送异常: {type(exc).__name__}: {exc}"[:300],
                                   log_path),
                        level="error")
                return 1

        try:
            top, latest = build_list(scores, args.top_n)
            md = write_list(top, latest, run_id)
            print(f"名单: {md}（Top {len(top)}，截日 {latest}）")

            snap = exposure_snapshot(scores, window=args.window)
            prev_entries = [e for e in load_exposure_ledger() if e.get("run_id") != run_id]
            prev = prev_entries[-1] if prev_entries else None
            drift = compute_drift(snap["style_exposure"],
                                  (prev or {}).get("style_exposure"))
            append_exposure_ledger({
                "ts": pd.Timestamp.now().isoformat(timespec="seconds"),
                "run_id": run_id, "latest_date": latest, "top_n": args.top_n,
                "style_exposure": snap["style_exposure"],
                "r2_style": snap["r2_style"], "n_days": snap["n_days"],
            })
        except Exception as exc:  # noqa: BLE001
            # 周五晚计划任务失败必须可感知（OCR 2026-10-20：裸 traceback 无通知）
            print(f"[abort] 名单/归因/台账阶段失败: {type(exc).__name__}: {exc}")
            _notify(args, "ML 周更失败",
                    _fail_body(f"名单/归因阶段异常: {type(exc).__name__}: {exc}"[:300],
                               log_path),
                    level="error")
            return 1

        drifted = {k: v for k, v in drift.items() if abs(v) >= args.drift_threshold}
        print(f"风格暴露: {snap['style_exposure']}（R² style-only={snap['r2_style']}）")
        print(f"周间漂移: {drift or '首跑无对照'}"
              + (f" ⚠ 超阈值: {drifted}" if drifted else ""))

        top3 = " ".join(top["code"].astype(str).head(3))
        body = (f"run={run_id} 名单 Top{len(top)}: {top3}…\n"
                f"风格暴露 {snap['style_exposure']}\n"
                f"漂移 {drifted or '无/首跑'}\n名单: {md}")
        _notify(args, "ML 周更完成", body, level="warn" if drifted else "info")
        return 0
    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        try:
            print(tb, flush=True)
        except Exception:
            pass
        try:
            _notify(args, "ML 周更失败",
                    _fail_body(f"未预期异常: {type(exc).__name__}: {exc}"[:300], log_path),
                    level="error")
        except Exception:
            pass
        return 1
    finally:
        fh = getattr(sys.stdout, "_fh", None)
        sys.stdout, sys.stderr = orig_out, orig_err
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
