# -*- coding: utf-8 -*-
"""在不重跑的前提下，从落盘净值回算某个 run 的 **σ / SE / z**，并先判「这个 run 的口径可不可回算」。

为什么需要这个脚本
    §70.57（缺陷 EH）定了规矩：`z` 的分母必须来自**被检验的那条超额序列**，不能用
    `annual_return / sharpe` 反解（几何年化 ÷ 算术夏普，实测同一批臂反解出 8.6%~73.6%，
    真值恒在 30% 上下 ⇒ z 可差 3.5 倍）。修复后 `resolution_stats` 会返
    `sigma_source="excess_series"`，于是**「修复后跑过的 run」有指纹**。
    可是：修复前落盘的 `judgement_resolution` 里没有这个键 ⇒ 那批 z 一律不可引用；
    而 BE（§42.4）落盘净值的目的正是「换判据不必重跑，在落盘产物上重算」。
    两件事之间缺一个工具：**从 `nav.parquet` 回算，并拒绝跨口径回算**。

    实测语料（2026-12-09）：`artifacts/alphaagent/stacking/` 下 96 份 `report.json`，
    带 `sigma_source` 的 **0 份**，有可用 `nav.parquet` 的 **8 份**——也就是说
    存量**没有一条**组合层 z 可以直接引用；8 份能回算的还全都落在
    EJ（基准改 c2c，§70.62）与 EC（复权，§70.52）之前 ⇒ `nav.parquet` 里的 `bench`
    是哪个估值边界**不可判**，硬算出来的 σ≈36~44% 与 §70.62 表里的 15~17% 不是同一把尺子。

判读规则（唯一真源，别在别处再写一份）
    · 口径门（硬）：`gate.ruler` 必须同时有 `bench_basis_cash` 与
      `adjust_corporate_actions`。缺任一个 ⇒ **口径未知**，本研究不出数、退出码 2。
      这不是洁癖：`bench_basis_cash` 决定 `bench` 是 open-to-open 还是 close-to-close，
      两个边界算出的超额 σ 差一倍以上（o2o 与净值的错位项 σ≈32.8%/年），
      z 跟着整体失真。显式 `--allow-unknown-caliber` 才输出，且每行标 `[legacy]`。
    · 分子分母同源（纪律㉞）：超额序列 = `(nav/bench)` 的日变化，σ 与均值都从它算，
      绝不混用 `gate.metrics` 里的几何年化。
    · 基准出现 0 / 负 / 非有限值 ⇒ 该日剔除（未复权基准的 0 值会造 `inf`），
      剔除比例超过 10% 时打可见告警（纪律⑭：降级必须可见）。
    · `|z| >= 2` 才出判读；`MIN_ABS_Z` 从 `alphaagent.factor.stacking.resolution` 取，
      不在这里另写一个数（改它=改口径）。

用法
    .venv\\Scripts\\python.exe scripts\\recompute_resolution.py 20261206_130000
    .venv\\Scripts\\python.exe scripts\\recompute_resolution.py <run 目录> --json
    .venv\\Scripts\\python.exe scripts\\recompute_resolution.py --all          # 全语料
    .venv\\Scripts\\python.exe scripts\\recompute_resolution.py --all --allow-unknown-caliber

退出码：0 = 口径可回算且已出数；2 = 口径未知（拒绝出判读）；1 = 输入有问题
（run 不存在 / 没有 `nav.parquet` / 列不全 / 有效点太少）。
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: 一年交易日数。**唯一真源**是 `alphaagent.factor.stacking.resolution`
#: （缺陷 LH，§70.204）：本脚本过去自己写一份 `244.0`，与 `resolution.py` 那份是两份
#: 常量，任何一边改（例如改成 252）都会让「同一个 z」在两个工具里差 1.6%。
try:  # 判读线唯一真源
    from alphaagent.factor.stacking.resolution import MIN_ABS_Z, TRADING_DAYS_PER_YEAR
except Exception:  # pragma: no cover - 极端情况下退回同值常量并可见告警
    MIN_ABS_Z = 2.0
    TRADING_DAYS_PER_YEAR = 244.0
    print("[warn] 读不到 resolution 的 MIN_ABS_Z / TRADING_DAYS_PER_YEAR，退回 2.0 / 244.0"
          "（纪律㉞：判读线与年化分母必须单源）", file=sys.stderr)

#: 口径门要的键：基准估值边界（o2o / c2c）与是否复权。两者都改「超额序列是什么」，
#: 缺任一个就不是同一个被检验量。真源在 `alphaagent.factor.stacking.caliber`
#: （缺陷 LH，§70.204）——本脚本过去自己写一份同名元组，与 `admit_ml_runs.py` 那份
#: 是两份手写清单。import 失败时退回同值元组并可见告警（这条脚本必须能独立跑）。
try:
    from alphaagent.factor.stacking.caliber import ENGINE_CALIBER_KEYS, engine_caliber
except Exception:  # pragma: no cover - 极端情况下退回同值清单并可见告警
    ENGINE_CALIBER_KEYS = ("adjust_corporate_actions", "bench_basis_cash")

    def engine_caliber(rep: dict[str, Any] | None, **_kw: Any) -> dict[str, Any]:
        ruler = ((rep or {}).get("gate") or {}).get("ruler") or {}
        missing = [k for k in ENGINE_CALIBER_KEYS if ruler.get(k) is None]
        out = {k: ruler[k] for k in ENGINE_CALIBER_KEYS if ruler.get(k) is not None}
        out.update({"labeled": not missing, "missing": missing})
        return out

    print("[warn] 读不到 alphaagent.factor.stacking.caliber，退回本地口径清单"
          "（纪律 206：口径判定必须单源）", file=sys.stderr)

CALIBER_KEYS: tuple[str, ...] = ENGINE_CALIBER_KEYS
#: 有效点下限（少于此数 σ 与 z 都没有意义，与 `excess_sigma_ann` 的退化线同向）
MIN_POINTS = 30
#: 基准是 0/负/非有限时被剔除的日占比告警线
MAX_DROPPED_RATIO = 0.10


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def _has_runs(root: Path) -> bool:
    return root.is_dir() and any((d / "report.json").exists() for d in root.iterdir() if d.is_dir())


def default_root() -> Path:
    """run 根目录：优先本 checkout，缺语料时退到主仓库（worktree 常态）。

    `artifacts/` 不进 git，worktree 里的 `artifacts/` 常常是个空壳 ⇒ 判据不能是
    「目录存不存在」，得是「里面有没有带 report.json 的 run」。静默扫出 0 个 run
    比报错更坏（「0 条」会被读成「没有可回算的 run」，纪律：0 条 ≠ 绿）。
    """
    local = ROOT / "artifacts" / "alphaagent" / "stacking"
    if _has_runs(local):
        return local
    try:
        out = subprocess.run(  # noqa: S603 - 固定参数、无 shell
            ["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
            capture_output=True, text=True, timeout=10,
        )
        common = Path(out.stdout.strip())
        if out.returncode == 0 and common.name:
            if not common.is_absolute():
                common = (ROOT / common).resolve()
            cand = common.parent / "artifacts" / "alphaagent" / "stacking"
            if _has_runs(cand):
                print(f"[info] 本 checkout 无 run 语料，改用主仓库：{cand}", file=sys.stderr)
                return cand
    except (OSError, subprocess.SubprocessError):
        pass
    return local



def resolve_run(arg: str, root: Path | None = None) -> Path:
    root = default_root() if root is None else root
    """把 run_id / 目录 / report.json 路径统一成 run 目录。"""
    p = Path(arg)
    if p.is_file() and p.name == "report.json":
        return p.parent
    if p.is_dir():
        return p
    cand = root / arg
    if cand.is_dir():
        return cand
    raise FileNotFoundError(f"找不到 run：{arg}（试过 {p} 与 {cand}）")


def load_report(run_dir: Path) -> dict[str, Any]:
    """读 report.json（存量有一份是 GBK 编码，逐编码试）。"""
    path = run_dir / "report.json"
    for enc in ("utf-8", "gbk", "utf-8-sig"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} 不是合法 JSON：{exc}") from exc
    raise ValueError(f"{path} 编解码失败（试过 utf-8/gbk）")


def caliber_gate(report: dict[str, Any]) -> dict[str, Any]:
    """口径门：返回 ``{ok, missing, values}``。缺键 ⇒ 不可回算。

    判定走 `caliber.engine_caliber`（缺陷 LH，§70.204）——与 `admit_ml_runs.py` 的
    「带标签」同一个函数、同一份键清单，两个工具不会各说一套。
    """
    cal = engine_caliber(report)
    values = {k: cal.get(k) for k in CALIBER_KEYS}
    return {"ok": bool(cal.get("labeled")), "missing": list(cal.get("missing") or []),
            "values": values}


# --------------------------------------------------------------------------- #
# 计算
# --------------------------------------------------------------------------- #
def load_nav(run_dir: Path) -> tuple[pd.Series, pd.Series]:
    """读 `nav.parquet` 的 nav / bench 两列（索引统一成日期）。"""
    path = run_dir / "nav.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{run_dir.name} 没有 nav.parquet（BE 之前落盘的 run 无法回算）")
    df = pd.read_parquet(path)
    if not isinstance(df, pd.DataFrame) or not {"nav", "bench"}.issubset(df.columns):
        raise ValueError(f"{path} 缺少 nav/bench 列（实际：{list(getattr(df, 'columns', []))}）")
    if isinstance(df.index, pd.DatetimeIndex):
        idx = pd.to_datetime(df.index)
    else:
        idx = pd.to_datetime(df.iloc[:, 0] if df.shape[1] > 2 else df.index)
    nav = pd.Series(df["nav"].to_numpy(dtype=float), index=idx).sort_index()
    bench = pd.Series(df["bench"].to_numpy(dtype=float), index=idx).sort_index()
    return nav, bench


def excess_daily(nav: pd.Series, bench: pd.Series) -> tuple[pd.Series, int]:
    """日超额序列 ``(nav/bench)`` 的变化；返回序列与被剔除的天数。"""
    common = nav.index.intersection(bench.index)
    n = nav.loc[common].astype(float)
    b = bench.loc[common].astype(float)
    ok = np.isfinite(n) & np.isfinite(b) & (n > 0) & (b > 0)
    dropped = int((~ok).sum())
    ratio = (n[ok] / b[ok])
    ex = (ratio / ratio.shift(1) - 1.0).iloc[1:]
    ex = ex.replace([np.inf, -np.inf], np.nan).dropna()
    return ex, dropped


def resolution_from_parquet(run_dir: Path) -> dict[str, Any]:
    """从落盘净值回算 σ / SE / z（分子分母同源）。"""
    nav, bench = load_nav(run_dir)
    ex, dropped = excess_daily(nav, bench)
    n = int(len(ex))
    total = n + dropped
    out: dict[str, Any] = {
        "n_days": n,
        "dropped_days": dropped,
        "dropped_ratio": (dropped / total) if total else 0.0,
        "span": [str(ex.index.min().date()), str(ex.index.max().date())] if n else None,
        "sigma_ann": None,
        "se_excess": None,
        "excess_ann": None,
        "z": None,
        "judged": False,
        "warning": None,
    }
    if n < MIN_POINTS:
        out["warning"] = f"有效点 {n} < {MIN_POINTS}，不出数"
        return out
    sigma = float(ex.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
    t_years = n / TRADING_DAYS_PER_YEAR
    mean_ann = float(ex.mean() * TRADING_DAYS_PER_YEAR)
    se = sigma / math.sqrt(t_years) if t_years > 0 else float("nan")
    z = mean_ann / se if se and math.isfinite(se) else float("nan")
    out.update({
        "sigma_ann": sigma,
        "t_years": t_years,
        "se_excess": se,
        "excess_ann": mean_ann,
        "z": z,
        "judged": bool(math.isfinite(z) and abs(z) >= MIN_ABS_Z),
    })
    if out["dropped_ratio"] > MAX_DROPPED_RATIO:
        out["warning"] = (
            f"剔除 {dropped} 天（{out['dropped_ratio']*100:.1f}%）基准非正/非有限，σ 可能失真"
        )
    return out


def reported_sigma(report: dict[str, Any]) -> dict[str, Any]:
    """report 自称的 σ 与它的指纹（有没有 `sigma_source`）。"""
    jr = report.get("judgement_resolution") or {}
    return {
        "sigma_ann": jr.get("sigma_ann"),
        "z": jr.get("z"),
        "judged": jr.get("judged"),
        "t_years": jr.get("t_years"),
        "sigma_source": jr.get("sigma_source"),
        # EH 修复后 `resolution_stats` 必返 sigma_source ⇒ 缺它即旧法（ann/sharpe 反解）
        "legacy_sigma": "sigma_source" not in jr,
    }


def evaluate(run_dir: Path, allow_unknown_caliber: bool = False) -> tuple[int, dict[str, Any]]:
    """单个 run 的完整判读。返回 ``(退出码, 结果 dict)``。"""
    report = load_report(run_dir)
    gate = caliber_gate(report)
    res: dict[str, Any] = {
        "run": run_dir.name,
        "caliber": gate,
        "reported": reported_sigma(report),
        "recomputed": None,
    }
    try:
        res["recomputed"] = resolution_from_parquet(run_dir)
    except (FileNotFoundError, ValueError) as exc:
        res["error"] = str(exc)
        return 1, res
    if not gate["ok"] and not allow_unknown_caliber:
        res["refused"] = (
            "口径未知：gate.ruler 缺 " + ", ".join(gate["missing"])
            + "（EJ/EC 之前的 run，nav 里的 bench 边界与是否复权都不可判 ⇒ 不得回算 z）"
        )
        return 2, res
    if not gate["ok"]:
        res["legacy"] = True
    return 0, res


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _pct(v: float | None) -> str:
    return "—" if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else f"{v*100:+.2f}%"


def _num(v: float | None) -> str:
    return "—" if v is None or not isinstance(v, (int, float)) or not math.isfinite(v) else f"{v:+.3f}"


def format_row(res: dict[str, Any]) -> str:
    rep, rec = res["reported"], res["recomputed"] or {}
    if res.get("refused"):
        missing = ", ".join(res.get("caliber", {}).get("missing") or [])
        return f"{res['run']:24s} 口径未知（缺 {missing}）⇒ 不出判读"
    if res.get("error"):
        return f"{res['run']:24s} 无法回算：{res['error']}"
    verdict = "判不动" if not rec.get("judged") else ("显著为正" if rec.get("z", 0) > 0 else "显著为负")
    warn = f"  ⚠ {rec['warning']}" if rec.get("warning") else ""
    tag = "  [legacy 口径]" if res.get("legacy") else ""
    return (
        f"{res['run']:24s} 报 σ{_pct(rep['sigma_ann']):>9s} z{_num(rep['z']):>7s}"
        f" | 回算 σ{_pct(rec.get('sigma_ann')):>9s} z{_num(rec.get('z')):>7s}"
        f" 超额{_pct(rec.get('excess_ann')):>9s} T{rec.get('t_years', 0):5.2f}y"
        f" {verdict}{tag}{warn}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="从落盘净值回算 σ/SE/z，并先判口径可不可回算（§70.57 / 缺陷 LD）"
    )
    ap.add_argument("run", nargs="?", help="run_id / run 目录 / report.json 路径")
    ap.add_argument("--root", default=None, help="run 根目录（缺省自动发现 artifacts/alphaagent/stacking）")
    ap.add_argument("--all", action="store_true", help="扫全部 run")
    ap.add_argument(
        "--allow-unknown-caliber",
        action="store_true",
        help="口径未知时仍输出（每行标 [legacy]，读数只能记录、不得裁决）",
    )
    ap.add_argument("--json", action="store_true", help="机读输出")
    args = ap.parse_args(argv)

    root = Path(args.root) if args.root else default_root()
    if not root.is_dir():
        print(f"run 根目录不存在：{root}（用 --root 指定）", file=sys.stderr)
        return 1
    if args.all:
        run_dirs = sorted(d for d in root.iterdir() if d.is_dir() and (d / "report.json").exists())
    elif args.run:
        try:
            run_dirs = [resolve_run(args.run, root)]
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    else:
        ap.print_help()
        return 1
    if not run_dirs:
        print(f"{root} 下没有带 report.json 的 run（语料为空 ⇒ 不出判读）", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    worst = 0
    for d in run_dirs:
        code, res = evaluate(d, allow_unknown_caliber=args.allow_unknown_caliber)
        results.append(res)
        worst = max(worst, code)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
        return worst

    recomputed = [r for r in results if r.get("recomputed")]
    refused = [r for r in results if r.get("refused")]
    no_nav = [r for r in results if r.get("error")]
    print(
        f"扫描 {len(results)} 个 run；可回算 {len(recomputed)}；"
        f"口径未知被拒 {len(refused)}；无 nav.parquet 无法回算 {len(no_nav)}"
    )
    print()
    for r in results:
        if r.get("error"):
            continue
        print(format_row(r))
    if no_nav:
        # 88 行同样的「没有 nav.parquet」会把真正的读数淹掉，压成一行 + 名单
        print(f"\n无法回算（无 nav.parquet / 列不全 / 点太少）{len(no_nav)} 个："
              + ", ".join(r["run"] for r in no_nav))
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
