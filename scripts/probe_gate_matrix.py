"""门禁矩阵探针（不重训模型）：在既有 scores.parquet 上重跑 run_backtest。

目的（docs §70.29 之后）：18 分钟的训练没必要为「只改执行口径」重跑一遍。
本探针直接读 panel parquet 的少量列 + 既有 scores.parquet，复刻 engine_gate 的
run_backtest 调用（同 top_n / freq / capital / amount_q / buffer_ratio /
no_trade_band / min_am20_yuan / max_participation），逐臂出：
  名数 / 拒单数 / 年化 / 超额年化 / 夏普 / 超额夏普 / 分辨率 z

用法：
  python scripts/probe_gate_matrix.py --scores <run>/scores.parquet \
      [--nav-ref <run>/nav.parquet] [--arms default,cap1m,sell_down,reject_fb,...]

口径守卫：
  - panel 列只用 open/high/low/close/amount/turnover_rate（引擎只用这些）
  - am20/turn20 现算，公式与 core.panel_schema.alpha_panel_to_engine_frame 逐字一致
    （groupby code, rolling(20, min_periods=5)）
  - --nav-ref 给了就打印与真实训练 run 的 nav 最大偏差（应 < 1e-6），否则不许下结论
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

def _repo_root() -> Path:
    """脚本可在 scripts/ 或 artifacts/_tmp/ 下运行，向上找 AGENTS.md 定根。"""
    for p in Path(__file__).resolve().parents:
        if (p / "AGENTS.md").is_file():
            return p
    return Path(__file__).resolve().parents[1]


ROOT = _repo_root()
PANEL = ROOT / "artifacts" / "panel" / "cache" / "panel_v11_3b8f4f0b71f66c4a_all.parquet"
PANEL_START = "2021-04-25"
PANEL_END = "2024-12-31"
VAL_START = "2024-07-01"
VAL_END = "2024-12-31"

# is_st 必须一起读：缺陷 ED（§70.44）之前本探针不带它，引擎只能退回 CNE
# trading_status（当前环境恒失败）⇒ ST 按板块 10% 判涨跌停，与生产口径不一致。
COLS = ["datetime", "instrument", "open", "high", "low", "close", "amount",
        "turnover_rate", "is_st"]

# 臂定义：只写与默认口径不同的键
BASE = dict(
    capital=100000.0,
    top_n=10,
    freq="daily",
    amount_q=0.0,
    buffer_ratio=0.5,
    no_trade_band=0.15,
    max_participation=0.1,
    min_am20_yuan=5_000_000.0,
    sell_down_to_target=False,
    reject_fallback=False,
    position_scale=1.0,
)

ARMS: dict[str, dict] = {
    # 复刻臂 A（真实训练 run 的口径）→ 用来验本探针与训练链路逐位一致
    "default": {},
    # 复刻臂 C（只改资本）
    "cap1m": {"capital": 1_000_000.0},
    # 诊断：现金复用 → 名单是否真的能填满
    "sell_down": {"sell_down_to_target": True},
    "reject_fb": {"reject_fallback": True},
    "sell_down+reject_fb": {"sell_down_to_target": True, "reject_fallback": True},
    # 名数臂（资本同步放大，避免「预算过小」混入）
    "n5_cap1m": {"top_n": 5, "capital": 1_000_000.0},
    "n20_cap1m": {"top_n": 20, "capital": 1_000_000.0},
    "n20_sell_down+fb": {"top_n": 20, "capital": 1_000_000.0,
                         "sell_down_to_target": True, "reject_fallback": True},
    # 分离资本与现金复用两个变量（追问：n20 的改善是资本还是执行？）
    "cap1m+sell_down": {"capital": 1_000_000.0, "sell_down_to_target": True},
    "n20_cap100k": {"top_n": 20, "capital": 100_000.0},
    "n20_cap100k+fb": {"top_n": 20, "capital": 100_000.0,
                       "sell_down_to_target": True, "reject_fallback": True},
}


def load_engine_frame() -> pd.DataFrame:
    tbl = pq.read_table(PANEL, columns=COLS)
    df = tbl.to_pandas()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df[(df["datetime"] >= PANEL_START) & (df["datetime"] <= PANEL_END)]
    df["instrument"] = df["instrument"].astype(str)
    out = pd.DataFrame({
        "date": df["datetime"].to_numpy(),
        "code": df["instrument"].to_numpy(),
        "open": pd.to_numeric(df["open"], errors="coerce").to_numpy(),
        "high": pd.to_numeric(df["high"], errors="coerce").to_numpy(),
        "low": pd.to_numeric(df["low"], errors="coerce").to_numpy(),
        "close": pd.to_numeric(df["close"], errors="coerce").to_numpy(),
        "turnover": (pd.to_numeric(df["turnover_rate"], errors="coerce") / 100.0).to_numpy(),
        "amount": pd.to_numeric(df["amount"], errors="coerce").to_numpy(),
    })
    # am20/turn20 必须在「同 code 按日期升序」的行序上滚动（缺陷 JT）：
    # 本函数此前先滚动、后（第 106 行）才按 date 排序，与 core/panel_schema
    # 的修正同源——口径一致的前提不只是公式一致，行序也必须一致。
    # is_st 必须在重排**之前**并进 out：重排后再按下标贴 numpy 数组会错位。
    out["is_st"] = pd.to_numeric(df["is_st"], errors="coerce").to_numpy()
    out = out.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    g = out.groupby("code", sort=False)
    out["am20"] = g["amount"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    out["turn20"] = g["turnover"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    out = out.sort_values(["date", "code"], kind="stable").reset_index(drop=True)
    return out


def load_scores(path: Path) -> pd.DataFrame:
    """scores.parquet 的 code 是 6 位纯数字；引擎面板的 instrument 是 000001.SZ。
    这里统一到面板口径（6 位 → instrument），否则 run_backtest 按代码筛不出数据。"""
    s = pd.read_parquet(path)
    s["date"] = pd.to_datetime(s["date"])
    s["code"] = s["code"].astype(str).str.zfill(6)
    wide = s.pivot_table(index="date", columns="code", values="score", aggfunc="last")
    return wide.sort_index()


def align_codes(wide: pd.DataFrame, frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    inst = frame["code"].astype(str)
    digits = inst.str.slice(0, 6)
    mapping = dict(zip(digits, inst))
    cols = {c: mapping[c] for c in wide.columns if c in mapping}
    out = wide[list(cols)].rename(columns=cols)
    return out, [str(c) for c in out.columns]


def metrics_of(res: dict) -> dict:
    # 门禁读的是 run_backtest 自带的 result["metrics"]（含 超额年化/超额夏普），
    # 不是 compute_metrics(nav) 的单序列版本 —— 后者没有超额两键。
    return res.get("metrics") or {}


def run_arm(frame: pd.DataFrame, wide: pd.DataFrame, cfg: dict) -> dict:
    from core.assets import get_execution_profile
    from core.engine import run_backtest

    scores = wide.copy()
    if cfg["min_am20_yuan"] > 0:
        am = frame.pivot_table(index="date", columns="code", values="am20", aggfunc="last")
        am = am.reindex(index=scores.index, columns=scores.columns)
        scores = scores.mask(am < cfg["min_am20_yuan"])
    codes = [str(c) for c in scores.columns]
    res = run_backtest(
        frame,
        codes=codes,
        factor="pred",
        ascending=False,
        start=VAL_START,
        end=VAL_END,
        capital=cfg["capital"],
        top_n=int(cfg["top_n"]),
        freq=cfg["freq"],
        warmup_days=25,
        external_scores=scores,
        slippage_bps=0.0,
        max_participation=cfg["max_participation"],
        selection_mode="top_n",
        selection_pct=0.001,
        buffer_ratio=cfg["buffer_ratio"],
        no_trade_band=cfg["no_trade_band"],
        amount_q=cfg["amount_q"],
        position_scale=cfg["position_scale"],
        sell_down_to_target=cfg["sell_down_to_target"],
        reject_fallback=cfg["reject_fallback"],
        execution_profile=get_execution_profile("stock"),
    )
    nav = np.asarray(res["nav"], dtype=float)
    bench = np.asarray(res["bench"], dtype=float)
    tr = res.get("trades")
    if isinstance(tr, pd.DataFrame):
        num_hold = pd.to_numeric(tr["num_hold"], errors="coerce").tolist() if "num_hold" in tr else []
        turn = pd.to_numeric(tr["turnover"], errors="coerce").tolist() if "turnover" in tr else []
    else:
        tr = tr or []
        num_hold = [t["num_hold"] for t in tr]
        turn = [t["turnover"] for t in tr]
    rej = res.get("rejections")
    rej = [] if rej is None else (rej.to_dict("records") if isinstance(rej, pd.DataFrame) else list(rej))
    reasons: dict[str, int] = {}
    for r in rej:
        k = str(r.get("reason"))[:24]
        reasons[k] = reasons.get(k, 0) + 1
    m = metrics_of(res)
    return {
        "nav": nav,
        "bench": bench,
        "metrics": m,
        "avg_num_hold": float(np.nanmean(num_hold)) if num_hold else 0.0,
        "n_rejections": len(rej),
        "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:3]),
        "turnover": float(np.nanmean(turn)) if turn else 0.0,
    }


def _num(v) -> float | None:
    """三态数值：缺键/``None``/非数值/非有限值 ⇒ ``None``，真 0 保留（纪律 307）。"""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def resolution(m: dict, nav, bench) -> dict:
    """超额读数 → ``{excess_annual, sigma_ann, se_excess, z, judged, z_usable, sigma_source}``。

    缺陷 NZ（§70.265）：修前**从不传** ``sigma_ann``，而 `resolution_stats` 退回
    ``annual_return / sharpe`` 的混合口径（几何年化 ÷ 算术夏普，§70.57 / 缺陷 EH
    实测差 3.29~158 倍且随臂摆动）⇒ 本脚本印出的 z 列既不能跨臂比、也不能判读。
    现在 σ 一律由 ``excess_sigma_ann(nav, bench)`` 从被检验的超额序列现算；
    真算不出来时如实标 ``derived``，``judged`` 由模块侧收回（不给判读权）。
    """
    from alphaagent.factor.stacking.resolution import excess_sigma_ann, resolution_stats

    keys = ("excess_annual", "sigma_ann", "se_excess", "z", "judged", "z_usable", "sigma_source")
    empty = dict.fromkeys(keys)
    empty["judged"] = empty["z_usable"] = False
    ann, sr = _num(m.get("年化收益")), _num(m.get("夏普"))
    ex = _num(m.get("超额年化"))
    if ann is None or sr is None:
        # 读数缺项不许用 0 顶替：给不出 σ 就只回记录量
        return {**empty, "excess_annual": ex}
    sigma = excess_sigma_ann(nav, bench)
    st = resolution_stats(
        annual_return=ann,
        sharpe=sr,
        n_days=float(len(nav)),
        excess_annual=ex,
        sigma_ann=sigma,
    )
    return {**empty, **{k: st.get(k) for k in keys}}


def fmt_pct(v) -> str:
    return "   -    " if v is None or not np.isfinite(v) else f"{v*100:+7.2f}%"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--nav-ref", default=None)
    ap.add_argument("--arms", default="default")
    args = ap.parse_args()

    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arm_names if a not in ARMS]
    if unknown:
        print(f"[abort] 未知臂 {unknown}；可用：{sorted(ARMS)}")
        return 2

    print(f"读 panel（{len(COLS)} 列）…", flush=True)
    frame = load_engine_frame()
    print(f"panel rows={len(frame):,}  codes={frame['code'].nunique()}  "
          f"{frame['date'].min().date()}~{frame['date'].max().date()}", flush=True)
    wide = load_scores(Path(args.scores))
    wide, codes_all = align_codes(wide, frame)
    print(f"scores: {wide.shape[0]} 天 × {wide.shape[1]} 只  "
          f"{wide.index.min().date()}~{wide.index.max().date()}"
          f"（已对齐面板 instrument）", flush=True)

    ref = None
    if args.nav_ref:
        ref = pd.read_parquet(args.nav_ref).sort_values("date")

    rows = []
    for name in arm_names:
        cfg = {**BASE, **ARMS[name]}
        out = run_arm(frame, wide, cfg)
        if ref is not None and name == arm_names[0]:
            rn = ref["nav"].to_numpy(dtype=float)
            n = min(len(rn), len(out["nav"]))
            dev = float(np.nanmax(np.abs(out["nav"][:n] - rn[:n])))
            print(f"[guard] 与 --nav-ref 的 nav 最大偏差 = {dev:.2e}（应 <1e-6）")
        ex_ann = out["metrics"].get("超额年化")
        st = resolution(out["metrics"], out["nav"], out["bench"])
        rows.append({
            "arm": name,
            "capital": cfg["capital"],
            "top_n": cfg["top_n"],
            "sell_down": cfg["sell_down_to_target"],
            "reject_fb": cfg["reject_fallback"],
            "名数": out["avg_num_hold"],
            "换手": out["turnover"],
            "拒单": out["n_rejections"],
            "主要拒因": json.dumps(out["reasons"], ensure_ascii=False),
            "年化": out["metrics"].get("年化收益"),
            "超额": ex_ann,
            "夏普": out["metrics"].get("夏普"),
            "超额夏普": out["metrics"].get("超额夏普"),
            "σ(超额)": st["sigma_ann"],
            "σ来源": st["sigma_source"],
            "SE(超额)": st["se_excess"],
            "z": st["z"],
            "可判读": st["judged"],
            "回撤": out["metrics"].get("最大回撤"),
        })
        print(f"  done {name}", flush=True)

    hdr = ("arm", "capital", "top_n", "名数", "拒单", "年化", "超额", "夏普",
           "超额夏普", "σ(超额)", "SE(超额)", "z", "可判读", "回撤")
    lines = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["arm"], f"{r['capital']:,.0f}", str(r["top_n"]),
            f"{r['名数']:.2f}", str(r["拒单"]),
            fmt_pct(r["年化"]).strip(), fmt_pct(r["超额"]).strip(),
            "-" if r["夏普"] is None else f"{r['夏普']:.2f}",
            "-" if r["超额夏普"] is None else f"{r['超额夏普']:.3f}",
            fmt_pct(r["σ(超额)"]).strip(),
            fmt_pct(r["SE(超额)"]).strip(),
            "-" if r["z"] is None else f"{r['z']:+.2f}",
            "是" if r["可判读"] else "否",
            fmt_pct(r["回撤"]).strip(),
        ]) + " |")
    print("\n".join(lines))
    derived = [r["arm"] for r in rows if r["σ来源"] != "excess_series"]
    if derived:
        print(f"\n[告警] 这些臂的 σ 不是从超额净值序列算出来的（z 只能记录，不可判读）：{derived}")
    print("\n拒因明细：")
    for r in rows:
        print(f"  {r['arm']:20s} 换手={r['换手']:.3f}  {r['主要拒因']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
