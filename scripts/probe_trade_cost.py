"""交易成本台账 + 换手溯源：把「超额」拆成「毛贡献 + 成本拖累」两截。

为什么需要它
------------
本项目**没有独立成本核算层**：成本塞在成交价里（`core/execution.py` 买入价
`×(1+slippage)`、`cash -= amount + fee`），于是
①扫滑点会改成交路径（成本与选股耦合）；
②从净值上读不出「亏的是本事还是成本」。
成熟框架（qlib 的 cost model、bt 的 commission、zipline 的 slippage+commission）
都把成本单列。这里不重构引擎，只用 `trades_detail` 的 `fee` 做**事后分账**，
并用「零成本重跑」交叉验证：

    净超额 = 有成本臂的超额
    毛超额 = buy_cost=sell_cost=0 臂的超额（同 scores、同执行路径）
    成本拖累 = 净 − 毛

附带**换手溯源**：调仓日数、被 band 跳过天数、日均换名数、单边换手分布、
持仓集合日间重合度，用来判断换手是「名单在换」还是「整手取整噪声」。

实测（arm default / 2024-07-01~12-31 / 资本 10 万 / top_n=10；成本是**模型特定**的，
报读数必须带模型名，见 docs §70.46）
--------------------------------------------------------------------------
  主力模型 20260914_123346（面板 3b8f4f0b71f66c4a）：
    成交 651 笔、单边成交额 62.82×/年、费用 5,848.77 元 = 资本 5.85%（跨度 0.512 年）
    ⇒ 年化成本 **11.42%**；净年化 +99.35% vs 毛 +105.64%；净超额 +16.07% vs 毛 +19.73%
  阴性对照 ab_freq_A_daily（同一探针、同一窗口）：
    成交 487 笔、46×/年、费用 4,282 元 = 4.28% ⇒ 年化成本 8.36%
    净年化 +52.42% vs 毛 +58.27%；净超额 −10.29% vs 毛 −6.85%
  ⇒ 历史头条「成本 8.36%/年」属旧模型，主力模型是 **11.42%**，换手也高 36%。
  换手来源（两模型一致）：93.2% 的笔数金额 ≥ 单只目标的一半，持仓日间重合 81.5%
  （≈每天换 2 只），同日同标的买卖 0 组 ⇒ **换手是信号自身在换名，不是整手噪声**
  （加最小下单额能砍掉的费用 < 4%，此路不通）

用法
----
  $env:PYTHONPATH='D:\\Quant\\quant_ui'
  .venv\\Scripts\\python.exe scripts\\probe_trade_cost.py \
      --scores artifacts\\alphaagent\\stacking\\ab_freq_A_daily\\scores.parquet

  # 附带换手/成本网格（no_trade_band × max_swaps）
  ... --grid
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_gate_matrix as g  # noqa: E402

GRID = [
    ("band0.15（默认）", {}),
    ("band0.30", {"no_trade_band": 0.30}),
    ("band0.50", {"no_trade_band": 0.50}),
    ("band0.80", {"no_trade_band": 0.80}),
    ("swap2", {"max_swaps": 2}),
    ("swap1", {"max_swaps": 1}),
    ("band0.30+swap2", {"no_trade_band": 0.30, "max_swaps": 2}),
]


def run_verbose(frame: pd.DataFrame, wide: pd.DataFrame, cfg: dict,
                *, buy_cost: float | None = None,
                sell_cost: float | None = None) -> dict:
    """复刻 probe_gate_matrix.run_arm 的调用，但保留 trades_detail 并可覆盖费率。"""
    from core.assets import get_execution_profile
    from core.engine import run_backtest

    scores = wide.copy()
    if cfg["min_am20_yuan"] > 0:
        am = frame.pivot_table(index="date", columns="code", values="am20", aggfunc="last")
        am = am.reindex(index=scores.index, columns=scores.columns)
        scores = scores.mask(am < cfg["min_am20_yuan"])
    kwargs = dict(
        factor="pred", ascending=False, start=g.VAL_START, end=g.VAL_END,
        capital=cfg["capital"], top_n=int(cfg["top_n"]), freq=cfg["freq"],
        warmup_days=25, external_scores=scores, slippage_bps=0.0,
        max_participation=cfg["max_participation"], selection_mode="top_n",
        selection_pct=0.001, buffer_ratio=cfg["buffer_ratio"],
        no_trade_band=cfg["no_trade_band"], amount_q=cfg["amount_q"],
        max_swaps=int(cfg.get("max_swaps", 0) or 0),
        position_scale=cfg["position_scale"],
        sell_down_to_target=cfg["sell_down_to_target"],
        reject_fallback=cfg["reject_fallback"],
        execution_profile=get_execution_profile("stock"),
    )
    if buy_cost is not None:
        kwargs["buy_cost"] = float(buy_cost)
    if sell_cost is not None:
        kwargs["sell_cost"] = float(sell_cost)
    return run_backtest(frame, codes=[str(c) for c in scores.columns], **kwargs)


def ledger(res: dict, cap: float) -> dict:
    det = res.get("trades_detail")
    det = pd.DataFrame(list(det)) if not isinstance(det, pd.DataFrame) else det.copy()
    if "status" in det:
        det = det[det["status"].eq("filled")]
    buy = float(det.loc[det["side"] == "buy", "amount"].sum())
    sell = float(det.loc[det["side"] == "sell", "amount"].sum())
    fee = float(det["fee"].sum())
    traded = buy + sell
    return {"n": int(len(det)), "buy": buy, "sell": sell, "fee": fee,
            "traded": traded, "turn_x": traded / 2.0 / cap}


def avg_names(res: dict) -> float:
    tr = res.get("trades")
    tr = pd.DataFrame(list(tr)) if not isinstance(tr, pd.DataFrame) else tr
    if not len(tr) or "num_hold" not in tr:
        return float("nan")
    return float(pd.to_numeric(tr["num_hold"], errors="coerce").mean())


def pct(v) -> str:
    return "   -   " if v is None or not np.isfinite(v) else f"{v*100:+7.2f}%"


def report_decomposition(frame, scores, cfg) -> None:
    cap = float(cfg["capital"])
    net = run_verbose(frame, scores, cfg)
    gross = run_verbose(frame, scores, cfg, buy_cost=0.0, sell_cost=0.0)
    led = ledger(net, cap)
    n_days = len(np.asarray(net["nav"], dtype=float))
    span = n_days / 244.0

    print("\n## 成本台账（成交明细实物账）")
    print(f"成交 {led['n']} 笔  买入额 {led['buy']:,.0f}  卖出额 {led['sell']:,.0f}  "
          f"费用合计 {led['fee']:,.2f}")
    print(f"费用 ÷ 期初资本 = {led['fee']/cap:+.4%}  跨度 {span:.3f} 年 "
          f"⇒ 算术年化成本 ≈ {led['fee']/cap/span:.4%}")
    print(f"单边成交额 ÷ 期初资本 = {led['turn_x']:.2f} 次/窗口 "
          f"⇒ {led['turn_x']/span:.2f} 倍/年")

    print("\n## 毛/净分解")
    print("| 口径 | 年化 | 夏普 | 回撤 | 超额年化 | 超额夏普 |")
    print("|---|---|---|---|---|---|")
    for tag, m in (("净（含成本）", net["metrics"]), ("毛（零成本）", gross["metrics"])):
        sr = m.get("夏普")
        esr = m.get("超额夏普")
        print("| " + " | ".join([
            tag, pct(m.get("年化收益")).strip(),
            "-" if sr is None or not np.isfinite(sr) else f"{sr:+.3f}",
            pct(m.get("最大回撤")).strip(),
            pct(m.get("超额年化")).strip(),
            "-" if esr is None or not np.isfinite(esr) else f"{esr:+.3f}",
        ]) + " |")
    d_ex = (net["metrics"].get("超额年化") or 0.0) - (gross["metrics"].get("超额年化") or 0.0)
    print(f"\n成本拖累：超额年化 {d_ex:+.2%}")
    print("读法：毛超额 = 选股+执行的毛贡献；净−毛 = 成本贡献。两者之和才是实盘读数。")

    tr = net.get("trades")
    tr = pd.DataFrame(list(tr)) if not isinstance(tr, pd.DataFrame) else tr
    if len(tr):
        turn = pd.to_numeric(tr["turnover"], errors="coerce")
        nb = tr["bought"].fillna("").map(lambda s: len([x for x in str(s).split(",") if x]))
        ns = tr["sold"].fillna("").map(lambda s: len([x for x in str(s).split(",") if x]))
        zero = turn.le(1e-12)
        print("\n## 换手溯源")
        print(f"调仓日 {len(tr)}  不调（band 内跳过）{int(zero.sum())} 天（{zero.mean():.1%}）")
        print(f"日均换入 {nb.mean():.2f} 只 / 换出 {ns.mean():.2f} 只 / 持仓 {avg_names(net):.2f}")
        print(f"单边换手中位 {turn.median():.3f} 均值 {turn.mean():.3f} "
              f"p90 {turn.quantile(0.9):.3f}")
        ph = net.get("positions_history")
        if ph:
            sets = [set(d.keys()) for d in ph]
            ov = [len(a & b) / len(b) for a, b in zip(sets[:-1], sets[1:]) if b]
            if ov:
                ov = np.asarray(ov)
                print(f"持仓集合日间重合：均值 {ov.mean():.1%} 中位 {np.median(ov):.1%} "
                      f"p10 {np.quantile(ov, 0.1):.1%}")


def report_grid(frame, scores) -> None:
    rows = []
    for name, over in GRID:
        cfg = {**g.BASE, **over}
        print(f"臂 {name} …", flush=True)
        net = run_verbose(frame, scores, cfg)
        gross = run_verbose(frame, scores, cfg, buy_cost=0.0, sell_cost=0.0)
        cap = float(cfg["capital"])
        led = ledger(net, cap)
        n_days = len(np.asarray(net["nav"], dtype=float))
        span = n_days / 244.0
        mn, mg = net["metrics"], gross["metrics"]
        _, _, z = g.resolution(mn, n_days)
        rows.append((name, led["turn_x"], led["fee"], led["fee"] / cap / span,
                     mg.get("年化收益"), mn.get("年化收益"),
                     mg.get("超额年化"), mn.get("超额年化"), mn.get("超额夏普"),
                     z, avg_names(net)))
    hdr = ("臂", "换手/窗口", "费用", "费用年化", "毛年化", "净年化",
           "毛超额", "净超额", "净超额夏普", "z", "名数")
    print("\n| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for r in rows:
        print("| " + " | ".join([
            r[0], f"{r[1]:.2f}", f"{r[2]:,.0f}", pct(r[3]).strip(),
            pct(r[4]).strip(), pct(r[5]).strip(), pct(r[6]).strip(),
            pct(r[7]).strip(),
            "-" if r[8] is None or not np.isfinite(r[8]) else f"{r[8]:+.3f}",
            "-" if r[9] is None or not np.isfinite(r[9]) else f"{r[9]:+.2f}",
            f"{r[10]:.2f}",
        ]) + " |")
    print("\n读法：**毛超额基本不动、净超额变好**才是真降成本；"
          "毛超额同步变差说明省下的费用是用 alpha 换的。")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--arm", default="default")
    ap.add_argument("--grid", action="store_true", help="额外跑 no_trade_band × max_swaps 网格")
    args = ap.parse_args()

    print("读 panel …", flush=True)
    frame = g.load_engine_frame()
    scores = g.load_scores(Path(args.scores))
    scores, _ = g.align_codes(scores, frame)
    cfg = {**g.BASE, **g.ARMS[args.arm]}

    print(f"净值臂 {args.arm} …", flush=True)
    report_decomposition(frame, scores, cfg)
    if args.grid:
        report_grid(frame, scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
