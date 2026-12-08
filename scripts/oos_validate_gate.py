"""样本外验证：in-sample 的尺子能不能预测 2025-2026 的真实超额。

背景（docs/alphaagent_effect_diagnosis_20261203.md 第十四~十六章）：
  - 全部结论建立在 val=2023-01-01~2024-12-31 这一段真值上；
  - §14.4 的 `k20>=0 且 dd>=-0.45` 双门给出 in-sample 超额中位 +13.15%，
    但 `dd` 与「超额」出自同一次回测（内生），必须做样本外检验；
  - `k20` 来自 `quantile_portfolio` 的 tradable 子路径，与 engine_gate 不同代码路径，
    理论上可外推，同样需要验证。

本脚本把两段真值配对，回答三个问题：
  Q1 in-sample 的 `max_drawdown` 能预测 oos 的超额吗？
  Q2 in-sample 的 `k20` 能预测 oos 的超额吗？
  Q3 双门（k20>=0 且 dd>=-0.45）选出的子集，在 oos 上是否仍然优于全池？

用法：
  python scripts/oos_validate_gate.py \
      --in-sample _engine_gate_full152_aq0.json \
      --oos _engine_gate_full152_oos.json \
      --out-md _oos_validate_table.md
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alphaagent.core.stats import percentile  # noqa: E402

REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"


# ---------------------------------------------------------------- stats helpers

def _rank(xs: list[float]) -> list[float]:
    """平均秩（处理 ties）。"""
    idx = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and xs[idx[j + 1]] == xs[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[idx[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """秩相关 + t 近似 p 值（双尾）。"""
    n = len(xs)
    if n < 4:
        return float("nan"), float("nan")
    rx, ry = _rank(xs), _rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return float("nan"), float("nan")
    rho = num / (dx * dy)
    if abs(rho) >= 1.0:
        return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho * rho))
    # 双尾 p，用正态近似（n 大时足够）
    p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / math.sqrt(2.0))))
    return rho, p


def auc_score(pos: list[float], neg: list[float]) -> float:
    """AUC = P(随机正样本 > 随机负样本)，ties 记 0.5。"""
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for a in pos:
        for b in neg:
            if a > b:
                wins += 1.0
            elif a == b:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def load_train_ic() -> dict[str, float]:
    """从 registry 取 metrics.train_ic（当前 IC 硬门的依据）。"""
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    cands = reg
    for wrapper in ("candidates", "items", "factors"):
        if isinstance(reg.get(wrapper), (dict, list)):
            cands = reg[wrapper]
            break
    if isinstance(cands, list):
        cands = {(c.get("uid") or c.get("factor")): c for c in cands}
    out: dict[str, float] = {}
    for uid, c in cands.items():
        m = c.get("metrics")
        if isinstance(m, str):
            try:
                m = json.loads(m)
            except Exception:  # noqa: BLE001
                continue
        if not isinstance(m, dict):
            continue
        v = m.get("train_ic")
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[str(uid)] = float(v)
    return out


def median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ---------------------------------------------------------------- data loading

def load_rows(path: Path) -> dict[str, dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["factor"]: r for r in (d.get("rows") or []) if r.get("ok")}


def load_k20() -> dict[str, float]:
    """从 registry 取 tradable_depth_excess.k20。

    注意：`mining_candidate_registry.json` 的顶层直接就是 `{uid: {...}}`，
    没有 `candidates` 包裹层（与 `FactorZoo` 的 index 结构不同）。
    """
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    # 兼容两种结构：顶层直挂 uid，或包在 candidates/items 里
    cands = reg
    for wrapper in ("candidates", "items", "factors"):
        if isinstance(reg.get(wrapper), (dict, list)):
            cands = reg[wrapper]
            break
    if isinstance(cands, list):
        cands = {(c.get("uid") or c.get("factor")): c for c in cands}
    out: dict[str, float] = {}
    for uid, c in cands.items():
        m = c.get("metrics")
        if isinstance(m, str):
            try:
                m = json.loads(m)
            except Exception:  # noqa: BLE001
                continue
        if not isinstance(m, dict):
            continue
        qp = m.get("quantile_portfolio") or {}
        if isinstance(qp, str):
            try:
                qp = json.loads(qp)
            except Exception:  # noqa: BLE001
                continue
        tde = (qp or {}).get("tradable_depth_excess") or {}
        if isinstance(tde, str):
            try:
                tde = json.loads(tde)
            except Exception:  # noqa: BLE001
                continue
        v = (tde or {}).get("k20")
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[str(uid)] = float(v)
    return out


# ---------------------------------------------------------------- reporting

def bucket_table(rows: list[dict], key: str, edges: list[float],
                 title: str) -> list[str]:
    """按 key 分档，统计 oos 表现。edges 为升序左闭右开下界。"""
    lines = [f"**{title}**", "",
             "| 分档 | n | OOS 超额中位 | OOS 正比例 | OOS 回撤中位 |",
             "|---|---|---|---|---|"]
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else float("inf")
        grp = [r for r in rows if lo <= r[key] < hi]
        if not grp:
            lines.append(f"| [{lo:+.2f}, {hi if hi != float('inf') else '∞'}) | 0 | — | — | — |")
            continue
        ex = [r["oos_excess"] for r in grp]
        dd = [r["oos_dd"] for r in grp if r.get("oos_dd") is not None]
        hi_s = f"{hi:+.2f}" if hi != float("inf") else "∞"
        lines.append(
            f"| [{lo:+.2f}, {hi_s}) | {len(grp)} | {median(ex):+.2%} | "
            f"{100.0 * sum(1 for v in ex if v > 0) / len(ex):.0f}% | "
            f"{median(dd):+.1%} |" if dd else
            f"| [{lo:+.2f}, {hi_s}) | {len(grp)} | {median(ex):+.2%} | "
            f"{100.0 * sum(1 for v in ex if v > 0) / len(ex):.0f}% | — |"
        )
    lines.append("")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-sample", default="_engine_gate_full152_aq0.json")
    ap.add_argument("--oos", default="_engine_gate_full152_oos.json")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    is_rows = load_rows(ROOT / args.in_sample)
    oos_rows = load_rows(ROOT / args.oos)
    k20 = load_k20()
    train_ic = load_train_ic()

    common = sorted(set(is_rows) & set(oos_rows))
    print(f"in-sample {len(is_rows)} / oos {len(oos_rows)} / 配对 {len(common)}")

    rows: list[dict] = []
    for uid in common:
        a, b = is_rows[uid], oos_rows[uid]
        ex_a, ex_b = a.get("excess_annual"), b.get("excess_annual")
        dd_a, dd_b = a.get("max_drawdown"), b.get("max_drawdown")
        if ex_a is None or ex_b is None:
            continue
        rows.append({
            "factor": uid,
            "is_excess": float(ex_a),
            "oos_excess": float(ex_b),
            "is_dd": float(dd_a) if dd_a is not None else float("nan"),
            "oos_dd": float(dd_b) if dd_b is not None else None,
            "k20": k20.get(uid, float("nan")),
            "train_ic": train_ic.get(uid, float("nan")),
            "is_avg_names": a.get("avg_names"),
            "oos_avg_names": b.get("avg_names"),
        })
    print(f"有效配对 {len(rows)}")
    n_k20 = sum(1 for r in rows if math.isfinite(r["k20"]))
    print(f"其中有 k20 的 {n_k20}")

    L: list[str] = []
    L.append("# 样本外验证：in-sample 尺子 vs 2025-2026 真实超额")
    L.append("")
    L.append(f"- in-sample: `{args.in_sample}`（val 2023-01-01~2024-12-31）")
    L.append(f"- out-of-sample: `{args.oos}`（val 2025-01-01~2026-11-30）")
    L.append(f"- 有效配对 **n = {len(rows)}**")
    L.append("")

    # ---- 总体对比
    is_ex = [r["is_excess"] for r in rows]
    oos_ex = [r["oos_excess"] for r in rows]
    L += ["## 1. 两段样本的总体水位", "",
          "| 指标 | in-sample 2023-2024 | out-of-sample 2025-2026 |",
          "|---|---|---|",
          f"| 超额中位 | {median(is_ex):+.2%} | {median(oos_ex):+.2%} |",
          f"| 超额均值 | {sum(is_ex)/len(is_ex):+.2%} | {sum(oos_ex)/len(oos_ex):+.2%} |",
          f"| 正超额比例 | {100.0*sum(1 for v in is_ex if v>0)/len(is_ex):.0f}% | "
          f"{100.0*sum(1 for v in oos_ex if v>0)/len(oos_ex):.0f}% |", ""]

    rho_ii, p_ii = spearman(is_ex, oos_ex)
    L += ["## 2. Q1：in-sample 超额能预测 oos 超额吗？（直接续存性）", "",
          f"- Spearman(in_excess, oos_excess) = **{rho_ii:+.4f}**，p = **{p_ii:.4e}**，n = {len(rows)}", ""]

    # ---- dd 预测力
    dd_ok = [r for r in rows if math.isfinite(r["is_dd"])]
    if dd_ok:
        rho_dd, p_dd = spearman([r["is_dd"] for r in dd_ok], [r["oos_excess"] for r in dd_ok])
        pos = [r["is_dd"] for r in dd_ok if r["oos_excess"] > 0]
        neg = [r["is_dd"] for r in dd_ok if r["oos_excess"] <= 0]
        L += ["## 3. Q2：in-sample `max_drawdown` 作为尺子的样本外表现", "",
              f"- Spearman(is_dd, oos_excess) = **{rho_dd:+.4f}**，p = **{p_dd:.4e}**，n = {len(dd_ok)}",
              f"- AUC(is_dd 预测 oos 超额符号) = **{auc_score(pos, neg):.4f}**",
              f"  （对比 §14.2 的 in-sample AUC 0.864）", ""]
        L += bucket_table(dd_ok, "is_dd", [-1.0, -0.60, -0.50, -0.45, -0.40, -0.30, 0.01],
                          "按 in-sample 回撤分档看 OOS 表现")

    # ---- k20 预测力
    k_ok = [r for r in rows if math.isfinite(r["k20"])]
    if k_ok:
        rho_k, p_k = spearman([r["k20"] for r in k_ok], [r["oos_excess"] for r in k_ok])
        pos = [r["k20"] for r in k_ok if r["oos_excess"] > 0]
        neg = [r["k20"] for r in k_ok if r["oos_excess"] <= 0]
        L += ["## 4. Q3：in-sample `k20`（depth 曲线）作为尺子的样本外表现", "",
              f"- Spearman(k20, oos_excess) = **{rho_k:+.4f}**，p = **{p_k:.4e}**，n = {len(k_ok)}",
              f"- AUC(k20 预测 oos 超额符号) = **{auc_score(pos, neg):.4f}**",
              f"  （对比 §14.2 的 in-sample AUC 0.689）", ""]
        L += bucket_table(k_ok, "k20", [-1.0, -0.10, -0.05, 0.0, 0.05, 0.10, 1.0],
                          "按 in-sample k20 分档看 OOS 表现")

    # ---- train_ic 对照组
    ic_ok = [r for r in rows if math.isfinite(r["train_ic"])]
    if ic_ok:
        rho_i, p_i = spearman([abs(r["train_ic"]) for r in ic_ok],
                              [r["oos_excess"] for r in ic_ok])
        pos = [abs(r["train_ic"]) for r in ic_ok if r["oos_excess"] > 0]
        neg = [abs(r["train_ic"]) for r in ic_ok if r["oos_excess"] <= 0]
        L += ["## 4b. 对照组：`|train_ic|`（当前 IC 硬门的依据）的样本外表现", "",
              f"- Spearman(|train_ic|, oos_excess) = **{rho_i:+.4f}**，p = **{p_i:.4e}**，n = {len(ic_ok)}",
              f"- AUC(|train_ic| 预测 oos 超额符号) = **{auc_score(pos, neg):.4f}**",
              f"  （对比 §14.2 的 in-sample AUC 0.542）", ""]
        # Q75 切点用统一分位（缺陷 LJ / 纪律 219）：修前是 `q[int(0.75 * (len(q) - 1))]`，
        # 与同段里 `median(...)` 不是同一个估计量（n 小时单个元素顶一个分位）。
        q = sorted(abs(r["train_ic"]) for r in ic_ok)
        q75 = percentile(q, 75)
        hi = [r["oos_excess"] for r in ic_ok if abs(r["train_ic"]) >= q75]
        lo = [r["oos_excess"] for r in ic_ok if abs(r["train_ic"]) < q75]
        L += [f"- |train_ic| >= Q75({q75:.4f}) 的 {len(hi)} 个：OOS 超额中位 **{median(hi):+.2%}**，"
              f"正比例 {100.0*sum(1 for v in hi if v>0)/len(hi):.0f}%",
              f"- 其余 {len(lo)} 个：OOS 超额中位 **{median(lo):+.2%}**，"
              f"正比例 {100.0*sum(1 for v in lo if v>0)/len(lo):.0f}%", ""]

    # ---- 双门验证
    L += ["## 5. 双门（k20>=0 且 is_dd>=-0.45）在 OOS 上守不守得住", ""]
    pool = [r for r in rows if math.isfinite(r["k20"]) and math.isfinite(r["is_dd"])]
    if pool:
        def stat(sel: list[dict], name: str) -> str:
            if not sel:
                return f"| {name} | 0 | — | — | — |"
            ex = [r["oos_excess"] for r in sel]
            dd = [r["oos_dd"] for r in sel if r["oos_dd"] is not None]
            return (f"| {name} | {len(sel)} | {median(ex):+.2%} | "
                    f"{100.0*sum(1 for v in ex if v>0)/len(ex):.0f}% | "
                    f"{median(dd):+.1%} |")
        L += ["| 口径 | n | OOS 超额中位 | OOS 正比例 | OOS 回撤中位 |", "|---|---|---|---|---|"]
        L.append(stat(pool, "全池（有 k20 且有 dd）"))
        L.append(stat([r for r in pool if r["k20"] >= 0], "k20 >= 0"))
        L.append(stat([r for r in pool if r["is_dd"] >= -0.45], "is_dd >= -0.45"))
        L.append(stat([r for r in pool if r["k20"] >= 0 and r["is_dd"] >= -0.45],
                      "**k20>=0 且 is_dd>=-0.45**"))
        L.append(stat([r for r in pool if r["k20"] < 0 and r["is_dd"] < -0.45],
                      "（反向对照组）k20<0 且 is_dd<-0.45"))
        L.append("")
        # in-sample 对应数字
        def stat_is(sel: list[dict], name: str) -> str:
            if not sel:
                return f"| {name} | 0 | — | — |"
            ex = [r["is_excess"] for r in sel]
            return f"| {name} | {len(sel)} | {median(ex):+.2%} | {100.0*sum(1 for v in ex if v>0)/len(ex):.0f}% |"
        L += ["同口径的 in-sample 对照（用于看衰减）：", "",
              "| 口径 | n | IS 超额中位 | IS 正比例 |", "|---|---|---|---|"]
        L.append(stat_is(pool, "全池"))
        L.append(stat_is([r for r in pool if r["k20"] >= 0], "k20 >= 0"))
        L.append(stat_is([r for r in pool if r["is_dd"] >= -0.45], "is_dd >= -0.45"))
        L.append(stat_is([r for r in pool if r["k20"] >= 0 and r["is_dd"] >= -0.45],
                         "**k20>=0 且 is_dd>=-0.45**"))
        L.append("")

    # ---- 持仓数
    an = [r["oos_avg_names"] for r in rows if r.get("oos_avg_names") is not None]
    if an:
        L += ["## 6. OOS 的持仓数（缺陷 T 是否复现）", "",
              f"- avg_names 中位 **{median(an):.2f}**，min {min(an):.2f}，max {max(an):.2f}，n = {len(an)}", ""]

    text = "\n".join(L)
    print()
    print(text)
    if args.out_md:
        (ROOT / args.out_md).write_text(text, encoding="utf-8")
        print(f"\n>> 已写入 {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
