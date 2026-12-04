"""全量因子体检指标 → engine_gate 超额的预测力扫描。

registry 里 152 个候选各带 234 个 metrics 叶子键，但 §17 的 AUC 分析只用了 7 个。
本脚本把全部数值型指标扫一遍，回答：**哪个「挖掘时就能算出来」的指标，真能预测
样本外超额？**

分档纪律（这是本脚本的核心，不是附加说明）：

- **P 档 Prior**：train 段（2020-2022）或因子静态属性。挖掘当时可得，
  与 engine_gate 的 val 窗口无重叠 ⇒ **只有这一档可以用来设门槛。**
- **S 档 Same-window**：val 段（2023-2024）指标。与 engine_gate 超额**同段同期**，
  用它「预测」val 超额是同义反复，只能做诊断。
- **X 档 禁用**：test 段（2025+）指标。含未来信息，严禁进入门槛。

用法：
    python scripts/factor_health_auc_scan.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"
IS_FILE = ROOT / "_engine_gate_full152_aq0.json"
OOS_FILE = ROOT / "_engine_gate_full152_oos.json"

# ── 分档规则：按前缀判定。顺序即优先级 ────────────────────────────────
X_PREFIXES = (
    "test_",                              # 2025+ IC
    "portfolio_by_segment.test.",         # 2025+ 分组回测
)
# engine_gate.* 是 engine_gate 自己的输出回写，用它预测自己 = 纯同义反复
TAUTOLOGY_PREFIXES = ("engine_gate.",)
S_PREFIXES = (
    "val_",                               # val 段 IC
    "portfolio_by_segment.val.",
)

MIN_COVERAGE = 100   # 至少 100 个候选有这个键，才值得看


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort(kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(1, len(a) + 1, dtype=float)
    # 处理并列
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(cnt), dtype=float)
    np.add.at(sums, inv, r)
    return (sums / cnt)[inv]


def auc_score(scores: list[float], labels: list[bool]) -> float:
    """Mann-Whitney AUC。0.5 = 无信息。"""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    m = np.isfinite(s)
    s, y = s[m], y[m]
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rank(s)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(x: list[float], y: list[float]) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 8:
        return float("nan"), float("nan")
    ra, rb = _rank(a), _rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan"), float("nan")
    rho = float(np.corrcoef(ra, rb)[0, 1])
    # Fisher z 近似（大样本 p 值，仅作筛选参考）
    z = 0.5 * math.log((1 + rho) / (1 - rho)) if abs(rho) < 0.9999 else 0.0
    se = 1.0 / math.sqrt(n - 3) if n > 3 else float("inf")
    p = math.erfc(abs(z / se) / math.sqrt(2)) if se else float("nan")
    return rho, p


def flatten(obj, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        v = float(obj)
        if math.isfinite(v):
            out[prefix] = v
    return out


def tier(key: str) -> str:
    if key.startswith(TAUTOLOGY_PREFIXES):
        return "T"          # 同义反复，剔除
    if key.startswith(X_PREFIXES):
        return "X"          # 未来信息，禁用
    if key.startswith(S_PREFIXES):
        return "S"          # 同窗口，仅诊断
    return "P"              # 真先验，可用于门槛


def main() -> int:
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    is_rows = {r["factor"]: r for r in json.loads(IS_FILE.read_text(encoding="utf-8"))["rows"]
               if r.get("ok")}
    oos_rows = {r["factor"]: r for r in json.loads(OOS_FILE.read_text(encoding="utf-8"))["rows"]
                if r.get("ok")}

    # 配对：同时有 IS 与 OOS 超额的因子
    uids = [u for u in is_rows if u in oos_rows]
    print(f"配对因子 {len(uids)} 个（IS + OOS 均有超额）")

    y_is = [float(is_rows[u]["excess_annual"]) > 0 for u in uids]
    y_oos = [float(oos_rows[u]["excess_annual"]) > 0 for u in uids]
    print(f"IS 正超额 {sum(y_is)}/{len(uids)}，OOS 正超额 {sum(y_oos)}/{len(uids)}\n")

    # 收集所有指标
    all_metrics: dict[str, dict[str, float]] = {}
    for u in uids:
        rec = reg.get(u) or {}
        all_metrics[u] = flatten(rec.get("metrics") or {})

    keys = sorted({k for d in all_metrics.values() for k in d})
    cov = {k: sum(1 for u in uids if k in all_metrics[u]) for k in keys}

    results = []
    for k in keys:
        if cov[k] < MIN_COVERAGE:
            continue
        t = tier(k)
        if t == "T":
            continue
        vals = [all_metrics[u].get(k, float("nan")) for u in uids]
        if sum(1 for v in vals if np.isfinite(v)) < MIN_COVERAGE:
            continue
        ex_is = [fs["excess_annual"] for fs in (is_rows[u] for u in uids)]
        ex_oos = [fs["excess_annual"] for fs in (oos_rows[u] for u in uids)]
        results.append({
            "key": k,
            "tier": t,
            "cov": cov[k],
            "auc_is": auc_score(vals, y_is),
            "auc_oos": auc_score(vals, y_oos),
            "rho_is": spearman(vals, ex_is)[0],
            "rho_oos": spearman(vals, ex_oos)[0],
            "p_oos": spearman(vals, ex_oos)[1],
        })

    def show(rows: list[dict], title: str) -> None:
        print("=" * 104)
        print(title)
        print("=" * 104)
        if not rows:
            print("  （无）\n")
            return
        print(f"{'指标':<52}{'档':>3}{'覆盖':>6}{'IS AUC':>9}{'OOS AUC':>10}"
              f"{'ρ_OOS':>9}{'p':>9}")
        print("-" * 104)
        for r in rows:
            print(f"{r['key']:<52}{r['tier']:>3}{r['cov']:>6}"
                  f"{r['auc_is']:>9.3f}{r['auc_oos']:>10.3f}"
                  f"{r['rho_oos']:>+9.3f}{r['p_oos']:>9.4f}")
        print()

    # 一、P 档：按 OOS AUC 排序（这是唯一能用来设门槛的一档）
    p_rows = sorted([r for r in results if r["tier"] == "P" and np.isfinite(r["auc_oos"])],
                    key=lambda r: -r["auc_oos"])
    show(p_rows, "一、P 档（train 段 / 静态属性，真先验）按 OOS AUC 降序 —— 可用于设门槛")

    print("=" * 104)
    print("二、P 档里 IS 与 OOS 双高（IS AUC ≥ 0.55 且 OOS AUC ≥ 0.60）")
    print("=" * 104)
    dual = [r for r in p_rows if r["auc_is"] >= 0.55 and r["auc_oos"] >= 0.60]
    if not dual:
        print("  （无）")
    for r in dual:
        print(f"  {r['key']:<52} IS {r['auc_is']:.3f}  OOS {r['auc_oos']:.3f}  "
              f"ρ_OOS {r['rho_oos']:+.3f}  p={r['p_oos']:.4f}")
    print()

    # 三、反向陷阱：IS 高 OOS 崩
    print("=" * 104)
    print("三、反向陷阱（IS AUC ≥ 0.65 但 OOS AUC < 0.55）—— 用它们设门槛会倒选")
    print("=" * 104)
    trap = sorted([r for r in results
                   if np.isfinite(r["auc_is"]) and np.isfinite(r["auc_oos"])
                   and r["auc_is"] >= 0.65 and r["auc_oos"] < 0.55],
                  key=lambda r: -(r["auc_is"] - r["auc_oos"]))
    if not trap:
        print("  （无）")
    for r in trap:
        print(f"  [{r['tier']}] {r['key']:<50} IS {r['auc_is']:.3f} → OOS {r['auc_oos']:.3f}"
              f"  （掉 {r['auc_is']-r['auc_oos']:+.3f}）")
    print()

    # 四、S 档：同窗口参照
    s_rows = sorted([r for r in results if r["tier"] == "S" and np.isfinite(r["auc_is"])],
                    key=lambda r: -r["auc_is"])
    show(s_rows[:20], "四、S 档（val 段，与 engine_gate 同窗口）IS AUC 前 20 —— 只做诊断，不可入门槛")

    out = ROOT / "_factor_health_auc.json"
    out.write_text(json.dumps({"n_paired": len(uids), "results": results},
                              ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"完整结果 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
