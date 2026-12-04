"""A/B 分半检验：§19 的门槛链是真信号，还是在自己的验证集上拟合出来的？

设计
----
1. 构造 (factor, mean_rho, k20, is_excess, oos_excess) 五元组；
2. 把 151 个因子随机分半 A / B（重复 N_SPLITS 次）；
3. 在 **A 半** 上遍历门槛网格，选出「A 半超额中位最高」的那组门槛；
4. 把该门槛原封不动套到 **B 半**，记录门槛组中位 vs B 全池中位；
5. 若门槛在 B 上系统性地不增益 ⇒ 门槛是在拟合噪声。

对照：真实门槛 (mean_rho>=0.30 & k20>=0) 在 A/B 上的表现也一并记录。

只用磁盘上已有真值，不重跑任何回测。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AQ0 = ROOT / "_engine_gate_full152_aq0.json"      # in-sample val 2023-2024
OOS = ROOT / "_engine_gate_full152_oos.json"      # out-of-sample 2025-2026
REG = ROOT / "artifacts/alphaagent/factorzoo/candidate_main/mining_candidate_registry.json"

N_SPLITS = 200
RNG = np.random.default_rng(20261205)

# 门槛网格
T_RHO = [0.15, 0.20, 0.25, 0.30, 0.35]
T_K20 = [-0.05, 0.00, 0.05, 0.10]


def load():
    is_rows = {r["factor"]: r for r in json.load(open(AQ0, encoding="utf-8"))["rows"]}
    oos_rows = {r["factor"]: r for r in json.load(open(OOS, encoding="utf-8"))["rows"]}
    reg = json.load(open(REG, encoding="utf-8"))

    out = []
    for uid, r in is_rows.items():
        o = oos_rows.get(uid)
        if not o or not r.get("ok") or not o.get("ok"):
            continue
        e = reg.get(uid) or {}
        m = e.get("metrics") or {}
        # 真实路径：mean_rho 在 mls_fmb；k20 在 quantile_portfolio.tradable_depth_excess
        mls = m.get("mls_fmb") or {}
        qp = m.get("quantile_portfolio") or {}
        tde = qp.get("tradable_depth_excess") or {}
        rho = mls.get("mean_rho")
        k20 = tde.get("k20")
        isx = r.get("excess_annual")
        oosx = o.get("excess_annual")
        if not all(
            isinstance(v, (int, float)) and math.isfinite(v)
            for v in (rho, k20, isx, oosx)
        ):
            continue
        out.append(
            {
                "factor": uid,
                "rho": float(rho),
                "k20": float(k20),
                "is": float(isx),
                "oos": float(oosx),
            }
        )
    return out


def med(xs):
    return float(np.median(xs)) if len(xs) else float("nan")


def subset(rows, t1, t2):
    return [r for r in rows if r["rho"] >= t1 and r["k20"] >= t2]


data = load()
n = len(data)
print(f"有效样本 n = {n}")
print(f"  mean_rho 范围 [{min(r['rho'] for r in data):+.4f}, {max(r['rho'] for r in data):+.4f}]")
print(f"  k20      范围 [{min(r['k20'] for r in data):+.4f}, {max(r['k20'] for r in data):+.4f}]")
print(f"  IS  超额中位 {med([r['is'] for r in data]):+.4f}")
print(f"  OOS 超额中位 {med([r['oos'] for r in data]):+.4f}\n")

# ---- 实验 1：A 半用 IS 结果选门槛，B 半用 OOS 验证 ----
# 关键：A 半选门槛时**只能看 IS**（模拟真实场景：研究者手上只有 in-sample）。
# 若用 oos 去选门槛，就是拿未来信息挑门槛，结论无效。
gains = []          # B 半上 门槛组 OOS 中位 - B 全池 OOS 中位
picked = []         # 被选中的门槛
n_sel = []
for _ in range(N_SPLITS):
    idx = RNG.permutation(n)
    A = [data[i] for i in idx[: n // 2]]
    B = [data[i] for i in idx[n // 2 :]]
    base_b = med([r["oos"] for r in B])   # B 全池 OOS 中位（基准）

    best = None
    for t1 in T_RHO:
        for t2 in T_K20:
            selA = subset(A, t1, t2)
            if len(selA) < 8:      # 太小的子集不算
                continue
            m = med([r["is"] for r in selA])   # ← 只看 A 半的 IS 表现
            if best is None or m > best[0]:
                best = (m, t1, t2, len(selA))
    if best is None:
        continue
    _, t1, t2, _ = best
    selB = subset(B, t1, t2)
    if len(selB) < 5:
        continue
    gains.append(med([r["oos"] for r in selB]) - base_b)   # ← 用 B 的 OOS 验证
    picked.append((t1, t2))
    n_sel.append(len(selB))

gains = np.array(gains)
print("== 实验 1：A 半选最优门槛 → B 半验证 ==")
print(f"  有效轮次 {len(gains)} / {N_SPLITS}")
print(f"  B 半增益（门槛组中位 − B 全池中位）:")
print(f"    均值 {gains.mean():+.4f}   中位 {np.median(gains):+.4f}")
print(f"    正增益占比 {(gains > 0).mean() * 100:.1f}%")
print(f"    P25 {np.percentile(gains, 25):+.4f}   P75 {np.percentile(gains, 75):+.4f}")
print(f"    t 检验（H0: 增益=0）: t = {gains.mean() / (gains.std(ddof=1) / math.sqrt(len(gains))):+.3f}")
print(f"  被选门槛的分布（前 8）:")
from collections import Counter

for (t1, t2), c in Counter(picked).most_common(8):
    print(f"    rho>={t1:.2f} & k20>={t2:+.2f}  被选 {c} 次 ({c / len(picked) * 100:.1f}%)")
print(f"  B 半实际入选个数 中位 {np.median(n_sel):.0f}")

# ---- 实验 2：真实门槛 + 若干具名门槛，在 A/B 上分别看 ----
print("\n== 实验 2：具名门槛在随机两半上的一致性 ==")
CAND = [
    ("全池", None, None),
    ("rho>=0.20", 0.20, None),
    ("rho>=0.30", 0.30, None),
    ("k20>=0", None, 0.0),
    ("k20>=0.05", None, 0.05),
    ("rho>=0.30 & k20>=0", 0.30, 0.0),
    ("rho>=0.30 & k20>=0.05", 0.30, 0.05),
]
res = {name: [] for name, _, _ in CAND}
for _ in range(N_SPLITS):
    idx = RNG.permutation(n)
    for tag, idxs in (("A", idx[: n // 2]), ("B", idx[n // 2 :])):
        part = [data[i] for i in idxs]
        for name, t1, t2 in CAND:
            if t1 is None and t2 is None:
                sel = part
            else:
                sel = [
                    r
                    for r in part
                    if (t1 is None or r["rho"] >= t1) and (t2 is None or r["k20"] >= t2)
                ]
            res[name].append(med([r["oos"] for r in sel]) if len(sel) >= 3 else np.nan)

base = np.array(res["全池"])
print(f"  {'门槛':<26} {'OOS中位':>9} {'vs全池':>9} {'胜率':>7}")
for name, _, _ in CAND:
    arr = np.array(res[name])
    ok = np.isfinite(arr) & np.isfinite(base)
    if ok.sum() == 0:
        continue
    m = arr[ok].mean()
    d = (arr[ok] - base[ok]).mean()
    win = ((arr[ok] - base[ok]) > 0).mean() * 100
    print(f"  {name:<26} {m:+.4f}   {d:+.4f}   {win:5.1f}%")

# ---- 实验 3：IS→OOS 的秩相关在分半后是否稳定 ----
print("\n== 实验 3：尺子自身的稳定性（IS 与 OOS 的 Spearman）==")
from scipy.stats import spearmanr

for key in ("rho", "k20", "is"):
    rs = []
    for _ in range(N_SPLITS):
        idx = RNG.permutation(n)
        half = [data[i] for i in idx[: n // 2]]
        rho_s, _ = spearmanr([r[key] for r in half], [r["oos"] for r in half])
        rs.append(rho_s)
    rs = np.array(rs)
    print(f"  {key:<6} vs OOS: 均值 {rs.mean():+.4f}  标准差 {rs.std():.4f}  "
          f"[P25 {np.percentile(rs, 25):+.4f}, P75 {np.percentile(rs, 75):+.4f}]")
