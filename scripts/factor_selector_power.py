# -*- coding: utf-8 -*-
"""单因子选择变量的样本外携带力：择优方向 vs 否决方向（docs §70.24 / 缺陷 DT）。

**要回答的问题**：val 窗上的这些量（超额年化、夏普、IC、月度胜率、回撤、名数）里，
有没有哪一个真的携带样本外信息？如果有，它是能**挑出好的**，还是只能**指认差的**？

**为什么必须问方向**：历史所有单因子硬门都是择优器（`min_excess_annual=3%`、
`min_excess_sharpe=0.5`、`min_train_abs_ic=0.030`），而 §70.24 实测结果是
「择优没有依据、否决有依据」。判据形状定反了，阈值再准也没用。

用法：

    .venv\\Scripts\\python.exe scripts\\factor_selector_power.py `
        --val artifacts\\_tmp\\eg_cur_val_ep.json `
        --oos artifacts\\_tmp\\eg_cur_oos_ep.json `
        --out artifacts\\_tmp\\selector_power.md

口径守卫与 `factor_cross_window_audit.py` 同一套：两份产物的
`st_mask` / `materialize` / `amount_q` / `slippage_bps` 必须一致，否则退出码 2。

**读法**（重要，别只看 p 值）：
- `秩相关`：val 量对 OOS 超额年化的 Spearman，全池历史上限约 +0.24；
- `top20 p`：按 val 量取最好 20 个，其 OOS 均值被随机 20 个超过的概率；
- `底20 p`：按 val 量取最差 20 个，其 OOS 均值被随机 20 个**低于**的概率。
  两者不是对称检验：择优问「能不能找到好的」，否决问「能不能避开坏的」。
- 置换检验把 151 个因子当独立样本，而它们同票池、同期、同风格，**p 值偏乐观**；
  所以另配「半样本 Q5−Q1 同号」当稳健性读数——它不看显著性，只看方向会不会翻。
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from factor_cross_window_audit import (  # noqa: E402
    caliber_diff,
    load_pool,
    pool_caliber,
    spearman,
)

N_PERM_DEFAULT = 2000
SEED_DEFAULT = 20261205


def _val_excess_profile(r: dict, key: str) -> float | None:
    prof = r.get("excess_profile") or {}
    v = prof.get(key)
    return None if v is None else float(v)


# 选择变量：(显示名, 取值函数, 方向说明)。全部归一成「越大越好」：
# 回撤与名数取负号，这样 top-k 永远是「按这个量最该留下的 k 个」。
SELECTORS: dict[str, object] = {
    "val_超额年化": lambda r: r.get("excess_annual"),
    "val_超额夏普": lambda r: r.get("excess_sharpe"),
    "val_Sharpe": lambda r: r.get("sharpe"),
    "val_IC（原始 IC）": lambda r: r.get("ic"),
    "val_月度超额胜率": lambda r: _val_excess_profile(r, "月度超额胜率"),
    "val_超额回撤(取负)": lambda r: _neg(_val_excess_profile(r, "超额最大回撤")),
    "val_绝对回撤(取负)": lambda r: _neg(r.get("max_drawdown")),
    "val_平均名数(取负)": lambda r: _neg(r.get("avg_names")),
}


def _neg(v):
    return None if v is None else -abs(float(v))


def permutation_tail(
    values: list[float],
    observed: float,
    k: int,
    *,
    lower: bool,
    n_perm: int = N_PERM_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> float:
    """置换检验：随机抽 k 个的均值比 `observed` 更极端（`lower` 决定方向）的概率。

    `observed` 必须是**由外部选择规则挑出来的**那 k 个的均值，不能在这里从
    `values` 重新排序取前 k —— 那等于拿「理论最优」当观测值，p 会恒等于置换次数下界。
    docs §70.24 自伤记录：第一版犯过这个错，48 个组合全部报 0.0005（= 1/(n_perm+1)），
    这个「全表同一个 p」正是判据没有分辨力的指纹。
    """
    n = len(values)
    if k <= 0 or n <= k:
        return float("nan")
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        m = sum(rng.sample(values, k)) / k
        if (m <= observed) if lower else (m >= observed):
            hits += 1
    return (hits + 1) / (n_perm + 1)


def selector_table(
    rows: list[dict],
    *,
    title: str,
    n_perm: int = N_PERM_DEFAULT,
    seed: int = SEED_DEFAULT,
) -> list[str]:
    """对一组记录（每行需含 `_oos`）输出每个选择变量的择优/否决读数。"""
    out = [f"### {title}（n={len(rows)}）", ""]
    head = (
        f"{'选择变量':<22}{'秩相关':>9}{'top10':>9}{'top20':>9}"
        f"{'top20 p':>9}{'底20':>9}{'底20 p':>9}{'全体':>9}"
    )
    out.append(head)
    for name, fn in SELECTORS.items():
        triples = []
        for r in rows:
            x = fn(r)
            if x is None:
                continue
            triples.append((float(x), float(r["_oos"])))
        n = len(triples)
        if n < 12:
            out.append(f"{name:<22}{n:>5}  样本不足")
            continue
        triples.sort(key=lambda t: t[0], reverse=True)
        xs = [x for x, _ in triples]
        ys = [y for _, y in triples]
        k10 = max(3, n // 10)
        k20 = max(3, n // 5)
        top10 = sum(ys[:k10]) / k10
        top20 = sum(ys[:k20]) / k20
        bottom = sum(ys[-k20:]) / k20
        mean = sum(ys) / n
        rho = spearman(xs, ys)
        p_top = permutation_tail(ys, top20, k20, lower=False, n_perm=n_perm, seed=seed)
        p_bot = permutation_tail(ys, bottom, k20, lower=True, n_perm=n_perm, seed=seed + 7)
        out.append(
            f"{name:<22}{(rho if rho is not None else float('nan')):>+9.4f}"
            f"{top10 * 100:>8.2f}%{top20 * 100:>8.2f}%{p_top:>9.4f}"
            f"{bottom * 100:>8.2f}%{p_bot:>9.4f}{mean * 100:>8.2f}%"
        )
    out.append("")
    return out


def half_sample_stability(
    rows: list[dict],
    key: str = "sharpe",
    *,
    rounds: int = 5,
    seed: int = SEED_DEFAULT,
) -> list[str]:
    """随机二分后各自算五分位 Q5−Q1，看两半是否同号（不看显著性）。"""
    rng = random.Random(seed)
    out = [f"### 半样本稳定性（{key} 五分位 Q5−Q1，{rounds} 次二分）", ""]
    same = 0
    for _ in range(rounds):
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        spreads = []
        for half in (idx[0::2], idx[1::2]):
            sub = sorted(
                (rows[i] for i in half),
                key=lambda r: _sort_key(r, key),
            )
            m = len(sub)
            q = max(1, m // 5)
            lo = sum(r["_oos"] for r in sub[:q]) / q
            hi = sum(r["_oos"] for r in sub[-q:]) / q
            spreads.append((hi - lo) * 100)
        if spreads[0] * spreads[1] > 0:
            same += 1
        out.append(
            f"  半A {spreads[0]:+.2f}pp   半B {spreads[1]:+.2f}pp   "
            f"同号={spreads[0] * spreads[1] > 0}"
        )
    out.append("")
    out.append(f"同号 {same}/{rounds}")
    out.append("")
    return out


def _sort_key(r: dict, key: str) -> float:
    v = r.get(key)
    return float(v) if v is not None else -9.9


def pair_pools(val_pool: dict, oos_pool: dict) -> list[dict]:
    oos = {r["factor"]: r for r in oos_pool["rows"]}
    rows: list[dict] = []
    for r in val_pool["rows"]:
        o = oos.get(r["factor"])
        if not o or o.get("excess_annual") is None:
            continue
        merged = dict(r)
        merged["_oos"] = float(o["excess_annual"])
        rows.append(merged)
    return rows


def report(
    val_pool: dict,
    oos_pool: dict,
    *,
    n_perm: int = N_PERM_DEFAULT,
    seed: int = SEED_DEFAULT,
    split_by: tuple[str, ...] = ("freq", "promotion_status"),
) -> str:
    rows = pair_pools(val_pool, oos_pool)
    cal = pool_caliber(val_pool)
    lines = [
        "# 单因子选择变量的样本外携带力（择优 vs 否决）",
        "",
        f"口径：{cal}；公共因子 {len(rows)} 条；置换 {n_perm} 次。",
        "读法见脚本 docstring：择优 p 与否决 p 不是对称检验。",
        "",
    ]
    lines += selector_table(rows, title="全池", n_perm=n_perm, seed=seed)
    for field in split_by:
        vals = sorted({str(r.get(field)) for r in rows})
        for v in vals:
            sub = [r for r in rows if str(r.get(field)) == v]
            if len(sub) < 12:
                continue
            lines += selector_table(
                sub, title=f"按 {field} 分层：{v}", n_perm=n_perm, seed=seed
            )
    lines += half_sample_stability(rows, rounds=5, seed=seed)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val", required=True, help="val 窗 engine_gate_full_pool 产物")
    ap.add_argument("--oos", required=True, help="OOS 窗 engine_gate_full_pool 产物")
    ap.add_argument("--out", default=None, help="markdown 输出路径")
    ap.add_argument("--perm", type=int, default=N_PERM_DEFAULT, help="置换次数")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument(
        "--split-by",
        default="freq,promotion_status",
        help="逗号分隔的分层字段（空串=不分层）",
    )
    ap.add_argument(
        "--allow-caliber-mismatch",
        action="store_true",
        help="口径不一致也照算（结果不可与同口径读数同表比较）",
    )
    args = ap.parse_args(argv)

    vp, op = load_pool(args.val), load_pool(args.oos)
    diff = caliber_diff(pool_caliber(vp), pool_caliber(op))
    if diff and not args.allow_caliber_mismatch:
        print("[FAIL] 两窗口径不同，拒绝出判读：")
        for line in diff:
            print("       " + line)
        print("       （确认要算就加 --allow-caliber-mismatch，读数不得与同口径结果同表）")
        return 2
    if diff:
        print("[WARN] 口径不一致，按 --allow-caliber-mismatch 继续：")
        for line in diff:
            print("       " + line)

    split_by = tuple(s.strip() for s in str(args.split_by).split(",") if s.strip())
    txt = report(vp, op, n_perm=args.perm, seed=args.seed, split_by=split_by)
    print(txt)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt + "\n", encoding="utf-8", newline="\n")
        print(f"[saved] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
