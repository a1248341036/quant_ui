#!/usr/bin/env python
"""ML run 准入选参筛选：只让「基准公允 + 折数足够」的 run 进入参数选择。

## 为什么需要这个脚本（docs §51、§52）

存量 85 个 `gate.enabled` 的 stacking run 里，同一个 gate 指标在不同测量口径
下差出一个量级。两个污染源：

**污染一：基准选错**（docs §47、缺陷 BT）
`core/engine/simulate.py:154` 的 benchmark 是**合格池等权**收益，不是市值加权
指数。2024H2 那个等权小票池年化 +71.94%，任何低 β 组合都被判跑输。

**污染二：折数不足**（docs §50、缺陷 BZ/CA）
`--train-months 18` 吃掉 638 天可用 OOS 里的 550 天，只剩 88 天，连一个完整
6 个月折都不到。88 天约 59 个交易日，IC 标准误 ≈ 1/sqrt(59) ≈ 0.13，比 IC
本身大一个量级。

**两者叠在同一批 run 上**（`folds=1` 的 11 个里 10 个落在 FAIR 档）：

    bench档   folds   n    净α中位    毛α中位    净>0
    FAIR      1       10   -48.32%   -42.20%    2/10
    FAIR      >=2     23    +5.55%   +10.02%   13/23
    BENCH-UP  1        1   +23.26%   +27.33%    1/1
    BENCH-UP  >=2     35   -17.37%    -7.96%   10/35
    BENCH-DN  >=2     16   +15.18%   +18.11%   11/16

**同一档基准、同一批数据，只因折数不同，中位差 53.87 个百分点。** 全样本中位
−3.44% 因此比干净池低 8.99pp——这就是「效果太差」这个感觉的来源。

## 这个脚本做什么

只读扫描 `artifacts/alphaagent/stacking/*/report.json`，对每个 `gate.enabled` 的
run 判四态：

    ADMIT              bench 公允（0 <= bench <= fair）且 folds >= min_folds
    REJECT:bench       bench 过强或为负
    REJECT:folds       折数不足，或 folds 字段缺失
    REJECT:both        两者都不满足

并输出干净池（ADMIT）的净/毛 alpha 统计，作为「这个项目真实 alpha 是多少」的
可复现答案。

## 作为库使用

    from admit_ml_runs import admitted_run_ids
    ids = admitted_run_ids()            # set[str]，可直接筛 run 目录

## 用法

    python scripts/admit_ml_runs.py
    python scripts/admit_ml_runs.py --min-folds 3
    python scripts/admit_ml_runs.py --fair-bench 0.25
    python scripts/admit_ml_runs.py --csv clean_runs.csv --json clean_runs.json
    python scripts/admit_ml_runs.py --quiet          # 只输出 ADMIT 的 run id

## 已知局限（不要当它是绝对真理）

1. **干净池的 23 个里 8 个是同一窗口**（`2025-01-27~2026-09-11`），高度相关，
   独立样本约 14~16 个。脚本会打印窗口分布，别只看 n。
2. **`--min-folds` 的下限是 2 不是 3**：2 折已能把年化指数从 4.14 降到 1.34，
   且 IC 中位从 −0.031 翻到 +0.0683；要求 3 折会把 23 个砍到 5 个。
3. **`gate.ruler` 在全部 85 个历史 report 里是空 `{}`**（缺陷 CE），所以口径
   标签（freq/amount_q/enforce_*）一个都读不到，只能靠 `gate.freq` 和
   `gate.window` 这两个恰好存在的字段。
4. 本脚本只做**筛选**，不判断「这个 run 的策略好不好」。过了筛选也可能亏钱
   （23 个里 10 个净 alpha 为负）。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

# 复用基准公允性审计的实现，避免两份口径漂移（AGENTS.md 统一配置中心纪律）。
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_bench_fairness import (  # noqa: E402
    DEFAULT_DOWN_BENCH,
    DEFAULT_FAIR_BENCH,
    _classify,
    _derive_bench,
    _iter_reports,
)

# 口径标签的**单一真源**（缺陷 LH，docs §70.204）。这里过去自己写一份 `CALIBER_KEYS`，
# 与 `recompute_resolution.py` 那份是两份手写清单，任何一边新增判定键都会让另一边的
# 「带标签」开始说谎，且说谎方向是「把跨口径读数当成已知口径」。
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from alphaagent.factor.stacking.caliber import (  # noqa: E402
    DISPLAY_CALIBER_KEYS,
    baseline_mismatch,
    caliber_label,
    engine_caliber,
)

# 准入的最低折数。2 的依据见 docs §50.3 的六行折数表和 IC 断崖：
#   folds=1  IC 中位 -0.0310（1/8 为正）  <- 单期 29~63 个交易日，SE ≈ 0.13
#   folds>=2 IC 中位 +0.0683（84/86 为正）
# 调大 = 更严格但样本枯竭（3 折只剩 5 个 run），调小 = 放进 1 折的噪声。
DEFAULT_MIN_FOLDS = 2

# 成本参数，与 core/trading_config.py 的 BUY_COST / SELL_COST 对齐。
# 只在输出里估算「毛 alpha」（= 净 + 成本），不参与准入判定。
BUY_COST = 0.00025
SELL_COST = 0.00125
REBALANCES_PER_YEAR = {"daily": 244.0, "weekly": 52.0, "monthly": 12.0}
DEFAULT_REBALANCES = 52.0


def _fold_report_lists(rep: dict[str, Any]) -> list[list[dict]]:
    """把 `fold_metrics` 摊平成「每折一条」的报告列表集合。

    历史形状有两种：整模型 `{"ridge": [...], "lgbm": [...]}`，以及分频模式
    `per_frequency[组]["fold_metrics"]`。两种都收，同一折序位「任一组任一条有产出
    即有效」——与 `count_effective_folds` 的判据同源（见该函数的 docstring）。

    **只认 `fold_metrics` 这个键下的列表**（不认整份 report 里任何长得像折条目的
    list）：`fold_diag` 的 `degenerate` / `thin` 明细也带 `oos_start`，混进来会把
    有效折数压低。另外带 `reason` 键的条目是诊断明细，一律排除。
    """
    out: list[list[dict]] = []

    def _add(node: Any) -> None:
        """`{"ridge": [...], "lgbm": [...]}` 或直接一条列表。"""
        if isinstance(node, dict):
            for v in node.values():
                _add(v)
            return
        if not isinstance(node, list):
            return
        rows = [r for r in node if isinstance(r, dict)]
        if rows and any(("oos_start" in r) or ("skipped" in r) for r in rows):
            if not any("reason" in r for r in rows):
                out.append(rows)

    def _walk_fm(node: Any) -> None:
        """`fold_metrics` 的子结构里也分层（按频率/按模型再嵌一层）。"""
        _add(node)
        kids = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
        for v in kids:
            if isinstance(v, (dict, list)):
                _walk_fm(v)

    def _find(node: Any) -> None:
        """在任意层里找 `fold_metrics` 键（分频模式挂在 `per_frequency[组]` 下）。"""
        if isinstance(node, dict):
            if "fold_metrics" in node:
                _walk_fm(node["fold_metrics"])
            for k, v in node.items():
                if k != "fold_metrics" and isinstance(v, (dict, list)):
                    _find(v)
        elif isinstance(node, list):
            for r in node:
                _find(r)

    _walk_fm(rep.get("fold_metrics"))
    _find(rep.get("per_frequency"))
    return out


def _folds_derived(rep: dict[str, Any]) -> int | None:
    """从落盘的逐折条目反推有效折数（旧 run 的读侧补全，缺陷 LE）。

    只读产物、不重训、不猜：条目里 `skipped` / `n_oos` 是训练时写下的裁决事实。
    三条守卫，任一不过就返回 None（由调用方退回 `folds` 并标来源，纪律 163）：

    - 拿不到逐折条目（94 个旧 run 里 27 个没有）；
    - 条目数 ≠ `report["folds"]`（位序对齐不成立，宁可标「按旧口径计入」）；
    - `alphaagent` 导入失败（读侧工具不该因为缺依赖就崩）。
    """
    try:
        from alphaagent.factor.stacking.model import count_effective_from_reports
    except Exception:  # noqa: BLE001
        return None
    diag = count_effective_from_reports(_fold_report_lists(rep))
    if diag is None:
        return None
    declared = _folds_generated(rep)
    if declared is not None and int(diag["generated"]) != declared:
        return None
    return int(diag["effective"])


def _folds(rep: dict[str, Any]) -> int | None:
    """`report["folds"]` 是**数量**不是列表（docs §50 踩过 len() 报 TypeError）。

    三级来源（缺陷 LE，docs §70.202）：

    1. `folds_effective`——训练时数出来的真值（新 run 都有）；
    2. `fold_metrics` 反推——旧 run 逐折条目在盘上，判据同源，只是事后数一遍；
    3. `folds`——切出来的折数，含不出预测的退化折，**只在上面两条都拿不到时**用，
       并由 `folds_source="generated"` 显式标出「这是按旧口径计入的」。

    `folds` 数的是**切出来的折**：数据右端切出的退化折（OOS 只 1 个交易日、标签
    未成熟、不出任何预测）会把它抬高，于是「实际 1 折」的 run 顶着 `min_folds=2`
    混进干净池。
    """
    v = rep.get("folds_effective")
    if not isinstance(v, bool) and isinstance(v, (int, float)) and v == int(v):
        return int(v)
    d = _folds_derived(rep)
    if d is not None:
        return d
    return _folds_generated(rep)


def _folds_generated(rep: dict[str, Any]) -> int | None:
    v = rep.get("folds")
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v == int(v):
        return int(v)
    return None


def _folds_source(rep: dict[str, Any]) -> str:
    """`effective`（训练时数）/ `derived`（从逐折条目反推）/ `generated`（切出折数）。"""
    v = rep.get("folds_effective")
    if not isinstance(v, bool) and isinstance(v, (int, float)) and v == int(v):
        return "effective"
    if _folds_derived(rep) is not None:
        return "derived"
    return "generated"


def _turnover(rep: dict[str, Any]) -> float | None:
    diag = (rep.get("gate") or {}).get("diagnostics") or {}
    v = diag.get("avg_daily_turnover")
    return float(v) if isinstance(v, (int, float)) else None


def _freq(rep: dict[str, Any]) -> str:
    g = rep.get("gate") or {}
    # gate.ruler 在历史 report 里是空 {}，只有 gate.freq 可靠。
    return str(g.get("freq") or "weekly").lower()


# 报表里逐条列出的口径键（判定键 + 显示键，顺序即输出顺序）。两个判定键——
#   `adjust_corporate_actions`（EC，§70.52）/ `bench_basis_cash`（EJ，§70.62）——
# 决定「这条读数能不能与 §70.62 基线同表」；`exclude_st` / `st_mask` / `amount_q`
# （ED，§70.44 / GG / HD / HS）只作显示，纳进硬门只会把门变成恒真拒绝。
# 真源在 `alphaagent/factor/stacking/caliber.py`（缺陷 LH，§70.204）。
CALIBER_KEYS = DISPLAY_CALIBER_KEYS


def _caliber(rep: dict[str, Any]) -> dict[str, Any]:
    """从 `gate.ruler` 取口径标签。缺键就留空——不推断、不按 run 日期猜。"""
    return engine_caliber(rep)


def _caliber_label(cal: dict[str, Any]) -> str:
    """压成一行可比对的标签；口径未知单独一档，不与任何口径混。"""
    return caliber_label(cal)


def _gross_alpha(excess: float | None, turnover: float | None, freq: str) -> float | None:
    """净 alpha + 年成本 ≈ 毛 alpha（docs §52.2）。

    成本 = 换手 × (BUY+SELL) × 年调仓次数。注意 `avg_daily_turnover` 实际是
    **每期单边换手**，不是日频（缺陷 BN），所以必须乘年调仓次数才对得上。
    """
    if excess is None or turnover is None:
        return None
    reb = REBALANCES_PER_YEAR.get(freq, DEFAULT_REBALANCES)
    return excess + turnover * (BUY_COST + SELL_COST) * reb


def collect(
    root: Path,
    fair: float,
    down: float,
    min_folds: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_id, rep in _iter_reports(root):
        gate = rep.get("gate") or {}
        if not gate.get("enabled"):
            continue
        m = gate.get("metrics") or {}
        w = gate.get("window") or {}
        annual = m.get("annual_return")
        excess = m.get("excess_annual")
        bm = gate.get("bench_metrics") or {}
        bench = bm.get("年化收益")
        if not isinstance(bench, (int, float)):
            bench = _derive_bench(annual, excess)
        verdict_bench = _classify(bench, fair, down)
        nf = _folds(rep)
        to = _turnover(rep)
        freq = _freq(rep)
        cal = _caliber(rep)

        # 两个筛子分开判，最后合成四态，这样输出能说清「为什么被拒」。
        bench_ok = verdict_bench == "FAIR"
        folds_ok = nf is not None and nf >= min_folds

        if bench_ok and folds_ok:
            state = "ADMIT"
        elif not bench_ok and not folds_ok:
            state = "REJECT:both"
        elif not bench_ok:
            state = "REJECT:bench"
        else:
            state = "REJECT:folds"

        rows.append(
            {
                "run": run_id,
                "state": state,
                "window": f"{str(w.get('start'))[:10]}~{str(w.get('end'))[:10]}",
                "freq": freq,
                "folds": nf,
                "folds_generated": _folds_generated(rep),
                "folds_source": _folds_source(rep),
                "annual": annual,
                "excess": excess,
                "gross": _gross_alpha(excess, to, freq),
                "bench": bench,
                "bench_verdict": verdict_bench,
                "turnover": to,
                "excess_sharpe": m.get("excess_sharpe"),
                "max_drawdown": m.get("max_drawdown"),
                "gate_passed": gate.get("passed"),
                "caliber": cal,
                "caliber_label": _caliber_label(cal),
            }
        )
    return rows


def admitted_run_ids(
    root: str | Path = "artifacts/alphaagent/stacking",
    fair: float = DEFAULT_FAIR_BENCH,
    down: float = DEFAULT_DOWN_BENCH,
    min_folds: int = DEFAULT_MIN_FOLDS,
) -> set[str]:
    """库接口：返回通过准入的 run id 集合。"""
    rows = collect(Path(root), fair, down, min_folds)
    return {r["run"] for r in rows if r["state"] == "ADMIT"}


def _fmt(v: Any) -> str:
    if not isinstance(v, (int, float)):
        return "     -"
    return f"{v:+7.2%}"


def _median(vals: list[float]) -> float | None:
    """中位数：偶数个点取**中间两个的平均**（缺陷 LH）。

    修前这里是 `sorted(v)[len(v) // 2]`——那是**上中位**，n 为偶数时比真中位偏高一格，
    而报表把它写成「中位」。这两者在小样本上不是舍入差：干净池 n 恰好是 23（奇数）
    所以历史数字没变，但只要换个 `--min-folds` / `--fair-bench` 让 n 变偶数，
    「净 alpha 中位」就会系统性偏高——而被拿来做结论的正是这几个数。
    """
    xs = sorted(float(v) for v in vals)
    n = len(xs)
    if not n:
        return None
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2.0


def report(rows: list[dict[str, Any]], min_folds: int, fair: float, down: float) -> None:
    n = len(rows)
    print(f"扫描到 gate.enabled 的 run: {n}")
    print(f"  准入条件: bench 年化在 [{down:.0%}, {fair:.0%}] 且 folds >= {min_folds}"
          f"（数**有效折**：`folds_effective` → 从 `fold_metrics` 反推 → 切出折数，"
          f"见缺陷 LE / docs §70.202）")
    print()

    order = ["ADMIT", "REJECT:bench", "REJECT:folds", "REJECT:both"]
    label = {
        "ADMIT": "通过",
        "REJECT:bench": "基准不合格",
        "REJECT:folds": "折数不足",
        "REJECT:both": "两者都不合格",
    }
    print(f"{'状态':14s} {'n':>4s} {'净α中位':>9s} {'毛α中位':>9s} {'净>0':>8s}")
    print("-" * 52)
    for st_ in order:
        v = [r for r in rows if r["state"] == st_]
        if not v:
            continue
        ex = [r["excess"] for r in v if isinstance(r["excess"], (int, float))]
        gr = [r["gross"] for r in v if isinstance(r["gross"], (int, float))]
        med_ex = sorted(ex)[len(ex) // 2] if ex else None
        med_gr = sorted(gr)[len(gr) // 2] if gr else None
        pos = sum(1 for x in ex if x > 0)
        print(
            f"{label[st_]:14s} {len(v):4d} {_fmt(med_ex):>9s} {_fmt(med_gr):>9s} "
            f"{pos:3d}/{len(ex):<4d}"
        )

    clean = [r for r in rows if r["state"] == "ADMIT"]
    if any(str(r.get("caliber_label")) == "unknown" for r in rows):
        print("  ⚠ 上表四行的净α/毛α中位同样是跨口径混算（存量 report 无口径标签，见下方「口径分布」）。")
    print()
    if not clean:
        print("干净池为空。检查 --fair-bench / --min-folds 是否过严。")
        return

    ex = [r["excess"] for r in clean if isinstance(r["excess"], (int, float))]
    gr = [r["gross"] for r in clean if isinstance(r["gross"], (int, float))]
    groups = Counter(r["caliber_label"] for r in clean)
    homogeneous = len(groups) == 1 and "unknown" not in groups
    head = "这就是「项目真实 alpha」的可复现答案" if homogeneous else \
        "**跨口径候选池** — 不是单一口径的答案，口径见下"
    print(f"== 干净池 n={len(clean)}（{head}）==")
    if ex:
        print(f"  净 alpha 中位 {_fmt(_median(ex))}  "
              f"合计为正 {sum(1 for x in ex if x > 0)}/{len(ex)}")
    if gr:
        print(f"  毛 alpha 中位 {_fmt(_median(gr))}")

    # 口径分布（缺陷 LF）：这池里的「净 alpha 中位」只有在全部读数同口径时才算一个答案。
    # 三条改读数的修复（EC 复权 / ED ST 涨跌停 / EJ 基准估值边界）都发生在 2026-12-06，
    # 存量 run 的 `gate.ruler` 里没有那三个键 ⇒ 混算不可识别、也不可换算。
    print(f"  口径分布 {len(groups)} 档：" + "，".join(f"`{k}`×{v}" for k, v in groups.most_common()))
    # 「口径已知」≠「能与 §70.62 基线同表」（缺陷 LH）：`labeled` 只回答「两键在不在」。
    # 基线是 `close` 基准 + CA=True，任何一条不同就不该并表（且不换算）。
    if homogeneous:
        off = baseline_mismatch(clean[0].get("caliber"))
        if off:
            print(f"  ⚠ 该口径与 §70.62 基线（CA=True / close）不同：{'，'.join(off)}"
                  " ⇒ 可与兄弟 run 同表，但与基线表**不得同表**、也不换算")
        else:
            print("  口径与 §70.62 基线一致（CA=True / close）⇒ 可与基线表同表比较")
    unk = groups.get("unknown", 0)
    if len(groups) > 1 or unk:
        print("  ⚠ 跨口径混算：上面两个中位数把不同口径的读数放进了同一个平均。")
        print(f"    口径未知 {unk}/{len(clean)} 条（`gate.ruler` 缺 `adjust_corporate_actions` /"
              " `bench_basis_cash`）")
        print("    §70.44（ST 涨跌停判定）让旧口径超额**偏乐观 6.0~14.5pp**、§70.52（复权）让旧口径")
        print("    超额**偏悲观 0.75~6.13pp**，两个偏差都随窗口内送转/ST 分布摆动 ⇒ 不能换算、只能重跑。")
        print("    ⇒ 该中位数是**候选池读数**，不是单一口径的答案；要干净的答案加 `--require-caliber`"
              "（只留带口径标签的 run）。")

    # 窗口集中度：干净池里有多少个 run 是同一窗口（独立样本的真正上限）。
    wins = Counter(r["window"] for r in clean)
    top_win, top_n = wins.most_common(1)[0]
    print(f"  窗口数 {len(wins)}，最大同窗口 {top_n} 个（{top_win}）")
    if top_n > len(clean) * 0.3:
        print(f"  ⚠ 独立样本约 {len(wins)}~{len(clean)} 个，不能按 n={len(clean)} 报显著性")

    print()
    print(f"{'run':44s} {'窗口':26s} {'fq':8s} {'folds':>5s} {'净α':>8s} {'毛α':>8s}  {'口径':14s}")
    print("-" * 122)
    for r in sorted(clean, key=lambda x: -(x["excess"] or -9e9)):
        nf = r["folds"]
        mark = "*" if r.get("folds_source") == "generated" else (
            "†" if r.get("folds_source") == "derived" else " "
        )
        print(
            f"{r['run'][:44]:44s} {r['window']:26s} {r['freq']:8s} "
            f"{(nf if nf is not None else -1):4d}{mark} {_fmt(r['excess']):>8s} {_fmt(r['gross']):>8s}"
            f"  {str(r.get('caliber_label', 'unknown')):14s}"
        )
    if any(r.get("folds_source") == "derived" for r in clean):
        print("  † 该 run 没有 `folds_effective` 键，但 `fold_metrics` 逐折条目在盘上 ⇒ 折数列由"
              "这些条目的 `skipped`/`n_oos` 反推（判据与训练时同一个函数），不重训、不猜。")
    if any(r.get("folds_source") == "generated" for r in clean):
        print("  * 该 run 既没有 `folds_effective`、也没有 `fold_metrics` ⇒ 折数列按**切出折数**计，"
              "可能含有不出 OOS 读数的退化折；要坐实折数必须重跑。")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ML run 准入选参筛选（docs §51/§52）")
    p.add_argument("--root", default="artifacts/alphaagent/stacking", help="stacking run 根目录")
    p.add_argument("--fair-bench", type=float, default=DEFAULT_FAIR_BENCH,
                   help=f"bench 年化上限，超过即判过强（默认 {DEFAULT_FAIR_BENCH}）")
    p.add_argument("--down-bench", type=float, default=DEFAULT_DOWN_BENCH,
                   help=f"bench 年化下限，低于即判下跌（默认 {DEFAULT_DOWN_BENCH}）")
    p.add_argument("--min-folds", type=int, default=DEFAULT_MIN_FOLDS,
                   help=f"最低折数（默认 {DEFAULT_MIN_FOLDS}，见 docs §50.3）")
    p.add_argument("--csv", help="把全部 run 的判定结果写到 CSV")
    p.add_argument("--json", help="把全部 run 的判定结果写到 JSON")
    p.add_argument("--quiet", action="store_true", help="只输出 ADMIT 的 run id，每行一个")
    p.add_argument("--require-caliber", action="store_true",
                   help="只保留 `gate.ruler` 带复权+基准口径标签的 run（跨口径混算会被剔除）")
    args = p.parse_args(argv)

    if args.min_folds < 1:
        print("--min-folds 必须 >= 1", file=sys.stderr)
        return 2
    root = Path(args.root)
    if not root.is_dir():
        print(f"目录不存在: {root}", file=sys.stderr)
        return 2

    rows = collect(root, args.fair_bench, args.down_bench, args.min_folds)
    if not rows:
        print("没扫到任何 gate.enabled 的 report。", file=sys.stderr)
        return 1

    if args.require_caliber:
        kept = [r for r in rows if r["caliber"]["labeled"]]
        dropped = len(rows) - len(kept)
        if not kept:
            print(f"没有一条 run 带口径标签（{len(rows)} 个全被剔除）"
                  "——存量 report 的 `gate.ruler` 里没有 `adjust_corporate_actions` /"
                  " `bench_basis_cash`，只能重跑才拿得到。", file=sys.stderr)
            return 1
        print(f"按 --require-caliber 剔除 {dropped} 个口径未知的 run，保留 {len(kept)} 个。")
        rows = kept

    if args.quiet:
        for r in sorted(rows, key=lambda x: x["run"]):
            if r["state"] == "ADMIT":
                print(r["run"])
        return 0

    report(rows, args.min_folds, args.fair_bench, args.down_bench)

    if args.csv:
        fields = list(rows[0].keys())
        with open(args.csv, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"\nCSV 已写: {args.csv}")

    if args.json:
        Path(args.json).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"JSON 已写: {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
