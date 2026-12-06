# -*- coding: utf-8 -*-
"""对比两次 ML 组合 run 的**口径**与**读数**，回答「这两个数字为什么不一样」。

为什么需要这个脚本
    §70.62 定的规矩是「跨口径不得同表、不得换算」，可 corpus 里 96 份 `report.json`
    的 `gate` 段本来就带齐了口径（`ruler` / `eval_params` / `bench_metrics` /
    `thresholds`，缺陷 DL/CY/GN 陆续补齐的），却**没有任何工具把它读出来做差**
    —— 于是「A 的 +43.9% 和 B 的 +6.5% 谁更好」仍然靠肉眼比对 `run_id` 和记忆，
    而这恰恰是成熟项目（MLflow `runs compare` / qlib `recorder`）的标准能力。
    本脚本只做一件事：把两份 report 的同一批键摊开做差，并**明确判断这两条读数
    到底能不能比**。

判读规则（唯一真源，别在别处再写一份）
    · **口径段由清点表驱动**（`TRAIN_KEYS` / `WINDOW_FROM_TOP` / `GATE_SCALAR_KEYS`，§70.155）：
      ML 报告的口径在**顶层**（`folds`/`feature_names`/`scheme`/`time_isolation` …）与
      `gate` 的标量里，`gate.ruler` 只有 8/96 份有。手挑字段会把「工具自己没读」当成
      「语料没记」（纪律 102），`unknown_caliber_keys()` 就是那条守卫：出现既非口径、
      又没被显式忽略的键，就把键名打到 stderr。
    · `ruler` / `eval_params` / `fee_caliber` / `train` / `gate` 有差 ⇒ **口径不同**：读数可记录、
      不可同表、不可换算。
    · 某个口径段**两侧都缺** ⇒ **口径未知**（不是「相同」）：存量 run 不回填，
      只能重跑；判未知时同样禁止同表（纪律 163）。
    · 只有 `bench_metrics` / `metrics` 有差 ⇒ **口径相同**：差异是读数差异，可直接比。
    · `thresholds` 有差 ⇒ 口径相同但**判定线不同**，`passed` 不可直接比。
    · **窗口**（`window_start` / `nav_days` / `short_window` …）有差 ⇒ **不同裁决窗口**：
      读数同样不可同表，但成因是两次实验问的不是同一个问题（§70.153 / 纪律 164）。
      `ruler` 里的 `nav_path`（机器路径）与 4 个 `metrics` 副本不参与口径比较。

    `fee_caliber` 为什么单列一段（缺陷 IB，§70.152）：`ruler` / `eval_params` 里的
    `sell_cost` 是**入参**（万12.5 常数），而引擎在 `statutory_stamp_duty=True` 时
    会把它换成按日期解析的法定日程（2023-08-28 印花税减半 ⇒ 万7.5）。两条 run 的
    参数逐位相同、实际扣的钱不同；不做差这一格就会把它们判成「同口径可比」。

用法
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py <runA> <runB>
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py 20261206_121740 20261206_172139
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py --list          # 列最近 20 个 run
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py A B --json       # 机读
    .venv\\Scripts\\python.exe scripts\\diff_run_caliber.py --matrix        # 谁能和谁能同表

    `<runA>` 可以是 run_id（相对 `artifacts/alphaagent/stacking/`）、run 目录、
    或任意 `report.json` 路径。

退出码：0 = 口径相同（可直接比）；2 = 口径不同（禁止同表）；
4 = 不同裁决窗口（读数不可同表）；5 = 一侧缺记（口径段或判定线键：读数可比、
`passed` 不可比）；3 = 口径未知（两侧都缺口径段，禁止同表）；1 = 输入有问题。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "artifacts" / "alphaagent" / "stacking"

# 判定线段：口径相同但门槛不同 ⇒ `passed` 不可直接比
THRESHOLD_SECTION = "thresholds"
# 窗口段：裁决窗口不同 ⇒ 读数不可同表，但成因是「不同的窗口」不是「口径漂移」。
# 不单列出来的后果：任意两次 run 都会被判「口径不同」（每个 run 的 val 窗口本来不同），
# 工具第一次用就会被读成「什么都说不同」然后被忽略（§70.153 / 纪律 164）。
WINDOW_SECTION = "window"
# 派生读数段：`ruler` 里混着的 `metrics` 副本（证据见 DERIVED_READING_KEYS 注释）
DERIVED_SECTION = "ruler_derived"
# 读数段：这些键有差是**正常**的，就是我们要看的差异
READING_SECTIONS = ("metrics", "bench_metrics")
# run 级元数据（决定「同一批数据、同一份分数」的前提）
META_KEYS = (
    "run_id", "eval_mode", "label_days", "score_smooth", "blend_weight",
    "panel_start", "panel_end", "mining_end", "isolation",
)

# `ruler` / `eval_params` 里混着三类东西，必须分类后再做差（§70.153 / 纪律 164）。
# 证据：96 份存量 report 的 `ruler` 每个 run 有 30~31 个键，其中
#   · 窗口描述 5 个（window_start / window_end / window_days / nav_days / short_window）
#   · 派生读数 4 个（bench_annual / excess_sharpe / excess_sharpe_se /
#     excess_sharpe_noise_floor —— 这些是 `metrics` 的副本，被 `_ruler` 顺手记进来的）
#   · 机器路径 1 个（nav_path，两个 run 永远不同）
# 只有剩下的 ~20 个才是**口径旋钮**。混在一起做差的后果：任意两个窗口不同的 run
# 都会被判「口径不同」，提示里还列着 `bench_annual`（一个读数）——工具第一次用就
# 会被读成「这工具什么都说不同」，然后被忽略（与本工具要治的病同型）。
WINDOW_KEYS = frozenset({
    "window_start", "window_end", "window_days", "nav_days", "short_window",
})
# 派生读数：`metrics` 的副本，混在 `ruler` 里；它们的差异属于读数差异，不是口径差异
DERIVED_READING_KEYS = frozenset({
    "bench_annual", "excess_sharpe", "excess_sharpe_se", "excess_sharpe_noise_floor",
    "annual_return", "max_drawdown", "sharpe", "avg_daily_turnover",
})
# 机器路径：跨 run 永远不同，参与比较只会制造噪声
PATH_KEYS = frozenset({"nav_path"})

# ---------------------------------------------------------------- 口径清点表（纪律 102） ----------
# 为什么要有这张表：第一版 `_flat` 只读 `gate.ruler` / `gate.eval_params` / `gate.fee_caliber`
# 三段，于是 96 份存量 report 里只有 8 份「有口径」、结论是「4560 对没有一对能同表」——
# 那个结论有一半是**工具自己手挑字段**造成的：ML 报告的口径根本不在 `gate.ruler` 里，
# 而在顶层（`folds` / `feature_names` / `include_factors` / `scheme` / `split_models` …）
# 与 `gate` 的标量（`top_n` / `freq` / `selection_mode` / `selection_pct` / `capital`）。
# 凡是「口径在哪」靠手挑字段回答的，必然漏第 N+1 个；正确形态是清点表 + 未分类告警。
TRAIN_SECTION = "train"
GATE_SCALAR_SECTION = "gate"
# 只有这两段缺了才算「口径未知」：费用口径决定净值，`fee_caliber` 没有任何替代来源
# （§70.152）。其余段按「至少一侧记了就比」处理，否则 ML run 之间永远判不了。
REQUIRED_SECTIONS = ("fee_caliber",)

# 顶层训练口径：96/96 份 report 都有其中一部分（实测见 §70.154 的 key 清点）
TRAIN_KEYS = frozenset({
    "scheme", "split_models", "blend_weight", "per_frequency", "served_model",
    "folds", "feature_names", "include_factors", "n_features",
    "sample_step_days", "time_isolation", "eval_mode", "blind_test_isolated",
})
# 顶层窗口描述：它们定义「这次实验在问哪个问题」，与 `ruler.window_*` 同类（纪律 164）
WINDOW_FROM_TOP = ("panel_start", "panel_end", "mining_end", "label_days")
# `gate` 里的标量口径：只在 `gate.ruler` 缺失时作后备（纪律 116：口径唯一真源）
GATE_SCALAR_KEYS = frozenset({
    "top_n", "freq", "selection_mode", "selection_pct", "capital", "n_folds",
})
# 读数／明细／LLM 文本：跨 run 有差是正常的，**不参与口径判定**
IGNORED_TOP_KEYS = frozenset({
    "run_id", "oos_ic_blended", "fold_metrics", "decay_table", "feature_weights",
    "feature_contribution", "subset_curve", "score_smooth", "scheme_compare",
    "scheme_label", "dropped", "multi_path", "screening", "coverage",
    "judgement_resolution", "judgement_significance", "isolation",
    "llm_recommendation", "llm_summary", "llm_summary_error", "gate",
    # `scores_scope` 描述的是产物（scores.parquet 覆盖哪段、是否折外 OOS），跨 run 必然不同；
    # 它本身不是旋钮，但读数能不能同表要先看它 ⇒ 记录在案、不进口径位次（§70.156）
    "scores_scope",
})
IGNORED_GATE_KEYS = frozenset({
    "enabled", "passed", "fail_reasons", "diagnostics", "metrics", "bench_metrics",
    "capital", "thresholds", "ruler", "eval_params", "window",
    "top_n", "freq", "selection_mode", "selection_pct", "n_folds",
})

# 口径段（由上面的清点表派生，不再手挑）：任一键有差 ⇒ 读数不可比
CALIBER_SECTIONS = ("ruler", "eval_params", "fee_caliber", TRAIN_SECTION, GATE_SCALAR_SECTION)

_MISSING = object()

# 结论代码 → 进程退出码。`unknown_caliber` 必须与「不同口径」分开（纪律 163：
# 「没记过」与「记了且不同」是两件事），两者都禁止同表，但排查方向相反。
_EXIT_CODES = {
    "same_caliber": 0,
    "different_threshold": 2,
    "different_caliber": 2,
    "different_window": 4,
    "incomplete_caliber": 5,
    # 判定线段只有「缺键」没有「值不同」：`passed` 仍不可比，但成因是版本差不是调参（缺陷 FQ）
    "incomplete_threshold": 5,
    # 判定线段两侧都没落盘：`passed` 无从判断（与 `unknown_caliber` 同型）
    "unknown_threshold": 3,
    "unknown_caliber": 3,
}


def resolve_report(target: str, root: Path = DEFAULT_ROOT) -> Path:
    """把 run_id / 目录 / report.json 路径统一解成一个现存的 report.json。"""
    p = Path(target)
    if p.is_file():
        return p
    if p.is_dir():
        cand = p / "report.json"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"{p} 下没有 report.json")
    cand = root / target / "report.json"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"找不到 run：{target}（试过 {p} 与 {cand}）")


def load_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 不是 report 字典")
    return data


def _gate(rep: dict[str, Any]) -> dict[str, Any]:
    gate = rep.get("gate")
    return gate if isinstance(gate, dict) else {}


def _split_mixed(sec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """把 `ruler` / `eval_params` 拆成 `(旋钮, 窗口, 派生读数)`，路径键丢弃。

    不拆的后果（§70.153）：`nav_path` 跨 run 永远不同、`bench_annual` 本身就是读数
    ⇒ 任何两次对比都"有口径差"，提示里还列着读数键 ⇒ 工具会被读成"什么都说不同"。
    """
    knobs: dict[str, Any] = {}
    window: dict[str, Any] = {}
    derived: dict[str, Any] = {}
    for key, value in sec.items():
        if key in PATH_KEYS:
            continue
        if key in WINDOW_KEYS:
            window[key] = value
        elif key in DERIVED_READING_KEYS:
            derived[key] = value
        else:
            knobs[key] = value
    return knobs, window, derived


def _digest(value: Any) -> Any:
    """列表/字典型口径压成「长度#摘要」：`[384 项]` 做差只能看出长度变了。

    `feature_names` / `include_factors` / `folds` / `time_isolation` 都是这种形态，
    只比长度会漏「换了两个因子、名数不变」这一类真实口径漂移。
    """
    if not isinstance(value, (list, tuple, dict)):
        return value
    blob = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return f"{len(value)}#{hashlib.sha1(blob.encode('utf-8')).hexdigest()[:12]}"


def _flat(rep: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """把两份 report 压成同一层：段名 -> {键: 值}。

    `ruler` / `eval_params` / `fee_caliber` / `thresholds` / `metrics` /
    `bench_metrics` 都在 `gate` 段里；run 级元数据单独成段 `meta`。缺段返回空字典，
    **不返回 None**（否则下游要判两种「没有」）。

    `ruler` / `eval_params` 里的窗口描述与派生读数被拆到 `window` / `ruler_derived`
    两段（§70.153，纪律 164）：前者的差异是「不同裁决窗口」，后者的差异是「读数」，
    两者都不是口径旋钮，混在 `ruler` 里会让工具的结论失真。

    顶层训练口径进 `train` 段、`gate` 标量口径进 `gate` 段（见口径清点表）：
    只读 `gate.ruler` 会让 ML 报告被判成「没有口径」，那是工具的手挑字段缺陷。
    """
    gate = _gate(rep)
    out: dict[str, dict[str, Any]] = {}
    for name in (*CALIBER_SECTIONS, THRESHOLD_SECTION, *READING_SECTIONS):
        sec = gate.get(name)
        out[name] = dict(sec) if isinstance(sec, dict) else {}
    out[TRAIN_SECTION] = {k: _digest(rep[k]) for k in TRAIN_KEYS if k in rep}
    # `gate` 标量只在 `ruler` 缺失时作后备：两处都记会有同一个旋钮的两行差（纪律 116）
    out[GATE_SCALAR_SECTION] = ({} if out["ruler"] else
                                {k: gate[k] for k in GATE_SCALAR_KEYS if k in gate})
    window: dict[str, Any] = {k: rep[k] for k in WINDOW_FROM_TOP if k in rep}
    if isinstance(gate.get("window"), dict):
        window.update(gate["window"])
    derived: dict[str, Any] = {}
    for name in ("ruler", "eval_params"):
        knobs, win, der = _split_mixed(out[name])
        out[name] = knobs
        window.update(win)
        derived.update(der)
    out[WINDOW_SECTION] = window
    out[DERIVED_SECTION] = derived
    out["meta"] = {k: rep[k] for k in META_KEYS if k in rep}
    return out


def unknown_caliber_keys(rep: dict[str, Any]) -> list[str]:
    """清点表的守卫（纪律 102）：report 里出现「既不是口径、也没被显式忽略」的键就报出来。

    没有这条守卫，下次上游给 report 加一个决定读数的字段（比如新的样本切法），
    工具会**静默**把它当读数忽略掉，然后照旧给出 `same_caliber`。
    """
    top = set(rep) - IGNORED_TOP_KEYS - TRAIN_KEYS - set(WINDOW_FROM_TOP) \
        - set(META_KEYS) - {"gate"}
    gate = set(_gate(rep)) - IGNORED_GATE_KEYS - set(CALIBER_SECTIONS) \
        - {THRESHOLD_SECTION, *READING_SECTIONS, GATE_SCALAR_SECTION}
    return sorted(top) + [f"gate.{k}" for k in sorted(gate)]


def diff_section(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """逐键做差，返回 `(键, A 值, B 值)`；缺键用 `_MISSING` 而不是 None（纪律 134）。"""
    rows: list[tuple[str, Any, Any]] = []
    for key in sorted(set(a) | set(b)):
        va = a.get(key, _MISSING)
        vb = b.get(key, _MISSING)
        if va is _MISSING or vb is _MISSING or va != vb:
            rows.append((key, va, vb))
    return rows


def _fmt(value: Any) -> str:
    if value is _MISSING:
        return "—"
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return f"[{len(value)} 项]"
    if isinstance(value, dict):
        return f"{{{len(value)} 键}}"
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "…"


def unknown_sections(flat_a: dict[str, dict[str, Any]],
                     flat_b: dict[str, dict[str, Any]]) -> list[str]:
    """两侧**都缺**的口径段：口径未知，不是「口径相同」（纪律 163）。

    为什么必须单独一条：存量 96 份 report 里 `fee_caliber` 恒缺（§70.152 之前没落过），
    两侧都是 `{}` ⇒ 逐键做差得到「无差异」⇒ 判成 `same_caliber`，
    把「没人记过」读成「两边一致」。这正是本工具存在的那个病（纪律 161）。

    只对 `REQUIRED_SECTIONS` 判：`fee_caliber` 决定净值且无替代来源，缺它就是不知道；
    而 `ruler` 缺 + `train` 有是**正常形态**（ML 报告的口径在顶层），不能据此判未知。
    """
    return [s for s in REQUIRED_SECTIONS if not flat_a.get(s) and not flat_b.get(s)]


def one_side_absent(flat_a: dict[str, dict[str, Any]],
                    flat_b: dict[str, dict[str, Any]]) -> list[str]:
    """只有一侧记了口径的段：不是「不同」，是「一侧没记」（纪律 163 的第二形态）。

    实测 96 份存量 report：`ruler` / `eval_params` 只有 **8 份**有，`fee_caliber` **0 份**
    ⇒ 绝大多数跨 run 对比里，一侧的段根本不存在。逐键做差会把「另一侧整段缺失」写成
    「这 20 个键都不同」，读者会去追根本不存在的口径漂移。
    """
    return [s for s in CALIBER_SECTIONS
            if bool(flat_a.get(s)) != bool(flat_b.get(s))]


def threshold_gap(a: dict[str, Any], b: dict[str, Any]
                  ) -> tuple[list[tuple[str, Any, Any]], list[str], list[str]]:
    """把 `thresholds` 段的差异拆成「值不同」与「只有一侧记了」（缺陷 FQ）。

    为什么必须拆：判定线段是**会随代码长出新键**的段（`min_invested_ratio`、
    `max_excess_drawdown`、`max_avg_daily_turnover_caliber` 都是后来补的）。
    `diff_section` 把「某键只在一侧存在」与「两侧都有值但不同」都写成同一行差异，
    于是**旧 run × 新 run 恒被读成「判定线不同」**——而实际生效的判定线可能一字不差，
    排查的人会去追一个不存在的调参动作（这正是纪律 163 在整段层面的病，段内没有治）。

    返回 `(值不同的行, 只有 A 记了的键, 只有 B 记了的键)`。缺键用键名而不是 `_MISSING`
    ——调用方要拿它去查「这个键是哪一版加的」。
    """
    rows: list[tuple[str, Any, Any]] = []
    only_a: list[str] = []
    only_b: list[str] = []
    for key in sorted(set(a) | set(b)):
        if key not in a:
            only_b.append(key)
        elif key not in b:
            only_a.append(key)
        elif a[key] != b[key]:
            rows.append((key, a[key], b[key]))
    return rows, only_a, only_b


def threshold_inventory(flat_list: list[tuple[str, dict[str, dict[str, Any]]]]
                        ) -> dict[str, Any]:
    """跨 run 清点每个判定线键的出现次数（新旧键清点表）。

    用途：`A vs B` 判成「缺键」之后，立刻要回答的下一问是「这个键是哪一版开始记的」。
    没有这张表就只能猜；有了它，缺键立刻变成「A 是旧版（少 N 个键），重跑 A」而不是
    「口径漂移」。按出现次数降序输出，附每个键**最近一次**出现的 run。
    """
    seen: Counter[str] = Counter()
    last: dict[str, str] = {}
    per_run: list[tuple[str, int]] = []
    for name, flat in flat_list:
        sec = flat.get(THRESHOLD_SECTION) or {}
        seen.update(sec.keys())
        for key in sec:
            last[key] = name
        per_run.append((name, len(sec)))
    return {"n": len(flat_list), "counts": seen, "last_seen": last,
            "per_run": per_run}


def format_inventory(inv: dict[str, Any]) -> str:
    n = inv["n"]
    lines = [f"判定线键清点（{n} 个 run）：键 / 出现次数 / 最近一次出现的 run", ""]
    for key, count in inv["counts"].most_common():
        lines.append(f"  {key:34s} {count:3d}/{n}   {inv['last_seen'].get(key, '')}")
    old = [(name, k) for name, k in inv["per_run"] if k < max(
        (c for _n, c in inv["per_run"]), default=0)]
    if old:
        lines.append("")
        lines.append("记的键少于当前最多者的 run（这些 run 的 `passed` 与新 run 不可直接比）：")
        for name, k in old[:20]:
            lines.append(f"  {name:34s} {k} 个键")
    return "\n".join(lines)


def verdict(diffs: dict[str, list[tuple[str, Any, Any]]],
            flat_a: dict[str, dict[str, Any]] | None = None,
            flat_b: dict[str, dict[str, Any]] | None = None) -> tuple[str, list[str]]:
    """判读：口径是否相同。返回 `(结论代码, 说明行)`。

    结论代码是机读的（`same_caliber` / `different_caliber` / `incomplete_caliber` /
    `different_threshold` / `different_window` / `unknown_caliber`），说明行是给人看的。
    **口径不同时不给「谁更好」**——那不是本脚本能回答的问题。

    「不可比」按成因分三档（纪律 165）：`different_caliber`（两边都记了、确实不同）＞
    `incomplete_caliber`（一边记了、一边没记）＞ `unknown_caliber`（两边都没记）。
    三档都禁止同表，但排查动作完全不同：改参数 / 重跑缺的那条 / 两边都得重跑。
    """
    notes: list[str] = []
    have_flats = flat_a is not None and flat_b is not None
    one_side = one_side_absent(flat_a or {}, flat_b or {}) if have_flats else []
    caliber_diff = {s: (diffs.get(s) or []) for s in CALIBER_SECTIONS
                    if s not in one_side}
    if any(caliber_diff.values()):
        for name, rows in caliber_diff.items():
            if rows:
                notes.append(f"{name} 有 {len(rows)} 处不同：{', '.join(r[0] for r in rows)}")
        notes.append(
            "结论：**口径不同** ⇒ 两条读数可以记录，不可同表比较、不可换算"
            "（§70.62 纪律；换算会把窗口内送转/ST/基准边界混成常数偏移）")
        return "different_caliber", notes
    if one_side:
        absent = unknown_sections(flat_a or {}, flat_b or {})
        if absent:
            notes.append(f"必记口径段两侧都缺：{', '.join(absent)} ⇒ **口径未知**，"
                         "既不能判同口径也不能判不同口径")
            notes.append(
                "结论：**口径未知** ⇒ 不得同表、也不得下「哪个更好」的结论；"
                "存量 run 不回填（§70.152 / 纪律 163），要判只能重跑并落全口径段")
            return "unknown_caliber", notes
        notes.append(f"口径段只有一侧有：{', '.join(one_side)}"
                     "（另一侧整段没落盘）⇒ **不是「口径不同」，是「无从比较」**")
        notes.append(
            "结论：**口径缺记** ⇒ 不得同表；处置是重跑缺记的那条并落全口径段，"
            "不要去追「参数哪里不一样」——那 20 个键在另一侧根本不存在（纪律 163）")
        return "incomplete_caliber", notes
    absent = unknown_sections(flat_a or {}, flat_b or {})
    if absent:
        notes.append(f"口径段两侧都缺：{', '.join(absent)} ⇒ **口径未知**，"
                     "既不能判同口径也不能判不同口径")
        notes.append(
            "结论：**口径未知** ⇒ 不得同表、也不得下「哪个更好」的结论；"
            "存量 run 不回填（§70.152 / 纪律 163），要判只能重跑并落全口径段")
        return "unknown_caliber", notes
    window_rows = diffs.get(WINDOW_SECTION) or []
    if window_rows:
        notes.append(f"窗口不同：{', '.join(r[0] for r in window_rows)}"
                     "（裁决窗口是读数的主语之一，窗口不同 ⇒ 年化/夏普不可同表）")
        notes.append(
            "结论：**不同裁决窗口** ⇒ 读数可记录、不可同表；"
            "这不是口径缺陷，是两次实验问的不是同一个问题")
        return "different_window", notes
    threshold_rows = diffs.get(THRESHOLD_SECTION) or []
    if have_flats and not ((flat_a.get(THRESHOLD_SECTION) or {})
                           or (flat_b.get(THRESHOLD_SECTION) or {})):
        # 两侧都没有判定线：逐键做差得到「无差异」⇒ 会一路走到「判定线均相同」。
        # 这与 §70.152 的 `fee_caliber` 同型（纪律 161：没人记过 ≠ 两边一致）。
        notes.append("判定线段两侧都没落盘 ⇒ **判定线未知**，`passed` 不可比、也不可判「相同」")
        notes.append("结论：**判定线未知** ⇒ 读数可比，但任何 `passed` 结论都不成立；"
                     "存量 run 不回填，要判只能重跑并落 thresholds")
        return "unknown_threshold", notes
    if threshold_rows and have_flats:
        thr_rows, only_a, only_b = threshold_gap(flat_a.get(THRESHOLD_SECTION) or {},
                                                flat_b.get(THRESHOLD_SECTION) or {})
        if thr_rows:
            notes.append(f"thresholds 有 {len(thr_rows)} 处**值不同**："
                         + ", ".join(r[0] for r in thr_rows))
            if only_a or only_b:
                notes.append("另有键只有一侧记了（版本差，不是调参）："
                             f"A 独有 {', '.join(only_a) or '—'}；"
                             f"B 独有 {', '.join(only_b) or '—'}")
            notes.append("结论：口径相同、**判定线不同** ⇒ 读数可直接比，`passed` 不可直接比")
            return "different_threshold", notes
        notes.append("thresholds 的差异**全是缺键、没有一处值不同**："
                     f"A 独有 {', '.join(only_a) or '—'}；B 独有 {', '.join(only_b) or '—'}")
        notes.append(
            "结论：**判定线缺记**（旧版 report 少落键）⇒ 读数可比，但两边的 `passed` "
            "是在不同判定表下得出的，不得直接比；处置是重跑旧的那条，"
            "不要去追「参数哪里不一样」——那些键在另一侧根本不存在（纪律 163 的段内形态）")
        return "incomplete_threshold", notes
    if threshold_rows:
        notes.append(f"thresholds 有 {len(threshold_rows)} 处不同："
                     + ", ".join(r[0] for r in threshold_rows))
        notes.append("结论：口径相同、**判定线不同** ⇒ 读数可直接比，`passed` 不可直接比")
        return "different_threshold", notes
    notes.append("结论：口径与判定线均相同 ⇒ 读数差异可直接比较")
    derived_rows = diffs.get(DERIVED_SECTION) or []
    if derived_rows:
        notes.append(
            f"注意：`ruler` 里那 {len(derived_rows)} 个派生读数也不同"
            f"（{', '.join(r[0] for r in derived_rows)}）——同窗口同口径下它们本该相同，"
            "除非两次用的不是同一份分数（本工具不判分数是否同一份）")
    return "same_caliber", notes


def build_diff(rep_a: dict[str, Any], rep_b: dict[str, Any]) -> dict[str, Any]:
    flat_a, flat_b = _flat(rep_a), _flat(rep_b)
    sections = sorted(set(flat_a) | set(flat_b))
    diffs = {name: diff_section(flat_a.get(name, {}), flat_b.get(name, {})) for name in sections}
    code, notes = verdict(diffs, flat_a, flat_b)
    return {"verdict": code, "notes": notes, "diffs": diffs,
            "absent": unknown_sections(flat_a, flat_b)}


def format_report(diff: dict[str, Any], name_a: str, name_b: str) -> str:
    lines = [f"A = {name_a}", f"B = {name_b}", ""]
    absent = set(diff.get("absent") or ())
    for section, rows in diff["diffs"].items():
        if not rows:
            lines.append(f"[{section}] " + ("两侧都缺 ⇒ 口径未知" if section in absent
                                            else "无差异（0）"))
            continue
        lines.append(f"[{section}] {len(rows)} 处不同")
        for key, va, vb in rows:
            lines.append(f"  {key:26s} A={_fmt(va):24s} B={_fmt(vb)}")
    lines.append("")
    lines.extend(f"· {n}" for n in diff["notes"])
    return "\n".join(lines)


def _list_runs(root: Path, limit: int = 20) -> list[str]:
    if not root.is_dir():
        return []
    runs = sorted((p for p in root.iterdir() if (p / "report.json").is_file()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in runs[:limit]]


def _escape_pipes(text: str) -> str:
    """输出常被贴进 markdown 报告，`|` 会打散表格列，统一换成 `/`。"""
    return text.replace("|", "/")


def comparability_matrix(flat_list: list[tuple[str, dict[str, dict[str, Any]]]]) -> dict[str, Any]:
    """两两比较一批 run，给出「谁和谁能同表」。

    为什么需要它：单次 `A vs B` 只能回答一对，而真实决策是「在一堆 run 里挑」——
    那正是 §70.26 DSR 说的多重比较场景。先把**同口径簇**划出来，簇内才谈读数比较；
    跨簇的读数不是「差不多」，是**不可换算**（§70.62）。

    `key_counts` 是行动项：口径不同时最常差的那几个键，就是「要对齐什么才能比」。
    `near_miss` 是同一件事的个体版：差异键最少的那几对，只要把那两三个键对齐，
    就能凑出第一个可同表的簇（存量语料里这个列表是「下一步该重跑哪两条」的答案）。
    """
    codes: dict[tuple[str, str], str] = {}
    key_counts: Counter[str] = Counter()
    absent_counts: Counter[str] = Counter()
    coverage: Counter[str] = Counter()
    threshold_gap_counts: Counter[str] = Counter()
    near_miss: list[tuple[int, str, str, tuple[str, ...]]] = []
    for _name, flat in flat_list:
        for section in CALIBER_SECTIONS:
            if flat.get(section):
                coverage[section] += 1
        if flat.get(THRESHOLD_SECTION):
            coverage[THRESHOLD_SECTION] += 1
    n = len(flat_list)
    for i in range(n):
        name_a, flat_a = flat_list[i]
        for j in range(i + 1, n):
            name_b, flat_b = flat_list[j]
            sections = sorted(set(flat_a) | set(flat_b))
            diffs = {s: diff_section(flat_a.get(s, {}), flat_b.get(s, {}))
                     for s in sections}
            code, _notes = verdict(diffs, flat_a, flat_b)
            codes[(name_a, name_b)] = code
            if code == "different_caliber":
                blocking: list[str] = []
                for section in CALIBER_SECTIONS:
                    for key, _va, _vb in diffs.get(section) or []:
                        key_counts[f"{section}.{key}"] += 1
                        blocking.append(f"{section}.{key}")
                near_miss.append((len(blocking), name_a, name_b, tuple(blocking[:6])))
            elif code == "unknown_caliber":
                for section in unknown_sections(flat_a, flat_b):
                    absent_counts[section] += 1
            elif code == "incomplete_threshold":
                _rows, only_a, only_b = threshold_gap(
                    flat_a.get(THRESHOLD_SECTION) or {}, flat_b.get(THRESHOLD_SECTION) or {})
                for key in (*only_a, *only_b):
                    threshold_gap_counts[key] += 1
    near_miss.sort(key=lambda row: (row[0], row[1], row[2]))
    return {"n": n, "codes": codes, "key_counts": key_counts,
            "absent_counts": absent_counts, "coverage": coverage,
            "threshold_gap_counts": threshold_gap_counts,
            "near_miss": near_miss[:12],
            "clusters": _clusters([name for name, _ in flat_list], codes)}


def _clusters(names: list[str], codes: dict[tuple[str, str], str]) -> list[list[str]]:
    """并查集：`same_caliber` 是等价关系（同一批键全等），簇内可两两同表。"""
    parent = {name: name for name in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), code in codes.items():
        if code != "same_caliber":
            continue
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(find(name), []).append(name)
    return sorted((sorted(g) for g in groups.values()), key=len, reverse=True)


def format_matrix(matrix: dict[str, Any], top_keys: int = 12) -> str:
    codes = matrix["codes"]
    clusters = matrix["clusters"]
    tally = Counter(codes.values())
    pairs = len(codes)
    lines = [f"run 数 {matrix['n']}，两两比较 {pairs} 对", ""]
    coverage = matrix.get("coverage") or Counter()
    lines.append("口径登记覆盖率（有多少个 run 真的落了这一段）：")
    for section in (*CALIBER_SECTIONS, THRESHOLD_SECTION):
        lines.append(f"  {section:34s} {coverage.get(section, 0)}/{matrix['n']}")
    lines.append("")
    lines.append("结论分布：" + " / ".join(
        f"{code} {tally.get(code, 0)}" for code in
        ("same_caliber", "different_threshold", "incomplete_threshold",
         "different_window", "different_caliber", "incomplete_caliber",
         "unknown_caliber")))
    multi = [c for c in clusters if len(c) > 1]
    lines.append("")
    lines.append(f"同口径簇 {len(multi)} 个（簇内两两可同表；跨簇不可换算）：")
    for idx, group in enumerate(multi, 1):
        lines.append(f"  #{idx}（{len(group)} 个）{', '.join(group)}")
    if not multi:
        lines.append("  ——（没有任何两个 run 口径相同：所有跨 run 读数都不可同表）")
    closest = matrix.get("near_miss") or []
    if closest:
        lines.append("")
        lines.append("最接近可同表的几对（差异键最少 ⇒ 重跑对齐它们就能得到第一个簇）：")
        for count, a, b, keys in closest[:6]:
            lines.append(f"  {count:2d} 处  {a}  ×  {b}")
            lines.append(f"        {', '.join(keys)}")
    keys = matrix["key_counts"].most_common(top_keys)
    if keys:
        lines.append("")
        lines.append("要把口径对齐，最常不同的键（出现在多少对里）：")
        for key, count in keys:
            lines.append(f"  {key:34s} {count}")
    absent = matrix.get("absent_counts") or Counter()
    if absent:
        lines.append("")
        lines.append("「口径未知」的成因（哪一段两侧都没落盘，出现在多少对里）：")
        for section, count in absent.most_common():
            lines.append(f"  {section:34s} {count}"
                         + ("   ⇒ 只能重跑，补不上去" if section == "fee_caliber" else ""))
    gap = matrix.get("threshold_gap_counts") or Counter()
    if gap:
        lines.append("")
        lines.append("「判定线缺记」的成因（哪些门槛键只有一侧有，出现在多少对里）：")
        for key, count in gap.most_common():
            lines.append(f"  {key:34s} {count}")
        lines.append("  ⇒ 这些键是后来才补落盘的，旧 run 的 `passed` 与新 run 不可直接比；"
                     "重跑旧的即可，不要去追参数漂移")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="对比两次 run 的口径与读数")
    ap.add_argument("run_a", nargs="?", help="run_id / run 目录 / report.json")
    ap.add_argument("run_b", nargs="?", help="同上")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="run 根目录")
    ap.add_argument("--list", action="store_true", help="列出最近的 run 后退出")
    ap.add_argument("--matrix", action="store_true",
                    help="两两比较最近 N 个 run，划出「谁和谁能同表」（不传 runA/runB）")
    ap.add_argument("--limit", type=int, default=20, help="--matrix 取最近多少个 run")
    ap.add_argument("--inventory", action="store_true",
                    help="清点最近的 run 各自落了哪些判定线键（新旧键清点表，缺陷 FQ）")
    ap.add_argument("--json", action="store_true", help="机读输出")
    args = ap.parse_args(argv)
    root = Path(args.root)

    if args.inventory:
        names = _list_runs(root, limit=max(args.limit, 2))
        if not names:
            print(f"{root} 下没有 run（report.json 全缺）", file=sys.stderr)
            return 1
        flat_list = [(name, _flat(load_report(resolve_report(name, root))))
                     for name in names]
        inv = threshold_inventory(flat_list)
        if args.json:
            print(json.dumps({"n": inv["n"],
                              "counts": dict(inv["counts"].most_common()),
                              "last_seen": inv["last_seen"],
                              "per_run": inv["per_run"]}, ensure_ascii=False, indent=2))
        else:
            print(_escape_pipes(format_inventory(inv)))
        return 0

    if args.matrix:
        names = _list_runs(root, limit=args.limit)
        if len(names) < 2:
            print(f"{root} 下不足 2 个 run（report.json）", file=sys.stderr)
            return 1
        unknown: Counter[str] = Counter()
        flat_list = []
        for name in names:
            rep = load_report(resolve_report(name, root))
            unknown.update(unknown_caliber_keys(rep))
            flat_list.append((name, _flat(rep)))
        matrix = comparability_matrix(flat_list)
        if unknown:
            print("警告: report 里有既非口径也未被显式忽略的键（清点表要补，纪律 102）："
                  + ", ".join(f"{k}×{v}" for k, v in unknown.most_common(12)),
                  file=sys.stderr)
        if args.json:
            print(json.dumps({
                "n": matrix["n"],
                "pairs": len(matrix["codes"]),
                "verdicts": {f"{a}|{b}": c for (a, b), c in matrix["codes"].items()},
                "clusters": [g for g in matrix["clusters"] if len(g) > 1],
                "key_counts": dict(matrix["key_counts"].most_common()),
                "absent_counts": dict((matrix.get("absent_counts") or Counter()).most_common()),
                "threshold_gap_counts": dict(
                    (matrix.get("threshold_gap_counts") or Counter()).most_common()),
                "coverage": dict(matrix.get("coverage") or {}),
            }, ensure_ascii=False, indent=2))
        else:
            print(_escape_pipes(format_matrix(matrix)))
        return 0

    if args.list or not (args.run_a and args.run_b):
        runs = _list_runs(root)
        if not runs:
            print(f"{root} 下没有 run（report.json 全缺）", file=sys.stderr)
            return 1
        print("最近的 run（新→旧）：")
        for name in runs:
            print(f"  {name}")
        if not (args.run_a and args.run_b):
            print("\n用法：diff_run_caliber.py <runA> <runB>", file=sys.stderr)
            return 1 if not args.list else 0

    try:
        path_a = resolve_report(args.run_a, root)
        path_b = resolve_report(args.run_b, root)
        rep_a, rep_b = load_report(path_a), load_report(path_b)
        diff = build_diff(rep_a, rep_b)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    unknown = unknown_caliber_keys(rep_a) + unknown_caliber_keys(rep_b)
    if unknown:
        print("警告: report 里有既非口径也未被显式忽略的键（清点表要补，纪律 102）："
              + ", ".join(sorted(set(unknown))), file=sys.stderr)

    if args.json:
        payload = {
            "a": str(path_a), "b": str(path_b), "verdict": diff["verdict"],
            "notes": diff["notes"],
            "absent": diff.get("absent") or [],
            "diffs": {s: [[k, None if va is _MISSING else va,
                           None if vb is _MISSING else vb] for k, va, vb in rows]
                      for s, rows in diff["diffs"].items()},
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(_escape_pipes(format_report(diff, path_a.parent.name, path_b.parent.name)))

    return _EXIT_CODES.get(diff["verdict"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
