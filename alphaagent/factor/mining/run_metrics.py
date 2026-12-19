"""AlphaAgent run 量化指标与 Scorecard 计分卡：离线解析（脚本/API）与挖掘循环内实时累计共用。

单一实现两处复用：
- compute_run_metrics(run_id, run_dir)：从 run_*.jsonl + steps.log 全量解析；
- generate_scorecard(run_id, run_dir, summary_dict=None)：产出结构化 scorecard.json；
- new_live_state / observe_event / build_metrics_snapshot：挖掘循环内维护实时累计器。
"""
from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from core.atomicio import atomic_write_text

from alphaagent.factor.mining.infra.registry_io import (
    REVIEW_STATUS_APPROVE,
    REVIEW_STATUS_REJECT,
    REVIEW_STATUS_REVISE,
    normalize_review_stage,
    normalize_review_status,
)
from alphaagent.factor.mining.toolresults import resolve_tool_result_rows
from alphaagent.factor.mining.submit_verdict import derive_submit_verdict
# 缺陷 OY（§70.289）：缓存命中率读/写两侧的唯一实现（三份实现曾给出互斥的第三态）。
from alphaagent.factor.mining.usage import cache_hit_rate, run_token_totals
from alphaagent.factor.mining import eval_counts
# 缺陷 PH（§70.298）：样本外过拟合审计的读侧唯一实现（状态词表 + 三态判决）。
from alphaagent.factor.mining import overfit_audit

LLM_TOKENS_PER_SECOND = 55.0  # 生成速度估计，用于把输出 tokens 折算成墙钟分钟
MIN_COMBOS_PER_DAY = 30  # 保留给未来逐日指标用；此处仅占位语义对齐


def _parse_ts(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None


def _iter_run_events(run_dir: Path) -> list[dict]:
    events: list[dict] = []
    for f in sorted(run_dir.glob("run_*.jsonl")):
        if "messages" in f.name or "summary" in f.name:
            continue
        for line in f.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    events.sort(key=lambda e: e.get("ts") or "")
    return events


# ── 轮数（缺陷 PA，docs §70.291）────────────────────────────────────────
# `scorecard.summary.total_turns` 修前读的是 `s.get("turns_completed") or m["llm_calls"] or 0`：
# ①`turns_completed` 这份语料里**没有任何写入点**（174 份 `run_summary.json` 的键名普查里
# 一次都没出现，全仓 grep 也只命中这一处读点）⇒ 回落分支恒被走，字段名写着「轮」、值是
# 「模型调用次数」；②两个量在真语料上差一个量级（245 个 run 的 `usage` 事件数 ÷ 轨迹里的
# 轮数：p50 **6.27**、p75 **11.0**、max **77.4**，只有 3/245 相等）；③`or` 还会把「量到了、
# 就是 0 轮」换成调用次数。修法：轮数从轨迹的 `turn` 事件自己数（唯一实现），读数与出处
# 一起落盘，`llm_calls` 作为**另一个量**单独列，两个量不再共用一格。
TURNS_SOURCE_SUMMARY = "summary_turns_completed"
TURNS_SOURCE_EVENTS = "events_observed"
TURNS_SOURCE_UNMEASURED = "unmeasured"


def _turn_ids(events: list[dict]) -> set[int]:
    """轨迹里出现过的轮次编号集合（`turn` 从 0 起、同一轮内多次工具调用同号）。

    `bool`/`str`/`None` 都不是轮次编号——`isinstance(True, int)` 为真是已知坑（纪律 280），
    这里先排除再认。
    """
    ids: set[int] = set()
    for e in events:
        t = e.get("turn")
        if isinstance(t, int) and not isinstance(t, bool) and t >= 0:
            ids.add(t)
    return ids


def turns_observed(events: list[dict]) -> int | None:
    """这一份轨迹里出现过几轮；一个 `turn` 事件都没有 ⇒ `None`（没测到，不是 0 轮）。"""
    ids = _turn_ids(events)
    return len(ids) if ids else None


def resolve_total_turns(
    summary_turns: Any,
    observed: int | None,
) -> tuple[int | None, str]:
    """决定 `total_turns` 读数与它的出处（三态，`or` 一律不参与）。

    优先级：`run_summary.json` 的 `turns_completed`（若将来真有写入方，它是「完成」的权威口径）
    → 轨迹里数出来的轮数（在途轮次也算，故只是上界）→ `None`。`0` 是**合法读数**，
    与「没测到」严格分开（纪律 377）。
    """
    v = summary_turns
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            iv = int(v)
        except (TypeError, ValueError, OverflowError):
            iv = None
        if iv is not None and iv >= 0 and float(v) == float(iv):
            return iv, TURNS_SOURCE_SUMMARY
    if isinstance(observed, int) and not isinstance(observed, bool) and observed >= 0:
        return observed, TURNS_SOURCE_EVENTS
    return None, TURNS_SOURCE_UNMEASURED


# ── 失败原因归一化（缺陷 OZ，docs §70.290）──────────────────────────────
# `fail=[...]` 里的元素在仓里有两种形状：**判据名**（`ic` / `icir` / `max_drawdown`）
# 和**人读的句子**（`avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly；…组合
# 换手过高，实盘不可交付)`）。直方图要的是「同一判据聚到同一格」，句子不是键。
# 真语料实测：245 个 run / 246 份 `steps.log` 里 stage_one 的 `fail=[...]` 原文有
# **191 个不同值**，而判据只有 8 个（`ic` 79 / `icir` 217 / `cs_autocorr` 18 /
# `max_cs_corr` 17 / `coverage` 3 / 换手类 224 / 分箱塌缩 23 …）；按逗号切分还会把
# 一句话切两半（`组合日单边换手过高，实盘不可交付)` 38 次）。
REASON_UNPARSED_KEY = "unparsed_reason"
_REASON_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
# 存量句子没有前导键名 ⇒ 按关键字归位（宁可按已知判据收口，也不许留 191 个桶）。
_LEGACY_REASON_HINTS: tuple[tuple[str, str], ...] = (
    ("换手", "avg_daily_side_turnover"),
    ("塌缩", "decile_collapse_ratio"),
    ("分箱", "decile_bins"),
)


def _split_fail_list(raw: str) -> list[str]:
    """按**顶层**逗号切分 `fail=[...]` 的括号内容（括号内的逗号不切）。

    修前是裸 `raw.split(",")`：`avg_daily_side_turnover=0.81 > 0.65 (
    rebalance_freq=weekly, 组合日单边换手过高，实盘不可交付)` 被切成一段「丢了下半句
    的裸读数」＋一段「丢了读数的裸句子」，两段各占直方图一格。
    """
    out: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in str(raw or ""):
        if ch in "(（":
            depth += 1
        elif ch in ")）":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    out.append("".join(buf))
    return out


def normalize_fail_reason(reason: Any) -> str:
    """把一条失败 reason 归一成**判据名**（可枚举、可聚合）。

    - 以键名开头的（`ic` / `icir` / `cs_autocorr` / `avg_daily_side_turnover=0.81 > …` /
      `cs_autocorr<0.18`）⇒ 取前导键名；
    - 存量人读句子（`组合日单边换手过高，实盘不可交付)`）⇒ 按 `_LEGACY_REASON_HINTS`
      归位到已知判据；
    - 两条都不命中 ⇒ `unparsed_reason`（**计数可见**，不许静默丢弃，纪律 226）。
    """
    text = str(reason or "").strip().strip("'\"")
    if not text:
        return ""
    m = _REASON_KEY_RE.match(text)
    if m:
        return m.group(0)
    for hint, judge in _LEGACY_REASON_HINTS:
        if hint in text:
            return judge
    return REASON_UNPARSED_KEY


def _count_reasons(hist: dict[str, int], raw: str) -> None:
    for piece in _split_fail_list(raw):
        judge = normalize_fail_reason(piece)
        if judge:
            hist[judge] = hist.get(judge, 0) + 1


def _parse_steps(run_dir: Path) -> tuple[dict, dict, dict]:
    """steps.log → (漏斗判定, gate 失败原因分布, stage_one 失败原因分布)。"""
    stage: dict[str, int] = {
        "stage_one_pass": 0,
        "stage_one_fail": 0,
        "ortho_pass": 0,
        "ortho_fail": 0,
        "stage_two_pass": 0,
        "stage_two_fail": 0,
        "gate_pass": 0,
        "gate_fail": 0,
        "promoted": 0,
        "blind_fail": 0,
        # 缺陷 OZ（§70.290）：盲测通过数。修前只有 `blind_fail` 且判据是子串
        # `blind_test_failed` —— 那是 `submit_result` 行里的 `skipped=` 值，不是盲测
        # 裁决行；真语料 285 条盲测失败只数到 80（漏 71.9%），而分母（通过数）压根不存在。
        "blind_pass": 0,
        # 缺陷 LZ（§70.211）：「进了候选池」≠「过了引擎门」。`submit.py` 的顺序是
        # 先 `write_candidate_registry` 打 `submit.candidate_stored`，再对**上一次已算好**
        # 的引擎裁决下判断（`engine_gate_result` 在候选入库前统一预演）⇒ 门判失败的候选
        # 也会留下 `candidate_stored` 一行。实测 284 个 run：`submit.engine_gate` 16 次
        # **全部 passed=False**，紧随其后的 `submit.candidate_stored` 也是 16 次
        # ⇒ 「候选池 15 条」在没有这一格时会被读成进展，真实生产入场是 0。
        # 计数口径：同一次提交里最近一条 `submit.engine_gate` 判 False 且随后出现
        # `submit.candidate_stored` ⇒ 计一次「存了但没过门」。
        "gate_fail_after_store": 0,
        # 缺陷 MC（§70.213）：reviewer 的裁决分两个阶段，只有 pre_submit 那次进 registry。
        # `submit.review` 这一行是**提交期裁决**的唯一轨迹（`factor_review` 事件里
        # 896 条裁决绝大多数是 validation 阶段的建议，不阻断提交）⇒ 这两组数字不可混读。
        "review_approve": 0,
        "review_revise": 0,
        "review_reject": 0,
        "review_none": 0,
    }
    gate_fails: dict[str, int] = {}
    stage_one_fails: dict[str, int] = {}
    _last_gate_passed: bool | None = None
    steps = run_dir / "steps.log"
    if not steps.exists():
        return stage, gate_fails, stage_one_fails
    for line in steps.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "submit.stage_one |" in line:
            key = "stage_one_pass" if " passed=True" in line else "stage_one_fail"
            stage[key] += 1
            if " passed=False" in line:
                fm = re.search(r"fail=\[([^\]]*)\]", line)
                if fm:
                    _count_reasons(stage_one_fails, fm.group(1))
        elif "submit.orthogonality |" in line:
            # 缺陷 LX（§70.209）：这条分支此前**不存在**——`submit.py` 在正交性检查
            # 不通过时直接 return，一行日志都不打，于是「海选过了却消失」在
            # steps.log 里完全不可见。写侧已补日志（`submit.orthogonality`），
            # 读侧这里同步计数，否则补充的日志仍然没人读（纪律 221）。
            key = "ortho_pass" if " passed=True" in line else "ortho_fail"
            stage[key] += 1
        elif "submit.stage_two |" in line:
            key = "stage_two_pass" if " passed=True" in line else "stage_two_fail"
            stage[key] += 1
        elif "submit.engine_gate |" in line:
            key = "gate_pass" if " passed=True" in line else "gate_fail"
            stage[key] += 1
            _last_gate_passed = " passed=True" in line
            if " passed=False" in line:
                fm = re.search(r"fail=\[([^\]]*)\]", line)
                if fm:
                    _count_reasons(gate_fails, fm.group(1))
        elif "submit.review |" in line:
            # 缺陷 MC：提交期裁决分布。`verdict=none`（reviewer 缺席或被缓存短路）
            # 与 `verdict=revise` 必须分开计——把 none 混进 revise 会把「没人审」
            # 读成「审了没过」（纪律 226 的同一形态）。
            vm = re.search(r"verdict=([A-Za-z_]+)", line)
            _v = vm.group(1).lower() if vm else "none"
            key = {"approve": "review_approve", "revise": "review_revise",
                   "reject": "review_reject"}.get(_v, "review_none")
            stage[key] += 1
        elif "submit.start |" in line:
            # 新一次提交开始 ⇒ 上一次的裁决不能顺延（否则「这次根本没跑到门」会被
            # 上一次的 False 污染，把「没跑」写成「判不过」——纪律 226）。
            _last_gate_passed = None
        elif "submit.candidate_stored |" in line:
            # 缺陷 LZ：入池那一刻若已带着「门没过」的裁决，计一次「存了但没过门」。
            if _last_gate_passed is False:
                stage["gate_fail_after_store"] += 1
        elif "submit.promoted" in line:
            stage["promoted"] += 1
        elif "submit.blind_test |" in line:
            # 缺陷 OZ（§70.290）：盲测裁决行本身一直在这里（664 行），但修前**没人读它**
            # —— 旧判据 `"blind_test_failed" in line` 命中的是 `submit_result` 行里的
            # `skipped=blind_test_failed:<理由>`，于是：①通过态完全不可见（没有分母）；
            # ②只在 submit_result 打了 `skipped=` 的那部分被数到（真语料 285 条失败只有
            # 80 条有这一行，漏 205 条 = 71.9%）。
            # 现在的判据只看**裁决行自己**：`passed=False` 或带 `fail=[...]` ⇒ 失败；
            # 其余（`passed=True` 或存量不打 `passed=` 也不带 `fail=`）⇒ 通过。
            failed = (" passed=False" in line) or ("fail=[" in line)
            stage["blind_fail" if failed else "blind_pass"] += 1
    return stage, gate_fails, stage_one_fails


def is_measured(v: Any) -> bool:
    """三态守卫：这个量**有没有读数**（不是「读数是不是零」）。

    缺陷 NF（§70.242）的教训：修「假零」时最容易在两个方向各写一份——
    写侧 `or 0.0` 把缺值印成 0，读侧 `sum(m[k] for m in rows)` 又在混入 `None` 后
    直接抛 TypeError。`bool` 是 `int` 的子类，必须单独排除（`True` 不是读数）。
    """

    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ── 缺陷 PE（§70.295）：同一个「每 100k token 产出几个候选」在仓里有两个基座 ──
# `summary.token_factor_yield` 分母是**输出 token**，`bench` 的可判定指标
# `cost_per_candidate_k_tokens`（以及同一格派生的「每候选 token」）分母是
# **输入 + 输出**。真语料 139 个带 `usage_total` 的 run 实测 输入/输出 比
# p10 **7.10** / p50 **13.78** / p90 **38.18** / max **93.74**；12 个真有候选的 run
# 上，两种基座给出 **10.7×~71.8×** 的差距（`2601a1d04e3e`：输出基座 0.314、
# 总量基座 0.021，同一个 run 同一格差 14.8 倍）。⇒ 一个基座不够，两个名字都留着，
# 但**必须各说自己量的是什么**：`token_factor_yield` = 总量基座（与 bench 同源），
# `output_token_factor_yield` = 输出基座（历史读数，用于跨版本对账）。
TOKEN_YIELD_BASIS_TOTAL = "total_in_out"
TOKEN_YIELD_BASIS_OUTPUT = "output_only"
TOKEN_YIELD_DIGITS = 2


def token_yield_per_100k(
    cand_stored: int | float | None,
    token_k: float | None,
    *,
    digits: int = TOKEN_YIELD_DIGITS,
) -> float | None:
    """每 100k token 产出几个候选（唯一实现，`token_k` 的基座由调用方声明）。

    三态：分母缺测（`None`/非有限/`<=0`）⇒ `None`（不是 0）；分母测到、候选数
    测到为 0 ⇒ `0.0`（真的一个都没产出）。
    """

    if not is_measured(cand_stored):
        return None
    if not is_measured(token_k) or not (float(token_k) > 0):
        return None
    return round(float(cand_stored) / (float(token_k) / 100.0), digits)


def wall_totals(rows: list[dict], delivered: list[dict] | None = None) -> dict:
    """跨 run 的墙钟汇总：只累加**有读数**的行，`None` 不当 0、也不让 sum 抛。

    缺陷 NF（§70.242）：`wall_minutes` 是三态（分钟数 / `None`=没测到）。
    原实现（`scripts/alphaagent_metrics.py` 与 `backend/routers/alphaagent.py` 各一份）
    写 `sum(m["wall_minutes"] for m in rows)` ⇒ 混入一个 `None` 就 TypeError；
    写成 `or 0` 又会把「没测到」算成 0 分钟。两份重复实现统一到这里（纪律 258）。
    均值只对**既有墙钟又有交付量**的行取，分母是那批行的交付数——分子分母同源（纪律㉞）。
    """

    walls = [m["wall_minutes"] for m in rows if is_measured(m.get("wall_minutes"))]
    deliv = [m for m in (delivered if delivered is not None else [])
             if is_measured(m.get("wall_minutes"))
             and is_measured(m.get("stored_production"))
             and is_measured(m.get("stored_candidate"))
             and (m["stored_production"] + m["stored_candidate"]) > 0]
    denom = sum(m["stored_production"] + m["stored_candidate"] for m in deliv)
    return {
        "total_wall_minutes": round(sum(walls), 1) if walls else None,
        "mean_minutes_per_delivered": (
            round(sum(m["wall_minutes"] for m in deliv) / denom, 1) if denom else None
        ),
        "n_wall_measured": len(walls),
        "n_wall_unmeasured": sum(1 for m in rows if m.get("wall_minutes") is None),
    }


def token_totals(rows: list[dict]) -> dict:
    """跨 run 的 token 汇总：只累加**有读数**的行，`None` 不当 0、也不让 sum 抛。

    缺陷 PB（§70.292）：`input_tokens`/`output_tokens` 是三态（原始计数 / `None`=没测到），
    而 `backend/routers/alphaagent.py` 与 `scripts/alphaagent_metrics.py` 各有一份
    `sum(m["input_k_tokens"] for m in rows)` —— 混进一个 `None` 就 TypeError，写成 `or 0`
    又会把「没测到」算成「零消耗」（与 `wall_totals` 的缺陷 NF 同族，纪律 258/401）。
    汇总只从**原始计数**出发（纪律 408：不用千 token 展示值反推个位数），
    千 token 在返回时现算一次；一个可累加的都没有 ⇒ `None`（不是 0）。
    """
    ins = [m["input_tokens"] for m in rows if is_measured(m.get("input_tokens"))]
    outs = [m["output_tokens"] for m in rows if is_measured(m.get("output_tokens"))]
    both = [m for m in rows
            if is_measured(m.get("input_tokens")) and is_measured(m.get("output_tokens"))]
    return {
        "total_input_tokens": int(sum(ins)) if ins else None,
        "total_output_tokens": int(sum(outs)) if outs else None,
        "total_tokens": (
            int(sum(m["input_tokens"] + m["output_tokens"] for m in both)) if both else None
        ),
        "total_input_k_tokens": round(sum(ins) / 1000, 1) if ins else None,
        "total_output_k_tokens": round(sum(outs) / 1000, 1) if outs else None,
        "n_token_measured": len(both),
        "n_token_unmeasured": sum(
            1 for m in rows
            if not (is_measured(m.get("input_tokens")) and is_measured(m.get("output_tokens")))
        ),
    }


STORED_COUNT_BASIS_RECORDS = "submit_records"
STORED_COUNT_BASIS_OFFLINE = "offline_tool_results"
STORED_COUNT_BASIS_UNMEASURED = "unmeasured"


def stored_record_counts(run_dir: Path, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """候选/正式库两级计数的**唯一实现**，走提交记录口径（`run_summary.candidate_funnel`）。

    缺陷 PG（§70.297）：同一个「入库了几个候选」在 scorecard 里有**两把尺子**——
    `funnel.candidate_stored` 读 `run_summary.candidate_funnel`（写侧 `submit.py` 每次
    提交把 `candidate_stored`/`production_stored` 直传，记录口径），而
    `headline.candidate_stored` 与 `cost.cost_per_candidate_k_tokens` 的分母读
    `compute_run_metrics` 的 `stored_candidate`（**工具结果口径**：只数
    `tool_results[*].result.candidate_stored`）。现网代码重算 174 份 scorecard 实测：
    记录口径非零的 **12 个 run**（14 条入库记录）在工具结果口径里**一条都数不到**
    （结果行外置成 `.gz` 后 `result` 只剩摘要）⇒ 同一份文件里 `funnel` 印 1/2、
    `headline` 印 **0**，成本效率那格恒 `None`（12/12 本可出数）。

    返回的是**记录口径**；缺测返回 `None` 并在 `*_source` 里说明，调用方要退到离线
    工具结果口径时必须自己署名（不许静默换尺子，纪律 400）。
    """
    s = summary if isinstance(summary, dict) else {}
    if not s:
        p = Path(run_dir) / "run_summary.json"
        if p.is_file():
            try:
                s = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                s = {}
    cf = s.get("candidate_funnel") if isinstance(s.get("candidate_funnel"), dict) else {}
    out: dict[str, Any] = {}
    for key in ("candidate_stored", "production_stored"):
        raw = cf.get(key)
        # `bool` 是 `int` 的子类（纪律 415）；`NaN`/`inf`/负数/字符串都不是计数。
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            out[key], out[f"{key}_source"] = None, STORED_COUNT_BASIS_UNMEASURED
            continue
        if not math.isfinite(float(raw)) or float(raw) < 0:
            out[key], out[f"{key}_source"] = None, STORED_COUNT_BASIS_UNMEASURED
            continue
        out[key] = int(raw)
        out[f"{key}_source"] = STORED_COUNT_BASIS_RECORDS
    return out


def compute_run_metrics(run_id: str, run_dir: Path) -> dict:
    ev = _iter_run_events(run_dir)
    m: dict = {"run_id": run_id}
    stamps = [_parse_ts(e.get("ts") or "") for e in ev]
    good = [t for t in stamps if t]
    # 缺陷 NF（§70.242）：事件不足 2 条 ⇒ **没测到墙钟跨度**，不是「耗时 0 分钟」。
    # 修前是 `else 0.0`，于是「轨迹里带时间戳的事件少于 2 条」的 run 落盘 0.0；
    # 读侧再 `or 0.0` / `or 0.1` 加工成两种假读数（§70.222 只修了写侧的一半，纪律 264）。
    # 两个事件同 ts（跨度真为 0）仍如实给 0.0——「可测且为零」与「测不到」不能一起抹掉。
    m["wall_minutes"] = round((good[-1] - good[0]).total_seconds() / 60, 1) if len(good) >= 2 else None

    # 缺陷 PA（§70.291）：先在**这里**把轮数量出来，scorecard 才有真值可读——
    # 修前 `summary.total_turns` 读的是一个从不存在的键，回落成 `llm_calls`（调用次数）。
    m["turns_observed"] = turns_observed(ev)
    m["turns_source"] = TURNS_SOURCE_EVENTS if m["turns_observed"] is not None else TURNS_SOURCE_UNMEASURED

    tot = next((e for e in reversed(ev) if e.get("event") == "usage_total"), None) or {}
    # 缺陷 PB（§70.292）：token 三元组改读 `usage_total` 的**原始计数**，并带出处。
    # 修前三件事一起错：①`input_k_tokens`/`output_k_tokens` 是 `round(x/1000, 1)` 的展示值，
    # 而 `summary.total_tokens` 又拿它们 `*1000` 反推 ⇒ 99.5% 的 run 落盘值与真值不等；
    # ②缺 `usage_total` 时三个字段一律 `0`，把「没测到」印成「零消耗」；
    # ③`llm_calls` 同样写 0，于是有一个明明有 `agent_thinking`+`assistant_message`
    # 的 run 在面板上显示「0 次调用、0 token」（同文件自相矛盾）。
    # 三态：有 `usage_total` ⇒ 原始整数；一条 LLM 活动事件都没有 ⇒ 真零；
    # 有活动但没 `usage_total` ⇒ `None`（`tokens_source="usage_missing"`）。
    _tok = run_token_totals(tot, ev)
    m["tokens_source"] = _tok["source"]
    m["input_tokens"] = _tok["input_tokens"]
    m["output_tokens"] = _tok["output_tokens"]
    m["total_tokens"] = _tok["total_tokens"]
    m["llm_calls"] = _tok["calls"]
    # 展示用千 token（保留 1 位）：**只从原始计数派生**，缺测就是 `None`（不再印 0.0）。
    m["input_k_tokens"] = (
        round(_tok["input_tokens"] / 1000, 1) if _tok["input_tokens"] is not None else None
    )
    m["output_k_tokens"] = (
        round(_tok["output_tokens"] / 1000, 1) if _tok["output_tokens"] is not None else None
    )
    # 缺陷 ML（§70.222）：分母写 `or 1` 是「没喂过 token」的伪装——`0/1 = 0.0` 在报表上
    # 长得像「缓存一次都没命中」，而真相是「这次 run 没有 input token，命中率无从谈起」。
    # 母体为 0 ⇒ `None`（纪律 218/254）。
    # 缺陷 OY（§70.289）：这个量有三份实现、第三态互斥（读侧 `None`、两处写侧 `0.0`）⇒
    # 统一走 `alphaagent.factor.mining.usage.cache_hit_rate`（唯一实现，纪律 398）。
    m["cache_hit_rate"] = cache_hit_rate(tot)
    # 生成耗时估算的分子同样改成原始 token：缺测 ⇒ `None`（不是「0 分钟生成」）。
    m["llm_gen_minutes_est"] = (
        round(_tok["output_tokens"] / LLM_TOKENS_PER_SECOND / 60, 1)
        if _tok["output_tokens"] is not None
        else None
    )
    m["thinking_k_chars"] = round(sum(len(e.get("content") or "") for e in ev if e.get("event") == "agent_thinking") / 1000, 1)

    tool_seconds = 0.0
    tool_counts: dict[str, int] = {}
    tool_result_sources: Counter[str] = Counter()
    n_eval = n_eval_val = n_submit = stored = candidate_stored = 0

    pred_verdicts: dict[str, int] = {}
    abl_verdicts: dict[str, int] = {}
    near_miss_count = 0
    unique_train_exprs: set[str] = set()
    # 调用过但没跑起来的不同表达式（缺陷 PD / §70.294）：分母的兄弟计数器。
    blocked_train_exprs: set[str] = set()

    for e in ev:
        if e.get("event") != "tool_results":
            continue
        # 外置结果（>12KB 的整条 results 被写侧换成 `result_ref` .gz 工件）必须读回来，
        # 否则提交/评估 payload 在这里全是 `result=None`（缺陷 LY / 纪律 227）。
        rows, ref_source = resolve_tool_result_rows(e, run_dir)
        tool_result_sources[ref_source] += 1
        for r in rows:
            name = r.get("name") or "?"
            tool_counts[name] = tool_counts.get(name, 0) + 1
            tool_seconds += r.get("elapsed_seconds") or 0
            res = r.get("result") if isinstance(r.get("result"), dict) else {}

            if name in ("evaluate_factor", "eval_on_train_set"):
                n_eval += 1
                # 缺陷 PD（§70.294）：分母只收**真的跑过引擎**的表达式。
                # 修前这里按工具名直接收——被记忆新意/预审/参数契约拦住的调用
                # （真实语料 16,258 行全是 `ok: False` + `error`、整行没有 split）
                # 也进了分母，判据与 `run_summary.candidate_funnel` 那份还不一样
                # （那边 eval_on_train_set 不看 ok、evaluate_factor 看 split）。
                # 现在两边共用 `eval_counts.is_train_eval`，被拦住的另立计数器。
                h = eval_counts.row_expression_hash(r)
                if h:
                    if eval_counts.is_train_eval(r):
                        unique_train_exprs.add(h)
                    elif not eval_counts.evaluation_ran(r):
                        blocked_train_exprs.add(h)

                # prediction check
                pc = res.get("prediction_check")
                if isinstance(pc, dict) and pc.get("verdict"):
                    pv = str(pc["verdict"])
                    pred_verdicts[pv] = pred_verdicts.get(pv, 0) + 1

                # ablation check
                ac = res.get("ablation_check")
                if isinstance(ac, dict) and ac.get("verdict"):
                    av = str(ac["verdict"])
                    abl_verdicts[av] = abl_verdicts.get(av, 0) + 1

                # near miss
                if res.get("verdict") == "near_miss" or res.get("near_miss_hint"):
                    near_miss_count += 1

            elif name == "eval_on_val_set":
                n_eval_val += 1
            elif name == "submit_factor":
                n_submit += 1
                if res.get("stored"):
                    stored += 1
                elif res.get("candidate_stored"):
                    candidate_stored += 1

    m["tool_minutes"] = round(tool_seconds / 60, 1)
    m["n_eval"] = n_eval
    m["n_eval_val"] = n_eval_val
    m["n_submit"] = n_submit
    m["stored_production"] = stored
    m["stored_candidate"] = candidate_stored
    m["tool_calls_top"] = dict(sorted(tool_counts.items(), key=lambda kv: -kv[1])[:5])
    # 行来源计数（缺陷 LY / 纪律 227）：「提交数偏少」必须能分清是「真没提交」还是
    # 「结果被外置成 .gz 且读不回来」。修前外置行在这里是 `result=None`，静默算进
    # n_submit 却拿不到 stored/skipped_reason。
    m["tool_result_source"] = dict(tool_result_sources.most_common())

    stage, gate_fails, stage_one_fails = _parse_steps(run_dir)
    # 漏斗「率」必须由写侧自己补齐（缺陷 LM / 纪律 221）：修前 `_parse_steps` 只产 8 个
    # **阶段计数**键，而 `bench/extended_metrics` 的 headline 读的是
    # `funnel["stage_one_yield_pct"]` / `["gate_survival_pct"]` —— 键名从来不存在
    # ⇒ 那两格在 scorecard 里 **103/103 run 恒为 0.0**（backfill_report 实测
    # `CONSTANT_ZERO`），而紧邻的 `funnel.stage_one_yield_pct` 有真值（max 1.39%）。
    #
    # 子口径（缺陷 LX，§70.209「母体错位」）：**分母必须是该阶段真的跑过的提交**。
    # 修前第一版拿 `candidate_stored / unique_train_exprs`，量的是「入库候选 ÷ 评过
    # 的表达式」，而字段名叫「海选过线率」。实测 245 个 run：
    #   stage_one 通过 66 / 失败 426 ⇒ 真过线率 **13.41%**；同期 `candidate_stored` 合计 0
    #   ⇒ 旧公式印 0.00%，把「上游 76% 的过线提交根本没走到 stage_two」读成「没人过线」。
    # 所以三把尺子各自扣在自己的母体上：
    #   ① stage_one_yield_pct = pass /(pass+fail)        —— 海选过线率
    #   ② gate_survival_pct   = gate_pass/(gate_pass+fail) —— 实盘门存活率
    #   ③ stage_two_invocation_pct = (s2 pass+fail)/stage_one_pass —— 过线后真的进到
    #      二阶段的比例（<100% 就是漏点，落 `dropped_before_stage_two` 计数）
    # 分母为 0 一律 `None`（纪律 218），不写 0.0。
    _s1_pass, _s1_fail = int(stage.get("stage_one_pass") or 0), int(stage.get("stage_one_fail") or 0)
    _s2_pass, _s2_fail = int(stage.get("stage_two_pass") or 0), int(stage.get("stage_two_fail") or 0)
    _g_pass, _g_fail = int(stage.get("gate_pass") or 0), int(stage.get("gate_fail") or 0)
    _s1_den = _s1_pass + _s1_fail
    _g_den = _g_pass + _g_fail
    _s2_den = _s2_pass + _s2_fail
    stage["stage_one_yield_pct"] = round((_s1_pass / _s1_den) * 100.0, 2) if _s1_den else None
    stage["gate_survival_pct"] = round((_g_pass / _g_den) * 100.0, 2) if _g_den else None
    stage["stage_two_invocation_pct"] = round((_s2_den / _s1_pass) * 100.0, 2) if _s1_pass else None
    stage["dropped_before_stage_two"] = max(0, _s1_pass - _s2_den)
    stage["ortho_den"] = int(stage.get("ortho_pass") or 0) + int(stage.get("ortho_fail") or 0)
    m["funnel"] = stage
    m["gate_fail_reasons"] = gate_fails
    m["stage_one_fail_reasons"] = stage_one_fails

    # 错误率 + 记忆 advisory 命中
    tool_errors: dict[str, int] = {}
    advisories: dict[str, int] = {}
    n_results = 0
    for e in ev:
        if e.get("event") != "tool_results":
            continue
        rows, _ref_source = resolve_tool_result_rows(e, run_dir)
        for r in rows:
            n_results += 1
            res = r.get("result") if isinstance(r.get("result"), dict) else {}
            err = _bucket_error(res)
            if err:
                tool_errors[err] = tool_errors.get(err, 0) + 1
            for kind in _advisory_kinds(res):
                advisories[kind] = advisories.get(kind, 0) + 1
    m["n_tool_results"] = n_results
    m["tool_error_rate"] = round(sum(tool_errors.values()) / n_results, 3) if n_results else None
    m["error_breakdown"] = dict(sorted(tool_errors.items(), key=lambda kv: -kv[1]))
    m["advisory_breakdown"] = dict(sorted(advisories.items(), key=lambda kv: -kv[1]))
    m["dup_dead_end"] = advisories.get("duplicate_known_dead_end", 0)
    # 缺陷 MH / §70.218：分母为 0 时是「一次评估/提交都没有」，不是「撞死路率 0%」
    # （纪律 218）。`max(1, ...)` 会把 0 次尝试印成实测零。
    m["dup_dead_end_rate"] = (
        round(advisories.get("duplicate_known_dead_end", 0) / (n_eval + n_submit), 3)
        if (n_eval + n_submit) else None
    )

    delivered = stored + candidate_stored
    # 缺陷 NF（§70.242）：墙钟为 None（没测到）时不许参与除法——`None / n` 直接抛，
    # 用 0 顶替又会印出「每个候选用时 0 分钟」。
    m["minutes_per_delivered"] = (
        round(m["wall_minutes"] / delivered, 1)
        if delivered and is_measured(m.get("wall_minutes"))
        else None
    )
    # 分母是交付量、分子是 output token：分子缺测（`tokens_source="usage_missing"`）⇒ `None`，
    # 不许把「没测到」当成「每个候选 0 个千 token」参与跨 run 平均（缺陷 PB，§70.292）。
    m["output_tokens_per_delivered_k"] = (
        round(m["output_k_tokens"] / delivered, 1)
        if delivered and is_measured(m.get("output_k_tokens"))
        else None
    )

    m["prediction_verdicts"] = pred_verdicts
    m["ablation_verdicts"] = abl_verdicts
    m["near_miss_count"] = near_miss_count
    m["unique_train_exprs_count"] = len(unique_train_exprs)
    # 分母的兄弟计数器（缺陷 PD / §70.294）：调用过、但被记忆新意/预审/参数契约拦住而
    # 没跑起引擎的不同表达式数。修前这些行直接进 `unique_train_exprs_count`
    # （真实语料 18 个 run 合计多算 12,944 个表达式），产出率/过线率因此系统性偏乐观。
    m["unique_train_blocked"] = len(blocked_train_exprs - unique_train_exprs)
    m["unique_train_criterion"] = eval_counts.EVAL_CRITERION

    # 提取时间与上下文元数据
    try:
        from alphaagent.factor.mining.bench.extended_metrics import _extract_time_meta
        t_meta = _extract_time_meta(run_dir, ev)
        m["created_at"] = t_meta.get("created_at")
        m["ended_at"] = t_meta.get("ended_at")
        m["model"] = t_meta.get("model")
        m["config_hash"] = t_meta.get("config_hash")
        m["bench_note"] = t_meta.get("bench_note")
        m["bench_commit"] = t_meta.get("bench_commit")
    except Exception:
        pass

    return m


# ── 挖掘循环内实时累计器 ────────────────────────────────────────────

def _bucket_error(res: dict) -> str | None:
    """单条 tool result → 错误桶；成功返回 None。"""
    if res.get("ok", True):
        et = res.get("error_type")
        return str(et) if et else None
    return str(res.get("error_type") or "no_ok")


def _advisory_kinds(res: dict) -> list[str]:
    ma = res.get("memory_advisory")
    if not isinstance(ma, dict):
        return []
    return [str(a.get("kind")) for a in (ma.get("advisories") or []) if isinstance(a, dict)]


def new_live_state(started_at: datetime) -> dict[str, Any]:
    return {
        "started_at": started_at,
        "llm_calls": 0,
        # 缺陷 PA（§70.291）：实时段也要能回答「跑了几轮」，且必须与离线同一个口径
        # （纪律 402：读侧正确不构成写侧可以不正确）。存编号集合，`bool` 不算编号。
        "turn_ids": set(),
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_input_tokens": 0,
        "thinking_chars": 0,
        "tool_seconds": 0.0,
        "tool_counts": {},
        "n_results": 0,
        "tool_errors": {},
        "advisories": {},
        "n_eval": 0,
        "n_eval_val": 0,
        "n_submit": 0,
        "stored_candidate": 0,
        "stored_production": 0,
        "last_submit": None,
        "prediction_verdicts": {},
        "ablation_verdicts": {},
        "near_miss_count": 0,
    }


def observe_event(state: dict[str, Any], event: str, payload: dict[str, Any]) -> None:
    """把轨迹事件喂进累计器（与 compute_run_metrics 的离线口径一致）。"""
    # 缺陷 PA（§70.291）：任何事件带 `turn` 就记一轮——离线数的是同一份事件里的同一个键。
    _t = payload.get("turn")
    if isinstance(_t, int) and not isinstance(_t, bool) and _t >= 0:
        state["turn_ids"].add(_t)
    if event == "agent_thinking":
        state["thinking_chars"] += len(payload.get("content") or "")
    elif event == "usage":
        for key in ("input_tokens", "output_tokens", "cache_input_tokens"):
            state[key] += int(payload.get(key) or 0)
        state["llm_calls"] += 1
    elif event == "tool_results":
        for row in payload.get("results") or []:
            name = row.get("name") or "?"
            res = row.get("result") if isinstance(row.get("result"), dict) else {}
            state["tool_counts"][name] = state["tool_counts"].get(name, 0) + 1
            state["n_results"] += 1
            state["tool_seconds"] += row.get("elapsed_seconds") or 0
            err = _bucket_error(res)
            if err:
                state["tool_errors"][err] = state["tool_errors"].get(err, 0) + 1
            for kind in _advisory_kinds(res):
                state["advisories"][kind] = state["advisories"].get(kind, 0) + 1
            if name in ("evaluate_factor", "eval_on_train_set"):
                state["n_eval"] += 1
                pc = res.get("prediction_check")
                if isinstance(pc, dict) and pc.get("verdict"):
                    pv = str(pc["verdict"])
                    state["prediction_verdicts"][pv] = state["prediction_verdicts"].get(pv, 0) + 1
                ac = res.get("ablation_check")
                if isinstance(ac, dict) and ac.get("verdict"):
                    av = str(ac["verdict"])
                    state["ablation_verdicts"][av] = state["ablation_verdicts"].get(av, 0) + 1
                if res.get("verdict") == "near_miss" or res.get("near_miss_hint"):
                    state["near_miss_count"] += 1
            elif name == "eval_on_val_set":
                state["n_eval_val"] += 1
            elif name == "submit_factor":
                state["n_submit"] += 1
                # 缺陷 MM（§70.223）：终局裁决读回执里的 verdict / verdict_stage（唯一真源），
                # 不再从 error 文本反推。旧口径 `verdict` 恒为 None ⇒ 前端 chip 永显「处理中」。
                _sv_verdict, _sv_stage = derive_submit_verdict(res)
                entry = {
                    "factor": res.get("factor_name") or res.get("factor_id") or name,
                    "verdict": _sv_verdict,
                    "verdict_stage": _sv_stage,
                    "promotion_status": res.get("promotion_status"),
                    "skipped": (res.get("skipped_reason") or "")[:120] or None,
                }
                state["last_submit"] = entry
                if res.get("stored"):
                    state["stored_production"] += 1
                elif res.get("candidate_stored"):
                    state["stored_candidate"] += 1


def build_metrics_snapshot(state: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(state["started_at"].tzinfo) if state["started_at"].tzinfo else datetime.now()
    wall = (now - state["started_at"]).total_seconds() / 60
    n_err = sum(state["tool_errors"].values())

    pv = state.get("prediction_verdicts") or {}
    conf = pv.get("confirmed", 0)
    contra = pv.get("contradicted", 0)
    conf_ratio = round(conf / (conf + contra), 3) if (conf + contra) else None

    av = state.get("ablation_verdicts") or {}
    from alphaagent.core import memlog

    return {
        "wall_minutes": round(wall, 1),
        # 内存打点（2026-11-21）：rss 含 mmap 只读文件页、可被 OS 回收；
        # private 才是不可回收的真实占用 —— 判断内存压力请看 private_gb。
        "memory": memlog.snapshot(),
        "llm_calls": state["llm_calls"],
        # 缺陷 PA（§70.291）：轮数与调用次数是**两个量**，实时段同离线一样分列。
        "turns_observed": len(state["turn_ids"]) if state["turn_ids"] else None,
        "turns_source": TURNS_SOURCE_EVENTS if state["turn_ids"] else TURNS_SOURCE_UNMEASURED,
        "input_k_tokens": round(state["input_tokens"] / 1000, 1),
        "output_k_tokens": round(state["output_tokens"] / 1000, 1),
        "cache_input_tokens": state["cache_input_tokens"],
        # 缺陷 ML（§70.222）：`max(1, input_tokens)` 会把「没有 input token」印成命中率 0.0。
        # 缺陷 OY（§70.289）：唯一实现（读侧/写侧同一个函数，纪律 398）。
        "cache_hit_rate": cache_hit_rate(
            {
                "input_tokens": state["input_tokens"],
                "cache_input_tokens": state["cache_input_tokens"],
            }
        ),
        "thinking_k_chars": round(state["thinking_chars"] / 1000, 1),
        "llm_gen_minutes_est": round(state["output_tokens"] / LLM_TOKENS_PER_SECOND / 60, 1),
        "tool_minutes": round(state["tool_seconds"] / 60, 1),
        "n_eval": state["n_eval"],
        "n_eval_val": state["n_eval_val"],
        "n_submit": state["n_submit"],
        "stored_candidate": state["stored_candidate"],
        "stored_production": state["stored_production"],
        "n_tool_errors": n_err,
        "tool_error_rate": round(n_err / state["n_results"], 3) if state["n_results"] else None,
        "dup_dead_end": state["advisories"].get("duplicate_known_dead_end", 0),
        "last_submit": state["last_submit"],
        "prediction_confirmed": conf,
        "prediction_contradicted": contra,
        "prediction_partial": pv.get("partial", 0),
        "prediction_confirmed_ratio": conf_ratio,
        "ablation_added_value": av.get("conditioning_added_value", 0) if av else None,
        "ablation_destroyed_value": av.get("conditioning_destroyed_value", 0) if av else None,
        "ablation_flipped_signal": av.get("conditioning_flipped_signal", 0) if av else None,
        "ablation_neutral": av.get("neutral", 0) if av else None,
        "ablation_unverifiable": av.get("unverifiable", 0) if av else None,
        "ablation_source": "observed" if av else "not_instrumented",
        "near_miss_count": state.get("near_miss_count", 0),
    }


# ── Scorecard 计分卡生成器 ──────────────────────────────────────────

def generate_scorecard(
    run_id: str,
    run_dir: Path,
    summary_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成标准化的 scorecard.json 数据字典并持久化到 run_dir/scorecard.json。"""
    run_path = Path(run_dir)
    m = compute_run_metrics(run_id, run_path)
    s = summary_dict or {}
    if not s and (run_path / "run_summary.json").is_file():
        try:
            s = json.loads((run_path / "run_summary.json").read_text(encoding="utf-8"))
        except Exception:
            s = {}

    # ── 缺陷 ML（§70.222）：`summary` 四个「率」的兜底都在替「没测到」编一个更漂亮的数 ──
    # 修前四件套（全在同一个函数里，与 §70.221 的 `max(1, n_eval)` 同族，纪律 254）：
    #   `wall_min = m.get("wall_minutes") or 0.1`      ⇒ 事件不足 2 条（跨度 0 分钟）也印
    #       「耗时 0.1 min」，而 0.1 是**唯一没到过的下限**；306 份 `scorecard.json` 实测
    #       `wall_time_minutes == 0.1` 的 **33 份**（抽 80 个 run 活算，`wall_minutes == 0`
    #       的 7 个全是这个下限）。
    #   `valid_attempt_ratio ... else 1.0`              ⇒ 一次工具调用都没有时印「成功率 100%」，
    #       **1.0 是最好取值**，抽 80 个 run 活算母体为空（`n_tool_results == 0`）的 **25 个**。
    #   `token_factor_yield ... else 0.0`               ⇒ 同上 25 个 run 印「每个 100k token
    #       零候选」，而它们一个 token 都没产出（`output_k_tokens == 0`）。
    #   `compute_utilization = min(1.0, tool_min/wall_min)` ⇒ **夹到 100%** 是第二种撒谎：
    #       抽 80 个 run 活算，真值 **42/80 大于 1.0**（1.035~**2.542**，= 工具调用并行/重叠，
    #       累计工具耗时本来就大于墙钟），落盘一律 `1.0`；306 份里 `1.0` 有 **176 份**、
    #       `0.0` 有 84 份。它量的不是「算力利用率」，而是「工具耗时 ÷ 墙钟（>1 = 并行）」，
    #       同一个名字两把尺子（纪律 251/253）⇒ 换名 `tool_time_ratio` 并去掉夹取。
    # 三态：母体为 0（没事件跨度 / 没调工具 / 没产出 token）⇒ `None`，不印 0、不印 1、不印 0.1。
    _wall_raw = m.get("wall_minutes")
    wall_min = (
        round(float(_wall_raw), 1)
        if isinstance(_wall_raw, (int, float)) and not isinstance(_wall_raw, bool) and _wall_raw > 0
        else None
    )
    n_eval = m.get("n_eval") or 0
    eval_throughput = round(n_eval / wall_min, 2) if wall_min else None
    # 缺陷 PB（§70.292）：`output_k_tokens` 是三态（千 token / `None`=没测到）。
    # `or 0.0` 会把「没测到」和「测到为零」压成同一格，而下游要分得清（纪律 401）。
    _output_k_raw = m.get("output_k_tokens")
    output_k = float(_output_k_raw) if is_measured(_output_k_raw) else None
    n_results = m.get("n_tool_results") or 0
    n_errors = sum((m.get("error_breakdown") or {}).values())
    valid_attempt_ratio = round((n_results - n_errors) / n_results, 3) if n_results else None

    _tool_raw = m.get("tool_minutes")
    tool_min = _tool_raw if isinstance(_tool_raw, (int, float)) and not isinstance(_tool_raw, bool) else None
    # 比值可以 >1：累计工具耗时与墙钟不是同一个量（并行工具调用时前者更大）。
    # 不夹取——夹取会把「2.5 倍并行」印成「刚好用满 100%」（纪律 252）。
    tool_time_ratio = round(tool_min / wall_min, 3) if (wall_min and tool_min is not None) else None

    cf = s.get("candidate_funnel") or {}
    # 缺陷 PG（§70.297）：三级口径各带出处。记录口径缺测（老 run 没有 `candidate_funnel`）
    # 才退到工具结果口径，并且**把出处改掉**——修前是无条件 `or 0`，于是「两个口径都没数到」
    # 与「真的一个都没入库」在盘上是同一个 `0`（纪律 403）。
    _rec = stored_record_counts(run_path, s)
    cand_stored, cand_stored_source = _rec["candidate_stored"], _rec["candidate_stored_source"]
    if not is_measured(cand_stored) and is_measured(m.get("stored_candidate")):
        cand_stored, cand_stored_source = int(m["stored_candidate"]), STORED_COUNT_BASIS_OFFLINE
    prod_stored, prod_stored_source = _rec["production_stored"], _rec["production_stored_source"]
    if not is_measured(prod_stored) and is_measured(m.get("stored_production")):
        prod_stored, prod_stored_source = int(m["stored_production"]), STORED_COUNT_BASIS_OFFLINE
    # 缺陷 PE（§70.295）：分母改读**总量**（输入 + 输出），与 bench 的
    # `cost_per_candidate_k_tokens` 同源；输出基座改名留档（`output_token_factor_yield`），
    # 两个名字各带 `token_factor_yield_basis` 声明自己量的是什么（纪律 411）。
    # 三态：任一 token 侧缺测 ⇒ `None`，不许拿输出侧单独顶上。
    _input_k_measured = is_measured(m.get("input_k_tokens"))
    _total_k = (
        float(m["input_k_tokens"]) + float(output_k)
        if (_input_k_measured and output_k is not None)
        else None
    )
    token_yield = token_yield_per_100k(cand_stored, _total_k)
    output_token_yield = token_yield_per_100k(cand_stored, output_k)
    # 基座是**键的定义**，不随这次测到没测到而变（`None` 的原因另给具名理由）。
    token_yield_basis = TOKEN_YIELD_BASIS_TOTAL
    if token_yield is not None:
        token_yield_unmeasured = None
    elif not is_measured(cand_stored):
        token_yield_unmeasured = "candidate_stored_unmeasured"
    elif _total_k is None:
        token_yield_unmeasured = "tokens_unmeasured"
    else:
        token_yield_unmeasured = "tokens_zero"
    # 训练尝试分母口径：优先取离线轨迹解析（canonical_hash 去重，含 evaluate_factor
    # 与 eval_on_train_set 两类工具）；summary 的 candidate_funnel 仅在离线为 0 时兜底
    # ——历史 bug（2026-09-15）summary 只数 eval_on_train_set，LLM 全走
    # evaluate_factor 时该值退化为 1，导致 stage_one_yield 分母严重失真。
    #
    # 缺陷 MK（§70.221）：这一段还有两个「把没测过印成读数」的坑，与上一段 264-266 行
    # （缺陷 LM/LX）修的是**同一对字段名**，但这里一直没跟着改：
    #   ① 分母兜底 `max(1, n_eval)` **在结构上保证分母 ≥1** ⇒ 一次都没评过也能印出一个
    #      率。306 份 `scorecard.json` 实测 **84 份** `unique_train_evaluated == 1`（离线与
    #      summary 都没有样本，n_eval 也退化到 0），于是「0 / 1 = 0.00%」被读成
    #      「评过 1 条、没有一条过线」。
    #   ② 分子是**入库候选数**、分母是**评过的表达式数**，而字段名是「海选过线率」
    #      ——母体错位（纪律㉞/251）。同一个字段名在 `m["funnel"]`（264-266 行，阶段
    #      pass÷(pass+fail)）里是另一把尺子，写盘却用这把 ⇒ 落盘的 `funnel.stage_one_yield_pct`
    #      与 `headline.stage_one_yield_pct` 是两个不同的量，而 `scripts/finalize_run.py`
    #      与 `scripts/bench.py` 读的正是落盘那把。实测三份活例（现算 `m["funnel"]`）：
    #      `2601a1d04e3e` 落盘 **0.3**（1/335）、headline 0.0（旧键名缺失的假零）、
    #      真值 **11.11**（1 过线 / 9 次过线判定）——同一个名字三个数，落盘那个低报 37 倍。
    offline_unique = int(m.get("unique_train_exprs_count") or 0)
    _cf_unique = cf.get("unique_train_evaluated")
    if offline_unique:
        unique_train, unique_train_source = offline_unique, "offline"
    elif isinstance(_cf_unique, (int, float)) and not isinstance(_cf_unique, bool) and _cf_unique:
        unique_train, unique_train_source = int(_cf_unique), "summary"
    else:
        # 没有母体就留空（纪律 218/221），不许拿 `max(1, n_eval)` 造一个。
        unique_train, unique_train_source = None, "absent"
    # 旧口径改名保留：分子 = 入库候选数、分母 = 评过的表达式数，是一个**真实的**量
    # （候选产出率），只是不能挂「海选过线率」这个名字。
    candidate_store_rate = (
        round((cand_stored / unique_train) * 100.0, 2)
        if (is_measured(cand_stored) and isinstance(unique_train, int) and unique_train > 0)
        else None
    )
    candidate_to_production = (
        round((prod_stored / cand_stored) * 100.0, 2)
        if (is_measured(prod_stored) and is_measured(cand_stored) and cand_stored)
        else None
    )
    _stage_block = m.get("funnel") or {}

    pv = m.get("prediction_verdicts") or {}
    p_conf = pv.get("confirmed", 0)
    p_contra = pv.get("contradicted", 0)
    conf_ratio_pct = round((p_conf / (p_conf + p_contra)) * 100.0, 1) if (p_conf + p_contra) else None

    av = m.get("ablation_verdicts") or {}

    oa = s.get("overfit_audit") or {}
    matched = oa.get("matched_candidates") or []
    ic_retentions = [float(r.get("ic_retention")) for r in matched if r.get("ic_retention") is not None]
    # 中位必须真的是 median（缺陷 LI / 纪律 216）：修前是 `sorted(x)[len(x)//2]`，n 为偶数时
    # 取的是**上中位**，字段名却叫 `median_retention`。
    median_retention = round(statistics.median(ic_retentions), 3) if ic_retentions else None
    # 缺陷 PH / §70.298：读侧唯一实现。修前这里是 `bool(oa.get("overfit_suspected", False))`，
    # 把「键不在」和 `None` 一起折成 `False`（无嫌疑）——而真语料 174 个 run 里 68 个
    # `matched_candidates` 为空（59 个验证窗一次都没评过），全部印「无嫌疑」。
    # `read_audit` 对存量硬编码 `status="partial"` 的段当场反推状态，不回填共享语料。
    audit = overfit_audit.read_audit(
        oa,
        n_train=cf.get("unique_train_evaluated"),
        n_val=cf.get("unique_val_evaluated"),
    )

    from alphaagent.core.timeutil import utc_now_iso

    # 计算 v4 扩展指标（A-F 分组）
    ext: dict[str, Any] = {}
    try:
        from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
        ext = compute_extended_metrics(run_id, run_path, base_metrics=m)
    except Exception:
        pass

    # 尝试补充 Reviewer 校准
    try:
        from core import factor_categories
        c_reg = factor_categories.candidate_registry_path("technical")
        p_reg = factor_categories.production_registry_path("technical")
        if c_reg.exists() and p_reg.exists():
            cal = reviewer_calibration(c_reg, p_reg)
            if "integrity" in ext and isinstance(ext["integrity"], dict):
                _cal = cal.get("calibration") or {}
                ext["integrity"]["reviewer_calibration_lift"] = _cal.get("lift")
                # 母体与原因随读数一起走（缺陷 MA / 纪律 221-222）：`None` 必须能区分
                # 「没有 approve 样本」「没有 revise 样本」「两个都缺」。
                ext["integrity"]["reviewer_calibration_reason"] = _cal.get("lift_reason")
                ext["integrity"]["reviewer_calibration_approve_n"] = _cal.get("approve_n")
                ext["integrity"]["reviewer_calibration_revise_n"] = _cal.get("revise_n")
                ext["integrity"]["reviewer_calibration_unknown_n"] = _cal.get("unknown_n")
                # 缺陷 MC（§70.213）：裁决归属
                ext["integrity"]["reviewer_calibration_reject_n"] = _cal.get("reject_n")
                ext["integrity"]["reviewer_calibration_reject_reason"] = _cal.get("reject_reason")
                ext["integrity"]["reviewer_review_pre_submit_n"] = _cal.get("stage_pre_submit_n")
                ext["integrity"]["reviewer_review_validation_n"] = _cal.get("stage_validation_n")
                ext["integrity"]["reviewer_review_stage_unknown_n"] = _cal.get("stage_unknown_n")
                # 本 run 的**提交期**裁决分布（`submit.review` 轨迹，与上者不同母体：
                # registry 是全库累计，这里是这一个 run 走到底的那几次提交）
                for _k in ("review_approve", "review_revise", "review_reject", "review_none"):
                    ext["integrity"][f"submit_{_k}_n"] = int((_stage_block or {}).get(_k) or 0)
    except Exception:
        pass

    time_meta = ext.get("time_meta") or {}
    # 缺陷 PA（§70.291）：读数与出处成对产生（纪律 400）。
    _total_turns, _turns_source = resolve_total_turns(s.get("turns_completed"), m.get("turns_observed"))

    scorecard: dict[str, Any] = {
        "run_id": run_id,
        "created_at": time_meta.get("created_at") or utc_now_iso(),
        "schema_version": 4,
        "time_meta": time_meta,
        "headline": ext.get("headline") or {},
        "summary": {
            # 缺陷 PA（§70.291）：这个字段修前恒等于 `llm_calls`（`turns_completed` 从没被写过），
            # 而真轮数在轨迹的 `turn` 事件里——两个量中位差 6.27 倍。现在真值 + 出处一起落盘，
            # `llm_calls` 作为另一个量单独列；测不到就是 `None`（不印 0、不借调用次数顶替）。
            "total_turns": _total_turns,
            "turns_source": _turns_source,
            "llm_calls": m.get("llm_calls"),
            # 母体为 0（事件不足 2 条、跨度不到 1 分钟）⇒ `None`，不再用 `or 0.1` 编一个下限。
            "wall_time_minutes": wall_min,
            "eval_throughput": eval_throughput,
            # 缺陷 PB（§70.292）：修前是 `int((input_k_tokens + output_k_tokens) * 1000)` ——
            # 拿两个**圆整过的展示值**反推出一个「精确到个位」的总量（真语料 186/187 个 run
            # 与真值不等，|差| p50 32 / max 97 tokens），缺 `usage_total` 时还印 0。
            # 现在三个值都是 `usage_total` 的原始计数、`tokens_source` 声明出处，缺测是 `None`。
            "total_tokens": m.get("total_tokens"),
            "input_tokens": m.get("input_tokens"),
            "output_tokens": m.get("output_tokens"),
            "tokens_source": m.get("tokens_source"),
            # 缺陷 PE（§70.295）：分母是**总量**（输入+输出），与 bench 的
            # `cost_per_candidate_k_tokens` 同源；输出基座的历史读数另名留档。
            "token_factor_yield": token_yield,
            "token_factor_yield_basis": token_yield_basis,
            "token_factor_yield_unmeasured": token_yield_unmeasured,
            "output_token_factor_yield": output_token_yield,
            # 缺值原样透传（`or 0.0` 会把「没有 input token」印成「命中率 0%」）。
            "cache_hit_rate": m.get("cache_hit_rate"),
            # 缺陷 ML（§70.222）：`compute_utilization` 已被 `min(1.0, ·)` 夹过 ⇒ 换名 +
            # 去夹取。读数可以 >1，含义是「累计工具耗时 ÷ 墙钟（并行工具调用）」。
            "tool_time_ratio": tool_time_ratio,
            "valid_attempt_ratio": valid_attempt_ratio,
            # 母体随读数走（纪律 251）：只给率不给分母，读表的人分不清「没调工具」
            # 「工具全成功」与「工具耗时超过墙钟」。
            "tool_minutes": tool_min,
            "output_k_tokens": output_k,
            # 千 token 的口径随读数走：缺测是 `None`，不是 0.0（缺陷 PB，§70.292）。
            "tokens_measured": output_k is not None,
            "n_tool_results": n_results,
            "n_tool_errors": n_errors,
        },
        "funnel": {
            # 缺陷 PG（§70.297）：这一段修前是**手抄白名单**——`_parse_steps` 数到 16 个
            # 计数器，这里只点名了 4 个（`stage_one_pass/fail`、`gate_pass/fail`）。丢掉
            # 的 12 个里，`blind_pass`/`blind_fail`（现网重算：非零 83 / 165 个 run）、
            # `gate_fail_after_store`（非零 12 个 run）、`stage_two_pass`/`stage_two_fail`
            # （1 / 11 个 run）、`review_revise`/`review_none`（8 / 4 个 run）全是前面几轮
            # 专门修出来的读数（LZ 候选池≠生产入场、MC 提交期裁决、OZ 盲测分母）⇒
            # scorecard（面板 / bench / `compare_scorecards` / `finalize_run` 的读面）
            # 上一个都读不到；更糟的是由它们折算的 `stage_two_invocation_pct` /
            # `dropped_before_stage_two` 却在盘上——分母被丢掉、比值留着（纪律 379 的
            # 整块版），`scripts/benchmark_agent_run.py` 的「质量漏斗转化」一节因此
            # 只能印「入池 N 个 / 过线率 X%」，印不出「过线之后有几个真进了二阶段、
            # 几个被引擎门判掉、盲测拦住了几次」。
            # 改成整块铺开：计数器由 `_parse_steps` 决定，白名单只用于覆盖与补派生量。
            **_stage_block,
            "unique_train_evaluated": unique_train,
            # 分母来源随读数走（纪律 251）：`offline` 轨迹去重 / `summary` 兜底 / `absent`
            "unique_train_source": unique_train_source,
            # 分母的判据与兄弟计数（缺陷 PD / §70.294）：只给「评过 N 个」而不给
            # 「另有 M 个被拦住、根本没跑」，读表的人会把它当「试过 N 个」。
            "unique_train_criterion": m.get("unique_train_criterion"),
            "unique_train_blocked": m.get("unique_train_blocked"),
            "candidate_stored": cand_stored,
            # 出处随读数走（缺陷 PG，纪律 400）：`submit_records` = 提交记录口径
            # （`run_summary.candidate_funnel`，写侧直传），`offline_tool_results` =
            # 只数工具结果里 `candidate_stored=True` 的行。两个口径在 12 个 run 上
            # 分别是 1/2 与 0，谁在位必须自报。
            "candidate_stored_source": cand_stored_source,
            "candidate_stored_offline": m.get("stored_candidate"),
            "production_stored": prod_stored,
            "production_stored_source": prod_stored_source,
            "production_stored_offline": m.get("stored_production"),
            # 候选 → 正式的整条转化链（缺陷 PF / §70.296 落地、缺陷 PG 转发）：
            # 上轮把三个率写进了 `run_summary.candidate_funnel`，但 scorecard 这一段
            # 一直没转发 ⇒ 现网重算 174/174 份 scorecard 上 `val_to_candidate_rate` /
            # `candidate_to_production_rate` / `val_to_production_rate` / `auto_rescue`
            # **一个都不在场**，而 scorecard 才是面板与 bench 读的那一面。
            # 每个率旁边带自己的母体声明（`*_basis`，纪律 416）。
            "val_to_candidate_rate": cf.get("val_to_candidate_rate"),
            "val_to_candidate_rate_basis": cf.get("val_to_candidate_rate_basis"),
            "candidate_to_production_rate": cf.get("candidate_to_production_rate"),
            "candidate_to_production_rate_basis": cf.get("candidate_to_production_rate_basis"),
            "val_to_production_rate": cf.get("val_to_production_rate"),
            "val_to_production_rate_basis": cf.get("val_to_production_rate_basis"),
            "train_to_val_rate": cf.get("train_to_val_rate"),
            "train_to_val_rate_incl_auto": cf.get("train_to_val_rate_incl_auto"),
            "unique_val_evaluated": cf.get("unique_val_evaluated"),
            "unique_val_effective": cf.get("unique_val_effective"),
            "unique_val_blocked": cf.get("unique_val_blocked"),
            "auto_rescue": cf.get("auto_rescue"),
            # 两个规范率与 `m["funnel"]`（264-266 行）**同源同义**：该阶段
            # pass ÷ (pass + fail)。缺陷 MK 之前这里写的是「入库候选 ÷ 评过表达式」，
            # 同一个字段名两把尺子，而这一把才是落盘给 finalize/bench 读的。
            "stage_one_yield_pct": _stage_block.get("stage_one_yield_pct"),
            "gate_survival_pct": _stage_block.get("gate_survival_pct"),
            "stage_two_invocation_pct": _stage_block.get("stage_two_invocation_pct"),
            # 旧口径换名保留（不是同一个母体，不能挂「海选过线率」这个名字）
            "candidate_store_rate_pct": candidate_store_rate,
            "candidate_store_rate_basis": "candidate_records_per_eval_expr",
            "candidate_to_production_pct": candidate_to_production,
            "unsubmitted_promising": len(s.get("unsubmitted_promising") or []),
            "near_miss_count": m.get("near_miss_count") or 0,
            "overfit_suspected": audit["overfit_suspected"],
            # 缺陷 PH / §70.298：`overfit_suspected` 变成三态（`None` = 未审到），同时把
            # 状态词、状态出处、审计条数与覆盖率分母一起下发——修前这个段只有一个布尔量，
            # 读者无法区分「审了 0 个」与「审了 3 个且都干净」。
            "overfit_status": audit["status"],
            "overfit_status_source": audit["status_source"],
            "overfit_audited": audit["n_audited"],
            "overfit_train_evaluated": audit["n_train_evaluated"],
            "overfit_val_evaluated": audit["n_val_evaluated"],
            "overfit_coverage_pct": audit["coverage_pct"],
            "overfit_coverage_basis": audit["coverage_basis"],
            "overfit_verdict_criterion": audit["verdict_criterion"],
        },
        "cognition": {
            "prediction_confirmed": p_conf,
            "prediction_contradicted": p_contra,
            "prediction_partial": pv.get("partial", 0),
            "prediction_unverifiable": pv.get("unverifiable", 0),
            "confirmed_ratio_pct": conf_ratio_pct,
            "ablation_added_value": av.get("conditioning_added_value", 0) if av else None,
            "ablation_destroyed_value": av.get("conditioning_destroyed_value", 0) if av else None,
            "ablation_flipped_signal": av.get("conditioning_flipped_signal", 0) if av else None,
            "ablation_neutral": av.get("neutral", 0) if av else None,
            "ablation_unverifiable": av.get("unverifiable", 0) if av else None,
            # 缺陷 MI / §70.219：`av` 为空曾是「一次消融都没跑过」，却被写成**五个 0.0**
            # ⇒ 报表读成「消融了 0 次、没有一次有增量」，而真相是「这个维度从未被测量」。
            # 全语料 306 份 scorecard 五个计数全 0，而 `ablation_check` 键在全语料里
            # **0 条**（生产者根本没落地，见 `interactions.validate_interaction` 的修复）。
            # 缺值必须与「测过且为 0」分开（纪律 221/243/246/248）。
            "ablation_source": "observed" if av else "not_instrumented",
            # 缺陷 MH / §70.218：这里原来是 `m.get(...) or 0.0` ⇒ 「没算过」被印成
            # 「撞死路率 0.0」（纪律 218）。缺值原样透传，前端/报表按 None 渲染 `—`。
            "dup_dead_end_rate": m.get("dup_dead_end_rate"),
        },
        "exploration": ext.get("exploration") or {},
        "dynamics": ext.get("dynamics") or {},
        "quality": ext.get("quality") or {},
        "cost": ext.get("cost") or {},
        "process": ext.get("process") or {},
        "integrity": ext.get("integrity") or {},
        "gate_failure_reasons": m.get("gate_fail_reasons") or {},
        "stage_one_failure_reasons": m.get("stage_one_fail_reasons") or {},
        "oos_retention": {
            "median_ic_retention": median_retention,
            "matched_count": len(ic_retentions),
        },
    }

    try:
        out_file = run_path / "scorecard.json"
        atomic_write_text(out_file, json.dumps(scorecard, ensure_ascii=False, indent=2) + "\n")
    except Exception:
        pass

    return scorecard


# ── Reviewer 校准（跨 run 全局，扫两个 registry）─────────────────────

def reviewer_calibration(candidate_registry: Path, production_registry: Path) -> dict:
    """reviewer 意见（review_status）× 因子最终结局（promotion_status/所在库）。

    2026-12-09（缺陷 MA）三处口径订正：
    ①**词表收口**：registry 侧历史写 verdict 原值（`approve`/`revise`/`reject`），
      而 submit payload 写 `approved`/`rejected` ⇒ 同一个 approve 在两个来源里被数成
      两个桶。现在一律按 `registry_io.normalize_review_status` 归一。
    ②**母体可见**：`lift` 需要 approve 与 revise 两个桶同时存在，缺一个就是 `None`。
      只留一个 `None` 无法区分「没有 approve 样本」「没有 revise 样本」「两个都缺」
      ——按纪律 221/222 把 `approve_n`/`revise_n`/`unknown_n` 与 `lift_reason` 一起返回。
    ③**正式库旧条目**（本次之前晋升的）`review_status` 已丢，读侧不猜，归入 `"?"`，
      并由 `unknown_n` 单独计数。
    """
    def _load(path: Path) -> dict:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def _label(entry: dict) -> str:
        raw = entry.get("review_status")
        if raw is None or str(raw).strip() == "":
            return "?"
        return normalize_review_status(raw)

    def _stage(entry: dict) -> str:
        """裁决归属阶段（缺陷 MC）。缺键不猜：`review_stage` 是 2026-12-09 起才写的。"""
        return normalize_review_stage(entry.get("review_stage")) or "?"

    rows: list[dict] = []
    production = _load(production_registry)
    for name, e in production.items():
        rows.append({"name": name, "review": _label(e), "stage": _stage(e), "outcome": "promoted"})
    for name, e in _load(candidate_registry).items():
        if name in production:
            continue  # 已晋升条目以 production 侧为准
        ps = str(e.get("promotion_status") or "candidate")
        outcome = {"engine_gate_failed": "gate_failed", "stage_two_failed": "stage_two_failed"}.get(ps, "candidate_alive")
        rows.append({"name": name, "review": _label(e), "stage": _stage(e), "outcome": outcome})

    crosstab: dict[str, dict[str, Any]] = {}
    for r in rows:
        bucket = crosstab.setdefault(r["review"], {"n": 0, "promoted": 0, "candidate_alive": 0,
                                                   "gate_failed": 0, "stage_two_failed": 0,
                                                   "stage_pre_submit": 0, "stage_validation": 0,
                                                   "stage_unknown": 0})
        bucket["n"] += 1
        if r["outcome"] in bucket:
            bucket[r["outcome"]] += 1
        _sk = {"pre_submit": "stage_pre_submit", "validation": "stage_validation"}.get(
            r["stage"], "stage_unknown")
        bucket[_sk] += 1
    for b in crosstab.values():
        b["alive_rate"] = round((b["promoted"] + b["candidate_alive"]) / b["n"], 3) if b["n"] else None

    def _rate(verdict: str) -> float | None:
        b = crosstab.get(verdict)
        return b["alive_rate"] if b else None

    approve_rate, revise_rate = _rate(REVIEW_STATUS_APPROVE), _rate(REVIEW_STATUS_REVISE)
    approve_n = int((crosstab.get(REVIEW_STATUS_APPROVE) or {}).get("n") or 0)
    revise_n = int((crosstab.get(REVIEW_STATUS_REVISE) or {}).get("n") or 0)
    reject_n = int((crosstab.get(REVIEW_STATUS_REJECT) or {}).get("n") or 0)
    unknown_n = int((crosstab.get("?") or {}).get("n") or 0)
    stage_counts = {
        "pre_submit": sum(int(b.get("stage_pre_submit") or 0) for b in crosstab.values()),
        "validation": sum(int(b.get("stage_validation") or 0) for b in crosstab.values()),
        "unknown": sum(int(b.get("stage_unknown") or 0) for b in crosstab.values()),
    }
    if approve_rate is None and revise_rate is None:
        lift_reason = "no_reviewed_sample"
    elif approve_rate is None:
        lift_reason = "no_approve_sample"
    elif revise_rate is None:
        lift_reason = "no_revise_sample"
    else:
        lift_reason = None
    # 缺陷 MC：`reject` 桶结构性为 0 —— `submit.py` 在 `write_candidate_registry`
    # **之前**就 `return payload`，被 reject 的候选不进任何库 ⇒ 「reject 一个都没
    # 存活」永远是恒真式（纪律 218 的形态：没有样本不许读成 0%）。这里显式说明，
    # 免得把 0 当成「reject 的因子全死了」。
    reject_reason = None
    if reject_n == 0:
        reject_reason = "reject_exits_before_store"
    return {
        "crosstab": crosstab,
        "n_total": len(rows),
        "stage_counts": stage_counts,
        "calibration": {
            "approve_alive_rate": approve_rate,
            "revise_alive_rate": revise_rate,
            "lift": round(approve_rate - revise_rate, 3) if approve_rate is not None and revise_rate is not None else None,
            "approve_n": approve_n,
            "revise_n": revise_n,
            "reject_n": reject_n,
            "reject_reason": reject_reason,
            "unknown_n": unknown_n,
            "lift_reason": lift_reason,
            "stage_pre_submit_n": stage_counts["pre_submit"],
            "stage_validation_n": stage_counts["validation"],
            "stage_unknown_n": stage_counts["unknown"],
        },
    }


# ── 评估期裁决的「裁决者」维度（缺陷 MD）────────────────────────────
# `factor_review` 事件里的 `verdict` 是**三个不同裁决者**共用的一个词表：
#   ① `research_spec_metric_precheck` —— 纯规则（train/val IC、ICIR、coverage、
#      保留比、符号一致性、EvaluationProfile 规则）当场判 `revise`，**不调 LLM**；
#   ② `agentscope_factor_reviewer` —— 模型裁决；`_repaired` 是同一模型输出经正则
#      捞回来的（判定仍来自模型文本，算同档）；
#   ③ `reviewer_parse_guard` —— **格式故障兜底**，模型没给出可解析的 verdict，
#      合成一个 `reject`。它不是任何人下的判断，单独一档。
# 读侧把三者当同一个「revise/reject」数了两年，量级差 2.6 倍（实测 546 : 347）。
REVIEW_DECIDER_RULE = "rule_precheck"
REVIEW_DECIDER_LLM = "llm_reviewer"
REVIEW_DECIDER_PARSE_GUARD = "parse_guard"
REVIEW_DECIDER_UNKNOWN = "unknown"

REVIEW_DECIDER_ALIASES: dict[str, str] = {
    "research_spec_metric_precheck": REVIEW_DECIDER_RULE,
    "agentscope_factor_reviewer": REVIEW_DECIDER_LLM,
    "agentscope_factor_reviewer_repaired": REVIEW_DECIDER_LLM,
    "reviewer_parse_guard": REVIEW_DECIDER_PARSE_GUARD,
}


def normalize_review_decider(value: Any) -> str:
    """`factor_review.source` → 裁决者档位。未知/缺失一律 `unknown`，不按日期猜。"""
    key = str(value or "").strip()
    if not key:
        return REVIEW_DECIDER_UNKNOWN
    return REVIEW_DECIDER_ALIASES.get(key, REVIEW_DECIDER_UNKNOWN)


def reviewer_activity(events: list[dict[str, Any]]) -> dict[str, Any]:
    """评估期 `factor_review` 事件按「裁决者」分档（缺陷 MD，2026-12-10）。

    为什么必须分档：同一个 `approve` 有三套母体——
      - 规则预检：只会输出 `revise`（分母含它 = 任何一个「通过率」被结构性压低）；
      - 模型裁决：唯一真能输出 `approve` 的一档；
      - 解析兜底：只会输出 `reject`（模型没给出判定，不是判定结果）。
    修前 `reviewer approve 率` 读成 5/896 = 0.56%，分档后是 **5/347 = 1.44%**，
    `reject 71` 里还有 3 条是兜底合成的。全部样本来自 validation 阶段
    （`_metric_precheck` 在 `stage != validation` 时直接返回 None）。

    读数一律带母体（纪律 222）：`llm_approve_rate` 为 None 时给出
    `llm_approve_reason`，把「没有模型裁决」与「模型裁决里没有 approve」分开。
    """
    by_decider: Counter[str] = Counter()
    by_pair: dict[str, Counter[str]] = defaultdict(Counter)
    novelty_by_decider: dict[str, Counter[str]] = defaultdict(Counter)
    total = 0
    for e in events or []:
        if not isinstance(e, dict) or e.get("event") != "factor_review":
            continue
        decider = normalize_review_decider(e.get("source"))
        verdict = str(e.get("verdict") or "").strip().lower() or "none"
        by_decider[decider] += 1
        by_pair[decider][verdict] += 1
        novelty_by_decider[decider][str(e.get("novelty") or "none").strip().lower() or "none"] += 1
        total += 1

    llm_n = int(by_decider.get(REVIEW_DECIDER_LLM) or 0)
    llm_approve_n = int(by_pair[REVIEW_DECIDER_LLM].get("approve") or 0)
    llm_approve_rate = round(llm_approve_n / llm_n, 4) if llm_n else None
    if llm_approve_rate is None:
        llm_approve_reason = "no_llm_review_sample"
    else:
        llm_approve_reason = None
    rule_n = int(by_decider.get(REVIEW_DECIDER_RULE) or 0)
    return {
        "total": total,
        "deciders": dict(by_decider.most_common()),
        "by_decider": {k: dict(v) for k, v in by_pair.items()},
        "novelty_by_decider": {k: dict(v) for k, v in novelty_by_decider.items()},
        "rule_precheck_n": rule_n,
        "llm_reviewer_n": llm_n,
        "parse_guard_n": int(by_decider.get(REVIEW_DECIDER_PARSE_GUARD) or 0),
        "decider_unknown_n": int(by_decider.get(REVIEW_DECIDER_UNKNOWN) or 0),
        # 规则预检占全部裁决的份额：越高，"reviewer 的通过率"越是规则的表态。
        "rule_share": round(rule_n / total, 4) if total else None,
        "llm_approve_n": llm_approve_n,
        "llm_approve_rate": llm_approve_rate,
        "llm_approve_reason": llm_approve_reason,
        # 全样本 approve 率（旧读法，保留以便与历史数字对账；口径已标明含规则档）
        "approve_rate_all_deciders": round(
            sum(int(c.get("approve") or 0) for c in by_pair.values()) / total, 4) if total else None,
        "stage_known_n": sum(1 for e in (events or []) if isinstance(e, dict) and e.get("stage")),
    }
