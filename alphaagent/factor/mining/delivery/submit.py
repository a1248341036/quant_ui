"""挖掘会话内因子交付入库。"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _safe_float(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


from alphaagent.factor.types import IngestPolicy
from alphaagent.factor.ingest import (
    align_values_to_rows,
    clip_values,
    compute_ingest_metrics,
    ingest_factor,
    materialize_factor,
)
from alphaagent.factor.metrics import annualized_long_group_excess_return
from alphaagent.factor.mining.service import StockEvalService
from alphaagent.factor.zoo import DEFAULT_FACTORLIB_ROOT, FactorZoo, SimilarityMatrix
from alphaagent.factor.zoo.similarity import (
    SIM_UNMEASURED_NO_NEIGHBOR,
    SIMILARITY_BASIS_SAMPLED,
    SIMILARITY_KIND,
    cross_sectional_pearson_mean,
    similarity_unmeasured,
)
from alphaagent.factor.mining.registry_io import (
    REVIEW_STAGE_PRE_SUBMIT,
    load_mining_registry,
    normalize_review_status,
    set_candidate_review,
    set_candidate_promotion,
    patch_candidate_entry,
    upsert_mining_registry,
    write_candidate_registry,
)
from alphaagent.factor.mining.submit_verdict import finalize_submit_payload
from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria
from alphaagent.factor.mining.delivery_checker import (
    DeliveryChecker,
    corr_readout,
    coverage_of,
    day_count_of,
    val_retention_ratio,
)
from alphaagent.factor.mining.runlog import log_step
from core import factor_categories


def _materialize_for_submit(
    expr: str, session: Any, panel: pd.DataFrame, *, name: str = ""
):
    """S1 交付物化：**全量口径**——一次对完整面板求值，与实盘/入库同一个值。

    历史与推翻过程（诊断文档 §70，2026-12-05）：本函数前身 ``_materialize_split_aware``
    把 train/val/test 三段切片**分别求值**再拼回，理由有三条——与评估引擎同切片对象、
    命中 ``FactorValueCache``、DSL 中间数组按段暂驻。2026-12 实测把第一条前提推翻了：

    - **分段求值不提供任何前视保护**。TS 算子只回看历史，把每段改成「带全部前置历史
      求值再切片」后与全量求值**逐点完全相同**（``aj_split_materialize.py`` 实测 6/6
      因子 0 行差异，含 ``TS_RANK(...,500)`` / ``EMA`` / ``CHIP_ENTROPY``）。截断的是
      历史，不是未来。
    - **代价是真实的**：段首 ``min(window-1, 段长)`` 天的值不真实。val 段 484 天里，
      窗口 120 的因子有 24.6% 的天数受影响、窗口 250 有 51.4%、窗口 500 整段 100%；
      全池 152 个因子有 20 个（13.2%）过半、1 个整段。
    - **后果不是小扰动**：同一因子 ``m_comb_skew_std_kurt120_volg`` 的 ``excess_annual``
      在 val 上差 **−23.8pp**、在 OOS 上差 **+22.9pp**——**符号随窗口翻**。纯损伤不该
      有方向翻转；翻转说明它注入的是与窗口位置相关的随机损伤，而非恒定偏移。

    于是改为全量口径：**一个表达式在整个仓库里只有一个值**（与库入库路径
    ``ingest.prepare_stored_values`` → ``materialize_to_canonical`` 一致），交付门禁量的
    就是这个值。内存代价实测（7.07M 行 / 23–26 列，psutil ``peak_wset``）：全量比分段
    多 **+0.40~+1.20 GB**（绝对峰值 3.9→4.6GB），远小于 submit 链路自身峰值，
    不构成取舍理由。

    落一条 ``submit.materialize`` 步骤日志（``mode=full``），保持该步骤在生产可观测。
    """
    started = time.perf_counter()
    result = materialize_factor(expr, panel, cache=getattr(session, "factor_cache", None))
    log_step(
        "submit.materialize",
        name,
        mode="full",
        ms=round((time.perf_counter() - started) * 1000),
    )
    return result


def _visible_range_of(session: Any) -> tuple[str, str] | None:
    """会话的挖掘可见区间（train ∪ val，剔除盲测段）；取不到返回 None。

    返回 None 时调用方应**跳过**依赖该区间的检查——绝不回落到全区间，
    否则等于把盲测段数据算出的结论回流给 LLM。
    """
    ctx = getattr(session, "ctx", None)
    if ctx is None:
        return None
    try:
        return ctx.visible_range()
    except Exception:  # noqa: BLE001 — 区间不可知 = 不做该检查
        return None


def _candidate_registry_similarity(
    cand_values: np.ndarray,
    panel: pd.DataFrame,
    candidate_registry_path: Path,
    *,
    exclude_factor_id: str | None = None,
    min_pairs: int = 30,
    top_k: int = 3,
    cache=None,
    visible_range: tuple[str, str] | None = None,
) -> dict[str, Any] | None:
    """候选因子与候选 registry 中已有因子的截面 Pearson 相似度。

    候选 registry 中的因子只有 DSL 表达式、无 dense values，需要在会话域
    panel 上重新求值。返回与 SimilarityMatrix.cross_sectional_neighbor_report
    同结构的 dict，或 None（registry 为空/无可比因子时）。

    ``visible_range``：挖掘期 LLM 可见区间（train ∪ val）。会话 panel 覆盖到
    盲测段，而本函数结果（top_neighbors 含 expr）会回流给 LLM，故调用方须传
    ``StockEvalContext.visible_range()`` 以剔除盲测段；``None`` 保持全区间
    语义（仅供离线脚本/测试使用）。
    """
    from alphaagent.dsl import eval_factor
    from alphaagent.factor.align import align_series_to_panel

    # ── 盲测隔离：panel 与其行序对齐的 cand_values 必须同步收窄 ──
    if visible_range is not None:
        start, end = visible_range
        dt = panel.index.get_level_values("datetime")
        mask = np.asarray((dt >= pd.Timestamp(start)) & (dt <= pd.Timestamp(end)))
        if not bool(mask.all()):
            panel = panel[mask]
            cand_values = np.asarray(cand_values)[mask]
        if len(panel) == 0:
            return None

    registry = load_mining_registry(candidate_registry_path)
    if not registry:
        return None

    new_series = pd.Series(np.asarray(cand_values, dtype=np.float64), index=panel.index)
    corrs: list[tuple[str, float, str]] = []  # (factor_id, corr, name)

    # 逐日截面 Pearson 相关均值（在 panel 的 MultiIndex 上直接计算，
    # 不依赖 cross_sectional_pearson_mean，因为后者需要 RowIndex 而非 MultiIndex）。
    def _panel_cs_pearson_mean(a: pd.Series, b: pd.Series, *, min_pairs: int = 30) -> float:
        from alphaagent.factor.metrics import _day_slices

        vals: list[float] = []
        slices = _day_slices(a.index)
        if slices is not None:
            bounds, day_vals = slices
            av_all = a.to_numpy(dtype=np.float64)
            bv_all = b.to_numpy(dtype=np.float64)
            for st, en in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
                av = av_all[st:en]
                bv = bv_all[st:en]
                mask = np.isfinite(av) & np.isfinite(bv)
                if mask.sum() < min_pairs:
                    continue
                av, bv = av[mask], bv[mask]
                av = av - av.mean()
                bv = bv - bv.mean()
                denom = float(np.sqrt((av * av).sum() * (bv * bv).sum()))
                if denom <= 0.0:
                    continue
                vals.append(float((av * bv).sum() / denom))
        else:
            for ts, a_sub in a.groupby(level="datetime", sort=False):
                b_sub = b.xs(ts, level="datetime")
                av = a_sub.to_numpy(dtype=np.float64)
                bv = b_sub.to_numpy(dtype=np.float64)
                mask = np.isfinite(av) & np.isfinite(bv)
                if mask.sum() < min_pairs:
                    continue
                av, bv = av[mask], bv[mask]
                av = av - av.mean()
                bv = bv - bv.mean()
                denom = float(np.sqrt((av * av).sum() * (bv * bv).sum()))
                if denom <= 0.0:
                    continue
                vals.append(float((av * bv).sum() / denom))
        if not vals:
            return float("nan")
        return float(np.mean(vals))

    for fid, entry in sorted(registry.items()):
        if fid == exclude_factor_id or not isinstance(entry, dict):
            continue
        expr_text = str(entry.get("expr") or "").strip()
        if not expr_text:
            continue
        try:
            if cache is not None:
                old_raw = cache.evaluate(expr_text, panel, lambda: eval_factor(expr_text, panel))
            else:
                old_raw = eval_factor(expr_text, panel)
            if not isinstance(old_raw, pd.Series):
                continue
            old_aligned = align_series_to_panel(old_raw, panel)
        except Exception:
            continue
        old_series = pd.Series(np.asarray(old_aligned, dtype=np.float64), index=panel.index)
        corr = _panel_cs_pearson_mean(new_series, old_series, min_pairs=min_pairs)
        if np.isfinite(corr):
            name = str(entry.get("name") or fid)
            corrs.append((fid, float(corr), name))

    if not corrs:
        return None

    corrs.sort(key=lambda p: abs(p[1]), reverse=True)
    max_abs = max(abs(c) for _, c, _ in corrs)
    top_slice = corrs[:top_k] if top_k > 0 else []

    return {
        "kind": SIMILARITY_KIND,
        "basis": "candidate_registry_reeval",
        "max_abs_corr": max_abs,
        "top_neighbors": [
            {"factor_id": fid, "name": name, "cs_corr": corr}
            for fid, corr, name in top_slice
        ],
    }


def slug_factor_id(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(name).strip().lower())
    return re.sub(r"_+", "_", s).strip("_") or "factor"


#: 触发「替换候选」提示的相关性门槛（缺陷 DX 收口：原先是 `_detect_replacement` 里的
#: 裸 0.4，与 `ProductionCriteria.max_abs_corr` 默认值同数但语义不同——这里是**标记**
#: 不是拦截，所以刻意不复用那个字段，只把数字收口成命名常量）。改它 = 改提示灵敏度，
#: 不影响任何准入判定。
REPLACEMENT_CORR_TRIGGER = 0.4


def _detect_replacement(
    similarity_report: dict[str, Any],
    new_metrics: dict[str, Any],
    zoo: "FactorZoo",
) -> dict[str, Any] | None:
    """检测新因子是否显著优于高相关旧因子，标记替换候选。

    触发条件：与正式库因子相关性 >= 0.4 且新因子 IC/ICIR 均比旧因子高 50% 以上。
    仅标记不执行——返回 replacement_candidate dict 供人工确认。

    相关性读数是**三态**（缺陷 OR，docs §70.282）：修前 `float(similarity_report.get(
    "max_abs_corr", 0))` 让缺键与「没测到」都变成 0.0（并会对 `None` 抛 `TypeError`）
    —— 这里方向恰好无害（0.0 < 0.4 ⇒ 不标记），但同一句写法在准入侧就是放行判决，
    故一并收口成 `corr_readout`。
    """
    readout = corr_readout(similarity_report)
    if not readout["measured"] or readout["value"] < REPLACEMENT_CORR_TRIGGER:
        return None

    top_neighbors = similarity_report.get("top_neighbors") or []
    if not top_neighbors:
        return None

    old_neighbor = top_neighbors[0]
    old_factor_id = str(old_neighbor.get("factor_id") or "")
    if not old_factor_id:
        return None

    # 从 catalog 读取旧因子元信息，指标存在 extra["metrics"] 中
    old_meta = zoo.catalog.get(old_factor_id)
    if old_meta is None:
        return None

    old_metrics = old_meta.extra.get("metrics", {}) if isinstance(old_meta.extra, dict) else {}
    old_ic = abs(float(old_metrics.get("ic", 0) or 0))
    old_icir = abs(float(old_metrics.get("icir", 0) or 0))
    if old_ic < 0.001:
        return None

    new_ic = abs(float(new_metrics.get("ic", 0) or 0))
    new_icir = abs(float(new_metrics.get("icir", 0) or 0))

    # 替换条件：新因子 IC 和 ICIR 均比旧因子高 50% 以上，且新因子 IC >= 0.03
    if new_ic > old_ic * 1.5 and new_icir > old_icir * 1.5 and new_ic >= 0.03:
        return {
            "old_factor_id": old_factor_id,
            "old_factor_name": old_neighbor.get("name"),
            "old_cs_corr": abs(float(old_neighbor.get("cs_corr", 0))),
            "old_ic": round(old_ic, 6),
            "old_icir": round(old_icir, 6),
            "new_ic": round(new_ic, 6),
            "new_icir": round(new_icir, 6),
            "improvement_ratio": round(new_ic / old_ic, 2) if old_ic else None,
            "action": "replace_after_approval",
            "note": "检测到新因子显著优于旧因子，建议人工确认后 deprecate 旧因子",
        }
    return None



_INGEST_METRICS_CACHE_MAX = 96


def _ingest_metrics_fingerprint(policy: IngestPolicy) -> str:
    """冻结 dataclass 的标量字段指纹：窗口/口径任一不同 → 缓存键不同。"""
    fields = {f.name: getattr(policy, f.name) for f in dataclasses.fields(policy)}
    return hashlib.sha256(
        json.dumps(fields, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]


def _cached_ingest_metrics(
    cache: dict,
    key: tuple[str, str],
    compute: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """submit 内 train/val/全窗 ingest 指标的会话级缓存。

    同一因子值数组 + 同一窗口口径在单次 run 内必复现，直接复用免去 20~30s
    的重复指标计算；命中返回拷贝，调用方原地修改（如补 val_long_excess）
    不污染缓存；FIFO 上限防长 run 膨胀。
    """
    hit = cache.get(key)
    if hit is not None:
        return dict(hit)
    metrics = compute()
    cache[key] = dict(metrics)
    while len(cache) > _INGEST_METRICS_CACHE_MAX:
        cache.pop(next(iter(cache)))
    return metrics


def _gate_caliber_patch(
    gate: dict[str, Any] | None, *, prefix: str = "engine_gate_"
) -> dict[str, Any]:
    """把一次门禁裁决的**口径**（ruler / thresholds / diagnostics / eval_params /
    bench_metrics）打包成平级键。

    缺陷 DL（docs §68.9，2026-12-05 修）：``gate.metrics`` 里那 9 个裸数字
    （``excess_annual`` / ``max_drawdown`` / …）**不足以复现**——同一因子在不同
    口径下 ``excess_annual`` 能移动 3.25 倍（§33.6 五源台账），而 ``materialize``
    一维单独就能在 val 上差 −23.8pp、OOS 上差 +22.9pp 且**符号跟窗口翻**（§68.8）。
    不带 ``ruler`` 的数字，事后无法判断出自哪把尺子。

    实测缺口（本函数加入前）：``candidate_main`` 152 条里 ``engine_gate`` 覆盖 133，
    而 ``engine_gate_ruler`` 覆盖 **0**、``engine_gate_test`` 覆盖 **0**——因为
    133 条走的是 ``set_candidate_promotion(metrics_patch=_eg_metrics_patch(...))``
    这条退出路径，过去它只打包真值。``production_main`` 那 1 条更彻底：
    ``ingest_metrics`` 里 ``engine_gate`` / ``engine_gate_test`` 都有，
    ``engine_gate_ruler`` / ``engine_gate_test_ruler`` 都没有。

    ``prefix`` 用于 test 段（``"engine_gate_test_"`` ⇒ ``engine_gate_test_ruler``），
    与 val 段的键名保持一致的命名法。
    """
    out: dict[str, Any] = {}
    if not isinstance(gate, dict):
        return out
    for suffix, src in (
        ("ruler", "ruler"),
        ("thresholds", "thresholds"),
        ("diagnostics", "diagnostics"),
        # 缺陷 CY（2026-12-05 补全）：`thresholds` 只装**判定阈值**（6~10 个键），
        # `min_window_days` / `top_n` / `freq` / `amount_q` / `capital` /
        # `selection_pct` 这些**改变净值结果但不参与裁决**的执行参数不在里面。
        # `run_engine_gate` 早就算好了 `eval_params`（§25.4），但过去没有任何
        # 落库路径带上它 —— 于是「这个 +23% 是在 10 万本金 / top_n=5 / 日频下算的」
        # 仍然只能靠猜。这里一并打包成 `engine_gate_eval_params`。
        ("eval_params", "eval_params"),
        # 缺陷 GN（docs §70.115）：`run_engine_gate` 早就把基准自己的指标算好并返回
        # （`engine_gate.py` 的 `bench_metrics`，来自 `core/engine/result.py:113`），
        # 但**本函数一个键都没打包** ⇒ 归档里永远只有 `ruler.bench_annual` 一个数字，
        # 「这条超额是相对什么算的、对面夏普/回撤多少」仍然答不上（§47.2 / BU 的另一半：
        # BU 只把年化挂进 ruler，指标全丢）。基准是超额的分母，分母不可追溯的超额
        # 不可复核——与 `ruler` 缺失同一性质（§70.10 / DL）。
        ("bench_metrics", "bench_metrics"),
    ):
        val = gate.get(src)
        if isinstance(val, dict) and val:
            out[f"{prefix}{suffix}"] = dict(val)
    return out


def _eg_metrics_patch(engine_gate_result: dict[str, Any] | None) -> dict[str, Any] | None:
    """把 engine_gate 的回测真值打包成 ``set_candidate_promotion`` 的 metrics 补丁。

    缺陷 R（docs/alphaagent_effect_diagnosis_20261203.md §12.19）：早先只有
    ``ingest_factor`` 成功那条路会把 ``engine_gate`` 真值写进 registry
    （``enriched_metrics``），而全池 152 个候选只有 2 个走到那里——128 个
    ``stage_two_failed`` + 22 个 ``engine_gate_failed`` 在之前就 return 了。
    实测 registry 里 ``metrics.engine_gate.metrics.excess_annual`` 覆盖 0/152，
    导致 §11.3 的 AUC 0.739 / ρ=+0.470 无法从磁盘复核，每次都要重算。

    返回 ``None`` 时 ``set_candidate_promotion`` 不写该键（此行为已废止，见下）。

    ── 缺陷 AA（2026-12-05，docs §31.3）────────────────────────────────────
    原实现在 ``engine_gate_result`` 不是 dict（即引擎裁决**从未执行**）时返回
    ``None``，于是 registry 里 ``metrics.engine_gate = None`` 同时表示三种完全
    不同的状态，审计时无法分辨：

      (a) 引擎裁决**从未执行** —— 交付资格不成立（实测
          `funda_ocfps_x_price_blend3p_cd5_ema3` 就是这种，却停在 promoted）；
      (b) 执行了但没产出 metrics（回测报错 / policy 缺键）；
      (c) 执行了、判了失败 —— 这条会被 ``engine_gate_passed=False`` 标出来，
          但 (a)(b) 没有任何标记。

    现在无论哪条路径都写一个显式标记：
      · ``engine_gate_present``：引擎裁决是否**真的执行过**；
      · ``engine_gate_status``：``"missing"`` / ``"no_metrics"`` / ``"executed"``。

    这样"没跑过"变成可查询的事实，而不是靠 `engine_gate is None` 猜。
    """
    if not isinstance(engine_gate_result, dict):
        return {"engine_gate_present": False, "engine_gate_status": "missing"}
    metrics = engine_gate_result.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return {"engine_gate_present": False, "engine_gate_status": "no_metrics"}
    return {
        "engine_gate": metrics,
        "engine_gate_present": True,
        "engine_gate_status": "executed",
        "engine_gate_passed": bool(engine_gate_result.get("passed")),
        "engine_gate_fail_reasons": list(engine_gate_result.get("fail_reasons") or []),
        "engine_gate_window": engine_gate_result.get("window"),
        "engine_gate_freq": engine_gate_result.get("freq"),
        # 口径三件套（缺陷 DL）：与成功入库路径 `metrics[engine_gate_ruler]` 同名同义，
        # 让「引擎判了失败」的 133 条记录也带上尺子标签，否则这些数字永远不可复核。
        **_gate_caliber_patch(engine_gate_result),
        "engine_gate_selection": {
            "mode": engine_gate_result.get("selection_mode"),
            "pct": engine_gate_result.get("selection_pct"),
            "top_n": engine_gate_result.get("top_n"),
        },
    }


# 引擎回测的「方向」只有一个合法来源：**train 窗口**的 IC 符号（缺陷 KR，§70.189）。
# 旧写法在一个候选的流程里取了两把尺子：val 段 engine_gate 用 train∪val 的**合并**
# 符号（`stage_one_policy` 的 eval_start/eval_end 就是 train_start/val_end），
# 而同一份 payload 里 `val_long_excess` 用的是 train 符号 ⇒ **同一条记录的 val 段
# 两个「超额」可能按相反方向建仓**（纪律 62 的同族）：符号不稳定的因子——正是这道门
# 该拦的那批——合并后仍可能翻成 val 段的事后最优方向，val 超额被系统性抬高。
# 实测存量候选池 152 条 train / val / 全窗 IC **符号 0/152 反号** ⇒ 本条是潜伏缺陷，
# 修前修后净值逐位相同；但每个新池都会重新抽一次符号，不能指望它一直不发作。
GATE_DIRECTION_SOURCE = "train_ic"


def _gate_direction(
    metrics_train: dict[str, Any] | None, metrics: dict[str, Any] | None
) -> tuple[int, str]:
    """回测建仓方向：优先 train 窗口 IC 符号，缺失才回落到合并窗口并如实标注来源。

    返回 ``(sign, source)``，``source`` 随 ``ruler_extra["direction_source"]`` 落库——
    读数带着方向来源走，事后才能判断两条超额能不能同表比（纪律 73/79）。
    """
    for src, label in ((metrics_train, GATE_DIRECTION_SOURCE), (metrics, "pooled_ic")):
        if not isinstance(src, dict):
            continue
        raw = src.get("ic")
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val):
            continue
        return (1 if val >= 0 else -1), label
    return 1, "default_positive"


def _eg_not_evaluated(reason: str) -> dict[str, Any]:
    """``delivery_check.engine_gate`` 的「没跑到」态（缺陷 LZ，§70.211）。

    这一档的**三个状态必须能分开**，否则「没跑」会读成「跑了没过」（纪律 226）：

    · ``status="not_evaluated"``：候选在建仓回测之前就退出了（海选/盲测/正交性/review），
      ``passed=None`` —— 不是判它不过，是这一阶段不在它的母体里；
    · ``status="disabled"``：配置里 ``engine_gate.enabled`` 为假，本次不裁决；
    · ``status="executed"``：真跑过，``passed`` 是布尔裁决。

    修前这一档**根本不存在**：``delivery_check`` 只有 ``stage_one`` / ``stage_two`` /
    ``blind_test``（实测 602 条 submit 回执里 ``delivery_check.engine_gate`` 覆盖
    **0/602**），而 ``scripts/ingest_original_arm_factors.py:122`` 恰恰只读这个键
    ⇒ 那条链路的 ``gate`` 列永远是 ``None``。同一批回执顶层的 ``promotion_status``
    只在正交性拦截那一条出口上写过（实测 50/602，且 50 条全是「没入库」的），
    真正写了 registry 状态的 112 条一条都没有 ⇒ 读侧只能读成「没判」。
    """
    return {
        "passed": None,
        "skipped": True,
        "status": "not_evaluated",
        "fail_reasons": [],
        "reason": reason,
    }


def _eg_delivery_entry(
    engine_gate_result: dict[str, Any] | None,
    *,
    enabled: bool,
    freq: str | None = None,
) -> dict[str, Any]:
    """把引擎裁决整理成 ``delivery_check`` 里的第四档（缺陷 LZ，§70.211）。

    与 ``stage_one`` / ``stage_two`` / ``blind_test`` 同形（``passed`` + ``fail_reasons``），
    额外给 ``status`` / ``freq`` / ``window``，让「跑了没过」与「没跑」一眼可分。
    """
    if not enabled:
        return {
            "passed": None,
            "skipped": True,
            "status": "disabled",
            "fail_reasons": [],
            "reason": "engine_gate_disabled",
            "freq": freq,
        }
    if not isinstance(engine_gate_result, dict):
        return _eg_not_evaluated("engine_gate_not_run")
    return {
        "passed": bool(engine_gate_result.get("passed")),
        "skipped": False,
        "status": "executed",
        "fail_reasons": list(engine_gate_result.get("fail_reasons") or []),
        "freq": engine_gate_result.get("freq") or freq,
        "window": engine_gate_result.get("window"),
        "error": engine_gate_result.get("error"),
    }


def _stage_one_precheck_metrics(metrics_train: dict[str, Any]) -> dict[str, Any]:
    """stage_one 提前拒绝的落账指标：train 窗口指标 + 显式 ``train_*`` 扁平键。

    2026-10-06 OCR 修复（H-3）：正常交付路径会把 metrics_train 展平成 ``train_ic/
    train_icir/train_rank_ic``（见本文件 reported 构建处），下游研究记忆
    （``memory/ingestion.py``）与 registry 检索都读这些键；提前拒绝路径原先直接塞
    ``dict(metrics_train)``，没有扁平键，且把 ``group_means`` 大数组一并带走。

    **口径声明**：本 payload 的 ``ic/icir`` 是 **train 窗口**值（正常路径的 ``ic`` 是
    全窗口值）；val/test 指标**故意不产出**——盲测与 val 评估正是本优化要省下的
    数百秒。调用方以 payload 顶层的 ``blind_test_skipped`` +
    ``delivery_check.blind_test.skipped`` 区分"未执行"与"已执行无数据"。
    """
    out = dict(metrics_train)
    for key in ("ic", "icir", "rank_ic"):
        val = out.get(key)
        if val is None:
            continue
        try:
            if np.isfinite(float(val)):
                out[f"train_{key}"] = round(float(val), 6)
        except (TypeError, ValueError):
            continue
    qp = out.get("quantile_portfolio")
    if isinstance(qp, dict):  # 与正常路径一致：group_means 不进 payload
        out["quantile_portfolio"] = {k: v for k, v in qp.items() if k != "group_means"}
    return out


class FactorSubmitService:
    """两阶段提交：海选候选池，再精筛进入正式 FactorZoo。"""

    def __init__(
        self,
        service: StockEvalService,
        *,
        factorlib_path: Path | None = None,
        registry_path: Path | None = None,
        expr_dir: Path | None = None,
        repo_root: Path,
        research_mode: str = "technical",
        max_cs_corr: float = 0.8,  # DEPRECATED：仅兼容旧调用签名，不参与任何判定
        delivery_policy: dict[str, Any] | None = None,
        evaluation_policy: dict[str, Any] | None = None,
        similar_top_k: int = 3,
        overwrite: bool = False,
        auto_realign_panel: bool = True,
    ) -> None:
        self.service = service
        self.research_mode = research_mode
        self.factorlib_path = (
            Path(factorlib_path).expanduser().resolve()
            if factorlib_path is not None
            else factor_categories.production_dir(research_mode)
        )
        self.registry_path = (
            Path(registry_path).expanduser().resolve()
            if registry_path is not None
            else factor_categories.production_registry_path(research_mode)
        )
        self.expr_dir = (
            Path(expr_dir).expanduser().resolve()
            if expr_dir is not None
            else factor_categories.production_expr_dir(research_mode)
        )
        self.repo_root = Path(repo_root).resolve()
        self.delivery_policy = delivery_policy or {}
        self.evaluation_policy = dict(evaluation_policy or {})
        # 两阶段门槛单一来源：由 research_spec 注入的 delivery_policy 构造，
        # 缺失键回落 canonical 默认（与 DEFAULT_RESEARCH_SPEC 一致）。
        # 下游判定与 prompt 渲染统一读 self.criteria，不再散落硬编码默认值。
        self.criteria = DeliveryCriteria.from_spec(self.delivery_policy)
        # 入库口径标记（2026-10-26）：统计门（coverage/自相关/保留比/盲测）全关、
        # 仅按 IC/ICIR 判定时标记 "ic_icir_only"，否则 "standard"。
        # 写入测试候选/正式两路 registry，前端据此在因子库打徽标。
        self.gate_scope = (
            "ic_icir_only"
            if (
                float(self.criteria.candidate.min_coverage or 0) <= 0
                and float(self.criteria.candidate.min_cs_autocorr or 0) <= 0
                and float(self.criteria.candidate.min_val_ic_retention or 0) <= 0
                and not self.criteria.blind_test.enabled
            )
            else "standard"
        )
        self.checker = DeliveryChecker(self.criteria)
        self.similar_top_k = similar_top_k
        self.overwrite = overwrite
        self.auto_realign_panel = auto_realign_panel

    def _ensure_factorzoo(self, session) -> "FactorZoo":
        """打开生产因子库；首次使用未初始化时用会话域 panel 自动初始化。

        原 submit() 中两处相同的 FileNotFoundError→init_library 块收敛于此，
        避免 LLM 对未初始化 production 目录反复碰壁。

        走 `FactorZoo.open_cached`（按 manifest/rows.parquet/factors.parquet 的文件戳复用）：
        大库索引 `index/rows.parquet` 实测 77MB / 14.3M 行，单次解析 2~4s、常驻 ~1GB RSS，
        而本方法**每次 submit 都被调用**；12 路并发跑同一批 submit 时 ≈ 12GB 纯重复解析。
        缓存命中的语义与 `open` 相同（入库后 factors.parquet 变动即失效重开），
        所以「刚入库的因子看不到」不会发生。
        """
        try:
            return FactorZoo.open_cached(self.factorlib_path)
        except FileNotFoundError:
            # 因子库未初始化（首次使用新 research_mode 的 production 目录）。
            # 用会话域 panel 自动初始化，避免 LLM 反复碰壁。
            from alphaagent.factor.zoo.index import init_library

            panel = session.panel
            if panel is None or len(panel) == 0:
                raise ValueError("session_panel_empty")
            from alphaagent.data.adapters.cnequity import is_cne_source

            panel_path_str = ""
            ctx = session.ctx
            if ctx.panel_path and is_cne_source(ctx.panel_path):
                panel_path_str = "D:\\Quant\\quant_ui\\cne:"
            elif ctx.panel_path:
                panel_path_str = str(Path(ctx.panel_path).resolve())
            init_library(
                self.factorlib_path,
                panel=panel,
                panel_path=Path(panel_path_str) if panel_path_str else None,
                n_sample_rows=200_000,
                max_factors=2048,
            )
            return FactorZoo.open_cached(self.factorlib_path)

    @property
    def candidate_factorlib_path(self) -> Path:
        return factor_categories.candidate_dir(self.research_mode)

    @property
    def candidate_registry_path(self) -> Path:
        return factor_categories.candidate_registry_path(self.research_mode)

    @property
    def candidate_expr_dir(self) -> Path:
        return factor_categories.candidate_expr_dir(self.research_mode)

    def _ortho_replacement_settings(self) -> tuple[bool, float]:
        """候选池优胜替换开关与倍数：evaluation_policy 显式值 → 模式默认 → 关。"""
        defaults: dict[str, Any] = {}
        try:
            from alphaagent.factor.mining.research_spec import default_research_spec

            defaults = (default_research_spec(self.research_mode).get("evaluation_policy") or {})
        except Exception:  # noqa: BLE001 — 默认值读取失败按关闭处理，保旧行为
            defaults = {}
        pol = {**defaults, **(self.evaluation_policy or {})}
        allow = pol.get("allow_ortho_replacement") is True
        try:
            ratio = float(pol.get("ortho_replacement_min_val_ratio", 1.15))
        except (TypeError, ValueError):
            ratio = 1.15
        return allow, ratio

    @staticmethod
    def _selected_metric_signed(metrics: dict[str, Any] | None, ic_metric: str) -> float | None:
        if not isinstance(metrics, dict):
            return None
        key = {"rank": "rank_ic", "winsor_label": "winsor_label_ic"}.get(ic_metric, "ic")
        v = metrics.get(key)
        if isinstance(v, bool) or v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if np.isfinite(f) else None

    def _is_candidate_only_corr_band(
        self, stage_two_reasons: list[str], similarity_report: dict[str, Any] | None
    ) -> bool:
        """stage_two 仅因 max_cs_corr 失败且相关落在 [正式线, 候选线) ⇒ 候选池可用层。"""
        if list(stage_two_reasons or []) != ["max_cs_corr"]:
            return False
        ro = corr_readout(similarity_report)
        if not ro.get("measured"):
            return False
        low = float(self.criteria.production.max_abs_corr)
        high = float(self.criteria.candidate.max_abs_corr)
        return low <= float(ro["value"]) < high

    def _commit_candidate_replacement(self, plan: dict[str, Any]) -> dict[str, Any]:
        """落盘提交候选池优胜替换计划（仅在新候选已写入候选池后调用）。"""
        replaced_at = datetime.now(timezone.utc).isoformat()
        patch_candidate_entry(
            self.candidate_registry_path,
            factor_id=str(plan["replaced_factor_id"]),
            fields={
                "dropped_from_ml": True,
                "replaced_by": str(plan["replaced_by"]),
                "replaced_at": replaced_at,
            },
        )
        return {**plan, "executed": True, "replaced_at": replaced_at}

    def _try_candidate_replacement(
        self,
        orthogonality: dict[str, Any],
        *,
        metrics_train: dict[str, Any],
        val_metrics: dict[str, Any],
        factor_id: str,
        factor_name: str,
        label_col: str,
        blind_passed: bool,
        blind_sign_consistent: bool,
        commit: bool = True,
    ) -> dict[str, Any] | None:
        """正交自锁墙的优胜替换（2026-12-18）：只在候选池层、同口径、严格更强时执行。

        保护正式库：blocked_source != candidate_registry 一律不替换；promoted 条目、
        跨 label 频段、盲测未过/方向不一致、指标缺失或任一门槛不满足均返回 None。
        ``commit=False`` 时只做纯判定并返回待提交计划（不写盘）；``commit=True``
        （直接调用兼容默认）同时落盘给旧候选打 dropped_from_ml/replaced_by/replaced_at。
        """
        allow, ratio = self._ortho_replacement_settings()
        if not allow or bool(orthogonality.get("passed")):
            return None
        if str(orthogonality.get("blocked_source") or "") != "candidate_registry":
            return None
        old_id = str(orthogonality.get("blocked_factor_id") or "")
        if not old_id or old_id == factor_id:
            return None
        if not blind_passed or not blind_sign_consistent:
            return None
        registry = load_mining_registry(self.candidate_registry_path)
        old_entry = registry.get(old_id)
        if not isinstance(old_entry, dict):
            return None
        old_status = str(old_entry.get("promotion_status") or "")
        if old_status == "promoted":
            return None
        old_m = old_entry.get("metrics") if isinstance(old_entry.get("metrics"), dict) else {}
        _ingest_cfg = old_entry.get("ingest_config") if isinstance(old_entry.get("ingest_config"), dict) else {}
        old_label = (
            old_entry.get("label_col") or old_entry.get("eval_label")
            or old_m.get("label_col") or _ingest_cfg.get("label_col")
        )
        if not old_label or str(old_label) != str(label_col or ""):
            return None
        ic_metric = getattr(self.criteria.candidate, "ic_metric", "pearson") or "pearson"
        new_train_signed = self._selected_metric_signed(metrics_train, ic_metric)
        new_val_signed = self._selected_metric_signed(val_metrics, ic_metric)
        if new_train_signed is None or new_val_signed is None:
            return None
        new_train_abs, new_val_abs = abs(new_train_signed), abs(new_val_signed)
        blocked = orthogonality.get("blocked_entry_metrics")
        if not isinstance(blocked, dict):
            blocked = {}

        def pick(sources: tuple[dict[str, Any], ...], keys: tuple[str, ...]) -> float | None:
            for src in sources:
                if not isinstance(src, dict):
                    continue
                for key in keys:
                    v = src.get(key)
                    if v is None or isinstance(v, bool):
                        continue
                    try:
                        f = float(v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(f):
                        return f
            return None

        if ic_metric == "rank":
            old_train = pick((blocked, old_m), ("train_rank_ic", "rank_ic"))
            old_val = pick((blocked, old_m), ("val_rank_ic",))
        elif ic_metric == "winsor_label":
            old_train = pick((blocked, old_m), ("train_winsor_label_ic", "winsor_label_ic"))
            old_val = pick((blocked, old_m), ("val_winsor_label_ic",))
        else:
            old_train = pick((blocked, old_m), ("train_ic",))
            old_val = pick((blocked, old_m), ("val_ic",))
        if old_train is None or old_val is None:
            return None
        old_train_abs, old_val_abs = abs(old_train), abs(old_val)
        if new_train_abs <= 0 or new_val_abs <= 0:
            return None
        if new_val_abs < old_val_abs * ratio:
            return None
        if new_train_abs < old_train_abs * 1.0:
            return None
        plan = {
            "executed": False,
            "replaced_factor_id": old_id,
            "replaced_by": factor_id,
            "replacing_factor_name": factor_name,
            "ic_metric": ic_metric,
            "label_col": str(label_col),
            "old_promotion_status": old_status or None,
            "thresholds": {
                "ortho_replacement_min_val_ratio": ratio,
                "min_train_ratio": 1.0,
            },
            "before": {
                "train_abs": old_train_abs, "val_abs": old_val_abs,
                "train_signed": old_train, "val_signed": old_val,
                "metrics": dict(blocked or old_m),
            },
            "after": {
                "train_abs": new_train_abs, "val_abs": new_val_abs,
                "train_signed": new_train_signed, "val_signed": new_val_signed,
                "pearson_ic": _safe_float(metrics_train.get("ic")),
                "rank_ic": _safe_float(metrics_train.get("rank_ic")),
                "val_pearson_ic": _safe_float(val_metrics.get("ic")),
                "val_rank_ic": _safe_float(val_metrics.get("rank_ic")),
            },
        }
        if commit:
            return self._commit_candidate_replacement(plan)
        return plan

    def submit(
        self,
        session_id: str,
        *,
        multi_line_expr: str,
        factor_name: str,
        comment: str,
        evaluation_evidence: dict[str, Any] | None = None,
        review_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        orthogonality_hook: Callable[[], dict[str, Any]] | None = None,
        interaction: dict[str, Any] | None = None,
        rebalance_freq: str | None = None,
        increment_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """提交因子并返回回执；**唯一的公开出口**。

        缺陷 MM（§70.223）：终局裁决曾只以 `error` / `skipped_reason` / `promotion_status`
        等五个字段隐式表达，读者各自反推，于是 92.2% 的确定性拒收在记忆层被记成
        「评估未产出」（`eval_error`）。现在所有退出路径统一过
        `submit_verdict.finalize_submit_payload`，回执里必有 `verdict` + `verdict_stage`。
        """
        return finalize_submit_payload(
            self._submit_impl(
                session_id,
                multi_line_expr=multi_line_expr,
                factor_name=factor_name,
                comment=comment,
                evaluation_evidence=evaluation_evidence,
                review_hook=review_hook,
                orthogonality_hook=orthogonality_hook,
                interaction=interaction,
                rebalance_freq=rebalance_freq,
                increment_metrics=increment_metrics,
            )
        )

    def _submit_impl(
        self,
        session_id: str,
        *,
        multi_line_expr: str,
        factor_name: str,
        comment: str,
        evaluation_evidence: dict[str, Any] | None = None,
        review_hook: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        orthogonality_hook: Callable[[], dict[str, Any]] | None = None,
        interaction: dict[str, Any] | None = None,
        rebalance_freq: str | None = None,
        increment_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        expr = multi_line_expr.strip()
        if not expr:
            return {
                "ok": False,
                "stored": False,
                "error": "multi_line_expr_required_non_empty_string",
                "error_type": "ToolArgumentsError",
            }
        if not str(comment).strip():
            return {
                "ok": False,
                "stored": False,
                "error": "comment_required_non_empty_string",
                "error_type": "ToolArgumentsError",
            }

        factor_id = slug_factor_id(factor_name)
        name = str(factor_name).strip() or factor_id
        t0 = time.perf_counter()

        def _stage_ms() -> int:
            """自 submit 起的累计耗时（ms）；各阶段日志行间差值即阶段耗时。"""
            return round((time.perf_counter() - t0) * 1000)

        log_step("submit.start", name)

        engine_cfg = self.delivery_policy.get("production", {}).get("engine_gate") or {}
        allowed_freqs = [str(f).lower() for f in (engine_cfg.get("allowed_freqs") or ["daily"])]
        chosen_freq = str(rebalance_freq or engine_cfg.get("freq") or "daily").lower()
        if chosen_freq not in allowed_freqs:
            return {
                "ok": False,
                "stored": False,
                "error": f"invalid_rebalance_freq: {chosen_freq} (allowed={allowed_freqs})",
                "error_type": "ToolArgumentsError",
            }

        try:
            session = self.service.sessions.get(session_id)
        except KeyError:
            return {
                "ok": False,
                "stored": False,
                "error": f"session_not_found: {session_id}",
                "error_type": "SessionError",
            }

        ctx = session.ctx
        try:
            zoo = self._ensure_factorzoo(session)
        except ValueError as e:
            if str(e) == "session_panel_empty":
                return {
                    "ok": False,
                    "stored": False,
                    "error": "session_panel_empty",
                    "error_type": "SessionError",
                }
            raise

        # ③ 会话域复用：submit 全程在挖掘会话驻内存 panel 上评估，
        #    不再全量重载因子库域 panel（两者行集本就不同——库含全部历史；
        #    旧行为的二次构建曾触发 float64 合并的 8.69GiB OOM）。
        #    相似度抽样与最终入库通过键映射 (datetime, instrument) 对齐。
        panel = session.panel
        if panel is None or len(panel) == 0:
            return {
                "ok": False,
                "stored": False,
                "error": "session_panel_empty",
                "error_type": "SessionError",
            }

        stage_one_policy = IngestPolicy.from_context(
            ctx, max_cs_corr=self.criteria.candidate.max_abs_corr, similar_top_k=self.similar_top_k
        )
        # ①+③ 会话域物化：长度恒等于 panel 行数，指标直接可算。
        # 全量口径（2026-12-05 缺陷 AJ 收口，docs §70）：一个表达式全仓一个值。
        # 旧的分段物化（train/val/test 分别求值）实测不提供任何前视保护，只是把段首
        # min(window-1,段长) 天的历史截断（val −23.8pp / OOS +22.9pp，符号随窗口翻）；
        # 内存代价实测只有 +0.4~1.2GB，不是取舍理由。
        t_mat = time.perf_counter()
        materialized = _materialize_for_submit(expr, session, panel, name=name)
        mat_ms = round((time.perf_counter() - t_mat) * 1000)
        cand_values = materialized.values
        if stage_one_policy.clip_pct is not None:
            lo_pct, hi_pct = float(stage_one_policy.clip_pct[0]), float(stage_one_policy.clip_pct[1])
            cand_values, _ = clip_values(cand_values, lower_pct=lo_pct, upper_pct=hi_pct)
        values_by_key = pd.Series(cand_values, index=panel.index)
        # ST 剔除（与评估引擎/入库指标同一份掩码）：**只用于指标口径**——组合回测、
        # 引擎回测、val 多头超额在剔除 ST 后的横截面上计算（与 train/val/盲测三段
        # 的 IC 口径一致）；落库值（values_by_key → canonical）与相似度抽样保持原值，
        # 不改动因子库产物。ingest 指标走 compute_ingest_metrics 内部同名掩码。
        from alphaagent.factor.metrics.st_mask import mask_values as _st_mask_values

        metric_values = _st_mask_values(cand_values, panel)
        metric_series = pd.Series(metric_values, index=panel.index, dtype=np.float32)
        values_fp = hashlib.sha1(
            np.ascontiguousarray(cand_values, dtype=np.float32).tobytes()
        ).hexdigest()
        ingest_cache: dict = getattr(session, "_ingest_metrics_cache", None)
        if ingest_cache is None:
            ingest_cache = session._ingest_metrics_cache = {}

        def _ingest_metrics_cached(policy: IngestPolicy) -> dict[str, Any]:
            key = (values_fp, _ingest_metrics_fingerprint(policy))
            return _cached_ingest_metrics(ingest_cache, key, lambda: compute_ingest_metrics(cand_values, panel, policy))

        # ① 统计门槛前置（train-only 准入口径 + 换手可行性）：
        #    - 准入看 train 窗口，防止 val 衰减被混合窗口稀释；
        #    - cs_autocorr 硬门淘汰排名日度剧变的不可交付因子；
        #    - 任一不达标直接拒绝，跳过最贵的相似度对比。
        t_train = time.perf_counter()
        metrics_train = _ingest_metrics_cached(
            dataclasses.replace(stage_one_policy, val_end=ctx.train_end)
        )
        # 增量轨（2026-10-20）：把挖掘阶段算好的「对现有因子库组合的增量」并入
        # train metrics，供 StageOneStats 的增量分支判定（raw 门未过时的"或"分支）。
        # 只接受白名单键，其余一律忽略 —— 防止调用方误塞字段污染证据字典。
        if increment_metrics:
            for _k in ("resid_ic", "increment"):
                _v = increment_metrics.get(_k)
                if _v is not None:
                    metrics_train[_k] = _v
            logger.info(
                "增量轨证据已并入 train metrics: resid_ic=%s increment=%s",
                metrics_train.get("resid_ic"), metrics_train.get("increment"),
            )
        train_ms = round((time.perf_counter() - t_train) * 1000)
        # 组合换手预检：quantile_portfolio 提前到门槛前算一次（全窗口径——
        # 换手是因子结构性属性，与窗口无关），供 stage_one 换手硬门与最终报告复用，
        # 避免高换手因子走完全流程才在 engine_gate 被拒。
        # **口径说明（两把尺子，刻意解耦）**：下面这段十分组是**研究口径**——收益序列取
        # panel[label_col]、cost_bps=0、holding_days 对齐 label 名义持有期；它只服务
        # stage_one 与三段对比的筛查。最终交付口径是 engine_gate（按 freq 调仓、含成本、
        # 不读 label），两套数字不可互相换算。主档 technical 即 label_1d 打分 + weekly 交付，
        # 完整说明见 core/research_modes.py 顶部"label 口径 vs 调仓频率"。
        from alphaagent.factor.metrics import quantile_portfolio_metrics
        # holding_days 对齐 label 名义持有期（label_20d → 20）：避免 20 日收益被
        # 逐日重叠计入 20 次，组合年化/回撤/夏普全部失真（曾致回撤虚标 99%）。
        label_digits = "".join(ch for ch in str(ctx.label_col) if ch.isdigit())
        qp_holding_days = max(1, int(label_digits) if label_digits else 1)
        t_qp = time.perf_counter()
        qp_metrics = quantile_portfolio_metrics(
            metric_series, panel[ctx.label_col],
            n_groups=10, cost_bps=0.0, holding_days=qp_holding_days,
            depth_ks=(5, 10, 20, 50, 100),
        )
        # L1 可成交域透镜留档：与评估层同源三规则（可负担/次日非涨停停牌/am20
        # 下限）收窄候选池后重算同一条深度曲线，registry 留档供离线分析
        # 「深度损耗 + 可成交性损耗」，不参与任何门槛。
        try:
            from alphaagent.factor.metrics.tradable import tradable_mask
            from core import trading_config as _gate_tc

            _mask, _diag = tradable_mask(
                panel,
                capital=_gate_tc.GATE_CAPITAL,
                target_count=_gate_tc.GATE_TOP_N,
                lot_size=_gate_tc.LOT_SIZE,
                min_am20_yuan=_gate_tc.GATE_MIN_AM20_YUAN,
            )
            _lens = quantile_portfolio_metrics(
                metric_series, panel[ctx.label_col],
                n_groups=10, cost_bps=0.0, holding_days=qp_holding_days,
                depth_ks=(5, 10, 20, 50, 100),
                eligibility=_mask.to_numpy(dtype=bool), depth_only=True,
            )
            qp_metrics["depth_curve_tradable"] = _lens.get("depth_curve")
            qp_metrics["tradable_domain"] = {
                "available": bool(_lens.get("available")),
                "mask_coverage": _diag.get("coverage"),
                "avg_daily_coverage": _diag.get("avg_daily_coverage"),
                "budget_per_name": _diag.get("budget_per_name"),
                "affordable_max_price": _diag.get("affordable_max_price"),
            }
        except Exception:  # noqa: BLE001 — 透镜失败不影响主指标
            qp_metrics["depth_curve_tradable"] = None
            qp_metrics["tradable_domain"] = {"available": False}
        qp_ms = round((time.perf_counter() - t_qp) * 1000)
        metrics_train["quantile_portfolio"] = qp_metrics
        # 三段多头组合指标（2026-09-11，ema3 教训）：train/val/盲测各算一次十分组
        # 多头组合，详情页并排展示"样本内 vs 盲测"的收益落差，杜绝只看样本内误判。
        portfolio_by_segment: dict[str, Any] = {}
        try:
            factor_series = metric_series
            dt_level = panel.index.get_level_values("datetime")
            label_series = panel[ctx.label_col]
            for _seg, (_s, _e) in {
                "train": (ctx.train_start, ctx.train_end),
                "val": (ctx.val_start, ctx.val_end),
                "test": (ctx.test_start, ctx.resolved_test_end()),
            }.items():
                try:
                    _mask = (dt_level >= pd.Timestamp(_s)) & (dt_level <= pd.Timestamp(_e))
                    if int(_mask.sum()) == 0:
                        continue
                    portfolio_by_segment[_seg] = quantile_portfolio_metrics(
                        factor_series[_mask], label_series[_mask],
                        n_groups=10, cost_bps=0.0, holding_days=qp_holding_days,
                    )
                except Exception:  # noqa: BLE001 — 单段失败不影响其他段
                    continue
        except Exception:  # noqa: BLE001 — 分段指标是增益信息，绝不阻断提交
            portfolio_by_segment = {}
        if portfolio_by_segment:
            metrics_train["portfolio_by_segment"] = portfolio_by_segment
        # 门槛前三段耗时分解：DSL 物化 / train 指标 / 组合换手预检
        log_step("submit.precheck", name, mat_ms=mat_ms, train_ms=train_ms, qp_ms=qp_ms)

        # ── stage_one 统计/换手预检（盲测之前，2026-10-06 内存优化 ④）────────
        # stage_one_stats 只依赖 metrics_train（:492 已算）+ qp_metrics（:510 已算，
        # :547 已写入 metrics_train["quantile_portfolio"]），不依赖盲测 test_metrics。
        # 提前判定：统计/换手/自相关任一不达标直接拒绝，跳过盲测的
        # compute_ingest_metrics（~488s + ~2GB，是 submit 路径最贵的一步）。
        # 多数候选因子死在 stage_one 统计门（IC/覆盖/换手/自相关），盲测对它们是纯浪费。
        # 语义等价性：原流程 blind_test→stage_one_stats，新流程 stage_one_stats→blind_test；
        #   - stage_one 失败：原流程 blind_test 通过后走到 :644 被拒，新流程直接拒（跳过盲测）→ 同结果；
        #   - blind_test 失败：原流程 :620 被拒，新流程 stage_one 通过后跑盲测被拒 → 同结果；
        #   - 两者都过：继续 val_retention/similarity → 同结果。
        stage_one_result = self.checker.stage_one_stats(
            metrics_train, rebalance_freq=chosen_freq
        )
        gate_reasons = stage_one_result.fail_reasons
        # 这一档比了哪三个数、门槛是多少、覆盖率取自哪个键（缺陷 OS，§70.283）：
        # 修前 `StageResult` 只有 `fail_reasons` 被取走，通过时的证据（含增量轨的
        # `raw_gate_failed` / `increment_track`）整段蒸发。
        stage_one_extra = dict(stage_one_result.extra or {})
        log_step(
            "submit.stage_one_stats",
            name,
            ic=metrics_train.get("ic"),
            icir=metrics_train.get("icir"),
            # 覆盖率键名（缺陷 OQ，§70.281）：`metrics_train` 出自
            # `compute_ingest_metrics` → `evaluate_on_panel`，键是 `coverage`；修前这里读
            # `factor_coverage`（评估引擎 summary 的名字，入库链路里从不存在）⇒ 每个 run 的
            # `submit.stage_one_stats` 覆盖率一律 null。（门槛判定 `StageOneStats` 读的是
            # `coverage`，所以只错在可观测性，不影响通过率。）
            coverage=metrics_train.get("coverage"),
            # 门**实际**读到的覆盖率与键名（缺陷 OS）：`coverage_of` 是唯一实现，
            # 这一行从此与 `<各档>.extra["coverage_key"]` 同源，不再各读各的。
            coverage_key=stage_one_extra.get("coverage_key"),
            autocorr=metrics_train.get("cs_pearson_autocorr"),
            turnover=(metrics_train.get("quantile_portfolio") or {}).get("avg_daily_side_turnover"),
            increment_track=stage_one_extra.get("increment_track") or None,
            raw_gate_failed=stage_one_extra.get("raw_gate_failed") or None,
            fail=gate_reasons or None,
            # 缺陷 OZ（§70.290）：`fail=` 从此只出判据名（可聚合），人读的句子与读数
            # 走 `fail_notes` / `fail_numbers`——两样都在，谁都不丢（纪律 388）。
            fail_notes=stage_one_extra.get("gate_notes") or None,
            fail_numbers=stage_one_extra.get("gate_numbers") or None,
            ms=_stage_ms(),
        )
        if gate_reasons:
            # stage_one 统计/换手不达标：直接拒绝，不跑盲测（省 ~488s + ~2GB）。
            # 可观测性/口径对齐（2026-10-06 OCR 修复 H-1/H-2/H-3）：
            #   1) 补打 submit.stage_one 兼容日志 —— run_metrics 按 "submit.stage_one |"
            #      行统计 stage_one_fail 与失败原因直方图（fail=[...]）；不补则该指标
            #      静默掉到 0，bench diff 会把"口径丢失"读成"改善"。
            #   2) error_type 与既有 stage_one 拒绝路径（本文件 StageOneDeliveryCheckError）
            #      统一，避免 _bucket_error 把同一类失败拆成两个桶。
            #   3) metrics 走 _stage_one_precheck_metrics（train_* 扁平键，与正常路径同源），
            #      并用 blind_test_skipped 显式声明盲测未执行（不再让 None 冒充"已执行无数据"）。
            log_step(
                "submit.stage_one",
                name,
                passed=False,
                fail=list(gate_reasons),
                # 缺陷 OZ（§70.290）：判据名之外，人读的句子与读数同行走。
                fail_notes=stage_one_extra.get("gate_notes") or None,
                fail_numbers=stage_one_extra.get("gate_numbers") or None,
                ms=_stage_ms(),
            )
            payload = {
                "ok": False,
                "stored": False,
                "factor_id": factor_id,
                "factor_name": name,
                "comment": comment.strip(),
                "interaction": interaction,
                "eval_range": {"start": ctx.train_start, "end": ctx.val_end},
                "metrics": _stage_one_precheck_metrics(metrics_train),
                "test_holdout": None,
                "blind_test_skipped": True,
                "candidate_stored": False,
                "rebalance_freq": chosen_freq,
                "delivery_check": {
                    "blind_test": {"passed": False, "fail_reasons": [], "skipped": True},
                    "stage_one": {"passed": False, "fail_reasons": list(gate_reasons),
                                  "extra": stage_one_extra},
                    "stage_two": {"passed": False, "fail_reasons": []},
                    # 缺陷 LZ（§70.211）：四档必须齐——这一档「没跑到」而不是「判它不过」。
                    "engine_gate": _eg_not_evaluated("blocked_at_stage_one_precheck"),
                },
                # 缺陷 LZ：终局状态每个出口都写，`not_stored` = 没有写任何 registry 状态。
                "promotion_status": "not_stored",
                "skipped_reason": f"stage_one_failed:{','.join(gate_reasons)}",
                "error_type": "StageOneDeliveryCheckError",
                "error": f"stage_one_failed:{','.join(gate_reasons)}",
            }
            return payload

        # ── 盲测终审（stage_one 统计门之后：统计不过的因子已提前拒绝，见上）────
        # test 段从未参与 train/val/engine_gate，是最干净的样本外验证。
        # IC 保留比 ≥ 0.50 + 方向一致性 → 不通过直接拒绝，不消耗后续算力。
        test_start = ctx.test_start
        test_end = ctx.resolved_test_end()
        test_report: dict[str, Any] | None = None
        test_error: str | None = None
        try:
            test_policy = dataclasses.replace(
                stage_one_policy,
                train_start=test_start,
                val_end=test_end,
            )
            test_metrics = _ingest_metrics_cached(test_policy)
            # 覆盖率键名（缺陷 OQ，§70.281）：`_ingest_metrics_cached` 走
            # `compute_ingest_metrics` → `evaluate_on_panel`，产出的键是 `coverage`；
            # 修前这里读 `factor_coverage`（那是评估引擎 summary 的键名，入库链路里
            # **从不存在**）⇒ 662 条盲测裁决的 `test_holdout.coverage` 全是 null。
            # 本语料取证：152/152 条 registry 的 `metrics.factor_coverage` 为 null，
            # 而 `metrics.coverage` 有值（0.9990）。不回落旧键：那是另一个产出方的名字。
            test_report = {
                "range": {"start": test_start, "end": test_end},
                "ic": test_metrics.get("ic"),
                "icir": test_metrics.get("icir"),
                "rank_ic": test_metrics.get("rank_ic"),
                "coverage": test_metrics.get("coverage"),
            }
            # 这条 IC 的分母（去重叠后有效天数，§70.280 的唯一助手）：`None` 不落键，
            # `0` 如实落（空窗是读数，不是缺失）。
            _test_days = day_count_of(test_metrics)
            if _test_days is not None:
                test_report["n_days"] = _test_days
            t_ic = metrics_train.get("ic")
            s_ic = test_metrics.get("ic")
            if t_ic is not None and s_ic is not None:
                t_sign = 1 if float(t_ic) >= 0 else -1
                s_sign = 1 if float(s_ic) >= 0 else -1
                test_report["sign_consistent"] = (t_sign == s_sign)
                # 保留比与 val 段共用同一个助手（三态；近零分母 ⇒ None 不是天文数字）
                _t_ret = val_retention_ratio(t_ic, s_ic)
                if _t_ret is not None:
                    test_report["ic_retention"] = round(_t_ret, 4)
        except Exception:
            test_report = {"error": "test_evaluation_failed"}
            test_metrics = {}
            # 区分「评估没跑出结果」与「因子在该窗没有 IC」（缺陷 OQ，§70.281）：
            # 前者是基础设施故障，后者是因子读数，修前两者共用 `blind_test_ic_missing`。
            test_error = "test_evaluation_failed"

        # 盲测终审门禁（enabled=False 时跳过）
        blind_result = self.checker.blind_test(
            metrics_train, test_metrics, test_error=test_error
        )
        log_step(
            "submit.blind_test",
            name,
            # 缺陷 OZ（§70.290）：这一行是盲测裁决的**唯一**轨迹，修前它连
            # `passed=` 都不打（通过态只有「没有 fail=」这一个反证），于是读数侧
            # 只能靠猜——`run_metrics` 当时猜的是 `submit_result` 行里的
            # `skipped=blind_test_failed`（285 条失败只数到 80）。裁决行自己说清楚。
            passed=bool(blind_result.passed),
            test_ic=test_report.get("ic"),
            retention=test_report.get("ic_retention"),
            sign=test_report.get("sign_consistent"),
            # 「这条 IC 是几天算出来的」进日志（纪律 347：份额/读数必须带分母）
            test_n_days=test_report.get("n_days"),
            fail=(blind_result.fail_reasons or None) if not blind_result.passed else None,
            ms=_stage_ms(),
        )
        if not blind_result.passed:
            payload = {
                "ok": False,
                "stored": False,
                "factor_id": factor_id,
                "factor_name": name,
                "comment": comment.strip(),
                "interaction": interaction,
                "eval_range": {"start": ctx.train_start, "end": ctx.val_end},
                "metrics": dict(metrics_train),
                "test_holdout": test_report,
                "candidate_stored": False,
                "rebalance_freq": chosen_freq,
                "delivery_check": {
                    "blind_test": {"passed": False, "fail_reasons": blind_result.fail_reasons},
                    "stage_one": {"passed": False, "fail_reasons": []},
                    "stage_two": {"passed": False, "fail_reasons": []},
                    # 缺陷 LZ（§70.211）：盲测就退了，引擎裁决不在母体里。
                    "engine_gate": _eg_not_evaluated("blocked_at_blind_test"),
                },
                "promotion_status": "not_stored",
                "skipped_reason": f"blind_test_failed:{','.join(blind_result.fail_reasons)}",
                "error_type": "BlindTestError",
                "error": f"blind_test_failed:{','.join(blind_result.fail_reasons)}",
            }
            return payload

        # stage_one_stats 已在盲测前预检（:587），此处 gate_reasons 沿用预检结果。
        # 盲测通过 + stage_one_stats 通过 → 继续 val_retention / similarity。
        val_metrics: dict[str, Any] = {}
        if not gate_reasons and ctx.val_start > ctx.train_end:
            # 样本外保留比：|val_ic|/|train_ic| ≥ 阈值且方向不反转
            val_metrics = _ingest_metrics_cached(
                dataclasses.replace(stage_one_policy, train_start=ctx.val_start)
            )
            retention_reasons = self.checker.stage_one_val_retention(
                metrics_train, val_metrics
            ).fail_reasons
            gate_reasons += retention_reasons
            # 保留比走与判定同一个助手（`|val_ic|/|train_ic|`，三态）：
            # 修前这里是 `abs(val_ic or 0) / (train_ic or 1e-12)`，train IC 为 0
            # 时印 1e10 量级的「保留比」、val IC 缺失时印 0.0（defect OP，§70.280）。
            retention = val_retention_ratio(
                metrics_train.get("ic"), val_metrics.get("ic")
            )
            log_step(
                "submit.val_retention",
                name,
                val_ic=val_metrics.get("ic"),
                val_icir=val_metrics.get("icir"),
                retention=round(retention, 4) if retention is not None else None,
                val_n_days=day_count_of(val_metrics),
                fail=retention_reasons or None,
                ms=_stage_ms(),
            )
            # val 多头端毛值超额（方向自适应）：IC 为正不代表多头组合为正，
            # alpha 可能全在空头端/中段排名——纯多头可交易口径必须单独为正。
            label_col = stage_one_policy.label_col
            if label_col in panel.columns:
                dt_level = panel.index.get_level_values("datetime")
                val_rows = (dt_level >= pd.Timestamp(ctx.val_start)) & (dt_level <= pd.Timestamp(ctx.val_end))
                f_val = metric_series[val_rows]
                l_val = panel[label_col][val_rows]
                if len(f_val) > 0:
                    dir_sign = 1 if float(metrics_train.get("ic") or 0.0) >= 0 else -1
                    val_metrics["val_long_excess"] = annualized_long_group_excess_return(
                        f_val, l_val, direction=dir_sign, holding_days=qp_holding_days
                    )
                    # 候选池 val 多头端超额门槛（2026-09-23）：纯多头可交易性预检，
                    # IC 为正不代表多头组合为正，val 段多头端年化超额必须 >= 阈值。
                    vle = val_metrics.get("val_long_excess")
                    if vle is not None and np.isfinite(float(vle)) \
                            and float(vle) < float(self.criteria.candidate.min_val_long_excess):
                        gate_reasons.append(
                            f"val_long_excess={float(vle):.4f} < "
                            f"{self.criteria.candidate.min_val_long_excess} "
                            f"(val 段多头端年化超额不足，纯多头不可交付)"
                        )

        similarity_report: dict[str, Any] | None = None
        candidate_similarity: dict[str, Any] | None = None
        production_similarity: dict[str, Any] | None = None
        if not gate_reasons:
            # ── 正式库相似度（抽样行快速口径）──
            # 正式库准入只查正式库：候选池内部冗余不卡正式库晋升
            # （候选池冗余由 dedup_candidate_factors.py 主动去重管理，
            #   而非让候选池因子互相挡死正式库准入——历史死锁根源）。
            zoo_report: dict[str, Any] | None = None
            if zoo.n_factors > 0:
                cand_sample = align_values_to_rows(
                    values_by_key, zoo.index.rows.iloc[zoo.index.sample_row_ids]
                )
                sim_matrix = SimilarityMatrix(zoo.paths, zoo.manifest.max_factors)
                zoo_report = sim_matrix.cross_sectional_neighbor_report(
                    zoo, None, top_k=stage_one_policy.similar_top_k,
                    candidate_sample=cand_sample,
                    date_max=ctx.val_end,
                )
            # 正式库为空（`zoo.n_factors == 0`）⇒ **没有可比对象**，不是「相似度 0」
            # （缺陷 OR，docs §70.282）。修前这里手搓一个 `max_abs_corr=0.0` 的 dict，
            # 于是「库里没有别的因子」在 stage_one/stage_two 读起来与「测过、完全不冗余」
            # 逐位相同。现在走唯一的「没测到」形状（`None` + 理由 + 分母）。
            production_similarity = zoo_report if zoo_report is not None else (
                similarity_unmeasured(reason=SIM_UNMEASURED_NO_NEIGHBOR)
            )

            similarity_report = production_similarity

            # ── 候选 registry 相似度（在会话域 panel 上对已有候选 DSL 重新求值）──
            # 仅作诊断/报告，不参与正式库准入拦截。
            # 盲测隔离：结果（top_neighbors 含 expr）会回流给 LLM，必须切到可见区间；
            # 区间不可知时跳过该检查而非回落到全区间。
            _visible = _visible_range_of(session)
            if _visible is not None:
                candidate_similarity = _candidate_registry_similarity(
                    cand_values, panel, self.candidate_registry_path,
                    exclude_factor_id=factor_id,
                    top_k=stage_one_policy.similar_top_k,
                    cache=getattr(session, "factor_cache", None),
                    visible_range=_visible,
                )
        # 准入判定：统计/换手/保留比任一不过即拒；全过再叠加相似度 corr 检查
        # （只查正式库，见上）。
        stage_one_ok = not gate_reasons
        stage_one_reasons = list(gate_reasons)
        if stage_one_ok:
            corr_result = self.checker.stage_one_correlation(production_similarity)
            stage_one_ok = corr_result.passed
            stage_one_reasons = corr_result.fail_reasons
        # `max_corr` 的第三态同屏落盘（缺陷 OR，docs §70.282）：修前这一行印 `0.0`
        # 有三重来源——真测到 0、缺键、正式库为空——日志里分不开。
        _sim_rec = production_similarity or {}
        log_step(
            "submit.stage_one",
            name,
            passed=stage_one_ok,
            max_corr=_sim_rec.get("max_abs_corr"),
            max_corr_unmeasured=_sim_rec.get("unmeasured_reason"),
            max_corr_n_compared=_sim_rec.get("n_compared"),
            max_corr_n_candidates=_sim_rec.get("n_candidates"),
            fail=stage_one_reasons or None,
            ms=_stage_ms(),
        )

        # 上报/存档指标仍用全窗口（与历史 registry 口径一致），附 train/val 分解。
        metrics = _ingest_metrics_cached(stage_one_policy)
        reported = dict(metrics)
        for src, prefix in ((metrics_train, "train"), (val_metrics, "val")):
            for key in ("ic", "icir", "rank_ic"):
                v = src.get(key)
                if v is not None and np.isfinite(float(v)):
                    reported[f"{prefix}_{key}"] = round(float(v), 6)
        # 覆盖率也要分解（缺陷 OS，docs §70.283）：**门读的是 train 窗**，而上面
        # `metrics` 是 `train_start ~ val_end` 的混合窗 ⇒ 修前档案里只有混合窗那一格，
        # 152/152 条 `train_coverage` 缺失，于是 **11/152 条候选的存档覆盖率低于它
        # 自己过的那道 0.85**（0.2618~0.8031），读者分不清「门坏了」还是「另一个窗口」。
        # IC/ICIR/RANKIC 早就有 train/val 前缀，覆盖率是唯一漏掉分解的判定量。
        _cov_main, _cov_key = coverage_of(metrics)
        reported["coverage_key"] = _cov_key
        reported["metrics_window"] = {
            "start": str(ctx.train_start),
            "end": str(ctx.val_end),
            "caliber": "train_start_to_val_end",
            "gate_window": {"start": str(ctx.train_start), "end": str(ctx.train_end),
                            "caliber": "train_only"},
        }
        for src, prefix in ((metrics_train, "train"), (val_metrics, "val")):
            _cov, _cov_src_key = coverage_of(src)
            if _cov is not None:
                reported[f"{prefix}_coverage"] = round(float(_cov), 6)
            if _cov_src_key is not None:
                reported[f"{prefix}_coverage_key"] = _cov_src_key
        # 判定现场一起存档（缺陷 OS）：三个数、三个门槛、覆盖率取自哪个键，以及
        # 增量轨是否把 raw 门捞回来过。修前 `StageResult.extra` 在 submit 与
        # `DeliveryChecker.stage_one_stats` 两层都被丢掉 ⇒ 「靠增量轨进的候选」
        # 与「raw 门本来就过」在档案里同形。
        if stage_one_extra:
            reported["stage_one_precheck"] = stage_one_extra
        t_ic, v_ic = metrics_train.get("ic"), val_metrics.get("ic")
        # 入库字段与判定同源（`|val|/|train|`；近零分母 ⇒ 不写该键，而不是写 NaN/天文数字）
        _v_ret = val_retention_ratio(t_ic, v_ic)
        if _v_ret is not None:
            reported["val_ic_retention"] = round(_v_ret, 4)
        vle = val_metrics.get("val_long_excess")
        if vle is not None and np.isfinite(float(vle)):
            reported["val_long_excess"] = round(float(vle), 6)

        # 组合层收益指标（多头年化/夏普等）：复用门槛前的 qp_metrics，不重算。
        if stage_one_ok:
            reported["quantile_portfolio"] = {
                k: (round(float(v), 6) if isinstance(v, (int, float)) and np.isfinite(float(v)) else v)
                for k, v in qp_metrics.items()
                if k not in {"group_means"}
            }
            # 三段组合指标（train/val/test 分段）：复用会话域 cand_values，
            # 按 ctx 窗口切分后各算一次 quantile_portfolio，前端候选详情
            # 与正式库一致展示"三阶段表现"。
            _port_by_seg: dict[str, Any] = {}
            _dt_level = panel.index.get_level_values("datetime")
            for _seg, (_s, _e) in {
                "train": (ctx.train_start, ctx.train_end),
                "val": (ctx.val_start, ctx.val_end),
                "test": (test_start, test_end),
            }.items():
                _mask = (_dt_level >= pd.Timestamp(_s)) & (_dt_level <= pd.Timestamp(_e))
                if int(_mask.sum()) == 0:
                    continue
                _seg_qp = quantile_portfolio_metrics(
                    metric_series[_mask],
                    panel[ctx.label_col][_mask],
                    n_groups=10, cost_bps=0.0, holding_days=qp_holding_days,
                )
                _port_by_seg[_seg] = {
                    k: (round(float(v), 6) if isinstance(v, (int, float)) and np.isfinite(float(v)) else v)
                    for k, v in _seg_qp.items()
                    if k not in {"group_means"}
                }
            if _port_by_seg:
                reported["portfolio_by_segment"] = _port_by_seg
        # test 段指标写入 reported（供 registry 检索）
        if test_report:
            for key in ("ic", "icir", "rank_ic"):
                v = test_report.get(key)
                if v is not None and np.isfinite(float(v)):
                    reported[f"test_{key}"] = round(float(v), 6)
            ret = test_report.get("ic_retention")
            if ret is not None:
                reported["test_ic_retention"] = ret
            # 盲测 IC 的分母（去重叠后有效天数，缺陷 OQ / §70.281）：
            # 修前 152/152 条库记录都只有分子没有分母。
            _rep_days = test_report.get("n_days")
            if _rep_days is not None:
                reported["test_n_days"] = _rep_days
            sc = test_report.get("sign_consistent")
            if sc is not None:
                reported["test_sign_consistent"] = sc
        metrics = reported

        payload: dict[str, Any] = {
            "ok": False,
            "stored": False,
            "factor_id": factor_id,
            "factor_name": name,
            "comment": comment.strip(),
            "interaction": interaction,
            "eval_range": {"start": ctx.train_start, "end": ctx.val_end},
            "metrics": metrics,
            "similarity": similarity_report,
            "candidate_similarity": candidate_similarity,
            "candidate_stored": False,
            "rebalance_freq": chosen_freq,
            "test_holdout": test_report,
            "delivery_check": {
                "blind_test": {"passed": True, "fail_reasons": []},
                "stage_one": {"passed": stage_one_ok, "fail_reasons": stage_one_reasons,
                              "extra": stage_one_extra},
                "stage_two": {"passed": False, "fail_reasons": []},
                # 缺陷 LZ（§70.211）：这一档在下面引擎回测真正跑完后会被覆盖；
                # 若候选在此之前退出（stage_one / 正交性 / review），保留「没跑到」态。
                "engine_gate": _eg_not_evaluated("blocked_before_engine_gate"),
            },
            "promotion_status": "not_stored",
        }

        if not stage_one_ok:
            payload["skipped_reason"] = f"stage_one_failed:{','.join(stage_one_reasons)}"
            payload["error_type"] = "StageOneDeliveryCheckError"
            payload["error"] = payload["skipped_reason"]
            return payload

        # ── 正交性检查（stage_one 统一查，不再只在 approve 后触发）──
        # 所有通过统计门槛的因子（无论后续 verdict 是 approve 还是 revise）
        # 都需经过正交性检查，避免与正式库/候选池已有因子高度重复。
        orthogonality: dict[str, Any] = {
            "passed": True,
            "skipped_reason": "hook_not_configured",
        }
        if orthogonality_hook is not None:
            orthogonality = orthogonality_hook()
            # 缺陷 LX（§70.209）：这一段的**两个出口此前都不打日志**，而它是海选之后
            # 第一个能退回的分支。实测 245 个 run：`submit.stage_one` 通过 66 次，
            # 但 `submit.engine_gate` / `submit.stage_two` / `submit.review` 各只有
            # **16** 次 ⇒ 50 次（75.8%）在这里静默蒸发，steps.log 一行都不留。
            # 后果不是「少一条日志」：漏斗的每一档率都读 steps.log，
            # 「stage_two 从未被调用」因此被报表读成「没人过海选」（§70.208 的
            # `stage_one_yield_pct` 曾用入库数当分子，两个缺陷叠加成 0.00%）。
            log_step(
                "submit.orthogonality",
                name,
                passed=bool(orthogonality.get("passed")),
                hook="configured",
                reason=str(orthogonality.get("error") or orthogonality.get("skipped_reason") or "") or None,
                max_corr=orthogonality.get("max_abs_corr"),
                ms=_stage_ms(),
            )
        payload["offline_orthogonality"] = orthogonality
        _replacement_plan: dict[str, Any] | None = None
        if not bool(orthogonality.get("passed")):
            _replacement_plan = self._try_candidate_replacement(
                orthogonality,
                metrics_train=metrics_train,
                val_metrics=val_metrics,
                factor_id=factor_id,
                factor_name=name,
                label_col=str(getattr(ctx, "label_col", "") or ""),
                blind_passed=bool(blind_result.passed),
                blind_sign_consistent=test_report.get("sign_consistent") is not False,
                # 两阶段提交：此处只做纯判定生成计划，不提前改写旧候选；
                # 待 review 未拒绝且新候选真正落盘后再 commit。
                commit=False,
            )
            if _replacement_plan is not None:
                orthogonality["original_passed"] = False
                orthogonality["replacement_pending"] = True
                orthogonality["passed"] = True
                payload["offline_orthogonality"] = orthogonality
        if not bool(orthogonality.get("passed")):
            reason = str(orthogonality.get("error") or orthogonality.get("skipped_reason") or "correlation_threshold")
            payload["promotion_status"] = "offline_orthogonality_blocked"
            payload["skipped_reason"] = f"offline_orthogonality_failed:{reason}"
            payload["error_type"] = "OfflineOrthogonalityError"
            payload["error"] = payload["skipped_reason"]
            # 卡在哪一档要写在交付清单自己的字段上：`stage_two` 此时**没跑过**，
            # 往它的 `fail_reasons` 里塞东西等于伪造成「二阶段判它不过」
            # （`stage_two.passed=False` 的原义是「未通过」，不是「已判定不合格」）。
            payload["delivery_check"]["orthogonality"] = {
                "passed": False,
                "fail_reasons": [reason],
            }
            return payload

        review: dict[str, Any] | None = None
        if review_hook is not None:
            review = review_hook({
                "multi_line_expr": expr,
                "factor_name": name,
                "comment": comment.strip(),
                "interaction": interaction,
                "candidate_stored": True,
                "metrics": metrics,
            })
        review_verdict = str((review or {}).get("verdict") or "").lower()
        # 词表收口（缺陷 MC，承接 MA）：此前这里把 approve/reject 再翻译成
        # approved/rejected 一套私有词表 —— registry 侧 `set_candidate_review` 却写
        # verdict 原值，同一条链路的两个读者数出两个不同的 approve 桶。
        # 现在两边同一个归一函数，`approved`/`rejected` 这两个字面量不再出现在写侧。
        review_status = normalize_review_status(review_verdict)
        review_stage = REVIEW_STAGE_PRE_SUBMIT
        if isinstance(review, dict):
            # stage 归属随裁决一起回流：verdict dict 此前没有 stage 字段，
            # 于是 registry 侧的 `review_status=revise` 到底是「评估期建议」还是
            # 「提交期裁决」不可判（run 轨迹里 820 条 revision 全是 validation 阶段）。
            review.setdefault("stage", review_stage)
        log_step(
            "submit.review",
            name,
            verdict=review_verdict or "none",
            source=(review or {}).get("source"),
            stage=review_stage,
            canonical=str((review or {}).get("canonical_form") or "")[:80] or None,
            novelty=(review or {}).get("novelty"),
            ms=_stage_ms(),
        )
        payload.update(
            review_status=review_status,
            review_stage=review_stage,
        )

        if review_verdict == "reject":
            # 仅 reject 硬拦（抄袭/经典变换等垃圾候选不进任何库）；
            # revise 只是"暂缓转正式"，候选池仍按统计门槛照常收纳。
            if _replacement_plan is not None:
                orthogonality["replacement_pending"] = False
                orthogonality["replacement_executed"] = None
                orthogonality["replacement_aborted_reason"] = "review_rejected"
                orthogonality["passed"] = False
                payload["offline_orthogonality"] = orthogonality
            payload["delivery_check"]["stage_two"] = {
                "passed": False,
                "fail_reasons": ["factor_review"],
            }
            payload["review"] = review
            payload["promotion_status"] = "review_rejected"
            payload["skipped_reason"] = f"factor_review:{review_verdict}"
            payload["error_type"] = "FactorReviewRejected"
            payload["error"] = f"factor_review_{review_verdict}_blocked"
            return payload

        # ── val 窗口引擎回测（候选入库前统一预演，2026-09-11）──────────────
        # 晋升裁决与三段表"引擎净值"行共用同一次回测：metrics["engine_gate"]
        # 随候选/正式记录落库，候选库与正式库展示口径统一；裁决本身仍在
        # stage_two 之后执行（回测计算前移，不改变准入顺序）。
        engine_gate_cfg = (self.delivery_policy.get("production") or {}).get("engine_gate")
        # 合并 EngineGateCriteria 默认值（buffer_ratio/no_trade_band 等新字段在旧 spec
        # 文件中不存在，用 criteria 默认值回落，保证 P1-3 默认启用）。
        # 缺陷 GK（docs §70.114）：旧写法用**一个键在不在**代表「整包齐不齐」——
        # `if "buffer_ratio" not in engine_gate_cfg`。旧 spec 恰好只有 buffer_ratio
        # 没有 no_trade_band 时（两个键不是同一天加的），criteria 默认值一条都不合并
        # ⇒ no_trade_band 静默回落（修 GK 之前是 0.0、之后是配置中心 0.25，但
        # 「spec 里显式写的 0.25」与「碰巧回落出来的 0.25」在标签上必须可分辨）。
        # 改成**无条件 overlay**：criteria 默认值为底、spec 显式值覆盖，一个键都不用挑。
        _eg_defaults = self.criteria.engine_gate_dict()
        if isinstance(engine_gate_cfg, dict):
            engine_gate_cfg = {**_eg_defaults, **engine_gate_cfg}
        else:
            engine_gate_cfg = dict(_eg_defaults)
        engine_gate_result: dict[str, Any] | None = None
        if isinstance(engine_gate_cfg, dict) and engine_gate_cfg.get("enabled"):
            from alphaagent.factor.mining.engine_gate import run_engine_gate
            # 方向来源 = train 窗口 IC（缺陷 KR，§70.189）：val 段是被裁决窗口，
            # 用含它自己的合并符号挑方向等于用答案挑方向，且与同记录里的
            # `val_long_excess`（train 符号）可能反号。
            ic_sign, dir_source = _gate_direction(metrics_train, metrics)
            # 会话域回测：metric_values 与 session panel 行序一一对应（ST 已置 NaN，
            # 引擎不选入组合，与统计口径一致）。
            engine_gate_result = run_engine_gate(
                panel,
                metric_values,
                val_start=ctx.val_start,
                val_end=ctx.val_end,
                direction=ic_sign,
                policy={**engine_gate_cfg, "freq": chosen_freq},
                asset_type=getattr(ctx, "asset_type", "stock"),
                # 口径来源标签（docs §33.7 待办 1 / §36 缺陷 AF+AP）：告诉下游
                # 「这个 excess_annual 出自交付链路」。ST mask 已开（:656 metric_values
                # 来自 _st_mask_values）；物化方式自 2026-12-05 起改回**全量口径**
                # （§70），与全池脚本一致——两条链路的差从此只剩 st_mask 一项。
                ruler_source="submit",
                ruler_extra={
                    "st_mask": True,
                    "materialize": "full",
                    "direction_source": dir_source,
                },
                # 净值序列落盘（docs §42.4/§43 缺陷 BE，单因子链路实例）。
                # 落盘约定对齐现有 candidate_main 布局：expressions/<name>.dsl 已经
                # 是按因子名分文件，净值同样按名分文件；val/test 两段分目录——
                # 同名直接覆盖会让 test 段把 val 段顶掉，而这两段的 excess_annual
                # 本来就不能裸比较（§37 五个口径源）。
                # gate 结果里的 ruler.nav_path 会回填此路径，双侧可查。
                nav_out_path=self.candidate_expr_dir.parent / "nav" / "val" / f"{name}.parquet",
            )
            payload["engine_backtest"] = engine_gate_result
            log_step(
                "submit.engine_gate",
                name,
                passed=bool(engine_gate_result.get("passed")),
                freq=chosen_freq,
                direction=ic_sign,
                direction_source=dir_source,
                fail=engine_gate_result.get("fail_reasons") or None,
                ms=_stage_ms(),
            )
            _eg = engine_gate_result.get("metrics")
            if isinstance(_eg, dict):
                metrics["engine_gate"] = dict(_eg)
            # 口径标签与诊断必须一起落库（docs §43，缺陷 BG）。
            # 改前只取了 metrics 子字典，把 ruler/diagnostics/thresholds 全丢了——
            # 结果 152 个因子的 metrics.engine_gate 只有 9 个裸数字，无 freq、无
            # amount_q、无窗口长度、无 ST mask 标记。§37 说「同一因子五个口径源让
            # excess_annual 移动 3.25 倍」，而这些数字恰恰不带任何口径标注，等于
            # 每条都不可追溯。这里保持 engine_gate 原样（UI/下游读它，不改结构），
            # 另加三个平级键承载标签、门槛与诊断（缺陷 DL：三条退出路径与入库路径
            # 共用 `_gate_caliber_patch`，键名一致）。
            metrics.update(_gate_caliber_patch(engine_gate_result))

        # 缺陷 LZ（§70.211）：把「引擎裁决」这一档写进交付清单自己的字段。
        # 修前 `delivery_check` 只有 stage_one / stage_two / blind_test 三档（实测 602 条
        # submit 回执里 `delivery_check.engine_gate` 覆盖 **0/602**），而
        # `scripts/ingest_original_arm_factors.py:122` 只读这个键 ⇒ 那条链路的 gate 列
        # 永远是 None；`scripts/promote_candidates.py` 更是只能靠 `engine_backtest`
        # 这个自由形状的 payload 顶层猜。三态（executed / disabled / not_evaluated）
        # 让「判了没过」与「没跑到」在同一个字段上可分（纪律 225/226）。
        payload["delivery_check"]["engine_gate"] = _eg_delivery_entry(
            engine_gate_result,
            enabled=bool(isinstance(engine_gate_cfg, dict) and engine_gate_cfg.get("enabled")),
            freq=chosen_freq,
        )

        # 统计达标 → 先入候选池（registry_only）；Reviewer 意见只影响是否继续冲正式库。
        # 组合层收益指标（多头年化/夏普/回撤等）随候选记录落库（2026-09-11）：
        # 此前这些指标只存在于 submit 回执 payload，registry/UI 一律看不到。
        cand_metrics = dict(metrics)
        qp = reported.get("quantile_portfolio")
        if isinstance(qp, dict):
            cand_metrics["quantile_portfolio"] = qp
        # 盲测段 IC 指标随候选记录落库（2026-09-11，三阶段展示）：此前 test_* 只在
        # submit 回执 payload，registry/UI 列表一律看不到盲测列。
        for _k in ("test_ic", "test_icir", "test_rank_ic", "test_ic_retention", "test_sign_consistent"):
            _v = reported.get(_k)
            if _v is not None:
                cand_metrics[_k] = _v
        _pbs = metrics_train.get("portfolio_by_segment")
        if isinstance(_pbs, dict) and _pbs:
            cand_metrics["portfolio_by_segment"] = _pbs
        candidate_reg, candidate_dsl = write_candidate_registry(
            self.candidate_registry_path,
            factor_id=factor_id,
            name=name,
            comment=comment.strip(),
            expr=expr,
            expr_dir=self.candidate_expr_dir,
            repo_root=self.repo_root,
            policy=stage_one_policy,
            metrics=cand_metrics,
            similarity=similarity_report,
            source="submit_stage_one",
            evaluation_evidence=evaluation_evidence,
            interaction=interaction,
            eval_label=str(ctx.label_col),
            rebalance_freq=chosen_freq,
            research_mode=self.research_mode,
            gate_scope=self.gate_scope,
            data_fingerprint={
                "panel_path": str(ctx.panel_path),
                "index_hash": zoo.manifest.index_hash,
                "n_rows": int(zoo.manifest.n_rows),
            },
        )
        if review is not None:
            set_candidate_review(
                self.candidate_registry_path,
                factor_id=factor_id,
                review=review,
                promotion_status="pending",
            )
        payload.update(
            candidate_stored=True,
            candidate_storage="registry_only",
            candidate_registry_path=candidate_reg,
            candidate_dsl_path=candidate_dsl,
        )
        log_step("submit.candidate_stored", name, path=str(candidate_reg), ms=_stage_ms())
        if _replacement_plan is not None:
            _replacement_record = self._commit_candidate_replacement(_replacement_plan)
            orthogonality["replacement_pending"] = False
            orthogonality["replacement_executed"] = _replacement_record
            payload["offline_orthogonality"] = orthogonality
            log_step(
                "submit.ortho_replacement",
                name,
                replaced_factor_id=_replacement_record["replaced_factor_id"],
                ic_metric=_replacement_record["ic_metric"],
                old_val_abs=_replacement_record["before"]["val_abs"],
                new_val_abs=_replacement_record["after"]["val_abs"],
                old_train_abs=_replacement_record["before"]["train_abs"],
                new_train_abs=_replacement_record["after"]["train_abs"],
                replaced_at=_replacement_record["replaced_at"],
                ms=_stage_ms(),
            )
        # 缺陷 LZ（§70.211）：回执里的终局状态必须与 registry 同字面量。
        # 修前这里什么都不写，`payload["promotion_status"]` 只在正交性拦截那一条出口上有值
        # ⇒ 实测 602 条回执里 50 条有值、而 50 条**全是没入库的**，真正写了 registry 状态的
        # 112 条一条都读不到；再往后 stage_two / engine_gate / ingest 三条出口同样不写。
        payload["promotion_status"] = "pending"

        # review 意见已记录：reject 在上方硬拦（抄袭/经典暴露不进任何库）。
        # revise / pending_review 不阻断晋升——stage_two 统计门槛 + engine_gate
        # 才是正式库准入的最终裁决，与系统提示词"Reviewer 意见仅供参考改进方向，
        # 不阻断提交"保持一致（历史行为把 revise 当硬拦，导致达标候选堆积候选池）。
        payload["review"] = review

        # stage_two 相似度只看正式库（similarity_report 已是正式库口径）：
        # 候选池内部冗余不卡正式库准入，正式库准入只关心与正式库已有因子是否重复。
        stage_two_result = self.checker.stage_two(
            metrics_train, val_metrics, similarity_report
        )
        stage_two_ok = stage_two_result.passed
        stage_two_reasons = stage_two_result.fail_reasons
        # 缺陷 OT（docs §70.284）：这一档的读数与门槛必须跟着裁决一起出门。
        # 修前只交 `passed` + 裸 token，`metrics_train` 里那些数只有 `train_ic`
        # 在日志里露过一面，判过的门槛一个都没落盘 ⇒ 事后复算不出这条裁决。
        stage_two_extra = dict(stage_two_result.extra or {})
        stage_two_gate = dict(stage_two_extra.get("gate_numbers") or {})
        payload["delivery_check"]["stage_two"] = {
            "passed": stage_two_ok,
            "fail_reasons": stage_two_reasons,
            "extra": stage_two_extra,
        }
        log_step(
            "submit.stage_two",
            name,
            passed=stage_two_ok,
            train_ic=metrics_train.get("ic"),
            val_ic=val_metrics.get("ic"),
            fail=stage_two_reasons or None,
            gate={k: v.get("value") for k, v in stage_two_gate.items()},
            ms=_stage_ms(),
        )
        if not stage_two_ok:
            _st2_patch = _eg_metrics_patch(engine_gate_result)
            if stage_two_gate:
                # 门槛与被判的数一起进 registry（纪律 384）：同一条记录里既要能
                # 复算结论，也要能分辨「当时那一版门槛」——存量 12 条 reason 里
                # 已有 2 条拿今天的门槛复算是对不上的（§70.284 一）。
                _st2_patch = {**(_st2_patch or {}), "stage_two_gate": stage_two_gate}
            # 缺陷 DX 收口（2026-12-18）：0.40<=max_cs_corr<0.50 是候选池可用、正式库不达标的
            # 明确层级（stage_one 候选线 0.50 已过、stage_two 正式线 0.40 未过）。不再记成
            # 笼统的 stage_two_failed，而是 candidate_only_corr_band + ml_eligible=True。
            _band_hit = self._is_candidate_only_corr_band(stage_two_reasons, similarity_report)
            if _band_hit:
                set_candidate_promotion(
                    self.candidate_registry_path,
                    factor_id=factor_id,
                    promotion_status="candidate_only_corr_band",
                    fail_reasons=stage_two_reasons,
                    metrics_patch=_st2_patch,
                    extra_fields={"ml_eligible": True},
                )
                payload["promotion_status"] = "candidate_only_corr_band"
                payload["ml_eligible"] = True
                payload["skipped_reason"] = (
                    f"candidate_only_corr_band:{','.join(stage_two_reasons)}"
                )
                payload["error_type"] = "CandidateOnlyCorrBandError"
                payload["error"] = payload["skipped_reason"]
                return payload
            set_candidate_promotion(
                self.candidate_registry_path,
                factor_id=factor_id,
                promotion_status="stage_two_failed",
                fail_reasons=stage_two_reasons,
                # 缺陷 R（docs 12.19）：engine_gate 真值此前只在 ingest 成功路径
                # 落盘，全池仅 2 个候选走到那里 ⇒ registry 覆盖 0/152。
                # 这里把已算好的回测真值随状态一起写盘。
                metrics_patch=_st2_patch,
            )
            payload["promotion_status"] = "stage_two_failed"
            payload["skipped_reason"] = f"stage_two_failed:{','.join(stage_two_reasons)}"
            payload["error_type"] = "StageTwoDeliveryCheckError"
            payload["error"] = payload["skipped_reason"]
            return payload

        # ── 替换检测：新因子质量显著优于高相关旧因子时标记替换候选 ──
        # 仅检测和标记，不自动删除旧因子；需人工确认后再执行 deprecate。
        if similarity_report and similarity_report.get("top_neighbors"):
            _replacement = _detect_replacement(
                similarity_report, metrics_train, zoo
            )
            if _replacement is not None:
                payload["replacement_candidate"] = _replacement

        # engine_gate 净值裁决（回测已在候选入库前统一预演，此处只做裁决；
        # 配置缺失/关闭时不设门禁，与重构前语义一致）。
        if engine_gate_result is not None and not engine_gate_result.get("passed"):
            _eg_reasons = list(engine_gate_result.get("fail_reasons") or [])
            set_candidate_promotion(
                self.candidate_registry_path,
                factor_id=factor_id,
                promotion_status="engine_gate_failed",
                fail_reasons=_eg_reasons,
                metrics_patch=_eg_metrics_patch(engine_gate_result),
            )
            payload["promotion_status"] = "engine_gate_failed"
            payload["skipped_reason"] = (
                f"engine_gate_failed:{','.join(_eg_reasons)}"
            )
            payload["error_type"] = "EngineGateError"
            payload["error"] = payload["skipped_reason"]
            return payload

        # ── test 段 engine_gate 回测（补充到 test_report，供报告展示）─────
        # 盲测终审门禁已在 stage_one 之前执行（IC 保留比 + 方向一致性）。
        # 此处补算 test 段 engine_gate 回测，仅作为诊断写入 payload/registry，
        # 不再卡准入（硬门已由盲测终审守住）。
        if test_report and "error" not in test_report:
            try:
                if isinstance(engine_gate_cfg, dict) and engine_gate_cfg.get("enabled"):
                    from alphaagent.factor.mining.engine_gate import run_engine_gate
                    # 与 val 段同源（缺陷 KR）：test 段虽然用合并符号也不含前视，
                    # 但同一记录里两段超额必须同方向口径，否则「val 好 / test 差」
                    # 里混着方向差异（纪律 62）。
                    ic_sign, dir_source = _gate_direction(metrics_train, metrics)
                    test_gate = run_engine_gate(
                        panel,
                        metric_values,
                        val_start=test_start,
                        val_end=test_end,
                        direction=ic_sign,
                        policy={**engine_gate_cfg, "freq": chosen_freq},
                        asset_type=getattr(ctx, "asset_type", "stock"),
                        # 同一交付链路、test 段；segment 标出与 val 段区分
                        # （docs §33.7 待办 1：每个 excess_annual 必须能自证来源）。
                        ruler_source="submit",
                        ruler_extra={
                            "st_mask": True,
                            "materialize": "full",
                            "segment": "test",
                            "direction_source": dir_source,
                        },
                        nav_out_path=self.candidate_expr_dir.parent
                        / "nav"
                        / "test"
                        / f"{name}.parquet"
                    )
                    test_report["engine_gate"] = {
                        "passed": test_gate.get("passed"),
                        "fail_reasons": test_gate.get("fail_reasons"),
                        "metrics": test_gate.get("metrics"),
                        # 口径三件套一并落盘：test 段与 val 段数字不得裸比较，
                        # 且同一段跨日期也不得裸比较（缺陷 DL，§70 修复后口径变了）
                        "ruler": test_gate.get("ruler"),
                        "thresholds": test_gate.get("thresholds"),
                        "diagnostics": test_gate.get("diagnostics"),
                    }
            except Exception:
                pass

        if test_report:
            payload["test_holdout"] = test_report

        # 真正入库才做一次 canonical 对齐（会话域 → 库行序），指标复用免重算。
        # 正式库记录同步携带组合层收益指标：stage_one 十分组多头组合（年化/夏普）
        # + 引擎回测净值指标（净超额年化/超额夏普/回撤，中文键由引擎给定）。
        enriched_metrics = dict(metrics)
        qp = reported.get("quantile_portfolio")
        if isinstance(qp, dict):
            enriched_metrics["quantile_portfolio"] = qp
        _pbs = metrics_train.get("portfolio_by_segment")
        if isinstance(_pbs, dict) and _pbs:
            enriched_metrics["portfolio_by_segment"] = _pbs
        eb = payload.get("engine_backtest") or {}
        if isinstance(eb.get("metrics"), dict):
            enriched_metrics["engine_gate"] = eb["metrics"]
        teg = ((test_report or {}).get("engine_gate") or {}).get("metrics")
        if isinstance(teg, dict):
            enriched_metrics["engine_gate_test"] = teg
            # test 段口径三件套（缺陷 DL）：过去只搬 metrics，`ruler` 落进
            # test_report 却在入库时被丢掉 ⇒ 正式库里的 test 段数字事后无法复核。
            enriched_metrics.update(
                _gate_caliber_patch(
                    (test_report or {}).get("engine_gate"), prefix="engine_gate_test_"
                )
            )
        canonical_values = align_values_to_rows(values_by_key, zoo.index.rows)
        result = ingest_factor(
            zoo,
            factor_id=factor_id,
            name=name,
            expr=expr,
            panel=None,
            policy=IngestPolicy.from_context(ctx, max_cs_corr=self.criteria.production.max_abs_corr, similar_top_k=self.similar_top_k),
            stored_values=canonical_values,
            metrics_override=enriched_metrics,
            overwrite=self.overwrite,
        )
        if not result.stored:
            set_candidate_promotion(
                self.candidate_registry_path,
                factor_id=factor_id,
                promotion_status="production_ingest_failed",
                fail_reasons=[str(result.skipped_reason)] if result.skipped_reason else [],
                metrics_patch=_eg_metrics_patch(engine_gate_result),
            )
            payload["promotion_status"] = "production_ingest_failed"
            payload["skipped_reason"] = result.skipped_reason
            payload["error_type"] = "ProductionIngestError"
            payload["error"] = result.skipped_reason or "production_ingest_failed"
            return payload

        policy = IngestPolicy.from_context(ctx, max_cs_corr=self.criteria.production.max_abs_corr, similar_top_k=self.similar_top_k)
        reg_path, dsl_path = upsert_mining_registry(
            self.registry_path,
            factor_id=factor_id,
            name=name,
            comment=comment.strip(),
            expr=expr,
            expr_dir=self.expr_dir,
            repo_root=self.repo_root,
            policy=policy,
            metrics=result.metrics,
            similarity=result.similarity,
            ingest_status="production",
            source="submit_stage_two",
            interaction=interaction,
            eval_label=str(ctx.label_col),
            rebalance_freq=chosen_freq,
            research_mode=self.research_mode,
            gate_scope=self.gate_scope,
            # Reviewer 结论随晋升一起进正式库（缺陷 MA）：不传这一项，
            # `reviewer_calibration` 在正式库里只能读到 `"?"`——「approve 存活率」
            # 的分子正是晋升成功的这些条目，等于把分子的母体在成功路径上删掉。
            review_status=review_status,
            review=review,
        )
        set_candidate_promotion(
            self.candidate_registry_path,
            factor_id=factor_id,
            promotion_status="promoted",
        )
        payload.update(
            ok=True,
            stored=True,
            promotion_status="promoted",
            registry_path=reg_path,
            dsl_path=dsl_path,
            factorlib_path=str(self.factorlib_path),
            skipped_reason=None,
        )
        log_step(
            "submit.promoted",
            name,
            train_ic=metrics_train.get("ic"),
            val_ic=val_metrics.get("ic"),
            registry=str(reg_path),
            ms=_stage_ms(),
        )

        return payload


def default_factorlib_path(repo_root: Path) -> Path:
    _ = repo_root  # 兼容旧签名；AlphaAgent 使用固定 artifacts 路径
    return DEFAULT_FACTORLIB_ROOT
