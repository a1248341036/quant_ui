from __future__ import annotations

import statistics
from typing import Any
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import Field
from backend.validation import StrictRequestModel

from backend import alphaagent_service as service
from core.store import ALL_A_UNIVERSE
from alphaagent.factor.mining.research_memory import ResearchMemoryStore
from alphaagent.factor.mining.research_memory import (
    APV_TAU_C_DEFAULT,
    APV_TAU_V_DEFAULT,
    EDIT_PRIOR_HARD_CONF_DEFAULT,
    EDIT_PRIOR_RECOMMEND_CONF_DEFAULT,
    EDIT_PRIOR_VETO_CONF_DEFAULT,
)
from alphaagent.factor.mining.memory.calibration import _apv_gate, _eq7_confidence
from alphaagent.factor.mining.research_spec import (
    RESEARCH_MODES,
    default_research_spec as build_default_research_spec,
    effective_research_spec,
    build_run_research_spec,
    load_saved_overrides,
    save_research_spec_overrides,
    reset_research_spec_overrides,
    compute_spec_overrides,
    normalize_research_spec,
)
from alphaagent.factor.evaluation.plugins import available_plugins
from alphaagent.factor.types import (
    DEFAULT_TRAIN_END,
    DEFAULT_TRAIN_START,
    DEFAULT_VAL_END,
    DEFAULT_VAL_START,
)


router = APIRouter(prefix="/api/alphaagent", tags=["alphaagent"])


class StartRequest(StrictRequestModel):
    train_start: str = DEFAULT_TRAIN_START
    train_end: str = DEFAULT_TRAIN_END
    val_start: str = DEFAULT_VAL_START
    val_end: str = DEFAULT_VAL_END
    test_start: str | None = None
    """测试段起点；None = 数据源默认（DEFAULT_TEST_START）。"""
    test_end: str | None = None
    """测试段右端；None = 动态解析数据源最新交易日（resolve_test_end）。"""
    label_col: str = "label_1d_open_to_open"
    user_message: str = Field(
        default="请自主挖掘A股日频价量因子，先训练集评估，再验证集检验；只有通过验证和去重门槛的因子才提交。",
        min_length=1,
        max_length=10000,
    )
    max_turns: int = Field(default=10, ge=1, le=50)
    max_tool_calls_per_round: int = Field(default=20, ge=1, le=36)
    max_tool_workers: int = Field(default=12, ge=1, le=24)
    max_parallel_eval: int | None = Field(default=12, ge=1, le=24)
    max_tokens: int = Field(default=16384, ge=256, le=32768)  # hy3 thinking 需 >8K
    population_max: int = Field(default=0, ge=0, le=36)  # 种群批量上限；0=关闭（默认关：并行批量扩容后仅保留参数扫描用途）
    no_fundamentals: bool = False
    # 数据面聚焦（跨面融合）：前端多选（如 ["基本面","价量面"]）→ 子进程
    # --focus-facets，用户消息追加融合指令 + 每轮记忆注入聚焦提醒。
    # 研究档位（label/门槛/门禁频率）由面组合自动推断（方案 B），前端无模式下拉。
    focus_facets: list[str] = Field(default_factory=list)
    # 调仓频率（交付门禁）：显式指定时覆盖档位默认 engine_gate.freq；空 = 档位
    # 默认 + LLM 按评估证据自选（submit_factor 的 rebalance_freq 参数）。
    rebalance_freq: str | None = Field(default=None, pattern="^(daily|weekly|monthly)$")
    # 思考强度：none/low/medium/high/xhigh。None = 用 MiningConfig 默认（medium，
    # 2026-09-12 A/B 实测：none 探索发散、medium 吞吐 +178% 且多产 promising）。
    # 压 thinking 优先用此参数而非砍 max_tokens（避免 tool_calls 截断重蹈 12288 覆辙）。
    reasoning_effort: str | None = Field(default=None, pattern="^(none|low|medium|high|xhigh)$")
    # 兼容保留：显式传入优先于自动推断；前端不再展示模式下拉。
    research_mode: str | None = None
    # 板块过滤（per-run 覆盖环境变量 QUANT_EXCLUDE_*）：
    # - exclude_bse 默认 True（北交所 50 万+24 个月准入，与环境变量默认一致）
    # - exclude_kechuang / exclude_chinext 默认 False（科创/创业板默认包含）
    # 前端挖掘表单复选框控制；None = 不覆盖，沿用进程环境变量。
    exclude_bse: bool | None = True
    exclude_kechuang: bool | None = False
    exclude_chinext: bool | None = False
    research_spec: dict[str, Any] = Field(default_factory=build_default_research_spec)


class ContinueRequest(StrictRequestModel):
    content: str = Field(min_length=1, max_length=10000)


class RenameRequest(StrictRequestModel):
    title: str = Field(min_length=1, max_length=200)


class PinRequest(StrictRequestModel):
    pinned: bool


def apply_user_rebalance_freq(
    spec: dict[str, Any], rebalance_freq: str | None, *, label_col: str | None = None
) -> None:
    """把用户显式选择的调仓频率写成**硬约束**（就地修改 spec）。

    2026-09-11 修正：此前只覆盖 engine_gate.freq，allowed_freqs 仍含全部三档——
    submit 侧优先级是 `LLM 传值 > 用户设置`，模型无视 prompt 传别的值即可覆盖
    用户选择（实测 day_a run：spec 要求 weekly，模型声明 daily 并入库展示"一天"）。
    现在用户显式选择时 allowed_freqs 收窄为单值：prompt 渲染的可选范围与 submit
    白名单同步收口，LLM 只能传用户指定的频率。"未选择（自动）"时不动白名单，
    保留模型按因子证据在三档内声明的自由度。

    2026-10-04：label 与调仓频率**强制一致**（用户定调）。传入 ``label_col``（本次
    run 实际使用的 label）时，若与该频率的持有期不符则抛 ValueError——
    档位由 `infer_research_mode(..., rebalance_freq)` 自动落到对齐子档，
    所以正常路径不会冲突；冲突说明用户同时钉了不匹配的 research_mode。
    """
    if not rebalance_freq:
        return
    engine = spec.setdefault("delivery_policy", {}).setdefault("production", {}).setdefault(
        "engine_gate", {}
    )
    engine["freq"] = rebalance_freq
    engine["allowed_freqs"] = [rebalance_freq]
    # 2026-10-04：label 与调仓频率强制一致 —— 用户显式选频率时，档位由
    # infer_research_mode 自动落到 label 对齐的子档；若用户同时钉死了不匹配的
    # research_mode（如 weekly + 1d label 的 technical/report），这里必须报错，
    # 而不是让 freq 覆盖发生在校验之后成为绕过通道。
    from alphaagent.factor.mining.research_spec import ensure_label_freq_consistency

    try:
        ensure_label_freq_consistency(spec, label_col=label_col)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/runs")
def start(req: StartRequest) -> dict[str, Any]:
    mode = req.research_mode
    if mode is not None and mode not in RESEARCH_MODES:
        raise HTTPException(status_code=422, detail=f"research_mode_invalid:{mode}")
    # 方案 B：档位自动推断——勾选基本面/股东面 → fundamental 档
    # （label_20d + 松门槛 + monthly 门禁）；否则 technical 档。
    if mode is None:
        from core.research_modes import infer_research_mode

        mode = infer_research_mode(req.focus_facets, req.rebalance_freq)
    payload = req.model_dump()
    payload["research_mode"] = mode
    # pydantic 的 default_factory 总会填充 technical 默认 spec，无法用 None 判断。
    # 改用 model_fields_set 判断用户是否显式传了 research_spec：
    #   - 未传 → 基于 research_mode 构造「默认 + 用户保存覆盖」的有效 spec
    #   - 显式传了 → 保留用户 spec（仍以 research_mode 覆盖模式字段）
    # 2026-10-12 修复：未传时曾用纯 default（build_default_research_spec）会被
    # service.build_run_research_spec 当作 explicit，显式默认值覆盖掉
    # research_specs/<mode>.json 里已保存的门槛（rotation_policy 等）——monitor/
    # 脚本/裸 API 启动的 run 永远吃不到保存覆盖。改用 effective_research_spec。
    if "research_spec" in req.model_fields_set:
        spec = dict(payload.get("research_spec") or {})
    else:
        spec = effective_research_spec(mode)
    spec["research_mode"] = mode
    # 2026-10-04：label 与调仓频率强制一致。用户**没显式指定** label_col 时，以该档位的
    # recommended_label_col 为准（否则 weekly 档会被默认的 label_1d 误判为不匹配）；
    # 显式指定了就用它——那正是需要校验的情形。
    _eff_label = (
        req.label_col if "label_col" in req.model_fields_set else spec.get("recommended_label_col")
    )
    apply_user_rebalance_freq(spec, req.rebalance_freq, label_col=_eff_label)
    payload["research_spec"] = spec
    try:
        run = service.start_run(payload)
    except service.RunAdmissionError as exc:
        # 并发上限/可用内存不足：429 + 明确原因（前端直接展示，避免静默 OOM）
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return run.snapshot()


@router.get("/runs")
def runs(include_archived: bool = False, archived_only: bool = False) -> list[dict[str, Any]]:
    return service.list_runs(include_archived=include_archived, archived_only=archived_only)


@router.get("/research-memory")
def research_memory(limit: int = 50, offset: int = 0, order: str = "recent",
                    verdict: str = "", sort: str = "", dir: int = 0,
                    stage_not: str = "", verdict_not: str = "") -> dict[str, Any]:
    """分页查询研究记忆。sort/dir 为研究总结页按列排序（白名单见 memory.advisory），
    verdict 为该档过滤（total 为过滤后总数）；不传 sort 时按 order 口径。
    stage_not 非空时同步排除该 stage 的列表与统计（研究总结页传
    stage_not=night_summary：夜段归档非评估窗口，不进评估台账）；
    verdict_not 非空时按逗号分隔清单排除 verdict（2026-10-26：冷轨档位
    cold_approved/cold_dead 是评估赛道/模式的档位，不进评估台账）。"""
    store = ResearchMemoryStore(service.RESEARCH_MEMORY_FILE)
    entries, total = store.recent(
        limit=max(1, min(limit, 500)), offset=max(0, int(offset)),
        order="verdict" if order == "verdict" else "recent",
        verdict=verdict or "", sort=sort or "", dir=int(dir),
        stage_not=stage_not or "", verdict_not=verdict_not or "",
    )
    # 调仓频率/研究档位溯源，优先级：条目自带（run spec 随评估落库）> registry 关联 > 缺省
    freq_map = service.factor_freq_map()
    for entry in entries:
        own = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        own_freq = str(own.get("rebalance_freq") or "") or None
        own_mode = str(own.get("research_mode") or "") or None
        if own_freq or own_mode:
            entry["rebalance_freq"] = own_freq
            entry["research_mode"] = own_mode
            entry["freq_source"] = str(own.get("freq_source") or "") or "run_spec"
            continue
        hit = freq_map.get(str(entry.get("factor_name") or ""))
        if hit:
            entry["rebalance_freq"] = hit["rebalance_freq"]
            entry["research_mode"] = hit["research_mode"]
            entry["freq_source"] = hit["freq_source"]
    return {"path": str(service.RESEARCH_MEMORY_FILE), "statistics": store.statistics(stage_not=stage_not or "", verdict_not=verdict_not or ""), "entries": entries, "total": total}


@router.delete("/research-memory/{entry_id}")
def delete_research_memory(entry_id: str) -> dict[str, Any]:
    store = ResearchMemoryStore(service.RESEARCH_MEMORY_FILE)
    ok = store.delete_entry(entry_id)
    if not ok:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="entry not found")
    return {"ok": True}


@router.get("/research-memory/layers")
def research_memory_layers(mode: str = "technical") -> dict[str, Any]:
    """研究记忆分层明细：SSPM 编辑统计层（cells）+ 经验层（experience）。

    cells 附带 Eq.7 置信度与注入门控状态，口径与 retrieval._edit_prior_block
    （硬/软推荐、硬/软否决）和 advisory APV 双门（(family, motif) 聚合否决）
    完全一致，保证 UI 展示 = Agent 运行时行为。
    门控阈值取 effective_research_spec(mode).memory_policy，与挖掘运行时同源。
    """
    try:
        memory_policy = effective_research_spec(mode).get("memory_policy") or {}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    store = ResearchMemoryStore(
        service.RESEARCH_MEMORY_FILE,
        apv_tau_c=float(memory_policy.get("apv_tau_c") or APV_TAU_C_DEFAULT),
        apv_tau_v=float(memory_policy.get("apv_tau_v") or APV_TAU_V_DEFAULT),
        edit_prior_hard_conf=float(memory_policy.get("edit_prior_hard_conf") or EDIT_PRIOR_HARD_CONF_DEFAULT),
        edit_prior_recommend_conf=float(memory_policy.get("edit_prior_recommend_conf") or EDIT_PRIOR_RECOMMEND_CONF_DEFAULT),
        edit_prior_veto_conf=float(memory_policy.get("edit_prior_veto_conf") or EDIT_PRIOR_VETO_CONF_DEFAULT),
    )
    cells = store.list_cells()
    experience = store.list_experience()

    # APV 硬否决按 (family, motif) 跨桶聚合，与 advisory._edit_veto_findings 同口径
    pair_agg: dict[tuple[str, str], dict[str, Any]] = {}
    for cell in cells:
        key = (cell["family"], cell["motif"])
        agg = pair_agg.setdefault(key, {"s": 0.0, "f": 0.0, "residuals": []})
        agg["s"] += cell["explicit_s"] + cell["implicit_s"]
        agg["f"] += cell["explicit_f"] + cell["implicit_f"]
        agg["residuals"].extend(cell["residuals"])
    pair_veto = {
        key: _apv_gate(
            agg["s"], agg["f"],
            _eq7_confidence(agg["residuals"]) if agg["residuals"] else 0.0,
            tau_c=store.apv_tau_c, tau_v=store.apv_tau_v,
        )[0]
        for key, agg in pair_agg.items()
    }

    hard_conf = store.edit_prior_hard_conf
    recommend_conf = store.edit_prior_recommend_conf
    veto_conf = store.edit_prior_veto_conf
    for cell in cells:
        s_w = cell["explicit_s"] + cell["implicit_s"]
        f_w = cell["explicit_f"] + cell["implicit_f"]
        n_w = s_w + f_w
        conf = _eq7_confidence(cell["residuals"]) if cell["residuals"] else 0.0
        if pair_veto.get((cell["family"], cell["motif"])):
            gate = "apv_hard_veto"
        elif s_w > 0 and conf > hard_conf:
            gate = "hard_recommend"
        elif s_w > 0 and conf > recommend_conf:
            gate = "soft_recommend"
        elif f_w > 0 and conf > hard_conf:
            gate = "hard_veto"
        elif f_w > 0 and conf > veto_conf:
            gate = "soft_veto"
        else:
            gate = "not_injected"
        cell.update({
            "weighted_s": round(s_w, 2),
            "weighted_fail": round(f_w, 2),
            "weighted_n": round(n_w, 2),
            "fail_rate": round(f_w / n_w, 4) if n_w > 0 else 0.0,
            "confidence": round(conf, 4),
            "residual_count": len(cell["residuals"]),
            "gate": gate,
        })
        del cell["residuals"]

    return {
        "path": str(service.RESEARCH_MEMORY_FILE),
        "totals": {"cells": len(cells), "experience": len(experience)},
        "thresholds": {
            "hard_conf": store.edit_prior_hard_conf,
            "recommend_conf": store.edit_prior_recommend_conf,
            "veto_conf": store.edit_prior_veto_conf,
            "apv_tau_c": store.apv_tau_c,
            "apv_tau_v": store.apv_tau_v,
        },
        "cells": cells,
        "experience": experience,
    }


@router.get("/research-modes")
def research_modes() -> dict[str, Any]:
    """研究模式注册表（UI 元数据）：前端按钮/下拉/提示/默认消息的唯一来源。

    返回 core.research_modes.ui_options()（label/hint/recommended_label_col/
    default_user_message/needs_fundamentals），前端据此动态渲染，避免
    "加一个模式改 N 处前端硬编码"。
    """
    from core.research_modes import ui_options
    return {"modes": ui_options()}


@router.get("/windows")
def windows() -> dict[str, Any]:
    """统一时间窗口默认值（train/val/test），唯一来源 window_config.py。

    前端 mounted 时拉取，用于初始化训练/验证/测试日期输入框的默认值，
    避免前端散落硬编码日期、与后端配置漂移。TEST_END 动态解析数据源最新日。
    """
    from alphaagent.factor.window_config import window_defaults
    return window_defaults()


@router.get("/research-spec/default")
def default_research_spec(mode: str = "technical") -> dict[str, Any]:
    """当前模式生效的研究规范（注册表默认 + 用户保存覆盖）。

    模式切换时前端以此为准——用户改过的门槛会在这里体现。
    """
    try:
        return effective_research_spec(mode)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class ResearchSpecUpdate(StrictRequestModel):
    # 前端编辑后的完整有效 spec；后端与注册表默认 diff 后只持久化增量覆盖。
    spec: dict[str, Any]


def _research_spec_payload(mode: str) -> dict[str, Any]:
    """GET/PUT/DELETE 统一载荷：defaults / overrides / effective 三视图。"""
    try:
        defaults = normalize_research_spec(build_default_research_spec(mode))
        overrides = load_saved_overrides(mode)
        effective = normalize_research_spec(_merge(overrides, defaults))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    from alphaagent.core.paths import RESEARCH_SPECS_DIR
    return {
        "mode": mode,
        "defaults": defaults,
        "overrides": overrides,
        "effective": effective,
        "path": str(RESEARCH_SPECS_DIR / f"{mode}.json"),
    }


def _merge(overrides: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    """浅层递归合并：overrides 覆盖 base（与 research_spec._deep_merge 同语义）。"""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(value, merged[key])
        else:
            merged[key] = value
    return merged


@router.get("/research-specs/{mode}")
def get_research_spec(mode: str) -> dict[str, Any]:
    """读取某模式的研究规范门槛文件（默认值 / 保存覆盖 / 生效值）。"""
    if mode not in RESEARCH_MODES:
        raise HTTPException(status_code=404, detail=f"research_mode_invalid:{mode}")
    return _research_spec_payload(mode)


@router.put("/research-specs/{mode}")
def update_research_spec(mode: str, req: ResearchSpecUpdate) -> dict[str, Any]:
    """保存某模式的门槛文件：diff 出增量覆盖并持久化。

    前端看到/编辑的是 effective（完整 JSON）；这里存的是相对默认值的增量，
    代码默认演进时未改键自动跟随。
    """
    if mode not in RESEARCH_MODES:
        raise HTTPException(status_code=404, detail=f"research_mode_invalid:{mode}")
    edited = req.spec
    if not isinstance(edited, dict):
        raise HTTPException(status_code=422, detail="research_spec_must_be_object")
    edited = dict(edited)
    edited.setdefault("research_mode", mode)
    # 校验：enter effective 全流程 normalize，非法值直接 422（不落盘）
    try:
        normalized = build_run_research_spec(edited)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    defaults = normalize_research_spec(build_default_research_spec(mode))
    overrides = compute_spec_overrides(defaults, normalized)
    # evaluation_profiles 是 normalize 从 evaluation_policy 派生的规则视图，
    # 运行时会重新生成；持久化它只会造成冗余与 schema 漂移，落盘前剔除。
    overrides.pop("evaluation_profiles", None)
    save_research_spec_overrides(mode, overrides)
    return _research_spec_payload(mode)


@router.delete("/research-specs/{mode}")
def delete_research_spec(mode: str) -> dict[str, Any]:
    """删除模式门槛文件，恢复注册表默认。"""
    if mode not in RESEARCH_MODES:
        raise HTTPException(status_code=404, detail=f"research_mode_invalid:{mode}")
    reset_research_spec_overrides(mode)
    return _research_spec_payload(mode)


@router.get("/evaluation-capabilities")
def evaluation_capabilities() -> dict[str, Any]:
    spec = normalize_research_spec(build_default_research_spec())
    return {"plugins": available_plugins(), "profiles": spec.get("evaluation_profiles", {})}


@router.get("/runs/{run_id}")
def run_detail(run_id: str) -> dict[str, Any]:
    run = service.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    return run.snapshot(tail=200)


@router.get("/runs/{run_id}/metrics")
def run_metrics(run_id: str) -> dict[str, Any]:
    """run 量化指标（效率 + 漏斗），与 alphaagent_metrics.py 同源计算。"""
    run = service.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    from alphaagent.factor.mining.run_metrics import compute_run_metrics

    return compute_run_metrics(run_id, Path(run.log_dir))


# 内存级 Run 指标缓存 (run_id -> (mtime, metrics_dict))，避免重复解析磁盘 JSONL 与 AST
_RUN_ROW_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _weighted_cache_hit_rate(rows: list[dict[str, Any]]) -> float | None:
    """按 input token 加权的缓存命中率，**只对有读数的 run 加权**（缺陷 ML，§70.222）。

    修前是 `sum(k * (m.get("cache_hit_rate") or 0) / sum(k)`：一个 `cache_hit_rate is None`
    的 run（没有 input token ⇒ 命中率无从谈起，写侧现在给 `None`）会被当成「命中率 0%」
    拉低总量，而它的权重 `k` 恰好也≈0——看起来无害，实际是把「未知」计成「最差」。
    只有「有 input token 且命中率有值」的 run 进分子分母；一个都没有 ⇒ `None`。
    """
    num = 0.0
    den = 0.0
    for m in rows:
        rate = m.get("cache_hit_rate")
        k = m.get("input_k_tokens") or 0
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or k <= 0:
            continue
        num += k * float(rate)
        den += k
    return round(num / den, 4) if den > 0 else None


def _v4_series(rows: list[dict[str, Any]], block: str, key: str) -> tuple[list[float], int, int]:
    """取 v4 跨 run 聚合的样本：**空母体的 run 不进样本**（缺陷 MR，§70.228）。

    面板这几个量都是「跨 run 取中位/均值」，而**一次评估都没发生**的 run（`n_eval == 0`）
    里它们在数学上没有定义——旧口径给的是 `0.0`/`1.0` 假值（缺陷 MP / §70.226 已停写，
    但**存量那 84 份落盘的假零改不回来**）。把这些假零平均进真读数，印出来的既不是旧口径
    也不是新口径：实测 263 份 `scorecard.json`，`mean_prediction_coverage`
    **0.6724（含假零）vs 0.9897（只在有母体的 178 份里算）**、`median_family_coverage`
    **18 vs 24**、`median_effective_novelty_rate` **0.9187 vs 0.9434** —— 面板上那几格
    「效果很差」有 84 份是「这个 run 一次都没测」被算成了「测出来是零」。

    返回 `(样本, 因空母体被剔除的 run 数, 该块无此键的 run 数)`——纪律 222：读数带母体。
    母体判据用 `n_eval`（`compute_run_metrics` 给的实测量），不用 `exploration.eval_attempts_n`
    ——后者是 §70.226 新加的键，**存量 263 份一份都没有**，拿它判等于把历史全算成「有母体」。
    """
    vals: list[float] = []
    skipped_no_mother = 0
    absent = 0
    for r in rows:
        if int(r.get("n_eval") or 0) <= 0:
            skipped_no_mother += 1
            continue
        v = ((r.get("v4") or {}).get(block) or {}).get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            absent += 1
            continue
        vals.append(float(v))
    return vals, skipped_no_mother, absent


@router.get("/metrics/overview")
def metrics_overview(last: int = 20) -> dict[str, Any]:
    """整体统计：扫描全部 run 的效率/漏斗指标聚合 + Reviewer 校准 + 数据面/算子成功率。"""
    import json
    from datetime import datetime
    from alphaagent.factor.mining.bench.compare import gate_metric_blocks
    from alphaagent.factor.mining.run_metrics import (
        compute_run_metrics,
        reviewer_calibration,
        token_totals,
        wall_totals,
    )
    from alphaagent.factor.mining.memory.analytics import facet_operator_breakdown, research_funnel

    raw_dirs = [p for p in service.LOG_ROOT.iterdir() if p.is_dir()]

    def _dir_sort_key(p: Path) -> str:
        meta_f = p / "run_meta.json"
        if meta_f.is_file():
            try:
                data = json.loads(meta_f.read_text(encoding="utf-8"))
                if data.get("created_at"):
                    return str(data["created_at"])
            except Exception:
                pass
        sc_f = p / "scorecard.json"
        if sc_f.is_file():
            try:
                data = json.loads(sc_f.read_text(encoding="utf-8"))
                if data.get("created_at"):
                    return str(data["created_at"])
            except Exception:
                pass
        try:
            return datetime.fromtimestamp(p.stat().st_mtime).isoformat()
        except Exception:
            return p.name

    sorted_dirs = sorted(raw_dirs, key=_dir_sort_key)
    if last > 0 and len(sorted_dirs) > last:
        sorted_dirs = sorted_dirs[-last:]

    rows = []
    for p in sorted_dirs:
        mtime = p.stat().st_mtime
        if p.name in _RUN_ROW_CACHE and _RUN_ROW_CACHE[p.name][0] == mtime:
            rows.append(_RUN_ROW_CACHE[p.name][1])
            continue

        sc_f = p / "scorecard.json"
        loaded = False
        if sc_f.is_file():
            try:
                sc = json.loads(sc_f.read_text(encoding="utf-8"))
                if sc.get("schema_version") == 4:
                    t_meta = sc.get("time_meta") or {}
                    m = compute_run_metrics(p.name, p)
                    # 缺陷 MY（§70.235）：七个 v4 块此前是 `sc.get(块)` **原样引用**，等于把
                    # scorecard 里的假读数直送前端卡片（写侧 §70.226 修完之后，存量 84 份空母体
                    # run 的 0.0/1.0 还在文件里）。改成浅拷贝 + 读侧闸门：母体为空的评估派生栏、
                    # 值域越界的「率」一律剔成 `None`（前端渲染 `-`），原因写进 `v4_read_gate`
                    # 让「为什么没有这一格」可查（纪律 271：兜底必须留可见痕迹）。
                    m["v4"] = {
                        "headline": dict(sc.get("headline") or {}),
                        "exploration": dict(sc.get("exploration") or {}),
                        "dynamics": dict(sc.get("dynamics") or {}),
                        "quality": dict(sc.get("quality") or {}),
                        "cost": dict(sc.get("cost") or {}),
                        "process": dict(sc.get("process") or {}),
                        "integrity": dict(sc.get("integrity") or {}),
                        "time_meta": t_meta,
                    }
                    m["v4_read_gate"] = gate_metric_blocks(sc, m["v4"])
                    m["created_at"] = t_meta.get("created_at") or sc.get("created_at")
                    m["ended_at"] = t_meta.get("ended_at")
                    m["model"] = t_meta.get("model")
                    m["config_hash"] = t_meta.get("config_hash")
                    m["bench_note"] = t_meta.get("bench_note")
                    m["bench_commit"] = t_meta.get("bench_commit")
                    _RUN_ROW_CACHE[p.name] = (mtime, m)
                    rows.append(m)
                    loaded = True
            except Exception:
                pass
        if not loaded:
            m = compute_run_metrics(p.name, p)
            try:
                from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
                ext = compute_extended_metrics(p.name, p, base_metrics=m)
                t_meta = ext.get("time_meta") or {}
                m["v4"] = ext
                # 活算分支同样过闸门：`ext` 里 `funnel` 是母体指纹、值域越界同样该剔。
                m["v4_read_gate"] = gate_metric_blocks(ext, m["v4"])
                m["created_at"] = t_meta.get("created_at") or m.get("created_at")
                m["ended_at"] = t_meta.get("ended_at") or m.get("ended_at")
                m["model"] = t_meta.get("model") or m.get("model")
                m["config_hash"] = t_meta.get("config_hash") or m.get("config_hash")
                m["bench_note"] = t_meta.get("bench_note") or m.get("bench_note")
                m["bench_commit"] = t_meta.get("bench_commit") or m.get("bench_commit")
            except Exception:
                pass
            _RUN_ROW_CACHE[p.name] = (mtime, m)
            rows.append(m)

    delivered = [m for m in rows if (m["stored_production"] + m["stored_candidate"]) > 0]
    # 缺陷 NF（§70.242）：墙钟是三态，汇总走唯一实现 `wall_totals`（纪律 258）。
    _wall = wall_totals(rows, delivered)
    # 缺陷 PB（§70.292）：token 同样是三态，汇总走唯一实现 `token_totals`
    # （修前手搓 `sum(m["input_k_tokens"] …)`：混入 `None` 抛 TypeError，写成 `or 0`
    # 又把「没测到」算成零消耗）。
    _tok = token_totals(rows)
    total_eval = sum(m["n_eval"] + m["n_eval_val"] for m in rows)
    summary = {
        "n_runs": len(rows),
        "total_wall_minutes": _wall["total_wall_minutes"],
        "total_input_k_tokens": _tok["total_input_k_tokens"],
        "total_output_k_tokens": _tok["total_output_k_tokens"],
        "total_tokens": _tok["total_tokens"],
        # 母体随读数走（纪律 251/400）：多少个 run 测到了 token、多少个没测到。
        "n_token_measured": _tok["n_token_measured"],
        "n_token_unmeasured": _tok["n_token_unmeasured"],
        # 缺陷 ML（§70.222）：`or 0` 把「这个 run 没有 input token、命中率未知」当成
        # 「命中率 0%」加权进总量。改成只对**有读数**的 run 加权（分子分母同一批 run），
        # 一个可用的都没有才给 None（前端渲染 `-`）。
        "total_cache_hit_rate": _weighted_cache_hit_rate(rows),
        "total_thinking_k_chars": round(sum(m["thinking_k_chars"] for m in rows), 1),
        "total_eval": total_eval,
        "total_submit": sum(m["n_submit"] for m in rows),
        "total_stage_one_pass": sum(m["funnel"]["stage_one_pass"] for m in rows),
        "total_stage_two_pass": sum(m["funnel"]["stage_two_pass"] for m in rows),
        "total_gate_pass": sum(m["funnel"]["gate_pass"] for m in rows),
        "total_stored_candidate": sum(m["stored_candidate"] for m in rows),
        "total_stored_production": sum(m["stored_production"] for m in rows),
        "mean_minutes_per_delivered": _wall["mean_minutes_per_delivered"],
        "n_wall_measured": _wall["n_wall_measured"],
        "n_wall_unmeasured": _wall["n_wall_unmeasured"],
        "error_breakdown": {},
        "advisory_breakdown": {},
    }
    for m in rows:
        for k, v in (m.get("error_breakdown") or {}).items():
            summary["error_breakdown"][k] = summary["error_breakdown"].get(k, 0) + v
        for k, v in (m.get("advisory_breakdown") or {}).items():
            summary["advisory_breakdown"][k] = summary["advisory_breakdown"].get(k, 0) + v

    # 聚合 v4 核心指标
    v4_agg: dict[str, Any] = {
        "median_effective_novelty_rate": None,
        "median_facet_coverage": None,
        "median_family_coverage": None,
        "mean_prediction_coverage": None,
        "mean_temporal_stability": None,
        "mean_unsubmitted_passing_rate": None,
    }
    # 缺陷 MR / §70.228：样本一律走 `_v4_series`——**空母体（`n_eval==0`）的 run 不进样本**。
    # 修前这四个 `is not None` 过滤只挡住写侧改成 `None` 的新记录，**存量 84 份落盘假零照样进样本**
    # （§70.226 只改了写侧、改不回来历史值），于是面板印的是「假零与真值的混合」
    # ⇒ `mean_prediction_coverage` 67.2% 而真值 99.0%。
    novelties, nov_no_mother, nov_absent = _v4_series(rows, "headline", "effective_novelty_rate")
    # 三个字段名里写着 median，值就必须是 median（缺陷 LI / 纪律 216）：修前是
    # `sorted(x)[len(x)//2]` ＝**上中位**，n 为偶数时系统性偏高一格。
    if novelties:
        v4_agg["median_effective_novelty_rate"] = round(float(statistics.median(novelties)), 4)
    facet_covs, facet_no_mother, facet_absent = _v4_series(rows, "exploration", "facet_coverage")
    if facet_covs:
        v4_agg["median_facet_coverage"] = int(round(statistics.median(facet_covs)))
    family_covs, family_no_mother, family_absent = _v4_series(rows, "exploration", "family_coverage")
    if family_covs:
        v4_agg["median_family_coverage"] = int(round(statistics.median(family_covs)))
    pred_covs, pred_no_mother, pred_absent = _v4_series(rows, "process", "prediction_coverage")
    if pred_covs:
        v4_agg["mean_prediction_coverage"] = round(sum(pred_covs) / len(pred_covs), 4)
    temp_stabs, temp_no_mother, temp_absent = _v4_series(rows, "quality", "temporal_stability")
    if temp_stabs:
        v4_agg["mean_temporal_stability"] = round(sum(temp_stabs) / len(temp_stabs), 4)
    unsub_rates, unsub_no_mother, unsub_absent = _v4_series(rows, "integrity", "unsubmitted_passing_rate")
    if unsub_rates:
        v4_agg["mean_unsubmitted_passing_rate"] = round(sum(unsub_rates) / len(unsub_rates), 4)
    # 母体随读数走（纪律 222/251）：每个聚合值旁边必须能看出「用了几份、为什么少了几份」。
    v4_agg["samples"] = {
        "effective_novelty_rate": {"n_used": len(novelties), "n_skipped_no_eval": nov_no_mother, "n_absent": nov_absent},
        "facet_coverage": {"n_used": len(facet_covs), "n_skipped_no_eval": facet_no_mother, "n_absent": facet_absent},
        "family_coverage": {"n_used": len(family_covs), "n_skipped_no_eval": family_no_mother, "n_absent": family_absent},
        "prediction_coverage": {"n_used": len(pred_covs), "n_skipped_no_eval": pred_no_mother, "n_absent": pred_absent},
        "temporal_stability": {"n_used": len(temp_stabs), "n_skipped_no_eval": temp_no_mother, "n_absent": temp_absent},
        "unsubmitted_passing_rate": {"n_used": len(unsub_rates), "n_skipped_no_eval": unsub_no_mother, "n_absent": unsub_absent},
    }

    # 缺陷 MD / §70.214：评估期裁决按「裁决者」分档的跨 run 合计。同一个 verdict 词
    # 由三个裁决者共用（规则预检 / 模型 reviewer / 解析兜底），合成一个数字会把规则表态
    # 读成 reviewer 的通过率。缺样本时 rate=None + reason（纪律 222），不印 0。
    _ra_deciders: dict[str, int] = {}
    _ra_llm_approve = 0
    _ra_total = 0
    _ra_runs = 0
    for r in rows:
        _ra = (r.get("v4") or {}).get("reviewer_activity") or {}
        if not isinstance(_ra, dict) or not _ra.get("total"):
            continue
        _ra_runs += 1
        for _k, _v in (_ra.get("deciders") or {}).items():
            _ra_deciders[str(_k)] = _ra_deciders.get(str(_k), 0) + int(_v or 0)
        _ra_llm_approve += int(_ra.get("llm_approve_n") or 0)
        _ra_total += int(_ra.get("total") or 0)
    _ra_llm_n = int(_ra_deciders.get("llm_reviewer") or 0)
    _ra_rule_n = int(_ra_deciders.get("rule_precheck") or 0)
    v4_agg["reviewer_activity"] = {
        "total": _ra_total,
        "deciders": _ra_deciders,
        "runs_with_activity": _ra_runs,
        "llm_approve_n": _ra_llm_approve,
        "llm_approve_rate": round(_ra_llm_approve / _ra_llm_n, 4) if _ra_llm_n else None,
        "llm_approve_reason": None if _ra_llm_n else "no_llm_review_sample",
        "rule_share": round(_ra_rule_n / _ra_total, 4) if _ra_total else None,
    }

    summary["v4_aggregates"] = v4_agg

    candidate_registry_path = (
        service.ROOT / "artifacts" / "alphaagent" / "factorzoo" / "candidate_main" / "mining_candidate_registry.json"
    )
    production_registry_path = (
        service.ROOT / "artifacts" / "alphaagent" / "factorzoo" / "production_main" / "mining_delivered_registry.json"
    )
    cal = reviewer_calibration(candidate_registry_path, production_registry_path)
    # 数据面 / 算子成功率：研究记忆库聚合；last>0 时与页面的 run 窗口对齐（按 last_run_id 过滤）
    facet_ops = facet_operator_breakdown(
        service.RESEARCH_MEMORY_FILE,
        run_ids=[p.name for p in sorted_dirs] if last > 0 else None,
    )
    # 漏斗转化：研究记忆库 + 因子库 registry（全库口径，跨 Web/CLI/整夜，不随 run 窗口变化）
    funnel = research_funnel(
        service.RESEARCH_MEMORY_FILE,
        candidate_registry_path=candidate_registry_path,
        production_registry_path=production_registry_path,
    )
    return {"summary": summary, "runs": list(reversed(rows)),
            "reviewer_calibration": cal, "facet_operator": facet_ops,
            "research_funnel": funnel}


@router.post("/runs/{run_id}/stop")
def stop(run_id: str) -> dict[str, Any]:
    if service.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    return {"ok": service.stop_run(run_id)}


@router.get("/blind-test")
def blind_test_reports(limit: int = 6) -> dict[str, Any]:
    """盲测报告列表（人看：单因子的真实 OOS）。

    盲测段（2025+）对挖掘循环锁死，结果刻意不回流记忆库（防多重检验污染）；
    这里只做人类查看入口，读 artifacts/alphaagent/blind_test/<ts>/report.json。
    """
    import json as _json
    from pathlib import Path

    # routers 多了一层目录，parents[2] 才是仓库根（backend/routers/ → backend/ → 仓库根）
    root = Path(__file__).resolve().parents[2] / "artifacts" / "alphaagent" / "blind_test"
    reports: list[dict[str, Any]] = []
    if root.is_dir():
        dirs = sorted((d for d in root.iterdir() if d.is_dir()), reverse=True)[: max(1, limit)]
        for d in dirs:
            report_path = d / "report.json"
            item: dict[str, Any] = {"run_ts": d.name, "report_path": str(report_path)}
            if report_path.is_file():
                from backend.report_io import read_report_json
                report = read_report_json(report_path)
                if report is not None:
                    item["report"] = report
                    item["status"] = "completed"
                else:
                    item["status"] = "unreadable"
                    item["error"] = "json decode error or unreadable"
            else:
                item["status"] = "missing"
            reports.append(item)
    return {"reports": reports}


@router.post("/runs/{run_id}/messages")
def continue_run(run_id: str, req: ContinueRequest) -> dict[str, Any]:
    run = service.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    if not service.queue_message(run_id, req.content):
        raise HTTPException(status_code=409, detail="run_not_active")
    return {"ok": True, "status": "queued", "run_id": run_id}


@router.post("/runs/{run_id}/continue")
def resume_run(run_id: str, req: ContinueRequest) -> dict[str, Any]:
    try:
        run = service.continue_run(run_id, req.content)
    except service.RunAdmissionError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    if run is None:
        raise HTTPException(status_code=409, detail="run_not_resumable")
    if run.run_id == run_id:
        return {"ok": True, "status": "queued", "run_id": run_id}
    return run.snapshot()


@router.get("/admission")
def admission() -> dict[str, Any]:
    """挖掘准入余量（并发上限 / 可用内存），前端启动 run 前可先查。"""
    return service.admission_status()


@router.post("/runs/{run_id}/branch")
def branch_run(run_id: str, req: ContinueRequest) -> dict[str, Any]:
    try:
        run = service.branch_run(run_id, req.content)
    except service.RunAdmissionError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    return run.snapshot()


@router.post("/runs/{run_id}/rename")
def rename_run(run_id: str, req: RenameRequest) -> dict[str, Any]:
    run = service.rename_run(run_id, req.title)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    return run.snapshot(tail=20)


class ArchiveRequest(StrictRequestModel):
    archived: bool = True


@router.post("/runs/{run_id}/archive")
def archive_run(run_id: str, req: ArchiveRequest | None = None) -> dict[str, Any]:
    archived = True if req is None else bool(req.archived)
    run = service.archive_run(run_id, archived=archived)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    return {"ok": True, "run_id": run_id, "archived": archived}


# 注意：/runs/archived 必须先于 /runs/{run_id} 注册，否则会被路径参数吞掉。
@router.post("/runs/archived")
def archive_all_runs() -> dict[str, Any]:
    """一键归档全部最近任务（仍在运行的跳过）。"""
    return service.archive_all_runs()


@router.delete("/runs/archived")
def delete_archived_runs() -> dict[str, Any]:
    """一键删除全部已归档任务（仍在运行的跳过）。"""
    return service.delete_archived_runs()


@router.delete("/runs/{run_id}")
def delete_run(run_id: str) -> dict[str, Any]:
    result = service.delete_run(run_id)
    if result is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    if not result["deleted"]:
        raise HTTPException(status_code=409, detail=result["reason"])
    return result


@router.post("/runs/{run_id}/pin")
def pin_run(run_id: str, req: PinRequest) -> dict[str, Any]:
    run = service.pin_run(run_id, req.pinned)
    if run is None:
        raise HTTPException(status_code=404, detail="run_not_found")
    return run.snapshot(tail=20)


@router.get("/runs/{run_id}/events")
async def events(run_id: str):
    if service.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="run_not_found")

    async def body():
        async for row in service.event_stream(run_id):
            import json
            yield f"data: {json.dumps(row, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ══════════════════════════════════════════════════════════════════════
#  单因子评估 API
# ══════════════════════════════════════════════════════════════════════

class EvalFactorRequest(StrictRequestModel):
    multi_line_expr: str = Field(min_length=1, max_length=10000)
    factor_name: str = "expr"
    profile_id: str = "train_screen"
    train_start: str = DEFAULT_TRAIN_START
    train_end: str = DEFAULT_TRAIN_END
    val_start: str = DEFAULT_VAL_START
    val_end: str = DEFAULT_VAL_END
    label_col: str = "label_1d_open_to_open"
    all_profiles: bool = True


@router.post("/eval-factor")
def eval_factor(req: EvalFactorRequest) -> dict[str, Any]:
    """独立评估一个因子表达式（不依赖挖掘流程）。"""
    try:
        if req.all_profiles:
            result = service.evaluate_multi_profile(
                multi_line_expr=req.multi_line_expr,
                factor_name=req.factor_name,
                train_start=req.train_start,
                train_end=req.train_end,
                val_start=req.val_start,
                val_end=req.val_end,
                label_col=req.label_col,
            )
        else:
            result = {
                req.profile_id: service.evaluate_single_factor(
                    multi_line_expr=req.multi_line_expr,
                    factor_name=req.factor_name,
                    profile_id=req.profile_id,
                    train_start=req.train_start,
                    train_end=req.train_end,
                    val_start=req.val_start,
                    val_end=req.val_end,
                    label_col=req.label_col,
                )
            }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"results": result}


# ══════════════════════════════════════════════════════════════════════
#  因子库管理 API
# ══════════════════════════════════════════════════════════════════════

@router.get("/factors")
def list_factors(library: str = "production", category: str = "technical", facet: str | None = None) -> dict[str, Any]:
    """列出因子库中的所有因子（facet: 数据面筛选，"融合" 过滤融合因子）。"""
    return service.list_factors(library=library, category=category, facet=facet)


@router.get("/factors/{factor_id}")
def factor_detail(factor_id: str, library: str = "production", category: str = "technical") -> dict[str, Any]:
    """获取单个因子详情。"""
    result = service.get_factor_detail(factor_id, library=library, category=category)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


# ══════════════════════════════════════════════════════════════════════
#  会话缓存管理 API
# ══════════════════════════════════════════════════════════════════════

@router.get("/session-cache/stats")
def get_session_cache_stats() -> dict[str, Any]:
    """获取会话缓存统计信息。
    
    用于监控内存使用情况，显示当前缓存的会话数量和参数。
    """
    return service.get_session_cache_stats()


# ══════════════════════════════════════════════════════════════════════
#  ML 组合（stacking）训练
# ══════════════════════════════════════════════════════════════════════


class StackingTrainRequest(StrictRequestModel):
    modes: list[str] = Field(default=["technical", "fundamental"])
    scheme: str = Field(default="ml")             # ml | equal | icir | hrp（equal/icir/hrp 不拟合模型）
    model: str = Field(default="both")            # ridge | lgbm | both（仅 scheme=ml）
    label_days: int = Field(default=5, ge=1, le=60)
    train_months: int = Field(default=18, ge=3, le=60)
    step_months: int = Field(default=6, ge=1, le=24)
    purge_days: int = Field(default=5, ge=0, le=60)
    warmup_days: int = Field(default=250, ge=0, le=750)
    max_corr: float = Field(default=0.6, ge=0.1, le=1.0)
    mining_end: str | None = None                 # auto 缺省；YYYY-MM-DD 显式
    no_candidate: bool = False                    # 只用正式库
    no_gate: bool = False                         # 跳过 engine_gate
    isolation: str = Field(default="holdout")     # strict | holdout
    size_neutral: bool = True
    subset_curve: bool = Field(default=False)     # 贡献排序累积子集曲线（成本 ≈ 2n 次拟合）
    include_factors: list[str] | None = None      # 因子白名单（factor_name 精确匹配）；空/None=全部
    score_smooth: int = Field(default=0, ge=0, le=60)  # 组合分数 WMA 平滑窗；0=自动取 label_days
    multi_path: bool = Field(default=False)       # 多路径对照：折边界平移 2/4 个月重训，输出路径分布
    llm_assist: bool = Field(default=False)       # LLM 辅助：A) 语义推荐因子子集（锁定复用） C) 训练后组合说明书；失败自动回退
    guidance: str | None = None                   # 探索引导词：传入时激活动态探索模式（绕过全局锁，生成新组合并独立落盘）
    auto_ingest: str = Field(default="gate_pass") # gate_pass (默认门禁通过自动入库) | always | none
    eval_mode: str = Field(default="tuning")      # tuning（默认，研发验证态，数据截止 2024-12-31，盲测安全锁定） | blind_test（终审盲测）


@router.post("/stacking/train")
def stacking_train(req: StackingTrainRequest) -> dict[str, Any]:
    """启动一次 ML 组合训练（子进程；同一时间仅一个）。"""
    from backend import stacking_service

    result = stacking_service.start_training(req.model_dump())
    if "error" in result:
        raise HTTPException(status_code=409, detail=result["error"])
    return result


class StackingRecommendRequest(StrictRequestModel):
    modes: list[str] = Field(default=["technical", "fundamental"])
    label_days: int = Field(default=5, ge=1, le=60)
    max_corr: float = Field(default=0.6, ge=0.1, le=1.0)
    mining_end: str | None = None
    no_candidate: bool = False
    size_neutral: bool = True
    include_factors: list[str] | None = None  # 白名单：只在此名单内推荐
    k: int = Field(default=8, ge=1, le=30)


@router.post("/stacking/recommend")
def stacking_recommend(req: StackingRecommendRequest) -> dict[str, Any]:
    """mRMR 因子推荐（同步；物化因子面板算精确两两相关，约 1-3 分钟）。"""
    from backend import stacking_service

    result = stacking_service.start_recommend(req.model_dump())
    if "error" in result:
        raise HTTPException(status_code=409, detail=result["error"])
    return result


@router.get("/stacking/trainings")
def stacking_trainings(limit: int = 30) -> list[dict[str, Any]]:
    from backend import stacking_service

    return stacking_service.list_trainings(limit=limit)


@router.get("/stacking/trainings/{train_id}")
def stacking_training_detail(train_id: str, tail_lines: int = 40) -> dict[str, Any]:
    from backend import stacking_service

    return stacking_service.get_training(train_id, tail_lines=tail_lines)


@router.post("/stacking/trainings/{train_id}/stop")
def stacking_stop(train_id: str) -> dict[str, Any]:
    from backend import stacking_service

    result = stacking_service.stop_training(train_id)
    if not result.get("ok"):
        raise HTTPException(status_code=404, detail=result.get("error"))
    return result


@router.get("/stacking/trainings/{train_id}/events")
async def stacking_events(train_id: str):
    """ML 组合训练流式事件总线（SSE 端点）：实时推送思考、各阶段进展与折进度。"""
    from backend import stacking_service

    return StreamingResponse(
        stacking_service.stream_training_events(train_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/stacking/ops")
def stacking_ops() -> dict[str, Any]:
    """ML 组合运营总览：生效分数 / 最新名单 / 模拟盘对照 / 训练历史 / 周节奏。"""
    from backend import stacking_ops_service

    return stacking_ops_service.get_ops_overview()


# ══════════════════════════════════════════════════════════════════════
#  组合因子库（composite factors）：固化组合分数为可复现条目
# ══════════════════════════════════════════════════════════════════════


class CompositeFactorSaveRequest(StrictRequestModel):
    out_dir: str                                   # 组合运行产物目录（含 report.json + 分数 parquet）
    name: str | None = None                        # 条目名（缺省按方案+OOS 起点自动命名）
    note: str | None = None                        # 备注


@router.get("/composite-factors")
def composite_factors_list(limit: int = 50) -> list[dict[str, Any]]:
    from backend import composite_factor_service

    return composite_factor_service.list_composite_factors(limit=limit)


@router.get("/composite-factors/{cf_id}")
def composite_factor_detail(cf_id: str) -> dict[str, Any]:
    from backend import composite_factor_service

    item = composite_factor_service.get_composite_factor(cf_id)
    if item is None:
        raise HTTPException(status_code=404, detail="composite_factor_not_found")
    return item


@router.post("/composite-factors")
def composite_factor_save(req: CompositeFactorSaveRequest) -> dict[str, Any]:
    from backend import composite_factor_service

    result = composite_factor_service.save_composite_factor(req.out_dir, name=req.name, note=req.note)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.delete("/composite-factors/{cf_id}")
def composite_factor_delete(cf_id: str) -> dict[str, Any]:
    from backend import composite_factor_service

    return {"ok": composite_factor_service.delete_composite_factor(cf_id)}


@router.post("/session-cache/evict")
def evict_all_sessions() -> dict[str, Any]:
    """清空所有会话缓存，释放内存。
    
    通常在内存压力大或参数大幅变化时调用。
    """
    return service.evict_all_sessions()


class DeleteFactorRequest(StrictRequestModel):
    library: str = "production"


@router.delete("/factors/{factor_id}")
def delete_factor(factor_id: str, library: str = "production", category: str = "technical", reason: str = "") -> dict[str, Any]:
    """删除一个因子（候选/正式库），并归档进回收站 removed_main。

    reason: 用户填写的删除原因（前端必填），写入归档 removed_reason；
            为空时后端回落默认标记（兼容脚本/存量调用）。
    """
    result = service.delete_factor(factor_id, library=library, category=category, reason=reason)
    if "error" in result:
        if result["error"] == "library_not_initialized":
            raise HTTPException(status_code=404, detail=result["error"])
        raise HTTPException(status_code=404, detail=result["error"])
    return result


# ══════════════════════════════════════════════════════════════════════
#  因子实验室：保存因子 + 回测
# ══════════════════════════════════════════════════════════════════════

class SaveFactorRequest(StrictRequestModel):
    multi_line_expr: str = Field(min_length=1, max_length=10000)
    factor_name: str = Field(min_length=1, max_length=200)
    comment: str = Field(default="", max_length=2000)
    library: str = "candidate"
    category: str = "technical"
    train_start: str = DEFAULT_TRAIN_START
    train_end: str = DEFAULT_TRAIN_END
    val_start: str = DEFAULT_VAL_START
    val_end: str = DEFAULT_VAL_END
    label_col: str = "label_1d_open_to_open"


@router.post("/factors")
def save_factor(req: SaveFactorRequest) -> dict[str, Any]:
    """保存因子表达式到因子库（候选池或正式库）。"""
    try:
        return service.save_factor(
            multi_line_expr=req.multi_line_expr,
            factor_name=req.factor_name,
            comment=req.comment,
            library=req.library,
            category=req.category,
            train_start=req.train_start,
            train_end=req.train_end,
            val_start=req.val_start,
            val_end=req.val_end,
            label_col=req.label_col,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class BacktestFactorRequest(StrictRequestModel):
    multi_line_expr: str = Field(min_length=1, max_length=10000)
    factor_name: str = "expr"
    start: str = DEFAULT_VAL_START
    end: str = DEFAULT_VAL_END
    top_n: int = Field(default=5, ge=1, le=100)
    freq: str = "monthly"
    capital: float = Field(default=100000.0, ge=1000.0)
    ascending: bool = False
    universe: str = ALL_A_UNIVERSE
    exclude_kechuang: bool = False
    warmup_days: int = Field(default=400, ge=0, le=9999)


@router.post("/backtest-factor")
def backtest_factor(req: BacktestFactorRequest) -> dict[str, Any]:
    """用因子表达式在指定区间做回测。"""
    try:
        return service.backtest_factor(
            multi_line_expr=req.multi_line_expr,
            factor_name=req.factor_name,
            start=req.start,
            end=req.end,
            top_n=req.top_n,
            freq=req.freq,
        capital=req.capital,
        ascending=req.ascending,
        universe=req.universe,
        exclude_kechuang=req.exclude_kechuang,
        warmup_days=req.warmup_days,
    )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
# ══════════════════════════════════════════════════════════════════════
#  通用日志查看 API
# ══════════════════════════════════════════════════════════════════════

@router.get("/logs")
def get_logs(
    run_id: str | None = None,
    level: str | None = None,
    limit: int = 100,
    tail: bool = True,
) -> dict[str, Any]:
    """查看系统日志。
    
    支持按 run_id 过滤、按日志级别过滤、限制返回条数。
    
    Args:
        run_id: 可选，按运行 ID 过滤日志
        level: 可选，日志级别 (DEBUG, INFO, WARNING, ERROR)
        limit: 返回最大条数，默认 100，最大 1000
        tail: 是否从末尾开始读取（最新日志在前）
    
    Returns:
        日志列表，每条包含 timestamp, level, message, run_id 等字段
    """
    from backend.logging_config import get_log_file_path, parse_log_file
    
    try:
        log_file = get_log_file_path()
        if not log_file.exists():
            return {
                "log_file": str(log_file),
                "total_lines": 0,
                "logs": []
            }
        
        logs = parse_log_file(
            log_file=log_file,
            run_id=run_id,
            level=level,
            limit=min(limit, 1000),
            tail=tail,
        )
        
        return {
            "log_file": str(log_file),
            "total_lines": len(logs),
            "filters": {
                "run_id": run_id,
                "level": level,
                "limit": limit,
            },
            "logs": logs
        }
    except Exception as exc:
        from fastapi import HTTPException
        raise HTTPException(status_code=500, detail=f"Failed to read logs: {exc}") from exc


@router.get("/logs/tail")
async def tail_logs(
    run_id: str | None = None,
    level: str | None = None,
):
    """实时流式输出日志（类似 tail -f）。
    
    适用于监控正在运行的挖掘任务。
    """
    from backend.logging_config import get_log_file_path
    import asyncio
    from pathlib import Path
    
    log_file = get_log_file_path()
    
    async def log_stream():
        if not log_file.exists():
            # 文件不存在时等待创建
            while not log_file.exists():
                await asyncio.sleep(1)
            position = 0
        else:
            # 从文件末尾开始
            position = log_file.stat().st_size
        
        while True:
            try:
                await asyncio.sleep(0.5)  # 每 500ms 检查一次
                
                if not log_file.exists():
                    continue
                
                with open(log_file, "r", encoding="utf-8") as f:
                    f.seek(position)
                    new_lines = f.readlines()
                    position = f.tell()
                
                for line in new_lines:
                    # 可选：按 run_id 或 level 过滤
                    if run_id and run_id not in line:
                        continue
                    if level and level.upper() not in line:
                        continue
                    
                    yield f"data: {line.strip()}\n\n"
            
            except Exception as e:
                yield f"data: Error: {str(e)}\n\n"
    
    return StreamingResponse(
        log_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ══════════════════════════════════════════════════════════════════════
#  DSL 算子耗时监控
# ══════════════════════════════════════════════════════════════════════

@router.get("/dsl-monitor")
def dsl_operator_monitor(
    top_k: int = 20,
    since_hours: float | None = None,
) -> dict[str, Any]:
    """读取累计算子耗时监控（跨评估聚合 top 慢算子）。

    ``since_hours``：只统计最近 N 小时（None = 全部历史）。
    数据来源：``artifacts/dsl_operator_profiling.jsonl``（每次 DSL 评估自动追加）。
    """
    from alphaagent.dsl.core import monitor

    since_ts = None
    if since_hours is not None and since_hours > 0:
        import time as _t

        since_ts = _t.time() - since_hours * 3600.0
    agg = monitor.read_accumulated(top_k=top_k, since_ts=since_ts)
    return {"ok": True, "source": "artifacts/dsl_operator_profiling.jsonl", **agg}


# ══════════════════════════════════════════════════════════════════════
#  整夜挖掘监控（overnight monitor）
# ══════════════════════════════════════════════════════════════════════


class OvernightMonitorStartRequest(StrictRequestModel):
    # HH:MM（顺延到明天）或完整日期时间 YYYY-MM-DD HH:MM / ISO T 格式
    deadline: str = Field(
        default="07:00",
        pattern=r"^(\d{1,2}:\d{2}|\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2})$",
    )
    max_runs: int = Field(default=0, ge=0, le=50)
    # 前端芯片多选传数组；服务层 join 成逗号串给脚本 --focus-facets
    focus_facets: list[str] | str | None = None
    message: str | None = Field(default=None, max_length=5000)
    max_turns: int = Field(default=0, ge=0, le=50)
    restart_backend: bool = True
    keep_awake: bool = True
    poll: int = Field(default=60, ge=10, le=600)


@router.post("/overnight-monitor/start")
def overnight_monitor_start(req: OvernightMonitorStartRequest) -> dict[str, Any]:
    """启动整夜挖掘监控子进程（前端悬浮窗调用）。"""
    from backend import overnight_monitor_service

    result = overnight_monitor_service.start_monitor(req.model_dump())
    if "error" in result:
        raise HTTPException(status_code=409, detail=result["error"])
    return result


@router.post("/overnight-monitor/stop")
def overnight_monitor_stop() -> dict[str, Any]:
    """停止整夜挖掘监控子进程。"""
    from backend import overnight_monitor_service

    return overnight_monitor_service.stop_monitor()


@router.get("/overnight-monitor/status")
def overnight_monitor_status(tail_lines: int = 80) -> dict[str, Any]:
    """查询整夜挖掘监控当前状态 + 日志尾。"""
    from backend import overnight_monitor_service

    return overnight_monitor_service.get_status(tail_lines=tail_lines)
