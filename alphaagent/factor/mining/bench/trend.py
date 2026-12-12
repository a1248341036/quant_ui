"""Bench 逐 Run 指标趋势分析与展现。

按时间升序梳理 run 序列，计算同一配置分组内的 Δ 增量与判定状态。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from alphaagent.core.code_identity import code_break, code_identity_from_meta, format_code_note
from alphaagent.factor.mining.run_metrics import is_measured

from alphaagent.factor.mining.bench.compare import (
    _DEFAULT_ABS_TOL_PP,
    _DEFAULT_REL_TOL,
    EVAL_SCOPED_METRICS,
    METRIC_SPECS,
    _extract_metric,
    classify_delta,
    config_group_key,
    run_eval_mother,
    same_config,
)

ROOT = Path(__file__).resolve().parents[4]
UI_ROOT = ROOT / "logs" / "factor_mining" / "ui"
BENCH_DIR = ROOT / "artifacts" / "alphaagent" / "bench"


def immediate_scorecard(run_id: str, bm: dict[str, Any], ext: dict[str, Any]) -> dict[str, Any]:
    """把「即时轻量计算」的两份结果拼成一份 scorecard 形状。

    缺陷 MH（§70.218）：这里原来是一份**手写指标块清单**（`headline`/`exploration`/
    `dynamics`/`quality`/`cost`/`process`/`integrity`），与 `compare._extract_metric`
    的白名单重复（纪律 241），且同样漏了 `cognition` ⇒ 即时算出来的这份 scorecard
    比落盘的那份少一个块 ⇒ 趋势表在这类 run 上又多一列读不到。改成**顶层块全收**。
    """
    sc: dict[str, Any] = {"run_id": run_id, "summary": bm}
    sc.update({k: v for k, v in ext.items() if isinstance(v, dict)})
    return sc


def _code_meta_of(row: dict[str, Any]) -> dict[str, Any]:
    """趋势行 → 代码身份判据要吃的 meta 形状（只有两个键有用，但形状与 meta 一致）。

    缺陷 OV / §70.286：Δ 分段的第二根轴。`bench_commit` 不进这里——它是旧的展示字段
    （只有 bench run 有），判断「代码变过没有」必须走唯一的身份读数。
    """
    return {"code_commit": row.get("code_commit"), "code_dirty": row.get("code_dirty")}


def get_metric_trend(
    metric_key: str,
    last: int = 20,
    config_hash: str | None = None,
) -> list[dict[str, Any]]:
    """提取指定指标按 run 的历史变化趋势列表（按时间升序）。"""
    if not UI_ROOT.is_dir():
        return []

    # 扫描所有包含 scorecard.json 或有效 run 的目录
    run_records: list[dict[str, Any]] = []

    for d in UI_ROOT.iterdir():
        if not d.is_dir():
            continue
        # 跳过**进行中**的 run：其 scorecard 尚未落盘（或只有部分快照），下面的"即时
        # 轻量计算"兜底会把未完成值算进趋势末行，读表时极易误判为回归
        # （2026-10-01 实测：run 2cd63de4f8a3 跑 5 分钟即出现 family_coverage=2 的
        # 假[-]）。完成态判据：agentscope_run 在 run 收尾时写 `<log>.messages.json.gz`
        # —— 正常结束 / max_turns / 中断都会写，故用它区分"跑完"与"在跑"。
        if not any(d.glob("*.messages.json.gz")):
            continue
        sc_file = d / "scorecard.json"
        sc = None
        if sc_file.is_file():
            try:
                sc = json.loads(sc_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        if not sc:
            # 尝试即时轻量计算
            try:
                from alphaagent.factor.mining.run_metrics import compute_run_metrics
                from alphaagent.factor.mining.bench.extended_metrics import compute_extended_metrics
                bm = compute_run_metrics(d.name, d)
                ext = compute_extended_metrics(d.name, d, base_metrics=bm)
                sc = immediate_scorecard(d.name, bm, ext)
            except Exception:
                continue

        t_meta = sc.get("time_meta") or {}
        created_at = t_meta.get("created_at") or ""
        cfg_hash = t_meta.get("config_hash") or f"{t_meta.get('model')}:{t_meta.get('research_spec_hash')[:8] if t_meta.get('research_spec_hash') else 'default'}"
        # 代码身份（缺陷 OV / §70.286）：修前只透传 `bench_commit`，监控/API 启动的 run
        # （真实语料 273/284）这一列恒为 `—`，而 Δ 列照旧跨代码版本给判读。
        c_code = code_identity_from_meta(t_meta)

        # 按配置过滤走与 compare 同一判据（缺陷 ME）：裸字符串比较会把另一套哈希格式的
        # run 全部漏掉，趋势表静默变空。
        if not same_config(config_hash, t_meta):
            continue

        val = _extract_metric(sc, metric_key)
        # 缺陷 MS / §70.229：趋势表也得自己判母体——`_extract_metric` 已经把空母体的
        # 假零读成 `None`，这里还要记下**为什么**是 None，否则「一次评估都没发生」与
        # 「这份记录没有这个键」在一张表里长得一模一样。
        mother_n, mother_src = run_eval_mother(sc)
        run_records.append({
            "run_id": sc.get("run_id") or d.name,
            "created_at": created_at,
            "ended_at": t_meta.get("ended_at"),
            # 缺陷 NF（§70.242）：原样透传，缺值就是缺值（`or 0.0` 把「没有可测墙钟」
            # 印成「0 分钟」；下方格式化另有守卫接住 None）。
            "wall_minutes": t_meta.get("wall_minutes"),
            "commit": (t_meta.get("bench_commit") or "")[:8],
            "code_commit": c_code["code_commit"],
            "code_dirty": c_code["code_dirty"],
            "note": t_meta.get("bench_note") or "",
            "config_hash": cfg_hash,
            "config_key": config_group_key(t_meta),
            "value": val,
            "mother_n": mother_n,
            "mother_source": mother_src,
            "not_measured": (val is None and mother_n == 0 and metric_key in EVAL_SCOPED_METRICS),
        })

    # 按 created_at 严格升序排序
    run_records.sort(key=lambda r: r["created_at"] or "")
    if last > 0 and len(run_records) > last:
        run_records = run_records[-last:]

    # 计算同配置段内的 Δ 上一 run
    prev_val_by_cfg: dict[str, float] = {}
    prev_meta_by_cfg: dict[str, dict[str, Any]] = {}
    # 兜底 spec 只给「量纲/方向」两个键（`classify_delta` 用 `.get` 读，缺键退到默认），
    # 不再在这里单独算一份 `higher_good`——那是判定的第二份实现（缺陷 MT / §70.230）。
    spec = METRIC_SPECS.get(metric_key, {"label": metric_key, "higher_is_better": True, "is_pp": False})

    results = []
    for r in run_records:
        # 分组键与「是否同一口径」同一判据（缺陷 ME）：按裸 config_hash 分组会让两套
        # 哈希格式的同类 run 各成一段，每段第一条恒无 Δ。
        cfg = r.get("config_key") or r["config_hash"]
        curr_v = r["value"]
        prev_v = prev_val_by_cfg.get(cfg)
        # 这一条 Δ 是不是跨了代码版本（缺陷 OV / §70.286）。修前趋势表**只按配置
        # 分段**：同一 config_hash 下代码变了照旧算 Δ 并印 `[+]`/`[-]`，读者把
        # 「改了一行判定」读成「旋钮的效果」。这里只**标注**、不改 Δ 的算法——
        # 代码每天都在动，把断点做成「不给 Δ」会让整张表长满 `—`（另一头不可达）。
        # 「有没有上一 run 可对」与「上一 run 的代码身份测没测到」是两件事，不能都
        # 折成 `code_changed=None`——分组首行结构上就没有对比对象，把它算进「未测到」
        # 会让说明行报一个假比例（实测首行恒被数进去）。故多一个 `code_compared`。
        prev_meta = prev_meta_by_cfg.get(cfg)
        code_compared = prev_meta is not None
        code_info = code_break(_code_meta_of(r), prev_meta or {})

        delta = None
        rel_delta = None
        verdict = "-"
        if curr_v is not None and prev_v is not None:
            # Δ 的判定**委托** `compare.classify_delta`（缺陷 MT / §70.230）：修前这里是
            # `delta = round(curr_v - prev_v, 4)` 再判 `abs(delta) < 1e-4` —— 四舍五入到
            # 4 位之后 |Δ| 只能是 0 或 ≥1e-4，**那个容差带一次也没生效过**；同时它是
            # 「这条读数算不算变了」的第二份实现（纪律 239），与对比表的对称相对带
            # 10% 给出相反答案（实测 `effective_novelty_rate` 174 个相邻Δ里 92 个）。
            cls = classify_delta(spec, prev_v, curr_v)
            delta = cls["delta"]
            rel_delta = cls["rel_delta"]
            verdict = cls["verdict"]

        if curr_v is not None:
            prev_val_by_cfg[cfg] = curr_v
        prev_meta_by_cfg[cfg] = _code_meta_of(r)

        results.append({
            **r,
            "delta": delta,
            "rel_delta": rel_delta,
            "verdict": verdict,
            "is_segment_start": (prev_v is None),
            # `True` = 这条 Δ 跨了代码版本（Δ 里混着代码改动）；`False` = 同一份代码；
            # `None` = 判不了（`code_compared=False` 是没有上一 run，否则是身份未测到）。
            "code_changed": code_info["changed"],
            "code_compared": code_compared,
            "code_note": (
                format_code_note(code_info) if code_compared else "本配置分组首行，无上一 run 可比"
            ),
        })

    return results


def format_trend_table(metric_key: str, trend_items: list[dict[str, Any]]) -> str:
    """渲染终端趋势表格。"""
    spec = METRIC_SPECS.get(metric_key, {"label": metric_key})
    label = spec.get("label", metric_key)

    lines = []
    lines.append("=" * 82)
    lines.append(f"【指标逐 Run 趋势追踪】: {label} ({metric_key})")
    lines.append("=" * 82)
    fmt = "  {:<16} {:>6}  {:<8}  {:<24}  {:>10}  {:>10}  {}"
    lines.append(f"  {'Run 开始时间':<16} {'时长':>6}  {'Commit':<8}  {'说明/Note':<24}  {'数值':>10}  {'Δ上一Run':>10}  判定")
    lines.append("  " + "-" * 78)

    last_cfg = None
    not_measured = 0
    for r in trend_items:
        cfg = r.get("config_key") or r["config_hash"]
        if last_cfg is not None and cfg != last_cfg:
            lines.append("  " + "·" * 78)
            lines.append(f"  [配置变更: {cfg}] (不跨配置段计算 Δ)")
        last_cfg = cfg

        c_ts = (r["created_at"] or "")[5:16].replace("T", " ")
        # 缺陷 NF（§70.242）：缺值印 `—`（原写法 `f"{None:.0f}m"` 直接抛 TypeError）。
        _wall_v = r.get("wall_minutes")
        wall = f"{_wall_v:.0f}m" if is_measured(_wall_v) else "—"
        if r["value"] is not None:
            v_str = f"{r['value']:.4g}"
        elif r.get("not_measured"):
            # 「一次评估都没发生」≠「这份记录缺这个键」：前者是 run 的属性，后者是 schema
            # 的性质（纪律 251：率的读数必须连母体一起给）。
            v_str = "未测"
            not_measured += 1
        else:
            v_str = "N/A"
        d_str = f"{r['delta']:+.4g}" if r["delta"] is not None else "—"
        # Δ 跨了代码版本（缺陷 OV / §70.286）：判读写在一旁，Δ 值照给。
        if r.get("code_changed") is True:
            d_str += "*"
        note = (r["note"] or "—")[:22]
        commit = (r.get("code_commit") or r["commit"] or "—")[:8]
        lines.append(fmt.format(c_ts, wall, commit, note, v_str, d_str, r["verdict"]))

    if not_measured:
        lines.append("  " + "-" * 78)
        lines.append(
            f"  注: {not_measured} 行的母体为空（该 run 一次评估都没发生），"
            "其落盘值是写侧造出来的假零/假一，读侧已置为「未测」且不参与 Δ。"
        )

    # 判定列的含义必须印出来（缺陷 MT / §70.230）：`[=]` 是「落在容差带内」而不是
    # 「数值一模一样」，Δ 列照样给出原始差值。带子与对比表同源，两张表不会互相矛盾。
    is_pp = bool(spec.get("is_pp", False))
    band = (
        f"绝对 {_DEFAULT_ABS_TOL_PP:g} 个百分点（该量是百分点口径）"
        if is_pp
        else f"对称相对 {_DEFAULT_REL_TOL:.0%}（分母 max(|上一条|,|本条|)）"
    )
    lines.append("  " + "-" * 78)
    lines.append(
        f"  注: 判定列与对比表用同一把尺——容差带 {band}；带内印 `[=]`（≠ 数值相同，原始 Δ 见左列），"
        "带外按方向印 `[+]`/`[-]`。"
    )
    # 代码轴（缺陷 OV / §70.286）：`*` 是「这条 Δ 跨了代码版本」，不是显著性标记。
    # 比例的分母是**有上一 run 的行**（分组首行没有对比对象，数进去会报假比例）。
    comparable = [r for r in trend_items if r.get("code_compared")]
    code_changed = sum(1 for r in comparable if r.get("code_changed") is True)
    code_unknown = sum(1 for r in comparable if r.get("code_changed") is None)
    if code_changed:
        lines.append(
            f"  注: {code_changed}/{len(comparable)} 行的 Δ 带 `*` —— 相邻两条 run 的代码 commit 不同，"
            "该 Δ 里混着代码改动，不能读成「旋钮的效应」。"
        )
    if code_unknown:
        lines.append(
            f"  注: {code_unknown}/{len(comparable)} 行的代码身份未测到（该 run 或它的上一 run 从未落盘 commit），"
            "这些行的 Δ 无法判断是否跨代码版本。"
        )

    lines.append("=" * 82)
    return "\n".join(lines)
