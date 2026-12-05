"""precheck_expression 的结构风险静态预检（S1）。

纯 AST 分析，**无 panel 数据依赖**（盲测隔离天然满足）：只读表达式文本，
用 ``dsl/core/ast.py::parse_ast`` 解析后检查已知死路结构：

1. **门控常数簇**：``GATED_SIGNAL`` / ``PIECEWISE_STATE`` 未激活端被压成**同一个常数**
   （``neutral`` / ``mid_value``），等频十分位分箱会把重合边界 drop 掉，组数不足即塌缩。

   **2026-09-27 重新标定（实测）**：常数簇占比 → ``pd.qcut(x, 10, duplicates="drop")`` 组数

   =========  ==========  ==========
   常数簇占比   实际组数     判定(>=8)
   =========  ==========  ==========
   0%          10          OK
   10%         10          OK
   20%          9          OK
   **30%**     **8**       **OK（临界点）**
   40%          7          COLLAPSE
   50%          6          COLLAPSE
   60%          5          COLLAPSE
   70%          4          COLLAPSE
   80%          3          COLLAPSE
   85%          2          COLLAPSE
   =========  ==========  ==========

   推论：``GATED_SIGNAL`` 的合法 threshold ∈ [0.5, 0.85] 对应常数簇 15%~50%，
   故本检查按常数簇判定，与 threshold 松紧无关。``PIECEWISE_STATE`` 中间区宽度
   临界点同为 0.3。

   **2026-12-05 重要限定（缺陷 DE）**：上表测的是「算子输出 → 直接 qcut」这一段，
   **不含下游平滑**。旧版据此写下全称断言「每一次合法调用都必然塌缩」，被本仓库
   自己的候选池否证：池里 6 处合法调用是 **4 塌缩 / 2 不塌缩**
   （``vwap_smart_gated_wma14`` 与 ``clv_rev_gated_chip60_wma16`` 都 n_days=1619
   全可用），分水岭是下游 ``WMA`` 窗口大小（14/16 不塌，3 与无平滑必塌）。

   机制：门控输出只有「常数」与「连续」两类取值，``qcut`` 只在连续段能切出边界，
   故组数 ≈ 10×激活率。一旦下游有跨时间平滑（``WMA``/``EMA``/``SMA``/``TS_*``），
   输出变成窗口内激活计数的加权平均，取值数随窗口变宽而增加，塌缩与否变成
   **数据相关**而不是结构必然。``CS_ZSCORE`` / ``RANK`` 这类**截面逐元素**单调变换
   仍然打不散常数簇（同值进、同值出），所以它们不算平滑。

   因此本检查只在**表达式里不存在任何跨时间平滑**时硬拦（那种情况下输出只会有
   「常数」和「连续」两段，塌缩是结构必然）；只要存在平滑就降级为告警，交给
   ``quantile_portfolio`` 的 ``collapse_ratio`` 实测裁决 —— 那条路径已前移到首次
   评估（``eval/service.py`` 的塌缩预筛，≤3 秒），不必靠静态猜测。
   **刻意不按窗口大小设阈值**：实测只有 6 个样本（W=3 塌、W=14/16 不塌），
   拟合出一个「W ≥ 9 才放行」之类的数只是把 6 个点记成规律（复核问 ㉓）。

2. **分段中间区**：``PIECEWISE_STATE(signal, state, low_q, high_q, ...)`` 的
   ``high_q - low_q`` 即中间常数区占比；> 0.3 时组数不足。
3. **稀疏字段填零**：``FILLNA(x, 0)`` 且 ``x`` 引用已知稀疏字段族
   （funda_/holder_/pred_/dt_/ff_/exp_/ds_/div_/mgn_）→ 零簇常数化风险。
4. **已知死路指纹**：复用 ``_prefilter`` 的信号根指纹，仅作提示
   （完整死路拦截在记忆层，这里给静态结构层面的预警）。

输出结构化字段（``risks`` + ``blocked``），不是自然语言说教段落——保持可机器消费。
``blocked=True`` 表示存在**必然导致 stage_one 失败**的结构（high 风险），
由 tool 层硬拦并回传可直接抄写的替代写法。
"""
from __future__ import annotations

import os

from typing import Any

# 稀疏字段前缀：这些列大量缺失，FILLNA(x,0) 会制造大零簇
_SPARSE_COL_PREFIXES = (
    "funda_", "holder_", "pred_", "dt_", "ff_", "exp_", "ds_", "div_", "mgn_",
)

# GATED_SIGNAL(signal, state, threshold, high_state, neutral)
_GATED_SIGNAL_IDX = 2
_GATED_SIGNAL_NEUTRAL_IDX = 4
# PIECEWISE_STATE(signal, state, low_q, high_q, low_sign, high_sign, mid_value)
_PIECEWISE_LOW_IDX, _PIECEWISE_HIGH_IDX = 2, 3
_PIECEWISE_MID_IDX = 6
# FILLNA(x, fill)
_FILLNA_SRC_IDX, _FILLNA_VAL_IDX = 0, 1

# 分箱安全边界（实测标定，见模块 docstring）：常数簇占比 / 中间区宽度上限。
# 超过即 < 8 组，stage_one 的 decile 门槛必失败。
_MAX_CONSTANT_CLUSTER = 0.30

# 逃生阀：置 0 时本预检只警告不硬拦（回退旧行为，供对照实验用）。
_BLOCK_ENV = "ALPHA_PRECHECK_BLOCK_COLLAPSE"

# 跨时间平滑算子（能把门控的常数簇摊成连续取值的唯一手段）。
# ``CS_*`` 一律不算：它们是截面逐元素的单调变换，常数簇同值进、同值出。
# 这里刻意取得宽（凡是沿时间维聚合的 ``TS_*`` 都算），因为方向性代价不对称：
# 多算一个平滑 → 只是少一次硬拦（后面有 collapse_ratio 实测兜底）；
# 少算一个 → 又把可用因子拦死（就是本缺陷要修的那一侧）。
_MIXING_PREFIXES = ("TS_",)
# 非 TS_ 的平滑算子（本仓库实际存在的三个；`DELAY` 不算——它只平移、不改取值集合）
_MIXING_OPS = frozenset({"WMA", "EMA", "SMA"})


def _is_time_mixing(op: str) -> bool:
    up = str(op or "").upper()
    return up in _MIXING_OPS or up.startswith(_MIXING_PREFIXES)


def _split_assign(line: str) -> tuple[str | None, str]:
    """拆 ``NAME = rhs``（只在首个 ``=`` 处，且左侧必须是纯标识符）。"""
    if "=" not in line:
        return None, line
    lhs, _, rest = line.partition("=")
    lhs = lhs.strip()
    if not lhs or not all(c.isalnum() or c in "_$" for c in lhs):
        return None, line
    return lhs.lstrip("$"), rest.strip()


def _gate_output_smoothing(expr: str) -> set[str]:
    """作用在**门控输出**上的跨时间平滑算子名集合。

    为什么需要它（缺陷 DE）：``_iter_call_nodes`` 逐行解析、只产出 call 节点，
    丢掉了父子关系与跨行变量引用，因此无法回答「这个门控的下游有没有被平滑」。

    做法（逐行近似数据流，不做完整 CFG）：
      1. 逐行拆 ``NAME = rhs`` 并解析 ``rhs``；
      2. **门控变量**：赋给含 ``GATED_SIGNAL``/``PIECEWISE_STATE`` 的行的名字；
         再按「引用了门控变量的行，其赋值目标也算门控变量」传递闭包 4 轮
         （覆盖 ``gated = ...`` → ``sm = WMA(gated, 14)`` → ``CS_ZSCORE(sm)``）；
      3. 只看**引用门控变量（或无赋值 = 最终输出）**的行，在其中挑跨时间平滑算子，
         并排除出现在门控**参数子树**内的（``GATED_SIGNAL($ret, RANK(WMA($volume,5)),
         .6)`` 平滑的是 state，不是输出）。

    这样同时排除两种「帮不上忙」的平滑：门控参数内部的、以及喂给门控的上游变量
    （如 ``vshr = DIVIDE(TS_MEAN(...), TS_MEAN(...))`` 再接 ``RANK(vshr)`` 当 state）。

    局限（**明确承认**）：变量名级别的近似，不追踪同一变量被多路复用的情况
    （``x`` 既喂 state 又参与最终输出）。那种情形会算成「有平滑」→ 降级为告警，
    由 ``collapse_ratio`` 实测兜底，方向是安全的。
    """
    from alphaagent.dsl.core.ast import parse_ast

    parsed: list[tuple[str | None, Any]] = []
    for raw in str(expr or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        name, rhs = _split_assign(s)
        root = parse_ast(rhs)
        if root is not None:
            parsed.append((name, root))
    if not parsed:
        return set()

    gates = ("GATED_SIGNAL", "PIECEWISE_STATE")
    gated_vars: set[str] = set()
    for name, root in parsed:
        if name and any(c.op.upper() in gates for c in root.walk_calls()):
            gated_vars.add(name)
    for _ in range(4):  # 传递闭包：gated → sm → sm2 ...
        for name, root in parsed:
            if not name or name in gated_vars:
                continue
            if any(n.type == "var" and str(n.value).lstrip("$") in gated_vars
                   for n in root.walk()):
                gated_vars.add(name)

    found: set[str] = set()
    for name, root in parsed:
        # 只看「门控输出所在的行」或「最终输出行」
        refs_gated = name is None or name in gated_vars or any(
            n.type == "var" and str(n.value).lstrip("$") in gated_vars
            for n in root.walk()
        )
        if not refs_gated:
            continue
        inside: set[int] = set()
        for call in root.walk_calls():
            if call.op.upper() not in gates:
                continue
            for arg in call.args:
                for node in arg.walk():
                    inside.add(id(node))
        for call in root.walk_calls():
            if id(call) in inside:
                continue
            if _is_time_mixing(call.op):
                found.add(call.op.upper())
    return found


def _block_enabled() -> bool:
    return str(os.environ.get(_BLOCK_ENV, "1")).strip().lower() not in ("0", "false", "no")


def _is_finite_constant(node: Any) -> bool:
    """节点是否"有限常数"（num 字面量）。None（未传参）按默认常数处理 → True。"""
    if node is None:
        return True
    if getattr(node, "type", None) != "num":
        return False
    val = _as_float(node)
    if val is None:
        return False
    import math as _math

    return _math.isfinite(val)


def _as_float(node: Any) -> float | None:
    if node is None or getattr(node, "type", None) != "num":
        return None
    try:
        return float(getattr(node, "value", ""))
    except (TypeError, ValueError):
        return None


def _col_ref_name(node: Any) -> str | None:
    """AST 节点是变量引用（$col 或赋值中间变量）时返回列名（去掉 $）。"""
    if node is None:
        return None
    if getattr(node, "type", None) == "var":
        return str(getattr(node, "value", "")).lstrip("$")
    return None


def _iter_call_nodes(expr: str):
    """逐行解析 DSL（含中间赋值行），产出全部 call 节点。

    ``dsl.core.ast.parse_ast`` 对多行表达式只返回**最终行**的 AST，中间变量赋值的
    GATED_SIGNAL / PIECEWISE_STATE 等会被漏掉；故这里对每一行单独解析并收集。
    """
    from alphaagent.dsl.core.ast import parse_ast

    for line in str(expr).splitlines():
        line = line.strip()
        if not line:
            continue
        ast = parse_ast(line)
        if ast is not None:
            yield from ast.walk_calls()


def precheck_expression(expr: str) -> dict[str, Any]:
    """对 DSL 表达式做静态结构风险预检。返回 ``{"ok": True, "result": {...}}``。"""
    from alphaagent.dsl.core.ast import parse_ast

    risks: list[dict[str, Any]] = []
    call_nodes = list(_iter_call_nodes(expr)) if expr else []
    # 门控输出下游有没有跨时间平滑：决定「塌缩」是结构必然还是数据相关（缺陷 DE）。
    smoothing = _gate_output_smoothing(expr) if expr else set()
    smooth_txt = "、".join(sorted(smoothing)) if smoothing else "无"
    if not call_nodes and not expr.strip():
        return {
            "ok": True,
            "result": {
                "risks": [{"kind": "parse_failed", "risk": "unknown",
                           "hint": "表达式为空或无法解析为 AST，结构预检跳过"}],
                "risk_count": 1,
                "max_risk": "unknown",
                "summary": "结构预检跳过：表达式为空。",
            },
        }

    for call in call_nodes:
        op = call.op.upper()
        args = call.args

        # 1) 门控常数簇（判定依据是常数簇占比，与 threshold 松紧无关）
        if op == "GATED_SIGNAL":
            neutral_node = args[_GATED_SIGNAL_NEUTRAL_IDX] if len(args) > _GATED_SIGNAL_NEUTRAL_IDX else None
            if _is_finite_constant(neutral_node):
                thr = _as_float(args[_GATED_SIGNAL_IDX]) if len(args) > _GATED_SIGNAL_IDX else None
                # 常数簇占比 = 未激活比例（threshold 已知时用精确值，否则按合法区间估）
                const_share = (1.0 - thr) if (thr is not None and 0.0 <= thr <= 1.0) else None
                share_txt = f"{const_share:.0%}" if const_share is not None else "15%~50%（合法 threshold 区间）"
                risks.append({
                    "kind": "gate_collapse",
                    "op": "GATED_SIGNAL",
                    "threshold": thr,
                    "neutral": _as_float(neutral_node) if neutral_node is not None else 0.0,
                    "constant_cluster_share": round(const_share, 3) if const_share is not None else None,
                    "downstream_smoothing": sorted(smoothing),
                    "risk": "medium" if smoothing else "high",
                    "blocked": not smoothing,
                    "hint": (
                        f"GATED_SIGNAL 把未激活端压成同一个常数，常数簇约 {share_txt}。"
                        f"**门控输出直接分箱时**组数 ≈ 10×激活率，实测 0.5/0.6/0.8/0.85 → 6/5/3/2 组，"
                        f"stage_one 要求 ≥ 8 组。"
                        + (
                            f"下游检测到跨时间平滑（{smooth_txt}），会把激活计数的加权平均摊成"
                            "多档取值，塌缩与否变成数据相关而不是结构必然 —— "
                            "**不再硬拦**，交给首次评估的 collapse_ratio 实测（≤3 秒）裁决。"
                            "若实测 decile_collapse_ratio > 0.30 再改写法。"
                            if smoothing else
                            "表达式里没有任何跨时间平滑（WMA/EMA/SMA/TS_*），只有「常数」和"
                            "「连续」两段取值，等频分箱必然切不满 10 组 —— 这是结构必然，不是概率。"
                            "请改用 SOFT_GATE(signal, state, strength=0.5) 做连续加权，"
                            "或 CS_GROUP_RANK(signal, CS_BUCKET(state, 5)) 做组内排名。"
                        )
                        + " 注意 CS_ZSCORE/RANK 是截面逐元素单调变换，无法打散常数簇。"
                    ),
                })

        # 2) 分段中间区宽度（中间区全置 mid_value → 常数簇）
        elif op == "PIECEWISE_STATE" and len(args) > _PIECEWISE_HIGH_IDX:
            lo = _as_float(args[_PIECEWISE_LOW_IDX])
            hi = _as_float(args[_PIECEWISE_HIGH_IDX])
            if lo is not None and hi is not None and 0.0 <= lo < hi <= 1.0:
                mid = hi - lo
                mid_node = args[_PIECEWISE_MID_IDX] if len(args) > _PIECEWISE_MID_IDX else None
                const_mid = _is_finite_constant(mid_node)
                # 容差防浮点误差（如 0.65-0.35=0.30000000000000004 恰好等于临界值仍算 OK）
                if mid > _MAX_CONSTANT_CLUSTER + 1e-6 and const_mid:
                    risks.append({
                        "kind": "piecewise_middle_band",
                        "op": "PIECEWISE_STATE",
                        "low_q": lo,
                        "high_q": hi,
                        "middle_band": round(mid, 3),
                        "downstream_smoothing": sorted(smoothing),
                        "risk": "medium" if smoothing else "high",
                        "blocked": not smoothing,
                        "hint": (
                            f"PIECEWISE_STATE 中间区 {mid:.0%}（low_q={lo}, high_q={hi}）被置为同一常数，"
                            f"常数簇 > 30% → 门控输出直接分箱时组数不足 8（实测 0.4/0.6/0.7 → 7/5/4 组）。"
                            + (
                                f"下游检测到跨时间平滑（{smooth_txt}），塌缩与否变成数据相关，"
                                "**不再硬拦**，交给首次评估的 collapse_ratio 实测裁决。"
                                if smoothing else
                                "表达式里没有任何跨时间平滑，中间常数区会原样进入分箱，"
                                "必然切不满 10 组。建议收窄中间区到 0.3 以内，"
                                "或改用 SOFT_GATE 做连续状态倾斜。"
                            )
                        ),
                    })
                elif mid > 0.0 and const_mid and mid > _MAX_CONSTANT_CLUSTER * 0.8:
                    risks.append({
                        "kind": "piecewise_middle_band",
                        "op": "PIECEWISE_STATE",
                        "low_q": lo,
                        "high_q": hi,
                        "middle_band": round(mid, 3),
                        "risk": "medium",
                        "blocked": False,
                        "hint": (
                            f"PIECEWISE_STATE 中间区 {mid:.0%} 置常数，已逼近 30% 临界点"
                            "（越过即分箱组数 < 8）。建议收窄或用 SOFT_GATE。"
                        ),
                    })

        # 3) 稀疏字段填零
        elif op == "FILLNA" and len(args) > _FILLNA_VAL_IDX:
            val = _as_float(args[_FILLNA_VAL_IDX])
            col = _col_ref_name(args[_FILLNA_SRC_IDX] if args else None)
            sparse = bool(col and col.startswith(_SPARSE_COL_PREFIXES))
            if val == 0.0 and sparse:
                risks.append({
                    "kind": "sparse_fillna_zero",
                    "op": "FILLNA",
                    "column": col,
                    "fill": 0.0,
                    "risk": "medium",
                    "hint": (
                        f"FILLNA({col}, 0) 在稀疏字段上填零 → 大零簇被截面排序拉到同一极端，"
                        "加剧坍缩。建议用 FILLNA_CS_MEDIAN 或先做截面残差。"
                    ),
                })

    risk_count = len(risks)
    max_risk = max((r["risk"] for r in risks), default="low")
    # blocked：存在必然导致 stage_one 失败的塌缩结构（high）且逃生阀未关闭。
    hard = [r for r in risks if r.get("blocked")]
    blocked = bool(hard) and _block_enabled()
    if risk_count == 0:
        summary = "结构预检通过：未发现已知坍缩/零簇风险结构。"
    else:
        bad = [r["kind"] for r in risks if r["risk"] == "high"]
        summary = (
            f"结构预检发现 {risk_count} 项风险（最高 {max_risk}）："
            + ("，".join(bad) if bad else "均为中低风险，提交前可考虑消融验证。")
        )
        if blocked:
            summary = "⛔ " + summary + "（塌缩结构将导致 stage_one 必失败，表达式已被拦截）"
    return {
        "ok": True,
        "result": {
            "risks": risks,
            "risk_count": risk_count,
            "max_risk": max_risk,
            "blocked": blocked,
            "summary": summary,
        },
    }
