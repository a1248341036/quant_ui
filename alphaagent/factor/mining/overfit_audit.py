"""样本外过拟合审计的**状态词表**与**口径**（缺陷 PH / §70.298）。

修前 `run_summary.json` 的 `overfit_audit` 段有三个独立问题，全部来自"没有状态词"：

1. `"status": "partial"` 是**硬编码字面量**（`agentscope_run.py`），真语料 174/174
   份 run_summary 全是同一个值 ⇒ 这个字段读不出任何信息，也从不说明"本轮一条都
   没审到"。`"note"` 同样是固定句，段里没有任何覆盖数字。
2. `overfit_suspected` 是布尔量，而它由 `matched_candidates` 是否非空决定能不能算。
   真语料 174 个 run 里 **68 个（39.1%）`matched_candidates` 为空**，它们全部印
   `overfit_suspected=False`——其中 **59 个**验证窗一次都没评过（结构性不可能审计）、
   **6 个**有验证覆盖但表达式指纹没配上对、**3 个**两侧都没评过。
   把"没审到"读成"没嫌疑"，方向正好是最乐观的那一侧（纪律 403：缺省值不许往坏侧
   落，但也不许往**好**侧落）。
3. 段里没有任何分母：`matched_candidates` 的长度孤零零地挂着，读者无法区分
   "审了 0 个 / 共 3 个"与"审了 3 个 / 共 3 个"。真语料 `matched/unique_train_evaluated`
   中位只有 **1.23%**（p25 0.31% / max 11.8%），审计覆盖率本来就极低，而盘上看不出来。

本模块只回答三个问题，且每个答案都自带出处：

* **这次审计到底有没有审到东西**（`status`，五值可枚举）；
* **有没有嫌疑**（`overfit_suspected` 三态：`True` / `False` / `None`＝未审到）；
* **审到了多少**（`n_audited` / `n_train_evaluated` / `n_val_evaluated` /
  `coverage_pct` + `coverage_basis`）。

判据本身一个字没改：仍然要求同一条表达式在训练窗与验证窗各评过一次，仍然用
`min_train_abs_ic` / `min_val_abs_ic` 两条门槛判"衰减"与"符号翻转"。改的是**表达方式**
——把 `bool(train_ic and abs(train_ic) >= thr and (not val_ic or ...))` 里那几个
falsy 陷阱（`0` / `None` / `NaN` 全被 `and`/`not` 吞掉）换成显式有限性检查（纪律 377）。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# ── 状态词表（可枚举＝可聚合，纪律 404）─────────────────────────────────────────
#: 至少有一对 train/val 读数配对成功，`overfit_suspected` 是有据的布尔量。
STATUS_AUDITED = "audited"
#: 验证窗一次都没评过（`unique_val_evaluated == 0`）——审计结构上不可能跑。
STATUS_NO_VAL_COVERAGE = "no_val_coverage"
#: 两侧都评过，但表达式指纹没有交集（模型在 val 上调的是另一个表达式文本）。
STATUS_NO_TRAIN_VAL_OVERLAP = "no_train_val_overlap"
#: 指纹配上了，但 IC 不可用（`None` / `NaN` / `inf`），无从算衰减。
STATUS_IC_UNMEASURED = "ic_unmeasured"
#: 训练窗与验证窗都没评过（`unique_train_evaluated == 0`）。
STATUS_NO_EVAL = "no_eval"

OVERFIT_STATUSES: tuple[str, ...] = (
    STATUS_AUDITED,
    STATUS_NO_VAL_COVERAGE,
    STATUS_NO_TRAIN_VAL_OVERLAP,
    STATUS_IC_UNMEASURED,
    STATUS_NO_EVAL,
)

#: `status` 的出处：写侧自己落盘 / 读侧从计数器反推（存量记录没有 `status`）。
STATUS_SOURCE_WRITTEN = "run_summary"
STATUS_SOURCE_DERIVED = "derived_from_counts"

#: `overfit_suspected` 的执法线（随读数落盘，纪律 288/410）。
VERDICT_CRITERION = "train_ic_ge_min_train_abs_ic_and_val_decay_or_sign_flip"
#: 覆盖率的母体：分母是**去重训练表达式数**，分子是**配对成功的表达式数**。
COVERAGE_BASIS = "audited_pairs_per_unique_train_expression"
COVERAGE_DIGITS = 2

#: `ic_retention = val_ic / train_ic` 的分母下限：`|train_ic|` 小于这个数时，
#: 比值放大的是浮点噪声而不是衰减（`1e-9` 的 IC 会印出 `50000000.0`，读数无意义）。
#: 真语料 618 条配对里 `|train_ic|` 最小值远大于它（配对的前置条件是
#: `|train_ic| >= min_train_abs_ic = 0.02`）⇒ 对存量读数是**无操作**；
#: 越界的行落 ``ic_retention=None``，不是 0、也不是天文数字（纪律 379）。
RETENTION_MIN_ABS_TRAIN_IC = 1e-6

#: `selection_bias_warning` 的实际判据（它只数 val 试了几次，不测偏差，纪律 406）。
SELECTION_BIAS_BASIS = "n_val_attempts_gt_1"

NOTE_AUDITED = "本轮在 train/val 同表达式上做了衰减与符号审计；锁定测试集仍需独立盲测。"
NOTE_NOT_AUDITED = "本轮没有任何 train/val 同表达式配对读数，过拟合嫌疑**未测到**（不是「无嫌疑」）。"


def finite_float(value: Any) -> float | None:
    """``bool``/``None``/``NaN``/``inf``/不可解析一次归位成 ``None``（``0.0`` 如实返回）。"""
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def count_of(value: Any) -> int | None:
    """**计数量**的读法：非负整数（含 ``3.0`` 这种整值浮点）如实返回，其余 ``None``。

    与 :func:`finite_float` 的差别只有一个：计数量落盘时不许带小数点（``3.0`` 会被下游
    当测量值排版），非整值/负数/``bool``/``NaN`` 一律 ``None``——`0` 仍是合法计数。
    """
    num = finite_float(value)
    if num is None or num < 0 or not float(num).is_integer():
        return None
    return int(num)


def audit_row(
    *,
    expression_sha256: str,
    train_ic: Any,
    val_ic: Any,
    train_thr: float,
    val_thr: float,
) -> dict[str, Any] | None:
    """单条 train/val 配对读数；任一侧 IC 不可用 ⇒ ``None``（交给调用方计入缺测）。

    判据与修前逐位等价（只把 falsy 陷阱换成显式子句）：

    * 训练侧要"确实有信号"：``train_ic != 0`` 且 ``|train_ic| >= train_thr``；
    * 验证侧只要有**衰减**（``val_ic == 0`` 或 ``|val_ic| < val_thr``）**或**符号翻转之一。
    """
    tr = finite_float(train_ic)
    va = finite_float(val_ic)
    if tr is None or va is None:
        return None
    decay = va == 0.0 or abs(va) < val_thr
    flip = (tr > 0) != (va > 0)
    suspected = bool(tr != 0.0 and abs(tr) >= train_thr and (decay or flip))
    retention = None
    if math.isfinite(tr) and abs(tr) >= RETENTION_MIN_ABS_TRAIN_IC:
        ratio = va / tr
        retention = round(ratio, 6) if math.isfinite(ratio) else None
    return {
        "expression_sha256": expression_sha256,
        "train_ic": tr,
        "val_ic": va,
        "ic_gap": round(tr - va, 8),
        "ic_retention": retention,
        "sign_match": tr == 0.0 or va == 0.0 or (tr > 0) == (va > 0),
        "overfit_suspected": suspected,
    }


def resolve_status(
    *,
    n_matched: Any,
    n_overlap: Any = None,
    n_train: Any = None,
    n_val: Any = None,
) -> str:
    """按母体读数定状态；**顺序有意义**（先问"能不能审"，再问"审到没有"）。

    ``n_overlap`` 只在写侧已知（两侧表达式指纹交集）；存量记录没有这个数，
    读侧传 ``None`` 时会落到"有覆盖却没配上对"这个最保守的桶。
    """
    train_n = finite_float(n_train)
    val_n = finite_float(n_val)
    matched_n = finite_float(n_matched)
    overlap_n = finite_float(n_overlap)
    if matched_n is not None and matched_n > 0:
        return STATUS_AUDITED
    if val_n is not None and val_n <= 0:
        return STATUS_NO_VAL_COVERAGE
    if train_n is not None and train_n <= 0:
        return STATUS_NO_EVAL
    if overlap_n is not None:
        # 写侧：指纹配上了却没算出读数 ⇒ IC 缺测；没配上 ⇒ 指纹不交集。
        return STATUS_IC_UNMEASURED if overlap_n > 0 else STATUS_NO_TRAIN_VAL_OVERLAP
    return STATUS_IC_UNMEASURED


def resolve_verdict(
    *,
    status: str,
    rows: Sequence[Mapping[str, Any]] | None = None,
    declared: Any = None,
) -> bool | None:
    """三态判决：只有 `audited` 才给布尔量，其余一律 ``None``（未测到）。"""
    if status != STATUS_AUDITED:
        return None
    if isinstance(declared, bool):
        return declared
    if rows:
        return any(bool(r.get("overfit_suspected")) for r in rows)
    return None


def coverage_pct(n_audited: Any, n_train: Any, *, digits: int = COVERAGE_DIGITS) -> float | None:
    """审计覆盖率（百分比）：分母缺测/为 0 ⇒ ``None``；分子真为 0 ⇒ ``0.0``。"""
    num = finite_float(n_audited)
    den = finite_float(n_train)
    if num is None or den is None or den <= 0:
        return None
    return round(num / den * 100.0, digits)


def read_audit(
    block: Mapping[str, Any] | None,
    *,
    n_train: Any = None,
    n_val: Any = None,
) -> dict[str, Any]:
    """读侧唯一实现：把任意年代的 `overfit_audit` 段归一成同一组键。

    存量 174 份 run_summary 写的是硬编码 `"status": "partial"`（不在词表里）⇒
    `status_source = derived_from_counts`，状态与判决**当场反推**，
    于是「没审到」不再冒充「无嫌疑」（不需要回填共享语料）。
    """
    oa = block if isinstance(block, Mapping) else {}
    rows = oa.get("matched_candidates")
    rows_list = list(rows) if isinstance(rows, list) else []
    declared_status = oa.get("status")
    if isinstance(declared_status, str) and declared_status in OVERFIT_STATUSES:
        status = declared_status
        source = STATUS_SOURCE_WRITTEN
    else:
        status = resolve_status(
            n_matched=len(rows_list),
            n_overlap=None,
            n_train=n_train,
            n_val=n_val,
        )
        source = STATUS_SOURCE_DERIVED
    verdict = resolve_verdict(status=status, rows=rows_list, declared=oa.get("overfit_suspected"))
    n_audited = len(rows_list)
    return {
        "status": status,
        "status_source": source,
        "overfit_suspected": verdict,
        "n_audited": n_audited,
        "n_train_evaluated": count_of(n_train),
        "n_val_evaluated": count_of(n_val),
        "coverage_pct": coverage_pct(n_audited, n_train),
        "coverage_basis": COVERAGE_BASIS,
        "verdict_criterion": VERDICT_CRITERION,
    }


def audit_block(
    *,
    rows: Sequence[Mapping[str, Any]],
    n_overlap: Any,
    n_train: Any,
    n_val: Any,
    n_unmeasured: int,
    n_val_attempts: Any,
    train_thr: float,
    val_thr: float,
) -> dict[str, Any]:
    """写侧唯一实现：把一次 run 的审计读数装成落盘段（键形状恒定）。"""
    rows_list = list(rows)
    status = resolve_status(n_matched=len(rows_list), n_overlap=n_overlap, n_train=n_train, n_val=n_val)
    verdict = resolve_verdict(status=status, rows=rows_list)
    val_attempts = finite_float(n_val_attempts)
    return {
        "status": status,
        "status_criterion": "n_audited_then_val_coverage_then_train_coverage",
        "note": NOTE_AUDITED if status == STATUS_AUDITED else NOTE_NOT_AUDITED,
        "verdict_criterion": VERDICT_CRITERION,
        "overfit_suspected": verdict,
        "n_audited": len(rows_list),
        "n_train_evaluated": count_of(n_train),
        "n_val_evaluated": count_of(n_val),
        "n_train_val_overlap": count_of(n_overlap),
        "n_ic_unmeasured": max(0, int(n_unmeasured)),
        "coverage_pct": coverage_pct(len(rows_list), n_train),
        "coverage_basis": COVERAGE_BASIS,
        "thresholds": {
            "min_train_abs_ic": train_thr,
            "min_val_abs_ic": val_thr,
        },
        # 名字仍然叫 warning，但它只数「val 试了几次 > 1」，不是偏差测量（纪律 406）。
        "selection_bias_warning": bool(val_attempts is not None and val_attempts > 1),
        "selection_bias_n_val_attempts": count_of(val_attempts),
        "selection_bias_basis": SELECTION_BIAS_BASIS,
        "matched_candidates": rows_list,
    }
