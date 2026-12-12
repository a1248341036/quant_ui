"""「训练窗上评过多少个不同表达式」的唯一实现（缺陷 PD / §70.294）。

同一个名字在这个仓里有两份实现，两边读数长期不一致：

* 写相：`run_summary.json::candidate_funnel.unique_train_evaluated`
  （`agentscope_run.py` 运行期自己数工具结果行）；
* 离线重算：`scorecard.json::funnel.unique_train_evaluated`
  （`run_metrics.py` 读 JSONL 轨迹重数，优先它自己那份 `unique_train_exprs_count`）。

真实语料 171/174 个配对 run 上两者不等（最大 `01a8013ff978` **335 vs 229**、
`8c58c6840a94` 1514 vs 1095），而消费侧（`mcp_server/tools.py`、
`scripts/overnight_rotation_mine.py`、`scripts/patrol_report_mode.py`、
`scripts/run_ablation_study.py` 读 summary 那份；`scripts/bench.py`、
`scripts/finalize_run.py` 读 scorecard 那份）把它们当**同一个量**。

根因不在去重方式，在**母体**：一次 `evaluate_factor` / `eval_on_train_set` 调用，
只有在真的进了评估引擎时才算「评过」。被记忆新意、预审、参数契约、交互契约拦掉的调用
不产生任何评估读数——真实语料里这类行 **16,258 / 16,258 全为 `ok: False` + `error`**
（`memory_blocked_duplicate` 9,051、`prediction_invalid` 1,076、`profile_not_allowed`
435 …），且**整行没有 `split`**（引擎没返回，split 无从得知）。把它们算进「评过」，
等于把「被拦住的尝试」当成「测过的样本」，而且放大方向正好是让产出率 / 过线率
更好看的那一侧。

两条写侧各自的错法（都不是笔误，是判据不同）：
* 离线那份只按**工具名**归口（`run_metrics.py` 的 `name in ("evaluate_factor",
  "eval_on_train_set")`），⇒ 拦住的行全进分母；
* 写相那份只按**工具名 + split** 归口（`eval_on_train_set` 不看 split、
  `evaluate_factor` 看 split），⇒ 被拦住的 `eval_on_train_set`（真实语料 2,764 行）
  照样进分母，而被拦住的 `evaluate_factor` 不进——**同一件事两个答案取决于工具名**。

本模块只回答一个问题：给定一条工具结果行，它是不是一次**真的**训练窗（或验证窗）
评估。计数判据名 `EVAL_CRITERION` 随读数一起落盘，读表的人不必猜。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

# 三个评估工具是「这一次调用有没有产生评估读数」的候选集。
EVAL_TOOL_NAMES: tuple[str, ...] = (
    "evaluate_factor",
    "eval_on_train_set",
    "eval_on_val_set",
)
TRAIN_TOOL_NAMES: tuple[str, ...] = ("eval_on_train_set",)
VAL_TOOL_NAMES: tuple[str, ...] = ("eval_on_val_set",)
TRAIN_SPLIT = "train"
VAL_SPLIT = "val"
# 计数判据名（随读数落盘，纪律 288/410）：只有真的跑过引擎的调用才计入「评过」。
EVAL_CRITERION = "engine_ok"

# `evaluate_factor` 的缺省 profile 是训练海选（`train_screen`）；被拦住的行没有 split，
# 只能按工具语义归到训练侧。这条归口写在这里，别处不许再猜一次。
DEFAULT_SIDE = TRAIN_SPLIT


def result_of(row: Mapping[str, Any]) -> dict[str, Any]:
    """工具结果行里的 `result` 字典（缺失/坏形状一律当空 dict）。"""
    if not isinstance(row, Mapping):
        return {}
    res = row.get("result")
    return res if isinstance(res, dict) else {}


def evaluation_ran(row: Mapping[str, Any]) -> bool:
    """这一次调用是否真的进了评估引擎。

    `ok` 有两处落点：工具层写在 `result["ok"]`（绝大多数行），少数行同时写到行级
    `ok`。两处都是 `True` 才算跑过——`None`（键不在）不是 `False`，但同样不是证据。
    """
    if not isinstance(row, Mapping):
        return False
    if row.get("ok") is True:
        return True
    return result_of(row).get("ok") is True


def split_of(row: Mapping[str, Any]) -> str | None:
    """`split` 的读法：先看 `result["split"]`（引擎产出），再看行级 `split`（写侧摊平）。"""
    res = result_of(row)
    sp = res.get("split")
    if not (isinstance(sp, str) and sp.strip()) and isinstance(row, Mapping):
        sp = row.get("split")
    if isinstance(sp, str) and sp.strip():
        return sp.strip()
    return None


def row_expression_hash(row: Mapping[str, Any]) -> str | None:
    """行上的表达式指纹：行级 `expression_sha256` → `arguments_raw.multi_line_expr` → `expression`。"""
    if not isinstance(row, Mapping):
        return None
    h = row.get("expression_sha256")
    if isinstance(h, str) and h.strip():
        return h.strip()
    expr = ""
    args_raw = row.get("arguments_raw")
    if isinstance(args_raw, str):
        try:
            args_obj = json.loads(args_raw)
        except Exception:
            args_obj = None
        if isinstance(args_obj, Mapping):
            expr = str(args_obj.get("multi_line_expr") or "")
    elif isinstance(args_raw, Mapping):
        expr = str(args_raw.get("multi_line_expr") or "")
    if not expr:
        expr = str(row.get("expression") or "")
    if not expr.strip():
        return None
    from alphaagent.factor.mining.infra.audit import canonical_hash

    return canonical_hash(expr)


def _side(row: Mapping[str, Any]) -> str:
    """这条评估调用属于哪一侧：能读到 split 就按 split，读不到按工具语义。"""
    sp = split_of(row)
    if sp == VAL_SPLIT:
        return VAL_SPLIT
    if sp == TRAIN_SPLIT:
        return TRAIN_SPLIT
    if row.get("name") in VAL_TOOL_NAMES:
        return VAL_SPLIT
    return DEFAULT_SIDE


def is_train_eval(row: Mapping[str, Any]) -> bool:
    """真的在训练窗上评过（跑过引擎 + 训练侧）。"""
    if not isinstance(row, Mapping) or not evaluation_ran(row):
        return False
    name = row.get("name")
    if name in EVAL_TOOL_NAMES:
        return _side(row) == TRAIN_SPLIT
    return False


def is_val_eval(row: Mapping[str, Any]) -> bool:
    """真的在验证窗上评过（跑过引擎 + 验证侧）。"""
    if not isinstance(row, Mapping) or not evaluation_ran(row):
        return False
    name = row.get("name")
    if name in EVAL_TOOL_NAMES:
        return _side(row) == VAL_SPLIT
    return False


def is_eval_attempt(row: Mapping[str, Any]) -> bool:
    """是不是一次评估调用（不管跑没跑起来）。"""
    return isinstance(row, Mapping) and row.get("name") in EVAL_TOOL_NAMES


def eval_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """按指纹去重的评估计数：跑过的分两侧，被拦住的分两侧。

    返回四个计数 + 判据名。分母侧的两个数（`*_evaluated`）就是
    `unique_train_evaluated` / `unique_val_evaluated` 的唯一来源；
    `*_blocked` 是「调用过但没跑起来」的不同表达式数——两者相加才是「尝试过多少」，
    只报其中一个会被读成另一件事（纪律 379 的计数版）。
    """
    train_ok: set[str] = set()
    val_ok: set[str] = set()
    train_blocked: set[str] = set()
    val_blocked: set[str] = set()
    for row in rows:
        if not is_eval_attempt(row):
            continue
        h = row_expression_hash(row)
        if h is None:
            continue
        if evaluation_ran(row):
            (train_ok if is_train_eval(row) else val_ok).add(h)
        else:
            (val_blocked if _side(row) == VAL_SPLIT else train_blocked).add(h)
    return {
        "train_evaluated": len(train_ok),
        "val_evaluated": len(val_ok),
        # 同一表达式先被拦住、后来跑起来时只算「评过」，不许两边都记（否则
        # 「尝试过多少」= 评过 + 被拦住 会重复计数）。
        "train_blocked": len(train_blocked - train_ok),
        "val_blocked": len(val_blocked - val_ok),
        "criterion": EVAL_CRITERION,
    }
