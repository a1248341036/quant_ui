"""「折数」的唯一读数实现（有效折 vs 切出折，缺陷 LE / docs §70.202 的读侧版）。

**为什么单开一个模块**：同一个数今天有三处消费点——训练脚本产出的判定
（`alphaagent/factor/stacking/model.py::count_effective_folds`）、准入门控的事后反推
（`scripts/admit_ml_runs.py::_folds` 一族）、页面 headline 的展示
（`backend/stacking_service.get_training` → `format.js` → `MlPanel.vue`）。
三处过去各写一遍「取哪个键、算不算退化折」，页面那处更是**根本没参与**：
它直接印 `report["folds"]`，而那个是**切出来的折数**，含不出任何 OOS 预测的退化折
（缺陷 OO / docs §70.279）。判据只能有一份。

**三态语义**（纪律 301/307 家族）：

- `int`：读得出 ⇒ 这个折数有据；
- `None`：**数不出来**（缺键、布尔、非整数、条目缺席、条目数与 `folds` 对不上）
  ⇒ 未知，**不是** 0，也**不许**回落成切出折数当有效折数用。

`effective` 与 `generated` 是两个不同的量，因此**分开下发**：`effective=None` +
`generated=2` 说的是「切了 2 折、有效折数没测到」，与「2 折全部有效」不是一句话。
`count_for_threshold` 是**门槛口径**（有效优先、实在没有才退回切出折数，并由
`source` 标出来），只给准入门控这类「必须有个数才能与阈值比较」的读者用。

模块刻意保持零依赖（不 import numpy/pandas）并放在 `alphaagent/core/`：`alphaagent.core`
包的 `__init__` 只拉 `paths`/`types`，所以它能被 FastAPI 服务热路径顶层引用；放进
`alphaagent.factor.stacking/` 会连带把该包的 `__init__`（dataset → numba/pandas）拖进来。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

__all__ = [
    "FOLD_SOURCE_TOKENS",
    "fold_counts_from_lists",
    "fold_counts_of_report",
    "fold_entry_ok",
    "fold_report_lists",
]


FOLD_SOURCE_TOKENS = ("effective", "derived", "generated", "none")
"""`source` 的取值域。

- `effective`：训练时数出来并落盘的 `folds_effective`（新 run 有）；
- `derived`：从盘上的逐折条目事后反推（判据同源，只是晚数一遍）；
- `generated`：只有切出折数 `folds`，**有效折数未知**；
- `none`：连切出折数都读不出。
"""


def fold_entry_ok(entries: Sequence[Any]) -> tuple[bool, int, int]:
    """一个折序位上的判据：返回 ``(是否有效, 最好那一天的 n_days, 最大 n_train)``。

    有效 = 至少一个条目 ``not skipped and n_oos > 0``。这里是**唯一一处**折有效性判据：
    训练侧（`model.count_effective_folds`）、准入门控（`admit_ml_runs`）与页面
    （`stacking_service`）三处都走它，免得「训练时数一遍、事后反推又数一遍、页面再猜一遍」。
    条目缺席、全 `skipped`、`n_oos` 为 0 或读不出，都不算有效。
    """
    any_ok = False
    best_days = 0
    max_n_train = 0
    for e in entries:
        if not isinstance(e, dict):
            continue
        try:
            max_n_train = max(max_n_train, int(e.get("n_train") or 0))
        except (TypeError, ValueError):
            pass
        if e.get("skipped"):
            continue
        try:
            n_oos = int(e.get("n_oos") or 0)
        except (TypeError, ValueError):
            continue
        if n_oos <= 0:
            continue
        any_ok = True
        try:
            best_days = max(best_days, int(e.get("n_days") or 0))
        except (TypeError, ValueError):
            pass
    return any_ok, best_days, max_n_train


def fold_counts_from_lists(report_lists: Iterable[Sequence[dict]]) -> dict | None:
    """从「每折一条」的报告列表集合数有效折；一份列表都没有 ⇒ ``None``（不猜 0）。

    同一折序位「任一列表任一条有产出即有效」——分频/分模型的折是同一份 `folds`。
    返回 ``{"generated", "effective", "degenerate", "n_lists"}``，`degenerate` 是
    1 基的无效折序位。
    """
    lists = [list(lst) for lst in report_lists if lst is not None and len(lst)]
    if not lists:
        return None
    n = max(len(lst) for lst in lists)
    degenerate: list[int] = []
    effective = 0
    for i in range(n):
        entries = [lst[i] for lst in lists if i < len(lst)]
        ok, _days, _ntrain = fold_entry_ok(entries)
        if ok:
            effective += 1
        else:
            degenerate.append(i + 1)
    return {
        "generated": n,
        "effective": effective,
        "degenerate": degenerate,
        "n_lists": len(lists),
    }


def fold_report_lists(rep: Any) -> list[list[dict]]:
    """把 `report["fold_metrics"]` 摊平成「每折一条」的报告列表集合。

    历史形状有两种：整模型 `{"ridge": [...], "lgbm": [...]}`，以及分频模式
    `per_frequency[组]["fold_metrics"]`。两种都收。

    **只认 `fold_metrics` 这个键下的列表**（不认整份 report 里任何长得像折条目的
    list）：`fold_diag` 的 `degenerate` / `thin` 明细也带 `oos_start`，混进来会把
    有效折数压低。另外带 `reason` 键的条目是诊断明细，一律排除。
    """
    out: list[list[dict]] = []
    seen: set[int] = set()
    if not isinstance(rep, dict):
        return out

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
                # 同一条列表会被 `_add`（外层先摊平）与 `_walk_fm`（再逐层下钻）各见到一次，
                # 按**原列表对象**身份去重（`rows` 每次是新列表，不能用它的 id）：否则
                # `n_lists` 恒为真实列表数的两倍，而它是「反推在几个列表上做的」这一读数。
                key = id(node)
                if key not in seen:
                    seen.add(key)
                    out.append(rows)

    def _walk_fm(node: Any) -> None:
        """`fold_metrics` 的子结构里也分层（按频率/按模型再嵌一层）。"""
        _add(node)
        if isinstance(node, dict):
            kids = list(node.values())
        elif isinstance(node, list):
            kids = list(node)
        else:
            kids = []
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


def _int_count(value: Any) -> int | None:
    """整数计数：布尔先挡（`int(True)==1`），非整数不截断，负数/非有限 ⇒ ``None``。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        if value == int(value) and value >= 0:
            return int(value)
        return None
    return None


def fold_counts_of_report(rep: Any) -> dict[str, Any]:
    """一份 `report.json` ⇒ **形状恒定**的折数读数。

    返回::

        {
          "generated": 切出折数 | None,
          "effective": 有效折数（数出来/反推出来）| None,   # 未知就是 None，不是 0
          "source": "effective" | "derived" | "generated" | "none",
          "count_for_threshold": effective 优先、否则 generated | None,
          "degenerate": [1 基无效折序位...] | None,
          "n_lists": 参与反推的列表数（0 = 没数过）,
          "written": 训练时是否落过 `folds_effective`,
          "note": token（见 `note` 取值）,
        }

    `note` 取值：``stored_effective``（用了落盘真值）/ ``derived_from_fold_metrics``
    （从逐折条目反推）/ ``derived_mismatch_generated``（条目数与 `folds` 对不上，
    宁可标未知）/ ``generated_only``（只有切出折数）/ ``no_fold_count``（什么都读不出）。
    """
    generated = _int_count(rep.get("folds")) if isinstance(rep, dict) else None
    stored = _int_count(rep.get("folds_effective")) if isinstance(rep, dict) else None

    out: dict[str, Any] = {
        "generated": generated,
        "effective": None,
        "source": "none",
        "count_for_threshold": None,
        "degenerate": None,
        "n_lists": 0,
        "written": stored is not None,
        "note": "no_fold_count",
    }

    if stored is not None:
        out.update(
            effective=stored,
            source="effective",
            count_for_threshold=stored,
            note="stored_effective",
        )
        return out

    derived = fold_counts_from_lists(fold_report_lists(rep))
    if derived is not None:
        out["n_lists"] = int(derived["n_lists"])
        if generated is not None and int(derived["generated"]) != generated:
            # 位序对齐不成立（条目数与 folds 不等）⇒ 反推的数不可用，但要把「数过」
            # 这件事记下来：`n_lists>0` + 这个 note 就是「反推被拒」的唯一证据。
            out["note"] = "derived_mismatch_generated"
            out["count_for_threshold"] = generated
            out["source"] = "generated" if generated is not None else "none"
            return out
        out.update(
            effective=int(derived["effective"]),
            source="derived",
            count_for_threshold=int(derived["effective"]),
            degenerate=list(derived["degenerate"]),
            note="derived_from_fold_metrics",
        )
        # 反推得出 `generated` 而 report 里没有这个键时，把反推到的切出折数补上。
        if out["generated"] is None:
            out["generated"] = int(derived["generated"])
        return out

    if generated is not None:
        out.update(
            source="generated",
            count_for_threshold=generated,
            note="generated_only",
        )
    return out
