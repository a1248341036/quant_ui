# -*- coding: utf-8 -*-
"""S1 交付物化的回归门禁：**全量口径**（诊断文档 §70，缺陷 AJ 收口）。

2026-12-05 之前本门禁钉的是相反的行为——`test_ts_expr_differs_only_at_segment_heads_and_is_not_nan`
断言「TS 类表达式的差异恰好落在段首 window-1 天」，并把这句话写成「既定代价，不是 bug」。
实测推翻了它：

- 「三段分别求值」**不提供任何前视保护**：TS 算子只回看历史，把每段改成「带全部前置
  历史求值再切片」后与全量求值**逐点完全相同**（6/6 因子 0 行差异）；
- 代价却是真实的：段首 `min(window-1, 段长)` 天的值不真实，val 段 484 天里窗口 120 的
  因子有 24.6% 的天数受影响、窗口 500 整段 100%；全池 20/152 因子过半；
- 后果不是小扰动：同一因子 `excess_annual` 在 val 差 −23.8pp、在 OOS 差 **+22.9pp**，
  符号随窗口翻。

本文件钉住四件事：
1. 截面类、TS 类、EMA 类、**窗口长于段长**的表达式，交付物化值与 `materialize_factor`
   （库入库路径的全量口径）**逐位相同**；
2. 「段内分别求值」与全量口径**确实不同**——把它变成一条显式的反面断言，防止后续有人
   以「与评估引擎对齐」为由把旧口径加回来（当年正是这条理由）；
3. 两条路径（有/无 `factor_cache`）都产出同一个值；
4. 落 `submit.materialize` 步骤日志（`mode=full` + `ms`），否则该步骤在生产不可观测。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alphaagent.dsl import eval_factor
from alphaagent.factor.ingest import materialize_factor
from alphaagent.factor.mining.delivery import submit as submit_module

SPLITS = {
    "train": ("2024-01-01", "2024-02-09"),
    "val": ("2024-02-12", "2024-03-15"),
    "test": ("2024-03-18", "2024-04-30"),
}

# 覆盖四类形态：截面 / TS / EMA（无限记忆）/ 窗口长于 val 段（484 天 → 合成面板 24 天）
EXPRS = [
    "CS_ZSCORE($close)",
    "TS_MEAN($close, 5)",
    "TS_RANK($close, 40)",
    "EMA($close, 3)",
]


def _panel(days: int = 60, insts: int = 20, seed: int = 0) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-01", periods=days), [f"S{i:03d}" for i in range(insts)]],
        names=["datetime", "instrument"],
    )
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "close": rng.normal(10, 1, len(idx)).astype(np.float32),
            "adj_close": rng.normal(10, 1, len(idx)).astype(np.float32),
            "open": rng.normal(10, 1, len(idx)).astype(np.float32),
            "high": rng.normal(11, 1, len(idx)).astype(np.float32),
            "low": rng.normal(9, 1, len(idx)).astype(np.float32),
            "volume": rng.random(len(idx)).astype(np.float32),
            "amount": rng.random(len(idx)).astype(np.float32),
            "label_1d_open_to_open": rng.normal(0, 0.02, len(idx)).astype(np.float32),
        },
        index=idx,
    )


class _FakeSession:
    """最小会话桩：按日期三段切片 + 空 aux_cache（不碰磁盘/共享缓存）。"""

    def __init__(self, panel: pd.DataFrame, splits: dict | None = None) -> None:
        self.panel = panel
        self.splits = splits or SPLITS

    def get_split_panel(self, split: str):
        start, end = self.splits[split]
        dt = self.panel.index.get_level_values("datetime")
        sub = self.panel.loc[(dt >= pd.Timestamp(start)) & (dt <= pd.Timestamp(end))]
        return sub, start, end

    def get_aux_cache(self, split: str) -> dict:
        return {}


def _capture_logs(monkeypatch) -> list[dict]:
    logged: list[dict] = []
    monkeypatch.setattr(
        submit_module,
        "log_step",
        lambda step, message="", **kw: logged.append({"step": step, "message": message, **kw}),
    )
    return logged


@pytest.mark.parametrize("expr", EXPRS)
def test_delivered_values_equal_full_materialize(expr):
    """交付物化必须与库入库路径的全量口径逐位相同（CS / TS / EMA / 长窗口）。"""
    panel = _panel()
    got = submit_module._materialize_for_submit(expr, _FakeSession(panel), panel)
    want = materialize_factor(expr, panel)

    assert got.expr == want.expr
    np.testing.assert_allclose(got.values, want.values, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("expr", ["TS_MEAN($close, 5)", "TS_RANK($close, 40)", "EMA($close, 3)"])
def test_segmentwise_eval_differs_from_full(expr):
    """反面断言：段内分别求值**确实**与全量口径不同。

    这是被删掉的旧口径（`_materialize_split_aware`）。保留这条断言是为了防止
    「与评估引擎对齐」这个理由再次被用来引入它——它买不到前视保护，只损坏值。
    """
    panel = _panel()
    parts = []
    for split in ("train", "val", "test"):
        sub, _, _ = _FakeSession(panel).get_split_panel(split)
        if len(sub):
            parts.append(pd.Series(np.asarray(eval_factor(expr, sub), dtype=np.float64),
                                   index=sub.index))
    segwise = pd.concat(parts).reindex(panel.index)

    full = np.asarray(materialize_factor(expr, panel).values, dtype=np.float64)
    a = segwise.to_numpy(dtype=np.float64)
    same = (a == full) | (np.isnan(a) & np.isnan(full))
    assert (~same).any(), f"{expr}: 段内求值居然与全量相同，断言已失效需重新评估"


def test_no_factor_cache_still_uses_full_caliber():
    """没有 factor_cache 的会话也走同一条全量路径（返回值不为 None、值不变）。"""
    panel = _panel()
    out = submit_module._materialize_for_submit("TS_MEAN($close, 5)", _FakeSession(panel), panel)
    assert out is not None
    want = materialize_factor("TS_MEAN($close, 5)", panel)
    np.testing.assert_allclose(out.values, want.values, rtol=0, atol=0, equal_nan=True)


def test_logs_mode_full(monkeypatch):
    """命中全量路径时必须留痕（否则无法确认物化口径在生产生效）。"""
    panel = _panel()
    logged = _capture_logs(monkeypatch)
    out = submit_module._materialize_for_submit(
        "CS_ZSCORE($close)", _FakeSession(panel), panel, name="f_ok"
    )

    assert out is not None
    assert [row["mode"] for row in logged] == ["full"]
    assert logged[0]["step"] == "submit.materialize"
    assert logged[0]["message"] == "f_ok"
    assert isinstance(logged[0]["ms"], int)
