"""缺陷 S4（§1.27）：名单链路的可买判定把「宽表缺列」当成 `KeyError`。

`latest_signals` 里 `close` / `am20` / `turnover` 三张宽表各自由
``sub[col].unstack().dropna(axis=1, how="all")`` 生成 ⇒ **列集互不相同**：
某只票在窗口内一次都没算出 `am20`（次新股 / 长期停牌）时，它的 `am20` 整列被丢掉，
`am_row` 里根本没有这个 label。修前修后差在这里：

* 修前：``valid = am_row[cand.index].notna() & ...`` —— 用 list 索引一个缺 label 的
  Series ⇒ ``KeyError: "['000020.SZ'] not in index"``，`/signals` 与
  `/signals/orders`（真隔夜单）**500**。真实面板实测（2024-07-01~2024-12-31，
  5138 只）缺 **66 只**，用 `mom20` 这类 close 派生因子就有 **48 只**进候选集
  ⇒ 不是理论风险。
* 修后：缺列 = 该票**不可买**（与同一函数里 `amount_q` 分支的
  ``.reindex(...).fillna(True)`` 及引擎 ``_liquidity_buyable`` 的 ``~isnan(am20)``
  同义），由下一名补位，并往 stderr 打一行可见告警（纪律 79 的第三次复现）。

本文件锁四件事：
1. `am20` 整列缺失的票**不崩且被剔除**，名数由下一名补位（不是空转，纪律 63）；
2. `turnover` 整列缺失同理（同一个病根的第二个字段）；
3. 告警带上「几只票」（读数可见，纪律 190）；
4. 结构锁：不许再用裸 ``[cand.index]`` 直索宽表（回归防线）。
"""
from __future__ import annotations

import inspect
import pathlib

import numpy as np
import pandas as pd

from core.engine import result as result_mod
from core.engine import latest_signals

CODES = ["000001", "000002", "000003", "000004"]
ROOT = pathlib.Path(__file__).resolve().parents[1]


def _panel(missing: str | None = None) -> pd.DataFrame:
    """4 只票 × 80 个交易日；涨速不同 ⇒ mom20 排序确定（000001 最强）。

    `missing="am20"` / `"turnover"` 时把 **000001**（本来该排第一的票）的那一列
    置成全 NaN ⇒ 宽表丢列，而它的分数照样是全截面最高。
    """
    idx = pd.date_range("2025-01-01", periods=80, freq="B")
    rows = []
    for code, slope, base in (("000001", +0.02, 10.0), ("000002", +0.01, 20.0),
                              ("000003", +0.005, 30.0), ("000004", -0.01, 40.0)):
        path = base * np.cumprod(np.full(len(idx), 1 + slope))
        for d, c in zip(idx, path):
            rows.append({"date": d, "code": code, "close": c, "open": c,
                         "high": c, "low": c, "volume": 1e6, "amount": 1e8,
                         "am20": 1e8, "turn20": 0.02, "turnover": 0.02})
    panel = pd.DataFrame(rows)
    if missing is not None:
        panel.loc[panel["code"] == CODES[0], missing] = np.nan
    return panel


def _run(panel, **kwargs):
    caliber: dict = {}
    sig, _ = latest_signals(panel, CODES, "mom20", False, top_n=3,
                            caliber_out=caliber, **kwargs)
    return sig, caliber


def test_missing_am20_column_does_not_crash_and_name_is_dropped(capsys):
    """修前这里抛 KeyError；修后 000001 被剔、名数补位到 3 只。"""
    sig, caliber = _run(_panel("am20"))
    codes = list(sig["code"])
    assert CODES[0] not in codes, "am20 缺失的票必须按不可买剔除"
    assert len(codes) == 3, f"名数应由下一名补位到 3，实得 {len(codes)}: {codes}"
    assert codes == ["000002", "000003", "000004"]
    assert caliber["universe_names"] == 4, "有分数的票是 4 只（缺列不影响分数）"
    assert caliber["buyable_names"] == 3, "可买集合少 1 只"
    err = capsys.readouterr().err
    assert "am20" in err and "1 只" in err, f"告警必须带只数，实得: {err!r}"


def test_missing_turnover_column_does_not_crash(capsys):
    """同一个病根的第二个字段：`turnover` 整列缺失也不能崩。"""
    sig, caliber = _run(_panel("turnover"))
    assert CODES[0] not in list(sig["code"])
    assert len(sig) == 3
    assert caliber["buyable_names"] == 3


def test_missing_column_does_not_change_normal_run(capsys):
    """没有缺列时行为逐位不变（回归防线：reindex 不改变在场 label 的取值）。"""
    sig, caliber = _run(_panel())
    assert list(sig["code"]) == ["000001", "000002", "000003"]
    assert caliber["buyable_names"] == 4
    assert "am20" not in capsys.readouterr().err, "没有缺列时不许打告警"


def test_no_bare_list_index_into_wide_frames():
    """结构锁：不许再出现 ``am_row[cand.index]`` 这类裸直索（缺 label 就崩）。"""
    src = inspect.getsource(result_mod.latest_signals)
    code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
    for name in ("am_row[", "turn_row[", "close_row[", "adx_row["):
        assert f"{name}cand.index]" not in code, (
            f"`{name}cand.index]` 已回归：宽表缺列时必然 KeyError（缺陷 S4）")
