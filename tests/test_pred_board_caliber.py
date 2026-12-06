"""缺陷 HF（§70.133）：可买板块集合必须走同一条链路。

修前事实（三处 grep 命中 0 + 数据取证）：
  · 交付门禁自 HD 起默认 `trading_config.GATE_BOARD = "main"`（`core/boards.py` 唯一真源）；
  · `trading_config` 的注释声称「每周名单只出主板、实盘推分只推主板」——但那是
    `backend/stacking_ops_service._is_mainboard`（展示名单）与 `push_pred_scores.py`
    （写 `pred_demo_lowprice.parquet`）两条**旁支**；
  · 真正被模拟盘执行的链路 `predict_ml_composite` → `data/stock/pred_demo.parquet` →
    `core/paper/rebalance.py` 因子回放，**两个环节都不过滤板块**：实测 pred_demo 最后
    一日 2,077 只里 435 只非主板（创业板 381 + 科创板 54 = 20.9%）。

这些用例守三件事：①掩码真的按板块剔（不是只加参数）；②默认值只认配置中心；
③模拟盘回放真的把过滤接在 `codes` 上（纪律 59：只看默认值 = 空转）。
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

from core import boards as boards_mod
from core import trading_config
from core.paper import storage

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "predict_ml_composite.py"


def _load_predict_module():
    """按路径加载 scripts/predict_ml_composite.py（scripts 不是包）。"""
    spec = importlib.util.spec_from_file_location("_predict_ml_composite_hf", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def predict_mod():
    return _load_predict_module()


def _frame() -> pd.DataFrame:
    """合成分数表：主板 3 只 + 创业板/科创板/北交所各 1 只，两天。"""
    codes = ["600000", "000001", "601398", "300750", "688111", "830799"]
    rows = [{"date": pd.Timestamp("2026-12-01"), "code": c, "score": float(i)}
            for i, c in enumerate(codes)]
    rows += [{"date": pd.Timestamp("2026-12-02"), "code": c, "score": float(i)}
             for i, c in enumerate(codes)]
    return pd.DataFrame(rows)


# ---------- 掩码本身 ----------

def test_board_mask_main_keeps_only_mainboard(predict_mod):
    kept, dropped, name, allowed = predict_mod._apply_board_mask(_frame(), "main")
    assert name == "main"
    assert dropped == 6  # 3 只非主板 × 2 天
    assert set(kept["code"]) == {"600000", "000001", "601398"}
    assert len(kept) == 6


def test_board_mask_default_follows_config_center(predict_mod):
    """不传 --board 时必须等于门禁口径（不在这里写第二份字面量）。"""
    kept_default, dropped_default, name_default, allowed_default = \
        predict_mod._apply_board_mask(_frame(), None)
    kept_gate, dropped_gate, _, allowed_gate = predict_mod._apply_board_mask(
        _frame(), trading_config.GATE_BOARD)
    assert name_default == str(trading_config.GATE_BOARD)
    assert allowed_default == allowed_gate == tuple(
        boards_mod.resolve_boards(trading_config.GATE_BOARD))
    pd.testing.assert_frame_equal(kept_default, kept_gate)
    assert dropped_default == dropped_gate


def test_board_mask_all_disables_filter(predict_mod):
    """显式 all = 复现 2026-12-09 之前那条全板池 pred（可回退，不是死路）。"""
    frame = _frame()
    kept, dropped, name, _ = predict_mod._apply_board_mask(frame, "all")
    assert name == "all"
    assert dropped == 0
    assert len(kept) == len(frame)


def test_board_mask_main_chinext_excludes_star_and_bse(predict_mod):
    kept, _, _, allowed = predict_mod._apply_board_mask(_frame(), "main_chinext")
    assert set(kept["code"]) == {"600000", "000001", "601398", "300750"}
    assert 688111 not in set(kept["code"])
    assert allowed == tuple(boards_mod.resolve_boards("main_chinext"))


def test_board_mask_unknown_name_is_rejected(predict_mod):
    """板块名拼错必须炸，不能静默当 all（纪律 79：静默忽略会被读成「这个旋钮没用」）。"""
    with pytest.raises((KeyError, ValueError)):
        predict_mod._apply_board_mask(_frame(), "mainbord")


# ---------- 模拟盘口径表 ----------

def test_paper_default_board_is_all_so_history_is_unchanged():
    """`DEFAULT_RISK["board"]="all"`：登记它不改变任何存量账户的读数。"""
    assert storage.DEFAULT_RISK["board"] == "all"
    cal = storage.risk_caliber(None)
    assert cal["board"] == "all"
    assert cal["differences"]["board"] == {
        "account": "all", "backtest_default": str(trading_config.GATE_BOARD)}


def test_paper_new_account_board_is_gate_default():
    cal = storage.risk_caliber({**storage.DEFAULT_RISK,
                                **storage.NEW_ACCOUNT_RISK_CALIBER})
    assert cal["board"] == str(trading_config.GATE_BOARD)
    assert cal["matches_backtest_default"] is True


def test_paper_explicit_board_is_not_swallowed():
    """显式写 `"all"` 要让老账户继续全板池重放，并被 risk_caliber 报出差异。"""
    cal = storage.risk_caliber({"board": "all"})
    assert cal["board"] == "all"
    cal2 = storage.risk_caliber({"board": "main_chinext"})
    assert cal2["board"] == "main_chinext"
    assert cal2["differences"]["board"]["backtest_default"] == str(trading_config.GATE_BOARD)


# ---------- 结构守卫（纪律 59：参数有值 ≠ 生效） ----------

def test_rebalance_filters_codes_with_caliber_board():
    src = (REPO / "core/paper/rebalance.py").read_text(encoding="utf-8")
    assert 'boards_mod.filter_codes(codes, caliber["board"])' in src
    # 过滤器必须在 run_backtest 之前作用于候选域（否则等于只记了个口径）
    assert src.index('boards_mod.filter_codes(codes, caliber["board"])') < \
        src.index("res = run_backtest(")
    # 事件腿要显式回答「有没有落点」（纪律 79），不允许静默无此项
    assert '"board": None' in src


def test_predict_script_and_weekly_ops_pass_board_through():
    predict_src = SCRIPT.read_text(encoding="utf-8")
    assert '"--board"' in predict_src
    assert "_apply_board_mask(frame, args.board)" in predict_src
    assert '"rows_dropped_board"' in predict_src  # 口径随读数走

    ops_src = (REPO / "scripts" / "ml_weekly_ops.py").read_text(encoding="utf-8")
    assert '"--board"' in ops_src
    assert "_BOARD_DEFAULT" in ops_src
    assert not re.search(r'"--board",\s*"main"', ops_src)  # 不许写第二份字面量
