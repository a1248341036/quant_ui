"""向量化支路的两个执行约束必须生效（缺陷 FY / §70.103）。

背景：`core/engine/simulate.py` 的两条撮合支路里，权重向量支路（`cash_mode=False` 或
`long_short=True`）修前有两处**静默失效**：

1. **`position_scale` 空转**：多头收益写成 `(rr*hold).sum() / hold.sum()`，按「已投资
   毛额」归一化 ⇒ 等价于永远满仓。合成面板实测 `position_scale=0.5` 与 `1.0` 给出
   **逐位相同**的净值（末值 1.01373 vs 1.01373）。`position_scale` 是本仓库唯一的
   回撤控制路径（AGENTS 代码红线 1），在这里失效 = 风险承诺落空且不报错。
2. **`limit_flags` 空转**：`prepare.py` 里涨跌停标记只在 `use_cash and limit_flags`
   时才计算 ⇒ 向量化支路**连标记都没有**，`limit_flags=True` 与 `False` 净值 Δ=0.000e+00
   （现金支路同面板 Δ=−2.16e−01）。

修复口径：现金收益为 0 ⇒ 多头收益取 `Σ(w_i·r_i)`（不除 gross，权重和 s<1 时
新权重和 = (s+raw)/(1+raw) < 1，现金占比自然保留）；涨跌停标记按 `limit_flags`
生成、由各支路消费（涨停买不进＝该档留现金，跌停卖不出＝保持原持仓）。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine import run_backtest

CODES = [f"60000{i}.SH" for i in range(5)]
SIMULATE = Path(__file__).resolve().parents[1] / "core" / "engine" / "simulate.py"
PREPARE = Path(__file__).resolve().parents[1] / "core" / "engine" / "prepare.py"


def _frame(levels: dict[str, np.ndarray], dates) -> pd.DataFrame:
    frames = []
    for code in CODES:
        lv = levels.get(code)
        if lv is None:
            lv = np.full(len(dates), 10.0)
        frames.append(pd.DataFrame({
            "date": dates, "code": code,
            "open": lv, "high": lv, "low": lv, "close": lv,
            "turnover": np.full(len(dates), 0.05),
            "amount": np.full(len(dates), 1e9),
            "am20": np.full(len(dates), 1e9),
            "turn20": np.full(len(dates), 0.05),
            "adjfactor": np.ones(len(dates)),
            "is_st": np.zeros(len(dates)),
        }))
    return pd.concat(frames, ignore_index=True)


def _drift(n: int, rate: float = 0.01, start: float = 10.0) -> np.ndarray:
    return start * np.cumprod(np.concatenate([[1.0], np.full(n - 1, 1.0 + rate)]))


def _flat_scores(dates) -> pd.DataFrame:
    """静态排序：code0 最强 ⇒ 每个调仓日都是首选（除非被涨跌停挡掉）。"""
    return pd.DataFrame(
        {code: np.full(len(dates), float(len(CODES) - j))
         for j, code in enumerate(CODES)},
        index=dates,
    )


def _run(frame: pd.DataFrame, scores: pd.DataFrame, **kwargs) -> dict:
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    kw = dict(
        codes=CODES, factor="pred", ascending=False,
        start=dates[0].date().isoformat(), end=dates[-1].date().isoformat(),
        capital=1_000_000.0, top_n=2, freq="daily", warmup_days=0,
        external_scores=scores,
        buy_cost=0.0, sell_cost=0.0, amount_q=0.0,
        selection_mode="top_n", sell_down_to_target=False, reject_fallback=False,
    )
    kw.update(kwargs)
    return run_backtest(frame, **kw)


def _nav(res: dict) -> np.ndarray:
    nav = res["nav"]
    return np.asarray(nav if not isinstance(nav, pd.Series) else nav.to_numpy(),
                      dtype=float)


# ───────────────────────── 缺陷 1：position_scale ─────────────────────────

@pytest.fixture(scope="module")
def drift_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(23)
    levels = {}
    for j, code in enumerate(CODES):
        levels[code] = 10.0 * np.cumprod(
            1.0 + rng.normal(0.0004, 0.02, len(dates))) + 0.1 * j
    return _frame(levels, dates)


@pytest.fixture(scope="module")
def rotating_scores(drift_frame) -> pd.DataFrame:
    dates = pd.DatetimeIndex(sorted(drift_frame["date"].unique()))
    rng = np.random.default_rng(5)
    return pd.DataFrame({code: rng.normal(size=len(dates)) for code in CODES},
                        index=dates)


def test_position_scale_is_active_in_vectorized_branch(drift_frame, rotating_scores):
    """修前 `position_scale=0.5` 与 `1.0` 逐位相同（净值为满仓口径）。"""
    full = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                     limit_flags=False, position_scale=1.0))
    half = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                     limit_flags=False, position_scale=0.5))
    assert not np.allclose(full, half, rtol=0.0, atol=1e-12), (
        "向量化支路的 position_scale 没生效（半仓与满仓给出同一条净值）")


def test_position_scale_zero_is_flat(drift_frame, rotating_scores):
    """`position_scale=0.0` 必须清仓：净值为 1（红线 2 的 0.0 不许被 `or` 吃掉）。"""
    nav = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                    limit_flags=False, position_scale=0.0))
    assert float(np.max(np.abs(nav - 1.0))) < 1e-12


def test_position_scale_reduces_volatility(drift_frame, rotating_scores):
    """半仓的日收益波动必须显著小于满仓（不是只有末值不同）。"""
    full = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                     limit_flags=False, position_scale=1.0))
    half = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                     limit_flags=False, position_scale=0.5))
    sd_full = float(np.std(np.diff(full) / full[:-1]))
    sd_half = float(np.std(np.diff(half) / half[:-1]))
    assert sd_half < sd_full * 0.75, (
        f"半仓波动没下来：满仓 {sd_full:.6f} vs 半仓 {sd_half:.6f}")


def test_default_scale_path_unchanged(drift_frame, rotating_scores):
    """默认口径零影响：不传 position_scale == 显式 1.0（逐位）。"""
    implicit = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                         limit_flags=False))
    explicit = _nav(_run(drift_frame, rotating_scores, cash_mode=False,
                         limit_flags=False, position_scale=1.0))
    assert np.array_equal(implicit, explicit)


# ───────────────────────── 缺陷 2：limit_flags ─────────────────────────

def _limit_up_frame() -> pd.DataFrame:
    """code0 隔日以 +10% 开盘跳空（涨停/开盘即封），其余票每天 +1%。"""
    dates = pd.bdate_range("2024-01-02", periods=24)
    n = len(dates)
    lv = np.empty(n)
    lvl = 10.0
    for i in range(n):
        if i:
            lvl *= 1.10 if i % 2 else 1.05
        lv[i] = lvl
    levels = {"600000.SH": lv}
    for j, code in enumerate(CODES[1:], start=1):
        levels[code] = _drift(n, 0.01, 10.0 + j)
    return _frame(levels, dates)


def _trade_map(res: dict, column: str) -> dict[str, str]:
    """`trades` 落盘后是 DataFrame；取 日期 → bought/sold 串。"""
    trades = res["trades"]
    if isinstance(trades, pd.DataFrame):
        if trades.empty:
            return {}
        return {str(d)[:10]: str(v or "") for d, v in
                zip(trades["date"], trades[column])}
    return {str(t["date"])[:10]: str(t.get(column) or "") for t in trades}


def _sold_codes(res: dict) -> dict[str, str]:
    return _trade_map(res, "sold")


def _positions(res: dict) -> list[dict[str, float]]:
    return res["positions_history"]


def _bought_codes(res: dict) -> dict[str, str]:
    return _trade_map(res, "bought")


def res_dates(res: dict) -> list[pd.Timestamp]:
    return list(pd.DatetimeIndex(res["nav"].index))


def _held(res: dict, day_index: int) -> set[str]:
    hist = _positions(res)
    return {c for c, w in hist[day_index].items() if abs(w) > 1e-12}


def _edge_scores(dates, top_on_odd: bool) -> pd.DataFrame:
    """code0 只在奇数日（= 涨停日）排第一，其余日垫底；其他票分数互不相同。"""
    n = len(dates)
    cols = {}
    for j, code in enumerate(CODES):
        if j == 0:
            hi = 5.0 if top_on_odd else 1.0
            lo = 1.0 if top_on_odd else 5.0
            cols[code] = np.array([hi if i % 2 == 0 else lo for i in range(n)])
        else:
            cols[code] = np.full(n, 2.0 - 0.1 * j)
    return pd.DataFrame(cols, index=dates)


def test_limit_up_blocks_buy_in_vectorized_branch():
    """涨停买不进：修前向量化支路连标记都不计算 ⇒ 买得进。"""
    frame = _limit_up_frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _edge_scores(dates, top_on_odd=True)
    legacy = _run(frame, scores, cash_mode=False, limit_flags=False)
    fixed = _run(frame, scores, cash_mode=False, limit_flags=True)
    assert not np.allclose(_nav(legacy), _nav(fixed), rtol=0.0, atol=1e-12), (
        "limit_flags 在向量化支路上仍是空转")
    # 对照臂在涨停日买进 code0；修复臂一次都不该买进
    hit = [d for d, b in _bought_codes(fixed).items() if "600000.SH" in b]
    would = [d for d, b in _bought_codes(legacy).items() if "600000.SH" in b]
    assert len(would) >= 6, f"对照臂只买进 {len(would)} 次，构造失败"
    assert not hit, f"涨停日仍买进了 {len(hit)} 次（对照臂 {len(would)} 次）"


def test_limit_down_blocks_sell_in_vectorized_branch():
    """跌停卖不出：调出名单的票在跌停日必须留在持仓里。"""
    dates = pd.bdate_range("2024-01-02", periods=24)
    n = len(dates)
    levels = {}
    for j, code in enumerate(CODES):
        levels[code] = _drift(n, 0.01, 10.0 + j)
    # 第 12 天：code0 以 −10% 开盘（跌停）且此后走平
    lv = levels["600000.SH"].copy()
    lv[12:] = lv[11] * 0.90
    levels["600000.SH"] = lv
    frame = _frame(levels, dates)
    # 排序：前 12 天 code0 第一，之后垫底 ⇒ 本来是「跌停日卖出」
    scores = _edge_scores(dates, top_on_odd=False)
    scores["600000.SH"] = np.array([5.0 if i < 11 else 1.0 for i in range(n)])
    legacy = _run(frame, scores, cash_mode=False, limit_flags=False)
    fixed = _run(frame, scores, cash_mode=False, limit_flags=True)
    d12 = dates[12].date().isoformat()
    nav_index = [str(d)[:10] for d in res_dates(legacy)]
    idx = nav_index.index(d12)
    # 调仓发生在 d12 当天（信号日 d11 ⇒ 名单已把 code0 剔除）
    assert "600000.SH" in _held(legacy, idx - 1)
    assert "600000.SH" not in _held(legacy, idx), (
        "对照臂没在第 12 天卖出，构造失败")
    assert "600000.SH" in _held(fixed, idx), (
        "跌停日仍然卖出了（限跌口径没生效）")
    # 次日（非跌停）必须恢复正常卖出：说明只是延后一天，不是把它永久钉住
    idx13 = nav_index.index(dates[13].date().isoformat())
    assert "600000.SH" not in _held(fixed, idx13)
    assert not np.allclose(_nav(legacy), _nav(fixed), rtol=0.0, atol=1e-12)


def test_cash_branch_still_honours_limit_flags():
    """对照臂：现金支路一直认 limit_flags（证明上面那条不是全局行为）。"""
    frame = _limit_up_frame()
    dates = pd.DatetimeIndex(sorted(frame["date"].unique()))
    scores = _flat_scores(dates)
    on = _nav(_run(frame, scores, cash_mode=True, limit_flags=True))
    off = _nav(_run(frame, scores, cash_mode=True, limit_flags=False))
    assert not np.allclose(on, off, rtol=0.0, atol=1e-12)


# ───────────────────────── 结构守卫 ─────────────────────────

def test_structural_guard_long_only_return_not_gross_normalised():
    """结构守卫：多头收益不得再除以 `hold.sum()`（防回退成永远满仓）。"""
    src = SIMULATE.read_text(encoding="utf-8")
    assert not re.search(r"\(rr\s*\*\s*hold\)\.sum\(\)\s*/\s*hold\.sum\(\)", src), (
        "多头收益又按已投资毛额归一化了 ⇒ position_scale 会再次空转")


def test_structural_guard_limit_flags_not_gated_on_use_cash():
    """结构守卫：涨跌停标记不得再被 `use_cash` 门住（注释里提到不算）。"""
    src = PREPARE.read_text(encoding="utf-8")
    assert not re.search(r"^\s*if use_cash and limit_flags:", src, re.M), (
        "prepare.py 又把涨跌停标记只给现金支路算了")
    assert re.search(r"^\s*if limit_flags:$", src, re.M), (
        "没找到 `if limit_flags:` 的标记生成分支")
