"""旧引擎认证门禁：submit 进正式库前，在验证集窗口跑完整约束回测。

数据全部在内存中变换：AlphaAgent panel (datetime, instrument) → 旧引擎长表
(date, code, open/high/low/close, turnover, am20, turn20)。不产生任何磁盘中间表。

单位换算（amount 已是元、turnover_rate %→比例）与列契约统一由
core.panel_schema 负责，本模块不再重复实现。
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphaagent.factor.mining.memory.constants import (
    ENGINE_TURNOVER_CALIBERS,
    LEGACY_ENGINE_TURNOVER_KEY,
)
from core import boards as boards_mod
from core import trading_config
from core.metrics import (compute_excess_metrics, compute_excess_profile,
                          compute_metrics)
from core.panel_schema import alpha_panel_to_engine_frame as panel_to_engine_frame

logger = logging.getLogger(__name__)


def turnover_caliber_diag(trades: Any, n_days: int) -> dict[str, Any]:
    """把回测 `trades` 的执行换手折算成登记表里的三个口径（缺陷 GR，§70.119）。

    `trades` 的**行只出现在调仓日**（`core/engine/simulate.py:241 if t in exec_set`），
    且免调日会写一行 `turnover=0.0` ⇒ 同一个 trades 表里有三个不同的量：

      - `mean(turnover)`            = 每次调仓的单边换手（含免调日的 0）——旧键
      - `sum(turnover) / 交易日数`  = 每个交易日的单边换手（**门槛实际该比的量**）
      - `mean(turnover[turnover>0])`= 真正调仓那些天的单边换手（成本口径）

    三者数量级差「持有期」（实测 weekly 是 daily 的 4.81 倍，见 docs §70.119）。
    返回的键名全部来自 `ENGINE_TURNOVER_CALIBERS`，不在这里手写第二份白名单。
    """
    out: dict[str, Any] = {k: None for k, _label, _ in ENGINE_TURNOVER_CALIBERS}
    # 存量键同一并占位：它也是诊断的一部分，消费者不该因缺键而 KeyError。
    out[LEGACY_ENGINE_TURNOVER_KEY] = None
    out["n_trading_days"] = int(max(n_days, 0))
    out["n_rebalances"] = 0
    if trades is None or not len(trades) or "turnover" not in getattr(trades, "columns", ()):
        return out
    to = pd.to_numeric(trades["turnover"], errors="coerce").dropna()
    if not len(to):
        return out
    active = to[to > 0]
    out["n_rebalances"] = int(active.size)
    if active.size:
        out["avg_rebalance_side_turnover"] = round(float(active.mean()), 4)
        out["avg_rebalance_side_turnover_source"] = "per_rebalance"
    if n_days > 0:
        out["avg_daily_side_turnover"] = round(float(to.sum()) / float(n_days), 4)
        out["avg_daily_side_turnover_source"] = "per_trading_day"
    # 存量键原样保留（旧 run 可比性 + 排序兜底），但**打上口径标签**，不冒充日均。
    out[LEGACY_ENGINE_TURNOVER_KEY] = round(float(to.mean()), 4)
    out[f"{LEGACY_ENGINE_TURNOVER_KEY}_source"] = "legacy_per_rebalance"
    out[f"{LEGACY_ENGINE_TURNOVER_KEY}_flag"] = "per_rebalance"
    return out


def bench_scope_diag(nav: Any, bench: Any, bench_cand: Any) -> dict[str, Any]:
    """基准**分母口径**双参照对照（缺陷 HJ，docs §70.135）。

    背景：超额分子是「可买集合」（`exclude_st` / `board` / `min_am20_yuan` 收窄，
    自 GG 起还剔 ST），而 `core/engine/simulate.py` 的基准是**全池**等权
    （`elig_c` 只问「有没有收盘价」）。分子可买、分母全池 ⇒ 头条超额被系统性读歪，
    实测主板口径下基准年化差 −2.30 / +0.79 / −8.01 / −7.01 pp（四窗，符号随窗翻）。

    本函数只做**并列陈述**，不产出「两者是否一致」这种合成判断（纪律 125）：
      - `pool`       = 现行（全池等权）口径，与既有 `超额年化` 逐位同源；
      - `candidates` = 候选池等权口径（`~isnan(fmat[sig]) & am20 非缺 & turn>0
        & am20>=amount_q 分位`，缺陷 HK 起补齐流动性那一半）；
      - `delta_pp`   = `candidates − pool`：**正数表示现行全池口径低估了超额**。
    `nav` 两条口径共用 ⇒ Δ超额年化 恒等于 −Δ基准年化，故只报基准侧差值。
    """
    out: dict[str, Any] = {
        "pool": None,
        "candidates": None,
        "delta_pp": None,
        "nav_annual": None,
        "excess_annual_pool": None,
        "excess_annual_candidates": None,
        # 判据随读数走（缺陷 HK）：存量 run 的 `candidates` 是「只带 fmat」的旧判据读数。
        "candidates_scope": "fmat_nan+am20_nonnan+turn_gt0+amount_q",
        "note": "全池等权 vs 可买集合等权；正 delta = 全池口径低估超额",
    }
    if nav is None or bench is None or bench_cand is None:
        return out
    try:
        nav_s = pd.Series(np.asarray(nav, dtype=np.float64)).reset_index(drop=True)
        pool_s = pd.Series(np.asarray(bench, dtype=np.float64)).reset_index(drop=True)
        cand_s = pd.Series(np.asarray(bench_cand, dtype=np.float64)).reset_index(drop=True)
        n = min(len(nav_s), len(pool_s), len(cand_s))
        if n < 2:
            return out
        nav_s, pool_s, cand_s = nav_s.iloc[:n], pool_s.iloc[:n], cand_s.iloc[:n]
        pool_a = compute_metrics(pool_s).get("年化收益")
        cand_a = compute_metrics(cand_s).get("年化收益")
        out["pool"] = None if pool_a is None else round(float(pool_a), 4)
        out["candidates"] = None if cand_a is None else round(float(cand_a), 4)
        if out["pool"] is not None and out["candidates"] is not None:
            out["delta_pp"] = round((out["candidates"] - out["pool"]) * 100.0, 2)
        out["nav_annual"] = round(float(compute_metrics(nav_s).get("年化收益")), 4)
        out["excess_annual_pool"] = round(
            float(compute_excess_metrics(nav_s, pool_s).get("超额年化")), 4)
        out["excess_annual_candidates"] = round(
            float(compute_excess_metrics(nav_s, cand_s).get("超额年化")), 4)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def turnover_fields(diag: Any) -> dict[str, Any]:
    """把诊断里的三档换手**原样**取出并附口径标签，供落盘/打印/对比出口统一使用。

    缺陷 GS（§70.120）：GR 修了引擎门禁与 `stacking_service`，但同一批 legacy 键还有
    多处出口按「换手」直接读（全池脚本落盘、训练头条打印、执行参数选择、α158 对比表）
    ——`avg_daily_turnover` 是**每次调仓**的单边换手，跨 freq 比较时两边刻度不同
    （weekly 0.5336 vs daily 0.1615 会读成「周频更费 3.3 倍」，而日频口径是
    0.1110 vs 0.1615，方向相反），这类表格一跨频率就没有共同语言（缺陷 91/94 同族）。

    返回三件套 + 一个口径标签，不重算任何数字：
      - `avg_daily_side_turnover`        日频口径（门槛刻度）
      - `avg_rebalance_side_turnover`    调仓口径（成本刻度）
      - `avg_daily_turnover`             存量键，原值照搬（旧表可比，但名字仍在说谎）
      - `turnover_caliber`               本次读数的口径：`per_trading_day` /
        `per_rebalance_legacy`（只有存量键 ⇒ 该行不能当日频读）/ `unavailable`

    缺值一律留 `None`，不拿相邻口径顶替（纪律 95）；`0.0` 是值，不许被 `or` 吃掉
    （AGENTS 红线 2）。
    """
    src = diag if isinstance(diag, dict) else {}
    per_day = src.get("avg_daily_side_turnover")
    per_reb = src.get("avg_rebalance_side_turnover")
    legacy = src.get(LEGACY_ENGINE_TURNOVER_KEY)
    if per_day is not None:
        caliber = "per_trading_day"
    elif legacy is not None:
        caliber = "per_rebalance_legacy"
    else:
        caliber = "unavailable"
    return {
        "avg_daily_side_turnover": per_day,
        "avg_rebalance_side_turnover": per_reb,
        LEGACY_ENGINE_TURNOVER_KEY: legacy,
        "turnover_caliber": caliber,
    }


def rolling_drawdown_stats(
    nav: Any,
    *,
    window: int = 120,
    step: int = 20,
) -> dict[str, Any]:
    """从日净值序列算**滚动多窗口回撤**，作为单段 `max_drawdown` 的对照诊断。

    ## 为什么需要（docs §34，缺陷 AM）

    单段 `max_drawdown` 把整段 val 窗口压成一个数，于是它对「窗口选在哪」极度敏感：
    38 个 `pending_recheck` 在 val 2023-2024 上 dd 绝对值最小 0.3389、中位 0.4739，
    门槛 0.30 落在**分布支撑集之外** ⇒ 100% 拒绝；同一批因子在 OOS 2025-2026 上
    中位 0.2273 ⇒ 只拒 4/38。同一门槛、同一批因子，差别全来自窗口。

    滚动多窗口把「一次观测」变成「N 次观测的分布」，让门槛落在分布内部而不是尾部之外。
    这与 qlib `contrib.report`、WorldQuant alpha 评估的通行做法一致。

    ## 口径

    - `window` / `step` 按**交易行**计，不是日历日：val 段两年约 480 行，
      `window=120` ≈ 半年、`step=20` ≈ 一个月，产出约 19 个窗口。
    - 每个窗口内 dd = `min(nav / cummax(nav) - 1)`，取绝对值后汇总。
    - 返回 `median` / `worst` / `p25` / `n_windows`。**`median` 是建议入门槛的那个**
      （抗单窗口极端），`worst` 保留作极端情形报告。
    - 序列短于 `window` 时返回 `n_windows=0` 与全 `None`——调用方据此判定「不可用」，
      不得当作通过。

    纯函数、无副作用、不打日志；返回全 `None` 时调用方应视作「诊断缺失」。
    """
    out: dict[str, Any] = {"median": None, "worst": None, "p25": None, "n_windows": 0}
    if nav is None:
        return out
    try:
        arr = np.asarray(nav, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return out
    arr = arr[np.isfinite(arr)]
    if arr.size == 0 or int(window) < 2:
        return out
    w = int(window)
    s = max(int(step), 1)
    if arr.size < w:
        return out
    dds: list[float] = []
    for start in range(0, arr.size - w + 1, s):
        seg = arr[start:start + w]
        if seg.size < 2:
            continue
        peak = np.maximum.accumulate(seg)
        # peak 恒 > 0（净值从 1.0 起），除法安全
        dd = float(np.min(seg / peak - 1.0))
        if np.isfinite(dd):
            dds.append(abs(dd))
    if not dds:
        return out
    a = np.asarray(dds, dtype=np.float64)
    out["median"] = round(float(np.median(a)), 4)
    out["worst"] = round(float(a.max()), 4)
    out["p25"] = round(float(np.percentile(a, 25)), 4)
    out["n_windows"] = int(a.size)
    return out


def _build_ruler(
    policy: dict[str, Any],
    *,
    ruler_source: str,
    ruler_extra: dict[str, Any] | None,
    val_start: str,
    val_end: str,
    nav_days: int | None = None,
    excess_sharpe: float | None = None,
    n_folds: int | None = None,
) -> dict[str, Any]:
    """构造口径来源标签（docs §33.7 待办 1 / §36 缺陷 AF + AP）。

    成功路径与异常路径共用，保证「这批全挂」和「这批通过」两种结果的口径
    可比——否则失败样本无法归属到链路。

    `amount_q` 报**实际生效值**：policy 缺键时引擎会回落
    `trading_config.AMOUNT_Q`，标签里必须报那个值而不是 None，否则缺陷 AH
    「两套默认」会在标签层复现一次。

    `nav_days` / `excess_sharpe`：成功路径从回测结果取真值，用于回算夏普的
    置信区间（docs §41 缺陷 BD）。异常路径为 None——那时候没有净值序列，
    不编造。
    """
    _aq = policy.get("amount_q")
    if _aq is None:
        _aq = float(trading_config.AMOUNT_Q)
    # 延迟 import：与 run_engine_gate 内 L270 的写法一致，避免模块级循环依赖。
    from alphaagent.factor.mining.delivery.delivery_criteria import (
        EngineGateCriteria as _EG,
    )

    _eg_defaults = _EG()
    ruler: dict[str, Any] = {
        "source": str(ruler_source or "unknown"),
        "freq": str(policy.get("freq", trading_config.GATE_FREQ)),
        "amount_q": float(_aq),
        "min_daily_overlap": policy.get("min_daily_overlap"),
        # 绝对回撤门槛（缺陷 DM 处置，docs §70.15）：2026-12-05 起默认 None =
        # 只记录不裁决。必须入档，否则产物无法分辨「回撤没量」与「量了没超」。
        "max_drawdown": policy.get("max_drawdown"),
        # 超额回撤门槛（docs §70.12）：None = 未启用，与「启用且恰好通过」
        # 必须可在产物里区分（缺陷 BQ 的教训：没检查 ≠ 检查通过）。
        "max_excess_drawdown": policy.get("max_excess_drawdown"),
        "window_start": str(val_start),
        "window_end": str(val_end),
        # 判定条件本身必须入档（docs §46.3，缺陷 BR）。history: 88 个 report
        # 里 thresholds 存了、metrics 存了、passed 存了，唯独「用什么规则判的」
        # 没存 —— enforce_nav_gates 在 2e655e3(2026-10-22)~bbe1716(2026-12-05)
        # 之间恒 False，nav 类门槛整段跳过。结果 47 个 passed=True 里 30 个
        # （63.8%）按当前口径应 fail，而下游无法从任何字段分辨「这个 true 是
        # 门根本没跑」还是「门跑了且通过」。
        # 数值口径错了还能看出数字怪（§37 的 3.25 倍），判据口径错了完全看不出来。
        "enforce_nav_gates": bool(
            policy.get("enforce_nav_gates", _eg_defaults.enforce_nav_gates)
        ),
        "enforce_turnover_gate": bool(
            policy.get("enforce_turnover_gate", _eg_defaults.enforce_turnover_gate)
        ),
        "max_avg_daily_turnover": policy.get("max_avg_daily_turnover"),
        # 折数与折数下限（docs §50，缺陷 CA）。folds=1 的 8 个 run IC 中位
        # −0.031（1/8 为正），folds>=2 的 317 条 +0.0683（84/86 为正）——
        # 同一指标在 1 折上是负的。不记折数就无法分辨「这段 IC 低」还是
        # 「这段 IC 的估计不可靠」。
        "n_folds": n_folds,
        "min_folds": policy.get("min_folds"),
    }
    # 窗口长度是 excess_annual 的第一号放大器（docs §40）。年化指数是
    # **244 / 交易日数**（core/metrics.py:7-17，periods_per_year 默认 244，
    # n = len(rets) 交易日数），不是 244/日历天数：183 日历天 ≈ 122 交易日
    # ⇒ 指数 2.00；若误按日历天算 250/183=1.37 会把放大效果低估 46%
    # （docs §40.11 订正）。实测同一批 run 按窗口长度分档，中位 excess_annual
    # 是 92 天 −48.32% → 183 天 −17.37% → 224 天 +13.72% → 592 天 +3.78%，
    # 前三档严格单调。所以窗口本身必须跟数字一起写下来，否则「−25%」和
    # 「+12%」两个数字无法比较——它们量的不是同一段时间。
    _wd: int | None = None
    try:
        _wd = int((pd.Timestamp(val_end) - pd.Timestamp(val_start)).days)
    except (TypeError, ValueError):
        _wd = None
    ruler["window_days"] = _wd
    _min_wd = policy.get("min_window_days")
    try:
        _min_wd = int(_min_wd) if _min_wd is not None else 365
    except (TypeError, ValueError):
        _min_wd = 365
    ruler["min_window_days"] = _min_wd
    # short_window=True 表示这段窗口不足以支撑年化口径的裁决。纯标记，不改
    # passed / fail_reasons——裁决权仍在 enforce_nav_gates，避免又造一层
    # 「以为对方在管」（缺陷 AT 的教训）。
    ruler["short_window"] = bool(_wd is not None and _wd < _min_wd)
    # 夏普的抽样误差（docs §41 缺陷 BD）。excess_sharpe 不像 excess_annual
    # 那样被窗口放大，但它的**估计噪声**极大：Lo(2002) SE ≈ sqrt((1+SR²/2)/T)，
    # T = 年数。183 天 ⇒ T=0.5 ⇒ 纯噪声 SE=1.41，是门槛 0.5 的 2.8 倍。
    # 实测 85 个 run 的 excess_sharpe std=0.835，过 0.5 的 25 个（29.4%）与
    # 纯噪声期望 23.3 个二项检验 p=0.38，分不开；真实 es 恰等于门槛时通过
    # 概率只有 50%，要让检验力达 80% 需 es≥1.20。所以这里同时落 n 与 SE，
    # 让下游能判断「这个 0.55 到底靠不靠得住」。仍是**纯标记**，不参与裁决。
    ruler["nav_days"] = int(nav_days) if nav_days is not None else None
    _es = excess_sharpe
    _esr: float | None = None
    if _es is not None:
        try:
            _esr = float(_es)
        except (TypeError, ValueError):
            _esr = None
    ruler["excess_sharpe"] = _esr
    _se: float | None = None
    if _esr is not None and nav_days is not None and int(nav_days) > 0:
        # T = 交易日数 / 244（与 compute_metrics 的 periods_per_year 同源）
        _t_years = float(nav_days) / 244.0
        _se = float(np.sqrt((1.0 + _esr * _esr / 2.0) / _t_years))
    ruler["excess_sharpe_se"] = (round(_se, 4) if _se is not None else None)
    # 门槛需要多高才有分辨力：SE 的两倍以下都是噪声。（真信号要 80% 检验力
    # 需 SR ≥ 门槛 + 0.84×SE，这里给一个更直观的「噪声下界」。）
    ruler["excess_sharpe_noise_floor"] = (round(2.0 * _se, 4) if _se is not None else None)
    if ruler_extra:
        # 调用方补的物化/掩码信息（如 materialize="split_aware"、st_mask=True）。
        # source 由本函数持有，不可被覆盖——否则「权威口径」可以自称。
        for _k, _v in dict(ruler_extra).items():
            if _k == "source":
                continue
            ruler[_k] = _v
    return ruler


def _filter_codes_by_board(
    codes: list[str], policy: dict[str, Any]
) -> tuple[list[str], str, tuple[str, ...]]:
    """按 policy 的 `board` 收窄候选域（缺陷 HD，docs §70.131）。

    返回 `(过滤后的 codes, 实际生效的口径名, 展开后的板块元组)`。
    口径名的来源顺序：`policy["board"]` → `trading_config.GATE_BOARD`（当前 "main"）。
    **缺键回落主口径而不是回落 "all"**：缺键意味着「没表态」，而没表态时正确的
    答案是与实盘名单同源（主板），不是「全买」——旧行为恰好相反，且没有任何地方
    声明过它要全板池。

    这里必须**显式过滤**，不能指望引擎自己收敛：`codes` 就是候选域，不过滤 =
    在实盘买不到的名字上建仓。同时口径名要进 ruler，否则「主板池 vs 全板池」
    两条读数在 report 里长得一样（缺陷 CY/CR 的形态）。
    """
    board = trading_config.GATE_BOARD if policy.get("board") is None else str(policy["board"])
    allowed = boards_mod.resolve_boards(board)
    kept = boards_mod.filter_codes(codes, allowed)
    if not kept:
        raise ValueError(
            f"engine_gate: board={board!r} 过滤后候选域为空"
            f"（分数覆盖的板块不在这组里：{sorted(allowed)}）"
        )
    return kept, board, allowed


#: `bt_kwargs` 里**不是口径**的输入：候选域/分数/区间/预取面板。
#: 出现在这里只因为它们是「喂数据」，换掉它们不是「同一批因子换了一批口径」。
_ENGINE_NON_CALIBER_KEYS = frozenset({
    "codes",
    "factor",
    "ascending",
    "start",
    "end",
    "external_scores",
})

#: 只存在于 policy、不进 `bt_kwargs` 的判定侧键（记录用，不影响净值）。
#: 引擎旋钮不在此列——它们必须从 `bt_kwargs` 派生（缺陷 HY）。
_POLICY_ONLY_RESULT_KEYS = (
    "min_am20_yuan",        # 日均成交额硬过滤（在打分层置 NaN，不进引擎签名）
    "min_positions",
    "max_positions",
    "enforce_nav_gates",    # 收益类判据是否裁决
    "enforce_turnover_gate",
)


def _caliber_value(value: Any) -> Any:
    """口径值原样留痕：`0` / `False` / `0.0` 都是**值**，不许被压成缺省（红线 2）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    return value


def build_eval_params(
    bt_kwargs: dict[str, Any],
    policy: dict[str, Any],
    val_start: Any,
    val_end: Any,
    explicit_keys: set[str] | None = None,
) -> dict[str, Any]:
    """从**实际喂给引擎的那一份 kwargs** 派生口径留痕（缺陷 HY，docs §70.148）。

    修前这里是一张手挑的十四元组，从 `policy` 取键：既漏掉真的改变净值的旋钮
    （`max_swaps` / `exclude_st` / `price_ceiling` / `warmup_days`），又在缺键路径上
    整条 `continue` 掉（GK 修过一半）。纪律 102：**手挑字段必然漏第 N+1 个**。
    真源是 `bt_kwargs`——它就是 `run_backtest(**bt_kwargs)` 的入参集合，
    新增旋钮自动随之进归档，不需要谁记得改这里。

    `*_source` 标签：调用方显式给了 → `"policy"`；否则 → `"config_center"`。
    `explicit_keys` 必须是**写回生效值之前**的 policy 快照（`run_engine_gate` 会把
    生效值写回 policy 副本，拿写回后的 policy 判断「谁给的」必然全成 `policy`）。
    缺键回落值也一律留痕（否则「这个数是 0.50 还是 0.0 算的」永远反推不了）。
    """
    explicit = {k for k, v in policy.items() if v is not None} if explicit_keys is None \
        else set(explicit_keys)
    out: dict[str, Any] = {}
    for key, value in bt_kwargs.items():
        if key in _ENGINE_NON_CALIBER_KEYS:
            continue
        out[key] = _caliber_value(value)
    for key in _POLICY_ONLY_RESULT_KEYS:
        value = policy.get(key)
        if value is None:
            continue
        out[key] = _caliber_value(value)
    for key in list(out):
        if key in explicit:
            out[f"{key}_source"] = "policy"
        elif key in bt_kwargs:
            out[f"{key}_source"] = "config_center"
    out["window_start"] = str(val_start)
    out["window_end"] = str(val_end)
    return out


def run_engine_gate(
    panel: pd.DataFrame,
    factor_values: np.ndarray,
    *,
    val_start: str,
    val_end: str,
    direction: int = 1,
    policy: dict[str, Any] | None = None,
    engine_frame: pd.DataFrame | None = None,
    asset_type: str = "stock",
    ruler_source: str = "unknown",
    ruler_extra: dict[str, Any] | None = None,
    nav_out_path: str | os.PathLike[str] | None = None,
    n_folds: int | None = None,
) -> dict[str, Any]:
    """验证集窗口的旧引擎 TopN 回测门禁（完整 T+1/涨跌停/停牌/整手约束）。

    **口径（交付）：本门禁只认 policy["freq"] 与真实行情执行约束，不读 label_col。**
    研究口径（按 label 期、无成本算的 IC / 十分组）在 submit 侧；两者刻意解耦——本仓库
    主档就是 label_1d 打分 + weekly 交付（详见 core/research_modes.py 顶部区块）。
    ⚠ 不要为了"对齐"在此引入 label：那会造出第三套口径。

    asset_type 决定回测执行规则（stock 用股票 profile；etf 用 ETF_PROFILE：
    免涨跌停、低佣金、价差/最低佣金单独设）。amount 单位换算由
    core.panel_schema 统一处理（stock/etf panel amount 均为元）。
    policy 来自 ResearchSpec delivery_policy.production.engine_gate：
    {enabled, selection_mode, selection_pct, top_n, freq, capital,
     slippage_bps, max_participation, min_am20_yuan, min_excess_annual,
     min_excess_sharpe, max_drawdown, min_daily_overlap, min_invested_ratio,
     max_avg_daily_turnover}
    数值由 delivery_criteria.EngineGateCriteria 提供（唯一真源），
    本函数对缺失键仅回落 trading_config，不回落到散落的局部硬编码。
    engine_frame 可传入缓存的 panel_to_engine_frame 输出，多频率复评时避免重复变换。

    ## ruler_source：口径来源标签（docs §33/§36，缺陷 AF + AP）

    同一个因子在仓库里有**五个口径源**让 `excess_annual` 在 0.1622 ~ 0.5276 之间
    移动（3.25 倍）：`freq`（monthly vs weekly 差 15.18pp）、ST mask（12.78pp）、
    物化方式（分段 vs 全量 23.79pp）、`amount_q`（中位 5.86pp）、`min_daily_overlap`
    （只改判定不改收益）。在此之前 registry 里的 `engine_gate` 数字**不带任何口径
    标注**，于是「同一个因子两个数字」无法判断谁对，也不可能做全池 vs 子集的
    一致性检验（§36 就差点因此把生产门槛改错）。

    本参数让每条调用链路自报来源，返回值落在 `result["ruler"]["source"]`。

    **只有 `"submit"` 写 registry，其余全部是诊断读数，不得与 submit 值混比**：

    | 值 | 调用点 | 口径特征 |
    |---|---|---|
    | `"submit"` | `delivery/submit.py`（两处） | ST mask 开、分段物化、因子自身 freq。**交付权威口径** |
    | `"pool_screen"` | `scripts/engine_gate_full_pool.py` | ST mask 关、全量物化、读因子 `rebalance_freq`。仅排序探索 |
    | `"ml_gate"` | `scripts/train_ml_composite.py` | ML 组合门禁（`--gate-amount-q 0`、top_n 10、日频） |
    | `"ab_4variants"` | 四口径消融（V0/V1/V2/V3，见 docs §54/§57） | 同因子同窗口跑四档，用于量口径 spread |
    | `"probe_rescan"` | `scripts/probe_amount_q_gate.py` 等探针重扫 | 只改单参数（如 `amount_q`）的重扫 |
    | `"eval_plugin"` | `evaluation/plugins.py` 多频率稳健性插件 | 同因子跑多 freq，产出 `_BASE_METRICS` 的一项 |
    | `"engine_preview"` | `mining/eval/service.py` 挖掘循环预览 | 实时预览，非交付判定 |
    | `"recheck"` | `scripts/recheck_engine_gate.py` | 存量 registry 按新门槛重检 |
    | `"baseline"` | `scripts/alpha158_baseline.py` | 外部因子集对照 |
    | `"combo_scan"` / `"subset_scan"` | `scripts/scan_factor_combos.py` / `scan_factor_subsets.py` | 组合与子集扫描 |
    | `"ml_exec_select"` | `scripts/select_ml_exec_params.py` | ML 执行参数选择 |
    | `"ml_sensitivity"` | `scripts/train_ml_composite.py --sensitivity-top-n/--sensitivity-bands` | 超参敏感性表的单臂（同一分数、同一窗口，只改 `top_n`/`no_trade_band`；docs §70.241） |
    | `"unknown"` | 未声明（旧脚本、临时探针） | **出现即表示该数字不可追溯来源**，审计时应视为缺陷 |

    > **2026-12 补记（缺陷 CQ）**：原注释只列 4 个值，实际代码里已有 6 个（漏
    > `ml_gate` / `ab_4variants` / `probe_rescan`），且 `"promote_replay"` 描述的
    > `scripts/promote_candidates.py` **根本不调用 `run_engine_gate`**（只跑
    > stage_two），该值从未被产出。同时 12 处调用里有 **9 处未传**，其中
    > `evaluation/plugins.py` 与 `eval/service.py` 是生产链路 —— 即生产代码算出的
    > `engine_gate` 数字在生产链路上是 `unknown`。本轮已全部补齐并删除悬空值。

    标签是**纯诊断元数据**，不参与任何判定（不改 `passed` / `fail_reasons` /
    `thresholds`）。`ruler` 里同时落本次实际生效的 `freq` / `amount_q` /
    `min_daily_overlap`，以及调用方用 `ruler_extra` 补的物化/掩码信息。

    ## nav_out_path：把净值序列落盘（docs §42.4，缺陷 BE）

    历史 88 个 `report.json` **一个都没存净值序列**，只存 `metrics` 点估计。
    后果是任何口径变更（累计超额、月度胜率、超额回撤、置信区间）都无法对
    历史 run 回算，换判据就必须全量重跑——而重跑又会引入新的口径漂移，于是
    永远做不了「同一批 run 在不同判据下的对比」。qlib/MLflow 的做法是反的：
    一次回测把净值/持仓/成交/参数全部落盘，之后所有分析都在落盘产物上重算，
    永不重跑。

    本参数给出落盘出口：传路径就写一份 parquet（`date`/`nav`/`bench` 三列，
    183 天约 5 KB），并把路径落到返回值 `nav_path`，同时进 `ruler`。不传则
    完全不写文件，行为与旧版一致。

    **写盘失败不影响裁决**——只记 `nav_path=None` 与 `nav_write_error`，
    因为落盘是附加能力，不能反过来让一次成功的回测变成失败。
    """
    policy = dict(policy or {})  # 副本：缺键回落写回不得污染调用方传入的配置（审计 F-040）
    # 调用方**自己**给的值（合并前快照，缺陷 GK：eval_params 要靠它标口径来源）。
    # 缺陷 HY 补充：这张快照必须覆盖**所有**键、且在下面那批 `policy[k] = 生效值`
    # 写回**之前**取——否则写回会让每个键看起来都像「调用方显式给的」，
    # `*_source` 标签全部失真（第一版就是这么错的，被 GK 的回归测试逮住）。
    _explicit_policy_keys = {k for k, v in policy.items() if v is not None}
    # 调用方**自己**给的值（合并前快照，缺陷 GK：eval_params 要靠它标口径来源）
    _buffer_ratio_raw = policy.get("buffer_ratio")
    _no_trade_band_raw = policy.get("no_trade_band")
    # 缺陷 GN（docs §70.115）：基准侧的两个口径同样要「谁给的」才判得出标签
    _bench_basis_raw = policy.get("bench_basis_cash")
    _adjust_ca_raw = policy.get("adjust_corporate_actions")
    # 合并 EngineGateCriteria 默认值：旧 spec 文件无 buffer_ratio/no_trade_band 等新字段，
    # 用默认值回落保证 P1-3 默认启用（预演与终审同口径）。
    from alphaagent.factor.mining.delivery.delivery_criteria import (
        DeliveryCriteria,
        EngineGateCriteria,
    )
    _eg_default = EngineGateCriteria()
    # 缺陷 GK（docs §70.114）：调仓口径两个旋钮的回落真源是**配置中心常量**
    # （`trading_config.BACKTEST_*`，缺陷 FB 定的量产口径），不是 `EngineGateCriteria()`
    # 的类默认——后者只是 spec 渲染用的第二份副本，两处 0.50/0.25 靠「碰巧相等」
    # 维持（纪律 85）。改配置中心而门禁不动 = 页面/门禁再次分家（FB 的起因）。
    for _f in ("enforce_nav_gates", "enforce_turnover_gate"):
        if _f not in policy:
            policy[_f] = getattr(_eg_default, _f)
    if "buffer_ratio" not in policy:
        policy["buffer_ratio"] = trading_config.BACKTEST_BUFFER_RATIO
    if "no_trade_band" not in policy:
        policy["no_trade_band"] = trading_config.BACKTEST_NO_TRADE_BAND
    # 缺陷 GN（docs §70.115）：**基准的口径与基准的数字都要跟着裁决走**。
    #
    # 修前这条链路上一个都没有：
    #   · `bench_basis_cash` 从没传给 `run_backtest`，靠的是引擎形参默认 `"close"`
    #     （EJ 定的 c2c，与净值同估值边界）；`adjust_corporate_actions` 同样靠默认
    #     `True`（EC/§70.52）⇒ 读数今天是碰巧对的，改配置中心（`trading_config.
    #     BACKTEST_BENCH_BASIS_CASH` / `BACKTEST_ADJUST_CORPORATE_ACTIONS`，页面与
    #     模拟盘都读它）而门禁不动 —— 与缺陷 GK 完全同族（纪律 85/86），只是这次
    #     「碰巧一致」的是基准而不是调仓带。
    #   · 两个标签在 `eval_params` / `ruler` 里都不存在（`grep bench_basis
    #     engine_gate.py` 修前只有一句注释），于是「这条超额是 o2o 还是 c2c 算的」
    #     在归档里**无法回答**——而 o2o→c2c 能让 σ(超额) 差 32.84%/年、短窗几何
    #     年化差 13.8pp（§70.62），不是小数。
    # `None` 视为未配置（与 buffer_ratio 同语义）；`"open"` 与 `False` 是**有意义的
    # 取值**（复现旧口径），不能用 `or` 吃掉（AGENTS 红线 2）。
    _bench_basis = str(
        trading_config.BACKTEST_BENCH_BASIS_CASH
        if _bench_basis_raw is None
        else _bench_basis_raw
    )
    _adjust_ca = bool(
        trading_config.BACKTEST_ADJUST_CORPORATE_ACTIONS
        if _adjust_ca_raw is None
        else _adjust_ca_raw
    )
    policy["bench_basis_cash"] = _bench_basis
    policy["adjust_corporate_actions"] = _adjust_ca
    # 执行换手硬门缺键回落默认分档值（2026-09-22：engine_gate 此前对换手
    # 零约束——诊断仅记录不裁决；显式未配置也必须有约束，否则旧 spec 绕过）。
    # 注意回落走 turnover_gate_limit 而非 engine_gate.max_avg_daily_turnover：
    # 后者在未派生的 defaults() 里是 None（spec 层不物化，见 defaults() 注释）。
    # 2026-10-26 ML 终局口径：enforce_turnover_gate=False（默认）时不物化门值，
    # 下游换手判定整段跳过（避免 thresholds JSON 出现 Infinity）。
    #
    # 2026-12-05 修缺陷 BI：门控条件此前写的是 `_eg_default.enforce_turnover_gate`
    # （EngineGateCriteria() 的**类默认**，恒 False），不是调用方传进来的值。
    # 后果：调用方显式传 enforce_turnover_gate=True，下面 :503 那道判定虽然进去了，
    # 但 max_avg_daily_turnover 没被物化（仍是 None），判定自己 return 掉——
    # **开关传了不生效**，除非另外手写 max_avg_daily_turnover。
    # 现已改为读 policy（上方 :259 的合并循环已保证该键存在）。
    #
    # 2026-12-05 修缺陷 BJ：回落值此前写 `DeliveryCriteria.defaults().turnover_gate_limit`，
    # 那个 property 读的是**它自己**的 engine_gate.freq（weekly → 0.65），完全不看
    # 本次调用的 policy["freq"]。于是 policy 写 freq="monthly" 也拿到 0.65，monthly
    # 该有的 0.80 永远取不到——「按频率分档」这个设计实际上只在 freq 恰好等于
    # DeliveryCriteria 默认值时才成立。现改为按本次 policy["freq"] 查同一张分档表。
    if policy.get("max_avg_daily_turnover") is None:
        if policy.get("enforce_turnover_gate", _eg_default.enforce_turnover_gate):
            _to_by_freq = DeliveryCriteria.defaults().candidate.turnover_thresholds_by_freq or {}
            _to_freq = str(policy.get("freq") or "").strip().lower()
            # 频率不在分档表里时不猜：用表里最宽的值（monthly 档）保守放行，
            # 而不是静默套一个与本次 freq 无关的固定数。
            policy["max_avg_daily_turnover"] = float(
                _to_by_freq.get(_to_freq)
                if _to_by_freq.get(_to_freq) is not None
                else (max(_to_by_freq.values()) if _to_by_freq else 0.80)
            )
    from core.assets import get_execution_profile
    from core.engine import run_backtest

    scores = pd.Series(np.asarray(factor_values, dtype=np.float64), index=panel.index) * float(direction)

    if engine_frame is None:
        engine_frame = panel_to_engine_frame(panel, asset_type=asset_type)

    # 流动性硬过滤（2026-08 审计）：Top2% 尾部会选中日均成交额仅数万元的
    # 僵尸微盘，参与率预算连一手都买不起 → 大面积拒单 + 现金闲置 80%+。
    # 低于 min_am20_yuan 的 (date, code) 打分置 NaN，交由引擎 eligible 过滤剔除。
    min_am20 = float(policy.get("min_am20_yuan", 0) or 0)
    if min_am20 > 0 and not engine_frame.empty:
        am_key = pd.MultiIndex.from_arrays(
            [pd.to_datetime(engine_frame["date"]), engine_frame["code"].astype(str)],
            names=["datetime", "instrument"],
        )
        am_long = pd.Series(engine_frame["am20"].to_numpy(dtype=np.float64), index=am_key)
        am_aligned = am_long.reindex(scores.index)
        scores = scores.mask(am_aligned < min_am20)

    wide = scores.unstack("instrument")
    codes = [str(c) for c in wide.columns]
    # 可买板块集合（缺陷 HD，docs §70.131）：见 `_filter_codes_by_board`。
    codes, _board, _allowed_boards = _filter_codes_by_board(codes, policy)

    # 选股模式：支持固定 top_n 或动态百分比 top_pct。
    # 默认用动态百分比（selection_pct=0.02 ≈ A股 5000 只的 2% ≈ 100 只），
    # 停牌/涨跌停导致当曰候选池缩小时自动适配，避免固定 N 选到不可交易的尾部股票。
    selection_mode = str(policy.get("selection_mode", trading_config.SELECTION_MODE))
    selection_pct = float(policy.get("selection_pct", trading_config.GATE_SELECTION_PCT))
    top_n_fixed = int(policy.get("top_n", trading_config.GATE_TOP_N))
    # 硬换手上限（docs §70.32 / 缺陷 DZ）。缺键 ⇒ 回落配置中心默认（当前 0=不限）。
    # 注意不能用 `policy.get(...) or 默认`：`0` 在这里是**有意义的取值**（不设限），
    # `or` 会把它当成缺省，缺陷 AT/DY 都是同一类「把 0 当 None」的自伤。
    _max_swaps_raw = policy.get("max_swaps")
    _max_swaps = int(
        trading_config.GATE_MAX_SWAPS if _max_swaps_raw is None else _max_swaps_raw
    )
    # 选股池是否剔除 ST（缺陷 GG，docs §70.109）。与上面同一个理由：`False` 是有意义
    # 的取值（复现历史口径），不能用 `or` 回落。
    _exclude_st_raw = policy.get("exclude_st")
    _exclude_st = bool(trading_config.BACKTEST_EXCLUDE_ST
                       if _exclude_st_raw is None else _exclude_st_raw)
    # 选股池价格上界（缺陷 HS，docs §70.143）。与 `exclude_st` 同一性质：`0.0` 是
    # 有意义的取值（不过滤，复现 2026-12-12 之前的门禁读数），不能用 `or` 回落。
    _price_ceiling_raw = policy.get("price_ceiling")
    _price_ceiling = float(trading_config.GATE_PRICE_CEILING
                           if _price_ceiling_raw is None else _price_ceiling_raw)
    # 调仓口径两个旋钮（缺陷 GK，docs §70.114）：缺键 = 量产口径（配置中心常量），
    # 不是字面 0.0。`None` 判缺、`0.0` 是值——不用 `or`。
    _buffer_ratio = float(
        trading_config.BACKTEST_BUFFER_RATIO
        if _buffer_ratio_raw is None else _buffer_ratio_raw
    )
    _no_trade_band = float(
        trading_config.BACKTEST_NO_TRADE_BAND
        if _no_trade_band_raw is None else _no_trade_band_raw
    )

    try:
        bt_kwargs: dict[str, Any] = dict(
            codes=codes,
            factor="pred",
            ascending=False,
            start=str(val_start),
            end=str(val_end),
            capital=float(policy.get("capital", trading_config.GATE_CAPITAL)),
            top_n=top_n_fixed,
            freq=str(policy.get("freq", trading_config.GATE_FREQ)),
            warmup_days=25,
            external_scores=wide,
            slippage_bps=float(policy.get("slippage_bps", trading_config.GATE_SLIPPAGE_BPS)),
            max_participation=float(policy.get("max_participation", trading_config.GATE_MAX_PARTICIPATION)),
            selection_mode=selection_mode,
            selection_pct=selection_pct,
            # P1-3 buffer zone + no-trade band（spec §4.3）。
            # 缺陷 GK（docs §70.114）：缺键回落值曾是字面 `0.0`，而不是配置中心常量
            # `BACKTEST_BUFFER_RATIO=0.50` / `BACKTEST_NO_TRADE_BAND=0.25`（缺陷 FB 定
            # 的量产口径）。于是**同一个 `run_engine_gate`，policy 里带这两个键（submit
            # 走 `criteria.engine_gate_dict()`）就是严格靠上量产口径，不带就是严格
            # top-N 每次重排**——批量重采脚本 / 因子评估插件的引擎腿都属于后者，
            # 实测同因子两套规则年化差 3~14pp（FB 三窗 +14.41/+3.76/+3.21pp）。
            # 同时去掉 `or`：`0.0` 是**有意义的取值**（复现旧读数），会被 `or` 当缺省
            # 吃掉（AGENTS 红线 2，与上面 max_swaps / exclude_st 同族）。
            buffer_ratio=_buffer_ratio,
            no_trade_band=_no_trade_band,
            # 硬换手上限（docs §70.32 / 缺陷 DZ）：0 = 不限，与历史口径逐位一致。
            max_swaps=_max_swaps,
            # 选股池剔除 ST（缺陷 GG，docs §70.109）。本链路 `external_scores` 是模型
            # 原始分（`ruler_extra={"st_mask": False}`，即因子表达式不施加 ST 掩码），
            # 而实盘推分 `predict_ml_composite._apply_st_mask` 默认置 NaN ⇒ 门禁不剔
            # 就等于在量「实盘买不到的组合」。缺键回落配置中心默认（当前 True）。
            # 注意不用 `policy.get(...) or 默认`：`False` 是**有意义的取值**（缺陷 AT/DY）。
            exclude_st=_exclude_st,
            # 选股池价格上界（缺陷 HS，docs §70.143）。实盘推分只留当日 close ≤ 10 元的
            # 票（`predict_ml_composite._apply_low_price_floor`），门禁此前没有这一层
            # ⇒ 门禁超额的主语不是实盘池：raw top10 中 97.8% 的行被这条掩码剔掉，
            # 530 个共同交易日 top10 重合度中位 0.000。缺键回落配置中心默认（当前 10.0）。
            price_ceiling=_price_ceiling,
            # 基准估值边界与除权记账（缺陷 GN，docs §70.115）：显式传，不再靠引擎形参
            # 默认值「碰巧一致」。`bench_basis_cash="close"` ⇒ 基准与净值同边界（c2c）；
            # 传 "open" 即复现 §70.53 的 o2o 旧口径。
            bench_basis_cash=_bench_basis,
            adjust_corporate_actions=_adjust_ca,
        )
        # 流动性分位下限可显式覆盖：alpha 集中在低流动性尾部（实测 top10 的 am20
        # 中位 0.12~0.45 亿，而全市场 20% 分位阈值约 0.5 亿）。
        # 注意：引擎签名默认是 **0.3**（core/engine/config.py:161），不是 0.2——
        # 2026-12-03 审计前本注释误写 0.2，且 EngineGateCriteria 无此字段导致
        # 永远走默认（docs 12.14）。缺键/None 时沿用引擎默认，不改旧行为。
        if policy.get("amount_q") is not None:
            bt_kwargs["amount_q"] = float(policy["amount_q"])
        result = run_backtest(
            engine_frame,
            **bt_kwargs,
            execution_profile=get_execution_profile(asset_type),
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "enabled": True,
            "passed": False,
            "fail_reasons": ["engine_backtest_error"],
            "error": f"{type(exc).__name__}: {exc}",
            "metrics": {},
            # 失败也要带口径标签：否则「这批因子全挂」到底挂在哪条链路上
            # 又变成不可追溯（docs §33 缺陷 AF 的原病）。
            "ruler": _build_ruler(
                policy,
                ruler_source=ruler_source,
                ruler_extra=ruler_extra,
                val_start=val_start,
                val_end=val_end,
                n_folds=n_folds,
            ),
        }

    m = result.get("metrics") or {}
    reasons: list[str] = []
    thresholds: dict[str, Any] = {}

    # 收益回测门槛裁决开关（2026-12-05 翻回 True，推翻 2026-10-22 定调）：
    # False 时收益类判据仅记 thresholds 供诊断、不产生 fail_reasons（旧行为）；
    # True 时恢复净值裁决。翻回理由与 IS→OOS 实测见
    # EngineGateCriteria.enforce_nav_gates 的注释（唯一真源）。
    # 这里的 `.get` 默认必须与真源一致；判定侧不允许依赖未赋值的属性
    # （AGENTS.md「统一配置中心纪律」）。
    enforce_nav = bool(policy.get("enforce_nav_gates", True))

    # 两个净值真值（供判据与返回值共用）
    excess = m.get("超额年化")
    exc_sharpe = m.get("超额夏普")

    # 净值超额年化（vs 全市场等权基准，扣全费）。
    # 2026-12-05 起**默认降级为记录量**（缺陷 DQ，docs §70.21）：policy 里没有该键
    # （或为 None）时不裁决，但 thresholds 必须显式写 None——让「没检查」与
    # 「检查通过」在产物里可区分（缺陷 BQ/BQ 的教训）。显式写数字才恢复硬门。
    #
    # 【为什么】该量在 1.98 年裁决窗口的 SE ≈ 38pp，阈值 3% 只有 0.08 个标准误；
    # 全池 151 个实测中位 −11.48%、最大 +63.26%，整条分布躺在 ±1SE 内 ⇒
    # 阈值切的是噪声。参数与证据见 EngineGateCriteria.min_excess_annual 注释。
    thresholds["min_excess_annual"] = policy.get("min_excess_annual")
    if thresholds["min_excess_annual"] is not None:
        thr = float(thresholds["min_excess_annual"])
        if enforce_nav and (excess is None or not np.isfinite(float(excess)) or float(excess) < thr):
            reasons.append("excess_annual")

    # 超额夏普（active NAV 口径）：替代旧的绝对夏普门——样本含熊市时
    # 绝对收益/绝对夏普门会把所有因子拒之门外，与 alpha 无关。
    # 2026-12-05 起同样**默认降级为记录量**（缺陷 DQ）：该量在 T=1.98 年的
    # Lo(2002) SE = 0.754，阈值 0.5 只有 0.33 个标准误，2SE 噪声底 1.5~1.85，
    # 而全池四角实测最大值仅 1.358 ⇒ 没有一个因子能触及噪声底。
    thresholds["min_excess_sharpe"] = policy.get("min_excess_sharpe")
    if thresholds["min_excess_sharpe"] is not None:
        thr = float(thresholds["min_excess_sharpe"])
        if enforce_nav and (exc_sharpe is None or not np.isfinite(float(exc_sharpe)) or float(exc_sharpe) < thr):
            reasons.append("excess_sharpe")

    # 兼容旧键：显式提供时仍按旧口径检查（默认 spec 已不含它们）
    annual = m.get("年化收益")
    if policy.get("min_annual_return") is not None:
        thr = float(policy["min_annual_return"])
        thresholds["min_annual_return"] = thr
        if enforce_nav and (annual is None or not np.isfinite(float(annual)) or float(annual) < thr):
            reasons.append("annual_return")
    sharpe = m.get("夏普")
    if policy.get("min_sharpe") is not None:
        thr = float(policy["min_sharpe"])
        thresholds["min_sharpe"] = thr
        if enforce_nav and (sharpe is None or not np.isfinite(float(sharpe)) or float(sharpe) < thr):
            reasons.append("sharpe")

    drawdown = m.get("最大回撤")
    # 绝对回撤 2026-12-05 起**默认降级为记录量**（缺陷 DM，docs §70.14）：policy 里
    # 没有该键（或为 None）时不裁决，但 thresholds 必须显式写 None——让「没检查」
    # 和「检查通过」在产物里可区分（缺陷 BQ 的教训）。显式写数字才恢复硬门。
    thresholds["max_drawdown"] = policy.get("max_drawdown")
    if thresholds["max_drawdown"] is not None:
        max_dd = float(thresholds["max_drawdown"])
        if enforce_nav and (drawdown is None or not np.isfinite(float(drawdown)) or abs(float(drawdown)) > max_dd):
            reasons.append("max_drawdown")

    # ── 折数下限（docs §50，缺陷 CA）────────────────────────────────────
    # n_folds 由调用方（train_ml_composite）传入；单因子链路不传则跳过。
    # 不传 ≠ 折数充足，只是「本链路没有 fold 概念」。所以要同时把
    # n_folds 记进 thresholds，让「没检查」和「检查通过」在产物里可区分
    # ——这正是缺陷 BQ（passed 无版本标记）的教训。
    min_folds = policy.get("min_folds")
    thresholds["min_folds"] = min_folds
    thresholds["n_folds"] = n_folds
    if min_folds is not None:
        _mf = int(min_folds)
        if n_folds is None:
            # 配了下限但调用方没传折数：不能默认通过，否则这道门永远不生效。
            reasons.append("folds_unknown")
        elif int(n_folds) < _mf:
            reasons.append("insufficient_folds")

    from alphaagent.factor.metrics import topn_selection_overlap
    selection_pct_val = float(policy.get("selection_pct", trading_config.GATE_SELECTION_PCT)) if selection_mode == "top_pct" else None
    overlap = topn_selection_overlap(
        scores,
        top_n=top_n_fixed if selection_mode != "top_pct" else None,
        selection_pct=selection_pct_val,
        rebalance=str(policy.get("freq", trading_config.GATE_FREQ)),
    )
    min_overlap = float(policy.get("min_daily_overlap") or 0)
    thresholds["min_daily_overlap"] = min_overlap
    if min_overlap and (not np.isfinite(overlap) or overlap < min_overlap):
        # 命名纠偏：该检查实为持仓重叠率（选股稳定性），与尾部风险无关——
        # 旧名 tail_stability 曾让使用者误判为回撤/尾部问题
        reasons.append("hold_overlap")

    # ── 现金拖累 / 执行诊断（2026-08 审计新增）──
    # 利用 run_backtest 现成的 cash_history/rejections/trades 输出定位
    # "理想毛超额为正但净值大幅落后"的执行侧原因：
    # - avg_invested_ratio 长期 < 1 ⇒ 资金没打满（流动性/参与率/现金模式限制）
    # - rejections 数量大 ⇒ 大量订单被拒（涨跌停/停牌/参与率）
    diag: dict[str, Any] = {
        "avg_invested_ratio": None,
        "min_invested_ratio": None,
        "days_below_half_invested": None,
        "n_rejections": 0,
        "top_rejection_reasons": {},
        "avg_num_hold": None,
        # 换手三键（缺陷 GR）：键名带单位，三个量互不相同，**必须同时报**。
        "avg_daily_turnover": None,
        "avg_daily_turnover_source": None,
        "avg_daily_turnover_flag": None,
        "n_trading_days": 0,
        "n_rebalances": 0,
        # 滚动多窗口回撤（docs §34，缺陷 AM 的对照诊断）：
        # 单段 max_drawdown 对窗口选择极度敏感（val 段 dd 分布 min 0.3389、
        # 门槛 0.30 落在支撑集外 ⇒ 100% 拒绝；OOS 段中位 0.2273 ⇒ 只拒 4/38）。
        # 这里**只测量、不裁决**——先把分布测出来，验证它对 OOS 的判别力，
        # 再决定是否提升为门槛。窗口/步长按交易行计（120 ≈ 半年 / 20 ≈ 一月）。
        "dd_rolling": None,
        # 不做年化的超额描述（docs §40/§41 缺陷 BC 的替代判据）：
        # 累计超额 / 超额最大回撤 / 月度超额胜率 / 覆盖月数。同样只测量不裁决。
        "excess_profile": None,
    }
    # 口径登记表的两个规范键从登记表派生（纪律 89/90：手写白名单必漏第 N+1 个；
    # 登记表有「落库 / 排序 / 显示 / 导出」四个消费者，键名只能有一处真源）。
    # 只占位不算来源：`*_source` 在真正算出值时才写（否则「没量到」会带来源标签）。
    for _tk, _tlabel, _ in ENGINE_TURNOVER_CALIBERS:
        diag.setdefault(_tk, None)
    # 提到 try 外面：下面 _build_ruler 与 nav 落盘都要用它们算（docs §41/§42），
    # 而 try 有任何异常时它们就没定义。
    nav_bt: Any = None
    bench_bt: Any = None
    try:
        nav_bt = result.get("nav")
        cash_hist = result.get("cash_history") or []
        cap_bt = float(result.get("capital") or 0) or 1.0
        if nav_bt is not None and len(cash_hist):
            nav_vals = np.asarray(nav_bt, dtype=np.float64)[: len(cash_hist)]
            ratios = []
            for i, eq_ratio in enumerate(nav_vals):
                eq_value = float(eq_ratio) * cap_bt
                if eq_value > 0:
                    ratios.append(1.0 - float(cash_hist[i]) / eq_value)
            if ratios:
                arr_r = np.asarray(ratios, dtype=np.float64)
                diag["avg_invested_ratio"] = round(float(arr_r.mean()), 4)
                diag["min_invested_ratio"] = round(float(arr_r.min()), 4)
                diag["days_below_half_invested"] = int((arr_r < 0.5).sum())
        rej = result.get("rejections") or []
        diag["n_rejections"] = len(rej)
        reason_counts: dict[str, int] = {}
        for rj in rej:
            key = str(rj.get("reason") if isinstance(rj, dict) else rj)[:48]
            reason_counts[key] = reason_counts.get(key, 0) + 1
        diag["top_rejection_reasons"] = dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])[:5])
        tr = result.get("trades")
        if tr is not None and len(tr):
            if "num_hold" in getattr(tr, "columns", ()):
                diag["avg_num_hold"] = round(float(pd.to_numeric(tr["num_hold"], errors="coerce").mean()), 1)
            # ── 换手三键（缺陷 GR）──────────────────────────────────────
            # 算式见 `turnover_caliber_diag`：trades 行只在调仓日，故
            # `mean(turnover)` 是「每次调仓」而非「日均」，两者差一个持有期。
            _n_days = int(len(nav_bt)) if nav_bt is not None else 0
            if not _n_days:
                _n_days = len(cash_hist) or int(len(tr))
            diag.update(turnover_caliber_diag(tr, _n_days))
        # 滚动回撤：用同一条 nav 序列，与上面的单段 drawdown 完全同源，
        # 保证两个数字可比。cap 上限防止 nan 混入（rolling_drawdown_stats 内部已滤）。
        if nav_bt is not None:
            diag["dd_rolling"] = rolling_drawdown_stats(nav_bt)
        # 不做年化的超额描述量（docs §40/§41，缺陷 BC/BD 的替代判据）。
        # 超额年化被窗口放大（183 天指数 2.00、92 天 3.94）：同一条净值在
        # 183 天窗口报 −28.48%、在 730 天报 −8.07%，差 20.4pp；而累计超额
        # 两窗口分别是 −16.47% / −16.44%，只差 0.03pp。所以这组指标专门
        # 用来做**跨窗口可比的描述**，不进 pass/fail 裁决。
        bench_bt = result.get("bench")
        if nav_bt is not None and bench_bt is not None:
            diag["excess_profile"] = compute_excess_profile(nav_bt, bench_bt)
        # 缺陷 HJ（§70.135）：基准分母口径双参照 —— 「全池等权」与「可买集合等权」
        # 并列报出，**不合成一个数**（纪律 125）。`bench_bt` 一步不改，存量读数逐位不变。
        diag["bench_scope_compare"] = bench_scope_diag(
            nav_bt, bench_bt, result.get("bench_candidates"))
    except Exception as exc:  # noqa: BLE001
        diag["error"] = f"{type(exc).__name__}: {exc}"

    # ── 超额回撤门槛（2026-12-05，docs §70.12，缺陷 DM 的替换方案）──────────
    # 绝对回撤 `max_drawdown` 不是独立风险量：它与 `-年化/卡玛` 恒等（§66），
    # 收益当量（与超额 Spearman +0.58），且门槛 0.30 落在支撑集内 —— 实测全池
    # 净挡 37/151，被它单独挡下的超额中位 **+22.00%** 高于放行的 +19.33%。
    # 真正对应风险的是 active_nav 的回撤（跑输基准的失血幅度），不年化、跨窗口
    # 可比。默认 None = 不启用（阈值必须先测分布再定，见 DeliveryCriteria 注释）。
    #
    # 取值口径：用 `abs()`，与 `max_drawdown` 同形（门槛写正数 0.20 表示 20%）。
    # 数据缺失（无 bench / diag 异常）时**判失败**而不是跳过——「量不到风险」
    # 不能等价于「风险达标」，这是缺陷 AT（只看诊断不裁决）的教训。
    _max_exc_dd = policy.get("max_excess_drawdown")
    thresholds["max_excess_drawdown"] = _max_exc_dd
    if _max_exc_dd is not None and enforce_nav:
        _ep = diag.get("excess_profile") or {}
        _exc_dd = _ep.get("超额最大回撤")
        if _exc_dd is None or not np.isfinite(float(_exc_dd)) or abs(float(_exc_dd)) > float(_max_exc_dd):
            reasons.append("excess_drawdown")

    # 执行可行性硬门：平均仓位利用率过低说明大量目标单被拒、现金闲置，
    # 此时的净值超额被踏空损耗污染，不可作为因子质量的裁决依据。
    min_inv = float(policy.get("min_invested_ratio") or 0)
    if min_inv > 0:
        thresholds["min_invested_ratio"] = min_inv
        avg_inv = diag.get("avg_invested_ratio")
        if avg_inv is None or not np.isfinite(float(avg_inv)) or float(avg_inv) < min_inv:
            reasons.append("execution_infeasible")

    # 执行换手硬门（2026-09-22）：回测**日均**执行换手上限。此前换手
    # 仅诊断记录不裁决（slippage=0 成本惩罚也≈0），engine_gate 对换手零约束。
    # 数据缺失（无 trades/diag 异常）不拦，仅在值可得且超标时裁决。
    # 2026-10-26 ML 终局口径：enforce_turnover_gate=False（默认）时整段跳过——
    # 单因子换手交给 ML 组合层消化，不再阻断晋升；回测照跑仅诊断。
    #
    # 口径（缺陷 GR，2026-12-09）：这里比的是**每个交易日**的单边换手
    # （`avg_daily_side_turnover`），因为门槛真源 `turnover_gate_limit` /
    # `candidate.max_avg_daily_side_turnover` 本身就是日频档位（daily 0.5 / weekly 0.65，
    # 见 delivery_criteria.turnover_gate_limit）。修前读的是 `avg_daily_turnover`，
    # 而那个键是「每次调仓」的均值（trades 行只出现在调仓日）⇒ 低频档上
    # 「0.9/次」会被当成「0.9/日」顶爆 0.5 的门（weekly 约差 5 倍）。
    if policy.get("enforce_turnover_gate", _eg_default.enforce_turnover_gate):
        max_avg_to = policy.get("max_avg_daily_turnover")
        if max_avg_to is not None:
            thresholds["max_avg_daily_turnover"] = float(max_avg_to)
            avg_to = diag.get("avg_daily_side_turnover")
            thresholds["max_avg_daily_turnover_caliber"] = (
                "per_trading_day" if avg_to is not None else "unavailable")
            if avg_to is None:
                # 纪律 95：缺量就显式留空 + 告警，**不拿每次调仓值顶日频**
                # （两者的差是持有期倍数，顶上去等于偷偷改阈值）。
                logger.warning(
                    "缺陷 GR：换手门已启用但算不出日频换手（diag.avg_daily_side_turnover=None，"
                    "退化键 avg_daily_turnover=%s 是每次调仓口径），本门的换手裁决跳过",
                    diag.get(LEGACY_ENGINE_TURNOVER_KEY),
                )
            elif np.isfinite(float(avg_to)) and float(avg_to) > float(max_avg_to):
                reasons.append("high_turnover")

    # 评估口径参数留痕（2026-12-05，docs §25.4）：同一批因子在 registry 原生口径
    # 与批量重采口径下，超额中位差 12.77pp、符号一致率仅 58.6%（rho +0.4577）。
    # 根因无法反推，因为旧产物只存结果不存参数。这里把影响净值结果的执行参数
    # 全量落进返回值，让「这个数字是在什么口径下算出来的」可追溯、可复现。
    #
    # 缺陷 HY（docs §70.148，纪律 102/116）：修前这里是**手挑的 `_RESULT_AFFECTING`
    # 十四元组**，从 `policy` 里取键 ⇒ 只要有一个引擎旋钮没被想进这个元组，它就从
    # 归档里消失，而且**事后无法判断该数在哪个口径下算的**。这不是假设：同一个
    # 元组已经补过三次（GK 补 `buffer_ratio`/`no_trade_band`、GN 补
    # `bench_basis_cash`/`adjust_corporate_actions`，每次都是「发现某条净值差异反推不了
    # 才补一行」）。而修前仍然缺 **`max_swaps`（§70.39：=1 等于冻结组合，超额 −25.52pp）、
    # `exclude_st`（§70.109 GG：超额差 13.86~29.19pp）、`price_ceiling`（§70.143 HS：
    # raw top10 里 97.8% 的行被它剔掉）、`warmup_days`** 四个真的改变净值的键
    # ——它们都在 `bt_kwargs` 里，只是没在元组里。
    # 正解不是再补四行，而是**让真源自己说话**：`bt_kwargs` 就是喂给 `run_backtest`
    # 的那一份，凡它带的键（除 `codes`/`factor`/区间/外部分数这类非口径输入）
    # 一律留痕，缺键回落值同样留痕并标来源 ⇒ 以后新增引擎旋钮自动进归档。
    eval_params = build_eval_params(
        bt_kwargs, policy, val_start, val_end, explicit_keys=_explicit_policy_keys
    )

    # 口径来源标签（docs §33/§36）。纯元数据，不参与判定——只回答「这个数出自
    # 哪条链路」。source 决定可信等级：submit 是交付权威，pool_screen 只能粗筛。
    # nav_days / excess_sharpe 取自本次回测真值，供回算夏普置信区间（docs §41）。
    # n 的定义与 compute_metrics 对齐：nav.dropna() 后 len(rets) = len(nav) - 1。
    _nav_days: int | None = None
    if nav_bt is not None:
        try:
            _n_valid = int(pd.Series(np.asarray(nav_bt, dtype=np.float64)).dropna().shape[0])
            _nav_days = max(_n_valid - 1, 0) or None
        except (TypeError, ValueError):
            _nav_days = None
    _ruler = _build_ruler(
        policy,
        ruler_source=ruler_source,
        ruler_extra=ruler_extra,
        val_start=val_start,
        val_end=val_end,
        nav_days=_nav_days,
        excess_sharpe=(m.get("超额夏普") if isinstance(m, dict) else None),
        n_folds=n_folds,
    )

    # 净值序列落盘（docs §42.4，缺陷 BE）。历史 88 个 report.json 零个存 nav，
    # 导致任何口径变更都必须全量重跑。这里给一个出口：传 nav_out_path 就写
    # date/nav/bench 三列 parquet（183 天约 5 KB），之后所有分析都能在落盘产物
    # 上重算。写盘失败只记录、不影响裁决——落盘是附加能力。
    _nav_path: str | None = None
    if nav_out_path is not None:
        try:
            _nav_s = pd.Series(nav_bt) if nav_bt is not None else pd.Series(dtype=float)
            _bench_s = pd.Series(bench_bt) if bench_bt is not None else pd.Series(dtype=float)
            _nav_df = pd.concat(
                [_nav_s.rename("nav"), _bench_s.rename("bench")], axis=1
            ).dropna(how="all")
            if len(_nav_df):
                _out = Path(nav_out_path)
                _out.parent.mkdir(parents=True, exist_ok=True)
                _nav_df.index.name = "date"
                _nav_df.to_parquet(_out)
                _nav_path = str(_out)
        except Exception as exc:  # noqa: BLE001
            diag["nav_write_error"] = f"{type(exc).__name__}: {exc}"
    diag["nav_path"] = _nav_path
    _ruler["nav_path"] = _nav_path
    # 选股池是否剔除 ST（缺陷 GG，docs §70.109）：必须与超额同框落盘，否则
    # 「剔除后超额腰斩」这件事在 report 里查不出来（与 `st_mask` 标签同一性质，
    # 纪律 CQ/CR/CE：任何改可买集合的开关都要落口径标签）。
    _ruler["exclude_st"] = bool(_exclude_st)
    # 可买板块集合（缺陷 HD，docs §70.131）：与 `exclude_st` 同一性质——改「可买集合」
    # 的开关必须随读数落盘，否则「主板池 vs 全板池」两条读数在 report 里长得一样。
    # 落 `board`（配置名）与 `boards`（展开后的板块元组），后者便于统计脚本直接过滤。
    _ruler["board"] = _board
    _ruler["boards"] = list(_allowed_boards)
    _ruler["n_codes_after_board"] = int(len(codes))
    # 选股池价格上界（缺陷 HS，docs §70.143）：与 `exclude_st` / `board` 同一性质——
    # 改「可买集合」的开关必须随读数落盘，否则「低价池 vs 全市场」两条读数在 report
    # 里长得一样（实盘池只留 close ≤ 10 元，两者 top10 名单重合度中位 0.000）。
    _ruler["price_ceiling"] = _price_ceiling
    # 调仓口径两个旋钮必须与超额同框落盘（缺陷 GK，docs §70.114；与 exclude_st /
    # bench_basis 同一性质，纪律 76/84）：`eval_params` 是「一次性评估参数」，
    # `ruler` 是「这把尺子长什么样」，两者都要有，否则 rollup 时读不到。
    _ruler["buffer_ratio"] = _buffer_ratio
    _ruler["no_trade_band"] = _no_trade_band
    # 基准口径两件套（缺陷 GN，docs §70.115）：与 `bench_annual` / `exclude_st` 同框，
    # 否则 rollup 时读得到「基准年化多少」却读不到「基准是哪个估值边界」。
    _ruler["bench_basis_cash"] = _bench_basis
    _ruler["adjust_corporate_actions"] = _adjust_ca
    # 缺陷 IA（docs §70.150）：上面这七行与 HY 是同一种病——**ruler 的引擎旋钮也是手挑的**。
    # `eval_params` 的真源已经是 `bt_kwargs`（HY），ruler 却还在逐个 `_ruler[...] = ...`，
    # 于是「新增一个改可买集合 / 改读数的引擎旋钮」时：eval_params 自动有、ruler 没有，
    # 而 rollup / 统计脚本读的是 ruler。
    # 这里把 ruler 的引擎旋钮同样从 `eval_params` 派生：**只补 ruler 还没有的键**，
    # 已有的键沿用上面的显式行（`bench_basis_cash` 是 `bench_basis` 的历史别名，
    # 不能改名，否则下游按老键读会静默拿 None）。两条路径不得漂移——
    # `tests/test_engine_gate_eval_params.py::test_ruler_and_eval_params_agree` 守着。
    for _k, _v in eval_params.items():
        if _k not in _ruler:
            _ruler[_k] = _v

    # 基准指标必须跟着裁决一起落盘（docs §47.2，缺陷 BU）。
    # core/engine/result.py:113 早就算出了 bench_metrics，但没有任何上游把它
    # 存下来 —— 88 个 report.json 零个能回答「这条超额是相对什么算的、对面
    # 年化多少」。后果：2024H2 的主评估窗口 bench 等权年化 +71.94%，33 个
    # run 里只有 8 个跑赢，超额中位 −17.48%，被读成「策略不行」；而同策略在
    # 基准公允的窗口（bench<20%）超额中位 +9.18%、56% 为正。差 32.7pp，
    # 比前面查到的任何配置缺陷（freq 15.18pp / ST 12.78pp / 物化 23.79pp）
    # 都大。所以基准的数字必须和超额一起出现，不能靠反推。
    _bench_metrics: dict[str, Any] | None = None
    if bench_bt is not None and len(bench_bt):
        try:
            _bench_metrics = dict(compute_metrics(pd.Series(bench_bt)))
        except Exception as exc:  # noqa: BLE001
            diag["bench_metrics_error"] = f"{type(exc).__name__}: {exc}"
    _ruler["bench_annual"] = (
        _bench_metrics.get("年化收益") if _bench_metrics else None
    )
    # 缺陷 HJ（§70.135）：分母口径差必须与 `bench_annual` 同框落盘，否则 rollup 时
    # 读得到「基准年化多少」却读不到「这个基准是不是可买集合」（与 exclude_st / board
    # / bench_basis 同一性质，纪律 76/84）。
    _scope = (diag.get("bench_scope_compare") or {}) if isinstance(diag, dict) else {}
    _ruler["bench_annual_candidates"] = _scope.get("candidates")
    _ruler["bench_scope_delta_pp"] = _scope.get("delta_pp")
    # 缺陷 HK（§70.136）：候选基准的**判据本身**改过——修前只带 `~isnan(fmat)`，
    # 修后补齐 `am20` 非缺 + `turn>0` + `amount_q` 分位下限。存量 run 的
    # `bench_annual_candidates` 是旧判据的读数，不能与新读数同表，故把口径名随读数落盘
    # （纪律 79：结构性口径差异必须显式，且随读数走）。
    _ruler["bench_candidates_scope"] = "fmat_nan+am20_nonnan+turn_gt0+amount_q"
    # 费用口径的**生效值**（缺陷 IB，docs §70.152）：`eval_params` / `ruler` 记的
    # `sell_cost` 是**入参**（万12.5 常数），而引擎在 `statutory_stamp_duty=True`
    # 时把它换成按日期解析的法定日程（2023-08-28 印花税减半 ⇒ 万7.5），
    # `statutory_fee_split=True` 时再拆成佣金/印花税/过户费三项。于是两条 run 的
    # 参数逐位相同、实际扣的钱不同，归档层却看起来一模一样 ⇒ 会被判成同口径。
    # 真源只能是**执行结果**（`result["fee_caliber"]` 由 `prepare()` 的返回值汇总，
    # 纪律 151），不能在这里用 policy/bt_kwargs 重算一遍。
    _fee_caliber = result.get("fee_caliber") if isinstance(result, dict) else None
    _ruler["fee_caliber"] = _fee_caliber
    if _fee_caliber is None:
        # 旧引擎 / 事件腿不产出该键：口径未知必须显式，不能静默当作「同口径」（纪律 79）。
        logger.warning("[engine_gate] 引擎未返回 fee_caliber，本次费用口径未知"
                       "（缺陷 IB，report.ruler.fee_caliber=None）")

    # 夏普的抽样误差与可判定性（docs §60，缺陷 CS）。
    #
    # Lo(2002) 正态假设下 SE = sqrt((1 + SR^2/2) / T)，于是
    #     t = SR / SE = SR*sqrt(T) / sqrt(1 + SR^2/2)
    # 对 SR 单调递增、上界是 sqrt(2T) —— **只由窗口长度决定，与策略好坏无关**。
    #
    # 这条上界此前没有被识别，导致 86 个历史 run 的 `t > 1.645` 数量为 0 被读成
    # 「策略不够好」，而实际是 73.3% 的 run 所在窗口数学上不可能显著
    # （T<=0.5 年时 t_max=1.00）。落盘 t_stat 与 t_max，让每一次判读都能看到
    # 「这次最多能到多少」，避免把 t=0.9 但上界 1.0 误读成「接近显著」。
    #
    # 与 ruler["excess_sharpe_se"] 的关系：那个是 _build_ruler 里按传入
    # nav_days 算的（可能为 None）；这里按本次回测真值算，两者同源同公式。
    _t_stat: float | None = None
    _t_max: float | None = None
    if _nav_days is not None and int(_nav_days) > 0 and exc_sharpe is not None:
        try:
            _esr_f = float(exc_sharpe)
            if np.isfinite(_esr_f):
                _ty = float(_nav_days) / 244.0
                if _ty > 0:
                    _se_f = np.sqrt((1.0 + _esr_f * _esr_f / 2.0) / _ty)
                    if _se_f > 0:
                        _t_stat = round(float(_esr_f / _se_f), 4)
                    _t_max = round(float(np.sqrt(2.0 * _ty)), 4)
        except (TypeError, ValueError):
            pass

    return {
        "enabled": True,
        "passed": len(reasons) == 0,
        "fail_reasons": reasons,
        "thresholds": thresholds,
        "diagnostics": diag,
        "ruler": _ruler,
        "bench_metrics": _bench_metrics,
        # 缺陷 HJ（§70.135）：候选池基准自己的指标也随读数走（缺则 None，不冒充）。
        "bench_candidates_metrics": result.get("bench_candidates_metrics"),
        "n_folds": n_folds,
        "metrics": {
            "annual_return": annual,
            "excess_annual": excess,
            "sharpe": sharpe,
            "excess_sharpe": exc_sharpe,
            "calmar": m.get("卡玛"),
            "win_rate": m.get("胜率"),
            "total_return": m.get("总收益"),
            "max_drawdown": drawdown,
            "daily_overlap": overlap,
            # docs §60：可判定性三件套。nav_days 是精确交易日数（历史 88 个
            # report.json 里 0 个有它，下游只能从 gate.window 日历天折算，
            # 折算会引入 ±1 交易日误差）。
            "nav_days": int(_nav_days) if _nav_days is not None else None,
            "t_stat": _t_stat,
            "t_max": _t_max,
        },
        "selection_mode": selection_mode,
        "selection_pct": selection_pct if selection_mode == "top_pct" else None,
        "top_n": top_n_fixed,
        "freq": str(policy.get("freq", trading_config.GATE_FREQ)),
        "window": {"start": str(val_start), "end": str(val_end)},
        "eval_params": eval_params,
    }
