"""底层读写：SQLite 优先 / JSON 回退。"""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import sqldb as pg
from ..jsonutil import json_safe
from ..store import DATA_DIR, normalize_universe
from .. import trading_config


PAPER_DIR = DATA_DIR / "paper"
PAPER_FILE = PAPER_DIR / "paper_store.json"

# 调仓规则口径（缺陷 GI）：模拟盘此前 **没有** `buffer_ratio` / `no_trade_band` 两个键，
# `{**DEFAULT_RISK, **risk_config}` 合并后恒为缺 ⇒ `rebalance._run_one_factor` 回落
# 0.0/0.0 = 严格 top-N、每次重排；而回测页与交付门禁（缺陷 FB / §70.62 头条 A/B）
# 默认是 0.50 / 0.25。**同一份参数、两套规则，读数还不带这条信息** ⇒ 模拟盘净值与
# 回测净值不可比，且谁都看不出来。
#
# 处置三条（缺一不可）：
#   ① `DEFAULT_RISK` 的默认**仍是 0.0**：模拟盘每次执行都「从起始日全量重放并整体重写
#      状态」，改默认会**重写已发出的历史成交**，那是改历史不是修缺陷。
#   ② **新账户**创建时写入量产口径（`NEW_ACCOUNT_RISK_CALIBER`）：新账户没有历史，
#      写入即对齐回测页默认，从此两边可比。
#   ③ `risk_caliber()` 把**生效口径 + 与回测页默认的差异**随读数返回（纪律 79：
#      结构性差异只能「显式 + 随读数走」，静默回落的后果是用户以为两个页面在讲同一件事）。
PAPER_CALIBER_KEYS: tuple[str, ...] = (
    "buffer_ratio",
    "no_trade_band",
    # 缺陷 GJ（§70.113）：下面三项此前**一个都没接进引擎**——`core/paper/` 全目录
    # grep `exclude_st` / `adjust_corporate_actions` / `bench_basis_cash` 命中 0，
    # 模拟盘吃的是引擎 dataclass 默认（False / True / "close"）。
    # `exclude_st` 恰好与页面默认（`BACKTEST_EXCLUDE_ST=True`）相反 ⇒
    # **模拟盘在实盘买不到的名字上建仓**（GG 四窗 A/B：超额差 −29.19/−12.22/−18.13/−13.86pp，
    # 4/4 同窗同号，最长 3.07 年窗 HAC t=−2.49）；另两项只是「碰巧一致」，
    # 账户想复现老读数而显式写 None/False 时同样被静默丢掉（纪律 63）。
    "exclude_st",
    "adjust_corporate_actions",
    "bench_basis_cash",
    # 缺陷 HF（§70.133）：**可买板块集合**此前不在任何链路上。交付门禁自 §70.131（HD）
    # 起默认 `GATE_BOARD="main"`（`core/boards.py` 是唯一真源），`trading_config` 的
    # 注释也声称「① 每周名单只出主板、② 实盘推分只推主板」——但真正被模拟盘执行的
    # 那条链路（`predict_ml_composite` → `pred_demo.parquet` → 本模块因子回放）**两个
    # 环节都不过滤板块**：实测 `pred_demo.parquet` 最后一日 2,077 只里有 **435 只非主板**
    # （创业板 381 + 科创板 54 = 21%）。⇒ 门禁买的池 ≠ 名单给的池，模拟盘会在回测从未
    # 买过的板块上建仓（20% 涨跌停带、注册制新股规则全不同）。
    # 登记进口径表的第二个理由同 GJ：账户想显式写 `"all"` 复现老读数时，缺登记就
    # 连告警都没有（纪律 63「有值 ≠ 生效」的反向：没入口 = 值被丢）。
    "board",
    # 缺陷 HI（§70.134）：**am20 流动性分位下限**。`DEFAULT_RISK["amount_q"]` 一直是
    # `trading_config.AMOUNT_Q=0.2`，而 AGENTS.md 定调的 ML 生产链路是
    # `--gate-amount-q 0`（alpha 尾部全在 am20 最低 20% 里）⇒ 模拟盘重放生产分数时
    # **每天把模型最爱的那一档剔掉**。此前 `PAPER_CALIBER_KEYS` 里没有这个键
    # ⇒ 按纪律 123，缺登记等于「这条差异永远不可能被报出来」。
    "amount_q",
    # 缺陷 HU（§70.144）：**选股池价格上界**。交付门禁自 HS（§70.143）起默认
    # `GATE_PRICE_CEILING=10.0`，页面/门禁/实盘推分三条链路都会把 `close > 10` 的
    # (date, code) 打分置 NaN；但**模拟盘因子回放**吃的是引擎 dataclass 默认
    # `price_ceiling=0.0`（= 不设上界）⇒ 同一份分数，页面/门禁买不到的票，
    # 模拟盘照买。这是纪律 145 的第三次命中（收窄必须同时存在于读数链路与下单链路），
    # 与 HF/GJ 同族：登记进口径表才可能被 `risk_caliber()` 报出来（纪律 123）。
    "price_ceiling",
    # 缺陷 HV（§70.145）：**硬换手上限**。页面 `BacktestRequest.max_swaps` 有入口、
    # 门禁 `bt_kwargs` 有透传、`engine_gate._RESULT_AFFECTING` 把它列进「会改读数」的
    # 名单，而模拟盘这条链路**连入口都没有**（账户存档写了也不生效）⇒ 纪律 63「有值 ≠
    # 生效」的又一次命中。注意它不是「省钱旋钮」：`=1` 等于冻结组合（§70.39，超额
    # −15.5~−25.5pp），所以这条差异必须能被 `risk_caliber()` 报出来（纪律 123）。
    "max_swaps",
    # 缺陷 MU（§70.231）：**单笔最低佣金**。`DEFAULT_RISK["min_commission"]=0.0` 而引擎
    # profile 是 5.0 ⇒ 修前新建股票账户的每笔成本都是「金额×费率」，5 万级小单因此被低估
    # 2~4 倍（实测同本金账户 7 中位 5.0000 元 / 账户 8 中位 1.2291 元，同一批单）。
    # 按纪律 123，缺登记 = 这条差异永远不可能被 `risk_caliber()` 报出来。
    "min_commission",
)

# 回测页/交付门禁的参照口径（唯一真源在 trading_config，不在这里重写字面量）。
BACKTEST_REFERENCE_CALIBER: dict[str, Any] = {
    "buffer_ratio": float(trading_config.BACKTEST_BUFFER_RATIO),
    "no_trade_band": float(trading_config.BACKTEST_NO_TRADE_BAND),
    "exclude_st": bool(trading_config.BACKTEST_EXCLUDE_ST),
    "adjust_corporate_actions": bool(trading_config.BACKTEST_ADJUST_CORPORATE_ACTIONS),
    "bench_basis_cash": str(trading_config.BACKTEST_BENCH_BASIS_CASH),
    # 缺陷 HF：交付门禁/回测页的可买板块集合，真源只有 `trading_config.GATE_BOARD`
    # （它自己从 `core.boards.BOARD_SETS` 取），这里不重写字面量（纪律 116）。
    "board": str(trading_config.GATE_BOARD),
    # 缺陷 HI：回测页 `/api/backtest/*` 的默认值同样是 `trading_config.AMOUNT_Q`
    # （三处请求模型都写 `amount_q: float = trading_config.AMOUNT_Q`）⇒ 参照值是 0.2，
    # 与 `DEFAULT_RISK["amount_q"]` 同值 ⇒ **登记它不改变任何存量账户的读数**。
    # 生产 ML 链路的 0.0 是**另一套参照**，见下面的 `PROD_REFERENCE_CALIBER`。
    "amount_q": float(trading_config.AMOUNT_Q),
    # 缺陷 HU（§70.144）：选股池价格上界，参照 = 页面/门禁的默认（HS 之后 10.0 元）。
    # 真源只有 `trading_config.GATE_PRICE_CEILING`，这里不重写字面量（纪律 116）。
    "price_ceiling": float(trading_config.GATE_PRICE_CEILING),
    # 缺陷 HV（§70.145）：页面/门禁的硬换手上限默认 0（= 不限），真源
    # `trading_config.GATE_MAX_SWAPS`（FB/FY 同一条纪律：口径数字只活在配置中心）。
    "max_swaps": int(trading_config.GATE_MAX_SWAPS),
    # 缺陷 MU（§70.231）：单笔最低佣金。参照 = 引擎 profile 的 5.0（真源
    # `trading_config.MIN_COMMISSION`）——页面请求模型经 `STOCK_PROFILE` 落到同一个数，
    # 所以这里登记它是**把模拟盘拉回同一把尺子**，而不是发明新口径。
    # 存量账户不受影响：`DEFAULT_RISK["min_commission"]` 仍是 0.0（= 历史重放口径），
    # 见下面 `DEFAULT_RISK` 里的注释（与 GI / HU / HV 同一条理由）。
    "min_commission": float(trading_config.MIN_COMMISSION),
}

# 生产（ML 组合）链路的参照口径（缺陷 HI，§70.134）：只登记**与页面/门禁默认刻意不同**
# 的那几个键，页面默认见 `BACKTEST_REFERENCE_CALIBER`。`amount_q` 的取值来自
# AGENTS.md 定调的 `--gate-amount-q 0`（真源 `trading_config.PROD_AMOUNT_Q`）。
# 一旦账户的生效值与这里不同，`risk_caliber()` 的 `prod_differences` 会显式带出
# 「这条净值曲线不是生产门禁的那套候选域」——纪律 79，差异只能显式 + 随读数走。
PROD_REFERENCE_CALIBER: dict[str, Any] = {
    "amount_q": float(trading_config.PROD_AMOUNT_Q),
}

# 新建账户默认写入的口径 = 回测页默认（存量账户不受影响，见上面 ①）。
NEW_ACCOUNT_RISK_CALIBER: dict[str, Any] = dict(BACKTEST_REFERENCE_CALIBER)

DEFAULT_RISK = {
    "buy_cost": trading_config.BUY_COST,
    "sell_cost": trading_config.SELL_COST,
    "spread_bps": 0.0,
    # 缺陷 MU（§70.231）：**默认 0.0 = 历史模拟盘重放口径**，与 GI / HU / HV 同一条理由——
    # 模拟盘每次执行都「从起始日全量重放并整体重写状态」，改这个默认会**重写已发出的历史成交**
    # （那是改历史，不是修缺陷）。新账户由 `NEW_ACCOUNT_RISK_CALIBER` 写成
    # `trading_config.MIN_COMMISSION`（5.0），旧账户重放逐位不变。
    # 注意 0.0 与 None 语义不同：0.0 会被 `rebalance` 显式传给引擎（覆盖 profile 的 5.0），
    # None 才会让 `prepare` 回落到 profile —— 所以这里**不能**改成 None。
    "min_commission": 0.0,
    "lot_size": trading_config.LOT_SIZE,
    "amount_q": trading_config.AMOUNT_Q,
    # 缺陷 HU（§70.144）：**默认 0.0 = 历史模拟盘重放口径（引擎 dataclass 默认）**，
    # 与 GI 同一条理由——改默认会重写已发出的历史成交。新账户由
    # `NEW_ACCOUNT_RISK_CALIBER` 写成量产口径 10.0，旧账户重放逐位不变。
    "price_ceiling": 0.0,
    # 缺陷 HV（§70.145）：**默认 0 = 引擎 dataclass 默认（不限换手）**，与 GI/HU
    # 同一条理由——改默认会重写已发出的历史成交。新账户由
    # `NEW_ACCOUNT_RISK_CALIBER` 写成 `GATE_MAX_SWAPS`（当前也是 0），旧账户逐位不变。
    "max_swaps": 0,
    "max_weight": 0.5,
    # 策略仓位（占账户总资产比例），剩余部分留现金/货基。
    # 这是唯一被实证有效的回撤控制手段：2026-11-29 实测 5 类内部择时门
    # （指数均线/宽度/风格动量/模型健康/成交额收缩）、4 种加权方式（逆波动/
    # 最小方差/低波子集）与分批建仓，全部劣于"同幅度直接降仓位"——降仓位
    # 是唯一让夏普单调上升（6 年 1.17→1.24、OOS 1.63→1.76）而回撤线性下降
    # 的机制。见 docs/drawdown_gate_research_20261129.md。
    # 1.0 = 满仓（向后兼容，历史账户行为不变）。
    "equity_weight": 1.0,
    # 反推仓位用的基准最大回撤：策略满仓口径的历史最大回撤（6 年真实成本）。
    # 仅用于 suggest_equity_weight()，不影响撮合。
    "hist_max_drawdown": 0.407,
    # 拒单顺延补位：某只标的因「买不起一手」被拒时，按候选全序顺延尝试下一只，
    # 直到买满目标只数。2026-11-29 实测这是**降仓位时的容量解药**：
    # 5 万本金 + top20 + 0.7 仓位时，每票预算约 1750 元、大量标的一手就超预算，
    # 不开补位实际仓位只有 64.6%（目标 70%），开补位后 71.8%。
    #   6 年：无补位 18.39%/夏普 1.012 → 有补位 22.18%/夏普 1.104
    #   OOS ：无补位  6.48%/夏普 0.498 → 有补位 10.98%/夏普 0.687
    # 满仓时几乎无影响（30.02% vs 29.98%），所以对满仓账户开它也是安全的。
    # 模拟盘默认开启；引擎默认仍为 False 以保持历史回测逐位可比。
    "reject_fallback": True,
    # 调仓规则口径：**默认 0.0 = 历史账户重放口径**，新账户由
    # NEW_ACCOUNT_RISK_CALIBER 覆盖成量产口径（缺陷 GI，见文件顶部注释）。
    "buffer_ratio": 0.0,
    "no_trade_band": 0.0,
    # 可买集合与记账口径（缺陷 GJ）：**默认值 = 引擎 dataclass 默认**，
    # 即「模拟盘历史上一直在用的那套」，所以登记这两个键不改变任何存量账户的读数
    # （登记的意义是让它可被 `risk_config` 覆盖 + 能被 `risk_caliber` 看见）。
    #   · `exclude_st=False`：历史模拟盘不剔 ST（与页面/门禁的 True 相反 ⇒ 会告警）；
    #   · `adjust_corporate_actions=True`：除权除息按股数缩放（EC，§70.52）；
    #   · `bench_basis_cash="close"`：基准收盘对收盘（EJ，§70.63）。
    "exclude_st": False,
    "adjust_corporate_actions": True,
    "bench_basis_cash": "close",
    # 可买板块集合（缺陷 HF）：默认 `"all"` = **历史模拟盘一直在用的口径**（不过滤），
    # 所以登记它不改变任何存量账户的读数；新账户由 `NEW_ACCOUNT_RISK_CALIBER`
    # 覆盖成门禁默认（`main`）⇒ 从此两边同一套可买集合。
    # 显式写 `"all"` 可让老账户继续全板池重放，并按 `risk_caliber` 报出差异。
    "board": "all",
}


def _caliber_value(key: str, raw: Any) -> Any:
    """按参照口径的类型归一账户生效值（缺陷 GJ）。

    原来所有键一律 `float(...)`，只够表达两个浮点旋钮；`exclude_st` 是布尔、
    `bench_basis_cash` 是字符串，统一 `float()` 会把 True 变成 1.0、把 "close" 崩掉。
    归一目标类型取自 `BACKTEST_REFERENCE_CALIBER[key]`（单一真源）。
    """
    ref = BACKTEST_REFERENCE_CALIBER[key]
    if isinstance(ref, bool):
        # 显式 `False` 是值，不许 `or` 掉（AGENTS 红线 2）。
        return bool(raw) if raw is not None else False
    if isinstance(ref, str):
        return str(raw) if raw is not None else ref
    return float(raw) if raw is not None else 0.0


def risk_caliber(risk_config: dict | None, engine: str = "paper_replay") -> dict:
    """返回账户**生效**的调仓口径，以及与回测页默认的差异（缺陷 GI / GJ）。

    读的合并顺序与 `rebalance` 完全一致（`DEFAULT_RISK` 兜底 + 账户存档覆盖），
    所以这里的数字就是撮合时真正用的数字；`matches_backtest_default=False` 表示
    该账户的净值曲线与同参数回测**不是同一套规则**，不可同表。
    """
    risk = {**DEFAULT_RISK, **(risk_config or {})}
    effective = {k: _caliber_value(k, risk.get(k)) for k in PAPER_CALIBER_KEYS}
    differences = {
        k: {"account": effective[k], "backtest_default": BACKTEST_REFERENCE_CALIBER[k]}
        for k in PAPER_CALIBER_KEYS
        if effective[k] != BACKTEST_REFERENCE_CALIBER[k]
    }
    # 与**生产 ML 链路**的差异（缺陷 HI）：参照只有 `PROD_REFERENCE_CALIBER` 那几个键，
    # 因为它们才是「页面默认 ≠ 生产口径」的地方；其余键两边同源，报了也是噪声。
    prod_differences = {
        k: {"account": effective[k], "prod": v}
        for k, v in PROD_REFERENCE_CALIBER.items()
        if k in effective and effective[k] != v
    }
    return {
        "engine": engine,
        **effective,
        "backtest_default": dict(BACKTEST_REFERENCE_CALIBER),
        "matches_backtest_default": not differences,
        "differences": differences,
        "prod_default": dict(PROD_REFERENCE_CALIBER),
        "matches_prod_caliber": not prod_differences,
        "prod_differences": prod_differences,
    }


def engine_caliber_kwargs(risk_config: dict | None,
                          engine: str = "paper_replay") -> dict:
    """把**生效口径**翻译成 `run_backtest` 的 kwarg（缺陷 HW）。

    为什么需要它：`scripts/verify_paper_backtest_alignment.py` 是「模拟盘 == 回测」的
    守卫，修前它手挑 5 个 kwarg（`amount_q` / `warmup_days` / `max_weight` /
    `cash_mode` / `limit_flags`）去跑对照臂，而模拟盘那条链路实际按 `PAPER_CALIBER_KEYS`
    传了 8 个口径键 ⇒ **守卫自己不带口径**：`DEFAULT_RISK` 一旦与引擎默认分叉
    （`buffer_ratio` 0.0/0.5、`no_trade_band` 0.0/0.25、`exclude_st` False/True、
    `price_ceiling` 0.0/10.0、`max_swaps`、`amount_q`、`bench_basis_cash`…），
    对照臂就变成「拿 A 规则跑、用 B 规则比」，报出来的 PASS/FAIL 与真实对齐状态无关。
    这与纪律 102 是同一个病：手挑字段必然漏第 N+1 个，而守卫漏字段的后果比业务漏字段
    更糟——它会把不成立的对齐报成成立。

    键集合自动从 `PAPER_CALIBER_KEYS ∩ run_backtest 形参` 派生（`board` 之类非引擎
    形参的键自动跳过），所以新增口径键**不需要**回来改这里。
    """
    import inspect

    from ..engine.config import run_backtest

    params = inspect.signature(run_backtest).parameters
    cal = risk_caliber(risk_config, engine=engine)
    return {k: cal[k] for k in PAPER_CALIBER_KEYS if k in params}


def _q(sql: str, params: tuple | None = None) -> pd.DataFrame:
    return pg.query_df(sql, params)


# 缺陷 JX（§4 性能热点 ③）：一段落库共用一个连接 + 一个事务。
# 修前 `_ex` / `_ex_id` 每条语句都 `pg.get_conn()` = 新连接 + 三条 PRAGMA，
# 实测 **3.72 ms/次**（同连接 0.029 ms、同事务 0.003 ms）；模拟盘一次全量重放
# 要落 7~9 百条估值 + 上千条订单/成交/持仓 ⇒ 纯连接开销 ≈ 10 秒以上，且
# 「写到第 801 条抛错」会把半数状态留在库里。
# 批内**只允许写**：读仍走 `_q`（另开连接），因此读不到本批未提交的行——这是
# 刻意的边界，重放段本身不读自己刚写的东西。
_BATCH = threading.local()


def _batch_cursor():
    return getattr(_BATCH, "cur", None)


@contextlib.contextmanager
def batch_writes(label: str = "落库"):
    """把一段落库收进一个连接 + 一个事务（缺陷 JX）。

    正常结束 COMMIT；抛错 ROLLBACK 并**原样重抛**（调用方 `run_paper_trade`
    已经按账户隔离异常并落失败事件）。嵌套调用复用最外层事务。
    """
    if _batch_cursor() is not None:
        yield _batch_cursor()
        return
    try:
        with pg.transaction() as cur:
            _BATCH.cur = cur
            try:
                yield cur
            finally:
                _BATCH.cur = None
    except BaseException as exc:
        print(f"[paper] {label}事务回滚（整段未提交，无半成品状态）："
              f"{type(exc).__name__}: {exc}", flush=True)
        raise


def _ex(sql: str, params: tuple | None = None) -> None:
    cur = _batch_cursor()
    if cur is not None:
        cur.execute(sql, params)
        return
    with pg.get_conn() as conn, conn.cursor() as cur2:
        cur2.execute(sql, params)


def _ex_id(sql: str, params: tuple | None = None) -> int:
    cur = _batch_cursor()
    if cur is not None:
        cur.execute(sql, params)
        row = cur.fetchone()
        return int(row[0])
    with pg.get_conn() as conn, conn.cursor() as cur2:
        cur2.execute(sql, params)
        row = cur2.fetchone()
        return int(row[0])


def _json_state() -> dict:
    if not PAPER_FILE.exists():
        return {"accounts": {}, "orders": [], "trades": [], "events": []}
    try:
        return json.loads(PAPER_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"accounts": {}, "orders": [], "trades": [], "events": []}


def _json_save(state: dict) -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(PAPER_DIR), prefix=".paper.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, PAPER_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _json_next_id(state: dict, key: str) -> int:
    items = state.get(key) or []
    ids = [int(x.get("id", 0)) for x in items]
    return (max(ids, default=0) + 1)


def _acc_row(r: Any) -> dict:
    d = dict(r)
    for k, v in list(d.items()):
        if isinstance(v, np.integer):
            d[k] = int(v)
        elif isinstance(v, np.floating):
            d[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            d[k] = bool(v)
        elif isinstance(v, (pd.Timestamp, datetime)):
            d[k] = v.isoformat()
        elif hasattr(v, "isoformat") and not isinstance(v, str):
            d[k] = v.isoformat()
    if isinstance(d.get("risk_config"), str):
        try:
            d["risk_config"] = json.loads(d["risk_config"])
        except (json.JSONDecodeError, TypeError):
            d["risk_config"] = {}
    if "universe" in d:
        d["universe"] = normalize_universe(d["universe"])
    # 缺陷 GI：口径随读数返回——账户列表/详情/重放结果都能看到「这个账户跑的是哪套规则」。
    d["risk_caliber"] = risk_caliber(d.get("risk_config"))
    return d


def _jsonable(obj: Any) -> Any:
    """把 numpy/日期等类型转成可 JSON 序列化的原生类型。

    缺陷 NN（§70.253）：修前本函数自己实现一套，且 `np.floating` 先被
    `float(obj)` 提前返回 ⇒ **`np.float32(nan)` 直接漏成 `nan`**（永远走不到
    末尾那行 `isnan` 兜底）。实现已收口到 `core.jsonutil.json_safe`。
    """
    return json_safe(obj)


# `_load_module` 唯一允许的根目录：代码实验室与内置事件策略模块。
# 这里是**最后一道**防线——账户记录里的 `module` 可能来自请求体（历史记录也可能
# 是旧版本写进去的），只靠 API 层校验等于把任意 `.py` 执行权交给数据库字段。
_MODULE_ROOTS: tuple[str, ...] = (
    str(Path(__file__).resolve().parents[2] / "labs"),
    str(Path(__file__).resolve().parents[2] / "strategies" / "event"),
)


def _assert_module_path(path: str) -> Path:
    """校验模块路径落在允许根内，返回解析后的绝对路径；否则抛 PermissionError。"""
    resolved = Path(str(path)).expanduser().resolve()
    roots = []
    for root in _MODULE_ROOTS:
        try:
            roots.append(Path(root).resolve())
        except OSError:
            continue
    if resolved.suffix != ".py" or not resolved.is_file():
        raise PermissionError(f"代码模块不存在或非 .py: {path}")
    if not any(resolved.parent == root for root in roots):
        raise PermissionError(
            f"代码模块不在允许目录内: {resolved}（只允许 "
            + " / ".join(str(r) for r in roots) + "）"
        )
    return resolved


def _load_module(path: str):
    """加载用户代码模块（与代码实验室一致，支持 EVENT_STRATEGIES）。"""
    import importlib.util
    import sys
    path = _assert_module_path(path)
    spec = importlib.util.spec_from_file_location("paper_strategy", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载代码模块: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_cols_checked = False


def _ensure_columns() -> None:
    """SQLite 迁移：老表补策略/订单字段列。"""
    global _cols_checked
    if _cols_checked or not pg.configured():
        return
    try:
        # SQLite 不支持 ADD COLUMN IF NOT EXISTS：先读现有列，缺哪列补哪列
        with pg.get_conn() as conn, conn.cursor() as cur:
            cur.execute("PRAGMA table_info(paper_accounts)")
            have = {row[1] for row in cur.fetchall()}
            for col, ddl in (
                ("strategy_type", "VARCHAR(16) NOT NULL DEFAULT 'factor'"),
                ("module", "TEXT"),
                ("event_strategy", "VARCHAR(64)"),
                ("start_date", "DATE"),
                # 缺陷 JV：AlphaAgent 因子账户的因子取自哪个库（candidate/production）。
                # 老表没有这一列 ⇒ 建户时 INSERT 会脏在「列不存在」，而 `SELECT *` 读回
                # 也永远缺这个键，运行侧只能盲取 candidate。
                ("alpha_library", "VARCHAR(16)"),
            ):
                if col not in have:
                    cur.execute(f"ALTER TABLE paper_accounts ADD COLUMN {col} {ddl}")
            cur.execute("PRAGMA table_info(paper_orders)")
            have = {row[1] for row in cur.fetchall()}
            if "shares" not in have:
                cur.execute("ALTER TABLE paper_orders ADD COLUMN shares DOUBLE PRECISION")
        _cols_checked = True
    except Exception as exc:
        print(f"[paper] 列迁移失败: {exc}", flush=True)
