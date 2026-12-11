from __future__ import annotations

"""日级模拟盘 API。"""

import ast
from pathlib import Path

import pandas as pd
from fastapi import APIRouter
from backend.validation import StrictRequestModel

from backend import services
from core.data import load_etf_panel
from core import paper as paper_core
from core.strategy_pool import resolve_strategy as resolve_pool_strategy
from core.store import (ALL_A_UNIVERSE, ETF_UNIVERSE, FUND_UNIVERSE, MAINBOARD_UNIVERSE,
                        STOCK_UNIVERSE_CHOICES, TECH_UNIVERSE, WIDE_UNIVERSE,
                        normalize_universe)
from core import trading_config


router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LABS_DIR = PROJECT_ROOT / "labs"
EVENT_MODULES_DIR = PROJECT_ROOT / "strategies" / "event"
JQ_UNIVERSE = MAINBOARD_UNIVERSE  # 值即「全A主板」，单一真源在 core.store（缺陷 JM/JN）
_jq_codes_cache: list[str] | None = None


def _jq_mainboard_codes() -> list[str]:
    """全A主板域代码（与 `build_codes("全A主板")` 单一真源，缺陷 JM/§70.168）.

    修前这里是**第二份**主板池定义：直接读 CNE 日线 parquet 的 00/60 前缀，并在
    ``len(codes) > 2000`` 时提前 break（只扫最新的若干个年度文件）。实测两者当前
    逐位相同（3212 只，双向差集均为 0），但两份定义随时会漂移——一份改了板块规则、
    另一份不会跟着改（纪律 61/76）。现在统一走 `core.store.MAINBOARD_UNIVERSE`，
    本地只保留进程内缓存（每进程一次 3000+ 代码的集合构造）。
    """
    global _jq_codes_cache
    if _jq_codes_cache is not None:
        return _jq_codes_cache
    _jq_codes_cache = services.build_codes(MAINBOARD_UNIVERSE, False)
    return _jq_codes_cache


def _jq_panel(end: str | None = None) -> pd.DataFrame:
    """全A主板事件面板（CNE 全市场日线，前复权），近 800 天。

    2026-10-09 修复：原实现走 jd.load_panel，只产出 7 列
    （缺 high/low/turn20/volume），engine 因子回放 KeyError: 'turn20'，
    /api/paper/run 的 jq 分支从未真正跑通。改用 _stock_panel——与普通
    股票账户同一 11 列口径（含 turn20/am20 滚动因子，_finalize_stock_df
    一致口径），避免双面板口径漂移。
    """
    codes_map = _stock_codes_by_universe()
    all_codes = sorted(set().union(*codes_map.values()))
    return _stock_panel(all_codes, end)


class AccountRequest(StrictRequestModel):
    name: str
    strategy_name: str
    strategy_type: str = "factor"
    module: str | None = None
    event_strategy: str | None = None
    universe: str = TECH_UNIVERSE
    capital: float = trading_config.CAPITAL
    top_n: int = 3
    freq: str = "monthly"
    risk_config: dict | None = None
    start_date: str | None = None
    slippage_bps: float = trading_config.SLIPPAGE_BPS
    max_participation: float = trading_config.MAX_PARTICIPATION
    warmup_days: int | None = trading_config.WARMUP_DAYS
    buy_cost: float = trading_config.BUY_COST
    sell_cost: float = trading_config.SELL_COST
    spread_bps: float = 0.0
    # 缺陷 MU：默认**必须**是配置中心那个真源。写 0.0 会让下面 `risk.setdefault(...)`
    # 把 0.0 灌进 risk_config，而 `create_account` 的合并顺序是
    # `{**DEFAULT_RISK, **NEW_ACCOUNT_RISK_CALIBER, **risk_config}` ⇒ 最内层的 0.0
    # 覆盖账户口径的 5.0，**API 建户路径的最低佣金依旧被静默关掉**
    # （浏览器/脚本两条路径从此同尺；显式传 0.0 仍被当作值，不会被 `or` 掉）。
    min_commission: float = trading_config.MIN_COMMISSION
    lot_size: int = 100
    limit_flags: bool = True
    alpha_factor_id: str | None = None
    alpha_library: str = "candidate"


class StatusRequest(StrictRequestModel):
    status: str = "active"


class StrategySwitchRequest(StrictRequestModel):
    strategy_name: str
    universe: str | None = None
    top_n: int | None = None
    freq: str | None = None
    risk_config: dict | None = None


class RunRequest(StrictRequestModel):
    account_id: int | None = None
    exec_date: str | None = None
    dry_run: bool = False


# 池名 → 是否剔科创/创业（模拟盘代码表的**口径表**，缺陷 JO/documents §70.170）。
#
# 为什么不是一律取 `trading_config.BACKTEST_EXCLUDE_KECHUANG`：模拟盘账户表里没有
# `exclude_kechuang` 字段，池只能由**名字**决定，那就必须给每个名字一个固定取值。
#   - 科技TMT / 宽基 沿用历史 True（存量账户已经按这个池在跑，改它等于换池）；
#   - 全A主板 天然只看 `board_of == "main"`（排除科创/创业是空操作）；
#   - **全部A股 必须 False**：若取 True，`build_codes` 会把它剥成主板 3212 只，
#     与「全A主板」逐位相同（JN 的 `same_as` 折叠），这个选项就成了假选项。
PAPER_STOCK_EXCLUDE_KECHUANG: dict[str, bool] = {
    TECH_UNIVERSE: True,
    MAINBOARD_UNIVERSE: False,
    ALL_A_UNIVERSE: False,
    WIDE_UNIVERSE: True,
}
assert tuple(PAPER_STOCK_EXCLUDE_KECHUANG) == STOCK_UNIVERSE_CHOICES, \
    "PAPER_STOCK_EXCLUDE_KECHUANG 必须与 core.store.STOCK_UNIVERSE_CHOICES 同集合"


def _account_universe(acc: dict) -> str:
    """账户的池名（旧名先归一，与 `build_codes`/`storage` 读路径同一套归一化）。"""
    raw = acc.get("universe") or TECH_UNIVERSE
    return normalize_universe(str(raw))


def _is_etf_account(acc: dict) -> bool:
    return _account_universe(acc) == ETF_UNIVERSE


def _is_mainboard_account(acc: dict) -> bool:
    return _account_universe(acc) == MAINBOARD_UNIVERSE


def _is_stock_universe(name: str) -> bool:
    return normalize_universe(name) in PAPER_STOCK_EXCLUDE_KECHUANG


def _stock_codes_by_universe() -> dict[str, list[str]]:
    """`{池名: 代码表}`，键集合 = `core.store.STOCK_UNIVERSE_CHOICES`（缺陷 JO）。

    修前这里手写两个键（科技TMT / 宽基）再加一个 try 里的全A主板——而 Paper.vue 的
    股票池下拉框有四个股票选项。于是「全部A股」账户建得出来、跑不动：
    `core.paper.rebalance._run_one_*` 拿 `codes_by_universe.get("全部A股")` = None
    ⇒ 每次运行都返回 `已处理: error / 未知股票池: 全部A股`，用户看到的是「今天没成交」。
    池名的真源在 `core.store`，这张表只能由它**派生**，不能再手写第二份（纪律 81/82）。
    """
    out: dict[str, list[str]] = {}
    for name in STOCK_UNIVERSE_CHOICES:
        try:
            if name == MAINBOARD_UNIVERSE:
                out[name] = _jq_mainboard_codes()   # 进程内缓存的主板池
                continue
            excl = PAPER_STOCK_EXCLUDE_KECHUANG.get(name)
            if excl is None:
                print(f"[paper] 池名 {name!r} 没有板块开关取值，按不剔除处理"
                      f"（缺陷 JO，请同步 PAPER_STOCK_EXCLUDE_KECHUANG）", flush=True)
                excl = False
            out[name] = services.build_codes(name, excl)
        except Exception as exc:  # noqa: BLE001
            # 单个池读失败不能连坐其它池：缺键的账户会在 rebalance 里报「未知股票池」，
            # 其余账户照常跑完（原实现只在全A主板这一处做了这件事）。
            print(f"[paper] 股票池 {name!r} 代码读取失败: {exc}", flush=True)
    return out


def _stock_panel(codes: list[str], end: str | None = None) -> pd.DataFrame:
    """股票模拟盘面板：只拉账户池代码 + 最近 800 天（覆盖 400 天因子预热）。"""
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today()
    start = (end_ts - pd.Timedelta(days=800)).date().isoformat()
    return services.load_data(start=start, end=end_ts.date().isoformat(),
                              codes=codes, need_panel=True,
                              need_heavy=False)["panel"]


def _panel_for_account(account_id: int) -> pd.DataFrame:
    acc = paper_core.get_account(account_id)
    if acc and _is_etf_account(acc):
        end_ts = pd.Timestamp.today()
        start = (end_ts - pd.Timedelta(days=800)).date().isoformat()
        return load_etf_panel(start=start, end=end_ts.date().isoformat())
    if acc and _is_mainboard_account(acc):
        return _jq_panel()
    universe = _account_universe(acc or {})
    # 缺陷 JO：池 → 代码表只认 `_stock_codes_by_universe()`，不在这里第二次调
    # `build_codes`（那会绕过 `PAPER_STOCK_EXCLUDE_KECHUANG` 的口径表，摘要面板
    # 与实跑面板可能不是同一个池）。未收录的池名退回 build_codes 并留可见告警。
    codes = _stock_codes_by_universe().get(universe)
    if codes is None:
        print(f"[paper] 账户 {account_id} 的池名 {universe!r} 未收录，摘要面板退回"
              f" build_codes 默认口径（缺陷 JO）", flush=True)
        codes = services.build_codes(universe, True)
    return _stock_panel(codes)


def _event_strategies_from_source(src: str) -> list[str]:
    """安全解析模块源码里的 EVENT_STRATEGIES = {...} 键名（不执行用户代码）。"""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if (isinstance(t, ast.Name) and t.id == "EVENT_STRATEGIES"
                    and isinstance(node.value, ast.Dict)):
                for k in node.value.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        out.append(k.value)
    return out


# 事件策略模块允许的两个根目录（与 `/paper/event-strategies` 的枚举范围同源）。
_EVENT_MODULE_ROOTS: tuple[Path, ...] = (EVENT_MODULES_DIR, LABS_DIR)


def _resolve_event_module(raw: str) -> Path | None:
    """把请求体里的 `module` 收束到 `strategies/event/` 或 `labs/` 下的 `*.py`。

    为什么必须收束：`module` 原样落进账户记录，调仓时
    `core/paper/storage.py::_load_module` 用 `spec.loader.exec_module` 执行它
    ⇒ 传任意本地 `.py` 路径就是任意代码执行（配合 `POST /api/code/save`
    还能先写文件再执行）。

    接受两种形态：①不带目录的文件名（自动在两个根里找，扩展名可省）；
    ②路径形态，但解析后必须**直接位于**某个允许根内（`parent == root`，
    子目录也不再放行）。返回解析后的绝对路径，非法/不存在返回 `None`。
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    target = Path(raw)
    if target.suffix != ".py":
        target = target.with_name(target.name + ".py")
    if target.parent in (Path(""), Path(".")):
        candidates = [root / target.name for root in _EVENT_MODULE_ROOTS]
    else:
        candidates = [target]
    roots = []
    for root in _EVENT_MODULE_ROOTS:
        try:
            roots.append(root.resolve())
        except OSError:
            continue
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            continue
        if resolved.suffix != ".py" or not resolved.is_file():
            continue
        if any(resolved.parent == root for root in roots):
            return resolved
    return None


@router.get("/paper/event-strategies")
def event_strategies():
    """列出代码实验室与内置事件策略模块, 供创建事件账户选择。"""
    items = []
    for p in sorted(EVENT_MODULES_DIR.glob("*.py")):
        try:
            src = p.read_text(encoding="utf-8")
        except OSError:
            continue
        names = _event_strategies_from_source(src)
        if names:
            items.append({"module": str(p), "name": p.stem, "strategies": names})
    if LABS_DIR.exists():
        for p in sorted(LABS_DIR.glob("*.py")):
            try:
                src = p.read_text(encoding="utf-8")
            except OSError:
                continue
            names = _event_strategies_from_source(src)
            if names:
                items.append({"module": str(p), "name": p.stem,
                              "strategies": names})
    return {"items": items}


@router.get("/paper/accounts")
def accounts():
    return paper_core._jsonable(paper_core.list_accounts())


@router.post("/paper/accounts")
def account_create(req: AccountRequest):
    try:
        # 池名先归一（`场外科技基金` → `场外基金` 等旧名），否则下面的分派全部落空：
        # 旧名账户会被当成股票腿建户，之后每次运行都在 rebalance 里找不到代码表。
        _u = normalize_universe(req.universe)
        if _u == FUND_UNIVERSE:
            return {"error": "场外基金模拟盘尚未接入，请先使用 ETF/股票池或回测验证基金策略"}
        # 建户时就挡住不支持的池名（缺陷 JO）：修前任意池名都能建户成功，错误延后到
        # 每次运行才以「已处理: error / 未知股票池」出现，用户看到的是「今天没成交」。
        if _u != ETF_UNIVERSE and not _is_stock_universe(_u):
            return {"error": f"不支持的股票池: {req.universe!r}；"
                             f"可选 {list(PAPER_STOCK_EXCLUDE_KECHUANG) + [ETF_UNIVERSE]}"}
        risk = dict(req.risk_config or {})
        if _u == ETF_UNIVERSE:
            from core.assets import ETF_PROFILE
            if "buy_cost" not in risk and req.buy_cost == trading_config.BUY_COST:
                risk["buy_cost"] = ETF_PROFILE.buy_cost
            if "sell_cost" not in risk and req.sell_cost == trading_config.SELL_COST:
                risk["sell_cost"] = ETF_PROFILE.sell_cost
            if "spread_bps" not in risk and req.spread_bps == 0.0:
                risk["spread_bps"] = ETF_PROFILE.spread_bps
            if "min_commission" not in risk and req.min_commission == 0.0:
                risk["min_commission"] = ETF_PROFILE.min_commission
        for key, val in (
            ("slippage_bps", req.slippage_bps),
            ("max_participation", req.max_participation),
            ("warmup_days", req.warmup_days),
            ("buy_cost", req.buy_cost),
            ("sell_cost", req.sell_cost),
            ("spread_bps", req.spread_bps),
            ("min_commission", req.min_commission),
            ("lot_size", req.lot_size),
            ("limit_flags", req.limit_flags),
        ):
            risk.setdefault(key, val)
        if req.alpha_factor_id:
            # AlphaAgent 因子驱动账户：factor 列存因子名，运行时按 DSL 求值排名
            from backend.alphaagent_service import get_factor_detail
            detail = get_factor_detail(req.alpha_factor_id, library=req.alpha_library)
            if "error" in detail:
                return {"error": f"因子查询失败: {detail['error']}"}
            acc = paper_core.create_account(
                name=req.name, strategy_name=detail.get("name", req.name),
                factor=req.alpha_factor_id, ascending=False,
                universe=req.universe, capital=req.capital,
                top_n=req.top_n, freq=req.freq, risk_config=risk,
                strategy_type="alpha",
                alpha_library=req.alpha_library,
                start_date=req.start_date,
            )
        elif req.strategy_type == "event":
            if not req.module:
                return {"error": "事件账户需要选择代码模块"}
            if not req.event_strategy:
                return {"error": "事件账户需要选择事件策略"}
            mod_path = _resolve_event_module(req.module)
            if mod_path is None:
                return {"error": f"代码模块非法或不存在: {req.module}"
                                 "（只允许 labs/ 与内置事件模块目录下的 .py）"}
            src = mod_path.read_text(encoding="utf-8")
            names = _event_strategies_from_source(src)
            if req.event_strategy not in names:
                return {"error": f"模块中没有事件策略: {req.event_strategy}"
                                + (f"（可用: {', '.join(names)}）" if names else "")}
            acc = paper_core.create_account(
                name=req.name, strategy_name=req.event_strategy,
                factor="", ascending=False,
                universe=req.universe, capital=req.capital,
                top_n=req.top_n, freq=req.freq, risk_config=risk,
                strategy_type="event", module=str(mod_path),
                event_strategy=req.event_strategy, start_date=req.start_date,
            )
        else:
            try:
                s = resolve_pool_strategy(req.strategy_name)
            except KeyError:
                return {"error": f"未知策略: {req.strategy_name}"}
            for k in ("adx_filter", "chandelier_mult", "chandelier_period",
                      "regime_adx", "regime_scale"):
                if s.get(k) not in (None, ""):
                    risk[k] = (int(s[k]) if k == "chandelier_period"
                               else float(s[k]))
            acc = paper_core.create_account(
                name=req.name, strategy_name=req.strategy_name,
                factor=s["factor"], ascending=s["ascending"],
                universe=req.universe, capital=req.capital,
                top_n=req.top_n, freq=req.freq, risk_config=risk,
                strategy_type="factor",
            )
    except ValueError as exc:
        return {"error": str(exc)}
    except OSError as exc:
        return {"error": f"读取代码模块失败: {exc}"}
    return paper_core._jsonable(acc)


@router.patch("/paper/accounts/{account_id}")
def account_status(account_id: int, req: StatusRequest):
    try:
        acc = paper_core.set_account_status(account_id, req.status)
    except ValueError as exc:
        return {"error": str(exc)}
    return paper_core._jsonable(acc) or {"error": "账户不存在"}


@router.patch("/paper/accounts/{account_id}/strategy")
def account_switch_strategy(account_id: int, req: StrategySwitchRequest):
    """在线切换 factor 账户策略；切换后前端应再调 reset 清空旧策略历史。"""
    try:
        s = resolve_pool_strategy(req.strategy_name)
        if not s:
            return {"error": f"未知策略: {req.strategy_name}"}
        acc = paper_core.update_account_strategy(
            account_id,
            strategy_name=req.strategy_name,
            factor=s.get("factor"),
            ascending=s.get("ascending"),
            universe=req.universe,
            top_n=req.top_n,
            freq=req.freq,
            risk_config=req.risk_config,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    return paper_core._jsonable(acc) or {"error": "账户不存在"}


@router.delete("/paper/accounts/{account_id}")
def account_delete(account_id: int):
    return {"ok": paper_core.delete_account(account_id)}


@router.post("/paper/accounts/{account_id}/reset")
def account_reset(account_id: int):
    return {"ok": paper_core.reset_account(account_id)}


@router.post("/paper/run")
def paper_run(req: RunRequest):
    try:
        accounts = paper_core.list_accounts()
        if req.account_id is not None:
            accounts = [a for a in accounts if a["id"] == int(req.account_id)]

        # 分离 AlphaAgent 因子账户与普通/ETF/全A主板 账户。
        # 缺陷 JO：分组此前是**手写字面量**（`not in ("ETF", JQ_UNIVERSE)` / `== "ETF"`
        # / `== JQ_UNIVERSE`）——第三份「池名 → 走哪条面板」的真源，与代码表那张表
        # 各自维护。加一个池（全部A股）就落进 normal 分组却不在代码表里 ⇒ 建得出户、
        # 跑不动。现在两条判定都从代码表的键派生（纪律 81/82）。
        alpha_accs = [a for a in accounts if a.get("strategy_type") == "alpha"]
        stock_ids = [a["id"] for a in accounts
                     if a.get("strategy_type") != "alpha"
                     and _is_stock_universe(_account_universe(a))
                     and not _is_mainboard_account(a)]
        etf_ids = [a["id"] for a in accounts if _is_etf_account(a)]
        jq_ids = [a["id"] for a in accounts if _is_mainboard_account(a)]

        out_accounts: list[dict] = []
        run_date = req.exec_date

        # ── AlphaAgent 因子账户：DSL 求值 → 注入 panel → 复用 paper_core ──
        if alpha_accs:
            from backend.routers.backtest import _eval_alpha_factor
            import datetime as _dt
            end_dt = pd.Timestamp(req.exec_date) if req.exec_date else pd.Timestamp.today()
            start = (end_dt - pd.Timedelta(days=800)).date().isoformat()

            # 缺陷 JV：`codes_map`/`panel` 此前在 for 循环**里面** ⇒ N 个 alpha 账户
            # 就把同一份 800 天全市场面板拉 N 遍（每次都是同一批代码、同一个日期）。
            # 面板与候选域与账户无关，提出来只拉一次。
            codes_map = _stock_codes_by_universe()
            all_codes = sorted(set().union(*codes_map.values()))
            panel = _stock_panel(all_codes, req.exec_date)
            # 缺陷 JV：外部分数走 `alpha_scores` 显式参数（引擎侧 = `external_scores`
            # + `factor="pred"`），不再 melt 进 panel 造 `_alpha_<aid>` 列、也不再往
            # 账户 dict 里塞 `_override_factor`（`paper_core._accounts` 根本不存在，
            # 那一行修前必然 AttributeError → 500；且它写进 JSON/PG 后会经
            # `GET /api/paper/accounts` 泄漏出去、永不清理）。
            alpha_scores: dict[int, pd.DataFrame] = {}
            for acc in alpha_accs:
                aid = acc["id"]
                fid = acc.get("factor", "")
                lib = acc.get("alpha_library") or "candidate"
                try:
                    alpha_scores[aid] = _eval_alpha_factor(
                        fid, lib, panel, start, end_dt.date().isoformat())
                except Exception as exc:
                    out_accounts.append({"id": aid, "error": f"因子求值失败: {exc}"})
            if alpha_scores:
                res = paper_core.run_paper_trade(
                    panel, codes_map, account_ids=list(alpha_scores),
                    exec_date=req.exec_date, dry_run=req.dry_run,
                    alpha_scores=alpha_scores,
                )
                run_date = res.get("run_date")
                out_accounts += res.get("accounts", [])

        # ── 普通股票账户（科技TMT / 宽基 / 全部A股 …，按代码表的键派生） ──
        if stock_ids:
            codes_map = _stock_codes_by_universe()
            all_codes = sorted(set().union(*codes_map.values()))
            panel = _stock_panel(all_codes, req.exec_date)
            res = paper_core.run_paper_trade(
                panel, codes_map,
                account_ids=stock_ids, exec_date=req.exec_date,
                dry_run=req.dry_run,
            )
            run_date = res.get("run_date")
            out_accounts += res.get("accounts", [])
        if etf_ids:
            end_ts = pd.Timestamp(req.exec_date) if req.exec_date else pd.Timestamp.today()
            start = (end_ts - pd.Timedelta(days=800)).date().isoformat()
            etf_panel = load_etf_panel(start=start, end=end_ts.date().isoformat())
            etf_codes = {ETF_UNIVERSE: services.build_codes(ETF_UNIVERSE, False)}
            res = paper_core.run_paper_trade(
                etf_panel, etf_codes,
                account_ids=etf_ids, exec_date=req.exec_date,
                dry_run=req.dry_run,
            )
            run_date = res.get("run_date")
            out_accounts += res.get("accounts", [])
        if jq_ids:
            jq_panel = _jq_panel(req.exec_date)
            # 池 = 代码表里「全A主板」这一键，不是「面板里出现过的代码」（缺陷 JO 同族）：
            # 修前这里是 `sorted(jq_panel["code"].unique())`，而 `_jq_panel` 的池是**所有池
            # 的并集** ⇒ 该账户的候选域会随「别的池新增了什么」而悄悄变化。
            jq_codes = {JQ_UNIVERSE: _jq_mainboard_codes()}
            res = paper_core.run_paper_trade(
                jq_panel, jq_codes,
                account_ids=jq_ids, exec_date=req.exec_date,
                dry_run=req.dry_run,
            )
            run_date = res.get("run_date")
            out_accounts += res.get("accounts", [])
        if not out_accounts:
            raise ValueError("未找到可执行账户")
        res = {"run_date": run_date, "accounts": out_accounts}
    except ValueError as exc:
        return {"error": str(exc)}
    return res


@router.get("/paper/accounts/{account_id}/summary")
def paper_summary(account_id: int):
    s = paper_core.account_summary(account_id, _panel_for_account(account_id))
    if s is None:
        return {"error": "账户不存在"}
    return paper_core._jsonable(s)


@router.get("/paper/accounts/{account_id}/orders")
def paper_orders(account_id: int):
    return services.clean_records(paper_core.account_orders_with_names(account_id))


@router.get("/paper/accounts/{account_id}/trades")
def paper_trades(account_id: int):
    return services.clean_records(paper_core.account_trades_with_names(account_id))


@router.get("/paper/accounts/{account_id}/positions")
def paper_positions(account_id: int):
    rows = paper_core.enrich_positions(account_id, _panel_for_account(account_id))
    return paper_core._jsonable(rows)


@router.get("/paper/accounts/{account_id}/equity")
def paper_equity(account_id: int):
    rows = paper_core.account_equity(account_id)
    if not rows:
        return {"items": [], "summary": None}
    last = rows[-1]
    return {
        "items": services.clean_records(rows),
        "summary": {
            "latest_equity": float(last["equity"]),
            "cash": float(last["cash"]),
            "market_value": float(last["market_value"]),
            "pnl": float(last["pnl"]),
            "pnl_pct": float(last["pnl_pct"]),
        },
    }


@router.get("/paper/accounts/{account_id}/events")
def paper_events(account_id: int):
    return services.clean_records(paper_core.account_events(account_id))
