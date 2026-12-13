"""一键更新编排：ETF/基金池/指数 + Tushare 日线 → 股票/基金 panel。

**为什么每个步骤都返回结构化结果（缺陷 JG / docs §1.39）**

修前 `sync_market_data` / `rebuild_stock_panel` / `rebuild_fund_panel` 都是
``-> None``：子进程退出码非 0 或抛异常时只 ``print`` 一行到 stderr，
`refresh_all` 照常往下走并返回 ``update_data`` 的 dict。于是调用方

* `backend/services/common.py` 写 ``status="success", error=None``；
* `scripts/refresh_data.py` 印 ``ok: ...`` 并发「数据刷新完成 ✅」的 QQ 通知；
* 前端看到 ``error`` 为 None 就印「更新完成」；

——面板没重建、Tushare 日线没同步、基金面板挂了，全部表现为成功。
三个步骤现在各自返回 ``{"ok": bool, "returncode": int|None, "error": str|None,
"stderr_tail": str}``，`refresh_all` 汇总成 ``steps`` 与顶层 ``ok``（三态：
任一失败 ``False``、全部成功 ``True``、有步骤未测量 ``None``）。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

from .data import load_fund_nav
from .fetcher import update_data
from .fund_engine import build_fund_panel
from .store import save_fund_panel


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CNE_SYNC_SCRIPT = PROJECT_ROOT / "scripts" / "sync_daily_to_cne.py"
REBUILD_SCRIPT = PROJECT_ROOT / "scripts" / "rebuild_stock_panel_from_pg.py"

# 步骤失败时带出的 stderr 尾部长度：异常行/真实报错在最后，从头部截会只剩下
# `Traceback (most recent call last):`（与 core.run_log.clip_error_message 同一判据）。
STDERR_TAIL_CHARS = 800

# 步骤键名（下游按这个名字报「哪一步失败」，不要用位置或中文句子）
STEP_MARKET_DATA = "market_data"
STEP_STOCK_PANEL = "stock_panel"
STEP_FUND_PANEL = "fund_panel"


def _tail(text: str | None, chars: int = STDERR_TAIL_CHARS) -> str:
    """取文本尾部（保尾部是唯一能保住真实报错的那一半）。"""
    if not text:
        return ""
    text = text.strip()
    if len(text) <= chars:
        return text
    return f"…[前述省略]…{text[-chars:]}"


def _run_script(script: Path, args: list[str], timeout: float, label: str) -> dict:
    """跑一个脚本子进程，把**退出码当读数**而不是当装饰。"""
    try:
        r = subprocess.run(
            [sys.executable, str(script), *args],
            capture_output=True, text=True, timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"{label}失败: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return {"ok": False, "returncode": None, "script": script.name,
                "error": f"{label}失败: {type(exc).__name__}: {exc}",
                "stderr_tail": ""}
    if r.stdout.strip():
        print(r.stdout.strip(), flush=True)
    ok = r.returncode == 0
    if not ok:
        print(r.stderr.strip(), file=sys.stderr, flush=True)
    return {"ok": ok, "returncode": r.returncode, "script": script.name,
            "error": None if ok else f"{label}失败：退出码 {r.returncode}",
            "stderr_tail": "" if ok else _tail(r.stderr)}


def sync_market_data(end: str) -> dict:
    """委托 CNEquity fetcher 增量合并日线到年度档案。"""
    return _run_script(CNE_SYNC_SCRIPT, ["--end", end], 3600, "CNE 日线同步")


def rebuild_stock_panel() -> dict:
    """从 CNE 年度 stock_daily 档案重建/增量更新股票 panel.parquet。"""
    return _run_script(REBUILD_SCRIPT, [], 3600, "股票 panel 重建")


def rebuild_fund_panel() -> dict:
    """从最新 fund_nav.parquet 重建基金衍生面板 fund_panel.parquet。"""
    try:
        nav = load_fund_nav()
        if len(nav) == 0:
            print("fund_nav 为空，跳过基金衍生面板重建", flush=True)
            # 跳过不是失败，但行数也确实没测到（`n_rows=0` 是「没写」，不是「写了 0 行」）
            return {"ok": True, "skipped": "fund_nav_empty",
                    "n_rows": 0, "n_codes": None, "error": None}
        panel = build_fund_panel(nav)
        save_fund_panel(panel)
        print(f"fund_panel: rows={len(panel)} codes={panel['code'].nunique()}", flush=True)
        return {"ok": True, "skipped": None,
                "n_rows": int(len(panel)),
                "n_codes": int(panel["code"].nunique()),
                "error": None}
    except Exception as exc:  # noqa: BLE001
        print(f"fund_panel 生成失败: {exc}", file=sys.stderr, flush=True)
        return {"ok": False, "skipped": None, "n_rows": None, "n_codes": None,
                "error": f"基金衍生面板重建失败: {type(exc).__name__}: {exc}"}


def aggregate_ok(steps: dict[str, dict | None]) -> bool | None:
    """把各步骤的 ``ok`` 汇总成三态：任一 ``False`` ⇒ ``False``；全 ``True`` ⇒
    ``True``；含未测量（``None``／空）⇒ ``None``。

    三态而不是布尔：`sync_tushare=False` 时那一步根本没跑，把它算成成功就是
    「没做的作业也算及格」（纪律 419 同族）。
    """
    measured = [s for s in steps.values() if isinstance(s, dict) and s.get("ok") is not None]
    if any(s.get("ok") is False for s in measured):
        return False
    if not measured or len(measured) != len(steps):
        return None
    return True


def failed_steps(steps: dict[str, dict | None]) -> list[str]:
    """返回失败步骤的可读描述（步骤名 + 原因 + stderr 尾部）。"""
    out: list[str] = []
    for name, step in steps.items():
        if isinstance(step, dict) and step.get("ok") is False:
            reason = step.get("error") or "未知原因"
            tail = step.get("stderr_tail") or ""
            out.append(f"{name}: {reason}" + (f"\n{tail}" if tail else ""))
    return out


def refresh_all(mode: str = "incremental", end: str | None = None,
                max_workers: int = 6, include_stocks: bool = True,
                sync_tushare: bool = True, rebuild_panel: bool = True,
                progress=None) -> dict:
    """一键刷新：ETF/基金池/指数源数据 + Tushare 直写 parquet + 股票/基金 panel。

    基金净值由 CNE 流水线（step_fund_nav）维护，费率由 CNE step_fund_fees
    维护；这里只负责 ETF 行情、基金池清单和面板派生。

    返回 ``update_data`` 的读数，并额外带：

    * ``steps``：每个后置步骤的结构化结果（键见 ``STEP_*`` 常量）；
    * ``ok``：三态汇总，``False`` 表示**有步骤真的失败了**（调用方据此写
      failed 运行记录并报错，不要再看 ``update_data`` 有没有抛异常）。
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    # 股票 panel 最终会从 Tushare parquet 重建，update_data 里再抓一遍腾讯股票
    # 日线属于冗余，直接跳过，避免重复拉取和面板被腾讯 qfq 价覆盖。
    if include_stocks and rebuild_panel:
        print("股票 panel 将从 Tushare parquet 重建，跳过 update_data 中的腾讯股票日线抓取",
              flush=True)
        include_stocks = False
    result = update_data(mode=mode, end=end, max_workers=max_workers,
                         progress=progress, include_stocks=include_stocks)
    if not isinstance(result, dict):
        result = {}
    steps: dict[str, dict | None] = {
        STEP_MARKET_DATA: None,
        STEP_STOCK_PANEL: None,
        STEP_FUND_PANEL: None,
    }
    if sync_tushare:
        if progress:
            progress(7, 7, "同步 Tushare 日线到 Parquet...")
        steps[STEP_MARKET_DATA] = sync_market_data(end)
    if rebuild_panel:
        if progress:
            progress(7, 7, "从 Tushare parquet 重建股票 panel...")
        steps[STEP_STOCK_PANEL] = rebuild_stock_panel()
    if progress:
        progress(7, 7, "重建基金衍生面板...")
    steps[STEP_FUND_PANEL] = rebuild_fund_panel()
    if progress:
        progress(7, 7, "完成")
    result["steps"] = steps
    result["ok"] = aggregate_ok(steps)
    return result
