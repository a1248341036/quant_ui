from __future__ import annotations

import os
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 导入统一日志系统
from backend.logging_config import error_logger, main_logger, api_logger, data_logger
from backend.logging_decorators import log_function_call, log_data_operation

# 保持原有导入不变
from core import boards
from core.jsonutil import json_safe
from core.data import (data_status, load_etf, load_etf_panel, load_fund,
                       load_fund_nav, load_fund_panel, load_index, load_panel,
                       load_tech, load_universe)
from core.run_log import finish_run, start_run
from core.updater import failed_steps, refresh_all
from core.store import (ALL_A_UNIVERSE, DATA_DIR, ETF_FILE, ETF_PANEL_FILE,
                        ETF_UNIVERSE, FUND_FILE, FUND_NAV_FILE, FUND_PANEL_FILE,
                        FUND_UNIVERSE, INDEX_FILE, MAINBOARD_UNIVERSE,
                        PANEL_FILE, TECH_FILE, TECH_UNIVERSE, UNIVERSE_FILE,
                        WIDE_UNIVERSE, is_known_universe, normalize_universe)


DATA_CACHE: dict[tuple, dict] = {}
# DATA_CACHE 最多保留几个窗口（每份含全量 panel，别无限涨）
LOAD_CACHE_MAX = 3
UPDATE_STATE: dict[str, Any] = {"running": False, "progress": 0.0,
                                "text": "", "result": None, "error": None}
CONFIG_UPDATE_STATES: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()

# 全量加载的 single-flight（每个缓存键一把锁）。
#
# 修前 `load_data` 的 miss 分支裸奔：`key` 含 start/end/codes ⇒ 两个不同窗口的并发
# 请求必然各自 miss，两者同时触发全量 panel 物化（8M 行 × 232 列，重建峰值十几 GB），
# 后到者还会在 `DATA_CACHE.clear()` 里把前者的缓存条目清掉 —— 于是「并发两次」等于
# 「跑两遍重建、只留一份、可能谁都没留」。同一 key 的并发请求共用一把锁串行等待，
# 等到的第一件事是重查缓存（double-check），命中就直接复用。
_load_locks_guard = threading.Lock()
_load_locks: dict[tuple, threading.Lock] = {}


def _load_lock_for(key: tuple) -> threading.Lock:
    with _load_locks_guard:
        lock = _load_locks.get(key)
        if lock is None:
            lock = _load_locks[key] = threading.Lock()
        return lock
_config_update_lock = threading.Lock()
ROOT = Path(__file__).resolve().parents[2]
DATA_TASK_CATALOG = ROOT / "data_status" / "catalog.json"
DATA_UPDATE_LOG_DIR = ROOT / "logs" / "data_updates"
_PARAM_TYPES: dict[str, type] = {"str": str, "int": int, "float": float, "bool": bool}

# 数据集缓存空闲 TTL：30 分钟没人访问就释放整份缓存，
# 避免“什么都没跑”时仍常驻几百 MB ~ 1G 的全量行情数据。
CACHE_TTL = float(os.getenv("QUANT_CACHE_TTL", "1800"))

# Vue「开始更新」路径的内存保护阈值（单位 MB）。
# 启动前要求有足够空闲内存；运行中每个进度回调都检查，低于下限立即中止。
MIN_START_MEMORY_MB = 700
MIN_RUN_MEMORY_MB = 500
UPDATE_MAX_WORKERS = 3


def _available_memory_mb() -> float:
    """返回当前可用内存（MB），取系统可用与 cgroup 可用两者中的较小值。"""
    sys_avail = None
    try:
        import psutil
        sys_avail = float(psutil.virtual_memory().available) / 1024 / 1024
    except Exception:
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        sys_avail = float(line.split()[1]) / 1024
                        break
        except Exception:
            pass
    cg_avail = None
    try:
        with open("/sys/fs/cgroup/memory.max", encoding="utf-8") as f:
            max_mem = f.read().strip()
        if max_mem != "max":
            with open("/sys/fs/cgroup/memory.current", encoding="utf-8") as f:
                cur = float(f.read().strip())
            cg_avail = (float(max_mem) - cur) / 1024 / 1024
    except Exception:
        pass
    candidates = [x for x in (sys_avail, cg_avail) if x is not None]
    return min(candidates) if candidates else float("inf")


def _mtimes() -> tuple:
    return tuple(p.stat().st_mtime if p.exists() else None
                 for p in (PANEL_FILE, UNIVERSE_FILE, TECH_FILE, INDEX_FILE,
                           ETF_FILE, ETF_PANEL_FILE, FUND_FILE, FUND_NAV_FILE, FUND_PANEL_FILE))


@log_data_operation
def load_data(force: bool = False, start: str | None = None,
              end: str | None = None, need_panel: bool = True,
              codes: list[str] | None = None,
              need_heavy: bool = True) -> dict:
    """加载数据集。start/end 限定股票面板区间（回测只拉所需区间，避免全量内存）。

    need_panel=False 时不加载股票面板，供股票池/名称映射等轻量接口使用。
    codes 限定面板股票池，与 start/end 一起参与缓存键。
    need_heavy=False 时不加载 ETF/基金大 parquet（etf_panel/fund_nav/fund_panel）。
    """
    key = (start, end, need_panel, tuple(sorted(codes)) if codes else None, need_heavy)
    m = _mtimes()
    cached = DATA_CACHE.get(key)
    if (not force and cached is not None and cached.get("loaded")
            and cached.get("mtimes") == m
            and time.time() - cached.get("ts", 0) < CACHE_TTL):
        return cached
    with _load_lock_for(key):
        # double-check：等锁期间同一 key 的另一个请求可能已经加载完
        cached = DATA_CACHE.get(key)
        if (not force and cached is not None and cached.get("loaded")
                and cached.get("mtimes") == _mtimes()
                and time.time() - cached.get("ts", 0) < CACHE_TTL):
            return cached
        panel = load_panel(start=start, end=end, codes=codes) if need_panel else None
        uni = load_universe()
        tech = load_tech()
        index = load_index()
        etf = load_etf()
        fund = load_fund()
        etf_panel = load_etf_panel(start=start, end=end) if need_heavy else pd.DataFrame(
            columns=["date", "open", "close", "turnover", "amount", "code",
                     "turn20", "am20", "volume"])
        fund_nav = load_fund_nav(start=start, end=end) if need_heavy else pd.DataFrame(
            columns=["date", "code", "nav"])
        fund_panel = load_fund_panel(start=start, end=end) if need_heavy else pd.DataFrame(
            columns=["date", "open", "close", "turnover", "amount", "code",
                     "turn20", "am20", "volume"])
        out = {
            "loaded": True,
            "ts": time.time(),
            "panel": panel,
            "universe": uni,
            "tech": tech,
            "index": index,
            "etf": etf,
            "etf_panel": etf_panel,
            "fund": fund,
            "fund_nav": fund_nav,
            "fund_panel": fund_panel,
            "mtimes": m,
        }
        DATA_CACHE[key] = out
        # 旧行为是「换窗口就整表清空」——并发下等于互相删对方的成果，而且每次 clear
        # 之后正在用旧 dict 的线程仍持有引用，清空只省不了内存。改成保留最近 LOAD_CACHE_MAX
        # 个窗口（LRU 语义），既限制内存又不误伤并发请求。
        while len(DATA_CACHE) > LOAD_CACHE_MAX:
            oldest = min(
                (k for k in DATA_CACHE if k != key),
                key=lambda k: DATA_CACHE[k].get("ts", 0.0),
                default=None,
            )
            if oldest is None:
                break
            DATA_CACHE.pop(oldest, None)
    return out


def invalidate_data() -> None:
    DATA_CACHE.clear()
    try:
        from core.data import reset_caches
        reset_caches()
    except Exception:
        pass


def get_name_map() -> dict[str, str]:
    """股票代码 -> 名称（universe + tech 合并，前 6 位代码去重）。"""
    data = load_data(need_panel=False, need_heavy=False)
    m = {}
    for df in (data["universe"], data["tech"], data["etf"], data["fund"]):
        if "code" in df and "name" in df:
            for code, name in zip(df["code"], df["name"]):
                code = str(code).zfill(6)
                if name and not pd.isna(name):
                    m.setdefault(code, str(name))
    return m


def get_fund_name_map() -> dict[str, str]:
    """基金代码 -> 基金简称（场外基金池）。"""
    data = load_data(need_panel=False, need_heavy=False)
    fund = data.get("fund")
    if fund is None or len(fund) == 0 or "code" not in fund:
        return {}
    return {str(c).zfill(6): str(n)
            for c, n in zip(fund["code"], fund["name"])
            if n and not pd.isna(n)}


def get_industry_map() -> dict[str, str]:
    """股票代码 -> 行业（全市场优先，科技池兜底）。

    **口径（缺陷 FE，§70.82）**：修前这里只返回 ``data/stock/tech.csv`` 的行业，
    那是**科技 TMT 池 185 只**——而 UI 回测的可选池是 1800 只全市场 ⇒ 行业字典
    只覆盖 **3.5%**，其余全部落进 ``"?"`` 一个桶：``industry_cap=2`` 退化成
    「全组合最多 2 只」，``industry_neutral`` 退化成市场中性，Brinson 归因并成
    一行「其他」。同一份字典的键还是 6 位，而引擎面板代码是 ``000001.SZ``，
    α 链路命中率实测 **0.0%**（探针 ``probe_fe_industry_map.py``）。

    现在按「覆盖全 + 键空间一致」两条件选素材：

    1. ``data/pg_parquet/stock_basic.parquet``（``ts_code`` / ``industry``，
       实测 5546 只、110 个细分行业、对 universe 覆盖 **100%**）——主源，
       键是带后缀的 ``000001.SZ``，与引擎代码空间一致；
    2. ``data/stock/tech.csv``（6 位键、185 只）——兜底/补齐，
       主源缺失该代码时才用。

    两种键形态都写进同一个字典（全码 + 6 位），查询侧统一走
    ``core.industry.lookup_industry``，不要求调用方知道键空间。
    """
    mapping: dict[str, str] = {}
    basic = _load_stock_basic_industry()
    for code, ind in basic.items():
        mapping[code] = ind
        mapping.setdefault(code[:6], ind)
    try:
        data = load_data(need_panel=False, need_heavy=False)
        tech = data.get("tech")
    except Exception:  # noqa: BLE001 —— 兜底源不可用不影响主源
        tech = None
    if tech is not None and len(tech) and "industry" in tech:
        for c, ind in zip(tech["code"], tech["industry"]):
            if not ind or pd.isna(ind):
                continue
            mapping.setdefault(str(c).zfill(6), str(ind))
    return mapping


# Tushare 基础信息表：全市场行业（`ts_code` 带交易所后缀、`industry` 为细分行业）。
# 键不写死路径，按「数据目录 → 仓库根 → 上一层仓库根」依次探测，与
# `core/data/panel.py::_backfill_is_st` 的缓存探测同一套顺序（纪律㊻）。
STOCK_BASIC_RELATIVE = "pg_parquet/stock_basic.parquet"


def _load_stock_basic_industry() -> dict[str, str]:
    """从本地 ``stock_basic.parquet`` 读 ``{ts_code: industry}``；不可用返回空。"""
    roots = []
    env_root = os.getenv("QUANT_UI_DATA_DIR") or os.getenv("QUANT_UI_DATA")
    if env_root:
        roots.append(Path(env_root))
    roots.extend([Path(DATA_DIR), ROOT / "data", ROOT.parent.parent / "data"])
    for root in roots:
        path = Path(root) / STOCK_BASIC_RELATIVE
        if not path.exists():
            continue
        try:
            frame = pd.read_parquet(path, columns=["ts_code", "industry"])
        except Exception:  # noqa: BLE001 —— 坏文件等同缺文件，落到下一个根
            continue
        frame = frame.dropna(subset=["industry"])
        return {str(c): str(i) for c, i in zip(frame["ts_code"], frame["industry"])
                if str(c).strip() and str(i).strip()}
    return {}


def build_codes(universe: str, exclude_kechuang: bool,
                panel: pd.DataFrame | None = None) -> list[str]:
    """按股票池名展开代码列表。

    **口径（缺陷 JM，§70.168）**：修前这里只有「科技TMT / ETF / 场外基金」三个分支，
    其余**任何**池名都落进 `else` 分支读 ``data/stock/universe.csv``（1800 只）——
    那份文件正好是沪深300+中证500+中证1000 的成分并集，于是：

    * 因子实验室下拉框里的「全部股票」与「沪深300+中证500+中证1000」是两个选项、
      **同一个池**（实测逐位相同，Jaccard 1.000000）；
    * 「全A主板」「全部A股」以及任何拼错的池名同样静默拿到 1800 只，不报错；
    * 面板实际有 5249 只（main 3212 / chinext 1416 / star 621）⇒ 覆盖 **34.3%**，
      且被漏掉的 3449 只不是随机子集（close 中位 15.00 vs 10.49 元）。

    现在按「名字即口径」显式分支：全市场 → 面板全部代码；主板 → 面板里
    ``boards.board_of == "main"``；宽基 → ``universe.csv``；未知名 → **可见告警**后
    回退宽基（兼容存量账户里的历史池名，纪律 79/134）。
    """
    universe = normalize_universe(universe)
    all_a = False
    if universe == TECH_UNIVERSE:
        codes = set(load_tech()["code"])
    elif universe == ETF_UNIVERSE:
        etf = load_etf()
        from core.data import load_etf_panel_codes
        etf_panel_codes = load_etf_panel_codes()
        if etf is None or len(etf) == 0 or not etf_panel_codes:
            return []
        codes = set(etf["code"]) & etf_panel_codes
        return sorted(codes)  # ETF 无科创/主板之分，跳过剔除
    elif universe == FUND_UNIVERSE:
        fund = load_fund()
        from core.data import load_fund_nav_codes
        fund_nav_codes = load_fund_nav_codes()
        if fund is None or len(fund) == 0 or not fund_nav_codes:
            return []
        codes = set(fund["code"]) & fund_nav_codes
        return sorted(codes)
    elif universe in (ALL_A_UNIVERSE, MAINBOARD_UNIVERSE):
        # 全市场口径不从 `universe.csv` 读——那份文件是指数成分快照，不是全市场。
        codes = set()
        all_a = True
    else:
        # 走到这里只可能是宽基或**未知池名**。`is_known_universe` 与实现分支同源
        # （缺陷 JN/§70.169）：新增池名忘了加分支时，这里会立刻告警而不是静默回退。
        if not is_known_universe(universe):
            print(f"警告: 未知股票池 {universe!r} ⇒ 回退宽基池 {WIDE_UNIVERSE}"
                  f"（{WIDE_UNIVERSE} 的指数成分，缺陷 JM）", file=sys.stderr)
        codes = set(load_universe()["code"])
    if panel is not None:
        panel_codes = set(panel["code"].unique())
    else:
        from core.data import load_panel_codes
        panel_codes = load_panel_codes()
    codes = (codes & panel_codes) if not all_a else set(panel_codes)
    if universe == MAINBOARD_UNIVERSE:
        codes = {c for c in codes if boards.board_of(c) == "main"}
    if exclude_kechuang:
        # 排除科创板/创业板 —— 集合来自 `core.boards`（缺陷 HC，docs §70.130）。
        # 此前这里是手写的 ("300", "301", "688", "689")，**漏了 302**（创业板
        # 2023 年启用的新段，本库面板里真实存在），于是「剔除科创/创业」这个开关
        # 对 302 开头的票完全失效。板块表里 CHINEXT 已含 302。
        codes = {c for c in codes if boards.board_of(c) not in ("star", "chinext")}
    # 板块过滤开关（与 core.data.panel 同口径）：
    # QUANT_EXCLUDE_BSE 默认开启（北交所 50 万+24 个月准入）
    # QUANT_EXCLUDE_KECHUANG / QUANT_EXCLUDE_CHINEXT 默认关闭
    def _flag(name: str, default: str) -> bool:
        return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")

    if _flag("QUANT_EXCLUDE_BSE", "1"):
        codes = {c for c in codes if boards.board_of(c) != "bse"}
    if _flag("QUANT_EXCLUDE_KECHUANG", "0"):
        codes = {c for c in codes if boards.board_of(c) != "star"}
    if _flag("QUANT_EXCLUDE_CHINEXT", "0"):
        codes = {c for c in codes if boards.board_of(c) != "chinext"}
    return sorted(codes)


from core.numutil import to_float

_to_float = to_float


def series_to_points(s: pd.Series) -> list[dict]:
    out = []
    for idx, v in s.items():
        v = _to_float(v)
        if v is None:
            continue
        out.append({"date": str(pd.Timestamp(idx).date()), "value": v})
    return out


def clean_records(records: list[dict]) -> list[dict]:
    """把 records 清成 JSON 安全形态（缺陷 NN / §70.253）。

    修前这里**只看顶层 Python `float`**：嵌套 `dict`/`list` 里的 `NaN`、
    `np.float32` 的 `NaN`、`np.int64` 的标量全部漏过 ⇒ 响应体仍带 `NaN`
    或编码器异常 ⇒ 整条请求 500。实现已收口到 `core.jsonutil.json_safe`，
    本函数只保留名字与调用面（约 20 处调用不必改）。
    """
    return [json_safe(rec) for rec in records]


@log_function_call(logger=data_logger)
def run_update_background(mode: str, end: str) -> None:
    run_id = start_run("quant_ui:update", metadata={"mode": mode, "end": end})

    def worker():
        try:
            avail = _available_memory_mb()
            
            if avail < MIN_START_MEMORY_MB:
                with _lock:
                    UPDATE_STATE.update({
                        "running": False, "progress": 0.0, "text": "",
                        "result": None,
                        "error": f"可用内存不足（{avail:.0f}MB < {MIN_START_MEMORY_MB}MB），已拒绝启动更新",
                    })
                finish_run(run_id, status="failed",
                           error_message=f"insufficient memory: {avail:.0f}MB")
                return
            
            with _lock:
                UPDATE_STATE.update({"running": True, "progress": 0.0, "text": "启动",
                                     "result": None, "error": None})
            
            def guarded_progress(p: float, t: float, label: str) -> None:
                avail = _available_memory_mb()
                if avail < MIN_RUN_MEMORY_MB:
                    raise MemoryError(
                        f"运行中可用内存不足（{avail:.0f}MB < {MIN_RUN_MEMORY_MB}MB），已中止更新")
                _set_progress(p, t, label)
            
            result = refresh_all(
                mode=mode, end=end, max_workers=UPDATE_MAX_WORKERS,
                progress=guarded_progress,
            )

            invalidate_data()
            # 缺陷 JG（docs §1.39）：修前这里无条件写 success / error=None，
            # 而 `refresh_all` 结构上不可能因为子进程失败而抛异常 ⇒ 「Tushare 日线没同步、
            # 股票 panel 没重建、基金面板挂了」全部表现为「更新完成」。
            # 现在按 `result["ok"]` 三态判：False 写 failed（前端看到 error 就不印「更新完成」），
            # None 记 success 但把「哪些步骤没测到」写进 error 供人看。
            ok = result.get("ok") if isinstance(result, dict) else None
            steps = result.get("steps") if isinstance(result, dict) else None
            rows_written = result.get("rows_written") if isinstance(result, dict) else None
            if ok is False:
                detail = "；".join(failed_steps(steps or {})) or "未知步骤失败"
                message = f"更新未完成（失败步骤：{detail}）"
                UPDATE_STATE.update({"running": False, "progress": 1.0,
                                     "result": result, "error": message})
                finish_run(run_id, status="failed",
                           rows_written=rows_written, error_message=message)
                return
            unmeasured = [name for name, step in (steps or {}).items()
                          if not isinstance(step, dict) or step.get("ok") is None]
            note = None
            if ok is not False and unmeasured:
                note = f"以下步骤未测量（未执行或读数缺失）：{'、'.join(unmeasured)}"
            UPDATE_STATE.update({"running": False, "progress": 1.0,
                                 "result": result, "error": note})
            finish_run(run_id, status="success",
                       rows_written=rows_written, error_message=note)
        except Exception as exc:
            UPDATE_STATE.update({"running": False, "error": str(exc)})
            finish_run(run_id, status="failed", error_message=str(exc))

    threading.Thread(target=worker, daemon=True).start()


def _set_progress(p: float, t: float, label: str) -> None:
    UPDATE_STATE.update({
        "progress": round(float(p) / max(float(t), 1.0), 4),
        "text": label,
    })


def configured_update_tasks() -> list[dict[str, Any]]:
    """Read the declarative data-update catalog shared with data_status."""
    data = json.loads(DATA_TASK_CATALOG.read_text(encoding="utf-8"))
    tasks = data.get("tasks", [])
    if not isinstance(tasks, list):
        raise ValueError("data task catalog is invalid")
    out: list[dict[str, Any]] = []
    for raw in tasks:
        if not isinstance(raw, dict) or not all(key in raw for key in ("id", "name", "script")):
            continue
        item = {
            "id": str(raw["id"]),
            "name": str(raw["name"]),
            "group": str(raw.get("group", "其他")),
            "script": str(raw["script"]),
            "base": list(raw.get("base", [])),
            "required": list(raw.get("required", [])),
            "params": dict(raw.get("params", {})),
        }
        item["state"] = dict(CONFIG_UPDATE_STATES.get(item["id"], {}))
        out.append(item)
    return out


def _configured_task_command(task_id: str, supplied: dict[str, Any]) -> list[str]:
    task = next((item for item in configured_update_tasks() if item["id"] == task_id), None)
    if task is None:
        raise ValueError(f"unknown update task: {task_id}")
    script = ROOT / "scripts" / task["script"]
    if not script.is_file():
        raise ValueError(f"configured script does not exist: {task['script']}")
    argv = [sys.executable, str(script), *task["base"]]
    for name in task["required"]:
        if supplied.get(name) in (None, ""):
            raise ValueError(f"missing required parameter: {name}")
    for name, type_name in task["params"].items():
        # 缺陷 JH：修前这里是 `supplied[name] in (None, "", False)`，而 Python 里
        # `0 == False`、`0.0 == False` ⇒ **数值 0 / 0.0 被当成「没提供」静默丢弃**，
        # 回落脚本默认值。直传 `{"sleep": 0}`（明确的「不节流」）会变成走
        # TUSHARE_SLEEP 环境默认值；`{"limit": 0}` 恰好与默认值同义才没出事。
        # 现在按「键在不在 + 是否空字符串」判存在性，布尔开关单独看 `is True`。
        if name not in supplied:
            continue
        expected = _PARAM_TYPES.get(str(type_name))
        if expected is None:
            raise ValueError(f"unsupported parameter type: {type_name}")
        value = supplied[name]
        if expected is not bool and (value is None or value == ""):
            continue
        if expected is bool:
            if value is True:
                argv.append("--" + name.replace("_", "-"))
            continue
        if value is False:
            continue  # 非布尔参数收到 false：按未提供处理（旧行为）
        try:
            if expected is int:
                value = int(value)
            elif expected is float:
                value = float(value)
            elif not isinstance(value, str):
                raise ValueError(f"parameter {name} must be a string")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"parameter {name} is not a valid {type_name}: {value!r}") from exc
        argv.extend(["--" + name.replace("_", "-"), str(value)])
    return argv


def run_configured_update_background(task_id: str, supplied: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one catalog task at a time and retain state for the Vue data page."""
    supplied = supplied or {}
    command = _configured_task_command(task_id, supplied)
    with _config_update_lock:
        if any(state.get("running") for state in CONFIG_UPDATE_STATES.values()):
            raise RuntimeError("another configured data update is already running")
        state = {
            "running": True,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "error": None,
            "log": None,
            "command": command,
        }
        CONFIG_UPDATE_STATES[task_id] = state

    # 缺陷 JH：`start_run` 修前在锁外且没有失败处理 —— 它抛异常时 state 会永远停在
    # `running=True`，之后每次派发都被「already running」挡住，直到重启后端。
    try:
        run_id = start_run(f"quant_ui:{task_id}", metadata={"task_id": task_id, "supplied": supplied})
    except Exception as exc:  # noqa: BLE001
        with _config_update_lock:
            CONFIG_UPDATE_STATES[task_id].update({
                "running": False,
                "status": "failed",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "error": f"无法创建运行记录：{exc}",
            })
        raise

    def worker() -> None:
        # 缺陷 JH：修前 `DATA_UPDATE_LOG_DIR.mkdir(...)` 在 try **之外**，日志目录建不出来
        # （只读盘 / 同名文件占位 / 权限）时线程直接死掉：state 永远 `running=True`、
        # 前端按钮永久禁用、之后每次派发都被锁挡住、run_log 记录停在 running 且没人记账。
        # 现在目录准备、子进程、记账全部在同一个 try/finally 里，`finally` 一定释锁。
        log_path: Path | None = None
        result: dict[str, Any] = {"status": "failed", "error": "worker 未开始执行"}
        try:
            DATA_UPDATE_LOG_DIR.mkdir(parents=True, exist_ok=True)
            log_path = DATA_UPDATE_LOG_DIR / f"{task_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            with log_path.open("w", encoding="utf-8") as log:
                log.write("$ " + subprocess.list2cmdline(command) + "\n\n")
                log.flush()
                completed = subprocess.run(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False,
                )
            if completed.returncode != 0:
                raise RuntimeError(f"exit code {completed.returncode}")
            invalidate_data()
            result = {"status": "success", "error": None}
        except Exception as exc:  # noqa: BLE001
            result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            try:
                finish_run(run_id, status=str(result["status"]),
                           error_message=result.get("error") if result["status"] != "success" else None)
            except Exception as exc:  # noqa: BLE001
                # 记账失败不许阻断释锁，但要把原因留在 state 上（否则又是静默）
                result = {**result, "run_log_error": f"{type(exc).__name__}: {exc}"}
            with _config_update_lock:
                CONFIG_UPDATE_STATES[task_id].update({
                    "running": False,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "log": str(log_path) if log_path is not None else None,
                    **result,
                })

    threading.Thread(target=worker, daemon=True, name=f"data-update-{task_id}").start()
    return dict(state)
