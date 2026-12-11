"""ST（风险警示板）横截面剔除：把 ST 票从因子评估横截面中剔除。

**做法**：在被 ST 的 (datetime, instrument) 行把**因子值**置 NaN，而不是给 label
打 NaN、也不改动 panel —— 所有 metric 的 ``np.isfinite`` 有限值掩码会自动剔除
这些样本（IC/ICIR/十分位/组合回测/月度稳健性/覆盖率/引擎回测一致生效），一处
生效、全链路一致；panel 与 label 保持原样，label 身份缓存（``metrics/_label_cache``）
与 ``artifacts/factor_value_cache`` 的因子值缓存不被污染。

**数据源**：CNE curated ``stock_st`` 数据集（一行 = 某交易日某票处于风险警示板；
未出现 = 当日非 ST），已与 baostock 逐日 ``isST`` 真值全量对账（precision/recall = 1.0）。
**不用 panel 自带的 ``is_st`` 列**：CNE ``stock_daily_wide`` 的 ``is_st`` 在
2020~2026 面板上对上述真值 precision 0.9988 但 **recall 仅 0.2942**
（漏报 13.3 万个 ST 票日），拿它做剔除会系统性漏掉约 70% 的 ST 样本。

**接入点**（同一份掩码，口径一致）：
- ``EvaluationEngine.evaluate``：train_screen / train_screen_lite / validation /
  size_neutral_validation / production_delivery 全 profile；
- ``ingest.compute_ingest_metrics``：submit 的 train / val / test(盲测) / 全窗指标；
- ``submit`` 直接消费因子值的组合回测与 engine_gate；
- ``eval.service._maybe_engine_preview``（val 引擎预演）、``population.screen_expr``（群体筛）。

**开关**：默认开启；``ALPHA_ST_MASK=0``（或 false/no/off）关闭。数据集缺失/不可读时
记 warning 并跳过（fail-open，绝不中断挖掘）。ETF（``asset_type != "stock"`` 或无
ST 代码命中）不受影响——ST 成员集合只含股票代码，按 symbol 精确 join。

**成本**：成员表进程级缓存（读一次 parquet，~0.15s）；行掩码按 panel 索引身份
缓存（weakref + ``is`` 校验，范式同 ``metrics/tradable.py``），8.2M 行面板首建
~0.35s（候选票过滤 + 复合键 join），同 session 后续评估摊销为 0。
"""
from __future__ import annotations

import logging
import os
import threading
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DATASET = "stock_st"
_PART_GLOB = "trade_date=*/part-merged.parquet"
# 复合键：品种序号 * 2^21 + 日期序号（距 1970 的天数 < 2^21 ≈ 5700 年）
_KEY_SHIFT = 1 << 21
_NS_PER_DAY = 86_400_000_000_000
_CACHE_MAX = 8  # 行掩码缓存条数（每条约 len(panel) 字节）
_FALSY = {"0", "false", "no", "off", "none", ""}

# 行掩码缓存：键 = id(panel.index)；值 = (索引弱引用, bool ndarray, 诊断 dict)
_MASK_CACHE: "OrderedDict[int, tuple[weakref.ref, np.ndarray, dict[str, Any]]]" = OrderedDict()
# ST 成员表缓存：键 = 数据集目录字符串；值 = (membership, 诊断) 或 None（不可用）
_MEMBERSHIP: dict[str, "tuple[_Membership, dict[str, Any]] | None"] = {}
_LOCK = threading.RLock()
_WARNED: set[str] = set()  # 同一原因只告警一次（fail-open 路径可能被调用数千次）


def _warn_once(key: str, message: str, *args: Any) -> None:
    with _LOCK:
        if key in _WARNED:
            return
        _WARNED.add(key)
    logger.warning(message, *args)


class _Membership:
    """ST 成员表：symbols（唯一代码 Index）+ keys（复合键哈希 Index，查成员 O(1)）。"""

    __slots__ = ("symbols", "keys")

    def __init__(self, symbols: pd.Index, keys: pd.Index) -> None:
        self.symbols = symbols
        self.keys = keys


def _enabled() -> bool:
    """``ALPHA_ST_MASK`` 逃生舱：未设置/空 → 开启；显式 0/false/no/off → 关闭。"""
    raw = os.environ.get("ALPHA_ST_MASK")
    if raw is None:
        return True
    return str(raw).strip().lower() not in _FALSY


def _repo_root() -> Path:
    # alphaagent/factor/metrics/st_mask.py → 上溯 3 层 = 仓库根
    return Path(__file__).resolve().parents[3]


_MAIN_ROOT: "Path | None | bool" = False  # False = 未解析；None = 解析不到
_DATASET_DIR: "Path | None | bool" = False  # 自动发现的 dataset_dir 进程级缓存


def _main_checkout_root() -> Path | None:
    """主检出根目录（worktree 里 ``CNEquity`` 数据只存在于主检出）。

    **为什么需要**：``_repo_root()`` 按 ``__file__`` 上溯，在 worktree 里指到
    ``<主检出>/.worktrees/<name>``——那里的 ``CNEquity`` 只有源码没数据
    （``data/quant_dataset/_cnequity/curated/stock_st`` 不存在）⇒ ``dataset_dir()``
    返回 ``None`` ⇒ ``st_row_mask`` 返回 ``None`` ⇒ ``_enrich_trade_flags`` 回落到
    CNE 面板 ``is_st``（2018–2024 **全为 0**，缺陷 EQ）⇒ 引擎按板块 10% 判涨跌停
    （缺陷 ED）且 ``exclude_st`` 一只也剔不掉（缺陷 GG），**两者都静默空转**。
    所有在本 worktree 里跑的诊断读数都踩这一条，且症状与「这批票本来没有 ST」无法区分。

    ``git rev-parse --git-common-dir`` 在 worktree 内返回主检出的 ``.git``，
    其父目录即主检出根；取不到再退回 ``<仓库根>/../..``（本仓库
    ``<主检出>/.worktrees/<name>`` 布局）。结果进程级缓存（一次 ``git`` 子进程）。
    """
    global _MAIN_ROOT
    if _MAIN_ROOT is not False:
        return _MAIN_ROOT  # type: ignore[return-value]

    root = _repo_root()
    main: Path | None = None
    try:
        import subprocess

        out = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        text = (out.stdout or "").strip().splitlines()
        if out.returncode == 0 and text:
            cand = Path(text[0])
            # 普通检出返回 <root>/.git；worktree 返回 <main>/.git
            main = cand.parent if cand.name == ".git" else cand
    except Exception:  # noqa: BLE001 — 没有 git / 超时都只是少一个候选目录
        main = None
    if main is None:
        # <主检出>/.worktrees/<name> → parents[2]
        try:
            main = root.parents[2]
        except IndexError:
            main = None
    if main is not None and main.resolve() == root.resolve():
        main = None  # 不是 worktree，别重复一遍
    _MAIN_ROOT = main
    return main


def _data_roots() -> list[Path]:
    """候选仓库根（当前检出优先 → 主检出 → 上一层）：去重、保持顺序。"""
    cands: list[Path] = [_repo_root()]
    main = _main_checkout_root()
    if main is not None:
        cands.append(main)
    try:
        cands.append(_repo_root().parents[1])
    except IndexError:
        pass
    seen: set[str] = set()
    out: list[Path] = []
    for c in cands:
        try:
            key = str(c.resolve())
        except OSError:
            key = str(c)
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def dataset_dir() -> Path | None:
    """ST 数据集目录：``ALPHA_ST_MASK_PATH`` 优先，否则仓库内 CNE curated 默认路径。

    默认路径不存在时尝试从 CNE 运行时配置 ``[data].root`` 推导（数据湖可被
    配置迁移到别处）；都不可用返回 ``None``（调用方 fail-open）。

    **候选仓库根不止一个**（``_data_roots()``：当前检出 → 主检出 → 上一层）：
    worktree 里的 ``CNEquity`` 只有源码、没有 ``data/quant_dataset/_cnequity``，
    只认当前检出会让 ST 掩码在 worktree 里恒不可用（详细成因见
    ``_main_checkout_root``）。结果进程级缓存——这里会被面板/评估热路径反复调用。

    ``ALPHA_ST_MASK_PATH`` 仅接受候选仓库根目录内的路径（白名单 = 候选根，
    不再收窄到 ``CNEquity``），防止环境变量被注入任意路径读取 parquet。
    收窄到 ``CNEquity`` 是手挑前缀（纪律 102）：仓库内其它合法数据位置
    （迁移后的 ``data/quant_dataset``、测试夹具的临时目录）会被一并拒绝，
    表现是「路径设了但 ST 掩码恒不可用」，比不设路径更难查。
    """
    global _DATASET_DIR
    env_set = bool((os.environ.get("ALPHA_ST_MASK_PATH") or "").strip())
    # 环境变量优先且**不进缓存**（测试与运维会中途改它）；只有自动发现才缓存
    if env_set:
        return _resolve_dataset_dir()
    if _DATASET_DIR is not False:
        return _DATASET_DIR  # type: ignore[return-value]

    resolved = _resolve_dataset_dir()
    _DATASET_DIR = resolved
    return resolved


def _resolve_dataset_dir() -> Path | None:
    env = os.environ.get("ALPHA_ST_MASK_PATH")
    if env and str(env).strip():
        cand = Path(str(env).strip())
        roots = _data_roots()
        try:
            cand_resolved = cand.resolve()
            ok = any(
                cand_resolved == r.resolve() or r.resolve() in cand_resolved.parents
                for r in roots
            )
        except OSError:
            cand_resolved = cand.absolute()
            ok = any(
                cand_resolved == r.absolute() or r.absolute() in cand_resolved.parents
                for r in roots
            )
        if ok:
            return cand
        logger.warning(
            "ST 掩码：ALPHA_ST_MASK_PATH=%s 不在仓库目录 %s 内，忽略该路径",
            env,
            [str(r) for r in roots],
        )
        return None

    for repo in _data_roots():
        root = repo / "CNEquity"
        default = root / "data" / "quant_dataset" / "_cnequity" / "curated" / DATASET
        if default.is_dir():
            if repo.resolve() != _repo_root().resolve():
                # worktree 里跑到主检出的数据：留一行可见记录（口径来源变了要能追）
                logger.info(
                    "ST 掩码：当前检出无 %s，改用主检出 %s（缺陷类 EQ/ED/GG 的同族："
                    "worktree 里数据只存在于主检出）",
                    DATASET,
                    default,
                )
            return default

        cfg = root / "configs" / "cnequity.quant_dataset.toml"
        if cfg.is_file():
            try:
                import tomllib

                data = tomllib.loads(cfg.read_text(encoding="utf-8"))
                rel = str((data.get("data") or {}).get("root") or "").strip()
                if rel:
                    # 配置内 root 相对配置文件所在目录（CNE 以 cwd=CNEquity 加载）
                    cand = (cfg.parent / rel).resolve() / "curated" / DATASET
                    if cand.is_dir():
                        return cand
            except Exception as exc:  # noqa: BLE001 — 配置解析失败只降级不抛
                logger.warning("ST 掩码：CNE 配置解析失败（%s）", exc)
    return None


def _to_days(values: Any) -> np.ndarray:
    """datetime 序列 → 距 1970-01-01 的天数（int64，与时区/单位无关）。"""
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize().to_numpy(dtype="datetime64[ns]").astype(np.int64) // _NS_PER_DAY


def _load_membership(root: Path) -> tuple[_Membership, dict[str, Any]] | None:
    """读全部月度分区 → (symbol, trade_date) 成员表；失败返回 None（fail-open）。"""
    cache_key = str(root)
    with _LOCK:
        if cache_key in _MEMBERSHIP:
            return _MEMBERSHIP[cache_key]

    result: tuple[_Membership, dict[str, Any]] | None = None
    warn: str | None = None
    try:
        import pyarrow.parquet as pq

        files = sorted(root.glob(_PART_GLOB))
        if not files:
            warn = f"数据集目录无分区文件: {root}"
        else:
            frames = []
            for path in files:
                # ParquetFile.read 而非 read_table：分区目录名 trade_date=YYYY-MM
                # 会被 pyarrow 当 hive 分区推断成字符串列，与文件内 date32 列冲突。
                frames.append(
                    pq.ParquetFile(path).read(columns=["symbol", "trade_date"]).to_pandas()
                )
            raw = pd.concat(frames, ignore_index=True).drop_duplicates()
            symbols = pd.Index(raw["symbol"].astype(str).unique())
            codes = symbols.get_indexer(raw["symbol"].astype(str).to_numpy())
            days = _to_days(raw["trade_date"])
            keys = pd.Index(codes.astype(np.int64) * _KEY_SHIFT + days)
            diag = {
                "source": str(root),
                "n_files": len(files),
                "n_rows": int(len(raw)),
                "n_symbols": int(len(symbols)),
                "start": str(pd.Timestamp(int(days.min()), unit="D").date()),
                "end": str(pd.Timestamp(int(days.max()), unit="D").date()),
            }
            result = (_Membership(symbols, keys), diag)
            logger.info(
                "ST 掩码：成员表就绪 %d 行 / %d 代码 / %s~%s（%s）",
                diag["n_rows"], diag["n_symbols"], diag["start"], diag["end"], root,
            )
    except Exception as exc:  # noqa: BLE001 — 数据源异常一律降级为"不剔除"
        warn = f"{type(exc).__name__}: {exc}"

    if result is None:
        _warn_once(
            f"membership:{root}",
            "ST 掩码数据源不可用（%s）：%s；本次评估跳过 ST 剔除（fail-open）",
            root, warn,
        )
    with _LOCK:
        _MEMBERSHIP[cache_key] = result
        return _MEMBERSHIP[cache_key]


def _build_mask(index: pd.MultiIndex, membership: _Membership) -> np.ndarray:
    """panel 索引 → ST 行掩码（True = ST，应剔除）。"""
    inst = pd.Index(index.get_level_values("instrument").astype(str))
    day = _to_days(index.get_level_values("datetime"))
    mask = np.zeros(len(index), dtype=bool)
    # 先按代码粗筛（ST 代码全市场仅 ~800 个），只对候选行做日期 join
    cand = np.asarray(inst.isin(membership.symbols.to_numpy()), dtype=bool)
    if not cand.any():
        return mask
    codes = membership.symbols.get_indexer(inst[cand].to_numpy())
    # 防御：symbols 含重复时 get_indexer 只返回首个位置，复合键会错配。
    # 正常路径 _load_membership 已 unique()，此处仅防外部构造的 membership。
    if not membership.symbols.is_unique:
        logger.warning("ST 掩码：membership.symbols 含重复代码，跳过 ST 剔除（fail-open）")
        return mask
    key = codes.astype(np.int64) * _KEY_SHIFT + day[cand]
    mask[cand] = membership.keys.get_indexer(key) >= 0
    return mask


def st_row_mask(panel: pd.DataFrame, *, asset_type: str | None = None) -> np.ndarray | None:
    """ST 行掩码（True = 该行是 ST）；关闭/不可用/非股票时返回 ``None``。

    按 panel **索引身份**缓存（``id(index)`` + weakref ``is`` 校验，防 id 复用误命中），
    8.2M 行面板首建一次，同 session 后续评估直接命中。
    """
    if not _enabled():
        return None
    if asset_type is not None and str(asset_type) != "stock":
        return None
    if not isinstance(panel, pd.DataFrame) or len(panel) == 0:
        return None
    if not isinstance(panel.index, pd.MultiIndex) or panel.index.nlevels < 2:
        return None

    index = panel.index
    key = id(index)
    with _LOCK:
        hit = _MASK_CACHE.get(key)
        if hit is not None:
            ref, cached, diag = hit
            if ref() is index:
                _MASK_CACHE.move_to_end(key)
                return cached
            _MASK_CACHE.pop(key, None)

        root = dataset_dir()
        if root is None:
            _warn_once(
                "dataset_missing",
                "ST 掩码数据源缺失（候选根 %s 下均无 CNEquity/data/quant_dataset/"
                "_cnequity/curated/%s，且 ALPHA_ST_MASK_PATH 未设置）；跳过 ST 剔除"
                "（fail-open）——注意引擎的 is_st 会回落 CNE 口径，那里 2018–2024 全为 0"
                "（缺陷 EQ/ED/GG 同族，§70.247）",
                [str(r) for r in _data_roots()],
                DATASET,
            )
            return None
        loaded = _load_membership(root)
        if loaded is None:
            return None

        try:
            membership, mem_diag = loaded
            mask = _build_mask(index, membership)
        except Exception as exc:  # noqa: BLE001 — 掩码构建失败不得中断评估
            logger.warning("ST 掩码构建失败（%s: %s）；跳过 ST 剔除（fail-open）", type(exc).__name__, exc)
            return None
        mask.setflags(write=False)
        diag = {
            "available": True,
            "n_rows": int(len(mask)),
            "n_st_rows": int(mask.sum()),
            "st_row_share": round(float(mask.mean()), 6),
            "membership": mem_diag,
        }
        _MASK_CACHE[key] = (weakref.ref(index), mask, diag)
        _MASK_CACHE.move_to_end(key)
        while len(_MASK_CACHE) > _CACHE_MAX:
            _MASK_CACHE.popitem(last=False)
        return mask


def _nan_at(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """按掩码置 NaN（保持输入 float dtype；非浮点输入升为 float32）。"""
    if arr.dtype.kind != "f" or arr.dtype == np.float16:
        arr = arr.astype(np.float32)
    arr[mask] = np.nan
    return arr


def mask_values(
    values: Any,
    panel: pd.DataFrame,
    *,
    asset_type: str | None = None,
) -> Any:
    """因子值在 ST 行置 NaN（返回新对象，不改动入参）；不可用/关闭时原样返回。"""
    mask = st_row_mask(panel, asset_type=asset_type)
    if mask is None or not bool(mask.any()):
        return values
    if isinstance(values, pd.Series):
        if len(values) != len(mask):
            return values
        out = _nan_at(values.to_numpy(copy=True), mask)
        return pd.Series(out, index=values.index, name=values.name)
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.shape[0] != len(mask):
        return values
    return _nan_at(arr.copy(), mask)


def st_mask_info(panel: pd.DataFrame, *, asset_type: str | None = None) -> dict[str, Any]:
    """诊断信息（不含掩码数组）：可用性 / 行数 / ST 行数与占比 / 成员表元信息。"""
    if not _enabled():
        return {"available": False, "reason": "disabled_by_env", "st_row_share": 0.0}
    mask = st_row_mask(panel, asset_type=asset_type)
    if mask is None:
        root = dataset_dir()
        return {
            "available": False,
            "reason": "dataset_unavailable" if root is None else "unavailable",
            "dataset_dir": str(root) if root is not None else None,
            "st_row_share": 0.0,
        }
    with _LOCK:
        hit = _MASK_CACHE.get(id(panel.index))
        diag = dict(hit[2]) if hit is not None and hit[0]() is panel.index else {}
    diag.setdefault("n_rows", int(len(mask)))
    diag.setdefault("n_st_rows", int(mask.sum()))
    diag.setdefault("st_row_share", round(float(mask.mean()), 6))
    return diag


def clear_cache() -> None:
    """清空成员表与行掩码缓存（测试用）。"""
    with _LOCK:
        _MASK_CACHE.clear()
        _MEMBERSHIP.clear()
