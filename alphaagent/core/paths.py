"""仓库路径常量 + 多检出数据根解析。

**为什么需要多根**：数据（``CNEquity/data/quant_dataset/_cnequity``）只在主检出里，
worktree（``<主检出>/.worktrees/<name>``）里 ``CNEquity`` 只有源码没有数据。
按 ``__file__`` 上溯拿到的根在 worktree 里**结构完整但数据为空** ⇒ 依赖它的
loader 全部静默降级成「本地没有」。``data_roots()`` 给出候选根序列（当前检出 →
主检出 → 上一层），由调用方逐根探测。详见 §70.247（缺陷 NI）/ §70.249（缺陷 NJ）。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_MAIN_ROOT: "Path | None | bool" = False  # False = 未解析；None = 解析不到


def repo_root() -> Path:
    """当前检出根（worktree 里 = ``<主检出>/.worktrees/<name>``）。"""
    return ROOT


def main_checkout_root() -> Path | None:
    """主检出根；当前不是 worktree 或解析不到时返回 ``None``。

    ``git rev-parse --git-common-dir`` 在 worktree 内返回主检出的 ``.git``，
    其父目录即主检出根；取不到再退回 ``<仓库根>/../..``（本仓库 worktree 布局）。
    结果进程级缓存（至多一次 ``git`` 子进程）。
    """
    global _MAIN_ROOT
    if _MAIN_ROOT is not False:
        return _MAIN_ROOT  # type: ignore[return-value]

    root = repo_root()
    main: Path | None = None
    try:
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
        try:
            main = root.parents[2]
        except IndexError:
            main = None
    if main is not None and main.resolve() == root.resolve():
        main = None  # 不是 worktree，别重复一遍
    _MAIN_ROOT = main
    return main


def data_roots() -> list[Path]:
    """候选仓库根（当前检出优先 → 主检出 → 上一层）：去重、保持顺序。"""
    cands: list[Path] = [repo_root()]
    main = main_checkout_root()
    if main is not None:
        cands.append(main)
    try:
        cands.append(repo_root().parents[1])
    except IndexError:
        pass
    seen: set[str] = set()
    out: list[Path] = []
    for cand in cands:
        try:
            key = str(cand.resolve())
        except OSError:
            key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        out.append(cand)
    return out


def resolve_in_data_roots(rel: str) -> Path | None:
    """在候选根下逐根探测 ``rel``，返回第一个存在的目录/文件；都没有返回 ``None``。"""
    for root in data_roots():
        cand = root / rel
        try:
            if cand.exists():
                return cand
        except OSError:  # 权限/断链都只算「这根不行」
            continue
    return None
ARTIFACTS_DIR = ROOT / "artifacts"
MARKET_DIR = ARTIFACTS_DIR / "market"
MARKET_HQ_PATH = MARKET_DIR / "daily_hq.parquet"
PANEL_PATH = ARTIFACTS_DIR / "panel" / "panel_1d.parquet"
FUNDAMENTAL_DIR = ARTIFACTS_DIR / "fundamental"
FUNDAMENTAL_QUARTERLY_PATH = FUNDAMENTAL_DIR / "quarterly.parquet"
DISCLOSURE_CALENDAR_PATH = FUNDAMENTAL_DIR / "disclosure_calendar.parquet"
INDUSTRY_DIR = ARTIFACTS_DIR / "industry"
INDUSTRY_SW_PATH = INDUSTRY_DIR / "sw_l1_membership.parquet"
INDEX_DIR = ARTIFACTS_DIR / "index"
FACTORZOO_DIR = ARTIFACTS_DIR / "alphaagent" / "factorzoo" / "production_main"
FACTOR_EXPR_DIR = FACTORZOO_DIR / "expressions"
# 每研究模式一份的 ResearchSpec 用户覆盖（门槛文件）：前端编辑保存、CLI/Web/晋升全链路生效
RESEARCH_SPECS_DIR = ARTIFACTS_DIR / "alphaagent" / "research_specs"
# 因子中台索引（派生物，可由 scripts/backfill_factor_uid.py 全量重建）
FACTOR_INDEX_PATH = ARTIFACTS_DIR / "alphaagent" / "factor_index.db"
CONFIGS_DIR = ROOT / "configs"
MLS_FMB_PERCENTILES_PATH = FACTORZOO_DIR / "mls_fmb_percentiles.json"
MINING_REGISTRY_PATH = FACTORZOO_DIR / "mining_delivered_registry.json"
