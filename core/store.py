from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from .atomicio import atomic_write_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("QUANT_UI_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
# 旧独立数据目录（历史迁移前位于 ~/quant_data；迁移后可直接指向 QUANT_UI_DATA_DIR）
LEGACY_DATA_DIR = Path(
    os.getenv("QUANT_UI_LEGACY_DATA_DIR", str(PROJECT_ROOT.parent.parent / "quant_data"))
).expanduser()
# 舆情数据目录（sentiment-mvp/data 统一放置在 quant_ui/data 下）
SENTIMENT_DIR = Path(
    os.getenv("QUANT_UI_SENTIMENT_DIR", str(DATA_DIR / "sentiment-mvp"))
).expanduser()
# QQ 机器人凭据/推送脚本所在目录（默认 ~/qqbot，与 .env.example 文档一致）
QQBOT_DIR = Path(
    os.getenv("QUANT_UI_QQBOT_DIR", str(Path.home() / "qqbot"))
).expanduser()
# 每日导出的 PG 快照（refresh_data.py --sync-pg 生成）
PG_PARQUET_DIR = DATA_DIR / "pg_parquet"
# CNEquity 管理的原始数据（日频按年分目录）
QUANT_DATASET_DIR = DATA_DIR / "quant_dataset"

# ── 子目录划分（stock/etf/fund/db/logs）
STOCK_DIR = DATA_DIR / "stock"
ETF_DIR = DATA_DIR / "etf"
FUND_DIR = DATA_DIR / "fund"
DB_DIR = DATA_DIR / "db"

PANEL_FILE = STOCK_DIR / "panel.parquet"
UNIVERSE_FILE = STOCK_DIR / "universe.csv"
TECH_FILE = STOCK_DIR / "tech.csv"
INDEX_FILE = STOCK_DIR / "index.parquet"  # 由 CNE step_index_bars_external 维护
META_FILE = STOCK_DIR / "meta.json"
ETF_FILE = ETF_DIR / "etf.csv"
ETF_PANEL_FILE = ETF_DIR / "etf_panel.parquet"
FUND_FILE = FUND_DIR / "fund.csv"
FUND_FEE_FILE = FUND_DIR / "fund_fee.parquet"  # 由 CNE step_fund_fees 维护
FUND_NAV_FILE = FUND_DIR / "fund_nav.parquet"
FUND_PANEL_FILE = FUND_DIR / "fund_panel.parquet"
PRED_CHANNEL_ENV = "QUANT_PRED_CHANNEL"


def pred_file(channel: str | None = None) -> Path:
    """按通道名解析 ML 预测分数文件。

    pred 原来只有一个写死的名字（pred_demo.parquet），任何一次训练只要带
    ``--write-pred`` 就会把它覆盖成"训练窗口内"的分数（实测把 2024-07~2026-10
    的生产分数冲成只剩 2024-07~2024-12），下游模拟盘/回测随即失去信号。

    通道化后：
      - 默认通道 ``demo`` → ``pred_demo.parquet``（生产，保持向后兼容）
      - 其他通道 ``X`` → ``pred_X.parquet``，互不覆盖
      - 解析顺序：显式 channel 参数 → 环境变量 ``QUANT_PRED_CHANNEL`` → ``demo``
    """
    name = (channel or os.getenv(PRED_CHANNEL_ENV, "") or "demo").strip()
    if not name or name == "demo":
        return STOCK_DIR / "pred_demo.parquet"
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_")
    return STOCK_DIR / f"pred_{safe}.parquet"


PRED_FILE = pred_file()  # 兼容旧引用（按导入时的通道解析）


def backup_pred_if_shrinking(path: Path, new_dates) -> Path | None:
    """写 pred 前的「覆盖区间收缩」守卫，返回备份路径（无收缩时返回 None）。

    生产分数文件 ``pred_demo.parquet`` 是全链路共用的信号源：回测引擎、
    模拟盘、门禁全部按 date×code 读取。历史上任何一次 ``--write-pred`` /
    ``predict_ml_composite`` 单日（或小窗口）预测都会把整份文件覆盖成
    「本次窗口内」的分数——docstring 上方记的是冲成 2024-07~2024-12，
    2026-12-06 再次发生（生产文件只剩 2026-11-25~2026-11-27 共 3 天），
    下游任何更早窗口的回测立刻失去信号，而引擎侧的唯一表现是「pred 因子
    全 NaN → 从不交易 → 净值恒 1.0」，不报错。

    规则：目标已存在，且新数据的日期区间**不能完整覆盖**旧文件区间时，
    先把旧文件字节复制到 ``<原名>.bak-shrink-<yyyyMMdd-HHmmss><后缀>``
    并返回该路径，调用方负责打可见告警。**不阻断写入**——单日增量预测是
    合法用法，但必须留下可回滚的原件，且不允许「悄悄变短」。
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        old = pd.read_parquet(path, columns=["date"])
    except Exception:                                  # pragma: no cover - 坏文件
        return None
    if old.empty:
        return None
    old_d = pd.to_datetime(old["date"])
    new_d = pd.to_datetime(pd.Series(list(new_dates)))
    new_d = new_d.dropna()
    if new_d.empty:
        return None
    old_min, old_max = old_d.min(), old_d.max()
    new_min, new_max = new_d.min(), new_d.max()
    if new_min <= old_min and new_max >= old_max:
        return None                                    # 覆盖住旧区间，无需备份
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.bak-shrink-{stamp}")
    backup.write_bytes(path.read_bytes())
    return backup


TECH_UNIVERSE = "科技TMT"
TECH_UNIVERSE_LEGACY = "科技行业"
WIDE_UNIVERSE = "沪深300+中证500+中证1000"
FUND_UNIVERSE = "场外基金"
FUND_UNIVERSE_LEGACY = "场外科技基金"

# 全市场口径（缺陷 JM，docs §70.168）。修前这三个名字在 `build_codes` 里都没有分支，
# 全部落进 else ⇒ 读到的是 `data/stock/universe.csv` 的 **1800 只**
# （= 沪深300+中证500+中证1000 的成分并集，占面板 5249 只的 34.3%），
# 于是「全部股票」与「沪深300+中证500+中证1000」在下拉框里是两个选项、实际是同一个池。
ALL_A_UNIVERSE = "全部A股"
ALL_A_UNIVERSE_LEGACY = "全部股票"
MAINBOARD_UNIVERSE = "全A主板"
ETF_UNIVERSE = "ETF"

# 下拉框可选项的**单一真源**（缺陷 JN，docs §70.169）。修前四个页面各写一份手写字面量：
# 主回测页 / 仪表盘 / 组合页只有「科技TMT / 宽基 / ETF / 场外基金」（连全A都选不到 ⇒
# 页面无法复现生产推分与交付门禁的全A口径读数），因子实验室写的是旧名「全部股票」，
# 持仓页又单独写「全A主板」。**UI 能送出的名字与后端真的实现分支持有的名字从来没有对账**
# ⇒ 任一侧多写一个字面量都会静默落进 `build_codes` 的 else（回退 1800 只宽基）。
# 顺序 = 展示顺序，小池在前（越大越慢）。
STOCK_UNIVERSE_CHOICES = (TECH_UNIVERSE, MAINBOARD_UNIVERSE, ALL_A_UNIVERSE, WIDE_UNIVERSE)
FUND_UNIVERSE_CHOICES = (ETF_UNIVERSE, FUND_UNIVERSE)
UNIVERSE_CHOICES = STOCK_UNIVERSE_CHOICES + FUND_UNIVERSE_CHOICES
KNOWN_UNIVERSES = frozenset(UNIVERSE_CHOICES)

# 页面默认池：沿用「科技TMT」（89 只，快），**不是**全A——全A一次回测重约 3 倍。
# 与 `BacktestRequest.universe` 同源，避免模型默认值与下拉框真源各写一份。
DEFAULT_UNIVERSE = TECH_UNIVERSE


def is_known_universe(name: str) -> bool:
    """名字是否是后端**真的实现了分支**的股票池（旧名先归一）。

    `build_codes` 的 else 分支是「未知池名回退宽基 + 告警」，判定必须与这里同源，
    否则「告警条件」和「实现分支」会各自漂移（纪律 80/81）。
    """
    return normalize_universe(name) in KNOWN_UNIVERSES


def normalize_universe(name: str) -> str:
    """归一化旧名，兼容存量账户/回测参数。

    同时去除首尾和中间的多余空格，使 "科技 TMT" 能匹配 "科技TMT"。
    """
    name = name.strip()
    # 去除中文与拉丁字符之间的空格，兼容用户输入 "科技 TMT" 等带空格变体
    name = name.replace(" ", "").replace("\u3000", "")
    if name == TECH_UNIVERSE_LEGACY:
        return TECH_UNIVERSE
    if name == FUND_UNIVERSE_LEGACY:
        return FUND_UNIVERSE
    if name == ALL_A_UNIVERSE_LEGACY:
        return ALL_A_UNIVERSE
    return name


def ensure_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STOCK_DIR.mkdir(parents=True, exist_ok=True)
    ETF_DIR.mkdir(parents=True, exist_ok=True)
    FUND_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)


def save_panel(panel: pd.DataFrame) -> None:
    ensure_dir()
    fd, tmp = tempfile.mkstemp(dir=str(DATA_DIR), prefix=".panel.", suffix=".parquet.tmp")
    os.close(fd)
    try:
        panel.to_parquet(tmp, index=False)
        os.replace(tmp, PANEL_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def save_fund_panel(panel: pd.DataFrame) -> None:
    ensure_dir()
    fd, tmp = tempfile.mkstemp(dir=str(DATA_DIR), prefix=".fund_panel.", suffix=".parquet.tmp")
    os.close(fd)
    try:
        panel.to_parquet(tmp, index=False)
        os.replace(tmp, FUND_PANEL_FILE)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_csv(df: pd.DataFrame, path: Path) -> None:
    ensure_dir()
    # lineterminator="\n": pandas defaults to os.linesep on Windows, and
    # to_csv already emits "\r\n" inside the string, so atomic_write_text
    # (text mode) would double every carriage return ("\r\r\n") and poison
    # the last column name for downstream readers.
    atomic_write_text(path, df.to_csv(index=False, lineterminator="\n"))


def save_meta(extra: dict | None = None) -> None:
    meta = {"last_update": datetime.now().isoformat(timespec="seconds")}
    if extra:
        meta.update(extra)
    atomic_write_text(META_FILE, json.dumps(meta, ensure_ascii=False, indent=2))


def load_meta() -> dict:
    if not META_FILE.exists():
        return {}
    try:
        return json.loads(META_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}

