"""组合因子库（composite factors）：把 ML/简单加权组合的运行产物固化为
可复现的"组合因子"条目，供前端 ML 组合页点开查看构成/指标/复现命令。

存储选型（2026-09-09）：SQLite 单文件 ``artifacts/alphaagent/composite_factors.db``
（WAL）——条目量级小（数十级）、按名称/方案检索 + 前端详情直读都够用，
且与仓库既有 factor_index.db / research_memory.db 的单文件 SQLite 惯例一致；
组合分数矩阵本身不进库，仍存 parquet（条目 out_dir 内，回测引擎可直接消费），
库里只存路径与全部复现元数据。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from alphaagent.core.label_horizon import horizon_of, horizon_token
from backend.ic_significance_view import ic_significance_readout

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "artifacts" / "alphaagent" / "composite_factors.db"

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS composite_factors (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    scheme TEXT NOT NULL,
    created_at TEXT NOT NULL,
    train_id TEXT,
    out_dir TEXT NOT NULL,
    score_path TEXT,
    params_json TEXT,
    provenance_json TEXT,
    metrics_json TEXT,
    features_json TEXT,
    note TEXT,
    combo_fp TEXT
);
"""

# 方案 → 复现所需的方法学说明（详情页展示）
_METHOD_NOTES = {
    "ml": "ML 学习加权：Ridge/LightGBM walk-forward 逐折拟合，OOS 预测混合为组合分数。",
    "equal": "等权 1/N：每折 train 段估计各因子符号（IC 均值方向），OOS 段在场因子等权平均；不做因子挑选。",
    "icir": "ICIR 加权：每折 train 段计算各因子日度 RankIC 的均值/标准差（ICIR），按 |ICIR| 归一加权 OOS 分数；符号随 train 段 IC 方向。",
    "hrp": "HRP 加权：每折 train 段计算因子间日度 RankIC 相关矩阵 → 层次聚类（距离=√(1-ρ)）→ 树内逆方差分配权重，应用到该折 OOS；窗口/系数归一化的同骨架变体视为同构。权重只由 train 段估计，无未来信息。",
}


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute(_SCHEMA)
    # 幂等迁移：老表补 combo_fp 列
    try:
        con.execute("ALTER TABLE composite_factors ADD COLUMN combo_fp TEXT")
    except sqlite3.OperationalError:
        pass
    return con


def _find_score_file(out_dir: Path) -> str | None:
    """out_dir 内分数 parquet 探测：优先新命名 scores.parquet，回退历史 hrp_scores.parquet。"""
    for cand in ("scores.parquet", "hrp_scores.parquet"):
        p = out_dir / cand
        if p.is_file():
            return str(p)
    return None


_INGEST_RULE = "signed_ic_mean_same_horizon"


# ── 口径块与「持有周期」判据（缺陷 OH，§70.273，2026-12-12）────────────────────
# 为什么需要这一层：``oos_ic_blended.ic_mean`` 是「某一份预测标签的截面 Spearman 均值」，
# 而**标签由 `--label-days` 决定**。5 日标签与 20 日标签的 IC 不是同一个量——20 日的
# 前向收益窗口彼此重叠 4/5、噪声结构与横截面分散度都不同（§70.272 已实测同一批因子
# 在两套节拍上差 0.0255~0.0522）。修前本模块拿它当**同一条标尺**用：
#   ①`compute_combo_fingerprint` 只哈希 `scheme|features|mining_end`，**不含持有周期**
#     ⇒ 同特征、同挖掘终点、只改 `--label-days` 的两次 run 被视为「同一个条目」；
#   ②`compare_composite_quality` 裸比 `ic_mean` ⇒ 一旦撞上，长周期与短周期的 run 互相覆盖，
#     写下的原因词还是 `new_ic_higher` / `duplicate_inferior`（=「实测更差」）；
#   ③条目本身不落口径块 ⇒ 事后无法回答「这条和那条是在同一个预测窗口上比的吗」。
# 处置：指纹收进 `label_days`（`_FP_VERSION=2`，旧指纹保留作存量查找），条目落 `caliber`，
# 比较加第三态（周期未知/周期不同 ⇒ `unknown`，不许落到「更差」那侧）。
_FP_VERSION = 2

# 影响「这个 IC 是什么意思」的运行身份键：标签节拍、平滑窗口（跟随节拍）、方案与模型、
# 训练/切分口径。只用于**落盘与展示**，比较只认 `_HORIZON_KEY`（其余键今天没有解耦的
# 实验证据，凭它们拒绝比较会把库锁死；纪律 356 只要求「相减的两个数同尺」）。
_CALIBER_KEYS: tuple[str, ...] = (
    "label_days",
    "score_smooth",
    "scheme",
    "eval_mode",
    "isolation",
    "blend_weight",
    "split_models",
    "modes",
    "model",
    "train_months",
    "step_months",
    "purge_days",
    "max_corr",
)
_HORIZON_KEY = "label_days"


def _horizon_token(value: Any) -> str:
    """Ingredient 用：``label_days`` → 指纹里的字符串。读不出就留空（不猜）。

    实现只有一份，在 ``alphaagent.factor.stacking.caliber``（训练列表展示侧也读同一个数，
    缺陷 OI / §70.274）；这里只是本模块的老名字别名，避免两处判据各自漂移。
    """
    return horizon_token(value)


def _horizon_of(caliber: dict[str, Any] | None) -> int | None:
    """口径块里的持有周期：读不出/非有限/非正 ⇒ ``None``（第三态，**不是** 0、不是 5）。"""
    return horizon_of(caliber)


def _caliber_from_report(report: Any) -> dict[str, Any]:
    """从一份 report 取口径块：``report["args"]``（§70.264 起随 run 落盘）优先，顶层读数兜底。

    两者都缺的键留 ``None``（「不知道」），绝不填默认值——默认值会把一次 20 日标签的 run
    写成 5 日（纪律 339：能复现的证据必须随产物落盘）。
    """
    out: dict[str, Any] = {}
    if not isinstance(report, dict):
        return dict.fromkeys(_CALIBER_KEYS)
    args = report.get("args") if isinstance(report.get("args"), dict) else {}
    for key in _CALIBER_KEYS:
        out[key] = args.get(key, report.get(key))
    return out


def _caliber_from_stored(metrics: Any, provenance: Any = None) -> dict[str, Any]:
    """从**库里那条记录**取口径块：新条目读 ``metrics["caliber"]``，存量条目读 provenance。

    存量 17 条里 metrics_json **一条口径都没有**（键集只有 oos_ic/decay/gate 那几样），
    但 provenance_json 有 `label_days`/`score_smooth` ⇒ 回落到它，别把「没记在新位置」
    读成「不知道」（§70.269 同族：存量条目的口径读得出来就必须读）。
    """
    out: dict[str, Any] = dict.fromkeys(_CALIBER_KEYS)
    # 三个来源按可信度排：条目自己的口径块 → 入库时的 provenance → 传入 dict 的顶层键
    # （顶层键只在单测/临时 dict 里出现，库里那条 metrics_json 的口径不会摊在顶层）。
    sources = [metrics.get("caliber") if isinstance(metrics, dict) else None,
               provenance,
               metrics]
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key in _CALIBER_KEYS:
            if out.get(key) is None and src.get(key) is not None:
                out[key] = src.get(key)
    return out


def _ic_mean(block: Any) -> float | None:
    """取 ``oos_ic_blended.ic_mean``（OOS 混合池化 IC 均值）。

    **取不到就返回 ``None``，不回落 0.0**：0.0 是一个合法的 IC 取值（模型毫无排序力），
    回落成 0 会让「这次没算出 IC」与「IC 恰好为零」在入库判定里完全等价（§70.250 / 纪律 243）。
    """
    if not isinstance(block, dict):
        return None
    oos = block.get("oos_ic_blended")
    if not isinstance(oos, dict):
        return None
    raw = oos.get("ic_mean")
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def compare_composite_quality(
    new_metrics: Any,
    existing_metrics: Any,
    *,
    new_caliber: dict[str, Any] | None = None,
    existing_caliber: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """判定「新 run 是否值得覆盖同指纹的已有条目」——三态比较，缺失 ≠ 零，带符号，**且同口径**。

    为什么不用 ``abs(ic_mean)``（修前写法）
        组合分数是给 long-only top-N 用的：``ic_mean < 0`` 意味着排序方向反了（多头买到最差的
        那批）。修前 ``abs()`` 让一个 ``−0.1305`` 的反向 run 赢过所有正确方向的条目
        （实测库里 17 条 ``ic_mean`` 最大只有 ``+0.0887``）⇒ **方向坏掉的模型反而最容易被
        判定为「更好」并覆盖掉它能找到的第一条正确条目**。这里改为带符号直接比较。

    为什么还要比「持有周期」（缺陷 OH，§70.273）
        ``ic_mean`` 的标签由 ``--label-days`` 决定，5 日与 20 日是两把尺子（§70.272 实测同一批
        因子两套节拍差 0.0255~0.0522）。只比大小等于「拿 20 日标签的组合 IC 去赢 5 日标签的
        条目」，而落库的原因词会写成「实测更差」——报告一次没有发生过的比较（纪律 301/356）。

    三态语义
        · ``new_ic is None`` ⇒ ``decision="unknown"``（``reason="new_ic_missing"``）；
        · ``existing_ic is None`` ⇒ ``decision="overwrite"``（``reason="existing_ic_missing"``，
          旧条目没有证据，覆盖不丢可读读数）；
        · 两端周期有一个读不出 ⇒ ``unknown`` + ``reason="caliber_unknown"``（**不许**落到
          「更差」那侧：库里存量条目的 `metrics_json` 没有口径块，能读出来就靠 provenance）；
        · 两端周期不同 ⇒ ``unknown`` + ``reason="horizon_mismatch"``，两个周期值随结果下发；
        · 两端同周期 ⇒ 严格 ``new > existing`` 才覆盖，否则 ``duplicate_inferior``。

    返回的 ``rule`` / ``decision`` / ``reason`` / ``caliber_match`` 会随入库结果落库，供事后回答
    「这条为什么被覆盖 / 为什么被跳过」。
    """
    if new_caliber is None:
        new_caliber = _caliber_from_report(new_metrics)
    if existing_caliber is None:
        existing_caliber = _caliber_from_stored(existing_metrics)
    new_ic = _ic_mean(new_metrics)
    old_ic = _ic_mean(existing_metrics)
    new_ld = _horizon_of(new_caliber)
    old_ld = _horizon_of(existing_caliber)
    res: dict[str, Any] = {
        "new_ic_mean": new_ic,
        "existing_ic_mean": old_ic,
        "rule": _INGEST_RULE,
        "decision": "unknown",
        "reason": "",
        "new_label_days": new_ld,
        "existing_label_days": old_ld,
        # 三态：True=同口径 / False=明确不同 / None=有一端读不出
        "caliber_match": (
            None if (new_ld is None or old_ld is None) else (new_ld == old_ld)
        ),
    }
    if new_ic is None:
        res["reason"] = "new_ic_missing"
        return res
    if old_ic is None:
        res["decision"] = "overwrite"
        res["reason"] = "existing_ic_missing"
        return res
    if new_ld is None or old_ld is None:
        res["reason"] = "caliber_unknown"
        return res
    if new_ld != old_ld:
        res["reason"] = "horizon_mismatch"
        return res
    if new_ic > old_ic:
        res["decision"] = "overwrite"
        res["reason"] = "new_ic_higher"
    else:
        res["decision"] = "skip"
        res["reason"] = "duplicate_inferior"
    return res


from backend.report_io import read_report_json

_read_report_json = read_report_json


# ── 复现命令的「运行身份参数」（§70.263 / 缺陷 NX，2026-12-12）───────────────
# 一张一键复现命令唯一的价值是「照着跑 = 同一次 run」。修前只印 5~7 个参数、其余静默落回
# 脚本默认值，还把 --out-dir 指回**被复现的那个目录**（等于用默认参数覆盖掉证据）。
# 取值优先级：params.json（外部入参，键名 = argparse dest）→ report["args"]（§70.264 起由
# train_ml_composite 随 run 落盘的真实入参）→ report.json 顶层读数 → 都没有 ⇒ 进「未能还原」
# 清单，在命令尾部注释里点名，绝不静默丢参。
_REPRO_VALUE_ARGS: tuple[tuple[str, str], ...] = (
    ("modes", "--modes"),
    ("scheme", "--scheme"),
    ("model", "--model"),
    ("label_days", "--label-days"),
    ("score_smooth", "--score-smooth"),
    ("eval_mode", "--eval-mode"),
    ("isolation", "--isolation"),
    ("mining_end", "--mining-end"),
    ("train_months", "--train-months"),
    ("step_months", "--step-months"),
    ("purge_days", "--purge-days"),
    ("warmup_days", "--warmup-days"),
    ("decay_months", "--decay-months"),
    ("max_corr", "--max-corr"),
    ("blend_weight", "--blend-weight"),
    ("n_seeds", "--n-seeds"),
)
# 开关型（store_true / store_false）：只印 True 那一侧，False 与脚本默认等价故省略
_REPRO_FLAG_ARGS: tuple[tuple[str, str], ...] = (
    ("split_models", "--split-models"),
    ("include_ml_increment", "--include-ml-increment"),
    ("no_candidate", "--no-candidate"),
    ("no_gate", "--no-gate"),
    ("write_pred", "--write-pred"),
)
_SIZE_NEUTRAL_OFF = "--no-size-neutral"   # size_neutral 默认 True，只有 False 才需要印
_REPRO_OUT_SUFFIX = "_repro"


def _read_run_params(out_dir: Path) -> dict[str, Any]:
    """params.json 里的真实入参（argparse dest 命名）；缺失/坏文件 ⇒ 空 dict。"""
    f = out_dir / "params.json"
    if not f.is_file():
        return {}
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}


def _report_args_block(report: dict[str, Any]) -> dict[str, Any]:
    """report["args"]（§70.264 起随 run 落盘的真实入参）；缺失/形状不对 ⇒ 空 dict。"""
    args = report.get("args") if isinstance(report, dict) else None
    return args if isinstance(args, dict) else {}


def _repro_value(key: str, report: dict[str, Any], params: dict[str, Any]) -> Any:
    """params → report["args"] → report 顶层读数，取第一次出现的有效值；

    缺失/None/空串/NaN ⇒ None。`report["args"]` 在顶层读数之前：前者是真实入参，后者
    是落盘读数（可能被后处理改写过），冲突时以入参为准。
    """
    for src in (params, _report_args_block(report), report):
        if not isinstance(src, dict) or key not in src:
            continue
        v = src[key]
        if v is None or v == "":
            continue
        if isinstance(v, float) and v != v:      # NaN 是真值，真值判断拦不住（纪律 307）
            continue
        return v
    return None


def _repro_out_dir(out_dir: Path) -> Path:
    """复现写入独立目录：绝不许指回原始 out_dir（一次「复现」就把证据覆盖掉）。"""
    return out_dir.with_name(out_dir.name + _REPRO_OUT_SUFFIX)


def _repro_plan(report: dict[str, Any], out_dir: Path) -> tuple[str, list[str]]:
    """重建命令行 + 「未能还原」参数清单（空列表 ⇒ 命令可保真复现）。"""
    params = _read_run_params(out_dir)
    gaps: list[str] = []
    parts = [".venv\\Scripts\\python.exe scripts\\train_ml_composite.py"]
    for key, flag in _REPRO_VALUE_ARGS:
        value = _repro_value(key, report, params)
        if value is None:
            gaps.append(flag)
            continue
        if isinstance(value, (list, tuple)):
            parts.append(f"{flag} " + " ".join(str(x) for x in value))
        else:
            parts.append(f"{flag} {value}")
    for key, flag in _REPRO_FLAG_ARGS:
        value = _repro_value(key, report, params)
        if value is None:
            gaps.append(flag)
        elif bool(value):
            parts.append(flag)
    size_neutral = _repro_value("size_neutral", report, params)
    if size_neutral is None:
        gaps.append(_SIZE_NEUTRAL_OFF)
    elif not bool(size_neutral):
        parts.append(_SIZE_NEUTRAL_OFF)
    include = report.get("include_factors") or report.get("feature_names")
    if include:
        parts.append("--include-factors " + " ".join(str(n) for n in include))
    repro_out = _repro_out_dir(out_dir)
    parts.append(f'--out-dir "{repro_out}"')
    parts.append(f'--pred-out "{repro_out / "scores.parquet"}"')
    note = f"# 复现写入 {repro_out.name}/，原产物留在 {out_dir.name}/"
    if gaps:
        note += "；未能还原（会按脚本默认值跑）: " + " ".join(gaps)
    return " ".join(parts) + " " + note, gaps


def _repro_command(report: dict[str, Any], out_dir: Path) -> str:
    """一键复现命令行（参数不全时在尾部注释里点名，不静默丢参）。"""
    return _repro_plan(report, out_dir)[0]


def _repro_gaps(report: dict[str, Any], out_dir: Path) -> list[str]:
    """复现命令里无法还原的参数（会按脚本默认值跑）。"""
    return _repro_plan(report, out_dir)[1]


def compute_combo_fingerprint(
    scheme: str, features: list[str], mining_end: str | None,
    label_days: Any = None,
) -> str:
    """计算因子组合指纹（去重身份），用于防重复入库。

    **`label_days` 是身份的一部分**（缺陷 OH，§70.273）：同特征、同挖掘终点、只把持有周期从
    5 日改成 20 日的两次 run 预测的**不是同一个东西**，修前它们在指纹里同形（真实语料：
    96 份可读 report 折成 48 个指纹，其中 2 个指纹横跨 1/3/5/10/20 五种周期）。
    版本前缀让新旧指纹互不相等；存量查找走 :func:`legacy_combo_fingerprint`。
    """
    feat_str = ",".join(sorted(features))
    raw = (f"v{_FP_VERSION}|{scheme}|{feat_str}|{mining_end or ''}"
           f"|ld={_horizon_token(label_days)}")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def legacy_combo_fingerprint(
    scheme: str, features: list[str], mining_end: str | None
) -> str:
    """修前指纹（不含持有周期）——**只用于在库里找回存量条目**，不再用于新条目身份。"""
    feat_str = ",".join(sorted(features))
    raw = f"{scheme}|{feat_str}|{mining_end or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def save_composite_factor(out_dir: str | Path, *, name: str | None = None,
                          note: str | None = None,
                          auto_ingest: bool = False) -> dict[str, Any]:
    """把一次组合运行的产物（report.json + 分数 parquet）固化为组合因子条目。"""
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    report = _read_report_json(out_dir / "report.json")
    if report is None:
        return {"error": f"report_not_found（{out_dir / 'report.json'} 无有效 report）"}

    scheme = str(report.get("scheme") or "ml")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cf_id = f"cf_{ts}"
    default_name = report.get("scheme_label") or scheme
    entry_name = name or f"{default_name} · OOS{str(report.get('panel_start', ''))[:7]}起"

    decay = report.get("decay_table") or []
    # 懒导入：stacking 包带 numba，服务层的热路径不该在 import 时就付这笔成本
    from alphaagent.factor.stacking.dataset import decay_retention_summary

    decay_summary = decay_retention_summary(decay)
    gate = report.get("gate") or {}

    features = {
        "feature_names": report.get("feature_names") or [],
        "dropped": report.get("dropped") or [],
    }
    # 口径块（缺陷 OH，§70.273）：随条目落库，事后才能回答「这两个 IC 是不是同一把尺子」。
    caliber = _caliber_from_report(report)
    new_ld = _horizon_of(caliber)
    combo_fp = compute_combo_fingerprint(
        scheme, features["feature_names"], report.get("mining_end"), label_days=new_ld)
    legacy_fp = legacy_combo_fingerprint(
        scheme, features["feature_names"], report.get("mining_end"))

    eval_mode = report.get("eval_mode", "tuning")
    blind_isolated = report.get("blind_test_isolated", True)
    if not note:
        note = f"研发验证态组合（覆盖至 {report.get('panel_end', '2024-12-31')}）· 盲测段安全锁定未曝光" if eval_mode == "tuning" else "终审盲测组合"

    metrics = {
        "oos_ic_blended": report.get("oos_ic_blended"),
        "gate_passed": gate.get("passed"),
        "gate_fail_reasons": gate.get("fail_reasons") or [],
        # 保留比：全量均值（旧口径）+ 只含可读行的均值（缺陷 NV，§70.261）。
        # 两格必须同时下发：单行 |ratio|>50（分母 ~1e-3）能占掉全量均值的一半以上。
        "decay_retention_mean": (
            round(decay_summary["retention_all_mean"], 4)
            if decay_summary["retention_all_mean"] is not None
            else None
        ),
        "decay_retention_usable_mean": (
            round(decay_summary["retention_usable_mean"], 4)
            if decay_summary["retention_usable_mean"] is not None
            else None
        ),
        "decay_retention_usable_n": decay_summary["n_usable"],
        "decay_retention_n": decay_summary["n_total"],
        "decay_table": decay,
        # 对齐候选因子库详情：铺全 gate 完整对象（metrics/diagnostics/thresholds/窗口/选股参数）
        "gate": gate,
        # 逐折 OOS 明细（fold_metrics: {model: [{oos_start,oos_end,ic_mean,ic_ir,n_days,...}]}）
        "fold_metrics": report.get("fold_metrics") or {},
        # 简单加权对照表（等权/ICIR/HRP 的 OOS IC/Sharpe/回撤），与训练历史视图同口径
        "scheme_compare": report.get("scheme_compare") or {},
        # OOS 段窗口（gate 裁决区间）
        "oos_window": {
            "start": (gate.get("window") or {}).get("start"),
            "end": (gate.get("window") or {}).get("end"),
        },
        # 口径块（缺陷 OH，§70.273）：修前这里一格口径都没有（存量 17 条 metrics_json 里
        # label_days/score_smooth/scheme 全缺），"这个 IC 是几日标签上算的"只能去猜。
        "caliber": caliber,
    }
    provenance = {
        "scheme": scheme,
        "scheme_label": report.get("scheme_label") or scheme,
        "method": _METHOD_NOTES.get(scheme, ""),
        "eval_mode": eval_mode,
        "blind_test_isolated": blind_isolated,
        "mining_end": report.get("mining_end"),
        "time_isolation": report.get("time_isolation"),
        "panel_start": report.get("panel_start"),
        "panel_end": report.get("panel_end"),
        # 口径块优先（`report["args"]` 是运行身份真源，§70.264）；顶层读数只作兜底
        "label_days": caliber.get("label_days"),
        "score_smooth": caliber.get("score_smooth"),
        "folds": report.get("folds"),
        # 分数 parquet 命名演进：(scores.parquet 新 self-contained 命名) / (hrp_scores.parquet 历史命名)
        "score_path": _find_score_file(out_dir),
        "report_path": str(out_dir / "report.json"),
        "repro_command": _repro_command(report, out_dir),
        # 命令里没能还原的参数（会按脚本默认跑）随条目落库：事后能判「这条能不能真复现」
        "repro_unknown": _repro_gaps(report, out_dir),
        "saved_from_train_id": out_dir.name,
        "combo_fp": combo_fp,
        # 修前指纹（不含持有周期）：存量条目按它查找，见下方指纹去重段
        "combo_fp_legacy": legacy_fp,
        "combo_fp_version": _FP_VERSION,
    }

    with _connect() as con:
        # ── 指纹去重：防止自动入库导致重复堆叠 ──
        # 缺陷 OH（§70.273）：修前只查一个不含持有周期的指纹 ⇒ 5 日与 20 日的 run 会命中同一条
        # 并互相覆盖。现在新指纹带 `label_days`，同时按旧指纹把**存量条目**找回来（否则存量库
        # 里那 14 条老指纹永远匹配不上 = 去重彻底失效）。命中的候选还要过「持有周期一致」：
        # 周期读不出（存量口径缺失）视为可比较，周期明确不同的一律**不是重复条目**。
        candidates = con.execute(
            "SELECT id, name, metrics_json, provenance_json FROM composite_factors "
            "WHERE combo_fp = ? OR combo_fp = ?",
            (combo_fp, legacy_fp),
        ).fetchall()
        existing = None
        horizon_conflicts: list[int] = []
        for row in candidates:
            stored_cal = _caliber_from_stored(
                json.loads(row["metrics_json"] or "{}"),
                json.loads(row["provenance_json"] or "{}"),
            )
            stored_ld = _horizon_of(stored_cal)
            if stored_ld is None or new_ld is None or stored_ld == new_ld:
                existing = row
                break
            horizon_conflicts.append(stored_ld)
        if existing is None and horizon_conflicts:
            logger.info(
                "composite ingest: 同指纹条目都属别的持有周期（existing=%s / new=%s 日）"
                "⇒ 按不同预测目标另建条目，不覆盖",
                horizon_conflicts,
                new_ld,
            )

        if existing:
            existing_id = existing["id"]
            existing_name = existing["name"]
            existing_metrics = json.loads(existing["metrics_json"] or "{}")
            existing_caliber = _caliber_from_stored(
                existing_metrics, json.loads(existing["provenance_json"] or "{}"))
            comparison = compare_composite_quality(
                report, existing_metrics,
                new_caliber=caliber, existing_caliber=existing_caliber,
            )
            # 判定结果随条目落库：事后能回答「这条为什么被覆盖 / 为什么被跳过」
            metrics["ingest_comparison"] = comparison

            if comparison["decision"] == "unknown":
                # 判不出优劣的三种情形：新 run 没算出 OOS IC / 两端持有周期读不出 / 周期不同。
                # **自动路径**按保守口径不覆盖，但**不许**把它写成「比现有差」（修前 `or 0.0`
                # 就是这么写的）；手工入库（auto_ingest=False）是显式动作，照旧覆盖，
                # 只把 comparison 落库。
                skip_reason = (
                    "ic_missing" if comparison["reason"] == "new_ic_missing"
                    else "caliber_unknown"
                )
                logger.warning(
                    "composite ingest: 无法判优劣（reason=%s，existing_ic_mean=%s，"
                    "label_days 新=%s/旧=%s）⇒ %s",
                    comparison["reason"],
                    comparison.get("existing_ic_mean"),
                    comparison.get("new_label_days"),
                    comparison.get("existing_label_days"),
                    "不覆盖" if auto_ingest else "按手工动作覆盖",
                )
                if auto_ingest:
                    return {
                        "ok": True,
                        "id": existing_id,
                        "name": existing_name,
                        "skipped_reason": skip_reason,
                        "comparison": comparison,
                    }

            if auto_ingest and comparison["decision"] == "skip":
                return {
                    "ok": True,
                    "id": existing_id,
                    "name": existing_name,
                    "skipped_reason": "duplicate_inferior",
                    "comparison": comparison,
                }

            # 更新覆盖已有条目
            con.execute(
                """
                UPDATE composite_factors
                SET name = ?, scheme = ?, created_at = ?, train_id = ?, out_dir = ?,
                    score_path = ?, provenance_json = ?, metrics_json = ?, features_json = ?, note = ?
                WHERE id = ?
                """,
                (
                    entry_name,
                    scheme,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    out_dir.name,
                    str(out_dir),
                    provenance["score_path"],
                    json.dumps(provenance, ensure_ascii=False, indent=1),
                    json.dumps(metrics, ensure_ascii=False, indent=1),
                    json.dumps(features, ensure_ascii=False, indent=1),
                    note,
                    existing_id,
                ),
            )
            return {
                "ok": True,
                "id": existing_id,
                "name": entry_name,
                "updated": True,
                "comparison": comparison,
            }

        # 新增条目
        metrics["ingest_comparison"] = {
            "new_ic_mean": _ic_mean(report),
            "existing_ic_mean": None,
            "rule": _INGEST_RULE,
            "decision": "inserted",
            "reason": "no_existing_entry",
            "new_label_days": new_ld,
            "existing_label_days": None,
            "caliber_match": None,
        }
        # id 是秒级时间戳 ⇒ 同一秒内落两条（不同持有周期现在会各自成条）会撞 UNIQUE；
        # 撞了就在后面接序号，不覆盖也不丢条目（纪律 311 的反面：别让唯一键变成丢数据的理由）。
        cf_id = _unique_entry_id(con, cf_id)
        con.execute(
            """
            INSERT INTO composite_factors
            (id, name, scheme, created_at, train_id, out_dir, score_path,
             params_json, provenance_json, metrics_json, features_json, note, combo_fp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cf_id,
                entry_name,
                scheme,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                out_dir.name,
                str(out_dir),
                provenance["score_path"],
                None,
                json.dumps(provenance, ensure_ascii=False, indent=1),
                json.dumps(metrics, ensure_ascii=False, indent=1),
                json.dumps(features, ensure_ascii=False, indent=1),
                note,
                combo_fp,
            ),
        )
    return {"ok": True, "id": cf_id, "name": entry_name}


def _unique_entry_id(con: sqlite3.Connection, base: str) -> str:
    """秒级时间戳 id 的去撞号（同一秒内多次入库）。"""
    cand, n = base, 1
    while con.execute(
        "SELECT 1 FROM composite_factors WHERE id = ?", (cand,)
    ).fetchone():
        n += 1
        cand = f"{base}_{n}"
    return cand


def list_composite_factors(limit: int = 50) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with _connect() as con:
        rows = con.execute(
            "SELECT * FROM composite_factors ORDER BY created_at DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()
    for row in rows:
        metrics = json.loads(row["metrics_json"] or "{}")
        provenance = json.loads(row["provenance_json"] or "{}")
        features = json.loads(row["features_json"] or "{}")
        blended = metrics.get("oos_ic_blended") or {}
        caliber = _caliber_from_stored(metrics, provenance)
        out.append({
            "id": row["id"],
            "name": row["name"],
            "scheme": row["scheme"],
            "scheme_label": provenance.get("scheme_label") or row["scheme"],
            "created_at": row["created_at"],
            "train_id": row["train_id"],
            "oos_ic": blended.get("ic_mean"),
            "oos_ic_ir": blended.get("ic_ir"),
            "n_days": blended.get("n_days"),
            "gate_passed": metrics.get("gate_passed"),
            "feature_count": len(features.get("feature_names") or []),
            "mining_end": provenance.get("mining_end"),
            "eval_mode": provenance.get("eval_mode", "tuning"),
            # 口径（缺陷 OH，§70.273）：`oos_ic` 是哪套标签节拍上算的，必须随读数下发——
            # 修前整条链路一格都没有，页面只能把 5 日与 20 日的 IC 并排当同一个数。
            # `label_days=None` 是**第三态**（存量条目读不出），不是 0。
            "label_days": _horizon_of(caliber),
            "caliber": caliber,
            # 显著性（缺陷 ON，§70.278）：库表也只搬 ic_mean/ic_ir/n_days，把
            # `oos_ic_blended` 里的重叠感知 `z` 丢掉 ⇒ 页面只能 `ic_ir·√n` 读显著。
            # 唯一实现见 backend.ic_significance_view（与训练历史同一份）。
            "oos_ic_sig": ic_significance_readout(blended),
            "note": row["note"],
        })
    return out


def get_composite_factor(cf_id: str) -> dict[str, Any] | None:
    with _connect() as con:
        row = con.execute(
            "SELECT * FROM composite_factors WHERE id = ?", (cf_id,)
        ).fetchone()
    if row is None:
        return None
    out = dict(row)
    for key in ("params_json", "provenance_json", "metrics_json", "features_json"):
        raw = out.pop(key, None)
        out[key.removesuffix("_json")] = json.loads(raw) if raw else None
    return out


def delete_composite_factor(cf_id: str) -> bool:
    with _connect() as con:
        cursor = con.execute("DELETE FROM composite_factors WHERE id = ?", (cf_id,))
        return cursor.rowcount > 0
