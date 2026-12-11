"""ML 组合运营总览：当前生效分数 / 最新名单 / 模拟盘对照 / 训练历史摘要。

只读聚合，无副作用；各分块独立降级（某块失败不影响其余返回）。
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import pandas as pd

from core import boards

from .stacking_service import STACKING_ROOT, list_trainings

# 板块前缀的**唯一真源**是 `core.boards`（缺陷 HC，docs §70.130）。本模块此前自带一份
# `MAINBOARD_PREFIXES`，而 `scripts/push_pred_scores.py` 另有一份、`services/common.py`
# 又用四个 `startswith` 手写一份（且漏了 302）——四处口径各写一遍，必然不同步。
# 这里保留同名导出是为了不打断既有 import（`MAINBOARD_PREFIXES` / `_is_mainboard`）。
MAINBOARD_PREFIXES = boards.MAINBOARD_PREFIXES


def _norm6(c: Any) -> str:
    return boards.norm6(c)


def _is_mainboard(code: Any) -> bool:
    return boards.is_mainboard(code)


def _parquet_rows(path) -> int | None:
    """parquet 行数（仅读元数据，不解压数据列）。"""
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001
        return None


# ── 「当前生效分数的来源训练」判定口径（改这些数 = 改口径）──────────────────────
# 缺陷 OP / docs §70.275：修前 `_score_source_run` 按 `scores.parquet` 的 **mtime** 认来源。
# mtime 是文件写入时间——重训、补跑、A/B 臂、甚至手工 touch 都会刷新它，最新写的那个 run
# 与「真正推到 pred_demo 的那一次」毫无关系。真实语料（51 个 scores.parquet / pred 586 天 /
# 1,043,479 行）：mtime 最新的 `20261211_200005` 只覆盖 pred 的 119/586 天、逐日代码集合
# 为超集的天数 **0/119**，却把它的行数当 `rows_ratio` 的分母印出 **0.896** ——
# 「89.6% 的行被低价过滤掉了」这个读数是两个不同母体相除的产物，却完全像真的。
# 判据改成按 (日期,代码) 对覆盖率 + 逐日集合包含实测；达不到下限就明写「不可判定」，
# 不再猜一个名字上去（纪律 361：读不出必须印未知）。
PRED_SOURCE_MIN_DATE_COV = 0.5      # 先按日期窗口重叠筛候选，低于此不读 code 列（省 IO）
PRED_SOURCE_MIN_PAIR_COV = 0.95     # (日期,代码) 对覆盖率下限：低于此不是同一次推分
PRED_SOURCE_MIN_SUBSET_FRAC = 0.95  # pred 逐日代码集合落在候选内的天数占比下限
PRED_SOURCE_MAX_CANDIDATES = 3      # 明细最多回几行（不可判定时给操作员看现实）
PRED_SOURCE_CODE_TRIES = 2          # 最多读几份 code 列（读一份 2~4s，懒升级：一命中就停）

# 低价过滤判定的价格覆盖率下限：低于此不下「已启用/未启用」的结论（只给有价子集的读数）。
# 修前 `(low <= 10).all()` 无声地在有价子集上算，而分母印的是 pred 侧只数。
PRED_PRICE_MIN_COVERAGE = 0.99

# ── 最新名单的价格口径（改这些数 = 改口径）──────────────────────────────────
# 缺陷 OL / docs §70.276。修前三病叠加：
# ①`load_panel_from_cne(start=last, end=last)` 只求「pred 最新那一天」的截面，面板数据
#   只要比 pred 晚一天就整份取空（真实语料：pred 最新分 2026-11-27，面板数据止于
#   2026-11-25 ⇒ `xs(last)` 抛 KeyError ⇒ 名单 10 只全部无价）；
# ②`total_lot_amount = top["lot_amount"].fillna(0).sum()`：取不到价**读成 0 元**，
#   页面于是印「top10 一手合计 0 元」（缺价 ≠ 免费）；部分缺价时是静默少算、且不给分母；
# ③`affordable_700` 走 `bool(pd.notna(c) and c*100 <= 700)` ⇒ NaN 一律 **False**，
#   「不知道价」被印成「买不起一手」；而 700 元这个预算写在判定里，配置中心没有它、
#   读数也不带它 ⇒ 页面上的「✗」既无价格也无预算可复核。
# 处置：价格窗口向前留 20 个日历天并取「≤ score_date 的最后一个交易日」，实际用的那一天
# 随读数下发（纪律 364）；合计只加有价那几只并带 `priced/unknown` 分母（纪律 365）；
# 「买不起」改成三态（`None` = 没价），预算唯一真源 `core.trading_config`（纪律 366）。
WATCHLIST_PRICE_LOOKBACK_DAYS = 20

# 扫描结果缓存：键是「pred 文件版本 + scores 文件清单版本」，值是一次实测的判定结果。
# 一次全量实测约 3~5 秒（date 列 1.8s + code 列 1.3~3.7s），页面刷新不该每次付这个钱。
_PRED_SOURCE_CACHE: dict[str, dict[str, Any]] = {}


def _scores_files() -> list[dict[str, Any]]:
    """所有含 scores.parquet 的 training 目录（带 mtime 与行数，均只读元数据）。"""
    out: list[dict[str, Any]] = []
    if not STACKING_ROOT.is_dir():
        return out
    for d in STACKING_ROOT.iterdir():
        sp = d / "scores.parquet"
        if not (d.is_dir() and sp.is_file()):
            continue
        try:
            mt = sp.stat().st_mtime
        except OSError:
            continue
        out.append({"train_id": d.name, "path": sp, "mtime": mt,
                    "rows": _parquet_rows(sp)})
    return out


def _day_code_sets(path, want_code: bool):
    """读一份 scores.parquet 的日期集合（`want_code=False`）或「日期 → 代码集合」。

    只读这两列（不解压分数）；`want_code=False` 只用于按日期窗口粗筛候选。
    """
    try:
        cols = ["date", "code"] if want_code else ["date"]
        frame = pd.read_parquet(path, columns=cols)
    except Exception:  # noqa: BLE001
        return None
    if frame.empty or "date" not in frame:
        return None
    days = pd.to_datetime(frame["date"]).dt.normalize()
    if not want_code:
        return set(days.unique())
    codes = frame["code"].map(_norm6)
    pairs = pd.DataFrame({"d": days, "c": codes})
    return {d: set(g) for d, g in pairs.groupby("d")["c"]}


def _source_ok(cand: dict[str, Any]) -> bool:
    """候选能否解释 pred：两条下限都要过（缺读数一律不算过）。"""
    return (cand.get("pair_coverage") is not None
            and cand["pair_coverage"] >= PRED_SOURCE_MIN_PAIR_COV
            and (cand.get("subset_day_frac") or 0.0) >= PRED_SOURCE_MIN_SUBSET_FRAC)


def _pred_day_sets(score_df: pd.DataFrame) -> dict[Any, set[str]]:
    days = score_df["date"].dt.normalize()
    pairs = pd.DataFrame({"d": days, "c": score_df["code"]})
    return {d: set(g) for d, g in pairs.groupby("d")["c"]}


def _pred_source(pred_days: dict[Any, set[str]]) -> dict[str, Any]:
    """实测 pred_demo 的来源训练：按 (日期,代码) 对覆盖率判定，不按 mtime 猜。

    返回 `rule` ∈ {`single_source`, `no_single_source`, `no_scores_files`}。
    `no_single_source` 是**诚实结论**而不是失败：pred_demo 可以是由多个 run 的分数
    拼/混出来的（本机就是这样），此时「来源训练」这个词本身没有主语，行数比也没有分母。
    """
    files = _scores_files()
    base: dict[str, Any] = {"rule": "no_scores_files", "source_train_id": None,
                            "pair_coverage": None, "subset_day_frac": None,
                            "n_dates_common": 0, "n_dates_pred": len(pred_days),
                            "candidates": [], "n_scores_files": len(files),
                            "source_rows": None, "source_rows_in_range": None,
                            "rows_ratio": None, "note": ""}
    if not files:
        base["note"] = "没有找到任何 scores.parquet ⇒ 来源训练无从判定"
        return base
    if not pred_days:
        base["rule"] = "no_single_source"
        base["note"] = "pred 无可用日期 ⇒ 来源训练无从判定"
        return base

    # 第一遍只读 date 列：按日期窗口重叠筛掉明显不相关的 run（51 份 → 1~3 份）
    pred_set = set(pred_days)
    staged: list[dict[str, Any]] = []
    for f in files:
        sets = _day_code_sets(f["path"], want_code=False)
        if sets is None:
            continue
        common = len(pred_set & sets)
        cov = common / len(pred_set)
        staged.append({**f, "date_cov": cov, "n_dates_common": common})
    staged = [s for s in staged if s["date_cov"] >= PRED_SOURCE_MIN_DATE_COV]
    staged.sort(key=lambda s: s["date_cov"], reverse=True)
    if not staged:
        base["rule"] = "no_single_source"
        base["note"] = (f"没有任何 run 的分数日期覆盖 pred 的 {PRED_SOURCE_MIN_DATE_COV:.0%}"
                        f"（pred {len(pred_set)} 天）⇒ 来源训练不可判定")
        return base

    # 第二遍读 code 列：算 (日期,代码) 对覆盖率与「逐日集合超集」天数占比。
    # 读 code 列是全流程最贵的一步（本机最大那份 4.6M 行 ≈3.8s/份），所以**懒升级**：
    # 一旦某个候选同时过两条下限就立刻停，绝不为了填明细把剩下的读完；都没过才继续试，
    # 且最多试 PRED_SOURCE_CODE_TRIES 份。没读到 code 的候选只报日期覆盖率（`pair_coverage=None`，
    # 不填假值），页面上标记「仅日期」。
    total = sum(len(v) for v in pred_days.values())
    cands: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for s in staged[:PRED_SOURCE_CODE_TRIES]:
        sets = _day_code_sets(s["path"], want_code=True)
        if sets is None:
            continue
        common = [d for d in pred_days if d in sets]
        hit = sum(len(pred_days[d] & sets[d]) for d in common)
        subset_days = sum(1 for d in common if pred_days[d] <= sets[d])
        cand = {
            "train_id": s["train_id"],
            "pair_coverage": round(hit / total, 4) if total else None,
            "subset_day_frac": round(subset_days / len(common), 4) if common else None,
            "date_cov": round(s["date_cov"], 4),
            "n_dates_common": len(common),
            "n_dates_pred": len(pred_set),
            "rows": s["rows"],
            "mtime": s["mtime"],
            "code_scanned": True,
        }
        cands.append(cand)
        if best is None or (cand["pair_coverage"] or 0.0) > (best["pair_coverage"] or 0.0):
            best = cand
        if _source_ok(cand):
            break
    if best is None:
        base["rule"] = "no_single_source"
        base["note"] = "候选的 scores.parquet 读不出 code 列 ⇒ 来源训练不可判定"
        return base
    # 明细补足到 PRED_SOURCE_MAX_CANDIDATES（只带日期覆盖率，不再读 code 列）
    for s in staged[len(cands):PRED_SOURCE_MAX_CANDIDATES]:
        cands.append({
            "train_id": s["train_id"], "pair_coverage": None, "subset_day_frac": None,
            "date_cov": round(s["date_cov"], 4), "n_dates_common": s["n_dates_common"],
            "n_dates_pred": len(pred_set), "rows": s["rows"], "mtime": s["mtime"],
            "code_scanned": False,
        })
    base["candidates"] = cands
    base["pair_coverage"] = best["pair_coverage"]
    base["subset_day_frac"] = best["subset_day_frac"]
    base["n_dates_common"] = best["n_dates_common"]

    if not _source_ok(best):
        base["rule"] = "no_single_source"
        base["note"] = (
            f"没有一个 run 能解释 pred：最接近的 {best['train_id']} 覆盖 "
            f"{best['pair_coverage']:.1%} 的 (日期,代码) 对、"
            f"落在其代码集合内的天数 {best['subset_day_frac']:.1%}"
            f"（{best['n_dates_common']}/{best['n_dates_pred']} 天）——"
            f"pred_demo 是多源拼出来的，来源训练不可判定；行数比没有分母，不给数")
        return base

    # 单一来源成立：行数比也只在**同一批日期**上算（否则分子分母是两个母体）
    src_path = next((f["path"] for f in files if f["train_id"] == best["train_id"]), None)
    in_range: int | None = None
    if src_path is not None:
        try:
            frame = pd.read_parquet(src_path, columns=["date"])
            days = pd.to_datetime(frame["date"]).dt.normalize()
            in_range = int(days.isin(list(pred_set)).sum())
        except Exception:  # noqa: BLE001
            in_range = None
    pred_rows = int(sum(len(v) for v in pred_days.values()))
    base.update({
        "rule": "single_source",
        "source_train_id": best["train_id"],
        "source_rows": best["rows"],
        "source_rows_in_range": in_range,
        "rows_ratio": (round(pred_rows / in_range, 3) if in_range else None),
        "note": (f"{best['train_id']} 覆盖 {best['pair_coverage']:.1%} 的 (日期,代码) 对、"
                 f"逐日超集 {best['subset_day_frac']:.1%}"
                 f"（{best['n_dates_common']}/{best['n_dates_pred']} 天）；"
                 + (f"行数比按同期日期 {in_range:,} 行算" if in_range
                    else "行数比：同期日期行数读不出，不给数")),
    })
    return base


def _score_source_run(pred_days: dict[Any, set[str]]) -> dict[str, Any]:
    """`_pred_source` 的带缓存包装（键 = pred 内容版本 + scores 文件清单版本）。"""
    files = _scores_files()
    sig = "|".join([f"{f['train_id']}:{int(f['mtime'])}:{f['rows']}" for f in files])
    if pred_days:
        days = sorted(pred_days)
        sig += (f"#n={len(days)}:{pd.Timestamp(days[0]).date()}"
                f"~{pd.Timestamp(days[-1]).date()}"
                f":rows={sum(len(v) for v in pred_days.values())}")
    key = hashlib.md5(sig.encode("utf-8")).hexdigest()
    cached = _PRED_SOURCE_CACHE.get(key)
    if cached is not None:
        return cached
    result = _pred_source(pred_days)
    if len(_PRED_SOURCE_CACHE) > 4:      # 只留最近几份，避免页面长跑时涨内存
        _PRED_SOURCE_CACHE.clear()
    _PRED_SOURCE_CACHE[key] = result
    return result


def _score_overview(score_df: pd.DataFrame) -> dict[str, Any]:
    """生效分数概况：日期覆盖 / 股票数 / 低价过滤检测。"""
    from core.store import pred_file

    # 必须用 pred_file() 而非 store.PRED_FILE 常量：后者在 import 时求值，
    # 会永久绑死 pred_demo.parquet，使 QUANT_PRED_CHANNEL 对运营页无效——
    # 展示口径与执行口径（core/engine/factors.py 走 load_pred_scores）就此分裂。
    pred_path = pred_file()
    out: dict[str, Any] = {"exists": False, "channel_file": pred_path.name}
    if not pred_path.is_file():
        return out
    df = score_df
    out.update({
        "exists": True,
        "rows": int(len(df)),
        "date_min": df["date"].min().date().isoformat(),
        "date_max": df["date"].max().date().isoformat(),
        "n_codes": int(df["code"].nunique()),
        "days": int(df["date"].nunique()),
    })
    # 来源训练：按覆盖率实测，不按 mtime 猜（缺陷 OP / §70.275）。
    # `no_single_source` 时明确不给 `source_train_id`/`rows_ratio` —— 猜一个名字上去
    # 会让「来源」和「行数比」两个读数同时变成假读数。
    src = _score_source_run(_pred_day_sets(df))
    out["source_rule"] = src["rule"]
    out["source_note"] = src.get("note", "")
    out["source_candidates"] = src.get("candidates", [])
    out["source_n_scores_files"] = src.get("n_scores_files", 0)
    if src["rule"] == "single_source":
        out["source_train_id"] = src["source_train_id"]
        out["source_rows"] = src["source_rows"]
        out["source_rows_in_range"] = src.get("source_rows_in_range")
        out["rows_ratio"] = src.get("rows_ratio")
    else:
        out["source_train_id"] = None
        out["source_rows"] = None
        out["rows_ratio"] = None
    # 低价过滤检测：最新日 join panel close。
    # 语义提示而非结论：仅当存在 >上界 的股票才能断言「未过滤」；
    # 全部 ≤上界 也可能是当日行情使然；行情缺失（close 空）时返回 None=未知。
    # 同族第二病（缺陷 OP / §70.275）：修前 `(low <= 10).all()` 只在**有价**子集上算，
    # `latest_day_codes` 却是 pred 侧的只数 ⇒ 「全部 ≤10 元」这半句的母体是捏在一起的。
    # 现在把有价只数与覆盖率一起下发；覆盖率不到 PRED_PRICE_MIN_COVERAGE 就不下结论。
    # 缺陷 OM / §70.277 三病：①请求是 `start=end=分数日` 的单日截面，面板比 pred 晚一天就
    # 整份取空（真实语料 pred 2026-11-27 / 面板 2026-11-25 ⇒ `xs` 抛 KeyError 被吞成
    # 「不可判定」，这一格在真实语料上**从未**给出过读数）；②上界 `10.0` 写死在判定里，
    # 而它的唯一真源是 `core.trading_config.GATE_PRICE_CEILING`（改配置页面照旧说 10 元）；
    # ③读数没有日期主语（用了哪一天的价格）。现在走 `_load_price_slice`（与最新名单同一实现）
    # + `_low_price_ceiling`，并把价格日/上界/≤上界占比一起下发。
    ceiling = _low_price_ceiling()
    out["filter_low_price_threshold"] = ceiling
    out["filter_price_date"] = None
    out["filter_price_note"] = ""
    out["filter_low_price_share"] = None
    # 三态/分母的键形状先摆好（缺什么一律 None），读侧不需要按分支猜键在不在
    out["filter_low_price"] = None
    out["filter_low_price_priced"] = None
    out["filter_low_price_coverage"] = None
    out["latest_day_codes"] = None
    out["latest_day_priced"] = None
    last = df["date"].max()
    pday, price_date, price_err = _load_price_slice(last)
    if price_date is not None:
        out["filter_price_date"] = price_date.date().isoformat()
        if price_date != pd.Timestamp(last):
            out["filter_price_note"] = (
                f"价格取 {price_date.date().isoformat()}（不晚于分数日 "
                f"{pd.Timestamp(last).date().isoformat()} 的最后一个交易日），"
                f"不是分数日当天")
    if price_err is not None:
        out["filter_low_price"] = None
        out["filter_check_error"] = f"面板加载失败：{price_err}"
    elif pday is None:
        out["filter_low_price"] = None
        out["filter_check_error"] = (
            f"面板在分数日 {pd.Timestamp(last).date().isoformat()} 及之前 "
            f"{WATCHLIST_PRICE_LOOKBACK_DAYS} 天内没有收盘价 ⇒ 低价过滤判定不可下结论")
    else:
        prices = pd.Series(pday["close"].to_numpy(float),
                           index=[_norm6(c) for c in pday.index])
        last_day = df[df["date"] == last].drop_duplicates("code")
        merged = last_day.merge(prices.rename("close"), left_on="code", right_index=True,
                                how="left")
        out["latest_day_codes"] = int(merged["code"].nunique())
        low = merged["close"].dropna()
        out["latest_day_priced"] = int(len(low))
        out["filter_low_price_coverage"] = (
            round(len(low) / out["latest_day_codes"], 4) if out["latest_day_codes"] else None)
        if len(low) and ceiling is not None:
            # ≤上界 的只会数 / 有价只数：布尔判定只说「有没有例外」，比例说「例外多大」。
            out["filter_low_price_share"] = round(
                float((low <= ceiling).sum()) / len(low), 4)
        if low.empty:
            out["filter_low_price"] = None
            out["filter_low_price_priced"] = None
            out["filter_check_error"] = (
                f"最新日 {out['latest_day_codes']} 只一只都没取到收盘价"
                f"（价格日 {out['filter_price_date'] or '无'}）⇒ 不可下结论")
        elif ceiling is None:
            out["filter_low_price"] = None
            out["filter_low_price_priced"] = None
            out["filter_check_error"] = (
                "`core.trading_config.GATE_PRICE_CEILING` 读不出或 ≤0（= 不过滤）"
                "⇒ 没有可比的低价池上界，不判低价过滤")
        else:
            verdict = bool((low <= ceiling).all())
            out["filter_low_price_priced"] = verdict
            partial = (out["filter_low_price_coverage"] or 0.0) < PRED_PRICE_MIN_COVERAGE
            out["filter_low_price"] = None if partial else verdict
            if partial:
                out["filter_check_error"] = (
                    f"只有 {len(low)}/{out['latest_day_codes']} 只取到收盘价"
                    f"（{out['filter_low_price_coverage']:.1%} < "
                    f"{PRED_PRICE_MIN_COVERAGE:.0%}）⇒ 低价过滤判定不可下结论")
    return out


def _watchlist_lot_budget() -> float | None:
    """一手预算（元）：唯一真源 `core.trading_config.WATCHLIST_LOT_BUDGET_YUAN`。

    读不到 / 非有限 / ≤0 一律返回 `None`——预算不可用时**不许**给出「买得起/买不起」的
    结论（修前那个 700 是硬编码在判定表达式里的魔法数，页面与后端都说不出它从哪来）。
    """
    from core import trading_config as tc

    try:
        v = float(getattr(tc, "WATCHLIST_LOT_BUDGET_YUAN"))
    except (AttributeError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0.0 else None


def _low_price_ceiling() -> float | None:
    """低价池上界（元）：唯一真源 `core.trading_config.GATE_PRICE_CEILING`。

    修前这个 `10.0` 写死在判定表达式里，而同一个数在配置中心是 `GATE_PRICE_CEILING`
    （推分链路 `--low-price-floor` 的默认值）⇒ 改配置后页面照旧说「≤10 元」
    （纪律 369：展示层用到的每个阈值都必须在配置中心有名字）。
    读不出 / 非有限 / ≤0 一律 `None`——配置中心里 `0` 的语义是「不过滤」，此时没有
    可比的低价池上界，**不许**拿它去判「全部 ≤0 元」。
    """
    from core import trading_config as tc

    try:
        v = float(getattr(tc, "GATE_PRICE_CEILING"))
    except (AttributeError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0.0 else None


def _price_day(panel: pd.DataFrame | None, day) -> tuple[pd.DataFrame | None, pd.Timestamp | None]:
    """面板里「不晚于 day 的最后一个交易日」的截面，外加实际用的那一天。

    1 天窗口在面板滞后时必然取空（缺陷 OL），所以取「≤ score_date 的最大交易日」而不是
    硬求那一天；用了哪一天必须回传，否则「收盘价 6.23」在页面上没有日期主语（纪律 364）。
    """
    if panel is None or len(panel) == 0:
        return None, None
    dts = panel.index.get_level_values("datetime")
    avail = dts[dts <= pd.Timestamp(day)]
    if len(avail) == 0:
        return None, None
    price_day = pd.Timestamp(avail.max())
    pday = panel.xs(price_day, level="datetime").copy()
    pday.index = [_norm6(c) for c in pday.index]
    pday = pday[~pday.index.duplicated()]
    return pday, price_day


def _load_price_slice(
    day,
    columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame | None, pd.Timestamp | None, str | None]:
    """加载「不晚于 day 的最后一个交易日」的价格截面（唯一实现）。

    两个消费方——最新名单的一手金额（`_latest_watchlist`）与低价过滤判定
    （`_score_overview`）——都走这里，口径只有一份（纪律 350/363）：

    * 窗口向前留 `WATCHLIST_PRICE_LOOKBACK_DAYS` 天：面板数据常常比 pred 最新分晚 1~3 天
      （真实语料 pred 2026-11-27 / 面板 2026-11-25），只求 `day` 那一天必空
      （缺陷 OL ① / OM ①）；
    * `keep_columns` 必带（内存红线，全量 232 列会让展示页触发重建）；
    * 用了哪一天必须回传，否则「收盘价 6.23」在页面上没有日期主语（纪律 364）。

    返回 `(pday, price_date, error)`：加载抛异常时 `error` 带类型名，其余两格 `None`；
    面板里没有不晚于 `day` 的交易日时 `pday`/`price_date` 均为 `None` 而 `error` 为 `None`
    ——「没取到」与「加载失败」是两件事，页面上的解释也不同。
    """
    last = pd.Timestamp(day)
    lookback = last - pd.Timedelta(days=WATCHLIST_PRICE_LOOKBACK_DAYS)
    cols = tuple(dict.fromkeys(("close",) + tuple(columns)))
    try:
        from alphaagent.data.adapters.cnequity import load_panel_from_cne

        panel = load_panel_from_cne(
            start=lookback.strftime("%Y-%m-%d"),
            end=last.strftime("%Y-%m-%d"),
            include_fundamentals=False,
            keep_columns=cols,
        )
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {exc}"
    pday, price_date = _price_day(panel, last)
    return pday, price_date, None


def _lot_block(
    top: pd.DataFrame,
    close_map: pd.Series,
    lot_size: int,
    budget: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """一手金额 / 可负担 / 合计分母（唯一实现，缺陷 OL / docs §70.276）。

    缺价是第三态，**不是 0 元、也不是「买不起」**：`lot_amount` 与 `affordable_lot` 取
    `None`，合计只加有价那几只，并把 `lot_amount_priced` / `lot_amount_unknown` /
    `close_coverage` 一起下发。修前 `fillna(0).sum()` 让「10 只全无价」印成
    「一手合计 0 元」、让部分缺价静默少算，两者都看不出少了多少（纪律 365）。
    """
    closes = top["code"].map(close_map)
    lots = (closes * float(lot_size)).round(0)
    n_total = int(len(top))
    priced = int(lots.notna().sum())
    if budget is None:
        affordable = [None] * n_total
    else:
        affordable = [None if not pd.notna(v) else bool(v <= budget) for v in lots]
    rows = [{
        "rank": i + 1,
        "code": str(r["code"]),
        "score": round(float(r["score"]), 5),
        "close": None if not pd.notna(c) else round(float(c), 3),
        "lot_amount": None if not pd.notna(v) else float(v),
        "affordable_lot": affordable[i],
    } for i, (r, c, v) in enumerate(zip((row for _, row in top.iterrows()), closes, lots))]
    agg = {
        # 一只都没价时给 `None`：0 元是「免费」，缺价不是（纪律 348 的读侧版）
        "total_lot_amount": None if priced == 0 else float(lots.dropna().sum()),
        "lot_amount_priced": priced,
        "lot_amount_unknown": n_total - priced,
        "close_coverage": None if n_total == 0 else priced / n_total,
        "lot_size": int(lot_size),
        "lot_budget": None if budget is None else float(budget),
    }
    return rows, agg


def _latest_watchlist(score_df: pd.DataFrame, top_n: int = 10) -> dict[str, Any]:
    """最新分数日的 top N 名单（可执行视角：可买集合 / 价格 / 一手金额）。

    可买集合与生产名单同口径（缺陷 KO / docs §70.185）：修前这里只做
    `sub[sub["code"].map(_is_mainboard)]` 再取名次——**不剔 ST、不剔停牌、不送 caliber**，
    而生产推分 `predict_ml_composite._apply_st_mask` 恒剔 ST、回测引擎 GG 之后也剔 ST
    ⇒ 同一批分数在运营总览页与实盘名单上是两个集合（纪律 76 的第四次命中）。
    掩码走 `core.buyable.signal_universe_mask`（与 `/signals/alpha` 同一个构造点），
    **掩码先于取前 N 名**（顺序不可交换，缺陷 KM）；板块/ST 口径取配置中心默认值，
    **低价池的 `price_ceiling` 不在这里启用**（那是产品口径，不是可买性口径）。
    """
    from core.buyable import signal_universe_mask
    from core import trading_config as tc

    df = score_df
    last = df["date"].max()
    sub = df[df["date"] == last].copy()
    sub = sub.drop_duplicates("code")
    snap = pd.Series(sub["score"].to_numpy(float), index=pd.Index(sub["code"], name="code"))
    # 排序在掩码之前，但两者都只是筛/排，互不影响；先排序可让掩码后仍按分数降序
    snap = snap.sort_values(ascending=False)

    lot_size = int(getattr(tc, "LOT_SIZE", 100) or 100)
    budget = _watchlist_lot_budget()
    lookback = pd.Timestamp(last) - pd.Timedelta(days=WATCHLIST_PRICE_LOOKBACK_DAYS)

    close_map: pd.Series = pd.Series(dtype=float)
    # 价格窗口走 `_load_price_slice`（与低价过滤判定同一实现）：窗口宽度、keep_columns、
    # 「用了哪一天」都只有一份口径。`is_st` 必须显式带上——掩码的 ST 判定读的就是它，
    # 缺了会静默退回「不剔 ST」。
    snap_panel, price_date, load_error = _load_price_slice(last, ("is_st",))
    if snap_panel is not None:
        close_map = pd.Series(snap_panel["close"].to_numpy(float), index=snap_panel.index)

    masked, caliber = signal_universe_mask(
        snap, snap_panel,
        exclude_st=bool(tc.BACKTEST_EXCLUDE_ST),
        boards=str(tc.GATE_BOARD),
        price_ceiling=0.0,
    )
    pool_size = int(len(masked))
    top = masked.head(top_n).rename("score").to_frame()
    top.index.name = "code"
    top = top.reset_index()
    rows, agg = _lot_block(top, close_map, lot_size, budget)

    # 价格/一手金额是这份名单的执行含义所在：取不到就说出来（纪律 79/366），
    # 并把「用的是哪一天的价格」写在读数上——缺日期主语的收盘价无法复核（纪律 364）。
    if load_error is not None:
        caliber["not_delivered"].append(f"close（面板加载失败：{load_error}）")
    elif snap_panel is None:
        caliber["not_delivered"].append(
            f"close（面板在 {lookback.date().isoformat()}~"
            f"{pd.Timestamp(last).date().isoformat()} 内没有数据：价格与一手金额缺）")
    elif agg["lot_amount_unknown"]:
        caliber["not_delivered"].append(
            f"close（{agg['lot_amount_priced']}/{len(rows)} 只有收盘价："
            f"其余 {agg['lot_amount_unknown']} 只的一手金额与可负担判定缺）")
    if budget is None:
        caliber["not_delivered"].append(
            "lot_budget（core.trading_config.WATCHLIST_LOT_BUDGET_YUAN 读不出 ⇒ "
            "不判「买不起一手」）")
    price_note = None
    if price_date is not None and price_date.normalize() != pd.Timestamp(last).normalize():
        price_note = (f"收盘价取 {price_date.date().isoformat()}"
                      f"（不晚于分数日 {pd.Timestamp(last).date().isoformat()} 的最后一个交易日）")
    return {
        "exists": True,
        "score_date": pd.Timestamp(last).date().isoformat(),
        "price_date": None if price_date is None else price_date.date().isoformat(),
        "price_note": price_note,
        "pool_size": pool_size,
        "items": rows,
        **agg,
        # 缺陷 KO：可买集合的口径随读数返回（纪律 79），否则「名次」无法复核
        "caliber": caliber,
    }


def _paper_accounts() -> list[dict[str, Any]]:
    """pred 因子驱动的模拟盘账户对照（轻量：不 enrich 持仓现价）。"""
    try:
        from core.paper import account_equity, account_positions, list_accounts
    except Exception as exc:  # noqa: BLE001
        return [{"error": f"{type(exc).__name__}: {exc}"}]
    out: list[dict[str, Any]] = []
    for a in list_accounts():
        if a.get("factor") != "pred" or a.get("universe") == "ETF":
            continue
        item: dict[str, Any] = {
            "id": a.get("id"),
            "name": a.get("name"),
            "universe": a.get("universe"),
            "freq": a.get("freq"),
            "top_n": a.get("top_n"),
            "capital": a.get("capital"),
            "status": a.get("status"),
            "start_date": a.get("start_date"),
        }
        try:
            eq = account_equity(a["id"])
            if eq:
                last_eq = eq[-1]
                item["equity"] = round(float(last_eq.get("equity") or 0), 2)
                item["pnl"] = round(float(last_eq.get("pnl") or 0), 2)
                item["pnl_pct"] = round(float(last_eq.get("pnl_pct") or 0) * 100, 2)
                item["last_date"] = last_eq.get("date")
        except Exception as exc:  # noqa: BLE001
            item["equity_error"] = f"{type(exc).__name__}: {exc}"
        try:
            item["n_positions"] = len(account_positions(a["id"]))
        except Exception:
            item["n_positions"] = None
        out.append(item)
    return out


def _weekly_rhythm() -> dict[str, Any]:
    today = pd.Timestamp.today().normalize()
    # 0 = 今天（若今天是周五/周一，即今天就是更新/调仓日）
    days_to_fri = (4 - today.weekday()) % 7
    days_to_mon = (0 - today.weekday()) % 7
    return {
        "today": today.date().isoformat(),
        "next_score_update": (today + pd.Timedelta(days=days_to_fri)).date().isoformat(),
        "next_rebalance": (today + pd.Timedelta(days=days_to_mon)).date().isoformat(),
        "note": "每周五收盘后更新分数并出名单；下周一开盘按名单每只一手执行",
    }


def _load_score_frame() -> pd.DataFrame | None:
    """当前通道的分数帧（date/code 归一），供各分块复用，单次读取。

    走 ``pred_file()`` 以尊重 ``QUANT_PRED_CHANNEL``，与执行侧
    （``core/engine/factors.py`` → ``load_pred_scores``）同源。
    """
    from core.store import pred_file

    pred_path = pred_file()
    if not pred_path.is_file():
        return None
    df = pd.read_parquet(pred_path)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["date"])
    df["code"] = df["code"].map(_norm6)
    return df


def get_ops_overview() -> dict[str, Any]:
    """聚合运营总览（各块独立降级）。"""
    try:
        score_df = _load_score_frame()
    except Exception as exc:  # noqa: BLE001
        score_df = None
        score_error = f"{type(exc).__name__}: {exc}"
    else:
        score_error = None

    blocks: dict[str, Any] = {}
    if score_df is None:
        blocks["score"] = ({"error": score_error} if score_error
                           else {"exists": False})
        blocks["watchlist"] = {"exists": False}
    else:
        for key, fn in (
            ("score", lambda: _score_overview(score_df)),
            ("watchlist", lambda: _latest_watchlist(score_df)),
        ):
            try:
                blocks[key] = fn()
            except Exception as exc:  # noqa: BLE001
                blocks[key] = {"error": f"{type(exc).__name__}: {exc}"}
    for key, fn in (
        ("paper_accounts", _paper_accounts),
        ("weekly_rhythm", _weekly_rhythm),
    ):
        try:
            blocks[key] = fn()
        except Exception as exc:  # noqa: BLE001
            blocks[key] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        blocks["trainings"] = list_trainings(limit=10)
    except Exception as exc:  # noqa: BLE001
        blocks["trainings"] = [{"error": f"{type(exc).__name__}: {exc}"}]
    return blocks
