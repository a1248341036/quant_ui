"""交付门槛阶段对象：把 submit() 的两阶段统计判定提炼为可组合 Stage。

设计目标：
- 每个 Stage 是**纯判定**：输入证据（metrics/similarity），输出
  ``StageResult(passed, fail_reasons, extra)``，不碰 session/registry 副作用；
- 门槛数值全部来自 ``DeliveryCriteria``（research_spec 注入的单一来源），
  不再散落硬编码默认值；
- ``DeliveryChecker`` 编排阶段链，供 ``submit()`` 复用判定逻辑，保持
  promotion_status / skipped_reason 语义不变。

原散落在 submit.py 的判定函数（_stage_one_stats_reasons /
_stage_one_turnover_reasons / _stage_one_val_retention_reasons /
_check_stage_one / _check_stage_two）收敛为本模块的 Stage，行为逐位等价。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from alphaagent.factor.mining.delivery_criteria import (
    TURNOVER_DIAGNOSTIC_METRIC,
    TURNOVER_GATE_METRIC,
    DeliveryCriteria,
    daily_side_turnover,
)


@dataclass(frozen=True)
class StageResult:
    """单个阶段的判定结果。"""

    passed: bool
    fail_reasons: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class DeliveryStage(Protocol):
    """阶段协议：接受证据字典，返回判定结果。"""

    name: str

    def run(self, evidence: dict[str, Any]) -> StageResult:
        ...


def _finite_float(v: Any) -> float | None:
    """三态读值：`bool`/`NaN`/`inf`/不可解析 ⇒ `None`（**不是**读数）。

    修前判定只 `try: float(v) except (TypeError, ValueError)`，而 `float("nan")`
    正常返回、`NaN` 与任何阈值比较恒 `False` ⇒ 一个 `NaN` 的 IC/ICIR/coverage
    会**静默通过**该门的 `<` 判定（缺陷 OP，docs §70.280；纪律 345 同族）。
    """
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _abs_finite(v: Any) -> float | None:
    """`_finite_float` 的绝对值版（IC/ICIR 这类只关心量级、方向另判的量）。"""
    f = _finite_float(v)
    return None if f is None else abs(f)


def _to_float(v: Any) -> float | None:
    """统计门禁读值：委托三态 `_finite_float`（bool/NaN/inf/不可解析均不是读数）。"""
    return _finite_float(v)


def _select_ic_icir(metrics: dict[str, Any], ic_metric: str) -> tuple[float | None, float | None]:
    """按主口径选 (IC, ICIR)；返回带符号读数，门禁侧再取绝对值。"""
    if ic_metric == "rank":
        return _to_float(metrics.get("rank_ic")), _to_float(metrics.get("rank_icir"))
    if ic_metric == "winsor_label":
        return _to_float(metrics.get("winsor_label_ic")), _to_float(metrics.get("winsor_label_icir"))
    return _to_float(metrics.get("ic")), _to_float(metrics.get("icir"))


def _abs_ic(v: Any) -> float | None:
    return _abs_finite(v)


def _nested_get(d: Any, *keys: str) -> Any:
    """沿 keys 逐层取嵌套字典值，任一层不是 dict 或键缺失则返回 None。"""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


CORR_KEY = "max_abs_corr"
CORR_UNMEASURED_KEY_ABSENT = "key_absent"
CORR_UNMEASURED_VALUE_MISSING = "value_missing"
CORR_UNMEASURED_NOT_NUMERIC = "value_not_numeric"
CORR_UNMEASURED_LEGACY_SENTINEL = "legacy_zero_sentinel_no_neighbor"
"""存量哨兵形状的理由名（缺陷 OX，docs §70.288）。

§70.282 修的是**产出方**（`similarity_unmeasured()` 从此写 `None` + 理由 + 分母），
以及两个门的读侧。但它没管**已经落盘的那些记录**：修前 `_max_abs_corr_from_neighbors`
的三条坍缩路径（库内没有别的因子 / 采样摘要对不上 / 一个有限相关都没算出来）写下来的
形状是 ``{"max_abs_corr": 0.0, "top_neighbors": [], ...}`` —— 键在、值是数，
`corr_readout` 只能判「测过，且是 0.0」，也就是分布里**最好的一格**。
真实语料：候选库 152 条里 **15 条**、正式库 2 个成员里 **1 个**是这个形状。

判据是**结构性**的，不靠猜：一次相关系数测量必然有对手方，`top_neighbors` 为空
且产出方没给任何分母时，`0.0` 不可能是「测出来恰好等于 0」。真测到 0（比如所有邻居
的截面相关都是 0）一定边上有邻居、或者有新口径的分母，那时照旧读成 `measured=True`。
"""


def _has_entries(v: Any) -> bool:
    """邻居清单是不是**非空**（只认 list/tuple；`None` / 空 / 别的类型都不算有对手方）。

    用途见 `CORR_UNMEASURED_LEGACY_SENTINEL`：一次相关系数测量必然有对手方，
    清单为空时那个 `0.0` 不可能是测出来的。
    """
    return isinstance(v, (list, tuple)) and len(v) > 0


def _count_or_none(v: Any) -> int | None:
    """分母读值：非负整数才是读数，`bool`/`NaN`/`2.5`/负数一律 `None`。"""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    f = _finite_float(v)
    if f is None or f < 0 or abs(f - round(f)) > 1e-9:
        return None
    return int(round(f))


COVERAGE_KEYS = ("coverage", "factor_coverage")

# ── 失败原因必须是**判据名**（缺陷 OZ，docs §70.290）────────────────────
# `fail_reasons` 有三个消费面：①`submit.py` 写 `fail=[...]` 日志、②registry 的
# `promotion_fail_reasons`、③报表的失败原因直方图（`run_metrics._parse_steps`）。
# 消费面③要的是「同一个判据聚合到同一格」，所以 element 只能是**可枚举的判据名**；
# 读数/门槛/说明属于证据，进 `extra`（纪律 388：裁决随身带尺子，但尺子不等于裁决）。
#
# 修前 `stage_one_stats` 有 4 条 reason 把三样东西拼在一句话里：
#   `avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly；…组合换手过高，实盘不可交付)`
# 真语料（245 个 run / 246 份 steps.log）实测 **191 个不同 token 对应 8 个判据**，
# 且按逗号切分还会把一句话切成两半（`组合日单边换手过高，实盘不可交付)` 38 次、
# `avg_daily_side_turnover=0.81 > 0.65 (rebalance_freq=weekly` 5 次）。
REASON_TURNOVER_UNMEASURED = "turnover_unmeasured"      # 缺日频读数（开门时保守拒绝）
REASON_DECILE_BINS = "decile_bins"                      # 十分位组数不足
REASON_DECILE_COLLAPSE = "decile_collapse_ratio"         # 分箱塌缩占比过高
STAGE_ONE_STATS_REASONS = (
    REASON_TURNOVER_UNMEASURED,
    TURNOVER_GATE_METRIC,
    REASON_DECILE_BINS,
    REASON_DECILE_COLLAPSE,
    # 下面四个来自 `StageOneStats` 子阶段（同一条 reason 通道）
    "ic",
    "icir",
    "coverage",
    "cs_autocorr",
)


def coverage_of(metrics: Any) -> tuple[float | None, str | None]:
    """覆盖率读数（唯一实现；缺陷 OS，docs §70.283）。

    同一个量在仓里有两个键名：入库链路 `compute_ingest_metrics` →
    `_cs_ic_summary` 产 `coverage`（`metrics/ic.py:280`），评估引擎 summary
    产 `factor_coverage`（`evaluation/plugins.py:193`）⇒ 判定侧必须两个都认
    （纪律 380：键名去问产出方）。

    修前的读法是 `metrics.get("coverage") or metrics.get("factor_coverage")`,
    两个错：

    ① **`0.0` 是合法读数**（因子值全 NaN ⇒ 覆盖率 0，「测过且为零」），它 falsy，
       于是被第二个键的值顶掉、或在没有第二个键时变成「没测到」。两种都会让
       **记下来的那个数**不是判定用的那个数（纪律 368）；
    ② 显式 `None` 也不许静默改读第二个键（纪律 377）——那是「没测到」，不是
       「去别处找一个数」。

    返回 ``(value, key)``：`key` 是**实际读的那个键**（纪律 380），一个键都没有
    时返回 ``(None, None)``。`bool`/`NaN`/`inf`/不可解析 ⇒ `(None, key)`。
    """
    m = metrics if isinstance(metrics, dict) else {}
    for key in COVERAGE_KEYS:
        if key in m:
            return _finite_float(m.get(key)), key
    return None, None


def corr_readout(similarity: Any) -> dict[str, Any]:
    """`max_abs_corr` 的三态读数（唯一实现；缺陷 OR，docs §70.282）。

    修前 `StageOneCorrelation.run` 与 `StageTwoStats.run` 各自写一遍
    `similarity.get("max_abs_corr", 0.0)` —— **缺键**与「没测到」都被读成 `0.0`，
    而两档门槛都是「`>= 阈值` 才拒」⇒ 未测量的因子在相关性门上无条件放行。产出侧
    更早就错了：`SimilarityMatrix.cross_sectional_neighbor_report` 在「库内没有别的
    因子 / 采样摘要里找不到邻居 / 一个有限相关都没算出来」三种情况下**都返回
    `max_abs_corr=0.0`**（真实候选库 152 条里 15 条 = 9.9% 就是这条路径）。

    本助手把这些分开（键形状恒定，读侧不用分辨报告来源）：

    * ``measured=True`` + ``value`` ⇒ 真算过一个数（**`0.0` 是合法读数**）；
    * ``measured=False`` + ``unmeasured_reason`` ⇒ 没测到（``key_absent`` /
      ``value_missing`` / 产出方自报的 ``no_neighbor_factor`` 等）；
    * ``measured=False`` + ``unmeasured_reason="value_not_numeric"`` ⇒ 键在、值不是
      数（产出方坏了，判定侧按 fail-closed 处理，与修前一致）。

    ``n_compared`` / ``n_candidates`` 是从产出方搬来的分母（纪律 347/379）。
    """
    sim = similarity if isinstance(similarity, dict) else {}
    if CORR_KEY not in sim:
        return {
            "measured": False,
            "value": None,
            "declared_value": None,
            "unmeasured_reason": CORR_UNMEASURED_KEY_ABSENT,
            "source_key": None,
            "n_compared": None,
            "n_candidates": None,
        }
    raw = sim.get(CORR_KEY)
    declared = sim.get("unmeasured_reason")
    n_compared = _count_or_none(sim.get("n_compared"))
    n_candidates = _count_or_none(sim.get("n_candidates"))
    if raw is None:
        reason = declared if isinstance(declared, str) and declared else CORR_UNMEASURED_VALUE_MISSING
        return {
            "measured": False,
            "value": None,
            "declared_value": None,
            "unmeasured_reason": reason,
            "source_key": CORR_KEY,
            "n_compared": n_compared,
            "n_candidates": n_candidates,
        }
    value = _finite_float(raw)
    if value is None:
        return {
            "measured": False,
            "value": None,
            "declared_value": None,
            "unmeasured_reason": CORR_UNMEASURED_NOT_NUMERIC,
            "source_key": CORR_KEY,
            "n_compared": n_compared,
            "n_candidates": n_candidates,
        }
    if value == 0.0 and n_compared is None and n_candidates is None and not _has_entries(sim.get("top_neighbors")):
        # 存量哨兵（缺陷 OX，§70.288）：键在、值是 0.0、没有任何分母、邻居清单为空
        # ⇒ 这不是一次测量，是修前那条坍缩路径写下的默认值。裁决不变（两条门对
        # 「没测到」都放行并落 `*_unmeasured`），变的只是它不再冒充「最不冗余」。
        return {
            "measured": False,
            "value": None,
            "declared_value": value,
            "unmeasured_reason": CORR_UNMEASURED_LEGACY_SENTINEL,
            "source_key": CORR_KEY,
            "n_compared": n_compared,
            "n_candidates": n_candidates,
        }
    return {
        "measured": True,
        "value": value,
        "declared_value": value,
        "unmeasured_reason": None,
        "source_key": CORR_KEY,
        "n_compared": n_compared,
        "n_candidates": n_candidates,
    }


def _corr_extra(readout: dict[str, Any], *, threshold: float) -> dict[str, Any]:
    """把相关性读数打进 `StageResult.extra`（键名统一 `max_cs_corr*`）。

    两条规则：
    * **没测到必须出声**（`max_cs_corr_unmeasured` + 阈值 + 两个分母，键全摆上）；
    * 测到了就只在**产出方给了分母**时补分母，避免给只有裸值的历史证据塞空壳键。
    """
    out: dict[str, Any] = {}
    if readout["measured"] and readout["n_compared"] is None and readout["n_candidates"] is None:
        return out
    out["max_cs_corr"] = readout["value"]
    out["max_cs_corr_threshold"] = threshold
    out["max_cs_corr_n_compared"] = readout["n_compared"]
    out["max_cs_corr_n_candidates"] = readout["n_candidates"]
    if not readout["measured"]:
        out["max_cs_corr_unmeasured"] = readout["unmeasured_reason"]
    return out


def _corr_strict_failure(readout: dict[str, Any]) -> bool:
    """产出方给了不可解析的值 ⇒ 按 fail-closed 拒（修前 behavior，`float()` 抛错即拒）。

    「没测到」不走这条路：`None`/缺键是**没有可比对象**，不是因子坏（纪律 378）。
    """
    return readout.get("unmeasured_reason") == CORR_UNMEASURED_NOT_NUMERIC


class StageOneStats:
    """候选池统计门槛：IC/ICIR/coverage（train-only 窗口）。

    准入看 train 窗口，防止 val 衰减被混合窗口稀释。
    """

    name = "stage_one_stats"

    def __init__(self, criteria: DeliveryCriteria) -> None:
        self.c = criteria.candidate

    def run(self, evidence: dict[str, Any]) -> StageResult:
        metrics = evidence.get("metrics") or {}
        reasons: list[str] = []
        ic_metric = getattr(self.c, "ic_metric", "pearson") or "pearson"

        ic_raw, icir_raw = _select_ic_icir(metrics, ic_metric)
        ic = None if ic_raw is None else abs(ic_raw)
        if ic is None or ic < self.c.min_abs_ic:
            reasons.append("ic")
        icir_v = None if icir_raw is None else abs(icir_raw)
        if icir_v is None or icir_v < self.c.min_icir:
            reasons.append("icir")
        cov_v, cov_key = coverage_of(metrics)
        # 稀疏事件面豁免（2026-12-18）：仅当 min_coverage<=0.25 且显式配置了
        # min_active_stocks_per_day 时，用日均有效股票数下限替代全市场覆盖率门槛。
        active_min = getattr(self.c, "min_active_stocks_per_day", None)
        use_active = float(self.c.min_coverage) <= 0.25 and active_min is not None
        active_v = _finite_float(metrics.get("avg_daily_valid_stocks"))
        if use_active:
            if active_v is None or active_v < float(active_min):
                reasons.append("coverage")
        elif cov_v is None or cov_v <= self.c.min_coverage:
            reasons.append("coverage")

        # 判定用的三个数 + 门槛 + 覆盖率取自哪个键（缺陷 OS，docs §70.283）：
        # 这一档此前**通过时 `extra` 是空的**，于是「gate 到底比了什么」只存在于
        # 调用方自己另外拼的那行日志里，档案（registry `metrics`）一个字都没有。
        gate_numbers: dict[str, Any] = {
            "ic": ic,
            "icir": icir_v,
            "coverage": cov_v,
            "coverage_key": cov_key,
            "min_abs_ic": float(self.c.min_abs_ic),
            "min_icir": float(self.c.min_icir),
            "min_coverage": float(self.c.min_coverage),
            "ic_metric": ic_metric,
            "ic_used": ic_raw,
            "icir_used": icir_raw,
            "pearson_ic": _finite_float(metrics.get("ic")),
            "rank_ic": _finite_float(metrics.get("rank_ic")),
            "coverage_rule": "min_active_stocks_per_day" if use_active else "min_coverage",
            "avg_daily_valid_stocks": active_v,
            "min_active_stocks_per_day": int(active_min) if active_min is not None else None,
        }

        if not reasons:
            return StageResult(passed=True, extra=gate_numbers)

        # 增量轨（2026-10-20）：raw 门未过时，若该因子对现有因子库组合有明显增量，
        # 仍允许进候选池 —— 候选池是 ML 样本源，强相关的"强因子"对组合零贡献，
        # 而 rule 之外的弱正交因子才有价值。三条同时满足才放行（见 CandidateCriteria
        # 里 min_raw_ic_floor 的注释：纯比值会被分母趋零污染）。
        if getattr(self.c, "enable_increment_track", True):
            inc_ok, inc_reasons, inc_extra = self._increment_track(metrics)
            if inc_ok:
                return StageResult(
                    passed=True,
                    extra={**gate_numbers, "increment_track": True,
                           "raw_gate_failed": list(reasons), **inc_extra},
                )
            # 增量轨也没过：把它的失败原因附在后面，便于区分"raw 弱且冗余"
            reasons = reasons + [f"increment:{r}" for r in inc_reasons]

        return StageResult(passed=len(reasons) == 0, fail_reasons=reasons, extra=gate_numbers)

    def _increment_track(self, metrics: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
        """增量轨判定：返回 (是否通过, 失败原因, 附带证据)。

        **符号一致性是硬条件（缺陷 DP，2026-12-05）**：`raw_ic` 与 `resid_ic` 必须同号。
        原实现全程 `abs()`，于是「raw +0.053 / resid −0.028」这种**因子信号被组合吃光、
        残差变成反向噪声**的记录也能通过增量轨 —— 实测 150 条可算记录里 43 条达标的
        有 **20 条反号**，其中 **13 条还是「raw 门本来要挂、靠增量轨捞回」的救援条目**
        （见 docs §70.19 七）。因子方向由 `sign(raw_ic)` 决定，残差反号意味着这笔增量
        在交易方向上是负的 ⇒ 不是增量 alpha，是噪声。允许反号等于把噪声当产能。
        """
        ic_metric = getattr(self.c, "ic_metric", "pearson") or "pearson"
        if ic_metric == "rank":
            raw_signed = _to_float(metrics.get("rank_ic"))
            resid_signed = _to_float(metrics.get("resid_rank_ic"))
            increment_metric = "rank"
            if resid_signed is None:
                # rank 口径未单算残差秩相关：回退 Pearson 残差并显式标注，不冒充同口径
                resid_signed = _to_float(metrics.get("resid_ic"))
                increment_metric = "pearson_fallback"
        elif ic_metric == "winsor_label":
            raw_signed = _to_float(metrics.get("winsor_label_ic"))
            resid_signed = _to_float(metrics.get("resid_ic"))
            increment_metric = "pearson_fallback"
        else:
            raw_signed = _to_float(metrics.get("ic"))
            resid_signed = _to_float(metrics.get("resid_ic"))
            increment_metric = "pearson"
        raw = None if raw_signed is None else abs(raw_signed)
        resid = None if resid_signed is None else abs(resid_signed)
        try:
            inc_v = abs(float(metrics.get("increment")))
        except (TypeError, ValueError):
            inc_v = None
        extra = {"raw_ic": raw, "resid_ic": resid, "increment": inc_v,
                 "increment_metric": increment_metric}
        if raw is None or resid is None or inc_v is None:
            return False, ["missing_metrics"], extra
        if (raw_signed is not None and resid_signed is not None
                and raw_signed * resid_signed < 0):
            # 反号：残差方向与因子方向相反 ⇒ 无可用增量（不做翻转交易，翻转是另一个因子）
            return False, ["resid_ic_sign_flip"], extra
        floor = float(getattr(self.c, "min_raw_ic_floor", 0.020))
        if raw < floor:
            return False, ["raw_below_floor"], extra
        min_resid = float(getattr(self.c, "min_resid_ic", 0.010))
        if resid < min_resid:
            return False, ["resid_ic"], extra
        min_inc = float(getattr(self.c, "min_increment_ratio", 0.30))
        if inc_v < min_inc:
            return False, ["increment_ratio"], extra
        return True, [], extra


class StageOneTurnover:
    """候选池换手可行性门槛：截面 lag-1 Pearson 自相关下限。

    低于阈值的因子截面排名日度剧变，换手吃掉 alpha，不可交付。
    """

    name = "stage_one_turnover"

    def __init__(self, criteria: DeliveryCriteria) -> None:
        self.c = criteria.candidate

    def run(self, evidence: dict[str, Any]) -> StageResult:
        min_ac = float(self.c.min_cs_autocorr)
        if min_ac <= 0:
            return StageResult(passed=True, fail_reasons=[])
        ac = evidence.get("metrics") or {}
        ac_v = ac.get("cs_pearson_autocorr")
        try:
            ac_float = float(ac_v)
        except (TypeError, ValueError):
            ac_float = None
        if ac_float is None or not np.isfinite(ac_float) or ac_float < min_ac:
            return StageResult(passed=False, fail_reasons=["cs_autocorr"])
        return StageResult(passed=True, fail_reasons=[])


VAL_DAY_KEYS: tuple[str, ...] = ("n_days",)
"""「有效样本天数」的合法键（缺陷 OP，docs §70.280，2026-12-12）。

`metrics["n_days"]` 是 `cs_ic_summary`（`factor/metrics/ic.py`）按持有期
**去重叠后**的有效样本数（`daily_ic.iloc[::hold]`），**不是原始交易日数**；
`n_instruments` 是截面标的数（本语料 4985~5729）。两者量纲不同，
`n_days` 不可读时**不许**用 `n_instruments` 顶替——修前那句
`val_metrics.get("n_days") or val_metrics.get("n_instruments")` 让
「val 空窗跳过」分支在真实语料里**不可达**（空窗时读到的是 5000 级标的数）。
"""


def day_count_of(metrics: Any) -> int | None:
    """读「有效样本天数」，三态：`None` = 读不出，`0` = 明确为空窗。

    - 只认 :data:`VAL_DAY_KEYS`，绝不跨量纲回落到 `n_instruments`；
    - `bool`/`NaN`/`inf`/负数/不可解析字符串一律 `None`（纪律 345：缺值检测
      不许靠 `isinstance((int, float))`；`True` 是 `int` 的实例、`NaN` 是
      `float` 的实例，都会混过去）；
    - 修前调用点直接 `int(metrics.get("n_days"))`，`n_days` 为 `NaN` 时抛
      `ValueError: cannot convert float NaN to integer`，把整条判定链打断
      而不是给出一个 `StageResult`。
    """
    if not isinstance(metrics, dict):
        return None
    for key in VAL_DAY_KEYS:
        if key not in metrics:
            continue
        raw = metrics[key]
        if isinstance(raw, bool):
            return None
        if isinstance(raw, str):
            try:
                raw = float(raw.strip())
            except (TypeError, ValueError):
                return None
        if isinstance(raw, (int, float)):
            v = float(raw)
            if not np.isfinite(v) or v < 0:
                return None
            return int(v)
        return None
    return None


def val_retention_ratio(train_ic: Any, val_ic: Any) -> float | None:
    """保留比 `|val_ic| / |train_ic|`——**判定与日志共用这一把尺子**。

    三态：任一端读不出/非有限，或 `|train_ic|` 落进近零区间（`1e-12`）⇒
    `None`（不可算），**不返回 0、也不返回一个天文数字**。修前
    `submit.py` 的 step 日志写的是 ``abs(val_ic or 0) / (train_ic or 1e-12)``
    ⇒ train IC 恰为 0 时印出 1e10 量级的「保留比」，val IC 缺失时印
    `0.0`（把「没测到」写成「保留比为 0」）。
    """
    try:
        t = float(train_ic)
        v = float(val_ic)
    except (TypeError, ValueError):
        return None
    if isinstance(train_ic, bool) or isinstance(val_ic, bool):
        return None
    if not np.isfinite(t) or not np.isfinite(v):
        return None
    if abs(t) <= 1e-12:
        return None
    return abs(v) / abs(t)


class StageOneValRetention:
    """样本外门槛：val 绝对下限 + |val_ic|/|train_ic| 保留比 + 方向不反转。

    val 窗口无数据时跳过（train-only 会话），跳过理由落 `extra["skipped"]`
    （§70.280：此前这一步读错了量纲，空窗在真实语料里根本走不到这里）。
    阈值由调用方注入（候选池用 candidate.min_val_ic_retention=0.5 +
    candidate.min_val_abs_ic=0.015；正式库精筛用 production 的对应值——
    两阶段阈值本就不同）。保留比只卡相对衰减、不卡绝对水平，故补
    绝对下限（2026-09-11 预筛池口径）。
    """

    name = "stage_one_val_retention"

    def __init__(
        self,
        min_val_ic_retention: float,
        min_val_abs_ic: float = 0.0,
        ic_metric: str = "pearson",
    ) -> None:
        self.min_ratio = float(min_val_ic_retention)
        self.min_abs_ic = float(min_val_abs_ic)
        self.ic_metric = str(ic_metric or "pearson")

    def run(self, evidence: dict[str, Any]) -> StageResult:
        train_metrics = evidence.get("train_metrics") or {}
        val_metrics = evidence.get("val_metrics") or {}
        metric = self.ic_metric

        # 有效样本天数（去重叠口径）：`0` ⇒ 空窗跳过；`None` ⇒ 读不出，按 IC 判。
        # 修前这里用 `or` 串了一个截面量纲的兄弟键（标的数），让空窗分支不可达（§70.280）。
        n_days_val = day_count_of(val_metrics)
        extra: dict[str, Any] = {
            "val_n_days": n_days_val,
            "ic_metric": metric,
            "ic_used": None,
            "pearson_ic": _finite_float(val_metrics.get("ic")),
            "rank_ic": _finite_float(val_metrics.get("rank_ic")),
        }
        if n_days_val == 0:
            extra["skipped"] = "val_window_empty"
            return StageResult(passed=True, fail_reasons=[], extra=extra)
        t_ic, _ = _select_ic_icir(train_metrics, metric)
        v_ic, _ = _select_ic_icir(val_metrics, metric)
        if t_ic is None or v_ic is None:
            return StageResult(passed=False, fail_reasons=["val_ic_missing"], extra=extra)
        t, v = float(t_ic), float(v_ic)
        extra["ic_used"] = v
        extra["train_ic_used"] = t
        if t * v < 0:
            return StageResult(passed=False, fail_reasons=["val_sign_flip"], extra=extra)
        if abs(v) < self.min_abs_ic:
            return StageResult(passed=False, fail_reasons=["val_abs_ic"], extra=extra)
        ratio = val_retention_ratio(t, v)
        extra["val_retention"] = ratio
        extra["min_val_ic_retention"] = self.min_ratio
        if ratio is not None and ratio < self.min_ratio:
            return StageResult(passed=False, fail_reasons=["val_retention"], extra=extra)
        if ratio is None:
            # `|train_ic|` 近零：保留比没有分母，本层不裁决也不当通过（纪律 347）。
            extra["val_retention_unusable"] = "train_ic_near_zero"
        return StageResult(passed=True, fail_reasons=[], extra=extra)


class StageOneCorrelation:
    """入库预检的相关性门槛：与**正式库**已有因子的最大截面相关低于阈值。

    口径事实（缺陷 DX，docs §70.28；2026-12-05 订正）：
    - 这里量的**不是候选池内部冗余**。`submit.py` 在算完后执行
      `similarity_report = production_similarity`（正式库抽样口径），stage_one 与
      stage_two 读的是**同一个 dict 的同一个键**——同一个 measurement，两把尺子。
    - 候选池内部冗余由 `dedup_candidate_factors.py` 主动管理；会话域上的
      `candidate_similarity` 只进报告、不参与拦截。
    - 门槛 0.5 比 `ProductionCriteria.max_abs_corr`（0.4）**宽**，所以这一层只是预检：
      `[0.40, 0.50)` 的因子会在这里 PASS、在 stage_two 必 FAIL（实测 43/152 落在该区间）。
      看到「stage_one 过了、stage_two 死在 max_cs_corr」不是矛盾，是这层设计如此。
    """

    name = "stage_one_correlation"

    def __init__(self, criteria: DeliveryCriteria) -> None:
        self.c = criteria.candidate

    def run(self, evidence: dict[str, Any]) -> StageResult:
        readout = corr_readout(evidence.get("similarity"))
        threshold = float(self.c.max_abs_corr)
        extra = _corr_extra(readout, threshold=threshold)
        if readout["measured"]:
            if readout["value"] >= threshold:
                return StageResult(passed=False, fail_reasons=["max_cs_corr"], extra=extra)
            return StageResult(passed=True, fail_reasons=[], extra=extra)
        if _corr_strict_failure(readout):
            extra["max_cs_corr_unusable"] = readout["unmeasured_reason"]
            return StageResult(passed=False, fail_reasons=["max_cs_corr"], extra=extra)
        # 没有可比对象（库内还没有别的因子 / 采样摘要对不上 / 没有一个有限相关）：
        # 这一层不裁决、也不当通过——理由与分母必须出门（纪律 378）。
        # 裁决结果与修前一致（修前那个 0.0 也放行），变的只是它不再是「测得的 0」。
        return StageResult(passed=True, fail_reasons=[], extra=extra)


STAGE_TWO_CRITERIA: tuple[str, ...] = (
    "train_ic",
    "train_icir",
    "val_ic",
    "val_retention",
    "val_long_excess",
    "winsorized_abs_ic_decay",
    "max_cs_corr",
    "mean_rho",
    "k20",
    "n_days",
)
"""[[stage_two]] 能开出的**全部**判据名（缺陷 OT，docs §70.284，2026-12-13）。

以前这 10 个名字只散落在 `StageTwoStats.run` 的 `reasons.append(...)` 里，
于是第二份实现（`scripts/audit_promotion_consistency.py` 的 `_SPEC`）可以少写
两行而没人发现——它确实少了 `n_days`（`production.min_eval_days`）和
`StageOneValRetention` 的方向反转/绝对下限两条。清单集中在这里以后，
「第二份实现覆盖不全」是可判定的（测试与脚本都对着这个常量比），
而不是靠读代码。

注意它只登记**名字**，不含阈值：阈值真源仍是 `ProductionCriteria`。
"""


def _criterion_record(
    value: Any,
    threshold: Any,
    op: str,
    *,
    measured: bool | None = None,
    **detail: Any,
) -> dict[str, Any]:
    """一条判据的读数：**判过的那个值 + 当时用的门槛 + 比较方向**。

    三态（纪律 342/368）：`value is None` = 没测到（`measured=False`），
    `0.0` = 测到且为零，`threshold is None` = 这条判据这次没启用。
    修前 `StageTwoStats` 只交裸 token（`"train_ic"`），门槛与读数一个都不在，
    档案里那句「train_ic 没到」既不能复算也不能分辨是哪一版门槛判的。
    """
    rec: dict[str, Any] = {
        "value": value,
        "threshold": threshold,
        "op": op,
        "measured": (value is not None) if measured is None else bool(measured),
    }
    if threshold is None:
        rec["disabled"] = True
    if detail:
        rec.update(detail)
    return rec


class StageTwoStats:
    """正式库精筛统计门槛：双窗口（train+val）口径，2026-08 重构。

    - train 窗口：|IC| 与 ICIR 各自达标；
    - val 窗口：绝对水平 + 相对 train 的保留比（方向反转拦截）；
    - 截尾 IC 衰减取 train 窗口值；
    - TopN 可交易性（超额/Sharpe/回撤/尾部稳定）由 engine_gate 用完整回测
      引擎净值裁决，此处不做代理指标模拟。
    """

    name = "stage_two_stats"

    def __init__(self, criteria: DeliveryCriteria) -> None:
        self.p = criteria.production

    def run(self, evidence: dict[str, Any]) -> StageResult:
        train_metrics = evidence.get("train_metrics") or {}
        val_metrics = evidence.get("val_metrics") or {}
        similarity = evidence.get("similarity") or {}
        reasons: list[str] = []
        # 判过的每个数都跟着结论出门（缺陷 OT，docs §70.284）：修前这一层只交
        # 裸 token（`"train_ic"`）+ `_corr_extra` + 双尺子，**门槛与读数一个都不在**
        # 返回值里，于是「train_ic 没到」这句结论在 payload、日志、registry 三处都
        # 只剩一个名字：既不能复算，也分不清是哪一版门槛判的（纪律 384）。
        gate: dict[str, Any] = {}
        metric = getattr(self.p, "ic_metric", "pearson") or "pearson"

        def note(name: str, value: Any, threshold: Any, op: str, **detail: Any) -> None:
            gate[name] = _criterion_record(value, threshold, op, **detail)

        train_ic_raw, train_icir_raw = _select_ic_icir(train_metrics, metric)
        ic = None if train_ic_raw is None else abs(train_ic_raw)
        thr_ic = float(self.p.min_train_abs_ic)
        if ic is None or ic < thr_ic:
            reasons.append("train_ic")
        note("train_ic", ic, thr_ic, "abs_ge")
        icir_v = None if train_icir_raw is None else abs(train_icir_raw)
        thr_icir = float(self.p.min_train_icir)
        if icir_v is None or icir_v < thr_icir:
            reasons.append("train_icir")
        note("train_icir", icir_v, thr_icir, "abs_ge")

        val_ic_raw, _ = _select_ic_icir(val_metrics, metric)
        v_ic = None if val_ic_raw is None else abs(val_ic_raw)
        thr_vic = float(self.p.min_val_abs_ic)
        if v_ic is None or v_ic < thr_vic:
            reasons.append("val_ic")
        note("val_ic", v_ic, thr_vic, "abs_ge")

        # 正式库精筛用 production.min_val_ic_retention（0.60），
        # 与候选池的 candidate 阈值（0.50）不同，须显式注入。
        retention_res = StageOneValRetention(
            self.p.min_val_ic_retention, ic_metric=metric
        ).run({
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        })
        reasons += retention_res.fail_reasons
        # 纪律 386：只取 `.fail_reasons` 会把通过态的证据（保留比、val 有效天数、
        # 近零分母的理由）整段丢掉——修前这一层连 `val_retention` 都不上传，
        # 「保留比 0.72 过门」与「保留比没算出来、这层没裁决」在返回值里同形。
        retention_extra = dict(retention_res.extra or {})
        note(
            "val_retention",
            retention_extra.get("val_retention"),
            float(self.p.min_val_ic_retention),
            "ge",
            sub_reasons=list(retention_res.fail_reasons),
            val_n_days=retention_extra.get("val_n_days"),
            **(
                {"unusable": retention_extra["val_retention_unusable"]}
                if retention_extra.get("val_retention_unusable")
                else {}
            ),
        )

        # val 多头端毛值超额（方向自适应十分组，复利年化）：
        # IC 为正 ≠ 多头组合为正——alpha 可能全在空头端/中段排名（2026-08 审计发现的盲区）。
        thr_vle = self.p.min_val_long_excess
        if thr_vle is not None:
            vle = val_metrics.get("val_long_excess")
            vle_v = _finite_float(vle)
            if vle_v is None or vle_v < float(thr_vle):
                reasons.append("val_long_excess")
            note("val_long_excess", vle_v, float(thr_vle), "ge")
        else:
            note("val_long_excess", _finite_float(val_metrics.get("val_long_excess")), None, "ge")

        winsor_decay = train_metrics.get("winsorized_abs_ic_decay")
        wd_v = _finite_float(winsor_decay)
        thr_wd = float(self.p.max_winsorized_abs_ic_decay)
        if wd_v is None or wd_v > thr_wd:
            reasons.append("winsorized_abs_ic_decay")
        note("winsorized_abs_ic_decay", wd_v, thr_wd, "le")

        corr_ro = corr_readout(similarity)
        thr_corr = float(self.p.max_abs_corr)
        if corr_ro["measured"]:
            if corr_ro["value"] >= thr_corr:
                reasons.append("max_cs_corr")
        elif _corr_strict_failure(corr_ro):
            reasons.append("max_cs_corr")
        note(
            "max_cs_corr",
            corr_ro["value"] if corr_ro["measured"] else None,
            thr_corr,
            "lt",
            measured=bool(corr_ro["measured"]),
            unmeasured_reason=corr_ro.get("unmeasured_reason"),
        )

        # ── 双尺子（2026-12-05，docs §22.4）────────────────────────────────
        # mean_rho / k20 各自独立判定，缺失时**跳过而非拒绝**：
        # train_screen_lite profile 只算 cross_sectional_core，两键必不存在，
        # 拒绝会让整条 lite 路径一个因子都过不了。跳过原因写入 extra，
        # 供报告侧判断"这次裁决到底跑没跑尺子"。
        seen: dict[str, Any] = {}
        skipped: list[str] = []
        for label, raw, thr in (
            (
                "mean_rho",
                _nested_get(train_metrics, "mls_fmb", "mean_rho"),
                self.p.min_mean_rho,
            ),
            (
                "k20",
                _nested_get(train_metrics, "quantile_portfolio", "tradable_depth_excess", "k20"),
                self.p.min_k20,
            ),
        ):
            if thr is None:
                note(label, _finite_float(raw), None, "ge")
                continue
            try:
                v = float(raw)
            except (TypeError, ValueError):
                v = None
            if v is None or not np.isfinite(v):
                skipped.append(label)
                note(label, None, float(thr), "ge")
                continue
            seen[label] = v
            note(label, v, float(thr), "ge")
            if v < float(thr):
                reasons.append(label)

        # ── 最小评估天数（2026-12-05，docs §31）────────────────────────────
        # 样本量下限：60 个交易日的 IC 标准误约为 240 天的 2 倍，在那个长度上
        # 过的门槛没有分辨力。实测正式库里 1 个成员 n_days=60 却晋升成功
        # （funda_ocfps_x_price_blend3p_cd5_ema3，§30.3）。
        # 缺失时跳过而非拒绝（`train_screen_lite` 等 profile 不产出 n_days），
        # 与双尺子同一策略；跳过记入 extra。
        min_days = self.p.min_eval_days
        if min_days is not None:
            n_days_v = day_count_of(train_metrics)
            if n_days_v is None:
                skipped.append("n_days")
                note("n_days", None, int(min_days), "ge")
            elif n_days_v < int(min_days):
                ratio = (int(min_days) / max(n_days_v, 1)) ** 0.5
                reasons.append(
                    f"n_days={n_days_v} < {int(min_days)}"
                    f"（评估样本不足一年交易日，IC 标准误约放大 {ratio:.1f} 倍）"
                )
                note("n_days", n_days_v, int(min_days), "ge", std_error_ratio=ratio)
            else:
                note("n_days", n_days_v, int(min_days), "ge")
        else:
            note("n_days", day_count_of(train_metrics), None, "ge")

        extra: dict[str, Any] = {}
        extra.update(_corr_extra(corr_ro, threshold=float(self.p.max_abs_corr)))
        if seen or skipped:
            extra["dual_ruler"] = seen
            extra["dual_ruler_skipped"] = skipped
            extra["dual_ruler_thresholds"] = {
                "min_mean_rho": self.p.min_mean_rho,
                "min_k20": self.p.min_k20,
            }
        for key, val in retention_extra.items():
            extra.setdefault(key, val)
        extra["ic_metric"] = metric
        extra["ic_used"] = train_ic_raw
        extra["val_ic_used"] = val_ic_raw
        extra["pearson_ic"] = _finite_float(train_metrics.get("ic"))
        extra["rank_ic"] = _finite_float(train_metrics.get("rank_ic"))
        extra["gate_numbers"] = gate
        return StageResult(passed=len(reasons) == 0, fail_reasons=reasons, extra=extra)


class BlindTestStage:
    """盲测终审门槛：test 段 IC 保留比 + 方向一致性。

    test 段从未参与 train/val/engine_gate，是最干净的样本外验证。

    读数口径（缺陷 OQ，docs §70.281；2026-12-12）：保留比与绝对下限都建在
    `test_metrics["ic"]` 上，而这条 IC 是「test 段**去重叠后**有效天数」
    （`cs_ic_summary` 的 `n_days`）上的均值 —— 修前这个分母既不参与判定、
    也不落盘：152 条库记录的 `test_ic` 全部没有样本量，662 条裁决日志里
    `|test_ic|` 中位 0.0140 就压在 `min_test_abs_ic=0.015` 上，「这条 IC 是
    几天算出来的」无处可查。修后 `n_days` 随 `extra` 下发（`test_n_days`），
    并进日志 / payload / 库的 `test_n_days`。

    三个失败理由互不代用（纪律 378）：
    - `blind_test_eval_error`：test 段评估本身抛异常（基础设施故障，
      调用方必须传 `test_error`；与因子好坏无关）；
    - `blind_test_window_empty`：评估跑完但 `n_days == 0`（因子在该窗没有
      可算 IC 的交易日，例如因子值全 NaN）；
    - `blind_test_ic_missing`：有评估结果但 IC 键缺失 / 非有限（`bool` 也不算读数）。
    三者的裁决结果都是拒绝（口径与修前一致），改的是**理由指向的对象**：
    修前一律 `blind_test_ic_missing`，「基础设施坏了」被写成「因子没有 IC」。
    """

    name = "blind_test"

    def __init__(self, criteria: DeliveryCriteria) -> None:
        self.b = criteria.blind_test

    def run(self, evidence: dict[str, Any]) -> StageResult:
        if not self.b.enabled:
            return StageResult(passed=True, fail_reasons=[])

        train_metrics = evidence.get("train_metrics") or {}
        test_metrics = evidence.get("test_metrics") or {}
        test_error = evidence.get("test_error")
        reasons: list[str] = []

        # 三态读值：`_finite_float` 先挡 bool/NaN/inf（纪律 345）；
        # `day_count_of` 复用 §70.280 的唯一实现，只认 `n_days`、绝不跨量纲回落到
        # `n_instruments`（纪律 377）。
        metric = getattr(self.b, "ic_metric", "pearson") or "pearson"
        t, _ = _select_ic_icir(train_metrics, metric)
        s, _ = _select_ic_icir(test_metrics, metric)
        n_days = day_count_of(test_metrics)
        retention = val_retention_ratio(t, s)
        extra: dict[str, Any] = {
            "train_ic": t,
            "test_ic": s,
            "ic_metric": metric,
            "ic_used": s,
            "pearson_ic": _finite_float(test_metrics.get("ic")),
            "rank_ic": _finite_float(test_metrics.get("rank_ic")),
            "test_n_days": n_days,
            "test_ic_retention": retention,
            "min_ic_retention": float(self.b.min_ic_retention),
            "min_test_abs_ic": float(self.b.min_test_abs_ic),
        }

        if test_error:
            extra["test_error"] = str(test_error)
            return StageResult(
                passed=False, fail_reasons=["blind_test_eval_error"], extra=extra
            )
        if n_days == 0:
            # 明确的空窗第三态：评估返回了 dict、IC 为 NaN、天数为 0。
            extra["skipped"] = "test_window_empty"
            return StageResult(
                passed=False, fail_reasons=["blind_test_window_empty"], extra=extra
            )
        if t is None or s is None:
            return StageResult(
                passed=False, fail_reasons=["blind_test_ic_missing"], extra=extra
            )

        # 方向一致性
        if self.b.require_sign_consistency:
            t_sign = 1 if t >= 0 else -1
            s_sign = 1 if s >= 0 else -1
            if t_sign != s_sign:
                reasons.append("blind_test_sign_flip")

        # 绝对下限：同一份 test 评估上的附加判定（不增加盲测段查询次数）
        if abs(s) < float(self.b.min_test_abs_ic):
            reasons.append("blind_test_abs_ic")

        # IC 保留比 = |test_ic|/|train_ic| —— 与 val 段共用 `val_retention_ratio`
        if retention is None:
            # train IC 近零时无法算保留比，视为不通过（近零守卫两段同为 1e-12）
            extra["test_ic_retention_unusable"] = "train_ic_near_zero"
            reasons.append("blind_test_train_ic_near_zero")
        elif retention < self.b.min_ic_retention:
            reasons.append("blind_test_ic_retention")

        return StageResult(passed=len(reasons) == 0, fail_reasons=reasons, extra=extra)


class DeliveryChecker:
    """编排交付门槛判定，供 submit() 复用。

    只做纯判定：传入证据字典，返回各阶段 StageResult。promotion_status /
    skipped_reason / registry 副作用仍由 submit() 按原顺序编排，payload 语义不变。
    """

    def __init__(self, criteria: DeliveryCriteria) -> None:
        self.criteria = criteria
        self._blind_test = BlindTestStage(criteria)
        self.stage_one = [
            StageOneStats(criteria),
            StageOneTurnover(criteria),
        ]
        self._stage_two_stats = StageTwoStats(criteria)

    def blind_test(
        self,
        metrics_train: dict[str, Any],
        test_metrics: dict[str, Any],
        *,
        test_error: str | None = None,
    ) -> StageResult:
        """盲测终审：test 段 IC 保留比 + 方向一致性。

        `test_error` 只在 test 段评估**没跑出结果**时传（缺陷 OQ，§70.281）：
        它让「基础设施失败」与「因子在该窗没有 IC」落成两个不同理由。
        """
        return self._blind_test.run({
            "train_metrics": metrics_train,
            "test_metrics": test_metrics,
            "test_error": test_error,
        })

    def stage_one_stats(self, metrics_train: dict[str, Any], *, rebalance_freq: str = "daily") -> StageResult:
        """海选统计 + 换手可行性（train-only 口径）+ 组合换手预检。

        rebalance_freq 由 submit 入口的 chosen_freq 透传，
        不从 metrics_train 取（quantile_portfolio_metrics 返回无此字段）。
        """
        reasons: list[str] = []
        extra: dict[str, Any] = {}
        for stage in self.stage_one:
            res = stage.run({"metrics": metrics_train})
            reasons.extend(res.fail_reasons)
            # 阶段自责报的证据不许在这一层蒸发（缺陷 OS，docs §70.283）：
            # 修前这里只取 `.fail_reasons`，`StageOneStats` 的 `increment_track` /
            # `raw_gate_failed` / `coverage_key` / 三个门槛全被丢掉 ⇒ 「靠增量轨捞回来
            # 的」与「raw 门本来就过」在调用方看来同形，档案里也分不出来。
            for k, v in (res.extra or {}).items():
                extra.setdefault(k, v)
        qp = metrics_train.get("quantile_portfolio") or {}
        # 换手口径（**2026-12-09 二次订正，缺陷 GT**）：判定必须用**日频**单边换手
        # `avg_daily_side_turnover`。2026-10-04 曾改成读 `avg_rebalance_side_turnover`
        # （每次调仓口径），但门槛表 `turnover_thresholds_by_freq` 一直是**日频刻度**
        # （daily 0.50 / weekly 0.65 / monthly 0.80，见 delivery_criteria 注释），
        # 于是慢档因子被量纲混装误杀：两者比值实测中位 2.82、最大 14.01，
        # 同一批 144 条候选在周频档上两种口径给出相反结论的有 74 条。
        # 断言：`daily↔1d` 时两口径数值相同，历史 daily 记录读数逐位不变。
        turnover, turnover_caliber = daily_side_turnover(qp if isinstance(qp, dict) else None)
        # 证据面（缺陷 OZ，§70.290）：`gate_notes` 收人读的句子，`gate_numbers` 收读数与
        # 门槛；`fail_reasons` 只出判据名。三样东西分三个通道，谁都不丢。
        gate_notes: list[str] = []
        gate_numbers: dict[str, Any] = {}
        # 按 freq 分档取门槛；未匹配时回落到 max_avg_daily_side_turnover。
        # 2026-10-26 ML 终局口径：enforce_turnover_gate=False（默认）时整段跳过——
        # 候选池是 ML 样本源，单因子换手由组合层消化，不再阻断交付。
        if self.criteria.candidate.enforce_turnover_gate:
            thresholds = self.criteria.candidate.turnover_thresholds_by_freq or {}
            max_t = thresholds.get(rebalance_freq, self.criteria.candidate.max_avg_daily_side_turnover)
            gate_numbers.update({
                "turnover": None if turnover is None else float(turnover),
                "turnover_threshold": float(max_t),
                "turnover_caliber": turnover_caliber,
                "rebalance_freq": rebalance_freq,
            })
            if turnover is None:
                # 开门时的保守口径（与 harness_mine._flags / mcp_server._gate_fails 同构）：
                # 「未验证」不得当成「通过」。只有调仓口径时也不能拿它顶日频去比。
                reasons.append(REASON_TURNOVER_UNMEASURED)
                gate_notes.append(
                    f"{TURNOVER_GATE_METRIC} 不可判定（缺日频读数，可能是旧记录或只有调仓"
                    f"口径；开门时按保守拒绝处理，rebalance_freq={rebalance_freq}，"
                    f"门槛={float(max_t):.2f}）"
                )
            elif float(turnover) > max_t:
                diag = qp.get(TURNOVER_DIAGNOSTIC_METRIC) if isinstance(qp, dict) else None
                if diag is not None:
                    gate_numbers[TURNOVER_DIAGNOSTIC_METRIC] = float(diag)
                reasons.append(TURNOVER_GATE_METRIC)
                gate_notes.append(
                    f"{TURNOVER_GATE_METRIC}={float(turnover):.2f} > {float(max_t):.2f} "
                    f"(rebalance_freq={rebalance_freq}；门槛与判断同为日频刻度="
                    f"{turnover_caliber}，组合换手过高，实盘不可交付"
                    + (f"；诊断（不参与判定）{TURNOVER_DIAGNOSTIC_METRIC}="
                       f"{float(diag):.2f}" if diag is not None else "")
                    + ")"
                )

        # 分箱塌缩防御（2026-09-15，decile_collapse_spec）：
        # 拦截因门控/稀疏填0常数簇导致的等频分箱塌缩（有效组数不足或塌缩天数过高）
        dml = metrics_train.get("decile_mean_label")
        if isinstance(dml, (list, dict)):
            n_bins = len(dml)
            gate_numbers["decile_bins"] = n_bins
            gate_numbers["decile_bins_min"] = 8
            if n_bins < 8:
                reasons.append(REASON_DECILE_BINS)
                gate_notes.append(
                    f"decile_bins={n_bins} < 8 (等频十分位严重塌缩，极端组失真不可信)"
                )
        collapse_ratio = qp.get("collapse_ratio") if isinstance(qp, dict) else None
        if collapse_ratio is not None and np.isfinite(float(collapse_ratio)):
            gate_numbers["decile_collapse_ratio"] = float(collapse_ratio)
            gate_numbers["decile_collapse_ratio_max"] = 0.30
            if float(collapse_ratio) > 0.30:
                reasons.append(REASON_DECILE_COLLAPSE)
                gate_notes.append(
                    f"decile_collapse_ratio={float(collapse_ratio):.2f} > 0.30 "
                    f"(截面常数簇扎堆导致分箱频繁塌缩)"
                )
        if gate_notes:
            extra["gate_notes"] = gate_notes
        if gate_numbers:
            # 与子阶段的 `gate_numbers`（缺陷 OS）合流：先写者优先，不覆盖。
            merged = dict(gate_numbers)
            merged.update(extra.get("gate_numbers") or {})
            extra["gate_numbers"] = merged
        return StageResult(passed=len(reasons) == 0, fail_reasons=reasons, extra=extra)

    def stage_one_val_retention(
        self,
        metrics_train: dict[str, Any],
        val_metrics: dict[str, Any],
    ) -> StageResult:
        return StageOneValRetention(
            self.criteria.candidate.min_val_ic_retention,
            self.criteria.candidate.min_val_abs_ic,
            getattr(self.criteria.candidate, "ic_metric", "pearson"),
        ).run({
            "train_metrics": metrics_train,
            "val_metrics": val_metrics,
        })

    def stage_one_correlation(self, similarity: dict[str, Any] | None) -> StageResult:
        return StageOneCorrelation(self.criteria).run({"similarity": similarity})

    def stage_two(
        self,
        metrics_train: dict[str, Any],
        val_metrics: dict[str, Any],
        similarity: dict[str, Any] | None,
    ) -> StageResult:
        return self._stage_two_stats.run({
            "train_metrics": metrics_train,
            "val_metrics": val_metrics,
            "similarity": similarity,
        })
