"""分位数与中位的**唯一约定**（缺陷 LJ / 纪律 219）。

为什么要这个模块
----------------
仓库里「报一个分布」的历史写法至少有四套，全都挂着同一个名字（`p50` / `p90` / `p95` /
`p10` / `median`）：

===========  ==========================================  ==============================
写法          含义                                          出现在
===========  ==========================================  ==============================
``sorted(x)[len(x)//2]``            上中位（n 偶数时取偏大那个）   7 处，缺陷 LI 已修
``sorted(x)[int(len(x)*q)]``        截断取整的近邻秩                ``extended_metrics`` /
                                                                  ``backfill_run_metrics``
``x[min(n-1, round(q*(n-1)))]``     单个元素、四舍五入取整          ``calibrate_slow_tier_thresholds``
``np.percentile(x, q)``             **线性插值**（numpy 默认）      ``ingest`` / ``plugins`` /
                                                                  ``screening`` / ``engine_gate``
===========  ==========================================  ==============================

四套读法在 n 小的时候差得不是舍入量，而是**量级**：

* n=5 时 ``int(5*0.9)=4`` ⇒ 「P90」返回**最大值**；n=10 时 ``int(10*0.95)=9`` ⇒ 「P95」
  返回最大值、``int(10*0.1)=0`` ⇒ 「P10」返回**最小值**。样本越小、极端值越被当成分位。
* 同一个 dict 里 ``median`` 走上中位、``p25``/``p75`` 走截断，n 偶数时三者不是同一把尺子
  ⇒ 读出来的「分布」在 P50 处有一个看不见的台阶。
* 缺陷 LI 把 P50 改成 ``statistics.median`` 之后，P50 与 P90/P95 又成了两个估计量
  ——同一个「评估耗时 P50/P95」表格里两套算法。

**约定（2026-12-09 定调）**：对外报的百分位一律用 **线性插值**（``np.percentile`` 默认
``method="linear"``）。理由三条：

1. 它是仓库里的多数派（数据层 / 评估层 / 引擎口径都已用它），改少数派比改多数派代价小；
2. q=50 时它与 ``statistics.median`` **完全相等**（n 偶数取中间两个的均值）⇒ LI 修好的
   P50 与这里的 P90/P95 变成同一个估计量，同一张表不再有两把尺子；
3. 样本小时不会退化成 min/max（n≥2 且取值不全相同时，内部百分位严格落在 (min, max) 内）。

近邻秩（nearest-rank）本身不是错的，**SLO/延迟类 p95 报告常用它**；它的问题是「与同一张
表里的 P50 不是同一套」。要再用近邻秩必须在输出里写清 ``nearest_rank``，不能只写 P95。

本模块只有两个入口，别的实现一律不要自写：
``percentile(values, pct)`` / ``median(values)``（空样本 → ``None``，纪律 218）。
"""

from __future__ import annotations

import math
from collections.abc import Iterable

__all__ = ["median", "percentile"]


def _sorted_floats(values: Iterable[float]) -> list[float]:
    """转 float 并升序；丢弃 ``NaN``（非有限值不是读数，混进来会把插值整体污染成 NaN）。"""
    out = [float(v) for v in values]
    out = [v for v in out if not math.isnan(v)]
    out.sort()
    return out


def percentile(values: Iterable[float], pct: float) -> float | None:
    """线性插值百分位，``pct`` ∈ [0, 100]，与 ``np.percentile(v, pct)``（默认 linear）同值。

    * 空样本（或全 NaN）→ ``None``：**没有读数不等于读数等于零**（纪律 218）。
    * 单样本 → 该值本身（numpy 同样返回原值）。
    * ``pct`` 越界 → ``ValueError``（静默夹取会掩盖写错的参数）
    """
    q = float(pct)
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"percentile pct out of range [0, 100]: {pct!r}")
    v = _sorted_floats(values)
    n = len(v)
    if n == 0:
        return None
    if n == 1:
        return v[0]
    pos = (n - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    if frac == 0.0:
        return v[lo]
    return v[lo] + (v[hi] - v[lo]) * frac


def median(values: Iterable[float]) -> float | None:
    """中位 = ``percentile(values, 50)``，与 ``statistics.median`` 同值（n 偶数取两中间均值）。"""
    return percentile(values, 50.0)
