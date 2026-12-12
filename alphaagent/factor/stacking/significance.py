# -*- coding: utf-8 -*-
"""夏普的显著性：PSR / Deflated Sharpe / MinTRL（缺陷 DU 的「多重比较」半边，docs §70.26）。

`resolution.py` 回答「**这一条**读数够不够分辨力」，本模块回答更难的那一半：
**「我看了 N 个 run，最好的那个夏普是不是撞出来的」**。两者缺一不可——

- 单条 z：T 太短时 SE 巨大 ⇒ 84/86 个 run 的 |z|<2（§70.25）；
- 多重比较：跑 86 个组合，即使全是纯噪声，**期望最大值**也有 `σ_SR·E[max]`（N=86 时约 2.0σ），
  所以「最好的 run 夏普 1.88」在零假设下的出现概率并不低。只看最大值 = 系统性高估。

三个量（Bailey & López de Prado, 2012/2014，全部按**每期**夏普定义，本模块内部换算）：

    PSR(SR*)  = Φ( (SR_hat − SR*)·√(n−1) / √(1 − γ3·SR_hat + ((γ4−1)/4)·SR_hat²) )
    E[max SR] ≈ σ_SR·[ (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)) ]        γ = Euler–Mascheroni
    DSR       = PSR(SR* = E[max SR])
    MinTRL    = 1 + [1 − γ3·SR_hat + ((γ4−1)/4)·SR_hat²]·(Φ⁻¹(1−α)/(SR_hat − SR*))²

`SR_hat`、`SR*`、`σ_SR` 全部对**每期**取值；本模块对外统一收**年化**夏普 + 年数，
内部用 `TRADING_DAYS_PER_YEAR` 换算（与 `excess_annual` 的分母同源，缺陷 BB）。

判读（本项目口径）：
- `dsr < DSR_CONFIDENCE` ⇒ **不能声称该策略有正夏普**，哪怕它是最好的那个 run；
- `MinTRL > 可用窗口` ⇒ 现在无论看哪个数都还早（这是比 p 值更硬的「等数据」判据）；
- `n_trials` 必须填**去重后的独立试验数**（`count_effective_trials`）：同一份分数被两个 run
  目录共用、只改了报告层参数的复跑，都不是新试验。`E[max SR]` 随 `N` 单调增 ⇒ 填原始条数会
  **过头惩罚**（把 DSR 压低），填去重数才是这一批假设真正的多重比较代价；两个数必须同屏。

注意本项目已知的两个上界（缺陷 CS/BC/DA/DB）：`t_max = √(2T)`、`t_agg = SR√D/√(1+SR²/2)`
与窗口切法无关 ⇒ **多跑实验不增加统计功效**，只抬高 E[max SR]。这两个事实在本模块里
表现为：`deflated_sharpe(n_trials=86)` 的合格线比 `n_trials=1` 高得多，而可用窗口一天没变。
"""
from __future__ import annotations

import math

#: 判「显著」的置信度（`DSR ≥ 0.95` 等价 α=5%）。改它 = 改口径，须同步 docs 与测试。
DSR_CONFIDENCE = 0.95

#: 一年交易日数（与 `excess_annual` 分母同源）。
TRADING_DAYS_PER_YEAR = 244.0

#: Euler–Mascheroni 常数（Bailey 的 E[max] 近似式里那个 γ）。
EULER_GAMMA = 0.5772156649015329

#: 正态分位数求解的迭代次数上限（二分法，1e-13 精度足够，无需 scipy）。
_PPF_ITERS = 200


def _norm_cdf(x: float) -> float:
    """标准正态 CDF（erf 实现，无第三方依赖）。"""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """标准正态分位数（二分法；p 严格在 (0,1) 内，越界返回 ±inf）。"""
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    lo, hi = -40.0, 40.0
    for _ in range(_PPF_ITERS):
        mid = 0.5 * (lo + hi)
        if _norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def annual_to_periodic(sr_annual: float, periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float:
    """年化夏普 → 每期夏普（夏普随 √时间缩放）。"""
    return float(sr_annual) / math.sqrt(float(periods_per_year))


def probabilistic_sharpe_ratio(
    *,
    sr_annual: float,
    t_years: float,
    sr_benchmark_annual: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float | None:
    """``SR > SR*`` 的概率（1.0 表示几乎确定，0.5 表示与基准不可区分）。

    参数都是**年化**口径；``skew``/``kurt`` 是收益率的样本偏度/峰度（正态 = 0 / 3）。
    退化：``t_years <= 0`` 或分母 ≤0 ⇒ ``None``（不抛异常，交给调用方判读）。
    """
    if t_years is None or t_years <= 0:
        return None
    n = float(t_years) * float(periods_per_year)
    if n <= 1:
        return None
    sr = annual_to_periodic(sr_annual, periods_per_year)
    sr0 = annual_to_periodic(sr_benchmark_annual, periods_per_year)
    var_term = 1.0 - float(skew) * sr + ((float(kurt) - 1.0) / 4.0) * sr * sr
    if var_term <= 0:
        return None
    return _norm_cdf((sr - sr0) * math.sqrt(n - 1.0) / math.sqrt(var_term))


def expected_max_sharpe(*, n_trials: float, sr_std_annual: float,
                        mean_sharpe_annual: float = 0.0,
                        periods_per_year: float = TRADING_DAYS_PER_YEAR) -> float | None:
    """N 个独立试验下**最大年化夏普的期望**（Bailey 近似式）。

        E[max SR] ≈ mean_SR + σ_SR·[ (1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e)) ]

    ``mean_sharpe_annual`` 默认 0（Bailey 原始写法）；`vectorbt` 的实现把试验均值也加进来，
    两者差异 = 这批试验的夏普均值（本项目超额夏普均值 +0.076，可忽略；绝对夏普 +0.67 不可忽略，
    所以调用方要显式选择是否传）。

    ``n_trials <= 1`` ⇒ ``mean``（只有一个试验就没有「挑最好」这件事）；
    ``sr_std_annual`` 传 0 ⇒ 只剩 ``mean``；``n_trials`` 非法 ⇒ ``None``。
    """
    if n_trials is None or n_trials < 1:
        return None
    mean = float(mean_sharpe_annual or 0.0)
    if sr_std_annual is None or sr_std_annual <= 0:
        return mean
    if n_trials == 1:
        return mean
    n = float(n_trials)
    z1 = _norm_ppf(1.0 - 1.0 / n)
    z2 = _norm_ppf(1.0 - 1.0 / (n * math.e))
    return mean + float(sr_std_annual) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def min_track_record_length(
    *,
    sr_annual: float,
    sr_benchmark_annual: float = 0.0,
    confidence: float = DSR_CONFIDENCE,
    skew: float = 0.0,
    kurt: float = 3.0,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> float | None:
    """要让 ``SR > SR*`` 达到 ``confidence`` 所需的**年数**。

    ``sr_annual <= sr_benchmark_annual`` ⇒ ``None``（永远达不到：样本再多也只会更确定「不到」）。
    """
    sr = annual_to_periodic(sr_annual, periods_per_year)
    sr0 = annual_to_periodic(sr_benchmark_annual, periods_per_year)
    gap = sr - sr0
    if gap <= 0:
        return None
    var_term = 1.0 - float(skew) * sr + ((float(kurt) - 1.0) / 4.0) * sr * sr
    if var_term <= 0:
        return None
    z = _norm_ppf(float(confidence))
    n_obs = 1.0 + var_term * (z / gap) ** 2
    return n_obs / float(periods_per_year)


#: 一次试验的收益率序列落成指纹时的数值精度（float64 逐位；改它 = 改「算不算同一个」的口径）。
TRIAL_FP_DIGITS = 12


def _iter_floats(obj, depth: int = 0):
    """把嵌套序列/数组摊平成 float 流（不 import numpy：优先 ``to_numpy()``，退回迭代）。"""
    if depth > 4:
        raise TypeError("nested too deep")
    if obj is None:
        return
    # numpy 标量（np.float64 等）也有 `.ravel()`，会返回 0 维数组 ⇒ 必须先按维度判标量，
    # 否则 ravel→iterable→ravel… 一路递归到深度上限（这是本节第一版实测踩到的坑）。
    if getattr(obj, "ndim", None) == 0:
        yield float(obj)
        return
    # pandas 的 `Series.ravel` 已弃用并会打 FutureWarning ⇒ 先试 `to_numpy()`。
    to_numpy = getattr(obj, "to_numpy", None)
    if callable(to_numpy):
        obj = to_numpy()
    else:
        ravel = getattr(obj, "ravel", None)
        if callable(ravel):
            obj = ravel()
    if getattr(obj, "ndim", None) == 0:
        yield float(obj)
        return
    if isinstance(obj, (str, bytes)):
        raise TypeError("text is not a trial series")
    try:
        it = iter(obj)
    except TypeError:
        yield float(obj)
        return
    for x in it:
        yield from _iter_floats(x, depth + 1)


def trial_fingerprint(values) -> str | None:
    """一次试验（收益率序列 / 分数矩阵）的**稳定指纹**，用来判「跑了几次」与「几个假设」。

    逐位比较：同一份 `scores.parquet` 被两个 run 目录共用 ⇒ 指纹相同 ⇒ 它们不是两次独立试验。
    `NaN` 有位置信息（位置相同才算同一个）；空序列、全非数值、嵌套过深 ⇒ ``None``
    （调用方按「无法判重 = 当作独立」处理，见 `count_effective_trials`）。
    """
    import hashlib
    import struct

    h = hashlib.sha256()
    n = 0
    try:
        for v in _iter_floats(values):
            h.update(struct.pack("<d", v))
            n += 1
    except (TypeError, ValueError):
        return None
    if n == 0:
        return None
    h.update(struct.pack("<q", n))
    return h.hexdigest()[:TRIAL_FP_DIGITS]


def count_effective_trials(fingerprints) -> dict:
    """把「跑了多少次」换成「有多少个**互不相同**的假设」（§70.55 的 `N_eff`）。

    返回 ``{n_raw, n_eff, n_duplicate, n_unfingerprintable, duplicate_groups}``：

    - ``n_raw``：收到的试验条数（含无法判重的那几条）；
    - ``n_eff``：去重后的独立假设数；**无法判重的一律当作独立**（缺证据不等于重复，
      纪律 240 的同一口径：`known` 与 `matched` 分开）；
    - ``n_duplicate``：被折叠掉的条数（``n_raw − n_eff``）；
    - ``duplicate_groups``：重复组的大小（≥2，降序），用来报「最大一组重了几次」。

    只做计数，不做统计——DSR 的 ``n_trials`` 该填 ``n_eff``（见 `deflated_sharpe`）。
    """
    fps = list(fingerprints)
    seen: dict[str, int] = {}
    n_unfingerprintable = 0
    for fp in fps:
        if not fp:
            n_unfingerprintable += 1
            continue
        seen[fp] = seen.get(fp, 0) + 1
    n_eff = len(seen) + n_unfingerprintable
    groups = sorted((c for c in seen.values() if c >= 2), reverse=True)
    return {
        "n_raw": len(fps),
        "n_eff": n_eff,
        "n_duplicate": len(fps) - n_eff,
        "n_unfingerprintable": n_unfingerprintable,
        "duplicate_groups": groups,
    }


def deflated_sharpe(
    *,
    sr_annual: float,
    t_years: float,
    n_trials: float = 1.0,
    n_trials_effective: float | None = None,
    sr_std_annual: float = 0.0,
    mean_sharpe_annual: float = 0.0,
    skew: float = 0.0,
    kurt: float = 3.0,
    confidence: float = DSR_CONFIDENCE,
    periods_per_year: float = TRADING_DAYS_PER_YEAR,
) -> dict:
    """返回 ``{expected_max_sharpe, psr, dsr, judged, min_track_record_years, …}``。

    - ``psr``：对 ``SR*=0`` 的概率（单条读数、无多重比较）；
    - ``dsr``：对 ``SR* = E[max SR]`` 的概率（**这才是「最好的那个 run」该看的数**）；
    - ``judged``：``dsr >= confidence``；
    - ``min_track_record_years``：达到 ``confidence``（对本条 ``SR*=0``）所需年数。

    ``n_trials_effective``（§70.55 的 `N_eff`）**去重后的独立试验数**：给了它、且它确实小于
    ``n_trials`` 时，``dsr``/``expected_max_sharpe`` 按 ``N_eff`` 算（正确口径），同时把
    ``dsr_at_raw_trials``/``expected_max_sharpe_at_raw_trials``/``judged_at_raw_trials``
    一并返回——**「去重前说是多少」必须与新读数同屏**，否则读者无从判断这次改口径是宽松了
    还是严了。``n_trials_effective > n_trials``（独立试验不可能多于总试验）⇒ 视作无证据、
    忽略，``n_trials_effective`` 回填 ``None``。

    ``dsr_correction`` 声明这次到底有没有做校正（**三态**，不可省）：

    - ``applied``：``N>1`` 且 ``sr_std_annual>0`` ⇒ ``dsr`` 是真正的多重比较校正；
    - ``not_applicable_single_trial``：``N<=1`` ⇒ 没有「挑最好」这件事，``dsr == psr`` 是定义；
    - ``unmeasured_sr_std``：``N>1`` 但跨试验夏普离散度没测到（或 <=0）⇒ ``E[max SR]`` 退化成
      ``mean``、``dsr`` 就等于 ``psr``，**此时 ``dsr``/``dsr_at_raw_trials`` 一律 ``None``**，
      不让「未校正的 PSR」挂 DSR 的名字（§70.54 `mean_SR=+0.950` 那种场景最危险）。

    退化：``t_years<=0`` 或分母非正 ⇒ 相关项 ``None``、``judged=False``。
    """
    eff = None
    if n_trials_effective is not None:
        try:
            eff = float(n_trials_effective)
        except (TypeError, ValueError):
            eff = None
        if eff is not None and (not (eff > 0) or (n_trials is not None and eff > float(n_trials))):
            eff = None
    n_used = eff if eff is not None else n_trials
    # DSR 只有在「有跨试验离散度」时才真的做了多重比较校正。
    # `expected_max_sharpe` 在 `sr_std_annual<=0` 时退回 `mean`（Bailey 式分子只剩均值），
    # 于是 `dsr` 的基准 SR* 退化成 `mean`，N>1 时**等于没校正**——修前照样按 DSR 名义
    # 打印/入库，读者会把「未校正的 PSR」当「已校正的 DSR」（这正是 §70.54 里
    # `mean_SR=+0.950` 那种场景：`sr_std` 没测出来时最危险）。故显式分档：
    #   - `n_used<=1`：本来就没有多重比较，`dsr` 与 `psr` 同值是对的；
    #   - `n_used>1` 且 σ_SR 未测/非正：`dsr` 置 None + `dsr_correction` 标注，不猜。
    _multi = n_used is not None and float(n_used) > 1.0
    _std_ok = sr_std_annual is not None and float(sr_std_annual) > 0.0
    if not _multi:
        correction = "not_applicable_single_trial"
    elif _std_ok:
        correction = "applied"
    else:
        correction = "unmeasured_sr_std"
    out: dict = {
        "expected_max_sharpe": expected_max_sharpe(
            n_trials=n_used, sr_std_annual=sr_std_annual,
            mean_sharpe_annual=mean_sharpe_annual, periods_per_year=periods_per_year),
        "psr": None,
        "dsr": None,
        "judged": False,
        "dsr_correction": correction,
        "min_track_record_years": None,
        "n_trials": float(n_trials) if n_trials is not None else None,
        "n_trials_effective": eff,
    }
    if eff is not None:
        out["expected_max_sharpe_at_raw_trials"] = expected_max_sharpe(
            n_trials=n_trials, sr_std_annual=sr_std_annual,
            mean_sharpe_annual=mean_sharpe_annual, periods_per_year=periods_per_year)
    emax = out["expected_max_sharpe"] or 0.0
    out["psr"] = probabilistic_sharpe_ratio(
        sr_annual=sr_annual, t_years=t_years, sr_benchmark_annual=0.0,
        skew=skew, kurt=kurt, periods_per_year=periods_per_year)
    out["dsr"] = (None if correction == "unmeasured_sr_std" else
                  probabilistic_sharpe_ratio(
                      sr_annual=sr_annual, t_years=t_years, sr_benchmark_annual=emax,
                      skew=skew, kurt=kurt, periods_per_year=periods_per_year))
    out["judged"] = out["dsr"] is not None and out["dsr"] >= float(confidence)
    if eff is not None:
        # 同一条纪律套在「去重前的 N」上：σ_SR 未测时它同样只是 PSR，不能挂 DSR 的名。
        out["dsr_at_raw_trials"] = (
            None if correction == "unmeasured_sr_std" else
            probabilistic_sharpe_ratio(
                sr_annual=sr_annual, t_years=t_years,
                sr_benchmark_annual=out["expected_max_sharpe_at_raw_trials"] or 0.0,
                skew=skew, kurt=kurt, periods_per_year=periods_per_year))
        out["judged_at_raw_trials"] = (
            out["dsr_at_raw_trials"] is not None
            and out["dsr_at_raw_trials"] >= float(confidence))
    out["min_track_record_years"] = min_track_record_length(
        sr_annual=sr_annual, sr_benchmark_annual=0.0, confidence=confidence,
        skew=skew, kurt=kurt, periods_per_year=periods_per_year)
    return out


def format_line(result: dict, *, label: str = "夏普显著性") -> str:
    """一行可读结论（报告里直接打印，禁止只给概率不给结论）。"""
    def _p(v: float | None) -> str:
        return "  -  " if v is None else f"{v:.3f}"

    emax = result.get("expected_max_sharpe")
    emax_txt = "  -  " if emax is None else f"{emax:.3f}"
    correction = result.get("dsr_correction")
    if correction == "unmeasured_sr_std":
        # σ_SR 没测到 ⇒ E[max SR] 退化成常数、DSR 等于 PSR ⇒ 不发布该数，也不给判决。
        _n = result.get("n_trials_effective") or result.get("n_trials")
        _n_txt = "?" if _n is None else f"{float(_n):.0f}"
        verdict = (f"未做多重比较校正（σ_SR 未测到，N={_n_txt}）"
                   f"⇒ 只能看 PSR，不得引用 DSR")
    elif result.get("judged"):
        verdict = "可判读"
    else:
        verdict = "不显著（不得据此声称有正夏普）"
    mtrl = result.get("min_track_record_years")
    mtrl_txt = "不可达" if mtrl is None else f"{mtrl:.2f}y"
    n_eff = result.get("n_trials_effective")
    n_raw = result.get("n_trials")
    dedup_txt = ""
    if n_eff is not None and n_raw is not None:
        dedup_txt = (f"  N_eff={float(n_eff):.0f}/{float(n_raw):.0f}"
                     f"  DSR(按 N={float(n_raw):.0f})={_p(result.get('dsr_at_raw_trials'))}")
        if result.get("judged") != result.get("judged_at_raw_trials"):
            verdict += "（去重前/后的结论不同，差异全部来自 N_eff）"
    return (f"{label}：E[max SR]={emax_txt}  PSR={_p(result.get('psr'))}  "
            f"DSR={_p(result.get('dsr'))}  MinTRL={mtrl_txt}{dedup_txt}  ⇒ {verdict}")
