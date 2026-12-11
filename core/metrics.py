from __future__ import annotations

import numpy as np
import pandas as pd

# 一年按几个交易日折算 —— **全仓唯一真源**（缺陷 NR / §70.257）。
# A 股实际交易日 ≈ 244（节假日 + 两会/年末休市），历史一致采用 244；
# 252 是欧美口径。混用会让「同一段日收益序列」的年化出来两个数：
# 指数差 252/244 = 1.0328（+70% 的半年窗年化差约 9.9pp）、波动/夏普差 √1.0328 = 1.0163。
# 引用方：`compute_metrics` 缺省值、`core/cost_report.py::TRADING_DAYS_PER_YEAR`（同值）、
# 引擎融券日费率分摊、前端 `static/src/utils/format.js::TRADING_DAYS_PER_YEAR`。
TRADING_DAYS_PER_YEAR = 244


def compute_metrics(nav: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> dict:
    """净值序列 → 主报表指标。

    缺陷 NT（§70.259）：`胜率` 的**母体**此前是 `(rets > 0).mean()` —— 收益恰为
    `0.0` 的平盘日与亏损同形，都进分母、都判「没赢」。而 0 收益在这套引擎里是
    **真实可发生的状态**（清仓 `position_scale=0`、整天没成交、全停牌、免调带
    不调仓且价格不动），不是「没测到」。后果：一段全程持币的窗口净值恒定 ⇒
    `胜率 = 0.0`，印出来就是「每一场都输」；可裁决日数其实是 0。
    修后与 `core/walkforward.py::_outcome_counts`（缺陷 NQ / §70.256）同一语义：
    `胜率 = 赢 / (赢 + 亏)`，平盘单独计数、不进分母；无可裁决日 ⇒ `NaN`
    （「没测到」不是「0% 胜率」）。`裁决日数` / `平盘日数` 随行下发，
    满足纪律 317（每个统计量都要能回答「在几个样本上算的」）。
    """
    nav = nav.dropna()
    if len(nav) < 2:
        return {"总收益": np.nan, "年化收益": np.nan, "年化波动": np.nan,
                "夏普": np.nan, "最大回撤": np.nan, "卡玛": np.nan,
                "胜率": np.nan, "裁决日数": 0, "平盘日数": 0}

    rets = nav.pct_change().dropna()
    total = nav.iloc[-1] / nav.iloc[0] - 1
    n = len(rets)
    ann = (1 + total) ** (periods_per_year / n) - 1 if total > -1 else -1.0
    vol = rets.std(ddof=1) * np.sqrt(periods_per_year)
    # 算术年化夏普（行业惯例，与旧 backtest_5w 口径一致）
    sharpe = (rets.mean() * periods_per_year) / vol if vol and not np.isnan(vol) else np.nan

    running_max = nav.cummax()
    drawdown = nav / running_max - 1
    max_dd = float(drawdown.min())
    calmar = ann / abs(max_dd) if max_dd < 0 else np.nan

    win_n = int((rets > 0).sum())
    loss_n = int((rets < 0).sum())
    flat_n = int(n - win_n - loss_n)          # 收益恰为 0.0 的平盘日
    decisive = win_n + loss_n                 # 可裁决日 = 赢 + 亏
    win = (win_n / decisive) if decisive else np.nan
    return {
        "总收益": float(total),
        "年化收益": float(ann),
        "年化波动": float(vol),
        "夏普": float(sharpe),
        "最大回撤": float(max_dd),
        "卡玛": float(calmar),
        "胜率": float(win),
        "裁决日数": decisive,
        "平盘日数": flat_n,
    }


def compute_excess_metrics(nav: pd.Series, bench: pd.Series) -> dict:
    """Compute active performance from aligned strategy and benchmark NAVs."""
    aligned = pd.concat([nav.rename("nav"), bench.rename("bench")], axis=1).dropna()
    if len(aligned) < 2:
        return {"超额年化": np.nan, "超额夏普": np.nan}

    active_nav = aligned["nav"] / aligned["bench"]
    active_metrics = compute_metrics(active_nav)
    return {
        "超额年化": active_metrics["年化收益"],
        "超额夏普": active_metrics["夏普"],
    }


def drawdown_series(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1


def compute_excess_profile(nav: pd.Series, bench: pd.Series) -> dict:
    """Window-robust active-performance descriptors (docs §40/§41).

    `超额年化` / `超额夏普` 在短窗口上不可用：
    - 超额年化按 (1+total)**(244/n) 放大，183 天指数 2.00、92 天 3.94，
      所以 6 个月窗口上「累计 −9%」会被报成 −17%。
    - 超额夏普不被放大，但 Lo(2002) SE ≈ sqrt((1+SR²/2)/T)，183 天纯噪声
      SE=1.41，是门槛 0.5 的 2.8 倍；实测 85 个 run 的通过率与纯噪声二项检验
      p=0.38，分不开。

    本函数给**不做年化**的描述量，让同一条净值在任何窗口长度上都可比：

    - `累计超额`：active_nav 首末比 − 1，与窗口长度无关地可比
    - `超额最大回撤`：active_nav 的最大回撤（相对基准的失血幅度）
    - `月度超额胜率`：按月重采样 active_nav，赢月 / (赢月 + 亏月)
      —— 与 `胜率` 同一语义（缺陷 NT）：恰为 0 的月份是平盘，单独计数、不进分母
    - `月度超额均值/中位`：单月超额分布的中心
    - `超额最差月`：最差单月
    - `覆盖月数`：参与统计的月份数，低于 12 时胜率本身也不稳

    全部是描述，不含门槛判据——调用方自己决定怎么用。
    """
    out: dict[str, float | int | None] = {
        "累计超额": None,
        "超额最大回撤": None,
        "月度超额胜率": None,
        "月度超额均值": None,
        "月度超额中位": None,
        "超额最差月": None,
        "覆盖月数": 0,
        "月度平盘数": 0,
    }
    aligned = pd.concat([nav.rename("nav"), bench.rename("bench")], axis=1).dropna()
    if len(aligned) < 2:
        return out

    active = aligned["nav"] / aligned["bench"]
    total = float(active.iloc[-1] / active.iloc[0] - 1)
    out["累计超额"] = total
    out["超额最大回撤"] = float(drawdown_series(active).min())

    # 月度重采样：只在有 DatetimeIndex 时做，否则跳过（不猜）。
    if isinstance(active.index, pd.DatetimeIndex):
        try:
            monthly = active.resample("ME").last().pct_change().dropna()
        except (TypeError, ValueError):
            monthly = pd.Series(dtype=float)
        if len(monthly):
            # 缺陷 NT（§70.259）：平盘月（超额恰为 0）既不是赢也不是输。
            m_win = int((monthly > 0).sum())
            m_loss = int((monthly < 0).sum())
            m_flat = int(len(monthly) - m_win - m_loss)
            out["月度超额胜率"] = (m_win / (m_win + m_loss)) if (m_win + m_loss) else None
            out["月度平盘数"] = m_flat
            out["月度超额均值"] = float(monthly.mean())
            out["月度超额中位"] = float(monthly.median())
            out["超额最差月"] = float(monthly.min())
            out["覆盖月数"] = int(len(monthly))
    return out


# ============================================================
# 聚宽回测详情面板同口径指标
# 口径经聚宽官方导出样本反推校验(年化因子 250, 无风险利率 4%,
# 几何超额, 日胜率=策略日收益>基准日收益, 索提诺 MAR=日无风险利率 ddof=0,
# 超额夏普=(超额年化-4%)/算术日超额TE年化), 见 scripts/jq_repro/_calib_jq_metrics*.py
# ============================================================
_JQ_RF = 0.04
_JQ_ANN = 250


def _jq_ann(total: float, n: int) -> float:
    return (1 + total) ** (_JQ_ANN / n) - 1 if n else np.nan


def _jq_max_dd(curve: pd.Series):
    """返回 (最大回撤, 峰值日, 谷底日)。"""
    running = curve.cummax()
    dd = curve / running - 1
    trough = dd.idxmin()
    peak = curve.loc[:trough].idxmax()
    return float(dd.min()), peak, trough


def _jq_round_trips(fills: list[dict]) -> list[float]:
    """逐笔成交 -> FIFO 回合盈亏(含费, 面板价空间)。"""

    def _fee(entry: dict) -> float:
        return float(entry.get("fee") or 0.0)

    lots: dict[str, list[list[float]]] = {}   # code -> [[shares, cost/股], ...]
    pnl: list[float] = []
    for f in fills or []:
        code = str(f.get("code"))
        side = str(f.get("side"))
        px = float(f.get("price") or 0.0)
        sh = float(f.get("shares") or 0.0)
        if sh <= 0 or px <= 0:
            continue
        if side == "buy":
            fee = _fee(f)
            lots.setdefault(code, []).append([sh, px + fee / sh])
        else:
            queue = lots.get(code) or []
            sell_fee = _fee(f)
            remaining = sh
            gain = 0.0
            while remaining > 1e-9 and queue:
                q = queue[0]
                take = min(q[0], remaining)
                gain += take * (px - sell_fee / sh - q[1])
                q[0] -= take
                remaining -= take
                if q[0] <= 1e-9:
                    queue.pop(0)
            pnl.append(gain)
    return pnl


def compute_jq_panel(nav: pd.Series, bench: pd.Series | None,
                     fills: list[dict] | None = None) -> dict:
    """聚宽回测详情面板同口径指标(中文名, 与聚宽逐项对齐)。

    契约(与聚宽基点语义一致, 已用聚宽官方导出双样本逐位校验):
    - nav: 策略净值, 长度 n, 首点 = 1+首日收益(基点=初始资金, 窗口前);
      索引为交易日
    - bench: 基准净值, 与 nav 同长同索引, 值 = 指数收盘/回测前收盘
      (基点 = 窗口首日**之前**的收盘, 故首点 = 1+首日基准涨跌, 一般 != 1)
    - fills: 引擎逐笔成交(code/side/shares/price/fee), 回合盈亏统计
    """
    nav = nav.dropna()
    n = len(nav)
    if n < 2:
        return {"策略收益": np.nan}
    # 基点 = 窗口前(1.0): 策略收益 = nav[-1] - 1;
    # 日收益 = 逐日 pct_change, 首日 = nav[0] - 1(相对初始资金)
    total_s = float(nav.iloc[-1] - 1.0)
    rets = nav.pct_change()
    rets.iloc[0] = float(nav.iloc[0] - 1.0)
    rets = rets.dropna()
    ann_s = _jq_ann(total_s, n)
    vol_s = float(rets.std(ddof=1) * np.sqrt(_JQ_ANN))

    mdd, peak, trough = _jq_max_dd(nav)

    out: dict = {}
    out["策略收益"] = total_s
    out["策略年化收益"] = ann_s
    out["基准收益"] = np.nan
    out["超额收益"] = np.nan
    out["阿尔法"] = np.nan
    out["贝塔"] = np.nan
    out["夏普比率"] = (ann_s - _JQ_RF) / vol_s if vol_s else np.nan
    out["索提诺比率"] = np.nan
    out["胜率"] = np.nan
    out["盈亏比"] = np.nan
    out["盈利次数"] = np.nan
    out["亏损次数"] = np.nan
    out["最大回撤"] = mdd
    out["最大回撤区间"] = f"{pd.Timestamp(peak).date()}~{pd.Timestamp(trough).date()}"
    out["策略波动率"] = vol_s
    out["基准波动率"] = np.nan
    out["日胜率"] = np.nan
    out["信息比率"] = np.nan
    out["日均超额收益"] = np.nan
    out["超额收益最大回撤"] = np.nan
    out["超额收益夏普比率"] = np.nan

    if bench is not None and len(bench) > 1:
        aligned = pd.concat([nav.rename("s"), bench.rename("b")],
                            axis=1).dropna()
        if len(aligned) > 2:
            b = aligned["b"]
            # 基准基点 = 窗口前(1.0): 收益 = b[-1] - 1; 日收益首日 = b[0]-1
            total_b = float(b.iloc[-1] - 1.0)
            rb = b.pct_change()
            rb.iloc[0] = float(b.iloc[0] - 1.0)
            rs = aligned["s"].pct_change()
            rs.iloc[0] = float(aligned["s"].iloc[0] - 1.0)
            rb = rb.dropna()
            rs = rs.dropna()
            nb = len(rb)
            ann_b = _jq_ann(total_b, nb)
            vol_b = float(rb.std(ddof=1) * np.sqrt(_JQ_ANN))
            beta = float(rs.cov(rb) / rb.var(ddof=1)) if rb.var(ddof=1) else np.nan
            alpha = ann_s - (_JQ_RF + beta * (ann_b - _JQ_RF))
            excess = (1 + total_s) / (1 + total_b) - 1
            ex_ann = (1 + excess) ** (_JQ_ANN / nb) - 1
            te = float((rs - rb).std(ddof=1) * np.sqrt(_JQ_ANN))
            ratio = aligned["s"] / aligned["b"]
            mdd_x, _, _ = _jq_max_dd(ratio)
            out["基准收益"] = total_b
            out["超额收益"] = excess
            out["阿尔法"] = alpha
            out["贝塔"] = beta
            out["基准波动率"] = vol_b
            out["日均超额收益"] = excess / nb
            out["超额收益最大回撤"] = mdd_x
            out["超额收益夏普比率"] = ((ex_ann - _JQ_RF) / te) if te else np.nan
            out["信息比率"] = ((ann_s - ann_b) / te) if te else np.nan
            out["日胜率"] = float((rs > rb).mean())

    dn = rets[rets < _JQ_RF / _JQ_ANN]
    if len(dn) > 1:
        dn_vol = float(dn.std(ddof=0) * np.sqrt(_JQ_ANN))
        out["索提诺比率"] = (ann_s - _JQ_RF) / dn_vol if dn_vol else np.nan

    if fills:
        pnl = _jq_round_trips(fills)
        wins = [x for x in pnl if x > 0]
        losses = [x for x in pnl if x <= 0]
        out["盈利次数"] = len(wins)
        out["亏损次数"] = len(losses)
        out["胜率"] = (len(wins) / len(pnl)) if pnl else np.nan
        avg_w = float(np.mean(wins)) if wins else 0.0
        avg_l = abs(float(np.mean(losses))) if losses else np.nan
        out["盈亏比"] = (avg_w / avg_l) if avg_l else np.nan
    return out
