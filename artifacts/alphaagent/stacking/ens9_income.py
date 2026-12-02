# -*- coding: utf-8 -*-
"""三项「仓位外收益项」的唯一口径实现 —— 供前沿/回测脚本 import，禁止再各写一份。

历史错误（第 5m 轮审计，2026-12-03）：
  * 5i 用固定 `shares_per_ipo`（2500/5000 股）当额度，把「每股各 5 万市值 = 10 万账户」
    的数标成「5 万本金」⇒ 全板块 +13.28pp 实际是 10 万账户值。
  * 5k 前沿把打新当**与仓位解耦的绝对 pp** 加到每一档 ⇒ 低仓位档高估。
  * 5k 前沿把转债打新 +1.56pp 加进 62 万级组合 ⇒ 高估 12 倍（它是绝对金额 780 元/年）。

正确规则：
  打新额度 = floor(该市场前 20 日日均持仓市值 / 1万) × 1000 股（沪）
             floor(.../5000) × 500 股（深），并按该新股「网上申购上限」截断。
  ⇒ 打新 pp **随 position_scale 阶梯线性缩放**，且**随资产规模递减**（申购上限稀释）：
    全板块峰值在 10 万资产（5.02pp），62 万只剩 1.89pp，200 万 0.93pp。
  转债打新 = 信用申购、顶格额度与市值无关 ⇒ 绝对金额约 780 元/年，
    换算 pp = 780 / 资产（5 万 ⇒ 1.56pp，62 万 ⇒ 0.13pp）。
  现金 = 1.449%/年 × (1−scale)（511880 实测）。
  股息 = 0.29%/年 × scale（第 5l 轮实测 ens9 top10 真实股息率）。

权限门槛（2022-06 后新账户）：创业板需 10 万资产 + 24 月经验；科创板/全板块需 50 万；
  转债打新需 10 万 + 24 月。**5 万新账户只能做主板打新。**
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "data" / "stock" / "_r5m_ipo_sample.parquet"

LO = pd.Timestamp("2022-09-19")
HI = pd.Timestamp("2026-11-24")
YEARS = (HI - LO).days / 365.25

CASH_YR = 0.01449
DIV_YR = 0.0029
CB_IPO_YUAN = 780.0

BOARDS = {
    "main": ["主板(0门槛)"],
    "b10w": ["主板(0门槛)", "创业板(10万)"],
    "ball": ["主板(0门槛)", "创业板(10万)", "科创板(50万)"],
}

_m: pd.DataFrame | None = None


def _sample() -> pd.DataFrame:
    global _m
    if _m is None:
        _m = pd.read_parquet(SAMPLE)
        _m["px"] = _m["px"].astype(float)
        _m["c1"] = _m["c1"].astype(float)
    return _m


def ipo_pp(cap: float, scale: float, boards: str = "main", sh_frac: float = 0.5) -> float:
    """打新 pp/年（对总资产）。boards ∈ {main, b10w, ball}。"""
    m = _sample()
    mv = cap * scale
    quota = {"SH": np.floor(mv * sh_frac / 1e4) * 1000,
             "SZ": np.floor(mv * (1 - sh_frac) / 5e3) * 500}
    sub = m[m["board"].isin(BOARDS[boards])]
    q = np.minimum(sub["side"].map(quota).values, sub["cap_wan"].values * 1e4)
    gain = q * (sub["rate"].values / 100.0) * (sub["c1"].values - sub["px"].values)
    return float(gain.sum()) / YEARS / cap * 100


def cb_pp(cap: float) -> float:
    """转债打新 pp/年（绝对金额换算）。"""
    return CB_IPO_YUAN / cap * 100


def cash_pp(scale: float) -> float:
    return max(0.0, 1.0 - scale) * CASH_YR * 100


def div_pp(scale: float) -> float:
    return scale * DIV_YR * 100


def income_pp(cap: float, scale: float, boards: str = "main",
              with_cb: bool = True, with_cash: bool = True,
              with_div: bool = True) -> dict:
    """四项收入明细（pp/年）。with_cb=False 表示无转债打新权限。"""
    out = dict(ipo=ipo_pp(cap, scale, boards),
               cb=cb_pp(cap) if with_cb else 0.0,
               cash=cash_pp(scale) if with_cash else 0.0,
               div=div_pp(scale) if with_div else 0.0)
    out["total"] = sum(out.values())
    return out
