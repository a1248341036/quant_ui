"""Round 5j: 可转债打新（信用申购）本地实测 —— 第三个从未计入任何回测的收益项.

与股票打新的关键区别：**不需要底仓市值**（顶格申购，中签才缴款），
所以它加在 5 万账户上时不吃仓位、不吃回撤。

E[收益/只] = 顶格手数 x 中签率(fraction) x 1000元/手 x 首日涨幅
顶格手数 = 申购上限(万元) x 10000 / 1000

数据:
  akshare bond_zh_cov()           -> 申购日期 / 申购上限 / 中签率 / 上市时间 / 发行规模
  data/cb/cb_daily.parquet        -> 逐日收盘，取该债首个交易日收盘 = 首日收盘（面值 100）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "data" / "stock" / "_r5j_cb.txt"
LINES: list[str] = []


def out(s: str = "") -> None:
    print(s)
    LINES.append(s)


def pct(x: float, nd: int = 2) -> str:
    return f"{x:+.{nd}f}%"


# ---------------------------------------------------------------- 数据
import akshare as ak

cov = ak.bond_zh_cov()
cov = cov.rename(
    columns={
        "债券代码": "code",
        "债券简称": "name",
        "申购日期": "apply_date",
        "申购上限": "cap_wan",
        "中签率": "lwr",
        "上市时间": "list_date",
        "发行规模": "scale_yi",
        "债券评级": "rating",
    }
)
cov["code"] = cov["code"].astype(str).str.zfill(6)
cov["apply_date"] = pd.to_datetime(cov["apply_date"], errors="coerce")
cov["list_date"] = pd.to_datetime(cov["list_date"], errors="coerce")
for c in ("cap_wan", "lwr", "scale_yi"):
    cov[c] = pd.to_numeric(cov[c], errors="coerce")

# 中签率口径核对：0.002351 -> 若按 % 读 = 0.002351%，fraction 2.351e-5
cov["lwr_frac"] = cov["lwr"] / 100.0

daily = pd.read_parquet(ROOT / "data" / "cb" / "cb_daily.parquet")
daily["code"] = daily["code"].astype(str).str.zfill(6)
daily = daily.sort_values(["code", "date"])
first = daily.groupby("code", as_index=False).first()[["code", "date", "close"]]
first = first.rename(columns={"date": "first_date", "close": "first_close"})

df = cov.merge(first, on="code", how="left")
df = df.dropna(subset=["apply_date", "first_date"])
df = df[(df["apply_date"] >= "2022-01-01") & (df["apply_date"] <= "2026-11-30")]

out("=" * 88)
out("§A 样本与口径核对")
out("=" * 88)
out(f"bond_zh_cov 全量           : {len(cov)} 只")
out(f"有申购日期+首日收盘         : {len(df)} 只  "
    f"({df['apply_date'].min():%Y-%m-%d} ~ {df['apply_date'].max():%Y-%m-%d})")
out(f"发行规模中位 (亿元)         : {df['scale_yi'].median():.2f}")
out(f"申购上限 取值分布           : {sorted(df['cap_wan'].dropna().unique().tolist())[:8]}")
out(f"中签率 中位 (原始列)        : {df['lwr'].median():.6f}  "
    f"min {df['lwr'].min():.6f} / max {df['lwr'].max():.6f}")

# 单位核对：顶格手数 x fraction 必须远小于 1 手，否则口径读错
df["cap_hands"] = df["cap_wan"] * 10.0  # 万元 -> 手 (1 手 = 1000 元)
df["exp_hands"] = df["cap_hands"] * df["lwr_frac"]
out(f"顶格手数 中位               : {df['cap_hands'].median():.0f} 手 (= "
    f"{df['cap_hands'].median() * 1000 / 1e4:.0f} 万元)")
out(f"期望中签手数 中位           : {df['exp_hands'].median():.4f} 手  "
    f"-> 中签概率约 {df['exp_hands'].median() * 100:.2f}%")
out(f"若把中签率当 fraction 读     : 期望中签 {df['cap_hands'].median() * df['lwr'].median():.1f} 手 "
    f"-> 每只必中 {df['cap_hands'].median() * df['lwr'].median():.0f} 手，明显荒谬 => 列单位是 %")
out()

# ---------------------------------------------------------------- 首日涨幅
df["first_ret"] = df["first_close"] / 100.0 - 1.0
df = df[df["first_ret"].abs() < 3.0]  # 剔除脏点

out("=" * 88)
out("§B 首日表现（上市首日收盘 vs 面值 100）")
out("=" * 88)
out(f"{'年份':<6}{'只数':>6}{'首日涨幅中位':>14}{'均值':>10}{'破发率':>10}{'涨幅>20%占比':>14}")
for y, g in df.groupby(df["apply_date"].dt.year):
    out(f"{y:<6}{len(g):>6}{pct(g['first_ret'].median() * 100):>14}"
        f"{pct(g['first_ret'].mean() * 100):>10}"
        f"{(g['first_ret'] < 0).mean() * 100:>9.1f}%"
        f"{(g['first_ret'] > 0.20).mean() * 100:>13.1f}%")
out(f"{'全样本':<6}{len(df):>6}{pct(df['first_ret'].median() * 100):>14}"
    f"{pct(df['first_ret'].mean() * 100):>10}"
    f"{(df['first_ret'] < 0).mean() * 100:>9.1f}%"
    f"{(df['first_ret'] > 0.20).mean() * 100:>13.1f}%")
out()

# ---------------------------------------------------------------- 期望收益
df["exp_pnl"] = df["exp_hands"] * 1000.0 * df["first_ret"]  # 元/只

out("=" * 88)
out("§C 逐只期望收益汇总（顶格申购，5 万账户）")
out("=" * 88)
CAP = 50_000.0
tot_years = (df["apply_date"].max() - df["apply_date"].min()).days / 365.25
out(f"{'年份':<6}{'只数':>6}{'期望收益(元)':>14}{'占5万(pp/yr)':>15}")
yr_rows = []
for y, g in df.groupby(df["apply_date"].dt.year):
    s = g["exp_pnl"].sum()
    yr_rows.append((y, len(g), s, s / CAP * 100))
    out(f"{y:<6}{len(g):>6}{s:>14.0f}{s / CAP * 100:>14.2f}")
tot = df["exp_pnl"].sum()
out(f"{'合计':<6}{len(df):>6}{tot:>14.0f}{tot / CAP / tot_years * 100:>14.2f}  "
    f"(年化，{tot_years:.2f} 年)")
out()
out(f"逐年 pp/yr 中位            : {np.median([r[3] for r in yr_rows]):.2f}")
out(f"逐年 pp/yr 最差年           : {min(r[3] for r in yr_rows):+.2f}  "
    f"({min(yr_rows, key=lambda r: r[3])[0]})")
out(f"逐年 pp/yr 最好年           : {max(r[3] for r in yr_rows):+.2f}  "
    f"({max(yr_rows, key=lambda r: r[3])[0]})")
out()

out("=" * 88)
out("§D 敏感性：中签率整体 x0.5 / x1 / x1.5 / x2（应对口径不确定性）")
out("=" * 88)
base_ann = tot / CAP / tot_years * 100
for k in (0.5, 1.0, 1.5, 2.0):
    out(f"  x{k:<4} -> {base_ann * k:+.2f} pp/yr   "
        f"(逐年最差年 {min(r[3] for r in yr_rows) * k:+.2f})")
out()

out("=" * 88)
out("§E 叠加到 ens9 的四个仓位档（打新在分子，不碰分母）")
out("=" * 88)
stock_ipo = {"s1.0": 2.34, "s0.8": 2.00, "s0.6": 2.00, "s0.4": 2.00}
base = {"s1.0": 47.35, "s0.8": 38.86, "s0.6": 27.01, "s0.4": 16.83}
dd = {"s1.0": -38.62, "s0.8": -37.26, "s0.6": -28.90, "s0.4": -19.56}
cash = {"s1.0": 0.0, "s0.8": 0.29, "s0.6": 0.44, "s0.4": 0.58}
out(f"{'配置':<8}{'基线年化':>10}{'打新(股)':>10}{'打新(转债)':>12}{'现金端':>9}"
    f"{'新年化':>10}{'回撤':>10}{'Calmar':>9}")
for k in ("s1.0", "s0.8", "s0.6", "s0.4"):
    new = base[k] + stock_ipo[k] + base_ann + cash[k]
    out(f"{k:<8}{base[k]:>9.2f}%{stock_ipo[k]:>9.2f}{base_ann:>+12.2f}{cash[k]:>+9.2f}"
        f"{new:>9.2f}%{dd[k]:>9.2f}%{new / abs(dd[k]):>9.3f}")
out()
out("=" * 88)
out("§F 制度与执行边界")
out("=" * 88)
out("1. 转债申购**不需要底仓市值**（信用申购，中签才缴款）=> 与股票打新可叠加，不吃仓位。")
out(f"2. 中签占用资金极小：期望 {df['exp_hands'].median():.2f} 手 x 1000 元 = "
    f"{df['exp_hands'].median() * 1000:.0f} 元，对 5 万账户无实质影响。")
out("3. **权限**：2022-06-18 起转债**新开通**需 20 交易日日均 >=10 万 + 24 个月经验；")
out("   老账户（此前已开通）不受影响 => 与第 19 条同一道制度门槛，5 万**新**账户执行不了。")
out("4. 首日收盘卖出假设；未计中签后 T+2 缴款的机会成本（金额过小可忽略）。")

OUT.write_text("\n".join(LINES) + "\n", encoding="utf-8")
print(f"\nwritten -> {OUT}")
