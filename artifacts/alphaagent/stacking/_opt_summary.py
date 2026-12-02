# -*- coding: utf-8 -*-
"""汇总 ens9_index_put 的关键档位 + 逐年，供文档用。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.data.panel import load_pred_scores
from core.engine import run_backtest
from ens9_option_protection import BASE, FULL, metrics
from ens9_index_put import protect_index

df = pd.read_parquet("data/stock/ens9_index_put.parquet")
sel = df[(df["mult"] == 1.0) & (df["strike"] == 100) &
         (df["tenor"].isin([3, 6]))].sort_values(["tenor", "iv"])
print("== mult=1.0 平值档全表 ==")
print(sel[["tenor", "iv", "年化", "夏普", "波动", "回撤", "Calmar",
           "最差年", "正年", "总年"]].round(3).to_string(index=False))

panel = cne.load_panel_from_cne(start="2019-10-01", end="2026-11-24",
                                include_fundamentals=True,
                                keep_columns=("close", "amount"))
ef = panel_to_engine_frame(panel, asset_type="stock")
ef["code"] = ef["code"].astype(str).str.extract(r"(\d{6})", expand=False)
ef = ef.dropna(subset=["code"])
del panel
ens = load_pred_scores(channel="ens9")
res = run_backtest(ef, codes=[str(c) for c in ens.columns], factor="pred",
                   ascending=False, start=FULL[0], end=FULL[1],
                   external_scores=ens, position_scale=0.8, **BASE)
nav, bench = res["nav"], res["bench"]

out = {"基线": metrics(nav)}
for tag, tenor, ivm in (("3M平值 iv1.10", 3, 1.10), ("6M平值 iv1.10", 6, 1.10),
                        ("3M平值 iv1.25", 3, 1.25), ("6M平值 iv1.25", 6, 1.25)):
    out[tag] = metrics(protect_index(nav, bench, 1.00, ivm, 1.0, tenor))

yrs = sorted(set().union(*[set(v["逐年"].index) for v in out.values()]))
print("\n== 逐年（%）==")
print("  %-14s" % "配置" + "".join("%8d" % y for y in yrs) + "  最差年")
for k, v in out.items():
    print("  %-14s" % k + "".join("%8.2f" % (v["逐年"].get(y, np.nan) * 100)
                                  for y in yrs) + "  %7.2f%%" % v["最差年"])

print("\n== 汇总（含打新+现金端 +2.4pp）==")
print("  %-14s %9s %9s %8s %8s %8s" % ("配置", "年化", "+2.4后", "回撤", "Calmar", "正年"))
for k, v in out.items():
    print("  %-14s %8.2f%% %8.2f%% %7.2f%% %8.3f %4d/%d"
          % (k, v["年化"], v["年化"] + 2.4, v["回撤"],
             (v["年化"] + 2.4) / abs(v["回撤"]), v["正年"], v["总年"]))
