# -*- coding: utf-8 -*-
"""诊断：为什么期权保护没咬到最大回撤。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
from alphaagent.data.adapters import cnequity as cne
from alphaagent.factor.mining.delivery.engine_gate import panel_to_engine_frame
from core.data.panel import load_pred_scores
from core.engine import run_backtest
sys.path.insert(0, str(Path(__file__).parent))
from ens9_option_protection import BASE, FULL, metrics, protect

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
nav = res["nav"]
dd = nav / nav.cummax() - 1
trough = dd.idxmin()
peak = nav.loc[:trough].idxmax()
print("baseline DD %.2f%%  peak %s (%.4f)  trough %s (%.4f)  span %d 日"
      % (dd.min() * 100, peak.date(), nav.loc[peak], trough.date(),
         nav.loc[trough], (trough - peak).days))

for tenor, k in ((12, 1.00), (1, 1.00), (1, 0.90)):
    p = protect(nav, k, 1.10, None, tenor)
    pdd = p / p.cummax() - 1
    print("\ntenor=%dM put%.0f%%  保护后 DD %.2f%% @ %s"
          % (tenor, k * 100, pdd.min() * 100, pdd.idxmin().date()))
    sl = pd.DataFrame({"base": nav, "prot": p}).loc["2024-01-25":"2024-02-20"]
    print(sl.round(4).to_string())

# 逐年：保护前后
y0 = nav.groupby(nav.index.year).apply(lambda s: s.iloc[-1] / s.iloc[0] - 1)
y1 = protect(nav, 1.00, 1.10, None, 12)
y1 = y1.groupby(y1.index.year).apply(lambda s: s.iloc[-1] / s.iloc[0] - 1)
print("\n逐年  基线 / 12M平值put")
for k in y0.index:
    print("  %d  %7.2f%%  %7.2f%%" % (k, y0[k] * 100, y1[k] * 100))
