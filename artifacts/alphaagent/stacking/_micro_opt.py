# -*- coding: utf-8 -*-
"""微测 protect()：合成净值，不加载面板。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import pandas as pd
import importlib.util as u

spec = u.spec_from_file_location(
    "opt", Path(__file__).parent / "ens9_option_protection.py")
# 只取函数，不跑 main
src = (Path(__file__).parent / "ens9_option_protection.py").read_text(encoding="utf-8")
src = src.split("def main()")[0]
ns = {"__file__": str(Path(__file__).parent / "ens9_option_protection.py")}
exec(compile(src, "opt", "exec"), ns)
protect, metrics = ns["protect"], ns["metrics"]

idx = pd.bdate_range("2024-01-02", "2024-12-31")
# 构造：前 6 个月平盘，7 月暴跌 40%，之后走平
nav = pd.Series(1.0, index=idx)
crash = (idx >= "2024-07-01") & (idx <= "2024-07-31")
nav[crash] = np.linspace(1.0, 0.60, crash.sum())
nav[nav.index > "2024-07-31"] = 0.60
nav = nav * (1 + np.linspace(0, 0.05, len(nav)))

print("原始:", {k: round(v, 3) for k, v in metrics(nav).items()
                if k in ("年化", "回撤", "波动")})
for tenor in (1, 3, 12):
    for k in (1.00, 0.90):
        p = protect(nav, k, 1.10, None, tenor)
        m = metrics(p)
        print("tenor=%2dM put%3.0f  DD %7.2f%%  年化 %7.2f%%  末值 %.4f (原 %.4f)"
              % (tenor, k * 100, m["回撤"], m["年化"], p.iloc[-1], nav.iloc[-1]))
