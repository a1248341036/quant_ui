# -*- coding: utf-8 -*-
"""验证 `nav_days` / `t_stat` / `t_max` 真的落进 `gate.metrics`（跨路径一致性）。

为什么需要这个脚本
    `engine_gate.py` 把这三个量写进 `gate.metrics`，`tests/test_engine_gate_ruler.py`
    的 4 个单测也全过 —— 但单测只能证明「函数返回了它们」，证明不了两件事：
      ① 序列化之后还在（有没有被下游 payload 裁掉）；
      ② 落盘的 `nav_days` 与用 `ann`/`tot` 反解出来的值一致（同源不同公式）。
    ② 是唯一跨两条代码路径的检查：落盘走 `_nav_days = max(len(nav) - 1, 0)`，
    反解走 `n = 244·ln(1+tot)/ln(1+ann)`。两者差应在 ±1 交易日内。

    docs §66.9.1 的结论就是本脚本跑出来的。以后改 `engine_gate` 的 metrics payload
    或 `_nav_days` 计算，跑一遍这个脚本即可复验，不必等到下一批真实 run。

做法
    1. parquet 直读面板缓存（`scripts/engine_gate_full_pool._load_panel`），
       **不经过** `load_panel_from_cne`，不会触发 panel 重建；
    2. 默认取候选池里 expr 最短的因子（列依赖最小，载入最快），可用 `--factor` 指定；
    3. 跑一次 `run_engine_gate`，检查三个键、`abs(t)<=t_max`、JSON 往返、反解一致性。

用法
    .venv\\Scripts\\python.exe scripts\\verify_engine_gate_metrics.py
    .venv\\Scripts\\python.exe scripts\\verify_engine_gate_metrics.py --factor <名字>

退出码：0 = 全部通过；2 = 有缺失或不一致。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

REGISTRY = (ROOT / "artifacts/alphaagent/factorzoo/candidate_main/"
                   "mining_candidate_registry.json")
KEYS = ("nav_days", "t_stat", "t_max")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", default="", help="因子名；缺省取 expr 最短的那个")
    ap.add_argument("--val-start", default="2023-01-01")
    ap.add_argument("--val-end", default="2024-12-31")
    ap.add_argument("--panel-end", default="2025-12-31",
                    help="面板读取上界（要 >= val_end，留缓冲）")
    args = ap.parse_args()

    import numpy as np

    import engine_gate_full_pool as pool
    from alphaagent.dsl.eval import eval_factor
    from alphaagent.factor.mining.delivery.engine_gate import run_engine_gate
    from alphaagent.factor.mining.research_spec import DEFAULT_RESEARCH_SPEC
    from core.panel_schema import alpha_panel_to_engine_frame

    if not REGISTRY.exists():
        print(f"缺候选池注册表：{REGISTRY}")
        return 2
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    cands = {k: v for k, v in reg.items() if str(v.get("expr") or "").strip()}
    if not cands:
        print("候选池里没有带 expr 的因子")
        return 2

    name = args.factor or min(cands, key=lambda k: len(str(cands[k]["expr"])))
    if name not in cands:
        print(f"池里没有因子 {name}")
        return 2
    entry = cands[name]
    expr = str(entry["expr"]).strip()
    ic = (entry.get("metrics") or {}).get("ic")
    direction = 1 if float(ic or 0.0) >= 0 else -1
    print(f"因子: {name}")
    print(f"expr: {expr}")
    print(f"direction={direction} (ic={ic})")

    need = set(pool.BASE_COLS) | pool._collect_fields({"_": expr})
    print(f"\n[1/4] 载入 panel（{len(need)} 列，parquet 直读）...")
    panel = pool._load_panel(sorted(need), args.panel_end)

    print("[2/4] 求值 + engine_frame ...")
    vals = np.asarray(eval_factor(expr, panel, operator_monitor=False), dtype=np.float64)
    print(f"      factor values: {np.isfinite(vals).sum()} 有效 / {vals.size}")
    eframe = alpha_panel_to_engine_frame(panel, asset_type="stock")

    eg_spec = dict(((DEFAULT_RESEARCH_SPEC.get("delivery_policy") or {})
                    .get("production") or {}).get("engine_gate") or {})
    eg_spec["min_daily_overlap"] = 0.0
    eg_spec.pop("enabled", None)
    print(f"      policy: freq={eg_spec.get('freq')} top_n={eg_spec.get('top_n')} "
          f"pct={eg_spec.get('selection_pct')}")

    print("[3/4] run_engine_gate ...")
    t0 = time.time()
    gate = run_engine_gate(
        panel,
        vals,
        val_start=args.val_start,
        val_end=args.val_end,
        direction=direction,
        policy=eg_spec,
        engine_frame=eframe,
        asset_type="stock",
        ruler_source="engine_preview",
        ruler_extra={"st_mask": True, "materialize": "full"},
    )
    print(f"      {time.time()-t0:.1f}s  passed={gate.get('passed')} "
          f"fail_reasons={gate.get('fail_reasons')}")

    print("[4/4] 校验 ...")
    m = gate.get("metrics") or {}
    print(f"\ngate.metrics 键（{len(m)}）: {sorted(m)}\n")
    ok = True
    for k in KEYS:
        v = m.get(k)
        if v is None:
            ok = False
        print(f"  [{'OK  ' if v is not None else 'MISS'}] {k} = {v!r}")

    # 序列化往返：证明不是只在内存里
    print("\n序列化往返 ...")
    rtm = json.loads(json.dumps({"gate": gate}, ensure_ascii=False,
                                default=str))["gate"]["metrics"]
    for k in KEYS:
        same = rtm.get(k) == m.get(k)
        ok = ok and same
        print(f"  [{'OK  ' if same else 'DIFF'}] {k}: {m.get(k)!r} -> {rtm.get(k)!r}")

    nd = m.get("nav_days")
    t, tm = m.get("t_stat"), m.get("t_max")
    if nd:
        print(f"\nnav_days={nd} ≈ {nd/244.0:.2f} 年（244/年）")
    if t is not None and tm is not None:
        print(f"t_stat={t}  t_max={tm}  比值={abs(t)/tm:.3f}")
        if abs(t) > tm + 1e-9:
            print("  |t| > t_max，与 t_max 上界矛盾")
            ok = False

    # 跨路径一致性：落盘 len(nav)-1 vs 反解 244·ln(1+tot)/ln(1+ann)
    ann, tot = m.get("annual_return"), m.get("total_return")
    print(f"\n跨路径一致性：ann={ann}  tot={tot}")
    if nd and ann is not None and tot is not None and ann > -1 and tot > -1 \
            and math.log1p(ann) != 0:
        rev = 244.0 * math.log1p(tot) / math.log1p(ann)
        gap = rev - nd
        within = abs(gap) <= 1.0
        ok = ok and within
        print(f"  反解 nav_days = {rev:.3f}  落盘 = {nd}  差 = {gap:+.3f}  "
              f"[{'OK ±1 内' if within else 'OUT ±1 外'}]")
    else:
        print("  缺 ann/tot/nav_days 或落在定义域外，跳过")

    ruler = gate.get("ruler") or {}
    print(f"\nruler: source={ruler.get('source')} "
          f"st_mask={ruler.get('st_mask')} materialize={ruler.get('materialize')}")

    print("\n" + ("== 全部通过 ==" if ok else "== 有缺失或不一致 =="))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
