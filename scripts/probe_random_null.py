"""随机选股零分布：这条 ML 名单到底比「同池随机抓 top_n 只」好多少。

动机
----
「效果太差」历史上一直是拿**单条读数**跟零比。但单条读数没有分辨力
（DU：窗口内 SE(超额年化) 中位 50.7pp），真正该问的是：
**在同一股票池、同一执行口径、同一窗口下，按 ML score 取前 N 名，
跟随机取 N 名有区别吗？**

这是成熟框架的标配对照（qlib 的 benchmark、bt 的随机组合基线、因子研究里的
permutation test），而本项目此前只在**因子层**做过置换（DT），
没在**组合层**做过——组合层才是唯一有裁决力的层级（DQ/DT/DS 的结论）。

两种零分布，回答两个不同的问题
------------------------------
- `--mode fixed`（默认，**信号零分布**）：每只标的一次性抽一个随机分，整个窗口
  不变，只保留原始 NaN 掩码（⇒ 可交易集合与真实臂逐日完全相同）。
  问的是「这条排序有没有信息」。它的换手天然极低（随机排序不换名字），
  所以真实臂若仍领先，结论是**保守**的。
- `--mode day`（**成本零分布**）：逐日重抽随机分 ⇒ 名单每天整体换血。
  示例：arm default / 2024H2 实测换手 0.692/日（真实 0.173）、
  超额年化 −31.5%（真实 −10.3%）。**这个数字量的是「全换手的代价」，
  不能用来说「信号无效」。** 报零分布时**必须同时报换手**，否则读的是成本。

用法
----
  $env:PYTHONPATH='D:\\Quant\\quant_ui'
  .venv\\Scripts\\python.exe scripts\\probe_random_null.py \
      --scores artifacts\\alphaagent\\stacking\\ab_freq_A_daily\\scores.parquet \
      --n 40 --seed 20261206

  # 只量成本代价：
  ... --mode day --n 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_gate_matrix as g  # noqa: E402

METRICS = ("超额年化", "超额夏普", "年化收益", "夏普")
ALL_CSV = Path("artifacts/_tmp/probe_random_null_rows.csv")


def randomize_scores(scores: pd.DataFrame, rng: np.random.Generator,
                     mode: str = "fixed") -> pd.DataFrame:
    """打乱 score 与标的的对应关系，保留原始 NaN 掩码。"""
    nan_mask = ~np.isfinite(scores.to_numpy(dtype=float))
    if mode == "fixed":
        base = rng.random(len(scores.columns))
        arr = np.tile(base, (len(scores), 1))
    elif mode == "day":
        arr = rng.random(scores.shape)
    else:
        raise SystemExit(f"未知 mode: {mode}（可选 fixed / day）")
    arr = np.where(nan_mask, np.nan, arr)
    # 连续随机数并列概率为 0，不需要去重；直接当分数用
    return pd.DataFrame(arr, index=scores.index, columns=scores.columns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--arm", default="default")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--mode", default="fixed", choices=["fixed", "day"])
    args = ap.parse_args()

    print("读 panel …", flush=True)
    frame = g.load_engine_frame()
    base_scores = g.load_scores(Path(args.scores))
    base_scores, _ = g.align_codes(base_scores, frame)
    cfg = {**g.BASE, **g.ARMS[args.arm]}

    print(f"真实 score 臂 {args.arm} …", flush=True)
    real = g.run_arm(frame, base_scores, cfg)
    real_row = {k: real["metrics"].get(k) for k in METRICS}
    real_extra = {"名数": real["avg_num_hold"], "拒单": real["n_rejections"],
                  "换手": real["turnover"]}
    print("真实：" + "  ".join(
        f"{k}={v:+.2%}" if "年化" in k else f"{k}={v:+.3f}"
        for k, v in real_row.items() if v is not None), flush=True)

    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        perm = randomize_scores(base_scores, rng, mode=args.mode)
        res = g.run_arm(frame, perm, cfg)
        rec = {k: res["metrics"].get(k) for k in METRICS}
        rec["名数"] = res["avg_num_hold"]
        rec["换手"] = res["turnover"]
        rec["拒单"] = res["n_rejections"]
        rows.append(rec)
        if (i + 1) % 10 == 0:
            print(f"  …{i+1}/{args.n}", flush=True)

    null = pd.DataFrame(rows)
    print(f"\n| 口径 | 真实 | 零均值 | 零SD | 零p5 | 零p95 | 分位 | 单侧p |")
    print("|---|---|---|---|---|---|---|---|")
    for k in METRICS:
        col = null[k].dropna()
        rv = real_row.get(k)
        if col.empty or rv is None or not np.isfinite(rv):
            continue
        pctile = float((col < rv).mean())
        p = float((col >= rv).mean())
        print("| " + " | ".join([
            k, f"{rv:+.4f}", f"{col.mean():+.4f}", f"{col.std(ddof=1):.4f}",
            f"{col.quantile(0.05):+.4f}", f"{col.quantile(0.95):+.4f}",
            f"{pctile*100:.0f}%", f"{p:.4f}",
        ]) + " |")

    print(f"\n名数：真实 {real_extra['名数']:.2f}  零均值 {null['名数'].mean():.2f}"
          f"（±{null['名数'].std(ddof=1):.2f}）")
    print(f"换手：真实 {real_extra['换手']:.3f}  零均值 {null['换手'].mean():.3f}"
          f"（±{null['换手'].std(ddof=1):.3f}）"
          "   ← 换手不同量级时，读到的主要是成本差异")
    print(f"试次 N={args.n}  seed={args.seed}  臂={args.arm}  mode={args.mode}")

    try:
        ALL_CSV.parent.mkdir(parents=True, exist_ok=True)
        null.assign(arm=args.arm, mode=args.mode, seed=args.seed).to_csv(
            ALL_CSV, index=False, encoding="utf-8")
        print(f"逐次明细 → {ALL_CSV}")
    except OSError as exc:      # 落盘失败不影响判读
        print(f"（明细未落盘：{exc}）")

    print("\n读法：p 大 ⇒ 这条名单与「同池随机 top_n 只」不可区分，此时任何参数调优都是噪声；"
          "p 小才有资格谈执行/成本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
