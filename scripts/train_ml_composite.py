"""ML 组合因子训练：AlphaAgent 因子池 → walk-forward Ridge/LightGBM → 组合分数。

时间隔离契约（防幸存者偏差传导）：
- ``mining_end``（默认 = 所选因子库里最晚的 created_at）之前的窗口只用于
  衰减对照表，绝不进入训练；
- walk-forward 每折 train 与 OOS 之间留 purge gap；
- engine_gate 在 OOS 段（首折 OOS 起）裁决，非训练段。

产出：
- artifacts/alphaagent/stacking/<run_id>/model.joblib（特征清单+表达式+参数）
- artifacts/alphaagent/stacking/<run_id>/report.json（逐折指标/衰减表/gate 结论）
- data/stock/pred_demo.parquet（date,code,score 长表 → 回测/前端 pred 因子通道）

用法：
  python scripts/train_ml_composite.py --model both --train-months 12 --step-months 6
  python scripts/train_ml_composite.py --scheme hrp --no-gate --no-write-pred  # 简单加权：不拟合模型
  python scripts/train_ml_composite.py --label-days 5 --sample-step-days 5    # 调仓节拍对齐采样（截面日粒度=调仓频率）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Windows 中文控制台默认 GBK 编码，numpy 负号格式化成 \u2212（MINUS SIGN）会
# 触发 UnicodeEncodeError 中断整条管线（2026-09-12 Phase 0 实跑命中）。显式
# 用 UTF-8 + 兜底替换，保证 report 打印在任何 locale 都不崩。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):  # 非交互 stdout（重定向对象无 reconfigure）时忽略
    pass

from alphaagent.data.adapters.cnequity import load_panel_from_cne  # noqa: E402
from alphaagent.factor.cache import FactorValueCache  # noqa: E402
from alphaagent.factor.stacking import (  # noqa: E402
    CONTRIB_REL_MIN_BASE_IC,
    EMBARGO_DAYS_DEFAULT,
    OVERLAP_WEIGHT_MODES,
    READABLE_CROSS_SECTION,
    build_stacking_dataset,
    collect_factor_entries,
    daily_spearman_ic,
    daily_spearman_ic_with_width,
    decay_table,
    fit_predict_walkforward,
    ic_significance,
    overlap_sample_weights,
    sample_weight_summary,
    walk_forward_splits,
)
from alphaagent.factor.stacking.serve import (  # noqa: E402
    fit_served_model,
    save_served_model,
    wma_smooth_scores,
)
from alphaagent.factor.stacking import resolution as _resolution  # noqa: E402
from alphaagent.factor.stacking import significance as _significance  # noqa: E402
from alphaagent.factor.mining.research_spec import default_research_spec  # noqa: E402
from alphaagent.factor.stacking.dataset import (  # noqa: E402
    TARGET_TRANSFORMS,
    _to_utc_naive,
    forward_return_label,
)
from alphaagent.factor.stacking.model import LGBM_OBJECTIVES  # noqa: E402
from core import boards as boards_mod  # noqa: E402
from core import trading_config  # noqa: E402

SCHEME_LABELS = {
    "ml": "ML 学习加权（Ridge+LGBM）",
    "equal": "等权 1/N",
    "icir": "ICIR 加权",
    "hrp": "HRP 加权",
}


def _emit_event(out_dir: Path, event: str, **payload: Any) -> None:
    """标准化 ML 事件推流与落盘：打印 [ML_EVENT] 供实时 tail，同时双写 events.jsonl。"""
    data = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        **payload,
    }
    line = f"[ML_EVENT] {json.dumps(data, ensure_ascii=False, default=str)}"
    print(line, flush=True)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--modes", nargs="+", default=["technical", "fundamental"],
                    choices=["technical", "fundamental"], help="纳入哪些因子库模式")
    ap.add_argument("--no-candidate", action="store_true", help="只用正式库因子")
    ap.add_argument("--include-ml-increment", action="store_true",
                    help="把 ML 增量库（factorzoo/ml_increment_main，ML permutation 筛选入库）"
                         "的因子加入训练特征。这些因子不走盲测交付链，入库标准就是对 "
                         "lgbm OOS IC 的边际贡献")
    ap.add_argument("--label-days", type=int, default=5, help="前向收益持有天数（对齐调仓频率）")
    ap.add_argument("--target-transform", default="raw", choices=list(TARGET_TRANSFORMS),
                    help="训练目标逐日截面变换（默认 raw=旧口径原始裸收益，OOS 评估始终用原始 label）")
    ap.add_argument("--lgbm-objective", default="regression", choices=list(LGBM_OBJECTIVES),
                    help="LightGBM 目标函数（默认 regression=MSE 旧口径；huber/lambdarank 需显式开启）")
    ap.add_argument("--exclude-groups", default="",
                    help="仅 --split-models 生效：剔除的频段组，逗号分隔（如 20d）。"
                         "用于收缩 IC/IR 显著拖累的组（实验依据见 "
                         "docs/ic_breadth_improvement_report_20261128.md）；空=不剔除（默认）")
    ap.add_argument("--sample-step-days", type=int, default=0,
                    help="调仓节拍对齐采样：每 N 个交易日取一个截面日做训练样本。"
                         "0/1 = 日频全量（默认，旧行为）；建议与 --label-days 对齐"
                         "（如 --label-days 5 --sample-step-days 5），让训练样本粒度与调仓节拍"
                         "一致——慢频因子不必每日重复、截面信息不稀释，同时训练规模压缩到 1/N。")
    ap.add_argument("--sample-weights", default="none", choices=list(OVERLAP_WEIGHT_MODES),
                    help="训练样本权重口径（docs §70.240，P0-4）。none = 等权（默认，旧行为，"
                         "与历史 run 逐位相同）；uniqueness = 按前向标签窗口重叠程度 1/并发数 "
                         "降权并均值归一（mlfinlab uniqueness 简化版）。只影响训练权重，"
                         "OOS 评估/IC/门禁不动。")
    ap.add_argument("--sensitivity-top-n", default="",
                    help="超参敏感性表的 top_n 取值（逗号分隔，如 5,10,20；docs §70.241 / P0-5）。"
                         "给值 = 在门禁之后用同一份分数、同一窗口、同一执行口径逐臂再跑一次引擎，"
                         "产出「参数 × 读数」表并与 PBO 共用同一个 (T,M) 矩阵（缺省空 = 不跑）。"
                         "每条臂都是一次完整回测，臂数乘小时数决定耗时。")
    ap.add_argument("--sensitivity-bands", default="",
                    help="超参敏感性表的 no_trade_band 取值（逗号分隔，如 0.20,0.25）；"
                         "与 --sensitivity-top-n 取笛卡尔积。两者都给才跑多维网格。")
    ap.add_argument("--model", default="both", choices=["ridge", "lgbm", "both"],
                    help="仅 --scheme ml 生效：拟合的 ML 模型")
    ap.add_argument("--n-seeds", type=int, default=5,
                    help="LGBM 多 seed bagging 数量（>1 时 lgbm 训练 N 个不同种子取预测均值，"
                         "降抽样方差；ridge 不受影响）。默认 5 = 2026-11-28 A/B 实测定稿"
                         "（docs/bagging_multiseed_report_20261128.md：OOS 2025+ 月频 top10 5万"
                         "超额夏普 0.640→0.736，tuning OOS IC +0.0019）；1=旧行为单 seed。"
                         "评估折与 served model 固化同参数，保证口径一致")
    ap.add_argument("--split-models", action="store_true",
                    help="分频多模型融合（方案 B 派二，见 artifacts/alphaagent/mine_campaigns/"
                         "20261029_night/mixed_freq_ml_research_20261030.md）：按因子 label 周期"
                         "分组（1d/5d/20d…），每组独立建模（组内 label=组周期），预测分数在"
                         "组合层融合。默认关闭=旧行为（全因子拉平统一日频面板 + 统一 label 混训），"
                         "便于对照实验")
    ap.add_argument("--blend-weight", default="icir", choices=["equal", "icir"],
                    help="仅 --split-models 生效：频段融合权重方案。equal=等权 1/N；"
                         "icir=按各组历史 OOS 滚动 ICIR 加权（首折回退等权，时序诚实；"
                         "慢周期组重叠标签 ICIR 偏高是已知偏置，report.per_frequency 输出各组 ICIR 供判读）")
    ap.add_argument("--scheme", default="ml", choices=["ml", "equal", "icir", "hrp"],
                    help="组合方法：ml=学习加权（Ridge/LGBM，默认）；equal=等权 1/N；"
                         "icir=ICIR 加权；hrp=HRP 加权。后三者不拟合任何模型，"
                         "符号/权重只由各折 train 段按规则滚动估计，其余链路"
                         "（OOS 报告/smooth/decay/gate/pred）与 ML 模式一致")
    ap.add_argument("--mining-end", default="auto", help="时间隔离边界（YYYY-MM-DD 或 auto=因子库最晚 created_at）")
    ap.add_argument("--end", default=None, help="数据截止日（默认取数据源最新交易日）")
    ap.add_argument("--decay-months", type=int, default=12, help="衰减对照表的 mining 窗口长度")
    # 默认 18 → 12（2026-12-06，docs §50，缺陷 BZ）。改的是口径，理由如下：
    #
    # holdout 口径可用 OOS = end(2026-09-30) − mining_end(2024-12-31) = 638 天。
    # --train-months 直接决定剩多少天做 OOS，进而决定折数与年化放大倍数：
    #   train_months  训练日历天  剩OOS  完整折  总折  年化指数
    #        18          550       88     0      1     4.14
    #        12          366      272     1      2     1.34
    #         9          275      363     1      2     1.00
    #         6          184      454     2      3     0.81
    #
    # 18 个月只剩 88 天，连一个完整 6 个月折都不到，只能出**截断折**：实测
    # 325 条 fold 级 OOS IC 里，folds=1 的 8 条中位 **−0.0310**（仅 1/8 为正），
    # 而 folds>=2 的 317 条中位 **+0.0683**（84/86 为正）。同一个指标在 1 折上
    # 是负的——那不是策略失效，是 88 天（≈59 交易日）的 IC 估计标准误约
    # 1/sqrt(59) ≈ 0.13，比 IC 本身大一个量级。
    #
    # 选 12 不选 9/6：12 个月出 2 折且训练有 366 天（245 交易日）样本；9 个月
    # 只有 275 天训练样本，6 个月 184 天更薄。12 是「2 折 + 训练样本够」的平衡点。
    # 年化指数从 4.14 降到 1.34，也把短窗口放大效应砍掉三分之二。
    ap.add_argument("--train-months", type=int, default=12)
    ap.add_argument(
        "--min-oos-months", type=int, default=12,
        help="OOS 覆盖窗口的告警下限（月，默认 12）。只告警不改折生成：低于此值时打印"
             "放大倍数与成因（docs §40.9/§40.10，缺陷 AY；§50 订正——本参数**不决定"
             "折数**，折数只由 --train-months / --step-months 决定）。按 holdout 口径"
             "可用 OOS = end − mining_end = 638 天，--train-months 18 吃掉 550 天只剩"
             "88 天，连一个完整折都不到，输出 1 个截断折且 excess_annual 年化指数 4.14；"
             "12 个月剩 272 天 ⇒ 2 折、指数 1.34。默认已由 18 改为 12（docs §50.3）",
    )
    ap.add_argument("--step-months", type=int, default=6, help="OOS 折长")
    ap.add_argument("--purge-days", type=int, default=5, help="train/OOS 之间 purge gap 交易日数")
    ap.add_argument(
        "--embargo-days", type=int, default=EMBARGO_DAYS_DEFAULT,
        help="train 尾部 embargo 交易日数（§70.238，缺省 "
             f"{EMBARGO_DAYS_DEFAULT}=关闭）。与 --purge-days 语义不同：purge 剔「标签窗口跨"
             "边界」的样本，embargo 剔「长窗口特征仍受测试段影响」的样本（60 日均量/20 日波动）。"
             "实际间隔 = max(purge, embargo)；调大 ⇒ 折间与历史 run 不可同表",
    )
    ap.add_argument("--warmup-days", type=int, default=250, help="panel 起点提前量（因子窗口预热）")
    ap.add_argument("--max-corr", type=float, default=0.6, help="跨库因子冗余剔除阈值（默认 0.6，与候选池去重口径一致；相关 0.8 的 20 个因子 ≈ 2-3 个独立信号，放进来只会稀释权重、放大过拟合面）")
    ap.add_argument("--size-neutral/--no-size-neutral", dest="size_neutral", default=True)
    ap.add_argument("--no-gate", action="store_true", help="跳过 engine_gate 回测裁决")
    ap.add_argument(
        "--gate-selection-pct", type=float, default=trading_config.ML_GATE_SELECTION_PCT,
        help="engine_gate 组合选股宽度（动态百分比口径）。默认取 trading_config.ML_GATE_SELECTION_PCT"
             f"（{trading_config.ML_GATE_SELECTION_PCT}，≈15 只）——Phase 2 实证的 gateway 全绿宽度，"
             "而非全局回测 SELECTION_PCT（0.004，excess_sharpe 差 0.02）或单因子门禁 "
             f"GATE_SELECTION_PCT（{trading_config.GATE_SELECTION_PCT}，≈5 只）。"
             "Phase 1 可交易性改造：基线死穴（3.4 只持仓/62%%换手/60 次现金不足拒单）"
             "正是错误复用单因子极窄选股造成。阈值本身不受影响。")
    ap.add_argument(
        "--gate-top-n", type=int, default=None,
        help="engine_gate 改用固定 Top-N 选股（selection_mode=top_n）；缺省保持动态百分比"
             "（top_pct，用 --gate-selection-pct）。传此参数后 --gate-selection-pct 失效。")
    ap.add_argument(
        "--gate-freq", default=None, choices=("daily", "weekly", "monthly"),
        help="engine_gate 的调仓频率覆盖（缺陷 DV，docs §70.25）。**缺省保持 research spec 的口径**"
             "——注意 `default_research_spec(modes[0])` 里 technical 的 engine_gate.freq 是 daily，"
             "会静默覆盖 trading_config.GATE_FREQ（weekly），所以不给这个参数时跑的其实是日频。"
             "日频实测：年成本中位 10.2%%、超额中位 −17.4%%；周频 4.9%% / +12.3%%。"
             "同 run 内 5d 标签的多空日均价差是 1d 的 2.65 倍 ⇒ 日频是「用 2 倍成本摘最短命那一阶」。"
             "**注意频率效应在存量语料里与窗口长度共线，改它前先跑受控 A/B。**")
    ap.add_argument(
        "--dsr-trials", type=int, default=None,
        help="多重比较校正（缺陷 DW，docs §70.26）：这批实验一共跑过多少个 run。"
             "给了它才算 Deflated Sharpe（E[max SR] / PSR / DSR / MinTRL）并落 "
             "report['judgement_significance']，缺省不算、也不参与 passed。"
             "为什么需要：86 个历史 run 的 σ_SR=0.825 时 E[max SR]=2.120，"
             "而实测最好只有 2.264 ⇒ 校正后 DSR=0.529（86 个里 0 个过 0.95）。")
    ap.add_argument(
        "--dsr-trials-n-eff", type=float, default=None,
        help="上述试验里**互不相同的假设**有多少个（去重后的独立试验数，docs §70.55 的 N_eff，"
             "§70.237 落码）。同一份 scores 被两个 run 目录复用、只改报告层参数的复跑都不是新试验。"
             "给了它且小于 --dsr-trials 时，DSR 按 N_eff 算（正确口径），同时把「按原始 N 算」的"
             "DSR 一并落盘同屏显示——E[max SR] 随 N 单调增，填原始条数会过头惩罚。"
             "用 alphaagent.factor.stacking.significance.count_effective_trials(fingerprints) 得这个数。")
    ap.add_argument(
        "--dsr-sr-std", type=float, default=None,
        help="上述试验年化夏普的标准差（Bailey 框架的 σ_SR，年化口径）。"
             "86 个历史 run 的实测值：超额夏普 0.8251、绝对夏普 1.0339。"
             "**不给它就不出 DSR**：σ_SR<=0 时 E[max SR] 退化成常数、DSR 数值上等于 PSR，"
             "修前会把这个未校正的 PSR 按 DSR 名义打印/落盘（审计 §2）。现在 "
             "`dsr_correction='unmeasured_sr_std'`、`dsr=None`，只报 PSR 并明说未做校正。")
    ap.add_argument(
        "--dsr-mean-sharpe", type=float, default=None,
        help="上述试验年化夏普的均值（vectorbt 的 approx_exp_max_sharpe 会把均值加进 E[max]）。"
             "86 个历史 run：超额 0.0757、绝对 0.6706。缺省 0（Bailey 原始写法）。")
    ap.add_argument(
        "--gate-amount-q", type=float, default=None,
        help="engine_gate 的 am20 流动性分位下限（0~1）。缺省不改引擎默认（不做覆盖）。"
             "实测：ML 组合 alpha 集中在低流动性尾部（top10 的 am20 中位约 0.12~0.45 亿），"
             "而全市场 20%% 分位阈值约 0.5 亿，默认 amount_q=0.2 会把整条 alpha 尾部过滤掉，"
             "导致回测只能买到名次 12~98 的次优票。传 0 放开下限（容量受日成交额约束）。")
    ap.add_argument(
        "--gate-max-swaps", type=int, default=None,
        help="engine_gate 的硬换手上限：每次调仓最多换入 N 只新标的（0=不限）。"
             "缺省保持配置中心默认 trading_config.GATE_MAX_SWAPS（=0，与历史 run 一致）。"
             "为什么需要（docs §70.32 / 缺陷 DZ）：成本是目前唯一**符号已知**的损失项——"
             "默认口径单边换手 46 倍/年、费用 8.36%%/年、拖累超额 −3.44pp；同窗口网格里 "
             "max_swaps=1 把年化成本压到 0.81%%（10 倍）而毛超额没有可测损失。"
             "**改默认 = 改口径**：先用这个开关跑受控 A/B（只动这一个变量），"
             "看 excess_annual / excess_sharpe / 分辨率 z 三项，再谈是否改默认。")
    ap.add_argument(
        "--gate-keep-st", action="store_true",
        help="engine_gate 保留 ST 在可选股票池内（回到 2026-12-06 之前的门禁口径）。"
             "缺省 **剔除 ST**（trading_config.BACKTEST_EXCLUDE_ST=True）——理由不是"
             "「ST 更差」，而是口径必须同源：实盘推分 scripts/predict_ml_composite.py 默认把"
             "ST 的 (date,code) 分数置 NaN（_apply_st_mask，--keep-st 才关），实盘名单永远"
             "买不到 ST；而本脚本喂给引擎的是模型**原始分**（ruler_extra st_mask=False），"
             "修前门禁因此可以、而且确实在买 ST。同分数四窗 A/B（只改这一项）：组合超额"
             "−29.19 / −12.22 / −18.13 / −13.86 pp，4/4 同号为负，最长 3.07 年窗 HAC t=−2.49"
             "（docs §70.109 / 缺陷 GG）。")
    ap.add_argument(
        "--gate-board", default=None,
        choices=sorted(boards_mod.BOARD_SETS),
        help="engine_gate 的可买板块集合（core.boards.BOARD_SETS 的组合名）："
             "main=沪深主板 / main_chinext=加创业板 / all=全板池。"
             "缺省保持配置中心默认 trading_config.GATE_BOARD（='main'）。"
             "为什么需要（docs §70.131 / 缺陷 HD）：门禁此前零过滤，把分数里的所有板块喂给引擎；"
             "而每周名单（stacking_ops_service 只出主板）、推分（push_pred_scores --board main）、"
             "回测页（exclude_kechuang=True）全是主板口径 ⇒ 门禁读数的主语不是实盘能买的组合。"
             "同分数四窗实测：门禁前 10 名里 40~60%% 非主板，换主板池后超额 4/4 窗同向差 4.17~5.53pp"
             "（HAC t +0.22~+0.72，量级判不动）。传 all 可逐位复现 2026-12-09 之前的读数。")
    ap.add_argument(
        "--exec-params", default=None,
        help="执行参数锁定文件（select_ml_exec_params.py 在 train/val 段产出 exec_params.json）。"
             "指定后盲测终局 gate 用它锁定的 selection_pct/freq，盲测结果不回调参数。")
    ap.add_argument(
        "--gate-capital", type=float, default=None,
        help="engine_gate 门禁资金，显式覆盖。默认固定散户口径 GATE_CAPITAL=10 万"
             f"（{trading_config.GATE_CAPITAL:,.0f}）——盲测隔离纪律：不按宽度联动放大，"
             "执行参数在 train/val 段选定，而非改资金。")
    # 修前有 --exec-selection（help 写着「已废弃」）但全脚本零引用 ⇒ 传了既不生效也不报错
    # （缺陷 FI，docs §70.87）。已删除：现在传它会直接 unrecognized arguments。
    ap.add_argument("--write-pred", action="store_true",
                    help="显式写全局 pred 通道（默认仅 blind_test 终审写；tuning 研发态不写，"
                         "避免研发分数覆盖通道上可用的盲测推盘分数）")
    ap.add_argument("--no-write-pred", action="store_true",
                    help="强制不写 pred 通道（最高优先级，覆盖默认与 --write-pred）")
    ap.add_argument("--subset-curve", action="store_true",
                    help="贡献排序累积子集曲线：按置换贡献降序取 Top-k 逐级重训（成本 ≈ 2n 次拟合），"
                         "输出'子集规模 vs OOS IC'曲线，定位边际收益归零的最优规模")
    ap.add_argument("--score-smooth", type=int, default=0,
                    help="组合分数尾随线性 WMA 平滑窗（按股票、按交易日）。0=自动取 label_days。"
                         "组合分数此前是全链路唯一未平滑的分数——挖掘侧单因子靠 WMA 把日换手压半才过 gate"
                         "（ovdiv：WMA20 后 1.07→0.50）；1=关闭平滑")
    ap.add_argument("--include-factors", nargs="*", default=None,
                    help="因子白名单（按 factor_name 精确匹配）：只训练名单内的因子；缺省=全部")
    ap.add_argument("--recommend-k", type=int, default=0,
                    help=">0 时进入 mRMR 推荐模式：构建数据集后按 '强+互补' 输出 Top-k 推荐清单"
                         "（不训练模型），写 recommend.json 并退出。因子值已进磁盘缓存，随后的完整训练可复用")
    ap.add_argument("--screen", action="store_true",
                    help="训练前先跑 Null Importance 预筛选（Stage 0 辨真伪）：打乱标签 N 次训练 RF，"
                         "剔除真实重要性不超过噪声本底的假因子后再继续训练。"
                         "筛选窗口=[panel 起点, mining_end)，验证段/盲测段绝不参与")
    ap.add_argument("--screen-only", action="store_true",
                    help="只跑 Null Importance 筛选并写 screening.json 后退出（不训练）——"
                         "先看筛选报告再决定是否训练；因子值已进磁盘缓存，随后训练秒级复用")
    ap.add_argument("--screening-report", default=None,
                    help="读取已有 screening.json 的 passed 名单过滤因子（与 --include-factors 叠加取交集）。"
                         "典型用法：先 --screen-only 出报告，确认后传本参数复用（缓存命中，秒级）")
    ap.add_argument("--veto-val-pool", default=None,
                    help="DT 否决过滤（docs §70.24）：传 engine_gate_full_pool 产出的 **val** 池 JSON，"
                         "按 val 侧分位数剔掉底部因子。依据：择优方向无样本外依据、否决方向有"
                         "（底 20%% OOS −6.80%% vs 全池 +7.30%%，p=0.0005）。缺省不启用")
    ap.add_argument("--veto-quantile", type=float, default=None,
                    help="DT 否决剔除比例（默认取 stacking.veto.VETO_KEEP_QUANTILE=0.20）。"
                         "必须用分位数、不用绝对阈值——绝对阈值跨窗没有稳定分位含义（§70.14）")
    ap.add_argument("--veto-freq", default=None, choices=["weekly", "monthly", "all"],
                    help="DT 否决作用的频率层（默认 weekly：月频底部在数据里并不坏，剔它是白丢，§70.24 七）")
    ap.add_argument("--null-runs", type=int, default=None,
                    help="Null Importance 打乱标签重跑次数（默认取模块常量 80，最小 5；"
                         "调小提速但 75 分位数抖动、临界因子判定不稳）")
    ap.add_argument("--min-score", type=float, default=None,
                    help="筛选通过线 score=log(actual/(1+null_75分位))（默认取模块常量 0.0；"
                         "调大更严、真实 IC 低但非零的因子可能被误杀，调负放宽为只剔完全无信号因子）")
    ap.add_argument("--multi-path-shifts", default="",
                    help="多路径对照：逗号分隔的折边界平移月数（如 0,2,4 → 额外 2、4 两条路径）。"
                         "每条平移独立重训一遍同模型，输出 OOS IC/ICIR/Sharpe/回撤 的路径分布——"
                         "单条切法上的表现可能只是那条边界的运气。成本 ≈ 额外路径数 × 一次完整拟合")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认 artifacts/alphaagent/stacking/<时间戳>）；后端托管时传确定性路径")
    ap.add_argument("--isolation", default="strict", choices=["strict", "holdout"],
                    help="strict：walk-forward 仅用挖掘期后干净段（fold 少但指标可信）；"
                         "holdout：全历史训练、挖掘期后干净段整体作留出测试（推荐）")
    ap.add_argument("--eval-mode", default="tuning", choices=["tuning", "blind_test", "production"],
                    help="评估模式：tuning=研发验证模式（默认，右端严格物理截断至 val_end 2024-12-31，2025+盲测段完全不加载）；"
                         "blind_test=终审盲测模式（仅用于定稿后一次性离线评估，严禁开启 --llm-assist）；"
                         "production=生产训练模式（右端不截断、全量历史，产出 served_model.joblib 供每日推理，"
                         "不产评估结论、不写 pred 通道）")
    ap.add_argument("--pred-out", default=None, help="pred 分数输出路径（默认 data/stock/pred_demo.parquet）")
    ap.add_argument("--llm-assist", action="store_true",
                    help="LLM 辅助：A) 枚举后语义研判推荐因子子集（白名单，不给权重）；"
                         "C) 训练后生成组合说明书写入 report.llm_summary。"
                         "未提供 --guidance 时按候选池指纹锁定复用，池不变不重调 LLM；"
                         "显式提供 --guidance 时开启动态探索模式（每次重新研判并落盘）；"
                         "失败自动回退全量因子，绝不阻断训练（默认关闭）")
    ap.add_argument("--guidance", default=None,
                    help="用户探索引导指令（一句话），如：'不要用均线因子，侧重筹码分布与资金流异常'。"
                         "显式传入将绕过全局指纹锁，触发动态探索与全新组合搭配。")
    ap.add_argument("--auto-ingest", default="gate_pass", choices=["gate_pass", "always", "none"],
                    help="组合因子库自动沉淀模式：gate_pass=仅通过 engine_gate 时自动入库（默认，保持高纯度）；"
                         "always=成功生成有效组合即入库；none=不自动入库。")
    return ap.parse_args()


def _parse_csv(text, cast) -> list:
    """把 `--sensitivity-*` 的逗号/分号分隔串解析成「去重 + 保序」列表。"""
    out: list = []
    for part in re.split(r"[,;]", str(text or "")):
        part = part.strip()
        if not part:
            continue
        val = cast(part)
        if val not in out:
            out.append(val)
    return out


# 运行身份参数随 report 一起落盘（§70.264 / 缺陷 NY，2026-12-12）
# 修前 report.json 里**一个入参都不记**：101 份实测 0 份带 args，10 个身份键
# （modes/model/isolation/train_months/step_months/purge_days/warmup_days/decay_months/
# max_corr/n_seeds）在落盘读数里恒缺 ⇒ 「一键复现」只能靠外部 params.json 反推，而 142 个
# run 目录里只有 15 个有那类文件。`model_card.json` 不能当替代（26 份里 5 份的
# `source_run` 与目录名不一致——A/B 臂目录装的是别次 run 的模型）⇒ 参数必须自己记。
_REPORT_ARGS_SKIP = frozenset({
    "include_factors",   # 名单已由 report["include_factors"]/["feature_names"] 记录，避免体积翻倍
})


def _report_args(args: argparse.Namespace) -> dict:
    """argparse 入参 → 可 JSON 落盘的字典（键名 = argparse dest，按名排序保证 diff 稳定）。"""
    out: dict = {}
    for key, value in sorted(vars(args).items()):
        if key in _REPORT_ARGS_SKIP:
            continue
        if isinstance(value, Path):
            out[key] = str(value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
        elif isinstance(value, (list, tuple)):
            out[key] = [str(v) if isinstance(v, Path) else v for v in value]
        else:
            out[key] = str(value)
    return out


def _excess_returns_from_nav(path) -> "pd.Series":
    """从门禁落盘的 nav.parquet 反推每日超额收益（nav 与 bench 各 pct_change 后相减）。

    `run_engine_gate` **不返回**净值数组，只写 `nav_out_path` —— 这就是「敏感性表与 PBO
    必须同源」的物理来源：两边都只能从这同一份 parquet 重建，不存在第二份口径。
    非有限值与 ±inf 一律丢弃（`open`/`close` 的 0 值会让 pct_change 出 inf）。
    """
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df = df.set_index("date")
    # 落盘形状两种都见过：`date` 作列（旧）或作索引（新，index.name="date"）⇒ 两种都认，
    # 不许因为列名对不上就把净值当成「没落盘」。
    idx = pd.to_datetime(df.index)
    df = df.assign(**{"__dt": idx}).sort_values("__dt").set_index("__dt")
    nav = pd.to_numeric(df["nav"], errors="coerce")
    bench = pd.to_numeric(df["bench"], errors="coerce")
    excess = nav.pct_change() - bench.pct_change()
    return excess.replace([np.inf, -np.inf], np.nan).dropna()


def run_sensitivity_grid(*, panel, scores, val_start, val_end, base_policy, out_dir,
                         top_ns, bands, fold_diag) -> dict:
    """超参敏感性表 + 同源 PBO（docs §70.241 / P0-5）。

    对 `top_ns × bands` 的每个组合**用同一份分数、同一窗口、同一执行口径**再跑一次
    `run_engine_gate`，从各臂落盘的 `nav.parquet` 重建 `(T, M)` 超额收益矩阵，
    **同一个矩阵对象**既喂 `cscv`（PBO）又喂 `sensitivity_table`（三行读数）。
    以前这两件事分居两处（`scripts/probe_gate_matrix.py` 跑臂、`cscv` 判排名），
    于是同一批臂在报告里长成两份口径；`pbo_result=` 参数把 M 不一致变成硬失败。
    """
    from itertools import product

    from alphaagent.factor.mining.engine_gate import run_engine_gate
    from alphaagent.factor.stacking import pbo as _pbo

    sens_dir = Path(out_dir) / "sensitivity"
    sens_dir.mkdir(parents=True, exist_ok=True)
    tops = list(top_ns or [base_policy.get("top_n") or 10])
    band_list = list(bands or [None])
    series: dict[str, pd.Series] = {}
    failures: list[dict] = []
    base_policy = {**base_policy, "selection_mode": "top_n"}
    for top_n, band in product(tops, band_list):
        arm = f"n{int(top_n)}" + ("" if band is None else f"_b{band:.2f}")
        policy = {**base_policy, "top_n": int(top_n)}
        if band is not None:
            policy["no_trade_band"] = float(band)
        nav_path = sens_dir / f"{arm}.parquet"
        print(f"engine_gate 敏感性臂 {arm}（bands={band}）…")
        try:
            res = run_engine_gate(panel, scores, val_start=val_start, val_end=val_end,
                                  policy=policy, ruler_source="ml_sensitivity",
                                  ruler_extra={"st_mask": False, "materialize": "full",
                                               "sensitivity_arm": arm},
                                  nav_out_path=nav_path, n_folds=fold_diag["effective"])
        except Exception as exc:  # 单臂失败不拖垮整张表，但要留名（不得静默跳过）
            failures.append({"arm": arm, "error": f"{type(exc).__name__}: {exc}"})
            print(f"  敏感性臂 {arm} 失败：{type(exc).__name__}: {exc}")
            continue
        if not Path(nav_path).exists():
            failures.append({"arm": arm, "error": "nav_out_path 未落盘"})
            print(f"  敏感性臂 {arm} 未落盘净值，无法进矩阵")
            continue
        series[arm] = _excess_returns_from_nav(nav_path)
        m = res.get("metrics") or {}
        print(f"  敏感性臂 {arm}：超额年化 {m.get('excess_annual')} 超额夏普 {m.get('excess_sharpe')}")

    out: dict = {
        "query": {"val_start": str(val_start), "val_end": str(val_end),
                  "top_n": tops, "no_trade_band": band_list},
        "n_arms": len(series), "arms": [], "best": None, "median": None, "worst": None,
        "pbo": None, "n_arms_matches_pbo": None, "arm_failures": failures,
        "nav_dir": str(sens_dir),
    }
    if len(series) < 2:
        msg = (f"有效臂只有 {len(series)} 个（失败 {len(failures)} 个），"
               "敏感性表与 PBO 都需要 ≥2 臂横向比——本表不可算")
        out["note"] = msg
        print(f"警告：{msg}")
        return out

    frame = pd.DataFrame(series).dropna(how="any")
    if frame.shape[0] < 3:
        out["note"] = f"各臂共有的期数只有 {frame.shape[0]} 期，不足以算 PBO"
        print(f"警告：{out['note']}")
        return out
    names = [str(c) for c in frame.columns]
    perf = frame.to_numpy(dtype=float)
    pbo_res = _pbo.cscv(perf)
    table = _pbo.sensitivity_table(perf, names, pbo_result=pbo_res)
    # `logits` 是 ndarray，report.json 必须可序列化 ⇒ PBO 只留可读标量。
    table["pbo"] = {k: pbo_res.get(k) for k in
                    ("pbo", "n_splits", "n_strategies", "oos_rank_median", "blocks")}
    table["window"] = {"start": frame.index[0].date().isoformat(),
                       "end": frame.index[-1].date().isoformat(),
                       "n_periods": int(frame.shape[0])}
    table["query"] = out["query"]
    table["arm_failures"] = failures
    table["nav_dir"] = str(sens_dir)
    (sens_dir / "sensitivity.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(_pbo.format_sensitivity_line(table))
    print("  " + _pbo.format_line(table["pbo"], label="PBO（敏感性臂矩阵）"))
    return table


def main() -> None:
    args = _parse_args()

    # ── 盲测保护第一道防线：盲测模式绝对禁止 LLM 介入，防止盲测段数据被 LLM 窥探 ──
    if args.eval_mode == "blind_test" and args.llm_assist:
        print("[safety-violation] 安全拦截：--eval-mode blind_test 下绝对禁止开启 --llm-assist！"
              "盲测数据必须作为诚实样本外严格保留，禁止 LLM 窥探或回流调优。")
        sys.exit(1)

    # ── 分频多模型融合（--split-models）与依赖统一特征矩阵的辅助链路不兼容：──
    # mRMR 推荐/screen 筛选/累积子集曲线/多路径对照都消费统一 dataset.feature_matrix，
    # 而 split 模式下每组独立成集，语义不成立——宁可显式报错，不静默降级。
    if args.split_models:
        incompatible = []
        if args.recommend_k > 0:
            incompatible.append("--recommend-k（统一特征矩阵上做 mRMR，分频模式下无意义）")
        if args.screen or args.screen_only:
            incompatible.append("--screen/--screen-only（统一特征矩阵上做 Null Importance）")
        if args.screening_report:
            incompatible.append("--screening-report（消费统一筛选报告）")
        if args.multi_path_shifts:
            incompatible.append("--multi-path-shifts（多路径对照按主链路折结构设计）")
        if args.sample_step_days > 0:
            incompatible.append("--sample-step-days（采样掩膜挂在统一 dataset 上；分频模式每组独立成集，"
                                "分组采样尚未实现，静默失效不可接受）")
        if args.subset_curve:
            incompatible.append("--subset-curve（统一特征矩阵上做 Top-k 累积子集曲线）")
        if args.scheme != "ml":
            incompatible.append("--scheme（分频模式每组独立建模，简单投票方案不适用）")
        if incompatible:
            print("[usage-error] --split-models 与以下参数不兼容：")
            for item in incompatible:
                print(f"  - {item}")
            sys.exit(1)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "artifacts" / "alphaagent" / "stacking" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    _emit_event(
        out_dir,
        "session_start",
        run_id=run_id,
        eval_mode=args.eval_mode,
        scheme=args.scheme,
        scheme_label=SCHEME_LABELS.get(args.scheme, args.scheme),
        model=args.model,
        label_days=args.label_days,
        train_months=args.train_months,
        step_months=args.step_months,
        isolation=args.isolation,
        no_candidate=args.no_candidate,
        max_corr=args.max_corr,
        llm_assist=args.llm_assist,
        # 门禁口径入档（docs §39）：这三个参数直接决定 gate 数字，旧版不落盘，
        # 导致事后无法判断某个 excess_annual 是 amount_q=0 还是 0.2 量出来的
        # （缺陷 AH/AQ 在 ML 链路上的复现）。None = 未显式传，走引擎默认。
        gate_amount_q=args.gate_amount_q,
        gate_top_n=args.gate_top_n,
        gate_capital=args.gate_capital,
        gate_selection_pct=args.gate_selection_pct,
        include_ml_increment=args.include_ml_increment,
        no_gate=args.no_gate,
    )

    screening_summary: dict | None = None  # ④c Null Importance 筛选摘要（report.json 引用）

    # ① 因子枚举
    entries = collect_factor_entries(
        modes=tuple(args.modes), include_candidate=not args.no_candidate, include_production=True,
        include_ml_increment=args.include_ml_increment,
    )
    if args.include_factors:
        wanted = {str(n).strip() for n in args.include_factors if str(n).strip()}
        entries = [e for e in entries if e.name in wanted]
        print(f"因子白名单：请求 {len(wanted)} 个，命中 {len(entries)} 个")
    if args.screening_report:
        rep_path = Path(args.screening_report)
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"读取 --screening-report {rep_path} 失败：{exc}")
            sys.exit(1)
        rows = rep.get("rows") or []
        if not isinstance(rows, list) or any(not isinstance(r, dict) or "name" not in r for r in rows):
            print(f"--screening-report {rep_path} 结构非法：rows 应为 [{{name, passed}}, ...]")
            sys.exit(1)
        passed_names = {str(r["name"]) for r in rows if r.get("passed")}
        before = len(entries)
        entries = [e for e in entries if e.name in passed_names]
        print(f"筛选报告过滤：{rep_path} passed={len(passed_names)} 个，"
              f"命中 {len(entries)}/{before} 个（名单与当前池不一致时以交集为准）")
        # 复用已有报告时同步填充筛选摘要，保持"筛选元数据进 report.json/记忆"契约一致
        # （否则 report.screening 为 null，且被过滤因子在枚举阶段即剔除，审计无法区分）。
        # n_total/n_passed 按**本次实际交集**重算（旧报告通过数 ≠ 本次入模数），window
        # 缺失时置 None（绝不拿文件路径冒充筛选窗口）。
        screening_summary = {
            "n_runs": rep.get("n_runs"),
            "min_score": rep.get("min_score"),
            "window": rep.get("window"),
            "n_total": before,
            "n_passed": len(entries),
            "rows": rows,
            "source": str(rep_path),
        }
    print(f"因子枚举：{len(entries)} 个（去重后）")
    # ⓪ DT 否决过滤（docs §70.24）：按 val 侧分位数剔掉周频底部。默认关闭（不传池子即不生效）。
    # 方向依据：择优无样本外依据、否决有（底 20% OOS −6.80% vs 全池 +7.30%，p=0.0005）。
    _veto_diag: dict | None = None  # §70.267：判定依据随 report 落盘（不生效时为 None）
    if args.veto_val_pool:
        from alphaagent.factor.stacking import veto as _veto

        try:
            _pool = _veto.load_pool(args.veto_val_pool)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"读取 --veto-val-pool 失败：{exc}")
            sys.exit(1)
        _q = (_veto.VETO_KEEP_QUANTILE if args.veto_quantile is None else args.veto_quantile)
        # "all" 在 veto 模块里用 freq=None 表达（不限频率）
        _fq = (None if args.veto_freq == "all" else
               (_veto.VETO_FREQ if args.veto_freq is None else args.veto_freq))
        # 判定与判定依据一次产出（§70.267 / 缺陷 OB）：母体、切点值、并列数随判定一起出去
        _veto_diag = _veto.veto_diagnostics(
            _pool, keep_quantile=_q, freq=_fq
        )
        _set = {str(r["factor"]) for r in _veto_diag["vetoed"]}
        before = len(entries)
        entries, _dropped = _veto.apply_veto(entries, _set)
        print(f"DT 否决过滤：池 {args.veto_val_pool} 剔除名 {len(_set)} 个，"
              f"实际命中 {len(_dropped)}/{before} 个（keep_quantile={_q}、freq={_fq}）；"
              f"剩余 {len(entries)} 个")
        print(f"  判定依据：池行 {_veto_diag['n_rows']} → 同频 {_veto_diag['n_freq']}"
              f" → 有{_veto_diag['field']}读数 {_veto_diag['n_usable']}"
              f"（无读数跳过 {_veto_diag['n_missing']}）；切点值 "
              f"{_veto_diag['cut_value'] if _veto_diag['cut_value'] is None else format(_veto_diag['cut_value'], '+.4f')}"
              f"、切点并列 {_veto_diag['tie_at_cut']} 行")
        if _veto_diag["n_missing"]:
            print(f"  ⚠ {_veto_diag['n_missing']} 行没有可比的 {_veto_diag['field']}"
                  f"（nan/inf/缺键，按「缺失 ≠ 差」保留、不占名次）："
                  f"{'、'.join(_veto_diag['missing_factors'][:5])}"
                  f"{' …' if _veto_diag['n_missing'] > 5 else ''}")
    if len(entries) < 2:
        print("因子数不足（<2），无法组合。请先挖掘入库更多因子（或核对白名单拼写）。")
        sys.exit(1)

    # ①b LLM 语义推荐（A 族，--llm-assist 开启时）：
    #    在白名单过滤之后、mining_end 推断与数据集构建之前，只做语义预筛。
    #    白名单只是有界预筛，最终有效特征仍由 build_stacking_dataset 的
    #    max-corr 冗余过滤收口。推荐落盘后按候选池指纹锁定复用：池不变
    #    直接复用（盲测可复现），池变（新增/删因子）判定过期重新研判。
    #    任何失败回退全量，绝不阻断训练。
    llm_recommendation_meta: dict | None = None
    entries_snapshot = list(entries)  # LLM 推荐回退全量时恢复用
    if args.llm_assist:
        from alphaagent.core.llm_provider import load_codex_provider
        from alphaagent.factor.stacking.llm_assist import (
            RECOMMENDATION_LOCK_FILE,
            candidate_pool_fingerprint,
            llm_recommend_subset,
        )

        pool_fp = candidate_pool_fingerprint(entries)
        rec: dict | None = None
        reused = False
        is_explore_mode = bool(args.guidance and args.guidance.strip())

        think_msg = (
            f"当前候选池共 {len(entries_snapshot)} 个因子。收到引导指令：'{args.guidance.strip()}'，正在开启动态探索搭配..."
            if is_explore_mode
            else f"当前候选池共 {len(entries_snapshot)} 个因子。正在结合数据面多样性与经济逻辑，进行语义去冗余分析..."
        )
        _emit_event(
            out_dir,
            "agent_thinking",
            title="LLM 因子研判与子集推荐" + (" (动态探索模式)" if is_explore_mode else ""),
            content=think_msg,
        )
        try:
            # 探索模式（传入了 guidance）：绕过全局锁定文件，强制重调 LLM 并落盘在本次 out_dir
            if is_explore_mode:
                load_codex_provider()
                rec = llm_recommend_subset(entries, guidance=args.guidance, pool_fingerprint=pool_fp)
            else:
                # 默认模式：保持池指纹全局锁定复用，节约 API 成本并确保基线可比性
                if RECOMMENDATION_LOCK_FILE.is_file():
                    try:
                        rec = json.loads(RECOMMENDATION_LOCK_FILE.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        rec = None
                    if not isinstance(rec, dict):  # 锁定文件被手改坏 → 重新研判
                        rec = None
                    if rec is not None and rec.get("pool_fingerprint") != pool_fp:
                        print("[warn] 已有 LLM 推荐的候选池指纹与当前不一致（因子池已变化），视作过期，重新研判")
                        rec = None
                if rec is not None and not isinstance(rec.get("recommended"), list):
                    rec = None
                if rec is not None:
                    reused = True
                    print(f"LLM 推荐：复用锁定推荐（{len(rec.get('recommended') or [])} 个因子，池指纹未变，不重调 LLM）")
                else:
                    load_codex_provider()
                    rec = llm_recommend_subset(entries, pool_fingerprint=pool_fp)
        except Exception as exc:  # noqa: BLE001  硬保证：A 任何异常回退全量，不阻断训练
            print(f"[warn] LLM 推荐环节异常，回退全量因子：{exc}")
            rec = None
        if rec and isinstance(rec.get("recommended"), list) and rec["recommended"]:
            allowed = {n for n in rec["recommended"] if isinstance(n, str)}
            before = len(entries)
            entries = [e for e in entries if e.name in allowed]
            if len(entries) < 2:
                print(f"[warn] LLM 推荐与当前候选池交集仅 {len(entries)} 个（<2），回退全量因子")
                entries = entries_snapshot
            else:
                print(f"LLM 推荐 {len(rec['recommended'])} 个，命中 {len(entries)}/{before} 个"
                      f"（依据: {str(rec.get('rationale') or '')[:80]}）")
                # 探索模式将推荐结果写入本次任务目录专属锁定文件，默认模式写全局文件
                run_rec_file = out_dir / "llm_recommendation.json"
                run_rec_file.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
                if not is_explore_mode:
                    RECOMMENDATION_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
                    RECOMMENDATION_LOCK_FILE.write_text(
                        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"
                    )
                    print(f"推荐已锁定写入 {RECOMMENDATION_LOCK_FILE}（候选池不变时后续训练直接复用）")
                llm_recommendation_meta = {
                    "recommended": rec["recommended"],
                    "n_recommended": len(rec["recommended"]),
                    "n_hit": len(entries),
                    "rationale": rec.get("rationale"),
                    "composite_name": rec.get("composite_name"),
                    "hypothesis": rec.get("hypothesis"),
                    "model": rec.get("model"),
                    "pool_fingerprint": rec.get("pool_fingerprint"),
                    "reused": reused,
                    "explore_mode": is_explore_mode,
                }
        else:
            print("[warn] LLM 推荐不可用（LLM 不可用或输出不可解析），回退全量因子")
            entries = entries_snapshot

        _emit_event(
            out_dir,
            "ml_pool_screened",
            title="因子子集语义研判结果" + (" (动态探索)" if is_explore_mode else ""),
            composite_name=llm_recommendation_meta.get("composite_name") if llm_recommendation_meta else None,
            hypothesis=llm_recommendation_meta.get("hypothesis") if llm_recommendation_meta else None,
            recommended=llm_recommendation_meta.get("recommended") if llm_recommendation_meta else [],
            rationale=llm_recommendation_meta.get("rationale") if llm_recommendation_meta else "已回退全量因子",
            n_recommended=len(entries),
            n_total=len(entries_snapshot),
            reused=reused,
            explore_mode=is_explore_mode,
        )

    if len(entries) < 2:
        print("因子数不足（<2），无法组合。请先挖掘入库更多因子（或核对白名单拼写）。")
        sys.exit(1)

    # ② 时间隔离边界：挖掘循环实际评估的右端（registry 的 eval_end），
    #    回退到入库时间。注意 eval_end << ingested_at 是常态：因子 2026-08
    #    入库，但其评估/反馈窗口只到 val_end（如 2025-12-31），其后数据未被
    #    挖掘循环消费，仍是干净的组合训练数据。
    if args.mining_end == "auto":
        eval_ends = [_to_utc_naive(e.eval_end) for e in entries]
        eval_ends = [c for c in eval_ends if c is not None]
        if eval_ends:
            mining_end = max(eval_ends)
            print("mining_end 依据：registry eval_end（挖掘循环真实评估边界）")
        else:
            created = [_to_utc_naive(e.created_at) for e in entries]
            created = [c for c in created if c is not None]
            if not created:
                print("因子库无入库时间/评估边界，无法 auto 推断 mining-end，请显式传 --mining-end")
                sys.exit(1)
            mining_end = max(created)
            print("警告：registry 无 eval_end，退回入库时间推断（偏保守）")
    else:
        mining_end = pd.Timestamp(args.mining_end)
    if mining_end.tzinfo is not None:
        mining_end = mining_end.tz_localize(None)

    # ── 数据可用右端与盲测物理隔离（统一配置中心）──────────────────────────────
    from alphaagent.factor.window_config import (
        DEFAULT_TRAIN_END,
        DEFAULT_VAL_END,
        resolve_test_end,
    )

    if args.eval_mode == "tuning":
        # ── 盲测保护核心防线：研发验证模式下，数据右端绝对物理封顶在 DEFAULT_VAL_END（2024-12-31）
        # 2025-01-01 后的行情/标签/因子值在此处被物理截断，数据根本不进内存，LLM 物理上 0% 接触盲测数据
        val_end_limit = pd.Timestamp(DEFAULT_VAL_END)
        end = pd.Timestamp(args.end) if args.end else val_end_limit
        if end > val_end_limit:
            print(f"[safety] tuning 模式下 --end={end.date()} 超过验证段终点 {val_end_limit.date()}，物理截断至 {val_end_limit.date()}")
            end = val_end_limit

        # tuning 模式下，若 mining_end 为 auto，则对齐到 DEFAULT_TRAIN_END（2022-12-31），
        # 留出 2023-01-01 ~ 2024-12-31（整整 24 个月的验证段）作为组合的 OOS 检验与 gate 回测，
        # 保证组合评估与 LLM 说明书完全闭环在 2024 年底前，绝不窥探 2025+ 盲测段。
        if args.mining_end == "auto":
            mining_end = pd.Timestamp(DEFAULT_TRAIN_END)
            print(f"[safety] tuning 模式时间隔离：mining_end 对齐至 train 终点 {mining_end.date()}，留出 2023~2024 作为安全 OOS 验证段")

        print(f"[safety] 盲测安全隔离生效：eval_mode=tuning · 数据右端={end.date()} · 2025+ 盲测段物理隔离未加载")
    elif args.eval_mode == "production":
        # ── 生产训练模式：右端不截断（全量历史到数据最新日），mining_end 对齐 train 终点。
        # 目的只有一个——产出 served_model.joblib 供每日推理；OOS/gate 结论不作为上线依据，
        # 也不写 pred 通道（推理通道负责写）。与 tuning 的区别仅在数据右端与产出物语义。
        data_latest = pd.Timestamp(resolve_test_end())
        end = pd.Timestamp(args.end) if args.end else data_latest
        if end > data_latest:
            print(f"[warn] --end={end.date()} 超过数据源最新交易日 {data_latest.date()}，收敛到数据右端")
            end = data_latest
        if args.mining_end == "auto":
            mining_end = pd.Timestamp(DEFAULT_TRAIN_END)
        print(f"[production] 生产训练：eval_mode=production · 数据右端={end.date()} · "
              f"训练段 {mining_end.date()} 之后全量历史（产出 served model，不产评估结论）")
    else:
        # blind_test 终审盲测模式：仅定稿后离线跑，且前面已拦截严禁开启 --llm-assist
        data_latest = pd.Timestamp(resolve_test_end())
        end = pd.Timestamp(args.end) if args.end else data_latest
        if end > data_latest:
            print(f"[warn] --end={end.date()} 超过数据源最新交易日 {data_latest.date()}，收敛到数据右端")
            end = data_latest
        print(f"[safety] 终审盲测模式：eval_mode=blind_test · 数据右端={end.date()} · 严禁 LLM 调优回流")

    if mining_end > end:
        print(f"[warn] mining_end={mining_end.date()} 超过数据右端 {end.date()}，收敛到数据右端")
        mining_end = end
    panel_start = mining_end - pd.DateOffset(months=args.decay_months) - pd.DateOffset(days=args.warmup_days)
    print(f"时间隔离边界 mining_end={mining_end.date()}；panel 区间 [{panel_start.date()} ~ {end.date()}]")

    # ③ panel 加载（磁盘缓存命中则秒级）
    print("加载 CNE panel …")
    _emit_event(
        out_dir,
        "ml_stage",
        stage="panel_loading",
        title="加载 CNE 数据面板",
        message=f"正在拉取 [{panel_start.date()} ~ {end.date()}] 日线与基本面数据，执行盲测截断校验...",
    )
    panel = load_panel_from_cne(start=panel_start, end=end, include_fundamentals=True)
    print(f"panel: {panel.shape[0]} 行 × {panel.shape[1]} 列")
    _emit_event(
        out_dir,
        "ml_stage",
        stage="panel_loaded",
        title="面板数据加载就绪",
        message=f"面板包含 {panel.shape[0]:,} 行 × {panel.shape[1]} 列，盲测段已严格截断",
        rows=panel.shape[0],
        cols=panel.shape[1],
    )

    # ④ 数据集构建（物化 + 预处理 + 冗余过滤）
    from alphaagent.factor.cache import get_default_cache
    cache = get_default_cache()
    _emit_event(
        out_dir,
        "ml_stage",
        stage="dataset_building",
        title="物化因子矩阵与去重",
        message=f"正在物化因子值，并执行 max_corr={args.max_corr} 跨库冗余过滤...",
    )
    split_state: dict | None = None  # 分频模式的中间产物容器（非 split 模式恒为 None）
    if args.split_models:
        from alphaagent.factor.stacking.split_fusion import (
            build_group_datasets,
            split_factor_groups,
        )

        groups, split_diag = split_factor_groups(entries, blend_label_days=args.label_days)
        # --exclude-groups：剔除拖累频段组（如 20d，IC/IR 显著低于 1d/5d 组）。
        # 实验依据见 docs/ic_breadth_improvement_report_20261128.md IC-2。
        excl = {x.strip().lower() for x in args.exclude_groups.split(",") if x.strip()}
        if excl:
            dropped_groups = {k: groups.pop(k) for k in list(groups) if k.lower() in excl}
            if not groups:
                raise SystemExit("[usage-error] --exclude-groups 不能剔除全部频段组")
            split_diag["group_sizes"] = {k: len(v) for k, v in groups.items()}
            print(f"  --exclude-groups 剔除：{sorted(dropped_groups)}（{sum(len(v) for v in dropped_groups.values())} 个因子）")
        print("分频分组（方案 B 派二：每组独立建模、组合层融合）：")
        unparsed_note = (
            f"（含 {len(split_diag['unparsed'])} 个 label_col 未解析 → 归入目标节拍组）"
            if split_diag["unparsed"] else ""
        )
        for key, n in split_diag["group_sizes"].items():
            note = unparsed_note if key == f"{args.label_days}d" else ""
            print(f"  {key}: {n} 个因子{note}")
        if split_diag["unparsed"]:
            print(f"  label_col 未解析名单：{split_diag['unparsed']}")
        _emit_event(
            out_dir,
            "ml_stage",
            stage="frequency_grouping",
            title="分频分组完成",
            message="按因子 label 周期分组，每组独立建模、预测分数在组合层融合",
            group_sizes=split_diag["group_sizes"],
            unparsed=split_diag["unparsed"],
        )
        group_datasets = build_group_datasets(
            panel,
            groups,
            mining_end=mining_end,
            size_neutral=args.size_neutral,
            max_corr=args.max_corr,
            cache=cache,
            decay_months=args.decay_months,
            progress=lambda msg: print(" ", msg, flush=True),
            target_transform=args.target_transform,
        )
        for key, ds in group_datasets.items():
            print(f"  组 {key}: 入模 {len(ds.feature_names)} 个；剔除 {len(ds.dropped)} 个")
            for d in ds.dropped:
                print(f"    - drop {d['name']} ({d['library']}): {d['reason']}")
        split_state = {
            "groups": groups,
            "group_datasets": group_datasets,
            "split_diag": split_diag,
        }
        _emit_event(
            out_dir,
            "ml_features_filtered",
            title="分频特征筛选完成",
            feature_names={k: ds.feature_names for k, ds in group_datasets.items()},
            n_features={k: len(ds.feature_names) for k, ds in group_datasets.items()},
            n_dropped={k: len(ds.dropped) for k, ds in group_datasets.items()},
        )
    else:
        dataset = build_stacking_dataset(
            panel,
            entries,
            label_days=args.label_days,
            mining_end=mining_end,
            size_neutral=args.size_neutral,
            max_corr=args.max_corr,
            sample_step_days=args.sample_step_days,
            cache=cache,
            decay_months=args.decay_months,
            progress=lambda msg: print(" ", msg, flush=True),
            target_transform=args.target_transform,
        )
        print(f"有效特征 {len(dataset.feature_names)} 个；剔除 {len(dataset.dropped)} 个")
        for d in dataset.dropped:
            print(f"  - drop {d['name']} ({d['library']}): {d['reason']}")
        _emit_event(
            out_dir,
            "ml_features_filtered",
            title="特征筛选完成",
            feature_names=dataset.feature_names,
            n_features=len(dataset.feature_names),
            n_dropped=len(dataset.dropped),
            dropped=dataset.dropped,
        )

    # ④b mRMR 推荐模式（B 族）：不训练，只输出"强+互补"推荐清单供前端一键勾选
    if args.recommend_k > 0:
        if args.screen or args.screen_only:
            print("[warn] --recommend-k>0 推荐模式不训练模型，其后的 --screen/--screen-only 不会执行")
        from alphaagent.factor.stacking.model import mrmr_rank_features

        if len(dataset.feature_names) < 2:
            print("有效因子不足（<2），无法推荐组合。")
            sys.exit(1)
        dts = pd.DatetimeIndex(panel.index.get_level_values("datetime"))
        date_series = pd.Series(dts)
        rec_start = mining_end - pd.DateOffset(months=args.decay_months)
        print(f"mRMR 推荐（mining 窗口 [{rec_start.date()} ~ {mining_end.date()}]，Top-{args.recommend_k}）…")
        ranking = mrmr_rank_features(
            dataset.feature_matrix, dataset.label, date_series, dataset.feature_names,
            window_start=rec_start, window_end=mining_end, k=args.recommend_k, beta=0.7,
        )
        meta_by_name = {e.name: e for e in dataset.entries}
        rows = []
        for r in ranking:
            entry = meta_by_name.get(r["name"])
            rows.append({**r, "facets": list(entry.facets) if entry else [],
                         "library": entry.library if entry else ""})
        for r in rows:
            print(f"  #{r['rank']} {r['name']}: |IC|={r['ic_mean']} 与已选冗余={r['redundancy']} "
                  f"score={r['score']}")
        rec = {
            "k": args.recommend_k,
            "beta": 0.7,
            "window": f"[{rec_start.date()} ~ {mining_end.date()}]",
            "n_features": len(dataset.feature_names),
            "ranking": rows,
            "note": "mRMR 贪心：质量 = mining 窗口日均 |IC|；冗余 = 与已选因子最大 |corr|；"
                    "得分 = 质量 × (1 − 0.7 × 冗余)。照单勾选只是起点，是否入选仍由训练后的 "
                    "OOS 与置换贡献说话。",
        }
        (out_dir / "recommend.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"推荐已写入 {out_dir / 'recommend.json'}（因子值已进磁盘缓存，直接点训练会命中缓存）")
        sys.exit(0)

    # ④c Null Importance 预筛选（Stage 0 辨真伪）：打乱标签对照训练，剔除
    #    "gain importance 全部来自分布属性"的假因子后再进训练。窗口 =
    #    [panel 起点, mining_end)，与 holdout 训练段起点一致；mining_end 之后
    #    的验证段/盲测段行绝不参与筛选决策（时间隔离契约同 stacking 包）。
    if args.screen or args.screen_only:
        from alphaagent.factor.stacking.screening import (
            NULL_IMPORTANCE_RUNS,
            SCREEN_MIN_SCORE,
            apply_screening,
            screen_dataset,
        )

        n_runs = int(args.null_runs) if args.null_runs is not None else NULL_IMPORTANCE_RUNS
        if n_runs < 5:
            print(f"--null-runs 至少 5（75 分位需足够样本），收到 {n_runs}。")
            sys.exit(1)
        min_score = float(args.min_score) if args.min_score is not None else SCREEN_MIN_SCORE
        _emit_event(
            out_dir,
            "ml_stage",
            stage="null_importance_screening",
            title="Null Importance 因子辨真伪",
            message=f"打乱标签 {n_runs} 次训练 RF 对照，窗口 [panel起点 ~ {mining_end.date()})，min_score={min_score}",
            n_runs=n_runs,
            min_score=min_score,
        )
        passed, screening_rows = screen_dataset(
            dataset,
            n_runs=n_runs,
            min_score=min_score,
            progress=lambda msg: print(" ", msg, flush=True),
        )
        n_total = len(dataset.feature_names)
        print(f"Null Importance 筛选：{n_total} 个中通过 {len(passed)}、剔除 {n_total - len(passed)}")
        for r in screening_rows:
            tag = "PASS" if r["passed"] else "DROP"
            print(f"  [{tag}] {r['name']}: score={r['score']} actual={r['actual']} null75={r['null_p75']}")
        screening_summary = {
            "n_runs": n_runs,
            "min_score": min_score,
            "window": f"[panel起点 ~ {mining_end.date()})",
            "n_total": n_total,
            "n_passed": len(passed),
            "rows": screening_rows,
        }
        (out_dir / "screening.json").write_text(
            json.dumps(screening_summary, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"筛选报告已写入 {out_dir / 'screening.json'}")
        _emit_event(
            out_dir,
            "ml_screened",
            title="Null Importance 筛选完成",
            n_total=n_total,
            n_passed=len(passed),
            n_dropped=n_total - len(passed),
        )
        if args.screen_only:
            print("--screen-only：筛选完成，退出（未训练）。确认名单后可传 "
                  f"--screening-report {out_dir / 'screening.json'} 复用（缓存命中，秒级）")
            sys.exit(0)
        apply_screening(dataset, screening_rows)
        print(f"筛选后特征 {len(dataset.feature_names)} 个进入训练")
        if len(dataset.feature_names) < 2:
            print(f"Null Importance 筛选后有效特征仅 {len(dataset.feature_names)} 个（<2），"
                  f"继续训练会崩溃或产出退化组合。建议调低 --min-score 或核对 screening.json 后重试。")
            sys.exit(1)

    # ⑤ walk-forward 训练
    #   strict：train 从 mining_end 起步（只用挖掘期后干净段，fold 少）；
    #   holdout：train 覆盖全历史至 mining_end（拟合挖掘期数据不用于报告），
    #            mining_end 之后的干净段整体作为留出测试集（指标诚实，推荐）。
    dts = pd.DatetimeIndex(panel.index.get_level_values("datetime"))
    date_series = pd.Series(dts)
    holdout_mode = args.isolation == "holdout"
    wf_train_start = panel_start if holdout_mode else mining_end
    base_months = max(3, int((mining_end - panel_start).days / 30.44))
    # 折上**实际生效**的 purge（缺陷 NG，§70.243）：分频模式统一放宽到最慢组标签期，
    # 其余分支用 max(purge_days, label_days)。`--embargo-days` 与这里比大小才知道是否
    # 真的多削了训练尾巴——`walk_forward_splits` 取 `max(purge, embargo)`。
    effective_purge_days = max(int(args.purge_days), int(args.label_days))
    if args.split_models:
        from alphaagent.factor.stacking.split_fusion import build_frequency_folds

        assert split_state is not None
        group_label_days = [int(k[:-1]) for k in split_state["group_datasets"]]
        max_purge = max(args.purge_days, *group_label_days)
        effective_purge_days = int(max_purge)
        folds = build_frequency_folds(
            dts,
            isolation=args.isolation,
            panel_start=panel_start,
            mining_end=mining_end,
            group_label_days=group_label_days,
            train_months=args.train_months,
            step_months=args.step_months,
            purge_days=args.purge_days,
            embargo_days=args.embargo_days,
        )
        if folds:
            # 分频模式单向 purge：统一放宽覆盖最慢组标签期，消除慢周期前向
            # 标签跨折泄漏，并保证各组 OOS 行集一致（融合可逐行对齐）
            print(
                f"分频模式折（purge=max({args.purge_days}, 最慢组 {max_purge})={max_purge} 个交易日，"
                f"覆盖最慢组前向标签）：共 {len(folds)} 折"
            )
    elif holdout_mode:
        # 渐进加窗：第一折的 OOS 必须完全落在 mining_end 之后的干净段
        #（月度算术 + purge 会让边界回退，最多多给 3 个月窗口）
        folds = []
        first_oos = None
        for bump in (0, 1, 2, 3):
            folds = walk_forward_splits(
                dts,
                train_start=wf_train_start,
                train_months=base_months + bump,
                step_months=args.step_months,
                purge_days=max(args.purge_days, args.label_days),
                embargo_days=args.embargo_days,
            )
            first_oos = pd.Timestamp(folds[0].oos_dates.min()) if folds else None
            if first_oos is not None and first_oos >= mining_end:
                break
        if folds and first_oos is not None and first_oos >= mining_end:
            # 只保留 OOS 完全在干净段的折（训练含挖掘期数据用于拟合，不影响
            # 各折自身 OOS 的诚实性——purge 保证测试段不在训练集内）
            folds = [f for f in folds if pd.Timestamp(f.oos_dates.min()) >= mining_end]
            print(
                f"holdout 模式：训练 [{panel_start.date()} ~ {pd.Timestamp(folds[0].train_dates.max()).date()}]，"
                f"留出测试 [{pd.Timestamp(folds[0].oos_dates.min()).date()} ~ {pd.Timestamp(folds[-1].oos_dates.max()).date()}]，"
                f"共 {len(folds)} 折（测试段从未进入任何一折的训练集）"
            )
        else:
            folds = []
    else:
        folds = walk_forward_splits(
            dts,
            train_start=mining_end,
            train_months=args.train_months,
            step_months=args.step_months,
            purge_days=max(args.purge_days, args.label_days),
            embargo_days=args.embargo_days,
        )
    print(f"walk-forward 折数：{len(folds)}")
    # ── train/OOS 间隔读数（§70.238 缺陷 NB；要求口径 §70.243 缺陷 NG）────────────
    # `max(生效 purge, embargo)` 是**要求**的间隔，`fold.gap_days` 是**实际**间隔。
    # 只打印要求不看实际，等于把「配置了 embargo」当成「embargo 生效了」；而要求里
    # 不含「折上实际生效的 purge」（分频模式 = 最慢组标签期）则会 ①把真要求报小、
    # ②让 `--embargo-days 20` 在与 20 日组共存时静默空转。唯一实现在
    # `stacking.model.fold_gap_report`（纪律 258：重复实现要删掉、不要对齐）。
    from alphaagent.factor.stacking.model import fold_gap_report

    fold_gap = fold_gap_report(
        folds,
        purge_days=args.purge_days,
        label_days=args.label_days,
        embargo_days=args.embargo_days,
        effective_purge_days=effective_purge_days,
    )
    fold_gap_req = fold_gap["required_days"]
    fold_gap_days = fold_gap["actual_gap_days"]
    if fold_gap["embargo_noop"]:
        print(
            f"⚠ embargo 空转：--embargo-days {args.embargo_days} <= 折上生效 purge "
            f"{fold_gap['effective_purge_days']} ⇒ 训练集与不传 embargo 时**逐位相同**，"
            f"本次读数不能当作「embargo 的效果」"
        )
    if fold_gap_days:
        print(
            f"train/OOS 间隔：要求 >= {fold_gap_req} 交易日"
            f"（purge {args.purge_days} / label {args.label_days} / embargo {args.embargo_days}"
            f" / 生效 purge {fold_gap['effective_purge_days']}），"
            f"实际 {min(fold_gap_days)}~{max(fold_gap_days)}"
            f"（逐折 {fold_gap_days}）⇒ {'OK' if fold_gap['satisfied'] else '不满足！'}"
        )
    # ── 训练样本权重（P0-4，docs §70.240，缺陷 ND）──────────────────────────────
    # 前向 label 窗口重叠 ⇒ 相邻 `label_days` 个交易日的同票样本共享同一段未来收益，
    # 「多少行」不等于「多少独立观测」。`uniqueness` 按 1/并发数 降权并把均值归一到 1；
    # 默认 `none` 完全不生成权重（`sample_weight=None` ⇒ 与历史 run 逐位相同）。
    # 只影响训练权重：OOS 评估、IC、门禁、净值链一律不动。
    sample_weight_for_train = None
    sample_weight_meta = sample_weight_summary(None, "none", horizon_days=args.label_days)
    if args.sample_weights != "none":
        # 面板 MultiIndex 是 (datetime, instrument)：取最后一层 = 股票代码（不写死层名，
        # 层级名在不同构造路径下可能是 date/instrument，见 §70.239 那次踩坑）。
        sample_weight_for_train, _w_diag = overlap_sample_weights(
            dts, panel.index.get_level_values(-1), args.label_days
        )
        sample_weight_meta = sample_weight_summary(
            sample_weight_for_train, args.sample_weights,
            horizon_days=args.label_days, diagnostics=_w_diag,
        )
        print(
            f"训练样本权重：{args.sample_weights}（horizon {args.label_days}d）"
            f"共 {sample_weight_meta['n_rows']} 行，权重 {sample_weight_meta['min']}~"
            f"{sample_weight_meta['max']}（CV {sample_weight_meta['cv']}），"
            f"被降权行占比 {sample_weight_meta['share_downweighted']:.1%}"
        )
        print(
            f"  重叠诊断：平均并发数 {_w_diag['mean_concurrency']} ⇒ 独立观测数上界 ≈ "
            f"{_w_diag['n_eff_overlap']}（占行数 {_w_diag['n_eff_overlap_ratio']:.1%}）；"
            f"权重离散度 Kish 等效量 {sample_weight_meta['n_eff_kish']}"
            f"（占行数 {sample_weight_meta['n_eff_kish_ratio']:.1%}）"
            f" —— 两者不是同一个量：前者是标签重叠的事实，后者只说明权重有没有区分度"
        )
    # ── OOS 覆盖窗口体检（docs §40.9/§40.10，缺陷 AY）──────────────────────────
    # 设计与默认参数在这里互相矛盾：tuning 模式把 mining_end 对齐
    # DEFAULT_TRAIN_END 以「留出 2023~2024 作为安全 OOS 验证段」（24 个月），
    # 但 --train-months 原默认 18 会吃掉其中 86%（docs §50.3：638 天里吃掉
    # 550 天，只剩 88 天做 OOS，连一个完整 6 个月折都不到）。默认已在
    # 2026-12-06 改为 12（剩 272 天 ⇒ 2 折）。本条告警保留：显式传回 18
    # 时仍会提示，因为那会重新造出 folds=1 的截断折（IC 中位 −0.031，1/8 为正）。
    # 安全段本身稀缺（tuning 模式 panel_end 硬锁 2024-12-31，不能延长），
    # 浪费即永久损失。
    # **只算、只告警、只落盘，不改折生成** —— 改折会让历史 run 不可比。
    oos_days: int | None = None
    short_oos = False
    if folds:
        _first_oos = pd.Timestamp(folds[0].oos_dates.min())
        oos_days = int((end - _first_oos).days)
        _min_oos_days = int(args.min_oos_months) * 30
        short_oos = oos_days < _min_oos_days
        if short_oos:
            _avail = int((end - mining_end).days)
            print(
                f"[warn] OOS 覆盖仅 {oos_days} 天（{oos_days / 30.4:.1f} 个月，"
                f"约 {round(oos_days * 244 / 365)} 个交易日），"
                f"低于 --min-oos-months={args.min_oos_months}（≈{_min_oos_days} 天）。"
                f"excess_annual 是年化指标，指数 244/n = "
                f"×{244.0 / max(round(oos_days * 244 / 365), 1):.2f}。"
            )
            print(
                f"       成因：mining_end={mining_end.date()}、"
                f"train_months={args.train_months}、panel_end={end.date()} ⇒ "
                f"可留 OOS 共 {_avail} 天，实际只留到 {oos_days} 天"
                f"（训练吃掉 {_avail - oos_days} 天）。"
                f"调小 --train-months 或前推 --mining-end 可拉长，见 docs §40.9/§40.10。"
            )
        else:
            print(f"OOS 覆盖 {oos_days} 天（{oos_days / 30.4:.1f} 个月），满足 --min-oos-months={args.min_oos_months}")
    if not folds:
        latest = max((_to_utc_naive(e.created_at) for e in entries if e.created_at), default=None)
        print(
            f"mining_end({mining_end.date()}) 之后样本不足以构成一折"
            f"（需 ≥ {args.train_months} 个月）。"
        )
        if latest is not None and latest >= end - pd.DateOffset(months=args.train_months + args.step_months):
            print(
                "原因：全部因子都在近期入库（最晚 {:%Y-%m-%d}），挖掘窗口之后没有"
                "干净的未来数据可用于组合训练。两条出路：\n"
                "  1. 等待数据积累后重跑（推荐，时间隔离才有意义）；\n"
                "  2. 显式传更早的 --mining-end（如 {} -前推训练期），接受"
                "组合训练与挖掘期重叠的 in-sample 风险——报告会标注该风险，"
                "结论仅作框架演示，不能作为入库依据。".format(latest, end.date())
            )
        sys.exit(1)
    # strict 分支此前不给 first_oos 赋值（只在 holdout 分支赋值），而
    # scheme_compare（⑤c）在 gate（⑦ 原赋值点）之前就消费它 → strict 模式
    # + ML 方案必崩 UnboundLocalError。统一在此处赋值，后续覆盖为同一值。
    first_oos = pd.Timestamp(folds[0].oos_dates.min())

    is_simple_scheme = args.scheme != "ml"
    kinds = [] if is_simple_scheme else (["ridge", "lgbm"] if args.model == "both" else [args.model])
    explicit_mining_end = args.mining_end != "auto"
    # 隔离有效性的真实判据：mining_end 是否 ≥ 挖掘循环实际评估右端（eval_end）
    latest_eval_end = max(
        (c for c in (_to_utc_naive(e.eval_end) for e in entries) if c is not None),
        default=None,
    )
    time_isolation = (
        "holdout（训练含挖掘期数据用于拟合；报告指标全部来自挖掘后干净留出段）"
        if holdout_mode
        else ("ok" if (not explicit_mining_end or (latest_eval_end is not None and mining_end >= latest_eval_end))
        else "violated_explicit_override（组合训练期与挖掘期重叠，OOS 结论不可作为入库依据）")
    )
    model_outputs: dict[str, np.ndarray] = {}
    fold_reports: dict[str, list] = {}
    feature_weights: dict[str, list] = {}
    feature_contribution: dict[str, list] = {}

    _emit_event(
        out_dir,
        "ml_stage",
        stage="walk_forward_start",
        title="开始 Walk-Forward 滚动拟合",
        total_folds=len(folds),
        isolation=args.isolation,
        models=kinds if kinds else [args.scheme],
        # OOS 覆盖窗口（docs §40.9/§40.10，缺陷 AY）：excess_annual 是年化指标，
        # 按 compute_metrics 的 (1+total)**(244/n_trading_days) 放大，窗口本身
        # 不落盘就无法横向比较。
        oos_days=oos_days,
        oos_trading_days=(round(oos_days * 244 / 365) if oos_days else None),
        oos_months=(round(oos_days / 30.4, 1) if oos_days is not None else None),
        oos_annualize_factor=(
            round(244.0 / max(round(oos_days * 244 / 365), 1), 2) if oos_days else None
        ),
        min_oos_months=args.min_oos_months,
        short_oos=short_oos,
        train_months=args.train_months,
        mining_end=str(mining_end.date()),
        message=f"共 {len(folds)} 折滚动区间，隔离模式：{args.isolation}",
    )

    # ── ⑤a 分频多模型融合（--split-models，方案 B 派二）──────────────────
    # 每组独立 walk-forward 建模（组内 label=组周期），预测分数在组合层融合。
    # 融合权重（--blend-weight）：equal=等权 1/N；icir=按已产出历史 OOS 滚动
    # 估计（首折回退等权，时序诚实）；融合行缺失部分组时按在场组权重重归一。
    if args.split_models:
        from alphaagent.factor.stacking.split_fusion import (
            blend_group_scores,
            per_frequency_payload,
            train_frequency_model,
        )

        assert split_state is not None
        group_results = []
        for key, ds in split_state["group_datasets"].items():
            gr = train_frequency_model(
                ds, date_series, folds, kinds=kinds,
                first_oos=first_oos,
                group_members=split_state["groups"][key],
                lgbm_objective=args.lgbm_objective,
            )
            group_results.append(gr)
            print(f"频段组 {key}（label={gr.label_days}d，入模 {len(ds.feature_names)} 个）：")
            for sub_kind, rep in gr.fold_metrics.items():
                for r in rep:
                    ic = r.get("ic_mean")
                    print(f"  [{sub_kind}] OOS {r['oos_start']}~{r['oos_end']}: "
                          f"n_train={r['n_train']} IC={ic if ic is None else round(ic, 4)} "
                          f"{'SKIP' if r.get('skipped') else ''}")
            for sub_kind, fw in gr.feature_weights.items():
                top = "、".join(f"{x['name']}({x['weight']:.1%})" for x in fw[:3])
                print(f"  [{sub_kind}] 权重 Top3: {top}")
            ooc = gr.oos_ic
            print(f"  组 OOS（对 {gr.label_days}d label）："
                  f"IC={_fmt(ooc['ic_mean']) if ooc else 'None'} "
                  f"ICIR={_fmt(ooc['ic_ir']) if ooc else 'None'}")
            _emit_event(
                out_dir,
                "ml_frequency_group_done",
                title=f"频段组 {key} 拟合完成",
                group=key,
                label_days=gr.label_days,
                n_features=len(ds.feature_names),
                oos_ic=ooc,
            )
        stacked, blend_diag = blend_group_scores(
            group_results, folds, date_series, first_oos=first_oos,
            blend_weight=args.blend_weight, blend_label_days=args.label_days,
        )
        fused_label = forward_return_label(panel, args.label_days)
        fused_ic = _blended_oos_ic(stacked, fused_label, dts, first_oos,
                                   horizon_days=args.label_days)
        if fused_ic:
            print(f"融合后统一节拍（{args.label_days}d）OOS（未平滑预览，平滑后以 report.oos_ic_blended 为准）："
                  f"IC={_fmt(fused_ic['ic_mean'])} ICIR={_fmt(fused_ic['ic_ir'])} "
                  f"n_days={fused_ic['n_days']}")
        for fw_row in blend_diag["fold_weights"]:
            ws = "、".join(f"{k}={v:.3f}" for k, v in fw_row["weights"].items())
            fb = f"（{fw_row['fallback']}）" if fw_row["fallback"] else ""
            print(f"  融合权重 {fw_row['oos_start']}~{fw_row['oos_end']}: {ws}{fb}"
                  f"{_blend_legs_note(fw_row)}")
        split_state.update({
            "group_results": group_results,
            "blend_diag": blend_diag,
            "per_frequency": per_frequency_payload(
                group_results, blend_diag,
                blend_label_days=args.label_days, blend_weight=args.blend_weight,
            ),
        })
        fold_reports = {}  # 顶层留空；逐组折指标在 report.per_frequency.groups.<k>
        feature_weights = {}
        feature_contribution = {}
    else:
        for kind in kinds:
            print(f"训练 {kind} …")
            pred, report, feat_w, feat_c = fit_predict_walkforward(
                dataset.feature_matrix, dataset.label, date_series, folds, kind=kind,
                feature_names=dataset.feature_names, label_horizon=args.label_days,
                train_day_mask=dataset.sampled_day_mask, n_seeds=args.n_seeds,
                sample_weight=sample_weight_for_train,
                train_target=dataset.train_target,
                lgbm_objective=args.lgbm_objective,
            )
            model_outputs[kind] = pred
            fold_reports[kind] = report
            if feat_w:
                feature_weights[kind] = feat_w
                top = "、".join(f"{x['name']}({x['weight']:.1%})" for x in feat_w[:5])
                print(f"  权重 Top5: {top}")
            if feat_c:
                feature_contribution[kind] = feat_c
                top_c = "、".join(
                    f"{x['name']}({x['ic_drop']:+.4f})" if x.get("ic_drop") is not None
                    else f"{x['name']}(未测到)"
                    for x in feat_c[:5]
                )
                print(f"  置换贡献 Top5: {top_c}{_contrib_rel_note(feat_c)}")
                dd_drags = [x for x in feat_c if x.get("dd_impact") is not None]
                if dd_drags:
                    worst = min(dd_drags, key=lambda x: x["dd_impact"])
                    if worst["dd_impact"] < 0:
                        print(f"  回撤拖累最重: {worst['name']}（打乱后回撤收窄 "
                              f"{abs(worst['dd_impact']) * 100:.1f}%，剔除候选）")
            for r in report:
                ic = r.get("ic_mean")
                print(f"  OOS {r['oos_start']}~{r['oos_end']}: n_train={r['n_train']} "
                      f"IC={ic if ic is None else round(ic, 4)} "
                      f"{'SKIP' if r.get('skipped') else ''}")

            _emit_event(
                out_dir,
                "ml_fold_progress",
                title=f"{kind.upper()} 拟合完成",
                kind=kind,
                fold_reports=report,
                feature_weights=(feat_w or [])[:15],
                feature_contribution=(feat_c or [])[:15],
            )

        # 组合分数：多模型 OOS 预测取平均（折内无 in-sample 污染）
        if not is_simple_scheme:
            usable = [model_outputs[k] for k in kinds if np.isfinite(model_outputs[k]).any()]
            if not usable:
                print("所有模型折均被跳过（样本不足），无组合分数可产出。")
                sys.exit(1)
            stacked = np.nanmean(np.column_stack(usable), axis=1).astype(np.float32)
        else:
            # 简单加权组合：不拟合模型。三种方案的符号/权重由各折 train 段按规则
            # 滚动估计（fit_scheme_compare_scores），此处直接取用户选定的方案分数。
            from alphaagent.factor.stacking.model import fit_scheme_compare_scores

            print(f"简单加权组合（{SCHEME_LABELS[args.scheme]}）："
                  f"权重由各折 train 段滚动估计，无模型拟合 …")
            _scheme_all = fit_scheme_compare_scores(
                dataset.feature_matrix, dataset.label, date_series, folds
            )
            stacked = _scheme_all[args.scheme].copy()
            fold_reports = {}
            feature_weights = {}
            feature_contribution = {}

    # ⑤b 组合分数平滑：尾随 WMA（gate/报告/pred 全部消费平滑后分数）
    smooth_n = args.score_smooth if args.score_smooth > 0 else args.label_days
    if smooth_n > 1:
        stacked = wma_smooth_scores(stacked, panel, smooth_n)
        print(f"组合分数平滑：尾随线性 WMA-{smooth_n}（0=自动取持有天数）")
    else:
        print("组合分数平滑：关闭（--score-smooth 1）")
    score_smooth_used = smooth_n

    # ⑤c 真样本外池（差距盘点 P0-1 / docs §70.239）：把各折 OOS 分数**拼成一条序列**。
    # 修前 `report` 只有折内指标（`fold_metrics[*].ic_mean`），而「折内指标的平均」与
    # 「跨折拼接后的读数」不是同一个量：折长不等时前者等权、后者按天加权；更重要的是
    # 折内平均让每折的 IC 先各自算完再平均，噪声小、天数多的折贡献被压掉。
    # 这里只负责**产出池子并守住合法性**（每行必须晚于本折 train_end），读数在
    # `oos_pool_summary` 里算；不改变任何折生成与训练路径 ⇒ 历史 run 逐位不变。
    oos_pool_df, oos_pool_mask = build_oos_pool(stacked, panel, folds)
    if oos_pool_df is not None and len(oos_pool_df):
        _pool_path = out_dir / "oos_pool.parquet"
        oos_pool_df.to_parquet(_pool_path, index=False)
        print(
            f"真样本外池：{len(oos_pool_df)} 行 / {oos_pool_df['date'].nunique()} 天 / "
            f"{int(oos_pool_df['fold_id'].nunique())} 折（切出 {len(folds)} 折）/ "
            f"区间 {oos_pool_df['date'].min().date()}~"
            f"{oos_pool_df['date'].max().date()} ⇒ {_pool_path.name}"
        )
    else:
        print("真样本外池：无有效 OOS 行（所有折都被跳过）")

    # ⑤b-2 有效折数（缺陷 LE，docs §70.202）：切出来的折不等于出过读数的折。
    # `walk_forward_splits` 在数据右端会切出退化折——面板终点正落折边界时最后
    # 一折 OOS 只有 1 个交易日（实例：oos_start == oos_end == 2024-12-31），而那
    # 一天的标签尚未成熟 ⇒ 该折被 `fit_predict_walkforward` 标 skipped、不出任何
    # OOS 预测。历史口径把 `len(folds)` 当折数（report.folds / gate n_folds /
    # `min_folds>=2`），于是「实际 1 折」的 run 顶着「2 折」过关，而 docs §50 的
    # 污染证据正是按折数=1 统计的（folds=1 折级 IC 中位 −0.0310、1/8 为正；
    # folds>=2 的 317 条 +0.0683、84/86 为正）。
    from alphaagent.factor.stacking.model import count_effective_folds

    _fr_lists: list[list] = []
    if args.split_models:
        for _gr in ((split_state or {}).get("group_results") or []):
            _fr_lists.extend(list((getattr(_gr, "fold_metrics", None) or {}).values()))
    else:
        _fr_lists.extend(list(fold_reports.values()))
    if not _fr_lists:
        # 简单加权方案不拟合模型（fit_scheme_compare_scores 只按折内 train 段估权），
        # 没有折级报告 ⇒ 用「该折 OOS 日期上有多少有限分数」兜底，不假装有效。
        _dts_s = pd.Series(date_series)
        _fin = np.isfinite(stacked)
        _fr_lists = [[
            {
                "n_train": 1,
                "n_oos": int((_fin & _dts_s.isin(_f.oos_dates).to_numpy()).sum()),
                "n_days": int(_dts_s[(_fin & _dts_s.isin(_f.oos_dates).to_numpy())].nunique()),
            }
            for _f in folds
        ]]
    fold_diag = count_effective_folds(folds, _fr_lists)
    print(
        f"折数：切出 {fold_diag['generated']} 折，有效 {fold_diag['effective']} 折"
        + (
            "（退化折：" + "；".join(
                f"第{d['index']}折 {d['oos_start']}~{d['oos_end']}"
                f"（OOS {d['oos_days']} 日，n_train={d['n_train']}，{d['reason']}）"
                for d in fold_diag["degenerate"]
            ) + "）"
            if fold_diag["degenerate"] else ""
        )
    )
    if fold_diag["effective"] < fold_diag["generated"]:
        print(
            f"  ⚠ 有效折数 {fold_diag['effective']} < 切出折数 {fold_diag['generated']}："
            f"gate 的 n_folds 与 min_folds 门槛按**有效折**判（缺陷 LE），"
            f"退化折不提供任何 OOS 读数，不能计入折数。"
        )

    # ⑤c 不挑全上对照（D 族，仅 ML 模式且非分频）：等权/ICIR/HRP 简单投票 vs 学习加权
    #     权重只由各折 train 段估计（与模型拟合同等信息量）；方案分数同样平滑
    #     后在同一 OOS 行集上与 stacked 对照。分频模式各组独立成集，无统一
    #     特征矩阵可对照，跳过。
    scheme_compare = None
    if not is_simple_scheme and not args.split_models:
        from alphaagent.factor.stacking.model import fit_scheme_compare_scores, scheme_compare_report

        print("不挑全上对照（等权 / ICIR / HRP 简单投票）…")
        scheme_scores = fit_scheme_compare_scores(dataset.feature_matrix, dataset.label, date_series, folds)
        if smooth_n > 1:
            for _sn in scheme_scores:
                scheme_scores[_sn] = wma_smooth_scores(scheme_scores[_sn], panel, smooth_n)
        scheme_compare = scheme_compare_report(
            scheme_scores, stacked, dataset.label, date_series,
            first_oos=first_oos, label_horizon=args.label_days,
        )
    for _sc in (scheme_compare or {}).get("schemes", []):
        if _sc["scheme"] == "stacked":
            print(f"  [当前组合] OOS IC={_fmt(_sc.get('ic_mean'))} ICIR={_fmt(_sc.get('ic_ir'))} "
                  f"Sharpe={_sc.get('oos_sharpe')} 回撤={_sc.get('oos_max_drawdown')}")
        else:
            gap = _sc.get("ic_gap")
            print(f"  [{_sc['label']}] OOS IC={_fmt(_sc.get('ic_mean'))} ICIR={_fmt(_sc.get('ic_ir'))} "
                  f"Sharpe={_sc.get('oos_sharpe')} 回撤={_sc.get('oos_max_drawdown')} "
                  f"IC−组合={_fmt(gap) if gap is not None else 'None'}")

    # ⑥ 衰减对照表（幸存者偏差量化）
    print("衰减对照表（mining 窗口 IC vs OOS IC）…")
    from alphaagent.factor.ingest import materialize_factor

    if args.split_models:
        assert split_state is not None
        decay = []
        for key, ds in split_state["group_datasets"].items():
            group_rows = []
            for entry in ds.entries:
                try:
                    values = np.asarray(
                        materialize_factor(entry.expr, panel, cache=cache).values, dtype=np.float32
                    )
                    group_rows.append((entry, values))
                except Exception:
                    continue
            for row in decay_table(
                group_rows, panel, ds.label,
                mining_end=mining_end, decay_months=args.decay_months,
                horizon_days=gr.label_days,
            ):
                row["frequency"] = key  # 该因子的衰减对照按本组 label horizon 计
                decay.append(row)
        for row in decay:
            print(f"  [{row['frequency']}] {row['name']:28s} "
                  f"mining={_fmt(row['ic_mining'])} oos={_fmt(row['ic_oos'])} "
                  f"保留比={_fmt(row['decay_ratio'])}{_decay_note(row)}")
    else:
        materialized_for_decay = []
        for entry in dataset.entries:
            try:
                values = np.asarray(materialize_factor(entry.expr, panel, cache=cache).values, dtype=np.float32)
                materialized_for_decay.append((entry, values))
            except Exception:
                continue
        decay = decay_table(
            materialized_for_decay, panel, dataset.label,
            mining_end=mining_end, decay_months=args.decay_months,
            horizon_days=args.label_days,
        )
        for row in decay:
            print(f"  {row['name']:32s} mining={_fmt(row['ic_mining'])} oos={_fmt(row['ic_oos'])} "
                  f"保留比={_fmt(row['decay_ratio'])}{_decay_note(row)}")

    # ⑦ engine_gate 裁决（OOS 段，周调仓口径）
    gate_result = None
    # 超参敏感性表（docs §70.241 / P0-5）：缺省 None = 没跑（= 没量），报告段照常读这个键。
    sensitivity_meta = None
    # 门禁未跑（--no-gate / production）时报告段仍会引用这两个键：原实现只在 if 分支里赋值
    # ⇒ `--no-gate` 走到报告构造会 NameError。这里兜底成 None（= 没量），不是 0。
    gate_resolution = None
    gate_significance = None
    first_oos = pd.Timestamp(folds[0].oos_dates.min())  # 已在折生成后赋值，此处保持原位兜底（同一值）
    if not args.no_gate and args.eval_mode != "production":
        from alphaagent.factor.mining.engine_gate import run_engine_gate, turnover_fields

        policy = default_research_spec(args.modes[0])["delivery_policy"]["production"]["engine_gate"]
        # 执行参数来源（盲测隔离纪律 v2）：
        # 若显式传 --exec-params（select_ml_exec_params.py 在 train/val 段锁定的参数），
        # 以锁定值为准；否则回落到 --gate-selection-pct/--gate-top-n（或默认先验口径）。
        # 盲测段只做最终一次裁决，其结果永不回调参数。
        if args.exec_params:
            try:
                ep_path = Path(args.exec_params)
                ep = json.loads(ep_path.read_text(encoding="utf-8"))
                policy = {**policy, "selection_mode": "top_pct",
                          "selection_pct": float(ep["selection_pct"]),
                          "freq": str(ep.get("freq") or policy.get("freq"))}
                print(f"执行参数来自 train/val 段锁定文件 {ep_path}："
                      f"pct={ep['selection_pct']}, freq={policy.get('freq')}"
                      f"（盲测段结果不回调参数）")
            except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
                print(f"警告：读取 --exec-params {args.exec_params} 失败（{exc}），回落命令参数")
        elif args.gate_top_n is not None:
            policy = {**policy, "selection_mode": "top_n", "top_n": args.gate_top_n}
        else:
            policy = {**policy, "selection_mode": "top_pct", "selection_pct": args.gate_selection_pct}
        # 盲测隔离纪律（2026-09-12 修正）：门禁资金固定散户口径 GATE_CAPITAL（10 万），
        # 不做资金联动放大——组合宽度买不起一手是真实可交易性约束，不是参数问题。
        # --gate-capital 仅作为显式覆盖保留（高阶用途），默认绝不偏离 10 万。
        capital = float(args.gate_capital) if args.gate_capital is not None else trading_config.GATE_CAPITAL
        policy = {**policy, "capital": capital}
        # 流动性分位下限：显式传参才覆盖（缺省保持引擎默认，不改变既有门禁口径）
        if args.gate_amount_q is not None:
            policy = {**policy, "amount_q": float(args.gate_amount_q)}
        # 调仓频率覆盖（缺陷 DV，docs §70.25）：research spec 里 technical 的 freq=daily 会
        # 静默盖掉 trading_config.GATE_FREQ="weekly"，所以「不给参数」= 日频，不是周频。
        # 显式传才改；不改时 policy 与历史 run 完全一致（可回溯比对）。
        if args.gate_freq is not None:
            policy = {**policy, "freq": str(args.gate_freq)}
        # 硬换手上限（docs §70.32 / 缺陷 DZ）：显式传才覆盖，不改时与历史 run 逐位一致。
        if args.gate_max_swaps is not None:
            policy = {**policy, "max_swaps": int(args.gate_max_swaps)}
        # 选股池 ST 口径（docs §70.109 / 缺陷 GG）：缺省剔 ST（=生产名单口径），
        # `--gate-keep-st` 显式回退到旧口径。两个方向都写进 policy，不靠引擎兜底，
        # 这样 report 的 ruler 与 policy 一定说同一件事。
        policy = {**policy, "exclude_st": not bool(args.gate_keep_st)}
        # 可买板块集合（docs §70.131 / 缺陷 HD）：缺省走配置中心默认（"main"），
        # 两个方向都显式写进 policy，不靠引擎兜底 —— 与 exclude_st 同一处理，
        # 这样 report 的 ruler 与 policy 一定说同一件事。
        _gate_board = str(args.gate_board or trading_config.GATE_BOARD)
        policy = {**policy, "board": _gate_board}
        sel_desc = (
            f"Top-N={policy['top_n']}" if policy["selection_mode"] == "top_n"
            else f"top {policy['selection_pct'] * 100:.2f}%"
        )
        print(f"engine_gate（{first_oos.date()} ~ {end.date()}，freq={policy.get('freq')}，"
              f"{sel_desc}，capital={capital:,.0f}）…")
        gate_result = run_engine_gate(
            panel, stacked, val_start=str(first_oos.date()), val_end=str(end.date()), policy=policy,
            # 口径来源标签（docs §37/§39）。ML gate 是独立裁决链路：freq=daily、
            # selection_pct=ML_GATE_SELECTION_PCT、capital=GATE_CAPITAL，与单因子
            # submit（weekly / 0.001）不是同一把尺，不能与 submit 数字裸比。
            ruler_source="ml_gate",
            ruler_extra={
                "gate_amount_q_arg": args.gate_amount_q,
                "gate_top_n_arg": args.gate_top_n,
                "gate_freq_arg": args.gate_freq,
                "gate_max_swaps_arg": args.gate_max_swaps,
                "gate_capital": capital,
                "isolation": str(args.isolation),
                "eval_mode": str(args.eval_mode),
                # 缺陷 CR：口径的两大放大器（§36 实测物化 23.79pp / ST mask
                # 12.78pp）必须落盘，否则 ruler_source 只说"来自 ML 链路"，
                # 说不出差在哪一项、也就无法与其他链路对比。
                # 本链路用 materialize_factor(:1133/:1152) 对整段 panel 求值
                # ⇒ full；全文件无 _st_mask_values 调用 ⇒ st_mask=False
                # （底层因子表达式取原始值，不在此处施加 ST 掩码）。
                "st_mask": False,
                "materialize": "full",
                # 选股池是否剔 ST（docs §70.109 / 缺陷 GG）：`st_mask` 说的是
                # 「因子表达式有没有施加 ST 掩码」（本链路 False = 原始分），
                # 与「引擎会不会买 ST」是两件事——后者由这个标签说明。
                "exclude_st": not bool(args.gate_keep_st),
                # 可买板块集合（docs §70.131 / 缺陷 HD）：`gate_board_arg` 记「用户传了什么」
                # （None = 用配置中心默认），`board` 记「实际生效的口径」——两者都要有，
                # 否则「缺键」与「显式 main」在 report 里不可区分（纪律 CQ/CR）。
                "gate_board_arg": args.gate_board,
                "board": _gate_board,
                # 折数口径（缺陷 LE，docs §70.202）：`n_folds` 从此是**有效折数**
                # （出过 OOS 预测的折），切出来的折数单独留档。两者都不缺，
                # 才能事后看出「2 折里有 1 折是退化折」这种折数造假。
                "n_folds_generated": fold_diag["generated"],
                "folds_effective": fold_diag["effective"],
                "fold_degenerate": fold_diag["degenerate"],
                "fold_thin": fold_diag["thin"],
            },
            # 净值序列落盘（docs §42.4，缺陷 BE）：历史 88 个 report.json 零个
            # 存 nav，导致换判据必须全量重跑、且无法做「同一批 run 在不同判据下
            # 的对比」。这里存一份 parquet（date/nav/bench，183 天约 5 KB），
            # 以后所有口径分析都在落盘产物上重算，永不重跑。
            nav_out_path=out_dir / "nav.parquet",
            # 折数入档 + 折数下限（docs §50，缺陷 CA）。从 88 个 report 的
            # fold_metrics 抽出 325 条 fold 级 OOS IC，按折数拆开是断崖：
            # folds=1 IC 中位 −0.0310（1/8 为正），folds>=2 的 317 条 +0.0683
            # （84/86 为正）。成因（§50.3）：`--train-months 18` 吃掉 638 天里的
            # 550 天，只剩 88 天，连一个完整 6 个月折都不到 —— 2026-10 那批
            # blind_* run 全是这样，测出净 alpha −48%，被读成「策略失效」，
            # 实际是单期 29~63 个交易日的 IC 估计标准误（≈0.13）比 IC 本身
            # 大一个量级。默认值已由 18 改为 12（272 天 ⇒ 2 折）。
            #
            # **缺陷 LE（docs §70.202）**：这里原先是 `n_folds=len(folds)`，数的是
            # **切出来的折**。数据右端切出的退化折（OOS 只有 1 个交易日、标签未成熟、
            # 不出任何预测）会把它抬高，于是「实际 1 折」的 run 顶着 `min_folds=2`
            # 过关。现在传**有效折数**（出过 OOS 预测的折），切出折数留在
            # `ruler.n_folds_generated`，退化折明细在 `ruler.fold_degenerate`。
            n_folds=fold_diag["effective"],
        )
        # 超参敏感性表（docs §70.241 / P0-5）：门禁跑完立刻用**同一份** stacked 分数、
        # 同一 val 窗口、同一执行口径逐臂重跑，产出「参数 × 读数」表，并与 PBO 绑在
        # 同一个 (T, M) 矩阵上。缺省两个参数都空 ⇒ 完全不出这一步（历史 run 逐位不变）。
        _sens_tops = _parse_csv(args.sensitivity_top_n, int)
        _sens_bands = _parse_csv(args.sensitivity_bands, float)
        if _sens_tops or _sens_bands:
            sensitivity_meta = run_sensitivity_grid(
                panel=panel, scores=stacked,
                val_start=str(first_oos.date()), val_end=str(end.date()),
                base_policy=policy, out_dir=out_dir,
                top_ns=_sens_tops, bands=_sens_bands, fold_diag=fold_diag)
        gm = gate_result.get("metrics") or {}
        print(f"gate passed={gate_result.get('passed')} fail_reasons={gate_result.get('fail_reasons')}")
        # 换手读数带口径（缺陷 GS，docs §70.120）：修前这里打的是
        # `turnover=avg_daily_turnover`，而那个键是**每次调仓**的单边换手——
        # 头条一行把周频 run 的 0.53 与日频 run 的 0.16 摆在同一列，读成「周频更费 3.3 倍」，
        # 按日频口径其实是 0.1110 vs 0.1615（方向相反）。日频是门槛刻度，调仓是成本刻度，
        # 两个都打，旧键留作回溯。
        _tf = turnover_fields(gate_result.get("diagnostics") or {})
        print(
            f"  excess_annual={gm.get('excess_annual')} excess_sharpe={gm.get('excess_sharpe')} "
            f"daily_overlap={gm.get('daily_overlap')} "
            f"turnover_per_day={_tf['avg_daily_side_turnover']} "
            f"turnover_per_rebalance={_tf['avg_rebalance_side_turnover']} "
            f"turnover_legacy={_tf['avg_daily_turnover']}({_tf['turnover_caliber']})"
        )
        # 组合层读数有没有分辨力（缺陷 DQ 的同型件，docs §70.25）。历史 86 个 run 实测
        # 84/86 的 |z|<2 —— 换句话说「效果太差」这句话在过去一直是从噪声里读出来的。
        # 这里只打印 + 落盘，不参与 passed（passed 语义已够乱，不再加一票）。
        _res_days = gm.get("nav_days")
        if not _res_days:
            _w = gate_result.get("window") or {}
            try:
                from datetime import date as _date
                _res_days = max((_date.fromisoformat(str(_w["end"])) - _date.fromisoformat(str(_w["start"]))).days * 244.0 / 365.25, 0.0)
            except (KeyError, ValueError):
                _res_days = 0
        # σ 的来源（§70.57，缺陷 EH）：旧法用 annual_return/sharpe 反解 σ，分子是几何
        # 年化、分母是算术夏普，口径不同源——实测同一批 run 反解出 6.2%~73.6% 的波动，
        # 而净值真实波动恒在 ~30%，SE 与 z 跟着整体失真（z 可差 3.5 倍）。
        # 有净值序列就用超额序列的真实波动；读不到才退回旧法（并打可见告警，纪律⑭）。
        _sigma_real = None
        _nav_path = (gate_result.get("diagnostics") or {}).get("nav_path")
        if _nav_path:
            try:
                import pandas as _pd
                _navdf = _pd.read_parquet(_nav_path)
                _sigma_real = _resolution.excess_sigma_ann(_navdf["nav"], _navdf["bench"])
            except Exception as _exc:  # noqa: BLE001
                print(f"  [warn] 分辨率 σ 读净值失败，退回 ann/sharpe 反解：{type(_exc).__name__}: {_exc}")
        else:
            print("  [warn] 分辨率 σ 缺净值序列（nav_path 未落盘），退回 ann/sharpe 反解（混合口径）")
        gate_resolution = _resolution.resolution_stats(
            annual_return=gm.get("annual_return") or 0.0,
            sharpe=gm.get("sharpe") or 0.0,
            n_days=float(_res_days or 0),
            excess_annual=gm.get("excess_annual"),
            sigma_ann=_sigma_real,
        )
        print("  " + _resolution.format_line(gate_resolution, label="组合超额分辨率"))
        # 多重比较校正（缺陷 DW，docs §70.26）：DU 只判「这一条能不能读」，DW 判
        # 「看了 N 个挑最好的还能不能读」。`--dsr-trials N` = 这批实验一共跑过多少个，
        # `--dsr-sr-std` = 这些试验年化夏普的标准差（Bailey 框架里的 σ_SR）。
        # 不给 `--dsr-trials` 就不算（同 DU 纪律：新判据先当记录量，不进 passed）。
        if args.dsr_trials:
            gate_significance = _significance.deflated_sharpe(
                sr_annual=gm.get("excess_sharpe") or 0.0,
                t_years=gate_resolution.get("t_years") or 0.0,
                n_trials=float(args.dsr_trials),
                n_trials_effective=getattr(args, "dsr_trials_n_eff", None),
                sr_std_annual=float(args.dsr_sr_std or 0.0),
                mean_sharpe_annual=float(args.dsr_mean_sharpe or 0.0),
            )
            print("  " + _significance.format_line(gate_significance, label="超额夏普显著性"))
        _emit_event(
            out_dir,
            "ml_gate_evaluated",
            title="engine_gate 门禁回测完成",
            passed=gate_result.get("passed"),
            metrics=gm,
            fail_reasons=gate_result.get("fail_reasons") or [],
        )

    # ⑦b 累积子集曲线（可选）：按置换贡献降序 Top-k 逐级重训，
    #     回答"加到第几个因子后边际收益归零、最优小组合是多少个"
    subset_curve = None
    subset_summary = None
    if args.subset_curve and feature_contribution:
        from alphaagent.factor.stacking.model import (
            cumulative_subset_curve,
            format_subset_curve,
            summarize_subset_curve,
        )

        ranked_names = [x["name"] for x in feature_contribution.get(kinds[0]) or []]
        if ranked_names:
            print(f"累积子集曲线（{len(ranked_names)} 个特征按置换贡献排序，2×{len(ranked_names)} 次拟合）…")
            subset_curve = cumulative_subset_curve(
                dataset.feature_matrix, dataset.label, date_series, folds,
                ranked_names=ranked_names, feature_names=dataset.feature_names,
                kinds=kinds, first_oos=first_oos, label_horizon=args.label_days,
                train_day_mask=dataset.sampled_day_mask,
                progress=lambda msg: print(" ", msg, flush=True),
            )
            # 读侧小结（缺陷 OE，§70.270）：修前这里内联五行，`max(blended)` 直接挑最优
            # 规模、`valid[-1]` 当全量、`best` 在 `valid` 空而 `risk_valid` 非空时抛
            # NameError，且从不说这条曲线的融合口径不是报告的 `--blend-weight`。
            subset_summary = summarize_subset_curve(subset_curve)
            for _line in format_subset_curve(subset_summary):
                print("  " + _line)

    # ⑦c 多路径对照（可选）：折边界平移后整条路径重训，报告 OOS 指标分布
    multi_path = None
    extra_shifts = [int(s.strip()) for s in args.multi_path_shifts.split(",") if s.strip()]
    extra_shifts = [s for s in extra_shifts if s]
    if extra_shifts and not is_simple_scheme:
        from alphaagent.factor.stacking.model import _portfolio_risk_metrics

        def _path_metrics(score: np.ndarray, p0):
            m = (pd.Series(dts) >= pd.Timestamp(p0)) & np.isfinite(score) & np.isfinite(dataset.label)
            m = m.to_numpy()
            if m.sum() < 20:
                return None
            ic = daily_spearman_ic(score[m], dataset.label[m], pd.Series(dts[m]))
            risk = _portfolio_risk_metrics(
                score[m], dataset.label[m], pd.Series(dts[m]), horizon_days=args.label_days
            )
            if not len(ic):
                return None
            sd = float(ic.std(ddof=1))
            return {
                "ic_mean": round(float(ic.mean()), 6),
                "ic_ir": round(float(ic.mean() / sd), 4) if len(ic) > 2 and sd > 1e-12 else None,
                "oos_sharpe": risk.get("oos_sharpe"),
                "oos_max_drawdown": risk.get("oos_max_drawdown"),
                "n_days": int(len(ic)),
            }

        print(f"多路径对照（额外平移 {extra_shifts} 个月，{len(extra_shifts)} 条路径，各重训 {kinds}）…")
        path_rows: list[dict] = []
        for shift in extra_shifts:
            if holdout_mode:
                pfolds: list = []
                for bump in (0, 1, 2, 3):
                    pfolds = walk_forward_splits(
                        dts, train_start=wf_train_start, train_months=base_months + bump,
                        step_months=args.step_months, purge_days=max(args.purge_days, args.label_days),
                        embargo_days=args.embargo_days,
                        shift_months=shift,
                    )
                    p0 = pd.Timestamp(pfolds[0].oos_dates.min()) if pfolds else None
                    if p0 is not None and p0 >= mining_end:
                        break
                if pfolds and pd.Timestamp(pfolds[0].oos_dates.min()) >= mining_end:
                    pfolds = [f for f in pfolds if pd.Timestamp(f.oos_dates.min()) >= mining_end]
            else:
                pfolds = walk_forward_splits(
                    dts, train_start=mining_end, train_months=args.train_months,
                    step_months=args.step_months, purge_days=max(args.purge_days, args.label_days),
                        embargo_days=args.embargo_days,
                    shift_months=shift,
                )
            if not pfolds:
                print(f"  平移 {shift} 个月：无可用折（干净段不足），跳过")
                continue
            p_outs: dict[str, np.ndarray] = {}
            for kind in kinds:
                p, _rep, _w, _c = fit_predict_walkforward(
                    dataset.feature_matrix, dataset.label, date_series, pfolds, kind=kind,
                    feature_names=dataset.feature_names, label_horizon=args.label_days,
                    train_day_mask=dataset.sampled_day_mask, n_seeds=args.n_seeds,
                    sample_weight=sample_weight_for_train,
                    train_target=dataset.train_target,
                    lgbm_objective=args.lgbm_objective,
                )
                p_outs[kind] = p
            usable = [p_outs[k] for k in kinds if np.isfinite(p_outs[k]).any()]
            if not usable:
                continue
            import warnings as _warnings

            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore", category=RuntimeWarning)
                ps = np.nanmean(np.column_stack(usable), axis=1).astype(np.float32)
            if smooth_n > 1:
                ps = wma_smooth_scores(ps, panel, smooth_n)
            p0 = pfolds[0].oos_dates.min()
            mm_p = _path_metrics(ps, p0)
            mm_base = _path_metrics(stacked, p0)  # 同一窗口上的主路径口径，保证可比
            if mm_p is None:
                continue
            gap = (mm_p["ic_mean"] - mm_base["ic_mean"]) if mm_base else None
            row = {
                "shift_months": shift,
                "folds": len(pfolds),
                "oos_start": str(p0.date()),
                "oos_end": str(pfolds[-1].oos_dates.max().date()),
                **mm_p,
                "ic_gap_vs_main": round(gap, 6) if gap is not None else None,
            }
            path_rows.append(row)
            print(f"  平移 {shift} 个月 [{row['oos_start']} ~ {row['oos_end']}] {len(pfolds)} 折："
                  f"IC={_fmt(mm_p['ic_mean'])} ICIR={_fmt(mm_p['ic_ir'])} "
                  f"Sharpe={mm_p['oos_sharpe']} 回撤={mm_p['oos_max_drawdown']} "
                  f"IC−主路径={_fmt(gap) if gap is not None else 'None'}")
        if path_rows:
            ics = [r["ic_mean"] for r in path_rows if r.get("ic_mean") is not None]
            shp = [r["oos_sharpe"] for r in path_rows if r.get("oos_sharpe") is not None]
            multi_path = {
                "shifts": extra_shifts,
                "paths": path_rows,
                "aggregate": {
                    "ic_min": round(min(ics), 6) if ics else None,
                    "ic_median": round(float(np.median(ics)), 6) if ics else None,
                    "ic_max": round(max(ics), 6) if ics else None,
                    "sharpe_min": round(min(shp), 4) if shp else None,
                    "n_negative_ic": sum(1 for v in ics if v < 0),
                    "n_paths": len(path_rows),
                },
                "note": "同一干净历史换一种折边界切法重训的 OOS 结果。单条路径好不算稳："
                        "若有多条平移路径 IC≤0 或显著低于主路径，说明组合对数据切法敏感，"
                        "结论的可交易性存疑。",
            }
            agg = multi_path["aggregate"]
            print(f"  路径分布：IC [{agg['ic_min']} ~ {agg['ic_max']}] 中位 {agg['ic_median']}，"
                  f"负 IC 路径 {agg['n_negative_ic']}/{agg['n_paths']}")

    # ⑧ 落盘：report + model + pred 通道
    import joblib

    if args.split_models:
        assert split_state is not None
        split_feature_names = sorted({
            n for ds in split_state["group_datasets"].values() for n in ds.feature_names
        })
        split_dropped = [
            {**d, "frequency": key}
            for key, ds in split_state["group_datasets"].items() for d in ds.dropped
        ]
        blended_label = forward_return_label(panel, args.label_days)
        # 逐日 IC 序列落盘（缺陷 NH 欠账，§70.245）：用**本分支实际喂给 IC 的标签**，
        # 让落盘序列与报出来的 z 同源，不靠事后猜口径
        _write_oos_pool_ic(oos_pool_df, oos_pool_mask, stacked, blended_label, dts, out_dir)
        report = {
            "run_id": run_id,
            "eval_mode": args.eval_mode,
            "blind_test_isolated": args.eval_mode == "tuning",
            "mining_end": str(mining_end.date()),
            "time_isolation": time_isolation,
            "panel_start": str(panel_start.date()),
            "panel_end": str(end.date()),
            "label_days": args.label_days,
            "target_transform": args.target_transform,
            "lgbm_objective": args.lgbm_objective,
            "score_smooth": int(score_smooth_used),
            "include_factors": list(args.include_factors) if args.include_factors else None,
            "folds": len(folds),
            # 有效折数（缺陷 LE，docs §70.202）：`folds` 保持「切出来的折数」以
            # 兼容历史 run 的比对口径，`folds_effective` 才是给过 OOS 读数的折数
            # （gate 的 `n_folds` / `min_folds` 用它）。读准入前必须看后者。
            "folds_effective": fold_diag["effective"],
            "fold_diag": fold_diag,
            # train/OOS 实际间隔（§70.238）：required vs actual，判读折的诚实性先看它
            "fold_gap": fold_gap,
            "scheme": args.scheme,
            "scheme_label": SCHEME_LABELS[args.scheme],
            "split_models": True,
            "blend_weight": args.blend_weight,
            "per_frequency": split_state["per_frequency"],
            "feature_names": split_feature_names,
            "dropped": split_dropped,
            # DT 否决判据与判定依据（§70.267 / 缺陷 OB）：缺值行数、切点值、切点并列
            # 与名单一起落盘，否则「为什么剔了这几个」只能靠重跑
            "veto": _veto_diag,
            # 真样本外池读数（P0-1，§70.239）：跨折拼接 ≠ 折内平均，判读用这一格
            "oos_pool": oos_pool_summary(oos_pool_df, oos_pool_mask, stacked, blended_label, dts,
                                         horizon_days=args.label_days),
            # 训练样本权重口径（P0-4，§70.240）：mode=none 时旧行为（逐位不变）；
            # uniqueness 时同时给出 Kish 等效样本量，提醒行数 ≠ 独立观测数
            "sample_weights": sample_weight_meta,
            # 超参敏感性表 + 同源 PBO（P0-5，§70.241）：None = 没跑（不是「跑了没差异」）
            "sensitivity": sensitivity_meta,
            "fold_metrics": None,  # 逐组折指标在 report.per_frequency.groups.<k>.fold_metrics
            "feature_weights": None,
            "feature_contribution": None,
            "subset_curve": None,
            # 子集曲线读侧小结（缺陷 OE，§70.270）：口径/母体/inference 与曲线一起落盘
            "subset_curve_summary": None,
            "decay_table": decay,
            "gate": gate_result,
            # 组合层读数有没有分辨力（§70.25）：T / σ_ann / SE / z。|z|<2 的 run
            # 只能记录、不得用来下「好/差」结论。
            "judgement_resolution": gate_resolution,
            # 多重比较校正（§70.26）：E[max SR] / PSR / DSR / MinTRL。只在传
            # `--dsr-trials` 时有值，同样不参与 passed。
            "judgement_significance": gate_significance,
            "oos_ic_blended": _blended_oos_ic(stacked, blended_label, dts, first_oos,
                                              horizon_days=args.label_days),
            "scheme_compare": None,
            "multi_path": None,
            "screening": screening_summary,
        }
    else:
        # 逐日 IC 序列落盘（缺陷 NH 欠账，§70.245）：非分频分支喂的是 `dataset.label`
        _write_oos_pool_ic(oos_pool_df, oos_pool_mask, stacked, dataset.label, dts, out_dir)
        report = {
            "run_id": run_id,
            "eval_mode": args.eval_mode,
            "blind_test_isolated": args.eval_mode == "tuning",
            "mining_end": str(mining_end.date()),
            "time_isolation": time_isolation,
            "panel_start": str(panel_start.date()),
            "panel_end": str(end.date()),
            "label_days": args.label_days,
            "target_transform": args.target_transform,
            "lgbm_objective": args.lgbm_objective,
            "sample_step_days": args.sample_step_days,
            "score_smooth": int(score_smooth_used),
            "include_factors": list(args.include_factors) if args.include_factors else None,
            "folds": len(folds),
            "folds_effective": fold_diag["effective"],
            "fold_diag": fold_diag,
            # train/OOS 实际间隔（§70.238）：required vs actual，判读折的诚实性先看它
            "fold_gap": fold_gap,
            "scheme": args.scheme,
            "scheme_label": SCHEME_LABELS[args.scheme],
            "feature_names": dataset.feature_names,
            "dropped": dataset.dropped,
            # DT 否决判据与判定依据（§70.267 / 缺陷 OB），与 split 分支同键
            "veto": _veto_diag,
            # 真样本外池读数（P0-1，§70.239）：跨折拼接 ≠ 折内平均，判读用这一格
            "oos_pool": oos_pool_summary(oos_pool_df, oos_pool_mask, stacked, dataset.label, dts,
                                         horizon_days=args.label_days),
            # 训练样本权重口径（P0-4，§70.240）：mode=none 时旧行为（逐位不变）
            "sample_weights": sample_weight_meta,
            # 超参敏感性表 + 同源 PBO（P0-5，§70.241）：None = 没跑（不是「跑了没差异」）
            "sensitivity": sensitivity_meta,
            "fold_metrics": fold_reports,
            "feature_weights": feature_weights,
            "feature_contribution": feature_contribution,
            "subset_curve": subset_curve,
            # 子集曲线读侧小结（缺陷 OE，§70.270）：`best_k` 不带母体与 z 时会被当成
            # 「砍到几个因子」的依据，所以口径与 inference 必须与曲线一起落盘
            "subset_curve_summary": subset_summary,
            "decay_table": decay,
            "gate": gate_result,
            "judgement_resolution": gate_resolution,
            "judgement_significance": gate_significance,
            "oos_ic_blended": _blended_oos_ic(stacked, dataset.label, dts, first_oos,
                                              horizon_days=args.label_days),
            "scheme_compare": scheme_compare,
            "multi_path": multi_path,
            "screening": screening_summary,
        }
    if args.llm_assist:
        report["llm_recommendation"] = llm_recommendation_meta  # None=回退全量；否则含名单摘要/指纹/是否复用

    # ⑨ served model 固化：训练/推理分离的关键产物——每日推理只加载它，不再重训。
    # 拟合口径 = 截至训练日的全部有效行（不受 walk-forward 折限制），与报告里的
    # OOS 指标（每折只用过去训练）是两条独立口径：报告负责评估，served 负责上线。
    served_model_path: Path | None = None
    if args.split_models:
        assert split_state is not None
        pf = split_state.get("per_frequency") or {}
        fw_rows = pf.get("fold_weights") or []
        blend_weights = dict(fw_rows[-1]["weights"]) if fw_rows else {}
        try:
            served = fit_served_model(
                split_state["group_datasets"],
                kinds,
                blend_weights=blend_weights,
                blend_label_days=args.label_days,
                smooth_window=score_smooth_used,
                size_neutral=args.size_neutral,
                source_run=run_id,
                n_seeds=args.n_seeds,
                lgbm_objective=args.lgbm_objective,
                target_transform=args.target_transform,
                meta={
                    "eval_mode": args.eval_mode,
                    "n_seeds": args.n_seeds,
                    "panel_start": str(panel_start.date()),
                    "panel_end": str(end.date()),
                    "blend_fallback": fw_rows[-1].get("fallback") if fw_rows else None,
                    # 名义权重喂推理、实际生效权重来自评估口径：两者不等时必须能看见
                    # 差在哪条腿上（缺陷 NW / §70.262）。
                    "blend_effective_weights": (
                        fw_rows[-1].get("effective_weights") if fw_rows else None
                    ),
                    "blend_dropped": fw_rows[-1].get("dropped") if fw_rows else None,
                },
                progress=lambda msg: print(" ", msg, flush=True),
            )
            served_model_path = save_served_model(served, out_dir)
            report["served_model"] = str(served_model_path)
            print(f"served model 已固化：{served_model_path}")
            _emit_event(
                out_dir,
                "ml_served_model_saved",
                title="served model 固化完成",
                message=f"{len(served.groups)} 个频段组 · 训练至 {served.trained_until}",
                path=str(served_model_path),
                trained_until=served.trained_until,
            )
        except Exception as exc:  # noqa: BLE001 — 固化失败不阻断训练主流程
            print(f"[warn] served model 固化失败（训练产物不受影响）：{type(exc).__name__}: {exc}")
    else:
        # 统一架构 serving（2026-11-28）：把统一数据集包成单频段组（键 = 目标节拍）
        # 复用同一 fit_served_model 链路固化——供跨架构模型集成等实验取分数。
        # blend_weights 传 None → fit_served_model 内部回落等权（单组权重恒 1）。
        try:
            served = fit_served_model(
                {f"{args.label_days}d": dataset},
                kinds,
                blend_label_days=args.label_days,
                smooth_window=score_smooth_used,
                size_neutral=args.size_neutral,
                source_run=run_id,
                n_seeds=args.n_seeds,
                lgbm_objective=args.lgbm_objective,
                target_transform=args.target_transform,
                meta={
                    "eval_mode": args.eval_mode,
                    "arch": "unified",
                    "n_seeds": args.n_seeds,
                    "panel_start": str(panel_start.date()),
                    "panel_end": str(end.date()),
                },
                progress=lambda msg: print(" ", msg, flush=True),
            )
            served_model_path = save_served_model(served, out_dir)
            report["served_model"] = str(served_model_path)
            print(f"served model 已固化（unified 单组）：{served_model_path}")
            _emit_event(
                out_dir,
                "ml_served_model_saved",
                title="served model 固化完成",
                message=f"unified 单组 · 训练至 {served.trained_until}",
                path=str(served_model_path),
                trained_until=served.trained_until,
            )
        except Exception as exc:  # noqa: BLE001 — 固化失败不阻断训练主流程
            print(f"[warn] served model 固化失败（训练产物不受影响）：{type(exc).__name__}: {exc}")

    report["scores_scope"] = _scores_scope(
        stacked, panel, folds, args.label_days, folds_effective=fold_diag["effective"]
    )
    # 自报隔离口径 × 产物实际覆盖（§70.157 / 缺陷 FP）：`eval_mode`/`panel_end` 是
    # 标签，fold 的 OOS 与分数区间是产物；两者不一致时下游会把已消费的盲测段当成
    # 从未看过的证据。这里交叉校验并落盘，越界一律打可见告警（纪律 ①）。
    report["isolation_check"] = _isolation_check(panel, stacked, folds, end, args.eval_mode)
    _iso = report["isolation_check"]
    if _iso.get("ok") is False:
        _detail = "；".join(
            f"{k} 到 {v['max']}（越界 {v['over_days']} 天）" for k, v in _iso["violations"].items()
        )
        print(
            f"[warn] 隔离口径与产物不一致：eval_mode={_iso['eval_mode']} "
            f"声明右端 {_iso['panel_end']}，实际 {_detail} ⇒ 本 run 的「盲测段未加载」不成立，"
            f"其 OOS 读数覆盖了隔离线之后的数据（缺陷 FP）"
        )
    # 运行身份参数（§70.264 / 缺陷 NY）：与读数同文件落盘，「照着 report 就能重跑」不再靠外部
    # params.json。放在首次写盘之前，`--llm-assist` 的第二次写盘自动继承。
    report["args"] = _report_args(args)
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    if args.split_models:
        assert split_state is not None
        model_entries = [e for ds in split_state["group_datasets"].values() for e in ds.entries]
        model_feature_names = split_feature_names
    else:
        model_entries = dataset.entries
        model_feature_names = dataset.feature_names
    joblib_payload = {
        "kind": kinds,
        "entries": [e.__dict__ for e in model_entries],
        "feature_names": model_feature_names,
        "label_days": args.label_days,
        "sample_step_days": args.sample_step_days,
        "size_neutral": args.size_neutral,
        "mining_end": str(mining_end.date()),
        "folds": [(str(f.train_dates.min().date()), str(f.train_dates.max().date()),
                   str(f.oos_dates.min().date()), str(f.oos_dates.max().date())) for f in folds],
    }
    if args.split_models:
        assert split_state is not None
        joblib_payload["split_label_days"] = {
            k: int(k[:-1]) for k in split_state["group_datasets"]
        }
    joblib.dump(joblib_payload, out_dir / "model.joblib")
    print(f"报告与模型已写入 {out_dir}")

    # ⑧b LLM 组合说明书（C 族，--llm-assist 开启时）：report.json 已完整落盘
    #     之后才执行，读改写一次。llm_summarize_report 带超时（含重试 ≤40s），
    #     失败只写 llm_summary_error 字段，训练核心交付物（模型/分数/report）
    #     已在前面全部落盘，不受影响。
    if args.llm_assist:
        from alphaagent.core.llm_provider import load_codex_provider
        from alphaagent.factor.stacking.llm_assist import llm_summarize_report

        print("生成 LLM 组合说明书（C）…")
        _emit_event(
            out_dir,
            "agent_thinking",
            title="生成组合说明书",
            content="正在汇总各折 OOS 收益特征与 Gate 实盘指标，撰写组合研判说明书...",
        )
        load_codex_provider()
        try:
            summary = llm_summarize_report(report)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] LLM 说明书生成异常：{exc}")
            summary = None
        if summary:
            report["llm_summary"] = summary
            print(f"组合说明书已写入 report.llm_summary（summary: {summary['summary'][:60]}…）")
            _emit_event(
                out_dir,
                "ml_summary_generated",
                title="组合说明书已生成",
                summary=summary,
            )
        else:
            report["llm_summary_error"] = "生成失败（LLM 不可用或输出不可解析）"
            print("[warn] LLM 说明书生成失败，已写入 llm_summary_error（训练结果不受影响）")
        (out_dir / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
        )

    # pred 通道写入策略：默认仅盲测终审（blind_test，唯一合法推盘分数源）写全局 pred_demo；
    # tuning 研发态默认不写，防止研发分数（右端物理截断至 val_end）覆盖通道上可用的盲测推盘分数。
    # 显式 --write-pred 可强制任意模式写；--no-write-pred 最高优先级强制不写。
    # 合并 feat/ml-serve-pipeline 后：production 模式由 served model + 每日推理脚本
    # （scripts/predict_ml_composite.py）独立出分，本处对 production 不写，职责不重叠。
    should_write_pred = (not args.no_write_pred) and (
        args.write_pred or args.eval_mode == "blind_test"
    )
    if should_write_pred:
        pred_path = Path(args.pred_out) if args.pred_out else (ROOT / "data" / "stock" / "pred_demo.parquet")
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        write_pred_parquet(stacked, panel, pred_path)
        print(f"组合分数已写入 pred 通道：{pred_path}")
    # 自包含副本：out_dir/scores.parquet（同一份 date/code/score 长表）。
    # 供组合因子库（composite_factors）固化——save_composite_factor 依赖
    # out_dir 内报告 + 分数 parquet 完整；不依赖/不覆盖全局 pred_demo，始终写。
    scores_path = out_dir / "scores.parquet"
    write_pred_parquet(stacked, panel, scores_path)
    print(f"组合分数已写入 out_dir 自包含副本：{scores_path}")

    # ⑨ 自动沉淀至组合因子库（Auto-Ingest 闭环）
    #    tuning 研发态下，若开启 auto-ingest 且满足条件，自动入库并去重。
    auto_ingest_mode = getattr(args, "auto_ingest", "gate_pass")
    should_ingest = False
    gate_passed = bool(gate_result and gate_result.get("passed") is True)

    if args.eval_mode == "tuning":
        if auto_ingest_mode == "gate_pass":
            should_ingest = gate_passed
        elif auto_ingest_mode == "always":
            should_ingest = True

    if should_ingest:
        try:
            from backend.composite_factor_service import save_composite_factor
            cf_name = (llm_recommendation_meta or {}).get("composite_name")
            if not cf_name:
                cf_name = f"{SCHEME_LABELS.get(args.scheme, args.scheme)} · {run_id}"
            ingest_note = f"LLM 组合假设：{(llm_recommendation_meta or {}).get('hypothesis', '—')}" if llm_recommendation_meta else None

            ingest_res = save_composite_factor(
                out_dir,
                name=cf_name,
                note=ingest_note,
                auto_ingest=True,
            )
            if ingest_res.get("ok"):
                if ingest_res.get("skipped_reason"):
                    print(f"[auto-ingest] 检测到相同因子搭配存量组合（{ingest_res['name']}），且当前 IC 未超越存量，跳过入库")
                else:
                    action = "已更新覆盖存量组合" if ingest_res.get("updated") else "已自动沉淀入组合因子库"
                    print(f"[auto-ingest] {action}：{ingest_res['name']} (id={ingest_res['id']})")
                    _emit_event(
                        out_dir,
                        "ml_composite_saved",
                        title=action,
                        id=ingest_res["id"],
                        name=ingest_res["name"],
                        updated=ingest_res.get("updated", False),
                    )
        except Exception as exc:
            print(f"[warn] 自动入库失败（不影响训练结果）：{exc}")

    _emit_event(
        out_dir,
        "session_end",
        title="组合训练收敛完成",
        status="completed",
        run_id=run_id,
        oos_ic=report.get("oos_ic_blended", {}).get("ic_mean"),
        oos_ir=report.get("oos_ic_blended", {}).get("ic_ir"),
        gate_passed=gate_result.get("passed") if gate_result else None,
        # 不再传 out_dir=...：与 _emit_event 首个位置参数同名会 TypeError
        # （2026-10-08 实锤：gate 评估完成后 session_end 事件崩溃 exit 1），
        # 事件文件本身就在 out_dir 下，路径冗余。
        artifact_dir=str(out_dir),
    )


def _finite_score_dates(values: np.ndarray, panel: pd.DataFrame) -> np.ndarray:
    """有值分数的交易日集合（升序、居中到日）。单一实现，`_scores_scope` 与
    `_isolation_check` 共用（纪律 141：一份实现两条链路共用）。"""
    dates = pd.to_datetime(pd.Series(panel.index.get_level_values(0))).dt.normalize()
    ok = np.isfinite(np.asarray(values, dtype=np.float64))
    return np.unique(dates.to_numpy()[ok])


def _isolation_check(
    panel: pd.DataFrame,
    values: np.ndarray,
    folds,
    panel_end,
    eval_mode: str,
) -> dict:
    """校验「自报的隔离口径」与「产物实际覆盖」是否一致（§70.157 / 缺陷 FP）。

    `report["eval_mode"]` 与 `report["panel_end"]` 都是**自报标签**：脚本自己声明
    「tuning ⇒ 数据右端物理封顶 2024-12-31、2025+ 盲测段完全不加载」。此前没有任何
    交叉校验，于是「标签」与「产物」可以各说各话。实测存量 run `20260914_123346`：
    `panel_end=2024-12-31`、`eval_mode=tuning`，而 `fold_metrics` 的 OOS 终点
    **2026-09-11**、`scores.parquet` 终点 **2026-09-03**、末折 `n_train` 576 万行
    ——它的盲测段根本没有被隔离，报告却标称已隔离。

    纪律 172 的推论：**自报标签必须与产物交叉校验**，否则「读起来是隔离的」比
    「没隔离」更危险——下游会据此把一段已消费的数据当成从未看过的证据。

    返回 `{ok, panel_end, panel_max, scores_max, folds_max, violations, eval_mode}`；
    `violations` 逐项写明「谁越界到哪天」，便于直接指出是哪一份产物在说谎。
    """
    def _d(x) -> str | None:
        return None if x is None or pd.isna(x) else str(pd.Timestamp(x).date())

    _end = pd.Timestamp(panel_end).normalize() if panel_end is not None else None
    _pdates = pd.to_datetime(pd.Series(panel.index.get_level_values(0))).dt.normalize()
    _panel_max = _pdates.max() if len(_pdates) else None
    _have = _finite_score_dates(values, panel)
    _scores_max = pd.Timestamp(_have.max()) if len(_have) else None
    _fmax = None
    for f in (folds or []):
        _cand = pd.Timestamp(pd.DatetimeIndex(f.oos_dates).max()).normalize()
        _fmax = _cand if _fmax is None or _cand > _fmax else _fmax
    out = {
        "eval_mode": str(eval_mode),
        "panel_end": _d(_end),
        "panel_max": _d(_panel_max),
        "scores_max": _d(_scores_max),
        "folds_max": _d(_fmax),
        "violations": {},
    }
    if _end is None:
        out["ok"] = None
        return out
    for name, val in (("panel", _panel_max), ("scores", _scores_max), ("folds", _fmax)):
        if val is not None and pd.Timestamp(val) > _end:
            out["violations"][name] = {
                "max": _d(val),
                "over_days": int((pd.Timestamp(val) - _end).days),
            }
    out["ok"] = not out["violations"]
    return out


def _scores_scope(
    values: np.ndarray,
    panel: pd.DataFrame,
    folds,
    label_days: int,
    folds_effective: int | None = None,
) -> dict:
    """落 `scores.parquet` 的口径：这份分数是**折外 OOS 池**还是**全面板预测**。

    为什么要落（§70.156 / 缺陷 GM）：同一个文件名有两种可能的语义——`values` 在折内
    是否为 NaN 决定它是「每一条都来自没见过该日的模型」还是「served-model 对全样本打分」。
    读的人（引擎、探针、门禁、下次的自己）无法分辨，于是「3.3 年诚实样本外」与「全面板
    in-sample」长得完全一样，净值差异会被错误归因到策略上。纪律 161「生效值才算口径」的
    文件版：**写下来的范围才是口径，能推出来的不算**。

    判据：折外日期集合（各折 `oos_dates` 的并集）覆盖 `values` 有限处的全部日期 ⇒ True。
    存量 run 无此字段 ⇒ 口径未知（按纪律 163 不回填、不猜）。
    """
    idx = panel.index
    ok = np.isfinite(np.asarray(values, dtype=np.float64))
    have = _finite_score_dates(values, panel)
    scope = {
        "label_days": int(label_days),
        "n_folds": int(len(folds) or 0),
        "n_days": int(len(have)),
        "n_codes": int(pd.Series(idx.get_level_values(1)[ok]).nunique()),
        "start": str(pd.Timestamp(have.min()).date()) if len(have) else None,
        "end": str(pd.Timestamp(have.max()).date()) if len(have) else None,
    }
    oos: np.ndarray = np.array([], dtype="datetime64[ns]")
    if folds:
        oos = np.unique(np.concatenate([
            np.asarray(pd.DatetimeIndex(f.oos_dates).normalize(), dtype="datetime64[ns]")
            for f in folds
        ]))
    outside = np.setdiff1d(have, oos) if len(oos) else have
    # 一份分数都没有时不能声称「折外」——空集与「全部在折外」在集合运算上是同一个结果，
    # 语义上不是（纪律 163：「没记」≠「记了且是」）。
    scope["fold_oos_only"] = bool(len(oos)) and len(have) > 0 and len(outside) == 0
    scope["n_days_outside_folds"] = int(len(outside))
    if len(outside):
        scope["outside_sample"] = [str(pd.Timestamp(d).date()) for d in outside[:5]]
    # 折数两写（缺陷 LE 的读侧末位）：`n_folds` 原义仍是「切出来的折」，
    # 但这份文件的下游（引擎/探针/门禁）读它时问的是「这份 OOS 池由几折拼出来」——
    # 退化折不出预测 ⇒ 该问题的答案是 `n_folds_effective`。传 None 时**不写**该键，
    # 不发明数字（纪律 163：没记 ≠ 记了且是）。
    if folds_effective is not None:
        scope["n_folds_effective"] = int(folds_effective)
    return scope


def build_oos_pool(
    values: np.ndarray, panel: pd.DataFrame, folds: list,
) -> tuple[pd.DataFrame | None, np.ndarray | None]:
    """把各折 OOS 预测拼成一个长表（差距盘点 P0-1，docs §70.239）。

    列：`date, code, score, fold_id, is_oos, train_end, gap_days`。
    `code` 口径与 `write_pred_parquet` 一致（6 位裸码）——两份口径会让池子与 pred
    对不上，而这是同一批分数。

    **合法性由本函数守**：池子里每一行都必须满足「`date` 晚于本折 `train_end`」，
    且交易日间隔 ≥ 1。这条不是形式检查——折生成本身用 `max(purge, embargo)` 削过
    训练尾部（§70.238），池子若不核对，一旦折生成被改错，OOS 读数会静默地把
    in-sample 行算进来，而报告上看不出任何异常（纪律 218 同族）。
    违背就抛 `ValueError`：宁可让 run 失败，也不产出一条掺了样本内的「OOS」读数。
    """
    if values is None or folds is None:
        return None, None
    valid = np.isfinite(values)
    if not valid.any():
        return None, None

    # 面板索引的日期层叫 `datetime`（`load_panel_from_cne` 的产物），不是 `date`
    # ——`write_pred_parquet` 里那句 `.rename_axis("date")` 是它自己换的名。这里两处都认，
    # 拿错就是 `KeyError: Level date not found`，而那一刻训练已经跑完（白等 20 分钟）。
    level_names = list(panel.index.names) if isinstance(panel.index, pd.MultiIndex) else []
    date_key: object = next((k for k in ("date", "datetime") if k in level_names), 0)
    inst_key: object = "instrument" if "instrument" in level_names else 1
    date_series = pd.Series(panel.index.get_level_values(date_key), index=panel.index)
    inst_series = pd.Series(panel.index.get_level_values(inst_key), index=panel.index)
    trading_days = pd.DatetimeIndex(sorted(date_series.unique()))
    pos = pd.Series(np.arange(len(trading_days)), index=trading_days)

    oos_to_fold: dict[pd.Timestamp, int] = {}
    for fid, fold in enumerate(folds):
        for d in pd.DatetimeIndex(fold.oos_dates):
            d = pd.Timestamp(d)
            if d in oos_to_fold:
                raise ValueError(
                    f"折 {oos_to_fold[d]} 与折 {fid} 的 OOS 段重叠于 {d.date()}——"
                    "池子无法给出唯一 fold_id，先修折生成"
                )
            oos_to_fold[d] = fid

    fold_by_id = {i: f for i, f in enumerate(folds)}
    dates = date_series.to_numpy()
    keep = np.zeros(len(panel), dtype=bool)
    fold_ids = np.full(len(panel), -1, dtype=np.int32)
    train_end_out: list[pd.Timestamp | None] = [None] * len(panel)
    gap_out = np.full(len(panel), -1, dtype=np.int32)

    for d, fid in oos_to_fold.items():
        hit = (dates == np.datetime64(d)) & valid
        if not hit.any():
            continue
        fold = fold_by_id[fid]
        train_end = pd.Timestamp(fold.train_dates.max())
        gap = int(pos[d]) - int(pos[train_end]) - 1
        if gap < 1:
            raise ValueError(
                f"折 {fid} 的 OOS 首日 {d.date()} 与 train_end {train_end.date()} "
                f"只隔 {gap} 个交易日（要求 ≥1）——purge/embargo 没生效，池子拒绝写"
            )
        keep |= hit
        fold_ids[hit] = fid
        gap_out[hit] = gap
        for idx in np.flatnonzero(hit):
            train_end_out[idx] = train_end

    if not keep.any():
        return None, None
    df = pd.DataFrame({
        "date": date_series.to_numpy()[keep],
        "code": [
            (re.search(r"(\d{6})", str(c)).group(1) if re.search(r"(\d{6})", str(c)) else str(c)).zfill(6)
            for c in inst_series.to_numpy()[keep]
        ],
        "score": values[keep].astype(np.float64),
        "fold_id": fold_ids[keep],
        "is_oos": True,
        "train_end": [t for t, k in zip(train_end_out, keep) if k],
        "gap_days": gap_out[keep],
        # 原始面板行号：`oos_pool_summary` 要按折回切同一条 `values/label` 数组，
        # 缺了它就只能拿重排后的 0..n 去索引整条面板（指向第一批行，读数是错的）
        "row_pos": np.flatnonzero(keep).astype(np.int64),
    })
    return df.reset_index(drop=True), keep


def write_pred_parquet(values: np.ndarray, panel: pd.DataFrame, path: Path) -> None:
    """组合分数 → date,code,score 长表（core.data.load_pred_scores 的读取格式）。

    code 统一为 6 位数字：CNE panel 的 instrument 带交易所后缀（000001.SZ），
    回测引擎面板用 6 位裸码——此前只 zfill 不去后缀，引擎侧 merge 不上会静默全 0 持仓。
    """
    def _norm_code(c: object) -> str:
        m = re.search(r"(\d{6})", str(c))
        return (m.group(1) if m else str(c)).zfill(6)

    valid = np.isfinite(values)
    ser = pd.Series(values[valid].astype(np.float64), index=panel.index[valid])
    wide = ser.unstack("instrument")
    wide.columns = [_norm_code(c) for c in wide.columns]
    long = (
        wide.rename_axis("date")
        .reset_index()
        .melt(id_vars="date", var_name="code", value_name="score")
        .dropna(subset=["score"])
    )
    from core.store import backup_pred_if_shrinking
    backup = backup_pred_if_shrinking(path, long["date"])
    if backup is not None:
        print(f"警告: 写入 {path.name} 会把覆盖区间缩短，原件已备份到 "
              f"{backup.name}（缺陷 FM：pred 覆盖区间不得悄悄变短）")
    long.to_parquet(path, index=False)


def _warn_z_straddle(sig: dict, horizon_days: int) -> None:
    """两个 z 跨过 |z|=2 时打可见告警（缺陷 NH，§70.244）。

    只有「旧口径过线、新口径不过线」或反向这种**判断会翻面**的情形才值得印，
    免得每个 run 都多一行噪声。
    """
    z, z_iid = sig.get("z"), sig.get("z_iid")
    if z is None or z_iid is None:
        return
    if (abs(z_iid) >= 2.0) != (abs(z) >= 2.0):
        print(f"⚠ IC 显著性口径分歧：iid z={z_iid:+.2f} vs 重叠感知 z={z:+.2f}"
              f"（label_days={horizon_days}，VIF={sig.get('variance_inflation') or 0:.2f}）"
              f"——判读用后者，前者只作对账")


def _blended_oos_ic(
    stacked: np.ndarray, label: np.ndarray, dts, first_oos, *, horizon_days: int = 1,
) -> dict | None:
    mask = (pd.Series(dts) >= pd.Timestamp(first_oos)) & np.isfinite(stacked) & np.isfinite(label)
    if mask.sum() < 100:
        return None
    ic, width = daily_spearman_ic_with_width(
        stacked[mask.to_numpy()], label[mask.to_numpy()], dts[mask.to_numpy()]
    )
    if not len(ic):
        return None
    sig = ic_significance(ic, horizon_days=horizon_days, widths=width)
    _warn_z_straddle(sig, horizon_days)
    _warn_narrow_ic(sig, "oos_ic_blended")
    return {
        "ic_mean": sig["ic_mean"],
        "ic_ir": sig["ic_ir"],
        "n_days": sig["n_days"],
        # 显著性口径（缺陷 NH，§70.244）：`z` 是重叠感知的 HAC 读数，`z_iid` 只作历史对账
        "z": sig["z"],
        "z_iid": sig["z_iid"],
        "z_lags": sig["z_lags"],
        "z_method": sig["z_method"],
        "n_eff_overlap": sig["n_eff_overlap"],
        "autocorr_lag1": sig["autocorr_lag1"],
        "variance_inflation": sig["variance_inflation"],
        # 截面宽度读数（缺陷 NU，§70.260）：只报不丢，判读时看这些天占多少
        "width_min": sig["width_min"],
        "width_median": sig["width_median"],
        "n_below_readable": sig["n_below_readable"],
        "readable_ratio": sig["readable_ratio"],
    }


def _warn_narrow_ic(sig: dict, where: str) -> None:
    """窄截面日存在时打一行可见告警（缺陷 NU，§70.260）。

    「宽度只有个位数的一天」与「5000 只票的一天」在 `mean/std·√n` 里权重相同，
    所以只要这种天存在，`z` 就该配着这行读数看——**不静默**（纪律 250 同族）。
    """
    n_bad = sig.get("n_below_readable")
    if not n_bad:
        return
    print(
        f"[窄截面告警] {where}：{int(n_bad)}/{sig.get('n_days')} 天的截面宽度 < "
        f"{sig.get('readable_cross_section')}（最小 {sig.get('width_min')}、"
        f"中位 {sig.get('width_median')}）⇒ 这些天的日 IC 噪声远大于信号，"
        f"z 必须配 readable_ratio={sig.get('readable_ratio'):.3f} 一起读"
    )


def _pool_daily_ic(values: np.ndarray, label: np.ndarray, dts, mask: np.ndarray):
    """一段掩码内的逐日截面 Spearman IC 序列 + 当日截面宽度（**唯一实现**，§70.245/§70.260）。

    `_pool_ic` 与 `oos_pool_ic_frame` 都必须走这里：`z` 的分子、`z` 的 HAC 分母、落盘
    的审计序列是同一个对象，任何一处另写一遍 `daily_spearman_ic` 都会让「落盘的序列」
    与「报出来的 z」各走一条路（纪律 258）。返回 `(ic, width)` 两个 Series（index=日期），
    无有效行时 `(None, None)`。宽度来自 IC 的同一次计算（`daily_spearman_ic_with_width`），
    因此它与 `ic` 逐日对齐、且已经剔掉宽度 < `MIN_CROSS_SECTION` 的那些天。
    """
    m = mask & np.isfinite(label)
    if m.sum() < 100:
        return None, None
    ic, width = daily_spearman_ic_with_width(values[m], label[m], dts[m])
    if not len(ic):
        return None, None
    return ic, width


def _pool_ic(values: np.ndarray, label: np.ndarray, dts, mask: np.ndarray,
             *, horizon_days: int = 1) -> dict | None:
    """一段掩码内按日算截面 Spearman IC，返回 {ic_mean, ic_ir, n_days, z, ..., 宽度读数}。"""
    ic, width = _pool_daily_ic(values, label, dts, mask)
    if ic is None:
        return None
    sig = ic_significance(ic, horizon_days=horizon_days, widths=width)
    _warn_narrow_ic(sig, "oos_pool.pooled_ic")
    return sig


def oos_pool_ic_frame(
    pool: pd.DataFrame | None, mask: np.ndarray | None, values: np.ndarray,
    label: np.ndarray, dts,
) -> pd.DataFrame | None:
    """把池子的逐日 IC 序列落成**可审计一等对象**（缺陷 NH 欠账，§70.245）。

    **为什么必须落盘**：NH 把 `z` 换成 HAC 之后，存量 run 的新 `z` **无法回算**——
    `oos_pool.parquet` 只有分数没有标签，复核要另取面板标签，而重新成组会改变参与天数
    （同一批分数上 361 天 vs 307 天），于是「回算出来的 z」与「run 里记的 z」不是同一个
    量。落序列等于把 `ic_significance` 的**输入**存下来：`z` 从此可以逐位重算，不需要
    面板、不需要重建折、不受成组门槛影响。

    列：`date, fold_id, ic, n_codes, n_used`。`fold_id = -1` 是跨折池化那一行集合（与
    `report["oos_pool"]["pooled_ic"]` 同源），其余取各自折的掩码（与
    `report["oos_pool"]["folds"][i]` 同源）。`n_codes` 是该日**有标签**的票数——它正是
    「361 vs 307」那类天数差异的来源，必须随序列走，否则读的人无法判断某天是被门槛
    剔掉的还是本来就没有标签。`n_used`（缺陷 NU，§70.260）是该日**真正进了 IC** 的票数
    （有限分数且有限标签），`n_codes` 是它的上界；两者不等说明当天分数有大片缺失。
    """
    if pool is None or mask is None or not len(pool):
        return None

    def _rows(ic_series, width_series, fold_id: int, fmask: np.ndarray) -> list[dict]:
        if ic_series is None:
            return []
        m = fmask & np.isfinite(label)
        counts = pd.Series(pd.DatetimeIndex(dts[m])).value_counts()
        out = []
        for day, value in ic_series.items():
            key = pd.Timestamp(day)
            out.append({
                "date": key,
                "fold_id": int(fold_id),
                "ic": float(value),
                "n_codes": int(counts.get(key, 0)),
                "n_used": int(width_series.get(key, 0)),
            })
        return out

    pooled_ic, pooled_w = _pool_daily_ic(values, label, dts, mask)
    rows = _rows(pooled_ic, pooled_w, -1, mask)
    for fid, grp in pool.groupby("fold_id", sort=True):
        fmask = np.zeros(len(values), dtype=bool)
        fmask[grp["row_pos"].to_numpy()] = True
        f_ic, f_w = _pool_daily_ic(values, label, dts, fmask)
        rows.extend(_rows(f_ic, f_w, int(fid), fmask))
    if not rows:
        return None
    return pd.DataFrame(rows)


def _write_oos_pool_ic(
    pool: pd.DataFrame | None, mask: np.ndarray | None, values: np.ndarray,
    label: np.ndarray, dts, out_dir: Path,
) -> pd.DataFrame | None:
    """`oos_pool_ic.parquet` 落盘 + 一行可见读数（缺陷 NH 欠账，§70.245）。"""
    frame = oos_pool_ic_frame(pool, mask, values, label, dts)
    if frame is None:
        print("逐日 IC 序列：无有效 OOS 行（未落 oos_pool_ic.parquet）")
        return None
    path = out_dir / "oos_pool_ic.parquet"
    frame.to_parquet(path, index=False)
    pooled = frame[frame["fold_id"] < 0]
    width_note = ""
    if len(pooled):
        n_used = pooled["n_used"]
        width_note = (
            f"；截面宽度 最小 {int(n_used.min())} / 中位 {int(n_used.median())}"
            f"（< {READABLE_CROSS_SECTION} 的天 {int((n_used < READABLE_CROSS_SECTION).sum())}）"
        )
    print(
        f"逐日 IC 序列：{len(pooled)} 天（池化）+ "
        f"{int((frame['fold_id'] >= 0).sum())} 天（折内）/ "
        f"{int(frame['fold_id'].nunique()) - (1 if len(pooled) else 0)} 折 ⇒ {path.name}"
        f"{width_note}"
    )
    return frame


def oos_pool_summary(
    pool: pd.DataFrame | None, mask: np.ndarray | None, values: np.ndarray,
    label: np.ndarray, dts, *, horizon_days: int = 1,
) -> dict | None:
    """真样本外池的读数（差距盘点 P0-1，docs §70.239）。

    **为什么不能拿折内指标平均代替它**：两者算的不是同一个量——
    `fold_metrics[*].ic_mean` 是「先按折算均值、再对折等权平均」，折长不等时等权；
    池子是「把所有 OOS 行拼起来、逐日算 IC、再按天平均」。折短噪声大时前者会给出
    与后者不同（通常更悲观或更乐观，取决于折长分布）的读数，而**判读结论只该建在
    池子上**：它对应「这套超参在连续时间上一直这样跑」这件事。
    所以本函数同时给两套读数 + 一个 `pooled_differs_from_fold_avg` 标志：
    两者相同反而说明还在读折内（验收判据 ③）。
    """
    if pool is None or mask is None or not len(pool):
        return None
    dates = pd.DatetimeIndex(pool["date"])
    span_years = float((dates.max() - dates.min()).days / 365.25)
    pooled = _pool_ic(values, label, dts, mask, horizon_days=horizon_days)

    fold_rows: list[dict] = []
    for fid, grp in pool.groupby("fold_id", sort=True):
        fmask = np.zeros(len(values), dtype=bool)
        fmask[grp["row_pos"].to_numpy()] = True  # 用原始面板行号，不是重排后的 0..n
        fread = _pool_ic(values, label, dts, fmask, horizon_days=horizon_days)
        fold_rows.append({
            "fold_id": int(fid),
            "oos_start": str(pd.Timestamp(grp["date"].min()).date()),
            "oos_end": str(pd.Timestamp(grp["date"].max()).date()),
            "n_rows": int(len(grp)),
            "n_days": int(grp["date"].nunique()),
            "min_gap_days": int(grp["gap_days"].min()),
            "ic_mean": None if fread is None else fread["ic_mean"],
            "z": None if fread is None else fread["z"],
        })
    fold_ics = [r["ic_mean"] for r in fold_rows if r["ic_mean"] is not None]
    fold_zs = [r["z"] for r in fold_rows if r["z"] is not None]
    fold_ic_avg = float(np.mean(fold_ics)) if fold_ics else None
    fold_z_avg = float(np.mean(fold_zs)) if fold_zs else None

    differs = None
    if pooled and fold_ic_avg is not None:
        d_ic = abs(pooled["ic_mean"] - fold_ic_avg)
        d_z = (abs(pooled["z"] - fold_z_avg)
               if (pooled["z"] is not None and fold_z_avg is not None) else 0.0)
        differs = bool(d_ic > 1e-6 or d_z > 1e-6)

    return {
        "n_rows": int(len(pool)),
        "n_days": int(dates.nunique()),
        "date_min": str(dates.min().date()),
        "date_max": str(dates.max().date()),
        "span_years": round(span_years, 3),
        # 验收判据 ②：跨折拼接序列必须够长，否则池子的 z 与折内平均一样没分辨力
        "meets_3y": bool(span_years >= 3.0),
        "n_folds": len(fold_rows),
        "min_gap_days": int(pool["gap_days"].min()),
        "pooled_ic": pooled,
        "folds": fold_rows,
        "fold_ic_mean_of_means": fold_ic_avg,
        "fold_z_mean": fold_z_avg,
        # 验收判据 ③：两条读数相同 = 池子没起作用（还在读折内）
        "pooled_differs_from_fold_avg": differs,
    }


def _fmt(v) -> str:
    return "None" if v is None else f"{v:.4f}"


def _decay_note(row: dict) -> str:
    """衰减行的可读性注记（缺陷 NV，§70.261）。

    ``decay_usable`` 三态：``None`` = 比值没算出来、``False`` = 算出来但不可读、
    ``True`` = 可读。**只加后缀，不改任何数字**——保留下来的行数一个不少。
    """
    usable = row.get("decay_usable")
    if usable is True:
        return ""
    detail = row.get("decay_note") or ""
    n_m = row.get("n_mining_days")
    n_o = row.get("n_oos_days")
    span = f" [{n_m}/{n_o} 天]"
    if usable is None:
        return f"{span}（保留比未算出：{detail}）"
    return f"{span}（保留比不可读：{detail}）"


def _contrib_rel_note(rows: list[dict]) -> str:
    """置换贡献的可读性注记（缺陷 OC，§70.268）。

    ``ic_drop_rel`` 是「该因子驱动的组合 IC 份额」，分母是组合平均 IC ``base_ic``；
    分母落在 ``CONTRIB_REL_MIN_BASE_IC`` 以下时这个百分比只是把噪声放大，**只在真有
    不可读行 / 缺测行时说话**（全可读时不刷屏）。**只加后缀，不改任何数字**。
    """
    if not rows:
        return ""
    base = rows[0].get("base_ic")
    near = [r for r in rows if r.get("rel_note") == "denominator_near_zero"]
    missing = [r for r in rows if r.get("ic_drop") is None]
    parts: list[str] = []
    if base is not None and near:
        parts.append(
            f"份额不可读：组合平均 IC 只有 {base:+.4f}（< {CONTRIB_REL_MIN_BASE_IC:g}），"
            f"{len(near)}/{len(rows)} 行 ic_drop_rel 已标 usable=False"
        )
    if missing:
        parts.append(f"{len(missing)}/{len(rows)} 行置换 IC 未测到（ic_drop=None，非零贡献）")
    if not parts:
        return ""
    return "  ⚠ " + "；".join(parts)


def _blend_legs_note(fw_row: dict) -> str:
    """融合折的「腿」注记（缺陷 NW，§70.262）。

    名义权重（``weights``）是给下游 served model 用的配比，实际生效权重
    （``effective_weights``）是逐日有限值归一后的真实份额——两者不等说明有腿
    在部分日期零贡献。**只加后缀，不改任何数字**。
    """
    eff = fw_row.get("effective_weights") or {}
    nom = fw_row.get("weights") or {}
    gaps = [
        f"{k} {nom.get(k, 0.0):.3f}→{eff[k]:.3f}"
        for k in eff
        if abs(float(nom.get(k, 0.0)) - float(eff[k])) > 0.05
    ]
    dropped = fw_row.get("dropped") or {}
    parts = []
    if gaps:
        parts.append("实际生效 " + "、".join(gaps))
    if dropped:
        parts.append("缺腿 " + "、".join(f"{k}={v}" for k, v in dropped.items()))
    return "" if not parts else "（" + "；".join(parts) + "）"


if __name__ == "__main__":
    main()
