# -*- coding: utf-8 -*-
"""模块 04 · data_calibration：数据与评估口径 + MLS-FMB 门槛 + label 说明。"""

from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria
from alphaagent.factor.mining.mls_thresholds import mls_fmb_thresholds_markdown
from alphaagent.factor.types import DEFAULT_LABEL_COL

_LABEL_DESCRIPTIONS: dict[str, str] = {
    "label_1d_open_to_open": "T+1 开盘 → T+2 开盘（短周期 alpha，默认）",
    "label_1d_close_to_close": "T+1 收盘 → T+2 收盘（1 日持有，**适合价量/短周期因子**）",
    "label_10d_close_to_close": "T+1 收盘 → T+11 收盘（10 日持有，**适合基本面/慢因子**）",
    "label_20d_close_to_close": "T+1 收盘 → T+21 收盘（20 日持有，适合基本面/慢因子）",
}


def _label_section_markdown(
    label_col: str,
    *,
    include_fundamentals: bool = True,
    max_turnover: float = 0.5,
    turnover_gate_enabled: bool = True,
) -> str:
    mt = str(max_turnover)
    desc = _LABEL_DESCRIPTIONS.get(label_col, "panel 内预计算的前瞻收益列")
    lines = [
        f"**本次会话 label 列：`{label_col}`** — {desc}。",
        "所有 `summary.ic` / `rank_ic` / `decile_mean_label` / `mls_fmb` 均相对该列计算。",
        "",
        "panel 内常用 label（启动时可 `--label-col` 切换）：",
        "",
        "| 列名 | 含义 |",
        "|------|------|",
    ]
    for name, meaning in _LABEL_DESCRIPTIONS.items():
        mark = " **← 本次**" if name == label_col else ""
        lines.append(f"| `{name}` | {meaning}{mark} |")
    if label_col not in _LABEL_DESCRIPTIONS:
        lines.append(f"| `{label_col}` | {desc} **← 本次** |")
    lines.extend(
        [
            "",
            "**label 选用建议**（`eval_factor` / 挖掘 CLI 的 `--label-col`）：",
            "",
            "| 因子类型 | 推荐 label |",
            "|----------|------------|",
            *(
                ["| 基本面（主要用 `$funda_*`） | `label_10d_close_to_close` |"]
                if include_fundamentals
                else []
            ),
            "| 价量（OHLC / `$ret` / `$volume` / 筹码等） | `label_1d_close_to_close` |",
            "",
            "本次会话已配置为上表「本次」行；勿在 tool 参数中切换 label。",
            "",
            # 2026-12-05 修缺陷 DJ（prompt 幻影硬门）：换手门禁用后此处仍在宣称
            # 「换手硬门槛为 `avg_daily_side_turnover <= <format_turnover_gate 的说明文字>`」
            # ——一句话里既称「硬门槛」又给不出数字。
            # 2026-12-09 修缺陷 GT（量纲混装）：指标名曾改为 `avg_rebalance_side_turnover`，
            # 但门槛分档表是**日频**刻度 ⇒ 又改回 `avg_daily_side_turnover`（判定口径同源）。
            # 现在按开关分支渲染，指标名与判定同源，禁用时不出现「被拒」这类幻影后果。
            (
                f"**实盘调仓与持有期协调**：weekly 调仓持有 5 日，纯 1d 短脉冲反转会因周度调仓"
                f"产生极高换手而被拒，应构建中慢长窗结构（背离、筹码峰距离、资金积累）使信号"
                f"兼具 1d 灵敏度与 5d 延续性。换手硬门槛为 "
                f"`avg_daily_side_turnover <= {mt}`（日频单边换手；`avg_rebalance_side_turnover` "
                f"为每次调仓口径、仅作诊断），降换手完整规则见行为准则「换手红线」节。"
                if turnover_gate_enabled
                else f"**实盘调仓与持有期协调**：weekly 调仓持有 5 日，纯 1d 短脉冲反转会因周度"
                     f"调仓产生极高换手；**单因子换手门已禁用（2026-10-26 ML 终局口径，由组合层"
                     f"消化），高换手不再阻断交付**，但喂 ML 时信噪比更差、组合成本更高——同等 "
                     f"IC/ICIR 下仍优先中慢长窗结构（背离、筹码峰距离、资金积累）。换手预算与"
                     f"频率匹配见「换手预算与调仓频率匹配」节。"
            ),
        ]
    )
    if label_col.startswith("label_") and "d_close_to_close" in label_col and label_col not in (
        "label_1d_close_to_close",
    ):
        try:
            hold = int(label_col.split("_")[1].replace("d", ""))
            if hold > 1:
                lines.extend(
                    [
                        "",
                        f"**长持有 label 提示**：持有约 **{hold} 个交易日**，因子宜偏基本面/低频结构；"
                        "月度 IC 稳健性与 `cs_pearson_autocorr` 仍适用，但 IC 绝对值通常低于短周期 label。",
                    ]
                )
        except ValueError:
            pass
    return "\n".join(lines)


NAME = "data_calibration"
TITLE = "数据与评估口径 + MLS 门槛 + label"
ORDER = 40
REQUIRED = True
SEP_BEFORE = "\n\n---\n\n"
# 探索阶段裁剪（2026-09-06）：探索期机制优先、少碰口径细节；label 语义
# 已由 data_fields（常驻）覆盖；deepen 起深度迭代时再注入
PHASES = frozenset({"explore", "deepen", "deliver", "full"})


def render(ctx) -> str:  # noqa: ANN001
    from alphaagent.factor.mining.context import asset_type_label
    from alphaagent.factor.mining.delivery_criteria import DeliveryCriteria

    crit = DeliveryCriteria.from_spec(getattr(ctx, "research_spec", None))
    min_cs_autocorr = crit.candidate.min_cs_autocorr
    # 换手硬门按调仓频率分档，与 delivery_checker 同口径（真源见 behavior_rules 同款注释）；
    # 2026-10-26 ML 终局：禁用时渲染为「不限」说明文字（inf 不直接进 prompt）。
    from alphaagent.factor.mining.delivery.delivery_criteria import format_turnover_gate

    max_turnover = format_turnover_gate(crit.turnover_gate_limit)

    mls_block = mls_fmb_thresholds_markdown(label_col=ctx.label_col)
    label_block = _label_section_markdown(
        ctx.label_col,
        include_fundamentals=ctx.include_fundamentals,
        max_turnover=max_turnover,
        turnover_gate_enabled=bool(crit.candidate.enforce_turnover_gate),
    )
    return f"""### 数据与评估口径

本仓库为**{asset_type_label(ctx.asset_type)}日频 panel**：索引 `(datetime, instrument)`，主频 **1d**。

- **时序算子**（`TS_*`、`DELTA`、`SLOPE` 等）：在**每个 instrument 各自时间序列**上计算。
- **截面算子**（`RANK`、`CS_ZSCORE`、`CS_DEMEAN`、`CS_WINSORIZE`、`CS_BUCKET`、`CS_NEUTRALIZE`）：在**每个 datetime 截面上**跨 instrument 计算。

评估指标均为**截面**口径：

| 指标 | 含义 |
|------|------|
| `summary.ic` | 逐日横截面 Pearson IC 的均值 |
| `summary.icir` | IC / std(逐日 IC)，即 IC 信息比率 |
| `summary.rank_ic` | 逐日横截面 Spearman Rank IC 的均值 |
| `summary.cs_pearson_autocorr` | 逐日横截面 lag-1 Pearson 自相关均值：`corr_CS(f_t, f_{{t-1}})`，用于衡量因子排名日度延续性；**stage_one 硬门槛**（`min_cs_autocorr >= {min_cs_autocorr}`），低于阈值直接拒绝 |
| `summary.mls_fmb` | 逐日十分组 MLS-FMB：`mean_rho`（单调性）、`mean_ls`/`ir_ls_annual`（多空 IR）、`mls`（综合）、`nw_t_rho`/`nw_t_ls`（NW t） |

{mls_block}

{label_block}"""
