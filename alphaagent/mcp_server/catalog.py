# -*- coding: utf-8 -*-
"""AlphaAgent MCP server · 工具目录（JSON Schema + 处理器映射）。

`DESCRIPTORS` 直接作为 MCP `tools/list` 的返回值；`HANDLERS[name](ctx, **arguments)` 为处理器。
工具命名与 `docs/review/agent_tool_mcp_inventory_20261007.md` 的 E 类清单一致。
"""
from __future__ import annotations

from typing import Any, Callable

from alphaagent.mcp_server import tools

_MODE = {
    "type": "string",
    "enum": [
        "technical", "technical_daily", "technical_weekly", "technical_monthly",
        "fundamental", "fundamental_daily", "fundamental_weekly",
    ],
    "default": "technical",
    "description": "研究档位（数据面 × 调仓频率：决定评估 label、信号族与交付调仓频率）",
}


def _obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or [],
            "additionalProperties": False}


_EXPR = {"type": "string", "description": "多行 DSL 表达式（末行为输出，如 `z = TS_MEAN($ret, 20)\\nCS_ZSCORE(z)`）"}

# 股票池（评估口径，非因子属性）：非成分股票整行剔除，IC/覆盖率/换手/回测全在池内算。
# 规则池零数据依赖（按面板 tot_cap 每日排名）；指数池依赖面板 idx_* 列。
_UNIVERSE = {
    "type": "string",
    "default": "all",
    "description": "股票池（评估口径，非因子属性）：all（全市场）/ top300cap（每日市值前300）/ "
                   "mid301_800cap（市值第301~800名）/ szcomp（深证成指成分）/ chinext（创业板指成分）。"
                   "研报复现建议同一批因子跨池各评一次（结果按池记账）。",
}

DESCRIPTORS: list[dict[str, Any]] = [
    {
        "name": "get_thresholds",
        "description": "查某档位的**生效门槛**（候选/正式库/engine_gate/换手硬门）。写因子前先看这个，别猜数值。",
        "inputSchema": _obj({"mode": _MODE}),
    },
    {
        "name": "release_session",
        "description": "释放评估会话与跨进程会话锁。多客户端（DSH/Codex/…）共用一台机器时，"
                       "重工具用完建议调用，让其它客户端能接管 panel（每会话 6–8GB）。",
        "inputSchema": _obj({}),
    },
    {
        "name": "list_fields",
        "description": "列出面板可用列（写 DSL 前必需）。可用 prefixes 过滤，如 'funda_,holder_'。",
        "inputSchema": _obj({"prefixes": {"type": "string", "default": ""},
                             "limit": {"type": "integer", "default": 0}}),
    },
    {
        "name": "describe_operator",
        "description": "算子目录：不传 name 返回全量 Markdown；传 name 只回该算子的签名行（如 TS_CORR）。",
        "inputSchema": _obj({"name": {"type": "string", "default": ""}}),
    },
    {
        "name": "precheck_expression",
        "description": "DSL 结构风险静态预检（纯 AST，不耗评估预算）。提交/评估前先跑。",
        "inputSchema": _obj({"multi_line_expr": _EXPR}, ["multi_line_expr"]),
    },
    {
        "name": "list_runs",
        "description": "最近 run 列表（outcome / 评估数 / 候选入库数）。",
        "inputSchema": _obj({"limit": {"type": "integer", "default": 10}}),
    },
    {
        "name": "run_summary",
        "description": "单个 run 的汇总 + steps.log 尾部（run_id 省略则取最新）。",
        "inputSchema": _obj({"run_id": {"type": "string", "default": ""}}),
    },
    {
        "name": "memory_search",
        "description": "检索跨 run 研究记忆（经验/死路证据/饱和度/多样性）——即真实 run 每轮注入的记忆块。",
        "inputSchema": _obj({"research_goal": {"type": "string"},
                             "limit": {"type": "integer", "default": 12}}, ["research_goal"]),
    },
    {
        "name": "ov_memory_search",
        "description": "OpenViking 冷路径语义记忆检索（跨 session 策略教训 + run 研究总结 + 死路族）。"
                       "与 memory_search（SQLite 精确记忆）互补；OpenViking 不可用时返回空块。",
        "inputSchema": _obj({
            "research_goal": {"type": "string", "default": "",
                              "description": "自然语言查询（如 'vwap 族为什么不该再挖'）；留空按档位模板"},
            "research_mode": _MODE,
            "limit": {"type": "integer", "default": 5},
            "max_chars": {"type": "integer", "default": 2400},
            "include_report_knowledge": {"type": "boolean", "default": False,
                                         "description": "额外返回研报正文机制摘录（研报 RAG 块）"},
        }),
    },
    {
        "name": "memory_stats",
        "description": "记忆层统计：面/算子饱和度 + 研究漏斗。",
        "inputSchema": _obj({}),
    },
    {
        "name": "eval_batch",
        "description": "★批量评估：一次调用评多个表达式（≤60），返回逐因子指标 + 逐门 PASS/FAIL（真源门槛）。"
                       "比逐个工具调用快一个数量级；过门后再 dry_run_delivery / submit_factor。",
        "inputSchema": _obj({
            "exprs": {"type": "array", "description": "[{name, expr, why?}] 或 ['表达式', ...]",
                      "items": {"type": ["object", "string"]}},
            "mode": _MODE,
            "split": {"type": "string", "enum": ["train", "val"], "default": "train"},
            "fundamentals": {"type": "boolean", "default": False,
                             "description": "会话是否载入 funda_* 列（用基本面字段时必须 true）"},
            "quantile_n": {"type": "integer", "default": 10},
            "universe": _UNIVERSE,
        }, ["exprs"]),
    },
    {
        "name": "eval_val",
        "description": "样本外（val 段）评估 + 与 train 的 IC 保留比 / 方向一致性。",
        "inputSchema": _obj({"multi_line_expr": _EXPR, "mode": _MODE,
                             "fundamentals": {"type": "boolean", "default": False},
                             "quantile_n": {"type": "integer", "default": 10},
                             "universe": _UNIVERSE}, ["multi_line_expr"]),
    },
    {
        "name": "library_similarity",
        "description": "★与**候选池已有因子**的截面相关性（stage_two 相关性墙提前预警；>max_abs_corr 会挡住正式库晋升）。",
        "inputSchema": _obj({"multi_line_expr": _EXPR, "mode": _MODE,
                             "top_k": {"type": "integer", "default": 3},
                             "universe": _UNIVERSE,
                             "fundamentals": {"type": "boolean", "default": False}},
                            ["multi_line_expr"]),
    },
    {
        "name": "dry_run_delivery",
        "description": "★只读交付预检：train+val 评估 + 库内相关性 + stage_one/stage_two 判定（不写库）。"
                       "submit 之前必跑。",
        "inputSchema": _obj({"multi_line_expr": _EXPR, "mode": _MODE,
                             "fundamentals": {"type": "boolean", "default": False},
                             "quantile_n": {"type": "integer", "default": 10},
                             "universe": _UNIVERSE}, ["multi_line_expr"]),
    },
    {
        "name": "submit_factor",
        "description": "**写**：真实交付（stage_one → 盲测 → stage_two → engine_gate）。stage_one 过即入候选池"
                       "（candidate_stored=true）；正式库需再过 stage_two 与 engine_gate。必须 confirm=true。"
                       "universe 指定股票池：评估与全部交付门在池内算（与 dry_run_delivery 同池口径）；缺省 all=全市场。",
        "inputSchema": _obj({"multi_line_expr": _EXPR, "factor_name": {"type": "string"},
                             "comment": {"type": "string", "description": "机制与经济直觉（必填）"},
                             "mode": _MODE, "confirm": {"type": "boolean", "default": False},
                             "fundamentals": {"type": "boolean", "default": False},
                             "universe": _UNIVERSE},
                            ["multi_line_expr", "factor_name", "comment"]),
    },
    {
        "name": "memory_record",
        "description": "**写**：把一次评估写回 research_memory（跨 run 学习；直驱挖掘不写回会让系统记忆看不见）。"
                       "必须 confirm=true。universe 指定股票池（缺省 all）。",
        "inputSchema": _obj({"multi_line_expr": _EXPR, "factor_name": {"type": "string", "default": "expr"},
                             "mode": _MODE,
                             "split": {"type": "string", "enum": ["train", "val"], "default": "train"},
                             "run_id": {"type": "string", "default": "mcp-session"},
                             "confirm": {"type": "boolean", "default": False},
                             "universe": _UNIVERSE},
                            ["multi_line_expr"]),
    },
    {
        "name": "rsi_status",
        "description": "只读查看 RSI 状态：老虎机摘要 / 存档计数 / top3 / 最近 3 条台账（state_dir 必须仓库内）。",
        "inputSchema": _obj({"state_dir": {"type": "string"}}, ["state_dir"]),
    },
    {
        "name": "rsi_preflight",
        "description": "零面板批量静态预检 DSL 表达式（括号/算子/字段/结构风险），不耗评估预算。",
        "inputSchema": _obj({
            "exprs": {"type": "array", "items": {"type": ["object", "string"]},
                      "description": "[{name, expr}] 或 ['表达式', ...]"},
            "known_columns": {"type": "array", "items": {"type": "string"},
                              "description": "可用列清单（可选，缺省不校验字段）"},
            "use_genome": {"type": "boolean", "default": True,
                           "description": "是否启用基因组（默认 True）"},
            "genome_dir": {"type": "string",
                           "description": "基因组目录（仓库内可选，缺省用内置 genome）"},
        }, ["exprs"]),
    },
    {
        "name": "rsi_eval_round",
        "description": "跑一轮 RSI 闭环（预检→评估→打分→存档/老虎机更新）并直接返回压缩 ObservationPack。"
                       "eval_end 严禁 2025+；state_dir/probe_results_path 必须仓库内。",
        "inputSchema": _obj({
            "candidates": {"type": "array", "items": {"type": ["object", "string"]},
                           "description": "[{name, expr}] 或 ['表达式', ...]"},
            "eval_end": {"type": "string", "description": "可见窗截止日（≤2024-12-31）"},
            "state_dir": {"type": "string", "description": "RSI 状态目录（仓库内）"},
            "arm": {"type": "string", "description": "指定臂名（缺省由 UCB1 选择）"},
            "probe_results_path": {"type": "string", "description": "外部评估结果 JSON（可选）"},
            "dry_run": {"type": "boolean", "default": False},
            "max_items": {"type": "integer", "default": 20},
            "tokens_used": {"type": "integer", "default": 0},
            "use_genome": {"type": "boolean", "default": True,
                           "description": "是否启用基因组（默认 True）"},
            "genome_dir": {"type": "string",
                           "description": "基因组目录（仓库内可选，缺省用内置 genome）"},
        }, ["candidates", "eval_end", "state_dir"]),
    },
]

HANDLERS: dict[str, Callable[..., Any]] = {
    "get_thresholds": tools.get_thresholds,
    "release_session": tools.release_session,
    "list_fields": tools.list_fields,
    "describe_operator": tools.describe_operator,
    "precheck_expression": tools.precheck_expression,
    "list_runs": tools.list_runs,
    "run_summary": tools.run_summary,
    "memory_search": tools.memory_search,
    "ov_memory_search": tools.ov_memory_search,
    "memory_stats": tools.memory_stats,
    "eval_batch": tools.eval_batch,
    "eval_val": tools.eval_val,
    "library_similarity": tools.library_similarity,
    "dry_run_delivery": tools.dry_run_delivery,
    "submit_factor": tools.submit_factor,
    "memory_record": tools.memory_record,
    "rsi_status": tools.rsi_status,
    "rsi_preflight": tools.rsi_preflight,
    "rsi_eval_round": tools.rsi_eval_round,
}

assert set(HANDLERS) == {d["name"] for d in DESCRIPTORS}, "DESCRIPTORS 与 HANDLERS 必须一一对应"
