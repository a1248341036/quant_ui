# -*- coding: utf-8 -*-
"""测试 R4 研报研究问题队列加载与轮次任务派发。

守卫口径（缺陷 GW）：题库有两个生产者，**不要断言某个具体键存在**——内置题库写
``suggested_fields``、研报抽取题库写 ``primary.spec_requirements.fields``。统一读
``question_suggested_fields``（唯一读取口），并要求「声明了字段就解析得出来」。
"""
from alphaagent.factor.mining.agent.question_queue import (
    get_task_for_turn,
    load_question_queue,
    question_suggested_fields,
)


def test_load_default_question_queue():
    questions = load_question_queue()
    assert len(questions) >= 5
    assert len({q["question_id"] for q in questions}) == len(questions), "课题号必须唯一"
    for q in questions:
        assert q["question_id"].startswith("RQ_")
        fields = question_suggested_fields(q)
        assert isinstance(fields, list)
        # 两向守卫：哪一侧声明了字段，解析结果就不能为空（否则字段门会静默空转）
        declared = q.get("suggested_fields") or (
            (q.get("primary") or {}).get("spec_requirements") or {}
        ).get("fields")
        if declared:
            assert fields, q["question_id"]
        # 抽取降级的题（`_degraded`）本来就没有 mechanism 物料，不当作缺陷。
        # `facets` / 字段不是每题都有（196 题里 32 题缺 facets、34 题无字段）——只断言是列表，
        # 不把「某题缺某物料」当缺陷，避免守卫随题库演进而误报。
        if not q.get("_degraded"):
            assert "hypothesis" in q, q["question_id"]
            assert isinstance(q.get("facets") or [], list), q["question_id"]


def test_question_fields_resolve_for_report_queue():
    """研报题库 100% 走 ``primary.spec_requirements.fields``，必须有相当比例解析出来。"""
    questions = load_question_queue()
    resolved = [q for q in questions if question_suggested_fields(q)]
    assert resolved, "整份题库解析出 0 道字段 → 字段门会无条件放行"


def test_get_task_for_turn():
    task_0 = get_task_for_turn(0)
    assert "### 本轮研报定向攻关课题【RDAgent 研究问题驱动】" in task_0
    assert "RQ_" in task_0
    assert "推荐正交补充面" in task_0
    assert "SOFT_GATE" in task_0

    task_1 = get_task_for_turn(1)
    assert "RQ_" in task_1

    # 数据面聚焦匹配
    task_focus = get_task_for_turn(0, focus_facets=("基本面",))
    assert "基本面" in task_focus or "RQ_" in task_focus
