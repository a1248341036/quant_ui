"""回归：模拟盘「读数停在什么时候」的三态读数 + 失败必留痕（缺陷 OU / docs §70.285）。

修前两病，都在「失败长什么样」这一层：

①**成功有痕、失败无痕**。`paper_events` 真实语料 42/42 全是 `info`（两条成功路径各写一条），
  六个失败分支只 `return {"processed": "error"}` —— 换成 JSON 回给前端就消失了：账户
  `status` 仍是 `active`、`last_processed_date` 停在原地、库里没有一行说明为什么。
  真实语料的后果：账户 6「模拟盘A」最后估值 **2026-10-26**，其余三户 **2026-12-11**，
  落后 **34 个交易日**，页面上仍是一个绿色的 `active`。
②**读侧没有主语**。`account_summary` / `list_accounts` 只给净值与持仓，不给「这条曲线停在
  哪一天」，一条冻结一个半月的曲线与当天的曲线在 JSON 里同形。

处置三件（本文件逐条钉住）：
  · 六个失败分支统一走 `_failed()`，**先落一条 `error` 事件**再把错误返回；
  · `run_paper_trade` 的账户循环加隔离（一个账户抛异常不再拖垮同批其它账户）；
  · `account_staleness()` 唯一读法：`last_snapshot` / `asof` / `days_behind` / `stale` /
    `threshold_days` / `calendar_basis`，`stale=None` 的三种来源各有具名 note（纪律 373）。

**绝不加载面板**（AGENTS 内存红线）：日历与「最近估值日」全部显式传入。
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from core import trading_config as tc
from core.paper import account as paper_account
from core.paper import details as paper_details
from core.paper import rebalance as paper_rebalance

_REBALANCE = Path(paper_rebalance.__file__)
_DETAILS = Path(paper_details.__file__)


def _acc(**kw) -> dict:
    base = {"id": 6, "name": "模拟盘A", "status": "active",
            "last_processed_date": "2026-10-26",
            "last_rebalance_date": "2026-10-26"}
    base.update(kw)
    return base


# 34 个交易日的合成日历（真实语料是 2026-10-26 → 2026-12-11，这里只借形状）
_DAYS = [d.strftime("%Y-%m-%d")
         for d in pd.bdate_range("2026-10-27", periods=34)]
_CAL = ["2026-10-26"] + _DAYS
_ASOF = _CAL[-1]


# ── 一、三态真值表 ──────────────────────────────────────────────────────────
class TestThreeStates:
    def test_key_shape_is_constant(self):
        """三种状态键集合必须一样：读侧不用猜这一格是 0 还是缺键。"""
        shapes = []
        # 当前
        shapes.append(tuple(paper_details.account_staleness(
            _acc(last_processed_date=_ASOF), calendar=_CAL,
            last_dates={6: _ASOF}).keys()))
        # 落后
        shapes.append(tuple(paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: "2026-10-26"}).keys()))
        # 不可测（无估值）
        shapes.append(tuple(paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={}).keys()))
        # 不可测（无日历）
        shapes.append(tuple(paper_details.account_staleness(
            _acc(), calendar=[], last_dates={6: "2026-10-26"}).keys()))
        # 暂停
        shapes.append(tuple(paper_details.account_staleness(
            _acc(status="paused"), calendar=_CAL,
            last_dates={6: "2026-10-26"}).keys()))
        assert len(set(shapes)) == 1
        assert set(shapes[0]) == {
            "last_snapshot", "last_processed", "asof", "calendar_basis",
            "threshold_days", "days_behind", "stale", "staleness_note",
        }

    def test_current_reads_zero_not_none(self):
        """测过且为零 ⇒ `0` / `False`（纪律 342：三态不许坍缩）。"""
        rec = paper_details.account_staleness(
            _acc(last_processed_date=_ASOF), calendar=_CAL, last_dates={6: _ASOF})
        assert rec["days_behind"] == 0
        assert rec["stale"] is False
        assert rec["asof"] == _ASOF
        assert rec["last_snapshot"] == _ASOF
        assert rec["staleness_note"] is None

    def test_stale_counts_trading_days_after_last_snapshot(self):
        """真实语料的形状：停在 2026-10-26 ⇒ 落后 34 个交易日、判滞后。"""
        rec = paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: "2026-10-26"})
        assert rec["days_behind"] == 34
        assert rec["stale"] is True
        assert "34" in rec["staleness_note"]
        assert "2026-10-26" in rec["staleness_note"]

    def test_no_snapshot_is_unmeasurable_not_stale(self):
        """没有估值记录 ⇒ `None`，不是「落后 0 天」也不是「滞后」。"""
        rec = paper_details.account_staleness(_acc(), calendar=_CAL, last_dates={})
        assert rec["last_snapshot"] is None
        assert rec["days_behind"] is None
        assert rec["stale"] is None
        assert "无估值记录" in rec["staleness_note"]

    def test_no_calendar_is_unmeasurable_and_says_so(self):
        rec = paper_details.account_staleness(_acc(), calendar=[],
                                              last_dates={6: "2026-10-26"})
        assert rec["asof"] is None
        assert rec["days_behind"] is None
        assert rec["stale"] is None
        assert "无交易日历" in rec["staleness_note"]

    def test_paused_account_keeps_days_but_does_not_judge(self):
        """暂停账户的滞后不是异常：天数照算，`stale` 不判读（带理由）。"""
        rec = paper_details.account_staleness(
            _acc(status="paused"), calendar=_CAL, last_dates={6: "2026-10-26"})
        assert rec["days_behind"] == 34
        assert rec["stale"] is None
        assert "暂停" in rec["staleness_note"]


# ── 二、阈值与尺子 ──────────────────────────────────────────────────────────
class TestThresholdAndRuler:
    def test_threshold_comes_from_config_center(self):
        assert isinstance(tc.PAPER_STALE_TRADING_DAYS, int)
        assert tc.PAPER_STALE_TRADING_DAYS == 5
        src = _DETAILS.read_text(encoding="utf-8")
        assert "trading_config.PAPER_STALE_TRADING_DAYS" in src
        # 判定处不许出现写死的 5（阈值只在配置中心）
        seg = src[src.index("def account_staleness("):]
        assert not re.search(r"behind\s*>\s*5\b", seg)

    def test_threshold_is_strict_greater_than(self):
        n = tc.PAPER_STALE_TRADING_DAYS
        eq = _CAL[-(n + 1)]          # 正好落后 n 个交易日
        over = _CAL[-(n + 2)]        # 落后 n+1 个交易日
        assert paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: eq})["days_behind"] == n
        assert paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: eq})["stale"] is False
        assert paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: over})["stale"] is True

    def test_records_the_ruler_it_used(self):
        """纪律 388：裁决随身携带尺子——`asof` / 阈值 / 尺子名字必须在同一条记录里。"""
        rec = paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: "2026-10-26"})
        assert rec["asof"] == _ASOF
        assert rec["threshold_days"] == tc.PAPER_STALE_TRADING_DAYS
        assert rec["calendar_basis"] == paper_details._STALE_BASIS_SNAPSHOT

    def test_custom_basis_is_reported_back(self):
        rec = paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={6: "2026-10-26"},
            basis="panel_trading_calendar")
        assert rec["calendar_basis"] == "panel_trading_calendar"

    def test_last_dates_lookup_single_call(self):
        """传进来的 `last_dates` 必须被用上（否则 N 个账户 = N 次查询）。"""
        rec = paper_details.account_staleness(
            _acc(), calendar=_CAL, last_dates={999: _ASOF})
        assert rec["last_snapshot"] is None       # 只认 dict，不偷偷回查


# ── 三、失败必留痕 ──────────────────────────────────────────────────────────
class TestFailureLeavesTrace:
    def test_failed_writes_error_event_then_returns_error(self, monkeypatch):
        seen = []
        monkeypatch.setattr(paper_rebalance, "_add_event",
                            lambda aid, d, level, msg: seen.append((aid, d, level, msg)))
        out = paper_rebalance._failed(
            6, pd.Timestamp("2026-12-11"),
            {"account_id": 6, "name": "模拟盘A"}, "因子回放失败: ValueError: boom")
        assert out["processed"] == "error"
        assert out["message"].endswith("boom")
        assert out["account_id"] == 6
        assert len(seen) == 1
        aid, date, level, msg = seen[0]
        assert (aid, date, level) == (6, "2026-12-11", "error")
        assert "boom" in msg

    def test_event_write_failure_does_not_swallow_the_error(self, monkeypatch):
        """事件写不进去也不许把原始错误换成 `raise`。"""
        def boom(*a, **kw):
            raise RuntimeError("db locked")
        monkeypatch.setattr(paper_rebalance, "_add_event", boom)
        out = paper_rebalance._failed(
            6, pd.Timestamp("2026-12-11"), {"account_id": 6}, "因子回放失败: X")
        assert out["processed"] == "error"
        assert out["message"] == "因子回放失败: X"

    def test_every_error_return_goes_through_failed(self):
        """源码结构锁：`processed: error` 只允许出现在 `_failed` 一个出口里。"""
        src = _REBALANCE.read_text(encoding="utf-8")
        assert src.count('"processed": "error"') == 1
        body = src[src.index("def _failed("):src.index("def _run_one_event(")]
        assert '"processed": "error"' in body
        # 失败分支都改成调 `_failed` 了（六个 → 至少 8 处调用点）。
        # 缺陷 JV（§1.48）新增第 11 处：alpha 账户没拿到外部分数矩阵时必须在
        # `run_backtest` 之前就报失败，不许回落到 `factor=<因子库 id>` 硬跑。
        # 锁改成下界——这条锁守的是「失败必须有痕迹」，不是「调用点恰好有几个」。
        assert src.count("return _failed(") >= 11

    def test_success_events_stay_info_only_for_ok_paths(self):
        """成功路径仍是 `info`：本缺陷只加失败痕迹，不改成功事件的级别。"""
        src = _REBALANCE.read_text(encoding="utf-8")
        info_calls = re.findall(r'_add_event\([^\n]*"info"', src)
        assert len(info_calls) == 2

    def test_account_loop_is_isolated(self):
        """一个账户抛异常不许中断整批（修前会一路穿过 `run_paper_trade`）。"""
        src = _REBALANCE.read_text(encoding="utf-8")
        seg = src[src.index("def run_paper_trade("):src.index("def _event_bt_start(")]
        assert "try:" in seg and "except Exception as exc:" in seg
        assert "_failed(int(acc[\"id\"])" in seg


# ── 四、读侧接线 ────────────────────────────────────────────────────────────
class TestReadSide:
    def test_list_accounts_attaches_staleness(self, monkeypatch):
        rows = [_acc(), _acc(id=7, name="ML组合", last_processed_date=_ASOF)]
        monkeypatch.setattr(paper_details, "snapshot_calendar", lambda: list(_CAL))
        monkeypatch.setattr(paper_details, "snapshot_last_dates",
                            lambda: {6: "2026-10-26", 7: _ASOF})
        out = paper_account._with_staleness(rows)
        assert out[0]["days_behind"] == 34 and out[0]["stale"] is True
        assert out[1]["days_behind"] == 0 and out[1]["stale"] is False
        # 三个扁平键是给前端/其它消费点的便捷读法，与嵌套块必须一致
        for acc in out:
            assert acc["last_snapshot"] == acc["staleness"]["last_snapshot"]
            assert acc["days_behind"] == acc["staleness"]["days_behind"]
            assert acc["stale"] == acc["staleness"]["stale"]

    def test_account_summary_uses_panel_calendar(self, monkeypatch):
        panel = pd.DataFrame({"date": pd.to_datetime(_CAL), "code": ["X"] * len(_CAL),
                              "close": [1.0] * len(_CAL)})
        monkeypatch.setattr(paper_rebalance, "get_account", lambda aid: _acc())
        monkeypatch.setattr(paper_rebalance, "account_equity",
                            lambda aid: [{"date": "2026-10-26", "equity": 100.0}])
        monkeypatch.setattr(paper_rebalance, "enrich_positions",
                            lambda aid, p: [])
        monkeypatch.setattr(paper_rebalance, "account_orders", lambda aid: [])
        monkeypatch.setattr(paper_rebalance, "account_trades", lambda aid: [])
        monkeypatch.setattr(paper_details, "snapshot_last_dates",
                            lambda: {6: "2026-10-26"})
        out = paper_rebalance.account_summary(6, panel)
        rec = out["staleness"]
        assert rec["calendar_basis"] == "panel_trading_calendar"
        assert rec["asof"] == _ASOF
        assert rec["days_behind"] == 34
        assert rec["stale"] is True

    def test_account_summary_empty_panel_is_unmeasurable(self, monkeypatch):
        monkeypatch.setattr(paper_rebalance, "get_account", lambda aid: _acc())
        monkeypatch.setattr(paper_rebalance, "account_equity", lambda aid: [])
        monkeypatch.setattr(paper_rebalance, "enrich_positions", lambda aid, p: [])
        monkeypatch.setattr(paper_rebalance, "account_orders", lambda aid: [])
        monkeypatch.setattr(paper_rebalance, "account_trades", lambda aid: [])
        monkeypatch.setattr(paper_details, "snapshot_last_dates",
                            lambda: {6: "2026-10-26"})
        out = paper_rebalance.account_summary(6, pd.DataFrame())
        assert out["staleness"]["stale"] is None
        assert out["staleness"]["days_behind"] is None
        assert "无交易日历" in out["staleness"]["staleness_note"]


# ── 五、真语料不变式（只读，绝不加载面板） ──────────────────────────────────
class TestRealCorpus:
    def _guard(self):
        cal = paper_details.snapshot_calendar()
        last = paper_details.snapshot_last_dates()
        if not cal or not last:
            pytest.skip("本机模拟盘库为空：不构造语料")
        return cal, last

    def test_asof_is_max_snapshot_date(self):
        cal, last = self._guard()
        assert cal == sorted(set(cal))
        assert max(last.values()) == cal[-1]

    def test_every_account_reads_a_verdict_not_a_blank(self):
        cal, last = self._guard()
        for aid, lsd in last.items():
            rec = paper_details.account_staleness(
                {"id": aid, "status": "active"}, calendar=cal, last_dates=last)
            assert rec["asof"] == cal[-1]
            assert isinstance(rec["days_behind"], int) and rec["days_behind"] >= 0
            assert rec["stale"] in (True, False)
            assert rec["last_snapshot"] == lsd
