"""组合保存路径的因子名校验（缺陷 JS）。

修前 `save_composite` 对因子名零校验：拼错的名字被原子写进 `composites.json`，
此后每次回测都在引擎深处报「未知因子: xxx」，而保存当时返回的是「成功」。
本文件同时钉住「组合保存」与「引擎补齐」对同一个名字给出同一答案。
"""

from __future__ import annotations

import inspect
import json

import pandas as pd
import pytest

from core import composites as comp
from core.engine import factors as eng_factors
from core.factor_registry import (
    MA_CROSS_MAX,
    factor_options,
    is_engine_factor_name,
    parse_ma_cross,
)


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """把 composites.json 重定向到临时目录，绝不碰真实 data/。"""
    path = tmp_path / "composites.json"
    monkeypatch.setattr(comp, "COMPOSITES_FILE", path)
    return path


# ---------------------------------------------------------------- 拒绝非法名

def test_typo_name_rejected_and_nothing_written(store):
    with pytest.raises(ValueError) as ei:
        comp.save_composite("t", {"mom200": 1.0})
    msg = str(ei.value)
    assert "未知因子" in msg and "mom200" in msg
    assert not store.exists(), "被拒的组合不许落盘"


def test_unknown_name_lists_all_bad_names(store):
    with pytest.raises(ValueError) as ei:
        comp.save_composite("t", {"mom20": 1.0, "bogus1": 0.5, "bogus2": -0.5})
    msg = str(ei.value)
    assert "bogus1" in msg and "bogus2" in msg and "mom20" not in msg.split("（")[0]


@pytest.mark.parametrize("bad", [
    "ma_cross10_5",     # fast > slow
    "ma_cross0_120",    # fast = 0
    "ma_cross624_120",  # 超出 MA_CROSS_MAX
    "ma_cross1_1",      # fast == slow
    "ma_cross10_",      # 形状不符
])
def test_illegal_ma_cross_rejected(store, bad):
    with pytest.raises(ValueError) as ei:
        comp.save_composite("t", {bad: 1.0})
    assert "未知因子" in str(ei.value)
    assert not store.exists()


def test_non_numeric_weight_names_the_factor(store):
    with pytest.raises(ValueError) as ei:
        comp.save_composite("t", {"mom20": "abc"})
    msg = str(ei.value)
    assert "mom20" in msg and "不是数字" in msg
    assert not store.exists()


# ---------------------------------------------------------------- 放行合法名

def test_dynamic_ma_cross_accepted_and_persisted(store):
    item = comp.save_composite("t", {"ma_cross10_120": 0.5, "mom20": 1})
    assert item["weights"] == {"ma_cross10_120": 0.5, "mom20": 1.0}
    on_disk = json.loads(store.read_text(encoding="utf-8"))
    assert on_disk["t"]["weights"]["ma_cross10_120"] == 0.5
    # 回读一致（float 化由保存时完成，不是读的时候才转）
    assert comp.load_composites()["t"]["weights"]["mom20"] == 1.0


@pytest.mark.parametrize("name", [o["name"] for o in factor_options()])
def test_every_registry_option_is_savable(store, name):
    comp.save_composite("t", {name: 1.0})
    assert name in comp.load_composites()["t"]["weights"]


def test_directions_become_bool_and_names_kept(store):
    item = comp.save_composite("t", {"mom20": 1.0}, {"mom20": 0, "vol20": 1})
    assert item["directions"] == {"mom20": False, "vol20": True}


def test_empty_name_and_empty_weights_still_rejected(store):
    with pytest.raises(ValueError):
        comp.save_composite("  ", {"mom20": 1.0})
    with pytest.raises(ValueError):
        comp.save_composite("t", {})


def test_duplicate_save_overwrites_same_key(store):
    comp.save_composite("t", {"mom20": 1.0})
    comp.save_composite("t", {"vol20": 1.0})
    data = comp.load_composites()
    assert list(data) == ["t"]
    assert data["t"]["weights"] == {"vol20": 1.0}


# ---------------------------------------------------------------- 坏文件要出声

def test_corrupt_file_warns_and_returns_empty(store, capsys):
    store.write_text("{not json", encoding="utf-8")
    assert comp.load_composites() == {}
    err = capsys.readouterr().err
    assert "警告" in err and "composites.json" in err, "静默回 {} 会让下一次保存清零整份文件"


def test_missing_file_is_silent(store, capsys):
    assert comp.load_composites() == {}
    assert capsys.readouterr().err == ""


# ------------------------------------------------- 保存校验与引擎补齐同一答案

@pytest.mark.parametrize("name,ok", [
    ("mom20", True),
    ("ma_cross5_10", True),
    ("ma_cross10_120", True),
    ("ma_cross1_500", True),
    ("ma_cross1_501", False),
    ("ma_cross120_10", False),
    ("ma_cross_10_120", False),
    ("pred", True),        # 注册表有（外部注入），组合校验按名字放行，运行期由注入负责
    ("composite", True),
    ("nope", False),
])
def test_parse_ma_cross_and_registry_agree(name, ok):
    assert is_engine_factor_name(name) is ok


def test_engine_fills_exactly_what_save_allows():
    """引擎能补出来的参数化因子集合 == 组合保存放行的集合。"""
    close = pd.DataFrame(
        {"000001.SZ": [1.0 + 0.01 * i for i in range(60)]},
        index=pd.date_range("2024-01-01", periods=60, freq="B"),
    )
    names = ["ma_cross5_10", "ma_cross10_120", "ma_cross1_500",
             "ma_cross1_501", "ma_cross120_10", "ma_cross0_5", "ma_cross10_5"]
    for name in names:
        frames: dict = {}
        eng_factors._ensure_ma_cross_factor(frames, close, name)
        assert (name in frames) is is_engine_factor_name(name), name


# ---------------------------------------------------------------- 源码结构锁

def test_bounds_are_single_sourced():
    """参数区间只有注册表一份；引擎不许再写一遍正则/魔数。"""
    src = inspect.getsource(eng_factors._ensure_ma_cross_factor)
    assert "parse_ma_cross" in src
    assert "fullmatch" not in src and "500" not in src.replace("ma_cross1_500", "")
    assert MA_CROSS_MAX == 500


def test_save_composite_validates_names():
    src = inspect.getsource(comp.save_composite)
    assert "is_engine_factor_name" in src
    assert "未知因子" in src
