"""`scripts/fix_report_encoding.py` 的编码判定与转码行为测试。

为什么值得单独测
----------------
这个脚本动的是**历史实验产物**。转错的后果不是报错，而是「值被静默改坏、
JSON 仍然能解析」—— 那会让下游所有按 report 统计的结论失效，而且很难发现。

最重要的一条回归
----------------
第一版用「UTF-8 能解就是 UTF-8」判据，把 2 个真 UTF-8 文件误判成 GBK 并准备
改写（`20261028_122353_icir_push` 等）。幸好在 `--apply` 前发现。
本文件用 `test_utf8_with_chinese_is_not_misjudged_as_gbk` 钉住这个方向。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from fix_report_encoding import detect, scan  # noqa: E402


def _write_gbk(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(obj, ensure_ascii=False, indent=1).encode("gbk"))


def _write_utf8(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


# ── detect(): 判定本身 ──────────────────────────────────────────────────


# 样本量说明：charset_normalizer 在 <100 字节时不稳定（实测 34B 的 GBK 会被
# 判成 cp949 韩文、60B 的非 JSON 中文会被判成 utf_16_be）。真实 report.json
# 都是 5–25 KB，所以测试样本一律用 ≥200 字节，与实战同量级。


def test_detect_utf8_with_chinese() -> None:
    raw = json.dumps(
        {"k": "超额年化 夏普 最大回撤 月度超额胜率" * 10}, ensure_ascii=False
    ).encode("utf-8")
    verdict, enc = detect(raw)
    assert verdict == "utf8"


def test_detect_gbk_with_chinese() -> None:
    raw = json.dumps(
        {"k": "超额年化 夏普 最大回撤 月度超额胜率" * 10}, ensure_ascii=False
    ).encode("gbk")
    verdict, enc = detect(raw)
    assert verdict == "gb"
    assert enc in {"gb18030", "gbk", "gb2312", "cp936"}


def test_detect_pure_ascii() -> None:
    assert detect(b'{"i": 2}')[0] == "utf8"


def test_utf8_with_chinese_is_not_misjudged_as_gbk() -> None:
    """核心回归：UTF-8 中文字节不能被判成 GBK。

    第一版脚本在这里判反了 —— 它会把这些文件转成 GBK 解释下的乱码。
    """
    raw = ('{"s":"' + "超额年化夏普最大回撤" * 30 + '"}').encode("utf-8")
    verdict, enc = detect(raw)
    assert verdict == "utf8", f"UTF-8 内容被判成 {enc}"


def test_gbk_with_many_chinese_is_not_misjudged_as_utf8() -> None:
    """反方向：大量中文的 GBK 不能被判成 UTF-8（第一版在这里漏判）。"""
    raw = ('{"s":"' + "超额年化夏普最大回撤" * 30 + '"}').encode("gbk")
    assert detect(raw)[0] == "gb"


# ── scan(): 文件级行为 ──────────────────────────────────────────────────


def test_utf8_file_is_skipped(tmp_path: Path) -> None:
    p = tmp_path / "run_a" / "report.json"
    _write_utf8(p, {"run_id": "a", "note": "时间隔离"})
    recs = scan(tmp_path, "*/report.json")
    assert len(recs) == 1
    assert recs[0]["action"] == "skip"
    assert "已是 UTF-8" in recs[0]["note"]


def test_gbk_file_is_detected_for_conversion(tmp_path: Path) -> None:
    p = tmp_path / "run_b" / "report.json"
    obj = {"run_id": "b", "time_isolation": "训练含挖掘期数据用于拟合", "folds": 2}
    _write_gbk(p, obj)
    rec = scan(tmp_path, "*/report.json")[0]
    assert rec["action"] == "convert"
    # 核心不变量：解出的文本语义必须与原对象完全相等
    assert rec["parsed"] == obj
    assert json.loads(rec["text"]) == obj


def test_gbk_chinese_survives_roundtrip(tmp_path: Path) -> None:
    """中文不能变成问号。"""
    p = tmp_path / "run_c" / "report.json"
    obj = {"s": "超额年化夏普最大回撤月度超额胜率覆盖月数"}
    _write_gbk(p, obj)
    rec = scan(tmp_path, "*/report.json")[0]
    assert rec["action"] == "convert"
    assert rec["text"].count("\ufffd") == 0
    assert rec["parsed"]["s"] == obj["s"]


def test_gbk_text_that_is_not_json_reports_error(tmp_path: Path) -> None:
    """能解码但内容不是 JSON ⇒ error（历史产物损坏，不能当正常文件转）。"""
    p = tmp_path / "run_e" / "report.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(("{ 这不是合法的 json 结构 " + "中文说明文字" * 40).encode("gbk"))
    recs = scan(tmp_path, "*/report.json")
    assert len(recs) == 1
    assert recs[0]["action"] == "error"
    assert "不是合法 JSON" in recs[0]["note"]


def test_mixed_directory_counts_are_separated(tmp_path: Path) -> None:
    _write_utf8(tmp_path / "r1" / "report.json", {"s": "中文内容" * 10})
    _write_gbk(tmp_path / "r2" / "report.json", {"s": "数值内容" * 10})
    _write_utf8(tmp_path / "r3" / "report.json", {"s": "中文内容" * 10})
    recs = scan(tmp_path, "*/report.json")
    assert len(recs) == 3
    assert sum(1 for r in recs if r["action"] == "skip") == 2
    assert sum(1 for r in recs if r["action"] == "convert") == 1


def test_ascii_only_file_is_skipped(tmp_path: Path) -> None:
    p = tmp_path / "r" / "report.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b'{"i": 2}')
    assert scan(tmp_path, "*/report.json")[0]["action"] == "skip"


def test_non_matching_glob_returns_empty(tmp_path: Path) -> None:
    _write_utf8(tmp_path / "r1" / "report.json", {"i": 1})
    assert scan(tmp_path, "*/other.json") == []


@pytest.mark.parametrize("n_keys", [1, 13, 30])
def test_key_count_is_preserved(tmp_path: Path, n_keys: int) -> None:
    """真实文件是 13/25 键；转码不能增删键。"""
    obj = {f"key{i}": f"值{i}" * 5 for i in range(n_keys)}
    _write_gbk(tmp_path / "r" / "report.json", obj)
    rec = scan(tmp_path, "*/report.json")[0]
    assert rec["action"] == "convert"
    assert len(rec["parsed"]) == n_keys
