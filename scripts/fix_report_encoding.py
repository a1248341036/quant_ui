"""把历史 report.json 的非 UTF-8 编码统一成 UTF-8。

相关缺陷
--------
**BF**：`artifacts/alphaagent/stacking/20260905_173343/report.json` 以 GBK
写盘，UTF-8 读取会抛 `UnicodeDecodeError`。危险之处不是崩溃，而是**扫库脚本
普遍用 `try/except` 跳过读不了的报告** ⇒ 这个 run 会被静默漏掉，而
「88 个 run」这个分母就在不同脚本里各说各话（缺陷 BK 的成因之一）。

涉及行为
--------
`Path.read_text()` 默认 UTF-8；`json.load()` 用 `open()` 的 locale 默认编码
（Windows 是 GBK）—— 同一个文件在不同脚本里行为不同，所以必须一次性抹平。

为什么不用「UTF-8 能解就是 UTF-8」这个判据
------------------------------------------
**这是本脚本第一版犯的错。** 实测（`scripts/fix_report_encoding.py` 的历史
版本 + 独立验证）：GBK 常用汉字里 **1920 / 20902 = 9.2%** 的双字节序列
**同时是合法 UTF-8**：

    汉字   GBK 字节   被 UTF-8 解成
    一     d2 bb       һ  U+04BB（西里尔）
    业     d2 b5       ҵ  U+04B5
    专     d7 a8       ר  U+05E8（希伯来）
    值     d6 b5       ֵ  U+05B5

所以「UTF-8 解码成功」既不能证明是 UTF-8，也不能证明不是 GBK。
第一版据此只发现了 1 个 GBK 文件；改用统计式检测后又发现 2 个
（`20261028_122353_icir_push`、`20261028_20261028_113535_icir`，
各 21KB / 25 键）—— 它们其实是**真正的 UTF-8**，被我的启发式误判成 GBK。
**误判的代价比漏判更大：漏判只是读到乱码，误判会把正常文件写坏。**

结论：不自己造启发式，用 `charset_normalizer`（`requests` 的既有依赖）。

它的能力边界（实测）
--------------------
    真 GBK 5628 字节整份文件      → gb18030   ✅
    UTF-8 大量中文                → utf_8     ✅
    UTF-8 少量中文                → utf_8     ✅
    纯 ASCII                      → ascii     ✅
    GBK 少量中文（几个字，~15 字节）→ utf_8    ⚠ 无法区分

最后一行是信息论下限：十几个字节的样本里，两种解释都是合法序列。
这类文件按 UTF-8 读会得到 1–2 个错字，影响可忽略，且无正确解法。

设计约束
--------
1. **默认 dry-run**：`--apply` 才写盘。历史产物改动必须显式确认。
2. **备份不覆盖**：原文件存成 `<name>.gbk.bak`；已有备份则跳过，不覆盖。
3. **语义等价校验**：转码前后都 `json.loads`，两次结果 `==`。
   只比 key 集合不够 —— 值被转坏时 key 仍然一样。
4. **只处理可判定的**：`charset_normalizer` 给不出 `best()` 时报 error，不猜。
5. **库缺失时降级**：没有 `charset_normalizer` 就退回「UTF-8 严格解码失败
   → 试 GBK」，并明确提示当前是降级模式（会漏掉字节巧合的文件）。

用法
----
    python scripts/fix_report_encoding.py                 # 只报告，不写
    python scripts/fix_report_encoding.py --apply         # 转码并备份
    python scripts/fix_report_encoding.py --root <dir> --glob "*/report.json"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_ROOT = Path("artifacts/alphaagent/stacking")
DEFAULT_GLOB = "*/report.json"

# 判为「已经是 UTF-8，不用动」的编码名
_UTF8_NAMES = {"utf_8", "utf8", "ascii", "utf_8_sig"}
# 判为「需要转码」的编码名（GB18030 是 GBK 的超集）
_GB_NAMES = {"gb18030", "gbk", "gb2312", "cp936", "hz"}

try:
    from charset_normalizer import from_bytes as _cn_from_bytes

    _HAS_CN = True
except ImportError:  # pragma: no cover - 环境缺库时的降级路径
    _HAS_CN = False
    _cn_from_bytes = None


def detect(raw: bytes) -> tuple[str, str]:
    """返回 (判定, 编码名)。判定 ∈ {"utf8", "gb", "unknown"}。"""
    if _HAS_CN:
        best = _cn_from_bytes(raw).best()
        if best is None:
            return "unknown", "<charset_normalizer 无法判定>"
        enc = (best.encoding or "").lower().replace("-", "_")
        if enc in _UTF8_NAMES:
            return "utf8", enc
        if enc in _GB_NAMES:
            return "gb", enc
        return "unknown", enc

    # 降级路径：只能判断「严格 UTF-8 能不能解」
    try:
        raw.decode("utf-8")
        return "utf8", "utf-8(strict)"
    except UnicodeDecodeError:
        try:
            t = raw.decode("gbk")
        except UnicodeDecodeError:
            return "unknown", "<gbk 也解不了>"
        if t.count("\ufffd"):
            return "unknown", "<gbk 含替换字符>"
        return "gb", "gbk(fallback)"


def scan(root: Path, pattern: str) -> list[dict]:
    findings: list[dict] = []
    for p in sorted(root.glob(pattern)):
        if not p.is_file():
            continue
        raw = p.read_bytes()
        rec: dict = {"path": p, "size": len(raw), "action": "skip", "note": ""}

        verdict, enc = detect(raw)

        if verdict == "utf8":
            rec["note"] = f"已是 UTF-8（{enc}）"
            findings.append(rec)
            continue
        if verdict == "unknown":
            rec["action"] = "error"
            rec["note"] = f"编码无法判定：{enc}"
            findings.append(rec)
            continue

        # verdict == "gb"：解码 → 校验 JSON → 语义等价
        try:
            text = raw.decode(enc if enc in ("gb18030", "gbk", "gb2312", "cp936") else "gb18030")
        except (UnicodeDecodeError, LookupError) as e:
            rec["action"] = "error"
            rec["note"] = f"{enc} 解码失败：{e}"
            findings.append(rec)
            continue
        if text.count("\ufffd"):
            rec["action"] = "error"
            rec["note"] = f"{enc} 解码含 {text.count(chr(0xFFFD))} 个替换字符"
            findings.append(rec)
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            rec["action"] = "error"
            rec["note"] = f"{enc} 解出的文本不是合法 JSON：{e}"
            findings.append(rec)
            continue

        rec["action"] = "convert"
        rec["note"] = f"{enc} → UTF-8，{len(parsed)} 个顶层键"
        rec["text"] = text
        rec["parsed"] = parsed
        findings.append(rec)
    return findings


def main() -> int:
    ap = argparse.ArgumentParser(description="统一 report.json 编码为 UTF-8")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--glob", default=DEFAULT_GLOB)
    ap.add_argument("--apply", action="store_true", help="实际写盘（默认 dry-run）")
    args = ap.parse_args()

    if not args.root.exists():
        sys.exit(f"目录不存在：{args.root}")
    if not _HAS_CN:
        print("[warn] 未安装 charset_normalizer，降级为严格 UTF-8 探测")
        print("       GBK 字节恰好是合法 UTF-8 的文件会被漏判（实测占 9.2%）")
        print("       建议：pip install charset-normalizer")
        print()

    findings = scan(args.root, args.glob)
    if not findings:
        sys.exit(f"没找到匹配 {args.glob} 的文件（root={args.root}）")

    total = len(findings)
    n_utf8 = sum(1 for f in findings if f["action"] == "skip")
    to_conv = [f for f in findings if f["action"] == "convert"]
    errors = [f for f in findings if f["action"] == "error"]

    print(f"扫描 {args.root} / {args.glob}")
    print(f"  总计 {total} / 已是 UTF-8 {n_utf8} / 待转 {len(to_conv)} / 异常 {len(errors)}")

    for f in errors:
        print(f"  [ERROR] {f['path']}：{f['note']}")

    if not to_conv:
        print("无需转码。")
        return 1 if errors else 0

    for f in to_conv:
        p: Path = f["path"]
        bak = p.with_suffix(p.suffix + ".gbk.bak")
        print(f"\n  {p}")
        print(f"    {f['note']}")
        if bak.exists():
            print(f"    [SKIP] 备份已存在，先人工确认：{bak.name}")
            continue
        if not args.apply:
            print("    [dry-run] 加 --apply 执行")
            continue

        bak.write_bytes(p.read_bytes())  # 字节级备份，不走文本解码
        out = f["text"].encode("utf-8")
        p.write_bytes(out)

        # 写后复验：能被 UTF-8 读、JSON 能解、与转码前语义相等
        back = p.read_text(encoding="utf-8")
        if json.loads(back) != f["parsed"]:
            p.write_bytes(bak.read_bytes())
            print("    [FAIL] 转码后语义不一致，已用备份回滚")
            errors.append(f)
            continue
        print(f"    [OK] 已转为 UTF-8（{len(out)} bytes），备份 {bak.name}")

    print()
    if errors:
        print(f"有 {len(errors)} 个文件需人工处理。")
        return 1
    print("全部完成。" if args.apply else "dry-run 结束。加 --apply 执行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
