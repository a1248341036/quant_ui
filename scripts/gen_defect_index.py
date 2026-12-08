"""从诊断文档自动生成缺陷索引 + 复核清单。

为什么要有这个脚本
------------------
`docs/alphaagent_effect_diagnosis_20261203.md` 已 8.4k 行、71 个缺陷编号散在
三种表格格式里（3 列 / 4 列 / 5 列）+ 行内「缺陷 XX」引用。手工维护索引必然漂移
—— 这正是缺陷 CQ（`ruler_source` 注释表与实现差 2 个值）的同型问题。

所以索引不手写，而是每次从文档机械抽取。文档改了，重跑这个脚本即可，永不失同步。

用法
----
    .venv\\Scripts\\python.exe scripts\\gen_defect_index.py            # 重写索引
    .venv\\Scripts\\python.exe scripts\\gen_defect_index.py --check    # 只校验，不写

`--check` 在索引与文档不一致时返回非零，可挂 CI / 预提交钩子。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DOC = Path("docs/alphaagent_effect_diagnosis_20261203.md")
OUT = Path("docs/alphaagent_defect_index.md")

# 表格行：| **XX** | ... |   或   | XX（新） | ... |
_ROW = re.compile(r"^\|\s*(?:\*\*)?([A-Z]{2})(?:（新）)?(?:\*\*)?\s*\|(.+)$")
# 行内引用：缺陷 XX
_INLINE = re.compile(r"缺陷\s*([A-Z]{2})")
# 标题里的状态注记：`…（缺陷 KW，2026-12-09 已修）`。
# 只在**没有表格状态列**时兜底用 —— 缺陷 KW/KU/KV 一族全部只有标题注记，
# 修前索引的「最终状态」列对它们一律显示「—」，读起来像「还没处置」。
# 形状严格钉成「，YYYY-MM-DD 已修」，避免把正文里的任意叙述当状态。
_HDR_STATUS = re.compile(r"缺陷\s*[A-Z]{2}[、，,]\s*(20\d{2}-\d{2}-\d{2})\s*(已修|已结案)")
# 复核清单问题里的圈号（顺序即提问顺序）
_MARK = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳㉑㉒㉓㉔㉕㉖"
# 「§36.7 清单第 N 问」/「§36.7 新增第 X 问」这类小节标题
_SEC_Q = re.compile(r"§36\.7.*?第\s*(?:(\d+)|([①-㉖]))\s*问")
# 「§36.7 清单的补充」这类没有「第 N 问」的标题 —— 需要在该节里找第一个未占用的圈号
_SEC_ADD = re.compile(r"§36\.7.*(?:清单的补充|再加一问)")
# §36.7 原始四问所在节
_SEC_BASE = re.compile(r"^#+\s*36\.7")
# §36.7 原始清单用的是 markdown 有序列表 `1. ` 而不是圈号
_ORD = re.compile(r"^(\d+)\.\s+(.+)$")


def _clean(s: str) -> str:
    """去掉 markdown 加粗与行内代码反引号，压缩空白。"""
    s = s.replace("**", "").strip()
    s = s.replace("`", "")
    return re.sub(r"\s+", " ", s)


def _split_row(rest: str) -> list[str]:
    cols = [c.strip() for c in rest.split("|")]
    while cols and not cols[-1]:
        cols.pop()
    return cols


def _find_question(lines: list[str], start: int, mark: str, window: int = 40) -> str:
    """从 start 行往后 window 行内，找第一行含 mark 且像「一句问话」的正文。

    为什么不用单条正则：清单各问的行首格式不统一（`> ⑦ **...` 与 `> **⑥ ...`
    都出现过），单条正则必然漏 —— 第一版就因此只抓到 12/24 条。
    改为「先按小节标题定位编号，再在该小节里找圈号」，与格式解耦。
    """
    for ln in lines[start : start + window]:
        s = ln.strip()
        if mark not in s:
            continue
        body = s.lstrip(">").strip().replace("**", "")
        idx = body.find(mark)
        if idx < 0:
            continue
        body = body[idx + 1 :].strip()
        # 原文有两种写法：㉒「问题」  与  ⑥ 「问题」——说明
        # 若以引号开头，去掉配对的那一对（说明部分保留）
        if body.startswith("\u300c"):
            body = body[1:]
            close = body.find("\u300d")
            if close >= 0:
                body = body[:close] + body[close + 1 :]
        body = body.strip()
        body = re.sub(r"\s+", " ", body)
        if len(body) >= 8:
            return body
    return ""


def parse_questions(lines: list[str]) -> list[tuple[str, str]]:
    """抽取 §36.7 复核清单的全部问题，按圈号顺序返回。

    两路来源：
    1. 各章节末的「### XX.N §36.7 清单第 N 问」小节；
    2. §36.7 原始小节里的基础四问。
    去重后按圈号排序 —— 圈号顺序即提问顺序，不是行号顺序（原始四问在 §36.7，
    行号比后面各节小；补充的 ⑤..㉔ 行号更大，混在一起必须按圈号排）。
    """
    found: dict[str, str] = {}

    # 路 1：后续章节补充的问
    for i, ln in enumerate(lines):
        m = _SEC_Q.search(ln)
        head = ln.lstrip()
        if m and (head.startswith("#") or head.startswith("**")):
            mark = m.group(2)
            if not mark:
                n = int(m.group(1))
                mark = _MARK[n - 1] if 1 <= n <= len(_MARK) else ""
            if mark:
                body = _find_question(lines, i, mark)
                if body:
                    found.setdefault(mark, body)
            continue
        # 「清单的补充」类标题：该节里第一个还没登记的圈号就是新问
        if _SEC_ADD.search(ln) and (head.startswith("#") or head.startswith("**")):
            for j in range(i, min(i + 40, len(lines))):
                s = lines[j].strip()
                hit = next((mk for mk in _MARK if mk in s), "")
                if hit and hit not in found:
                    body = _find_question(lines, j, hit)
                    if body:
                        found.setdefault(hit, body)
                    break

    # 路 2：§36.7 原始小节（原清单是 markdown 有序列表 1./2./3.，不是圈号）
    for i, ln in enumerate(lines):
        if not _SEC_BASE.match(ln.strip()):
            continue
        for j in range(i, min(i + 60, len(lines))):
            s = lines[j].strip()
            om = _ORD.match(s)
            if om:
                n = int(om.group(1))
                if 1 <= n <= len(_MARK):
                    body = _clean(om.group(2)).strip("\u300c\u300d")
                    if len(body) >= 8:
                        found.setdefault(_MARK[n - 1], body)
            # 圈号形式也一并收（后续版本可能改成圈号）
            for mk in _MARK[:4]:
                if mk in s and mk not in found:
                    body = _find_question(lines, j, mk, window=3)
                    if body:
                        found.setdefault(mk, body)
        break

    return sorted(found.items(), key=lambda kv: _MARK.index(kv[0]))


def _hdr_status(raw: str) -> str:
    """标题里的状态注记 → 状态列文本（`2026-12-09 已修`）。找不到就空串。"""
    m = _HDR_STATUS.search(raw)
    return f"{m.group(1)} {m.group(2)}" if m else ""


def parse_defects(lines: list[str]) -> dict[str, list[dict]]:
    """抽取全部缺陷编号，返回 {编号: [记录...]}，记录按行号排序。

    同一编号可能出现多行（后续行是对前文的修正），保留全部。
    记录字段：line / desc / status / cols_n
    """
    recs: dict[str, list[dict]] = {}

    for lineno, raw in enumerate(lines, 1):
        s = raw.strip()

        m = _ROW.match(s)
        if m:
            code = m.group(1)
            cols = _split_row(m.group(2))
            if not cols:
                continue
            # 5 列: 描述|性质|影响|状态 / 4 列: 描述|影响|状态 / 3 列: 描述|备注
            # 2 列: 描述|状态 —— 状态永远取最后一列
            status = _clean(cols[-1]) if len(cols) >= 2 else ""
            recs.setdefault(code, []).append(
                {
                    "line": lineno,
                    "desc": _clean(cols[0]),
                    "status": status,
                    "cols_n": len(cols),
                }
            )

        for mm in _INLINE.finditer(raw):
            code = mm.group(1)
            bucket = recs.setdefault(code, [])
            # 只在还没有别处的表格行时才补行内记录，避免把引用当成定义
            if not bucket:
                bucket.append(
                    {
                        "line": lineno,
                        "desc": _clean(raw)[:160],
                        # 标题上的「，YYYY-MM-DD 已修」注记就是状态（表格状态列优先）
                        "status": _hdr_status(raw),
                        "cols_n": 0,
                    }
                )

    for code in recs:
        recs[code].sort(key=lambda r: r["line"])
    return recs


def parse_doc(doc: Path) -> tuple[dict[str, list[dict]], list[tuple[str, str]]]:
    if not doc.exists():
        raise SystemExit(f"文档不存在：{doc}")
    lines = doc.read_text(encoding="utf-8").splitlines()
    return parse_defects(lines), parse_questions(lines)


_HEAD = re.compile(r"^#{1,6}\s*")
_NUMPREFIX = re.compile(r"^§?\d+(?:\.\d+)*\s*")


def _desc_of(code: str, raw: str) -> str:
    """从一行文本里剥出「缺陷内容」，去掉标题标记与章节号。

    为什么需要：一部分缺陷（CQ / CT / CS …）在正文里没有 3+ 列的表格行，
    只有 `#### 缺陷 CQ：可追溯元数据…` 这种标题，或 `…（缺陷 CS）` 这种行内引用。
    直接取整行会把章节标题或整段表格当描述，索引就没用了。
    """
    s = _clean(raw)
    s = _HEAD.sub("", s)
    s = _NUMPREFIX.sub("", s)
    s = re.sub(r"^缺陷\s*[A-Z]{2}\s*[:：]?\s*", "", s)
    # 行内引用两种形态，判据是「标记之前有没有正文」：
    #   ①`#### 缺陷 CQ：可追溯元数据…`  —— 标记在**开头**，描述全是尾部 ⇒ 取尾部；
    #   ②`## §70.186 …全表（缺陷 KP，2026-12-09 已修）` —— 标记在**结尾**，
    #     描述全在标记之前 ⇒ 取尾部会把整条描述丢成「，2026-12-09 已修）」。
    m = re.search(r"缺陷\s*[A-Z]{2}\s*[:：]?\s*", s)
    if m:
        prefix = s[: m.start()].strip(" 　\t（(、，,:：-—新")
        tail = s[m.end() :].strip()
        if not prefix and len(tail) >= 6:
            s = tail
        elif re.match(r"^[、，,]?\s*20\d{2}-\d{2}-\d{2}", tail):
            # ②的唯一形态：`…（缺陷 KP，2026-12-09 已修）`——标记之后是状态注记。
            # 只摘标记本身，保留两侧正文；括号里的悬空分隔符收掉。
            s = (s[: m.start()] + s[m.end() :]).strip()
            s = re.sub(r"[（(]\s*[、，,]\s*", "（", s)
            s = re.sub(r"[、，,]\s*[）)]", "）", s)
            s = re.sub(r"[（(]\s*[）)]\s*$", "", s).strip()
    # 状态注记已经进了「最终状态」列（`_hdr_status`），描述里不再重复一遍日期
    s = re.sub(r"[（(]\s*20\d{2}-\d{2}-\d{2}\s*已(?:修|结案)\s*[）)]\s*$", "", s).strip()
    return s.strip()


def render(recs: dict[str, list[dict]], questions: list[tuple[str, str]]) -> str:
    codes = sorted(recs)
    out: list[str] = []
    ap = out.append

    ap("# AlphaAgent 效果诊断 · 缺陷索引与复核清单")
    ap("")
    ap("> **本文件由 `scripts/gen_defect_index.py` 从")
    ap("> [`alphaagent_effect_diagnosis_20261203.md`](alphaagent_effect_diagnosis_20261203.md)")
    ap("> 机械抽取生成，不要手改。** 文档改了重跑脚本即可，索引永不失同步")
    ap("> （这是缺陷 CQ「注释表与实现差 2 个值」的直接对策）。")
    ap("")
    ap(f"当前收录：**{len(codes)} 个缺陷编号**、**{len(questions)} 条复核问**。")
    ap("")
    ap("## 怎么用这张表")
    ap("")
    ap("1. **查一个编号** → 下表给出描述与最终状态；行号可跳正文细节。")
    ap("2. **同一个编号出现多行** = 后续章节修正了前文。表里取**最后一行**的状态")
    ap("   （最新结论），描述取**第一行**（原始定义）。正文可能有被推翻的旧结论，")
    ap("   以最后一行为准。")
    ap("3. **状态列**出现「已推翻 / 已作废 / 已修正」= 我之前的**判断**被数据推翻，")
    ap("   不是代码缺陷。这类条目同样要保留 —— 它们是复核清单的来源。")
    ap("4. 状态列出现「已修」后面跟提交号 = 该缺陷已闭环，可 `git show <号>` 复核。")
    ap("")
    ap("## 缺陷全表")
    ap("")
    ap("| 编号 | 描述 | 最终状态 | 正文 |")
    ap("|---|---|---|---|")
    for code in codes:
        rows = recs[code]
        # 描述优先取表格行（cols_n>=3 的真定义），行内引用（cols_n=0，通常是
        # 标题行 "### 32.4 缺陷 AB：..."）只在没有表格行时兜底。
        # 不这样分层的话，AB/CQ/CT 的描述会变成章节标题而不是缺陷内容。
        defined = [r for r in rows if r["cols_n"] >= 3] or [
            r for r in rows if r["cols_n"] >= 2
        ]
        first = (defined or rows)[0]
        # 状态取**最后一条非空**：后文「缺陷 XX」式的行内提及没有状态列，
        # 若简单地取 rows[-1]，一句顺带的引用就会把已修状态覆盖成「—」。
        status = next(
            (r["status"] for r in reversed(rows) if r["status"]), ""
        )
        if defined:
            desc = first["desc"]
        else:
            # 没有表格行 ⇒ 描述来自标题或行内引用，需要剥标签
            desc = ""
            for r in rows:
                cand = _desc_of(code, r["desc"])
                if len(cand) >= len(desc):
                    desc = cand
                    if len(desc) >= 12:
                        break
        desc = (desc or "—").replace("|", "／")
        status = (status or "—").replace("|", "／")
        link = f"[:L{first['line']}](alphaagent_effect_diagnosis_20261203.md#L{first['line']})"
        ap(f"| **{code}** | {desc} | {status} | {link} |")
    ap("")

    if questions:
        ap("## 复核清单（§36.7）")
        ap("")
        ap("每一条都来自一次真实踩坑。改动**判定 / 指标 / 准入门槛 / 口径**相关代码前")
        ap("逐条过一遍。")
        ap("")
        for num, body in questions:
            body = body.replace("|", "／")
            ap(f"- {num} {body}")
        ap("")

        # 编号缺口如实报出 —— 索引的价值之一是暴露文档自身的不一致
        got = {m for m, _ in questions}
        gaps = [m for m in _MARK[: _MARK.index(questions[-1][0]) + 1] if m not in got]
        if gaps:
            ap("> **编号缺口（文档自身问题，不是抽取遗漏）**：")
            ap("> " + " ".join(gaps) + " 在正文里从未作为清单条目出现。")
            ap("> §42.7 标题写「对 §36.7 清单的补充 / 本轮再加一问」，")
            ap("> 但正文直接写成 ⑥，跳过了 ④ ⑤。引用这些编号时须注明「文档无此条」。")
            ap("")

    ap("## 数据来源")
    ap("")
    ap(f"- 文档：`{DOC.as_posix()}`")
    ap("- 抽取规则：表格行 `| XX | 描述 | ... |`（3/4/5 列）+ 行内 `缺陷 XX`；")
    ap("  复核问按「§36.7 清单第 N 问」小节标题定位圈号后取正文（不依赖行首格式）")
    ap("- 生成命令：`.venv\\Scripts\\python.exe scripts\\gen_defect_index.py`")
    ap("- 校验命令：`.venv\\Scripts\\python.exe scripts\\gen_defect_index.py --check`")
    ap("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="从诊断文档生成缺陷索引")
    ap.add_argument("--doc", type=Path, default=DOC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="只校验不写盘，不一致时退出码 1")
    args = ap.parse_args()

    recs, questions = parse_doc(args.doc)
    text = render(recs, questions)

    if args.check:
        if not args.out.exists():
            print(f"[FAIL] 索引不存在：{args.out}")
            return 1
        if args.out.read_text(encoding="utf-8") != text:
            print("[FAIL] 索引与文档不一致，请重跑 gen_defect_index.py")
            return 1
        print(f"[OK] 索引一致（{len(recs)} 编号 / {len(questions)} 问）")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    bad = text.count("\ufffd")
    print(f"[OK] 已写 {args.out}")
    print(f"     缺陷编号 {len(recs)} 个 / 复核问 {len(questions)} 条 / U+FFFD {bad}")
    if bad:
        print("[FAIL] 出现替换字符，编码有问题")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
