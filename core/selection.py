"""组合候选筛选与目标权重构建。

该模块不读取行情、不执行订单，只把信号截面转换为目标持仓。

选股层以 :class:`SelectionPolicy` 为中心解耦：数量模式、绝对信号门控、
数量约束、行业分组上限、弱市降仓叠加全部收拢在策略对象里，
引擎主流程只调用 ``PortfolioBuilder.build_targets`` 一个入口。
新的选股类型优先扩展本模块，而不是往 ``run_backtest`` 加散装参数。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .industry import lookup_industry
from .portfolio import portfolio_vol


@dataclass
class SelectionPolicy:
    """组合构建策略：描述"从因子截面到目标持仓"的全部规则。

    维度与流水线：
      1. 绝对门控   ``min_score``：质量分下限。质量分 = score（买大）或
                    -score（买小），即"越大越好"的方向归一化。
                    例：brk20 买大配 min_score=0 表示只买创20日新高的票；
                    vol20 买小配 min_score=0.05 表示只买波动率<=5%的票。
                    无票过线则空仓等待——排名制不凑数。
      2. 计数模式   ``count_mode``：top_n 固定只数 / top_pct 按候选池比例。
      3. 数量约束   ``min_positions`` / ``max_positions``。
      4. 行业分组   ``industry_cap``：每行业最多 N 只（依赖 builder 的 map）。
      5. 权重       当前等权；扩展点。
      6. 弱市叠加   ``regime_adx``/``regime_scale``：市场 ADX 中位数低于
                    阈值时目标权重乘以 regime_scale。
      7. 波动率目标 ``vol_target_annual``：σ_p（持仓等权组合滚动已实现波动，
                    年化）高于目标时按 target/σ_p 降仓（scale clip 到
                    [vol_target_lo, hi]）；None=功能关，恒等。
    """

    count_mode: str = "top_n"          # top_n | top_pct
    top_n: int = 3
    pct: float = 0.10
    min_positions: int = 1
    max_positions: int | None = None
    ascending: bool = False            # 门控方向语义需要
    min_score: float | None = None
    industry_cap: int | None = None
    regime_adx: float | None = None
    regime_scale: float = 0.5
    # ── 波动率目标制仓位（vol targeting，默认 None=关，行为与旧版一致）──
    vol_target_annual: float | None = None   # 目标年化波动率；None=功能关
    vol_target_lo: float = 0.3               # 缩放系数下限
    vol_target_hi: float = 1.5               # 缩放系数上限（低波时加仓封顶）
    vol_target_window: int = 60              # σ_p 估计窗口（交易日）
    # 建仓权重：equal=等权（默认，向后兼容）；score=按入选票的质量分秩加权
    # （最高分拿最多，最低分拿最少；权重和为 1，总仓位与等权一致，只改票内分配）。
    weight_mode: str = "equal"

    def quality(self, scores) -> np.ndarray:
        """方向归一化的质量分：越大越好（买小时取负）。"""
        s = np.asarray(scores, dtype=float)
        return -s if self.ascending else s

    def gate_mask(self, candidates, scores) -> np.ndarray:
        """门控的**位置掩码**版本（缺陷 S3）：与 ``gate`` 同一判据，返回 bool 数组。

        分出来是为了让调用方能同时拿到「过滤后的候选」和「过滤后的分数」——修前
        ``build_targets`` 用值掩码 ``sc[np.isin(cand, gated)]`` 反推，候选里出现重复
        code_idx 时长度对不上（``IndexError`` 或静默错配）。

        两条硬口径（缺陷 S1）：①非有限质量分**永不过线**（NaN 没有「够不够好」的语义，
        任何阈值下都必须剔除，否则降序排序会把 NaN 甩到首位并拿满权重）；②``min_score``
        为 None 只表示「没有绝对阈值」，不等于「不过滤」。
        """
        cand = np.asarray(candidates)
        if len(cand) == 0:
            return np.zeros(0, dtype=bool)
        q = self.quality(scores)[:len(cand)]
        keep = np.isfinite(q)
        if self.min_score is not None:
            keep &= q >= float(self.min_score)
        return keep

    def gate(self, candidates, scores) -> np.ndarray:
        """绝对阈值门控：保留有限且质量分 >= min_score 的候选（不过线宁缺毋滥）。

        无候选或全部保留时**原样返回入参**（``np.asarray`` 对 ndarray 不复制 ⇒
        调用方可用 ``gated is cand`` 判快路径，省掉一次对齐）。
        """
        cand = np.asarray(candidates)
        if len(cand) == 0:
            return cand
        keep = self.gate_mask(cand, scores)
        if keep.all():
            return cand
        return cand[keep]

    @staticmethod
    def order_by_quality(candidates, scores, ascending: bool) -> np.ndarray:
        """全序位次（缺陷 S2）：同分按 **code_idx 升序**决胜负。

        旧的 `np.argsort(scores, mergesort)` + 降序时 `order[::-1]` 组合有两个坑：
        ①``mergesort`` 是稳定排序，保的是**输入行序**，整体反转后同分等价于「取行序最后
        N 只」⇒ 选择集随面板行序漂移（同一天三种行序三个结果），且行序通常按交易所/代码段
        排列，等于系统性偏向北交所与科创板；②NaN 被 stable sort 排到末尾、反转后到首位
        ⇒ 降序时 NaN 拿 100% 权重。

        ``np.lexsort`` 的次键改成候选自身的 code_idx：同分时小索引优先，与输入行序无关；
        NaN 在键里恒排末尾，降序（取 ``-q``）后依然在末尾 ⇒ 天然剔除。
        """
        cand = np.asarray(candidates)
        key = np.asarray(scores, dtype=float)[:len(cand)]
        if not ascending:
            key = -key
        if len(cand) != len(key):
            return np.argsort(key, kind="stable")
        try:
            tie = cand.astype(np.intp, copy=False)
        except (TypeError, ValueError):      # 非数值候选（自定义标签）退化为行序次键
            tie = np.arange(len(cand))
        return np.lexsort((tie, key))

    def scale_for_regime(self, market_adx) -> float:
        """弱势环境下的权重缩放系数（1.0 = 不减仓）。"""
        if (self.regime_adx is None or market_adx is None
                or not np.isfinite(market_adx)):
            return 1.0
        return float(self.regime_scale) if market_adx < self.regime_adx else 1.0

    def vol_scale_for(self, sigma_p) -> float:
        """波动率目标缩放系数：clip(vol_target_annual / σ_p, lo, hi)。

        σ_p > 目标 → scale<1 降仓；σ_p < 目标 → 加仓但封顶 hi。
        功能关（vol_target_annual=None）或 σ_p 无效（None/NaN/≤0——含
        零波动与窗口不足的安全退化值）→ 1.0（恒等）。
        """
        if self.vol_target_annual is None or sigma_p is None:
            return 1.0
        sigma_p = float(sigma_p)
        if not np.isfinite(sigma_p) or sigma_p <= 0.0:
            return 1.0
        return float(np.clip(self.vol_target_annual / sigma_p,
                             self.vol_target_lo, self.vol_target_hi))


@dataclass
class PortfolioBuilder:
    codes: list[str]
    industry_map: dict[str, str] | None = None
    industry_cap: int | None = None
    # ── vol targeting 数据通道（engine 路径由 prepare 注入，默认 None=不启用）──
    # close_history：收盘价宽表（全窗口）；signal_dates：调仓信号日（升序）。
    # build_targets 用 `as_of`（本次调仓的信号日）切片出"截至该信号日"的窗口
    # 估 σ_p（缺陷 S5），与调用次数无关，故无前视、也不会因"某日没调用"而错位。
    # 未给 as_of 时才退回按顺序消费 signal_dates 的旧游标口径（库外调用/旧单测）。
    # 显式传 close_wide 可绕过该通道。
    close_history: pd.DataFrame | None = None
    signal_dates: list | None = None
    _vol_cursor: int = field(default=0, init=False, repr=False, compare=False)
    # 最近一次 build_targets 的**完整候选全序**（门控后按分数降序的 code_idx 列表）。
    # 供撮合层在「买不起一手」时顺延补位（reject_fallback 开关）；关闭时不读取。
    # 这是执行期旁路信息，不参与选股决策，故不改 build_targets 返回值签名
    # （避免破坏既有调用方与测试）。
    last_ordered: list[int] = field(default_factory=list, init=False, repr=False, compare=False)
    # 「行业字典查不到」只告警一次（每次回测成千上万个调仓日，逐日打印会淹掉日志）。
    _unknown_industry_warned: bool = field(default=False, init=False, repr=False, compare=False)

    def rank_select(
        self,
        candidates: np.ndarray,
        scores: np.ndarray,
        ascending: bool,
        top_n: int,
        selection_mode: str = "top_n",
        selection_pct: float = 0.10,
        min_positions: int = 1,
        max_positions: int | None = None,
        limit_count: int | None = None,
        order: np.ndarray | None = None,
    ) -> list[int]:
        """按信号排序并应用行业约束，返回原始列索引。

        ``order``：可选的**已算好全序位次**（`SelectionPolicy.order_by_quality` 的产物：
        `np.lexsort((code_idx, ±scores))`，同分按 code_idx 升序决胜负、NaN 恒排末尾）。
        调用方（``build_targets``）本来就要这份全序来建补位队列，传进来可省掉一次
        4,970 元素的 argsort（实测 146µs/日）。传入的位次必须作用在 ``scores`` 上
        ——不是 ``candidates`` 上。
        """
        cand_arr = np.asarray(candidates)
        if len(cand_arr) == 0:
            return []
        if order is None:
            order = SelectionPolicy.order_by_quality(cand_arr, scores, ascending)
        # `[int(cand_arr[o]) for o in order]` 在同规模下是 424µs（4,970 次
        # Python 级下标 + int()），`tolist()` 走 C 循环只要 47µs（9 倍），
        # 且产出同为 Python int 列表 ⇒ 与逐元素写法等价（int() 与 astype 都是截断）。
        ordered = cand_arr[order].astype(np.intp, copy=False).tolist()

        capped = self.industry_capped(ordered, limit_count=limit_count)

        # 数量口径按**门控后候选池**算：行业上限是「约束」，不是候选池本身。
        # 修前这里传 len(ordered)（已被上限缩小过的长度），top_pct 模式下会
        # 在收缩后的名单上再取一次比例 ⇒ 名数被双重收缩（缺陷 FD）。
        count = limit_count if limit_count is not None else self.selection_count(
            len(candidates), top_n, selection_mode, selection_pct,
            min_positions, max_positions)
        count = min(count, len(capped))
        return capped[:count] if count > 0 else []

    def industry_capped(self, ordered: list[int],
                        limit_count: int | None = None) -> list[int]:
        """按 ``industry_cap`` 过滤一个「已排序的可选代码序列」。

        抽出单一实现，让**选股队列**（``rank_select`` 的返回值）与**补位队列**
        （``build_targets`` 的 ``last_ordered``）共用同一约束——修前补位队列
        只做门控 + 排序，不看行业上限，于是 ``reject_fallback`` 一旦打开，
        被拒单顺延进来的名字可以把行业上限顶穿（缺陷 FD，§70.81）。
        未配置上限时原样返回（保持旧行为逐位不变）。

        **行业未知的代码不占任何行业额度**（缺陷 FE，§70.82）：修前它们全被塞进
        ``"?"`` 一个桶，字典键空间对不上时（实测命中率 0.0%）``cap=2`` 就退化成
        「全组合最多 2 只」。行业未知 = **该票的行业约束无从判断**，正确处置是
        「不限制它」，而不是「把它当成一个巨型行业」。覆盖率不足由 ``prepare``
        与下面的告警各自留痕，不靠改变选股行为来"修数据"。
        """
        if not (self.industry_cap and self.industry_map):
            return list(ordered)
        cap = int(self.industry_cap)
        out: list[int] = []
        counts: dict[str, int] = {}
        unknown = 0
        for k in ordered:
            industry = lookup_industry(self.industry_map, self.codes[k])
            if industry is None:
                unknown += 1
                out.append(k)
            else:
                if counts.get(industry, 0) >= cap:
                    continue
                counts[industry] = counts.get(industry, 0) + 1
                out.append(k)
            if limit_count is not None and len(out) >= limit_count:
                break
        if unknown and not self._unknown_industry_warned:
            self._unknown_industry_warned = True
            print(f"警告: {unknown}/{len(ordered)} 只候选查不到行业，"
                  f"industry_cap 对这些票不生效"
                  f"（缺陷 FE：行业字典键空间/覆盖率不匹配）", file=sys.stderr)
        return out

    @staticmethod
    def selection_count(
        candidate_count: int,
        top_n: int,
        selection_mode: str = "top_n",
        selection_pct: float = 0.10,
        min_positions: int = 1,
        max_positions: int | None = None,
    ) -> int:
        if candidate_count <= 0:
            return 0
        if selection_mode == "top_pct":
            pct = min(max(float(selection_pct), 0.001), 1.0)
            count = int(np.ceil(candidate_count * pct))
        else:
            count = int(top_n)
        count = max(int(min_positions), count)
        if max_positions is not None and int(max_positions) > 0:
            count = min(count, int(max_positions))
        return min(candidate_count, count)

    @staticmethod
    def equal_weights(selected: list[int], scale: float = 1.0) -> dict[int, float]:
        if not selected:
            return {}
        weight = float(scale) / len(selected)
        return {k: weight for k in selected}

    @staticmethod
    def rank_weights(selected: list[int], scores_by_code: dict[int, float],
                     scale: float = 1.0) -> dict[int, float]:
        """按质量分秩加权：位次 1..N 归一化（最低分 1/N(N+1)/2 份额）。

        用秩而非原始分数：避免负分/极端值把单票权重打穿，且对分数尺度不敏感。
        分数缺失或不足两只时退化为等权。
        """
        if not selected:
            return {}
        if len(selected) < 2:
            return {k: float(scale) for k in selected}
        vals = np.array([scores_by_code.get(k, np.nan) for k in selected], dtype=float)
        if not np.isfinite(vals).all():
            return PortfolioBuilder.equal_weights(selected, scale)
        rank = np.argsort(np.argsort(vals)).astype(float) + 1.0
        w = rank / rank.sum()
        return {k: float(scale) * float(wi) for k, wi in zip(selected, w)}

    def build_targets(
        self,
        policy: SelectionPolicy,
        candidates,
        scores,
        market_adx=None,
        buffer_keep: set[int] | None = None,
        buffer_ratio: float = 0.0,
        max_swaps: int = 0,
        close_wide: pd.DataFrame | None = None,
        as_of=None,
    ) -> tuple[list[int], dict[int, float]]:
        """选股流水线唯一入口：门控 → 排名计数 → 等权 → 弱市/波动率叠加。

        candidates/scores 为同序数组（scores 对应候选的因子值）。
        返回 (chosen_list, targets)；无票过门控时返回 ([], {})。

        buffer_keep/buffer_ratio（P1-1 Buffer Zone，spec §4.1）：老持仓在 top-(N+M) 内
        则保留，空缺从严格 top-N 补足。buffer_keep 为老持仓 code_idx 集合，
        buffer_ratio=0.0 或 buffer_keep=None 时退化为严格 top-N（向后兼容）。

        vol targeting（policy.vol_target_annual 非 None 时启用）：σ_p 用持仓
        等权组合的滚动已实现波动（core.portfolio.portfolio_vol）估计，
        vol_scale = clip(target/σ_p, lo, hi)，与弱市 regime_scale 相乘后整体
        clip 到 [vol_target_lo, vol_target_hi]。close_wide 为显式传入的收盘价
        窗口（须已截到信号日，供库外调用/单测使用，优先于 builder 通道）；
        缺省走 builder 的 close_history+signal_dates 通道（prepare 注入）。
        `as_of` = 本次调仓的**信号日**：给出时切片 `close_history.loc[:as_of]`
        （缺陷 S5，与调用顺序无关，无前视）；不给出才退回按调用顺序消费信号日
        游标的旧口径。
        """
        cand = np.asarray(candidates)
        sc = np.asarray(scores, dtype=float)
        # 位置掩码一次算完（缺陷 S1/S3）：修前「无 min_score 时 gate 原样返回、有阈值时
        # 返回值掩码」两条路都要靠 `isin` 反推分数，重复 code_idx 会错配；NaN 也只在
        # 有阈值时才被剔。两条口径一并收进 gate_mask。
        keep_mask = policy.gate_mask(cand, sc)
        all_keep = bool(keep_mask.all())
        gated = cand if all_keep else cand[keep_mask]
        if len(gated) == 0:
            self.last_ordered = []
            return [], {}
        g_scores = sc if all_keep else sc[keep_mask]
        # 全序位次**只算一次**：rank_select 内部本来要算同一份 argsort，而本函数
        # 还要用它建补位队列（`ordered_all`/`last_ordered`）。修前算两遍。
        order = policy.order_by_quality(gated, g_scores, policy.ascending)
        chosen = self.rank_select(
            gated, g_scores, policy.ascending,
            policy.top_n, policy.count_mode, policy.pct,
            policy.min_positions, policy.max_positions,
            order=order,
        )
        # 完整候选全序（与 rank_select 同序：argsort + ascending），供执行层补位。
        # `tolist()` 与 `[int(gated[o]) for o in order]` 等价但快 9 倍（C 循环）。
        ordered_all = gated[order].astype(np.intp, copy=False).tolist()
        # 行业上限必须同时约束**补位队列**：reject_fallback 会从 last_ordered 顺延
        # 买入，修前这条队列不看 industry_cap ⇒ 行业分散约束被静默打破
        # （缺陷 FD，§70.81；AGENTS 红线 3 要求降仓位必须开 reject_fallback，
        #  两个开关必然同时出现）。与 rank_select 共用同一实现。
        # 只收口补位队列本身，**不动** buffer zone 的全序口径（那里是「名次带」
        # 语义，另改会把「行业上限」和「免调带宽」两件事混进同一次改动）。
        self.last_ordered = self.industry_capped(ordered_all)
        # ── P1-1 Buffer Zone：老持仓在 top-(N+M) 内则保留 ──
        if buffer_keep and buffer_ratio > 0.0 and chosen:
            long_n = len(chosen)
            m_buf = int(round(long_n * float(buffer_ratio)))
            if m_buf > 0:
                buf_zone = set(ordered_all[:long_n + m_buf])
                # 老持仓在 top-(N+M) 内的都保留（按全序排序，高分优先）。
                # 注意：必须遍历 ordered_all 而非 chosen——chosen 是 top-N，
                # 老持仓里排名 N+1~N+M 的票在 buf_zone 内但不在 chosen，需拉回来。
                old_in_buffer = [k for k in ordered_all
                                 if k in buffer_keep and k in buf_zone]
                deficit = long_n - len(old_in_buffer)
                if deficit > 0:
                    # 从严格 top-N 补足不在 old_in_buffer 的
                    refill = [k for k in ordered_all[:long_n]
                              if k not in old_in_buffer]
                    chosen = old_in_buffer + refill[:deficit]
                else:
                    chosen = old_in_buffer[:long_n]
        # ── P1-3 硬换手上限（max_swaps）：每次最多换入 N 只新标的 ──
        # 与 P1-1 buffer zone 的本质区别：buffer 按「当期全序名次」放行，而本信号
        # 老持仓次月平均已排到第 476 名，进不了任何 top-(N+M) 缓冲带（实测成交笔数
        # 只降 6%）。max_swaps 不看名次，只数个数，是唯一能真正把换手卡到指定档位
        # 的机制；代价是强制保留已明显走弱的标的。buffer_keep 需由调用方注入。
        if max_swaps > 0 and buffer_keep and chosen:
            long_n = len(chosen)
            held_pool = {int(k) for k in buffer_keep}
            new_in = [k for k in chosen if k not in held_pool]
            if len(new_in) > max_swaps:
                allow = set(new_in[:max_swaps])
                need = long_n - len(allow)
                # 老持仓按当期全序择优保留（名次好的先留）
                keep = [k for k in ordered_all
                        if k in held_pool and k not in allow][:need]
                if len(keep) < need:
                    # 可用老持仓不足（如停牌/掉出候选池）→ 按全序补新标的
                    keep += [k for k in ordered_all[:long_n + max_swaps]
                             if k not in allow and k not in keep][:need - len(keep)]
                picked = allow | set(keep)
                chosen = [k for k in ordered_all if k in picked][:long_n]
        # ── 行业上限收口（缺陷 FD，§70.81）──
        # 前面三段（rank_select / buffer zone / max_swaps）都可能让「目标名单」
        # 出现同一行业超过 industry_cap 只：buffer zone 是从老持仓**拉回**来的，
        # max_swaps 也是按老持仓补，二者都不看行业约束；执行层的 reject_fallback
        # 又会从 last_ordered 顺延补位。这里统一收口一次：
        # 优先级 = 现有 chosen（老持仓优先）→ 已过上限的全序（补位安全），
        # 逐个占行业额度，凑满 long_n 为止。
        if self.industry_cap and self.industry_map and chosen:
            long_n = len(chosen)
            capped_order = self.industry_capped(ordered_all)
            head = list(chosen)
            seen = set(head)
            seq = head + [k for k in capped_order if k not in seen]
            chosen = self.industry_capped(seq, limit_count=long_n)
        targets = self.equal_weights(chosen)
        if getattr(policy, "weight_mode", "equal") == "score" and chosen:
            # 质量分越高 → 权重越大。用质量分（方向归一化）而非原始分数，
            # 买小场景下也是"越小越好"的一方拿更多。
            quality_all = policy.quality(sc)
            quality_by_code = {int(c): float(q)
                               for c, q in zip(cand.tolist(), quality_all.tolist())}
            targets = self.rank_weights(chosen, quality_by_code)
        scale = policy.scale_for_regime(market_adx)
        if policy.vol_target_annual is not None:
            hist = close_wide
            if hist is None and self.close_history is not None:
                # 引擎通道：每次调用对应一个调仓信号日，消费切片"截至当日"
                # 的窗口（无前视）；空选股调用也消费，保持游标与信号日对齐。
                hist = self._consume_signal_slice(as_of)
            if targets:
                sigma = (portfolio_vol(hist, window=policy.vol_target_window,
                                       codes=[self.codes[k] for k in chosen])
                         if hist is not None else float("nan"))
                vol_scale = policy.vol_scale_for(sigma)
                if vol_scale != 1.0:
                    # vol targeting 有效（σ_p 可用）：regime × vol 相乘后整体
                    # clip 到 [vol_target_lo, vol_target_hi]。
                    # σ_p 无效时 vol_scale_for 恒返回 1.0（安全退化语义），
                    # 跳过 clip——否则弱市 regime_scale 已低于 lo 时会被 clip
                    # 强制抬仓，违背"σ_p 无效→不干预"的退化语义
                    # （OCR 2026-10-09 low finding）。
                    scale = float(np.clip(scale * vol_scale,
                                          policy.vol_target_lo,
                                          policy.vol_target_hi))
        if scale != 1.0 and targets:
            targets = {k: v * scale for k, v in targets.items()}
        return chosen, targets

    def _consume_signal_slice(self, as_of=None) -> pd.DataFrame | None:
        """返回「截至信号日」的收盘价窗口（供 σ_p 估计）。

        缺陷 S5（已修）：原实现只按**调用顺序**消费 `signal_dates` 游标，隐含
        「每次调仓恰好调用一次 build_targets」这个前提，而它不成立——引擎在
        候选集合为空的日子（预热、全池停牌、ADX/流动性过滤清空）根本不会调用
        `build_targets`，门控把候选清空时它也在第 339 行提前 return。任一处漏
        一次，游标就与真实信号日错位一格，此后每次 σ_p 都停在更早的窗口上；
        末尾 `min(cursor, len-1)` 钳制还会把它永久钉在最后一个信号日。方向安全
        （只读更早的数据，不前视）但读数系统性偏旧。

        `as_of` 给出时按日期切片（`close_history.loc[:as_of]`），与调用次数
        无关；未给出（库外调用/单测旧口径）才退回游标消费。

        `close_history`/`signal_dates` 未注入时返回 None——拒绝在全窗口上估
        σ_p，避免把未来数据泄漏进早期调仓（前视）。
        """
        if as_of is not None:
            if self.close_history is None:
                return None
            return self.close_history.loc[:as_of]
        if not self.signal_dates:
            return None
        pos = min(self._vol_cursor, len(self.signal_dates) - 1)
        self._vol_cursor += 1
        return self.close_history.loc[:self.signal_dates[pos]]
