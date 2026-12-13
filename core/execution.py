"""资产执行层。

第一版只抽取股票/场内 ETF 共用的现金撮合语义。它不负责选股，输入是
组合层生成的目标权重；因此因子、组合和成交可以独立演进。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ExecutionResult:
    cash: float
    positions: dict[int, float]
    buy_amount: float = 0.0
    sell_amount: float = 0.0
    bought_codes: list[str] = field(default_factory=list)
    sold_codes: list[str] = field(default_factory=list)
    trades_detail: list[dict] = field(default_factory=list)
    rejections: list[dict] = field(default_factory=list)


class _CashExecutionAdapter:
    """现金/整手/开盘成交执行器。

    该类刻意保持当前 ``core.engine`` 的撮合顺序：先卖后买；默认（
    sell_down_to_target=False）目标权重只影响买入预算，卖不出时保留持仓；
    开启双向调仓后名单内持仓还会按目标权重部分减仓。它不改变信号日和
    执行日的定义。
    """

    def __init__(
        self,
        codes: list[str],
        open_mat: np.ndarray,
        valid_open: np.ndarray,
        am20_mat: np.ndarray,
        turnover_mat: np.ndarray,
        limit_up: np.ndarray | None,
        limit_down: np.ndarray | None,
        dates: pd.DatetimeIndex,
        buy_cost: float,
        sell_cost: float,
        lot_size: int,
        slippage_bps: float,
        max_participation: float,
        spread_bps: float = 0.0,
        min_commission: float = 0.0,
        impact_coef: float = 0.0,
        impact_vol: float = 0.02,
        commission_rate: float | None = None,
        stamp_duty=None,
        transfer_fee: float = 0.0,
    ) -> None:
        self.codes = codes
        self.open_mat = open_mat
        self.valid_open = valid_open
        self.am20_mat = am20_mat
        self.turnover_mat = turnover_mat
        self.limit_up = limit_up
        self.limit_down = limit_down
        self.dates = dates
        self.buy_cost = float(buy_cost)
        # sell_cost 可以是标量，也可以是与 dates 等长的逐日费率数组（印花税法定分段）。
        self.sell_cost = sell_cost
        self.lot_size = int(lot_size)
        self.slippage = float(slippage_bps) / 1e4
        self.max_participation = float(max_participation)
        self.spread = float(spread_bps) / 1e4
        self.min_commission = max(float(min_commission), 0.0)
        # 平方根冲击模型：impact = impact_coef * impact_vol * sqrt(成交额/ADV)。
        # impact_coef=0 时关闭；impact_vol 为代表性日波动率（默认2%）。
        self.impact_coef = max(float(impact_coef), 0.0)
        self.impact_vol = max(float(impact_vol), 1e-6)
        # 法定费用分解（缺陷 EZ / §70.77）：佣金、印花税、过户费是**三个独立法定项**。
        # commission_rate 非 None ⇒ 打开分解：佣金按 max(金额×佣金率, 最低佣金) 兜底，
        # 印花税（卖出单边、逐日法定税率）与过户费（双向）**另加**，都不受最低额约束。
        # 为 None ⇒ 退回合并口径 `max(金额×全价费率, 最低佣金)`，与 2026-12-06 之前逐位相同
        # （ETF/场外基金腿、显式钉死费率的调用方都走这条路）。
        self.commission_rate = None if commission_rate is None else float(commission_rate)
        self.stamp_duty = stamp_duty          # None / 标量 / 与 dates 等长的逐日数组
        self.transfer_fee = max(float(transfer_fee), 0.0)

    @property
    def fee_split(self) -> bool:
        """是否走法定分解（佣金 + 印花税 + 过户费三项，缺陷 EZ）。"""
        return self.commission_rate is not None

    def _impact(self, trade_value: float, adv_value: float | None) -> float:
        """按本单金额占20日均成交额的比例返回冲击率（小数）。"""
        if (self.impact_coef <= 0 or not np.isfinite(trade_value)
                or trade_value <= 0 or adv_value is None
                or not np.isfinite(adv_value) or adv_value <= 0):
            return 0.0
        return float(self.impact_coef * self.impact_vol
                     * np.sqrt(trade_value / adv_value))

    def _fee(self, amount: float, rate: float) -> float:
        return max(amount * rate, self.min_commission) if amount > 0 else 0.0

    def _lots_affordable(self, cap_value: float, px: float) -> int:
        """在 `cap_value` 元现金/预算上限内、按 `px` 成交价能买几手（**含实扣费用**）。

        缺陷（2026-12-14）：旧买入段用 `gross = px*(1+buy_cost)` 估单手成本，
        只含佣金率，漏掉**最低佣金兜底**与**过户费**，而实扣走
        `buy_fee()`（`max(金额×费率, 5.0) + 金额×过户费率`）。
        10 万本金 `top_n=10` 时每单约 1 万元，`max(·,5.0)` 恒生效 ⇒ 每一笔都少估
        2.6 元量级，现金会被打成负数（实测 `cash=1001`、单手 1000 元 ⇒ 成交后 −4.01），
        破坏「现金≥0」不变式并污染「现金不足」拒单计数。

        费用在金额上不是线性的（最低佣金有台阶），故从「不计费的乐观上界」往下
        回退到第一个真付得起的整数手；台阶只差 1~2 手，回退循环实际很短。
        """
        lot = self.lot_size
        lot_value = px * lot
        if (not np.isfinite(cap_value) or cap_value <= 0
                or not np.isfinite(lot_value) or lot_value <= 0):
            return 0
        n = int(cap_value // lot_value)
        while n > 0:
            amount = n * lot_value
            if amount + self.buy_fee(amount) <= cap_value + 1e-9:
                return n
            n -= 1
        return 0

    def _sell_cap_shares(self, shares: float, px: float,
                         adv_value: float | None) -> float:
        """卖出口径的流动性上限（可与 `max_participation` 相乘的 ADV 约束）。

        缺陷（2026-12-14）：`max_participation` **只约束买入段**
        （`liq_lots = ADV×参与率/单手成本`），清仓 / 减仓 / 止损三条卖出路径
        全额成交、零流动性约束。实测 ADV=1 万元时买入段被拒（`liq_lots=0`），
        同一只票 100 万元卖出却照单全收 ⇒ 参与率上限只允许 1,000 元时超额成交
        1,000 倍，且不产生任何拒单。大额减仓/清仓在模型里等于没有冲击成本。

        返回本次最多可成交的股数（整手向下）；无法成交回 0.0 由调用方记拒单。
        """
        if shares <= 0:
            return 0.0
        if (self.max_participation <= 0
                or adv_value is None or not np.isfinite(adv_value) or adv_value <= 0
                or not np.isfinite(px) or px <= 0):
            return shares
        cap_value = adv_value * self.max_participation
        cap_shares = int(cap_value / (px * self.lot_size)) * self.lot_size
        return float(min(shares, max(cap_shares, 0)))

    def _buy_plan(self, budget: float, cash: float, px: float,
                  adv_value: float | None) -> int:
        """预算 / 现金 / 参与率三重限制后的可买手数（唯一实现）。

        `_lots_affordable` 负责「含最低佣金与过户费的实付能力」，
        本函数再加上 ADV×参与率上限；三处买入路径（股票腿、ETF 腿、
        顺延补位）都走这里，避免各自复制一套算式再各自漂移。
        """
        lots = min(self._lots_affordable(budget, px),
                   self._lots_affordable(cash, px))
        if self.max_participation > 0:
            liq_lots = 0
            if adv_value is not None and np.isfinite(adv_value) and adv_value > 0:
                per_lot = px * self.lot_size * (1.0 + self.buy_cost)
                if per_lot > 0:
                    liq_lots = int(adv_value * self.max_participation / per_lot)
            lots = min(lots, liq_lots)
        return max(lots, 0)

    def _duty_at(self, exec_idx: int) -> float:
        """该执行日的印花税率（标量 / 逐日数组 / None ⇒ 0）。"""
        sd = self.stamp_duty
        if sd is None:
            return 0.0
        if isinstance(sd, np.ndarray):
            idx = int(exec_idx)
            if idx < 0 or idx >= len(sd):
                print(f"警告: stamp_duty 逐日数组越界（exec_idx={idx}, len={len(sd)}），"
                      f"按最后一档计费")
                idx = min(max(idx, 0), len(sd) - 1)
            return float(sd[idx])
        return float(sd)

    def buy_fee(self, amount: float) -> float:
        """买入费用。分解口径 = 佣金（含最低额兜底）+ 过户费。

        买入侧没有印花税；未打开分解时退回 ``max(金额×buy_cost, 最低佣金)``。
        """
        if amount <= 0:
            return 0.0
        if not self.fee_split:
            return self._fee(amount, self.buy_cost)
        return max(amount * self.buy_cost, self.min_commission) + amount * self.transfer_fee

    def sell_fee(self, amount: float, exec_idx: int) -> float:
        """卖出费用。分解口径 = 佣金（含最低额兜底）+ 印花税 + 过户费。

        缺陷 EZ（§70.77）：旧口径把三项**合并成一个费率**再套最低佣金
        ``max(金额×全价费率, 最低佣金)``，而法定印花税与过户费都**没有最低额**
        ⇒ 小额卖出单被少收（引擎默认口径四窗实测 0.4~1.4pp/年）。
        """
        if amount <= 0:
            return 0.0
        if not self.fee_split:
            return self._fee(amount, self.sell_rate(exec_idx))
        duty = self._duty_at(exec_idx)
        return (max(amount * self.commission_rate, self.min_commission)
                + amount * (duty + self.transfer_fee))

    def sell_rate(self, exec_idx: int) -> float:
        """取该执行日的卖出全价费率（标量费率或逐日数组）。

        逐日数组来自 ``trading_config.sell_cost_series``：印花税 2023-08-28 起由万10
        减半至万5，用一个常数收全价会在该日之后每边多扣 0.0005。数组长度与
        ``dates`` 相等；越界（理论上不会发生）退回最后一档并打可见告警。
        """
        sc = self.sell_cost
        if isinstance(sc, np.ndarray):
            idx = int(exec_idx)
            if idx < 0 or idx >= len(sc):
                print(f"警告: sell_cost 逐日数组越界（exec_idx={idx}, len={len(sc)}），"
                      f"按最后一档计费")
                idx = min(max(idx, 0), len(sc) - 1)
            return float(sc[idx])
        return float(sc)

    def execute_stop_losses(
        self,
        cash: float,
        positions: dict[int, float],
        close_mat: np.ndarray,
        valid_close: np.ndarray,
        stop_mat: np.ndarray,
        signal_idx: int,
        exec_idx: int,
    ) -> ExecutionResult:
        """执行 Chandelier 止损；无效开盘/跌停时保持原持仓。"""
        result = ExecutionResult(float(cash), positions)
        for k in list(positions.keys()):
            shares = positions[k]
            if shares <= 0:
                continue
            if not (valid_close[signal_idx, k]
                    and np.isfinite(stop_mat[signal_idx, k])
                    and close_mat[signal_idx, k] < stop_mat[signal_idx, k]):
                continue
            if not self.valid_open[exec_idx, k]:
                continue
            if self.limit_down is not None and self.limit_down[exec_idx, k]:
                continue
            px = float(self.open_mat[exec_idx, k]) * (1.0 - self.slippage - self.spread)
            adv = (float(self.am20_mat[signal_idx, k])
                   if np.isfinite(self.am20_mat[signal_idx, k]) else None)
            # 止损是策略里最集中的大额卖出通道；旧版只扣滑点与价差、**不套冲击**
            # （清仓段有），实测同一笔 100 万元卖出，止损路径少记 2.0% 冲击成本
            # ⇒ 「止损」在回测里系统性偏乐观。
            px *= (1.0 - self._impact(shares * px, adv))
            # 参与率上限与买入段、清仓段同口径（旧版卖出三路径完全没有流动性约束）。
            sell_shares = self._sell_cap_shares(shares, px, adv)
            if sell_shares <= 0:
                result.rejections.append({
                    "date": self.dates[exec_idx].date().isoformat(),
                    "signal_date": self.dates[signal_idx].date().isoformat(),
                    "code": self.codes[k], "side": "sell",
                    "status": "rejected", "reason": "流动性不足(参与率)",
                })
                continue
            amount = sell_shares * px
            fee = self.sell_fee(amount, exec_idx)
            result.cash += amount - fee
            if sell_shares < shares:
                result.positions[k] = shares - sell_shares
            else:
                result.positions.pop(k)
            result.sell_amount += amount
            result.sold_codes.append(self.codes[k])
            result.trades_detail.append({
                "date": self.dates[exec_idx],
                "signal_date": self.dates[signal_idx],
                "code": self.codes[k], "side": "sell",
                "shares": float(sell_shares), "price": px, "fee": fee,
                "amount": amount, "status": "filled", "reason": "chandelier",
            })
        return result


class StockExecutionAdapter(_CashExecutionAdapter):
    """A 股股票现金执行器。"""

    def execute_targets(
        self,
        cash: float,
        positions: dict[int, float],
        targets: dict[int, float],
        chosen_list: list[int],
        portfolio_value: float,
        amount_threshold: float,
        signal_idx: int,
        exec_idx: int,
        max_weight: float | None = None,
        sell_down_to_target: bool = False,
        weight_band: float = 0.15,
        fallback_list: list[int] | None = None,
        reject_fallback: bool = False,
    ) -> ExecutionResult:
        """按目标权重在执行日开盘成交，返回新现金、持仓和明细。

        sell_down_to_target=True 时启用双向调仓：名单内持仓若当前权重
        高于目标权重且超出 weight_band，按整手向下卖出差额（部分减仓，
        status="rebalanced" 区别于清仓）；同时买入段对已持仓改为按
        “目标市值−当前市值”增量补足，避免卖出释放的现金当天被整额买回。
        False（默认）时两参数不生效，行为与旧版逐位一致。

        reject_fallback=True 时启用「拒单顺延补位」：某只标的因买不起一手
        （现金/预算不足）被拒后不记拒单，改为从 fallback_list（候选全序）
        依次尝试下一只，直到买满 len(targets) 只或用尽候选。关闭（默认）时
        行为与旧版逐位一致。fallback 标的按等权 1/len(targets) 分配预算。
        """
        result = ExecutionResult(float(cash), positions)
        signal_date = self.dates[signal_idx].date().isoformat()
        exec_date = self.dates[exec_idx].date().isoformat()

        # 先卖出：未进入目标组合的仓位清仓；停牌/跌停保留。
        for k in list(result.positions.keys()):
            if targets.get(k, 0.0) > 0:
                continue
            shares = result.positions[k]
            if shares <= 0:
                continue
            if not self.valid_open[exec_idx, k]:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "sell",
                    "status": "rejected", "reason": "停牌/无开盘价",
                })
                continue
            if self.limit_down is not None and self.limit_down[exec_idx, k]:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "sell",
                    "status": "rejected", "reason": "跌停卖不出",
                })
                continue
            px = float(self.open_mat[exec_idx, k]) * (1.0 - self.slippage - self.spread)
            adv = (float(self.am20_mat[signal_idx, k])
                   if np.isfinite(self.am20_mat[signal_idx, k]) else None)
            impact = self._impact(shares * px, adv)
            px *= (1.0 - impact)
            # 参与率上限（旧版清仓段全额成交、零流动性约束，与买入段不对称）。
            sell_shares = self._sell_cap_shares(shares, px, adv)
            if sell_shares <= 0:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "sell",
                    "status": "rejected", "reason": "流动性不足(参与率)",
                })
                continue
            amount = sell_shares * px
            fee = self.sell_fee(amount, exec_idx)
            result.cash += amount - fee
            result.sell_amount += amount
            if sell_shares < shares:
                result.positions[k] = shares - sell_shares
            else:
                result.positions.pop(k)
            result.sold_codes.append(self.codes[k])
            result.trades_detail.append({
                "date": self.dates[exec_idx], "signal_date": self.dates[signal_idx],
                "code": self.codes[k], "side": "sell", "shares": float(sell_shares),
                "price": px, "fee": fee, "amount": amount, "status": "filled",
            })

        # 再减仓（sell-down-to-target，可选）：名单内持仓目标权重缩小时，
        # 把超出目标的部分按整手向下卖出，释放的现金供同日买入段使用。
        # 开关关闭时整段跳过，行为与旧版逐位一致。
        if sell_down_to_target and portfolio_value > 0:
            band = max(float(weight_band), 0.0)
            for k in list(result.positions.keys()):
                pct = targets.get(k, 0.0)
                if pct <= 0:
                    continue
                if max_weight:
                    pct = min(pct, float(max_weight))
                shares = result.positions[k]
                if shares <= 0:
                    continue
                if not self.valid_open[exec_idx, k]:
                    result.rejections.append({
                        "date": exec_date, "signal_date": signal_date,
                        "code": self.codes[k], "side": "sell",
                        "status": "rejected", "reason": "停牌/无开盘价",
                    })
                    continue
                if self.limit_down is not None and self.limit_down[exec_idx, k]:
                    result.rejections.append({
                        "date": exec_date, "signal_date": signal_date,
                        "code": self.codes[k], "side": "sell",
                        "status": "rejected", "reason": "跌停卖不出",
                    })
                    continue
                # 估值口径：执行日开盘价。portfolio_value 由调用方按信号日
                # 收盘估值，两口径间的漂移是二阶小量，由 weight_band 吸收。
                px_raw = float(self.open_mat[exec_idx, k])
                excess_value = shares * px_raw - portfolio_value * pct
                if excess_value <= portfolio_value * band:
                    continue  # 容差带内不动
                lots = int(excess_value / px_raw // self.lot_size)
                if lots < 1:
                    continue  # 差额不足一手：整手向下取整后不动
                shares_sell = lots * self.lot_size
                px = px_raw * (1.0 - self.slippage - self.spread)
                adv = (float(self.am20_mat[signal_idx, k])
                       if np.isfinite(self.am20_mat[signal_idx, k]) else None)
                impact = self._impact(shares_sell * px, adv)
                px *= (1.0 - impact)
                # 参与率上限（旧版减仓段同样零约束）：超限只减到上限，差额留在
                # 持仓里等下一个调仓日 —— 不做「今天卖不完就当没卖」的静默放弃。
                shares_sell = self._sell_cap_shares(shares_sell, px, adv)
                if shares_sell <= 0:
                    result.rejections.append({
                        "date": exec_date, "signal_date": signal_date,
                        "code": self.codes[k], "side": "sell",
                        "status": "rejected", "reason": "流动性不足(参与率)",
                    })
                    continue
                amount = shares_sell * px
                fee = self.sell_fee(amount, exec_idx)
                result.cash += amount - fee
                result.sell_amount += amount
                # 差额按整手向下且目标权重 > 0，卖出股数严格小于持仓股数，
                # 此路径只部分减仓、不做清仓（清仓由上一段负责）。
                result.positions[k] = shares - shares_sell
                result.sold_codes.append(self.codes[k])
                result.trades_detail.append({
                    "date": self.dates[exec_idx], "signal_date": self.dates[signal_idx],
                    "code": self.codes[k], "side": "sell", "shares": float(shares_sell),
                    "price": px, "fee": fee, "amount": amount,
                    "status": "rebalanced", "reason": "sell_down",
                })

        # 后买入：预算、现金、整手和流动性依次限制成交量。
        # reject_fallback 开启时额外把候选全序接到 chosen_list 之后做顺延补位，
        # 目标仍是买满 len(targets) 只；关闭时 queue 恒等于 chosen_list。
        target_n = len(targets)
        # 等权补位预算 = 目标权重均值（满仓时即 1/n；配了 position_scale 时
        # 自动降为 scale/n，保证顺延补位不会把仓位顶回满仓）。
        _tsum = float(sum(v for v in targets.values() if v > 0))
        fallback_eq_pct = (_tsum / target_n) if target_n > 0 else 0.0
        queue = list(chosen_list)
        if reject_fallback and fallback_list:
            seen = set(chosen_list)
            queue += [k for k in fallback_list if k not in seen and k not in targets]
        bought_n = 0
        for k in queue:
            if reject_fallback and bought_n >= target_n:
                break
            if not self.valid_open[exec_idx, k]:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "停牌/无开盘价",
                })
                continue
            if self.limit_up is not None and self.limit_up[exec_idx, k]:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "涨停买不进",
                })
                continue
            am20v = self.am20_mat[signal_idx, k]
            if not np.isfinite(am20v) or (np.isfinite(amount_threshold)
                                          and am20v < amount_threshold):
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "流动性不足(am20分位)",
                })
                continue
            turnover = self.turnover_mat[signal_idx, k]
            if not np.isfinite(turnover) or turnover <= 0:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "无成交量",
                })
                continue
            pct = targets.get(k, fallback_eq_pct)
            if pct <= 0:
                continue
            if max_weight:
                pct = min(pct, float(max_weight))
            # 预算按「目标市值 − 当前市值」补足，无条件生效（2026-12-06，§70.31）。
            # targets 是目标权重（持仓市值语义），不是「每天再买 pv·pct」。旧版把这段
            # 放在 sell_down_to_target 开关里，默认关闭时名单内的老持仓既不卖也不减，
            # 买入段却仍按 pv·pct 全额下单 ⇒ 现金在前半截吃光、后半截记「现金不足」，
            # 且老持仓被逐日重复加仓（实测单票权重均值达目标的 6.2 倍、HHI 0.61）。
            # 该偏移只减少买单、不改任何卖出行为，故与减仓容差带（weight_band）无关。
            budget = portfolio_value * pct
            held = float(result.positions.get(k, 0.0))
            if held > 0:
                budget -= held * float(self.open_mat[exec_idx, k])
                if budget <= 0:
                    continue  # 已在目标之上/恰在目标：买 0，不做负买入
            px = float(self.open_mat[exec_idx, k]) * (1.0 + self.slippage + self.spread)
            px0 = px
            adv = (float(am20v) if np.isfinite(am20v) else None)
            # 冲击率按**实际成交额**计（缺陷 2026-12-14）：旧版按名义 budget 加价，
            # 而参与率随后又把成交额砍到 ADV×上限 ⇒ 被限流的大单仍按目标预算收
            # 冲击（实测高估 2.3 倍），系统性抑制大额建仓。
            # 两步收敛：先按名义预算估手数，再用该手数的成交额重算冲击率重估手数；
            # 冲击只让 px 变高 ⇒ 手数只会更少，不会突破预算。
            px = px0 * (1.0 + self._impact(budget, adv))
            lots = self._buy_plan(budget, result.cash, px, adv)
            if lots > 0 and self.impact_coef > 0:
                px = px0 * (1.0 + self._impact(lots * self.lot_size * px0, adv))
                lots = self._buy_plan(budget, result.cash, px, adv)
            if lots <= 0:
                if reject_fallback:
                    # 顺延补位：静默跳过，改试候选队列的下一只（不记拒单，
                    # 否则拒单数会被"尝试过的每一只"灌水）。
                    continue
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "现金不足/预算过小",
                })
                continue
            shares = lots * self.lot_size
            fee = self.buy_fee(shares * px)
            amount = shares * px
            result.cash -= amount + fee
            result.buy_amount += amount
            result.positions[k] = result.positions.get(k, 0.0) + shares
            result.bought_codes.append(self.codes[k])
            bought_n += 1
            result.trades_detail.append({
                "date": self.dates[exec_idx], "signal_date": self.dates[signal_idx],
                "code": self.codes[k], "side": "buy", "shares": float(shares),
                "price": px, "fee": fee, "amount": amount, "status": "filled",
            })
        return result


class ETFExecutionAdapter(StockExecutionAdapter):
    """场内 ETF 执行器。

    ETF 与股票共享开盘成交、现金、整手和流动性算法，但通过独立类保留
    ETF 规则的扩展点。当前涨跌停是否启用由上层传入；默认 ETF 入口关闭
    股票式涨跌停过滤，后续可加入 ETF 专用涨跌幅/申赎/折溢价模型。
    """

    asset_type = "etf"


# ---------- 场外基金申赎费率 ----------

# 持有期阶梯赎回费率（天数下限 → 费率）
_FUND_REDEEM_TIERS = [
    (0,   0.015),   # < 7 天：1.5%
    (7,   0.0075),  # 7~30 天：0.75%
    (30,  0.005),   # 30~365 天：0.5%
    (365, 0.0),     # >= 1 年：0%
]


def _redeem_fee_rate(holding_days: int) -> float:
    """按持有天数查阶梯赎回费率。"""
    rate = 0.0
    for threshold, r in _FUND_REDEEM_TIERS:
        if holding_days >= threshold:
            rate = r
    return rate


def detect_fund_share_class(name: str) -> str:
    """从基金简称识别 A/C 类。

    返回 'A' / 'C' / 'AC'（后端份额）/ ''（无后缀，按 A 类处理）。
    """
    if not name:
        return ""
    n = name.upper().strip()
    if "(后端)" in name or "后端" in name:
        return "AC"
    # 结尾是 A/C/AC/E 的识别（常见命名：xxx混合A / xxx混合C）
    for suffix in ("AC", "A", "C", "E"):
        if n.endswith(suffix):
            return "A" if suffix == "E" else suffix
    return ""


class FundNavExecutionAdapter(_CashExecutionAdapter):
    """场外基金净值执行器。

    与股票/ETF 的核心区别：
    - 份额计算：金额 → 扣申购费 → 按净值折算份额（向下取整 0.01 份）
    - 申购费：A 类前端扣费，C 类无申购费
    - 赎回费：按持有天数阶梯计算（<7天1.5% / <30天0.75% / <1年0.5% / >1年0%）
    - 持有期追踪：每笔买入记录日期，赎回时 FIFO 匹配
    - 无涨跌停/停牌/流动性过滤（基金申赎无这些约束）
    - lot_size 概念改为最小份额精度 0.01 份
    """

    asset_type = "fund_nav"

    def __init__(
        self,
        codes: list[str],
        open_mat: np.ndarray,
        valid_open: np.ndarray,
        am20_mat: np.ndarray,
        turnover_mat: np.ndarray,
        limit_up: np.ndarray | None,
        limit_down: np.ndarray | None,
        dates: pd.DatetimeIndex,
        buy_cost: float,
        sell_cost: float,
        lot_size: int,
        slippage_bps: float,
        max_participation: float,
        share_classes: dict[str, str] | None = None,
        spread_bps: float = 0.0,
        min_commission: float = 0.0,
        impact_coef: float = 0.0,
        impact_vol: float = 0.02,
    ) -> None:
        super().__init__(
            codes=codes, open_mat=open_mat, valid_open=valid_open,
            am20_mat=am20_mat, turnover_mat=turnover_mat,
            limit_up=limit_up, limit_down=limit_down, dates=dates,
            buy_cost=buy_cost, sell_cost=sell_cost, lot_size=lot_size,
            slippage_bps=slippage_bps, max_participation=max_participation,
            spread_bps=spread_bps, min_commission=min_commission,
            impact_coef=impact_coef, impact_vol=impact_vol,
        )
        # 引擎把成本模型的四个参数无条件传给所有执行器（缺陷 ET：本类没跟上，
        # 曾直接 TypeError 让场外基金回测整条路径 100% 不可用）。场外基金按
        # 净值申赎，价差/最低佣金/平方根冲击都不存在，滑点也不适用（成交价就是
        # 当日净值），这些参数**接受但不参与定价**；被显式设成非 0 时必须可见，
        # 否则用户以为成本已计入（纪律⑭）。
        if any(float(x) > 0 for x in (spread_bps, min_commission,
                                      impact_coef, slippage_bps)):
            print(
                "[fund] 场外基金按净值申赎，slippage_bps/spread_bps/"
                "min_commission/impact_coef 不参与定价、已忽略（成本只走申购"
                "费与赎回费阶梯，缺陷 ET / §70.71）",
                flush=True,
            )
        # share_classes: {基金代码: 'A'/'C'/'AC'/''}，None 时全部按 A 类处理
        self.share_classes = share_classes or {}
        # 持仓的买入批次：{列索引: [(份额, 买入日期索引), ...]}
        self._lots: dict[int, list[tuple[float, int]]] = {}

    def _buy_fee_rate(self, k: int) -> float:
        """申购费率：A 类前端收费，C 类无申购费。"""
        cls = self.share_classes.get(str(self.codes[k]), "A")
        if cls == "C":
            return 0.0
        # A 类 / AC 类前端 / 无后缀：收申购费
        return self.buy_cost

    def _subscribe(self, amount: float, nav: float, k: int, exec_idx: int) -> tuple[float, float]:
        """金额 → 扣申购费 → 按净值折算份额。

        返回 (份额, 申购费)。份额向下取整到 0.01 份。
        """
        fee_rate = self._buy_fee_rate(k)
        fee = amount * fee_rate
        investable = amount - fee
        shares = float(int(investable / nav * 100)) / 100.0  # 0.01 份精度
        return shares, fee

    def _redeem(self, shares: float, nav: float, k: int, exec_idx: int) -> tuple[float, float, float]:
        """赎回份额 → 按持有期阶梯扣赎回费。

        FIFO 匹配买入批次计算持有天数。返回 (到账金额, 赎回费, 剩余份额)。
        """
        lots = self._lots.get(k, [])
        remaining = shares
        proceeds = 0.0
        fee_total = 0.0
        exec_date = self.dates[exec_idx]

        while remaining > 0 and lots:
            lot_shares, lot_idx = lots[0]
            if lot_shares <= 0:
                lots.pop(0)
                continue
            take = min(remaining, lot_shares)
            holding_days = (exec_date - self.dates[lot_idx]).days
            fee_rate = _redeem_fee_rate(holding_days)
            gross = take * nav
            fee = gross * fee_rate
            proceeds += gross - fee
            fee_total += fee
            remaining -= take
            lot_shares -= take
            if lot_shares <= 0.001:
                lots.pop(0)
            else:
                lots[0] = (lot_shares, lot_idx)

        # 如果没有批次记录（如预热段遗留持仓），按最长持有期 0% 处理
        if remaining > 0:
            gross = remaining * nav
            proceeds += gross
        return proceeds, fee_total, 0.0

    def execute_stop_losses(
        self,
        cash: float,
        positions: dict[int, float],
        close_mat: np.ndarray,
        valid_close: np.ndarray,
        stop_mat: np.ndarray,
        signal_idx: int,
        exec_idx: int,
    ) -> ExecutionResult:
        """基金止损：按 exec 日净值赎回。"""
        result = ExecutionResult(float(cash), positions)
        for k in list(positions.keys()):
            shares = positions[k]
            if shares <= 0:
                continue
            if not (valid_close[signal_idx, k]
                    and np.isfinite(stop_mat[signal_idx, k])
                    and close_mat[signal_idx, k] < stop_mat[signal_idx, k]):
                continue
            if not self.valid_open[exec_idx, k]:
                continue
            nav = float(self.open_mat[exec_idx, k])
            proceeds, fee, _ = self._redeem(float(shares), nav, k, exec_idx)
            result.cash += proceeds
            result.positions.pop(k)
            self._lots.pop(k, None)
            result.sell_amount += float(shares) * nav
            result.sold_codes.append(self.codes[k])
            result.trades_detail.append({
                "date": self.dates[exec_idx],
                "signal_date": self.dates[signal_idx],
                "code": self.codes[k], "side": "sell",
                "shares": float(shares), "price": nav, "fee": fee,
                "amount": float(shares) * nav, "status": "filled",
                "reason": "chandelier",
            })
        return result

    def execute_targets(
        self,
        cash: float,
        positions: dict[int, float],
        targets: dict[int, float],
        chosen_list: list[int],
        portfolio_value: float,
        amount_threshold: float,
        signal_idx: int,
        exec_idx: int,
        max_weight: float | None = None,
        sell_down_to_target: bool = False,
        weight_band: float = 0.15,
        fallback_list: list[int] | None = None,
        reject_fallback: bool = False,
    ) -> ExecutionResult:
        """基金申赎执行：先赎回非目标持仓，后申购目标持仓。

        ``fallback_list`` / ``reject_fallback`` 与股票腿同义（缺陷 ET）：引擎
        无条件透传这两个参数，本类曾漏掉它们导致场外基金回测执行日直接
        TypeError。基金没有整手约束，触发顺延的只剩「现金不足/预算过小」与
        「份额不足 0.01」两种，语义仍是「静默换下一位候选，不记拒单」。

        sell_down_to_target=True 时启用双向调仓：名单内基金若当前市值
        高于目标市值且超出 weight_band，按金额差额部分赎回（份额精度
        0.01 向下取整，基金无整手约束）；买入段对已持有基金按增量预算
        补足。False（默认）时两参数不生效，行为与旧版逐位一致。
        """
        result = ExecutionResult(float(cash), positions)
        signal_date = self.dates[signal_idx].date().isoformat()
        exec_date = self.dates[exec_idx].date().isoformat()

        # 先赎回：未进入目标组合的仓位全部赎回
        for k in list(result.positions.keys()):
            if targets.get(k, 0.0) > 0:
                continue
            shares = result.positions[k]
            if shares <= 0:
                continue
            if not self.valid_open[exec_idx, k]:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "sell",
                    "status": "rejected", "reason": "无净值",
                })
                continue
            nav = float(self.open_mat[exec_idx, k])
            proceeds, fee, _ = self._redeem(float(shares), nav, k, exec_idx)
            result.cash += proceeds
            result.sell_amount += float(shares) * nav
            result.positions.pop(k)
            self._lots.pop(k, None)
            result.sold_codes.append(self.codes[k])
            result.trades_detail.append({
                "date": self.dates[exec_idx], "signal_date": self.dates[signal_idx],
                "code": self.codes[k], "side": "sell", "shares": float(shares),
                "price": nav, "fee": fee, "amount": float(shares) * nav,
                "status": "filled",
            })

        # 再减仓（sell-down-to-target，可选）：名单内基金按金额差额部分
        # 赎回（基金无整手约束，份额精度 0.01 向下取整）。开关关闭时整段
        # 跳过，行为与旧版逐位一致。
        if sell_down_to_target and portfolio_value > 0:
            band = max(float(weight_band), 0.0)
            for k in list(result.positions.keys()):
                pct = targets.get(k, 0.0)
                if pct <= 0:
                    continue
                if max_weight:
                    pct = min(pct, float(max_weight))
                shares = result.positions[k]
                if shares <= 0:
                    continue
                if not self.valid_open[exec_idx, k]:
                    result.rejections.append({
                        "date": exec_date, "signal_date": signal_date,
                        "code": self.codes[k], "side": "sell",
                        "status": "rejected", "reason": "无净值",
                    })
                    continue
                nav = float(self.open_mat[exec_idx, k])
                excess_value = shares * nav - portfolio_value * pct
                if excess_value <= portfolio_value * band:
                    continue  # 容差带内不动
                redeem_shares = float(int(excess_value / nav * 100)) / 100.0
                if redeem_shares < 0.01:
                    continue  # 差额不足最小份额精度
                proceeds, fee, _ = self._redeem(redeem_shares, nav, k, exec_idx)
                result.cash += proceeds
                result.sell_amount += redeem_shares * nav
                remaining = shares - redeem_shares
                if remaining <= 1e-9:
                    result.positions.pop(k)
                    self._lots.pop(k, None)
                else:
                    result.positions[k] = remaining
                result.sold_codes.append(self.codes[k])
                result.trades_detail.append({
                    "date": self.dates[exec_idx], "signal_date": self.dates[signal_idx],
                    "code": self.codes[k], "side": "sell", "shares": float(redeem_shares),
                    "price": nav, "fee": fee, "amount": redeem_shares * nav,
                    "status": "rebalanced", "reason": "sell_down",
                })

        # 后申购：按目标权重分配预算。
        # reject_fallback 开启时把候选全序接到 chosen_list 之后做顺延补位（与股票腿
        # 同一套语义，缺陷 ET）；关闭时 queue 恒等于 chosen_list。
        target_n = len(targets)
        _tsum = float(sum(v for v in targets.values() if v > 0))
        fallback_eq_pct = (_tsum / target_n) if target_n > 0 else 0.0
        queue = list(chosen_list)
        if reject_fallback and fallback_list:
            seen = {k for k in chosen_list}
            queue += [k for k in fallback_list if k not in seen and k not in targets]
        bought_n = 0
        for k in queue:
            if reject_fallback and bought_n >= target_n:
                break
            if not self.valid_open[exec_idx, k]:
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "无净值",
                })
                continue
            nav = float(self.open_mat[exec_idx, k])
            pct = targets.get(k, fallback_eq_pct)
            if pct <= 0:
                continue
            if max_weight:
                pct = min(pct, float(max_weight))
            # 预算按「目标市值 − 当前市值」补足，无条件生效（2026-12-06，§70.31）。
            # 与股票腿同一处缺陷：targets 是目标权重而非「每天按 pv·pct 再买一次」。
            budget = portfolio_value * pct
            held = float(result.positions.get(k, 0.0))
            if held > 0:
                budget -= held * nav
                if budget <= 0:
                    continue  # 已在目标之上/恰在目标：买 0，不做负申购
            budget = min(budget, result.cash)
            if budget < nav * 0.01:
                if reject_fallback:
                    continue  # 顺延补位：静默换下一位候选，不记拒单
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "现金不足/预算过小",
                })
                continue
            shares, fee = self._subscribe(budget, nav, k, exec_idx)
            if shares <= 0:
                if reject_fallback:
                    continue
                result.rejections.append({
                    "date": exec_date, "signal_date": signal_date,
                    "code": self.codes[k], "side": "buy",
                    "status": "rejected", "reason": "份额不足0.01",
                })
                continue
            amount = shares * nav
            result.cash -= amount + fee
            result.buy_amount += amount
            result.positions[k] = result.positions.get(k, 0.0) + shares
            # 记录买入批次
            self._lots.setdefault(k, []).append((shares, exec_idx))
            result.bought_codes.append(self.codes[k])
            bought_n += 1
            result.trades_detail.append({
                "date": self.dates[exec_idx], "signal_date": self.dates[signal_idx],
                "code": self.codes[k], "side": "buy", "shares": float(shares),
                "price": nav, "fee": fee, "amount": amount, "status": "filled",
            })
        return result
