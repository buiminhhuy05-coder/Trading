"""Các giới hạn rủi ro cấp hệ thống cho OBSERVE/PAPER và XAUUSD Execution Gate."""

from dataclasses import dataclass

from common.quant_formulas import compute_gold_lot_sizing, compute_gold_trade_plan


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    reason: str


class RiskLimits:
    def __init__(self, max_position_notional=1000.0, max_total_open_exposure=1000.0, max_daily_loss=200.0):
        self.max_position_notional = float(max_position_notional)
        self.max_total_open_exposure = float(max_total_open_exposure)
        self.max_daily_loss = float(max_daily_loss)

    def check(self, quantity, entry_price, daily_net_pnl, total_open_exposure=0.0):
        notional = float(quantity) * float(entry_price)
        if notional <= 0:
            return RiskDecision(False, "Position notional must be positive")
        if notional > self.max_position_notional:
            return RiskDecision(False, "Position notional exceeds risk limit")
        if float(total_open_exposure) + notional > self.max_total_open_exposure:
            return RiskDecision(False, "Total open exposure exceeds risk limit")
        if float(daily_net_pnl) <= -self.max_daily_loss:
            return RiskDecision(False, "Daily loss limit reached")
        return RiskDecision(True, "Risk limits passed")

    def quantity_for_balance(self, account_balance, entry_price, allocation_percent):
        allocation = float(account_balance) * float(allocation_percent)
        available = min(allocation, self.max_position_notional)
        return available / float(entry_price)

    @staticmethod
    def gold_lot_for_risk(
        account_balance: float,
        sl_distance: float,
        entry_price: float,
        risk_pct: float = 0.01,
        max_leverage: float = 15.0,
        min_lot: float = 0.01,
        max_lot: float = 1.0,
        lot_step: float = 0.01,
    ) -> dict:
        """Tính khối lượng Lot Vàng (1 lot = 100 oz) — luôn làm tròn XUỐNG và gắn cờ `approved`."""
        return compute_gold_lot_sizing(
            account_balance=account_balance,
            sl_distance=sl_distance,
            entry_price=entry_price,
            risk_pct=risk_pct,
            max_leverage=max_leverage,
            min_lot=min_lot,
            max_lot=max_lot,
            lot_step=lot_step,
        )

    @classmethod
    def build_gold_trade_plan(
        cls,
        account_balance: float,
        entry_price: float,
        sl_distance: float,
        side: str,
        risk_pct: float = 0.01,
        rr_ratio: float = 2.0,
        max_leverage: float = 15.0,
    ) -> dict:
        """Tạo kế hoạch lệnh Vàng đầy đủ (Entry, SL, TP, Lot, Risk USD, Reward USD, Approval)."""
        return compute_gold_trade_plan(
            account_balance=account_balance,
            entry_price=entry_price,
            sl_distance=sl_distance,
            side=side,
            risk_pct=risk_pct,
            rr_ratio=rr_ratio,
            max_leverage=max_leverage,
        )
