"""Kiểm thử các giới hạn rủi ro cấp hệ thống."""

from risk_engine.risk_limits import RiskLimits


def test_rejects_total_open_exposure_over_limit():
    decision = RiskLimits(max_position_notional=1000, max_total_open_exposure=1000).check(
        quantity=1, entry_price=300, daily_net_pnl=0, total_open_exposure=800
    )
    assert not decision.approved
    assert decision.reason == "Total open exposure exceeds risk limit"


def test_rejects_daily_loss_limit():
    decision = RiskLimits(max_daily_loss=200).check(
        quantity=1, entry_price=100, daily_net_pnl=-200, total_open_exposure=0
    )
    assert not decision.approved
    assert decision.reason == "Daily loss limit reached"


def test_accepts_position_within_limits():
    decision = RiskLimits().check(
        quantity=1, entry_price=100, daily_net_pnl=-50, total_open_exposure=200
    )
    assert decision.approved
