"""Kiểm thử News & Volatility Gate và công thức tính Lot Vàng theo SL + trần đòn bẩy."""

from datetime import datetime, timezone
import pytest

from ai_engine.news_gate import (
    evaluate_news_gate,
    is_news_blackout,
    is_volatility_spike,
)
from collector.mt5_bridge import compute_market_order_levels
from risk_engine.risk_limits import RiskLimits


def test_news_gate_blocks_within_high_impact_window():
    events = [
        {
            "title": "US Non-Farm Payrolls",
            "country": "USD",
            "impact": "High",
            "time": "2025-11-07T13:30:00Z",
        }
    ]
    # 15 phút trước tin -> phải bị khóa
    before_dt = datetime(2025, 11, 7, 13, 15, tzinfo=timezone.utc)
    blocked, reason, title = is_news_blackout(before_dt, events)
    assert blocked is True
    assert "Non-Farm Payrolls" in reason
    assert title == "US Non-Farm Payrolls"

    # 2 giờ sau tin -> an toàn
    after_dt = datetime(2025, 11, 7, 15, 30, tzinfo=timezone.utc)
    blocked_after, _, _ = is_news_blackout(after_dt, events)
    assert blocked_after is False


def test_volatility_spike_blocks_abnormal_atr():
    spiked, ratio, reason = is_volatility_spike(atr_current=18.0, atr_baseline=7.0, spike_multiplier=2.0)
    assert spiked is True
    assert ratio == pytest.approx(18.0 / 7.0)
    assert "ATR" in reason

    decision = evaluate_news_gate(
        now=datetime(2025, 11, 7, 10, 0, tzinfo=timezone.utc),
        events=(),
        atr_current=18.0,
        atr_baseline=7.0,
    )
    assert decision.allowed is False


def test_gold_lot_sizing_respects_1pct_risk_and_leverage_cap():
    # Vốn 1000$, Risk 1% = 10$, SL = 5 giá vàng -> Lot chuẩn = 10 / (5 * 100) = 0.02 lot
    res = RiskLimits.gold_lot_for_risk(
        account_balance=1000.0,
        sl_distance=5.0,
        entry_price=3000.0,
        risk_pct=0.01,
        max_leverage=15.0,
    )
    assert res["lot_size"] == pytest.approx(0.02)
    assert res["actual_risk_usd"] == pytest.approx(10.0)
    assert res["effective_leverage"] == pytest.approx(6.0)
    assert res["leverage_capped"] is False

    # Khi SL quá ngắn (ví dụ 1.5 giá) trên giá vàng 4300$ và risk 2% (20$):
    # Lot theo risk = 20 / 150 = 0.133 lot -> giá trị = 0.133 * 100 * 4300 = 57,190$ (57x đòn bẩy)
    # Phải bị chặn bởi trần đòn bẩy 15x -> max notional = 15,000$ -> max lot ~ 0.03 lot
    capped = RiskLimits.gold_lot_for_risk(
        account_balance=1000.0,
        sl_distance=1.5,
        entry_price=4300.0,
        risk_pct=0.02,
        max_leverage=15.0,
    )
    assert capped["leverage_capped"] is True
    assert capped["effective_leverage"] <= 15.5
    assert capped["lot_size"] <= 0.04


def test_build_gold_trade_plan_buy_and_sell():
    buy_plan = RiskLimits.build_gold_trade_plan(
        account_balance=1000.0,
        entry_price=4300.0,
        sl_distance=5.0,
        side="BUY",
        risk_pct=0.01,
        rr_ratio=2.0,
    )
    assert buy_plan["stop_loss"] == pytest.approx(4295.0)
    assert buy_plan["take_profit"] == pytest.approx(4310.0)
    assert buy_plan["reward_usd"] == pytest.approx(buy_plan["actual_risk_usd"] * 2.0)

    sell_plan = RiskLimits.build_gold_trade_plan(
        account_balance=1000.0,
        entry_price=4300.0,
        sl_distance=5.0,
        side="SELL",
        risk_pct=0.01,
        rr_ratio=2.0,
    )
    assert sell_plan["stop_loss"] == pytest.approx(4305.0)
    assert sell_plan["take_profit"] == pytest.approx(4290.0)


def test_mt5_market_order_levels_recalculates_from_live_tick_and_prevents_invalid_stops():
    """Sửa lỗi #2: Lệnh thị trường phải tính SL/TP từ đúng tick.ask/bid và tự cứu nếu SL/TP cứng bị sai phía."""
    buy_lvl = compute_market_order_levels(side="BUY", bid=3649.80, ask=3650.20, sl_distance=6.0, rr_ratio=2.0)
    assert buy_lvl["entry_price"] == pytest.approx(3650.20)
    assert buy_lvl["sl"] == pytest.approx(3644.20)
    assert buy_lvl["tp"] == pytest.approx(3662.20)
    assert buy_lvl["recalculated_from_tick"] is True

    # Trường hợp cố tình truyền SL cao hơn giá ask cho lệnh BUY (lỗi Invalid Stops cũ) -> phải tự tính lại hợp lệ
    rescued = compute_market_order_levels(side="BUY", bid=3649.80, ask=3650.20, sl=3660.0, tp=3640.0)
    assert rescued["sl"] < 3649.80
    assert rescued["tp"] > 3650.20
    assert rescued["recalculated_from_tick"] is True


def test_forex_factory_calendar_cache_avoids_429_and_fails_closed_when_cold(tmp_path, monkeypatch):
    """Lịch tin dùng cache TTL tránh HTTP 429 và fallback cache cũ nếu lỗi mạng, nhưng Fail-Closed nếu chưa từng có cache."""
    import ai_engine.news_gate as ng

    monkeypatch.setattr(ng, "CALENDAR_CACHE_PATH", str(tmp_path / "ff_cache.json"))
    ng._reset_calendar_cache()

    calls = {"n": 0, "mode": "ok"}

    class _FakeResp:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload if payload is not None else []

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"{self.status_code} Too Many Requests")

        def json(self):
            return self._payload

    def _fake_get(url, timeout=8, headers=None):
        calls["n"] += 1
        if "economic-calendar.tradingview.com" in url:
            if calls["mode"] in ("both_429",):
                return _FakeResp(status_code=429)
            return _FakeResp(200, {"result": [{"title": "Core PCE", "currency": "USD", "importance": 1, "date": "2026-12-23T13:30:00Z"}]})
        if calls["mode"] in ("429", "both_429", "tv_fallback"):
            return _FakeResp(status_code=429)
        return _FakeResp(200, [{"title": "CPI", "country": "USD", "impact": "High", "date": "2026-12-18T13:30:00Z"}])

    monkeypatch.setattr(ng.requests, "get", _fake_get)

    # 1) Cold-start gặp lỗi cả 2 nguồn -> Fail-Closed và backoff không gọi liên tiếp
    calls["mode"] = "both_429"
    ev0, ok0, err0 = ng.fetch_forex_factory_calendar_with_status(failure_backoff_seconds=90.0)
    assert ok0 is False and ev0 == [] and "429" in str(err0)
    n_after_fail = calls["n"]
    ng.fetch_forex_factory_calendar_with_status(failure_backoff_seconds=90.0)
    assert calls["n"] == n_after_fail

    # 2) Khi Forex Factory 429 nhưng TradingView Calendar sống -> fallback thành công & cache 30p
    calls["mode"] = "tv_fallback"
    ev_tv, ok_tv, err_tv = ng.fetch_forex_factory_calendar_with_status(force_refresh=True, cache_ttl_seconds=1800.0)
    assert ok_tv is True and err_tv is None and len(ev_tv) == 1 and ev_tv[0]["impact"] == "High"
    n_after_tv = calls["n"]
    ev_tv_cached, ok_tv_cached, _ = ng.fetch_forex_factory_calendar_with_status(cache_ttl_seconds=1800.0)
    assert ok_tv_cached is True and len(ev_tv_cached) == 1 and calls["n"] == n_after_tv

    # 3) Khi FF tải thành công (force_refresh), các nhịp kế tiếp dùng lại cache -> chỉ tốn 1 request
    calls["mode"] = "ok"
    ev1, ok1, err1 = ng.fetch_forex_factory_calendar_with_status(force_refresh=True, cache_ttl_seconds=1800.0)
    assert ok1 is True and err1 is None and len(ev1) == 1
    n_after_ff = calls["n"]
    ev2, ok2, _ = ng.fetch_forex_factory_calendar_with_status(cache_ttl_seconds=1800.0)
    assert ok2 is True and len(ev2) == 1 and calls["n"] == n_after_ff

    # 4) Nếu hết TTL mà gặp 429 cả 2 nguồn -> fallback dùng cache tuần hợp lệ trong 6h; quá 6h -> Fail-Closed
    calls["mode"] = "both_429"
    ev3, ok3, _ = ng.fetch_forex_factory_calendar_with_status(
        cache_ttl_seconds=0.0,
        stale_fallback_seconds=21600.0,
        failure_backoff_seconds=0.0,
    )
    assert ok3 is True and len(ev3) == 1
    ev4, ok4, err4 = ng.fetch_forex_factory_calendar_with_status(
        cache_ttl_seconds=0.0,
        stale_fallback_seconds=0.0,
        failure_backoff_seconds=0.0,
    )
    assert ok4 is False and ev4 == [] and "429" in str(err4)


def test_mt5_pending_order_levels_and_trailing_sl_update():
    """Kiểm tra tính toán lệnh chờ LIMIT/STOP và logic dời BE/Trailing SL đơn điệu cho MT5."""
    from collector.mt5_bridge import compute_pending_order_levels, compute_trailing_sl_update

    buy_lim = compute_pending_order_levels(
        side="BUY",
        order_kind="LIMIT",
        entry_price=3640.0,
        bid=3649.8,
        ask=3650.2,
        sl_distance=10.0,
        rr_ratio=3.0,
        tp_price=3665.0,
    )
    assert buy_lim["pending_type"] == "BUY_LIMIT"
    assert buy_lim["sl"] == pytest.approx(3630.0)
    assert buy_lim["tp"] == pytest.approx(3665.0)

    sell_stop = compute_pending_order_levels(
        side="SELL",
        order_kind="STOP",
        entry_price=3640.0,
        bid=3649.8,
        ask=3650.2,
        sl_distance=10.0,
        rr_ratio=2.0,
    )
    assert sell_stop["pending_type"] == "SELL_STOP"
    assert sell_stop["sl"] == pytest.approx(3650.0)
    assert sell_stop["tp"] == pytest.approx(3620.0)

    with pytest.raises(ValueError):
        compute_pending_order_levels("BUY", "LIMIT", entry_price=3660.0, bid=3649.8, ask=3650.2, sl_distance=10.0)

    # Trailing BUY: Entry 3650, SL 3640 (risk=10), giá tăng lên +15$ (+1.5R) với H1 ATR=5 -> kích hoạt Trail ~ 3656
    upd = compute_trailing_sl_update(
        side="BUY",
        entry_price=3650.0,
        current_sl=3640.0,
        bid=3665.0,
        ask=3665.3,
        h1_atr=5.0,
        sl_distance=10.0,
        breakeven_r=1.0,
        breakeven_offset_usd=0.20,
        trail_atr_mult=1.8,
        trail_activation_r=1.2,
    )
    assert upd["should_modify"] is True
    assert upd["trailing_active"] is True
    assert upd["new_sl"] == pytest.approx(3656.0)

    # Không bao giờ kéo lùi SL xuống thấp hơn current_sl
    no_back = compute_trailing_sl_update(
        side="BUY",
        entry_price=3650.0,
        current_sl=3660.0,
        bid=3665.0,
        ask=3665.3,
        h1_atr=10.0,
        sl_distance=10.0,
    )
    assert no_back["should_modify"] is False
