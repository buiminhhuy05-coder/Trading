"""Bộ kiểm thử hồi quy cho Thư viện Công thức, Execution Gate, Backtest 2 năm và các bản vá logic."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from ai_engine.ml_signal_strategy import (
    ML_SIGNAL_FEATURES,
    build_ml_signal_features,
    find_ml_signal_trades,
    load_or_train_live_ml_signal_bundle,
    predict_ml_signal_snapshot,
)
from ai_engine.news_gate import evaluate_news_gate, is_news_blackout
from backtest.gold_sr_backtest import GoldBacktestConfig, simulate_gold_sr_strategy
from collector.mt5_bridge import compute_market_order_levels
from common.quant_formulas import (
    compute_gold_lot_sizing,
    compute_gold_pnl_usd,
    compute_rsi,
    compute_strategy_metrics,
    compute_volume_ratio,
    filter_full_trading_days,
    floor_to_step,
)
from dashboard_server import evaluate_signal_outcomes
from feature_engine.candle_patterns import detect_raw_candle_patterns, find_contextual_signals
from feature_engine.hourly_volatility import compute_hourly_volatility_stats
from feature_engine.support_resistance import extract_reference_levels, resample_ohlc
from feature_engine.trend_pullback_strategy import (
    find_h1_donchian_trail_signals,
    find_mtf_trend_pullback_signals,
)
from main import resolve_instrument_config
from risk_engine.execution_gate import GoldExecutionGate, GoldTradeJournal
from scripts.telegram_notifier import build_gold_briefing


def test_rsi_pure_uptrend_returns_100_not_50():
    """Khi giá tăng liên tục (loss == 0, gain > 0), RSI phải bằng 100.0 thay vì rơi về 50.0."""
    close = pd.Series([2000.0 + i * 2.0 for i in range(25)])
    rsi = compute_rsi(close, period=14)
    assert float(rsi.iloc[-1]) == pytest.approx(100.0)

    down = pd.Series([2100.0 - i * 2.0 for i in range(25)])
    assert float(compute_rsi(down, period=14).iloc[-1]) == pytest.approx(0.0)


def test_volume_ratio_uses_shifted_baseline():
    """Volume đột biến không được tự kéo trung bình 20 nến lên làm pha loãng vol_ratio."""
    vol = pd.Series([100.0] * 20 + [200.0])
    avg_prev, ratio = compute_volume_ratio(vol, window=20, min_periods=5)
    assert float(avg_prev.iloc[-1]) == pytest.approx(100.0)
    assert float(ratio.iloc[-1]) == pytest.approx(2.0)


def test_gold_lot_sizing_floors_down_and_rejects_overshoot():
    """Lot phải luôn làm tròn XUỐNG (floor) và từ chối (approved=False) khi min_lot vượt trần risk/leverage."""
    assert floor_to_step(0.0199, 0.01) == pytest.approx(0.01)
    assert floor_to_step(0.0375, 0.01) == pytest.approx(0.03)

    # Vốn $1000, risk 1% ($10), SL $6.5 -> raw = 0.01538 -> phải floor thành 0.01 (KHÔNG round lên 0.02!)
    res = compute_gold_lot_sizing(account_balance=1000.0, sl_distance=6.5, entry_price=3000.0, risk_pct=0.01)
    assert res["lot_size"] == pytest.approx(0.01)
    assert res["actual_risk_usd"] <= 10.0
    assert res["approved"] is True

    # Vốn $1000, risk 1% ($10), SL $18 -> raw = 0.0055 -> min_lot 0.01 rủi ro $18 (1.8%) -> PHẢI từ chối
    overshoot = compute_gold_lot_sizing(account_balance=1000.0, sl_distance=18.0, entry_price=3600.0, risk_pct=0.01)
    assert overshoot["min_lot_floored"] is True
    assert overshoot["risk_exceeded"] is True
    assert overshoot["approved"] is False

    # Vốn $200, giá $4300, max_leverage 15x -> min_lot 0.01 có đòn bẩy 21.5x -> PHẢI từ chối
    lev_exceed = compute_gold_lot_sizing(
        account_balance=200.0, sl_distance=1.5, entry_price=4300.0, risk_pct=0.05, max_leverage=15.0
    )
    assert lev_exceed["leverage_exceeded"] is True
    assert lev_exceed["approved"] is False


def test_mt5_stops_respect_bid_ask_spread():
    """Khi spread giãn ($2.0), BUY SL phải cách Bid ít nhất min_stop_distance để tránh retcode 10016."""
    lvl = compute_market_order_levels(
        side="BUY", bid=3650.0, ask=3652.0, sl_distance=2.0, rr_ratio=2.0, min_stop_distance=1.5
    )
    assert (3650.0 - lvl["sl"]) >= 1.5 - 1e-6

    sell_lvl = compute_market_order_levels(
        side="SELL", bid=3650.0, ask=3652.0, sl_distance=2.0, rr_ratio=2.0, min_stop_distance=1.5
    )
    assert (sell_lvl["sl"] - 3652.0) >= 1.5 - 1e-6


def test_shooting_star_not_labeled_bull_engulfing():
    """Nến xanh nhỏ có râu trên dài 75% (Shooting Star) không được gắn nhãn BULL_ENGULFING."""
    idx = pd.date_range("2025-02-03 00:00", periods=30, freq="15min")
    df = pd.DataFrame(
        {
            "open": [3000.0] * 30,
            "high": [3002.0] * 30,
            "low": [2998.0] * 30,
            "close": [3000.5] * 30,
        },
        index=idx,
    )
    # Nến -2 đỏ nhỏ
    df.iloc[-2] = [3000.5, 3001.0, 2999.5, 3000.0]
    # Nến -1 mở <= 3000, đóng >= 3000.5 nhưng râu trên bắn lên 3012 (Shooting Star)
    df.iloc[-1] = [2999.8, 3012.0, 2999.5, 3000.8]

    out = detect_raw_candle_patterns(df)
    assert bool(out["bear_pin"].iloc[-1]) is True
    assert bool(out["bull_engulf"].iloc[-1]) is False
    assert out["pattern_side"].iloc[-1] == "SELL"


def test_sunday_stub_ignored_for_monday_pdh_pdl():
    """Thứ Hai phải lấy PDH/PDL của Thứ Sáu đầy đủ, KHÔNG lấy phiên mở cửa 1-2 giờ tối Chủ Nhật."""
    fri_idx = pd.date_range("2025-05-02 00:00", periods=84, freq="15min")  # Thứ Sáu 21 tiếng
    sun_idx = pd.date_range("2025-05-04 22:00", periods=8, freq="15min")   # Chủ Nhật 2 tiếng stub
    mon_idx = pd.date_range("2025-05-05 00:00", periods=20, freq="15min")  # Thứ Hai 5 tiếng

    fri = pd.DataFrame({"open": 3250.0, "high": 3280.0, "low": 3220.0, "close": 3260.0}, index=fri_idx)
    sun = pd.DataFrame({"open": 3260.0, "high": 3264.0, "low": 3258.0, "close": 3262.0}, index=sun_idx)
    mon = pd.DataFrame({"open": 3262.0, "high": 3268.0, "low": 3255.0, "close": 3265.0}, index=mon_idx)
    df = pd.concat([fri, sun, mon])

    full_days = filter_full_trading_days(df, min_hours_span=6.0)
    assert pd.Timestamp("2025-05-04") not in full_days.index

    refs = extract_reference_levels(df, current_price=3265.0, intraday=True)
    ref_map = {r["source"]: r["price"] for r in refs if r["source"] != "ROUND"}
    assert ref_map["PDH"] == pytest.approx(3280.0)
    assert ref_map["PDL"] == pytest.approx(3220.0)


def test_resample_ohlc_preserves_closed_h4_from_h1():
    """Resample H1 -> H4 không được cắt mất nến H4 đã đóng do hardcode 15 phút cũ."""
    idx = pd.date_range("2025-05-01 00:00", periods=8, freq="1h")  # Đúng 2 nến H4 đầy đủ (00-03h và 04-07h)
    df = pd.DataFrame({"open": 3000.0, "high": 3010.0, "low": 2990.0, "close": 3005.0, "volume": 10.0}, index=idx)
    h4 = resample_ohlc(df, "4h", drop_incomplete=True)
    assert len(h4) == 2


def test_news_gate_fail_closed_and_malformed_event_safe():
    """Mất lịch tin phải Fail-Closed; event lỗi ngày không được crash."""
    now = datetime(2025, 6, 4, 14, 0, tzinfo=timezone.utc)
    bad_events = [{"title": "Broken", "country": "USD", "impact": "High", "time": "not-a-date"}]
    blocked, _, _ = is_news_blackout(now, bad_events)
    assert blocked is False

    dec = evaluate_news_gate(
        now=now,
        events=(),
        calendar_healthy=False,
        fail_closed_on_calendar_error=True,
        calendar_error="HTTP 429",
    )
    assert dec.allowed is False
    assert dec.degraded is True
    assert "Fail-Closed" in dec.reason

    # Rollover 21:30 UTC phải bị chặn khi bật block_rollover_utc
    rollover_dec = evaluate_news_gate(
        now=datetime(2025, 6, 4, 21, 30, tzinfo=timezone.utc),
        events=(),
        calendar_healthy=True,
        block_rollover_utc=True,
    )
    assert rollover_dec.allowed is False
    assert "Rollover" in rollover_dec.reason


def test_execution_gate_blocks_after_two_consecutive_losses_today(tmp_path):
    """Kỷ luật 2 lệnh thua liên tiếp trong ngày phải chặn lệnh thứ 3 tự động qua GoldExecutionGate."""
    journal = GoldTradeJournal(str(tmp_path / "journal.jsonl"))
    now = datetime(2025, 7, 10, 14, 0, tzinfo=timezone.utc)
    journal.append({"event_type": "TRADE_CLOSED", "timestamp_utc": now.isoformat(), "net_pnl_usd": -10.0, "r_multiple": -1.0})
    journal.append({"event_type": "TRADE_CLOSED", "timestamp_utc": now.isoformat(), "net_pnl_usd": -10.0, "r_multiple": -1.0})

    gate = GoldExecutionGate(journal=journal, max_daily_consecutive_losses=2)
    decision = gate.evaluate(
        side="BUY",
        entry_price=3300.0,
        sl_distance=5.0,
        account_balance=1000.0,
        risk_pct=0.01,
        now_utc=now,
        calendar_healthy=True,
        spread_usd=0.30,
    )
    assert decision.approved is False
    assert any("lệnh thua liên tiếp" in r for r in decision.reasons)


def test_briefing_syncs_tp_and_reward_usd():
    """Khi TP bám R1/S1, `reward_usd` và `take_profit` trong `buy_plan` phải khớp với văn bản briefing."""
    sr_map = {
        "mode": "intraday",
        "price": 3310.0,
        "atr_h1": 8.0,
        "atr_active": 4.0,
        "resistance": [{"low": 3330.0, "high": 3332.0, "mid": 3331.0, "score": 9.0, "sources": ["PDH"], "distance": 21.0}],
        "support": [{"low": 3300.0, "high": 3302.0, "mid": 3301.0, "score": 9.0, "sources": ["PDL"], "distance": -9.0}],
        "testing": [],
        "reference_levels": {},
    }
    briefing = build_gold_briefing(
        sr_map=sr_map,
        news_decision={"allowed": True, "reason": "AN TOÀN"},
        recent_trades=[],
        account_balance=1000.0,
        risk_pct=0.01,
    )
    bp = briefing["buy_plan"]
    # entry = 3302, R1 low = 3330 -> tp_dist = 28.0 -> reward = lot * 28 * 100
    assert bp["take_profit"] == pytest.approx(3330.0)
    assert bp["reward_usd"] == pytest.approx(round(bp["lot_size"] * 28.0 * 100.0, 2))
    assert f"+${bp['reward_usd']:.1f}" in briefing["text"]


def test_hourly_volatility_stats_returns_24_hours_and_peak():
    """Thống kê khung giờ biến động 24h phải tính đúng đỉnh giờ theo UTC+7."""
    idx = pd.date_range("2025-06-01 00:00", periods=240, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": 3300.0, "high": 3302.0, "low": 3298.0, "close": 3300.5}, index=idx)
    mask = df.index.hour == 13  # 13:00 UTC = 20:00 VN
    df.loc[mask, "high"] = 3325.0
    df.loc[mask, "low"] = 3290.0

    stats = compute_hourly_volatility_stats(df, tz_offset_hours=7)
    assert len(stats["hours"]) == 24
    assert stats["peak_hour"] is not None
    assert stats["peak_hour"]["hour_vn"] == 20
    assert stats["peak_hour"]["avg_range_usd"] >= 30.0


def test_main_instrument_registry_defaults_to_xauusd():
    """Đã bỏ nhánh ETH: hệ thống mặc định resolve sang XAUUSD."""
    cfg = resolve_instrument_config("XAUUSD")
    assert cfg["symbol"] == "XAUUSD"
    assert cfg["market"] == "commodity"

    fallback = resolve_instrument_config("UNKNOWN")
    assert fallback["symbol"] == "XAUUSD"


def test_evaluate_signal_outcomes_marks_timeout_at_horizon_bar_not_chart_end():
    """Lệnh quá 48 nến không chạm SL/TP phải đóng ở nến +48 với trạng thái TIMEOUT, không lấy giá nến +120."""
    idx = pd.date_range("2025-06-02 08:00", periods=130, freq="15min")
    df = pd.DataFrame({"open": 3300.0, "high": 3301.0, "low": 3299.0, "close": 3300.0}, index=idx)
    df.iloc[58, df.columns.get_loc("close")] = 3302.0  # nến +48 tính từ index 10
    df.iloc[-1, df.columns.get_loc("close")] = 3450.0  # nến cuối biểu đồ rất xa

    sig = {"time": idx[10].isoformat(), "side": "BUY", "entry_price": 3300.0, "sl_distance": 10.0}
    out = evaluate_signal_outcomes(df, [sig], account_balance=1000.0, risk_pct=0.01, max_hold_bars=48)
    assert len(out) == 1
    assert out[0]["outcome"] == "TIMEOUT"
    assert out[0]["exit_price"] == pytest.approx(3302.0)


def test_gold_sr_backtest_runs_without_overlap():
    """Backtest XAUUSD phải không chồng lệnh và trả về đầy đủ thước đo R-multiple/Drawdown."""
    idx = pd.date_range("2025-05-01 00:00", periods=320, freq="15min")
    t = np.arange(320, dtype=float)
    close = 3300.0 + 18.0 * np.sin(2.0 * np.pi * t / 36.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.5
    low = np.minimum(open_p, close) - 1.5
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    res = simulate_gold_sr_strategy(df, cfg=GoldBacktestConfig(initial_balance=1000.0, risk_pct=0.01))
    assert "metrics" in res
    # Kiểm tra bất biến không chồng lệnh: entry_time của lệnh sau phải > exit_time của lệnh trước
    trades = res["trades"]
    for prev_t, cur_t in zip(trades, trades[1:]):
        assert pd.Timestamp(cur_t["time"]) > pd.Timestamp(prev_t["exit_time"])


def test_mtf_trend_pullback_strictly_no_lookahead():
    """Thay đổi giá tương lai > t KHÔNG được làm thay đổi danh sách tín hiệu MTF Trend Pullback tại <= t."""
    idx = pd.date_range("2025-03-01 00:00", periods=96 * 12, freq="15min")
    t = np.arange(len(idx), dtype=float)
    # Xu hướng tăng kèm nhịp sóng hồi đều để kích hoạt pullback
    close = 3000.0 + 0.12 * t + 8.0 * np.sin(2.0 * np.pi * t / 28.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.2
    low = np.minimum(open_p, close) - 1.2
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    cutoff = 96 * 9  # 9 ngày
    sig_trunc = find_mtf_trend_pullback_signals(df.iloc[:cutoff], max_signals=None)

    mutated = df.copy()
    mutated.iloc[cutoff:, mutated.columns.get_loc("high")] += 500.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("low")] -= 500.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("close")] += 400.0
    sig_full = find_mtf_trend_pullback_signals(mutated, max_signals=None)

    cutoff_ts = df.index[cutoff - 1].isoformat()
    sig_before = [s for s in sig_full if s["time"] <= cutoff_ts]
    assert sig_trunc == sig_before


def test_h1_donchian_trail_strictly_no_lookahead():
    """Thay đổi giá tương lai > t KHÔNG được làm thay đổi tín hiệu H1 Donchian Trail tại <= t."""
    idx = pd.date_range("2025-03-01 00:00", periods=96 * 14, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 3000.0 + 0.10 * t + 10.0 * np.sin(2.0 * np.pi * t / 64.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.5
    low = np.minimum(open_p, close) - 1.5
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    cutoff = 96 * 10
    sig_trunc = find_h1_donchian_trail_signals(df.iloc[:cutoff], max_signals=None)

    mutated = df.copy()
    mutated.iloc[cutoff:, mutated.columns.get_loc("high")] += 600.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("close")] += 500.0
    sig_full = find_h1_donchian_trail_signals(mutated, max_signals=None)

    cutoff_ts = df.index[cutoff - 1].isoformat()
    sig_before = [s for s in sig_full if s["time"] <= cutoff_ts]
    assert sig_trunc == sig_before


def test_mtf_strategy_actively_uses_ml_volatility_filter_and_adaptive_sl():
    """Chiến lược MTF phải dùng ML Volatility (nếu truyền hoặc load bundle) để lọc choppy & mở rộng sàn SL."""
    idx = pd.date_range("2025-03-01 00:00", periods=96 * 12, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 3000.0 + 0.12 * t + 8.0 * np.sin(2.0 * np.pi * t / 28.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.2
    low = np.minimum(open_p, close) - 1.2
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    sigs_ml = find_mtf_trend_pullback_signals(df, max_signals=None, use_ml_volatility=True, min_ml_range_atr=0.80, ml_sl_multiplier=2.5)
    sigs_no_ml = find_mtf_trend_pullback_signals(df, max_signals=None, use_ml_volatility=False)
    assert len(sigs_no_ml) >= len(sigs_ml)
    for s in sigs_ml:
        assert s["ml_used"] is True
        assert s["ml_expected_range_usd"] is not None
        assert s["sl_distance"] >= round(2.5 * s["ml_expected_range_usd"], 2) - 0.02


def test_ml_signal_strictly_no_lookahead_features_and_signals():
    """Đảm bảo 34 đặc trưng H1/H4+M15 (.to_numpy()) và tín hiệu ML_SIGNAL không nhìn trước tương lai tại ranh giới nến."""
    idx = pd.date_range("2025-03-01 00:00", periods=96 * 14, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 2850.0 + 0.14 * t + 7.5 * np.sin(2.0 * np.pi * t / 32.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.4
    low = np.minimum(open_p, close) - 1.4
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    # Chọn cutoff đúng ranh giới 12:00 UTC để kiểm chứng H1 (+1h) và H4 (+4h) không align lùi sai index
    cutoff = next(i for i in range(96 * 10, 96 * 11) if idx[i].hour == 12 and idx[i].minute == 0)

    feat_trunc = build_ml_signal_features(df.iloc[:cutoff])
    mutated = df.copy()
    mutated.iloc[cutoff:, mutated.columns.get_loc("high")] += 400.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("low")] -= 400.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("close")] += 350.0
    feat_full = build_ml_signal_features(mutated)

    # Cắt từ bar 250 trở đi (sau warmup ATR/EMA) cho tới cutoff - 1 phải khớp 100% (max_diff == 0)
    a = feat_trunc.iloc[250:].dropna(subset=ML_SIGNAL_FEATURES + ["h1_atr"])
    b = feat_full.loc[a.index, ML_SIGNAL_FEATURES + ["h1_atr"]]
    max_diff = float((a[ML_SIGNAL_FEATURES + ["h1_atr"]] - b).abs().max().max())
    assert max_diff == pytest.approx(0.0, abs=1e-12)

    sig_trunc = find_ml_signal_trades(df.iloc[:cutoff], max_signals=None)
    sig_full = find_ml_signal_trades(mutated, max_signals=None)
    cutoff_ts = df.index[cutoff - 1].isoformat()
    assert sig_trunc == [s for s in sig_full if s["time"] <= cutoff_ts]


def test_ml_signal_snapshot_and_backtest_oos_edge():
    """Kiểm tra ML_SIGNAL sinh tín hiệu & PASS kiểm định IS 2024 / OOS 2025 trong Engine Backtest."""
    from backtest.gold_sr_backtest import evaluate_is_oos_backtest, load_gold_m15_utc

    df = load_gold_m15_utc()
    snap = predict_ml_signal_snapshot(df.iloc[-1200:], use_closed_bar_only=True)
    assert snap["signal_model_version"] == "GOLD_SIGNAL_ML_V1"
    assert snap["ml_signal_action"] in {"BUY", "SELL", "WAIT"}
    assert np.isfinite(snap["ml_pred_r_buy"])
    assert np.isfinite(snap["ml_pred_r_sell"])

    res = evaluate_is_oos_backtest(
        df,
        cfg=GoldBacktestConfig(
            strategy_name="ML_SIGNAL",
            initial_balance=5000.0,
            rr_ratio=3.0,
            max_hold_bars=96,
            use_ml_volatility=True,
            ml_sl_cap_h1_atr=2.0,
            breakeven_r=1.0,
            breakeven_offset_usd=0.20,
            trail_atr_mult=1.8,
            trail_activation_r=1.2,
        ),
        split_date="2025-01-01",
    )
    assert res["edge_verified"] is True
    assert res["in_sample"]["metrics"]["expectancy_r"] > 0.0
    assert res["out_of_sample"]["metrics"]["expectancy_r"] > 0.0
    assert res["out_of_sample"]["metrics"]["profit_factor"] >= 1.15
    assert res["full_2y"]["metrics"]["ci95_r"][0] > 0.0


def test_ml_signal_sl_capped_and_live_bundle_purged_before_2026():
    """Đảm bảo SL_ML bị chặn trần <= 2.0*H1_ATR và bundle Live chỉ train tới trước 2026 (< 2025-12-27)."""
    live_bundle = load_or_train_live_ml_signal_bundle()
    assert live_bundle["version"] == "GOLD_SIGNAL_ML_LIVE_V1"
    assert live_bundle["metrics"]["purge_cutoff"] == "2025-12-27"

    idx = pd.date_range("2025-03-01 00:00", periods=96 * 12, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 3000.0 + 0.12 * t + 10.0 * np.sin(2.0 * np.pi * t / 30.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.5
    low = np.minimum(open_p, close) - 1.5
    df = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    sigs = find_ml_signal_trades(df, max_signals=None, sl_cap_h1_atr=2.0, signal_bundle=live_bundle)
    for s in sigs:
        assert s["sl_distance"] <= round(max(2.0 * s["h1_atr"], 2.0), 2) + 0.02


def test_evaluate_signal_outcomes_skips_unapproved_and_supports_trailing():
    """Hàm chấm UI phải bỏ lệnh vượt trần 1% risk và áp đúng dời hòa vốn + Trailing Stop."""
    idx = pd.date_range("2025-06-02 08:00", periods=60, freq="15min")
    df = pd.DataFrame({"open": 3300.0, "high": 3301.0, "low": 3299.0, "close": 3300.0}, index=idx)
    # Tín hiệu SL $50 vượt 1% của $1,000 ($10) khi min_lot=0.01 -> phải bị skip_unapproved chặn
    big_sig = {"time": idx[20].isoformat(), "side": "BUY", "entry_price": 3300.0, "sl_distance": 50.0}
    assert evaluate_signal_outcomes(df, [big_sig], account_balance=1000.0, risk_pct=0.01, skip_unapproved=True) == []

    # Với vốn $5,000, SL $10 -> giá tăng +14$ (+1.4R) rồi quay đầu xuống dưới entry -> phải thoát BE/Trailing lãi chứ không LOSS -1R
    df.iloc[22:28, df.columns.get_loc("open")] = 3310.0
    df.iloc[22:28, df.columns.get_loc("high")] = 3314.0
    df.iloc[22:28, df.columns.get_loc("low")] = 3308.0
    df.iloc[22:28, df.columns.get_loc("close")] = 3312.0
    df.iloc[28, df.columns.get_loc("open")] = 3312.0
    df.iloc[28, df.columns.get_loc("low")] = 3290.0
    df.iloc[28, df.columns.get_loc("close")] = 3292.0
    ok_sig = {"time": idx[20].isoformat(), "side": "BUY", "entry_price": 3300.0, "sl_distance": 10.0}
    out = evaluate_signal_outcomes(
        df,
        [ok_sig],
        account_balance=5000.0,
        risk_pct=0.01,
        rr_ratio=3.0,
        max_hold_bars=30,
        breakeven_r=1.0,
        breakeven_offset_usd=0.20,
        trail_atr_mult=1.8,
        trail_activation_r=1.2,
        entry_on_next_open=True,
    )
    assert len(out) == 1
    assert out[0]["outcome"] == "WIN"
    assert out[0]["exit_price"] > 3300.0


def test_evaluate_signal_outcomes_enforces_two_consecutive_losses_halt():
    """Hàm chấm UI phải chặn tín hiệu thứ 3 trong cùng ngày sau 2 lệnh thua liên tiếp."""
    idx = pd.date_range("2025-06-03 07:00", periods=40, freq="15min")
    df = pd.DataFrame({"open": 3300.0, "high": 3301.0, "low": 3299.0, "close": 3300.0}, index=idx)
    # Hai lệnh SL liên tiếp đều chạm SL ở nến +1, lệnh thứ 3 trong cùng ngày phải bị bỏ qua
    df.iloc[5, df.columns.get_loc("low")] = 3285.0
    df.iloc[11, df.columns.get_loc("low")] = 3285.0

    sigs = [
        {"time": idx[4].isoformat(), "side": "BUY", "entry_price": 3300.0, "sl_distance": 10.0},
        {"time": idx[10].isoformat(), "side": "BUY", "entry_price": 3300.0, "sl_distance": 10.0},
        {"time": idx[16].isoformat(), "side": "BUY", "entry_price": 3300.0, "sl_distance": 10.0},
    ]
    out = evaluate_signal_outcomes(
        df,
        sigs,
        account_balance=5000.0,
        risk_pct=0.01,
        rr_ratio=3.0,
        max_hold_bars=4,
        entry_on_next_open=True,
        max_daily_consecutive_losses=2,
    )
    assert len(out) == 2
    assert all(t["outcome"] == "LOSS" for t in out)


def test_alert_forward_worker_dedup_open_trailing_close_and_ledger(tmp_path, monkeypatch):
    """Worker Forward phải chống gửi trùng Telegram, mở lệnh ảo, trailing và đóng ghi vào paper_sim.jsonl."""
    from scripts import alert_forward_worker as afw

    sent_msgs: list[str] = []
    monkeypatch.setattr(
        afw,
        "send_telegram_message",
        lambda text, **kw: (sent_msgs.append(text), {"sent": True})[1],
    )
    monkeypatch.setattr(afw, "predict_next_bar", lambda *a, **kw: {"expected_range_usd": 5.0, "volatility_regime": "BÌNH THƯỜNG"})
    monkeypatch.setattr(afw, "predict_ml_signal_snapshot", lambda *a, **kw: {"ml_signal_action": "BUY", "ml_pred_r_buy": 0.21, "ml_pred_r_sell": -0.15})

    idx = pd.date_range("2025-06-02 00:00", periods=100, freq="15min")
    df = pd.DataFrame({"open": 3300.0, "high": 3301.0, "low": 3299.0, "close": 3300.0}, index=idx)
    sig_bar_ts = df.index[-2]  # Nến đóng cuối cùng (vì -1 là nến đang chạy khi use_closed_bar_only=True)

    fake_sig = {
        "time": sig_bar_ts.isoformat(),
        "timestamp": int(sig_bar_ts.timestamp()),
        "side": "BUY",
        "sl_distance": 10.0,
        "rr_ratio": 3.0,
        "ml_pred_r_buy": 0.21,
        "ml_pred_r_sell": -0.15,
        "ml_expected_range_usd": 5.0,
    }
    monkeypatch.setattr(afw, "find_ml_signal_trades", lambda *a, **kw: [fake_sig])

    tracker = afw.ForwardPaperTracker(str(tmp_path / "paper_sim.jsonl"))

    # Nhịp 1: mở lệnh ảo và bắn đúng 1 tin Telegram
    r1 = afw.run_forward_tick(
        bars=df,
        balance=5000.0,
        tracker=tracker,
        notify_telegram=True,
        use_closed_bar_only=True,
        calendar_events=(),
        calendar_healthy=True,
    )
    assert r1["opened_now"] is not None
    assert r1["opened_now"]["side"] == "BUY"
    assert len(sent_msgs) == 1

    # Nhịp 2 trên cùng nến -> KHÔNG mở lại và KHÔNG spam Telegram lần 2
    r2 = afw.run_forward_tick(
        bars=df,
        balance=5000.0,
        tracker=tracker,
        notify_telegram=True,
        use_closed_bar_only=True,
        calendar_events=(),
        calendar_healthy=True,
    )
    assert r2["opened_now"] is None
    assert len(sent_msgs) == 1

    # Nối thêm nến chạy lên +14$ (+1.4R) rồi quay đầu xuống -> BE/Trailing chốt WIN và bắn 1 tin đóng lệnh
    ext_idx = pd.date_range(df.index[-1], periods=5, freq="15min")[1:]
    ext = pd.DataFrame(
        {
            "open": [3305.0, 3311.0, 3311.0, 3292.0],
            "high": [3314.0, 3314.0, 3312.0, 3295.0],
            "low": [3304.0, 3309.0, 3290.0, 3291.0],
            "close": [3312.0, 3311.0, 3293.0, 3293.0],
        },
        index=ext_idx,
    )
    df2 = pd.concat([df, ext])
    monkeypatch.setattr(afw, "find_ml_signal_trades", lambda *a, **kw: [])
    r3 = afw.run_forward_tick(
        bars=df2,
        balance=5000.0,
        tracker=tracker,
        notify_telegram=True,
        use_closed_bar_only=True,
        calendar_events=(),
        calendar_healthy=True,
    )
    assert r3["closed_now"] is not None
    assert r3["closed_now"]["outcome"] == "WIN"
    assert r3["closed_now"]["net_pnl_usd"] > 0.0
    assert len(sent_msgs) == 2
    assert r3["forward_summary"]["closed_metrics"]["total_trades"] == 1


def test_dashboard_http_alert_tick_auth_and_healthz(monkeypatch):
    """Kiểm tra endpoint /healthz, /api/gold/forward_summary và bảo mật token cho POST /api/gold/alert_tick."""
    import json
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import config
    import dashboard_server as ds

    monkeypatch.setattr(config, "DASHBOARD_API_TOKEN", "secret-token-123")
    monkeypatch.setattr(ds, "run_forward_tick", lambda **kw: {"ok": True, "strategy": kw.get("strategy", "ML_SIGNAL")})

    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        hz = requests.get(f"http://127.0.0.1:{port}/healthz", timeout=3)
        assert hz.status_code == 200 and hz.json()["ok"] is True

        fs = requests.get(f"http://127.0.0.1:{port}/api/gold/forward_summary?balance=5000", timeout=3)
        assert fs.status_code == 200 and "closed_metrics" in fs.json()

        unauth = requests.post(f"http://127.0.0.1:{port}/api/gold/alert_tick", json={"strategy": "ML_SIGNAL"}, timeout=3)
        assert unauth.status_code == 401

        auth = requests.post(
            f"http://127.0.0.1:{port}/api/gold/alert_tick",
            headers={"X-API-Token": "secret-token-123"},
            json={"strategy": "ML_SIGNAL"},
            timeout=3,
        )
        assert auth.status_code == 200 and auth.json()["ok"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_embedded_worker_config_default_and_dashboard_forward_panel(monkeypatch):
    """Đảm bảo worker nền mặc định TẮT, thread worker dừng sạch, và UI giữ thứ bậc h1->h2."""
    import os
    import re
    import threading
    import config
    import dashboard_server as ds

    assert config.GOLD_ENABLE_BACKGROUND_WORKER is False
    assert config.GOLD_FORWARD_INTERVAL_SECONDS >= 15

    calls: list[dict] = []
    stop_evt = threading.Event()

    def _fake_tick(**kw):
        calls.append(kw)
        stop_evt.set()
        return {"spot_price": 3650.0, "ml_snapshot": {"ml_signal_action": "HOLD"}, "opened_now": None, "closed_now": None}

    monkeypatch.setattr(ds, "run_forward_tick", _fake_tick)
    t = ds.start_embedded_forward_worker(stop_evt, interval_seconds=15, balance=5000.0, notify_telegram=False)
    t.join(timeout=3.0)
    assert len(calls) == 1
    assert calls[0]["balance"] == 5000.0
    assert calls[0]["notify_telegram"] is False

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()

    for token in (
        "forwardSummaryLine",
        "forwardTradesBody",
        "runForwardTickBtn",
        "renderForwardSummary",
        "/api/gold/alert_tick",
        "dailyConsecLossTxt",
    ):
        assert token in html
    for removed in ("mt5OrderTypeSelect", "mt5PendingPriceInput", "mt5BuyBtn", "mt5SyncTrailBtn"):
        assert removed not in html
    # Thứ bậc tiêu đề chuẩn: có h1, h2 và không nhảy cóc xuống h3..h6
    assert "<h1>" in html and "<h2>" in html
    assert re.search(r"<h[3-6]\b", html, flags=re.IGNORECASE) is None


def test_front_run_tp_with_sr_and_sideway_adx_no_lookahead():
    """Kiểm tra Front-run TP trước vùng S/R đối diện, tính ADX [0,100], và Sideway S/R không lookahead."""
    from common.quant_formulas import compute_adx
    from feature_engine.candle_patterns import find_sideway_range_sr_trades
    from feature_engine.support_resistance import apply_front_run_tp_with_sr

    sr_map = {
        "atr_active": 4.0,
        "resistance": [{"mid": 3670.0, "low": 3668.0, "high": 3672.0, "sources": ["PDH"], "score": 6.0}],
        "support": [{"mid": 3630.0, "low": 3628.0, "high": 3632.0, "sources": ["PDL"], "score": 6.0}],
        "testing": [],
    }
    # Entry BUY 3650, SL 10, nominal TP 3680 (3R) -> bị vùng kháng cự 3668 kéo về 3667.0 (1.7R >= 1.5R)
    fr_buy = apply_front_run_tp_with_sr("BUY", entry_price=3650.0, sl_distance=10.0, rr_ratio=3.0, sr_map=sr_map, min_rr_ratio=1.5)
    assert fr_buy["front_run_applied"] is True
    assert fr_buy["take_profit"] == 3667.0
    assert fr_buy["effective_rr"] == 1.7

    # Nếu kháng cự quá sát (3660, khoảng trống 1R < 1.5R) -> giữ nominal TP và bật cảnh báo
    sr_tight = {"atr_active": 4.0, "resistance": [{"mid": 3660.0, "low": 3659.0, "high": 3661.0}], "support": [], "testing": []}
    fr_tight = apply_front_run_tp_with_sr("BUY", entry_price=3650.0, sl_distance=10.0, rr_ratio=3.0, sr_map=sr_tight, min_rr_ratio=1.5)
    assert fr_tight["front_run_applied"] is False
    assert fr_tight["near_sr_tight_warning"] is True

    # ADX nằm trong [0, 100] & Sideway S/R bất biến khi cắt dữ liệu tương lai
    idx = pd.date_range("2025-05-01 00:00", periods=400, freq="15min")
    base = 3300.0 + np.sin(np.linspace(0, 24, len(idx))) * 8.0
    df = pd.DataFrame(
        {"open": base, "high": base + 2.5, "low": base - 2.5, "close": base + 0.5, "volume": 100.0},
        index=idx,
    )
    adx = compute_adx(df, period=14)
    assert (adx >= 0.0).all() and (adx <= 100.0).all()

    cut_ts = idx[320]
    sigs_full = [s for s in find_sideway_range_sr_trades(df, max_signals=None) if pd.Timestamp(s["time"]) <= cut_ts]
    sigs_cut = find_sideway_range_sr_trades(df.loc[:cut_ts], max_signals=None)
    assert [s["time"] for s in sigs_full] == [s["time"] for s in sigs_cut]


def test_mt5_pending_order_gate_and_trailing_sync_endpoint(monkeypatch, tmp_path):
    """Kiểm tra POST /api/gold/mt5_order (LIMIT) và POST /api/gold/mt5_sync_trailing qua Gate & token."""
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import config
    import dashboard_server as ds

    monkeypatch.setattr(config, "DASHBOARD_API_TOKEN", "tok-999")
    monkeypatch.setattr(config, "GOLD_JOURNAL_PATH", str(tmp_path / "gold_trades.jsonl"))
    monkeypatch.setattr(config, "GOLD_TRADING_ENABLED", False)

    # Kill Switch tắt -> mt5_sync_trailing phải từ chối
    denied = ds.execute_guarded_mt5_trailing_sync({})
    assert denied["ok"] is False and denied["blocked_by_gate"] is True

    # Bật Kill Switch + mock gate inputs để kiểm tra truyền LIMIT order_type và entry_price
    monkeypatch.setattr(config, "GOLD_TRADING_ENABLED", True)
    monkeypatch.setattr(ds, "get_cached_calendar_status", lambda: ([], True, None))
    monkeypatch.setattr(ds, "fetch_mt5_tick", lambda sym="XAUUSD": {"connected": True, "bid": 3649.8, "ask": 3650.2, "spread_usd": 0.4, "account_balance": 5000.0})
    monkeypatch.setattr(ds, "fetch_live_gold_m15", lambda **kw: (_sample_df(), "Mock"))
    # Đảm bảo khung giờ test không vướng Rollover UTC 21-22
    from datetime import datetime, timezone
    class _FixedDt(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(ds, "datetime", _FixedDt)

    sent_calls: list[dict] = []
    monkeypatch.setattr(ds, "send_mt5_demo_order", lambda **kw: (sent_calls.append(kw), {"executed": True, "order_id": 777, "order_type": f"{kw['side']}_{kw['order_type']}", "is_pending": True, "volume": kw["lot"], "price": kw["entry_price"], "sl": 3630.0, "tp": 3670.0})[1])
    monkeypatch.setattr(ds, "sync_mt5_demo_positions_trailing", lambda **kw: {"ok": True, "checked": 1, "modified": 1, "symbol": "XAUUSD", "details": [{"ticket": 101, "side": "BUY", "modified": True, "new_sl": 3655.0, "r_now": 1.3, "reason": "BE"}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        # Lệnh LIMIT thiếu giá đặt -> chặn ngay
        bad_lim = requests.post(
            f"http://127.0.0.1:{port}/api/gold/mt5_order",
            headers={"X-API-Token": "tok-999"},
            json={"side": "BUY", "order_type": "LIMIT", "confirmed": True},
            timeout=5,
        ).json()
        assert bad_lim["executed"] is False and bad_lim["blocked_by_gate"] is True

        ok_lim = requests.post(
            f"http://127.0.0.1:{port}/api/gold/mt5_order",
            headers={"X-API-Token": "tok-999"},
            json={"side": "BUY", "order_type": "LIMIT", "entry_price": 3640.0, "sl_distance": 10.0, "rr_ratio": 3.0, "confirmed": True},
            timeout=5,
        ).json()
        assert ok_lim["executed"] is True and ok_lim["is_pending"] is True
        assert sent_calls[0]["order_type"] == "LIMIT" and sent_calls[0]["entry_price"] == 3640.0

        # Kiểm tra auth cho mt5_sync_trailing
        unauth = requests.post(f"http://127.0.0.1:{port}/api/gold/mt5_sync_trailing", json={}, timeout=5)
        assert unauth.status_code == 401
        sync_ok = requests.post(
            f"http://127.0.0.1:{port}/api/gold/mt5_sync_trailing",
            headers={"X-API-Token": "tok-999"},
            json={"h1_atr": 10.0},
            timeout=5,
        ).json()
        assert sync_ok["ok"] is True and sync_ok["modified"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_telegram_blocked_heartbeat_and_recent_events(tmp_path, monkeypatch):
    """Kiểm tra mask token khi HTTP lỗi, gửi Telegram SIGNAL_BLOCKED + HEARTBEAT và summary.recent_events."""
    from scripts import alert_forward_worker as afw
    from scripts import telegram_notifier as tn

    monkeypatch.setattr(tn.config, "TELEGRAM_BOT_TOKEN", "999999:SUPER_SECRET_BOT_KEY")
    monkeypatch.setattr(tn.config, "TELEGRAM_CHAT_ID", "123456")
    assert tn.is_telegram_configured() is True

    class _BadResp:
        ok = False
        status_code = 400
        text = "Bad Request: chat not found"

        def json(self):
            return {"ok": False, "description": "Bad Request: chat not found"}

    monkeypatch.setattr(tn.requests, "post", lambda *a, **kw: _BadResp())
    err_res = tn.send_telegram_message("hello")
    assert err_res["sent"] is False
    assert "SUPER_SECRET_BOT_KEY" not in err_res["reason"]

    sent_msgs: list[str] = []
    monkeypatch.setattr(afw, "send_telegram_message", lambda text, **kw: (sent_msgs.append(text), {"sent": True})[1])
    monkeypatch.setattr(afw, "predict_next_bar", lambda *a, **kw: {"expected_range_usd": 5.0, "volatility_regime": "BÌNH THƯỜNG"})
    monkeypatch.setattr(afw, "predict_ml_signal_snapshot", lambda *a, **kw: {"ml_signal_action": "WAIT", "ml_pred_r_buy": 0.01, "ml_pred_r_sell": -0.02})

    idx = pd.date_range("2025-06-05 08:00", periods=100, freq="15min")
    df = pd.DataFrame({"open": 3300.0, "high": 3301.0, "low": 3299.0, "close": 3300.0}, index=idx)
    sig_bar_ts = df.index[-2]
    fake_sig = {
        "time": sig_bar_ts.isoformat(),
        "timestamp": int(sig_bar_ts.timestamp()),
        "side": "BUY",
        "sl_distance": 10.0,
        "rr_ratio": 3.0,
    }
    monkeypatch.setattr(afw, "find_ml_signal_trades", lambda *a, **kw: [fake_sig])

    tracker = afw.ForwardPaperTracker(str(tmp_path / "paper_sim.jsonl"))

    # Nhịp 1: lịch kinh tế lỗi -> Gate chặn -> ghi SIGNAL_BLOCKED và gửi 1 tin cảnh báo bị chặn
    r_blk = afw.run_forward_tick(
        bars=df,
        balance=5000.0,
        tracker=tracker,
        notify_telegram=True,
        notify_blocked=True,
        use_closed_bar_only=True,
        calendar_events=(),
        calendar_healthy=False,
    )
    assert r_blk["blocked_now"] is not None
    assert len(sent_msgs) == 1
    assert "BỊ CHẶN" in sent_msgs[0]

    # Nhịp 2 không có tín hiệu mới + bật notify_heartbeat(0) -> gửi 1 HEARTBEAT
    monkeypatch.setattr(afw, "find_ml_signal_trades", lambda *a, **kw: [])
    r_hb1 = afw.run_forward_tick(
        bars=df,
        balance=5000.0,
        tracker=tracker,
        notify_telegram=True,
        notify_heartbeat=True,
        heartbeat_minutes=0,
        use_closed_bar_only=True,
        calendar_events=(),
        calendar_healthy=True,
    )
    assert r_hb1["heartbeat_now"] is not None
    assert len(sent_msgs) == 2
    assert "HEARTBEAT" in sent_msgs[1]

    # Nhịp 3 với heartbeat_minutes=60 -> KHÔNG gửi trùng HEARTBEAT ngay lập tức
    r_hb2 = afw.run_forward_tick(
        bars=df,
        balance=5000.0,
        tracker=tracker,
        notify_telegram=True,
        notify_heartbeat=True,
        heartbeat_minutes=60,
        use_closed_bar_only=True,
        calendar_events=(),
        calendar_healthy=True,
    )
    assert r_hb2["heartbeat_now"] is None
    assert len(sent_msgs) == 2

    ev_types = [ev.get("event_type") for ev in tracker.summary()["recent_events"]]
    assert "SIGNAL_BLOCKED" in ev_types and "HEARTBEAT" in ev_types


def test_chart_indicators_causal_and_telegram_test_endpoint(monkeypatch):
    """Kiểm tra compute_chart_indicators (causal + BB/RSI/ADX chuẩn), /api/status và POST /api/gold/telegram/test."""
    import os
    import re
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import config
    import dashboard_server as ds

    idx = pd.date_range("2025-05-01 00:00", periods=260, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 3300.0 + 0.08 * t + 6.0 * np.sin(2.0 * np.pi * t / 24.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    df = pd.DataFrame(
        {
            "open": open_p,
            "high": np.maximum(open_p, close) + 2.0,
            "low": np.minimum(open_p, close) - 2.0,
            "close": close,
            "volume": 120.0,
        },
        index=idx,
    )
    ind_full = ds.compute_chart_indicators(df, df.iloc[-80:])
    assert set(("ema20", "ema50", "ema200", "bb_upper", "bb_mid", "bb_lower", "rsi14", "atr14", "adx14")).issubset(ind_full.keys())
    assert len(ind_full["ema20"]) == 80
    assert len(ind_full["rsi14"]) == 80
    for u, m, l in zip(ind_full["bb_upper"], ind_full["bb_mid"], ind_full["bb_lower"]):
        assert u["value"] >= m["value"] >= l["value"]
    for p in ind_full["rsi14"]:
        assert 0.0 <= p["value"] <= 100.0
    for p in ind_full["adx14"]:
        assert 0.0 <= p["value"] <= 100.0

    # Kiểm tra causal: cắt bỏ 20 nến tương lai thì các giá trị trước điểm cắt giữ nguyên
    cut_df = df.iloc[:-20]
    ind_cut = ds.compute_chart_indicators(cut_df, cut_df.iloc[-40:])
    shared_ts = {p["time"]: p["value"] for p in ind_full["ema20"]}
    for p in ind_cut["ema20"]:
        assert p["value"] == shared_ts[p["time"]]

    monkeypatch.setattr(config, "DASHBOARD_API_TOKEN", "tok-notify-1")
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "123456:SECRET_TEST_TOK")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "777888")
    monkeypatch.setattr(ds, "fetch_live_gold_m15", lambda **kw: (df, "MockFeed"))
    monkeypatch.setattr(ds, "get_cached_calendar_status", lambda: ([], True, None))

    sent_texts: list[str] = []
    monkeypatch.setattr(ds, "send_telegram_message", lambda text, **kw: (sent_texts.append(text), {"sent": True})[1])

    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        st_resp = requests.get(f"http://127.0.0.1:{port}/api/status", timeout=5)
        assert st_resp.status_code == 200
        assert st_resp.json()["telegram_configured"] is True
        assert "SECRET_TEST_TOK" not in st_resp.text

        ch = requests.get(f"http://127.0.0.1:{port}/api/gold/chart?tf=M15&bars=80&source=TV_FX_IDC", timeout=8).json()
        assert "indicators" in ch and len(ch["indicators"]["ema20"]) == len(ch["candles"])

        unauth = requests.post(f"http://127.0.0.1:{port}/api/gold/telegram/test", json={}, timeout=5)
        assert unauth.status_code == 401

        ok = requests.post(
            f"http://127.0.0.1:{port}/api/gold/telegram/test",
            headers={"X-API-Token": "tok-notify-1"},
            json={"source": "TV_FX_IDC"},
            timeout=8,
        ).json()
        assert ok["sent"] is True
        assert len(sent_texts) == 1 and "TEST CẢNH BÁO" in sent_texts[0]
    finally:
        server.shutdown()
        server.server_close()

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    for token in (
        "notifyBellBtn",
        "telegramCfgBadge",
        "testTelegramBtn",
        "testWebNotifyBtn",
        "/api/gold/telegram/test",
        "playAlertChime",
        "fastPollLiveBar",
        "/api/gold/live_bar",
    ):
        assert token in html
    for removed in (
        "indEmaChk",
        "indBbChk",
        "indRsiChk",
        "rsiChartContainer",
        "customIndicatorCode",
        "toggleCustomStudioBtn",
        "runCustomIndBtn",
        "exportPineBtn",
        "buildPineScriptV5",
    ):
        assert removed not in html
    assert "<h1>" in html and "<h2>" in html
    assert re.search(r"<h[3-6]\b", html, flags=re.IGNORECASE) is None


def test_tv_stream_du_parsing_and_live_bar_endpoint(monkeypatch):
    """Kiểm tra giải mã frame du/heartbeat TradingView và route GET /api/gold/live_bar."""
    import json
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import dashboard_server as ds
    from collector import gold_realtime_feed as grf

    stream = grf._TradingViewStream("FX_IDC:XAUUSD")
    ws_sent: list[str] = []

    class _FakeWs:
        def send(self, txt):
            ws_sent.append(txt)

    du_msg = json.dumps({
        "m": "du",
        "p": ["cs_test", {"sds_1": {"s": [{"i": 1, "v": [1766400000, 3570.0, 3575.5, 3569.2, 3574.85, 42.0]}]}}],
    })
    raw_pkt = f"~m~4~m~~h~1~m~{len(du_msg)}~m~{du_msg}"
    stream._apply_tv_raw(_FakeWs(), raw_pkt)
    assert ws_sent == ["~m~4~m~~h~1"]
    assert stream._latest_bar == {
        "time": 1766400000,
        "open": 3570.0,
        "high": 3575.5,
        "low": 3569.2,
        "close": 3574.85,
        "volume": 42.0,
    }

    monkeypatch.setattr(
        ds,
        "fetch_live_tick_bar",
        lambda source="TV_FX_IDC", timeframe="M15": {
            "ok": True,
            "is_live": True,
            "source": source,
            "timeframe": timeframe,
            "bar": {"time": 1766400000, "open": 3570.0, "high": 3575.5, "low": 3569.2, "close": 3575.42, "volume": 45.0},
            "spot_price": 3575.42,
        },
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        csv_res = requests.get(f"http://127.0.0.1:{port}/api/gold/live_bar?source=CSV", timeout=5).json()
        assert csv_res["ok"] is True and csv_res["skipped"] is True

        live_res = requests.get(f"http://127.0.0.1:{port}/api/gold/live_bar?source=TV_FX_IDC", timeout=5).json()
        assert live_res["ok"] is True and live_res["spot_price"] == 3575.42
    finally:
        server.shutdown()
        server.server_close()


def test_continuous_buy_sell_signal_display_sequence():
    """Kiểm thử chuỗi 20 tín hiệu BUY/SELL xen kẽ liên tục cho chức năng hiển thị tín hiệu và UI Test Loop."""
    import os
    import re

    idx = pd.date_range("2025-07-01 00:00", periods=180, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 3400.0 + 14.0 * np.sin(2.0 * np.pi * t / 12.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    df = pd.DataFrame(
        {
            "open": open_p,
            "high": np.maximum(open_p, close) + 5.0,
            "low": np.minimum(open_p, close) - 5.0,
            "close": close,
            "volume": 150.0,
        },
        index=idx,
    )

    sigs = [
        {
            "time": idx[10 + i * 7].isoformat(),
            "timestamp": int(idx[10 + i * 7].timestamp()),
            "side": "BUY" if i % 2 == 0 else "SELL",
            "pattern": f"TEST_CONT_{i + 1}",
            "entry_price": float(df["close"].iloc[10 + i * 7]),
            "sl_distance": 6.0,
        }
        for i in range(20)
    ]
    out = evaluate_signal_outcomes(
        df,
        sigs,
        account_balance=5000.0,
        risk_pct=0.01,
        rr_ratio=3.0,
        max_hold_bars=4,
        entry_on_next_open=True,
        skip_unapproved=False,
        max_daily_consecutive_losses=0,
    )
    assert len(out) == 20
    sides = [tr["side"] for tr in out]
    assert sides == ["BUY" if i % 2 == 0 else "SELL" for i in range(20)]
    for tr in out:
        assert tr["lot_size"] > 0 and tr["timestamp"] > 0
        if tr["side"] == "BUY":
            assert tr["stop_loss"] < tr["entry_price"] < tr["take_profit"]
        else:
            assert tr["take_profit"] < tr["entry_price"] < tr["stop_loss"]

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    for token in (
        "renderTradesTable",
        "parseUtcMs",
        "sortNewestFirst",
        "tradesTimeSortHdr",
        "forwardTimeSortHdr",
        "layoutModulesBtn",
        "srCustomizeBtn",
        "srDrawOnChartChk",
        "srDepthSelect",
        "srHideWeakRoundChk",
        "addCustomSrBtn",
        "renderSrTable",
        "applyUiModulePrefs",
    ):
        assert token in html
    for removed in ("testSignalLoopBtn", "stepTestSignalLoop", "stopTestSignalLoop", "ops-hourly", "tv.js"):
        assert removed not in html
    assert re.search(r"<h[3-6]\b", html, flags=re.IGNORECASE) is None


def test_tv_qsd_realtime_sse_stream_and_no_split_view(monkeypatch):
    """Kiểm tra qsd sub-second update, chuyển nến H4 khớp TradingView, SSE /api/gold/stream và đã bỏ Song Song."""
    import json
    import os
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import dashboard_server as ds
    from collector import gold_realtime_feed as grf

    stream = grf._TradingViewStream("FX_IDC:XAUUSD", tv_resolution="240")

    class _FakeWs:
        def send(self, txt):
            pass

    # Nến H4 FX_IDC mở lúc 18:00 VN (1797937200)
    tu_msg = json.dumps({
        "m": "timescale_update",
        "p": ["cs_h4", {"sds_1": {"s": [{"i": 1, "v": [1797937200, 3580.0, 3581.5, 3579.0, 3580.5, 100.0]}]}}],
    })
    stream._apply_tv_raw(_FakeWs(), f"~m~{len(tu_msg)}~m~{tu_msg}")
    seq0 = stream._seq

    # Tick qsd mới cập nhật tức thời trong cùng nến H4
    qsd_same = json.dumps({
        "m": "qsd",
        "p": ["qs_h4", {"n": "FX_IDC:XAUUSD", "s": "ok", "v": {"lp": 3583.25, "lp_time": 1797937245, "bid": 3583.2, "ask": 3583.4}}],
    })
    stream._apply_tv_raw(_FakeWs(), f"~m~{len(qsd_same)}~m~{qsd_same}")
    assert stream._seq > seq0
    assert stream._latest_bar["time"] == 1797937200
    assert stream._latest_bar["close"] == 3583.25
    assert stream._latest_bar["high"] == 3583.25
    assert stream._server_ts == 1797937245.0

    # Tick qsd bước sang nến H4 tiếp theo (22:00 VN = 1797951600)
    qsd_roll = json.dumps({
        "m": "qsd",
        "p": ["qs_h4", {"n": "FX_IDC:XAUUSD", "s": "ok", "v": {"lp": 3584.1, "lp_time": 1797951605}}],
    })
    stream._apply_tv_raw(_FakeWs(), f"~m~{len(qsd_roll)}~m~{qsd_roll}")
    assert stream._latest_bar["time"] == 1797951600
    assert stream._latest_bar["open"] == 3584.1 and stream._latest_bar["close"] == 3584.1

    class _MockStream:
        def wait_for_update(self, last_seq, timeout=8.0):
            return (
                {"time": 1797951600, "open": 3584.1, "high": 3584.9, "low": 3583.8, "close": 3584.6, "volume": 12.0},
                1797951606.0,
                99,
                1797951606.0,
            )

    monkeypatch.setattr(ds, "_get_tv_stream", lambda sym, tv_resolution="15": _MockStream())
    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        resp = requests.get(f"http://127.0.0.1:{port}/api/gold/stream?source=TV_FX_IDC&tf=H4&once=1", timeout=5)
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        assert "event: tick" in resp.text
        data_line = [ln for ln in resp.text.splitlines() if ln.startswith("data: ")][0]
        payload = json.loads(data_line[6:])
        assert payload["bar_duration_sec"] == 14400
        assert payload["spot_price"] == 3584.6
        assert payload["server_time"] == 1797951606.0
    finally:
        server.shutdown()
        server.server_close()

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    for forbidden in ("Song Song", 'data-view="split"', "split-view"):
        assert forbidden not in html
    for required in ("/api/gold/stream", "connectLiveStream", "applyLiveBarUpdate", "barCountdownBadge", "#089981", "#F23645"):
        assert required in html


def test_ml_explainability_retrain_and_right_rail_ui(monkeypatch, tmp_path):
    """Kiểm tra giải thích 34 đặc trưng ML, tự học Walk-Forward chống học vẹt, API /api/gold/ml_retrain và UI bỏ Bản tin."""
    import json
    import os
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import config
    import dashboard_server as ds
    from ai_engine.ml_signal_strategy import (
        compute_ml_forward_stats,
        get_ml_learning_history,
        load_or_train_live_ml_signal_bundle,
        predict_ml_signal_snapshot,
        retrain_live_ml_signal_bundle,
    )

    idx = pd.date_range("2025-10-01 00:00", periods=320, freq="15min")
    t = np.arange(len(idx), dtype=float)
    close = 3450.0 + 0.08 * t + 8.0 * np.sin(2.0 * np.pi * t / 24.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    live_df = pd.DataFrame(
        {
            "open": open_p,
            "high": np.maximum(open_p, close) + 2.5,
            "low": np.minimum(open_p, close) - 2.5,
            "close": close,
            "volume": 120.0,
        },
        index=idx,
    )

    bundle = load_or_train_live_ml_signal_bundle()
    snap = predict_ml_signal_snapshot(live_df, use_closed_bar_only=True, signal_bundle=bundle)
    assert len(snap["ml_top_drivers"]) == 6
    assert all("label" in d and "buy_impact_r" in d and "sell_impact_r" in d for d in snap["ml_top_drivers"])
    assert "decision_reason" in snap["ml_checklist"] and snap["ml_checklist"]["decision_reason"]

    # Tạo bản CSV mẫu tạm & chạy retrain Walk-Forward vào tmp_path (không đè file thật)
    csv_idx = pd.date_range("2025-07-01 00:00", periods=2200, freq="15min")
    tc = np.arange(len(csv_idx), dtype=float)
    c_csv = 3350.0 + 0.05 * tc + 12.0 * np.sin(2.0 * np.pi * tc / 32.0)
    o_csv = np.roll(c_csv, 1)
    o_csv[0] = c_csv[0]
    raw_csv = pd.DataFrame(
        {
            "open_time": (csv_idx - pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"),
            "open": o_csv,
            "high": np.maximum(o_csv, c_csv) + 3.0,
            "low": np.minimum(o_csv, c_csv) - 3.0,
            "close": c_csv,
            "volume": 100.0,
        }
    )
    csv_file = tmp_path / "sample_gold.csv"
    raw_csv.to_csv(csv_file, index=False)
    model_out = tmp_path / "live_ml.joblib"
    log_out = tmp_path / "ml_learn.jsonl"
    res = retrain_live_ml_signal_bundle(
        live_frame=live_df,
        csv_path=str(csv_file),
        save_path=str(model_out),
        log_path=str(log_out),
        source_label="TEST_TV",
    )
    assert res["ok"] is True
    assert res["metrics"]["live_bars_merged"] == len(live_df) - 1
    hist = get_ml_learning_history(log_path=str(log_out), limit=5)
    assert len(hist) == 1 and hist[0]["source"] == "TEST_TV"

    ledger_out = tmp_path / "paper_sim.jsonl"
    ledger_out.write_text(
        json.dumps({"event_type": "FORWARD_CLOSE", "strategy": "ML_SIGNAL", "net_pnl_usd": 45.0, "r_multiple": 1.2}) + "\n"
        + json.dumps({"event_type": "FORWARD_CLOSE", "strategy": "ML_SIGNAL", "net_pnl_usd": -25.0, "r_multiple": -0.8}) + "\n",
        encoding="utf-8",
    )
    fwd = compute_ml_forward_stats(ledger_path=str(ledger_out))
    assert fwd["total"] == 2 and fwd["wins"] == 1 and fwd["losses"] == 1 and fwd["net_pnl_usd"] == 20.0

    monkeypatch.setattr(config, "DASHBOARD_API_TOKEN", "ml-tok-9")
    monkeypatch.setattr(ds, "fetch_live_gold_m15", lambda source="TV_FX_IDC", limit=1200: (live_df, "Mock TV"))
    monkeypatch.setattr(
        ds,
        "retrain_live_ml_signal_bundle",
        lambda live_frame=None, source_label="": {
            "ok": True,
            "approved": True,
            "saved": True,
            "reason": "Mock retrain passed",
            "log_entry": {"trained_at": "2026-12-22T14:00:00Z", "approved": True},
            "metrics": {"train_rows": 5000, "oos_buy_corr": 0.12, "oos_sell_corr": 0.09},
        },
    )
    monkeypatch.setattr(ds, "get_ml_learning_history", lambda limit=8: [{"trained_at": "2026-12-22T14:00:00Z", "approved": True}])
    monkeypatch.setattr(ds, "compute_ml_forward_stats", lambda: {"total": 2, "wins": 1, "losses": 1, "win_rate": 50.0, "net_r": 0.4})

    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        st = requests.get(f"http://127.0.0.1:{port}/api/gold/ml_status", timeout=5).json()
        assert st["ok"] is True and st["ml_forward_stats"]["total"] == 2

        unauth = requests.post(f"http://127.0.0.1:{port}/api/gold/ml_retrain", json={"source": "TV_FX_IDC"}, timeout=5)
        assert unauth.status_code == 401

        auth_res = requests.post(
            f"http://127.0.0.1:{port}/api/gold/ml_retrain",
            headers={"X-API-Token": "ml-tok-9"},
            json={"source": "TV_FX_IDC"},
            timeout=5,
        ).json()
        assert auth_res["ok"] is True and auth_res["approved"] is True
    finally:
        server.shutdown()
        server.server_close()

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    for forbidden in ("briefingPanelCard", "briefingBox", "copyBriefingBtn", "Bản Tin Quant"):
        assert forbidden not in html
    for required in ("mlAnalysisPanelCard", "retrainMlBtn", "mlDriversBody", "mlDecisionBanner", "/api/gold/ml_retrain", "renderMlAnalysisPanel"):
        assert required in html


def test_telegram_web_config_auto_chat_id_and_notify_feedback(monkeypatch, tmp_path):
    """Kiểm tra lưu .env Telegram không lộ token, tự dò chat_id, gợi ý lỗi chat not found và API /api/gold/telegram/config."""
    import os
    import threading
    from http.server import ThreadingHTTPServer
    import requests
    import config
    import dashboard_server as ds
    from scripts import telegram_notifier as tn

    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", "")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.setattr(tn, "resolve_chat_id_from_bot_token", lambda tok: "99887766")

    env_file = tmp_path / ".env"
    saved = tn.save_telegram_credentials_to_env("123456:TESTTOKEN5678", "", env_path=str(env_file))
    assert saved["saved"] is True
    assert saved["chat_id"] == "99887766"
    assert saved["token_masked"] == "***5678"
    assert "123456:TESTTOKEN5678" not in repr(saved)
    assert "TELEGRAM_CHAT_ID=99887766" in env_file.read_text(encoding="utf-8")

    class _BadChatResp:
        ok = False
        status_code = 400
        text = '{"description":"Bad Request: chat not found"}'

        def json(self):
            return {"ok": False, "description": "Bad Request: chat not found"}

    with monkeypatch.context() as mp:
        mp.setattr(tn.requests, "post", lambda *a, **kw: _BadChatResp())
        fail_res = tn.send_telegram_message("hello", bot_token="123:ABC", chat_id="999")
    assert fail_res["sent"] is False
    assert "/start" in fail_res["reason"]

    monkeypatch.setattr(config, "DASHBOARD_API_TOKEN", "tg-cfg-tok")
    monkeypatch.setattr(
        ds,
        "save_telegram_credentials_to_env",
        lambda bot_token, chat_id: {
            "saved": True,
            "telegram_configured": True,
            "chat_id": "99887766",
            "token_masked": "***5678",
        },
    )
    monkeypatch.setattr(ds, "send_telegram_message", lambda text: {"sent": True})

    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        unauth = requests.post(
            f"http://127.0.0.1:{port}/api/gold/telegram/config",
            json={"bot_token": "x", "chat_id": "1"},
            timeout=5,
        )
        assert unauth.status_code == 401

        auth_res = requests.post(
            f"http://127.0.0.1:{port}/api/gold/telegram/config",
            headers={"X-API-Token": "tg-cfg-tok"},
            json={"bot_token": "123456:TESTTOKEN5678", "chat_id": ""},
            timeout=5,
        ).json()
        assert auth_res["ok"] is True and auth_res["test_sent"] is True and auth_res["token_masked"] == "***5678"
    finally:
        server.shutdown()
        server.server_close()

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    for required in ("tgSetupBox", "tgBotTokenInput", "tgChatIdInput", "saveTgConfigBtn", "notifyTgStatus", "/api/gold/telegram/config"):
        assert required in html


def test_continuous_ml_learning_archive_feedback_and_api(monkeypatch, tmp_path):
    """Kiểm tra kho lưu nến Live, phản hồi Forward PAPER_CLOSED, scheduler chống lặp & API /api/gold/ml_auto_config."""
    import json
    import os
    import threading
    from http.server import ThreadingHTTPServer
    import numpy as np
    import pandas as pd
    import requests
    import config
    import dashboard_server as ds
    from ai_engine.ml_signal_strategy import (
        append_live_bars_archive,
        compute_ml_forward_stats,
        get_ml_auto_learn_state,
        get_ml_learning_history,
        load_live_bars_archive,
        maybe_run_continuous_ml_learning,
        save_ml_auto_learn_config,
    )

    archive_csv = tmp_path / "live_m15_history.csv"
    live_idx = pd.date_range("2026-01-05 00:00:00", periods=460, freq="15min", tz="UTC")
    tl = np.arange(len(live_idx), dtype=float)
    cl = 3550.0 + 0.04 * tl + 10.0 * np.cos(2.0 * np.pi * tl / 28.0)
    ol = np.roll(cl, 1)
    ol[0] = cl[0]
    live_df = pd.DataFrame(
        {
            "open": ol,
            "high": np.maximum(ol, cl) + 2.8,
            "low": np.minimum(ol, cl) - 2.8,
            "close": cl,
            "volume": 120.0,
        },
        index=live_idx,
    )

    arch1 = append_live_bars_archive(live_df, archive_path=str(archive_csv))
    assert arch1["total_bars"] == len(live_df) - 1
    assert arch1["added_bars"] == len(live_df) - 1
    # Ghi trùng lại cùng live_df -> added_bars == 0
    arch2 = append_live_bars_archive(live_df, archive_path=str(archive_csv))
    assert arch2["added_bars"] == 0 and arch2["total_bars"] == len(live_df) - 1
    loaded_arch = load_live_bars_archive(str(archive_csv))
    assert len(loaded_arch) == len(live_df) - 1

    csv_idx = pd.date_range("2025-10-01 00:00:00", periods=4500, freq="15min", tz="UTC")
    tc = np.arange(len(csv_idx), dtype=float)
    c_csv = 3380.0 + 0.05 * tc + 12.0 * np.sin(2.0 * np.pi * tc / 32.0)
    o_csv = np.roll(c_csv, 1)
    o_csv[0] = c_csv[0]
    csv_file = tmp_path / "base_gold.csv"
    pd.DataFrame(
        {
            "open_time": (csv_idx - pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M:%S"),
            "open": o_csv,
            "high": np.maximum(o_csv, c_csv) + 3.0,
            "low": np.minimum(o_csv, c_csv) - 3.0,
            "close": c_csv,
            "volume": 100.0,
        }
    ).to_csv(csv_file, index=False)

    # Tạo 1 lệnh PAPER_CLOSED thật khớp đúng giờ phiên 08:00..17:00 UTC trong tập train (< cutoff)
    train_sample_ts = next(ts for ts in csv_idx[1500:3500] if ts.hour in range(8, 17))
    ledger_path = tmp_path / "paper_sim.jsonl"
    ledger_path.write_text(
        json.dumps(
            {
                "event_type": "PAPER_CLOSED",
                "strategy": "ML_SIGNAL",
                "side": "BUY",
                "signal_time": train_sample_ts.isoformat(),
                "net_pnl_usd": 62.5,
                "r_multiple": 1.85,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    fwd = compute_ml_forward_stats(ledger_path=str(ledger_path))
    assert fwd["total"] == 1 and fwd["wins"] == 1 and fwd["net_pnl_usd"] == 62.5

    state_json = tmp_path / "ml_auto_learn_state.json"
    model_out = tmp_path / "gold_ml_signal_adapted.joblib"
    log_out = tmp_path / "ml_learning_history.jsonl"

    run1 = maybe_run_continuous_ml_learning(
        live_frame=live_df,
        source_label="TEST_AUTO_TV",
        state_path=str(state_json),
        csv_path=str(csv_file),
        save_path=str(model_out),
        log_path=str(log_out),
        archive_path=str(archive_csv),
        ledger_path=str(ledger_path),
    )
    assert run1["ok"] is True and run1["triggered"] is True
    assert run1["metrics"]["archive_bars"] == len(live_df) - 1
    assert run1["metrics"]["forward_lessons_applied"] == 1
    assert run1["log_entry"]["trigger"] == "AUTO"
    assert run1["state"]["runs_count"] == 1

    # Gọi lại ngay sau đó -> bị chặn bởi cooldown interval
    run2 = maybe_run_continuous_ml_learning(
        live_frame=live_df,
        source_label="TEST_AUTO_TV",
        state_path=str(state_json),
        csv_path=str(csv_file),
        save_path=str(model_out),
        log_path=str(log_out),
        archive_path=str(archive_csv),
        ledger_path=str(ledger_path),
    )
    assert run2["triggered"] is False and run2["skipped"] is True

    # Tắt chế độ tự học -> không trigger ngay cả khi chưa cooldown
    cfg_off = save_ml_auto_learn_config(enabled=False, interval_minutes=30, state_path=str(state_json), archive_path=str(archive_csv))
    assert cfg_off["enabled"] is False and cfg_off["interval_minutes"] == 30
    hist = get_ml_learning_history(log_path=str(log_out), limit=5)
    assert len(hist) == 1 and hist[0]["trigger"] == "AUTO" and hist[0]["forward_lessons_applied"] == 1

    # Kiểm thử API /api/gold/ml_auto_config có kiểm tra DASHBOARD_API_TOKEN
    monkeypatch.setattr(config, "DASHBOARD_API_TOKEN", "auto-ml-tok")
    monkeypatch.setattr(
        ds,
        "save_ml_auto_learn_config",
        lambda enabled=None, interval_minutes=None, min_new_bars=None: {
            "enabled": True if enabled is None else bool(enabled),
            "interval_minutes": 30 if interval_minutes is None else int(interval_minutes),
            "archive_bars": 459,
            "runs_count": 2,
            "seconds_until_next": 1800,
        },
    )
    monkeypatch.setattr(ds, "get_ml_learning_history", lambda limit=8: [])
    monkeypatch.setattr(ds, "compute_ml_forward_stats", lambda: {"total": 1, "wins": 1, "losses": 0, "win_rate": 100.0, "net_r": 1.85})

    server = ThreadingHTTPServer(("127.0.0.1", 0), ds.DashboardHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        unauth = requests.post(
            f"http://127.0.0.1:{port}/api/gold/ml_auto_config",
            json={"enabled": True, "interval_minutes": 30},
            timeout=5,
        )
        assert unauth.status_code == 401

        auth_res = requests.post(
            f"http://127.0.0.1:{port}/api/gold/ml_auto_config",
            headers={"X-API-Token": "auto-ml-tok"},
            json={"enabled": True, "interval_minutes": 30},
            timeout=5,
        ).json()
        assert auth_res["ok"] is True
        assert auth_res["auto_learn_state"]["interval_minutes"] == 30
    finally:
        server.shutdown()
        server.server_close()

    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    for required in ("autoLearnToggleBtn", "autoLearnIntervalSelect", "/api/gold/ml_auto_config", "auto_learn_state"):
        assert required in html
