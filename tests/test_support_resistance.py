"""Kiểm thử module Hỗ trợ / Kháng cự (No-Lookahead, Độ rộng vùng, Đảo vai trò) và Nến đảo chiều."""

import numpy as np
import pandas as pd
import pytest

from feature_engine.candle_patterns import detect_raw_candle_patterns, find_contextual_signals
from feature_engine.support_resistance import (
    build_sr_map,
    cluster_candidates,
    confirmed_pivots,
)


def make_oscillating_hourly(bars: int = 160, low_level: float = 2000.0, high_level: float = 2040.0) -> pd.DataFrame:
    """Tạo chuỗi giá dao động tuần hoàn giữa 2000 và 2040 để kiểm tra phát hiện S/R."""
    idx = pd.date_range("2025-01-01 00:00", periods=bars, freq="1h", tz="UTC")
    t = np.arange(bars, dtype=float)
    mid = (low_level + high_level) / 2.0
    amp = (high_level - low_level) / 2.0
    close = mid + amp * np.sin(2.0 * np.pi * t / 24.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 1.5
    low = np.minimum(open_p, close) - 1.5
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)


def test_confirmed_pivots_strictly_prevents_lookahead():
    """Pivot tại vị trí i chỉ được xuất hiện khi đã có đủ k nến đóng bên phải."""
    df = make_oscillating_hourly(120)
    k = 4
    full_pivots = confirmed_pivots(df, k=k)
    assert len(full_pivots) > 0

    cutoff_idx = 70
    sliced_df = df.iloc[:cutoff_idx]
    sliced_pivots = confirmed_pivots(sliced_df, k=k)

    # Mọi pivot được xác nhận trước hoặc tại thời điểm cuối của sliced_df phải khớp hoàn toàn
    cutoff_time = sliced_df.index[-1]
    expected_from_full = [p for p in full_pivots if p["confirmed_time"] <= cutoff_time]
    assert sliced_pivots == expected_from_full

    # Không có bất kỳ pivot nào nằm trong k nến cuối cùng của sliced_df
    earliest_unconfirmed_time = sliced_df.index[-k]
    assert all(p["pivot_time"] < earliest_unconfirmed_time for p in sliced_pivots)


def test_build_sr_map_no_lookahead_invariance():
    """Thêm dữ liệu tương lai có biến động cực lớn KHÔNG được làm thay đổi bản đồ S/R tại thời điểm t."""
    base_df = make_oscillating_hourly(140)
    sr_at_t = build_sr_map(base_df, max_width_atr=0.6, pivot_k=4)

    # Tạo 20 nến tương lai tăng vọt lên 2500, sau đó cắt lại về đúng thời điểm t
    future_idx = pd.date_range(base_df.index[-1] + pd.Timedelta(hours=1), periods=20, freq="1h", tz="UTC")
    future_df = pd.DataFrame(
        {"open": 2400.0, "high": 2500.0, "low": 2390.0, "close": 2480.0},
        index=future_idx,
    )
    combined = pd.concat([base_df, future_df])
    sr_truncated = build_sr_map(combined.iloc[: len(base_df)], max_width_atr=0.6, pivot_k=4)

    assert sr_at_t == sr_truncated


def test_zone_width_never_exceeds_max_width_bound():
    """Kiểm tra thuật toán gom cụm không bao giờ nối chuỗi vượt quá max_width."""
    candidates = [
        {"price": 3000.0 + i * 1.5, "weight": 2.0, "source": f"swing_{i}"}
        for i in range(20)
    ]
    max_width = 5.0
    zones = cluster_candidates(candidates, max_width=max_width)
    assert len(zones) >= 4
    for z in zones:
        assert z.width <= max_width + 1e-9


def test_sr_map_detects_known_support_and_resistance():
    """Giá dao động trong biên 2000 - 2040, kết thúc ở giữa (~2020) phải có R gần 2040 và S gần 2000."""
    df = make_oscillating_hourly(144, low_level=2000.0, high_level=2040.0)
    sr = build_sr_map(df, max_width_atr=0.6, pivot_k=3)

    assert len(sr["resistance"]) > 0
    assert len(sr["support"]) > 0
    assert any(2035.0 <= z["mid"] <= 2052.0 for z in sr["resistance"])
    assert any(1995.0 <= z["mid"] <= 2006.0 for z in sr["support"])


def test_candle_pattern_detection_and_contextual_filter():
    """Kiểm tra nhận diện Pinbar/Engulfing tại vùng hỗ trợ."""
    df = make_oscillating_hourly(150, low_level=2000.0, high_level=2040.0)
    # Chèn 1 cây Hammer (Pin bar tăng) rõ rệt tại vùng hỗ trợ ~2001 ở cây nến cuối
    last_ts = df.index[-1]
    df.loc[last_ts, "open"] = 2003.0
    df.loc[last_ts, "low"] = 1996.0
    df.loc[last_ts, "close"] = 2004.0
    df.loc[last_ts, "high"] = 2004.3

    annotated = detect_raw_candle_patterns(df)
    assert bool(annotated.loc[last_ts, "bull_pin"]) is True
    assert annotated.loc[last_ts, "pattern_side"] == "BUY"

    sr = build_sr_map(df, max_width_atr=0.6, pivot_k=3)
    signals = find_contextual_signals(df, sr_map=sr, require_trend_alignment=False, touch_tolerance_atr=0.5)
    assert any(s["side"] == "BUY" for s in signals)


def test_intraday_mode_extracts_tight_daily_zones_and_pivots():
    """Chế độ intraday phải lấy các mốc trong ngày (TDH/TDL, PIVOT_PP, ASH/ASL) và vùng cản hẹp."""
    idx = pd.date_range("2025-05-01 00:00", periods=96 * 3, freq="15min", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    close = 3300.0 + 12.0 * np.sin(2.0 * np.pi * t / 32.0)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    high = np.maximum(open_p, close) + 0.8
    low = np.minimum(open_p, close) - 0.8
    m15 = pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)

    sr_intra = build_sr_map(m15, max_width_atr=0.55, pivot_k=3, mode="intraday")
    assert sr_intra["mode"] == "intraday"
    assert "PIVOT_PP" in sr_intra["reference_levels"]
    assert "TDH" in sr_intra["reference_levels"]
    assert "TDL" in sr_intra["reference_levels"]
    for z in sr_intra["resistance"] + sr_intra["support"]:
        assert z["width"] <= sr_intra["max_zone_width"] + 1e-6


def test_contextual_signals_strictly_no_lookahead():
    """Sửa lỗi #1: Biến động tương lai sau thời điểm t KHÔNG được làm thay đổi danh sách tín hiệu tại <= t."""
    df = make_oscillating_hourly(140, low_level=2000.0, high_level=2040.0)
    cutoff = 110
    sig_truncated = find_contextual_signals(df.iloc[:cutoff], require_trend_alignment=False, touch_tolerance_atr=0.5)

    mutated = df.copy()
    mutated.iloc[cutoff:, mutated.columns.get_loc("high")] += 400.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("low")] += 350.0
    mutated.iloc[cutoff:, mutated.columns.get_loc("close")] += 380.0
    sig_full = find_contextual_signals(mutated, require_trend_alignment=False, touch_tolerance_atr=0.5)

    cutoff_ts = df.index[cutoff - 1].isoformat()
    sig_full_before_cutoff = [s for s in sig_full if s["time"] <= cutoff_ts]
    assert sig_truncated == sig_full_before_cutoff
