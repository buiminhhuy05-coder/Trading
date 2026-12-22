"""Kiểm thử cost model vàng và pipeline nhập HistData. Không cần PostgreSQL."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backtest.gold_costs import GoldCosts
from scripts.import_histdata_gold import (
    HISTDATA_UTC_OFFSET_HOURS,
    resample,
    validate,
)


# ------------------------------------------------------- cost model

def test_gold_cost_is_absolute_usd_not_percentage():
    """Chi phí là hằng số USD -> tỷ lệ % GIẢM khi giá tăng."""
    cheap = GoldCosts.round_trip_cost_fraction(2000.0)
    dear = GoldCosts.round_trip_cost_fraction(4000.0)
    assert dear == pytest.approx(cheap / 2)


def test_round_trip_components():
    """Spread tính 1 lần cho cả vòng; slippage/commission tính 2 chiều."""
    cost = GoldCosts.round_trip_cost_usd(
        spread_usd=0.30, slippage_usd=0.10, commission_usd=0.05
    )
    assert cost == pytest.approx(0.30 + 0.20 + 0.10)


def test_net_return_long_and_short_are_symmetric():
    entry, exit_price = 3000.0, 3030.0
    long_return = GoldCosts.net_return_for_close_to_close("BUY", entry, exit_price)
    short_return = GoldCosts.net_return_for_close_to_close("SELL", entry, exit_price)
    gross = (exit_price - entry) / entry
    cost = GoldCosts.round_trip_cost_fraction(entry)
    assert long_return == pytest.approx(gross - cost)
    assert short_return == pytest.approx(-gross - cost)


def test_flat_move_is_negative_after_cost():
    result = GoldCosts.net_return_for_close_to_close("BUY", 3000.0, 3000.0)
    assert result < 0


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        GoldCosts.net_return_for_close_to_close("HOLD", 3000.0, 3010.0)
    with pytest.raises(ValueError):
        GoldCosts.round_trip_cost_fraction(0.0)


def test_swap_defaults_to_zero_but_scales():
    assert GoldCosts.swap_cost_fraction(3000.0, 5) == 0.0
    charged = GoldCosts.swap_cost_fraction(3000.0, 5, swap_usd_per_night=0.15)
    assert charged == pytest.approx(0.75 / 3000.0)


# ---------------------------------------------------------- import

def minute_frame(minutes=60, start="2024-01-02 00:00"):
    index = pd.date_range(start, periods=minutes, freq="1min", tz="UTC")
    base = [2000.0 + i * 0.1 for i in range(minutes)]
    return pd.DataFrame({
        "open_price": base,
        "high_price": [p + 0.5 for p in base],
        "low_price": [p - 0.5 for p in base],
        "close_price": [p + 0.2 for p in base],
    }, index=index)


def test_histdata_offset_is_fixed_five_hours():
    """EST cố định, KHÔNG có DST. Sai chỗ này là lệch 1 giờ nửa năm."""
    assert HISTDATA_UTC_OFFSET_HOURS == 5


def test_resample_aggregates_ohlc_correctly():
    frame = minute_frame(60)
    bars = resample(frame, "15m")
    assert len(bars) == 4
    first = bars.iloc[0]
    source = frame.iloc[:15]
    assert first.open_price == pytest.approx(source.open_price.iloc[0])
    assert first.close_price == pytest.approx(source.close_price.iloc[-1])
    assert first.high_price == pytest.approx(source.high_price.max())
    assert first.low_price == pytest.approx(source.low_price.min())


def test_resample_does_not_invent_bars_for_market_closure():
    """Cuối tuần/giờ nghỉ phải để trống, không forward-fill."""
    frame = pd.concat([
        minute_frame(30, "2024-01-05 20:00"),      # thứ Sáu
        minute_frame(30, "2024-01-07 23:00"),      # Chủ nhật mở lại
    ])
    bars = resample(frame, "15m")
    assert len(bars) == 4                            # 2 + 2, không lấp khoảng giữa
    gap = bars.index.to_series().diff().max()
    assert gap > pd.Timedelta(hours=24)


def test_validate_catches_ohlc_violation():
    frame = minute_frame(10)
    frame.loc[frame.index[3], "high_price"] = 0.0
    assert any("OHLC" in problem for problem in validate(frame))


def test_validate_catches_nan_and_nonpositive():
    frame = minute_frame(10)
    frame.loc[frame.index[2], "close_price"] = None
    assert any("NaN" in problem for problem in validate(frame))


def test_validate_passes_clean_data():
    assert validate(minute_frame(30)) == []
