"""Kiểm thử module ML dự báo biên độ biến động (Volatility-only, chống lookahead, bỏ dự báo hướng)."""

import numpy as np
import pandas as pd

from ai_engine.short_term_forecast import (
    FEATURE_COLUMNS,
    build_features,
    predict_next_bar,
    train_short_term_models,
)


def make_synthetic_m15(bars: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-01 00:00", periods=bars, freq="15min", tz="UTC")
    steps = rng.normal(0.05, 1.8, size=bars)
    close = 3000.0 + np.cumsum(steps)
    open_p = np.roll(close, 1)
    open_p[0] = close[0]
    spread_hi = rng.uniform(0.3, 2.2, size=bars)
    spread_lo = rng.uniform(0.3, 2.2, size=bars)
    high = np.maximum(open_p, close) + spread_hi
    low = np.minimum(open_p, close) - spread_lo
    return pd.DataFrame({"open": open_p, "high": high, "low": low, "close": close}, index=idx)


def test_build_features_strictly_causal_no_lookahead():
    """Thay đổi dữ liệu tương lai (> t) không được làm thay đổi vector đặc trưng tại thời điểm t."""
    df = make_synthetic_m15(200)
    t_idx = 150
    f_before = build_features(df.iloc[: t_idx + 1]).iloc[-1][FEATURE_COLUMNS]

    mutated = df.copy()
    mutated.iloc[t_idx + 1 :, mutated.columns.get_loc("close")] += 500.0
    mutated.iloc[t_idx + 1 :, mutated.columns.get_loc("high")] += 600.0
    f_after = build_features(mutated).iloc[t_idx][FEATURE_COLUMNS]

    pd.testing.assert_series_equal(f_before, f_after, check_names=False)


def test_train_and_predict_volatility_only_no_direction_bias(tmp_path):
    df = make_synthetic_m15(340)
    model_file = tmp_path / "test_ml.joblib"
    bundle = train_short_term_models(df, split_ratio=0.6, save_path=str(model_file), random_state=1)

    assert model_file.exists()
    assert "oos_vol_r2_usd" in bundle["metrics"]
    assert "oos_vol_mae_usd" in bundle["metrics"]

    pred = predict_next_bar(df.iloc[-120:], bundle=bundle, use_closed_bar_only=True)
    assert pred["direction_enabled"] is False
    assert "prob_up_pct" not in pred
    assert "bias" not in pred
    assert pred["expected_range_usd"] > 0.0
    assert pred["expected_range_atr"] > 0.0
    assert pred["volatility_regime"] in {"BIẾN ĐỘNG CAO", "BIẾN ĐỘNG THẤP", "BÌNH THƯỜNG"}
    # Chống repaint: based_on_closed_bar phải là cây nến áp chót (không dùng cây cuối đang chạy)
    assert pd.Timestamp(pred["based_on_closed_bar"]) == df.index[-2]
