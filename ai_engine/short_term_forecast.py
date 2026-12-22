"""Mô hình Học máy (Machine Learning) dự báo BIÊN ĐỘ BIẾN ĐỘNG ngắn hạn cho XAUUSD (khung M15).

Ghi chú kiến trúc:
- Đã LOẠI BỎ hoàn toàn phần dự báo hướng (TĂNG/GIẢM) do kiểm định ngoài mẫu (OOS 2025) cho thấy
  không có lợi thế thống kê (AUC ~ 0.51, thấp hơn baseline).
- Chỉ giữ mô hình `HistGradientBoostingRegressor` dự báo **biên độ biến động dự kiến (`expected_range_usd`)**
  của cây nến M15 tiếp theo (OOS Vol R² ≈ 0.51 USD) để hỗ trợ ước lượng SL & nhận diện chế độ biến động.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from common.quant_formulas import compute_atr, compute_bollinger_pos, compute_ema, compute_rsi
from feature_engine.support_resistance import normalize_ohlc

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(ROOT_DIR, "models", "gold_short_term_ml.joblib")
DEFAULT_GOLD_CSV = os.path.join(ROOT_DIR, "data", "processed", "gold", "XAUUSD_M15_2024_2025.csv")

FEATURE_COLUMNS = [
    "ret_1",
    "ret_2",
    "ret_4",
    "ret_8",
    "ret_16",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "bar_range_atr",
    "atr_pct",
    "atr_ratio_50",
    "ema9_dist_atr",
    "ema21_dist_atr",
    "ema50_dist_atr",
    "ema_slope_atr",
    "rsi14",
    "bb_pos",
    "dist_high_20_atr",
    "dist_low_20_atr",
    "rolling_vol_8",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

_MODEL_CACHE: dict[str, Any] = {"mtime": None, "bundle": None}


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Tạo bảng đặc trưng hoàn toàn nhân quả (causal — chỉ dùng thông tin <= t)."""
    df = normalize_ohlc(frame).copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    atr14 = compute_atr(df, period=14).replace(0.0, np.nan)
    atr50 = atr14.rolling(50, min_periods=14).mean().replace(0.0, np.nan)

    rng = (h - l).replace(0.0, np.nan)
    body = c - o
    up_wick = h - np.maximum(o, c)
    lo_wick = np.minimum(o, c) - l

    ema9 = compute_ema(c, span=9)
    ema21 = compute_ema(c, span=21)
    ema50 = compute_ema(c, span=50)

    rsi14 = compute_rsi(c, period=14)
    bb_pos = compute_bollinger_pos(c, period=20, std_mult=2.0)

    high20 = h.rolling(20, min_periods=20).max()
    low20 = l.rolling(20, min_periods=20).min()

    hour = df.index.hour.to_numpy(dtype=float)
    dow = df.index.dayofweek.to_numpy(dtype=float)

    feats = pd.DataFrame(index=df.index)
    feats["ret_1"] = c.pct_change(1)
    feats["ret_2"] = c.pct_change(2)
    feats["ret_4"] = c.pct_change(4)
    feats["ret_8"] = c.pct_change(8)
    feats["ret_16"] = c.pct_change(16)
    feats["body_ratio"] = (body / rng).fillna(0.0).clip(-1.0, 1.0)
    feats["upper_wick_ratio"] = (up_wick / rng).fillna(0.0).clip(0.0, 1.0)
    feats["lower_wick_ratio"] = (lo_wick / rng).fillna(0.0).clip(0.0, 1.0)
    feats["bar_range_atr"] = ((h - l) / atr14).clip(0.0, 10.0)
    feats["atr_pct"] = (atr14 / c).clip(0.0, 0.05)
    feats["atr_ratio_50"] = (atr14 / atr50).clip(0.1, 6.0)
    feats["ema9_dist_atr"] = ((c - ema9) / atr14).clip(-8.0, 8.0)
    feats["ema21_dist_atr"] = ((c - ema21) / atr14).clip(-10.0, 10.0)
    feats["ema50_dist_atr"] = ((c - ema50) / atr14).clip(-15.0, 15.0)
    feats["ema_slope_atr"] = ((ema21 - ema21.shift(4)) / atr14).clip(-5.0, 5.0)
    feats["rsi14"] = rsi14 / 100.0
    feats["bb_pos"] = bb_pos
    feats["dist_high_20_atr"] = ((high20 - c) / atr14).clip(0.0, 15.0)
    feats["dist_low_20_atr"] = ((c - low20) / atr14).clip(0.0, 15.0)
    feats["rolling_vol_8"] = c.pct_change(1).rolling(8, min_periods=8).std()
    feats["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feats["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feats["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feats["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # Cột tham chiếu nội bộ & target biên độ (loại bỏ cặp nến nhảy qua gap thị trường > 1 giờ)
    feats["_atr14"] = atr14
    feats["_close"] = c
    next_gap_hours = (df.index.to_series().shift(-1) - df.index.to_series()).dt.total_seconds() / 3600.0
    contiguous_next = next_gap_hours <= 1.0

    feats["_next_range_atr"] = np.where(
        contiguous_next,
        ((h.shift(-1) - l.shift(-1)) / atr14).clip(0.05, 6.0),
        np.nan,
    )
    return feats


def train_short_term_models(
    frame: pd.DataFrame,
    split_ratio: float = 0.5,
    save_path: str | None = DEFAULT_MODEL_PATH,
    random_state: int = 42,
) -> dict:
    """Huấn luyện mô hình dự báo biên độ biến động (Volatility Regressor) với time-series split."""
    feats = build_features(frame)
    usable = feats.iloc[:-1].dropna(subset=FEATURE_COLUMNS + ["_next_range_atr", "_atr14"])
    if len(usable) < 200:
        raise ValueError(f"Không đủ dữ liệu để huấn luyện ML (cần >= 200 nến, có {len(usable)})")

    split_idx = int(len(usable) * split_ratio)
    train_df = usable.iloc[:split_idx]
    test_df = usable.iloc[split_idx:]

    X_train = train_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_vol_train = train_df["_next_range_atr"].to_numpy(dtype=float)

    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_vol_test = test_df["_next_range_atr"].to_numpy(dtype=float)
    atr_test = test_df["_atr14"].to_numpy(dtype=float)

    vol_reg = HistGradientBoostingRegressor(
        max_iter=160,
        max_depth=5,
        min_samples_leaf=40,
        learning_rate=0.05,
        l2_regularization=1.5,
        random_state=random_state,
    )
    vol_reg.fit(X_train, y_vol_train)

    pred_vol_atr = np.clip(vol_reg.predict(X_test), 0.1, 6.0)
    pred_vol_usd = pred_vol_atr * atr_test
    actual_vol_usd = y_vol_test * atr_test

    metrics = {
        "train_rows": int(len(train_df)),
        "oos_rows": int(len(test_df)),
        "train_period": f"{train_df.index[0].strftime('%Y-%m-%d')} -> {train_df.index[-1].strftime('%Y-%m-%d')}",
        "oos_period": f"{test_df.index[0].strftime('%Y-%m-%d')} -> {test_df.index[-1].strftime('%Y-%m-%d')}",
        "oos_vol_r2_ratio": round(float(r2_score(y_vol_test, pred_vol_atr)), 4),
        "oos_vol_r2_usd": round(float(r2_score(actual_vol_usd, pred_vol_usd)), 4),
        "oos_vol_mae_usd": round(float(mean_absolute_error(actual_vol_usd, pred_vol_usd)), 2),
    }

    bundle = {
        "version": "GOLD_VOLATILITY_ML_V3",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
        "vol_reg": vol_reg,
        "metrics": metrics,
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(bundle, save_path)
        _MODEL_CACHE["mtime"] = os.path.getmtime(save_path)
        _MODEL_CACHE["bundle"] = bundle

    return bundle


def load_or_train_bundle(
    model_path: str = DEFAULT_MODEL_PATH,
    csv_path: str = DEFAULT_GOLD_CSV,
) -> dict:
    """Tải model đã huấn luyện (cache trong RAM); nếu chưa có file thì tự động huấn luyện từ CSV."""
    if os.path.exists(model_path):
        mtime = os.path.getmtime(model_path)
        if _MODEL_CACHE["bundle"] is not None and _MODEL_CACHE["mtime"] == mtime:
            return _MODEL_CACHE["bundle"]
        bundle = joblib.load(model_path)
        _MODEL_CACHE["mtime"] = mtime
        _MODEL_CACHE["bundle"] = bundle
        return bundle

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy model tại {model_path} hoặc CSV tại {csv_path}")

    raw = pd.read_csv(csv_path)
    raw["open_time"] = pd.to_datetime(raw["open_time"]) + pd.Timedelta(hours=5)
    return train_short_term_models(raw, split_ratio=0.5, save_path=model_path)


def predict_next_bar(
    frame: pd.DataFrame,
    bundle: dict | None = None,
    use_closed_bar_only: bool = True,
) -> dict:
    """Dự báo biên độ biến động dự kiến ($) cho cây nến M15 tiếp theo (đã bỏ dự báo hướng)."""
    model_bundle = bundle or load_or_train_bundle()
    df = normalize_ohlc(frame)
    min_required = 61 if use_closed_bar_only else 60
    if len(df) < min_required:
        raise ValueError(f"Cần tối thiểu {min_required} nến để dự báo biên độ bằng ML")

    target_df = df.iloc[:-1] if use_closed_bar_only else df
    feats = build_features(target_df)
    valid = feats.dropna(subset=FEATURE_COLUMNS + ["_atr14"])
    if len(valid) == 0:
        raise ValueError("Không đủ dữ liệu hợp lệ sau khi tính đặc trưng ML")

    latest = valid.iloc[-1]
    X_last = latest[FEATURE_COLUMNS].to_numpy(dtype=float).reshape(1, -1)

    atr_now = float(latest["_atr14"])
    pred_range_atr = float(np.clip(model_bundle["vol_reg"].predict(X_last)[0], 0.15, 5.0))
    expected_range_usd = round(pred_range_atr * atr_now, 2)

    if pred_range_atr >= 1.25:
        vol_regime = "BIẾN ĐỘNG CAO"
    elif pred_range_atr <= 0.75:
        vol_regime = "BIẾN ĐỘNG THẤP"
    else:
        vol_regime = "BÌNH THƯỜNG"

    return {
        "model_version": model_bundle.get("version", "GOLD_VOLATILITY_ML_V3"),
        "based_on_closed_bar": valid.index[-1].isoformat(),
        "direction_enabled": False,
        "direction_note": "Đã bỏ dự báo hướng (TĂNG/GIẢM) do chưa có edge OOS — chỉ dùng Dự báo Biên độ (Volatility).",
        "expected_range_usd": expected_range_usd,
        "expected_range_atr": round(pred_range_atr, 2),
        "current_atr_usd": round(atr_now, 2),
        "volatility_regime": vol_regime,
        "oos_metrics": model_bundle.get("metrics", {}),
    }


def predict_volatility_series(
    frame: pd.DataFrame,
    bundle: dict | None = None,
) -> pd.DataFrame:
    """Tính chuỗi dự báo biên độ ML (`pred_range_atr`, `pred_range_usd`) hoàn toàn nhân quả cho từng nến."""
    model_bundle = bundle or load_or_train_bundle()
    feats = build_features(frame)
    valid_mask = feats[FEATURE_COLUMNS + ["_atr14"]].notna().all(axis=1)

    out = pd.DataFrame(index=feats.index)
    out["pred_range_atr"] = np.nan
    out["pred_range_usd"] = np.nan
    out["atr14"] = feats["_atr14"]

    if valid_mask.any():
        X = feats.loc[valid_mask, FEATURE_COLUMNS].to_numpy(dtype=float)
        pred_atr = np.clip(model_bundle["vol_reg"].predict(X), 0.15, 5.0)
        out.loc[valid_mask, "pred_range_atr"] = pred_atr
        out.loc[valid_mask, "pred_range_usd"] = pred_atr * feats.loc[valid_mask, "_atr14"].to_numpy(dtype=float)
    return out

