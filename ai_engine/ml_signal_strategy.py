"""Chiến lược Giao dịch Máy học Thuần túy cho XAUUSD (`GOLD_SIGNAL_ML_V1`).

Kiến trúc ML 2 tầng hoàn toàn nhân quả (Zero-Lookahead):
1. Tầng Tín hiệu & Kỳ vọng R (`GOLD_SIGNAL_ML_V1`):
   - Hai mô hình hồi quy L2 chuẩn hóa (`Ridge(alpha=2000)`) huấn luyện riêng cho chiều BUY (`buy_reg`)
     và chiều SELL (`sell_reg`) trên 34 đặc trưng nhân quả đa khung (24 đặc trưng M15 + 6 H1 + 4 H4).
   - Nhãn huấn luyện là R thực tế theo phương pháp Triple-Barrier (R:R=2.0, tối đa 96 nến M15,
     SL trước khi cùng nến, trừ phí thực tế $0.50/oz), tách nghiêm ngặt theo thời gian với khoảng đệm
     (purge gap) trước 2025 (`t < 2024-12-28` -> kiểm định mù trên 2025 OOS).
   - Dùng `.to_numpy()` khi gán khung H1 (`+1h`) và H4 (`+4h`) để loại bỏ tuyệt đối lỗi
     pandas index-alignment nhìn trước tương lai.
2. Tầng Lọc Biến động & SL Thích ứng (`GOLD_VOLATILITY_ML_V3`):
   - Bỏ qua giai đoạn thị trường đi ngang thiếu biên độ (`pred_range_atr < 0.80`).
   - Điều chỉnh SL động `max(1.5 * ATR_H1, 2.5 * pred_range_usd, 2.0)`.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ai_engine.short_term_forecast import (
    DEFAULT_GOLD_CSV,
    FEATURE_COLUMNS,
    build_features,
    predict_volatility_series,
)
from common.quant_formulas import (
    compute_atr,
    compute_ema,
    compute_rsi,
    is_rollover_hour_utc,
)
from feature_engine.support_resistance import normalize_ohlc, resample_ohlc

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ML_SIGNAL_PATH = os.path.join(ROOT_DIR, "models", "gold_ml_signal.joblib")
DEFAULT_LIVE_ML_SIGNAL_PATH = os.path.join(ROOT_DIR, "models", "gold_ml_signal_live.joblib")
DEFAULT_ADAPTED_ML_SIGNAL_PATH = os.path.join(ROOT_DIR, "data", "journal", "gold_ml_signal_adapted.joblib")
DEFAULT_ML_LEARNING_LOG_PATH = os.path.join(ROOT_DIR, "data", "journal", "ml_learning_history.jsonl")
DEFAULT_FORWARD_LEDGER_PATH = os.path.join(ROOT_DIR, "data", "journal", "paper_sim.jsonl")
DEFAULT_LIVE_BARS_ARCHIVE_PATH = os.path.join(ROOT_DIR, "data", "journal", "live_m15_history.csv")
DEFAULT_ML_AUTO_LEARN_STATE_PATH = os.path.join(ROOT_DIR, "data", "journal", "ml_auto_learn_state.json")
_AUTO_LEARN_LOCK = threading.Lock()

FEATURE_VI_LABELS = {
    "ret_1": "Biến động 1 nến M15",
    "ret_2": "Biến động 2 nến M15",
    "ret_4": "Biến động 1 giờ (4 M15)",
    "ret_8": "Biến động 2 giờ",
    "ret_16": "Biến động 4 giờ",
    "body_ratio": "Tỷ lệ thân nến M15",
    "upper_wick_ratio": "Râu nến trên M15",
    "lower_wick_ratio": "Râu nến dưới M15",
    "bar_range_atr": "Độ rộng nến / ATR",
    "atr_pct": "Biên độ ATR % giá",
    "atr_ratio_50": "Gia tốc biến động ATR14/50",
    "ema9_dist_atr": "Giá cách EMA9 (ATR)",
    "ema21_dist_atr": "Giá cách EMA21 (ATR)",
    "ema50_dist_atr": "Giá cách EMA50 (ATR)",
    "ema_slope_atr": "Độ dốc EMA21 M15",
    "rsi14": "Chỉ số RSI(14) M15",
    "bb_pos": "Vị trí Bollinger(20,2)",
    "dist_high_20_atr": "Cách đỉnh 20 nến M15",
    "dist_low_20_atr": "Cách đáy 20 nến M15",
    "rolling_vol_8": "Độ lệch chuẩn 8 nến",
    "hour_sin": "Chu kỳ giờ phiên (Sin)",
    "hour_cos": "Chu kỳ giờ phiên (Cos)",
    "dow_sin": "Chu kỳ ngày trong tuần (Sin)",
    "dow_cos": "Chu kỳ ngày trong tuần (Cos)",
    "h1_ema9_21": "Xu hướng ngắn H1 (EMA9/21)",
    "h1_ema21_55": "Xu hướng chính H1 (EMA21/55)",
    "h1_close_e21": "Giá cách EMA21 H1",
    "h1_close_e55": "Giá cách EMA55 H1",
    "h1_e21_slope": "Độ dốc xu hướng H1",
    "h1_rsi": "Chỉ số RSI(14) H1",
    "h4_ema20_50": "Xu hướng lớn H4 (EMA20/50)",
    "h4_close_e20": "Giá cách EMA20 H4",
    "h4_e20_slope": "Độ dốc xu hướng H4",
    "h4_rsi": "Chỉ số RSI(14) H4",
}

H1_ML_COLUMNS = [
    "h1_ema9_21",
    "h1_ema21_55",
    "h1_close_e21",
    "h1_close_e55",
    "h1_e21_slope",
    "h1_rsi",
]

H4_ML_COLUMNS = [
    "h4_ema20_50",
    "h4_close_e20",
    "h4_e20_slope",
    "h4_rsi",
]

ML_SIGNAL_FEATURES = FEATURE_COLUMNS + H1_ML_COLUMNS + H4_ML_COLUMNS

_BUNDLE_CACHES: dict[str, dict[str, Any]] = {}


def build_ml_signal_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Xây dựng 34 đặc trưng M15 + H1 + H4 hoàn toàn nhân quả cho mô hình ML tín hiệu."""
    df = normalize_ohlc(frame)
    feats = build_features(df)[FEATURE_COLUMNS + ["_atr14", "_close"]].copy()

    df_h1 = resample_ohlc(df, "1h", drop_incomplete=True)
    df_h4 = resample_ohlc(df, "4h", drop_incomplete=True)

    if len(df_h1) > 0:
        h1_atr = compute_atr(df_h1, 14)
        h1_atr_safe = h1_atr.replace(0.0, np.nan)
        h1_e9 = compute_ema(df_h1["close"], 9)
        h1_e21 = compute_ema(df_h1["close"], 21)
        h1_e55 = compute_ema(df_h1["close"], 55)
        h1_rsi = compute_rsi(df_h1["close"], 14)

        h1_df = pd.DataFrame(
            {
                # Dùng .to_numpy() tránh pandas re-align theo index gốc gây rò rỉ tương lai
                "h1_atr": h1_atr.to_numpy(dtype=float),
                "h1_ema9_21": ((h1_e9 - h1_e21) / h1_atr_safe).clip(-10.0, 10.0).to_numpy(dtype=float),
                "h1_ema21_55": ((h1_e21 - h1_e55) / h1_atr_safe).clip(-12.0, 12.0).to_numpy(dtype=float),
                "h1_close_e21": ((df_h1["close"] - h1_e21) / h1_atr_safe).clip(-10.0, 10.0).to_numpy(dtype=float),
                "h1_close_e55": ((df_h1["close"] - h1_e55) / h1_atr_safe).clip(-15.0, 15.0).to_numpy(dtype=float),
                "h1_e21_slope": ((h1_e21 - h1_e21.shift(3)) / h1_atr_safe).clip(-6.0, 6.0).to_numpy(dtype=float),
                "h1_rsi": (h1_rsi / 100.0).to_numpy(dtype=float),
            },
            index=df_h1.index + pd.Timedelta(hours=1),
        ).reindex(df.index, method="ffill")
    else:
        h1_df = pd.DataFrame(
            np.nan,
            index=df.index,
            columns=["h1_atr"] + H1_ML_COLUMNS,
        )

    if len(df_h4) > 0:
        h4_atr = compute_atr(df_h4, 14)
        h4_atr_safe = h4_atr.replace(0.0, np.nan)
        h4_e20 = compute_ema(df_h4["close"], 20)
        h4_e50 = compute_ema(df_h4["close"], 50)
        h4_rsi = compute_rsi(df_h4["close"], 14)

        h4_df = pd.DataFrame(
            {
                "h4_ema20_50": ((h4_e20 - h4_e50) / h4_atr_safe).clip(-12.0, 12.0).to_numpy(dtype=float),
                "h4_close_e20": ((df_h4["close"] - h4_e20) / h4_atr_safe).clip(-10.0, 10.0).to_numpy(dtype=float),
                "h4_e20_slope": ((h4_e20 - h4_e20.shift(3)) / h4_atr_safe).clip(-6.0, 6.0).to_numpy(dtype=float),
                "h4_rsi": (h4_rsi / 100.0).to_numpy(dtype=float),
            },
            index=df_h4.index + pd.Timedelta(hours=4),
        ).reindex(df.index, method="ffill")
    else:
        h4_df = pd.DataFrame(
            np.nan,
            index=df.index,
            columns=H4_ML_COLUMNS,
        )

    return pd.concat([feats, h1_df, h4_df], axis=1)


def compute_triple_barrier_labels(
    frame: pd.DataFrame,
    h1_atrs: np.ndarray,
    rr: float = 2.0,
    max_hold: int = 96,
    cost_usd: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính nhãn kỳ vọng R thực tế (Triple-Barrier Next-Open, SL-first) CHỈ dùng khi train."""
    df = normalize_ohlc(frame)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    n = len(df)

    r_buy = np.full(n, np.nan, dtype=float)
    r_sell = np.full(n, np.nan, dtype=float)

    for i in range(n - max_hold - 2):
        ha = float(h1_atrs[i])
        if not np.isfinite(ha) or ha <= 0.0:
            continue
        entry = opens[i + 1]
        sl_d = max(1.5 * ha, 2.0)
        tp_d = float(rr) * sl_d

        # Chiều BUY (ưu tiên kiểm tra SL trước nếu chạm trong cùng nến)
        b_sl = entry - sl_d
        b_tp = entry + tp_d
        b_exit = closes[i + max_hold]
        for j in range(i + 1, i + 1 + max_hold):
            if opens[j] <= b_sl:
                b_exit = opens[j]
                break
            if lows[j] <= b_sl:
                b_exit = b_sl
                break
            if highs[j] >= b_tp:
                b_exit = b_tp
                break
        r_buy[i] = (b_exit - entry - cost_usd) / sl_d

        # Chiều SELL
        s_sl = entry + sl_d
        s_tp = entry - tp_d
        s_exit = closes[i + max_hold]
        for j in range(i + 1, i + 1 + max_hold):
            if opens[j] >= s_sl:
                s_exit = opens[j]
                break
            if highs[j] >= s_sl:
                s_exit = s_sl
                break
            if lows[j] <= s_tp:
                s_exit = s_tp
                break
        r_sell[i] = (entry - s_exit - cost_usd) / sl_d

    return r_buy, r_sell


def _load_default_csv_df(csv_path: str = DEFAULT_GOLD_CSV) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu lịch sử Vàng tại {csv_path}")
    raw = pd.read_csv(csv_path)
    raw["open_time"] = pd.to_datetime(raw["open_time"]) + pd.Timedelta(hours=5)
    return normalize_ohlc(raw)


def train_ml_signal_model(
    frame: pd.DataFrame | None = None,
    purge_cutoff: str = "2024-12-28",
    oos_start: str = "2025-01-01",
    alpha: float = 2000.0,
    save_path: str | None = DEFAULT_ML_SIGNAL_PATH,
    version: str = "GOLD_SIGNAL_ML_V1",
) -> dict[str, Any]:
    """Huấn luyện mô hình ML Triple-Barrier trên tập In-Sample đã purge (< `purge_cutoff`)."""
    df = normalize_ohlc(frame) if frame is not None else _load_default_csv_df()
    feat_df = build_ml_signal_features(df)
    h1_atrs = feat_df["h1_atr"].to_numpy(dtype=float)

    r_buy, r_sell = compute_triple_barrier_labels(df, h1_atrs=h1_atrs, rr=2.0, max_hold=96, cost_usd=0.50)

    valid_features = feat_df[ML_SIGNAL_FEATURES + ["h1_atr"]].notna().all(axis=1).to_numpy()
    active_hours = np.asarray(feat_df.index.hour.isin(range(7, 18)), dtype=bool)
    idx_naive = feat_df.index.tz_localize(None) if feat_df.index.tz is not None else feat_df.index

    purge_ts = pd.Timestamp(purge_cutoff)
    oos_ts = pd.Timestamp(oos_start)

    valid_labels = np.isfinite(r_buy) & np.isfinite(r_sell)
    train_mask = valid_features & active_hours & valid_labels & np.asarray(idx_naive < purge_ts, dtype=bool)
    oos_mask = valid_features & active_hours & valid_labels & np.asarray(idx_naive >= oos_ts, dtype=bool)

    if int(train_mask.sum()) < 500:
        raise ValueError(f"Không đủ mẫu huấn luyện purged cho ML Signal (có {int(train_mask.sum())}, cần >= 500)")

    X_train = feat_df.loc[train_mask, ML_SIGNAL_FEATURES].to_numpy(dtype=float)
    yb_train = r_buy[train_mask]
    ys_train = r_sell[train_mask]

    buy_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )
    sell_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )
    buy_reg.fit(X_train, yb_train)
    sell_reg.fit(X_train, ys_train)

    metrics: dict[str, Any] = {
        "train_rows": int(train_mask.sum()),
        "purge_cutoff": purge_cutoff,
        "oos_start": oos_start,
        "alpha": float(alpha),
        "buy_base_expectancy_r": round(float(np.mean(yb_train)), 4),
        "sell_base_expectancy_r": round(float(np.mean(ys_train)), 4),
    }
    if int(oos_mask.sum()) > 50:
        X_oos = feat_df.loc[oos_mask, ML_SIGNAL_FEATURES].to_numpy(dtype=float)
        pred_b_oos = buy_reg.predict(X_oos)
        pred_s_oos = sell_reg.predict(X_oos)
        metrics["oos_rows"] = int(oos_mask.sum())
        metrics["oos_buy_corr"] = round(float(np.corrcoef(r_buy[oos_mask], pred_b_oos)[0, 1]), 4)
        metrics["oos_sell_corr"] = round(float(np.corrcoef(r_sell[oos_mask], pred_s_oos)[0, 1]), 4)
        metrics["oos_buy_r2"] = round(float(r2_score(r_buy[oos_mask], pred_b_oos)), 4)

    buy_coefs = buy_reg.named_steps["ridge"].coef_
    sell_coefs = sell_reg.named_steps["ridge"].coef_
    top_buy = sorted(zip(ML_SIGNAL_FEATURES, buy_coefs), key=lambda x: -abs(x[1]))[:6]
    top_sell = sorted(zip(ML_SIGNAL_FEATURES, sell_coefs), key=lambda x: -abs(x[1]))[:6]

    bundle = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": ML_SIGNAL_FEATURES,
        "buy_reg": buy_reg,
        "sell_reg": sell_reg,
        "metrics": metrics,
        "top_weights": {
            "buy": {k: round(float(v), 4) for k, v in top_buy},
            "sell": {k: round(float(v), 4) for k, v in top_sell},
        },
    }

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(bundle, save_path)
        _BUNDLE_CACHES[os.path.abspath(save_path)] = {
            "mtime": os.path.getmtime(save_path),
            "bundle": bundle,
        }

    return bundle


def _load_or_train_bundle_variant(
    model_path: str,
    csv_path: str,
    purge_cutoff: str,
    oos_start: str,
    version: str,
) -> dict[str, Any]:
    """Tải bundle từ cache/đĩa hoặc huấn luyện mới đúng theo mốc purge & version."""
    abs_path = os.path.abspath(model_path)
    if os.path.exists(model_path):
        mtime = os.path.getmtime(model_path)
        cached_entry = _BUNDLE_CACHES.get(abs_path)
        if cached_entry and cached_entry.get("mtime") == mtime:
            return cached_entry["bundle"]
        bundle = joblib.load(model_path)
        if (
            isinstance(bundle, dict)
            and bundle.get("version") == version
            and bundle.get("feature_columns") == ML_SIGNAL_FEATURES
        ):
            _BUNDLE_CACHES[abs_path] = {"mtime": mtime, "bundle": bundle}
            return bundle

    df = _load_default_csv_df(csv_path)
    return train_ml_signal_model(
        df,
        purge_cutoff=purge_cutoff,
        oos_start=oos_start,
        save_path=model_path,
        version=version,
    )


def load_or_train_ml_signal_bundle(
    model_path: str = DEFAULT_ML_SIGNAL_PATH,
    csv_path: str = DEFAULT_GOLD_CSV,
) -> dict[str, Any]:
    """Bundle kiểm định (chỉ học < 2024-12-28) để đánh giá mù hoàn toàn trên OOS 2025."""
    return _load_or_train_bundle_variant(
        model_path=model_path,
        csv_path=csv_path,
        purge_cutoff="2024-12-28",
        oos_start="2025-01-01",
        version="GOLD_SIGNAL_ML_V1",
    )


def load_or_train_live_ml_signal_bundle(
    model_path: str = DEFAULT_LIVE_ML_SIGNAL_PATH,
    csv_path: str = DEFAULT_GOLD_CSV,
) -> dict[str, Any]:
    """Bundle vận hành Live 2026+ (học cả 2024+2025 < 2025-12-27, giữ mù hoàn toàn cho năm 2026)."""
    return _load_or_train_bundle_variant(
        model_path=model_path,
        csv_path=csv_path,
        purge_cutoff="2025-12-27",
        oos_start="2026-01-01",
        version="GOLD_SIGNAL_ML_LIVE_V1",
    )


def load_active_live_ml_signal_bundle(
    adapted_path: str = DEFAULT_ADAPTED_ML_SIGNAL_PATH,
    base_model_path: str = DEFAULT_LIVE_ML_SIGNAL_PATH,
    csv_path: str = DEFAULT_GOLD_CSV,
) -> dict[str, Any]:
    """Ưu tiên tải model đã Tự Học Live (nếu có) và fallback về bản purged gốc 2025-12-27."""
    if adapted_path and os.path.exists(adapted_path):
        abs_adapted = os.path.abspath(adapted_path)
        mtime = os.path.getmtime(adapted_path)
        cached_entry = _BUNDLE_CACHES.get(abs_adapted)
        if cached_entry and cached_entry.get("mtime") == mtime:
            return cached_entry["bundle"]
        try:
            bundle = joblib.load(adapted_path)
            if (
                isinstance(bundle, dict)
                and bundle.get("feature_columns") == ML_SIGNAL_FEATURES
                and "buy_reg" in bundle
                and "sell_reg" in bundle
            ):
                _BUNDLE_CACHES[abs_adapted] = {"mtime": mtime, "bundle": bundle}
                return bundle
        except Exception:
            pass
    return load_or_train_live_ml_signal_bundle(model_path=base_model_path, csv_path=csv_path)


def predict_ml_signal_scores(
    frame: pd.DataFrame,
    signal_bundle: dict[str, Any] | None = None,
    use_ml_volatility: bool = True,
) -> pd.DataFrame:
    """Tính chuỗi điểm kỳ vọng `pred_r_buy`, `pred_r_sell` & biên độ ML hoàn toàn nhân quả."""
    bundle = signal_bundle or load_or_train_ml_signal_bundle()
    feat_df = build_ml_signal_features(frame)
    valid_mask = feat_df[ML_SIGNAL_FEATURES + ["h1_atr"]].notna().all(axis=1)

    out = pd.DataFrame(index=feat_df.index)
    out["pred_r_buy"] = np.nan
    out["pred_r_sell"] = np.nan
    out["h1_atr"] = feat_df["h1_atr"]

    if valid_mask.any():
        X = feat_df.loc[valid_mask, ML_SIGNAL_FEATURES].to_numpy(dtype=float)
        out.loc[valid_mask, "pred_r_buy"] = bundle["buy_reg"].predict(X)
        out.loc[valid_mask, "pred_r_sell"] = bundle["sell_reg"].predict(X)

    if use_ml_volatility:
        vol_df = predict_volatility_series(frame)
        out["pred_range_atr"] = vol_df["pred_range_atr"]
        out["pred_range_usd"] = vol_df["pred_range_usd"]
    else:
        out["pred_range_atr"] = np.nan
        out["pred_range_usd"] = np.nan
    return out


def find_ml_signal_trades(
    frame: pd.DataFrame,
    min_pred_r: float = 0.12,
    min_edge_margin: float = 0.05,
    rr_ratio: float = 3.0,
    cooldown_bars: int = 6,
    max_signals: int | None = 20,
    use_ml_volatility: bool = True,
    min_ml_range_atr: float = 0.80,
    ml_sl_multiplier: float = 2.5,
    sl_cap_h1_atr: float | None = 2.0,
    signal_bundle: dict[str, Any] | None = None,
) -> list[dict]:
    """Sinh tín hiệu giao dịch trực tiếp từ mô hình Máy học Triple-Barrier + Volatility ML."""
    df = normalize_ohlc(frame)
    if len(df) < 65:
        return []

    scores = predict_ml_signal_scores(
        df,
        signal_bundle=signal_bundle,
        use_ml_volatility=use_ml_volatility,
    )
    closes = df["close"].to_numpy(dtype=float)
    pred_b = scores["pred_r_buy"].to_numpy(dtype=float)
    pred_s = scores["pred_r_sell"].to_numpy(dtype=float)
    h1_atrs = scores["h1_atr"].to_numpy(dtype=float)
    pred_ra = scores["pred_range_atr"].to_numpy(dtype=float)
    pred_ru = scores["pred_range_usd"].to_numpy(dtype=float)
    times = df.index

    cooldown_delta = pd.Timedelta(minutes=15 * max(1, int(cooldown_bars)))
    last_sig_ts = None
    signals: list[dict] = []

    for i in range(60, len(df)):
        ts = times[i]
        if is_rollover_hour_utc(ts) or ts.hour not in range(7, 18):
            continue
        if last_sig_ts is not None and (ts - last_sig_ts) < cooldown_delta:
            continue

        ha = float(h1_atrs[i])
        sb = float(pred_b[i])
        ss = float(pred_s[i])
        if not (np.isfinite(ha) and ha > 0.0 and np.isfinite(sb) and np.isfinite(ss)):
            continue

        pa = float(pred_ra[i]) if np.isfinite(pred_ra[i]) else np.nan
        pu = float(pred_ru[i]) if np.isfinite(pred_ru[i]) else np.nan
        ml_vol_active = bool(use_ml_volatility and np.isfinite(pa) and np.isfinite(pu))
        if ml_vol_active and pa < float(min_ml_range_atr):
            continue

        side = None
        if sb >= float(min_pred_r) and (sb - ss) >= float(min_edge_margin):
            side = "BUY"
        elif ss >= float(min_pred_r) and (ss - sb) >= float(min_edge_margin):
            side = "SELL"
        else:
            continue

        base_sl = max(1.5 * ha, 2.0)
        sl_dist = max(base_sl, float(ml_sl_multiplier) * pu) if ml_vol_active else base_sl
        if sl_cap_h1_atr is not None and float(sl_cap_h1_atr) > 0.0:
            # Giới hạn trần SL tối đa theo ATR H1 để tránh 1 nến giật tin làm TP bị đẩy quá xa
            sl_dist = min(sl_dist, max(float(sl_cap_h1_atr) * ha, 2.0))
        c = float(closes[i])

        signals.append(
            {
                "time": ts.isoformat(),
                "timestamp": int(ts.timestamp()),
                "side": side,
                "pattern": "ML_RIDGE_LONG" if side == "BUY" else "ML_RIDGE_SHORT",
                "strategy": "ML_SIGNAL",
                "entry_price": round(c, 2),
                "sl_distance": round(sl_dist, 2),
                "rr_ratio": float(rr_ratio),
                "h1_atr": round(ha, 2),
                "ml_used": True,
                "ml_pred_r_buy": round(sb, 3),
                "ml_pred_r_sell": round(ss, 3),
                "ml_expected_range_usd": round(pu, 2) if ml_vol_active else None,
                "ml_expected_range_atr": round(pa, 2) if ml_vol_active else None,
                "zone_mid": round(c, 2),
                "zone_low": round(c - 0.5 * ha, 2),
                "zone_high": round(c + 0.5 * ha, 2),
                "zone_source": "ML_RIDGE_34F+VOL_ML" if ml_vol_active else "ML_RIDGE_34F",
                "zone_score": round(8.0 + min(2.0, max(sb, ss) * 4.0), 2),
                "trend": "UP" if side == "BUY" else "DOWN",
            }
        )
        last_sig_ts = ts

    return signals if max_signals is None else signals[-int(max_signals) :]


def predict_ml_signal_snapshot(
    frame: pd.DataFrame,
    min_pred_r: float = 0.12,
    min_edge_margin: float = 0.05,
    min_ml_range_atr: float = 0.80,
    use_closed_bar_only: bool = True,
    signal_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Trả về trạng thái kỳ vọng BUY/SELL mới nhất từ mô hình ML kèm giải thích top đặc trưng."""
    bundle = signal_bundle or load_or_train_ml_signal_bundle()
    df = normalize_ohlc(frame)
    target_df = df.iloc[:-1] if (use_closed_bar_only and len(df) > 65) else df
    feat_df = build_ml_signal_features(target_df)
    valid_feat = feat_df.dropna(subset=ML_SIGNAL_FEATURES + ["h1_atr"])
    if len(valid_feat) == 0:
        raise ValueError("Chưa đủ nến hợp lệ để tính điểm ML Signal")

    vol_df = predict_volatility_series(target_df)
    ts = valid_feat.index[-1]
    x_row = valid_feat.iloc[[-1]][ML_SIGNAL_FEATURES].to_numpy(dtype=float)

    sb = float(bundle["buy_reg"].predict(x_row)[0])
    ss = float(bundle["sell_reg"].predict(x_row)[0])
    vol_row = vol_df.loc[ts] if ts in vol_df.index else None
    pa = float(vol_row["pred_range_atr"]) if (vol_row is not None and np.isfinite(vol_row["pred_range_atr"])) else None
    pu = float(vol_row["pred_range_usd"]) if (vol_row is not None and np.isfinite(vol_row["pred_range_usd"])) else None

    active_session = ts.hour in range(7, 18) and not is_rollover_hour_utc(ts)
    vol_ok = pa is None or pa >= float(min_ml_range_atr)
    edge_gap = round(abs(sb - ss), 3)
    best_r = max(sb, ss)

    action = "WAIT"
    if active_session and vol_ok:
        if sb >= float(min_pred_r) and (sb - ss) >= float(min_edge_margin):
            action = "BUY"
        elif ss >= float(min_pred_r) and (ss - sb) >= float(min_edge_margin):
            action = "SELL"

    # Phân rã đóng góp tuyến tính chính xác từng đặc trưng Ridge (z_i * coef_i)
    top_drivers: list[dict[str, Any]] = []
    try:
        buy_pipe = bundle["buy_reg"]
        sell_pipe = bundle["sell_reg"]
        if hasattr(buy_pipe, "named_steps") and "scaler" in buy_pipe.named_steps and "ridge" in buy_pipe.named_steps:
            z_vec = buy_pipe.named_steps["scaler"].transform(x_row)[0]
            b_coef = buy_pipe.named_steps["ridge"].coef_
            s_coef = sell_pipe.named_steps["ridge"].coef_
            raw_vals = x_row[0]
            items = []
            for idx_f, col in enumerate(ML_SIGNAL_FEATURES):
                b_imp = float(z_vec[idx_f] * b_coef[idx_f])
                s_imp = float(z_vec[idx_f] * s_coef[idx_f])
                items.append(
                    {
                        "feature": col,
                        "label": FEATURE_VI_LABELS.get(col, col),
                        "value": round(float(raw_vals[idx_f]), 3),
                        "buy_impact_r": round(b_imp, 4),
                        "sell_impact_r": round(s_imp, 4),
                        "_score": max(abs(b_imp), abs(s_imp)),
                    }
                )
            items.sort(key=lambda d: -d["_score"])
            for d in items[:6]:
                d.pop("_score", None)
                top_drivers.append(d)
    except Exception:
        top_drivers = []

    if not active_session:
        decision_reason = f"Đứng ngoài: Ngoài khung giờ phiên thanh khoản cao (14:00–00:59 VN; hiện tại nến {ts.strftime('%H:%M')} UTC)."
    elif not vol_ok:
        decision_reason = f"Đứng ngoài: ML dự báo biên độ hẹp/sideway ({round(pa or 0.0, 2)}x ATR < ngưỡng {min_ml_range_atr}x)."
    elif action != "WAIT":
        chosen_r = sb if action == "BUY" else ss
        decision_reason = f"Kích hoạt {action}: Kỳ vọng +{chosen_r:.3f}R vượt ngưỡng +{min_pred_r}R và lệch {edge_gap:.3f}R so với chiều đối diện."
    elif best_r < float(min_pred_r):
        decision_reason = f"Chờ thêm: Chưa đủ kỳ vọng R (tốt nhất {best_r:+.3f}R < ngưỡng +{min_pred_r}R)."
    else:
        decision_reason = f"Chờ thêm: Chênh lệch BUY/SELL quá sát ({edge_gap:.3f}R < {min_edge_margin}R)."

    checklist = {
        "session_ok": bool(active_session),
        "vol_ok": bool(vol_ok),
        "edge_ok": bool(best_r >= float(min_pred_r) and edge_gap >= float(min_edge_margin)),
        "min_pred_r": float(min_pred_r),
        "min_edge_margin": float(min_edge_margin),
        "min_ml_range_atr": float(min_ml_range_atr),
        "pred_range_atr": round(pa, 2) if pa is not None else None,
        "pred_range_usd": round(pu, 2) if pu is not None else None,
        "edge_gap": edge_gap,
        "decision_reason": decision_reason,
    }

    return {
        "signal_model_version": bundle.get("version", "GOLD_SIGNAL_ML_V1"),
        "signal_trained_at": bundle.get("trained_at"),
        "based_on_closed_bar": ts.isoformat(),
        "ml_pred_r_buy": round(sb, 3),
        "ml_pred_r_sell": round(ss, 3),
        "ml_signal_action": action,
        "ml_session_active": bool(active_session),
        "ml_vol_ok": bool(vol_ok),
        "ml_signal_metrics": bundle.get("metrics", {}),
        "ml_top_drivers": top_drivers,
        "ml_checklist": checklist,
    }


def get_ml_learning_history(
    log_path: str = DEFAULT_ML_LEARNING_LOG_PATH,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Đọc nhật ký các lần tự học / cập nhật mô hình ML (mới nhất trước)."""
    if not os.path.exists(log_path):
        return []
    entries: list[dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    entries.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    entries.reverse()
    return entries[: max(1, int(limit))]


def compute_ml_forward_stats(ledger_path: str = DEFAULT_FORWARD_LEDGER_PATH) -> dict[str, Any]:
    """Thống kê hiệu suất thực tế của riêng ML_SIGNAL trong sổ Forward Paper (paper_sim.jsonl)."""
    stats = {"total": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "net_pnl_usd": 0.0, "net_r": 0.0}
    if not os.path.exists(ledger_path):
        return stats
    try:
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("event_type") not in ("PAPER_CLOSED", "FORWARD_CLOSE"):
                    continue
                if str(rec.get("strategy", "")).upper() != "ML_SIGNAL":
                    continue
                pnl = float(rec.get("net_pnl_usd", 0.0) or 0.0)
                r_val = float(rec.get("r_multiple", 0.0) or 0.0)
                stats["total"] += 1
                if pnl > 0:
                    stats["wins"] += 1
                elif pnl < 0:
                    stats["losses"] += 1
                stats["net_pnl_usd"] = round(stats["net_pnl_usd"] + pnl, 2)
                stats["net_r"] = round(stats["net_r"] + r_val, 3)
    except OSError:
        return stats
    if stats["total"] > 0:
        stats["win_rate"] = round((stats["wins"] / stats["total"]) * 100.0, 1)
    return stats


def _to_utc_ohlc_df(frame: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa DataFrame OHLC và ép DatetimeIndex về UTC thống nhất."""
    df = normalize_ohlc(frame)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_live_bars_archive(archive_path: str = DEFAULT_LIVE_BARS_ARCHIVE_PATH) -> pd.DataFrame:
    """Đọc kho nến M15 Live tích lũy (UTC)."""
    if not archive_path or not os.path.exists(archive_path):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    try:
        raw = pd.read_csv(archive_path)
    except Exception:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    if len(raw) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    time_col = next((c for c in ("timestamp", "open_time", "time") if c in raw.columns), None)
    if time_col is not None:
        raw[time_col] = pd.to_datetime(raw[time_col], utc=True, errors="coerce")
        raw = raw.dropna(subset=[time_col])
    if len(raw) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    return _to_utc_ohlc_df(raw)


def append_live_bars_archive(
    live_frame: pd.DataFrame | None,
    archive_path: str = DEFAULT_LIVE_BARS_ARCHIVE_PATH,
    max_rows: int = 8000,
    drop_last_incomplete: bool = True,
) -> dict[str, Any]:
    """Tích lũy các cây nến M15 đã đóng từ TradingView/Live vào bộ nhớ dài hạn để học liên tục."""
    if live_frame is None or len(live_frame) == 0 or not archive_path:
        existing = load_live_bars_archive(archive_path) if archive_path else pd.DataFrame()
        return {
            "total_bars": int(len(existing)),
            "added_bars": 0,
            "last_bar": existing.index[-1].isoformat() if len(existing) else None,
        }

    norm = _to_utc_ohlc_df(live_frame)
    closed_df = norm.iloc[:-1] if (drop_last_incomplete and len(norm) > 60) else norm
    existing = load_live_bars_archive(archive_path)
    prev_len = len(existing)
    if len(existing) > 0:
        combined = pd.concat([existing, closed_df], axis=0)
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = closed_df

    if max_rows > 0 and len(combined) > int(max_rows):
        combined = combined.iloc[-int(max_rows) :]

    added_bars = max(0, len(combined) - prev_len)
    if added_bars > 0 or not os.path.exists(archive_path):
        os.makedirs(os.path.dirname(archive_path), exist_ok=True)
        out_df = combined[["open", "high", "low", "close", "volume"]].copy()
        out_df.insert(0, "timestamp", combined.index.strftime("%Y-%m-%dT%H:%M:%SZ"))
        tmp_path = f"{archive_path}.tmp"
        out_df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, archive_path)

    return {
        "total_bars": int(len(combined)),
        "added_bars": int(added_bars),
        "last_bar": combined.index[-1].isoformat() if len(combined) else None,
    }


def _load_forward_trade_lessons(ledger_path: str | None) -> list[dict[str, Any]]:
    """Đọc các lệnh ML_SIGNAL đã chốt lời/lỗ thực tế trong sổ Forward Paper làm bài học phản hồi."""
    if not ledger_path or not os.path.exists(ledger_path):
        return []
    lessons: list[dict[str, Any]] = []
    try:
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("event_type") not in ("PAPER_CLOSED", "FORWARD_CLOSE"):
                    continue
                if str(rec.get("strategy", "")).upper() != "ML_SIGNAL":
                    continue
                ts_raw = rec.get("signal_time") or rec.get("closed_bar_time") or rec.get("timestamp")
                side = str(rec.get("side", "")).upper()
                if not ts_raw or side not in ("BUY", "SELL"):
                    continue
                ts_val = pd.to_datetime(ts_raw, utc=True, errors="coerce")
                if pd.isna(ts_val):
                    continue
                r_raw = float(rec.get("r_multiple", 0.0) or 0.0)
                lessons.append(
                    {
                        "timestamp": ts_val.floor("15min"),
                        "side": side,
                        "r_multiple": float(np.clip(r_raw, -2.5, 4.0)),
                    }
                )
    except OSError:
        return []
    return lessons


def retrain_live_ml_signal_bundle(
    live_frame: pd.DataFrame | None = None,
    csv_path: str = DEFAULT_GOLD_CSV,
    save_path: str = DEFAULT_ADAPTED_ML_SIGNAL_PATH,
    log_path: str = DEFAULT_ML_LEARNING_LOG_PATH,
    source_label: str = "TV_FX_IDC",
    alpha: float = 2000.0,
    trigger: str = "MANUAL",
    ledger_path: str | None = None,
    archive_path: str | None = None,
) -> dict[str, Any]:
    """Tự học bổ sung trên CSV gốc + kho nến Live tích lũy + phản hồi Forward Paper (purge > 96 nến)."""
    use_default_live_files = bool(save_path == DEFAULT_ADAPTED_ML_SIGNAL_PATH)
    eff_archive = DEFAULT_LIVE_BARS_ARCHIVE_PATH if (archive_path is None and use_default_live_files) else archive_path
    eff_ledger = DEFAULT_FORWARD_LEDGER_PATH if (ledger_path is None and use_default_live_files) else ledger_path

    frames: list[pd.DataFrame] = []
    base_bars = 0
    live_bars = 0
    archive_bars = 0
    closed_live: pd.DataFrame | None = None

    if csv_path and os.path.exists(csv_path):
        base_df = _to_utc_ohlc_df(_load_default_csv_df(csv_path))
        base_bars = len(base_df)
        frames.append(base_df)

    if live_frame is not None and len(live_frame) > 20:
        norm_live = _to_utc_ohlc_df(live_frame)
        # Bỏ cây nến cuối đang chạy dở để giữ nhân quả
        closed_live = norm_live.iloc[:-1] if len(norm_live) > 60 else norm_live
        live_bars = len(closed_live)

    if eff_archive:
        if closed_live is not None and len(closed_live) > 0:
            append_live_bars_archive(closed_live, archive_path=eff_archive, drop_last_incomplete=False)
        arch_df = load_live_bars_archive(eff_archive)
        if len(arch_df) > 0:
            archive_bars = len(arch_df)
            frames.append(arch_df)

    if closed_live is not None and len(closed_live) > 0:
        frames.append(closed_live)

    if not frames:
        raise ValueError("Không có dữ liệu lịch sử hoặc Live để huấn luyện ML")

    merged = pd.concat(frames, axis=0)
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    feat_df = build_ml_signal_features(merged)
    h1_atrs = feat_df["h1_atr"].to_numpy(dtype=float)
    r_buy, r_sell = compute_triple_barrier_labels(merged, h1_atrs=h1_atrs, rr=2.0, max_hold=96, cost_usd=0.50)

    valid_features = feat_df[ML_SIGNAL_FEATURES + ["h1_atr"]].notna().all(axis=1).to_numpy()
    active_hours = np.asarray(feat_df.index.hour.isin(range(7, 18)), dtype=bool)
    valid_labels = np.isfinite(r_buy) & np.isfinite(r_sell)
    usable_mask = valid_features & active_hours & valid_labels
    usable_idx = np.flatnonzero(usable_mask)
    if len(usable_idx) < 600:
        raise ValueError(f"Chưa đủ mẫu hợp lệ để tự học an toàn (có {len(usable_idx)}, cần >= 600)")

    # Tách tập kiểm định Walk-Forward mới nhất, ưu tiên phần Live nếu đủ dày + giữ purge > max_hold=96
    purge_gap_bars = 100
    val_count = min(max(int(len(usable_idx) * 0.08), 120), 600)
    effective_live_bars = max(live_bars, archive_bars)
    if effective_live_bars >= 400:
        val_count = min(max(effective_live_bars // 4, 120), 360)
    oos_start_pos = usable_idx[-val_count]
    oos_start_ts = feat_df.index[oos_start_pos]
    train_end_cutoff_pos = max(0, oos_start_pos - purge_gap_bars)
    train_cutoff_ts = feat_df.index[train_end_cutoff_pos]

    idx_arr = feat_df.index
    train_mask = usable_mask & np.asarray(idx_arr < train_cutoff_ts, dtype=bool)
    oos_mask = usable_mask & np.asarray(idx_arr >= oos_start_ts, dtype=bool)
    if int(train_mask.sum()) < 450:
        raise ValueError(f"Tập train sau khi purge không đủ mẫu ({int(train_mask.sum())})")

    X_train = feat_df.loc[train_mask, ML_SIGNAL_FEATURES].to_numpy(dtype=float)
    yb_train = r_buy[train_mask].copy()
    ys_train = r_sell[train_mask].copy()

    # Trọng số ưu tiên nhịp thị trường gần đây (1.0 -> 1.8) + bài học từ lệnh Forward Paper thực tế
    sample_weights = np.linspace(1.0, 1.8, len(X_train), dtype=float)
    lessons_applied = 0
    if eff_ledger:
        lessons = _load_forward_trade_lessons(eff_ledger)
        if lessons:
            train_index_utc = feat_df.index[train_mask].tz_convert("UTC")
            pos_lookup = {ts.floor("15min"): pos for pos, ts in enumerate(train_index_utc)}
            for lesson in lessons:
                pos = pos_lookup.get(lesson["timestamp"])
                if pos is None:
                    continue
                if lesson["side"] == "BUY":
                    yb_train[pos] = 0.5 * float(yb_train[pos]) + 0.5 * lesson["r_multiple"]
                else:
                    ys_train[pos] = 0.5 * float(ys_train[pos]) + 0.5 * lesson["r_multiple"]
                sample_weights[pos] = max(float(sample_weights[pos]), 2.5)
                lessons_applied += 1

    buy_reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=float(alpha)))])
    sell_reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=float(alpha)))])
    buy_reg.fit(X_train, yb_train, ridge__sample_weight=sample_weights)
    sell_reg.fit(X_train, ys_train, ridge__sample_weight=sample_weights)

    X_oos = feat_df.loc[oos_mask, ML_SIGNAL_FEATURES].to_numpy(dtype=float)
    pred_b = buy_reg.predict(X_oos)
    pred_s = sell_reg.predict(X_oos)
    rb_oos = r_buy[oos_mask]
    rs_oos = r_sell[oos_mask]

    buy_corr = float(np.corrcoef(rb_oos, pred_b)[0, 1]) if np.std(pred_b) > 1e-12 else 0.0
    sell_corr = float(np.corrcoef(rs_oos, pred_s)[0, 1]) if np.std(pred_s) > 1e-12 else 0.0

    # Kiểm thử tín hiệu trên tập OOS gần nhất (>=0.12R, chênh >=0.05R)
    sim_rs: list[float] = []
    for k in range(len(pred_b)):
        if pred_b[k] >= 0.12 and (pred_b[k] - pred_s[k]) >= 0.05:
            sim_rs.append(float(rb_oos[k]))
        elif pred_s[k] >= 0.12 and (pred_s[k] - pred_b[k]) >= 0.05:
            sim_rs.append(float(rs_oos[k]))
    oos_expectancy_r = round(float(np.mean(sim_rs)), 4) if sim_rs else 0.0
    approved = bool((np.isfinite(buy_corr) and buy_corr > 0.0) or (np.isfinite(sell_corr) and sell_corr > 0.0))

    metrics = {
        "train_rows": int(train_mask.sum()),
        "purge_cutoff": train_cutoff_ts.strftime("%Y-%m-%d"),
        "oos_start": oos_start_ts.strftime("%Y-%m-%d"),
        "alpha": float(alpha),
        "buy_base_expectancy_r": round(float(np.mean(yb_train)), 4),
        "sell_base_expectancy_r": round(float(np.mean(ys_train)), 4),
        "oos_rows": int(oos_mask.sum()),
        "oos_buy_corr": round(buy_corr, 4) if np.isfinite(buy_corr) else 0.0,
        "oos_sell_corr": round(sell_corr, 4) if np.isfinite(sell_corr) else 0.0,
        "oos_signal_trades": len(sim_rs),
        "oos_signal_expectancy_r": oos_expectancy_r,
        "base_bars": base_bars,
        "live_bars_merged": live_bars,
        "archive_bars": archive_bars,
        "forward_lessons_applied": lessons_applied,
        "last_bar_learned": merged.index[-1].isoformat(),
    }

    buy_coefs = buy_reg.named_steps["ridge"].coef_
    sell_coefs = sell_reg.named_steps["ridge"].coef_
    top_buy = sorted(zip(ML_SIGNAL_FEATURES, buy_coefs), key=lambda x: -abs(x[1]))[:6]
    top_sell = sorted(zip(ML_SIGNAL_FEATURES, sell_coefs), key=lambda x: -abs(x[1]))[:6]

    trained_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "version": "GOLD_SIGNAL_ML_ADAPTED_V1",
        "trained_at": trained_at,
        "feature_columns": ML_SIGNAL_FEATURES,
        "buy_reg": buy_reg,
        "sell_reg": sell_reg,
        "metrics": metrics,
        "top_weights": {
            "buy": {k: round(float(v), 4) for k, v in top_buy},
            "sell": {k: round(float(v), 4) for k, v in top_sell},
        },
    }

    if approved and save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(bundle, save_path)
        _BUNDLE_CACHES[os.path.abspath(save_path)] = {
            "mtime": os.path.getmtime(save_path),
            "bundle": bundle,
        }

    trig_clean = str(trigger or "MANUAL").strip().upper()
    log_entry = {
        "trained_at": trained_at,
        "source": source_label,
        "trigger": trig_clean,
        "approved": approved,
        "train_rows": metrics["train_rows"],
        "live_bars_merged": live_bars,
        "archive_bars": archive_bars,
        "forward_lessons_applied": lessons_applied,
        "oos_rows": metrics["oos_rows"],
        "oos_buy_corr": metrics["oos_buy_corr"],
        "oos_sell_corr": metrics["oos_sell_corr"],
        "oos_signal_trades": metrics["oos_signal_trades"],
        "oos_signal_expectancy_r": oos_expectancy_r,
        "last_bar_learned": metrics["last_bar_learned"],
    }
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    return {
        "ok": True,
        "approved": approved,
        "saved": bool(approved and save_path),
        "reason": (
            f"Đã tự học ({trig_clean}) trên {metrics['train_rows']:,} mẫu (+{live_bars} nến Live, {lessons_applied} bài học Forward) | OOS Corr BUY={metrics['oos_buy_corr']}, SELL={metrics['oos_sell_corr']}."
            if approved
            else "Tạm giữ nguyên model cũ do bản thử chưa vượt kiểm định tương quan OOS > 0."
        ),
        "log_entry": log_entry,
        "metrics": metrics,
        "bundle": bundle,
    }


def _default_auto_learn_state() -> dict[str, Any]:
    return {
        "enabled": True,
        "interval_minutes": 60,
        "min_new_bars": 4,
        "last_run_at": None,
        "last_learned_bar": None,
        "last_archive_bars": 0,
        "last_lessons_applied": 0,
        "last_forward_total": 0,
        "last_approved": None,
        "last_reason": None,
        "runs_count": 0,
    }


def _write_auto_learn_state(state: dict[str, Any], state_path: str) -> None:
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    tmp = f"{state_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, state_path)


def get_ml_auto_learn_state(
    state_path: str = DEFAULT_ML_AUTO_LEARN_STATE_PATH,
    archive_path: str | None = DEFAULT_LIVE_BARS_ARCHIVE_PATH,
) -> dict[str, Any]:
    """Đọc trạng thái & lịch trình Tự Học Liên Tục của mô hình ML."""
    state = _default_auto_learn_state()
    if state_path and os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                state.update(saved)
        except Exception:
            pass

    state["enabled"] = bool(state.get("enabled", True))
    state["interval_minutes"] = max(15, min(1440, int(state.get("interval_minutes", 60) or 60)))
    state["min_new_bars"] = max(1, min(96, int(state.get("min_new_bars", 4) or 4)))

    if archive_path and os.path.exists(archive_path):
        try:
            with open(archive_path, "r", encoding="utf-8") as f:
                row_count = sum(1 for _ in f) - 1
            state["archive_bars"] = max(0, row_count)
        except OSError:
            state["archive_bars"] = int(state.get("last_archive_bars", 0) or 0)
    else:
        state["archive_bars"] = int(state.get("last_archive_bars", 0) or 0)

    next_run_at = None
    seconds_until_next = 0
    if state["enabled"] and state.get("last_run_at"):
        try:
            last_dt = pd.to_datetime(state["last_run_at"], utc=True)
            next_dt = last_dt + timedelta(minutes=state["interval_minutes"])
            next_run_at = next_dt.isoformat()
            seconds_until_next = max(0, int((next_dt - datetime.now(timezone.utc)).total_seconds()))
        except Exception:
            next_run_at = None
            seconds_until_next = 0
    state["next_run_at"] = next_run_at
    state["seconds_until_next"] = seconds_until_next
    return state


def save_ml_auto_learn_config(
    enabled: bool | None = None,
    interval_minutes: int | None = None,
    min_new_bars: int | None = None,
    state_path: str = DEFAULT_ML_AUTO_LEARN_STATE_PATH,
    archive_path: str | None = DEFAULT_LIVE_BARS_ARCHIVE_PATH,
) -> dict[str, Any]:
    """Lưu cấu hình BẬT/TẮT và chu kỳ phút của chế độ Tự Học Liên Tục."""
    state = get_ml_auto_learn_state(state_path=state_path, archive_path=None)
    if enabled is not None:
        state["enabled"] = bool(enabled)
    if interval_minutes is not None:
        state["interval_minutes"] = max(15, min(1440, int(interval_minutes)))
    if min_new_bars is not None:
        state["min_new_bars"] = max(1, min(96, int(min_new_bars)))
    state.pop("archive_bars", None)
    state.pop("next_run_at", None)
    state.pop("seconds_until_next", None)
    _write_auto_learn_state(state, state_path)
    return get_ml_auto_learn_state(state_path=state_path, archive_path=archive_path)


def maybe_run_continuous_ml_learning(
    live_frame: pd.DataFrame | None = None,
    source_label: str = "TV_FX_IDC",
    force: bool = False,
    state_path: str = DEFAULT_ML_AUTO_LEARN_STATE_PATH,
    csv_path: str = DEFAULT_GOLD_CSV,
    save_path: str = DEFAULT_ADAPTED_ML_SIGNAL_PATH,
    log_path: str = DEFAULT_ML_LEARNING_LOG_PATH,
    archive_path: str = DEFAULT_LIVE_BARS_ARCHIVE_PATH,
    ledger_path: str = DEFAULT_FORWARD_LEDGER_PATH,
) -> dict[str, Any]:
    """Tích lũy nến Live và tự động chạy Walk-Forward retrain khi đến chu kỳ + có đủ nến mới."""
    if live_frame is not None and len(live_frame) > 20 and archive_path:
        try:
            append_live_bars_archive(live_frame, archive_path=archive_path, drop_last_incomplete=True)
        except Exception:
            pass

    if not _AUTO_LEARN_LOCK.acquire(blocking=False):
        return {
            "ok": True,
            "triggered": False,
            "skipped": True,
            "reason": "Đang có tiến trình Tự Học ML chạy song song.",
            "state": get_ml_auto_learn_state(state_path=state_path, archive_path=archive_path),
        }

    try:
        state = get_ml_auto_learn_state(state_path=state_path, archive_path=archive_path)
        if not force and not state["enabled"]:
            return {
                "ok": True,
                "triggered": False,
                "skipped": True,
                "reason": "Chế độ Tự Học Liên Tục đang TẮT.",
                "state": state,
            }

        now_utc = datetime.now(timezone.utc)
        if not force and state.get("last_run_at"):
            try:
                last_dt = pd.to_datetime(state["last_run_at"], utc=True)
                elapsed_sec = (now_utc - last_dt).total_seconds()
                need_sec = float(state["interval_minutes"]) * 60.0
                if elapsed_sec < need_sec:
                    return {
                        "ok": True,
                        "triggered": False,
                        "skipped": True,
                        "reason": f"Chưa tới chu kỳ tiếp theo ({int(need_sec - elapsed_sec)}s nữa).",
                        "state": state,
                    }
            except Exception:
                pass

        eff_live = live_frame
        if eff_live is None and save_path == DEFAULT_ADAPTED_ML_SIGNAL_PATH:
            try:
                from collector.gold_realtime_feed import fetch_live_gold_m15

                eff_live, fetched_label = fetch_live_gold_m15(source=source_label, limit=1200)
                source_label = fetched_label
            except Exception:
                eff_live = None

        fwd_stats = compute_ml_forward_stats(ledger_path=ledger_path) if ledger_path else {"total": 0}
        if not force and state.get("last_learned_bar") and eff_live is not None and len(eff_live) > 20:
            try:
                norm_live = _to_utc_ohlc_df(eff_live)
                closed_live = norm_live.iloc[:-1] if len(norm_live) > 60 else norm_live
                last_bar_dt = pd.to_datetime(state["last_learned_bar"], utc=True)
                new_bars_count = int((closed_live.index > last_bar_dt).sum())
                new_lessons = int(fwd_stats.get("total", 0) or 0) - int(state.get("last_forward_total", 0) or 0)
                if new_bars_count < int(state["min_new_bars"]) and new_lessons <= 0:
                    return {
                        "ok": True,
                        "triggered": False,
                        "skipped": True,
                        "reason": f"Mới có {new_bars_count} nến M15 mới (< {state['min_new_bars']}) và chưa có lệnh đóng mới.",
                        "state": state,
                    }
            except Exception:
                pass

        res = retrain_live_ml_signal_bundle(
            live_frame=eff_live,
            csv_path=csv_path,
            save_path=save_path,
            log_path=log_path,
            source_label=source_label,
            trigger="MANUAL" if force else "AUTO",
            ledger_path=ledger_path,
            archive_path=archive_path,
        )
        new_state = {
            "enabled": state["enabled"],
            "interval_minutes": state["interval_minutes"],
            "min_new_bars": state["min_new_bars"],
            "last_run_at": now_utc.isoformat(),
            "last_learned_bar": res["metrics"]["last_bar_learned"],
            "last_archive_bars": res["metrics"].get("archive_bars", 0),
            "last_lessons_applied": res["metrics"].get("forward_lessons_applied", 0),
            "last_forward_total": int(fwd_stats.get("total", 0) or 0),
            "last_approved": bool(res["approved"]),
            "last_reason": str(res["reason"]),
            "runs_count": int(state.get("runs_count", 0) or 0) + 1,
        }
        _write_auto_learn_state(new_state, state_path)
        return {
            "ok": True,
            "triggered": True,
            "skipped": False,
            "approved": res["approved"],
            "saved": res["saved"],
            "reason": res["reason"],
            "log_entry": res["log_entry"],
            "metrics": res["metrics"],
            "state": get_ml_auto_learn_state(state_path=state_path, archive_path=archive_path),
        }
    finally:
        _AUTO_LEARN_LOCK.release()
