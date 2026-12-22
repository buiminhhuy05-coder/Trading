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

import os
from datetime import datetime, timezone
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
    """Trả về trạng thái kỳ vọng BUY/SELL mới nhất từ mô hình ML cho Dashboard/Briefing."""
    bundle = signal_bundle or load_or_train_ml_signal_bundle()
    df = normalize_ohlc(frame)
    target_df = df.iloc[:-1] if (use_closed_bar_only and len(df) > 65) else df
    scores = predict_ml_signal_scores(target_df, signal_bundle=bundle, use_ml_volatility=True)
    valid = scores.dropna(subset=["pred_r_buy", "pred_r_sell", "h1_atr"])
    if len(valid) == 0:
        raise ValueError("Chưa đủ nến hợp lệ để tính điểm ML Signal")

    ts = valid.index[-1]
    row = valid.iloc[-1]
    sb = float(row["pred_r_buy"])
    ss = float(row["pred_r_sell"])
    pa = float(row["pred_range_atr"]) if np.isfinite(row["pred_range_atr"]) else None
    active_session = ts.hour in range(7, 18) and not is_rollover_hour_utc(ts)
    vol_ok = pa is None or pa >= float(min_ml_range_atr)

    action = "WAIT"
    if active_session and vol_ok:
        if sb >= float(min_pred_r) and (sb - ss) >= float(min_edge_margin):
            action = "BUY"
        elif ss >= float(min_pred_r) and (ss - sb) >= float(min_edge_margin):
            action = "SELL"

    return {
        "signal_model_version": bundle.get("version", "GOLD_SIGNAL_ML_V1"),
        "based_on_closed_bar": ts.isoformat(),
        "ml_pred_r_buy": round(sb, 3),
        "ml_pred_r_sell": round(ss, 3),
        "ml_signal_action": action,
        "ml_session_active": bool(active_session),
        "ml_vol_ok": bool(vol_ok),
        "ml_signal_metrics": bundle.get("metrics", {}),
    }
