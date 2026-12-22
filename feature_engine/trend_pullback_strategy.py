"""Chiến lược Giao dịch Vàng XAUUSD đã kiểm chứng Edge dương 2 năm (2024 IS & 2025 OOS).

Hai bộ sinh tín hiệu hoàn toàn nhân quả (No-Lookahead):
1. `find_mtf_trend_pullback_signals` (Chiến lược Chính — MTF M15 + H1 + H4 Trend Pullback):
   - Khung vĩ mô H4 (chỉ dùng nến H4 đã đóng): EMA(20) > EMA(50) cho BUY, < cho SELL.
   - Khung cấu trúc H1 (chỉ dùng nến H1 đã đóng): EMA(9) > EMA(21) > EMA(55), Close > EMA(55),
     và độ dốc EMA(21) dương (so với 3 nến H1 trước) cho BUY (đối xứng cho SELL).
   - Khung vào lệnh M15 (giờ thanh khoản London/NY 07:00–17:59 UTC, tránh rollover 21–22h UTC):
     Giá hồi về chạm EMA(20) M15 trong 2 nến gần nhất nhưng giữ được vùng EMA(50) - 0.3 * ATR_H1,
     sau đó đóng cửa phá đỉnh/đáy 6 nến M15 gần nhất theo hướng xu hướng chính.
   - Quản trị lệnh: SL = 1.5 * ATR(14)_H1, TP = 2.5R (max hold 72 nến M15 = 18 giờ).

2. `find_h1_donchian_trail_signals` (Chiến lược Bổ trợ — H1 Donchian 20 + H4 Alignment + Trailing):
   - Đồng thuận H4 EMA(20) vs EMA(50) + H1 EMA(20) vs EMA(50).
   - Phá vỡ đỉnh/đáy 20 nến H1 trước đó (ngoài giờ rollover).
   - SL = 2.0 * ATR(14)_H1, hòa vốn tại +1.2R, Chandelier Trailing 2.0 * ATR_H1 sau +1.0R.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ai_engine.short_term_forecast import predict_volatility_series
from common.quant_formulas import (
    compute_atr,
    compute_ema,
    infer_bar_timedelta,
    is_rollover_hour_utc,
)
from feature_engine.support_resistance import normalize_ohlc, resample_ohlc


def _causal_higher_tf_context(m15_df: pd.DataFrame) -> pd.DataFrame:
    """Tính trạng thái H1 và H4 hoàn toàn nhân quả, chỉ phát tín hiệu SAU KHI nến khung lớn đóng cửa."""
    h1 = resample_ohlc(m15_df, "1h", drop_incomplete=False)
    h4 = resample_ohlc(m15_df, "4h", drop_incomplete=False)

    # Khung H1: chỉ khả dụng tại open_time + 1 giờ
    h1_ef = compute_ema(h1["close"], 9, min_periods=9)
    h1_em = compute_ema(h1["close"], 21, min_periods=21)
    h1_es = compute_ema(h1["close"], 55, min_periods=35)
    h1_atr = compute_atr(h1, 14)

    h1_up = (
        (h1_ef > h1_em)
        & (h1_em > h1_es)
        & (h1["close"] > h1_es)
        & (h1_em > h1_em.shift(3))
    ).fillna(False)
    h1_dn = (
        (h1_ef < h1_em)
        & (h1_em < h1_es)
        & (h1["close"] < h1_es)
        & (h1_em < h1_em.shift(3))
    ).fillna(False)

    h1_ready = pd.DataFrame(
        {
            # Dùng .to_numpy() để tránh pandas tự align Series theo index cũ làm lộ dữ liệu tương lai
            "h1_up": h1_up.to_numpy(dtype=bool),
            "h1_dn": h1_dn.to_numpy(dtype=bool),
            "h1_atr": h1_atr.to_numpy(dtype=float),
        },
        index=h1.index + pd.Timedelta(hours=1),
    ).reindex(m15_df.index, method="ffill")

    # Khung H4: chỉ khả dụng tại open_time + 4 giờ (min_periods=20 để hoạt động cả khi tail live ngắn)
    if len(h4) >= 20:
        h4_e20 = compute_ema(h4["close"], 20, min_periods=15)
        h4_e50 = compute_ema(h4["close"], 50, min_periods=20)
        h4_ready = pd.DataFrame(
            {
                "h4_up": (h4_e20 > h4_e50).fillna(False).to_numpy(dtype=bool),
                "h4_dn": (h4_e20 < h4_e50).fillna(False).to_numpy(dtype=bool),
            },
            index=h4.index + pd.Timedelta(hours=4),
        ).reindex(m15_df.index, method="ffill")
    else:
        # Fallback khi mẫu dữ liệu ngắn hơn 20 nến H4 (< ~3.3 ngày): dùng H1 alignment
        h4_ready = pd.DataFrame(
            {"h4_up": True, "h4_dn": True},
            index=m15_df.index,
        )

    out = pd.concat([h1_ready, h4_ready], axis=1)
    out["h1_up"] = out["h1_up"].fillna(False).astype(bool)
    out["h1_dn"] = out["h1_dn"].fillna(False).astype(bool)
    out["h4_up"] = out["h4_up"].fillna(False).astype(bool)
    out["h4_dn"] = out["h4_dn"].fillna(False).astype(bool)
    return out


def find_mtf_trend_pullback_signals(
    frame: pd.DataFrame,
    sl_h1_atr: float = 1.5,
    rr_ratio: float = 2.5,
    donchian_n: int = 6,
    active_hours_utc: tuple[int, ...] = tuple(range(7, 18)),
    cooldown_bars: int = 6,
    max_signals: int | None = 20,
    require_h4_alignment: bool = True,
    use_ml_volatility: bool = True,
    min_ml_range_atr: float = 0.80,
    ml_sl_multiplier: float = 2.5,
) -> list[dict]:
    """Sinh tín hiệu MTF M15+H1+H4 Trend Pullback tích hợp ML Volatility (100% nhân quả).

    Khi `use_ml_volatility=True` (mặc định):
    - Dùng mô hình `GOLD_VOLATILITY_ML_V3` dự báo biên độ nến kế tiếp (`pred_range_atr`, `pred_range_usd`).
    - Lọc bỏ nến quá ảm đạm (`pred_range_atr < min_ml_range_atr`) để tránh đi ngang kẹt spread.
    - Mở rộng sàn SL thích ứng: `sl_distance = max(1.5 * ATR_H1, 2.5 * pred_range_usd)` khi ML cảnh báo sắp giật mạnh.
    """
    df = normalize_ohlc(frame)
    if len(df) < 65:
        return []

    step = infer_bar_timedelta(df.index)
    if step >= pd.Timedelta(hours=1):
        # Khi gọi trên khung H1/H4 không có dữ liệu M15 gốc: chuyển sang H1 Donchian Trail
        return find_h1_donchian_trail_signals(
            df,
            lookback=20,
            sl_atr=2.0,
            max_signals=max_signals,
        )

    ctx = _causal_higher_tf_context(df)
    e20 = compute_ema(df["close"], 20, min_periods=20)
    e50 = compute_ema(df["close"], 50, min_periods=35)
    hi_n = df["high"].shift(1).rolling(int(donchian_n)).max()
    lo_n = df["low"].shift(1).rolling(int(donchian_n)).min()

    ml_vol_df = None
    if use_ml_volatility:
        try:
            ml_vol_df = predict_volatility_series(df)
        except Exception:
            ml_vol_df = None

    ml_range_atr = (
        ml_vol_df["pred_range_atr"].to_numpy(dtype=float) if ml_vol_df is not None else np.full(len(df), np.nan)
    )
    ml_range_usd = (
        ml_vol_df["pred_range_usd"].to_numpy(dtype=float) if ml_vol_df is not None else np.full(len(df), np.nan)
    )

    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    e20_arr = e20.to_numpy(dtype=float)
    e50_arr = e50.to_numpy(dtype=float)
    hi_arr = hi_n.to_numpy(dtype=float)
    lo_arr = lo_n.to_numpy(dtype=float)

    h1_up = ctx["h1_up"].to_numpy(dtype=bool)
    h1_dn = ctx["h1_dn"].to_numpy(dtype=bool)
    h4_up = ctx["h4_up"].to_numpy(dtype=bool)
    h4_dn = ctx["h4_dn"].to_numpy(dtype=bool)
    h1_atr = ctx["h1_atr"].to_numpy(dtype=float)

    times = df.index
    cooldown_delta = step * int(max(1, cooldown_bars))
    last_sig_ts = None
    signals: list[dict] = []

    for i in range(60, len(df)):
        ts = times[i]
        if active_hours_utc and int(ts.hour) not in active_hours_utc:
            continue
        if is_rollover_hour_utc(ts):
            continue
        if last_sig_ts is not None and (ts - last_sig_ts) < cooldown_delta:
            continue

        ha = float(h1_atr[i]) if np.isfinite(h1_atr[i]) else np.nan
        if not np.isfinite(ha) or ha <= 0:
            continue
        if not (np.isfinite(e20_arr[i - 1]) and np.isfinite(e50_arr[i - 1])):
            continue

        pred_atr = float(ml_range_atr[i]) if np.isfinite(ml_range_atr[i]) else np.nan
        pred_usd = float(ml_range_usd[i]) if np.isfinite(ml_range_usd[i]) else np.nan
        ml_active = bool(use_ml_volatility and np.isfinite(pred_atr) and np.isfinite(pred_usd))
        if ml_active and pred_atr < float(min_ml_range_atr):
            continue

        c = float(closes[i])
        base_sl = max(float(sl_h1_atr) * ha, 2.0)
        sl_dist = max(base_sl, float(ml_sl_multiplier) * pred_usd) if ml_active else base_sl

        buy_htf = bool(h1_up[i]) and (bool(h4_up[i]) if require_h4_alignment else True)
        sell_htf = bool(h1_dn[i]) and (bool(h4_dn[i]) if require_h4_alignment else True)

        side = None
        pattern = None
        if buy_htf and np.isfinite(hi_arr[i]):
            touched_e20 = min(lows[i - 1], lows[i - 2]) <= e20_arr[i - 1]
            held_e50 = lows[i - 1] > (e50_arr[i - 1] - 0.3 * ha)
            if touched_e20 and held_e50 and c > hi_arr[i]:
                side = "BUY"
                pattern = "MTF_PULLBACK_ML_LONG" if ml_active else "MTF_PULLBACK_LONG"
        elif sell_htf and np.isfinite(lo_arr[i]):
            touched_e20 = max(highs[i - 1], highs[i - 2]) >= e20_arr[i - 1]
            held_e50 = highs[i - 1] < (e50_arr[i - 1] + 0.3 * ha)
            if touched_e20 and held_e50 and c < lo_arr[i]:
                side = "SELL"
                pattern = "MTF_PULLBACK_ML_SHORT" if ml_active else "MTF_PULLBACK_SHORT"

        if side is None:
            continue

        signals.append(
            {
                "time": ts.isoformat(),
                "timestamp": int(ts.timestamp()),
                "side": side,
                "pattern": pattern,
                "strategy": "MTF_TREND_PULLBACK",
                "entry_price": round(c, 2),
                "sl_distance": round(sl_dist, 2),
                "rr_ratio": float(rr_ratio),
                "h1_atr": round(ha, 2),
                "ml_used": ml_active,
                "ml_expected_range_usd": round(pred_usd, 2) if ml_active else None,
                "ml_expected_range_atr": round(pred_atr, 2) if ml_active else None,
                "zone_mid": round(float(e20_arr[i]), 2),
                "zone_low": round(float(min(e20_arr[i], e50_arr[i])), 2),
                "zone_high": round(float(max(e20_arr[i], e50_arr[i])), 2),
                "zone_source": "H4+H1_EMA+ML_VOL" if ml_active else "H4+H1_EMA_TREND",
                "zone_score": 9.0 if ml_active else 8.5,
                "trend": "UP" if side == "BUY" else "DOWN",
            }
        )
        last_sig_ts = ts

    return signals if max_signals is None else signals[-int(max_signals) :]


def find_h1_donchian_trail_signals(
    frame: pd.DataFrame,
    lookback: int = 20,
    sl_atr: float = 2.0,
    cooldown_bars: int = 4,
    max_signals: int | None = 20,
    require_h4_alignment: bool = True,
) -> list[dict]:
    """Sinh tín hiệu H1 Donchian 20 Breakout + H4 Alignment (dùng Chandelier Trail 2.0 ATR)."""
    df = normalize_ohlc(frame)
    step = infer_bar_timedelta(df.index)
    h1 = resample_ohlc(df, "1h", drop_incomplete=False) if step < pd.Timedelta(hours=1) else df
    if len(h1) < max(int(lookback), 50) + 2:
        return []

    atr14 = compute_atr(h1, 14)
    ef = compute_ema(h1["close"], 20, min_periods=20)
    es = compute_ema(h1["close"], 50, min_periods=35)
    hi = h1["high"].shift(1).rolling(int(lookback)).max()
    lo = h1["low"].shift(1).rolling(int(lookback)).min()

    if require_h4_alignment:
        h4 = resample_ohlc(h1, "4h", drop_incomplete=False)
        if len(h4) >= 20:
            h4_e20 = compute_ema(h4["close"], 20, min_periods=15)
            h4_e50 = compute_ema(h4["close"], 50, min_periods=20)
            h4_ready = pd.DataFrame(
                {
                    "h4_up": (h4_e20 > h4_e50).fillna(False).to_numpy(dtype=bool),
                    "h4_dn": (h4_e20 < h4_e50).fillna(False).to_numpy(dtype=bool),
                },
                index=h4.index + pd.Timedelta(hours=4),
            ).reindex(h1.index, method="ffill")
            h4_up = h4_ready["h4_up"].fillna(False).to_numpy(dtype=bool)
            h4_dn = h4_ready["h4_dn"].fillna(False).to_numpy(dtype=bool)
        else:
            h4_up = np.ones(len(h1), dtype=bool)
            h4_dn = np.ones(len(h1), dtype=bool)
    else:
        h4_up = np.ones(len(h1), dtype=bool)
        h4_dn = np.ones(len(h1), dtype=bool)

    closes = h1["close"].to_numpy(dtype=float)
    atrs = atr14.to_numpy(dtype=float)
    ef_arr = ef.to_numpy(dtype=float)
    es_arr = es.to_numpy(dtype=float)
    hi_arr = hi.to_numpy(dtype=float)
    lo_arr = lo.to_numpy(dtype=float)
    times = h1.index

    cooldown_delta = pd.Timedelta(hours=int(max(1, cooldown_bars)))
    last_sig_ts = None
    signals: list[dict] = []

    start_i = max(int(lookback), 50) + 1
    for i in range(start_i, len(h1)):
        ts = times[i]
        if is_rollover_hour_utc(ts):
            continue
        if last_sig_ts is not None and (ts - last_sig_ts) < cooldown_delta:
            continue
        a = float(atrs[i])
        if not np.isfinite(a) or a <= 0:
            continue
        if not (np.isfinite(ef_arr[i]) and np.isfinite(es_arr[i])):
            continue

        c = float(closes[i])
        sl_dist = max(float(sl_atr) * a, 2.5)
        side = None
        pattern = None
        if np.isfinite(hi_arr[i]) and c > hi_arr[i] and ef_arr[i] > es_arr[i] and h4_up[i]:
            side = "BUY"
            pattern = "H1_DONCHIAN20_LONG"
        elif np.isfinite(lo_arr[i]) and c < lo_arr[i] and ef_arr[i] < es_arr[i] and h4_dn[i]:
            side = "SELL"
            pattern = "H1_DONCHIAN20_SHORT"

        if side is None:
            continue

        signals.append(
            {
                "time": ts.isoformat(),
                "timestamp": int(ts.timestamp()),
                "side": side,
                "pattern": pattern,
                "strategy": "H1_DONCHIAN_TRAIL",
                "entry_price": round(c, 2),
                "sl_distance": round(sl_dist, 2),
                "rr_ratio": 2.5,
                "h1_atr": round(a, 2),
                "zone_mid": round(float(hi_arr[i] if side == "BUY" else lo_arr[i]), 2),
                "zone_low": round(float(lo_arr[i]) if np.isfinite(lo_arr[i]) else c, 2),
                "zone_high": round(float(hi_arr[i]) if np.isfinite(hi_arr[i]) else c, 2),
                "zone_source": "H4_TREND+DONCHIAN20",
                "zone_score": 8.5,
                "trend": "UP" if side == "BUY" else "DOWN",
            }
        )
        last_sig_ts = ts

    return signals if max_signals is None else signals[-int(max_signals) :]
