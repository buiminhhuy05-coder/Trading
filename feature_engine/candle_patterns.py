"""Module nhận diện mẫu nến đảo chiều có ngữ cảnh CHỐNG LOOKAHEAD (No-Lookahead Contextual Patterns).

Các chuẩn sửa logic cốt lõi:
1. Chống xung đột mẫu nến: `BULL_ENGULFING` không thể là Shooting Star (`bear_pin` / râu trên > 45%),
   `BEAR_ENGULFING` không thể là Hammer (`bull_pin` / râu dưới > 45%).
2. Role Reversal chuẩn xác (chống BUY vào Kháng cự / SELL vào Hỗ trợ):
   - Hỗ trợ gốc (`swing_low`, `PDL`) yêu cầu nến đóng cửa >= mức hỗ trợ (`lvl <= close`).
   - Đỉnh cản đảo vai trò (`flipped_R`, `PDH_flipped`) CHỈ hợp lệ khi `lvl < close` VÀ đã có ít nhất
     1 cây nến trước đó (`conf_idx <= m < i`) đóng cửa phá vỡ thực sự lên trên (`close[m] > lvl + 0.15*ATR`).
   - Đối xứng cho SELL (`flipped_S`, `PDL_flipped`).
3. Bỏ qua ngày Sunday stub khi tạo `prev_day_map` (PDH/PDL).
4. EMA200 có `min_periods=200` (tránh tín hiệu giả khi chưa đủ 200 nến), hỗ trợ xu hướng khung lớn H4
   (tính causal) và cooldown tỷ lệ theo khung thời gian.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common.quant_formulas import (
    compute_adx,
    compute_atr,
    compute_ema,
    filter_full_trading_days,
    infer_bar_timedelta,
    is_rollover_hour_utc,
)
from feature_engine.support_resistance import normalize_ohlc, resample_ohlc


def detect_raw_candle_patterns(frame: pd.DataFrame) -> pd.DataFrame:
    """Đánh dấu Hammer/Pinbar tăng, Shooting Star/Pinbar giảm và Engulfing không xung đột chiều."""
    df = normalize_ohlc(frame).copy()
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    atr = compute_atr(df, period=14)
    df["atr"] = atr
    df["ema50"] = compute_ema(c, span=50, min_periods=20)
    df["ema200"] = compute_ema(c, span=200, min_periods=200)

    body = (c - o).abs()
    rng = (h - l).replace(0.0, np.nan)
    up_wick = h - np.maximum(o, c)
    lo_wick = np.minimum(o, c) - l
    meaningful_size = (h - l) >= 0.75 * atr

    bull_pin = (lo_wick >= 2.0 * body) & (up_wick <= 0.30 * rng) & meaningful_size
    bear_pin = (up_wick >= 2.0 * body) & (lo_wick <= 0.30 * rng) & meaningful_size

    prev_o, prev_c, prev_body = o.shift(1), c.shift(1), body.shift(1)
    bull_engulf = (
        (c > o)
        & (prev_c < prev_o)
        & (c >= prev_o)
        & (o <= prev_c)
        & (body > 1.05 * prev_body)
        & (~bear_pin)
        & (up_wick <= 0.45 * rng)
        & meaningful_size
    )
    bear_engulf = (
        (c < o)
        & (prev_c > prev_o)
        & (c <= prev_o)
        & (o >= prev_c)
        & (body > 1.05 * prev_body)
        & (~bull_pin)
        & (lo_wick <= 0.45 * rng)
        & meaningful_size
    )

    df["bull_pin"] = bull_pin.fillna(False)
    df["bear_pin"] = bear_pin.fillna(False)
    df["bull_engulf"] = bull_engulf.fillna(False)
    df["bear_engulf"] = bear_engulf.fillna(False)

    pattern = np.select(
        [
            df["bull_engulf"],
            df["bull_pin"],
            df["bear_engulf"],
            df["bear_pin"],
        ],
        [
            "BULL_ENGULFING",
            "BULL_PINBAR",
            "BEAR_ENGULFING",
            "BEAR_PINBAR",
        ],
        default="",
    )
    df["pattern"] = pattern
    df["pattern_side"] = np.select(
        [df["bull_engulf"] | df["bull_pin"], df["bear_engulf"] | df["bear_pin"]],
        ["BUY", "SELL"],
        default="HOLD",
    )
    return df


def _precompute_causal_levels(
    df: pd.DataFrame,
    pivot_k: int = 3,
) -> tuple[list[tuple[int, float, str]], list[tuple[int, float, str]], dict]:
    """Tính sẵn danh sách đỉnh/đáy swing gắn chỉ số xác nhận (`confirmed_idx = j + k`) và PDH/PDL theo ngày đầy đủ."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)

    swing_highs: list[tuple[int, float, str]] = []
    swing_lows: list[tuple[int, float, str]] = []

    if n >= 2 * pivot_k + 1:
        for j in range(pivot_k, n - pivot_k):
            win_h = highs[j - pivot_k : j + pivot_k + 1]
            win_l = lows[j - pivot_k : j + pivot_k + 1]
            if int(np.argmax(win_h)) == pivot_k and highs[j] > np.min(win_h):
                swing_highs.append((j + pivot_k, float(highs[j]), "swing_high"))
            if int(np.argmin(win_l)) == pivot_k and lows[j] < np.max(win_l):
                swing_lows.append((j + pivot_k, float(lows[j]), "swing_low"))

    # Chỉ dùng các ngày giao dịch đầy đủ (bỏ qua Sunday stub) cho PDH/PDL — đảm bảo hoàn toàn nhân quả theo ngày
    full_d1 = filter_full_trading_days(df, min_hours_span=6.0)
    full_dates = [(idx.date(), float(row["high"]), float(row["low"])) for idx, row in full_d1.iterrows()]

    all_dates = sorted(set(df.index.date))
    prev_day_map: dict = {}
    ptr = -1
    for d in all_dates:
        while (ptr + 1) < len(full_dates) and full_dates[ptr + 1][0] < d:
            ptr += 1
        if ptr >= 0:
            _, pdh, pdl = full_dates[ptr]
            prev_day_map[d] = (pdh, pdl)

    return swing_highs, swing_lows, prev_day_map


def _compute_causal_htf_trend(df: pd.DataFrame) -> pd.Series | None:
    """Tính xu hướng khung lớn H4 (EMA20 >= EMA50 trên H4 đã đóng) ánh xạ nhân quả về từng nến gốc."""
    step = infer_bar_timedelta(df.index)
    if step >= pd.Timedelta(hours=4) or len(df) < 120:
        return None
    h4 = resample_ohlc(df, "4h", drop_incomplete=False)
    if len(h4) < 55:
        return None
    h4_ema20 = compute_ema(h4["close"], span=20, min_periods=20)
    h4_ema50 = compute_ema(h4["close"], span=50, min_periods=50)
    # Chỉ biết trạng thái nến H4 SAU KHI đóng cửa (open_time + 4h) -> chống lookahead tuyệt đối
    h4_ready_time = h4.index + pd.Timedelta(hours=4)
    htf_up = pd.Series(
        np.where(h4_ema50.notna(), h4_ema20 >= h4_ema50, np.nan),
        index=h4_ready_time,
    ).dropna()
    if len(htf_up) == 0:
        return None
    return htf_up.reindex(df.index, method="ffill")


def find_contextual_signals(
    frame: pd.DataFrame,
    sr_map: dict | None = None,
    require_trend_alignment: bool = True,
    touch_tolerance_atr: float = 0.25,
    max_signals: int | None = 20,
    pivot_k: int = 3,
    lookback_bars: int = 120,
    cooldown_bars: int = 6,
    block_rollover_utc: bool = False,
    require_htf_trend: bool = False,
) -> list[dict]:
    """Lọc các tín hiệu nến đảo chiều chạm vùng Hỗ trợ / Kháng cự ĐÃ XÁC NHẬN TRƯỚC ĐÓ (100% causal).

    - `max_signals=None`: trả về toàn bộ lịch sử tín hiệu (dùng cho backtest 2 năm).
    - `block_rollover_utc=True`: loại bỏ tín hiệu rơi vào khung giờ giãn spread 21:00–22:59 UTC.
    - `require_htf_trend=True`: yêu cầu đồng thuận xu hướng H4 (EMA20 vs EMA50 của nến H4 đã đóng).
    """
    df = detect_raw_candle_patterns(frame)
    swing_highs, swing_lows, prev_day_map = _precompute_causal_levels(df, pivot_k=pivot_k)
    htf_trend = _compute_causal_htf_trend(df) if require_htf_trend else None

    step = infer_bar_timedelta(df.index)
    cooldown_delta = max(pd.Timedelta(hours=2), step * int(max(1, cooldown_bars)))

    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float)
    ema50s = df["ema50"].to_numpy(dtype=float)
    ema200s = df["ema200"].to_numpy(dtype=float)
    patterns = df["pattern"].to_numpy()
    sides = df["pattern_side"].to_numpy()
    times = df.index

    signals: list[dict] = []
    last_signal_ts = None

    start_idx = max(20, 2 * pivot_k + 1)
    for i in range(start_idx, len(df)):
        side = sides[i]
        if side not in ("BUY", "SELL"):
            continue

        ts = times[i]
        if block_rollover_utc and is_rollover_hour_utc(ts):
            continue

        if last_signal_ts is not None and (ts - last_signal_ts) < cooldown_delta:
            continue

        atr_val = float(atrs[i]) if np.isfinite(atrs[i]) and atrs[i] > 0 else 4.0
        pad = touch_tolerance_atr * atr_val
        break_margin = 0.15 * atr_val
        close_i = float(closes[i])
        low_i = float(lows[i])
        high_i = float(highs[i])

        # Xu hướng nội bộ: ưu tiên EMA50 vs EMA200 khi đủ 200 nến; fallback sang độ dốc EMA50 khi dữ liệu ngắn
        if np.isfinite(ema200s[i]) and np.isfinite(ema50s[i]):
            trend_up = bool(ema50s[i] >= ema200s[i])
        elif np.isfinite(ema50s[i]) and i >= 8 and np.isfinite(ema50s[i - 8]):
            trend_up = bool(ema50s[i] >= ema50s[i - 8])
        else:
            trend_up = bool(close_i >= closes[max(0, i - 10)])

        if require_htf_trend and htf_trend is not None:
            htf_val = htf_trend.iloc[i]
            if pd.notna(htf_val):
                htf_is_up = bool(htf_val)
                if (side == "BUY" and not htf_is_up) or (side == "SELL" and htf_is_up):
                    continue

        min_confirmed_idx = max(0, i - lookback_bars)
        pd_levels = prev_day_map.get(ts.date())

        if side == "BUY":
            if require_trend_alignment and not trend_up:
                continue

            # 1) Hỗ trợ gốc (swing_low): phải đã xác nhận <= i và nến đóng cửa >= mức hỗ trợ (không đâm thủng)
            causal_supports: list[tuple[float, str]] = [
                (lvl, src)
                for conf_idx, lvl, src in swing_lows
                if min_confirmed_idx <= conf_idx <= i and lvl <= close_i
            ]
            # 2) Đảo vai trò (flipped_R): CHỈ hợp lệ khi lvl < close_i VÀ đã có ít nhất 1 nến đóng cửa vượt qua lvl trước i
            for conf_idx, lvl, _ in swing_highs:
                if min_confirmed_idx <= conf_idx < i and lvl < close_i:
                    if np.any(closes[conf_idx:i] > (lvl + break_margin)):
                        causal_supports.append((lvl, "flipped_R"))

            if pd_levels is not None:
                pdh, pdl = pd_levels
                if pdl <= close_i:
                    causal_supports.append((pdl, "PDL"))
                if pdh < close_i and np.any(closes[min_confirmed_idx:i] > (pdh + break_margin)):
                    causal_supports.append((pdh, "PDH_flipped"))

            matched = [(lvl, src) for lvl, src in causal_supports if abs(low_i - lvl) <= pad]
            if not matched:
                continue
            zone_lvl, zone_src = min(matched, key=lambda x: abs(low_i - x[0]))
            zone_low = round(zone_lvl - 0.15 * atr_val, 2)
            zone_high = round(zone_lvl + 0.15 * atr_val, 2)
            sl_price = min(low_i, zone_low) - 0.35 * atr_val
            sl_dist = max(close_i - sl_price, 2.5)
        else:
            if require_trend_alignment and trend_up:
                continue

            # 1) Kháng cự gốc (swing_high): phải đã xác nhận <= i và nến đóng cửa <= mức kháng cự
            causal_resistances: list[tuple[float, str]] = [
                (lvl, src)
                for conf_idx, lvl, src in swing_highs
                if min_confirmed_idx <= conf_idx <= i and lvl >= close_i
            ]
            # 2) Đảo vai trò (flipped_S): CHỈ hợp lệ khi lvl > close_i VÀ đã có ít nhất 1 nến đóng cửa phá xuống dưới lvl trước i
            for conf_idx, lvl, _ in swing_lows:
                if min_confirmed_idx <= conf_idx < i and lvl > close_i:
                    if np.any(closes[conf_idx:i] < (lvl - break_margin)):
                        causal_resistances.append((lvl, "flipped_S"))

            if pd_levels is not None:
                pdh, pdl = pd_levels
                if pdh >= close_i:
                    causal_resistances.append((pdh, "PDH"))
                if pdl > close_i and np.any(closes[min_confirmed_idx:i] < (pdl - break_margin)):
                    causal_resistances.append((pdl, "PDL_flipped"))

            matched = [(lvl, src) for lvl, src in causal_resistances if abs(high_i - lvl) <= pad]
            if not matched:
                continue
            zone_lvl, zone_src = min(matched, key=lambda x: abs(high_i - x[0]))
            zone_low = round(zone_lvl - 0.15 * atr_val, 2)
            zone_high = round(zone_lvl + 0.15 * atr_val, 2)
            sl_price = max(high_i, zone_high) + 0.35 * atr_val
            sl_dist = max(sl_price - close_i, 2.5)

        signals.append(
            {
                "time": ts.isoformat(),
                "timestamp": int(ts.timestamp()),
                "side": str(side),
                "pattern": str(patterns[i]),
                "entry_price": round(close_i, 2),
                "sl_distance": round(sl_dist, 2),
                "zone_mid": round(zone_lvl, 2),
                "zone_low": zone_low,
                "zone_high": zone_high,
                "zone_source": zone_src,
                "zone_score": round(float(len(matched)) * 2.5, 1),
                "trend": "UP" if trend_up else "DOWN",
            }
        )
        last_signal_ts = ts

    return signals if max_signals is None else signals[-int(max_signals) :]


def _compute_causal_h1_adx(df: pd.DataFrame, period: int = 14) -> pd.Series | None:
    """Tính ADX(14) trên khung H1 đã đóng và ánh xạ nhân quả (shifted +1h) sang M15."""
    step = infer_bar_timedelta(df.index)
    if step >= pd.Timedelta(hours=1) or len(df) < 80:
        return compute_adx(df, period=period)
    h1 = resample_ohlc(df, "1h", drop_incomplete=True)
    if len(h1) < period + 10:
        return None
    h1_adx = compute_adx(h1, period=period)
    ready = pd.Series(h1_adx.to_numpy(dtype=float), index=h1.index + pd.Timedelta(hours=1)).dropna()
    if len(ready) == 0:
        return None
    return ready.reindex(df.index, method="ffill")


def find_sideway_range_sr_trades(
    frame: pd.DataFrame,
    max_h1_adx: float = 22.0,
    min_ml_range_atr: float = 0.80,
    touch_tolerance_atr: float = 0.30,
    min_rr_ratio: float = 1.8,
    max_rr_ratio: float = 2.8,
    pivot_k: int = 3,
    lookback_bars: int = 120,
    cooldown_bars: int = 6,
    max_signals: int | None = 20,
) -> list[dict]:
    """Chiến lược Sideway S/R Bounce nhân quả: chỉ giao dịch khi H1 ADX < ngưỡng (thị trường đi ngang).

    Kết hợp:
    - Bộ lọc chế độ đi ngang (`H1 ADX < max_h1_adx`).
    - ML Volatility (`pred_range_atr >= min_ml_range_atr`) tránh nến quá lì.
    - Nến từ chối (`Pinbar` / `Engulfing`) tại Hỗ trợ/Kháng cự đã xác nhận trước đó.
    - Mục tiêu TP tự động thu hẹp theo mép vùng S/R đối diện (`Front-run TP`), bỏ qua kèo không đủ `min_rr_ratio`.
    """
    from ai_engine.short_term_forecast import predict_volatility_series

    df = detect_raw_candle_patterns(frame)
    if len(df) < 80:
        return []

    h1_adx_s = _compute_causal_h1_adx(df, period=14)
    if h1_adx_s is None:
        return []
    swing_highs, swing_lows, prev_day_map = _precompute_causal_levels(df, pivot_k=pivot_k)
    try:
        ml_vol = predict_volatility_series(df)
        pred_ra = ml_vol["pred_range_atr"].to_numpy(dtype=float)
    except Exception:
        pred_ra = np.full(len(df), np.nan)

    h1_step = resample_ohlc(df, "1h", drop_incomplete=True)
    if len(h1_step) > 20:
        h1_atr_s = compute_atr(h1_step, period=14)
        h1_atr_mapped = (
            pd.Series(h1_atr_s.to_numpy(dtype=float), index=h1_step.index + pd.Timedelta(hours=1))
            .reindex(df.index, method="ffill")
            .to_numpy(dtype=float)
        )
    else:
        h1_atr_mapped = df["atr"].to_numpy(dtype=float) * 2.0

    closes = df["close"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float)
    adxs = h1_adx_s.to_numpy(dtype=float)
    patterns = df["pattern"].to_numpy()
    sides = df["pattern_side"].to_numpy()
    times = df.index

    step = infer_bar_timedelta(df.index)
    cooldown_delta = step * int(max(1, cooldown_bars))
    signals: list[dict] = []
    last_sig_ts = None

    for i in range(max(60, 2 * pivot_k + 1), len(df)):
        side = sides[i]
        if side not in ("BUY", "SELL"):
            continue
        ts = times[i]
        if ts.hour not in range(7, 18) or is_rollover_hour_utc(ts):
            continue
        if last_sig_ts is not None and (ts - last_sig_ts) < cooldown_delta:
            continue

        adx_val = float(adxs[i]) if np.isfinite(adxs[i]) else np.nan
        if not np.isfinite(adx_val) or adx_val >= float(max_h1_adx):
            continue

        pa = float(pred_ra[i]) if np.isfinite(pred_ra[i]) else np.nan
        if np.isfinite(pa) and pa < float(min_ml_range_atr):
            continue

        atr_val = float(atrs[i]) if np.isfinite(atrs[i]) and atrs[i] > 0 else 4.0
        ha = float(h1_atr_mapped[i]) if np.isfinite(h1_atr_mapped[i]) and h1_atr_mapped[i] > 0 else 2.0 * atr_val
        pad = float(touch_tolerance_atr) * atr_val
        min_conf = max(0, i - int(lookback_bars))
        close_i = float(closes[i])
        low_i = float(lows[i])
        high_i = float(highs[i])
        pd_levels = prev_day_map.get(ts.date())

        supports = [(lvl, src) for c_idx, lvl, src in swing_lows if min_conf <= c_idx <= i and lvl <= close_i]
        resistances = [(lvl, src) for c_idx, lvl, src in swing_highs if min_conf <= c_idx <= i and lvl >= close_i]
        if pd_levels is not None:
            pdh, pdl = pd_levels
            if pdl <= close_i:
                supports.append((pdl, "PDL"))
            if pdh >= close_i:
                resistances.append((pdh, "PDH"))

        buf = max(1.0, 0.25 * atr_val)
        if side == "BUY":
            matched = [(lvl, src) for lvl, src in supports if abs(low_i - lvl) <= pad]
            if not matched:
                continue
            zone_lvl, zone_src = min(matched, key=lambda x: abs(low_i - x[0]))
            sl_price = min(low_i, zone_lvl - 0.15 * atr_val) - 0.35 * atr_val
            sl_dist = min(max(close_i - sl_price, max(0.8 * ha, 2.5)), max(2.0 * ha, 2.5))
            opp = [lvl - buf for lvl, _ in resistances if (lvl - buf) > close_i]
            if not opp:
                tp_dist = sl_dist * float(max_rr_ratio)
            else:
                tp_dist = min(min(opp) - close_i, sl_dist * float(max_rr_ratio))
        else:
            matched = [(lvl, src) for lvl, src in resistances if abs(high_i - lvl) <= pad]
            if not matched:
                continue
            zone_lvl, zone_src = min(matched, key=lambda x: abs(high_i - x[0]))
            sl_price = max(high_i, zone_lvl + 0.15 * atr_val) + 0.35 * atr_val
            sl_dist = min(max(sl_price - close_i, max(0.8 * ha, 2.5)), max(2.0 * ha, 2.5))
            opp = [lvl + buf for lvl, _ in supports if (lvl + buf) < close_i]
            if not opp:
                tp_dist = sl_dist * float(max_rr_ratio)
            else:
                tp_dist = min(close_i - max(opp), sl_dist * float(max_rr_ratio))

        eff_rr = tp_dist / sl_dist
        if eff_rr < float(min_rr_ratio):
            continue

        signals.append(
            {
                "time": ts.isoformat(),
                "timestamp": int(ts.timestamp()),
                "side": str(side),
                "pattern": f"RANGE_{patterns[i]}",
                "strategy": "RANGE_SR_BOUNCE",
                "entry_price": round(close_i, 2),
                "sl_distance": round(sl_dist, 2),
                "rr_ratio": round(eff_rr, 2),
                "h1_adx": round(adx_val, 2),
                "zone_mid": round(zone_lvl, 2),
                "zone_low": round(zone_lvl - 0.15 * atr_val, 2),
                "zone_high": round(zone_lvl + 0.15 * atr_val, 2),
                "zone_source": f"RANGE_{zone_src}",
                "zone_score": round(float(len(matched)) * 2.5, 1),
                "trend": "RANGE",
            }
        )
        last_sig_ts = ts

    return signals if max_signals is None else signals[-int(max_signals) :]
