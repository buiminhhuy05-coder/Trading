"""Module phát hiện vùng Hỗ trợ / Kháng cự chống lookahead — hỗ trợ cả 2 chế độ:
- `intraday` (Trong ngày - Mặc định cho M15): Lấy đỉnh/đáy swing M15 & H1 trong 1-3 ngày
  gần nhất, Đỉnh/Đáy hôm nay (TDH/TDL), Phiên Á (ASH/ASL), Phiên Âu (LNH/LNL),
  Đỉnh/Đáy phiên đầy đủ hôm qua (PDH/PDL — tự bỏ qua Sunday stub), Daily Pivot (PP/R1/S1) và số tròn $10.
- `swing` (Đa khung H1/H4/D1): Lấy vùng cản khung lớn trong 25 ngày gần nhất.

Nguyên tắc cốt lõi:
1. No-Lookahead: Một đỉnh/đáy swing với cửa sổ +-k nến chỉ được công nhận SAU KHI
   đã có đủ k nến đóng bên phải (confirmed_at = pivot_index + k).
2. Gom vùng có giới hạn độ rộng: Mỗi vùng không vượt quá `max_width_atr * ATR`.
3. Đảo vai trò (Role Reversal): Kháng cự bị phá qua rõ rệt (> 0.3 * ATR) tự động
   đóng vai trò Hỗ trợ khi giá nằm phía trên (và ngược lại).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from common.quant_formulas import (
    compute_atr,
    compute_daily_pivots,
    filter_full_trading_days,
    infer_bar_timedelta,
)


TF_WEIGHTS_SWING = {
    "1h": 1.0,
    "4h": 2.0,
    "1D": 3.2,
}

TF_WEIGHTS_INTRADAY = {
    "15min": 1.4,
    "1h": 2.2,
}


@dataclass
class SRZone:
    low: float
    high: float
    score: float = 0.0
    touches: int = 0
    sources: set[str] = field(default_factory=set)
    role: str = "R"  # "R" (Kháng cự), "S" (Hỗ trợ), "TESTING" (Giá đang trong vùng)
    broken_count: int = 0
    flipped: bool = False

    @property
    def mid(self) -> float:
        return (self.low + self.high) / 2.0

    @property
    def width(self) -> float:
        return self.high - self.low

    def to_dict(self, current_price: float | None = None) -> dict:
        dist = round(self.mid - current_price, 2) if current_price is not None else None
        return {
            "low": round(float(self.low), 2),
            "high": round(float(self.high), 2),
            "mid": round(float(self.mid), 2),
            "width": round(float(self.width), 2),
            "score": round(float(self.score), 2),
            "touches": int(self.touches),
            "sources": sorted(self.sources),
            "role": self.role,
            "broken_count": int(self.broken_count),
            "flipped": bool(self.flipped),
            "distance": dist,
        }


def normalize_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa cột open/high/low/close và DatetimeIndex từ cả 2 định dạng CSV và DB."""
    df = frame.copy()
    rename_map = {
        "open_price": "open",
        "high_price": "high",
        "low_price": "low",
        "close_price": "close",
    }
    for src, dst in rename_map.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df[src]

    if not isinstance(df.index, pd.DatetimeIndex):
        time_col = next((c for c in ("open_time", "time", "timestamp") if c in df.columns), None)
        if time_col is None:
            raise ValueError("DataFrame phải có DatetimeIndex hoặc cột open_time/time/timestamp")
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.set_index(time_col)

    df = df.sort_index()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).astype(float)
    else:
        df["volume"] = 0.0
    return df[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])


def resample_ohlc(df: pd.DataFrame, rule: str, drop_incomplete: bool = True) -> pd.DataFrame:
    """Gộp nến sang khung lớn hơn.

    Sửa lỗi:
    - Tự suy luận bước thời gian đầu vào (`infer_bar_timedelta`) thay vì hardcode 15 phút.
    - Với khung ngày (`1D`) của Vàng (Thứ Sáu đóng cửa 21:00–22:00 UTC), không cắt nhầm ngày Thứ Sáu đã đóng.
    - Cho phép `drop_incomplete=False` khi cần hiển thị cả nến đang chạy trên biểu đồ UI.
    """
    if len(df) == 0:
        return df.copy()
    agg_map = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg_map["volume"] = "sum"
    bars = (
        df.resample(rule, label="left", closed="left")
        .agg(agg_map)
        .dropna(subset=["open", "high", "low", "close"])
    )
    if not drop_incomplete or len(bars) <= 1:
        return bars

    last_ts = df.index[-1]
    input_step = infer_bar_timedelta(df.index)
    offset = pd.tseries.frequencies.to_offset(rule)
    last_bar_end = bars.index[-1] + offset
    covered_until = last_ts + input_step

    # Với khung 1D của Vàng đóng cửa Thứ Sáu ~21:00-22:00 UTC: nếu nến cuối đã qua 20:45 UTC thứ Sáu thì coi là đã đóng
    rule_upper = str(rule).strip().upper()
    is_friday_close = (
        rule_upper in {"1D", "D"}
        and last_ts.dayofweek == 4
        and (last_ts.hour >= 21 or (last_ts.hour == 20 and last_ts.minute >= 45))
    )
    if not is_friday_close and last_bar_end > covered_until:
        bars = bars.iloc[:-1]
    return bars


def confirmed_pivots(df: pd.DataFrame, k: int = 5) -> list[dict]:
    """Trả về danh sách các đỉnh/đáy swing ĐÃ ĐƯỢC XÁC NHẬN sau k nến bên phải."""
    n = len(df)
    if n < 2 * k + 1:
        return []

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    times = df.index
    pivots: list[dict] = []

    for i in range(k, n - k):
        win_h = highs[i - k : i + k + 1]
        win_l = lows[i - k : i + k + 1]
        if int(np.argmax(win_h)) == k and highs[i] > np.min(win_h):
            pivots.append(
                {
                    "pivot_time": times[i],
                    "confirmed_time": times[i + k],
                    "price": float(highs[i]),
                    "kind": "swing_high",
                }
            )
        if int(np.argmin(win_l)) == k and lows[i] < np.max(win_l):
            pivots.append(
                {
                    "pivot_time": times[i],
                    "confirmed_time": times[i + k],
                    "price": float(lows[i]),
                    "kind": "swing_low",
                }
            )
    return pivots


def _find_latest_session_slice(
    df: pd.DataFrame,
    day_start: pd.Timestamp,
    start_hour: int,
    end_hour: int,
    last_ts: pd.Timestamp,
    require_completed: bool = True,
    min_bars: int = 3,
    max_lookback_days: int = 4,
) -> pd.DataFrame:
    """Tìm phiên Á/Âu hợp lệ gần nhất (tự lùi về Thứ Sáu khi sáng Thứ Hai gặp ngày Chủ Nhật rỗng)."""
    today_start = day_start + pd.Timedelta(hours=start_hour)
    today_end = day_start + pd.Timedelta(hours=end_hour)

    if require_completed:
        if last_ts >= today_end:
            sl = df.loc[(df.index >= today_start) & (df.index < today_end)]
            if len(sl) >= min_bars:
                return sl
    else:
        if last_ts > today_start + pd.Timedelta(hours=1):
            sl = df.loc[(df.index >= today_start) & (df.index < min(last_ts, today_end))]
            if len(sl) >= min_bars:
                return sl

    for back in range(1, max_lookback_days + 1):
        prev_day = day_start - pd.Timedelta(days=back)
        sl = df.loc[
            (df.index >= prev_day + pd.Timedelta(hours=start_hour))
            & (df.index < prev_day + pd.Timedelta(hours=end_hour))
        ]
        if len(sl) >= min_bars:
            return sl
    return df.iloc[0:0]


def extract_reference_levels(
    df: pd.DataFrame,
    current_price: float,
    round_step: float = 50.0,
    intraday: bool = False,
) -> list[dict]:
    """Trích xuất các mức tham chiếu khách quan đã đóng (tự bỏ qua Sunday stub khi tính PDH/PDL/Pivot)."""
    refs: list[dict] = []

    last_ts = df.index[-1]
    day_start = last_ts.floor("D")

    # Chỉ lấy các ngày giao dịch đầy đủ strictly trước ngày hôm nay để tránh Sunday 1-2h stub
    full_days = filter_full_trading_days(df, min_hours_span=6.0)
    prev_full_days = full_days.loc[full_days.index < day_start]
    if len(prev_full_days) >= 1:
        prev_day_row = prev_full_days.iloc[-1]
        pdh = float(prev_day_row["high"])
        pdl = float(prev_day_row["low"])
        pdc = float(prev_day_row["close"])
        refs.append({"price": pdh, "weight": 2.4, "source": "PDH"})
        refs.append({"price": pdl, "weight": 2.4, "source": "PDL"})

        if intraday:
            pivots = compute_daily_pivots(pdh, pdl, pdc)
            refs.append({"price": pivots["PIVOT_PP"], "weight": 1.8, "source": "PIVOT_PP"})
            refs.append({"price": pivots["PIVOT_R1"], "weight": 1.6, "source": "PIVOT_R1"})
            refs.append({"price": pivots["PIVOT_S1"], "weight": 1.6, "source": "PIVOT_S1"})

    if not intraday:
        w1 = df.resample("W").agg({"high": "max", "low": "min"}).dropna()
        if len(w1) >= 2:
            refs.append({"price": float(w1["high"].iloc[-2]), "weight": 2.8, "source": "PWH"})
            refs.append({"price": float(w1["low"].iloc[-2]), "weight": 2.8, "source": "PWL"})

    # Trong ngày hôm nay (loại trừ cây nến cuối cùng để tránh lấy chính giá close làm cản)
    today_closed = df.loc[(df.index >= day_start) & (df.index < last_ts)]
    if intraday and len(today_closed) >= 3:
        refs.append({"price": float(today_closed["high"].max()), "weight": 2.5, "source": "TDH"})
        refs.append({"price": float(today_closed["low"].min()), "weight": 2.5, "source": "TDL"})

    # Đỉnh/đáy phiên Á (00:00 - 08:00 UTC) — tự lùi qua Chủ Nhật để lấy Thứ Sáu
    asia_slice = _find_latest_session_slice(
        df, day_start, start_hour=0, end_hour=8, last_ts=last_ts, require_completed=True, min_bars=4
    )
    if len(asia_slice) >= 4:
        refs.append({"price": float(asia_slice["high"].max()), "weight": 2.1, "source": "ASH"})
        refs.append({"price": float(asia_slice["low"].min()), "weight": 2.1, "source": "ASL"})

    # Đỉnh/đáy phiên Âu (07:00 - 13:00 UTC) cho chế độ intraday
    if intraday:
        lon_slice = _find_latest_session_slice(
            df, day_start, start_hour=7, end_hour=13, last_ts=last_ts, require_completed=False, min_bars=3
        )
        if len(lon_slice) >= 3:
            refs.append({"price": float(lon_slice["high"].max()), "weight": 2.0, "source": "LNH"})
            refs.append({"price": float(lon_slice["low"].min()), "weight": 2.0, "source": "LNL"})

    step = 10.0 if intraday else round_step
    if step > 0:
        base = round(current_price / step) * step
        span = 6 if intraday else 4
        for i in range(-span, span + 1):
            lvl = float(base + i * step)
            if lvl > 0:
                refs.append({"price": lvl, "weight": 1.1, "source": "ROUND"})

    return refs


def cluster_candidates(
    candidates: Iterable[dict],
    max_width: float,
) -> list[SRZone]:
    """Gom các mức ứng viên vào vùng với độ rộng tối đa <= max_width."""
    sorted_cands = sorted(candidates, key=lambda c: (-float(c["weight"]), float(c["price"])))
    zones: list[SRZone] = []
    half_pad = max_width * 0.55

    for cand in sorted_cands:
        p = float(cand["price"])
        w = float(cand["weight"])
        src = str(cand["source"])

        matched: SRZone | None = None
        best_dist = float("inf")
        for z in zones:
            if (z.low - half_pad) <= p <= (z.high + half_pad):
                new_low = min(z.low, p)
                new_high = max(z.high, p)
                if (new_high - new_low) <= max_width:
                    dist = abs(p - z.mid)
                    if dist < best_dist:
                        best_dist = dist
                        matched = z

        if matched is None:
            zones.append(SRZone(low=p, high=p, score=w, touches=1, sources={src}))
        else:
            matched.low = min(matched.low, p)
            matched.high = max(matched.high, p)
            matched.score += w
            matched.touches += 1
            matched.sources.add(src)

    return zones


def evaluate_zone_history(zones: list[SRZone], ref_bars: pd.DataFrame, atr_val: float) -> None:
    """Đánh giá số lần nến chạm vùng, số lần bị phá qua và trạng thái đảo vai trò."""
    if len(ref_bars) == 0:
        return
    recent = ref_bars.iloc[-min(len(ref_bars), 200) :]
    highs = recent["high"].to_numpy()
    lows = recent["low"].to_numpy()
    closes = recent["close"].to_numpy()
    price = float(closes[-1])
    pad = 0.15 * atr_val
    break_margin = 0.30 * atr_val

    for z in zones:
        touch_mask = (highs >= (z.low - pad)) & (lows <= (z.high + pad))
        bar_touches = int(np.sum(touch_mask))
        z.touches = max(z.touches, bar_touches)

        above = closes > (z.high + break_margin)
        below = closes < (z.low - break_margin)
        state = 0
        breaks = 0
        for is_above, is_below in zip(above, below):
            if is_above:
                if state == -1:
                    breaks += 1
                state = 1
            elif is_below:
                if state == 1:
                    breaks += 1
                state = -1
        z.broken_count = breaks

        has_high_pivot = any(
            "swing_high" in s or s in ("PDH", "PWH", "ASH", "TDH", "LNH", "PIVOT_R1")
            for s in z.sources
        )
        has_low_pivot = any(
            "swing_low" in s or s in ("PDL", "PWL", "ASL", "TDL", "LNL", "PIVOT_S1")
            for s in z.sources
        )

        if (z.low - pad) <= price <= (z.high + pad):
            z.role = "TESTING"
        elif z.mid > price:
            z.role = "R"
            z.flipped = has_low_pivot and not has_high_pivot
        else:
            z.role = "S"
            z.flipped = has_high_pivot and not has_low_pivot

        confluence_bonus = 0.65 * max(0, len(z.sources) - 1)
        touch_bonus = min(z.touches, 25) * 0.08
        chop_penalty = max(0, z.broken_count - 2) * 0.4
        z.score = max(0.5, z.score + confluence_bonus + touch_bonus - chop_penalty)


def build_sr_map(
    frame: pd.DataFrame,
    max_width_atr: float = 0.6,
    pivot_k: int = 4,
    keep_per_side: int = 5,
    lookback_days: int = 25,
    mode: str = "swing",
    use_closed_bar_only: bool = False,
) -> dict:
    """Tính bản đồ Hỗ trợ / Kháng cự chống lookahead tại cây nến cuối đã đóng của `frame`.

    Khi `use_closed_bar_only=True` (dùng cho Live Feed), loại bỏ cây nến đang chạy chưa đóng
    trước khi xác nhận pivot & ATR để tránh repaint, nhưng vẫn lấy `price` spot từ nến hiện tại.
    """
    full_df = normalize_ohlc(frame)
    if len(full_df) < 30:
        raise ValueError("Cần tối thiểu 30 nến để tính vùng Hỗ trợ / Kháng cự")

    spot_price = float(full_df["close"].iloc[-1])
    df = full_df.iloc[:-1] if (use_closed_bar_only and len(full_df) >= 31) else full_df

    is_intraday = str(mode).strip().lower() == "intraday"
    effective_days = min(lookback_days, 3) if is_intraday else lookback_days

    last_ts = df.index[-1]
    cutoff = last_ts - pd.Timedelta(days=effective_days)
    window_df = df.loc[df.index >= cutoff] if (df.index[0] < cutoff) else df
    if len(window_df) < 40:
        window_df = df.iloc[-min(len(df), 192) :]

    current_price = spot_price if use_closed_bar_only else float(window_df["close"].iloc[-1])

    median_step = infer_bar_timedelta(window_df.index)
    is_sub_hourly = median_step < pd.Timedelta(hours=1)
    h1_bars = resample_ohlc(window_df, "1h", drop_incomplete=True) if is_sub_hourly else window_df
    if len(h1_bars) < 10:
        h1_bars = window_df

    atr_h1_series = compute_atr(h1_bars, period=14)
    atr_h1 = float(atr_h1_series.iloc[-1]) if len(atr_h1_series) and pd.notna(atr_h1_series.iloc[-1]) else 5.0
    atr_h1 = max(atr_h1, 0.5)

    if is_intraday and is_sub_hourly:
        atr_m15_series = compute_atr(window_df, period=14)
        atr_base = (
            float(atr_m15_series.iloc[-1])
            if len(atr_m15_series) and pd.notna(atr_m15_series.iloc[-1])
            else (atr_h1 * 0.5)
        )
        atr_base = max(atr_base, 0.4)
        max_width = max(max_width_atr * atr_base, 1.2)
    else:
        atr_base = atr_h1
        max_width = max_width_atr * atr_h1

    candidates: list[dict] = []

    if is_intraday:
        k_m15 = min(pivot_k, 3)
        for piv in confirmed_pivots(window_df, k=k_m15):
            age_hours = max(0.0, (last_ts - piv["pivot_time"]).total_seconds() / 3600.0)
            decay = float(np.exp(-age_hours / 24.0))
            candidates.append(
                {
                    "price": piv["price"],
                    "weight": TF_WEIGHTS_INTRADAY["15min"] * decay,
                    "source": f"{piv['kind']}_15m",
                }
            )
        k_h1 = min(pivot_k, 2)
        if len(h1_bars) >= 2 * k_h1 + 1:
            for piv in confirmed_pivots(h1_bars, k=k_h1):
                age_hours = max(0.0, (last_ts - piv["pivot_time"]).total_seconds() / 3600.0)
                decay = float(np.exp(-age_hours / 36.0))
                candidates.append(
                    {
                        "price": piv["price"],
                        "weight": TF_WEIGHTS_INTRADAY["1h"] * decay,
                        "source": f"{piv['kind']}_1h",
                    }
                )
    else:
        for tf, base_w in TF_WEIGHTS_SWING.items():
            tf_bars = h1_bars if tf == "1h" else resample_ohlc(window_df, tf, drop_incomplete=True)
            if len(tf_bars) < 2 * pivot_k + 1:
                continue
            for piv in confirmed_pivots(tf_bars, k=pivot_k):
                age_days = max(0.0, (last_ts - piv["pivot_time"]).total_seconds() / 86400.0)
                decay = float(np.exp(-age_days / 20.0))
                candidates.append(
                    {
                        "price": piv["price"],
                        "weight": base_w * decay,
                        "source": f"{piv['kind']}_{tf}",
                    }
                )

    refs = extract_reference_levels(window_df, current_price, intraday=is_intraday)
    candidates.extend(refs)

    zones = cluster_candidates(candidates, max_width=max_width)
    eval_bars = window_df if (is_intraday and is_sub_hourly) else h1_bars
    evaluate_zone_history(zones, eval_bars, atr_val=atr_base)

    max_dist = (8.0 * atr_base) if is_intraday else (10.0 * atr_h1)
    nearby = [z for z in zones if abs(z.mid - current_price) <= max_dist]
    if not nearby:
        nearby = zones

    min_gap = max(1.35 * atr_base, 4.0) if is_intraday else max(0.85 * atr_h1, 8.0)

    def select_spaced_zones(candidates_list: list[SRZone], reverse_price: bool) -> list[SRZone]:
        by_score = sorted(candidates_list, key=lambda z: -z.score)
        kept: list[SRZone] = []
        for z in by_score:
            if all(abs(z.mid - k.mid) >= min_gap for k in kept):
                kept.append(z)
        return sorted(kept, key=lambda z: -z.mid if reverse_price else z.mid)[:keep_per_side]

    res_zones = select_spaced_zones([z for z in nearby if z.role == "R"], reverse_price=False)
    sup_zones = select_spaced_zones([z for z in nearby if z.role == "S"], reverse_price=True)

    testing_zones = sorted(
        [z for z in nearby if z.role == "TESTING"],
        key=lambda z: -z.score,
    )[:1]

    ref_summary = {}
    for r in refs:
        if r["source"] != "ROUND":
            ref_summary[r["source"]] = round(float(r["price"]), 2)

    return {
        "as_of": full_df.index[-1].isoformat(),
        "closed_bar_as_of": last_ts.isoformat(),
        "mode": "intraday" if is_intraday else "swing",
        "price": round(current_price, 2),
        "atr_h1": round(atr_h1, 2),
        "atr_active": round(atr_base, 2),
        "max_zone_width": round(max_width, 2),
        "resistance": [z.to_dict(current_price) for z in res_zones],
        "testing": [z.to_dict(current_price) for z in testing_zones],
        "support": [z.to_dict(current_price) for z in sup_zones],
        "reference_levels": ref_summary,
    }


def apply_front_run_tp_with_sr(
    side: str,
    entry_price: float,
    sl_distance: float,
    rr_ratio: float,
    sr_map: dict | None,
    min_rr_ratio: float = 1.5,
    buffer_atr_mult: float = 0.25,
) -> dict:
    """Thu hẹp Take-Profit đặt trước mép vùng S/R đối diện (Front-run TP) để tăng tỷ lệ khớp lời.

    - Với lệnh `BUY`: tìm vùng Kháng cự gần nhất phía trên `entry_price` và đặt `front_run_tp = zone.low - buffer`.
    - Với lệnh `SELL`: tìm vùng Hỗ trợ gần nhất phía dưới `entry_price` và đặt `front_run_tp = zone.high + buffer`.
    - Chỉ kéo TP lùi lại nếu `front_run_tp` ngắn hơn TP mặc định và vẫn đạt `effective_rr >= min_rr_ratio`.
    - Nếu có cản đối diện quá sát khiến khoảng trống < `min_rr_ratio`, gắn cảnh báo `near_sr_tight_warning=True`.
    """
    direction = str(side).strip().upper()
    entry_f = float(entry_price)
    sl_dist = max(float(sl_distance), 0.5)
    rr_f = max(float(rr_ratio), 0.1)
    nominal_tp = (entry_f + sl_dist * rr_f) if direction == "BUY" else (entry_f - sl_dist * rr_f)

    out = {
        "take_profit": round(nominal_tp, 2),
        "nominal_take_profit": round(nominal_tp, 2),
        "tp_distance": round(sl_dist * rr_f, 2),
        "effective_rr": round(rr_f, 2),
        "front_run_applied": False,
        "front_run_zone": None,
        "nearest_barrier_price": None,
        "nearest_barrier_rr": None,
        "near_sr_tight_warning": False,
    }
    if not isinstance(sr_map, dict) or direction not in {"BUY", "SELL"}:
        return out

    atr_val = max(float(sr_map.get("atr_active") or sr_map.get("atr_h1") or 4.0), 1.0)
    buffer_usd = max(1.0, float(buffer_atr_mult) * atr_val)

    testing = list(sr_map.get("testing") or [])
    opposing_zones = (list(sr_map.get("resistance") or []) if direction == "BUY" else list(sr_map.get("support") or [])) + testing

    nearest_candidate: tuple[float, float, dict] | None = None
    for z in opposing_zones:
        if not isinstance(z, dict):
            continue
        z_low = float(z.get("low", z.get("mid", 0.0)))
        z_high = float(z.get("high", z.get("mid", 0.0)))
        z_mid = float(z.get("mid", (z_low + z_high) * 0.5))

        if direction == "BUY":
            if z_mid <= entry_f or z_low <= entry_f:
                continue
            cand_tp = z_low - buffer_usd
            if cand_tp <= entry_f:
                continue
            cand_rr = (cand_tp - entry_f) / sl_dist
            barrier_ref = z_low
        else:
            if z_mid >= entry_f or z_high >= entry_f:
                continue
            cand_tp = z_high + buffer_usd
            if cand_tp >= entry_f:
                continue
            cand_rr = (entry_f - cand_tp) / sl_dist
            barrier_ref = z_high

        if nearest_candidate is None or cand_rr < nearest_candidate[0]:
            nearest_candidate = (cand_rr, cand_tp, {"zone": z, "barrier_ref": barrier_ref})

    if nearest_candidate is None:
        return out

    cand_rr, cand_tp, meta = nearest_candidate
    z_meta = meta["zone"]
    out["nearest_barrier_price"] = round(float(meta["barrier_ref"]), 2)
    out["nearest_barrier_rr"] = round(cand_rr, 2)
    if cand_rr < float(min_rr_ratio):
        out["near_sr_tight_warning"] = True
        return out

    if (direction == "BUY" and cand_tp < nominal_tp) or (direction == "SELL" and cand_tp > nominal_tp):
        out["take_profit"] = round(cand_tp, 2)
        out["tp_distance"] = round(abs(cand_tp - entry_f), 2)
        out["effective_rr"] = round(cand_rr, 2)
        out["front_run_applied"] = True
        out["front_run_zone"] = {
            "mid": round(float(z_meta.get("mid", meta["barrier_ref"])), 2),
            "low": round(float(z_meta.get("low", meta["barrier_ref"])), 2),
            "high": round(float(z_meta.get("high", meta["barrier_ref"])), 2),
            "sources": list(z_meta.get("sources") or []),
            "score": float(z_meta.get("score") or 0.0),
        }
    return out
