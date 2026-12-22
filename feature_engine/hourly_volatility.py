"""Thống kê khung giờ biến động mạnh nhất trong ngày của Vàng XAUUSD — Mục 5a.

Tổng hợp dữ liệu chuỗi thời gian theo từng giờ trong ngày (00:00 – 23:00 giờ Việt Nam UTC+7)
để xác định:
- Khung giờ nào Vàng có biên độ trung bình (High - Low) cao nhất.
- Phân bổ biến động theo 3 phiên chính: Phiên Á, Phiên Âu (London), Phiên Mỹ (New York).
"""

from __future__ import annotations

import pandas as pd

from feature_engine.support_resistance import normalize_ohlc


def _session_name_vn(hour_vn: int) -> str:
    if 19 <= hour_vn <= 23 or hour_vn == 0:
        return "Phiên Mỹ (NY)"
    if 13 <= hour_vn <= 18:
        return "Phiên Âu (London)"
    return "Phiên Á (Tokyo/Sydney)"


def compute_hourly_volatility_stats(
    frame: pd.DataFrame,
    tz_offset_hours: int = 7,
) -> dict:
    """Tính biên độ biến động trung bình (USD / cây nến) theo 24 giờ trong ngày (mặc định giờ VN UTC+7)."""
    df = normalize_ohlc(frame).copy()
    if len(df) == 0:
        raise ValueError("DataFrame trống, không thể thống kê theo giờ")

    df["bar_range"] = (df["high"] - df["low"]).abs()
    df["bar_body"] = (df["close"] - df["open"]).abs()
    df["hour_local"] = (df.index + pd.Timedelta(hours=tz_offset_hours)).hour

    grouped = (
        df.groupby("hour_local")
        .agg(
            avg_range=("bar_range", "mean"),
            p90_range=("bar_range", lambda s: float(s.quantile(0.90))),
            avg_body=("bar_body", "mean"),
            sample_bars=("bar_range", "count"),
        )
        .reindex(range(24))
    )

    hours: list[dict] = []
    max_avg = float(grouped["avg_range"].max()) if grouped["avg_range"].notna().any() else 1.0
    max_avg = max(max_avg, 0.01)

    for h in range(24):
        row = grouped.loc[h]
        avg_r = float(row["avg_range"]) if pd.notna(row["avg_range"]) else 0.0
        p90_r = float(row["p90_range"]) if pd.notna(row["p90_range"]) else 0.0
        avg_b = float(row["avg_body"]) if pd.notna(row["avg_body"]) else 0.0
        cnt = int(row["sample_bars"]) if pd.notna(row["sample_bars"]) else 0
        hours.append(
            {
                "hour_vn": h,
                "label": f"{h:02d}h",
                "session": _session_name_vn(h),
                "avg_range_usd": round(avg_r, 2),
                "p90_range_usd": round(p90_r, 2),
                "avg_body_usd": round(avg_b, 2),
                "sample_bars": cnt,
                "intensity_pct": round((avg_r / max_avg) * 100.0, 1),
            }
        )

    valid_hours = [item for item in hours if item["sample_bars"] > 0]
    top_hours = sorted(valid_hours, key=lambda x: -x["avg_range_usd"])[:3]
    quiet_hours = sorted(valid_hours, key=lambda x: x["avg_range_usd"])[:3]

    return {
        "timezone": f"UTC+{tz_offset_hours}" if tz_offset_hours >= 0 else f"UTC{tz_offset_hours}",
        "total_bars_analyzed": int(len(df)),
        "peak_hour": top_hours[0] if top_hours else None,
        "top_3_hours": top_hours,
        "quiet_3_hours": quiet_hours,
        "hours": hours,
    }
