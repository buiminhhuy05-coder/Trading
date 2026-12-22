"""Thư viện Công thức Định lượng Chuẩn hóa (Single Source of Truth) cho XAUUSD.

Toàn bộ chỉ báo nhân quả (causal), quản trị rủi ro lot/SL/TP, chi phí vàng,
và thước đo hiệu năng chiến lược được tập trung tại đây để tránh lệch công thức
giữa Dashboard, Backtest, Alerts, ML và Execution Gate.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. CHỈ BÁO KỸ THUẬT NHÂN QUẢ (CAUSAL INDICATORS)
# ---------------------------------------------------------------------------

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Tính ATR(period) theo chuẩn Wilder EWM (alpha = 1 / period)."""
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)
    tr = pd.concat(
        [
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / float(period), adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Tính Wilder RSI(period) xử lý chính xác biên chia cho 0.

    - loss == 0 và gain > 0 -> RSI = 100.0 (không rơi về 50.0 như bản cũ).
    - gain == 0 và loss > 0 -> RSI = 0.0.
    - gain == 0 và loss == 0 -> RSI = 50.0.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / float(period), adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / float(period), adjust=False).mean()

    g = gain.to_numpy(dtype=float)
    lo = loss.to_numpy(dtype=float)
    out = np.full(len(close), 50.0, dtype=float)

    both_pos = (g > 0.0) & (lo > 0.0)
    only_gain = (g > 0.0) & (lo == 0.0)
    only_loss = (g == 0.0) & (lo > 0.0)

    rs = np.divide(g, lo, out=np.zeros_like(g), where=both_pos)
    out[both_pos] = 100.0 - (100.0 / (1.0 + rs[both_pos]))
    out[only_gain] = 100.0
    out[only_loss] = 0.0
    return pd.Series(out, index=close.index, name=f"rsi{period}")


def compute_ema(series: pd.Series, span: int, min_periods: int = 0) -> pd.Series:
    """Tính EMA nhân quả theo `span`."""
    return series.ewm(span=int(span), adjust=False, min_periods=int(min_periods)).mean()


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Tính Wilder ADX(period) hoàn toàn nhân quả trong khoảng [0, 100]."""
    p = max(2, int(period))
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    prev_h = h.shift(1)
    prev_l = l.shift(1)
    prev_c = c.shift(1)

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    up_move = h - prev_h
    dn_move = prev_l - l

    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0.0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0.0), dn_move, 0.0), index=df.index)

    alpha = 1.0 / float(p)
    tr_s = tr.ewm(alpha=alpha, adjust=False).mean().replace(0.0, np.nan)
    plus_di = 100.0 * (plus_dm.ewm(alpha=alpha, adjust=False).mean() / tr_s)
    minus_di = 100.0 * (minus_dm.ewm(alpha=alpha, adjust=False).mean() / tr_s)

    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)
    return dx.ewm(alpha=alpha, adjust=False).mean().clip(0.0, 100.0).fillna(0.0)


def compute_bollinger_pos(close: pd.Series, period: int = 20, std_mult: float = 2.0) -> pd.Series:
    """Vị trí chuẩn hóa của giá trong dải Bollinger [-3, 3]."""
    sma = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std().replace(0.0, np.nan)
    return ((close - sma) / (float(std_mult) * std)).clip(-3.0, 3.0)


def compute_volume_ratio(
    volume: pd.Series,
    window: int = 20,
    min_periods: int = 5,
) -> tuple[pd.Series, pd.Series]:
    """Tính (volume_avg_prev, volume_ratio) dịch 1 nến (`shift(1)`) để không tự pha loãng baseline."""
    avg_prev = volume.rolling(window, min_periods=min_periods).mean().shift(1)
    ratio = volume / avg_prev.replace(0.0, np.nan)
    return avg_prev.fillna(0.0), ratio.fillna(0.0)


def compute_daily_pivots(prev_high: float, prev_low: float, prev_close: float) -> dict[str, float]:
    """Tính bộ Daily Pivot Points chuẩn (PP, R1, S1, R2, S2)."""
    h, l, c = float(prev_high), float(prev_low), float(prev_close)
    pp = (h + l + c) / 3.0
    r1 = 2.0 * pp - l
    s1 = 2.0 * pp - h
    r2 = pp + (h - l)
    s2 = pp - (h - l)
    return {
        "PIVOT_PP": round(pp, 2),
        "PIVOT_R1": round(r1, 2),
        "PIVOT_S1": round(s1, 2),
        "PIVOT_R2": round(r2, 2),
        "PIVOT_S2": round(s2, 2),
    }


# ---------------------------------------------------------------------------
# 2. TIỆN ÍCH THỜI GIAN & PHIÊN GIAO DỊCH VÀNG (UTC)
# ---------------------------------------------------------------------------

def infer_bar_timedelta(index: pd.DatetimeIndex, fallback: pd.Timedelta = pd.Timedelta(minutes=15)) -> pd.Timedelta:
    """Suy luận bước thời gian chuẩn của chuỗi nến từ trung vị khoảng cách giữa các nến."""
    if len(index) < 2:
        return fallback
    diffs = index.to_series().diff().dropna()
    positive = diffs[diffs > pd.Timedelta(0)]
    if len(positive) == 0:
        return fallback
    med = positive.median()
    return med if pd.notna(med) and med > pd.Timedelta(0) else fallback


def is_rollover_hour_utc(ts: pd.Timestamp | object) -> bool:
    """Trả về True nếu thời điểm UTC nằm trong khung giờ giãn spread rollover (21:00–22:59 UTC)."""
    t = pd.Timestamp(ts)
    return int(t.hour) in (21, 22)


def session_spread_usd_utc(ts: pd.Timestamp | object) -> float:
    """Ước lượng spread Vàng (USD/oz) thực tế theo phiên giờ UTC."""
    hour = int(pd.Timestamp(ts).hour)
    if hour in (21, 22, 23):
        return 0.80  # Rollover / thanh khoản mỏng
    if 0 <= hour <= 6:
        return 0.40  # Phiên Á
    return 0.30  # Phiên Âu / Mỹ thanh khoản chính


def filter_full_trading_days(
    df: pd.DataFrame,
    min_hours_span: float = 6.0,
) -> pd.DataFrame:
    """Gộp OHLC theo ngày UTC và loại bỏ các ngày stub (ví dụ mở cửa Chủ Nhật 22:00–23:45 UTC).

    Giúp PDH/PDL/Daily Pivot ngày Thứ Hai luôn lấy đúng phiên Thứ Sáu thay vì 1-2 giờ tối Chủ Nhật.
    """
    if len(df) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "bar_count", "span_hours"])

    step = infer_bar_timedelta(df.index)
    step_hours = max(step.total_seconds() / 3600.0, 1.0 / 60.0)
    min_bars = max(2, int(round(min_hours_span / step_hours)))

    grouped = df.resample("1D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        bar_count=("close", "count"),
    )
    grouped = grouped.dropna(subset=["open", "high", "low", "close"])
    grouped["span_hours"] = grouped["bar_count"] * step_hours
    full = grouped[grouped["bar_count"] >= min_bars]
    return full if len(full) >= 1 else grouped


# ---------------------------------------------------------------------------
# 3. QUẢN TRỊ RỦI RO & KHỐI LƯỢNG LOT VÀNG (XAUUSD: 1 LOT = 100 OZ)
# ---------------------------------------------------------------------------

def floor_to_step(value: float, step: float = 0.01) -> float:
    """Làm tròn XUỐNG theo bước `step` (tránh tuyệt đối việc `round()` đẩy lot vượt trần)."""
    if step <= 0:
        raise ValueError("step phải dương")
    # Thêm epsilon nhỏ (1e-9) để tránh lỗi dấu phẩy động kiểu 0.02 / 0.01 = 1.9999999999999998
    units = math.floor((float(value) / float(step)) + 1e-9)
    decimals = max(0, int(round(-math.log10(step)))) if step < 1 else 0
    return round(max(0, units) * float(step), decimals)


def compute_gold_lot_sizing(
    account_balance: float,
    sl_distance: float,
    entry_price: float,
    risk_pct: float = 0.01,
    max_leverage: float = 15.0,
    min_lot: float = 0.01,
    max_lot: float = 1.0,
    lot_step: float = 0.01,
    max_risk_overshoot_ratio: float = 1.05,
) -> dict:
    """Tính khối lượng Lot Vàng (1 lot = 100 oz) nghiêm ngặt:

    - Luôn làm tròn XUỐNG (`floor_to_step`) để không bao giờ vượt trần risk_pct hay max_leverage.
    - Khi ngay cả `min_lot` (0.01) vẫn vượt trần risk (> 1.05x) hoặc đòn bẩy (> max_leverage),
      trả `approved = False` kèm `reject_reason` rõ ràng để Execution Gate chặn lệnh.
    """
    balance = float(account_balance)
    sl_dist = float(sl_distance)
    price = float(entry_price)
    if balance <= 0 or sl_dist <= 0 or price <= 0:
        raise ValueError("account_balance, sl_distance và entry_price phải dương")
    if risk_pct <= 0 or max_leverage <= 0:
        raise ValueError("risk_pct và max_leverage phải dương")

    target_risk_usd = balance * float(risk_pct)
    raw_lot_by_risk = target_risk_usd / (sl_dist * 100.0)

    max_notional_usd = balance * float(max_leverage)
    max_lot_by_leverage = max_notional_usd / (price * 100.0)

    capped_lot = min(raw_lot_by_risk, max_lot_by_leverage, float(max_lot))
    floored_lot = floor_to_step(capped_lot, lot_step)
    min_lot_floored = floored_lot < float(min_lot)

    lot = float(min_lot) if min_lot_floored else floored_lot

    actual_risk_usd = round(lot * sl_dist * 100.0, 2)
    actual_risk_pct = round((actual_risk_usd / balance) * 100.0, 2)
    notional_usd = round(lot * 100.0 * price, 2)
    effective_leverage = round(notional_usd / balance, 2)

    risk_exceeded = actual_risk_usd > (target_risk_usd * float(max_risk_overshoot_ratio) + 1e-6)
    leverage_exceeded = effective_leverage > (float(max_leverage) + 1e-6)
    approved = not (risk_exceeded or leverage_exceeded)

    reasons: list[str] = []
    if risk_exceeded:
        reasons.append(
            f"Rủi ro thực tế ${actual_risk_usd:.2f} ({actual_risk_pct:.2f}%) vượt trần "
            f"${target_risk_usd:.2f} ({risk_pct * 100:.2f}%) ngay cả ở min_lot={min_lot}"
        )
    if leverage_exceeded:
        reasons.append(
            f"Đòn bẩy thực tế {effective_leverage:.2f}x vượt trần {max_leverage:.1f}x ngay cả ở min_lot={min_lot}"
        )

    return {
        "lot_size": lot,
        "target_risk_usd": round(target_risk_usd, 2),
        "actual_risk_usd": actual_risk_usd,
        "actual_risk_pct": actual_risk_pct,
        "notional_usd": notional_usd,
        "effective_leverage": effective_leverage,
        "leverage_capped": raw_lot_by_risk > max_lot_by_leverage,
        "min_lot_floored": min_lot_floored,
        "risk_exceeded": risk_exceeded,
        "leverage_exceeded": leverage_exceeded,
        "approved": approved,
        "reject_reason": "; ".join(reasons) if reasons else None,
    }


def compute_gold_trade_plan(
    account_balance: float,
    entry_price: float,
    sl_distance: float,
    side: str,
    risk_pct: float = 0.01,
    rr_ratio: float = 2.0,
    max_leverage: float = 15.0,
    min_sl_distance: float = 1.5,
) -> dict:
    """Tạo kế hoạch lệnh Vàng đầy đủ (Entry, SL, TP, Lot, Risk, Reward, Approval)."""
    direction = str(side).strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError(f"side phải là BUY hoặc SELL, nhận: {side!r}")

    price = float(entry_price)
    sl_dist = max(float(sl_distance), float(min_sl_distance))
    tp_dist = round(sl_dist * float(rr_ratio), 2)

    sizing = compute_gold_lot_sizing(
        account_balance=account_balance,
        sl_distance=sl_dist,
        entry_price=price,
        risk_pct=risk_pct,
        max_leverage=max_leverage,
    )
    lot = sizing["lot_size"]

    if direction == "BUY":
        sl_price = round(price - sl_dist, 2)
        tp_price = round(price + tp_dist, 2)
    else:
        sl_price = round(price + sl_dist, 2)
        tp_price = round(price - tp_dist, 2)

    reward_usd = round(lot * tp_dist * 100.0, 2)
    return {
        "side": direction,
        "entry_price": round(price, 2),
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "sl_distance": round(sl_dist, 2),
        "tp_distance": tp_dist,
        "rr_ratio": float(rr_ratio),
        "reward_usd": reward_usd,
        **sizing,
    }


# ---------------------------------------------------------------------------
# 4. CHI PHÍ VÀNG, PNL & THƯỚC ĐO HIỆU NĂNG (BACKTEST METRICS)
# ---------------------------------------------------------------------------

def compute_gold_pnl_usd(
    side: str,
    entry_price: float,
    exit_price: float,
    lot_size: float,
    spread_usd: float = 0.30,
    slippage_usd: float = 0.10,
    commission_usd: float = 0.0,
) -> dict[str, float]:
    """Tính gross PnL, tổng chi phí vòng tròn và net PnL bằng USD cho 1 lệnh Vàng."""
    direction = str(side).strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError(f"side phải là BUY hoặc SELL, nhận: {side!r}")

    move = (float(exit_price) - float(entry_price)) if direction == "BUY" else (float(entry_price) - float(exit_price))
    rt_cost_per_oz = float(spread_usd) + 2.0 * float(slippage_usd) + 2.0 * float(commission_usd)
    oz = float(lot_size) * 100.0

    gross_pnl = round(move * oz, 2)
    cost_usd = round(rt_cost_per_oz * oz, 2)
    net_pnl = round((move - rt_cost_per_oz) * oz, 2)
    return {
        "gross_pnl_usd": gross_pnl,
        "cost_usd": cost_usd,
        "net_pnl_usd": net_pnl,
        "round_trip_cost_oz": round(rt_cost_per_oz, 3),
    }


def compute_r_multiple(net_pnl_usd: float, initial_risk_usd: float) -> float:
    """Quy đổi Net PnL sang đơn vị R (R-multiple)."""
    risk = float(initial_risk_usd)
    if risk <= 0:
        return 0.0
    return round(float(net_pnl_usd) / risk, 4)


def compute_strategy_metrics(
    net_pnls_usd: Iterable[float],
    r_multiples: Iterable[float],
    initial_balance: float = 1000.0,
) -> dict:
    """Tính toàn bộ thước đo hiệu năng chiến lược chuẩn hóa cho backtest & journal."""
    pnls = np.asarray(list(net_pnls_usd), dtype=float)
    rs = np.asarray(list(r_multiples), dtype=float)
    n = int(len(pnls))

    if n == 0:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "breakevens": 0,
            "win_rate_pct": 0.0,
            "expectancy_r": 0.0,
            "ci95_r": None,
            "expectancy_usd": 0.0,
            "gross_profit_usd": 0.0,
            "gross_loss_usd": 0.0,
            "net_pnl_usd": 0.0,
            "return_pct": 0.0,
            "profit_factor": None,
            "max_drawdown_usd": 0.0,
            "max_drawdown_pct": 0.0,
            "max_consecutive_losses": 0,
            "final_balance_usd": round(float(initial_balance), 2),
        }

    wins = int(np.count_nonzero(pnls > 0))
    losses = int(np.count_nonzero(pnls < 0))
    breakevens = n - wins - losses

    gross_profit = float(pnls[pnls > 0].sum())
    gross_loss = float(pnls[pnls < 0].sum())  # <= 0
    net_pnl = float(pnls.sum())
    pf = round(gross_profit / abs(gross_loss), 3) if gross_loss < 0 else None

    exp_r = float(rs.mean()) if len(rs) else 0.0
    if len(rs) >= 2:
        margin = 1.96 * float(rs.std(ddof=1)) / math.sqrt(len(rs))
        ci95_r = [round(exp_r - margin, 4), round(exp_r + margin, 4)]
    else:
        ci95_r = None

    # Đường cong vốn & Max Drawdown (USD và %)
    equity = np.empty(n + 1, dtype=float)
    equity[0] = float(initial_balance)
    equity[1:] = float(initial_balance) + np.cumsum(pnls)
    peaks = np.maximum.accumulate(equity)
    dd_usd_arr = peaks - equity
    dd_pct_arr = np.divide(dd_usd_arr, peaks, out=np.zeros_like(dd_usd_arr), where=peaks > 0) * 100.0

    # Chuỗi lệnh thua liên tiếp dài nhất
    max_consec = 0
    cur_consec = 0
    for p in pnls:
        if p < 0:
            cur_consec += 1
            if cur_consec > max_consec:
                max_consec = cur_consec
        elif p > 0:
            cur_consec = 0

    return {
        "total_trades": n,
        "wins": wins,
        "losses": losses,
        "breakevens": breakevens,
        "win_rate_pct": round((wins / n) * 100.0, 2),
        "expectancy_r": round(exp_r, 4),
        "ci95_r": ci95_r,
        "expectancy_usd": round(net_pnl / n, 2),
        "gross_profit_usd": round(gross_profit, 2),
        "gross_loss_usd": round(gross_loss, 2),
        "net_pnl_usd": round(net_pnl, 2),
        "return_pct": round((net_pnl / float(initial_balance)) * 100.0, 2) if initial_balance > 0 else 0.0,
        "profit_factor": pf,
        "max_drawdown_usd": round(float(dd_usd_arr.max()), 2),
        "max_drawdown_pct": round(float(dd_pct_arr.max()), 2),
        "max_consecutive_losses": int(max_consec),
        "final_balance_usd": round(float(equity[-1]), 2),
    }
