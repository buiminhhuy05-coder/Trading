import argparse
import json
import os
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

import config
from ai_engine.ml_signal_strategy import (
    compute_ml_forward_stats,
    find_ml_signal_trades,
    get_ml_auto_learn_state,
    get_ml_learning_history,
    load_active_live_ml_signal_bundle,
    load_or_train_ml_signal_bundle,
    maybe_run_continuous_ml_learning,
    predict_ml_signal_snapshot,
    retrain_live_ml_signal_bundle,
    save_ml_auto_learn_config,
)
from ai_engine.news_gate import evaluate_news_gate, fetch_forex_factory_calendar_with_status
from ai_engine.short_term_forecast import predict_next_bar
from backtest.gold_sr_backtest import compute_causal_trail_atrs, simulate_trade_exit_bars
from collector.gold_realtime_feed import (
    TF_TO_TV_RESOLUTION,
    TV_RES_TO_STEP_SEC,
    _get_tv_stream,
    fetch_live_gold_bars,
    fetch_live_gold_m15,
    fetch_live_tick_bar,
    peek_live_tick_bar,
)
from collector.mt5_bridge import fetch_mt5_tick, send_mt5_demo_order, sync_mt5_demo_positions_trailing
from common.quant_formulas import (
    compute_adx,
    compute_atr,
    compute_ema,
    compute_gold_pnl_usd,
    compute_r_multiple,
    compute_rsi,
    session_spread_usd_utc,
)
from feature_engine.hourly_volatility import compute_hourly_volatility_stats
from feature_engine.support_resistance import (
    apply_front_run_tp_with_sr,
    build_sr_map,
    normalize_ohlc,
    resample_ohlc,
)
from feature_engine.trend_pullback_strategy import (
    find_h1_donchian_trail_signals,
    find_mtf_trend_pullback_signals,
)
from risk_engine.execution_gate import GoldExecutionGate, GoldTradeJournal
from risk_engine.risk_limits import RiskLimits
from scripts.alert_forward_worker import ForwardPaperTracker, run_forward_tick
from scripts.telegram_notifier import (
    build_gold_briefing,
    is_telegram_configured,
    save_telegram_credentials_to_env,
    send_telegram_message,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_DIR = os.path.join(ROOT_DIR, "dashboard")
GOLD_CSV_PATH = os.path.join(ROOT_DIR, "data", "processed", "gold", "XAUUSD_M15_2024_2025.csv")
BACKTEST_SUMMARY_PATH = os.path.join(ROOT_DIR, "data", "processed", "gold", "sr_backtest_summary.json")
HOST = config.DASHBOARD_HOST
PORT = config.DASHBOARD_PORT

_CACHE_LOCK = threading.Lock()
_GOLD_CACHE: dict = {"mtime": None, "df": None}
_HOURLY_VOL_CACHE: dict = {"mtime": None, "stats": None}
_NEWS_CACHE: dict = {"ts": 0.0, "events": [], "ok": True, "error": None}
_NEWS_OK_TTL_SECONDS = 1800.0
_NEWS_ERR_RETRY_SECONDS = 90.0


def fetch_status():
    """Trả về trạng thái hệ thống XAUUSD kèm tóm tắt Nhật ký giao dịch hôm nay."""
    trading_enabled = bool(config.GOLD_TRADING_ENABLED)
    journal = GoldTradeJournal()
    today_journal = journal.daily_stats()

    return {
        "symbol": "XAUUSD",
        "mode": "LIVE_ENABLED" if trading_enabled else "OBSERVE_PAPER",
        "trading_enabled": trading_enabled,
        "kill_switch_source": "env:GOLD_TRADING_ENABLED",
        "mt5_server": config.MT5_SERVER,
        "mt5_login": config.MT5_LOGIN,
        "default_balance_usd": config.GOLD_DEFAULT_BALANCE_USD,
        "risk_per_trade_pct": config.GOLD_RISK_PER_TRADE_PCT,
        "max_effective_leverage": config.GOLD_MAX_EFFECTIVE_LEVERAGE,
        "max_daily_consecutive_losses": config.GOLD_MAX_DAILY_CONSECUTIVE_LOSSES,
        "max_spread_usd": config.GOLD_MAX_SPREAD_USD,
        "telegram_configured": bool(is_telegram_configured()),
        "journal_today": today_journal,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def load_gold_m15_dataframe() -> pd.DataFrame:
    """Đọc và cache thread-safe dữ liệu Vàng M15 từ CSV lịch sử (EST +5h -> UTC)."""
    if not os.path.exists(GOLD_CSV_PATH):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu vàng tại {GOLD_CSV_PATH}")

    mtime = os.path.getmtime(GOLD_CSV_PATH)
    with _CACHE_LOCK:
        if _GOLD_CACHE["df"] is not None and _GOLD_CACHE["mtime"] == mtime:
            return _GOLD_CACHE["df"]

    raw = pd.read_csv(GOLD_CSV_PATH)
    raw["open_time"] = pd.to_datetime(raw["open_time"]) + pd.Timedelta(hours=5)
    df = normalize_ohlc(raw)
    with _CACHE_LOCK:
        _GOLD_CACHE["mtime"] = mtime
        _GOLD_CACHE["df"] = df
    return df


def get_cached_hourly_volatility_stats() -> dict:
    """Thống kê 24 giờ biến động trên toàn bộ tập 2 năm (~47.319 nến M15, cache thread-safe)."""
    if os.path.exists(GOLD_CSV_PATH):
        mtime = os.path.getmtime(GOLD_CSV_PATH)
        with _CACHE_LOCK:
            if _HOURLY_VOL_CACHE["stats"] is not None and _HOURLY_VOL_CACHE["mtime"] == mtime:
                return _HOURLY_VOL_CACHE["stats"]
        df = load_gold_m15_dataframe()
        stats = compute_hourly_volatility_stats(df, tz_offset_hours=7)
        stats["dataset_label"] = "Lịch sử 2 năm XAUUSD M15 (2024–2025)"
        with _CACHE_LOCK:
            _HOURLY_VOL_CACHE["mtime"] = mtime
            _HOURLY_VOL_CACHE["stats"] = stats
        return stats
    return {"error": "Chưa có dữ liệu lịch sử để thống kê 24 giờ", "hours": []}


def get_cached_calendar_status() -> tuple[list[dict], bool, str | None]:
    """Cache lịch tin Forex Factory: 30 phút nếu OK, thử lại sau 90 giây nếu lỗi mạng/429 (không fail-open 30 phút)."""
    now = time.time()
    with _CACHE_LOCK:
        ttl = _NEWS_OK_TTL_SECONDS if _NEWS_CACHE["ok"] else _NEWS_ERR_RETRY_SECONDS
        if _NEWS_CACHE["ts"] > 0 and (now - _NEWS_CACHE["ts"]) <= ttl:
            return list(_NEWS_CACHE["events"]), bool(_NEWS_CACHE["ok"]), _NEWS_CACHE["error"]

    events, ok, err = fetch_forex_factory_calendar_with_status(timeout_seconds=4)
    with _CACHE_LOCK:
        _NEWS_CACHE["events"] = events
        _NEWS_CACHE["ok"] = ok
        _NEWS_CACHE["error"] = err
        _NEWS_CACHE["ts"] = time.time()
    return events, ok, err


def get_cached_calendar_events() -> list[dict]:
    """Tương thích cũ: trả về danh sách sự kiện."""
    events, _, _ = get_cached_calendar_status()
    return events


def evaluate_signal_outcomes(
    bars: pd.DataFrame,
    raw_signals: list[dict],
    account_balance: float,
    risk_pct: float,
    rr_ratio: float | None = 2.0,
    spread_usd: float | None = None,
    slippage_usd: float = 0.10,
    max_hold_bars: int = 48,
    breakeven_r: float | None = None,
    breakeven_offset_usd: float = 0.0,
    trail_atr_mult: float | None = None,
    trail_activation_r: float = 1.0,
    skip_unapproved: bool = True,
    entry_on_next_open: bool = False,
    max_daily_consecutive_losses: int = 2,
    apply_front_run_sr: bool = False,
    front_run_min_rr: float = 1.5,
) -> list[dict]:
    """Gắn kế hoạch Lot/SL/TP và chấm kết quả đồng bộ với Backtest (không chồng lệnh, BE & Trailing, kỷ luật 2 thua/ngày)."""
    enriched: list[dict] = []
    if len(bars) == 0:
        return enriched

    opens = bars["open"].to_numpy(dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    trail_atrs = compute_causal_trail_atrs(bars) if trail_atr_mult is not None else np.array([], dtype=float)

    index_pos = {ts: idx for idx, ts in enumerate(bars.index)}
    n_bars = len(bars)
    busy_until_idx = -1
    daily_consec_losses: dict = {}

    for sig in raw_signals:
        sig_ts = pd.Timestamp(sig["time"])
        sig_idx = index_pos.get(sig_ts)
        if sig_idx is None:
            continue

        entry_idx = (sig_idx + 1) if entry_on_next_open else sig_idx
        scan_start_idx = entry_idx if entry_on_next_open else (sig_idx + 1)
        if entry_idx >= n_bars:
            continue

        # Tránh chồng lệnh trên cùng tài khoản
        if sig_idx <= busy_until_idx:
            continue

        day_key = sig_ts.date()
        if max_daily_consecutive_losses > 0 and daily_consec_losses.get(day_key, 0) >= max_daily_consecutive_losses:
            continue

        entry_price = float(opens[entry_idx]) if entry_on_next_open else float(sig["entry_price"])
        plan_rr = float(rr_ratio) if rr_ratio is not None else 2.5
        plan = RiskLimits.build_gold_trade_plan(
            account_balance=account_balance,
            entry_price=entry_price,
            sl_distance=sig["sl_distance"],
            side=sig["side"],
            risk_pct=risk_pct,
            rr_ratio=plan_rr,
        )
        if skip_unapproved and not plan["approved"]:
            continue

        horizon_end = sig_idx + int(max_hold_bars)
        hit_end_of_chart = horizon_end >= n_bars
        end_idx = min(n_bars - 1, horizon_end)
        tp_target = None if rr_ratio is None else float(plan["take_profit"])
        if apply_front_run_sr and tp_target is not None:
            causal_slice = bars.loc[:sig_ts].iloc[-360:]
            if len(causal_slice) >= 40:
                sr_causal = build_sr_map(
                    causal_slice,
                    max_width_atr=0.55,
                    pivot_k=3,
                    keep_per_side=5,
                    lookback_days=3,
                    mode="intraday",
                    use_closed_bar_only=False,
                )
                fr = apply_front_run_tp_with_sr(
                    side=plan["side"],
                    entry_price=float(plan["entry_price"]),
                    sl_distance=float(plan["sl_distance"]),
                    rr_ratio=plan_rr,
                    sr_map=sr_causal,
                    min_rr_ratio=front_run_min_rr,
                )
                tp_target = float(fr["take_profit"])
                if fr["front_run_applied"]:
                    plan = {
                        **plan,
                        "take_profit": tp_target,
                        "tp_distance": float(fr["tp_distance"]),
                        "rr_ratio": float(fr["effective_rr"]),
                        "reward_usd": round(float(plan["actual_risk_usd"]) * float(fr["effective_rr"]), 2),
                        "front_run_applied": True,
                    }

        if scan_start_idx >= n_bars:
            outcome = "OPEN"
            exit_idx = n_bars - 1
            exit_price = float(closes[-1])
        else:
            outcome, exit_idx, exit_price = simulate_trade_exit_bars(
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                trail_atrs=trail_atrs,
                side=plan["side"],
                entry_price=float(plan["entry_price"]),
                stop_loss=float(plan["stop_loss"]),
                take_profit=tp_target,
                sl_distance=float(plan["sl_distance"]),
                scan_start_idx=scan_start_idx,
                end_idx=end_idx,
                breakeven_r=breakeven_r,
                breakeven_offset_usd=breakeven_offset_usd,
                trail_atr_mult=trail_atr_mult,
                trail_activation_r=trail_activation_r,
                check_gap_open=entry_on_next_open,
            )
            if outcome == "TIMEOUT" and hit_end_of_chart:
                outcome = "OPEN"

        exit_time = bars.index[exit_idx].isoformat()
        eff_spread = float(spread_usd) if spread_usd is not None else session_spread_usd_utc(sig_ts)
        pnl_info = compute_gold_pnl_usd(
            side=plan["side"],
            entry_price=plan["entry_price"],
            exit_price=exit_price,
            lot_size=plan["lot_size"],
            spread_usd=eff_spread,
            slippage_usd=slippage_usd,
        )
        net_pnl = pnl_info["net_pnl_usd"]
        r_mult = compute_r_multiple(net_pnl, plan["actual_risk_usd"])

        # Khóa chồng lệnh và cập nhật chuỗi thua liên tiếp trong ngày giống Backtest & Execution Gate
        busy_until_idx = exit_idx if outcome != "OPEN" else (n_bars - 1)
        if outcome != "OPEN":
            exit_day = bars.index[exit_idx].date()
            if net_pnl < 0:
                daily_consec_losses[exit_day] = daily_consec_losses.get(exit_day, 0) + 1
            elif net_pnl > 0:
                daily_consec_losses[exit_day] = 0

        enriched.append(
            {
                **sig,
                **plan,
                "outcome": outcome,
                "exit_price": round(exit_price, 2),
                "exit_time": exit_time,
                "spread_usd": round(eff_spread, 2),
                "net_pnl_usd": net_pnl,
                "r_multiple": r_mult,
            }
        )
    return enriched


def _load_backtest_summary() -> dict | None:
    if not os.path.exists(BACKTEST_SUMMARY_PATH):
        return None
    try:
        with open(BACKTEST_SUMMARY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _detect_market_regime(closed_m15: pd.DataFrame) -> dict:
    """Nhận diện chế độ thị trường nhân quả dựa trên ADX(14) khung H1 đã đóng."""
    try:
        h1 = resample_ohlc(closed_m15, "1h", drop_incomplete=True)
        if len(h1) < 28:
            return {"regime": "UNKNOWN", "h1_adx": None, "label": "Chưa đủ nến H1 để đo ADX"}
        adx_val = float(compute_adx(h1, period=14).iloc[-1])
        is_sideway = adx_val < 22.0
        return {
            "regime": "SIDEWAY" if is_sideway else "TRENDING",
            "h1_adx": round(adx_val, 2),
            "label": (
                f"Sideway / Đi ngang (H1 ADX={adx_val:.1f} < 22 — ưu tiên Front-run TP trước cản)"
                if is_sideway
                else f"Có xu hướng / Trending (H1 ADX={adx_val:.1f} >= 22)"
            ),
        }
    except Exception:
        return {"regime": "UNKNOWN", "h1_adx": None, "label": "Không xác định được ADX"}


def _build_strategy_order_plans(
    sr_map: dict,
    strat_key: str,
    spot_price: float,
    ml_forecast: dict | None,
    trades: list[dict],
    account_balance: float,
    risk_pct: float,
) -> dict[str, dict]:
    """Tính kế hoạch BUY/SELL khớp đúng chiến lược đang chọn + Front-run TP theo vùng cản S/R."""
    atr_h1 = float(sr_map.get("atr_h1") or 5.0)
    pred_vol = float((ml_forecast or {}).get("expected_range_usd") or 0.0)
    ml_action = str((ml_forecast or {}).get("ml_signal_action") or "WAIT").upper()

    if strat_key == "H1_DONCHIAN_TRAIL":
        default_sl = max(2.0 * atr_h1, 2.5)
        rr_val = 2.5
    elif strat_key == "MTF_TREND_PULLBACK":
        default_sl = max(1.5 * atr_h1, 2.5 * pred_vol, 2.0) if pred_vol > 0 else max(1.5 * atr_h1, 2.0)
        rr_val = 2.5
    else:
        base_sl = max(1.5 * atr_h1, 2.5 * pred_vol, 2.0) if pred_vol > 0 else max(1.5 * atr_h1, 2.0)
        default_sl = min(base_sl, max(2.0 * atr_h1, 2.0))
        rr_val = 3.0

    latest_by_side: dict[str, dict] = {}
    for t in reversed(trades):
        s = str(t.get("side", "")).upper()
        if s in ("BUY", "SELL") and s not in latest_by_side:
            latest_by_side[s] = t

    plans: dict[str, dict] = {}
    for side in ("BUY", "SELL"):
        sig = latest_by_side.get(side)
        use_sig = sig is not None and sig.get("outcome") == "OPEN"
        sl_dist = float(sig["sl_distance"]) if use_sig else round(default_sl, 2)
        plan = RiskLimits.build_gold_trade_plan(
            account_balance=account_balance,
            entry_price=spot_price,
            sl_distance=sl_dist,
            side=side,
            risk_pct=risk_pct,
            rr_ratio=rr_val,
        )
        fr = apply_front_run_tp_with_sr(
            side=side,
            entry_price=float(plan["entry_price"]),
            sl_distance=float(plan["sl_distance"]),
            rr_ratio=rr_val,
            sr_map=sr_map,
            min_rr_ratio=1.5,
        )
        plan["nominal_take_profit"] = fr["nominal_take_profit"]
        plan["take_profit"] = fr["take_profit"]
        plan["tp_distance"] = fr["tp_distance"]
        plan["effective_rr"] = fr["effective_rr"]
        plan["front_run_applied"] = fr["front_run_applied"]
        plan["front_run_zone"] = fr["front_run_zone"]
        plan["nearest_barrier_price"] = fr["nearest_barrier_price"]
        plan["nearest_barrier_rr"] = fr["nearest_barrier_rr"]
        plan["near_sr_tight_warning"] = fr["near_sr_tight_warning"]
        if fr["front_run_applied"]:
            plan["reward_usd"] = round(float(plan["actual_risk_usd"]) * float(fr["effective_rr"]), 2)

        aligned = bool(
            use_sig
            or (strat_key == "ML_SIGNAL" and ml_action == side)
        )
        plan["strategy"] = strat_key
        plan["signal_aligned"] = aligned
        plan["source_signal_time"] = sig["time"] if use_sig else ((ml_forecast or {}).get("based_on_closed_bar") if aligned else None)
        plans[side] = plan
    return plans


def _series_to_points(series: pd.Series, target_index: pd.DatetimeIndex, digits: int = 2) -> list[dict]:
    """Chuyển chuỗi pandas đã căn chỉnh về danh sách {time, value} hữu hạn cho LightweightCharts."""
    aligned = series.reindex(target_index)
    points: list[dict] = []
    for ts, val in aligned.items():
        if pd.notna(val) and np.isfinite(float(val)):
            points.append({"time": int(ts.timestamp()), "value": round(float(val), digits)})
    return points


def compute_chart_indicators(display_df: pd.DataFrame, chart_bars: pd.DataFrame) -> dict[str, list[dict]]:
    """Tính các chỉ báo kỹ thuật causal (không lookahead) đồng bộ timestamp nến."""
    if display_df is None or len(display_df) == 0 or chart_bars is None or len(chart_bars) == 0:
        return {
            "ema20": [],
            "ema50": [],
            "ema200": [],
            "bb_upper": [],
            "bb_mid": [],
            "bb_lower": [],
            "rsi14": [],
            "atr14": [],
            "adx14": [],
        }

    close = display_df["close"].astype(float)
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)

    idx = chart_bars.index
    return {
        "ema20": _series_to_points(compute_ema(close, 20, min_periods=20), idx, digits=2),
        "ema50": _series_to_points(compute_ema(close, 50, min_periods=50), idx, digits=2),
        "ema200": _series_to_points(compute_ema(close, 200, min_periods=200), idx, digits=2),
        "bb_upper": _series_to_points(bb_mid + 2.0 * bb_std, idx, digits=2),
        "bb_mid": _series_to_points(bb_mid, idx, digits=2),
        "bb_lower": _series_to_points(bb_mid - 2.0 * bb_std, idx, digits=2),
        "rsi14": _series_to_points(compute_rsi(close, period=14), idx, digits=2),
        "atr14": _series_to_points(compute_atr(display_df, period=14), idx, digits=2),
        "adx14": _series_to_points(compute_adx(display_df, period=14), idx, digits=2),
    }


def build_gold_chart_payload(
    timeframe: str = "M15",
    bars_count: int = 360,
    account_balance: float = 1000.0,
    risk_pct: float = 0.01,
    end_offset_bars: int = 0,
    source: str = "TV_FX_IDC",
    sr_mode: str = "intraday",
    strategy: str = "ML_SIGNAL",
) -> dict:
    """Tạo dữ liệu nến, bản đồ S/R chống repaint, tín hiệu causal, ML M15, cảnh báo, News Gate & Journal."""
    src_requested = str(source).strip().upper()
    is_live = False
    source_label = "CSV Historical (2024-2025)"

    if src_requested in ("TV_FX_IDC", "TV_OANDA", "MT5", "MT5_AUTO", "LIVE", "LIVE_XAUUSD", "LIVE_247", "LIVE_GC"):
        try:
            tail_m15, source_label = fetch_live_gold_m15(source=src_requested, limit=1000)
            is_live = True
        except Exception as live_err:
            m15_all = load_gold_m15_dataframe()
            tail_m15 = m15_all.iloc[-min(len(m15_all), 96 * 15) :]
            source_label = f"CSV Fallback (Lỗi mạng Live: {live_err})"
    else:
        m15_all = load_gold_m15_dataframe()
        if end_offset_bars > 0 and end_offset_bars < len(m15_all) - 500:
            m15 = m15_all.iloc[:-end_offset_bars]
        else:
            m15 = m15_all
        tail_m15 = m15.iloc[-min(len(m15), 96 * 30) :]

    clean_mode = "intraday" if str(sr_mode).strip().lower() == "intraday" else "swing"
    sr_map = build_sr_map(
        tail_m15,
        max_width_atr=0.55 if clean_mode == "intraday" else 0.6,
        pivot_k=3 if clean_mode == "intraday" else 4,
        keep_per_side=5,
        lookback_days=3 if clean_mode == "intraday" else 25,
        mode=clean_mode,
        use_closed_bar_only=is_live,
    )

    bars_count = max(60, min(int(bars_count), 1000))
    tf = timeframe.strip().upper()
    if tf == "H1":
        # Lấy nến H1 trực tiếp từ TradingView/Binance nếu Live để khớp 100% nến & múi giờ của TradingView
        if is_live and not end_offset_bars and src_requested in ("TV_FX_IDC", "TV_OANDA", "LIVE_XAUUSD", "LIVE_247", "LIVE_PAXG"):
            try:
                display_df, _ = fetch_live_gold_bars(source=src_requested, timeframe="H1", limit=max(bars_count + 60, 360))
            except Exception:
                display_df = resample_ohlc(tail_m15, "1h", drop_incomplete=False)
        else:
            display_df = resample_ohlc(tail_m15, "1h", drop_incomplete=False)
        max_hold_bars = 24
    elif tf == "H4":
        # TradingView FX_IDC:XAUUSD H4 mở lúc 18:00 VN (11:00 UTC), OANDA mở 17:00 VN -> lấy trực tiếp để không lệch pha H4
        if is_live and not end_offset_bars and src_requested in ("TV_FX_IDC", "TV_OANDA", "LIVE_XAUUSD", "LIVE_247", "LIVE_PAXG"):
            try:
                display_df, _ = fetch_live_gold_bars(source=src_requested, timeframe="H4", limit=max(bars_count + 60, 360))
            except Exception:
                display_df = resample_ohlc(tail_m15, "4h", drop_incomplete=False)
        else:
            display_df = resample_ohlc(tail_m15, "4h", drop_incomplete=False)
        max_hold_bars = 12
    else:
        tf = "M15"
        display_df = tail_m15.copy()
        max_hold_bars = 48

    # Hòa tick realtime đang chạy trong bộ nhớ (nếu đã warm) để /api/gold/chart không giật lùi nến khi refresh
    live_peek = peek_live_tick_bar(source=src_requested, timeframe=tf) if (is_live and not end_offset_bars) else None
    live_server_ts = time.time()
    if live_peek and live_peek.get("bar") and not display_df.empty:
        lb = live_peek["bar"]
        lb_ts = pd.to_datetime(int(lb["time"]), unit="s", utc=True).tz_localize(None)
        live_server_ts = float(live_peek.get("server_time") or live_server_ts)
        last_idx = display_df.index[-1]
        if lb_ts == last_idx:
            display_df.loc[last_idx, "high"] = max(float(display_df.loc[last_idx, "high"]), float(lb["high"]))
            display_df.loc[last_idx, "low"] = min(float(display_df.loc[last_idx, "low"]), float(lb["low"]))
            display_df.loc[last_idx, "close"] = float(lb["close"])
            display_df.loc[last_idx, "volume"] = max(float(display_df.loc[last_idx, "volume"]), float(lb.get("volume", 0.0)))
        elif lb_ts > last_idx:
            display_df.loc[lb_ts] = [
                float(lb["open"]),
                float(lb["high"]),
                float(lb["low"]),
                float(lb["close"]),
                float(lb.get("volume", 0.0)),
            ]
            display_df = display_df.sort_index()
        if float(lb.get("close", 0.0)) > 0:
            sr_map["price"] = round(float(lb["close"]), 2)

    chart_bars = display_df.iloc[-bars_count:].copy()

    # Volatility Guard luôn đo trên cây nến M15 ĐÃ ĐÓNG gần nhất (tránh lỗi đầu nến mới range ≈ 0)
    closed_m15 = tail_m15.iloc[:-1] if (is_live and len(tail_m15) > 20) else tail_m15
    atr_series = compute_atr(closed_m15, period=14)
    atr_now = float(atr_series.iloc[-1]) if len(atr_series) else 5.0
    atr_base = float(atr_series.iloc[-min(len(atr_series), 51) : -1].mean()) if len(atr_series) > 2 else atr_now
    last_closed_range = float(closed_m15["high"].iloc[-1] - closed_m15["low"].iloc[-1])

    # Độ trễ dữ liệu (chỉ tính ở chế độ Live)
    last_bar_utc = tail_m15.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
    now_utc = datetime.now(timezone.utc)
    data_age_seconds = max(0.0, (now_utc - last_bar_utc).total_seconds()) if is_live else 0.0

    mt5_tick = (
        fetch_mt5_tick("XAUUSD")
        if src_requested in ("MT5", "MT5_AUTO")
        else {"connected": False, "skipped": True, "reason": "Đang dùng nguồn Web Feed (chọn MT5 để đọc IPC)"}
    )
    live_spread = float(mt5_tick["spread_usd"]) if mt5_tick.get("connected") and mt5_tick.get("spread_usd") is not None else None

    if is_live:
        cal_events, cal_ok, cal_err = get_cached_calendar_status()
        gate_time = now_utc
    else:
        cal_events, cal_ok, cal_err = (), True, None
        gate_time = last_bar_utc

    news_gate = evaluate_news_gate(
        now=gate_time,
        events=cal_events,
        atr_current=atr_now,
        atr_baseline=atr_base,
        last_bar_range=last_closed_range,
        calendar_healthy=cal_ok,
        fail_closed_on_calendar_error=is_live,
        calendar_error=cal_err,
        spread_usd=live_spread,
        max_spread_usd=config.GOLD_MAX_SPREAD_USD,
        block_rollover_utc=is_live and config.GOLD_BLOCK_ROLLOVER_UTC,
    ).to_dict()

    # Live dùng model đã Tự Học (hoặc bản purged < 2025-12-27 mặc định); CSV lịch sử dùng model purged < 2024-12-28
    ml_signal_bundle = load_active_live_ml_signal_bundle() if is_live else load_or_train_ml_signal_bundle()

    # Chọn chiến lược sinh tín hiệu: mặc định ML_SIGNAL (PASS OOS 2025)
    strat_key = str(strategy).strip().upper()
    if strat_key == "ML_SIGNAL":
        raw_signals = find_ml_signal_trades(
            closed_m15,
            min_pred_r=0.12,
            min_edge_margin=0.05,
            rr_ratio=3.0,
            cooldown_bars=6,
            max_signals=18,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            ml_sl_multiplier=2.5,
            sl_cap_h1_atr=2.0,
            signal_bundle=ml_signal_bundle,
        )
        min_chart_ts = chart_bars.index[0]
        raw_signals = [s for s in raw_signals if pd.Timestamp(s["time"]) >= min_chart_ts]
        trades = evaluate_signal_outcomes(
            tail_m15,
            raw_signals=raw_signals,
            account_balance=account_balance,
            risk_pct=risk_pct,
            rr_ratio=3.0,
            max_hold_bars=96,
            breakeven_r=1.0,
            breakeven_offset_usd=0.20,
            trail_atr_mult=1.8,
            trail_activation_r=1.2,
            skip_unapproved=True,
            entry_on_next_open=True,
            apply_front_run_sr=True,
        )
    elif strat_key == "H1_DONCHIAN_TRAIL":
        h1_full = resample_ohlc(closed_m15, "1h", drop_incomplete=True)
        h1_eval = resample_ohlc(tail_m15, "1h", drop_incomplete=False) if is_live else h1_full
        raw_signals = find_h1_donchian_trail_signals(
            h1_full,
            lookback=20,
            sl_atr=2.0,
            max_signals=18,
        )
        trades = evaluate_signal_outcomes(
            h1_eval,
            raw_signals=raw_signals,
            account_balance=account_balance,
            risk_pct=risk_pct,
            rr_ratio=None,
            max_hold_bars=96,
            breakeven_r=1.2,
            trail_atr_mult=2.0,
            trail_activation_r=1.0,
            skip_unapproved=True,
            entry_on_next_open=True,
        )
    else:
        strat_key = "MTF_TREND_PULLBACK"
        raw_signals = find_mtf_trend_pullback_signals(
            closed_m15,
            sl_h1_atr=1.5,
            rr_ratio=2.5,
            donchian_n=6,
            max_signals=18,
            use_ml_volatility=True,
        )
        # Giới hạn tín hiệu nằm trong cửa sổ thời gian đang vẽ trên biểu đồ và chấm bằng độ phân giải M15
        min_chart_ts = chart_bars.index[0]
        raw_signals = [s for s in raw_signals if pd.Timestamp(s["time"]) >= min_chart_ts]
        trades = evaluate_signal_outcomes(
            tail_m15,
            raw_signals=raw_signals,
            account_balance=account_balance,
            risk_pct=risk_pct,
            rr_ratio=2.5,
            max_hold_bars=72,
            skip_unapproved=True,
            entry_on_next_open=True,
            apply_front_run_sr=True,
        )

    # Mô hình ML huấn luyện trên M15 -> dự báo đồng thời Tín hiệu Ridge 34F & Biên độ Volatility ML
    try:
        ml_forecast = predict_next_bar(tail_m15, use_closed_bar_only=is_live)
        ml_forecast["trained_timeframe"] = "M15"
        try:
            sig_snap = predict_ml_signal_snapshot(
                tail_m15,
                use_closed_bar_only=is_live,
                signal_bundle=ml_signal_bundle,
            )
            ml_forecast.update(sig_snap)
        except Exception:
            pass
        ml_forecast["learning_history"] = get_ml_learning_history(limit=6)
        ml_forecast["ml_forward_stats"] = compute_ml_forward_stats()
        ml_forecast["auto_learn_state"] = get_ml_auto_learn_state()
    except Exception as ml_err:
        ml_forecast = {"error": str(ml_err)}

    try:
        hourly_volatility = get_cached_hourly_volatility_stats()
    except Exception as hv_err:
        hourly_volatility = {"error": str(hv_err), "hours": []}

    briefing = build_gold_briefing(
        sr_map=sr_map,
        news_decision=news_gate,
        recent_trades=trades,
        account_balance=account_balance,
        risk_pct=risk_pct,
        data_source_label=source_label,
        ml_forecast=ml_forecast if "error" not in ml_forecast else None,
    )

    candles = [
        {
            "time": int(ts.timestamp()),
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": round(float(row.get("volume", 0.0)), 2),
        }
        for ts, row in chart_bars.iterrows()
    ]
    indicators = compute_chart_indicators(display_df, chart_bars)

    closed_trades = [t for t in trades if t["outcome"] in ("WIN", "LOSS", "TIMEOUT")]
    wins = sum(1 for t in closed_trades if t["net_pnl_usd"] > 0)
    losses = sum(1 for t in closed_trades if t["net_pnl_usd"] < 0)
    realized_pnl = round(sum(t["net_pnl_usd"] for t in closed_trades), 2)
    open_trades = [t for t in trades if t["outcome"] == "OPEN"]
    unrealized_pnl = round(sum(t["net_pnl_usd"] for t in open_trades), 2)

    journal_today = GoldTradeJournal().daily_stats()
    spot_price = float(sr_map.get("price") or tail_m15["close"].iloc[-1])
    market_regime = _detect_market_regime(closed_m15)
    strategy_plans = _build_strategy_order_plans(
        sr_map=sr_map,
        strat_key=strat_key,
        spot_price=spot_price,
        ml_forecast=ml_forecast if "error" not in ml_forecast else None,
        trades=trades,
        account_balance=account_balance,
        risk_pct=risk_pct,
    )
    forward_summary = ForwardPaperTracker().summary(initial_balance=account_balance)

    return {
        "symbol": "XAUUSD",
        "source": src_requested,
        "source_label": source_label,
        "is_live": is_live,
        "data_age_seconds": round(data_age_seconds, 1),
        "data_stale": bool(is_live and data_age_seconds > 1800.0),
        "sr_mode": clean_mode,
        "strategy": strat_key,
        "timeframe": tf,
        "bar_duration_sec": TV_RES_TO_STEP_SEC.get(TF_TO_TV_RESOLUTION.get(tf, "15"), 900),
        "server_time": round(live_server_ts, 3),
        "account_balance": account_balance,
        "risk_pct": risk_pct,
        "candles": candles,
        "sr_map": sr_map,
        "news_gate": news_gate,
        "trades": trades,
        "summary": {
            "total_signals": len(trades),
            "closed_trades": len(closed_trades),
            "open_trades": len(open_trades),
            "wins": wins,
            "losses": losses,
            "win_rate": round((wins / len(closed_trades)) * 100.0, 1) if closed_trades else 0.0,
            "net_pnl_usd": realized_pnl,
            "unrealized_pnl_usd": unrealized_pnl,
        },
        "mt5_tick": mt5_tick,
        "ml_forecast": ml_forecast,
        "market_regime": market_regime,
        "hourly_volatility": hourly_volatility,
        "briefing": briefing,
        "strategy_order_plans": strategy_plans,
        "forward_summary": forward_summary,
        "journal_today": journal_today,
        "backtest_summary": _load_backtest_summary(),
        "indicators": indicators,
    }


def execute_guarded_mt5_demo_order(data: dict) -> dict:
    """Chạy đầy đủ GoldExecutionGate trước khi cho phép đặt lệnh MT5 Demo (Market/Limit/Stop) và ghi Nhật ký."""
    side = str(data.get("side", "BUY")).strip().upper()
    order_type = str(data.get("order_type", "MARKET")).strip().upper()
    symbol = str(data.get("symbol", "XAUUSD")).strip() or "XAUUSD"
    account_balance = float(data.get("account_balance", config.GOLD_DEFAULT_BALANCE_USD))
    risk_pct = float(data.get("risk_pct", config.GOLD_RISK_PER_TRADE_PCT))
    rr_ratio = float(data.get("rr_ratio", 2.0))
    sl_distance = float(data.get("sl_distance", 5.0) or 5.0)
    tp_price = float(data["tp_price"]) if data.get("tp_price") not in (None, "", 0) else None
    source = str(data.get("source", "TV_FX_IDC")).strip().upper()
    confirmed_by_user = bool(data.get("confirmed", False))

    if order_type not in {"MARKET", "LIMIT", "STOP"}:
        return {"executed": False, "blocked_by_gate": True, "reason": f"Kiểu lệnh không hợp lệ: {order_type}"}

    requested_entry = float(data["entry_price"]) if data.get("entry_price") not in (None, "", 0) else None
    if order_type in {"LIMIT", "STOP"} and (requested_entry is None or requested_entry <= 0):
        return {
            "executed": False,
            "blocked_by_gate": True,
            "reason": f"Lệnh chờ {order_type} yêu cầu giá đặt hợp lệ (`entry_price > 0`)",
        }

    journal = GoldTradeJournal()
    if not confirmed_by_user:
        return {
            "executed": False,
            "blocked_by_gate": True,
            "reason": "Yêu cầu xác nhận từ người dùng (`confirmed: true`) trước khi đặt lệnh MT5",
        }

    # Lấy dữ liệu hiện tại để đo ATR, giá spot, lịch tin & độ trễ
    cal_events, cal_ok, cal_err = get_cached_calendar_status()
    now_utc = datetime.now(timezone.utc)

    mt5_tick = fetch_mt5_tick(symbol)
    entry_price = requested_entry
    spread_usd = None
    if mt5_tick.get("connected"):
        if entry_price is None:
            entry_price = float(mt5_tick["ask"] if side == "BUY" else mt5_tick["bid"])
        spread_usd = float(mt5_tick.get("spread_usd", 0.0))
        if mt5_tick.get("account_balance"):
            account_balance = float(mt5_tick["account_balance"])

    atr_now = None
    atr_base = None
    last_closed_range = None
    data_age_seconds = None
    try:
        tail_m15, _ = fetch_live_gold_m15(source=source if source != "CSV" else "TV_FX_IDC", limit=160)
        closed_m15 = tail_m15.iloc[:-1] if len(tail_m15) > 20 else tail_m15
        atr_s = compute_atr(closed_m15, period=14)
        atr_now = float(atr_s.iloc[-1])
        atr_base = float(atr_s.iloc[-min(len(atr_s), 51) : -1].mean())
        last_closed_range = float(closed_m15["high"].iloc[-1] - closed_m15["low"].iloc[-1])
        last_bar_utc = tail_m15.index[-1].to_pydatetime().replace(tzinfo=timezone.utc)
        data_age_seconds = max(0.0, (now_utc - last_bar_utc).total_seconds())
        if entry_price is None:
            entry_price = float(tail_m15["close"].iloc[-1])
    except Exception:
        if entry_price is None:
            entry_price = float(data.get("entry_price", 0.0) or 0.0)

    status_info = fetch_status()
    gate = GoldExecutionGate(journal=journal)
    decision = gate.evaluate(
        side=side,
        entry_price=entry_price or 0.0,
        sl_distance=sl_distance,
        account_balance=account_balance,
        risk_pct=risk_pct,
        rr_ratio=rr_ratio,
        now_utc=now_utc,
        calendar_events=cal_events,
        calendar_healthy=cal_ok,
        calendar_error=cal_err,
        atr_current=atr_now,
        atr_baseline=atr_base,
        last_closed_bar_range=last_closed_range,
        spread_usd=spread_usd,
        trading_enabled=status_info["trading_enabled"],
        require_kill_switch=True,
        data_age_seconds=data_age_seconds,
    )

    if not decision.approved:
        journal.append(
            {
                "event_type": "ORDER_BLOCKED",
                "symbol": symbol,
                "side": side,
                "entry_price": entry_price,
                "sl_distance": sl_distance,
                "risk_pct": risk_pct,
                "reason": decision.to_dict()["reason"],
                "gate": decision.to_dict(),
            }
        )
        return {
            "executed": False,
            "blocked_by_gate": True,
            "reason": decision.to_dict()["reason"],
            "gate": decision.to_dict(),
        }

    approved_plan = decision.trade_plan or {}
    out = send_mt5_demo_order(
        side=side,
        lot=float(approved_plan["lot_size"]),
        sl_distance=float(approved_plan["sl_distance"]),
        rr_ratio=rr_ratio,
        symbol=symbol,
        order_type=order_type,
        entry_price=requested_entry,
        tp_price=tp_price,
    )
    out["gate"] = decision.to_dict()

    journal.append(
        {
            "event_type": "ORDER_EXECUTED" if out.get("executed") else "ORDER_FAILED",
            "order_type": out.get("order_type", order_type),
            "is_pending": bool(out.get("is_pending", order_type != "MARKET")),
            "symbol": out.get("symbol", symbol),
            "side": side,
            "order_id": out.get("order_id"),
            "deal_id": out.get("deal_id"),
            "lot_size": out.get("volume", approved_plan.get("lot_size")),
            "entry_price": out.get("price", entry_price),
            "sl": out.get("sl", approved_plan.get("stop_loss")),
            "tp": out.get("tp", approved_plan.get("take_profit")),
            "sl_distance": approved_plan.get("sl_distance"),
            "actual_risk_usd": approved_plan.get("actual_risk_usd"),
            "reason": out.get("reason") if not out.get("executed") else "Executed via GoldExecutionGate",
        }
    )
    return out


def execute_guarded_mt5_trailing_sync(data: dict | None = None) -> dict:
    """Đồng bộ dời hòa vốn BE & Trailing SL sang vị thế đang mở trên MT5 Demo (tuân thủ Kill Switch)."""
    req = data or {}
    if not config.GOLD_TRADING_ENABLED:
        return {
            "ok": False,
            "blocked_by_gate": True,
            "checked": 0,
            "modified": 0,
            "reason": "Kill Switch đang TẮT (GOLD_TRADING_ENABLED=0) — không sửa lệnh MT5",
        }
    symbol = str(req.get("symbol", "XAUUSD")).strip() or "XAUUSD"
    source = str(req.get("source", "TV_FX_IDC")).strip().upper()
    h1_atr = float(req.get("h1_atr") or 0.0)
    if h1_atr <= 0.0:
        try:
            tail_m15, _ = fetch_live_gold_m15(source=source if source != "CSV" else "TV_FX_IDC", limit=320)
            closed_m15 = tail_m15.iloc[:-1] if len(tail_m15) > 20 else tail_m15
            h1_df = resample_ohlc(closed_m15, "1h", drop_incomplete=True)
            if len(h1_df) >= 15:
                h1_atr = float(compute_atr(h1_df, period=14).iloc[-1])
        except Exception:
            h1_atr = 12.0
    h1_atr = max(h1_atr, 1.0)

    out = sync_mt5_demo_positions_trailing(symbol=symbol, h1_atr=h1_atr)
    if out.get("modified"):
        journal = GoldTradeJournal()
        for item in out.get("details") or []:
            if item.get("modified"):
                journal.append(
                    {
                        "event_type": "TRAILING_SL_MODIFIED",
                        "symbol": out.get("symbol", symbol),
                        "ticket": item.get("ticket"),
                        "side": item.get("side"),
                        "new_sl": item.get("new_sl"),
                        "r_now": item.get("r_now"),
                        "reason": item.get("reason"),
                    }
                )
    return out


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass

    def _is_authorized(self) -> bool:
        expected = config.DASHBOARD_API_TOKEN
        if not expected:
            return True
        auth_header = (self.headers.get("Authorization") or "").strip()
        token_header = (self.headers.get("X-API-Token") or "").strip()
        return auth_header == f"Bearer {expected}" or token_header == expected

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            self._send_json(200, {"ok": True, "symbol": "XAUUSD"})
            return

        if parsed.path == "/api/status":
            try:
                self._send_json(200, fetch_status())
                return
            except Exception as exc:  # pragma: no cover
                self._send_json(500, {"error": str(exc)})
                return

        if parsed.path == "/api/gold/live_bar":
            try:
                qs = parse_qs(parsed.query)
                source = str(qs.get("source", ["TV_FX_IDC"])[0]).strip().upper()
                tf = str(qs.get("tf", ["M15"])[0]).strip().upper()
                if source not in ("TV_FX_IDC", "TV_OANDA", "MT5", "MT5_AUTO", "LIVE", "LIVE_XAUUSD", "LIVE_247", "LIVE_PAXG", "LIVE_GC"):
                    self._send_json(200, {"ok": True, "is_live": False, "skipped": True, "source": source, "timeframe": tf})
                    return
                self._send_json(200, fetch_live_tick_bar(source=source, timeframe=tf))
                return
            except Exception as exc:  # pragma: no cover
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

        if parsed.path == "/api/gold/stream":
            qs = parse_qs(parsed.query)
            source = str(qs.get("source", ["TV_FX_IDC"])[0]).strip().upper()
            tf = str(qs.get("tf", ["M15"])[0]).strip().upper()
            once = qs.get("once", ["0"])[0] == "1"
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            try:
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

            if source not in ("TV_FX_IDC", "TV_OANDA", "MT5", "MT5_AUTO", "LIVE", "LIVE_XAUUSD", "LIVE_247", "LIVE_PAXG", "LIVE_GC"):
                msg = json.dumps({"ok": True, "is_live": False, "skipped": True, "source": source, "timeframe": tf}, ensure_ascii=False)
                try:
                    self.wfile.write(f"event: tick\ndata: {msg}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return

            tv_res = TF_TO_TV_RESOLUTION.get(tf, "15")
            step_sec = TV_RES_TO_STEP_SEC.get(tv_res, 900)
            is_tv_ws = source in ("TV_FX_IDC", "TV_OANDA")
            tv_sym = "OANDA:XAUUSD" if source == "TV_OANDA" else "FX_IDC:XAUUSD"
            stream = _get_tv_stream(tv_sym, tv_resolution=tv_res) if is_tv_ws else None

            last_seq = -1
            last_payload_key = None
            start_t = time.time()
            max_stream_sec = float(os.environ.get("SSE_MAX_SECONDS", "300"))
            try:
                while (time.time() - start_t) < max_stream_sec:
                    if stream is not None:
                        bar, ts_update, seq, server_ts = stream.wait_for_update(last_seq, timeout=8.0)
                        last_seq = seq
                        if bar is None:
                            payload = fetch_live_tick_bar(source=source, timeframe=tf)
                            if not once:
                                time.sleep(0.12)
                        else:
                            now_t = time.time()
                            payload = {
                                "ok": True,
                                "is_live": True,
                                "source": source,
                                "timeframe": tf,
                                "bar": bar,
                                "spot_price": bar["close"],
                                "server_time": round(server_ts if server_ts > 0 else now_t, 3),
                                "bar_duration_sec": step_sec,
                                "age_seconds": round(max(0.0, now_t - ts_update), 2),
                                "seq": seq,
                                "streaming": True,
                            }
                    else:
                        payload = fetch_live_tick_bar(source=source, timeframe=tf)
                        if not once:
                            time.sleep(0.35)

                    bar_d = payload.get("bar") or {}
                    pkey = (bar_d.get("time"), bar_d.get("close"), bar_d.get("high"), bar_d.get("low"), bar_d.get("volume"))
                    if (bar_d and pkey != last_payload_key) or once:
                        last_payload_key = pkey
                        out = json.dumps(payload, default=str, ensure_ascii=False)
                        self.wfile.write(f"event: tick\ndata: {out}\n\n".encode("utf-8"))
                    else:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    if once:
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        if parsed.path == "/api/gold/chart":
            try:
                qs = parse_qs(parsed.query)
                tf = qs.get("tf", ["M15"])[0]
                bars = int(qs.get("bars", ["360"])[0])
                balance = float(qs.get("balance", ["1000"])[0])
                risk_pct = float(qs.get("risk_pct", ["0.01"])[0])
                offset = int(qs.get("offset", ["0"])[0])
                source = qs.get("source", ["TV_FX_IDC"])[0]
                sr_mode = qs.get("sr_mode", ["intraday"])[0]
                strategy = qs.get("strategy", ["ML_SIGNAL"])[0]
                payload = build_gold_chart_payload(
                    timeframe=tf,
                    bars_count=bars,
                    account_balance=balance,
                    risk_pct=risk_pct,
                    end_offset_bars=offset,
                    source=source,
                    sr_mode=sr_mode,
                    strategy=strategy,
                )
                self._send_json(200, payload)
                return
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return

        if parsed.path == "/api/gold/journal":
            try:
                qs = parse_qs(parsed.query)
                balance = float(qs.get("balance", [str(config.GOLD_DEFAULT_BALANCE_USD)])[0])
                self._send_json(200, GoldTradeJournal().summary(initial_balance=balance))
                return
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return

        if parsed.path == "/api/gold/forward_summary":
            try:
                qs = parse_qs(parsed.query)
                balance = float(qs.get("balance", ["5000.0"])[0])
                self._send_json(200, ForwardPaperTracker().summary(initial_balance=balance))
                return
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
                return

        if parsed.path == "/api/gold/backtest_summary":
            summary = _load_backtest_summary()
            if summary is None:
                self._send_json(404, {"error": "Chưa có kết quả backtest; hãy chạy scripts/run_gold_sr_backtest.py"})
                return
            self._send_json(200, summary)
            return

        if parsed.path in ("/", "/index.html"):
            index_path = os.path.join(DASHBOARD_DIR, "index.html")
            with open(index_path, "r", encoding="utf-8") as f:
                html = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
            return

        if parsed.path == "/api/gold/mt5_tick":
            self._send_json(200, fetch_mt5_tick("XAUUSD"))
            return

        if parsed.path == "/api/gold/ml_status":
            try:
                bundle = load_active_live_ml_signal_bundle()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "version": bundle.get("version"),
                        "trained_at": bundle.get("trained_at"),
                        "metrics": bundle.get("metrics", {}),
                        "top_weights": bundle.get("top_weights", {}),
                        "learning_history": get_ml_learning_history(limit=8),
                        "ml_forward_stats": compute_ml_forward_stats(),
                        "auto_learn_state": get_ml_auto_learn_state(),
                    },
                )
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0") or 0)
        if not self._is_authorized():
            if 0 < length <= 65536:
                try:
                    self.rfile.read(length)
                except OSError:
                    pass
            self.close_connection = True
            self._send_json(401, {"error": "Unauthorized: thiếu hoặc sai DASHBOARD_API_TOKEN"})
            return

        raw_body = self.rfile.read(length).decode("utf-8") if 0 < length <= 1_048_576 else "{}"

        if parsed.path == "/api/gold/alert_tick":
            try:
                data = json.loads(raw_body or "{}")
                out = run_forward_tick(
                    source=str(data.get("source", "TV_FX_IDC")),
                    strategy=str(data.get("strategy", "ML_SIGNAL")),
                    balance=float(data.get("balance", 5000.0)),
                    risk_pct=float(data.get("risk_pct", config.GOLD_RISK_PER_TRADE_PCT)),
                    notify_telegram=bool(data.get("notify_telegram", True)),
                    notify_blocked=bool(data.get("notify_blocked", True)),
                    notify_heartbeat=bool(data.get("notify_heartbeat", False)),
                    heartbeat_minutes=int(data.get("heartbeat_minutes", 60)),
                )
                self._send_json(200, out)
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

        if parsed.path == "/api/gold/ml_retrain":
            try:
                data = json.loads(raw_body or "{}")
                src = str(data.get("source", "TV_FX_IDC")).strip().upper()
                live_df = None
                src_label = src
                if src != "CSV":
                    try:
                        live_df, fetched_label = fetch_live_gold_m15(source=src, limit=1200)
                        src_label = fetched_label
                    except Exception:
                        live_df = None
                res = retrain_live_ml_signal_bundle(live_frame=live_df, source_label=src_label)
                self._send_json(
                    200,
                    {
                        "ok": res["ok"],
                        "approved": res["approved"],
                        "saved": res["saved"],
                        "reason": res["reason"],
                        "log_entry": res["log_entry"],
                        "metrics": res["metrics"],
                        "learning_history": get_ml_learning_history(limit=8),
                        "ml_forward_stats": compute_ml_forward_stats(),
                        "auto_learn_state": get_ml_auto_learn_state(),
                    },
                )
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

        if parsed.path == "/api/gold/ml_auto_config":
            try:
                data = json.loads(raw_body or "{}")
                enabled = data.get("enabled") if "enabled" in data else None
                interval_minutes = int(data["interval_minutes"]) if "interval_minutes" in data and data["interval_minutes"] is not None else None
                min_new_bars = int(data["min_new_bars"]) if "min_new_bars" in data and data["min_new_bars"] is not None else None
                state = save_ml_auto_learn_config(
                    enabled=enabled,
                    interval_minutes=interval_minutes,
                    min_new_bars=min_new_bars,
                )
                run_res: dict | None = None
                if bool(data.get("run_now")):
                    src = str(data.get("source", "TV_FX_IDC")).strip().upper()
                    live_df = None
                    src_label = src
                    if src != "CSV":
                        try:
                            live_df, fetched_label = fetch_live_gold_m15(source=src, limit=1200)
                            src_label = fetched_label
                        except Exception:
                            live_df = None
                    run_res = maybe_run_continuous_ml_learning(live_frame=live_df, source_label=src_label, force=True)
                    state = run_res.get("state", get_ml_auto_learn_state())
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "auto_learn_state": state,
                        "run_result": run_res,
                        "learning_history": get_ml_learning_history(limit=8),
                        "ml_forward_stats": compute_ml_forward_stats(),
                    },
                )
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

        if parsed.path == "/api/gold/telegram/config":
            try:
                data = json.loads(raw_body or "{}")
                bot_token = str(data.get("bot_token", "")).strip()
                chat_id = str(data.get("chat_id", "")).strip()
                saved = save_telegram_credentials_to_env(bot_token=bot_token, chat_id=chat_id)
                ping_res = {"sent": False, "skipped": True}
                if bool(data.get("send_test", True)):
                    ping_res = send_telegram_message(
                        "🔔 Kết nối XAUUSD Quant Terminal Telegram thành công!\n"
                        f"• Chat ID: {saved['chat_id']}\n"
                        "• Hệ thống sẵn sàng gửi cảnh báo tín hiệu & kiểm tra lệnh."
                    )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        **saved,
                        "test_sent": bool(ping_res.get("sent")),
                        "test_reason": ping_res.get("reason"),
                    },
                )
                return
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
                return

        if parsed.path == "/api/gold/telegram/test":
            try:
                data = json.loads(raw_body or "{}")
                custom_text = str(data.get("text", "")).strip()
                if custom_text:
                    text = custom_text
                else:
                    status = fetch_status()
                    try:
                        src = str(data.get("source", "TV_FX_IDC"))
                        payload = build_gold_chart_payload(source=src, sr_mode="intraday", strategy="ML_SIGNAL", bars_count=120)
                        spot = float((payload.get("sr_map") or {}).get("price", 0.0))
                        ml = payload.get("ml_forecast") or {}
                        ng = payload.get("news_gate") or {}
                        gate_txt = "AN TOÀN" if ng.get("allowed", True) else f"TẠM KHÓA ({ng.get('reason', '')})"
                        text = (
                            "🔔 TEST CẢNH BÁO XAUUSD QUANT TERMINAL\n"
                            f"• Giá Spot: ${spot:.2f} ({payload.get('source_label', src)})\n"
                            f"• ML_SIGNAL: {ml.get('ml_signal_action', 'WAIT')} | Vol kỳ vọng ~${ml.get('expected_range_usd', '--')}\n"
                            f"• Cổng Tin & Biến Động: {gate_txt}\n"
                            f"• Chế độ Server: {status.get('mode', 'OBSERVE_PAPER')}"
                        )
                    except Exception:
                        text = (
                            "🔔 TEST CẢNH BÁO XAUUSD QUANT TERMINAL\n"
                            f"• Kết nối Server thành công | Chế độ: {status.get('mode', 'OBSERVE_PAPER')}"
                        )
                result = send_telegram_message(text)
                self._send_json(
                    200,
                    {
                        **result,
                        "telegram_configured": bool(is_telegram_configured()),
                        "preview": text,
                    },
                )
                return
            except Exception as exc:
                self._send_json(500, {"sent": False, "reason": str(exc)})
                return

        if parsed.path == "/api/gold/telegram":
            try:
                data = json.loads(raw_body or "{}")
                text = data.get("text", "")
                if not text:
                    payload = build_gold_chart_payload(source="TV_FX_IDC", sr_mode="intraday")
                    text = payload["briefing"]["text"]
                result = send_telegram_message(text)
                self._send_json(200, result)
                return
            except Exception as exc:
                self._send_json(500, {"sent": False, "reason": str(exc)})
                return

        if parsed.path == "/api/gold/mt5_order":
            try:
                data = json.loads(raw_body or "{}")
                out = execute_guarded_mt5_demo_order(data)
                self._send_json(200, out)
                return
            except Exception as exc:
                self._send_json(500, {"executed": False, "reason": str(exc)})
                return

        if parsed.path == "/api/gold/mt5_sync_trailing":
            try:
                data = json.loads(raw_body or "{}")
                out = execute_guarded_mt5_trailing_sync(data)
                self._send_json(200, out)
                return
            except Exception as exc:
                self._send_json(500, {"ok": False, "reason": str(exc)})
                return

        if parsed.path == "/api/gold/journal/close":
            try:
                data = json.loads(raw_body or "{}")
                net_pnl = float(data["net_pnl_usd"])
                risk_usd = float(data.get("initial_risk_usd", 10.0) or 10.0)
                rec = GoldTradeJournal().append(
                    {
                        "event_type": "TRADE_CLOSED",
                        "symbol": data.get("symbol", "XAUUSD"),
                        "order_id": data.get("order_id"),
                        "side": str(data.get("side", "BUY")).upper(),
                        "net_pnl_usd": round(net_pnl, 2),
                        "initial_risk_usd": round(risk_usd, 2),
                        "r_multiple": compute_r_multiple(net_pnl, risk_usd),
                        "notes": str(data.get("notes", "")),
                    }
                )
                self._send_json(200, {"recorded": True, "record": rec, "today": GoldTradeJournal().daily_stats()})
                return
            except Exception as exc:
                self._send_json(400, {"recorded": False, "error": str(exc)})
                return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        return


def start_embedded_forward_worker(
    stop_event: threading.Event,
    *,
    interval_seconds: int = config.GOLD_FORWARD_INTERVAL_SECONDS,
    source: str = "TV_FX_IDC",
    strategy: str = "ML_SIGNAL",
    balance: float = 5000.0,
    risk_pct: float = config.GOLD_RISK_PER_TRADE_PCT,
    notify_telegram: bool = True,
    sync_mt5_trailing: bool = False,
) -> threading.Thread:
    """Chạy worker quét Forward M15 định kỳ trong thread nền gắn cùng vòng đời Dashboard."""
    safe_interval = max(15, int(interval_seconds))

    def _loop() -> None:
        while not stop_event.is_set():
            try:
                out = run_forward_tick(
                    source=source,
                    strategy=strategy,
                    balance=balance,
                    risk_pct=risk_pct,
                    notify_telegram=notify_telegram,
                    sync_mt5_trailing=sync_mt5_trailing,
                )
                spot = out.get("spot_price")
                action = (out.get("ml_snapshot") or {}).get("ml_signal_action", "HOLD")
                print(
                    f"[ForwardWorker] spot=${spot} | ML={action} | opened={bool(out.get('opened_now'))} | closed={bool(out.get('closed_now'))}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[ForwardWorker] lỗi tick: {exc}", flush=True)
            stop_event.wait(safe_interval)

    thread = threading.Thread(target=_loop, name="gold-forward-worker", daemon=True)
    thread.start()
    return thread


def start_embedded_continuous_ml_worker(
    stop_event: threading.Event,
    *,
    source: str = "TV_FX_IDC",
    check_interval_seconds: int = 60,
) -> threading.Thread:
    """Thread nền tự động tích lũy nến Live + Walk-Forward retrain định kỳ khi không chạy ForwardWorker."""
    safe_check = max(30, int(check_interval_seconds))

    def _ml_loop() -> None:
        stop_event.wait(15)
        while not stop_event.is_set():
            try:
                st = get_ml_auto_learn_state()
                if st.get("enabled", True):
                    out = maybe_run_continuous_ml_learning(source_label=source)
                    if out.get("triggered"):
                        print(
                            f"[AutoML] approved={out.get('approved')} | {out.get('reason')}",
                            flush=True,
                        )
            except Exception as exc:
                print(f"[AutoML] lỗi chu kỳ: {exc}", flush=True)
            stop_event.wait(safe_check)

    thread = threading.Thread(target=_ml_loop, name="gold-continuous-ml-worker", daemon=True)
    thread.start()
    return thread


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XAUUSD Quant Dashboard + Optional Embedded Forward Worker")
    parser.add_argument("--with-worker", action="store_true", help="Bật worker Forward-test nền mỗi N giây")
    parser.add_argument("--interval", type=int, default=config.GOLD_FORWARD_INTERVAL_SECONDS, help="Chu kỳ quét giây (mặc định 60)")
    parser.add_argument("--source", default="TV_FX_IDC", help="Nguồn nến LIVE (TV_FX_IDC / TV_OANDA / TV_SAXO)")
    parser.add_argument("--strategy", default="ML_SIGNAL", help="Chiến lược Forward (mặc định ML_SIGNAL)")
    parser.add_argument("--balance", type=float, default=5000.0, help="Vốn mô phỏng USD")
    parser.add_argument("--risk-pct", type=float, default=config.GOLD_RISK_PER_TRADE_PCT, help="Rủi ro mỗi lệnh")
    parser.add_argument("--no-telegram", action="store_true", help="Tắt gửi Telegram (chỉ ghi paper_sim.jsonl)")
    parser.add_argument("--sync-mt5-trailing", action="store_true", help="Bật tự đồng bộ BE/Trailing SL sang vị thế Demo MT5")
    args = parser.parse_args()

    os.makedirs(DASHBOARD_DIR, exist_ok=True)
    worker_stop_event = threading.Event()
    enable_worker = bool(args.with_worker or config.GOLD_ENABLE_BACKGROUND_WORKER)
    if enable_worker:
        start_embedded_forward_worker(
            worker_stop_event,
            interval_seconds=args.interval,
            source=args.source,
            strategy=args.strategy,
            balance=args.balance,
            risk_pct=args.risk_pct,
            notify_telegram=not args.no_telegram,
            sync_mt5_trailing=bool(args.sync_mt5_trailing or config.GOLD_SYNC_MT5_TRAILING),
        )
        print(f"Embedded Forward Worker ENABLED (interval={max(15, int(args.interval))}s, source={args.source}, strategy={args.strategy})", flush=True)
    else:
        start_embedded_continuous_ml_worker(worker_stop_event, source=args.source)
        print(f"Embedded Continuous ML Worker ENABLED (source={args.source})", flush=True)

    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    print(f"Dashboard running on http://{HOST}:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard...")
        worker_stop_event.set()
        server.server_close()
