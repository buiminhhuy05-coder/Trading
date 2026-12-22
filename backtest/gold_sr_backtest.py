"""Engine Backtest 2 năm cho các chiến lược XAUUSD (MTF Trend Pullback, H1 Donchian Trail, S/R Candle).

Đặc điểm chuẩn kiểm định:
- Tách nghiêm ngặt In-Sample (2024) và Out-of-Sample (2025), tuyệt đối không lookahead.
- Không chồng lệnh (tối đa 1 vị thế mở tại một thời điểm — tôn trọng thực tế ký quỹ).
- Vào lệnh tại `open[i+1]` (giá mở nến kế tiếp ngay sau khi nến tín hiệu đóng) theo mặc định.
- Chi phí Vàng thực tế (`GoldCosts`): spread động theo phiên UTC ($0.30 London/NY, $0.40 Á, $0.80 Rollover)
  + slippage $0.10 mỗi chiều (tổng vòng tròn $0.50–$1.00/oz), KHÔNG dùng phí % crypto.
- Bảo thủ SL-first trên cùng nến; hỗ trợ giới hạn giữ lệnh tối đa (`max_hold_bars` -> `TIMEOUT`),
  dời hòa vốn (`breakeven_r`) và Chandelier Trailing Stop (`trail_atr_mult`, cập nhật cuối nến hoàn toàn nhân quả).
- Áp kỷ luật rủi ro thật: lot làm tròn xuống (`floor`), chặn lệnh vượt trần risk/leverage,
  và quy tắc dừng giao dịch trong ngày sau 2 lệnh thua liên tiếp (`max_daily_consecutive_losses`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ai_engine.ml_signal_strategy import find_ml_signal_trades
from common.quant_formulas import (
    compute_atr,
    compute_gold_pnl_usd,
    compute_gold_trade_plan,
    compute_r_multiple,
    compute_strategy_metrics,
    infer_bar_timedelta,
    session_spread_usd_utc,
)
from feature_engine.candle_patterns import find_contextual_signals, find_sideway_range_sr_trades
from feature_engine.support_resistance import apply_front_run_tp_with_sr, build_sr_map, normalize_ohlc, resample_ohlc
from feature_engine.trend_pullback_strategy import (
    find_h1_donchian_trail_signals,
    find_mtf_trend_pullback_signals,
)

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GOLD_M15_CSV = os.path.join(ROOT_DIR, "data", "processed", "gold", "XAUUSD_M15_2024_2025.csv")


@dataclass(frozen=True)
class GoldBacktestConfig:
    strategy_name: str = "MTF_TREND_PULLBACK"  # ML_SIGNAL | MTF_TREND_PULLBACK | H1_DONCHIAN_TRAIL | SR_REVERSAL
    initial_balance: float = 5000.0
    risk_pct: float = 0.01
    rr_ratio: float | None = 2.5
    max_leverage: float = 15.0
    slippage_usd_per_side: float = 0.10
    commission_usd_per_side: float = 0.0
    use_session_spread: bool = True
    fixed_spread_usd: float = 0.30
    extra_spread_usd: float = 0.0
    max_hold_bars: int = 72
    max_daily_consecutive_losses: int = 2
    entry_on_next_open: bool = True
    use_ml_volatility: bool = True
    min_ml_range_atr: float = 0.80
    ml_sl_multiplier: float = 2.5
    ml_sl_cap_h1_atr: float | None = 2.0
    ml_min_pred_r: float = 0.12
    ml_min_edge_margin: float = 0.05
    breakeven_r: float | None = None
    breakeven_offset_usd: float = 0.0
    trail_atr_mult: float | None = None
    trail_activation_r: float = 1.0
    # Tham số riêng cho SR_REVERSAL (để so sánh đối chứng)
    require_trend_alignment: bool = False
    require_htf_trend: bool = False
    block_rollover_utc: bool = True
    touch_tolerance_atr: float = 0.35
    pivot_k: int = 3
    lookback_bars: int = 120
    cooldown_bars: int = 6
    compound_equity: bool = False
    allow_min_lot_overshoot: bool = False
    use_front_run_tp: bool = False
    front_run_min_rr: float = 1.5
    front_run_buffer_atr_mult: float = 0.25
    max_h1_adx: float = 22.0


def load_gold_m15_utc(csv_path: str = DEFAULT_GOLD_M15_CSV) -> pd.DataFrame:
    """Đọc dữ liệu XAUUSD M15 từ CSV HistData (EST cố định -> +5h sang UTC naive)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy dữ liệu vàng tại {csv_path}")
    raw = pd.read_csv(csv_path)
    raw["open_time"] = pd.to_datetime(raw["open_time"]) + pd.Timedelta(hours=5)
    return normalize_ohlc(raw)


def _generate_strategy_signals(bars: pd.DataFrame, config: GoldBacktestConfig) -> tuple[pd.DataFrame, list[dict]]:
    name = str(config.strategy_name).strip().upper()
    if name == "H1_DONCHIAN_TRAIL":
        h1 = resample_ohlc(bars, "1h", drop_incomplete=True)
        sigs = find_h1_donchian_trail_signals(
            h1,
            lookback=20,
            sl_atr=2.0,
            cooldown_bars=config.cooldown_bars,
            max_signals=None,
            require_h4_alignment=True,
        )
        return h1, sigs

    if name == "ML_SIGNAL":
        sigs = find_ml_signal_trades(
            bars,
            min_pred_r=config.ml_min_pred_r,
            min_edge_margin=config.ml_min_edge_margin,
            rr_ratio=config.rr_ratio if config.rr_ratio is not None else 3.0,
            cooldown_bars=config.cooldown_bars,
            max_signals=None,
            use_ml_volatility=config.use_ml_volatility,
            min_ml_range_atr=config.min_ml_range_atr,
            ml_sl_multiplier=config.ml_sl_multiplier,
            sl_cap_h1_atr=config.ml_sl_cap_h1_atr,
        )
        return bars, sigs

    if name == "MTF_TREND_PULLBACK":
        sigs = find_mtf_trend_pullback_signals(
            bars,
            sl_h1_atr=1.5,
            rr_ratio=config.rr_ratio if config.rr_ratio is not None else 2.5,
            donchian_n=6,
            cooldown_bars=config.cooldown_bars,
            max_signals=None,
            require_h4_alignment=True,
            use_ml_volatility=config.use_ml_volatility,
            min_ml_range_atr=config.min_ml_range_atr,
            ml_sl_multiplier=config.ml_sl_multiplier,
        )
        return bars, sigs

    if name == "RANGE_SR_BOUNCE":
        sigs = find_sideway_range_sr_trades(
            bars,
            max_h1_adx=config.max_h1_adx,
            min_ml_range_atr=config.min_ml_range_atr,
            touch_tolerance_atr=config.touch_tolerance_atr,
            min_rr_ratio=config.front_run_min_rr,
            max_rr_ratio=config.rr_ratio if config.rr_ratio is not None else 2.8,
            pivot_k=config.pivot_k,
            lookback_bars=config.lookback_bars,
            cooldown_bars=config.cooldown_bars,
            max_signals=None,
        )
        return bars, sigs

    # SR_REVERSAL (chiến lược nến đảo chiều tại vùng cản cũ để đối chứng)
    sigs = find_contextual_signals(
        bars,
        sr_map=None,
        require_trend_alignment=config.require_trend_alignment,
        touch_tolerance_atr=config.touch_tolerance_atr,
        max_signals=None,
        pivot_k=config.pivot_k,
        lookback_bars=config.lookback_bars,
        cooldown_bars=config.cooldown_bars,
        block_rollover_utc=config.block_rollover_utc,
        require_htf_trend=config.require_htf_trend,
    )
    return bars, sigs


def compute_causal_trail_atrs(sim_df: pd.DataFrame) -> np.ndarray:
    """Trả về mảng ATR H1 hoàn toàn nhân quả cho Trailing Stop (kể cả khi `sim_df` là khung M15)."""
    if len(sim_df) == 0:
        return np.array([], dtype=float)
    step = infer_bar_timedelta(sim_df.index)
    if step < pd.Timedelta(hours=1):
        h1 = resample_ohlc(sim_df, "1h", drop_incomplete=True)
        if len(h1) > 0:
            h1_atr = compute_atr(h1, period=14)
            mapped = pd.Series(
                h1_atr.to_numpy(dtype=float),
                index=h1.index + pd.Timedelta(hours=1),
            ).reindex(sim_df.index, method="ffill").bfill()
            return mapped.to_numpy(dtype=float)
    return compute_atr(sim_df, period=14).to_numpy(dtype=float)


def step_trade_position_bar(
    open_p: float,
    high_p: float,
    low_p: float,
    atr_val: float,
    side: str,
    entry_price: float,
    cur_sl: float,
    take_profit: float | None,
    sl_distance: float,
    best_fav: float,
    breakeven_r: float | None = None,
    breakeven_offset_usd: float = 0.0,
    trail_atr_mult: float | None = None,
    trail_activation_r: float = 1.0,
    check_gap_open: bool = True,
) -> tuple[str | None, float | None, float, float, bool, bool]:
    """Cập nhật 1 nến cho vị thế đang mở (SL-first bảo thủ -> TP -> BE -> Trailing Stop)."""
    sl_dist = float(sl_distance)
    tp = float(take_profit) if take_profit is not None else None
    be_armed = False
    trail_active = False

    if side == "BUY":
        if check_gap_open and float(open_p) <= cur_sl:
            return ("WIN" if float(open_p) > entry_price else "LOSS"), float(open_p), cur_sl, best_fav, False, False
        if float(low_p) <= cur_sl:
            return ("WIN" if cur_sl > entry_price else "LOSS"), float(cur_sl), cur_sl, best_fav, False, False
        if tp is not None and float(high_p) >= tp:
            return "WIN", tp, cur_sl, max(best_fav, float(high_p)), False, False
        new_best = max(float(best_fav), float(high_p))
        fav_r = (new_best - entry_price) / sl_dist if sl_dist > 0 else 0.0
        new_sl = cur_sl
        if breakeven_r is not None and fav_r >= float(breakeven_r):
            new_sl = max(new_sl, entry_price + float(breakeven_offset_usd))
            be_armed = True
        if trail_atr_mult is not None and np.isfinite(atr_val) and fav_r >= float(trail_activation_r):
            new_sl = max(new_sl, round(new_best - float(trail_atr_mult) * float(atr_val), 2))
            trail_active = True
        return None, None, new_sl, new_best, be_armed, trail_active

    if check_gap_open and float(open_p) >= cur_sl:
        return ("WIN" if float(open_p) < entry_price else "LOSS"), float(open_p), cur_sl, best_fav, False, False
    if float(high_p) >= cur_sl:
        return ("WIN" if cur_sl < entry_price else "LOSS"), float(cur_sl), cur_sl, best_fav, False, False
    if tp is not None and float(low_p) <= tp:
        return "WIN", tp, cur_sl, min(best_fav, float(low_p)), False, False
    new_best = min(float(best_fav), float(low_p))
    fav_r = (entry_price - new_best) / sl_dist if sl_dist > 0 else 0.0
    new_sl = cur_sl
    if breakeven_r is not None and fav_r >= float(breakeven_r):
        new_sl = min(new_sl, entry_price - float(breakeven_offset_usd))
        be_armed = True
    if trail_atr_mult is not None and np.isfinite(atr_val) and fav_r >= float(trail_activation_r):
        new_sl = min(new_sl, round(new_best + float(trail_atr_mult) * float(atr_val), 2))
        trail_active = True
    return None, None, new_sl, new_best, be_armed, trail_active


def simulate_trade_exit_bars(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    trail_atrs: np.ndarray,
    side: str,
    entry_price: float,
    stop_loss: float,
    take_profit: float | None,
    sl_distance: float,
    scan_start_idx: int,
    end_idx: int,
    breakeven_r: float | None = None,
    breakeven_offset_usd: float = 0.0,
    trail_atr_mult: float | None = None,
    trail_activation_r: float = 1.0,
    check_gap_open: bool = True,
) -> tuple[str, int, float]:
    """Mô phỏng thoát lệnh từng nến (SL-first, gap-open bảo thủ, dời hòa vốn & Chandelier Trail)."""
    outcome = "TIMEOUT"
    exit_idx = end_idx
    exit_price = float(closes[end_idx])
    cur_sl = float(stop_loss)
    best_fav = float(entry_price)
    n_bars = len(closes)

    for j in range(scan_start_idx, end_idx + 1):
        atr_val = float(trail_atrs[min(j, n_bars - 1)]) if len(trail_atrs) > 0 else np.nan
        closed_out, ex_p, cur_sl, best_fav, _, _ = step_trade_position_bar(
            open_p=float(opens[j]),
            high_p=float(highs[j]),
            low_p=float(lows[j]),
            atr_val=atr_val,
            side=side,
            entry_price=entry_price,
            cur_sl=cur_sl,
            take_profit=take_profit,
            sl_distance=sl_distance,
            best_fav=best_fav,
            breakeven_r=breakeven_r,
            breakeven_offset_usd=breakeven_offset_usd,
            trail_atr_mult=trail_atr_mult,
            trail_activation_r=trail_activation_r,
            check_gap_open=check_gap_open,
        )
        if closed_out is not None and ex_p is not None:
            return closed_out, j, float(ex_p)

    return outcome, exit_idx, exit_price


def simulate_gold_sr_strategy(
    bars: pd.DataFrame,
    cfg: GoldBacktestConfig | None = None,
) -> dict[str, Any]:
    """Chạy mô phỏng không chồng lệnh với chi phí & kỷ luật Vàng thật."""
    config = cfg or GoldBacktestConfig()
    raw_df = normalize_ohlc(bars)
    if len(raw_df) < 65:
        raise ValueError("Cần tối thiểu 65 nến để chạy backtest XAUUSD")

    sim_df, raw_signals = _generate_strategy_signals(raw_df, config)
    index_pos = {ts: idx for idx, ts in enumerate(sim_df.index)}
    opens = sim_df["open"].to_numpy(dtype=float)
    highs = sim_df["high"].to_numpy(dtype=float)
    lows = sim_df["low"].to_numpy(dtype=float)
    closes = sim_df["close"].to_numpy(dtype=float)
    trail_atrs = compute_causal_trail_atrs(sim_df)
    times = sim_df.index
    n_bars = len(sim_df)

    trades: list[dict] = []
    skipped_counts = {
        "overlap_open_position": 0,
        "daily_consecutive_loss_halt": 0,
        "risk_plan_rejected": 0,
        "no_future_bars": 0,
    }

    equity = float(config.initial_balance)
    busy_until_idx = -1
    daily_consec_losses: dict = {}

    for sig in raw_signals:
        sig_ts = pd.Timestamp(sig["time"])
        sig_idx = index_pos.get(sig_ts)
        if sig_idx is None:
            continue

        entry_idx = (sig_idx + 1) if config.entry_on_next_open else sig_idx
        scan_start_idx = entry_idx if config.entry_on_next_open else (sig_idx + 1)

        if entry_idx >= n_bars or scan_start_idx >= n_bars:
            skipped_counts["no_future_bars"] += 1
            continue

        # Không chồng lệnh: chỉ mở lệnh mới SAU KHI lệnh trước đã đóng hoàn toàn
        if sig_idx <= busy_until_idx:
            skipped_counts["overlap_open_position"] += 1
            continue

        day_key = sig_ts.date()
        if (
            config.max_daily_consecutive_losses > 0
            and daily_consec_losses.get(day_key, 0) >= config.max_daily_consecutive_losses
        ):
            skipped_counts["daily_consecutive_loss_halt"] += 1
            continue

        entry_price = float(opens[entry_idx]) if config.entry_on_next_open else float(sig["entry_price"])
        sizing_balance = max(equity, 1.0) if config.compound_equity else float(config.initial_balance)
        rr_val = float(sig["rr_ratio"]) if sig.get("rr_ratio") is not None else (config.rr_ratio if config.rr_ratio is not None else 2.5)

        plan = compute_gold_trade_plan(
            account_balance=sizing_balance,
            entry_price=entry_price,
            sl_distance=sig["sl_distance"],
            side=sig["side"],
            risk_pct=config.risk_pct,
            rr_ratio=rr_val,
            max_leverage=config.max_leverage,
        )
        if not config.allow_min_lot_overshoot and not plan["approved"]:
            skipped_counts["risk_plan_rejected"] += 1
            continue

        end_idx = min(n_bars - 1, sig_idx + int(config.max_hold_bars))
        tp = float(plan["take_profit"]) if config.rr_ratio is not None else None
        if config.use_front_run_tp and tp is not None:
            causal_slice = raw_df.loc[:sig_ts].iloc[-360:]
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
                    rr_ratio=rr_val,
                    sr_map=sr_causal,
                    min_rr_ratio=config.front_run_min_rr,
                    buffer_atr_mult=config.front_run_buffer_atr_mult,
                )
                tp = float(fr["take_profit"])
        side = plan["side"]
        outcome, exit_idx, exit_price = simulate_trade_exit_bars(
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            trail_atrs=trail_atrs,
            side=side,
            entry_price=float(plan["entry_price"]),
            stop_loss=float(plan["stop_loss"]),
            take_profit=tp,
            sl_distance=float(plan["sl_distance"]),
            scan_start_idx=scan_start_idx,
            end_idx=end_idx,
            breakeven_r=config.breakeven_r,
            breakeven_offset_usd=config.breakeven_offset_usd,
            trail_atr_mult=config.trail_atr_mult,
            trail_activation_r=config.trail_activation_r,
            check_gap_open=config.entry_on_next_open,
        )

        spread_usd = (
            session_spread_usd_utc(sig_ts) if config.use_session_spread else float(config.fixed_spread_usd)
        ) + float(config.extra_spread_usd)
        pnl_info = compute_gold_pnl_usd(
            side=side,
            entry_price=plan["entry_price"],
            exit_price=exit_price,
            lot_size=plan["lot_size"],
            spread_usd=spread_usd,
            slippage_usd=config.slippage_usd_per_side,
            commission_usd=config.commission_usd_per_side,
        )
        net_pnl = pnl_info["net_pnl_usd"]
        r_mult = compute_r_multiple(net_pnl, plan["actual_risk_usd"])

        equity = round(equity + net_pnl, 2)
        busy_until_idx = exit_idx

        exit_day = times[exit_idx].date()
        if net_pnl < 0:
            daily_consec_losses[exit_day] = daily_consec_losses.get(exit_day, 0) + 1
            if exit_day != day_key:
                daily_consec_losses[day_key] = daily_consec_losses.get(day_key, 0) + 1
        elif net_pnl > 0:
            daily_consec_losses[exit_day] = 0

        trades.append(
            {
                **sig,
                **plan,
                "outcome": outcome,
                "exit_time": times[exit_idx].isoformat(),
                "exit_price": round(exit_price, 2),
                "bars_held": int(exit_idx - entry_idx),
                "spread_usd": round(spread_usd, 2),
                "gross_pnl_usd": pnl_info["gross_pnl_usd"],
                "cost_usd": pnl_info["cost_usd"],
                "net_pnl_usd": net_pnl,
                "r_multiple": r_mult,
                "equity_after": equity,
            }
        )

    metrics = compute_strategy_metrics(
        net_pnls_usd=[t["net_pnl_usd"] for t in trades],
        r_multiples=[t["r_multiple"] for t in trades],
        initial_balance=config.initial_balance,
    )
    return {
        "strategy": config.strategy_name,
        "period": f"{times[0].strftime('%Y-%m-%d')} -> {times[-1].strftime('%Y-%m-%d')}",
        "bars_count": int(n_bars),
        "raw_signals": int(len(raw_signals)),
        "skipped": skipped_counts,
        "metrics": metrics,
        "trades": trades,
    }


def evaluate_is_oos_backtest(
    bars: pd.DataFrame,
    cfg: GoldBacktestConfig | None = None,
    split_date: str = "2025-01-01",
) -> dict[str, Any]:
    """Chạy backtest tách nghiêm ngặt In-Sample (< split_date) và Out-of-Sample (>= split_date).

    Lưu ý: chạy tín hiệu trên toàn chuỗi liên tục (nhân quả hoàn toàn) rồi mới tách tập lệnh IS / OOS
    theo thời điểm vào lệnh để các đường EMA/H4 đầu năm 2025 không bị lạnh khởi tạo lại từ đầu.
    """
    config = cfg or GoldBacktestConfig()
    full_res = simulate_gold_sr_strategy(bars, cfg=config)
    split_ts = pd.Timestamp(split_date)

    trades = full_res["trades"]
    is_trades = [t for t in trades if pd.Timestamp(t["time"]) < split_ts]
    oos_trades = [t for t in trades if pd.Timestamp(t["time"]) >= split_ts]

    is_metrics = compute_strategy_metrics(
        [t["net_pnl_usd"] for t in is_trades],
        [t["r_multiple"] for t in is_trades],
        initial_balance=config.initial_balance,
    )
    oos_metrics = compute_strategy_metrics(
        [t["net_pnl_usd"] for t in oos_trades],
        [t["r_multiple"] for t in oos_trades],
        initial_balance=config.initial_balance,
    )
    full_m = full_res["metrics"]
    ci95_full = full_m.get("ci95_r")

    edge_verified = bool(
        is_metrics.get("expectancy_r", 0.0) > 0.0
        and oos_metrics.get("expectancy_r", 0.0) > 0.0
        and (oos_metrics.get("profit_factor") or 0.0) >= 1.15
        and oos_metrics.get("total_trades", 0) >= 100
        and full_m.get("total_trades", 0) >= 200
        and ci95_full is not None
        and ci95_full[0] > 0.0
    )

    return {
        "strategy": config.strategy_name,
        "initial_balance": config.initial_balance,
        "split_date": split_date,
        "edge_verified": edge_verified,
        "verdict": (
            "PASS — Có lợi thế thống kê dương cả IS (2024) lẫn OOS (2025) với CI95 > 0"
            if edge_verified
            else "FAIL — Chưa chứng minh được lợi thế dương ngoài mẫu (KHÔNG giao dịch tiền thật)"
        ),
        "in_sample": {"period": f"2024 (< {split_date})", "metrics": is_metrics},
        "out_of_sample": {"period": f"2025 (>= {split_date})", "metrics": oos_metrics},
        "full_2y": {k: v for k, v in full_res.items() if k != "trades"},
    }
