"""Worker Forward-Test & Cảnh báo Telegram tự động cho XAUUSD (`TV_FX_IDC`).

Chế độ hoạt động:
1. Dùng trực tiếp theo từng tick HTTP (`POST /api/gold/alert_tick` qua cron-job.org trên Render Free), HOẶC
2. Chạy vòng lặp nền 24/5 trên Windows / VPS:
   `.\\.venv\\Scripts\\python.exe scripts\\alert_forward_worker.py --loop --interval 60`

Tính năng cốt lõi:
- Quét `TV_FX_IDC` chỉ trên nến M15 ĐÃ ĐÓNG (`iloc[:-1]`), tuyệt đối không lookahead.
- Quản trị vị thế ảo theo đúng quy tắc Backtest (`step_trade_position_bar`: SL-first, BE `+1.0R`,
  Chandelier Trail `1.8 * ATR_H1` từ `+1.2R`, tối đa 96 nến M15).
- Chống gửi trùng thông báo (`seen_signal_keys`) kể cả khi container khởi động lại.
- Tuân thủ kỷ luật ngày (dừng sau 2 lệnh thua liên tiếp / lỗ >= 3% ngày) & News/Volatility Gate.
- Ghi toàn bộ sổ theo dõi Forward-Test vào `data/journal/paper_sim.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import config
from ai_engine.ml_signal_strategy import (
    find_ml_signal_trades,
    load_active_live_ml_signal_bundle,
    maybe_run_continuous_ml_learning,
    predict_ml_signal_snapshot,
)
from ai_engine.news_gate import evaluate_news_gate, fetch_forex_factory_calendar_with_status
from ai_engine.short_term_forecast import predict_next_bar
from backtest.gold_sr_backtest import compute_causal_trail_atrs, step_trade_position_bar
from collector.gold_realtime_feed import fetch_live_gold_m15
from collector.mt5_bridge import sync_mt5_demo_positions_trailing
from common.quant_formulas import (
    compute_atr,
    compute_gold_pnl_usd,
    compute_r_multiple,
    compute_strategy_metrics,
    session_spread_usd_utc,
)
from feature_engine.support_resistance import apply_front_run_tp_with_sr, build_sr_map, normalize_ohlc, resample_ohlc
from feature_engine.trend_pullback_strategy import find_mtf_trend_pullback_signals
from risk_engine.risk_limits import RiskLimits
from scripts.telegram_notifier import send_telegram_message

_PAPER_LOCK = threading.Lock()
_STRATEGY_RULE_PARAMS = {
    "ML_SIGNAL": {
        "rr_ratio": 3.0,
        "max_hold_bars": 96,
        "breakeven_r": 1.0,
        "breakeven_offset_usd": 0.20,
        "trail_atr_mult": 1.8,
        "trail_activation_r": 1.2,
    },
    "MTF_TREND_PULLBACK": {
        "rr_ratio": 2.5,
        "max_hold_bars": 72,
        "breakeven_r": None,
        "breakeven_offset_usd": 0.0,
        "trail_atr_mult": None,
        "trail_activation_r": 1.0,
    },
}


def _format_blocked_alert_text(blocked_rec: dict[str, Any], source_label: str) -> str:
    reasons = ", ".join(str(x) for x in (blocked_rec.get("reasons") or [])) or "Risk/News Gate"
    return (
        f"⚠️ TÍN HIỆU {blocked_rec['side']} ({blocked_rec['strategy']}) BỊ CHẶN\n"
        f"• Giá quét: ${float(blocked_rec['entry_price']):.2f} | Nến: {blocked_rec['signal_time']}\n"
        f"• Lý do: {reasons}\n"
        f"• Nguồn: {source_label}"
    )


def _format_heartbeat_text(hb_rec: dict[str, Any], summary: dict[str, Any], source_label: str) -> str:
    cm = summary.get("closed_metrics") or {}
    op = summary.get("open_position")
    pos_txt = (
        f"Đang giữ {op['side']} @ ${float(op['entry_price']):.2f} (SL ${float(op['current_sl']):.2f})"
        if op
        else "Chưa có lệnh mở"
    )
    ml_act = hb_rec.get("ml_action") or "WAIT"
    exp_rng = hb_rec.get("ml_expected_range_usd")
    exp_txt = f"~${float(exp_rng):.2f}" if exp_rng is not None else "--"
    return (
        f"💓 HEARTBEAT XAUUSD ({hb_rec['strategy']})\n"
        f"• Spot: ${float(hb_rec['spot_price']):.2f} | ML: {ml_act} | Vol 15p: {exp_txt}\n"
        f"• Vị thế Forward: {pos_txt}\n"
        f"• Quỹ Ảo: {cm.get('total_trades', 0)} lệnh | Net ${float(cm.get('net_pnl_usd', 0.0)):+.2f}\n"
        f"• Nến đóng: {hb_rec['latest_closed_bar']} | {source_label}"
    )


class ForwardPaperTracker:
    """Sổ theo dõi Forward Paper Trading bền vững dạng JSONL (`paper_sim.jsonl`)."""

    def __init__(self, journal_path: str | None = None):
        self.path = journal_path or config.GOLD_PAPER_SIM_PATH

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "id": record.get("id") or uuid.uuid4().hex[:12],
            "timestamp_utc": record.get("timestamp_utc") or datetime.now(timezone.utc).isoformat(),
            **record,
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with _PAPER_LOCK:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry

    def read_all(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        records: list[dict[str, Any]] = []
        with _PAPER_LOCK:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        if limit is not None and limit > 0:
            return records[-int(limit) :]
        return records

    def rebuild_state(self) -> dict[str, Any]:
        """Khôi phục vị thế đang mở, các tín hiệu đã gửi thông báo và danh sách lệnh đã đóng."""
        records = self.read_all()
        seen_signals: set[str] = set()
        open_positions: dict[str, dict[str, Any]] = {}
        closed_trades: list[dict[str, Any]] = []

        for rec in records:
            sig_key = rec.get("signal_key")
            if sig_key:
                seen_signals.add(str(sig_key))

            ev = str(rec.get("event_type", "")).upper()
            tid = rec.get("trade_id")
            if ev == "PAPER_OPENED" and tid:
                open_positions[tid] = dict(rec)
            elif ev == "PAPER_SYNC" and tid and tid in open_positions:
                pos = open_positions[tid]
                for field in ("last_bar_time", "current_sl", "best_fav", "bars_held", "breakeven_armed", "trailing_active"):
                    if field in rec:
                        pos[field] = rec[field]
            elif ev == "PAPER_CLOSED" and tid:
                open_positions.pop(tid, None)
                closed_trades.append(dict(rec))

        active_open = next(iter(open_positions.values()), None)
        return {
            "total_records": len(records),
            "seen_signals": seen_signals,
            "open_position": active_open,
            "closed_trades": closed_trades,
        }

    def daily_stats(self, day_utc: datetime | None = None) -> dict[str, Any]:
        now = day_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        target_day = now.astimezone(timezone.utc).date().isoformat()

        state = self.rebuild_state()
        today_closed = [
            rec for rec in state["closed_trades"]
            if str(rec.get("closed_at_utc") or rec.get("timestamp_utc", "")).startswith(target_day)
        ]

        consec_losses = 0
        daily_net = 0.0
        for rec in today_closed:
            pnl = float(rec.get("net_pnl_usd", 0.0) or 0.0)
            daily_net += pnl
            if pnl < 0:
                consec_losses += 1
            elif pnl > 0:
                consec_losses = 0

        return {
            "date_utc": target_day,
            "closed_trades": len(today_closed),
            "daily_net_pnl_usd": round(daily_net, 2),
            "consecutive_losses_today": consec_losses,
        }

    def summary(self, initial_balance: float = 5000.0) -> dict[str, Any]:
        state = self.rebuild_state()
        closed = state["closed_trades"]
        metrics = compute_strategy_metrics(
            [float(t.get("net_pnl_usd", 0.0)) for t in closed],
            [float(t.get("r_multiple", 0.0)) for t in closed],
            initial_balance=float(initial_balance),
        )
        raw_recent = self.read_all(limit=60)
        recent_events = [
            ev
            for ev in raw_recent
            if ev.get("event_type") in ("PAPER_OPENED", "PAPER_CLOSED", "SIGNAL_BLOCKED", "HEARTBEAT")
        ][-15:]
        return {
            "journal_path": self.path,
            "total_records": state["total_records"],
            "seen_signals_count": len(state["seen_signals"]),
            "open_position": state["open_position"],
            "closed_metrics": metrics,
            "today": self.daily_stats(),
            "recent_closed": closed[-10:],
            "recent_events": recent_events,
        }


def _format_open_alert_text(
    rec: dict[str, Any],
    summary_stats: dict[str, Any],
    source_label: str,
) -> str:
    m = summary_stats["closed_metrics"]
    lines = [
        f"🚨 TÍN HIỆU MỚI XAUUSD [{rec['strategy']}] — {rec['side']}",
        f"• Nguồn: {source_label} | Nến: {rec['signal_time']} UTC",
        f"• Entry dự kiến: {rec['entry_price']:.2f} | SL: {rec['initial_sl']:.2f} (-${rec['actual_risk_usd']:.2f})",
        f"• TP ({'Front-run S/R ' if rec.get('front_run_applied') else ''}1:{rec.get('effective_rr', rec['rr_ratio'])}): {rec['take_profit']:.2f} | Lot: {rec['lot_size']:.2f} ({rec['effective_leverage']}x)",
        f"• Quản trị: BE +1.0R | Chandelier Trail 1.8*ATR_H1 từ +1.2R",
    ]
    if rec.get("ml_pred_r_buy") is not None:
        lines.append(
            f"• ML Score: E[BUY]={rec['ml_pred_r_buy']:+.3f}R | E[SELL]={rec['ml_pred_r_sell']:+.3f}R | "
            f"Vol M15 ~${rec.get('ml_expected_range_usd') or '--'}"
        )
    lines.append(
        f"• Forward Track: {m['wins']}W/{m['losses']}L ({m['win_rate_pct']}%) | Net ${m['net_pnl_usd']:+.2f}"
    )
    return "\n".join(lines)


def _format_close_alert_text(rec: dict[str, Any], summary_stats: dict[str, Any]) -> str:
    m = summary_stats["closed_metrics"]
    icon = "✅" if float(rec["net_pnl_usd"]) > 0 else "❌"
    return (
        f"{icon} ĐÓNG LỆNH GIẢ LẬP [{rec['strategy']}] — {rec['side']} ({rec['outcome']})\n"
        f"• Vào: {rec['entry_price']:.2f} -> Ra: {rec['exit_price']:.2f} ({rec['closed_bar_time']} UTC)\n"
        f"• Kết quả sau phí: ${rec['net_pnl_usd']:+.2f} ({rec['r_multiple']:+.2f}R) | Giữ: {rec['bars_held']} nến M15\n"
        f"• Lũy kế Forward: {m['total_trades']} lệnh ({m['wins']}W/{m['losses']}L, WR {m['win_rate_pct']}%) | Net ${m['net_pnl_usd']:+.2f}"
    )


def run_forward_tick(
    bars: pd.DataFrame | None = None,
    source: str = "TV_FX_IDC",
    strategy: str = "ML_SIGNAL",
    balance: float = 5000.0,
    risk_pct: float = 0.01,
    tracker: ForwardPaperTracker | None = None,
    notify_telegram: bool = True,
    use_closed_bar_only: bool = True,
    max_signal_age_minutes: int = 35,
    signal_bundle: dict[str, Any] | None = None,
    calendar_events: list[dict] | tuple | None = None,
    calendar_healthy: bool | None = None,
    use_front_run_tp: bool = True,
    sync_mt5_trailing: bool = False,
    notify_blocked: bool = True,
    notify_heartbeat: bool = False,
    heartbeat_minutes: int = 60,
    auto_learn: bool | None = None,
) -> dict[str, Any]:
    """Thực thi 1 nhịp quét Forward-Test: cập nhật lệnh đang mở -> tìm tín hiệu mới -> ghi sổ & báo Telegram."""
    paper = tracker or ForwardPaperTracker()
    strat_key = str(strategy).strip().upper()
    if strat_key not in _STRATEGY_RULE_PARAMS:
        strat_key = "ML_SIGNAL"
    params = _STRATEGY_RULE_PARAMS[strat_key]

    if bars is None:
        raw_bars, source_label = fetch_live_gold_m15(source=source, limit=1200)
    else:
        raw_bars = normalize_ohlc(bars)
        source_label = f"Injected ({source})"

    if len(raw_bars) < 70:
        raise ValueError(f"Cần tối thiểu 70 nến M15 để chạy alert_forward_worker (có {len(raw_bars)})")

    closed_m15 = raw_bars.iloc[:-1] if (use_closed_bar_only and len(raw_bars) > 65) else raw_bars
    latest_closed_ts = closed_m15.index[-1]
    spot_price = float(raw_bars["close"].iloc[-1])

    if calendar_events is None or calendar_healthy is None:
        cal_events, cal_ok, cal_err = fetch_forex_factory_calendar_with_status(timeout_seconds=4)
    else:
        cal_events, cal_ok, cal_err = calendar_events, bool(calendar_healthy), None

    state = paper.rebuild_state()
    open_pos = state["open_position"]
    closed_now: dict[str, Any] | None = None
    opened_now: dict[str, Any] | None = None
    blocked_now: dict[str, Any] | None = None
    telegram_results: list[dict[str, Any]] = []

    # 1) Quản trị vị thế đang mở từng nến đã đóng mới xuất hiện sau `last_bar_time`
    if open_pos is not None:
        pos_strat_params = _STRATEGY_RULE_PARAMS.get(str(open_pos.get("strategy", strat_key)), params)
        h1_trail_atrs = compute_causal_trail_atrs(closed_m15)
        last_bar_ts = pd.Timestamp(open_pos["last_bar_time"])

        cur_sl = float(open_pos["current_sl"])
        best_fav = float(open_pos["best_fav"])
        bars_held = int(open_pos.get("bars_held", 0))
        be_armed = bool(open_pos.get("breakeven_armed", False))
        trail_active = bool(open_pos.get("trailing_active", False))
        advanced_bar = False

        opens = closed_m15["open"].to_numpy(dtype=float)
        highs = closed_m15["high"].to_numpy(dtype=float)
        lows = closed_m15["low"].to_numpy(dtype=float)
        closes = closed_m15["close"].to_numpy(dtype=float)

        for idx_bar, bar_ts in enumerate(closed_m15.index):
            if bar_ts <= last_bar_ts:
                continue
            advanced_bar = True
            bars_held += 1
            atr_val = float(h1_trail_atrs[idx_bar]) if idx_bar < len(h1_trail_atrs) else np.nan
            outcome, ex_price, cur_sl, best_fav, step_be, step_trail = step_trade_position_bar(
                open_p=opens[idx_bar],
                high_p=highs[idx_bar],
                low_p=lows[idx_bar],
                atr_val=atr_val,
                side=open_pos["side"],
                entry_price=float(open_pos["entry_price"]),
                cur_sl=cur_sl,
                take_profit=float(open_pos["take_profit"]),
                sl_distance=float(open_pos["sl_distance"]),
                best_fav=best_fav,
                breakeven_r=pos_strat_params["breakeven_r"],
                breakeven_offset_usd=pos_strat_params["breakeven_offset_usd"],
                trail_atr_mult=pos_strat_params["trail_atr_mult"],
                trail_activation_r=pos_strat_params["trail_activation_r"],
                check_gap_open=True,
            )
            be_armed = be_armed or step_be
            trail_active = trail_active or step_trail
            last_bar_ts = bar_ts

            if outcome is None and bars_held >= int(pos_strat_params["max_hold_bars"]):
                outcome = "TIMEOUT"
                ex_price = float(closes[idx_bar])

            if outcome is not None and ex_price is not None:
                pnl_info = compute_gold_pnl_usd(
                    side=open_pos["side"],
                    entry_price=float(open_pos["entry_price"]),
                    exit_price=float(ex_price),
                    lot_size=float(open_pos["lot_size"]),
                    spread_usd=float(open_pos["spread_usd"]),
                    slippage_usd=0.10,
                )
                net_pnl = pnl_info["net_pnl_usd"]
                r_mult = compute_r_multiple(net_pnl, float(open_pos["actual_risk_usd"]))
                closed_now = paper.append(
                    {
                        "event_type": "PAPER_CLOSED",
                        "trade_id": open_pos["trade_id"],
                        "signal_key": open_pos.get("signal_key"),
                        "strategy": open_pos.get("strategy", strat_key),
                        "side": open_pos["side"],
                        "signal_time": open_pos["signal_time"],
                        "entry_price": float(open_pos["entry_price"]),
                        "exit_price": round(float(ex_price), 2),
                        "closed_bar_time": bar_ts.isoformat(),
                        "closed_at_utc": bar_ts.isoformat(),
                        "outcome": outcome,
                        "bars_held": bars_held,
                        "net_pnl_usd": net_pnl,
                        "r_multiple": r_mult,
                    }
                )
                if notify_telegram:
                    sum_after = paper.summary(initial_balance=balance)
                    tg = send_telegram_message(_format_close_alert_text(closed_now, sum_after))
                    telegram_results.append({"type": "CLOSE", **tg})
                open_pos = None
                break

        if open_pos is not None and advanced_bar:
            paper.append(
                {
                    "event_type": "PAPER_SYNC",
                    "trade_id": open_pos["trade_id"],
                    "last_bar_time": last_bar_ts.isoformat(),
                    "current_sl": round(cur_sl, 2),
                    "best_fav": round(best_fav, 2),
                    "bars_held": bars_held,
                    "breakeven_armed": be_armed,
                    "trailing_active": trail_active,
                }
            )

    # 2) Quét tín hiệu MỚI nếu hiện không có vị thế mở
    bundle = signal_bundle or (load_active_live_ml_signal_bundle() if strat_key == "ML_SIGNAL" else None)
    if open_pos is None:
        if strat_key == "ML_SIGNAL":
            raw_sigs = find_ml_signal_trades(
                closed_m15,
                min_pred_r=0.12,
                min_edge_margin=0.05,
                rr_ratio=params["rr_ratio"],
                cooldown_bars=6,
                max_signals=10,
                use_ml_volatility=True,
                min_ml_range_atr=0.80,
                ml_sl_multiplier=2.5,
                sl_cap_h1_atr=2.0,
                signal_bundle=bundle,
            )
        else:
            raw_sigs = find_mtf_trend_pullback_signals(
                closed_m15,
                sl_h1_atr=1.5,
                rr_ratio=params["rr_ratio"],
                donchian_n=6,
                max_signals=10,
                use_ml_volatility=True,
            )

        max_age = pd.Timedelta(minutes=max(1, int(max_signal_age_minutes)))
        fresh_unseen = [
            s for s in raw_sigs
            if f"{strat_key}:{s['time']}" not in state["seen_signals"]
            and (latest_closed_ts - pd.Timestamp(s["time"])) <= max_age
        ]
        if fresh_unseen:
            sig = fresh_unseen[-1]
            sig_ts = pd.Timestamp(sig["time"])
            sig_key = f"{strat_key}:{sig['time']}"
            next_bars = raw_bars[raw_bars.index > sig_ts]
            entry_price = float(next_bars["open"].iloc[0]) if len(next_bars) > 0 else float(sig["entry_price"])

            atr_s = compute_atr(closed_m15, period=14)
            atr_now = float(atr_s.iloc[-1])
            atr_base = float(atr_s.iloc[-min(len(atr_s), 51) : -1].mean()) if len(atr_s) > 2 else atr_now
            last_rng = float(closed_m15["high"].iloc[-1] - closed_m15["low"].iloc[-1])
            spread_usd = session_spread_usd_utc(sig_ts)
            gate_time = sig_ts.to_pydatetime().replace(tzinfo=timezone.utc) if sig_ts.tzinfo is None else sig_ts.to_pydatetime()

            ng = evaluate_news_gate(
                now=gate_time,
                events=cal_events,
                atr_current=atr_now,
                atr_baseline=atr_base,
                last_bar_range=last_rng,
                calendar_healthy=cal_ok,
                fail_closed_on_calendar_error=True,
                calendar_error=cal_err,
                spread_usd=spread_usd,
                max_spread_usd=config.GOLD_MAX_SPREAD_USD,
                block_rollover_utc=config.GOLD_BLOCK_ROLLOVER_UTC,
            ).to_dict()

            d_stats = paper.daily_stats(day_utc=gate_time)
            block_reasons: list[str] = []
            if d_stats["consecutive_losses_today"] >= config.GOLD_MAX_DAILY_CONSECUTIVE_LOSSES:
                block_reasons.append(
                    f"Đạt giới hạn {d_stats['consecutive_losses_today']}/{config.GOLD_MAX_DAILY_CONSECUTIVE_LOSSES} lệnh thua liên tiếp"
                )
            if d_stats["daily_net_pnl_usd"] <= -(float(balance) * config.GOLD_MAX_DAILY_LOSS_PCT):
                block_reasons.append(f"Đạt trần lỗ ngày (${d_stats['daily_net_pnl_usd']:.2f})")
            if not ng["allowed"]:
                block_reasons.append(ng["reason"])

            plan = RiskLimits.build_gold_trade_plan(
                account_balance=balance,
                entry_price=entry_price,
                sl_distance=float(sig["sl_distance"]),
                side=sig["side"],
                risk_pct=risk_pct,
                rr_ratio=params["rr_ratio"],
            )
            if not plan["approved"]:
                block_reasons.append(str(plan.get("reject_reason") or "Vượt trần rủi ro/đòn bẩy"))

            if block_reasons:
                blocked_now = paper.append(
                    {
                        "event_type": "SIGNAL_BLOCKED",
                        "signal_key": sig_key,
                        "strategy": strat_key,
                        "side": sig["side"],
                        "signal_time": sig["time"],
                        "entry_price": round(entry_price, 2),
                        "reasons": block_reasons,
                    }
                )
                if notify_telegram and notify_blocked:
                    tg_blk = send_telegram_message(_format_blocked_alert_text(blocked_now, source_label))
                    telegram_results.append({"type": "BLOCKED", **tg_blk})
            else:
                tp_val = float(plan["take_profit"])
                tp_dist_val = float(plan.get("tp_distance") or abs(tp_val - plan["entry_price"]))
                eff_rr_val = float(params["rr_ratio"])
                fr_applied = False
                nominal_tp_val = tp_val
                fr_zone = None
                if use_front_run_tp and len(closed_m15) >= 40:
                    try:
                        sr_causal = build_sr_map(
                            closed_m15.iloc[-min(len(closed_m15), 360) :],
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
                            rr_ratio=float(params["rr_ratio"]),
                            sr_map=sr_causal,
                            min_rr_ratio=1.5,
                        )
                        tp_val = float(fr["take_profit"])
                        tp_dist_val = float(fr["tp_distance"])
                        eff_rr_val = float(fr["effective_rr"])
                        fr_applied = bool(fr["front_run_applied"])
                        nominal_tp_val = float(fr["nominal_take_profit"])
                        fr_zone = fr.get("front_run_zone")
                    except Exception:
                        pass

                trade_id = f"FWD_{uuid.uuid4().hex[:8]}"
                opened_now = paper.append(
                    {
                        "event_type": "PAPER_OPENED",
                        "trade_id": trade_id,
                        "signal_key": sig_key,
                        "strategy": strat_key,
                        "side": plan["side"],
                        "signal_time": sig["time"],
                        "last_bar_time": sig["time"],
                        "bars_held": 0,
                        "entry_price": float(plan["entry_price"]),
                        "initial_sl": float(plan["stop_loss"]),
                        "current_sl": float(plan["stop_loss"]),
                        "take_profit": tp_val,
                        "nominal_take_profit": nominal_tp_val,
                        "sl_distance": float(plan["sl_distance"]),
                        "tp_distance": tp_dist_val,
                        "rr_ratio": float(params["rr_ratio"]),
                        "effective_rr": eff_rr_val,
                        "front_run_applied": fr_applied,
                        "front_run_zone": fr_zone,
                        "lot_size": float(plan["lot_size"]),
                        "actual_risk_usd": float(plan["actual_risk_usd"]),
                        "effective_leverage": float(plan["effective_leverage"]),
                        "spread_usd": round(spread_usd, 2),
                        "best_fav": float(plan["entry_price"]),
                        "breakeven_armed": False,
                        "trailing_active": False,
                        "ml_pred_r_buy": sig.get("ml_pred_r_buy"),
                        "ml_pred_r_sell": sig.get("ml_pred_r_sell"),
                        "ml_expected_range_usd": sig.get("ml_expected_range_usd"),
                    }
                )
                if notify_telegram:
                    sum_now = paper.summary(initial_balance=balance)
                    tg = send_telegram_message(_format_open_alert_text(opened_now, sum_now, source_label))
                    telegram_results.append({"type": "OPEN", **tg})

    mt5_trail_sync = None
    if sync_mt5_trailing and config.GOLD_TRADING_ENABLED:
        try:
            h1_df = resample_ohlc(closed_m15, "1h", drop_incomplete=True)
            h1_atr_now = float(compute_atr(h1_df, period=14).iloc[-1]) if len(h1_df) >= 15 else 12.0
            mt5_trail_sync = sync_mt5_demo_positions_trailing(symbol="XAUUSD", h1_atr=h1_atr_now)
        except Exception as exc:
            mt5_trail_sync = {"ok": False, "reason": str(exc)}

    # Snapshot trạng thái ML mới nhất trên nến đóng cuối cùng
    ml_snap: dict[str, Any] = {}
    try:
        vol_snap = predict_next_bar(raw_bars, use_closed_bar_only=use_closed_bar_only)
        ml_snap.update(vol_snap)
        sig_snap = predict_ml_signal_snapshot(
            raw_bars,
            use_closed_bar_only=use_closed_bar_only,
            signal_bundle=bundle if strat_key == "ML_SIGNAL" else load_active_live_ml_signal_bundle(),
        )
        ml_snap.update(sig_snap)
    except Exception as exc:
        ml_snap["error"] = str(exc)

    heartbeat_now: dict[str, Any] | None = None
    if notify_heartbeat and opened_now is None and closed_now is None and blocked_now is None:
        now_utc = datetime.now(timezone.utc)
        min_gap_sec = max(0, int(heartbeat_minutes)) * 60
        last_hb = next(
            (r for r in reversed(paper.read_all(limit=120)) if r.get("event_type") == "HEARTBEAT"),
            None,
        )
        due = True
        if last_hb and min_gap_sec > 0:
            try:
                last_dt = datetime.fromisoformat(str(last_hb["timestamp_utc"]).replace("Z", "+00:00"))
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                due = (now_utc - last_dt).total_seconds() >= min_gap_sec
            except Exception:
                due = True
        if due:
            heartbeat_now = paper.append(
                {
                    "event_type": "HEARTBEAT",
                    "strategy": strat_key,
                    "spot_price": round(spot_price, 2),
                    "ml_action": ml_snap.get("ml_signal_action", "WAIT"),
                    "ml_pred_r_buy": ml_snap.get("ml_pred_r_buy"),
                    "ml_pred_r_sell": ml_snap.get("ml_pred_r_sell"),
                    "ml_expected_range_usd": ml_snap.get("expected_range_usd"),
                    "open_side": open_pos.get("side") if open_pos else None,
                    "latest_closed_bar": latest_closed_ts.isoformat(),
                }
            )
            if notify_telegram:
                tg_hb = send_telegram_message(
                    _format_heartbeat_text(
                        heartbeat_now,
                        paper.summary(initial_balance=balance),
                        source_label,
                    )
                )
                telegram_results.append({"type": "HEARTBEAT", **tg_hb})

    should_auto_learn = (bars is None and tracker is None) if auto_learn is None else bool(auto_learn)
    ml_auto_learn: dict[str, Any] = {"ok": True, "triggered": False, "skipped": True}
    if should_auto_learn:
        try:
            ml_auto_learn = maybe_run_continuous_ml_learning(live_frame=raw_bars, source_label=source_label)
        except Exception as exc:
            ml_auto_learn = {"ok": False, "triggered": False, "error": str(exc)}

    return {
        "ok": True,
        "source": source,
        "source_label": source_label,
        "strategy": strat_key,
        "latest_closed_bar": latest_closed_ts.isoformat(),
        "spot_price": round(spot_price, 2),
        "ml_snapshot": ml_snap,
        "opened_now": opened_now,
        "closed_now": closed_now,
        "blocked_now": blocked_now,
        "heartbeat_now": heartbeat_now,
        "telegram": telegram_results,
        "mt5_trailing_sync": mt5_trail_sync,
        "ml_auto_learn": ml_auto_learn,
        "forward_summary": paper.summary(initial_balance=balance),
    }


def main():
    parser = argparse.ArgumentParser(description="Worker Forward-Test & Cảnh báo Telegram XAUUSD")
    parser.add_argument("--source", default="TV_FX_IDC")
    parser.add_argument("--strategy", default="ML_SIGNAL", choices=sorted(_STRATEGY_RULE_PARAMS))
    parser.add_argument("--balance", type=float, default=5000.0)
    parser.add_argument("--risk-pct", type=float, default=0.01)
    parser.add_argument("--once", action="store_true", help="Chạy đúng 1 nhịp rồi thoát (dùng cho cron)")
    parser.add_argument("--loop", action="store_true", help="Chạy vòng lặp liên tục trên VPS / Windows")
    parser.add_argument("--interval", type=int, default=60, help="Chu kỳ quét giây (mặc định 60s)")
    parser.add_argument("--no-telegram", action="store_true", help="Chỉ ghi sổ paper_sim.jsonl, không gửi Telegram")
    parser.add_argument("--no-front-run", action="store_true", help="Tắt tự thu hẹp TP trước vùng S/R đối diện")
    parser.add_argument("--sync-mt5-trailing", action="store_true", help="Bật đồng bộ BE/Trailing SL sang vị thế Demo MT5")
    args = parser.parse_args()

    run_loop = args.loop and not args.once
    sync_mt5 = bool(args.sync_mt5_trailing or config.GOLD_SYNC_MT5_TRAILING)
    while True:
        try:
            res = run_forward_tick(
                source=args.source,
                strategy=args.strategy,
                balance=args.balance,
                risk_pct=args.risk_pct,
                notify_telegram=not args.no_telegram,
                use_front_run_tp=not args.no_front_run,
                sync_mt5_trailing=sync_mt5,
            )
            cm = res["forward_summary"]["closed_metrics"]
            snap = res["ml_snapshot"]
            print(
                f"[{res['latest_closed_bar']}] spot=${res['spot_price']} | ML={snap.get('ml_signal_action', '?')} "
                f"| opened={bool(res['opened_now'])} closed={bool(res['closed_now'])} blocked={bool(res['blocked_now'])} "
                f"| Forward: {cm['total_trades']}L Net=${cm['net_pnl_usd']:+.2f}",
                flush=True,
            )
        except Exception as exc:
            print(f"[alert_forward_worker ERROR] {exc}", file=sys.stderr, flush=True)

        if not run_loop:
            break
        time.sleep(max(15, int(args.interval)))


if __name__ == "__main__":
    main()
