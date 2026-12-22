r"""Script chạy kiểm định Backtest 2 năm (2024 IS / 2025 OOS) so sánh chiến lược XAUUSD có và không có ML Volatility.

Chạy:
    .\.venv\Scripts\python.exe scripts\run_gold_sr_backtest.py
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backtest.gold_sr_backtest import (
    GoldBacktestConfig,
    evaluate_is_oos_backtest,
    load_gold_m15_utc,
)

REPORT_JSON_PATH = os.path.join(ROOT, "data", "processed", "gold", "sr_backtest_summary.json")


def run_benchmark_variants() -> dict:
    df = load_gold_m15_utc()
    variants = {
        "ml_signal_ridge_vol_5k": GoldBacktestConfig(
            strategy_name="ML_SIGNAL",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=3.0,
            max_hold_bars=96,
            entry_on_next_open=True,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            ml_sl_multiplier=2.5,
            ml_sl_cap_h1_atr=2.0,
            ml_min_pred_r=0.12,
            ml_min_edge_margin=0.05,
            breakeven_r=1.0,
            breakeven_offset_usd=0.20,
            trail_atr_mult=1.8,
            trail_activation_r=1.2,
        ),
        "ml_signal_ridge_stress_cost": GoldBacktestConfig(
            strategy_name="ML_SIGNAL",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=3.0,
            max_hold_bars=96,
            entry_on_next_open=True,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            ml_sl_multiplier=2.5,
            ml_sl_cap_h1_atr=2.0,
            ml_min_pred_r=0.12,
            ml_min_edge_margin=0.05,
            breakeven_r=1.0,
            breakeven_offset_usd=0.20,
            trail_atr_mult=1.8,
            trail_activation_r=1.2,
            extra_spread_usd=0.60,
        ),
        "mtf_trend_pullback_ml_vol_5k": GoldBacktestConfig(
            strategy_name="MTF_TREND_PULLBACK",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=2.5,
            max_hold_bars=72,
            entry_on_next_open=True,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            ml_sl_multiplier=2.5,
        ),
        "mtf_trend_pullback_ml_stress_cost": GoldBacktestConfig(
            strategy_name="MTF_TREND_PULLBACK",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=2.5,
            max_hold_bars=72,
            entry_on_next_open=True,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            ml_sl_multiplier=2.5,
            extra_spread_usd=0.60,
        ),
        "mtf_trend_pullback_5k": GoldBacktestConfig(
            strategy_name="MTF_TREND_PULLBACK",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=2.5,
            max_hold_bars=72,
            entry_on_next_open=True,
            use_ml_volatility=False,
        ),
        "h1_donchian20_h4_trail_5k": GoldBacktestConfig(
            strategy_name="H1_DONCHIAN_TRAIL",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=None,
            max_hold_bars=96,
            breakeven_r=1.2,
            trail_atr_mult=2.0,
            trail_activation_r=1.0,
            entry_on_next_open=True,
        ),
        "ml_signal_ridge_front_run_tp_5k": GoldBacktestConfig(
            strategy_name="ML_SIGNAL",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=3.0,
            max_hold_bars=96,
            entry_on_next_open=True,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            ml_sl_multiplier=2.5,
            ml_sl_cap_h1_atr=2.0,
            ml_min_pred_r=0.12,
            ml_min_edge_margin=0.05,
            breakeven_r=1.0,
            breakeven_offset_usd=0.20,
            trail_atr_mult=1.8,
            trail_activation_r=1.2,
            use_front_run_tp=True,
            front_run_min_rr=1.5,
        ),
        "sideway_range_sr_5k": GoldBacktestConfig(
            strategy_name="RANGE_SR_BOUNCE",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=2.8,
            max_hold_bars=64,
            entry_on_next_open=True,
            use_ml_volatility=True,
            min_ml_range_atr=0.80,
            touch_tolerance_atr=0.30,
            front_run_min_rr=1.8,
            max_h1_adx=22.0,
            breakeven_r=1.0,
            breakeven_offset_usd=0.20,
        ),
        "legacy_sr_candle_reversal_5k": GoldBacktestConfig(
            strategy_name="SR_REVERSAL",
            initial_balance=5000.0,
            risk_pct=0.01,
            rr_ratio=2.0,
            max_hold_bars=48,
            require_trend_alignment=False,
            entry_on_next_open=True,
        ),
    }

    results = {}
    for name, cfg in variants.items():
        results[name] = evaluate_is_oos_backtest(df, cfg=cfg, split_date="2025-01-01")

    summary = {
        "dataset": "XAUUSD_M15_2024_2025.csv",
        "total_bars": int(len(df)),
        "recommended_strategy": "ml_signal_ridge_vol_5k",
        "variants": results,
    }
    os.makedirs(os.path.dirname(REPORT_JSON_PATH), exist_ok=True)
    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


if __name__ == "__main__":
    out = run_benchmark_variants()
    print(json.dumps(out, indent=2, ensure_ascii=False))
