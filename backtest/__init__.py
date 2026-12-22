"""XAUUSD backtest and cost modeling package."""

from backtest.gold_costs import GoldCosts
from backtest.gold_sr_backtest import (
    GoldBacktestConfig,
    evaluate_is_oos_backtest,
    load_gold_m15_utc,
    simulate_gold_sr_strategy,
)

__all__ = [
    "GoldCosts",
    "GoldBacktestConfig",
    "evaluate_is_oos_backtest",
    "load_gold_m15_utc",
    "simulate_gold_sr_strategy",
]
