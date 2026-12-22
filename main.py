"""Root-level entrypoint for the XAUUSD trading system."""

from __future__ import annotations

from typing import Any, Dict

INSTRUMENT_REGISTRY = {
    "XAUUSD": {
        "instrument_id": 1,
        "symbol": "XAUUSD",
        "market": "commodity",
        "timeframes": ("15m", "1h", "4h"),
    },
}


def resolve_instrument_config(symbol: str | None = None) -> Dict[str, Any]:
    key = (symbol or "XAUUSD").upper().replace("/", "")
    return INSTRUMENT_REGISTRY.get(key, INSTRUMENT_REGISTRY["XAUUSD"]).copy()


if __name__ == "__main__":
    cfg = resolve_instrument_config("XAUUSD")
    print(f"ACTIVE_INSTRUMENT={cfg['symbol']} ({cfg['market']})")
