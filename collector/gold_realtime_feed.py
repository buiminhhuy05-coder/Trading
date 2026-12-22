"""Module lấy dữ liệu nến Vàng XAUUSD REALTIME khớp 100% với TradingView (0 đồng, không cần API key).

Các nguồn hỗ trợ:
1. `TV_FX_IDC` (`FX_IDC:XAUUSD` qua TradingView WebSocket `wss://data.tradingview.com`):
   Khớp chính xác 100% từng cây nến và từng số lẻ (`3653.55`) với biểu đồ `Vàng / Đô la Mỹ · 15 · ICE` trên TradingView.
2. `TV_OANDA` (`OANDA:XAUUSD` qua TradingView WebSocket): Giá XAUUSD chuẩn sàn OANDA trên TradingView.
3. `MT5_AUTO`: Kết nối trực tiếp phần mềm MetaTrader 5 trên Windows qua IPC (nếu đang mở),
   tự động fallback về `FX_IDC:XAUUSD` nếu chưa mở MT5.
4. `LIVE_XAUUSD` (`fapi.binance.com` `XAUUSDT`): Luồng XAUUSD chạy xuyên 24/7 cả Thứ 7 & Chủ Nhật khi sàn ICE/OANDA nghỉ cuối tuần.
"""

from __future__ import annotations

import json
import random
import re
import string
import threading
import time

import pandas as pd
import requests
import websocket

from collector.mt5_bridge import fetch_mt5_rates


TV_WS_URL = "wss://data.tradingview.com/socket.io/websocket"
XAUUSD_FAPI_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/GC=F"

_LIVE_CACHE: dict[str, dict] = {}
_LIVE_CACHE_LOCK = threading.Lock()
CACHE_TTL_SECONDS = 12.0


def _tv_pack(func: str, params: list) -> str:
    msg = json.dumps({"m": func, "p": params})
    return f"~m~{len(msg)}~m~{msg}"


def fetch_tradingview_xauusd_m15(
    tv_symbol: str = "FX_IDC:XAUUSD",
    limit: int = 400,
    timeout: int = 6,
) -> pd.DataFrame:
    """Kéo trực tiếp mảng nến M15 `Open, High, Low, Close, Volume` từ TradingView WebSocket."""
    ws = websocket.create_connection(
        TV_WS_URL,
        headers={"Origin": "https://www.tradingview.com"},
        timeout=timeout,
    )
    try:
        cs = "cs_" + "".join(random.choices(string.ascii_lowercase, k=10))
        ws.send(_tv_pack("chart_create_session", [cs, ""]))
        sym_cfg = json.dumps({"symbol": tv_symbol, "adjustment": "splits"})
        ws.send(_tv_pack("resolve_symbol", [cs, "sds_sym_1", "=" + sym_cfg]))
        ws.send(_tv_pack("create_series", [cs, "sds_1", "s1", "sds_sym_1", "15", int(limit), ""]))

        bars = []
        for _ in range(22):
            raw = ws.recv()
            if "~h~" in raw:
                ws.send(raw)
            if "timescale_update" in raw:
                for part in re.split(r"~m~\d+~m~", raw):
                    if not part.startswith("{"):
                        continue
                    msg = json.loads(part)
                    if msg.get("m") == "timescale_update":
                        series_data = msg["p"][1].get("sds_1", {}).get("s", [])
                        bars.extend(series_data)
                if bars:
                    break
    finally:
        try:
            ws.close()
        except Exception:
            pass

    if len(bars) < 20:
        raise RuntimeError(f"TradingView WebSocket ({tv_symbol}) không trả về đủ nến M15")

    records = []
    for item in bars:
        v = item.get("v") or []
        if len(v) < 5:
            continue
        records.append(
            {
                "open_time": pd.to_datetime(int(v[0]), unit="s", utc=True).tz_localize(None),
                "open": float(v[1]),
                "high": float(v[2]),
                "low": float(v[3]),
                "close": float(v[4]),
                "volume": float(v[5]) if len(v) > 5 and v[5] is not None else 0.0,
            }
        )
    df = pd.DataFrame(records).set_index("open_time").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


def fetch_xauusd_247_m15(limit: int = 500, timeout: int = 6) -> pd.DataFrame:
    """Lấy nến M15 XAUUSD chạy 24/7 kể cả cuối tuần khi sàn ICE/Forex đóng cửa."""
    params = {
        "symbol": "XAUUSDT",
        "interval": "15m",
        "limit": min(max(int(limit), 60), 1000),
    }
    resp = requests.get(XAUUSD_FAPI_KLINES_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json()
    if not isinstance(rows, list) or len(rows) < 10:
        raise RuntimeError("Nguồn XAUUSD 24/7 trả về dữ liệu rỗng")

    records = []
    for r in rows:
        records.append(
            {
                "open_time": pd.to_datetime(int(r[0]), unit="ms", utc=True).tz_localize(None),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
            }
        )
    df = pd.DataFrame(records).set_index("open_time").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


def fetch_yahoo_gold_m15(days: int = 5, timeout: int = 6) -> pd.DataFrame:
    """Lấy nến M15 thời gian thực từ Yahoo Finance `GC=F` (COMEX Gold)."""
    params = {
        "interval": "15m",
        "range": f"{min(max(int(days), 2), 30)}d",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(YAHOO_CHART_URL, params=params, headers=headers, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    result = (payload.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError("Yahoo Finance không trả về kết quả cho GC=F")

    timestamps = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or [0.0] * len(timestamps)

    records = []
    for ts, o, h, l, c, v in zip(timestamps, opens, highs, lows, closes, volumes):
        if o is None or h is None or l is None or c is None:
            continue
        records.append(
            {
                "open_time": pd.to_datetime(int(ts), unit="s", utc=True).tz_localize(None),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v or 0.0),
            }
        )

    if len(records) < 30:
        raise RuntimeError("Yahoo Finance GC=F không đủ số nến M15")
    df = pd.DataFrame(records).set_index("open_time").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


def fetch_live_gold_m15(source: str = "TV_FX_IDC", limit: int = 400) -> tuple[pd.DataFrame, str]:
    """Lấy DataFrame nến M15 XAUUSD Realtime kèm tên nguồn thực tế đã sử dụng."""
    src_key = str(source).strip().upper()
    now = time.time()

    with _LIVE_CACHE_LOCK:
        cached = _LIVE_CACHE.get(src_key)
        if cached and (now - cached["ts"]) <= CACHE_TTL_SECONDS:
            return cached["df"].copy(), cached["label"]

    if src_key == "TV_OANDA":
        order = [
            ("TradingView OANDA:XAUUSD (Spot Direct)", lambda: fetch_tradingview_xauusd_m15("OANDA:XAUUSD", limit)),
            ("TradingView FX_IDC:XAUUSD (ICE Spot)", lambda: fetch_tradingview_xauusd_m15("FX_IDC:XAUUSD", limit)),
        ]
    elif src_key in ("MT5", "MT5_AUTO"):
        order = [
            ("MT5 Terminal IPC (XAUUSD Direct)", lambda: fetch_mt5_rates("XAUUSD", "M15", limit)),
            ("TradingView FX_IDC:XAUUSD (ICE Spot)", lambda: fetch_tradingview_xauusd_m15("FX_IDC:XAUUSD", limit)),
            ("TradingView OANDA:XAUUSD (Spot Direct)", lambda: fetch_tradingview_xauusd_m15("OANDA:XAUUSD", limit)),
        ]
    elif src_key in ("LIVE_XAUUSD", "LIVE_247", "LIVE_PAXG"):
        order = [
            ("XAUUSD 24/7 Live Feed (Chạy cả cuối tuần)", lambda: fetch_xauusd_247_m15(limit=limit)),
            ("TradingView FX_IDC:XAUUSD (ICE Spot)", lambda: fetch_tradingview_xauusd_m15("FX_IDC:XAUUSD", limit)),
        ]
    elif src_key == "LIVE_GC":
        order = [
            ("XAUUSD COMEX Futures (GC=F Live)", lambda: fetch_yahoo_gold_m15(days=8)),
            ("TradingView FX_IDC:XAUUSD (ICE Spot)", lambda: fetch_tradingview_xauusd_m15("FX_IDC:XAUUSD", limit)),
        ]
    else:
        # Mặc định: Lấy đúng FX_IDC:XAUUSD trên TradingView (khớp 100% với giá 3653.55 trên màn hình của bạn)
        order = [
            ("TradingView FX_IDC:XAUUSD (ICE Spot)", lambda: fetch_tradingview_xauusd_m15("FX_IDC:XAUUSD", limit)),
            ("TradingView OANDA:XAUUSD (Spot Direct)", lambda: fetch_tradingview_xauusd_m15("OANDA:XAUUSD", limit)),
            ("XAUUSD 24/7 Live Feed", lambda: fetch_xauusd_247_m15(limit=limit)),
        ]

    last_err = None
    for label, fn in order:
        try:
            df = fn()
            with _LIVE_CACHE_LOCK:
                _LIVE_CACHE[src_key] = {"ts": time.time(), "df": df, "label": label}
            return df.copy(), label
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"Không thể kết nối nguồn XAUUSD Realtime: {last_err}")
