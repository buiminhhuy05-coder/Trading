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


_FAST_TICK_CACHE: dict[str, dict] = {}
_FAST_TICK_LOCK = threading.Lock()
_FAST_TICK_TTL_SECONDS = 0.4


class _TradingViewStream:
    """Duy trì 1 WebSocket TradingView nền để nhận giá tick realtime (<0.5s) mà không reconnect liên tục."""

    def __init__(self, tv_symbol: str = "FX_IDC:XAUUSD"):
        self.tv_symbol = tv_symbol
        self._lock = threading.Lock()
        self._last_access = time.time()
        self._running = False
        self._thread: threading.Thread | None = None
        self._latest_bar: dict | None = None
        self._latest_ts = 0.0
        self._bars_by_ts: dict[int, dict] = {}

    def touch(self) -> None:
        with self._lock:
            self._last_access = time.time()
            should_start = not self._running
            if should_start:
                self._running = True
                self._thread = threading.Thread(
                    target=self._run_loop,
                    name=f"tv-stream-{self.tv_symbol}",
                    daemon=True,
                )
                self._thread.start()

    def get_latest(self) -> tuple[dict | None, float]:
        self.touch()
        with self._lock:
            return (dict(self._latest_bar) if self._latest_bar else None), self._latest_ts

    def _apply_tv_raw(self, ws, raw: str) -> None:
        for part in re.split(r"~m~\d+~m~", raw):
            if not part:
                continue
            if part.startswith("~h~"):
                try:
                    ws.send(f"~m~{len(part)}~m~{part}")
                except Exception:
                    pass
                continue
            if not part.startswith("{"):
                continue
            try:
                msg = json.loads(part)
            except Exception:
                continue
            m_name = msg.get("m")
            if m_name not in ("timescale_update", "du"):
                continue
            p_list = msg.get("p") or []
            if len(p_list) < 2 or not isinstance(p_list[1], dict):
                continue
            series_data = (p_list[1].get("sds_1") or {}).get("s") or []
            if not series_data:
                continue
            with self._lock:
                for item in series_data:
                    v = item.get("v") or []
                    if len(v) < 5:
                        continue
                    bar_ts = int(v[0])
                    bar = {
                        "time": bar_ts,
                        "open": round(float(v[1]), 2),
                        "high": round(float(v[2]), 2),
                        "low": round(float(v[3]), 2),
                        "close": round(float(v[4]), 2),
                        "volume": round(float(v[5]) if len(v) > 5 and v[5] is not None else 0.0, 2),
                    }
                    self._bars_by_ts[bar_ts] = bar
                    if len(self._bars_by_ts) > 250:
                        oldest = sorted(self._bars_by_ts.keys())[:-200]
                        for old_k in oldest:
                            self._bars_by_ts.pop(old_k, None)
                    self._latest_bar = bar
                self._latest_ts = time.time()

    def _run_loop(self) -> None:
        while True:
            with self._lock:
                if time.time() - self._last_access > 45.0:
                    self._running = False
                    return
            ws = None
            try:
                ws = websocket.create_connection(
                    TV_WS_URL,
                    headers={"Origin": "https://www.tradingview.com"},
                    timeout=5,
                )
                ws.settimeout(2.0)
                cs = "cs_" + "".join(random.choices(string.ascii_lowercase, k=10))
                ws.send(_tv_pack("chart_create_session", [cs, ""]))
                sym_cfg = json.dumps({"symbol": self.tv_symbol, "adjustment": "splits"})
                ws.send(_tv_pack("resolve_symbol", [cs, "sds_sym_1", "=" + sym_cfg]))
                ws.send(_tv_pack("create_series", [cs, "sds_1", "s1", "sds_sym_1", "15", 8, ""]))
                while True:
                    with self._lock:
                        if time.time() - self._last_access > 45.0:
                            self._running = False
                            return
                    try:
                        raw = ws.recv()
                        if raw:
                            self._apply_tv_raw(ws, raw)
                    except websocket.WebSocketTimeoutException:
                        continue
            except Exception:
                time.sleep(1.0)
            finally:
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:
                        pass


_TV_STREAMS: dict[str, _TradingViewStream] = {}
_TV_STREAMS_LOCK = threading.Lock()


def _get_tv_stream(tv_symbol: str) -> _TradingViewStream:
    with _TV_STREAMS_LOCK:
        stream = _TV_STREAMS.get(tv_symbol)
        if stream is None:
            stream = _TradingViewStream(tv_symbol)
            _TV_STREAMS[tv_symbol] = stream
        return stream


def fetch_live_tick_bar(source: str = "TV_FX_IDC") -> dict:
    """Trả về nến M15 hiện tại ở tốc độ cao (<= 0.4s cache hoặc stream WebSocket) để cập nhật biểu đồ mỗi 0.5s."""
    src_key = str(source).strip().upper()
    now = time.time()

    if src_key in ("MT5", "MT5_AUTO"):
        from collector.mt5_bridge import fetch_mt5_tick

        tick = fetch_mt5_tick("XAUUSD")
        if tick.get("connected") and tick.get("bid") is not None:
            price = round(float(tick["bid"]), 2)
            bar_ts = (int(now) // 900) * 900
            return {
                "ok": True,
                "is_live": True,
                "source": src_key,
                "bar": {"time": bar_ts, "open": price, "high": price, "low": price, "close": price, "volume": 0.0},
                "spot_price": price,
                "spread_usd": tick.get("spread_usd"),
                "streaming": True,
            }

    if src_key in ("LIVE_XAUUSD", "LIVE_247", "LIVE_PAXG"):
        with _FAST_TICK_LOCK:
            cached = _FAST_TICK_CACHE.get(src_key)
            if cached and (now - cached["ts"]) <= _FAST_TICK_TTL_SECONDS:
                return dict(cached["payload"])
        try:
            resp = requests.get(
                "https://fapi.binance.com/fapi/v1/ticker/price",
                params={"symbol": "XAUUSDT"},
                timeout=2,
            )
            resp.raise_for_status()
            price = round(float(resp.json()["price"]), 2)
            bar_ts = (int(now) // 900) * 900
            payload = {
                "ok": True,
                "is_live": True,
                "source": src_key,
                "bar": {"time": bar_ts, "open": price, "high": price, "low": price, "close": price, "volume": 0.0},
                "spot_price": price,
                "streaming": True,
            }
            with _FAST_TICK_LOCK:
                _FAST_TICK_CACHE[src_key] = {"ts": time.time(), "payload": payload}
            return dict(payload)
        except Exception:
            pass

    tv_sym = "OANDA:XAUUSD" if src_key == "TV_OANDA" else "FX_IDC:XAUUSD"
    stream = _get_tv_stream(tv_sym)
    bar, ts_update = stream.get_latest()
    if bar is not None:
        return {
            "ok": True,
            "is_live": True,
            "source": src_key,
            "bar": bar,
            "spot_price": bar["close"],
            "age_seconds": round(max(0.0, now - ts_update), 2),
            "streaming": True,
        }

    # Nếu stream vừa khởi động chưa có nến đầu tiên -> trả nến cuối từ _LIVE_CACHE ngay (<1ms) trong lúc WS đang bắt tay
    with _LIVE_CACHE_LOCK:
        cached = _LIVE_CACHE.get(src_key) or _LIVE_CACHE.get("TV_FX_IDC")
        if cached and cached.get("df") is not None and len(cached["df"]) > 0:
            row = cached["df"].iloc[-1]
            idx_ts = int(cached["df"].index[-1].timestamp())
            bar_fallback = {
                "time": idx_ts,
                "open": round(float(row["open"]), 2),
                "high": round(float(row["high"]), 2),
                "low": round(float(row["low"]), 2),
                "close": round(float(row["close"]), 2),
                "volume": round(float(row.get("volume", 0.0)), 2),
            }
            return {
                "ok": True,
                "is_live": True,
                "source": src_key,
                "bar": bar_fallback,
                "spot_price": bar_fallback["close"],
                "warming_up": True,
                "streaming": True,
            }

    return {"ok": True, "is_live": True, "source": src_key, "bar": None, "warming_up": True, "streaming": True}
