"""Bộ lọc Tin tức Vĩ mô, Biến động bất thường & Spread/Rollover (News & Volatility Gate) cho XAUUSD.

Các lớp bảo vệ độc lập (Fail-Closed):
1. Lớp lịch tin (Calendar Blackout): Khóa tín hiệu quanh tin USD tác động High (FOMC, NFP, CPI, PCE, GDP...).
   Nếu lịch tin ngoài lỗi mạng/rate-limit trong chế độ Live (`calendar_healthy=False`) -> tự động khóa (Fail-Closed).
2. Lớp biến động (Volatility Spike Guard): Khóa khi ATR hiện tại > spike_multiplier * ATR baseline
   hoặc biên độ cây nến VỪA ĐÓNG vượt ngưỡng bất thường.
3. Lớp thanh khoản (Rollover & Spread Guard): Khóa khi rơi vào giờ rollover 21:00–22:59 UTC hoặc spread giãn vượt ngưỡng.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
import threading
import time
from typing import Iterable

import requests

from common.quant_formulas import is_rollover_hour_utc


FOREX_FACTORY_WEEK_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
TRADINGVIEW_CALENDAR_URL = "https://economic-calendar.tradingview.com/events"
DEFAULT_BUFFER_BEFORE = timedelta(minutes=30)
DEFAULT_BUFFER_AFTER = timedelta(minutes=45)
CALENDAR_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "cache",
    "ff_calendar_thisweek.json",
)
_CALENDAR_LOCK = threading.Lock()
_CALENDAR_MEM_CACHE: dict[str, object] = {
    "events": None,
    "fetched_epoch": 0.0,
    "last_fail_epoch": 0.0,
    "last_fail_error": None,
}


@dataclass(frozen=True)
class NewsGateDecision:
    allowed: bool
    reason: str
    active_event: str | None = None
    volatility_ratio: float | None = None
    calendar_healthy: bool = True
    degraded: bool = False

    def to_dict(self) -> dict:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "active_event": self.active_event,
            "volatility_ratio": round(self.volatility_ratio, 2) if self.volatility_ratio is not None else None,
            "calendar_healthy": self.calendar_healthy,
            "degraded": self.degraded,
        }


def parse_event_time(value) -> datetime:
    """Chuẩn hóa thời gian sự kiện về datetime có timezone UTC."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_news_blackout(
    now: datetime,
    events: Iterable[dict],
    buffer_before: timedelta = DEFAULT_BUFFER_BEFORE,
    buffer_after: timedelta = DEFAULT_BUFFER_AFTER,
    currencies: tuple[str, ...] = ("USD", "ALL"),
) -> tuple[bool, str, str | None]:
    """Kiểm tra thời điểm `now` có nằm trong vùng cấm giao dịch do tin đỏ hay không."""
    now_utc = parse_event_time(now)
    for ev in events:
        if not isinstance(ev, dict):
            continue
        impact = str(ev.get("impact", "")).strip().upper()
        if impact not in {"HIGH", "RED", "3"}:
            continue
        country = str(ev.get("country", ev.get("currency", "USD"))).strip().upper()
        if currencies and country not in currencies:
            continue
        raw_time = ev.get("time") or ev.get("date")
        if not raw_time:
            continue
        try:
            ev_time = parse_event_time(raw_time)
        except (ValueError, TypeError):
            # Bỏ qua sự kiện sai định dạng thời gian thay vì làm crash HTTP 500
            continue
        if (ev_time - buffer_before) <= now_utc <= (ev_time + buffer_after):
            title = str(ev.get("title", "High Impact USD News")).strip()
            mins = int(round((ev_time - now_utc).total_seconds() / 60.0))
            when_str = f"còn {mins}p" if mins >= 0 else f"đã qua {abs(mins)}p"
            return True, f"Tạm khóa do tin đỏ {country}: {title} ({when_str})", title
    return False, "Không vướng lịch tin đỏ", None


def is_volatility_spike(
    atr_current: float,
    atr_baseline: float,
    last_bar_range: float | None = None,
    spike_multiplier: float = 2.0,
    bar_shock_multiplier: float = 2.8,
) -> tuple[bool, float, str]:
    """Kiểm tra biến động giá có đang giật mạnh bất thường (tin đột xuất / thanh khoản mỏng)."""
    cur = float(atr_current)
    base = float(atr_baseline)
    if base <= 0:
        return False, 1.0, "ATR chuẩn hợp lệ"

    ratio = cur / base
    if ratio > float(spike_multiplier):
        return (
            True,
            ratio,
            f"Biến động ATR tăng vọt ({ratio:.2f}x > {spike_multiplier:.1f}x trung bình)",
        )

    if last_bar_range is not None:
        bar_ratio = float(last_bar_range) / base
        if bar_ratio > float(bar_shock_multiplier):
            return (
                True,
                bar_ratio,
                f"Nến vừa đóng giật biên độ lớn ({bar_ratio:.2f}x ATR chuẩn)",
            )

    return False, ratio, "Biến động trong ngưỡng an toàn"


def evaluate_news_gate(
    now: datetime,
    events: Iterable[dict] = (),
    atr_current: float | None = None,
    atr_baseline: float | None = None,
    last_bar_range: float | None = None,
    spike_multiplier: float = 2.0,
    calendar_healthy: bool = True,
    fail_closed_on_calendar_error: bool = True,
    calendar_error: str | None = None,
    spread_usd: float | None = None,
    max_spread_usd: float | None = None,
    block_rollover_utc: bool = False,
) -> NewsGateDecision:
    """Đánh giá tổng hợp các lớp: Lịch tin (Fail-Closed), Biến động ATR, Spread & Giờ Rollover."""
    now_utc = parse_event_time(now)
    blackout, news_reason, active_title = is_news_blackout(now_utc, events)
    vol_ratio = None
    spiked = False
    vol_reason = ""

    if atr_current is not None and atr_baseline is not None and atr_baseline > 0:
        spiked, vol_ratio, vol_reason = is_volatility_spike(
            atr_current=atr_current,
            atr_baseline=atr_baseline,
            last_bar_range=last_bar_range,
            spike_multiplier=spike_multiplier,
        )

    if blackout:
        return NewsGateDecision(
            False,
            news_reason,
            active_event=active_title,
            volatility_ratio=vol_ratio,
            calendar_healthy=calendar_healthy,
        )

    if not calendar_healthy and fail_closed_on_calendar_error:
        detail = f" ({calendar_error})" if calendar_error else ""
        return NewsGateDecision(
            False,
            f"Tạm khóa (Fail-Closed): Không tải được lịch tin Forex Factory{detail}",
            active_event=None,
            volatility_ratio=vol_ratio,
            calendar_healthy=False,
            degraded=True,
        )

    if spiked:
        return NewsGateDecision(
            False,
            vol_reason,
            active_event=None,
            volatility_ratio=vol_ratio,
            calendar_healthy=calendar_healthy,
        )

    if block_rollover_utc and is_rollover_hour_utc(now_utc):
        return NewsGateDecision(
            False,
            f"Tạm khóa: Khung giờ Rollover thanh khoản mỏng ({now_utc.strftime('%H:%M UTC')}, 21:00–22:59 UTC)",
            active_event=None,
            volatility_ratio=vol_ratio,
            calendar_healthy=calendar_healthy,
        )

    if spread_usd is not None and max_spread_usd is not None and float(spread_usd) > float(max_spread_usd):
        return NewsGateDecision(
            False,
            f"Tạm khóa: Spread giãn rộng (${float(spread_usd):.2f} > trần ${float(max_spread_usd):.2f})",
            active_event=None,
            volatility_ratio=vol_ratio,
            calendar_healthy=calendar_healthy,
        )

    return NewsGateDecision(
        True,
        "News & Volatility Gate: AN TOÀN",
        active_event=None,
        volatility_ratio=vol_ratio,
        calendar_healthy=calendar_healthy,
        degraded=not calendar_healthy,
    )


def _reset_calendar_cache() -> None:
    """Xóa cache lịch tin trong bộ nhớ (dùng cho test)."""
    with _CALENDAR_LOCK:
        _CALENDAR_MEM_CACHE["events"] = None
        _CALENDAR_MEM_CACHE["fetched_epoch"] = 0.0
        _CALENDAR_MEM_CACHE["last_fail_epoch"] = 0.0
        _CALENDAR_MEM_CACHE["last_fail_error"] = None


def _load_disk_calendar_cache_unlocked() -> None:
    if _CALENDAR_MEM_CACHE["events"] is not None or not CALENDAR_CACHE_PATH:
        return
    if not os.path.exists(CALENDAR_CACHE_PATH):
        return
    try:
        with open(CALENDAR_CACHE_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and isinstance(raw.get("events"), list):
            _CALENDAR_MEM_CACHE["events"] = raw["events"]
            _CALENDAR_MEM_CACHE["fetched_epoch"] = float(raw.get("fetched_epoch") or 0.0)
    except Exception:
        pass


def _save_disk_calendar_cache(events: list[dict], fetched_epoch: float) -> None:
    if not CALENDAR_CACHE_PATH:
        return
    try:
        os.makedirs(os.path.dirname(CALENDAR_CACHE_PATH), exist_ok=True)
        tmp_path = f"{CALENDAR_CACHE_PATH}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump({"fetched_epoch": fetched_epoch, "events": events}, f, ensure_ascii=False)
        os.replace(tmp_path, CALENDAR_CACHE_PATH)
    except Exception:
        pass


def _fetch_tradingview_usd_calendar(timeout_seconds: int = 8) -> list[dict]:
    """Nguồn dự phòng chính thức từ TradingView Economic Calendar khi Forex Factory bị HTTP 429."""
    now = datetime.now(timezone.utc)
    frm = (now - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    to = (now + timedelta(days=6)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    url = f"{TRADINGVIEW_CALENDAR_URL}?from={frm}&to={to}&countries=US"
    resp = requests.get(
        url,
        timeout=timeout_seconds,
        headers={
            "Origin": "https://www.tradingview.com",
            "Referer": "https://www.tradingview.com/",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) XAUUSD-Quant-Terminal/1.0",
            "Accept": "application/json",
        },
    )
    resp.raise_for_status()
    payload = resp.json()
    items = payload.get("result", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("Định dạng dữ liệu lịch tin TradingView không hợp lệ")

    imp_map = {"1": "High", "HIGH": "High", "0": "Medium", "MEDIUM": "Medium", "-1": "Low", "LOW": "Low"}
    normalized: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_imp = str(item.get("importance", "0")).strip().upper()
        impact = imp_map.get(raw_imp, "Low")
        normalized.append(
            {
                "title": item.get("title", ""),
                "country": str(item.get("currency") or "USD").upper(),
                "impact": impact,
                "time": item.get("date", ""),
            }
        )
    return normalized


def fetch_forex_factory_calendar_with_status(
    timeout_seconds: int = 8,
    cache_ttl_seconds: float = 1800.0,
    stale_fallback_seconds: float = 21600.0,
    failure_backoff_seconds: float = 90.0,
    force_refresh: bool = False,
) -> tuple[list[dict], bool, str | None]:
    """Tải lịch kinh tế tuần (Forex Factory -> fallback TradingView Calendar khi 429) kèm cache TTL & trạng thái kết nối."""
    now_epoch = time.time()
    with _CALENDAR_LOCK:
        _load_disk_calendar_cache_unlocked()
        cached_events = _CALENDAR_MEM_CACHE["events"]
        fetched_epoch = float(_CALENDAR_MEM_CACHE["fetched_epoch"] or 0.0)
        last_fail_epoch = float(_CALENDAR_MEM_CACHE["last_fail_epoch"] or 0.0)
        last_fail_err = _CALENDAR_MEM_CACHE["last_fail_error"]

        if not force_refresh and isinstance(cached_events, list) and (now_epoch - fetched_epoch) < cache_ttl_seconds:
            return list(cached_events), True, None

        if not force_refresh and last_fail_err and (now_epoch - last_fail_epoch) < failure_backoff_seconds:
            if isinstance(cached_events, list) and (now_epoch - fetched_epoch) < stale_fallback_seconds:
                return list(cached_events), True, None
            return [], False, str(last_fail_err)

    ff_err: str | None = None
    normalized: list[dict] | None = None

    try:
        resp = requests.get(
            FOREX_FACTORY_WEEK_URL,
            timeout=timeout_seconds,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) XAUUSD-Quant-Terminal/1.0",
                "Accept": "application/json",
            },
        )
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list):
            raise ValueError("Định dạng dữ liệu lịch tin không hợp lệ")
        normalized = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            normalized.append(
                {
                    "title": item.get("title", ""),
                    "country": item.get("country", ""),
                    "impact": item.get("impact", ""),
                    "time": item.get("date", ""),
                }
            )
    except Exception as exc:
        ff_err = str(exc)

    if normalized is None:
        try:
            normalized = _fetch_tradingview_usd_calendar(timeout_seconds=timeout_seconds)
        except Exception as tv_exc:
            err_epoch = time.time()
            err_msg = f"{ff_err} | TV fallback: {tv_exc}" if ff_err else str(tv_exc)
            with _CALENDAR_LOCK:
                _CALENDAR_MEM_CACHE["last_fail_epoch"] = err_epoch
                _CALENDAR_MEM_CACHE["last_fail_error"] = err_msg
                cached_events = _CALENDAR_MEM_CACHE["events"]
                fetched_epoch = float(_CALENDAR_MEM_CACHE["fetched_epoch"] or 0.0)
                if isinstance(cached_events, list) and (err_epoch - fetched_epoch) < stale_fallback_seconds:
                    return list(cached_events), True, None
            return [], False, err_msg

    fresh_epoch = time.time()
    with _CALENDAR_LOCK:
        _CALENDAR_MEM_CACHE["events"] = normalized
        _CALENDAR_MEM_CACHE["fetched_epoch"] = fresh_epoch
        _CALENDAR_MEM_CACHE["last_fail_epoch"] = 0.0
        _CALENDAR_MEM_CACHE["last_fail_error"] = None
    _save_disk_calendar_cache(normalized, fresh_epoch)
    return list(normalized), True, None


def fetch_forex_factory_calendar(timeout_seconds: int = 8) -> list[dict]:
    """Tương thích chữ ký cũ: trả về danh sách sự kiện hoặc [] nếu mất mạng."""
    events, _, _ = fetch_forex_factory_calendar_with_status(timeout_seconds=timeout_seconds)
    return events
