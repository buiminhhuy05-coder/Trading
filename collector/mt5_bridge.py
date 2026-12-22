"""Cầu nối trực tiếp Python <-> MetaTrader 5 Terminal qua bộ nhớ nội bộ (IPC) trên Windows.

Các chuẩn bảo vệ đã sửa:
1. Đo `min_stop_distance` theo đúng phía Bid/Ask của MT5 (`bid - sl >= min_stop` cho BUY,
   `sl - ask >= min_stop` cho SELL) để không dính `retcode=10016` ngay cả khi spread giãn rộng.
2. Kiểm tra nghiêm ngặt giá trị trả về của `mt5.login(...)` (không báo thành công giả).
3. Quy đổi giờ server MT5 (thường UTC+2/+3) về chuẩn UTC thực (`MT5_SERVER_UTC_OFFSET_HOURS`).
4. Căn khối lượng lệnh (`volume`) làm tròn xuống theo `volume_step` và kẹp trong `[volume_min, volume_max]`.
"""

from __future__ import annotations

import time

import pandas as pd

import config
from common.quant_formulas import floor_to_step

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:  # pragma: no cover - trên Linux sẽ fallback sang Web API
    mt5 = None
    MT5_AVAILABLE = False


GOLD_SYMBOL_CANDIDATES = ("XAUUSD", "XAUUSDm", "XAUUSDc", "XAUUSD.a", "GOLD", "XAUUSD.raw")


def compute_market_order_levels(
    side: str,
    bid: float,
    ask: float,
    sl_distance: float | None = None,
    rr_ratio: float = 2.0,
    sl: float | None = None,
    tp: float | None = None,
    min_stop_distance: float = 1.5,
) -> dict:
    """Tính giá vào lệnh thị trường và chuẩn hóa SL/TP đúng phía theo cả Bid/Ask lẫn Spread."""
    direction = str(side).strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError(f"Loại lệnh không hợp lệ: {side}")

    bid_f, ask_f = float(bid), float(ask)
    if bid_f <= 0 or ask_f <= 0:
        raise ValueError("Giá bid/ask phải dương")
    if ask_f < bid_f:
        raise ValueError("Giá ask không thể nhỏ hơn giá bid")

    spread = ask_f - bid_f
    entry_price = ask_f if direction == "BUY" else bid_f
    # Để SL cách Bid (BUY) hoặc Ask (SELL) tối thiểu `min_stop_distance`, khoảng cách tính từ entry phải >= min_stop + spread
    safe_min_from_entry = float(min_stop_distance) + spread

    if sl_distance is not None and float(sl_distance) > 0:
        dist = max(float(sl_distance), safe_min_from_entry)
        tp_dist = round(dist * float(rr_ratio), 2)
        if direction == "BUY":
            sl_out = round(entry_price - dist, 2)
            tp_out = round(entry_price + tp_dist, 2)
        else:
            sl_out = round(entry_price + dist, 2)
            tp_out = round(entry_price - tp_dist, 2)
        return {
            "side": direction,
            "entry_price": round(entry_price, 2),
            "sl": sl_out,
            "tp": tp_out,
            "sl_distance": round(dist, 2),
            "tp_distance": tp_dist,
            "spread_usd": round(spread, 2),
            "recalculated_from_tick": True,
            "sl_overridden_by_fallback": False,
        }

    sl_f = float(sl) if sl is not None and float(sl) > 0 else None
    tp_f = float(tp) if tp is not None and float(tp) > 0 else None

    invalid = False
    if direction == "BUY":
        if sl_f is not None and sl_f > (bid_f - float(min_stop_distance)):
            invalid = True
        if tp_f is not None and tp_f < (ask_f + float(min_stop_distance)):
            invalid = True
    else:
        if sl_f is not None and sl_f < (ask_f + float(min_stop_distance)):
            invalid = True
        if tp_f is not None and tp_f > (bid_f - float(min_stop_distance)):
            invalid = True

    if invalid:
        fallback_dist = max(5.0, safe_min_from_entry)
        rescued = compute_market_order_levels(
            side=direction,
            bid=bid_f,
            ask=ask_f,
            sl_distance=fallback_dist,
            rr_ratio=rr_ratio,
            min_stop_distance=min_stop_distance,
        )
        rescued["sl_overridden_by_fallback"] = True
        return rescued

    return {
        "side": direction,
        "entry_price": round(entry_price, 2),
        "sl": round(sl_f, 2) if sl_f is not None else None,
        "tp": round(tp_f, 2) if tp_f is not None else None,
        "sl_distance": round(abs(entry_price - sl_f), 2) if sl_f is not None else None,
        "tp_distance": round(abs(tp_f - entry_price), 2) if tp_f is not None else None,
        "spread_usd": round(spread, 2),
        "recalculated_from_tick": False,
        "sl_overridden_by_fallback": False,
    }


def compute_pending_order_levels(
    side: str,
    order_kind: str,
    entry_price: float,
    bid: float,
    ask: float,
    sl_distance: float,
    rr_ratio: float = 2.0,
    tp_price: float | None = None,
    min_stop_distance: float = 1.5,
) -> dict:
    """Tính toán & kiểm tra điều kiện lệnh chờ Limit / Stop so với Bid/Ask hiện tại của MT5."""
    direction = str(side).strip().upper()
    kind = str(order_kind).strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError(f"Loại chiều lệnh không hợp lệ: {side}")
    if kind not in {"LIMIT", "STOP"}:
        raise ValueError(f"Loại lệnh chờ phải là LIMIT hoặc STOP (nhận: {order_kind})")

    entry_f = float(entry_price)
    bid_f, ask_f = float(bid), float(ask)
    sl_dist = float(sl_distance)
    if entry_f <= 0 or bid_f <= 0 or ask_f <= 0:
        raise ValueError("Giá entry/bid/ask phải dương")
    if ask_f < bid_f:
        raise ValueError("Giá ask không thể nhỏ hơn bid")
    if sl_dist <= 0:
        raise ValueError("sl_distance phải > 0")

    spread = ask_f - bid_f
    min_dist = max(float(min_stop_distance), 0.5)

    # Quy tắc vị trí giá kích hoạt của MT5:
    # BUY_LIMIT < Ask - min_dist | BUY_STOP > Ask + min_dist
    # SELL_LIMIT > Bid + min_dist | SELL_STOP < Bid - min_dist
    if direction == "BUY" and kind == "LIMIT" and entry_f > (ask_f - min_dist):
        raise ValueError(f"BUY LIMIT ({entry_f:.2f}) phải thấp hơn Ask - min_stop ({ask_f - min_dist:.2f})")
    if direction == "BUY" and kind == "STOP" and entry_f < (ask_f + min_dist):
        raise ValueError(f"BUY STOP ({entry_f:.2f}) phải cao hơn Ask + min_stop ({ask_f + min_dist:.2f})")
    if direction == "SELL" and kind == "LIMIT" and entry_f < (bid_f + min_dist):
        raise ValueError(f"SELL LIMIT ({entry_f:.2f}) phải cao hơn Bid + min_stop ({bid_f + min_dist:.2f})")
    if direction == "SELL" and kind == "STOP" and entry_f > (bid_f - min_dist):
        raise ValueError(f"SELL STOP ({entry_f:.2f}) phải thấp hơn Bid - min_stop ({bid_f - min_dist:.2f})")

    safe_sl_dist = max(sl_dist, min_dist + spread)
    if direction == "BUY":
        sl_out = round(entry_f - safe_sl_dist, 2)
        default_tp = round(entry_f + safe_sl_dist * float(rr_ratio), 2)
        if tp_price is not None and float(tp_price) > 0:
            tp_cand = float(tp_price)
            if tp_cand < (entry_f + min_dist):
                raise ValueError(f"TP BUY ({tp_cand:.2f}) quá gần entry ({entry_f:.2f})")
            tp_out = round(tp_cand, 2)
        else:
            tp_out = default_tp
    else:
        sl_out = round(entry_f + safe_sl_dist, 2)
        default_tp = round(entry_f - safe_sl_dist * float(rr_ratio), 2)
        if tp_price is not None and float(tp_price) > 0:
            tp_cand = float(tp_price)
            if tp_cand > (entry_f - min_dist):
                raise ValueError(f"TP SELL ({tp_cand:.2f}) quá gần entry ({entry_f:.2f})")
            tp_out = round(tp_cand, 2)
        else:
            tp_out = default_tp

    return {
        "side": direction,
        "order_kind": kind,
        "pending_type": f"{direction}_{kind}",
        "entry_price": round(entry_f, 2),
        "sl": sl_out,
        "tp": tp_out,
        "sl_distance": round(safe_sl_dist, 2),
        "tp_distance": round(abs(tp_out - entry_f), 2),
        "spread_usd": round(spread, 2),
    }


def compute_trailing_sl_update(
    side: str,
    entry_price: float,
    current_sl: float,
    bid: float,
    ask: float,
    h1_atr: float,
    sl_distance: float,
    breakeven_r: float = 1.0,
    breakeven_offset_usd: float = 0.20,
    trail_atr_mult: float = 1.8,
    trail_activation_r: float = 1.2,
    min_stop_distance: float = 1.5,
    min_step_change_usd: float = 0.20,
) -> dict:
    """Tính mức SL mới theo luật BE (+1.0R) & Chandelier Trailing (1.8*ATR_H1 từ +1.2R) trên vị thế đang chạy.

    Chỉ bao giờ dời SL tiến về phía có lợi (monotone), giữ tối thiểu `min_stop_distance` so với Bid/Ask.
    """
    direction = str(side).strip().upper()
    if direction not in {"BUY", "SELL"}:
        raise ValueError(f"side không hợp lệ: {side}")
    entry_f = float(entry_price)
    cur_sl_f = float(current_sl or 0.0)
    bid_f, ask_f = float(bid), float(ask)
    sl_dist = max(float(sl_distance), 0.5)
    atr_f = max(float(h1_atr or 0.0), 0.5)
    min_dist = max(float(min_stop_distance), 0.5)

    # Đo lợi nhuận R theo giá khớp đóng vị thế (BUY đóng ở Bid, SELL đóng ở Ask)
    close_ref = bid_f if direction == "BUY" else ask_f
    r_now = ((close_ref - entry_f) / sl_dist) if direction == "BUY" else ((entry_f - close_ref) / sl_dist)

    candidate_sl = cur_sl_f
    be_armed = False
    trail_active = False
    reason = "Chưa đạt ngưỡng BE/Trailing"

    if direction == "BUY":
        if r_now >= float(breakeven_r):
            be_sl = round(entry_f + float(breakeven_offset_usd), 2)
            if cur_sl_f <= 0.0 or be_sl > candidate_sl:
                candidate_sl = be_sl
                be_armed = True
                reason = f"Dời hòa vốn BE (+{breakeven_r:.1f}R)"
        if r_now >= float(trail_activation_r):
            tr_sl = round(bid_f - float(trail_atr_mult) * atr_f, 2)
            if tr_sl > candidate_sl:
                candidate_sl = tr_sl
                trail_active = True
                reason = f"Kéo Trailing SL ({trail_atr_mult:.1f}*ATR_H1)"
        # Không vượt sát Bid - min_stop_distance (tránh Invalid Stops 10016)
        max_allowed = round(bid_f - min_dist, 2)
        if candidate_sl > max_allowed:
            candidate_sl = max_allowed
        improved = (cur_sl_f <= 0.0) or ((candidate_sl - cur_sl_f) >= float(min_step_change_usd) and candidate_sl < bid_f)
    else:
        if r_now >= float(breakeven_r):
            be_sl = round(entry_f - float(breakeven_offset_usd), 2)
            if cur_sl_f <= 0.0 or be_sl < candidate_sl:
                candidate_sl = be_sl
                be_armed = True
                reason = f"Dời hòa vốn BE (+{breakeven_r:.1f}R)"
        if r_now >= float(trail_activation_r):
            tr_sl = round(ask_f + float(trail_atr_mult) * atr_f, 2)
            if candidate_sl <= 0.0 or tr_sl < candidate_sl:
                candidate_sl = tr_sl
                trail_active = True
                reason = f"Kéo Trailing SL ({trail_atr_mult:.1f}*ATR_H1)"
        min_allowed = round(ask_f + min_dist, 2)
        if candidate_sl > 0.0 and candidate_sl < min_allowed:
            candidate_sl = min_allowed
        improved = (cur_sl_f <= 0.0 and candidate_sl > ask_f) or (
            candidate_sl > 0.0 and (cur_sl_f - candidate_sl) >= float(min_step_change_usd) and candidate_sl > ask_f
        )

    should_modify = bool((be_armed or trail_active) and improved and candidate_sl > 0.0)
    return {
        "should_modify": should_modify,
        "new_sl": round(candidate_sl, 2),
        "r_now": round(r_now, 3),
        "breakeven_armed": be_armed,
        "trailing_active": trail_active,
        "reason": reason if should_modify else "Giữ nguyên SL hiện tại",
    }


def detect_supported_filling_mode(symbol_info) -> int:
    """Tự động chọn `type_filling` phù hợp với cấu hình sàn MT5 (IOC -> FOK -> RETURN)."""
    if mt5 is None:
        return 0
    filling_flags = getattr(symbol_info, "filling_mode", 0) or 0
    if filling_flags & 2:
        return mt5.ORDER_FILLING_IOC
    if filling_flags & 1:
        return mt5.ORDER_FILLING_FOK
    return mt5.ORDER_FILLING_RETURN


def detect_server_utc_offset_hours(symbol: str = "XAUUSD") -> int:
    """Xác định độ lệch múi giờ của server MT5 so với UTC (từ config hoặc tự suy luận từ tick.time)."""
    cfg_val = str(getattr(config, "MT5_SERVER_UTC_OFFSET_HOURS", "auto")).strip().lower()
    if cfg_val != "auto":
        try:
            return int(float(cfg_val))
        except ValueError:
            pass
    if mt5 is None:
        return 0
    try:
        tick = mt5.symbol_info_tick(symbol)
        if tick is not None and getattr(tick, "time", 0):
            diff_hours = (float(tick.time) - time.time()) / 3600.0
            if -12.0 <= diff_hours <= 14.0:
                return int(round(diff_hours))
    except Exception:
        pass
    return 0


def ensure_mt5_connected() -> tuple[bool, str]:
    """Khởi tạo kết nối IPC và đăng nhập tài khoản MT5 (kiểm tra chặt giá trị trả về của login)."""
    if not MT5_AVAILABLE or mt5 is None:
        return False, "Thư viện MetaTrader5 chưa khả dụng trên hệ điều hành này"
    try:
        init_kwargs = {}
        if getattr(config, "MT5_TERMINAL_PATH", ""):
            init_kwargs["path"] = config.MT5_TERMINAL_PATH
        login_id = int(getattr(config, "MT5_LOGIN", 0) or 0)
        password = str(getattr(config, "MT5_PASSWORD", "") or "")
        server = str(getattr(config, "MT5_SERVER", "") or "")

        if login_id > 0 and password and server:
            init_kwargs["login"] = login_id
            init_kwargs["password"] = password
            init_kwargs["server"] = server

        if not mt5.initialize(**init_kwargs):
            if not mt5.initialize():
                err = mt5.last_error()
                return False, f"Chưa cài hoặc chưa mở phần mềm MT5 Desktop (IPC error: {err})"
            if login_id > 0 and password and server:
                logged_in = mt5.login(login=login_id, password=password, server=server)
                if not logged_in:
                    err = mt5.last_error()
                    return False, f"Đăng nhập MT5 thất bại ({server} / #{login_id}): {err}"

        acc = mt5.account_info()
        if acc is None:
            return False, "Đã mở MT5 nhưng chưa có tài khoản nào đăng nhập"
        return True, f"Đã kết nối MT5 ({acc.server} - Login {acc.login})"
    except Exception as exc:
        return False, str(exc)


def resolve_mt5_gold_symbol(preferred: str = "XAUUSD") -> str:
    """Tự động nhận diện mã Vàng trên sàn MT5 (XAUUSD, XAUUSDm, GOLD...) và bật trong Market Watch."""
    candidates = [preferred] + [s for s in GOLD_SYMBOL_CANDIDATES if s != preferred]
    for sym in candidates:
        info = mt5.symbol_info(sym)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(sym, True)
            return sym
    raise RuntimeError(f"Không tìm thấy mã {preferred} trong Market Watch của MT5")


def fetch_mt5_rates(symbol: str = "XAUUSD", timeframe: str = "M15", count: int = 500) -> pd.DataFrame:
    """Lấy mảng nến thô từ MT5 và quy đổi chính xác giờ server sàn về UTC naive."""
    ok, msg = ensure_mt5_connected()
    if not ok:
        raise RuntimeError(msg)

    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }
    tf_const = tf_map.get(str(timeframe).strip().upper(), mt5.TIMEFRAME_M15)
    resolved_sym = resolve_mt5_gold_symbol(symbol)

    rates = mt5.copy_rates_from_pos(resolved_sym, tf_const, 0, int(count))
    if rates is None or len(rates) < 10:
        raise RuntimeError(f"mt5.copy_rates_from_pos({resolved_sym}) không trả về đủ dữ liệu: {mt5.last_error()}")

    offset_hours = detect_server_utc_offset_hours(resolved_sym)
    df = pd.DataFrame(rates)
    df["open_time"] = (
        pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
        - pd.Timedelta(hours=offset_hours)
    )
    df["volume"] = pd.to_numeric(df["tick_volume"], errors="coerce").fillna(0.0).astype(float)
    df = df.set_index("open_time").sort_index()
    return df[["open", "high", "low", "close", "volume"]]


def fetch_mt5_tick(symbol: str = "XAUUSD") -> dict:
    """Lấy giá bid / ask từng mili-giây từ MT5 bằng `mt5.symbol_info_tick`."""
    ok, msg = ensure_mt5_connected()
    if not ok:
        return {"connected": False, "reason": msg}

    try:
        resolved_sym = resolve_mt5_gold_symbol(symbol)
        tick = mt5.symbol_info_tick(resolved_sym)
        if tick is None:
            return {"connected": False, "reason": f"Không đọc được tick của {resolved_sym}"}
        acc = mt5.account_info()
        is_demo = bool(acc and acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO)
        return {
            "connected": True,
            "symbol": resolved_sym,
            "bid": round(float(tick.bid), 2),
            "ask": round(float(tick.ask), 2),
            "spread_usd": round(float(tick.ask - tick.bid), 2),
            "time_msc": int(tick.time_msc),
            "account_login": int(acc.login) if acc else None,
            "account_server": str(acc.server) if acc else None,
            "account_balance": round(float(acc.balance), 2) if acc else None,
            "is_demo": is_demo,
        }
    except Exception as exc:
        return {"connected": False, "reason": str(exc)}


def _normalize_mt5_volume(lot: float, sym_info) -> tuple[float | None, str | None]:
    """Chuẩn hóa khối lượng lệnh (làm tròn xuống theo volume_step và kiểm tra min/max)."""
    raw_lot = float(lot)
    if raw_lot <= 0:
        return None, f"Khối lượng lot phải dương (nhận {lot})"
    vol_min = float(getattr(sym_info, "volume_min", 0.01) or 0.01)
    vol_max = float(getattr(sym_info, "volume_max", 100.0) or 100.0)
    vol_step = float(getattr(sym_info, "volume_step", 0.01) or 0.01)

    normalized = floor_to_step(min(raw_lot, vol_max), vol_step)
    if normalized < vol_min:
        return None, f"Khối lượng {raw_lot} sau làm tròn ({normalized}) nhỏ hơn volume_min={vol_min} của sàn"
    return normalized, None


def send_mt5_demo_order(
    side: str,
    lot: float,
    sl: float | None = None,
    tp: float | None = None,
    sl_distance: float | None = None,
    rr_ratio: float = 2.0,
    symbol: str = "XAUUSD",
    comment: str = "QuantTerminal_Demo",
    demo_only: bool = True,
    order_type: str = "MARKET",
    entry_price: float | None = None,
    tp_price: float | None = None,
) -> dict:
    """Đặt lệnh Market hoặc Pending (LIMIT/STOP) vào MT5 Demo với chuẩn hóa SL/TP và volume an toàn."""
    ok, msg = ensure_mt5_connected()
    if not ok:
        return {"executed": False, "reason": msg}

    acc = mt5.account_info()
    if acc is None:
        return {"executed": False, "reason": "Chưa đăng nhập tài khoản trên phần mềm MT5"}

    if demo_only and acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        return {
            "executed": False,
            "reason": "Khóa an toàn: Chỉ cho phép đặt lệnh tự động trên tài khoản MT5 DEMO",
        }

    resolved_sym = resolve_mt5_gold_symbol(symbol)
    sym_info = mt5.symbol_info(resolved_sym)
    tick = mt5.symbol_info_tick(resolved_sym)
    if tick is None or sym_info is None:
        return {"executed": False, "reason": f"Không lấy được giá Bid/Ask cho {resolved_sym}"}

    norm_vol, vol_err = _normalize_mt5_volume(lot, sym_info)
    if vol_err is not None or norm_vol is None:
        return {"executed": False, "reason": vol_err or "Khối lượng lệnh không hợp lệ"}

    point = float(getattr(sym_info, "point", 0.01) or 0.01)
    stops_level = float(getattr(sym_info, "trade_stops_level", 0) or 0) * point
    min_stop = max(1.5, stops_level + 0.5)
    filling_mode = detect_supported_filling_mode(sym_info)
    kind = str(order_type or "MARKET").strip().upper()

    if kind in {"LIMIT", "STOP"}:
        if entry_price is None or float(entry_price) <= 0:
            return {"executed": False, "reason": f"Lệnh chờ {kind} yêu cầu entry_price > 0"}
        try:
            levels = compute_pending_order_levels(
                side=side,
                order_kind=kind,
                entry_price=float(entry_price),
                bid=float(tick.bid),
                ask=float(tick.ask),
                sl_distance=float(sl_distance or 10.0),
                rr_ratio=rr_ratio,
                tp_price=tp_price if tp_price is not None else tp,
                min_stop_distance=min_stop,
            )
        except ValueError as err:
            return {"executed": False, "reason": str(err)}

        pending_map = {
            ("BUY", "LIMIT"): mt5.ORDER_TYPE_BUY_LIMIT,
            ("SELL", "LIMIT"): mt5.ORDER_TYPE_SELL_LIMIT,
            ("BUY", "STOP"): mt5.ORDER_TYPE_BUY_STOP,
            ("SELL", "STOP"): mt5.ORDER_TYPE_SELL_STOP,
        }
        mt5_type = pending_map[(levels["side"], levels["order_kind"])]
        request = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": resolved_sym,
            "volume": norm_vol,
            "type": mt5_type,
            "price": levels["entry_price"],
            "sl": levels["sl"],
            "tp": levels["tp"],
            "deviation": 20,
            "magic": 20261130,
            "comment": f"{comment}_{kind}",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_mode,
        }
        result = mt5.order_send(request)
        if result is None:
            return {"executed": False, "reason": f"mt5.order_send (pending) trả về None: {mt5.last_error()}"}
        accepted_codes = {mt5.TRADE_RETCODE_DONE, getattr(mt5, "TRADE_RETCODE_PLACED", mt5.TRADE_RETCODE_DONE)}
        if result.retcode not in accepted_codes:
            return {
                "executed": False,
                "retcode": int(result.retcode),
                "reason": f"Sàn từ chối lệnh chờ {levels['pending_type']} (retcode={result.retcode}): {result.comment}",
            }
        return {
            "executed": True,
            "order_type": levels["pending_type"],
            "is_pending": True,
            "order_id": int(result.order),
            "deal_id": int(getattr(result, "deal", 0) or 0),
            "symbol": resolved_sym,
            "side": levels["side"],
            "volume": norm_vol,
            "price": levels["entry_price"],
            "sl": levels["sl"],
            "tp": levels["tp"],
            "spread_usd": levels["spread_usd"],
            "recalculated_from_tick": False,
            "account_login": int(acc.login),
            "account_server": str(acc.server),
        }

    try:
        levels = compute_market_order_levels(
            side=side,
            bid=float(tick.bid),
            ask=float(tick.ask),
            sl_distance=sl_distance,
            rr_ratio=rr_ratio,
            sl=sl,
            tp=tp_price if tp_price is not None else tp,
            min_stop_distance=min_stop,
        )
    except ValueError as err:
        return {"executed": False, "reason": str(err)}

    # Nếu caller truyền TP Front-run hợp lệ và ngắn hơn TP R:R mặc định -> áp dụng an toàn
    chosen_tp = levels["tp"]
    cand_tp = tp_price if tp_price is not None else tp
    if cand_tp is not None and float(cand_tp) > 0:
        cand_f = round(float(cand_tp), 2)
        if levels["side"] == "BUY" and cand_f >= (levels["entry_price"] + min_stop):
            if chosen_tp is None or cand_f < chosen_tp:
                chosen_tp = cand_f
        elif levels["side"] == "SELL" and cand_f <= (levels["entry_price"] - min_stop):
            if chosen_tp is None or cand_f > chosen_tp:
                chosen_tp = cand_f
    levels["tp"] = chosen_tp

    # Nếu caller gửi SL cứng bị sai phía và bị đổi sang fallback_dist -> chặn thay vì âm thầm phá tỷ lệ rủi ro của lot
    if levels.get("sl_overridden_by_fallback"):
        return {
            "executed": False,
            "reason": (
                "SL/TP truyền vào không hợp lệ so với giá Bid/Ask hiện tại — từ chối tự đổi SL "
                "để tránh sai lệch rủi ro USD của khối lượng lot đã tính"
            ),
        }

    mt5_order_type = mt5.ORDER_TYPE_BUY if levels["side"] == "BUY" else mt5.ORDER_TYPE_SELL

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": resolved_sym,
        "volume": norm_vol,
        "type": mt5_order_type,
        "price": levels["entry_price"],
        "deviation": 20,
        "magic": 20261130,
        "comment": comment,
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": filling_mode,
    }
    if levels["sl"] is not None:
        request["sl"] = levels["sl"]
    if levels["tp"] is not None:
        request["tp"] = levels["tp"]

    result = mt5.order_send(request)
    if result is None:
        return {"executed": False, "reason": f"mt5.order_send trả về None: {mt5.last_error()}"}

    if result.retcode != mt5.TRADE_RETCODE_DONE:
        return {
            "executed": False,
            "retcode": int(result.retcode),
            "reason": f"Sàn từ chối lệnh (retcode={result.retcode}): {result.comment}",
        }

    return {
        "executed": True,
        "order_type": "MARKET",
        "is_pending": False,
        "order_id": int(result.order),
        "deal_id": int(result.deal),
        "symbol": resolved_sym,
        "side": levels["side"],
        "volume": round(float(result.volume), 2),
        "price": round(float(result.price), 2),
        "sl": request.get("sl"),
        "tp": request.get("tp"),
        "spread_usd": levels["spread_usd"],
        "recalculated_from_tick": levels["recalculated_from_tick"],
        "account_login": int(acc.login),
        "account_server": str(acc.server),
    }


def sync_mt5_demo_positions_trailing(
    symbol: str = "XAUUSD",
    h1_atr: float = 12.0,
    magic: int | None = 20261130,
    demo_only: bool = True,
    breakeven_r: float = 1.0,
    breakeven_offset_usd: float = 0.20,
    trail_atr_mult: float = 1.8,
    trail_activation_r: float = 1.2,
) -> dict:
    """Đồng bộ dời hòa vốn BE & Trailing SL trực tiếp cho các lệnh đang mở trên MT5 Demo qua TRADE_ACTION_SLTP."""
    ok, msg = ensure_mt5_connected()
    if not ok:
        return {"ok": False, "checked": 0, "modified": 0, "reason": msg, "details": []}

    acc = mt5.account_info()
    if acc is None:
        return {"ok": False, "checked": 0, "modified": 0, "reason": "Chưa đăng nhập MT5", "details": []}
    if demo_only and acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        return {"ok": False, "checked": 0, "modified": 0, "reason": "Khóa an toàn: Chỉ sửa SL trên MT5 DEMO", "details": []}

    resolved_sym = resolve_mt5_gold_symbol(symbol)
    sym_info = mt5.symbol_info(resolved_sym)
    tick = mt5.symbol_info_tick(resolved_sym)
    if tick is None or sym_info is None:
        return {"ok": False, "checked": 0, "modified": 0, "reason": f"Không đọc được tick {resolved_sym}", "details": []}

    point = float(getattr(sym_info, "point", 0.01) or 0.01)
    stops_level = float(getattr(sym_info, "trade_stops_level", 0) or 0) * point
    min_stop = max(1.5, stops_level + 0.5)

    positions = mt5.positions_get(symbol=resolved_sym) or ()
    checked = 0
    modified = 0
    details: list[dict] = []

    for pos in positions:
        if magic is not None and int(getattr(pos, "magic", 0) or 0) != int(magic):
            continue
        checked += 1
        side = "BUY" if int(pos.type) == int(mt5.POSITION_TYPE_BUY) else "SELL"
        entry_p = float(pos.price_open)
        cur_sl = float(pos.sl or 0.0)
        cur_tp = float(pos.tp or 0.0)
        sl_dist = abs(entry_p - cur_sl) if cur_sl > 0.0 else max(2.0 * float(h1_atr), min_stop)

        upd = compute_trailing_sl_update(
            side=side,
            entry_price=entry_p,
            current_sl=cur_sl,
            bid=float(tick.bid),
            ask=float(tick.ask),
            h1_atr=float(h1_atr),
            sl_distance=sl_dist,
            breakeven_r=breakeven_r,
            breakeven_offset_usd=breakeven_offset_usd,
            trail_atr_mult=trail_atr_mult,
            trail_activation_r=trail_activation_r,
            min_stop_distance=min_stop,
        )
        if not upd["should_modify"]:
            details.append({"ticket": int(pos.ticket), "side": side, "modified": False, **upd})
            continue

        req = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": resolved_sym,
            "position": int(pos.ticket),
            "sl": upd["new_sl"],
            "tp": cur_tp,
        }
        res = mt5.order_send(req)
        ok_mod = res is not None and res.retcode == mt5.TRADE_RETCODE_DONE
        if ok_mod:
            modified += 1
        details.append(
            {
                "ticket": int(pos.ticket),
                "side": side,
                "modified": ok_mod,
                "retcode": int(res.retcode) if res is not None else None,
                "comment": getattr(res, "comment", str(mt5.last_error())) if res is not None else str(mt5.last_error()),
                **upd,
            }
        )

    return {
        "ok": True,
        "symbol": resolved_sym,
        "checked": checked,
        "modified": modified,
        "details": details,
    }
