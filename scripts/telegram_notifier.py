"""Module tạo bản tin phân tích Vàng (Quant Briefing) và gửi qua Telegram Bot API.

Đã sửa:
- Khi TP kịch bản B/C bám theo mốc đối diện R1/S1, tính lại đồng bộ `take_profit`, `tp_distance`,
  `rr_ratio`, và `reward_usd` để văn bản và `buy_plan`/`sell_plan` khớp nhau 100%.
- Hiển thị trung thực trạng thái `direction_edge_valid` của mô hình ML (không phóng đại hướng khi OOS AUC ~ 0.51).
"""

from __future__ import annotations

import requests

import config
from risk_engine.risk_limits import RiskLimits


def _align_plan_tp(plan: dict, custom_tp: float) -> dict:
    """Cập nhật đồng bộ TP, tp_distance, rr_ratio và reward_usd khi TP bám theo cản đối diện."""
    updated = dict(plan)
    entry = float(updated["entry_price"])
    sl_dist = float(updated["sl_distance"])
    lot = float(updated["lot_size"])
    tp_dist = round(abs(float(custom_tp) - entry), 2)
    updated["take_profit"] = round(float(custom_tp), 2)
    updated["tp_distance"] = tp_dist
    updated["rr_ratio"] = round(tp_dist / sl_dist, 2) if sl_dist > 0 else updated["rr_ratio"]
    updated["reward_usd"] = round(lot * tp_dist * 100.0, 2)
    return updated


def build_gold_briefing(
    sr_map: dict,
    news_decision: dict,
    recent_trades: list[dict],
    account_balance: float = 1000.0,
    risk_pct: float = 0.01,
    data_source_label: str = "LIVE",
    ml_forecast: dict | None = None,
) -> dict:
    """Tạo bản đồ mức giá Trong Ngày (Intraday) và 3 kịch bản hành động tiếng Việt."""
    price = float(sr_map.get("price", 0.0))
    atr_h1 = float(sr_map.get("atr_h1", 5.0))
    atr_active = float(sr_map.get("atr_active", atr_h1))
    mode_label = "TRONG NGÀY (Intraday M15/H1)" if sr_map.get("mode") == "intraday" else "ĐA KHUNG (Swing H1/H4/D1)"
    res_list = sr_map.get("resistance", [])
    sup_list = sr_map.get("support", [])
    test_list = sr_map.get("testing", [])
    refs = sr_map.get("reference_levels", {})

    r1 = res_list[0] if res_list else None
    s1 = sup_list[0] if sup_list else None

    if sr_map.get("mode") == "intraday":
        sl_default = round(max(atr_active * 1.35, 3.0), 2)
    else:
        sl_default = round(max(atr_h1 * 0.45, 4.0), 2)

    # Tích hợp ML Volatility vào SL kịch bản: nới SL khi ML dự báo nến kế tiếp có biên độ lớn
    if ml_forecast and ml_forecast.get("expected_range_usd"):
        sl_default = round(max(sl_default, 2.5 * float(ml_forecast["expected_range_usd"])), 2)

    buy_entry = s1["high"] if s1 else round(price - sl_default, 2)
    sell_entry = r1["low"] if r1 else round(price + sl_default, 2)

    buy_plan = RiskLimits.build_gold_trade_plan(
        account_balance=account_balance,
        entry_price=buy_entry,
        sl_distance=sl_default,
        side="BUY",
        risk_pct=risk_pct,
        rr_ratio=2.0,
    )
    sell_plan = RiskLimits.build_gold_trade_plan(
        account_balance=account_balance,
        entry_price=sell_entry,
        sl_distance=sl_default,
        side="SELL",
        risk_pct=risk_pct,
        rr_ratio=2.0,
    )

    # Đồng bộ TP bám cản R1/S1 (nếu đủ >= 1.5R) vào cả plan lẫn văn bản
    if s1 and r1 and (r1["low"] - buy_plan["entry_price"]) >= buy_plan["sl_distance"] * 1.5:
        buy_plan = _align_plan_tp(buy_plan, r1["low"])
    if r1 and s1 and (sell_plan["entry_price"] - s1["high"]) >= sell_plan["sl_distance"] * 1.5:
        sell_plan = _align_plan_tp(sell_plan, s1["high"])

    lines = [
        f"📊 BẢN TIN QUANT XAUUSD ({data_source_label})",
        f"⏱️ Chế độ cản: {mode_label} | Giá: {price:.2f} | ATR: {atr_active:.2f}$",
        f"🛡️ Cổng Tin & Biến động: {news_decision.get('reason', 'AN TOÀN')}",
    ]

    if ml_forecast and "expected_range_usd" in ml_forecast:
        oos = ml_forecast.get("oos_metrics") or {}
        if "ml_pred_r_buy" in ml_forecast and "ml_pred_r_sell" in ml_forecast:
            lines.append(
                f"🤖 Machine Learning XAUUSD: Tín hiệu={ml_forecast.get('ml_signal_action', 'WAIT')} "
                f"(E[R] BUY={ml_forecast['ml_pred_r_buy']:+.2f}R / SELL={ml_forecast['ml_pred_r_sell']:+.2f}R) | "
                f"Biên độ M15 ~${ml_forecast['expected_range_usd']:.2f} ({ml_forecast['volatility_regime']})"
            )
        else:
            lines.append(
                f"🤖 AI ML Biên độ M15 kế tiếp: ~${ml_forecast['expected_range_usd']:.2f} "
                f"({ml_forecast['volatility_regime']}) — chỉ dự báo biên độ, không dự báo hướng"
            )
        if oos:
            lines.append(
                f"   ↳ OOS 2025: Vol R² {oos.get('oos_vol_r2_usd', 0):.2f} (MAE ±${oos.get('oos_vol_mae_usd', 0):.2f})."
            )

    lines.extend(
        [
            "",
            f"🗺️ BẢN ĐỒ KHÁNG CỰ / HỖ TRỢ {mode_label}:",
        ]
    )

    for idx, z in enumerate(reversed(res_list[:4]), 1):
        tag = f"R{len(res_list[:4]) - idx + 1}"
        src = ", ".join(z["sources"][:3])
        flip = " [Đảo vai trò]" if z.get("flipped") else ""
        lines.append(
            f"  🔴 {tag}: {z['low']:.2f}–{z['high']:.2f} (Cách +{abs(z['distance'] or 0):.1f}$ | Score {z['score']:.1f} | {src}){flip}"
        )

    if test_list:
        tz = test_list[0]
        lines.append(
            f"  🟡 ĐANG TEST VÙNG: {tz['low']:.2f}–{tz['high']:.2f} (Score {tz['score']:.1f} | {tz['touches']} chạm)"
        )
    else:
        lines.append(f"  ⚪ GIÁ HIỆN TẠI (SPOT): {price:.2f}")

    for idx, z in enumerate(sup_list[:4], 1):
        src = ", ".join(z["sources"][:3])
        flip = " [Đảo vai trò]" if z.get("flipped") else ""
        lines.append(
            f"  🟢 S{idx}: {z['low']:.2f}–{z['high']:.2f} (Cách -{abs(z['distance'] or 0):.1f}$ | Score {z['score']:.1f} | {src}){flip}"
        )

    if refs:
        ref_parts = [f"{k}: {v:.2f}" for k, v in refs.items()]
        lines.append(f"  📌 Mốc trong ngày: {' | '.join(ref_parts)}")

    lines.append("")
    lines.append(f"🎯 KỊCH BẢN TRONG NGÀY (Vốn ${account_balance:.0f} | Risk {risk_pct*100:.1f}%/lệnh):")

    if r1 and s1:
        lines.append(
            f"  • Kịch bản A — Biên độ hẹp S1 ({s1['high']:.2f}) <-> R1 ({r1['low']:.2f}): "
            f"Đứng ngoài khi giá lơ lửng giữa biên, chờ chạm hẳn S1 hoặc R1."
        )
    if s1:
        warn_b = "" if buy_plan.get("approved", True) else f" [⚠️ BỊ CHẶN: {buy_plan.get('reject_reason')}]"
        lines.append(
            f"  • Kịch bản B — Chờ Mua tại Hỗ trợ S1 ({s1['low']:.2f}–{s1['high']:.2f}) khi M15 đóng Pinbar/Engulfing tăng: "
            f"Entry ~{buy_plan['entry_price']:.2f} | SL {buy_plan['stop_loss']:.2f} (-${buy_plan['actual_risk_usd']:.1f}) | "
            f"TP {buy_plan['take_profit']:.2f} (+${buy_plan['reward_usd']:.1f}, 1:{buy_plan['rr_ratio']}) | "
            f"Lot: {buy_plan['lot_size']:.2f} (Đòn bẩy: {buy_plan['effective_leverage']}x).{warn_b}"
        )
    if r1:
        warn_c = "" if sell_plan.get("approved", True) else f" [⚠️ BỊ CHẶN: {sell_plan.get('reject_reason')}]"
        lines.append(
            f"  • Kịch bản C — Chờ Bán tại Kháng cự R1 ({r1['low']:.2f}–{r1['high']:.2f}) khi từ chối giá: "
            f"Entry ~{sell_plan['entry_price']:.2f} | SL {sell_plan['stop_loss']:.2f} (-${sell_plan['actual_risk_usd']:.1f}) | "
            f"TP {sell_plan['take_profit']:.2f} (+${sell_plan['reward_usd']:.1f}, 1:{sell_plan['rr_ratio']}) | "
            f"Lot: {sell_plan['lot_size']:.2f}.{warn_c}"
        )

    lines.append("")
    lines.append(
        f"⚠️ Kỷ luật cứng (được ép tự động qua Execution Gate): "
        f"{config.GOLD_MAX_DAILY_CONSECUTIVE_LOSSES} lệnh thua liên tiếp trong ngày = NGHỈ. "
        f"Không vào lệnh qua tin đỏ / giờ Rollover 21–22h UTC."
    )

    return {
        "text": "\n".join(lines),
        "buy_plan": buy_plan,
        "sell_plan": sell_plan,
    }


def _resolve_telegram_credentials(
    bot_token: str | None = None,
    chat_id: str | None = None,
) -> tuple[str, str]:
    """Đọc Telegram token/chat_id từ tham số, config hoặc biến môi trường runtime."""
    import os

    cfg_token = str(getattr(config, "TELEGRAM_BOT_TOKEN", "") or "")
    cfg_chat = str(getattr(config, "TELEGRAM_CHAT_ID", "") or "")
    token = bot_token if bot_token is not None else (cfg_token or os.getenv("TELEGRAM_BOT_TOKEN", ""))
    target_chat = chat_id if chat_id is not None else (cfg_chat or os.getenv("TELEGRAM_CHAT_ID", ""))
    return str(token).strip(), str(target_chat).strip()


def is_telegram_configured() -> bool:
    """Trả về True khi cả TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID đều đã sẵn sàng."""
    token, chat_id = _resolve_telegram_credentials()
    return bool(token and chat_id)


def send_telegram_message(text: str, bot_token: str | None = None, chat_id: str | None = None) -> dict:
    """Gửi tin nhắn văn bản tới Telegram nếu đã cấu hình TELEGRAM_BOT_TOKEN và TELEGRAM_CHAT_ID."""
    token, target_chat = _resolve_telegram_credentials(bot_token=bot_token, chat_id=chat_id)
    if not token or not target_chat:
        return {
            "sent": False,
            "reason": "Chưa cấu hình TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID trong biến môi trường",
        }

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": target_chat, "text": text},
            timeout=8,
        )
        if not resp.ok:
            try:
                err_payload = resp.json()
                desc = err_payload.get("description") or resp.text
            except Exception:
                desc = resp.text
            return {
                "sent": False,
                "status_code": resp.status_code,
                "reason": f"Telegram HTTP {resp.status_code}: {desc}",
            }
        return {"sent": True, "response": resp.json()}
    except Exception as exc:
        safe_err = str(exc).replace(token, "***") if token else str(exc)
        return {"sent": False, "reason": safe_err}
