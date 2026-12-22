"""Cổng Kiểm Duyệt Thực Thi Duy Nhất (Gold Execution Gate) & Nhật Ký Giao Dịch Bền Vững (JSONL).

Mọi lệnh đặt vào MetaTrader 5 đều PHẢI đi qua `GoldExecutionGate.evaluate(...)`:
1. Kill Switch (`trading_enabled` khi yêu cầu kiểm tra DB).
2. News & Volatility Gate (Fail-Closed khi mất lịch tin, tin đỏ USD, ATR/nến giật sốc, rollover 21–22h UTC).
3. Spread Guard (`spread_usd <= GOLD_MAX_SPREAD_USD`).
4. Kỷ luật ngày đọc từ Nhật ký giao dịch thực:
   - Chặn khi đã chạm chuỗi thua liên tiếp trong ngày (`GOLD_MAX_DAILY_CONSECUTIVE_LOSSES`, mặc định 2).
   - Chặn khi lỗ ròng trong ngày vượt trần (`GOLD_MAX_DAILY_LOSS_PCT`, mặc định 3% vốn).
5. Quản trị rủi ro & khối lượng Lot (`floor` xuống 0.01, từ chối nếu ngay cả `min_lot` vượt trần risk/đòn bẩy).
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import config
from ai_engine.news_gate import evaluate_news_gate
from common.quant_formulas import compute_gold_trade_plan, compute_strategy_metrics


_JOURNAL_LOCK = threading.Lock()


class GoldTradeJournal:
    """Nhật ký giao dịch JSONL bền vững ghi nhận mọi quyết định Gate, lệnh khớp và kết quả đóng lệnh."""

    def __init__(self, journal_path: str | None = None):
        self.path = journal_path or config.GOLD_JOURNAL_PATH

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "id": record.get("id") or uuid.uuid4().hex[:12],
            "timestamp_utc": record.get("timestamp_utc") or datetime.now(timezone.utc).isoformat(),
            **record,
        }
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with _JOURNAL_LOCK:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry

    def read_all(self, limit: int | None = None) -> list[dict[str, Any]]:
        if not os.path.exists(self.path):
            return []
        records: list[dict[str, Any]] = []
        with _JOURNAL_LOCK:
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

    def daily_stats(self, day_utc: datetime | None = None) -> dict[str, Any]:
        """Tính thống kê trong ngày UTC: số lệnh đã khớp, lỗ ròng USD, và chuỗi thua liên tiếp hiện tại."""
        now = day_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        target_day = now.astimezone(timezone.utc).date().isoformat()

        records = self.read_all()
        today_closed: list[dict] = []
        today_executed = 0
        today_blocked = 0

        for rec in records:
            ts_str = str(rec.get("timestamp_utc", ""))
            if not ts_str.startswith(target_day):
                continue
            status = str(rec.get("event_type", "")).upper()
            if status == "ORDER_EXECUTED":
                today_executed += 1
            elif status == "ORDER_BLOCKED":
                today_blocked += 1
            elif status == "TRADE_CLOSED":
                today_closed.append(rec)

        consec_losses = 0
        daily_pnl = 0.0
        for tr in today_closed:
            pnl = float(tr.get("net_pnl_usd", 0.0) or 0.0)
            daily_pnl += pnl
            if pnl < 0:
                consec_losses += 1
            elif pnl > 0:
                consec_losses = 0

        return {
            "date_utc": target_day,
            "executed_orders": today_executed,
            "blocked_orders": today_blocked,
            "closed_trades": len(today_closed),
            "daily_net_pnl_usd": round(daily_pnl, 2),
            "consecutive_losses_today": consec_losses,
        }

    def summary(self, initial_balance: float = 1000.0, recent_limit: int = 20) -> dict[str, Any]:
        records = self.read_all()
        closed = [r for r in records if str(r.get("event_type", "")).upper() == "TRADE_CLOSED"]
        metrics = compute_strategy_metrics(
            net_pnls_usd=[float(r.get("net_pnl_usd", 0.0) or 0.0) for r in closed],
            r_multiples=[float(r.get("r_multiple", 0.0) or 0.0) for r in closed],
            initial_balance=initial_balance,
        )
        return {
            "journal_path": self.path,
            "total_records": len(records),
            "today": self.daily_stats(),
            "closed_metrics": metrics,
            "recent": records[-recent_limit:][::-1],
        }


@dataclass
class ExecutionGateResult:
    approved: bool
    reasons: list[str] = field(default_factory=list)
    trade_plan: dict[str, Any] | None = None
    news_gate: dict[str, Any] | None = None
    daily_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reasons": self.reasons,
            "reason": "; ".join(self.reasons) if self.reasons else "Execution Gate: APPROVED",
            "trade_plan": self.trade_plan,
            "news_gate": self.news_gate,
            "daily_stats": self.daily_stats,
        }


class GoldExecutionGate:
    """Cổng kiểm duyệt tập trung trước mọi lệnh đặt XAUUSD."""

    def __init__(
        self,
        journal: GoldTradeJournal | None = None,
        max_daily_consecutive_losses: int | None = None,
        max_daily_loss_pct: float | None = None,
        max_spread_usd: float | None = None,
        max_leverage: float | None = None,
        block_rollover_utc: bool | None = None,
    ):
        self.journal = journal or GoldTradeJournal()
        self.max_daily_consecutive_losses = (
            config.GOLD_MAX_DAILY_CONSECUTIVE_LOSSES
            if max_daily_consecutive_losses is None
            else int(max_daily_consecutive_losses)
        )
        self.max_daily_loss_pct = (
            config.GOLD_MAX_DAILY_LOSS_PCT if max_daily_loss_pct is None else float(max_daily_loss_pct)
        )
        self.max_spread_usd = config.GOLD_MAX_SPREAD_USD if max_spread_usd is None else float(max_spread_usd)
        self.max_leverage = (
            config.GOLD_MAX_EFFECTIVE_LEVERAGE if max_leverage is None else float(max_leverage)
        )
        self.block_rollover_utc = (
            config.GOLD_BLOCK_ROLLOVER_UTC if block_rollover_utc is None else bool(block_rollover_utc)
        )

    def evaluate(
        self,
        side: str,
        entry_price: float,
        sl_distance: float,
        account_balance: float,
        risk_pct: float = 0.01,
        rr_ratio: float = 2.0,
        now_utc: datetime | None = None,
        calendar_events: list[dict] | tuple = (),
        calendar_healthy: bool = True,
        calendar_error: str | None = None,
        atr_current: float | None = None,
        atr_baseline: float | None = None,
        last_closed_bar_range: float | None = None,
        spread_usd: float | None = None,
        trading_enabled: bool = True,
        require_kill_switch: bool = False,
        data_age_seconds: float | None = None,
        max_data_age_seconds: float = 1800.0,
    ) -> ExecutionGateResult:
        now = now_utc or datetime.now(timezone.utc)
        reasons: list[str] = []

        # 1. Kill switch
        if require_kill_switch and not trading_enabled:
            reasons.append("Kill Switch đang TẮT (GOLD_TRADING_ENABLED=0)")

        # 2. Data staleness guard
        if data_age_seconds is not None and float(data_age_seconds) > float(max_data_age_seconds):
            reasons.append(
                f"Dữ liệu giá bị trễ ({int(data_age_seconds)}s > ngưỡng {int(max_data_age_seconds)}s)"
            )

        # 3. News, Volatility, Rollover & Spread Gate (Fail-Closed)
        ng = evaluate_news_gate(
            now=now,
            events=calendar_events,
            atr_current=atr_current,
            atr_baseline=atr_baseline,
            last_bar_range=last_closed_bar_range,
            calendar_healthy=calendar_healthy,
            fail_closed_on_calendar_error=True,
            calendar_error=calendar_error,
            spread_usd=spread_usd,
            max_spread_usd=self.max_spread_usd,
            block_rollover_utc=self.block_rollover_utc,
        ).to_dict()
        if not ng["allowed"]:
            reasons.append(ng["reason"])

        # 4. Kỷ luật ngày (Chuỗi 2 lệnh thua liên tiếp & Trần lỗ ngày)
        daily = self.journal.daily_stats(day_utc=now)
        if (
            self.max_daily_consecutive_losses > 0
            and daily["consecutive_losses_today"] >= self.max_daily_consecutive_losses
        ):
            reasons.append(
                f"Đạt giới hạn {daily['consecutive_losses_today']}/{self.max_daily_consecutive_losses} "
                f"lệnh thua liên tiếp trong ngày — Kỷ luật NGHỈ giao dịch"
            )

        max_daily_loss_usd = float(account_balance) * self.max_daily_loss_pct
        if daily["daily_net_pnl_usd"] <= -max_daily_loss_usd:
            reasons.append(
                f"Đạt trần lỗ ngày (${daily['daily_net_pnl_usd']:.2f} <= -${max_daily_loss_usd:.2f})"
            )

        # 5. Tính khối lượng Lot & Kế hoạch lệnh nghiêm ngặt (làm tròn xuống, chặn vượt trần)
        plan = None
        try:
            plan = compute_gold_trade_plan(
                account_balance=account_balance,
                entry_price=entry_price,
                sl_distance=sl_distance,
                side=side,
                risk_pct=risk_pct,
                rr_ratio=rr_ratio,
                max_leverage=self.max_leverage,
            )
            if not plan["approved"]:
                reasons.append(plan["reject_reason"] or "Kế hoạch khối lượng vượt trần rủi ro/đòn bẩy")
        except ValueError as err:
            reasons.append(f"Tham số lệnh không hợp lệ: {err}")

        return ExecutionGateResult(
            approved=len(reasons) == 0,
            reasons=reasons,
            trade_plan=plan,
            news_gate=ng,
            daily_stats=daily,
        )
