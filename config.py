"""Cấu hình runtime; thông tin bí mật phải được cấp qua biến môi trường."""

import os


def _load_local_dotenv() -> None:
    """Nạp nhẹ file .env ở thư mục gốc nếu có (chỉ điền biến chưa đặt ở OS/Render)."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                k = key.strip()
                v = val.strip().strip('"').strip("'")
                if k:
                    os.environ.setdefault(k, v)
    except OSError:
        pass


_load_local_dotenv()


# Kill Switch thực thi lệnh thật/Demo (mặc định TẮT -> chế độ OBSERVE_PAPER, bật bằng GOLD_TRADING_ENABLED=1)
GOLD_TRADING_ENABLED = os.getenv("GOLD_TRADING_ENABLED", "0").strip().lower() in {"1", "true", "yes"}

# Cấu hình Quản trị rủi ro Vàng (XAUUSD) & Tích hợp ngoài
GOLD_DEFAULT_BALANCE_USD = float(os.getenv("GOLD_DEFAULT_BALANCE_USD", "1000.0"))
GOLD_RISK_PER_TRADE_PCT = float(os.getenv("GOLD_RISK_PER_TRADE_PCT", "0.01"))
GOLD_MAX_EFFECTIVE_LEVERAGE = float(os.getenv("GOLD_MAX_EFFECTIVE_LEVERAGE", "15.0"))
GOLD_MAX_DAILY_CONSECUTIVE_LOSSES = int(os.getenv("GOLD_MAX_DAILY_CONSECUTIVE_LOSSES", "2"))
GOLD_MAX_DAILY_LOSS_PCT = float(os.getenv("GOLD_MAX_DAILY_LOSS_PCT", "0.03"))
GOLD_MAX_SPREAD_USD = float(os.getenv("GOLD_MAX_SPREAD_USD", "1.20"))
GOLD_BLOCK_ROLLOVER_UTC = os.getenv("GOLD_BLOCK_ROLLOVER_UTC", "1").strip().lower() not in {"0", "false", "no"}
GOLD_JOURNAL_PATH = os.getenv(
    "GOLD_JOURNAL_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "journal", "gold_trades.jsonl"),
)
GOLD_PAPER_SIM_PATH = os.getenv(
    "GOLD_PAPER_SIM_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "journal", "paper_sim.jsonl"),
)

# Bảo mật Dashboard HTTP Server (mặc định chỉ lắng nghe localhost; ưu tiên biến môi trường $PORT khi deploy Cloud)
DASHBOARD_HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
DASHBOARD_PORT = int(os.getenv("PORT") or os.getenv("DASHBOARD_PORT", "8001"))
DASHBOARD_API_TOKEN = os.getenv("DASHBOARD_API_TOKEN", "").strip()

# Background Forward-test Worker nhúng (mặc định TẮT để Render + cron ngoài không chạy trùng)
GOLD_ENABLE_BACKGROUND_WORKER = os.getenv("GOLD_ENABLE_BACKGROUND_WORKER", "0").strip().lower() in {"1", "true", "yes"}
GOLD_FORWARD_INTERVAL_SECONDS = max(15, int(os.getenv("GOLD_FORWARD_INTERVAL_SECONDS", "60") or "60"))
# Tự đồng bộ dời BE/Trailing SL sang vị thế Demo MT5 (mặc định TẮT; chỉ hoạt động khi bật cùng GOLD_TRADING_ENABLED=1)
GOLD_SYNC_MT5_TRAILING = os.getenv("GOLD_SYNC_MT5_TRAILING", "0").strip().lower() in {"1", "true", "yes"}

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Cấu hình tài khoản MetaTrader 5 Demo (cấp qua biến môi trường khi chạy thật)
MT5_LOGIN = int(os.getenv("MT5_LOGIN", "0") or "0")
MT5_PASSWORD = os.getenv("MT5_PASSWORD", "")
MT5_SERVER = os.getenv("MT5_SERVER", "OANDA_Global-Demo-1")
MT5_TERMINAL_PATH = os.getenv("MT5_TERMINAL_PATH", "")
# Offset giờ server sàn MT5 so với UTC ("auto" để tự dò từ tick.time, hoặc số nguyên như "2"/"3")
MT5_SERVER_UTC_OFFSET_HOURS = os.getenv("MT5_SERVER_UTC_OFFSET_HOURS", "auto")
