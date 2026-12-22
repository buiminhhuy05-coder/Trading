# XAUUSD Quant Terminal & Research System

Hệ thống nghiên cứu định lượng, kiểm định backtest 2 năm, theo dõi Forward Paper và hỗ trợ cảnh báo / giao dịch **Vàng Spot (`XAUUSD`)** khung nội ngày (`M15` / `H1` / `H4`).

> **Nguyên tắc cốt lõi:** Zero-Lookahead tuyệt đối (chỉ dùng nến đã đóng) · Prove Edge Before Live (kiểm định IS `2024` / OOS `2025` sau chi phí trước khi chạy) · Fail-Closed Execution Gate (tự khóa khi lỗi lịch tin, biến động sốc, spread giãn, giờ rollover, hoặc chạm giới hạn 2 lệnh thua liên tiếp/ngày).

---

## 1. Kiến trúc hệ thống

### 1.1 Luồng dữ liệu & xử lý tổng thể

```mermaid
flowchart TD
    TV["TradingView WebSocket (FX_IDC / OANDA)"] --> Feed["collector/gold_realtime_feed.py (M15 UTC Cache 12s)"]
    MT5["MetaTrader 5 IPC (Windows)"] --> Bridge["collector/mt5_bridge.py"]
    Bridge --> Feed
    Hist["HistData CSV (XAUUSD_M15_2024_2025.csv)"] --> Backtest["backtest/gold_sr_backtest.py"]

    Feed --> Closed["Loc nen M15 da dong (Cat bo iloc[-1] dang chay)"]
    Closed --> ML["ai_engine/ml_signal_strategy.py (GOLD_SIGNAL_ML_LIVE_V1 + VOL_ML_V3)"]
    Closed --> MTF["feature_engine/trend_pullback_strategy.py (MTF_TREND_PULLBACK / H1_DONCHIAN)"]
    Closed --> SR["feature_engine/support_resistance.py (S/R Intraday & Swing)"]

    FF["Forex Factory JSON (Cache TTL 30m / Fallback 6h)"] --> NewsGate["ai_engine/news_gate.py (News, ATR Spike, Spread, Rollover)"]
    ML --> Worker["scripts/alert_forward_worker.py (ForwardPaperTracker)"]
    MTF --> Worker
    NewsGate --> Worker
    Risk["risk_engine/risk_limits.py (Lot floor 0.01, Max Lev 15x)"] --> Worker

    Worker --> Paper["data/journal/paper_sim.jsonl (So Forward Paper)"]
    Worker --> TG["scripts/telegram_notifier.py (Telegram Bot API)"]

    ML --> Server["dashboard_server.py (HTTP Server :8001)"]
    SR --> Server
    Paper --> Server
    Server --> UI["dashboard/index.html (Lightweight Charts + TradingView)"]

    UI --> Gate["risk_engine/execution_gate.py (Kill Switch + Daily Loss + 2 Losses Halt)"]
    NewsGate --> Gate
    Risk --> Gate
    Gate --> Bridge
```

### 1.2 Phân lớp module

| Tầng | File / Thư mục | Vai trò |
|---|---|---|
| **Cấu hình & Entrypoint** | `config.py`, `main.py` | Đọc biến môi trường (Kill Switch `GOLD_TRADING_ENABLED=0`, Telegram, MT5, Dashboard token), đăng ký công cụ `XAUUSD`. |
| **Thu thập dữ liệu** | `collector/gold_realtime_feed.py` | Lấy nến `M15` từ TradingView WebSocket (`TV_FX_IDC`, `TV_OANDA`), Binance (`LIVE_XAUUSD` 24/7), Yahoo (`LIVE_GC`), hoặc MT5 IPC (`MT5_AUTO`). Cache thread-safe `12s`. |
| **Cầu nối MT5** | `collector/mt5_bridge.py` | Đọc tick/nến từ MetaTrader 5 Windows, chuẩn hóa giờ server -> UTC, hỗ trợ đặt lệnh `MARKET` + lệnh chờ `LIMIT`/`STOP` và đồng bộ `BE`/`Trailing SL` qua `TRADE_ACTION_SLTP` (khóa Demo). |
| **Thư viện công thức** | `common/quant_formulas.py` | Single Source of Truth cho ATR, ADX, RSI, Volume Ratio, Daily Pivot, Gold Lot Sizing (`floor` xuống `0.01`), Gold PnL (USD), R-Multiple, và Metrics thống kê. |
| **Mô hình ML & Tín hiệu** | `ai_engine/ml_signal_strategy.py`, `ai_engine/short_term_forecast.py` | `GOLD_VOLATILITY_ML_V3` (dự báo biên độ nến tới, `OOS R² = 0.525`) kết hợp Dual Ridge 34 đặc trưng M15+H1+H4 (`GOLD_SIGNAL_ML_V1` cho kiểm định, `GOLD_SIGNAL_ML_LIVE_V1` cho vận hành 2026+). |
| **Chiến lược quy tắc & S/R** | `feature_engine/trend_pullback_strategy.py`, `feature_engine/support_resistance.py`, `feature_engine/hourly_volatility.py`, `feature_engine/candle_patterns.py` | Chiến lược `MTF_TREND_PULLBACK` và `H1_DONCHIAN_TRAIL` (causal `.to_numpy()`), bản đồ Hỗ trợ/Kháng cự chống lookahead kèm `apply_front_run_tp_with_sr` (kéo TP trước cản đối diện), thống kê biến động 24h (UTC+7). *(Lưu ý: `SR_REVERSAL` và `RANGE_SR_BOUNCE` đều fail kiểm định 2Y nên giữ chế độ Research, không bật Live).* |
| **Lọc tin & Quản trị rủi ro** | `ai_engine/news_gate.py`, `risk_engine/risk_limits.py`, `risk_engine/execution_gate.py` | Lọc tin đỏ USD Forex Factory (Fail-Closed + cache TTL 30p / stale-fallback 6h lưu tại `data/cache/ff_calendar_thisweek.json`), lọc ATR spike, tránh rollover `21:00–22:59 UTC`, giới hạn đòn bẩy 15x và chặn sau 2 lệnh thua liên tiếp/ngày (`GoldTradeJournal` ghi tại `data/journal/gold_trades.jsonl`). |
| **Backtest** | `backtest/gold_sr_backtest.py`, `backtest/gold_costs.py`, `scripts/run_gold_sr_backtest.py` | Chạy mô phỏng `entry_on_next_open=True`, không chồng lệnh, tính spread/slippage/commission vàng theo USD/oz, xuất kết quả ra `data/processed/gold/sr_backtest_summary.json`. |
| **Forward Worker & Telegram** | `scripts/alert_forward_worker.py`, `scripts/telegram_notifier.py` | Quét nến `M15` vừa đóng, chống spam trùng qua `signal_key`, quản lý lệnh ảo theo BE/Trailing/Timeout, ghi sổ `data/journal/paper_sim.jsonl`, và bắn cảnh báo Telegram. |
| **Giao diện & API** | `dashboard_server.py`, `dashboard/index.html` | HTTP server cổng `8001` cung cấp biểu đồ, bảng S/R, thống kê giờ biến động, bảng **Sổ Theo Dõi Forward Paper**, bản tin tiếng Việt và nút đặt lệnh Demo MT5 qua Gate. |

### 1.3 Quy ước múi giờ & dữ liệu
- **Nội bộ (DataFrame index & models)**: Toàn bộ timestamp là **UTC naive** (`tz_localize(None)`).
- **HistData CSV (`data/processed/gold/XAUUSD_M15_2024_2025.csv`)**: Nguồn gốc EST cố định (`UTC-5`, không DST) -> đã cộng `+5 giờ` về UTC (`volume = 0.0`).
- **TradingView / Binance**: Unix timestamp UTC chuẩn.
- **Hiển thị UI**: Quy đổi sang **giờ Việt Nam (`UTC+7`)** tại tầng trình bày (`dashboard/index.html`, `feature_engine/hourly_volatility.py`).

---

## 2. Yêu cầu & Cách cài đặt

### 2.1 Yêu cầu hệ thống
- **Python 3.12** (khuyến nghị `3.12.10` khớp với `Dockerfile` dùng `python:3.12-slim`).
- Kết nối Internet để tải nến TradingView WebSocket (`TV_FX_IDC`) và lịch tin Forex Factory.
- *(Tùy chọn)* Phần mềm **MetaTrader 5** trên Windows nếu muốn đọc tick/vào lệnh Demo MT5 qua IPC.
- *(Tùy chọn)* **Docker** nếu muốn build và deploy container lên VPS / Render Free.

### 2.2 Cài đặt trên Windows (PowerShell)

```powershell
# 1. Di chuyển vào thư mục dự án
cd d:\tradingview

# 2. Tạo môi trường ảo Python 3.12 và cài đặt thư viện
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2.3 Cài đặt trên Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.4 Cấu hình biến môi trường (`.env`)

Tạo file `.env` ở thư mục gốc `d:\tradingview\.env` (đã được `.gitignore` loại trừ khi push Git):

```env
# --- Cảnh báo Telegram (tạo bot qua @BotFather, lấy chat_id qua @userinfobot) ---
TELEGRAM_BOT_TOKEN=
TELEGRAM_CHAT_ID=

# --- Dashboard HTTP Server ---
DASHBOARD_HOST=127.0.0.1
DASHBOARD_PORT=8001
# Đặt chuỗi bí mật khi mở Dashboard ra Internet để bảo vệ mọi endpoint POST
DASHBOARD_API_TOKEN=

# --- Forward Worker nhúng (0 = tắt cho Render/cron ngoài, 1 = chạy nền chung) ---
GOLD_ENABLE_BACKGROUND_WORKER=0
GOLD_FORWARD_INTERVAL_SECONDS=60
GOLD_SYNC_MT5_TRAILING=0

# --- Kill Switch & Quản trị rủi ro ---
# 0 = CHỈ MÔ PHỎNG / FORWARD PAPER (mặc định an toàn), 1 = cho phép gửi lệnh Demo MT5
GOLD_TRADING_ENABLED=0
GOLD_DEFAULT_BALANCE_USD=5000.0
GOLD_RISK_PER_TRADE_PCT=0.01
GOLD_MAX_EFFECTIVE_LEVERAGE=15.0
GOLD_MAX_DAILY_CONSECUTIVE_LOSSES=2
GOLD_MAX_DAILY_LOSS_PCT=0.03
GOLD_MAX_SPREAD_USD=1.20
GOLD_BLOCK_ROLLOVER_UTC=1

# --- MetaTrader 5 Demo (tùy chọn trên Windows) ---
MT5_LOGIN=0
MT5_PASSWORD=
MT5_SERVER=OANDA_Global-Demo-1
MT5_TERMINAL_PATH=
MT5_SERVER_UTC_OFFSET_HOURS=auto
```

---

## 3. Cách chạy & Vận hành

### 3.1 Chạy 1 lệnh trên Windows (Dashboard + Worker Forward chạy chung)

Script [`scripts/start_forward_bot.ps1`](scripts/start_forward_bot.ps1) tự động nạp `.env` (nếu có), bật Dashboard ở `http://127.0.0.1:8001` và chạy Worker Forward mỗi `60s`:

```powershell
.\scripts\start_forward_bot.ps1 -Interval 60 -Balance 5000
```

Hoặc chạy trực tiếp bằng Python:

```powershell
.\.venv\Scripts\python.exe dashboard_server.py --with-worker --interval 60 --balance 5000
```

*(Thêm `-NoTelegram` hoặc `--no-telegram` nếu chỉ muốn ghi sổ `data/journal/paper_sim.jsonl` mà không gửi tin nhắn).*

### 3.2 Chạy tách riêng Dashboard và Worker (khuyên dùng cho VPS / Production)

```powershell
# Cửa sổ 1: Web Dashboard & HTTP API (http://127.0.0.1:8001)
.\.venv\Scripts\python.exe dashboard_server.py

# Cửa sổ 2: Worker Forward-test chạy vòng lặp độc lập
.\.venv\Scripts\python.exe scripts\alert_forward_worker.py --loop --interval 60 --balance 5000 --strategy ML_SIGNAL

# Hoặc chạy đúng 1 nhịp rồi thoát (phù hợp cron)
.\.venv\Scripts\python.exe scripts\alert_forward_worker.py --once --balance 5000
```

### 3.3 Chạy Kiểm định Backtest 2 năm & Unit Tests

```powershell
# Chạy toàn bộ unit tests (No-Lookahead, Gate, Lot Sizing, Calendar Cache, Forward Worker)
.\.venv\Scripts\python.exe -m pytest -v

# Chạy lại bộ kiểm định 2 năm XAUUSD (2024 IS / 2025 OOS) -> xuất data/processed/gold/sr_backtest_summary.json
.\.venv\Scripts\python.exe scripts\run_gold_sr_backtest.py
```

Kết quả tham chiếu hiện có trong `data/processed/gold/sr_backtest_summary.json` cho chiến lược khuyến nghị **`ml_signal_ridge_vol_5k`** (`balance = $5,000`, `47,319` nến `M15` giai đoạn `2024–2025`):
- **In-Sample (`2024`)**: `304` lệnh, Win Rate `50.99%`, Expectancy `+0.2385R` (`CI95 [0.0947, 0.3824]`), PF `1.601`, Net `+$3,345.56`, Max DD `6.43%`.
- **Out-of-Sample (`2025`)**: `241` lệnh, Win Rate `50.62%`, Expectancy `+0.2992R` (`CI95 [0.1267, 0.4717]`), PF `1.686`, Net `+$2,926.19`, Max DD `5.23%`.
- **Toàn bộ 2 năm (`2024–2025`)**: `545` lệnh, Win Rate `50.83%`, Expectancy `+0.2654R`, PF `1.638`, Net `+$6,271.75` (`+125.44%`), Max DD `6.43%`.

### 3.4 Nạp dữ liệu HistData mới (chỉ dùng cho Research/Backtest)

```powershell
.\.venv\Scripts\python.exe scripts\import_histdata_gold.py --path "duong_dan_thu_muc_csv" --timeframes 15m 1h 4h --out-dir data\processed\gold
```

### 3.5 Chạy bằng Docker / Deploy Cloud Free

```bash
docker build -t xauusd-quant .
docker run -d --restart=unless-stopped --name xauusd-web \
  -p 8001:8001 \
  -v $(pwd)/journal_data:/app/data/journal \
  -e DASHBOARD_API_TOKEN="thay_token_bi_mat" \
  -e TELEGRAM_BOT_TOKEN="thay_bot_token" \
  -e TELEGRAM_CHAT_ID="thay_chat_id" \
  xauusd-quant
```

Chi tiết deploy **Render Free + `cron-job.org`** hoặc **Oracle/GCP Always Free VPS** xem tại [`docs/DEPLOY_GUIDE.md`](docs/DEPLOY_GUIDE.md).

---

## 4. Các Endpoint API chính (`http://127.0.0.1:8001`)

| Method | Đường dẫn | Mô tả |
|---|---|---|
| `GET` | `/` | Giao diện XAUUSD Quant Terminal UI (`dashboard/index.html`) |
| `GET` | `/healthz` | Healthcheck trả `{"ok": true, "symbol": "XAUUSD"}` |
| `GET` | `/api/status` | Trạng thái Kill Switch (`trading_enabled`), MT5 server |
| `GET` | `/api/gold/chart` | Dữ liệu nến, S/R, ML forecast, News Gate, `forward_summary`, `strategy_order_plans` (tham số `tf`, `bars`, `balance`, `risk_pct`, `source`, `sr_mode`, `strategy`) |
| `GET` | `/api/gold/forward_summary` | Tổng hợp sổ Forward `data/journal/paper_sim.jsonl` theo `balance` |
| `GET` | `/api/gold/backtest_summary` | Đọc báo cáo `data/processed/gold/sr_backtest_summary.json` |
| `GET` | `/api/gold/journal` | Thống kê nhật ký lệnh Gate/MT5 `data/journal/gold_trades.jsonl` |
| `GET` | `/api/gold/mt5_tick` | Giá Bid/Ask/Spread trực tiếp từ MT5 (nếu đang mở) |
| `POST` | `/api/gold/alert_tick` | Kích hoạt 1 nhịp Forward-test & Telegram (cần `X-API-Token` / `Bearer` nếu bật `DASHBOARD_API_TOKEN`) |
| `POST` | `/api/gold/telegram` | Gửi bản tin phân tích sang Telegram |
| `POST` | `/api/gold/mt5_order` | Gửi lệnh `MARKET` hoặc chờ `LIMIT`/`STOP` vào Demo MT5 qua `GoldExecutionGate` (bị chặn nếu `GOLD_TRADING_ENABLED=0`) |
| `POST` | `/api/gold/mt5_sync_trailing` | Đồng bộ dời hòa vốn BE (`+1.0R`) & Trailing SL (`1.8*ATR_H1`) cho vị thế Demo MT5 đang mở |
| `POST` | `/api/gold/journal/close` | Ghi tay một kết quả đóng lệnh vào `gold_trades.jsonl` |

---

## 5. Tài liệu liên quan

- [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) — Ngữ cảnh kiến trúc, nguyên tắc bất biến và danh sách module active/removed.
- [`docs/FORMULA_LIBRARY.md`](docs/FORMULA_LIBRARY.md) — Tài liệu công thức toán học và quản trị rủi ro chuẩn.
- [`docs/DEPLOY_GUIDE.md`](docs/DEPLOY_GUIDE.md) — Hướng dẫn deploy chi tiết lên Render Free + `cron-job.org` và VPS Docker 24/7.
