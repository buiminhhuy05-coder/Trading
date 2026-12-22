# PROJECT CONTEXT — XAUUSD Quant Terminal & Research System

> Tài liệu ngữ cảnh kỹ thuật trung tâm (Single Source of Truth) định nghĩa kiến trúc, nguyên tắc bất biến, phạm vi active vs frozen và quy trình vận hành cho dự án `d:\tradingview`.

---

## 1. Mục tiêu & Nguyên tắc vận hành

Hệ thống tập trung vào **Vàng Spot (`XAUUSD`) khung nội ngày (`M15` / `H1` / `H4`)** với triết lý:
1. **No-Lookahead / Causal tuyệt đối**: Mọi chỉ báo, vùng cản S/R, tín hiệu nến và mô hình ML tại thời điểm $t$ chỉ được phép sử dụng nến đã đóng $\le t$. Trong chế độ Live, cây nến đang chạy chưa đóng (`iloc[-1]`) bị loại bỏ trước khi phát tín hiệu/dự báo.
2. **Prove Edge Before Live (Kiểm định trước khi giao dịch)**: Không một chiến lược nào được dùng đặt lệnh nếu chưa chạy backtest ngoài mẫu (OOS) tối thiểu 2 năm (`2024` In-Sample -> `2025` Out-of-Sample) với chi phí Vàng thực tế (`GoldCosts`), không chồng lệnh, và đạt kỳ vọng dương sau phí.
3. **Fail-Closed Execution Gate**: Mọi lệnh gửi sang MetaTrader 5 **bắt buộc** đi qua một cổng kiểm duyệt duy nhất (`risk_engine/execution_gate.py`):
   - Kill Switch (`config.GOLD_TRADING_ENABLED`, mặc định `0` = TẮT)
   - News & Volatility Gate (khóa nếu mất kết nối lịch tin Forex Factory, vướng tin đỏ USD, hoặc ATR/nến giật sốc)
   - Rollover & Spread Guard (tránh giờ giãn spread `21:00–23:00 UTC` và spread > `GOLD_MAX_SPREAD_USD`)
   - Kỷ luật ngày: Dừng ngay khi đạt giới hạn lỗ ngày hoặc **2 lệnh thua liên tiếp trong ngày** (`GOLD_MAX_DAILY_CONSECUTIVE_LOSSES = 2`)
   - Position Sizing nghiêm ngặt: Lot **luôn làm tròn xuống (`floor`)**, từ chối lệnh (`approved=False`) nếu ngay cả `min_lot = 0.01` vẫn vượt trần rủi ro hoặc trần đòn bẩy 15x.
4. **Single Source of Truth cho công thức**: Mọi công thức định lượng (ATR, RSI, Volume Ratio, Daily Pivot, Gold Lot Sizing, Gold PnL, R-Multiple, Strategy Metrics) nằm tập trung tại `common/quant_formulas.py` và được mô tả tại `docs/FORMULA_LIBRARY.md`.

---

## 2. Phân loại Module (Active Core vs Tham khảo vs Frozen)

### A. Active Core (Dùng vận hành & phát triển chính)
| Module | Vai trò |
|---|---|
| `common/quant_formulas.py` | Thư viện công thức toán/quant chuẩn hóa (Single Source of Truth) |
| `ai_engine/ml_signal_strategy.py` | **Chiến lược Máy học Thuần túy (`ML_SIGNAL` — `GOLD_SIGNAL_ML_V1` kiểm định 2024->2025 & `GOLD_SIGNAL_ML_LIVE_V1` vận hành 2026+)**: Dual Ridge 34 đặc trưng M15+H1+H4 nhân quả `.to_numpy()`, trần `SL <= 2.0*ATR_H1`, dời hòa vốn `+1.0R` & Trailing `1.8*ATR_H1` từ `+1.2R`, kết hợp `GOLD_VOLATILITY_ML_V3` |
| `feature_engine/trend_pullback_strategy.py` | **Chiến lược quy tắc + ML Vol đã PASS 2 năm**: `MTF_TREND_PULLBACK` (M15+H1+H4 `.to_numpy()` nhân quả) & `H1_DONCHIAN_TRAIL` |
| `feature_engine/support_resistance.py` | Bản đồ Hỗ trợ / Kháng cự chống lookahead (Intraday & Swing, xử lý Sunday stub) |
| `feature_engine/candle_patterns.py` | Mẫu nến đảo chiều tại vùng cản (chỉ giữ để đối chứng; backtest 2Y âm -> KHÔNG dùng đặt lệnh chính) |
| `feature_engine/hourly_volatility.py` | Thống kê biên độ biến động 24 giờ (UTC+7) trên 2 năm dữ liệu |
| `risk_engine/risk_limits.py` | Tính Lot Vàng (`floor` xuống 0.01), kế hoạch Entry/SL/TP và kiểm tra vượt trần |
| `risk_engine/execution_gate.py` | Cổng kiểm duyệt duy nhất trước khi vào lệnh MT5 + Nhật ký giao dịch JSONL (`GoldTradeJournal`) |
| `ai_engine/news_gate.py` | Lọc lịch tin đỏ USD (Forex Factory, fail-closed) + Volatility Spike Guard + Spread/Rollover Guard |
| `collector/gold_realtime_feed.py` | Feed XAUUSD Realtime đa nguồn (`TV_FX_IDC`, `TV_OANDA`, `LIVE_247`, `LIVE_GC`) có lock thread-safe |
| `collector/mt5_bridge.py` | Cầu nối MT5 IPC Windows (chuẩn hóa giờ server -> UTC, SL/TP đúng chuẩn Bid/Ask, khóa Demo) |
| `backtest/gold_costs.py` | Mô hình chi phí Vàng theo USD/oz tuyệt đối (Spread + Slippage + Commission + Swap) |
| `backtest/gold_sr_backtest.py` | Engine backtest 2 năm đa chiến lược (IS 2024 / OOS 2025, vào giá mở nến kế tiếp, không chồng lệnh) |
| `dashboard_server.py` & `dashboard/index.html` | Quant Terminal UI & HTTP API (`/healthz`, `/api/gold/chart`, `/api/gold/alert_tick`, `/api/gold/forward_summary`, `/api/gold/mt5_order`) |
| `scripts/alert_forward_worker.py` | Worker tự quét `TV_FX_IDC`, chống spam trùng Telegram, ghi sổ Forward Paper vào `data/journal/paper_sim.jsonl` |
| `scripts/telegram_notifier.py` | Tạo bản tin Quant Briefing tiếng Việt khớp TP/Reward & gửi Telegram |
| `Dockerfile` & `docs/DEPLOY_GUIDE.md` | Đóng gói chạy độc lập (Windows / VPS Always Free / Render Free + `cron-job.org`) |

### B. Tham khảo phụ (Advisory — Không dùng làm điều kiện vào lệnh trực tiếp)
| Module | Ghi chú quan trọng |
|---|---|
| `ai_engine/short_term_forecast.py` | **Tích hợp chủ động Volatility ML (`GOLD_VOLATILITY_ML_V3`, OOS `R² = 0.525`)** vào cả `ML_SIGNAL` và `MTF_TREND_PULLBACK` (lọc nến choppy `< 0.80 ATR` & thích ứng sàn SL `max(1.5*ATR_H1, 2.5*ML_Range)`). Dự báo hướng riêng rẽ chỉ nằm trong `ai_engine/ml_signal_strategy.py` (Triple-Barrier Ridge 34F, purged 2024 -> 2025). |

### C. Đã gỡ bỏ hoàn toàn khỏi nhánh vận hành
- Đã gỡ bỏ toàn bộ nhánh ETH/Crypto, DB-observe cũ, Risk V1, và backtest V1 (`final_rules.py`, `alpha_trend_strategy.py`, `realtime_signal_engine.py`, `realtime_service.py`, `paper_execution.py`, `position_state.py`, `action_utils.py`, `realtime_repository.py`, `market_data_repository.py`, `monitoring_repository.py`, `repository.py`, `economic_gate.py`, `edge_engine.py`, `fees_and_slippage.py`, `data_validator.py`, `leakage_detector.py`, `models.py`, `performance_analyzer.py`, `position_manager.py`, `trade_simulator.py`, `exit_levels.py`, `market_data_service.py`, `data_gap_recovery.py`, `risk_service.py`, `llm_analyst.py`, `multi_condition_alerts.py`).
- Đã dọn dữ liệu raw M1/M5 trung gian (`data/raw/gold/`, `XAUUSD_M5_2024_2025.csv`), thư mục `database/` (`connection.py`, các migration `000–010`), `scripts/create_gold_instrument.py`, `psycopg2-binary`, và lựa chọn `SR_REVERSAL` (`FAIL 2Y`) khỏi UI Live. Hệ thống chạy độc lập hoàn toàn không cần PostgreSQL.

---

## 3. Quy ước Dữ liệu & Múi giờ (Data & Timezone Contracts)

1. **Chuẩn lưu trữ nội bộ**: Mọi `DatetimeIndex` của DataFrame OHLCV đều là **UTC naive** (`tz_localize(None)` sau khi đã quy đổi về UTC).
2. **Quy đổi đầu vào**:
   - **HistData CSV (`XAUUSD_M15_2024_2025.csv`)**: Ghi theo EST cố định (`UTC-5`, không DST) -> cộng đúng `+5 giờ` để ra UTC. Lưu ý: toàn bộ 47,319 dòng có `volume = 0.0`.
   - **TradingView WebSocket (`FX_IDC`, `OANDA`) & Binance Futures**: Unix timestamp UTC chuẩn -> `pd.to_datetime(ts, unit=..., utc=True).tz_localize(None)`.
   - **MetaTrader 5 (`mt5.copy_rates_from_pos`)**: Trả về **giờ server sàn** (thường `UTC+2` mùa đông / `UTC+3` mùa hè) -> bắt buộc trừ offset (`MT5_SERVER_UTC_OFFSET_HOURS` hoặc tự dò từ `tick.time - time.time()`).
3. **Hiển thị UI & Thống kê giờ Việt Nam**: Cộng `+7 giờ` (`UTC+7`) tại tầng trình bày (`index.html`, `hourly_volatility.py`).
4. **Xử lý cuối tuần (Sunday Stub)**: Vàng mở cửa Chủ Nhật 22:00/23:00 UTC (chỉ 1–2h). Khi tính `PDH/PDL/Daily Pivot` hoặc phiên Á/Âu ngày Thứ Hai, **bắt buộc bỏ qua ngày stub có ít nến** để lấy đúng phiên giao dịch đầy đủ gần nhất (Thứ Sáu).

---

## 4. Biến môi trường & Bảo mật

Đọc từ `config.py` (không hardcode mật khẩu thật vào git):
- `DASHBOARD_HOST` (mặc định `127.0.0.1`), `DASHBOARD_PORT` (mặc định `8001`), `DASHBOARD_API_TOKEN` (tùy chọn, bật Bearer/Header auth cho các endpoint `POST`).
- `GOLD_TRADING_ENABLED` (mặc định `0` = TẮT; bật `1` để cho phép đặt lệnh MT5 Demo), `GOLD_DEFAULT_BALANCE_USD`, `GOLD_RISK_PER_TRADE_PCT` (`0.01`), `GOLD_MAX_EFFECTIVE_LEVERAGE` (`15.0`), `GOLD_MAX_DAILY_CONSECUTIVE_LOSSES` (`2`), `GOLD_MAX_DAILY_LOSS_PCT` (`0.03`), `GOLD_MAX_SPREAD_USD` (`1.20`), `GOLD_BLOCK_ROLLOVER_UTC` (`1`).
- `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `MT5_TERMINAL_PATH`, `MT5_SERVER_UTC_OFFSET_HOURS` (`auto` hoặc số nguyên).
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.

---

## 5. Lệnh kiểm định chuẩn (Commands)

```powershell
# Chạy toàn bộ unit test (Windows PowerShell)
.\.venv\Scripts\python.exe -m pytest -v

# Chạy backtest kiểm định 2 năm XAUUSD (2024 IS / 2025 OOS)
.\.venv\Scripts\python.exe scripts\run_gold_sr_backtest.py

# Khởi động XAUUSD Quant Terminal (mặc định http://127.0.0.1:8001)
.\.venv\Scripts\python.exe dashboard_server.py
```
