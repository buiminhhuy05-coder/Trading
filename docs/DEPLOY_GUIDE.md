# Hướng dẫn Chạy Liên Tục & Deploy Free XAUUSD Quant Terminal

Hệ thống gồm 2 chế độ vận hành cho `scripts/alert_forward_worker.py` (tự quét `TV_FX_IDC`, chống gửi trùng Telegram và ghi sổ Forward-test từng lệnh vào `data/journal/paper_sim.jsonl`).

---

## 1. Biến môi trường cần thiết

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | `""` | Token bot Telegram tạo từ `@BotFather` |
| `TELEGRAM_CHAT_ID` | `""` | Chat ID nhận thông báo (lấy qua `@userinfobot`) |
| `DASHBOARD_API_TOKEN` | `""` | **Bắt buộc đặt** khi mở ra Internet để khóa mọi API `POST` |
| `GOLD_TRADING_ENABLED` | `0` | Kill Switch MT5 (`0` = chỉ Forward Paper, `1` = cho phép Demo MT5) |
| `GOLD_DEFAULT_BALANCE_USD` | `1000.0` | Vốn mặc định (khuyến nghị truyền `5000` cho Forward Worker / UI) |

---

## 2. Chạy thử ngay trên máy Windows (Miễn phí 100%)

Mở 2 cửa sổ PowerShell trong `d:\tradingview`:

```powershell
# Khai báo biến Telegram trước khi chạy
$env:TELEGRAM_BOT_TOKEN = "123456:ABC-..."
$env:TELEGRAM_CHAT_ID = "987654321"

# Cửa sổ 1: Worker quét nến M15, ghi paper_sim.jsonl & bắn Telegram mỗi 60s
.\.venv\Scripts\python.exe scripts\alert_forward_worker.py --loop --interval 60 --balance 5000

# Cửa sổ 2 (tùy chọn): Mở Web UI tại http://127.0.0.1:8001
.\.venv\Scripts\python.exe dashboard_server.py
```

Muốn test chạy đúng 1 nhịp kiểm tra ngay lập tức (không đợi):

```powershell
.\.venv\Scripts\python.exe scripts\alert_forward_worker.py --once --balance 5000
```

---

## 3. Deploy Free kiểu A: Render Free + `cron-job.org` (Không cần thẻ VPS)

1. Push repo lên GitHub (gồm sẵn `render.yaml`, `Dockerfile`, `models/*.joblib`, `data/processed/gold/`).
2. Trên **Render**: chọn **New + -> Blueprint** (tự đọc [`render.yaml`](../render.yaml)) hoặc **New Web Service** -> Runtime **Docker** -> chọn plan **Free**.
   - Environment Variables trên Render:
     - `DASHBOARD_HOST=0.0.0.0`
     - `DASHBOARD_API_TOKEN=<chuoi_bi_mat_cua_ban>`
     - `TELEGRAM_BOT_TOKEN=<token_cua_ban>`
     - `TELEGRAM_CHAT_ID=<chat_id_cua_ban>`
   - Render tự truyền biến `$PORT` và kiểm tra `/healthz`.
3. Trên **`cron-job.org`** (miễn phí): tạo cron job gọi định kỳ mỗi **5–10 phút** (hoặc trong khung `14:00–01:00` giờ VN = `07:00–17:59 UTC`):
   - **URL**: `https://<ten-app-cua-ban>.onrender.com/api/gold/alert_tick`
   - **Method**: `POST`
   - **Headers**:
     - `X-API-Token: <chuoi_bi_mat_cua_ban>`
     - `Content-Type: application/json`
   - **Body**: `{"source": "TV_FX_IDC", "strategy": "ML_SIGNAL", "balance": 5000}`
4. Kiểm tra kết quả Forward lũy kế qua trình duyệt hoặc API:
   - `GET https://<ten-app-cua-ban>.onrender.com/api/gold/forward_summary?balance=5000`

*(Lưu ý với Render Free: ổ đĩa là tạm thời mỗi lần redeploy/restart container; nhờ rule `max_signal_age_minutes=35`, hệ thống chỉ báo tín hiệu vừa đóng trong 35 phút gần nhất nên không bị spam lại toàn bộ lịch sử cũ.)*

---

## 4. Deploy Free kiểu B: Oracle Cloud Always Free / Google Cloud `e2-micro` (Chạy 24/7 không ngủ)

Trên VPS Linux đã cài Docker:

```bash
docker build -t xauusd-quant .

# Chạy cả Dashboard + API trigger
docker run -d --restart=unless-stopped --name xauusd-web \
  -p 8001:8001 \
  -v $(pwd)/journal_data:/app/data/journal \
  -e DASHBOARD_API_TOKEN="thay_token_bi_mat" \
  -e TELEGRAM_BOT_TOKEN="thay_bot_token" \
  -e TELEGRAM_CHAT_ID="thay_chat_id" \
  xauusd-quant

# Và chạy Worker quét tự động 60s/lần (gắn chung volume lưu paper_sim.jsonl bền vững)
docker run -d --restart=unless-stopped --name xauusd-worker \
  -v $(pwd)/journal_data:/app/data/journal \
  -e TELEGRAM_BOT_TOKEN="thay_bot_token" \
  -e TELEGRAM_CHAT_ID="thay_chat_id" \
  xauusd-quant python scripts/alert_forward_worker.py --loop --interval 60 --balance 5000
```

---

## 5. Chạy 1 lệnh tại nhà trên Windows (Dashboard + Worker Forward chạy chung)

Thay vì mở 2 cửa sổ terminal riêng, dùng script PowerShell:

```powershell
.\scripts\start_forward_bot.ps1
```

Hoặc chạy trực tiếp:

```powershell
.\.venv\Scripts\python.exe dashboard_server.py --with-worker --interval 60 --balance 5000
```

> Đã có sẵn `.gitignore` loại trừ `.venv/`, `.env`, `*.log`, và `data/journal/*.jsonl` trước khi đẩy code lên GitHub / Render.
