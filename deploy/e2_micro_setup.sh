#!/usr/bin/env bash
# Script cài đặt bên trong VM Google Compute Engine e2-micro (Debian/Ubuntu) — 1 GB RAM
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/xauusd-quant}"

echo "=== 1/4: Tạo swap 2GB (bảo vệ build Docker trên e2-micro 1GB RAM) ==="
if ! swapon --show | grep -q '/swapfile'; then
  sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  if ! grep -q '/swapfile' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  fi
fi

echo "=== 2/4: Cài Docker & Docker Compose plugin nếu chưa có ==="
if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl gnupg
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
fi

cd "$APP_DIR"
mkdir -p data/journal data/cache

if [ ! -f .env ]; then
  cp .env.example .env
  echo "[LƯU Ý] Đã tạo .env từ .env.example — hãy điền TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID và DASHBOARD_API_TOKEN rồi chạy lại script hoặc docker compose up -d --build."
  exit 0
fi

echo "=== 3/4: Build & chạy container XAUUSD Quant + Worker 60s ==="
sudo docker compose up -d --build

echo "=== 4/4: Kiểm tra trạng thái container & healthz ==="
sudo docker compose ps
sleep 3
curl -fsS http://127.0.0.1:8001/healthz && echo ""
echo "Hoàn tất! Sổ Forward được lưu bền vững tại $APP_DIR/data/journal/paper_sim.jsonl"
