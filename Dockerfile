FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DASHBOARD_HOST=0.0.0.0 \
    DASHBOARD_PORT=8001

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py dashboard_server.py main.py ./
COPY ai_engine/ ./ai_engine/
COPY backtest/ ./backtest/
COPY collector/ ./collector/
COPY common/ ./common/
COPY dashboard/ ./dashboard/
COPY feature_engine/ ./feature_engine/
COPY risk_engine/ ./risk_engine/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY data/processed/gold/ ./data/processed/gold/

RUN mkdir -p /app/data/journal

EXPOSE 8001

# Mặc định chạy HTTP Server + Endpoint /api/gold/alert_tick (cho Render Free / cron-job.org).
# Trên VPS Always Free (Oracle/GCP), có thể đổi sang worker chạy liên tục:
#   python scripts/alert_forward_worker.py --loop --interval 60
CMD ["python", "dashboard_server.py"]
