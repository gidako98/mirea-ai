FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AIE_SERVICE_HOST=0.0.0.0 \
    AIE_SERVICE_PORT=8000

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python -m src.data --config configs/config.json --force \
    && python -m src.train --config configs/config.json \
    && python -m src.eda --config configs/config.json \
    && python -m src.visualize_results --config configs/config.json

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "src.service", "--config", "configs/config.json"]
