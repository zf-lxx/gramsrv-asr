# gramsrv ASR adapter — faster-whisper behind telesrv's /inference wire protocol
#
# Build : docker build -t gramsrv-asr .
# Run   : docker run -d --name asr -p 127.0.0.1:9000:9000 \
#             -e MODEL_SIZE=small -e DEVICE=cpu gramsrv-asr
# Then in gramsrv .env:
#             TELESRV_ASR_URL=http://127.0.0.1:9000
#
# Image variants (MODEL_SIZE ↔ disk/RAM on CPU, int8):
#   tiny    ~0.2 GB weights, ~1 GB RAM   — 实时性最好,准确率低
#   base    ~0.3 GB, ~1.2 GB RAM         — 速度/质量平衡的轻量选择
#   small   ~0.7 GB, ~2.0 GB RAM         — 推荐默认
#   medium  ~1.8 GB, ~4 GB RAM           — 更准,需要 4G 内存
#   large-v3-turbo ~1.6 GB, ~4-6 GB RAM  — 接近 large 准确率,速度接近 medium
#   large-v3 ~3 GB, ~8-10 GB RAM         — 最准,最慢
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_SIZE=small \
    DEVICE=cpu \
    COMPUTE_TYPE=int8 \
    CONCURRENCY=1 \
    EAGER_LOAD=1

# PyAV (bundled with faster-whisper) needs ffmpeg shared libs; git is handy for debugging.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 9000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
    CMD curl -fsS http://127.0.0.1:9000/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000", "--timeout-keep-alive", "30"]
