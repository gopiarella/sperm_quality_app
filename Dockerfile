FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEVICE=cpu \
    DETECTION_MODEL_PATH=/models/detection_best.pt \
    MASKRCNN_MODEL_PATH=/models/maskrcnn_sperm_latest.pth \
    HNK_MODEL_PATH=/models/HNT_best.pt \
    UPLOAD_DIR=/data/uploads \
    OUTPUT_DIR=/data/outputs \
    YOLO_CONFIG_DIR=/data/ultralytics

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y ffmpeg libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app \
    && mkdir -p /models /data/uploads /data/outputs /data/ultralytics \
    && chown -R app:app /data /home/app

# CPU-only PyTorch keeps the image independent of host CUDA libraries.
RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./requirements.txt
RUN python -m pip install -r requirements.txt

COPY fastapi_app.py ./fastapi_app.py
COPY sperm_pipeline ./sperm_pipeline
COPY templates ./templates
COPY static ./static

USER app:app
EXPOSE 5002

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5002/healthz', timeout=5)" || exit 1

CMD ["uvicorn", "fastapi_app:app", "--host", "0.0.0.0", "--port", "5002", "--workers", "1"]
