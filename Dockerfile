# Backend: FastAPI + ONNX Runtime models (CPU). Port 8000.
# Works from a fresh git clone: model weights missing locally are downloaded at build time.
FROM python:3.11-slim

# libgl1/libglib2.0-0 for OpenCV, libgomp1 for LightGBM + ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY nextgen.py .
COPY scripts ./scripts
COPY models ./models
RUN python scripts/fetch_models.py

# Cases, uploads, users and reports live here; mount a volume to keep them.
ENV MPLCONFIGDIR=/tmp/matplotlib
RUN mkdir -p storage && useradd -m -u 1000 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
    CMD curl -fs http://127.0.0.1:8000/api/health || exit 1
CMD ["python", "nextgen.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
