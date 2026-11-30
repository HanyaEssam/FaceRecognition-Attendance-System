# Backend API image for Google Cloud Run.
#
# Build (from the repo root):   docker build -t attendance-api backend
# Run locally:                  docker run --rm -p 8080:8080 --env-file backend/.env attendance-api
#
# The camera worker is NOT part of this image: it reads RTSP cameras on the
# local network and runs on a PC at the gate (see deploy/README.md).

FROM python:3.13-slim-bookworm

# libgomp1: OpenMP runtime used by PaddlePaddle and PyTorch.
# libgl1, libglib2.0-0: required by OpenCV (the non-headless build, see step 2).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Cloud Run gives the container 2 vCPUs but it may "see" the host's
    # cores; cap the math libraries so they do not oversubscribe the CPU.
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    # PaddleX: models are baked into the image, skip the hoster check at startup.
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    HOME=/home/app

RUN useradd --create-home --home-dir /home/app --uid 10001 app
WORKDIR /app

# 1) CPU-only PyTorch first (ultralytics depends on it). The default PyPI
#    wheel bundles CUDA and would add several GB to the image.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.13.0 torchvision==0.28.0

# 2) Project dependencies.
COPY requirements.txt .
RUN pip install -r requirements.txt \
    # ultralytics and paddlex each pull a different OpenCV build; they share
    # the cv2 module and overwrite each other. Keep exactly one. It must be
    # the package named "opencv-contrib-python": PaddleX checks for that
    # distribution name at runtime and refuses to start OCR without it
    # (the -headless twin fails that check).
    && pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python \
    && pip install --no-deps opencv-contrib-python==4.10.0.84 \
    && python -c "import cv2; assert hasattr(cv2, 'FaceDetectorYN'); print('OpenCV', cv2.__version__)" \
    && python -c "from paddlex.utils.deps import is_extra_available as ok; assert ok('ocr') or ok('ocr-core'), 'PaddleX OCR dependencies missing'; print('PaddleX OCR deps OK')"

# The checks above ran as root with HOME=/home/app, so PaddleX may have
# created root-owned folders there; give the app user its home back.
RUN chown -R app:app /home/app

USER app

# 3) Download PaddleOCR's models at BUILD time, using the exact settings in
#    ocr_service.py, so containers do not download them on every cold start.
COPY --chown=app:app ocr_service.py text_utils.py ./
RUN python -c "import ocr_service"

# 4) Application code and model files (changes here do not redo steps 1-3).
COPY --chown=app:app . .

EXPOSE 8080

# One process per container: Cloud Run scales by adding instances.
# Each process loads all models (~1.5 GiB in this image), so extra workers
# would multiply memory.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 75"]
