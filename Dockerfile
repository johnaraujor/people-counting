FROM python:3.11-slim-bookworm

# CPU-only wheels by default. For an NVIDIA GPU, build with:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t people-counting:gpu .
# The CUDA wheels bundle their own CUDA runtime, so the base image stays the same -
# all the host needs is a recent driver and `--gpus all`.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

# libgl/libglib: OpenCV links against them.
# ffmpeg: re-encodes results to H.264 so browsers can play them back.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX}

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/

# Bake the pretrained weights in so the container needs no network at runtime.
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); YOLO('yolo11s.pt')"

EXPOSE 8000

# Default: the web app. For the CLI, override the command:
#   docker run --rm people-counting python src/track.py --source=data/crowd_street.mp4
CMD ["python", "-m", "uvicorn", "webapp:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
