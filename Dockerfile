FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp YOLO_CONFIG_DIR=/tmp/ultralytics OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-docker.txt requirements_snapshot.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu' 'torchvision==0.29.2+cpu' \
    && pip install --no-cache-dir -c requirements_snapshot.txt -r requirements-docker.txt \
    && pip check \
    && python -c "import cv2, torch, torchvision, faiss, importlib.metadata as m; assert torch.version.cuda is None and torch.__version__.endswith('+cpu'); assert not any(d.metadata['Name'].lower().startswith('nvidia-') and d.metadata['Name'].lower() != 'nvidia-ml-py' for d in m.distributions())"
COPY . .
RUN groupadd -g 10001 videoagent && useradd -M -u 10001 -g videoagent videoagent
USER videoagent
CMD ["python","-u","-m","uvicorn","api.main:app","--host","0.0.0.0","--port","8000","--workers","1"]
