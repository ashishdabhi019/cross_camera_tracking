# NOT built or run in the environment that produced this repo - treat as a starting point.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 ffmpeg gcc g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir git+https://github.com/KaiyangZhou/deep-person-reid.git
COPY . .
# weights are not baked into the image: mount ./models or run scripts/download_models.py once
ENTRYPOINT ["python", "scripts/run_pipeline.py"]
