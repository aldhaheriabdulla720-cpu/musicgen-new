# --- Base image: RunPod serverless GPU base (CUDA 12) ---
# See: https://github.com/runpod/containers/tree/main/official-templates/base
FROM runpod/base:0.6.2-cuda12.1.0

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends     ffmpeg     git     libsndfile1     && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip  && python3 -m pip install --no-cache-dir -r /tmp/requirements.txt

# App
WORKDIR /app
COPY . /app

# Expose the handler (RunPod will call runpod.serverless.start in handler.py)
ENV PYTHONUNBUFFERED=1
CMD [ "python3", "handler.py" ]
