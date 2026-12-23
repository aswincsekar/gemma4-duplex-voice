# GCP Cloud Run Serverless NVIDIA L4 GPU Container — Gemma 4 E4B v10 Full-Duplex Voice Agent
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/hf_cache \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PORT=8080 \
    MODEL_ID=google/gemma-4-E4B-it \
    ADAPTER_PATH=/app/artifacts/gemma4_v10_l4_peft \
    LORA_SCALE=1.1 \
    LOAD_IN_4BIT=1 \
    TTS_BACKEND=maya2 \
    TOOLS_CONFIG=/app/configs/tools_default.yaml

RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 ffmpeg espeak-ng curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY cloud/requirements_cloud.txt /app/cloud/requirements_cloud.txt
RUN pip install --no-cache-dir -r /app/cloud/requirements_cloud.txt \
    && pip install --no-cache-dir --upgrade --force-reinstall "brotli>=1.1.0" \
    && pip uninstall -y kernels brotlicffi || true

# Copy minimal runtime modules + declarative tool configs + trained v10 PEFT LoRA (133 MB)
COPY agents /app/agents
COPY cloud /app/cloud
COPY configs /app/configs
COPY data/__init__.py /app/data/__init__.py
COPY data/build_gemma4_dialogue_dataset.py /app/data/build_gemma4_dialogue_dataset.py
COPY dialogue_v9.py /app/dialogue_v9.py
COPY gemma4_versions.py /app/gemma4_versions.py
COPY voice_dsp_engine.py /app/voice_dsp_engine.py
COPY indic_maya2_tts.py /app/indic_maya2_tts.py
COPY indic_svara_tts.py /app/indic_svara_tts.py
COPY artifacts/gemma4_v10_l4_peft /app/artifacts/gemma4_v10_l4_peft

RUN mkdir -p /models/hf_cache

EXPOSE 8080

# Single worker per L4 container (shares 1 GPU model cleanly across --concurrency 8 WebSocket calls!)
CMD ["uvicorn", "cloud.server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--ws-ping-interval", "20", "--ws-ping-timeout", "30"]
