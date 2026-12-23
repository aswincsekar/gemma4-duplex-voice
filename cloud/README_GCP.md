# GCP Cloud Run Serverless L4 Deployment Guide (`v10.0.0`)

Deploy your **Gemma 4 E4B `v10` Spoken-Dialogue LoRA + Maya2/Kokoro TTS + Declarative YAML Tools** on **GCP Cloud Run with NVIDIA L4 GPUs** — true **scale-to-zero** (₹0 idle cost) with up to **8 concurrent full-duplex WebSocket calls per L4 GPU**.

---

## 1. One-Command Deploy to GCP Cloud Run GPU

```bash
chmod +x cloud/deploy_gcp_cloudrun.sh

# Deploy with default cloud-safe voice assistant tools (scale-to-zero L4 in asia-southeast1)
./cloud/deploy_gcp_cloudrun.sh \
  --project trckx-dev-test \
  --region asia-southeast1 \
  --service gemma4-v10-voice \
  --tools-config configs/tools_default.yaml \
  --tts-backend maya2 \
  --min-instances 0 \
  --max-instances 4
```

### Faster Cold Starts with GCS FUSE Model Cache (Recommended for Production)
Mount a Cloud Storage bucket at `/models` so `google/gemma-4-E4B-it` downloads once and persists across cold starts:
```bash
gsutil mb -l asia-southeast1 gs://trckx-gemma4-models
./cloud/deploy_gcp_cloudrun.sh \
  --project trckx-dev-test \
  --region asia-southeast1 \
  --gcs-model-bucket trckx-gemma4-models
```

---

## 2. Declarative Tool Configurations (Zero Python Edits!)

Three ready-to-use YAML profiles live under `configs/`:
- **`configs/tools_default.yaml`** — Cloud-safe assistant (`world_fact`, `check_weather`, `latest_news`, `get_time`, `set_reminder`, `adjust_voice`, `compare_topics`, plus declarative REST `currency_rate`; local `run_bash` & workspace file tools explicitly blocked!).
- **`configs/tools_logistics.yaml`** — Freight dispatch profile (`find_loads`, `estimate_route`, `book_load`, plus custom `check_order_status` webhook with `${TMS_API_KEY}` auth & response field projection).
- **`configs/tools_instore_edge.yaml`** — Zero-TTS (`default_tts: false`) in-store screen/app-control profile (`search_catalog`, `check_store_inventory`, `navigate_screen`).

### Hot-Reload Tools Live Without Restarting the GPU Container
```bash
# Inspect active tools
curl https://<your-cloud-run-url>/v1/tools

# Switch profile live (0s GPU downtime!)
curl -X POST https://<your-cloud-run-url>/v1/reload-tools \
  -H 'Content-Type: application/json' \
  -d '{"config_path": "configs/tools_logistics.yaml"}'
```

### Use the Exact Same Tool Configs Locally on Your Mac Too
```bash
python live_gemma4_streaming_duplex.py --tools_config configs/tools_default.yaml
```

---

## 3. Run Locally (Zero-GPU Mock Mode) to Test the Web UI & WebSocket Protocol
```bash
VOICE_ENGINE_MOCK=1 uvicorn cloud.server:app --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080/ in your browser!
```
