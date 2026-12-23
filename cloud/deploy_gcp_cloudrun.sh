#!/usr/bin/env bash
# One-command deploy of Gemma 4 E4B v10 Voice Agent to GCP Cloud Run Serverless NVIDIA L4 GPU!
#
# Usage:
#   ./cloud/deploy_gcp_cloudrun.sh \
#     --project trckx-dev-test \
#     --region asia-southeast1 \
#     --service gemma4-v10-voice \
#     --tools-config configs/tools_default.yaml \
#     --tts-backend maya2 \
#     --min-instances 0 \
#     --max-instances 4
#
# Optional: pass --gcs-model-bucket my-models-bucket to mount GCS FUSE at /models for fast cold starts!

set -euo pipefail

PROJECT="${GCP_PROJECT:-trckx-dev-test}"
REGION="${GCP_REGION:-asia-southeast1}"
SERVICE="${SERVICE_NAME:-gemma4-v10-voice}"
REPO="${AR_REPO:-voice-agents}"
TOOLS_CONFIG="configs/tools_default.yaml"
TTS_BACKEND="maya2"
MIN_INSTANCES="0"
MAX_INSTANCES="4"
CONCURRENCY="8"
GCS_BUCKET=""
ALLOW_UNAUTH="true"
ESCALATION_MODEL="${ESCALATION_MODEL:-gemini-3.5-flash-lite}"
ESCALATION_WEBHOOK_URL="${ESCALATION_WEBHOOK_URL:-}"
GEMINI_API_KEY_VAL="${GEMINI_API_KEY:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --service) SERVICE="$2"; shift 2 ;;
    --tools-config) TOOLS_CONFIG="$2"; shift 2 ;;
    --tts-backend) TTS_BACKEND="$2"; shift 2 ;;
    --min-instances) MIN_INSTANCES="$2"; shift 2 ;;
    --max-instances) MAX_INSTANCES="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --gcs-model-bucket) GCS_BUCKET="$2"; shift 2 ;;
    --escalation-model) ESCALATION_MODEL="$2"; shift 2 ;;
    --escalation-webhook) ESCALATION_WEBHOOK_URL="$2"; shift 2 ;;
    --gemini-api-key) GEMINI_API_KEY_VAL="$2"; shift 2 ;;
    --private) ALLOW_UNAUTH="false"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${SERVICE}:v10"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=== Deploying Gemma 4 E4B v10 to GCP Cloud Run Serverless L4 ==="
echo "  Project:       ${PROJECT}"
echo "  Region:        ${REGION}"
echo "  Service:       ${SERVICE}"
echo "  Image:         ${IMAGE}"
echo "  Tools Config:  ${TOOLS_CONFIG}"
echo "  TTS Backend:   ${TTS_BACKEND}"
echo "  Scaling:       min=${MIN_INSTANCES} (scale-to-zero!) .. max=${MAX_INSTANCES} | concurrency=${CONCURRENCY}/L4"
echo ""

# 1. Ensure Artifact Registry repo exists
gcloud artifacts repositories describe "${REPO}" \
  --project="${PROJECT}" --location="${REGION}" >/dev/null 2>&1 || \
gcloud artifacts repositories create "${REPO}" \
  --project="${PROJECT}" --location="${REGION}" --repository-format=docker

# 2. Stage a minimal ~135 MB build context (excludes GBs of local checkpoints/caches!)
BUILD_CTX="$(mktemp -d)"
trap 'rm -rf "${BUILD_CTX}"' EXIT
mkdir -p "${BUILD_CTX}/data" "${BUILD_CTX}/artifacts"
cp -R "${ROOT_DIR}/agents" "${BUILD_CTX}/agents"
cp -R "${ROOT_DIR}/cloud" "${BUILD_CTX}/cloud"
cp -R "${ROOT_DIR}/configs" "${BUILD_CTX}/configs"
cp "${ROOT_DIR}/data/__init__.py" "${ROOT_DIR}/data/build_gemma4_dialogue_dataset.py" "${BUILD_CTX}/data/"
cp "${ROOT_DIR}/dialogue_v9.py" "${ROOT_DIR}/gemma4_versions.py" "${ROOT_DIR}/voice_dsp_engine.py" \
   "${ROOT_DIR}/indic_maya2_tts.py" "${ROOT_DIR}/indic_svara_tts.py" "${BUILD_CTX}/"
if [[ -d "${ROOT_DIR}/artifacts/gemma4_v10_l4_peft" ]]; then
  cp -R "${ROOT_DIR}/artifacts/gemma4_v10_l4_peft" "${BUILD_CTX}/artifacts/gemma4_v10_l4_peft"
fi
find "${BUILD_CTX}" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# 3. Build & push container image using Cloud Build (no local Docker required!)
gcloud builds submit "${BUILD_CTX}" \
  --project="${PROJECT}" \
  --config="${BUILD_CTX}/cloud/cloudbuild.yaml" \
  --substitutions="_IMAGE=${IMAGE}"

ENV_VARS="TOOLS_CONFIG=/app/${TOOLS_CONFIG},TTS_BACKEND=${TTS_BACKEND},LOAD_IN_4BIT=1,LORA_SCALE=1.1,ESCALATION_MODEL=${ESCALATION_MODEL}"
if [[ -n "${GEMINI_API_KEY_VAL}" ]]; then
  ENV_VARS="${ENV_VARS},GEMINI_API_KEY=${GEMINI_API_KEY_VAL}"
fi
if [[ -n "${ESCALATION_WEBHOOK_URL}" ]]; then
  ENV_VARS="${ENV_VARS},ESCALATION_WEBHOOK_URL=${ESCALATION_WEBHOOK_URL}"
fi

# 3. Deploy to Cloud Run with Serverless NVIDIA L4 GPU!
DEPLOY_ARGS=(
  gcloud run deploy "${SERVICE}"
  --project="${PROJECT}"
  --region="${REGION}"
  --image="${IMAGE}"
  --gpu=1
  --gpu-type=nvidia-l4
  --no-gpu-zonal-redundancy
  --no-cpu-throttling
  --cpu=8
  --memory=32Gi
  --min-instances="${MIN_INSTANCES}"
  --max-instances="${MAX_INSTANCES}"
  --concurrency="${CONCURRENCY}"
  --timeout=3600
  --port=8080
  --set-env-vars="${ENV_VARS}"
)

if [[ -n "${GCS_BUCKET}" ]]; then
  DEPLOY_ARGS+=(
    --add-volume="name=models,type=cloud-storage,bucket=${GCS_BUCKET}"
    --add-volume-mount="volume=models,mount-path=/models"
  )
fi

if [[ "${ALLOW_UNAUTH}" == "true" ]]; then
  DEPLOY_ARGS+=(--allow-unauthenticated)
else
  DEPLOY_ARGS+=(--no-allow-unauthenticated)
fi

"${DEPLOY_ARGS[@]}"

URL="$(gcloud run services describe "${SERVICE}" --project="${PROJECT}" --region="${REGION}" --format='value(status.url)')"
echo ""
echo "=== Deployed Successfully ==="
echo "  Web Mic UI:   ${URL}/"
echo "  WebSocket:    ${URL/https:/wss:}/ws/voice"
echo "  Tools API:    ${URL}/v1/tools"
echo "  Hot-Reload:   curl -X POST ${URL}/v1/reload-tools -H 'Content-Type: application/json' -d '{\"config_path\":\"configs/tools_logistics.yaml\"}'"
