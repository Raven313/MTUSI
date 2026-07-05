#!/usr/bin/env bash
set -euo pipefail

# macOS Gemma-only trainer with explicit Hugging Face auth check,
# explicit predownload, local model path usage, and verbose progress.
#
# Put this file into:
#   scripts/macos_train_gemma_only_fixed.sh
#
# Run:
#   chmod +x scripts/macos_train_gemma_only_fixed.sh
#   ./scripts/macos_train_gemma_only_fixed.sh --epochs 2 --max-length 2048 --grad-accum 8 --augment-copies 1
#
# Useful smoke test:
#   ./scripts/macos_train_gemma_only_fixed.sh --max-samples 8 --epochs 1 --max-length 512 --grad-accum 2 --run-suffix smoke

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EPOCHS="2"
MAX_LENGTH="2048"
GRAD_ACCUM="8"
AUGMENT_COPIES="1"
MAX_SAMPLES=""
RUN_SUFFIX=""
SKIP_SETUP="0"
SKIP_DOWNLOAD_FUNSD="0"
SKIP_PREPARE="0"
SKIP_MODEL_DOWNLOAD="0"
DISABLE_XET="1"
BASE_CONFIG="configs/macos_gemma_vlm.yaml"
MODEL_ID="google/gemma-3-4b-it"
LOCAL_MODEL_DIR="models/google-gemma-3-4b-it"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --epochs) EPOCHS="$2"; shift 2 ;;
    --max-length) MAX_LENGTH="$2"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
    --augment-copies) AUGMENT_COPIES="$2"; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
    --run-suffix) RUN_SUFFIX="$2"; shift 2 ;;
    --base-config) BASE_CONFIG="$2"; shift 2 ;;
    --model-id) MODEL_ID="$2"; shift 2 ;;
    --local-model-dir) LOCAL_MODEL_DIR="$2"; shift 2 ;;
    --skip-setup) SKIP_SETUP="1"; shift ;;
    --skip-download|--skip-download-funsd) SKIP_DOWNLOAD_FUNSD="1"; shift ;;
    --skip-prepare) SKIP_PREPARE="1"; shift ;;
    --skip-model-download) SKIP_MODEL_DOWNLOAD="1"; shift ;;
    --enable-xet) DISABLE_XET="0"; shift ;;
    --disable-xet) DISABLE_XET="1"; shift ;;
    -h|--help)
      cat <<'EOF'
Usage:
  ./scripts/macos_train_gemma_only_fixed.sh [options]

Options:
  --epochs N                 default: 2
  --max-length N             default: 2048
  --grad-accum N             default: 8
  --augment-copies N         default: 1
  --max-samples N            limit training rows
  --run-suffix NAME          suffix for run/export names
  --base-config PATH         default: configs/macos_gemma_vlm.yaml
  --model-id HF_ID           default: google/gemma-3-4b-it
  --local-model-dir PATH     default: models/google-gemma-3-4b-it
  --skip-setup               do not install requirements
  --skip-download            do not download FUNSD
  --skip-prepare             do not rebuild processed data / LLM dataset
  --skip-model-download      do not predownload Gemma
  --enable-xet               use HF Xet backend
  --disable-xet              disable HF Xet backend, default
EOF
      exit 0
      ;;
    *)
      echo "[ERROR] unknown argument: $1"
      exit 2
      ;;
  esac
done

mkdir -p runs/gemma_only_logs models
TS="$(date +%Y%m%d_%H%M%S)"
LOG="runs/gemma_only_logs/gemma_only_fixed_${TS}${RUN_SUFFIX:+_$RUN_SUFFIX}.log"
TMP_CONFIG="runs/gemma_only_logs/gemma_only_config_fixed_${TS}${RUN_SUFFIX:+_$RUN_SUFFIX}.yaml"

echo "[gemma-only] root=$ROOT_DIR"
echo "[gemma-only] log=$LOG"
echo "[gemma-only] base_config=$BASE_CONFIG"
echo "[gemma-only] model_id=$MODEL_ID"
echo "[gemma-only] local_model_dir=$LOCAL_MODEL_DIR"

export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false

if [[ "$DISABLE_XET" == "1" ]]; then
  export HF_HUB_DISABLE_XET=1
  unset HF_HUB_ENABLE_HF_TRANSFER || true
  echo "[gemma-only] HF_HUB_DISABLE_XET=1"
else
  export HF_XET_HIGH_PERFORMANCE=1
  echo "[gemma-only] HF_XET_HIGH_PERFORMANCE=1"
fi

run_step() {
  local name="$1"
  shift
  echo ""
  echo "================================================================================"
  echo "[STEP] $name"
  echo "[CMD]  $*"
  echo "================================================================================"
  local start
  start="$(date +%s)"
  set +e
  "$@" 2>&1 | tee -a "$LOG"
  local code="${PIPESTATUS[0]}"
  set -e
  local end
  end="$(date +%s)"
  echo "[EXIT] $code elapsed_sec=$((end-start))" | tee -a "$LOG"
  if [[ "$code" != "0" ]]; then
    echo "[ERROR] step failed: $name"
    exit "$code"
  fi
}

if [[ ! -d ".venv" ]]; then
  echo "[gemma-only] creating .venv with current python"
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [[ "$SKIP_SETUP" != "1" ]]; then
  run_step "upgrade pip without breaking torch setuptools pin" \
    python -m pip install --upgrade "pip" "wheel" "setuptools<82"

  run_step "install macOS requirements" \
    pip install -r requirements-macos.txt

  if [[ -f "requirements-llm.txt" ]]; then
    run_step "install LLM requirements" \
      pip install -r requirements-llm.txt
  fi
fi

echo ""
echo "================================================================================"
echo "[STEP] check Hugging Face auth"
echo "================================================================================"

if command -v hf >/dev/null 2>&1; then
  if hf auth whoami >/dev/null 2>&1; then
    echo "[hf] logged in as: $(hf auth whoami 2>/dev/null | head -n 1)"
  else
    echo "[ERROR] not logged in to Hugging Face."
    echo "Run: hf auth login --force"
    echo "Also open and accept the Gemma license: https://huggingface.co/${MODEL_ID}"
    exit 3
  fi
else
  echo "[ERROR] hf CLI not found. Try: pip install -U huggingface_hub"
  exit 3
fi

run_step "check Python Hugging Face token visibility" \
  python - <<'PY'
from huggingface_hub import HfApi
try:
    info = HfApi().whoami()
    print("[hf-python] token OK:", info.get("name") or info)
except Exception as exc:
    raise SystemExit(f"[hf-python] token is not visible to Python: {exc}")
PY

if [[ "$SKIP_MODEL_DOWNLOAD" != "1" ]]; then
  echo ""
  echo "================================================================================"
  echo "[STEP] predownload Gemma model"
  echo "================================================================================"
  echo "[info] This can be tens of GB and may look slow. Do not interrupt unless it errors."
  echo "[info] Target: $LOCAL_MODEL_DIR"

  mkdir -p "$LOCAL_MODEL_DIR"

  set +e
  hf download "$MODEL_ID" \
    --local-dir "$LOCAL_MODEL_DIR" \
    --local-dir-use-symlinks False \
    2>&1 | tee -a "$LOG"
  DL_CODE="${PIPESTATUS[0]}"
  set -e

  if [[ "$DL_CODE" != "0" ]]; then
    echo "[WARN] hf download failed with code $DL_CODE; trying Python snapshot_download fallback" | tee -a "$LOG"
    run_step "snapshot_download Gemma fallback" \
      python - "$MODEL_ID" "$LOCAL_MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
local_dir = sys.argv[2]
print(f"[snapshot_download] repo_id={repo_id} local_dir={local_dir}")
snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    local_dir_use_symlinks=False,
    resume_download=True,
)
print("[snapshot_download] OK")
PY
  fi

  echo "[gemma-only] model files in $LOCAL_MODEL_DIR:"
  find "$LOCAL_MODEL_DIR" -maxdepth 1 -type f | sed 's#^#  #'
fi

if [[ "$SKIP_DOWNLOAD_FUNSD" != "1" ]]; then
  run_step "download and unpack FUNSD" \
    python -m src.tools.download_datasets --output data/raw/FUNSD
fi

if [[ "$SKIP_PREPARE" != "1" ]]; then
  run_step "prepare FUNSD unified document JSON" \
    python -m src.preprocessing.prepare_funsd --input data/raw/FUNSD --output data/processed --val-ratio 0.15

  if [[ "$AUGMENT_COPIES" != "0" ]]; then
    run_step "augment train documents" \
      python -m src.preprocessing.augment_documents --input data/processed --copies "$AUGMENT_COPIES"
  fi

  run_step "build Gemma image+OCR instruction dataset" \
    python -m src.preprocessing.build_llm_dataset --input data/processed --output data/processed/llm_dataset.jsonl

  run_step "visualize dataset sanity check" \
    python -m src.tools.visualize_dataset --input data/processed --output runs/gemma_only_dataset_preview --limit 8
fi

run_step "write temporary Gemma config" \
  python - "$BASE_CONFIG" "$TMP_CONFIG" "$EPOCHS" "$MAX_LENGTH" "$GRAD_ACCUM" "$MAX_SAMPLES" "$RUN_SUFFIX" "$LOCAL_MODEL_DIR" <<'PY'
import sys
from pathlib import Path
import yaml

base_config, out_config, epochs, max_length, grad_accum, max_samples, run_suffix, local_model_dir = sys.argv[1:9]
cfg = yaml.safe_load(Path(base_config).read_text(encoding="utf-8"))

cfg["base_model"] = local_model_dir
cfg["processor_model"] = local_model_dir
cfg["num_train_epochs"] = float(epochs)
cfg["max_length"] = int(max_length)
cfg["gradient_accumulation_steps"] = int(grad_accum)

if max_samples.strip():
    cfg["max_samples"] = int(max_samples)

if run_suffix.strip():
    cfg["model_name"] = f'{cfg.get("model_name", "gemma_vlm")}_{run_suffix}'
    cfg["runs_dir"] = f'{cfg.get("runs_dir", "runs/gemma_vlm")}_{run_suffix}'
    cfg["exports_dir"] = f'{cfg.get("exports_dir", "exports/gemma_vlm")}_{run_suffix}'

cfg["device"] = "mps"
cfg["load_in_4bit"] = False
cfg["device_map"] = None
cfg["bf16"] = False
cfg["fp16"] = True
cfg["low_cpu_mem_usage"] = True

Path(out_config).parent.mkdir(parents=True, exist_ok=True)
Path(out_config).write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
print(f"[config] wrote {out_config}")
print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
PY

run_step "train ONLY Gemma VLM LoRA" \
  python -m src.training.train_gemma_vlm --config "$TMP_CONFIG"

echo ""
echo "[gemma-only] done"
echo "[gemma-only] log: $LOG"
echo "[gemma-only] config: $TMP_CONFIG"
