#!/usr/bin/env bash
set -euo pipefail

# Train ONLY Gemma VLM LoRA on macOS / Apple Silicon.
# It can also download/prepare FUNSD and build the image+OCR -> JSON dataset if needed.

cd "$(dirname "$0")/.."

CONFIG="configs/macos_gemma_vlm.yaml"
SKIP_SETUP=0
SKIP_DOWNLOAD=0
SKIP_PREPARE=0
FORCE_PREPARE=0
DRY_RUN=0
AUGMENT_COPIES=1
EPOCHS=""
MAX_SAMPLES=""
MAX_STEPS=""
MAX_LENGTH=""
GRAD_ACCUM=""
LR=""
RUN_SUFFIX=""
PYTHON_BIN="python"

usage() {
  cat <<'HELP'
Usage:
  ./scripts/macos_train_gemma_only.sh [options]

Options:
  --config PATH             Base config file. Default: configs/macos_gemma_vlm.yaml
  --skip-setup              Do not create venv / install requirements.
  --skip-download           Do not download FUNSD.
  --skip-prepare            Do not rebuild processed data / LLM dataset.
  --force-prepare           Delete data/processed before preparing.
  --augment-copies N        Train-set image augmentation copies before building LLM dataset. Default: 1
  --epochs N                Override num_train_epochs in config.
  --max-samples N           Override max_samples in config for quick tests.
  --max-steps N             Override max_steps in config. -1 means epochs-based training.
  --max-length N            Override max_length in config.
  --grad-accum N            Override gradient_accumulation_steps in config.
  --lr VALUE                Override learning_rate in config.
  --run-suffix TEXT         Append suffix to model_name for this run.
  --dry-run                 Validate data/config and exit before training.
  -h, --help                Show this help.

Recommended first run:
  ./scripts/macos_train_gemma_only.sh --max-samples 16 --epochs 1 --dry-run
  ./scripts/macos_train_gemma_only.sh --max-samples 32 --epochs 1

Real run:
  ./scripts/macos_train_gemma_only.sh --epochs 2 --max-length 2048 --grad-accum 8
HELP
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="$2"; shift 2 ;;
    --skip-setup) SKIP_SETUP=1; shift ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-prepare) SKIP_PREPARE=1; shift ;;
    --force-prepare) FORCE_PREPARE=1; shift ;;
    --augment-copies) AUGMENT_COPIES="$2"; shift 2 ;;
    --epochs) EPOCHS="$2"; shift 2 ;;
    --max-samples) MAX_SAMPLES="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --max-length) MAX_LENGTH="$2"; shift 2 ;;
    --grad-accum) GRAD_ACCUM="$2"; shift 2 ;;
    --lr) LR="$2"; shift 2 ;;
    --run-suffix) RUN_SUFFIX="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p runs/gemma_only_logs
LOG_FILE="runs/gemma_only_logs/gemma_only_$(date +%Y%m%d_%H%M%S).log"
TMP_CONFIG="runs/gemma_only_logs/gemma_only_config_$(date +%Y%m%d_%H%M%S).yaml"

run_step() {
  local title="$1"; shift
  echo "" | tee -a "$LOG_FILE"
  echo "================================================================================" | tee -a "$LOG_FILE"
  echo "[STEP] $title" | tee -a "$LOG_FILE"
  echo "[CMD]  $*" | tee -a "$LOG_FILE"
  echo "================================================================================" | tee -a "$LOG_FILE"
  local start
  start=$(date +%s)
  "$@" 2>&1 | tee -a "$LOG_FILE"
  local code=${PIPESTATUS[0]}
  local end
  end=$(date +%s)
  echo "[EXIT] $code elapsed_sec=$((end-start))" | tee -a "$LOG_FILE"
  if [[ $code -ne 0 ]]; then
    echo "[FAIL] $title failed. Full log: $LOG_FILE" >&2
    exit "$code"
  fi
}

echo "[gemma-only] root=$(pwd)" | tee -a "$LOG_FILE"
echo "[gemma-only] log=$LOG_FILE" | tee -a "$LOG_FILE"
echo "[gemma-only] base_config=$CONFIG" | tee -a "$LOG_FILE"

if [[ ! -f "$CONFIG" ]]; then
  echo "Config not found: $CONFIG" >&2
  exit 2
fi

if [[ $SKIP_SETUP -eq 0 ]]; then
  if [[ ! -d .venv ]]; then
    run_step "create Python venv" python3 -m venv .venv
  fi
  # shellcheck source=/dev/null
  source .venv/bin/activate
  run_step "upgrade pip" python -m pip install --upgrade pip setuptools wheel
  run_step "install macOS requirements" pip install -r requirements-macos.txt
else
  # shellcheck source=/dev/null
  source .venv/bin/activate
fi

PYTHON_BIN="$(command -v python)"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_ENABLE_HF_TRANSFER=1

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "[WARN] huggingface-cli not found. It should be installed by requirements-macos.txt." | tee -a "$LOG_FILE"
else
  if ! huggingface-cli whoami >/dev/null 2>&1; then
    echo "[WARN] You are not logged in to Hugging Face." | tee -a "$LOG_FILE"
    echo "[WARN] Run: huggingface-cli login" | tee -a "$LOG_FILE"
    echo "[WARN] Also accept the Gemma license on the model page before training." | tee -a "$LOG_FILE"
  fi
fi

if [[ $SKIP_DOWNLOAD -eq 0 ]]; then
  run_step "download and unpack FUNSD" "$PYTHON_BIN" -m src.tools.download_datasets --output data/raw/FUNSD
fi

if [[ $FORCE_PREPARE -eq 1 ]]; then
  echo "[cleanup] removing data/processed" | tee -a "$LOG_FILE"
  rm -rf data/processed
fi

if [[ $SKIP_PREPARE -eq 0 ]]; then
  run_step "prepare FUNSD unified document JSON" "$PYTHON_BIN" -m src.preprocessing.prepare_funsd --input data/raw/FUNSD --output data/processed --val-ratio 0.15
  if [[ "$AUGMENT_COPIES" != "0" ]]; then
    run_step "augment train documents" "$PYTHON_BIN" -m src.preprocessing.augment_documents --input data/processed --copies "$AUGMENT_COPIES"
  fi
  run_step "build Gemma image+OCR instruction dataset" "$PYTHON_BIN" -m src.preprocessing.build_llm_dataset --input data/processed --output data/processed/llm_dataset.jsonl
  run_step "visualize dataset sanity check" "$PYTHON_BIN" -m src.tools.visualize_dataset --input data/processed --output runs/gemma_only_dataset_preview --limit 8
else
  if [[ ! -f data/processed/llm_dataset.jsonl ]]; then
    echo "[ERROR] --skip-prepare was set, but data/processed/llm_dataset.jsonl does not exist." >&2
    exit 2
  fi
fi

run_step "write temporary Gemma config" "$PYTHON_BIN" - "$CONFIG" "$TMP_CONFIG" \
  "$EPOCHS" "$MAX_SAMPLES" "$MAX_STEPS" "$MAX_LENGTH" "$GRAD_ACCUM" "$LR" "$RUN_SUFFIX" <<'PY'
import sys
from pathlib import Path
import yaml
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
epochs, max_samples, max_steps, max_length, grad_accum, lr, suffix = sys.argv[3:10]
cfg = yaml.safe_load(src.read_text(encoding='utf-8'))
if epochs:
    cfg['num_train_epochs'] = float(epochs)
if max_samples:
    cfg['max_samples'] = int(max_samples)
if max_steps:
    cfg['max_steps'] = int(max_steps)
if max_length:
    cfg['max_length'] = int(max_length)
if grad_accum:
    cfg['gradient_accumulation_steps'] = int(grad_accum)
if lr:
    cfg['learning_rate'] = float(lr)
if suffix:
    cfg['model_name'] = f"{cfg.get('model_name', 'gemma_vlm')}_{suffix}"
    cfg['runs_dir'] = str(Path(cfg.get('runs_dir', 'runs/gemma_vlm')).with_name('gemma_vlm_' + suffix))
    cfg['exports_dir'] = str(Path('exports') / cfg['model_name'])
dst.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
print(f"[config] wrote {dst}")
print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
PY

TRAIN_ARGS=("$PYTHON_BIN" -m src.training.train_gemma_vlm --config "$TMP_CONFIG")
if [[ $DRY_RUN -eq 1 ]]; then
  TRAIN_ARGS+=(--dry-run)
fi
run_step "train ONLY Gemma VLM LoRA" "${TRAIN_ARGS[@]}"

if [[ $DRY_RUN -eq 0 ]]; then
  run_step "collect Gemma metrics into comparison folder" "$PYTHON_BIN" -m src.evaluation.compare_models --runs runs --exports exports --output runs/gemma_only_comparison
fi

echo "" | tee -a "$LOG_FILE"
echo "[DONE] Gemma-only pipeline finished." | tee -a "$LOG_FILE"
echo "[DONE] Log: $LOG_FILE" | tee -a "$LOG_FILE"
echo "[DONE] Temp config: $TMP_CONFIG" | tee -a "$LOG_FILE"
echo "[NEXT] Gemma adapter/bundle should be under runs/gemma_vlm* and exports/gemma*." | tee -a "$LOG_FILE"
