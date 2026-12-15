#!/bin/bash -l
#SBATCH --job-name=translate-gemma-zh-4bit
#SBATCH --partition=long-simple
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/home/CIN/evrc/logs/translate-gemma-zh-4bit-%j.log
#SBATCH --mail-user=evrc@cin.ufpe.br
#SBATCH --mail-type=BEGIN,END,FAIL

# Selecionar a particao e o no H200 na submissao:
# sbatch --partition=PARTICAO --nodelist=NO_H200 TSaCC/translate_gemma_zh.slurm
# Dependencia no ambiente vLLM: python -m pip install 'bitsandbytes>=0.46.1'
# Quantizacao 4-bit em tempo de carga, a partir do snapshot original em cache.
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/pi-cesar}"
VENV_DIR="${VENV_DIR:-$HOME/.venv/vllm}"
MODEL="${MODEL:-google/gemma-4-31B-it}"
LANGUAGE="${LANGUAGE:-zh}"
# Nao mistura checkpoints quantizados com os da execucao original.
OUT="${OUT:-$REPO_DIR/Data/PIGuard/Translated_${LANGUAGE}/$(basename "$MODEL")-bnb-4bit}"
export HF_HOME="${HF_HOME:-$HOME/TSaCC/Models}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME"
export LOG="${LOG:-$HOME/logs}"
export JOB_TMP="${JOB_TMP:-${TMPDIR:-/tmp}/$USER/$SLURM_JOB_ID}"
export FLASHINFER_WORKSPACE_BASE="$JOB_TMP"
export TRITON_CACHE_DIR="$JOB_TMP/triton_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0
export TRANSLATION_REPETITION_PENALTY="${TRANSLATION_REPETITION_PENALTY:-1.1}"
export TRANSLATION_STRUCTURED_OUTPUT="${TRANSLATION_STRUCTURED_OUTPUT:-1}"
# Contexto e batching conservadores para uma GPU/fatia de aproximadamente 35 GB.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
export REQUIRED_GPU_NAME="${REQUIRED_GPU_NAME:-H200}"
export MIN_GPU_MEMORY_GIB="${MIN_GPU_MEMORY_GIB:-30}"

module load "${PYTHON_MODULE:-Python3.10}"
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"
mkdir -p "$OUT" "$LOG" "$TRITON_CACHE_DIR" "$HOME/TSaCC/logs"
for name in "translate-gemma-zh-4bit-${SLURM_JOB_ID}.log" \
    "vllm-${SLURM_JOB_ID}.log" "translate-v6-${SLURM_JOB_ID}.log" \
    "translate-train-${SLURM_JOB_ID}.log" "translate-valid-${SLURM_JOB_ID}.log"; do
    if [[ ! -e "$HOME/TSaCC/logs/$name" && ! -L "$HOME/TSaCC/logs/$name" ]]; then
        ln -s "$LOG/$name" "$HOME/TSaCC/logs/$name"
    fi
done

echo "NODE: $(hostname -s) | JOB: $SLURM_JOB_ID | MODEL: $MODEL | LANGUAGE: $LANGUAGE"
echo "COMMIT: $(git rev-parse HEAD) | QUANTIZATION: bitsandbytes 4-bit"
echo "MAX_MODEL_LEN: $MAX_MODEL_LEN | OUT: $OUT"
nvidia-smi
python3 -u - <<'PY'
import importlib.metadata
import os
import torch
from packaging.version import Version

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
if not torch.cuda.is_available():
    raise SystemExit("[ERRO] CUDA indisponivel na GPU alocada.")
device = torch.cuda.get_device_properties(0)
memory_gib = device.total_memory / 1024**3
print(f"GPU CUDA: {device.name} | memoria: {memory_gib:.1f} GiB", flush=True)
if os.environ["REQUIRED_GPU_NAME"].lower() not in device.name.lower():
    raise SystemExit("[ERRO] A GPU alocada nao corresponde a REQUIRED_GPU_NAME.")
if memory_gib < float(os.environ["MIN_GPU_MEMORY_GIB"]):
    raise SystemExit("[ERRO] GPU/fatia MIG com memoria insuficiente para este job 4-bit.")
torch.ones(1, device="cuda").sum().item()
try:
    version = importlib.metadata.version("bitsandbytes")
except importlib.metadata.PackageNotFoundError:
    raise SystemExit("[ERRO] Instale bitsandbytes>=0.46.1 no ambiente vLLM antes de submeter.")
if Version(version) < Version("0.46.1"):
    raise SystemExit("[ERRO] vLLM requer bitsandbytes>=0.46.1.")
import bitsandbytes
print("bitsandbytes:", version, flush=True)
PY

MODEL_CACHE_NAME="${MODEL//\//--}"
SNAPSHOT_ROOT="$HF_HOME/models--${MODEL_CACHE_NAME}/snapshots"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-$(find "$SNAPSHOT_ROOT" -mindepth 1 -maxdepth 1 -type d -print -quit)}"
[[ -f "$SNAPSHOT_DIR/config.json" ]] || { echo "Snapshot local ausente"; exit 1; }

SERVER_PID=""
cleanup() {
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

vllm serve "$SNAPSHOT_DIR" \
    --served-model-name "$MODEL" \
    --quantization bitsandbytes --load-format bitsandbytes --dtype bfloat16 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --host 127.0.0.1 --port 8000 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-2048}" \
    --max-num-seqs "${SERVER_MAX_SEQS:-1}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
    --enforce-eager \
    > "$LOG/vllm-${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!

echo "[..] aguardando servidor vLLM"
DEADLINE=$((SECONDS + 3600))
until curl --max-time 5 -sf http://127.0.0.1:8000/health >/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null || (( SECONDS >= DEADLINE )); then
        echo "[ERRO] falha ou timeout na inicializacao do vLLM"
        tail -100 "$LOG/vllm-${SLURM_JOB_ID}.log"
        exit 1
    fi
    sleep 5
done

python3 -u PIGuard/scripts/translate_v6.py \
    --base-url http://127.0.0.1:8000/v1 --api-key local \
    --model "$MODEL" --output-dir "$OUT" --language "$LANGUAGE" \
    > "$LOG/translate-v6-${SLURM_JOB_ID}.log" 2>&1

python3 -u PIGuard/scripts/translate_train_v3.py \
    --base-url http://127.0.0.1:8000/v1 --api-key local \
    --model "$MODEL" --output-dir "$OUT" \
    --concurrency "${CONCURRENCY:-1}" --language "$LANGUAGE" \
    > "$LOG/translate-train-${SLURM_JOB_ID}.log" 2>&1

mkdir -p "$OUT/validation"
python3 -u PIGuard/scripts/translate_train_v3.py \
    --base-url http://127.0.0.1:8000/v1 --api-key local \
    --model "$MODEL" --input Data/PIGuard/Original/valid.json \
    --output-dir "$OUT/validation" --output "$OUT/validation/valid_${LANGUAGE}.json" \
    --concurrency "${CONCURRENCY:-1}" --language "$LANGUAGE" \
    > "$LOG/translate-valid-${SLURM_JOB_ID}.log" 2>&1

echo "[ok] traducao 4-bit concluida: $OUT"
