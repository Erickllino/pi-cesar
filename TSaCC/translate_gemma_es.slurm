#!/bin/bash -l
#SBATCH --job-name=translate-gemma-es
#SBATCH --partition=long-complex
#SBATCH --gres=gpu:1
#SBATCH --nodelist=cluster-node9
#SBATCH --exclude=cluster-node6,cluster-node2,cluster-node10,cluster-node8
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=translate-gemma-es-%j.log

set -euo pipefail

# Sobrescreva estas variaveis com sbatch --export=ALL,VAR=valor,...
REPO_DIR="${REPO_DIR:-$HOME/pi-cesar}"
VENV_DIR="${VENV_DIR:-$HOME/.venv/vllm}"
PYTHON_MODULE="${PYTHON_MODULE:-Python3.10}"
MODEL="${MODEL:-google/gemma-4-31B-it}"
LANGUAGE="${LANGUAGE:-es}"
OUT="${OUT:-$REPO_DIR/Data/PIGuard/Translated_${LANGUAGE}/$(basename "$MODEL")}"
export HF_HOME="${HF_HOME:-$HOME/TSaCC/Models}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME"
export LOG="${LOG:-$HOME/TSaCC/logs}"
export JOB_TMP="${JOB_TMP:-${TMPDIR:-/tmp}/$USER/$SLURM_JOB_ID}"
export FLASHINFER_WORKSPACE_BASE="$JOB_TMP"
export TRITON_CACHE_DIR="$JOB_TMP/triton_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0
# Contexto validado na A100 80GB; maior entrada medida: ~10.7k tokens.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-49152}"
# Extensao vLLM: evita loops em amostras adversariais com escapes/Unicode.
export TRANSLATION_REPETITION_PENALTY="${TRANSLATION_REPETITION_PENALTY:-1.1}"
export TRANSLATION_STRUCTURED_OUTPUT="${TRANSLATION_STRUCTURED_OUTPUT:-1}"

module load "$PYTHON_MODULE"
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"
mkdir -p "$OUT" "$LOG" "$TRITON_CACHE_DIR"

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

echo "NODE: $(hostname -s) | JOB: $SLURM_JOB_ID | MODEL: $MODEL | LANGUAGE: $LANGUAGE"
echo "COMMIT: $(git rev-parse HEAD)"
echo "MAX_MODEL_LEN: $MAX_MODEL_LEN | REPETITION_PENALTY: $TRANSLATION_REPETITION_PENALTY | OUT: $OUT"
echo "STRUCTURED_OUTPUT: $TRANSLATION_STRUCTURED_OUTPUT"
nvidia-smi
vllm serve "$SNAPSHOT_DIR" \
    --served-model-name "$MODEL" \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --host 127.0.0.1 --port 8000 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-batched-tokens "${MAX_BATCHED_TOKENS:-8192}" \
    --max-num-seqs "${SERVER_MAX_SEQS:-1}" \
    --gpu-memory-utilization 0.95 \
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
    --concurrency "${CONCURRENCY:-8}" --language "$LANGUAGE" \
    > "$LOG/translate-train-${SLURM_JOB_ID}.log" 2>&1

# Separa os avisos de validacao dos avisos de treino.
mkdir -p "$OUT/validation"
python3 -u PIGuard/scripts/translate_train_v3.py \
    --base-url http://127.0.0.1:8000/v1 --api-key local \
    --model "$MODEL" --input Data/PIGuard/Original/valid.json \
    --output-dir "$OUT/validation" --output "$OUT/validation/valid_${LANGUAGE}.json" \
    --concurrency "${CONCURRENCY:-8}" --language "$LANGUAGE" \
    > "$LOG/translate-valid-${SLURM_JOB_ID}.log" 2>&1

echo "[ok] traducao concluida: $OUT"
