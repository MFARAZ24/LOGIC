#!/bin/bash

#SBATCH --job-name=aero-semantic

#SBATCH --partition=killable.q

#SBATCH --qos=ondemand_gpus

#SBATCH --nodes=1

#SBATCH --ntasks=1

#SBATCH --cpus-per-task=8

#SBATCH --mem=32G

#SBATCH --gpus=1

#SBATCH --time=02:00:00

#SBATCH --output=/homes/s796u377/aeroecad_semantic/logs/semantic-%j.out

#SBATCH --error=/homes/s796u377/aeroecad_semantic/logs/semantic-%j.err



set -euo pipefail



BEO_ROOT="/homes/$USER/aeroecad_semantic"

REPO="$BEO_ROOT/AeroElecBench"

UV="/homes/$USER/.local/bin/uv"

RUNTIME="/homes/$USER/aeroecad_v24/runtime"

OLLAMA="$RUNTIME/ollama/bin/ollama"

MODELS="$RUNTIME/models"

PACKAGE="$REPO/benchmark/final/intent_semantic_extension"

ORACLE="$PACKAGE/oracle_reference.jsonl"

SEALED="$BEO_ROOT/intent_semantic_extension_oracle.sealed.jsonl"

OLLAMA_LOG="$BEO_ROOT/logs/ollama-semantic-${SLURM_JOB_ID}.log"



export UV_LINK_MODE=copy

export OLLAMA_MODELS="$MODELS"

export OLLAMA_HOST="http://127.0.0.1:11434"

export OLLAMA_KEEP_ALIVE="10m"

export OLLAMA_NUM_PARALLEL=1

export OLLAMA_MAX_LOADED_MODELS=1

export OLLAMA_LOAD_TIMEOUT="10m"

export OLLAMA_LLM_LIBRARY="cuda_v13"



unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION || true



OLLAMA_PID=""



cleanup() {

    status=$?



    if [[ ! -f "$ORACLE" && -f "$SEALED" ]]; then

        mv "$SEALED" "$ORACLE"

        echo "Oracle restored by cleanup."

    fi



    if [[ -n "$OLLAMA_PID" ]]; then

        kill "$OLLAMA_PID" 2>/dev/null || true

        wait "$OLLAMA_PID" 2>/dev/null || true

    fi



    exit "$status"

}



trap cleanup EXIT INT TERM



echo "===== SEMANTIC GPU PREFLIGHT ====="

date --iso-8601=seconds

hostname

echo "SLURM_JOB_ID=$SLURM_JOB_ID"

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

nvidia-smi



cd "$REPO"

"$UV" run pytest -q



test -x "$OLLAMA"

test -d "$MODELS"

test -f "$ORACLE"

test ! -e "$SEALED"



echo "===== STARTING OLLAMA ====="

"$OLLAMA" serve >"$OLLAMA_LOG" 2>&1 &

OLLAMA_PID=$!



ready=0

for attempt in $(seq 1 120); do

    if curl -fsS --max-time 5 "$OLLAMA_HOST/api/version" >/dev/null 2>&1; then

        ready=1

        break

    fi

    sleep 2

done



if [[ "$ready" -ne 1 ]]; then

    echo "Ollama did not become ready."

    tail -100 "$OLLAMA_LOG"

    exit 1

fi



curl -fsS "$OLLAMA_HOST/api/version"

"$OLLAMA" list



warm_model() {

    model="$1"



    echo "===== WARMING: $model ====="



    MODEL_TO_WARM="$model" "$UV" run python - <<'WARM'

import json

import os

import urllib.request



payload = {

    "model": os.environ["MODEL_TO_WARM"],

    "prompt": "Respond only with READY",

    "stream": False,

    "options": {"num_ctx": 32768, "temperature": 0},

}



request = urllib.request.Request(

    "http://127.0.0.1:11434/api/generate",

    data=json.dumps(payload).encode("utf-8"),

    headers={"Content-Type": "application/json"},

)



with urllib.request.urlopen(request, timeout=600) as response:

    result = json.load(response)



if not result.get("done"):

    raise SystemExit(f"Warm-up did not complete: {result}")



print(json.dumps({

    "model": result.get("model"),

    "response": result.get("response"),

    "done": result.get("done"),

    "done_reason": result.get("done_reason"),

}, indent=2))

WARM



    "$OLLAMA" ps



    if ! "$OLLAMA" ps | grep -F "$model" | grep -F "100% GPU" >/dev/null; then

        echo "Model is not fully placed on the GPU: $model"

        exit 1

    fi



    echo "GPU warm-up passed for $model"

}


run_model() {

    model="$1"

    label="$2"

    prediction_dir="results/impact_final_semantic_${label}_predictions"



    warm_model "$model"



    echo "===== PREDICTING: $model ====="

    "$UV" run aeroecad impact-intent-semantic-predict --model "$model" --package-dir "$PACKAGE" --output-dir "$prediction_dir" --base-url "$OLLAMA_HOST" --timeout 900 --seed 2709 --max-tokens 300 --num-ctx 32768

}


echo "===== SEALING ORACLE ====="

mv "$ORACLE" "$SEALED"

test ! -e "$ORACLE"

test -f "$SEALED"



run_model "qwen2.5:7b" "qwen"

run_model "llama3.1:8b" "llama31"

run_model "mistral:7b" "mistral"



echo "===== RESTORING ORACLE ====="

mv "$SEALED" "$ORACLE"

test -f "$ORACLE"

test ! -e "$SEALED"

echo "Oracle restored."



score_model() {

    label="$1"



    echo "===== SCORING: $label ====="

    "$UV" run aeroecad impact-intent-semantic-score --package-dir "$PACKAGE" --prediction-dir "results/impact_final_semantic_${label}_predictions" --output-dir "results/impact_final_semantic_${label}_scored"

}


score_model "qwen"

score_model "llama31"

score_model "mistral"



"$UV" run python - <<'VERIFY'

import hashlib

import json

from pathlib import Path



for label in ("qwen", "llama31", "mistral"):

    prediction_dir = Path(f"results/impact_final_semantic_{label}_predictions")

    scored_dir = Path(f"results/impact_final_semantic_{label}_scored")



    prediction = prediction_dir / "semantic_predictions.jsonl"

    manifest = json.loads((prediction_dir / "prediction_manifest.json").read_text())

    metrics = json.loads((scored_dir / "evaluation_metrics.json").read_text())



    rows = [line for line in prediction.read_text().splitlines() if line.strip()]

    digest = hashlib.sha256(prediction.read_bytes()).hexdigest()



    assert len(rows) == 48

    assert manifest["scenario_count"] == 48

    assert manifest["llm_call_count"] == 48

    assert manifest["prediction_complete"] is True

    assert manifest["oracle_file_read"] is False

    assert manifest["prediction_sha256"] == digest

    assert metrics["scenario_count"] == 48

    assert set(metrics["modes"]) == {

        "all_difference",

        "token_lexical",

        "gate_only",

        "ungated_llm",

        "evidence_gate",

        "oracle_root",

    }



    print(f"PASS {label}: records=48 sha256={digest}")



print("ALL SEMANTIC PREDICTIONS AND SCORES VERIFIED")

VERIFY



nvidia-smi



echo "SEMANTIC_EXTENSION_COMPLETE"

