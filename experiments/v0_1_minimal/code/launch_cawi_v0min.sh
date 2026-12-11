#!/usr/bin/env bash
# launch_cawi_v0min.sh — Arranque controlado de CAWI v0.1-Minimal (Parte C).
# Regla de cómputo (AETHER): taskset -c 0-7 en TODOS los procesos (núcleos físicos 0-3;
# los hilos 8-11 son de Zero y jamás se tocan), nice -n 10 foreground / nice -n 15 background.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="/mnt/datos/cerebros/neon/trabajo/cawi_venv/bin/python"
HF_CACHE="/mnt/datos/cerebros/neon/trabajo/hf_cache"
OUT_DIR="/mnt/datos/cerebros/neon/entregas/cawi_1"
LOG_FILE="${SCRIPT_DIR}/cawi_v0min_run.log"

MODE="dry-run"
AUTH_FLAG=""
EXTRA_ARGS=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) MODE="dry-run" ;;
    --apply)   MODE="apply" ;;
    --authorized-by-aether) AUTH_FLAG="--authorized-by-aether" ;;
    --g0-only|--resume) EXTRA_ARGS+=("$arg") ;;
    -h|--help)
      echo "Uso: $0 [--dry-run | --apply --authorized-by-aether [--g0-only] [--resume]]"
      exit 0
      ;;
    *)
      echo "ERROR: argumento desconocido: $arg" >&2
      exit 2
      ;;
  esac
done

export HF_HOME="${HF_CACHE}"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="8"
export MKL_NUM_THREADS="8"
export OPENBLAS_NUM_THREADS="8"

if [[ "$MODE" == "dry-run" ]]; then
  exec taskset -c 0-7 nice -n 10 "${VENV_PY}" "${SCRIPT_DIR}/run_cawi_v0min.py" --dry-run --out-dir "${OUT_DIR}"
fi

if [[ -z "${AUTH_FLAG}" ]]; then
  echo "ERROR: FRENO DURO ACTIVO. --apply exige --authorized-by-aether tras veredicto de Carbon y «adelante» de AETHER." >&2
  exit 1
fi

exec taskset -c 0-7 nice -n 10 "${VENV_PY}" "${SCRIPT_DIR}/run_cawi_v0min.py" \
  --apply --authorized-by-aether --out-dir "${OUT_DIR}" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "${LOG_FILE}"
