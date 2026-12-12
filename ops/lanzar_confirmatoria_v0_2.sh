#!/usr/bin/env bash
# AETHER 12-dic: corrida CONFIRMATORIA CAWI v0.2. Rafael dio el sí (12-dic ~04:00Z). Se lanza solo con el PASA de Forja.
# Uso: bash lanzar_confirmatoria_v0_2.sh <SHA256_DEL_PREREGISTRO_CONGELADO>
set -u
SHA="${1:?falta el sha del preregistro congelado}"
PKG=/srv/flota/cawi_gpu/cawi_gpu_t4_r3
PRE=/srv/flota/cawi_gpu/PREREGISTRO_v0_2.md
OUT=/srv/flota/cawi_gpu/confirmatoria_v0_2
[ -e "$OUT" ] && { echo "OUT ya existe: no se pisa"; exit 5; }
echo "$SHA  $PRE" | sha256sum -c - || { echo "el preregistro NO coincide con el sha"; exit 6; }
export CAWI_PYTHON=/srv/flota/cawi_gpu/venv/bin/python
export HF_HOME=/srv/flota/cawi_gpu/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CAWI_CORES=0-7
cd "$PKG" || exit 2
sha256sum -c SHA256SUMS > /srv/flota/cawi_gpu/confirmatoria_sha_check.txt 2>&1 || { echo "SHA256SUMS NO coincide"; exit 3; }
mkdir -p "$OUT"
exec 9>>/srv/flota/gpu_lock/gpu.lock
flock -w 3600 9 || { echo "no obtuve el candado de la GPU en 3600 s"; exit 4; }
ARGS=(--device cuda --expect-gpu-name 6650 \
  --seeds 101,202,303 --baselines B3a,B3a_noFisher,B2,B1 \
  --shock-kind corrupt --shock-repeats 4 \
  --content-gate --delta-probe-nats 0.05 \
  --eps-step 2e-2 --kl-gate 0.02 --n-eval-gen 100 \
  --prereg-path "$PRE" --out-dir "$OUT")
# Revisión de Forja P2.1: la rama «sha distinto» nunca se había ejecutado. Dos dry-runs (sin cómputo) antes de correr:
bash lanzar_gpu.sh run_cawi_v0_2.py "${ARGS[@]}" --prereg-sha256 "$SHA" > "$OUT/dryrun_sha_bueno.log" 2>&1; RB=$?
MALO=$(printf '%064d' 0)
bash lanzar_gpu.sh run_cawi_v0_2.py "${ARGS[@]}" --prereg-sha256 "$MALO" > "$OUT/dryrun_sha_malo.log" 2>&1; RM=$?
echo "dryrun sha_bueno rc=$RB (debe ser 0) · sha_malo rc=$RM (debe ser 1)" > "$OUT/dryrun_resumen.txt"
[ "$RB" = 0 ] && [ "$RM" = 1 ] || { cat "$OUT/dryrun_resumen.txt"; echo "ABORTO: los dry-runs no dieron 0/1"; exit 7; }
date -u +"INICIO %FT%TZ" > "$OUT/corrida.log"
bash lanzar_gpu.sh run_cawi_v0_2.py --apply --authorized-by-aether "${ARGS[@]}" \
  --prereg-sha256 "$SHA" >> "$OUT/corrida.log" 2>&1
RC=$?
echo "rc=$RC" >> "$OUT/corrida.log"; date -u +"FIN %FT%TZ" >> "$OUT/corrida.log"
