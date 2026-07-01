#!/usr/bin/env bash
# Contamination sweep: generate_ci for lambda (contam-pct) 0..100, then analyze_ci (aggregation + plots).
# Section 2: CLD scores only (MB-CDI, PPVT, EVT, GFTA) at 0% contam; Model 2 vs 3 (hearing vs chrono age).
# Uses micromamba env "cld". Assumes data/created/embeddings_f0 already exists (from run_pipeline or extract_f0).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data"
CREATED_DIR="${DATA_DIR}/created"

cd "${PROJECT_ROOT}"

# Full variant sample sizes and params (must match run_pipeline.sh)
f0_chn_samples=800
f0_fan_samples=700
f0_man_samples=500
f0_cxn_samples=500
fan_centroid_per_timepoint=200
k=200
n_bootstrap=1000

GENERATE_CI_COMMON=(
  --metric euclidean
  --k "$k"
  --n-bootstrap "$n_bootstrap"
  --bootstrap-seed 42
  --fan-centroid-per-timepoint "$fan_centroid_per_timepoint"
  --f0-root "${CREATED_DIR}/embeddings_f0"
  --chn-suffix "_${f0_chn_samples}_seed42"
  --fan-suffix "_${f0_fan_samples}_seed42"
  --man-suffix "_${f0_man_samples}_seed42"
  --cxn-suffix "_${f0_cxn_samples}_seed42"
)

# --- Section 1: full CLD sweep (Model 1 vs 2 + Model 2 vs 3 at 0% contam) ---
# pct_list="0 10 20 30 40 50 60 70 80 90 100"

# echo "=== Section 1: Full contamination sweep (all outcomes, Model 1 vs 2) ==="
# for pct in $pct_list; do
#   echo "=== generate_ci.py --contam-pct $pct (all outcomes) ==="
#   micromamba run -n cld python src/generate_ci.py \
#     "${GENERATE_CI_COMMON[@]}" \
#     --contam-pct "$pct" \
#     --out-root "${CREATED_DIR}/dist_CI"
# done

# echo "=== Section 1: analyze_ci.py (full sweep + Model 2 vs 3 comparison at 0% contam) ==="
# micromamba run -n cld python src/analyze_ci.py --experiment-dir "${CREATED_DIR}/dist_CI"

# --- Section 2: Model 2 & 3 on CLD outcomes only (0% contam) ---
echo "=== Section 2: CLD only (MB-CDI, PPVT, EVT, GFTA; Model 2 vs 3 at 0% contam) ==="
echo "=== generate_ci.py --ages-only --contam-pct 0 ==="
micromamba run -n cld python src/generate_ci.py \
  "${GENERATE_CI_COMMON[@]}" \
  --ages-only \
  --contam-pct 0 \
  --out-root "${CREATED_DIR}/dist_CI_model23"

echo "=== Section 2: analyze_ci.py --ages-only (ci_stats only, no contam_summary) ==="
micromamba run -n cld python src/analyze_ci.py \
  --experiment-dir "${CREATED_DIR}/dist_CI_model23" \
  --ages-only

echo "=== ci.sh done ==="
