#!/usr/bin/env bash
# Contamination sweep only: generate_ci for lambda (contam-pct) 0..100, then analyze_ci (aggregation + plots).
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
pct_list="0 10 20 30 40 50 60 70 80 90 100"
k=200
n_bootstrap=1000

echo "=== Contamination sweep (lambda = contam-pct) ==="
for pct in $pct_list; do
  echo "=== Running generate_ci.py --contam-pct $pct --metric euclidean ==="
  micromamba run -n cld python src/generate_ci.py \
    --metric euclidean \
    --contam-pct "$pct" \
    --k $k \
    --n-bootstrap $n_bootstrap \
    --bootstrap-seed 42 \
    --fan-centroid-per-timepoint $fan_centroid_per_timepoint \
    --f0-root ${CREATED_DIR}/embeddings_f0 \
    --out-root ${CREATED_DIR}/dist_CI \
    --chn-suffix _${f0_chn_samples}_seed42 \
    --fan-suffix _${f0_fan_samples}_seed42 \
    --man-suffix _${f0_man_samples}_seed42 \
    --cxn-suffix _${f0_cxn_samples}_seed42
done

for pct in $pct_list; do
  echo "=== Running generate_ci.py --contam-pct $pct --metric cosine ==="
  micromamba run -n cld python src/generate_ci.py \
    --metric cosine \
    --contam-pct "$pct" \
    --k $k \
    --n-bootstrap $n_bootstrap \
    --bootstrap-seed 42 \
    --fan-centroid-per-timepoint $fan_centroid_per_timepoint \
    --f0-root ${CREATED_DIR}/embeddings_f0 \
    --out-root ${CREATED_DIR}/dist_CI \
    --chn-suffix _${f0_chn_samples}_seed42 \
    --fan-suffix _${f0_fan_samples}_seed42 \
    --man-suffix _${f0_man_samples}_seed42 \
    --cxn-suffix _${f0_cxn_samples}_seed42
done

echo "=== Contamination sweep complete ==="

# Aggregate bootstrap CI stats and generate sweep/model-fit plots.
# analyze_ci.py expects either:
# - an experiment directory (e.g. .../euclidean_k200_n1000_fan200_seed42), or
# - the dist_CI root containing many experiment directories.
echo "=== Running analyze_ci.py ==="
micromamba run -n cld python src/analyze_ci.py --experiment-dir ${CREATED_DIR}/dist_CI

echo "=== ci_contam_sweep.sh done ==="
