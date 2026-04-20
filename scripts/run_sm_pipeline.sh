#!/usr/bin/env bash
# Full pipeline: chop_longform -> embed_clips -> extract_f0 -> generate_ci (contamination sweep) -> analyze_ci.
# Uses micromamba env "cld". All inputs and outputs use the project data/ folder.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${PROJECT_ROOT}/data"
CREATED_DIR="${DATA_DIR}/created"

# Run from repo root so src/ and data/ paths resolve correctly (e.g. after cloning).
cd "${PROJECT_ROOT}"

# Variant from CLI: pass "test" for reduced samples; anything else uses full sizes.
variant="${1:-full}"

diarized_chn_samples=1000
diarized_fan_samples=900
diarized_man_samples=700
diarized_cxn_samples=700

f0_chn_samples=800
f0_fan_samples=700
f0_man_samples=500
f0_cxn_samples=500

fan_centroid_per_timepoint=200


if [ "$variant" == "test" ]; then
  diarized_chn_samples=$((diarized_chn_samples/100))
  diarized_fan_samples=$((diarized_fan_samples/100))
  diarized_man_samples=$((diarized_man_samples/100))
  diarized_cxn_samples=$((diarized_cxn_samples/100))

  f0_chn_samples=$((f0_chn_samples/100))
  f0_fan_samples=$((f0_fan_samples/100))
  f0_man_samples=$((f0_man_samples/100))
  f0_cxn_samples=$((f0_cxn_samples/100))

  fan_centroid_per_timepoint=$((fan_centroid_per_timepoint/100))

  echo "Running with variant: test"
else
  echo "Running with variant: full"
  variant="full"
fi

# Note that in diarizing clips and embeddings we oversample each corpus by 200 to ensure we have the proper amount for analysis
# as some of the clips have nan f0 values.

# # get diarized clips (reads from data/recordings, writes to data/created/diarized_clips)
# micromamba run -n cld python src/data_extraction/chop_longform.py --spkr CHN --samples-per-timepoint ${diarized_chn_samples} --output-dir ${CREATED_DIR}/diarized_clips
# micromamba run -n cld python src/data_extraction/chop_longform.py --spkr FAN --samples-per-timepoint ${diarized_fan_samples} --output-dir ${CREATED_DIR}/diarized_clips
# micromamba run -n cld python src/data_extraction/chop_longform.py --spkr MAN --samples-per-timepoint ${diarized_man_samples} --output-dir ${CREATED_DIR}/diarized_clips
# micromamba run -n cld python src/data_extraction/chop_longform.py --spkr CXN --samples-per-timepoint ${diarized_cxn_samples} --output-dir ${CREATED_DIR}/diarized_clips

# Run the rest of the pipeline twice with CHN filtered by speech-maturity class.
SM_PREDS_CSV_PATH="${SM_PREDS_CSV_PATH:-${PROJECT_ROOT}/data/created/sm_preds/sm_preds.csv}"
for sm_class in Canonical Non-Canonical; do
  if [ "$sm_class" == "Canonical" ]; then
    sm_tag="canonical"
  else
    sm_tag="noncanonical"
  fi
  sm_created_dir="${CREATED_DIR}/sm_${sm_tag}"

  # embed diarized (reads from data/created/diarized_clips, writes to sm-specific diarized_embeddings)
  micromamba run -n cld python src/data_extraction/embed_clips.py --spkr CHN --samples-per-timepoint ${diarized_chn_samples} --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/diarized_embeddings --speech-maturity-filter --speech-maturity-classification "${sm_class}" --sm-preds-csv-path "${SM_PREDS_CSV_PATH}"
  micromamba run -n cld python src/data_extraction/embed_clips.py --spkr FAN --samples-per-timepoint ${diarized_fan_samples} --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/diarized_embeddings
  micromamba run -n cld python src/data_extraction/embed_clips.py --spkr MAN --samples-per-timepoint ${diarized_man_samples} --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/diarized_embeddings
  micromamba run -n cld python src/data_extraction/embed_clips.py --spkr CXN --samples-per-timepoint ${diarized_cxn_samples} --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/diarized_embeddings

  # extract f0 and embeddings (writes to sm-specific embeddings_f0)
  micromamba run -n cld python src/data_extraction/extract_f0.py --source CHN --samples-per-timepoint ${f0_chn_samples} --diarized-embeddings-dir ${sm_created_dir}/diarized_embeddings --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/embeddings_f0
  micromamba run -n cld python src/data_extraction/extract_f0.py --source FAN --samples-per-timepoint ${f0_fan_samples} --diarized-embeddings-dir ${sm_created_dir}/diarized_embeddings --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/embeddings_f0
  micromamba run -n cld python src/data_extraction/extract_f0.py --source MAN --samples-per-timepoint ${f0_man_samples} --diarized-embeddings-dir ${sm_created_dir}/diarized_embeddings --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/embeddings_f0
  micromamba run -n cld python src/data_extraction/extract_f0.py --source CXN --samples-per-timepoint ${f0_cxn_samples} --diarized-embeddings-dir ${sm_created_dir}/diarized_embeddings --diarized-clips-dir ${CREATED_DIR}/diarized_clips --output-dir ${sm_created_dir}/embeddings_f0

# get CIs (test: 0–10 only; full: 0–100). Writes to data/created/dist_CI.
  if [ "$variant" == "test" ]; then
    pct_list="0 10"
    k=5
    n_bootstrap=25
  else
    pct_list="0 10 20 30 40 50 60 70 80 90 100"
    k=200
    n_bootstrap=1000
  fi
  for pct in $pct_list; do
    echo "=== [${sm_class}] Running generate_ci.py --contam-pct $pct --metric euclidean ==="
    micromamba run -n cld python src/generate_ci.py \
    --metric euclidean \
    --contam-pct "$pct" \
    --k $k \
    --n-bootstrap $n_bootstrap \
    --bootstrap-seed 42 \
    --fan-centroid-per-timepoint $fan_centroid_per_timepoint \
    --f0-root ${sm_created_dir}/embeddings_f0 \
    --out-root ${sm_created_dir}/dist_CI \
    --chn-suffix _${f0_chn_samples}_seed42 \
    --fan-suffix _${f0_fan_samples}_seed42 \
    --man-suffix _${f0_man_samples}_seed42 \
    --cxn-suffix _${f0_cxn_samples}_seed42
  done

  for pct in $pct_list; do
    echo "=== [${sm_class}] Running generate_ci.py --contam-pct $pct --metric cosine ==="
    micromamba run -n cld python src/generate_ci.py \
    --metric cosine \
    --contam-pct "$pct" \
    --k $k \
    --n-bootstrap $n_bootstrap \
    --bootstrap-seed 42 \
    --fan-centroid-per-timepoint $fan_centroid_per_timepoint \
    --f0-root ${sm_created_dir}/embeddings_f0 \
    --out-root ${sm_created_dir}/dist_CI \
    --chn-suffix _${f0_chn_samples}_seed42 \
    --fan-suffix _${f0_fan_samples}_seed42 \
    --man-suffix _${f0_man_samples}_seed42 \
    --cxn-suffix _${f0_cxn_samples}_seed42
  done

  echo "=== [${sm_class}] Contamination sweep complete ==="

  # Aggregate bootstrap CI stats and generate sweep/model-fit plots.
  # analyze_ci.py expects either:
  # - an experiment directory (e.g. .../euclidean_k200_n1000_fan200_seed42), or
  # - the dist_CI root containing many experiment directories.
  micromamba run -n cld python src/analyze_ci.py --experiment-dir ${sm_created_dir}/dist_CI/euclidean_k${k}_n${n_bootstrap}_fan${fan_centroid_per_timepoint}_seed42
  micromamba run -n cld python src/analyze_ci.py --experiment-dir ${sm_created_dir}/dist_CI/cosine_k${k}_n${n_bootstrap}_fan${fan_centroid_per_timepoint}_seed42
done
