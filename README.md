# Self-Supervised Speech Representations Track Spoken Language Convergence to Adult Models in Infants and Children Who Are Deaf/Hard-of-Hearing

## Setup

1. **Install micromamba**  
   Follow the official instructions: [Micromamba Installation](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)

2. **Create the conda environment**  
   ```bash
   micromamba create -n cld --file environment.yml
   ```

3. **Run the pipeline**  
   ```bash
   bash scripts/run_pipeline.sh
   ```
   Optional: pass `test` to run on a micro subset (sample sizes divided by 100) for sanity check:
   ```bash
   bash scripts/run_pipeline.sh test
   ```

## Data layout

**Create the input folders yourself:** `data/metadata/` and `data/recordings/` are not created by the repo. See **`data/README.md`** for the exact structure expected in each.

### Metadata

Place **`metadata.csv`** inside **`data/metadata/`**. The file should have at least these columns:

- **`child_id`** — Child identifier
- **`timepoint`** — Timepoint label (e.g. TP1, TP2)
- **`hearing_age`** — Hearing age
- Any **language development metrics** you use downstream (e.g. MCDI, EVT, PPVT, GFTA, etc.)

### Recordings

Place all **recordings (WAV files)** under **`data/recordings/`**. The pipeline expects this structure:

```
data/recordings/
  <child_id>/
    <timepoint>/
      <name>.wav      # Audio file
      <name>.its      # LENA diarized ITS file (same basename as the WAV)
```

For each recording, the WAV and its LENA diarized ITS file must share the **same name before the extension** (e.g. `record1.wav` and `record1.its`) so the current code can match them.

## What the pipeline does

The full pipeline has five stages. **`scripts/run_pipeline.sh`** currently runs the last three (F0 extraction, CI generation, and analysis); it **assumes** that `data/created/diarized_clips` and `data/created/diarized_embeddings` already exist. To produce those from raw recordings, uncomment and run the data-extraction steps in `run_pipeline.sh` (chop_longform → embed_clips), then run the script as usual.

If you already have the extracted inputs (especially `data/created/embeddings_f0`), you can also run `bash scripts/ci.sh`. As shipped it runs the chronological-age vs hearing-age model comparison (paper Table 3 and Appendix A) at 0% contamination; the full contamination sweep is in its commented-out Section 1.

Note that in the paper, we refer to the key child as CHD, and the female adult caregiver as FEM for ease of understanding. However, here we use CHN to denote the key child and FAN to denote the female adult caregiver, which is consistent with LENA diarizer speaker labels. MAN denotes a nearby male adult, and CXN denotes any vocalizations from the non-key child.

### Pipeline stages (in order)

| Step | Script | Reads from | Writes to |
|------|--------|------------|-----------|
| 1 | **`src/data_extraction/chop_longform.py`** | `data/recordings/` (WAV + ITS per child/timepoint) | `data/created/diarized_clips` — diarized segments per speaker (CHN, FAN, MAN, CXN) |
| 2 | **`src/data_extraction/embed_clips.py`** | `data/created/diarized_clips` | `data/created/diarized_embeddings` — embeddings for diarized clips (default HuBERT `hidden_states` indices **6 7 8**, 0-based; override with `--layers`) |
| 3 | **`src/data_extraction/extract_f0.py`** | `data/created/diarized_embeddings`, `data/created/diarized_clips` | `data/created/embeddings_f0` — f0 and embeddings per clip |
| 4 | **`src/generate_ci.py`** | `data/created/embeddings_f0` | `data/created/dist_CI` — bootstrap CIs and contamination sweep (0–100% FAN/CXN/MAN) using Euclidean distance |
| 5 | **`src/analyze_ci.py`** | `data/created/dist_CI` | Aggregates bootstrap stats and produces sweep plots for the Euclidean-distance experiment |

### What each script does

- **`chop_longform.py`** — Splits long-form audio by speaker using LENA ITS diarization; writes segment WAVs for CHN, FAN, MAN, CXN. In the script, sample sizes per timepoint are: CHN 1000, FAN 900, MAN 700, CXN 700 (full); all divided by 100 for `test`.
- **`embed_clips.py`** — Embeds diarized clips using configurable 0-based HuBERT `hidden_states` indices (default **6 7 8**; `--layers`). Uses the same per-speaker sample counts as chop_longform.
- **`extract_f0.py`** — Extracts mean f0 per diarized clip and pairs with embeddings (same 0-based `--layers` as embedding extraction; default **6 7 8**). Sample sizes in the script: CHN 800, FAN 700, MAN 500, CXN 500 (full); divided by 100 for `test`. Output is written to `data/created/embeddings_f0` with suffixes like `_800_seed42` (CHN), `_700_seed42` (FAN), `_500_seed42` (MAN/CXN).
- **`generate_ci.py`** — Bootstraps confidence intervals for CHN–FAN Euclidean embedding distance and runs contamination ablations: at each contamination level (0%, 10%, …, 100% for full; 0%, 10% for test), replaces that fraction of CHN clips with FAN/MAN/CXN and recomputes CIs. Writes to `data/created/dist_CI` under experiment subdirs (e.g. `euclidean_k200_n1000_fan200_seed42`).
- **`analyze_ci.py`** — Reads all experiment directories under `data/created/dist_CI`, aggregates bootstrap statistics, and generates sweep/model-fit plots.

### Parameters in `run_pipeline.sh`

- **Sample sizes (full / test):** Diarized: CHN 1000/10, FAN 900/9, MAN 700/7, CXN 700/7. F0: CHN 800/8, FAN 700/7, MAN 500/5, CXN 500/5. FAN centroid subsample per timepoint: 200/2.
- **HuBERT layers:** Optional second argument to `run_pipeline.sh`: space-separated 0-based `hidden_states` indices (default **6 7 8**). Example: `bash scripts/run_pipeline.sh full "5 6 7"`.
- **Contamination sweep:** Full uses `0 10 20 30 40 50 60 70 80 90 100`; test uses `0 10`.
- **`generate_ci.py`:** Full: `k=200`, `n_bootstrap=1000`; test: `k=5`, `n_bootstrap=25`. Suffixes passed to match embeddings_f0 files: `--chn-suffix _800_seed42`, `--fan-suffix _700_seed42`, `--man-suffix _500_seed42`, `--cxn-suffix _500_seed42` (use the f0 sample counts from the script).

### Output structure

- **`data/created/diarized_clips`** — Per-speaker, per-child, per-timepoint WAV segments from LENA diarization.
- **`data/created/diarized_embeddings`** — HuBERT embeddings for those segments (per-layer folders; default indices **6 7 8**, 0-based).
- **`data/created/embeddings_f0`** — F0 + embeddings per clip; the pipeline and `generate_ci.py` expect files named with the suffixes above (e.g. CHN `*_800_seed42*`).
- **`data/created/dist_CI`** — One subdir per experiment (distance metric, k, n_bootstrap, fan centroid size, seed). Each contains bootstrap CI outputs and contamination-level results. **`analyze_ci.py`** takes this directory and writes aggregated stats and plots.

### Paper version of the analysis code

`src/paper_version/` contains `generate_ci.py` and `analyze_ci.py` exactly as run for the paper's Table 2 and Figures 2–5, including the hearing-age outcome model; `scripts/ci_paper.sh` is the corresponding run configuration, with paths adapted to this layout; it writes to `data/created/dist_CI_paper`. The versions at the top level of `src/` are a later revision; they run the same outcome models, including hearing age, and add the chronological-age comparison (paper Table 3 and Appendix A, run via `scripts/ci.sh`). Because Tables 2 and 3 come from separate runs, the hearing-age variance explained differs slightly between them. `sensitivity.md` documents the contamination sensitivity analysis.

### Prerequisites and data

The script assumes the **micromamba environment `cld`** is available (e.g. via `micromamba run -n cld`). The pipeline expects **already diarized** recordings: each WAV must be accompanied by a LENA-generated ITS file (same basename). The code does not perform diarization; it uses the existing ITS files to segment audio by speaker (CHN, FAN, MAN, CXN). 

For the purposes of privacy and HIPAA compliance, we cannot share any of our data. You must supply your own `data/metadata/` and `data/recordings/` as described in **`data/README.md`**.


**Note on the caregiver centroid.** The published centroid was computed from a subset of caregivers. The code now uses all recordings; results are essentially unchanged (distances correlate at r = 0.9996).

**Note on the contamination pools.** The clips used for contamination are taken from the first one or two children in each speaker category, not sampled across all children.

**Note on the paper text.** The EVT-2 distance coefficient in Section 3.2 should read β = −0.19, as in Table 2.
