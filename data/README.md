# Data layout

**You must create the input folders yourself.** The pipeline does not create `metadata/` or `recordings/` for you. Create them under `data/` before adding your files.

## Metadata

Create **`data/metadata/`** and place **`metadata.csv`** inside it.

The file should have at least these columns:

- **`child_id`** — Child identifier
- **`timepoint`** — Timepoint label (e.g. TP1, TP2)
- **`hearing_age`** — Hearing age
- Any **language development metrics** you use downstream (e.g. MCDI, EVT, PPVT, GFTA, etc.)

## Recordings

Create **`data/recordings/`** and place all **recordings (WAV files)** under it. Use this structure:

```
data/recordings/
  <child_id>/
    <timepoint>/
      <name>.wav      # Audio file
      <name>.its      # LENA diarized ITS file (same basename as the WAV)
```

For each recording, the WAV and its LENA diarized ITS file must share the **same name before the extension** (e.g. `record1.wav` and `record1.its`) so the pipeline can match them.

## Outputs from `scripts/run_pipeline.sh`

Running `bash scripts/run_pipeline.sh` (default `full`) or `bash scripts/run_pipeline.sh test` produces a sequence of intermediate artifacts and then generates bootstrap confidence intervals plus contamination-sweep plots. Optional second argument: space-separated 0-based HuBERT `hidden_states` indices (default **6 7 8**), e.g. `bash scripts/run_pipeline.sh full "5 6 7"`.

### Intermediate data products

1. `data/created/diarized_clips/`  
   Created by `src/data_extraction/chop_longform.py`. For each of the four speaker categories (`CHN`, `FAN`, `MAN`, `CXN`), the pipeline chops the input recordings (WAV + LENA ITS) into diarized speech segments and writes per-speaker segment files here.

2. `data/created/diarized_embeddings/`  
   Created by `src/data_extraction/embed_clips.py`. For each diarized segment, embeddings are extracted per 0-based HuBERT `hidden_states` index (default **6 7 8**); downstream steps aggregate across the chosen indices.

3. `data/created/embeddings_f0/`  
   Created by `src/data_extraction/extract_f0.py`. For each diarized clip, the script computes frame-level F0 across the clip and stores the per-clip mean (`mean_f0`), then pairs it with the corresponding embedding(s). Downstream, `generate_ci.py` averages those clip-level means within each `(child_id, timepoint)` to form `mean_mean_f0` (a mean of means). `generate_ci.py` expects this directory to already exist.

### Confidence-interval and sensitivity analysis outputs

4. `data/created/dist_CI/`  
   Created by `src/generate_ci.py` (called in a loop by `run_pipeline.sh`). The directory layout is:

   `data/created/dist_CI/{metric}_k{k}_n{n_bootstrap}_fan{fan_centroid_per_timepoint}_seed{seed}/contam{pct}pct/`

   where `metric` is `euclidean` or `l2` and `pct` is the contamination level in the sweep (`0..100%` for `full`, `0..10%` for `test`).

   Inside each `contam{pct}pct/` folder, `generate_ci.py` writes:
   - `{outcome}_{metric}_samples.csv`: all bootstrap draws for that outcome/metric (includes columns like `Intercept` and `beta_mean_distance_z`, plus additional model-selection and variance-explained stats).
   - `{outcome}_{metric}_predictor_per_tp.csv` (only when bootstrap results are available): mean distance aggregated to `(child_id, timepoint)` across bootstrap iterations; this is used to generate `metric_model_fits.png`.

5. `ci_stats.csv` (+ optional `ci_stats.xlsx`) in each `contam{pct}pct/` folder  
   Created by `src/analyze_ci.py` from the bootstrap draws in `*_samples.csv`. This file summarizes each statistic’s bootstrap mean and 95% confidence interval per outcome.

6. `metric_model_fits.png` in each `contam{pct}pct/` folder  
   Created by `src/analyze_ci.py` using the stored bootstrap coefficient samples together with per-(child,timepoint) distances. The figure shows, for each developmental outcome, the standardized relationship between distance (`Distance (z)`) and the outcome (`*_z`), with a fitted line and a pointwise 95% bootstrap CI band.

7. `contam_summary/` under each experiment directory  
   Created by `src/analyze_ci.py`. It contains:
   - `contam_sweep_data.csv`: one row per `(contam_pct, outcome, stat)` with bootstrap mean + CI.
   - a set of summary PNGs (e.g. `beta_mean_distance_z.png`, `beta_hearing_age_z.png`, `beta_mean_mean_f0_z.png`, `beta_mean_vocalization_length_z.png`, `delta_aic.png`, `pct_var_explained_mean_distance_z.png`, etc.) showing how each statistic changes across contamination.

The files in `data/example_plots/` are convenience copies of selected `contam_summary/` figures from our paper (contamination-sweep panels for a particular metric/sweep setting).

`metric_model_fits.png` is generated separately by `src/analyze_ci.py` in each `contam{pct}pct/` folder (not in `example_plots/`). Each panel plots the relationship between the standardized euclidean distance `Distance (z)` (x-axis; z-scored and shown with an inverted x-axis) and a developmental outcome in z-scores (y-axis): `Hearing age (z)`, `MB-CDI (z)`, `PPVT-4 (z)`, `EVT-2 (z)`, and `GFTA-2 (z)`.

Each colored marker is one `(child_id, timepoint)` observation, where `avg_distance` is averaged over bootstrap replicates. Marker shape encodes the timepoint order within a child (earlier vs later timepoints). The gray line is the fitted linear model (`Intercept_mean + beta_mean * x`), and the gray shaded band is a pointwise 95% bootstrap confidence interval derived from the stored bootstrap draws.