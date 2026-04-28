#!/usr/bin/env python3
"""
Compute distances from CHN speech embeddings to FAN centroid.

Exp 1: Aggregate to timepoint level (mean_distance + mean speech-feature covariates per child_id+timepoint).
  Dependent variable: mcdi_raw_wp (from metadata), z-scored.
  Predictors: hearing_age, mean_mean_f0, mean_vocalization_length, mean_mean_dB,
  mean_peak_dB, mean_utt_count, mean_utt_length, mean_distance (z-scored).
  Model 1: mcdi_raw_wp_z ~ hearing_age_z + speech covariates
  Model 2: mcdi_raw_wp_z ~ hearing_age_z + speech covariates + mean_distance_z
  Model 3: mcdi_raw_wp_z ~ hearing_age_z + speech covariates + mean_child_norm_z (child-level normalization)
  Model 4: mcdi_raw_wp_z ~ hearing_age_z + speech covariates + mean_distance_z + mean_child_norm_z

 
LR test and plots.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy import stats
from scipy.stats import chi2, t as t_dist
import statsmodels.formula.api as smf

SCRIPT_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = SCRIPT_DIR.parent / "data"
# All outputs are written under data/created/...
CREATED_DIR = DATA_DIR / "created"
DEFAULT_EMBEDDINGS_F0_ROOT = CREATED_DIR / "embeddings_f0"
# Default directory name suffixes (the part after embeddings_f0_{SOURCE}, e.g. _800_seed42).
DEFAULT_CHN_SUFFIX = "_800_seed42"
DEFAULT_FAN_SUFFIX = "_700_seed42"
DEFAULT_CXN_SUFFIX = "_500_seed42"
DEFAULT_MAN_SUFFIX = "_500_seed42"

# These dataset dirs are set in main() based on --f0-root and suffix args.
CHN_DIR = DEFAULT_EMBEDDINGS_F0_ROOT / f"embeddings_f0_CHN{DEFAULT_CHN_SUFFIX}"
FAN_DIR = DEFAULT_EMBEDDINGS_F0_ROOT / f"embeddings_f0_FAN{DEFAULT_FAN_SUFFIX}"
CXN_DIR = DEFAULT_EMBEDDINGS_F0_ROOT / f"embeddings_f0_CXN{DEFAULT_CXN_SUFFIX}"
MAN_DIR = DEFAULT_EMBEDDINGS_F0_ROOT / f"embeddings_f0_MAN{DEFAULT_MAN_SUFFIX}"
# Metadata: single table with all CLD + hearing_age; timepoint = TP.
PROCESSED_METADATA_PATH = DATA_DIR / "metadata" / "metadata.csv"
CLD_OPTIONS = ("mcdi_raw_wp", "evt_standard", "ppvt_standard", "gfta_standard", "hearing_age")
# Base output directory for dist_CI results (under data/created/)
DIST_CI_BASE = CREATED_DIR / "dist_CI"
PLOT_OUT_DIR = None  # set in main() to DIST_CI_BASE / f"seed{seed}_{metric}"
SPEECH_FEATURES = [
    "mean_f0",
    "vocalization_length",
    "mean_dB",
    "peak_dB",
    "utt_count",
    "utt_length",
]
MODEL_COMPARISONS = {
    "distance": {
        "formula1_terms": [
            "hearing_age_z",
            "mean_mean_f0_z",
            "mean_vocalization_length_z",
            "mean_mean_dB_z",
            "mean_peak_dB_z",
            "mean_utt_count_z",
            "mean_utt_length_z",
        ],
        "formula2_terms": [
            "hearing_age_z",
            "mean_mean_f0_z",
            "mean_vocalization_length_z",
            "mean_mean_dB_z",
            "mean_peak_dB_z",
            "mean_utt_count_z",
            "mean_utt_length_z",
            "mean_distance_z",
        ],
        "added_predictor": "mean_distance_z",
    },
    "childnorm": {
        "formula1_terms": [
            "hearing_age_z",
            "mean_mean_f0_z",
            "mean_vocalization_length_z",
            "mean_mean_dB_z",
            "mean_peak_dB_z",
            "mean_utt_count_z",
            "mean_utt_length_z",
        ],
        "formula2_terms": [
            "hearing_age_z",
            "mean_mean_f0_z",
            "mean_vocalization_length_z",
            "mean_mean_dB_z",
            "mean_peak_dB_z",
            "mean_utt_count_z",
            "mean_utt_length_z",
            "mean_child_norm_z",
        ],
        "added_predictor": "mean_child_norm_z",
    },
    "distance_childnorm": {
        "formula1_terms": [
            "hearing_age_z",
            "mean_mean_f0_z",
            "mean_vocalization_length_z",
            "mean_mean_dB_z",
            "mean_peak_dB_z",
            "mean_utt_count_z",
            "mean_utt_length_z",
            "mean_distance_z",
        ],
        "formula2_terms": [
            "hearing_age_z",
            "mean_mean_f0_z",
            "mean_vocalization_length_z",
            "mean_mean_dB_z",
            "mean_peak_dB_z",
            "mean_utt_count_z",
            "mean_utt_length_z",
            "mean_distance_z",
            "mean_child_norm_z",
        ],
        "added_predictor": "mean_child_norm_z",
    },
}


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """L2-normalize each row to unit length (for cosine geometry)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return x / norms


def _format_pct_for_path(pct: float) -> str:
    """Format a percentage for use in path names (e.g., 0 -> '0', 20.0 -> '20', 12.5 -> '12.5')."""
    try:
        val = float(pct)
    except Exception:
        return str(pct)
    if np.isfinite(val) and float(val).is_integer():
        return str(int(val))
    s = f"{val}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _dataset_dirs_from_f0_root(
    f0_root: Path,
    chn_suffix: str = DEFAULT_CHN_SUFFIX,
    fan_suffix: str = DEFAULT_FAN_SUFFIX,
    cxn_suffix: str = DEFAULT_CXN_SUFFIX,
    man_suffix: str = DEFAULT_MAN_SUFFIX,
) -> dict[str, Path]:
    """Build dataset directory paths from the given f0_root (embeddings_f0) and directory name suffixes."""
    root = Path(f0_root)
    return {
        "CHN_DIR": root / f"embeddings_f0_CHN{chn_suffix}",
        "FAN_DIR": root / f"embeddings_f0_FAN{fan_suffix}",
        "CXN_DIR": root / f"embeddings_f0_CXN{cxn_suffix}",
        "MAN_DIR": root / f"embeddings_f0_MAN{man_suffix}",
    }


def load_processed_metadata(path: Path) -> pd.DataFrame:
    """Load metadata.csv. One row per (child_id, timepoint); timepoint = TP."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {path}. Place metadata.csv at data/metadata/metadata.csv."
        )
    return pd.read_csv(path)


def load_chn_data(chn_dir: Path, metric: str, fan_centroid: np.ndarray) -> pd.DataFrame:
    """
    Load CHN samples.csv and embeddings.npy. Drop rows where speech features or hearing_age
    are NA. Compute per-clip distance of each embedding to fan_centroid.
    Returns clip-level DataFrame with child_id, timepoint, hearing_age, speech features,
    and distance.
    """
    samples_path = chn_dir / "samples.csv"
    embeddings_path = chn_dir / "embeddings.npy"
    if not samples_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(f"CHN data not found: {chn_dir}")

    df = pd.read_csv(samples_path)
    df = df.dropna(subset=[*SPEECH_FEATURES, "hearing_age"])
    # Exclude children with hearing_age = 0
    df = df[df["hearing_age"] != 0]
    if df.empty:
        return pd.DataFrame()

    embeddings = np.load(embeddings_path, allow_pickle=False)
    idx = df["embedding_row_idx"].values.astype(int)
    embs = embeddings[idx]  # (n_valid, dim)
    child_norm = np.linalg.norm(embs, axis=1)

    if metric in ("euclidean", "l2"):
        dists = np.linalg.norm(embs - fan_centroid, axis=1)
    elif metric == "cosine":
        embs_u = _l2_normalize_rows(embs)
        cn = np.linalg.norm(fan_centroid)
        if cn == 0:
            dists = np.full(embs.shape[0], np.nan)
        else:
            dists = 1 - np.dot(embs_u, fan_centroid) / cn
    else:
        dists = np.linalg.norm(embs - fan_centroid, axis=1)

    df = df.copy()
    df["distance"] = dists
    df["child_norm"] = child_norm
    return df


def apply_contamination(
    df_clips: pd.DataFrame,
    contam_pct: float,
    rng: np.random.Generator,
    contam_pools: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    Simulate contamination of CHN clips: replace contam_pct% of clips with FAN/MAN/CXN samples.

    If contam_pools is None or contam_pct <= 0, returns a copy unchanged.
    Otherwise: uniformly choose class (FAN, CXN, MAN), then uniformly sample a row from that
    class's pool; replace the CHN clip's distance and speech features with the
    pool row's values.
    child_id, timepoint, hearing_age are preserved so aggregation still attributes to the same
    child/timepoint.
    """
    if contam_pct <= 0:
        return df_clips.copy()
    if contam_pools is None or not contam_pools:
        return df_clips.copy()

    classes = [c for c in ("FAN", "CXN", "MAN") if c in contam_pools and len(contam_pools[c]) > 0]
    if not classes:
        return df_clips.copy()

    out = df_clips.copy()
    n = len(out)
    n_contam = int(round(n * contam_pct / 100.0))
    if n_contam <= 0:
        return out

    # positions in out to replace
    replace_pos = rng.choice(n, size=n_contam, replace=False)

    # choose contamination source class for each replaced row
    chosen_classes = rng.choice(classes, size=n_contam, replace=True)

    # work on numpy arrays for fast assignment
    dist_arr = out["distance"].to_numpy(copy=True)
    feat_arrays = {
        feat: out[feat].to_numpy(copy=True) for feat in SPEECH_FEATURES
    }
    child_norm_arr = out["child_norm"].to_numpy(copy=True)

    for cls in classes:
        mask = chosen_classes == cls
        m = mask.sum()
        if m == 0:
            continue

        pool = contam_pools[cls]
        donor_idx = rng.integers(0, len(pool), size=m)

        donor_dist = pool["distance"].to_numpy()[donor_idx]
        donor_feats = {
            feat: pool[feat].to_numpy()[donor_idx] for feat in SPEECH_FEATURES
        }
        donor_child_norm = pool["child_norm"].to_numpy()[donor_idx]

        target_pos = replace_pos[mask]
        dist_arr[target_pos] = donor_dist
        for feat in SPEECH_FEATURES:
            feat_arrays[feat][target_pos] = donor_feats[feat]
        child_norm_arr[target_pos] = donor_child_norm

    out["distance"] = dist_arr
    for feat in SPEECH_FEATURES:
        out[feat] = feat_arrays[feat]
    out["child_norm"] = child_norm_arr
    return out


def aggregate_to_timepoint(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate clip-level data to one row per (child_id, timepoint).
    - mean_distance: mean distance across clips in that timepoint
    - mean_* speech feature columns across clips in that timepoint
    """
    agg = df.groupby(["child_id", "timepoint"], as_index=False).agg(
        mean_mean_f0=("mean_f0", "mean"),
        mean_vocalization_length=("vocalization_length", "mean"),
        mean_mean_dB=("mean_dB", "mean"),
        mean_peak_dB=("peak_dB", "mean"),
        mean_utt_count=("utt_count", "mean"),
        mean_utt_length=("utt_length", "mean"),
        mean_distance=("distance", "mean"),
        mean_child_norm=("child_norm", "mean"),
    )
    return agg


# Number of FAN clips per timepoint used for centroid when using FAN_900 (rest go to contamination pool)
FAN_CENTROID_PER_TIMEPOINT = 200

# Maximum number of clips per contamination pool (FAN, CXN, MAN each capped individually)
CONTAMINATION_POOL_CAP = 500


def load_fan_centroid_and_pool_from_900(
    fan_900_dir: Path,
    metric: str,
    fan_centroid_per_timepoint: int = FAN_CENTROID_PER_TIMEPOINT,
    contamination_pool_cap: int = CONTAMINATION_POOL_CAP,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Load FAN centroid from first FAN_CENTROID_PER_TIMEPOINT rows per timepoint in FAN_900.
    Return (centroid, fan_contamination_pool_df) where fan_contamination_pool_df has columns
    speech features, distance (distance to centroid). Remaining FAN rows (after first
    200 per timepoint) form the FAN contamination pool.
    """
    samples_path = fan_900_dir / "samples.csv"
    embeddings_path = fan_900_dir / "embeddings.npy"
    if not samples_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(f"FAN_900 data not found: {fan_900_dir}")

    df = pd.read_csv(samples_path)
    df = df.dropna(subset=SPEECH_FEATURES)
    if df.empty:
        raise ValueError(f"No valid FAN_900 rows with required speech features in {fan_900_dir}")

    # First N per timepoint for centroid
    centroid_rows = df.groupby("timepoint", sort=False).head(fan_centroid_per_timepoint)
    centroid_idx = centroid_rows["embedding_row_idx"].values.astype(int)

    embeddings = np.load(embeddings_path, allow_pickle=False)
    centroid_embs = embeddings[centroid_idx]
    if metric == "cosine":
        centroid_embs = _l2_normalize_rows(centroid_embs)
    centroid = np.mean(centroid_embs, axis=0)

    # Remaining rows = FAN contamination pool; compute distance to centroid for each
    pool_idx = df.index.difference(centroid_rows.index)
    pool_df = df.loc[pool_idx].copy()
    if pool_df.empty:
        raise ValueError("FAN_900 has no rows left for contamination pool after taking 200 per timepoint.")

    pool_emb_idx = pool_df["embedding_row_idx"].values.astype(int)
    pool_embs = embeddings[pool_emb_idx]
    pool_child_norm = np.linalg.norm(pool_embs, axis=1)
    if metric in ("euclidean", "l2"):
        dists = np.linalg.norm(pool_embs - centroid, axis=1)
    elif metric == "cosine":
        pool_u = _l2_normalize_rows(pool_embs)
        cn = np.linalg.norm(centroid)
        if cn == 0:
            dists = np.full(pool_embs.shape[0], np.nan)
        else:
            dists = 1 - np.dot(pool_u, centroid) / cn
    else:
        dists = np.linalg.norm(pool_embs - centroid, axis=1)
    pool_df = pool_df[SPEECH_FEATURES].copy()
    pool_df["distance"] = dists
    pool_df["child_norm"] = pool_child_norm
    pool_df = pool_df.dropna(subset=[*SPEECH_FEATURES, "distance", "child_norm"])
    if len(pool_df) > contamination_pool_cap:
        pool_df = pool_df.head(contamination_pool_cap).copy()
    return centroid, pool_df


def load_contamination_pool(
    pool_dir: Path,
    fan_centroid: np.ndarray,
    metric: str,
    contamination_pool_cap: int = CONTAMINATION_POOL_CAP,
) -> pd.DataFrame:
    """
    Load a contamination pool (CXN or MAN): samples.csv + embeddings.npy, compute distance
    to fan_centroid for each row. Return DataFrame with speech feature columns + distance.
    """
    samples_path = pool_dir / "samples.csv"
    embeddings_path = pool_dir / "embeddings.npy"
    if not samples_path.exists() or not embeddings_path.exists():
        raise FileNotFoundError(f"Contamination pool data not found: {pool_dir}")

    df = pd.read_csv(samples_path)
    df = df.dropna(subset=SPEECH_FEATURES)
    if df.empty:
        return pd.DataFrame(columns=[*SPEECH_FEATURES, "distance"])

    embeddings = np.load(embeddings_path, allow_pickle=False)
    idx = df["embedding_row_idx"].values.astype(int)
    embs = embeddings[idx]
    child_norm = np.linalg.norm(embs, axis=1)
    if metric in ("euclidean", "l2"):
        dists = np.linalg.norm(embs - fan_centroid, axis=1)
    elif metric == "cosine":
        embs_u = _l2_normalize_rows(embs)
        cn = np.linalg.norm(fan_centroid)
        if cn == 0:
            dists = np.full(embs.shape[0], np.nan)
        else:
            dists = 1 - np.dot(embs_u, fan_centroid) / cn
    else:
        dists = np.linalg.norm(embs - fan_centroid, axis=1)
    out = df[SPEECH_FEATURES].copy()
    out["distance"] = dists
    out["child_norm"] = child_norm
    out = out.dropna(subset=[*SPEECH_FEATURES, "distance", "child_norm"])
    if len(out) > contamination_pool_cap:
        out = out.head(contamination_pool_cap).copy()
    return out


def zscore(series: pd.Series) -> pd.Series:
    """Z-score a series (mean 0, std 1)."""
    return (series - series.mean()) / series.std()


def _marginal_r2(res) -> float:
    """Marginal R²: variance explained by fixed effects. For OLS, equals R²."""
    if hasattr(res, "cov_re"):
        pred_fixed = res.fittedvalues
        var_fixed = np.var(pred_fixed)
        var_resid = res.scale
        try:
            var_re = float(res.cov_re.iloc[0, 0])
        except Exception:
            var_re = 0.0
        return var_fixed / (var_fixed + var_resid + var_re)
    return res.rsquared


def _pct_variance_explained(
    df: pd.DataFrame,
    dv_z_col: str,
    formula_parts: list[str],
    r2,
    use_mixed: bool,
) -> dict[str, float]:
    """Incremental marginal R² (drop-one): 100×ΔR² when dropping each predictor from the full model."""
    r2_full = _marginal_r2(r2)
    out = {}
    for name in formula_parts:
        reduced_parts = [p for p in formula_parts if p != name]
        rhs = " + ".join(reduced_parts)
        reduced_formula = f"{dv_z_col} ~ {rhs}"
        try:
            if use_mixed:
                m_reduced = smf.mixedlm(reduced_formula, df, groups=df["child_id"])
                r_reduced = m_reduced.fit(reml=False, method="powell")
            else:
                r_reduced = smf.ols(reduced_formula, data=df).fit()
            r2_reduced = _marginal_r2(r_reduced)
            delta_r2 = r2_full - r2_reduced
            out[name] = 100.0 * delta_r2 if delta_r2 >= 0 else 0.0
        except Exception:
            out[name] = np.nan
    return out


def _fit_models_hearing_age_and_extract_stats(
    df: pd.DataFrame,
    comparison: str,
) -> dict | None:
    """
    Fit mixed effects (z-scored DV) for hearing age with a requested model comparison.
    Returns same stat dict shape as _fit_models_and_extract_stats; hearing_age_z predictor stats are NaN.
    """
    comparison_cfg = MODEL_COMPARISONS.get(comparison, MODEL_COMPARISONS["distance"])
    df = df.copy()
    df["hearing_age_z"] = zscore(df["hearing_age"])
    df["mean_mean_f0_z"] = zscore(df["mean_mean_f0"])
    df["mean_vocalization_length_z"] = zscore(df["mean_vocalization_length"])
    df["mean_mean_dB_z"] = zscore(df["mean_mean_dB"])
    df["mean_peak_dB_z"] = zscore(df["mean_peak_dB"])
    df["mean_utt_count_z"] = zscore(df["mean_utt_count"])
    df["mean_utt_length_z"] = zscore(df["mean_utt_length"])
    df["mean_distance_z"] = zscore(df["mean_distance"])
    df["mean_child_norm_z"] = zscore(df["mean_child_norm"])

    formula1_terms = [t for t in comparison_cfg["formula1_terms"] if t != "hearing_age_z"]
    formula2_terms = [t for t in comparison_cfg["formula2_terms"] if t != "hearing_age_z"]
    formula1 = "hearing_age_z ~ " + " + ".join(formula1_terms)
    formula2 = "hearing_age_z ~ " + " + ".join(formula2_terms)
    try:
        m1 = smf.mixedlm(formula1, df, groups=df["child_id"])
        r1 = m1.fit(reml=False, method="powell")
        m2 = smf.mixedlm(formula2, df, groups=df["child_id"])
        r2 = m2.fit(reml=False, method="powell")
    except Exception:
        return None

    delta_llf_x2 = 2 * (r2.llf - r1.llf)
    df2 = getattr(r2, "df_modelwc", getattr(r2, "df_model", None))
    df1 = getattr(r1, "df_modelwc", getattr(r1, "df_model", None))
    df_diff = (df2 - df1) if (df2 is not None and df1 is not None) else 1
    p_lr = chi2.sf(delta_llf_x2, df_diff)
    delta_aic = r2.aic - r1.aic
    delta_bic = r2.bic - r1.bic

    var_explained = _pct_variance_explained(
        df, "hearing_age_z", formula2_terms, r2, use_mixed=True
    )
    out = {
        "Intercept": r2.params.get("Intercept", np.nan),
        "beta_mean_distance_z": r2.params.get("mean_distance_z", np.nan),
        "beta_mean_child_norm_z": r2.params.get("mean_child_norm_z", np.nan),
        "beta_hearing_age_z": np.nan,
        "beta_mean_mean_f0_z": r2.params.get("mean_mean_f0_z", np.nan),
        "beta_mean_vocalization_length_z": r2.params.get("mean_vocalization_length_z", np.nan),
        "beta_mean_mean_dB_z": r2.params.get("mean_mean_dB_z", np.nan),
        "beta_mean_peak_dB_z": r2.params.get("mean_peak_dB_z", np.nan),
        "beta_mean_utt_count_z": r2.params.get("mean_utt_count_z", np.nan),
        "beta_mean_utt_length_z": r2.params.get("mean_utt_length_z", np.nan),
        "delta_aic": delta_aic,
        "delta_bic": delta_bic,
        "AIC_model1": r1.aic,
        "AIC_model2": r2.aic,
        "BIC_model1": r1.bic,
        "BIC_model2": r2.bic,
        "delta_llf_x2": delta_llf_x2,
        "LR": delta_llf_x2,
        "p_lr": p_lr,
        "p_mean_distance_z": r2.pvalues.get("mean_distance_z", np.nan),
        "p_mean_child_norm_z": r2.pvalues.get("mean_child_norm_z", np.nan),
        "p_hearing_age_z": np.nan,
        "p_mean_mean_f0_z": r2.pvalues.get("mean_mean_f0_z", np.nan),
        "p_mean_vocalization_length_z": r2.pvalues.get("mean_vocalization_length_z", np.nan),
        "p_mean_mean_dB_z": r2.pvalues.get("mean_mean_dB_z", np.nan),
        "p_mean_peak_dB_z": r2.pvalues.get("mean_peak_dB_z", np.nan),
        "p_mean_utt_count_z": r2.pvalues.get("mean_utt_count_z", np.nan),
        "p_mean_utt_length_z": r2.pvalues.get("mean_utt_length_z", np.nan),
        "pct_var_explained_hearing_age_z": np.nan,
        "pct_var_explained_mean_mean_f0_z": var_explained.get("mean_mean_f0_z", np.nan),
        "pct_var_explained_mean_vocalization_length_z": var_explained.get("mean_vocalization_length_z", np.nan),
        "pct_var_explained_mean_mean_dB_z": var_explained.get("mean_mean_dB_z", np.nan),
        "pct_var_explained_mean_peak_dB_z": var_explained.get("mean_peak_dB_z", np.nan),
        "pct_var_explained_mean_utt_count_z": var_explained.get("mean_utt_count_z", np.nan),
        "pct_var_explained_mean_utt_length_z": var_explained.get("mean_utt_length_z", np.nan),
        "pct_var_explained_mean_distance_z": var_explained.get("mean_distance_z", np.nan),
        "pct_var_explained_mean_child_norm_z": var_explained.get("mean_child_norm_z", np.nan),
    }
    return out


def bootstrap_sample_clips(df_clips: pd.DataFrame, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Sample k clips (with replacement) per (child_id, timepoint) from clip-level data.
    Returns a DataFrame with the sampled clips (same columns as df_clips).
    """
    rows = []
    for (child_id, timepoint), grp in df_clips.groupby(["child_id", "timepoint"], as_index=False):
        n = len(grp)
        if n == 0:
            continue
        indices = rng.integers(0, n, size=k)
        sampled = grp.iloc[indices]
        rows.append(sampled)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _fit_models_and_extract_stats(
    df: pd.DataFrame,
    cld: str,
    dv_name: str,
    comparison: str,
) -> dict | None:
    """
    Fit Model 1 and Model 2, return dict of stats for bootstrap aggregation.
    Returns None if fit fails (e.g., mixed model non-convergence).
    """
    dv_z_col = dv_name + "_z"
    df = df.copy()
    df[dv_z_col] = zscore(df[dv_name])
    df["hearing_age_z"] = zscore(df["hearing_age"])
    df["mean_mean_f0_z"] = zscore(df["mean_mean_f0"])
    df["mean_vocalization_length_z"] = zscore(df["mean_vocalization_length"])
    df["mean_mean_dB_z"] = zscore(df["mean_mean_dB"])
    df["mean_peak_dB_z"] = zscore(df["mean_peak_dB"])
    df["mean_utt_count_z"] = zscore(df["mean_utt_count"])
    df["mean_utt_length_z"] = zscore(df["mean_utt_length"])
    df["mean_distance_z"] = zscore(df["mean_distance"])

    df["mean_child_norm_z"] = zscore(df["mean_child_norm"])
    comparison_cfg = MODEL_COMPARISONS.get(comparison, MODEL_COMPARISONS["distance"])
    formula1_terms = comparison_cfg["formula1_terms"]
    formula2_terms = comparison_cfg["formula2_terms"]
    formula1 = f"{dv_z_col} ~ " + " + ".join(formula1_terms)
    formula2 = f"{dv_z_col} ~ " + " + ".join(formula2_terms)

    use_mixed = cld == "mcdi_raw_wp"
    try:
        if use_mixed:
            m1 = smf.mixedlm(formula1, df, groups=df["child_id"])
            r1 = m1.fit(reml=False, method="powell")
            m2 = smf.mixedlm(formula2, df, groups=df["child_id"])
            r2 = m2.fit(reml=False, method="powell")
        else:
            r1 = smf.ols(formula1, data=df).fit()
            r2 = smf.ols(formula2, data=df).fit()
    except Exception:
        return None

    delta_llf_x2 = 2 * (r2.llf - r1.llf)  # LR statistic
    df2 = getattr(r2, "df_modelwc", getattr(r2, "df_model", None))
    df1 = getattr(r1, "df_modelwc", getattr(r1, "df_model", None))
    df_diff = (df2 - df1) if (df2 is not None and df1 is not None) else 1
    p_lr = chi2.sf(delta_llf_x2, df_diff)
    delta_aic = r2.aic - r1.aic   # Model 2 - Model 1 (negative = Model 2 better)
    delta_bic = r2.bic - r1.bic   # Model 2 - Model 1 (negative = Model 2 better)

    out = {
        "Intercept": r2.params.get("Intercept", np.nan),
        "beta_mean_distance_z": r2.params.get("mean_distance_z", np.nan),
        "beta_mean_child_norm_z": r2.params.get("mean_child_norm_z", np.nan),
        "beta_hearing_age_z": r2.params.get("hearing_age_z", np.nan),
        "beta_mean_mean_f0_z": r2.params.get("mean_mean_f0_z", np.nan),
        "beta_mean_vocalization_length_z": r2.params.get("mean_vocalization_length_z", np.nan),
        "beta_mean_mean_dB_z": r2.params.get("mean_mean_dB_z", np.nan),
        "beta_mean_peak_dB_z": r2.params.get("mean_peak_dB_z", np.nan),
        "beta_mean_utt_count_z": r2.params.get("mean_utt_count_z", np.nan),
        "beta_mean_utt_length_z": r2.params.get("mean_utt_length_z", np.nan),
        "delta_aic": delta_aic,
        "delta_bic": delta_bic,
        "AIC_model1": r1.aic,
        "AIC_model2": r2.aic,
        "BIC_model1": r1.bic,
        "BIC_model2": r2.bic,
        "delta_llf_x2": delta_llf_x2,
        "LR": delta_llf_x2,
        "p_lr": p_lr,
    }
    out["p_mean_distance_z"] = r2.pvalues.get("mean_distance_z", np.nan)
    out["p_mean_child_norm_z"] = r2.pvalues.get("mean_child_norm_z", np.nan)
    out["p_hearing_age_z"] = r2.pvalues.get("hearing_age_z", np.nan)
    out["p_mean_mean_f0_z"] = r2.pvalues.get("mean_mean_f0_z", np.nan)
    out["p_mean_vocalization_length_z"] = r2.pvalues.get("mean_vocalization_length_z", np.nan)
    out["p_mean_mean_dB_z"] = r2.pvalues.get("mean_mean_dB_z", np.nan)
    out["p_mean_peak_dB_z"] = r2.pvalues.get("mean_peak_dB_z", np.nan)
    out["p_mean_utt_count_z"] = r2.pvalues.get("mean_utt_count_z", np.nan)
    out["p_mean_utt_length_z"] = r2.pvalues.get("mean_utt_length_z", np.nan)

    # Incremental marginal R² (drop-one): % variance explained by each predictor in Model 2 (bootstrap CI)
    var_explained = _pct_variance_explained(df, dv_z_col, formula2_terms, r2, use_mixed)
    out["pct_var_explained_hearing_age_z"] = var_explained.get("hearing_age_z", np.nan)
    out["pct_var_explained_mean_mean_f0_z"] = var_explained.get("mean_mean_f0_z", np.nan)
    out["pct_var_explained_mean_vocalization_length_z"] = var_explained.get("mean_vocalization_length_z", np.nan)
    out["pct_var_explained_mean_mean_dB_z"] = var_explained.get("mean_mean_dB_z", np.nan)
    out["pct_var_explained_mean_peak_dB_z"] = var_explained.get("mean_peak_dB_z", np.nan)
    out["pct_var_explained_mean_utt_count_z"] = var_explained.get("mean_utt_count_z", np.nan)
    out["pct_var_explained_mean_utt_length_z"] = var_explained.get("mean_utt_length_z", np.nan)
    out["pct_var_explained_mean_distance_z"] = var_explained.get("mean_distance_z", np.nan)
    out["pct_var_explained_mean_child_norm_z"] = var_explained.get("mean_child_norm_z", np.nan)
    return out


def _run_bootstrap_experiment(
    df_clips: pd.DataFrame,
    df_dv: pd.DataFrame,
    df_age: pd.DataFrame,
    cld: str,
    args,
    comparison: str,
    out_dir: Path,
    contam_pools: dict[str, pd.DataFrame] | None = None,
) -> None:
    """
    Bootstrap k clips per timepoint n_bootstrap times; report 95% CI and % non-sig.
    If contam_pools is not None and args.contam_pct > 0, replace contam_pct% of sampled
    CHN clips with FAN/MAN/CXN pool samples (distance + speech covariates) each iteration.
    """
    dv_name = cld
    k = args.k
    n_bootstrap = args.n_bootstrap
    n_samples = len(df_clips)
    if n_samples > 0:
        k = min(k, n_samples)
        n_bootstrap = min(n_bootstrap, n_samples)
    contam_pct = getattr(args, "contam_pct", 0.0) or 0.0
    rng = np.random.default_rng(args.bootstrap_seed)

    stat_keys = [
        "Intercept",
        "beta_mean_distance_z",
        "beta_mean_child_norm_z",
        "beta_hearing_age_z",
        "beta_mean_mean_f0_z",
        "beta_mean_vocalization_length_z",
        "beta_mean_mean_dB_z",
        "beta_mean_peak_dB_z",
        "beta_mean_utt_count_z",
        "beta_mean_utt_length_z",
        "delta_aic",
        "delta_bic",
        "AIC_model1",
        "AIC_model2",
        "BIC_model1",
        "BIC_model2",
        "delta_llf_x2",
        "LR",
        "p_lr",
        "p_mean_distance_z",
        "p_mean_child_norm_z",
        "p_hearing_age_z",
        "p_mean_mean_f0_z",
        "p_mean_vocalization_length_z",
        "p_mean_mean_dB_z",
        "p_mean_peak_dB_z",
        "p_mean_utt_count_z",
        "p_mean_utt_length_z",
        "pct_var_explained_hearing_age_z",
        "pct_var_explained_mean_mean_f0_z",
        "pct_var_explained_mean_vocalization_length_z",
        "pct_var_explained_mean_mean_dB_z",
        "pct_var_explained_mean_peak_dB_z",
        "pct_var_explained_mean_utt_count_z",
        "pct_var_explained_mean_utt_length_z",
        "pct_var_explained_mean_distance_z",
        "pct_var_explained_mean_child_norm_z",
    ]
    collected = {key: [] for key in stat_keys}
    # Average distance (and speech covariates) per (child_id, timepoint) per bootstrap
    collected_avg_distance_per_timepoint: list[pd.DataFrame] = []

    is_hearing_age = cld == "hearing_age"

    for b in tqdm(range(n_bootstrap), desc=f"Bootstrap {dv_name}", leave=True):
        df_sampled = bootstrap_sample_clips(df_clips, k, rng)
        if df_sampled.empty:
            continue
        if contam_pct > 0 and contam_pools:
            df_sampled = apply_contamination(df_sampled, contam_pct, rng, contam_pools)
        df_chn = aggregate_to_timepoint(df_sampled)
        df_chn = df_chn.copy()
        df_chn["bootstrap_idx"] = b
        collected_avg_distance_per_timepoint.append(df_chn)

        if is_hearing_age:
            df = df_chn.merge(df_age, on=["child_id", "timepoint"], how="inner")
            df = df.dropna(
                subset=[
                    "hearing_age",
                    "mean_mean_f0",
                    "mean_vocalization_length",
                    "mean_mean_dB",
                    "mean_peak_dB",
                    "mean_utt_count",
                    "mean_utt_length",
                    "mean_distance",
                    "mean_child_norm",
                ]
            )
        else:
            df = df_dv.merge(
                df_age,
                left_on=["child_id", "timepoint"],
                right_on=["child_id", "timepoint"],
                how="inner",
                suffixes=("_dv", ""),
            )
            df = df.drop(columns=["child_id_dv"], errors="ignore")
            df = df.merge(df_chn, on=["child_id", "timepoint"], how="inner")
            df = df.dropna(
                subset=[
                    dv_name,
                    "hearing_age",
                    "mean_mean_f0",
                    "mean_vocalization_length",
                    "mean_mean_dB",
                    "mean_peak_dB",
                    "mean_utt_count",
                    "mean_utt_length",
                    "mean_distance",
                    "mean_child_norm",
                ]
            )

        if len(df) < 4:
            continue

        if is_hearing_age:
            stats_dict = _fit_models_hearing_age_and_extract_stats(df, comparison=comparison)
        else:
            stats_dict = _fit_models_and_extract_stats(df, cld, dv_name, comparison=comparison)
        if stats_dict is None:
            continue
        for key in stat_keys:
            collected[key].append(stats_dict[key])

    n_ok = len(collected["delta_llf_x2"])
    print(f"\n{'='*60}")
    print(f"Bootstrap results for {dv_name} [{comparison}] (k={k}, n_bootstrap={n_bootstrap}, n_ok={n_ok})")
    print(f"{'='*60}")

    if n_ok == 0:
        print("  No successful bootstrap samples.")
        return

    alpha = 0.05
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)

    for key in stat_keys:
        arr = np.array(collected[key])
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        q_lo = np.nanpercentile(arr, lo)
        q_hi = np.nanpercentile(arr, hi)
        mean_val = np.nanmean(arr)
        print(f"\n  {key}:")
        print(f"    mean = {mean_val:.4f}, 95% CI = [{q_lo:.4f}, {q_hi:.4f}]")

    # Percent of bootstrap samples where we DON'T get significant results (p > 0.05)
    sig_cutoff = 0.05
    pct_nonsig = {}
    pct_nonsig["LR_test"] = 100 * np.mean(np.array(collected["p_lr"]) > sig_cutoff)
    pct_nonsig["mean_distance_z"] = 100 * np.mean(np.array(collected["p_mean_distance_z"]) > sig_cutoff)
    pct_nonsig["mean_child_norm_z"] = 100 * np.mean(np.array(collected["p_mean_child_norm_z"]) > sig_cutoff)
    pct_nonsig["mean_mean_f0_z"] = 100 * np.mean(np.array(collected["p_mean_mean_f0_z"]) > sig_cutoff)
    pct_nonsig["hearing_age_z"] = 100 * np.mean(np.array(collected["p_hearing_age_z"]) > sig_cutoff)

    print(f"\n  Percent of bootstrap samples with NON-significant result (p > 0.05):")
    for name, pct in pct_nonsig.items():
        print(f"    {name}: {pct:.1f}%")

    # We intentionally do NOT write a separate `{dv_name}_{metric}_summary.csv` artifact.
    # Downstream aggregation (see analyze_ci.py) derives summary stats directly from the
    # `{dv_name}_{metric}_samples.csv` bootstrap draws.
    out_dir.mkdir(parents=True, exist_ok=True)
    metric = getattr(args, "metric", "euclidean")

    # Save full bootstrap samples (one row per iteration) so CIs/plots can be regenerated without re-running
    samples_df = pd.DataFrame({key: collected[key] for key in stat_keys})
    samples_path = out_dir / f"{dv_name}_{metric}_samples.csv"
    samples_df.to_csv(samples_path, index=False)
    print(f"  Bootstrap samples (all iterations) saved to {samples_path}")

    # Mean distance per (child_id, timepoint) across bootstrap iterations for metric_model_fits plots.
    if collected_avg_distance_per_timepoint:
        predictor_col = "mean_distance"
        if MODEL_COMPARISONS[comparison]["added_predictor"] == "mean_child_norm_z":
            predictor_col = "mean_child_norm"
        pred_per_tp = pd.concat(collected_avg_distance_per_timepoint, ignore_index=True)
        pred_per_tp = pred_per_tp.groupby(["child_id", "timepoint"], as_index=False)[predictor_col].mean()
        pred_per_tp = pred_per_tp.rename(columns={predictor_col: "predictor_value"})
        pred_per_tp_path = out_dir / f"{dv_name}_{metric}_predictor_per_tp.csv"
        pred_per_tp.to_csv(pred_per_tp_path, index=False)
        print(f"  Avg predictor per (child_id, timepoint) saved to {pred_per_tp_path}")


def main():
    parser = argparse.ArgumentParser(
        description="CHN embedding distance to FAN centroid; predict CLD from hearing_age, f0, distance."
    )
    parser.add_argument(
        "--f0-root",
        type=Path,
        default=DEFAULT_EMBEDDINGS_F0_ROOT,
        dest="f0_root",
        help=(
            "Root directory containing the embeddings_f0 outputs. "
            "Defaults to data/created/embeddings_f0."
        ),
    )
    parser.add_argument(
        "--chn-suffix",
        type=str,
        default=DEFAULT_CHN_SUFFIX,
        metavar="SUFFIX",
        help=f"Suffix for CHN dir name (after embeddings_f0_CHN). Default: {DEFAULT_CHN_SUFFIX!r}.",
    )
    parser.add_argument(
        "--fan-suffix",
        type=str,
        default=DEFAULT_FAN_SUFFIX,
        metavar="SUFFIX",
        help=f"Suffix for FAN dir name (after embeddings_f0_FAN). Default: {DEFAULT_FAN_SUFFIX!r}.",
    )
    parser.add_argument(
        "--cxn-suffix",
        type=str,
        default=DEFAULT_CXN_SUFFIX,
        metavar="SUFFIX",
        help=f"Suffix for CXN dir name (after embeddings_f0_CXN). Default: {DEFAULT_CXN_SUFFIX!r}.",
    )
    parser.add_argument(
        "--man-suffix",
        type=str,
        default=DEFAULT_MAN_SUFFIX,
        metavar="SUFFIX",
        help=f"Suffix for MAN dir name (after embeddings_f0_MAN). Default: {DEFAULT_MAN_SUFFIX!r}.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DIST_CI_BASE,
        help=(
            "Root output directory for dist_CI results. "
            "Defaults to data/created/dist_CI."
        ),
    )
    parser.add_argument(
        "--cld",
        type=str,
        choices=[*CLD_OPTIONS, "all", "None"],
        default="all",
        help="Dependent variable: mcdi_raw_wp, evt_standard/ppvt_standard/gfta_standard, hearing_age (mixed model DV), or 'all'/'None' for all.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["euclidean", "l2", "cosine"],
        default="euclidean",
        help="Distance metric (default: euclidean).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=200,
        help="Number of clips to sample (with replacement) per (child_id, timepoint) in each bootstrap iteration. Used for bootstrap CI analysis.",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap samples for 95%% CI (default: 1000).",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=42,
        help="Random seed for bootstrap sampling.",
    )
    parser.add_argument(
        "--contam-pct",
        type=float,
        default=0.0,
        metavar="PCT",
        help="Contamination (%%): replace this fraction of CHN clips with FAN/MAN/CXN samples (uniform over class, then uniform within pool). 0 = off (default).",
    )
    parser.add_argument(
        "--fan-centroid-per-timepoint",
        type=int,
        default=FAN_CENTROID_PER_TIMEPOINT,
        help=(
            "Number of FAN clips per timepoint used to compute the centroid. "
            f"Default: {FAN_CENTROID_PER_TIMEPOINT}."
        ),
    )
    parser.add_argument(
        "--contam-pool-cap",
        type=int,
        default=CONTAMINATION_POOL_CAP,
        help=(
            "Maximum number of clips per contamination pool (FAN, CXN, MAN each capped individually). "
            f"Default: {CONTAMINATION_POOL_CAP}."
        ),
    )

    args = parser.parse_args()

    metric = getattr(args, "metric", "euclidean")
    seed = getattr(args, "bootstrap_seed", 42)
    contam_pct = getattr(args, "contam_pct", 0.0) or 0.0
    fan_centroid_per_timepoint = getattr(args, "fan_centroid_per_timepoint", FAN_CENTROID_PER_TIMEPOINT)
    contamination_pool_cap = getattr(args, "contam_pool_cap", CONTAMINATION_POOL_CAP)
    k = getattr(args, "k", 200)
    n_bootstrap = getattr(args, "n_bootstrap", 1000)

    global CHN_DIR, FAN_DIR, CXN_DIR, MAN_DIR, PLOT_OUT_DIR
    # Parent folder keyed by the core experiment settings; contains one subfolder per contamination level.
    parent_folder = (
        Path(args.out_root)
        / f"{metric}_k{k}_n{n_bootstrap}_fan{fan_centroid_per_timepoint}_seed{seed}"
    )
    contam_label = _format_pct_for_path(contam_pct)
    PLOT_OUT_DIR = parent_folder / f"contam{contam_label}pct"

    dirs = _dataset_dirs_from_f0_root(
        args.f0_root,
        chn_suffix=args.chn_suffix,
        fan_suffix=args.fan_suffix,
        cxn_suffix=args.cxn_suffix,
        man_suffix=args.man_suffix,
    )
    CHN_DIR = dirs["CHN_DIR"]
    FAN_DIR = dirs["FAN_DIR"]
    CXN_DIR = dirs["CXN_DIR"]
    MAN_DIR = dirs["MAN_DIR"]

    print(
        "Loading FAN centroid "
        f"(FAN_900: first {fan_centroid_per_timepoint} per timepoint)..."
    )
    fan_centroid, fan_pool = load_fan_centroid_and_pool_from_900(
        FAN_DIR,
        metric=args.metric,
        fan_centroid_per_timepoint=fan_centroid_per_timepoint,
        contamination_pool_cap=contamination_pool_cap,
    )
    print(
        f"  FAN centroid shape: {fan_centroid.shape} "
        f"(from first {fan_centroid_per_timepoint} per timepoint in {FAN_DIR.name})"
    )

    contam_pools = None
    if contam_pct > 0:
        print(f"  FAN pool size: {len(fan_pool)}")
        cxn_pool = load_contamination_pool(CXN_DIR, fan_centroid, args.metric, contamination_pool_cap=contamination_pool_cap)
        man_pool = load_contamination_pool(MAN_DIR, fan_centroid, args.metric, contamination_pool_cap=contamination_pool_cap)
        print(f"  CXN pool size: {len(cxn_pool)}; MAN pool size: {len(man_pool)}")
        contam_pools = {"FAN": fan_pool, "CXN": cxn_pool, "MAN": man_pool}

    print("Loading CHN data and computing distances...")
    df_clips = load_chn_data(CHN_DIR, metric=args.metric, fan_centroid=fan_centroid)
    if df_clips.empty:
        raise SystemExit("No CHN rows after dropping NA in required speech features + hearing_age.")

    print(f"  Loaded {len(df_clips)} clip-level rows.")

    cld_list = list(CLD_OPTIONS) if args.cld in ("all", "None") else [args.cld]

    meta = load_processed_metadata(PROCESSED_METADATA_PATH)
    df_age = meta[["child_id", "timepoint", "hearing_age"]].dropna(subset=["hearing_age"])

    for cld in cld_list:
        args.cld = cld
        dv_name = cld
        df_dv = df_age if cld == "hearing_age" else meta[["child_id", "timepoint", dv_name]].dropna(subset=[dv_name])
        for comparison in MODEL_COMPARISONS:
            comp_out_dir = PLOT_OUT_DIR / comparison
            _run_bootstrap_experiment(
                df_clips,
                df_dv,
                df_age,
                cld,
                args,
                comparison=comparison,
                out_dir=comp_out_dir,
                contam_pools=contam_pools,
            )


if __name__ == "__main__":
    main()