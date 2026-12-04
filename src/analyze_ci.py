#!/usr/bin/env python3
"""
Analyze dist_CI outputs produced by `generate_ci.py`.

Current dist_CI layout (generate_ci.py):
  data/created/dist_CI/{metric}_k{k}_n{n_bootstrap}_fan{fan_per_tp}_seed{seed}/
    contam{pct}pct/
        {outcome}_{metric}_samples.csv
        {outcome}_{metric}_predictor_per_tp.csv  # mean predictor per (child_id, timepoint) for metric_model_fits

This script:
1) Aggregates per-outcome `*_samples.csv` bootstrap draws into `ci_stats.csv`
   (and optional `ci_stats.xlsx`) inside each `contam*pct/` folder. Intervals:
   95% (`ci_lo`, `ci_hi`), 99% (`ci_lo_99`, `ci_hi_99`), 99.9% (`ci_lo_999`, `ci_hi_999`).
2) Runs a contamination sweep for a given experiment folder (metric/seed/k/n/fan),
   plotting key stats and writing one combined CSV.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent / "data"
CREATED_DIR = DATA_DIR / "created"
DIST_CI = CREATED_DIR / "dist_CI"
PROCESSED_METADATA_PATH = DATA_DIR / "metadata" / "metadata.csv"

# Keep consistent with generate_ci.py (CLD_OPTIONS), which also bootstraps hearing_age as an outcome.
CLD_OUTCOMES = ("mcdi_raw_wp", "ppvt_standard", "evt_standard", "gfta_standard")
OUTCOMES = ("hearing_age", *CLD_OUTCOMES)
OUTCOME_DISPLAY = {
    "hearing_age": "Hearing Age (z)",
    "mcdi_raw_wp": "MB-CDI (z)",
    "ppvt_standard": "PPVT-4 (z)",
    "evt_standard": "EVT-2 (z)",
    "gfta_standard": "GFTA-2 (z)",
}
OUTCOME_COL_ORDER = OUTCOMES


def outcomes_for_analysis(ages_only: bool) -> tuple[str, ...]:
    """Outcomes to aggregate: CLD scores only for the ages-only run, otherwise hearing age too."""
    return CLD_OUTCOMES if ages_only else OUTCOMES

# Stats/plots for the distance predictor (single nested-model comparison in generate_ci.py).
SWEEP_PREDICTOR = {
    "predictor_beta_stat": "beta_mean_distance_z",
    "predictor_p_stat": "p_mean_distance_z",
    "predictor_pct_var_stat": "pct_var_explained_mean_distance_z",
    "predictor_label": "Mean distance",
}

# Match the visual style used in metric_model_fits.png
PANEL_COLORS = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]
TP_MARKERS = ["o", "^", "s", "D", "p", "h"]

def table_sections() -> list[tuple[str, list[tuple[str, str]]]]:
    """Template table sections for summary tables."""
    fixed_effects = [
        ("beta_mean_distance_z", "Mean distance (β)"),
        ("beta_hearing_age_z", "Hearing age (β)"),
        ("beta_mean_mean_f0_z", "Mean mean F0 (β)"),
        ("beta_mean_vocalization_length_z", "Mean vocalization length (β)"),
    ]
    var_explained = [
        ("pct_var_explained_hearing_age_z", "Hearing age (%)"),
        ("pct_var_explained_mean_mean_f0_z", "Mean mean F0 (%)"),
        ("pct_var_explained_mean_vocalization_length_z", "Mean vocalization length (%)"),
        ("pct_var_explained_mean_distance_z", "Mean distance (%)"),
    ]
    return [
        ("Fixed-effect coefficients:", fixed_effects),
        ("Model comparison:", [
            ("delta_aic", "ΔAIC"),
            ("delta_bic", "ΔBIC"),
            ("LR", "Likelihood-ratio statistic"),
            ("p_lr", "LR test p"),
        ]),
        ("Incremental variance explained:", var_explained),
    ]


def metric_stats() -> list[tuple[str, str]]:
    """Stats/plots for contamination sweep."""
    return [
        ("beta_mean_distance_z", "Beta (mean distance)"),
        ("beta_hearing_age_z", "Hearing age (β)"),
        ("beta_mean_mean_f0_z", "Mean mean F0 (β)"),
        ("beta_mean_vocalization_length_z", "Mean vocalization length (β)"),
        ("delta_aic", "Delta AIC"),
        ("LR", "LLR"),
        ("p_lr", "LR test p"),
        ("pct_var_explained_hearing_age_z", "Hearing age % variance explained"),
        ("pct_var_explained_mean_mean_f0_z", "Mean mean F0 % variance explained"),
        (
            "pct_var_explained_mean_vocalization_length_z",
            "Mean vocalization length % variance explained",
        ),
        ("pct_var_explained_mean_distance_z", "Mean distance % variance explained"),
    ]


# Model 2 (hearing + speech + distance) vs Model 3 (chrono + speech + distance) on CLD_OUTCOMES.
# Recorded at 0% contamination only; excluded from the contam sweep plots below.
AGE_MODEL_COMPARISON_STATS = [
    ("delta_aic_chrono_vs_hearing", "ΔAIC (chrono − hearing, Model 3 vs 2)"),
    ("AIC_model2_hearing", "AIC Model 2 (hearing + distance)"),
    ("AIC_model3_chrono", "AIC Model 3 (chrono + distance)"),
    (
        "pct_var_explained_hearing_age_z_model2",
        "Hearing age % variance explained (Model 2)",
    ),
    (
        "pct_var_explained_chronological_age_z_model3",
        "Chronological age % variance explained (Model 3)",
    ),
]
AGE_MODEL_COMPARISON_PLOT_STATS = [
    "delta_aic_chrono_vs_hearing",
    "pct_var_explained_hearing_age_z_model2",
    "pct_var_explained_chronological_age_z_model3",
]


EXPERIMENT_DIR_PATTERN = re.compile(
    r"^(?P<metric>euclidean|l2)_k(?P<k>\d+)_n(?P<n_bootstrap>\d+)_fan(?P<fan>\d+)_seed(?P<seed>\d+)$"
)

SUMMARY_FILE_PATTERN = re.compile(r"^(?P<outcome>.+)_(?P<metric>euclidean|l2)_summary\.csv$")
SAMPLES_FILE_PATTERN = re.compile(r"^(?P<outcome>.+)_(?P<metric>euclidean|l2)_samples\.csv$")

# Equal-tailed bootstrap percentile CIs: (confidence %, column suffix for ci_lo/ci_hi extras).
# 95% bounds are also written as `ci_lo` / `ci_hi` for backward compatibility with plots and loaders.
CI_LEVEL_SPECS: tuple[tuple[float, str], ...] = (
    (95.0, "95"),
    (99.0, "99"),
    (99.9, "999"),
)


def _equal_tailed_percentile_bounds(confidence_pct: float) -> tuple[float, float]:
    """Return (lower_percentile, upper_percentile) for an equal-tailed `confidence_pct`% interval."""
    alpha = 1.0 - confidence_pct / 100.0
    return 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)


def _stat_gets_significance_stars(stat: str) -> bool:
    """Only annotate inferential stats (H0 = 0); skip p-values and raw model fit indices."""
    s = str(stat)
    if s.startswith("p_") or s.startswith("AIC_") or s.startswith("BIC_"):
        return False
    return True


def _null_hypothesis(stat: str) -> float:
    """Null value for bootstrap CI significance stars (stats2 / ci_stats.csv)."""
    return 0.0


def _ci_excludes_null(ci_lo, ci_hi, null: float) -> bool:
    """True when the equal-tailed interval does not contain `null` (null strictly outside)."""
    if pd.isna(ci_lo) or pd.isna(ci_hi):
        return False
    lo, hi = float(ci_lo), float(ci_hi)
    return lo > null or hi < null


def _significance_stars(
    stat: str,
    ci_lo,
    ci_hi,
    ci_lo_99,
    ci_hi_99,
    ci_lo_999,
    ci_hi_999,
) -> str:
    """
    Stars when bootstrap CIs exclude the null: * (95%), ** (99%), *** (99.9%).
    Uses the strictest level that excludes the null (H0 = 0 for inferential stats).
    """
    if not _stat_gets_significance_stars(stat):
        return ""
    null = _null_hypothesis(stat)
    if _ci_excludes_null(ci_lo_999, ci_hi_999, null):
        return "***"
    if _ci_excludes_null(ci_lo_99, ci_hi_99, null):
        return "**"
    if _ci_excludes_null(ci_lo, ci_hi, null):
        return "*"
    return ""


def _format_mean_with_sig(mean, sig: str) -> str:
    """Display mean (2 dp) with optional significance stars appended."""
    if pd.isna(mean):
        return sig or ""
    base = f"{float(mean):.2f}"
    return f"{base}{sig}" if sig else base


def _parse_mean_from_ci_stats(val) -> float:
    """Parse `mean` from ci_stats.csv (numeric or '0.34**' display form)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().rstrip("*")
    if not s:
        return np.nan
    return float(s)


def _read_ci_stats_csv(path: Path) -> pd.DataFrame:
    """Load ci_stats.csv and ensure a numeric `mean` column for plotting/loaders."""
    df = pd.read_csv(path)
    if "mean" in df.columns:
        df = df.copy()
        df["mean"] = df["mean"].map(_parse_mean_from_ci_stats)
    return df


# ----- Aggregation (from agg_stats) -----

def find_bootstrap_csvs(folder: Path, outcome: str) -> list[tuple[Path, int]]:
    """
    Legacy helper kept for backward-compatibility; no longer used for current dist_CI layout.

    In the current pipeline, `generate_ci.py` writes `{outcome}_{metric}_samples.csv` files
    (one per outcome) inside `contam*pct/` folders. Aggregation is handled by
    `collect_outcome_summaries()`.
    """
    return []


def parse_experiment_dir_name(name: str) -> dict | None:
    """Parse experiment directory name produced by generate_ci.py."""
    m = EXPERIMENT_DIR_PATTERN.match(name)
    if not m:
        return None
    d = m.groupdict()
    return {
        "metric": d["metric"],
        "k": int(d["k"]),
        "n_bootstrap": int(d["n_bootstrap"]),
        "fan": int(d["fan"]),
        "seed": int(d["seed"]),
    }


def parse_contam_dir_name(name: str) -> float | None:
    """Parse contam folder name like 'contam0pct' or 'contam12.5pct'."""
    m = re.match(r"^contam([0-9.]+)pct$", name)
    if not m:
        return None
    return float(m.group(1))


def collect_outcome_summaries(contam_folder: Path) -> pd.DataFrame:
    """
    Read all `{outcome}_{metric}_samples.csv` files inside a contam folder and return long
    DataFrame with columns: outcome, stat, mean, ci_lo, ci_hi (95%), ci_lo_99, ci_hi_99,
    ci_lo_999, ci_hi_999.

    This intentionally avoids depending on `{outcome}_{metric}_summary.csv`, which is no longer
    written by `generate_ci.py`.
    """
    extra_ci_cols = [c for _, suf in CI_LEVEL_SPECS for c in (f"ci_lo_{suf}", f"ci_hi_{suf}") if suf != "95"]
    empty_cols = ["outcome", "stat", "mean", "ci_lo", "ci_hi"] + extra_ci_cols
    rows = []
    for f in sorted(contam_folder.glob("*_samples.csv")):
        m = SAMPLES_FILE_PATTERN.match(f.name)
        if not m:
            continue
        outcome = m.group("outcome")
        df_samples = pd.read_csv(f)
        if df_samples.empty:
            continue
        # One row per stat column
        for col in df_samples.columns:
            s = pd.to_numeric(df_samples[col], errors="coerce")
            s = s[np.isfinite(s)]
            if len(s) == 0:
                continue
            row: dict = {
                "outcome": outcome,
                "stat": str(col),
                "mean": float(np.nanmean(s)),
            }
            for conf_pct, suf in CI_LEVEL_SPECS:
                lo_p, hi_p = _equal_tailed_percentile_bounds(conf_pct)
                lo_v = float(np.nanpercentile(s, lo_p))
                hi_v = float(np.nanpercentile(s, hi_p))
                if suf == "95":
                    row["ci_lo"] = lo_v
                    row["ci_hi"] = hi_v
                else:
                    row[f"ci_lo_{suf}"] = lo_v
                    row[f"ci_hi_{suf}"] = hi_v
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=empty_cols)
    out = pd.DataFrame(rows)
    return out[empty_cols]


def folder_to_experiment(folder_name: str) -> str:
    name = folder_name.lower()
    if "euclidean" in name:
        metric = "euclidean"
    elif "l2" in name and "euclidean" not in name:
        metric = "l2"
    else:
        metric = folder_name
    if "speech" in name and metric in ("euclidean", "l2"):
        return f"{metric} speech"
    return metric


def _format_cell(
    mean,
    ci_lo,
    ci_hi,
    ci_lo_99=None,
    ci_hi_99=None,
    ci_lo_999=None,
    ci_hi_999=None,
) -> str:
    """Format mean plus 95% / 99% / 99.9% intervals when present, else mean only."""
    mean_str = "" if pd.isna(mean) else str(mean)
    parts = []
    if pd.notna(ci_lo) and pd.notna(ci_hi):
        parts.append(f"95% [{ci_lo}, {ci_hi}]")
    if ci_lo_99 is not None and ci_hi_99 is not None and pd.notna(ci_lo_99) and pd.notna(ci_hi_99):
        parts.append(f"99% [{ci_lo_99}, {ci_hi_99}]")
    if ci_lo_999 is not None and ci_hi_999 is not None and pd.notna(ci_lo_999) and pd.notna(ci_hi_999):
        parts.append(f"99.9% [{ci_lo_999}, {ci_hi_999}]")
    if parts:
        return f"{mean_str}  " + "  ".join(parts)
    return mean_str


def zscore(series: pd.Series) -> pd.Series:
    """Z-score a series (mean 0, std 1)."""
    s = pd.to_numeric(series, errors="coerce")
    return (s - s.mean()) / s.std()


def load_processed_metadata(path: Path) -> pd.DataFrame:
    """Load metadata.csv (one row per child_id × timepoint)."""
    if not path.is_file():
        raise FileNotFoundError(f"Metadata not found: {path}")
    return pd.read_csv(path)


def build_experiment_table(
    df: pd.DataFrame,
    experiment: str,
) -> pd.DataFrame | None:
    """Build template-style table for one experiment: Statistic column + MB-CDI, PPVT-4, EVT-2, GFTA-2."""
    sub = df.loc[df["experiment"] == experiment]
    if sub.empty:
        return None
    lookup_cols = ["mean", "ci_lo", "ci_hi", "ci_lo_99", "ci_hi_99", "ci_lo_999", "ci_hi_999"]
    lookup_cols = [c for c in lookup_cols if c in sub.columns]
    lookup = sub.groupby(["stat", "outcome"])[lookup_cols].first()
    table_rows = []
    for section_header, stat_rows in table_sections():
        table_rows.append({"Statistic": section_header, **{OUTCOME_DISPLAY[o]: "" for o in OUTCOME_COL_ORDER}})
        for stat_key, display_name in stat_rows:
            row = {"Statistic": display_name}
            for outcome in OUTCOME_COL_ORDER:
                key = (stat_key, outcome)
                if key in lookup.index:
                    r = lookup.loc[key]
                    kw = {
                        "mean": r["mean"],
                        "ci_lo": r["ci_lo"],
                        "ci_hi": r["ci_hi"],
                    }
                    if "ci_lo_99" in r.index:
                        kw["ci_lo_99"] = r["ci_lo_99"]
                        kw["ci_hi_99"] = r["ci_hi_99"]
                    if "ci_lo_999" in r.index:
                        kw["ci_lo_999"] = r["ci_lo_999"]
                        kw["ci_hi_999"] = r["ci_hi_999"]
                    row[OUTCOME_DISPLAY[outcome]] = _format_cell(**kw)
                else:
                    row[OUTCOME_DISPLAY[outcome]] = ""
            table_rows.append(row)
    return pd.DataFrame(table_rows)


def _write_agg_for_folder(folder: Path, out: pd.DataFrame) -> None:
    """Write ci_stats.csv and ci_stats.xlsx into folder."""
    cols = [
        "experiment",
        "outcome",
        "stat",
        "mean",
        "ci_lo",
        "ci_hi",
        "ci_lo_99",
        "ci_hi_99",
        "ci_lo_999",
        "ci_hi_999",
    ]
    out = out[cols]
    round_cols = ["mean", "ci_lo", "ci_hi", "ci_lo_99", "ci_hi_99", "ci_lo_999", "ci_hi_999"]
    out[round_cols] = out[round_cols].round(2)

    out["sig"] = out.apply(
        lambda r: _significance_stars(
            r["stat"],
            r["ci_lo"],
            r["ci_hi"],
            r["ci_lo_99"],
            r["ci_hi_99"],
            r["ci_lo_999"],
            r["ci_hi_999"],
        ),
        axis=1,
    )

    csv_path = folder / "ci_stats.csv"
    csv_out = out.copy()
    csv_out["mean"] = csv_out.apply(lambda r: _format_mean_with_sig(r["mean"], r["sig"]), axis=1)
    csv_out[cols].to_csv(csv_path, index=False)

    out_xlsx = out.copy()

    def _ci_combo_str(row: pd.Series) -> str:
        parts = []
        if pd.notna(row["ci_lo"]) and pd.notna(row["ci_hi"]):
            parts.append(f"95% [{row['ci_lo']}, {row['ci_hi']}]")
        if pd.notna(row["ci_lo_99"]) and pd.notna(row["ci_hi_99"]):
            parts.append(f"99% [{row['ci_lo_99']}, {row['ci_hi_99']}]")
        if pd.notna(row["ci_lo_999"]) and pd.notna(row["ci_hi_999"]):
            parts.append(f"99.9% [{row['ci_lo_999']}, {row['ci_hi_999']}]")
        return "  ".join(parts)

    out_xlsx["ci"] = out_xlsx.apply(_ci_combo_str, axis=1)
    mean_pivot = out_xlsx.pivot_table(
        index=["experiment", "stat"], columns="outcome", values="mean"
    )
    mean_pivot.columns = [f"MEAN_{c}" for c in mean_pivot.columns]
    ci_pivot = out_xlsx.pivot_table(
        index=["experiment", "stat"], columns="outcome", values="ci", aggfunc="first"
    )
    ci_pivot.columns = [f"CI_{c}" for c in ci_pivot.columns]
    outcomes_excel_order = (
        "hearing_age",
        "mcdi_raw_wp",
        "evt_standard",
        "gfta_standard",
        "ppvt_standard",
    )
    col_order = [c for o in outcomes_excel_order for c in (f"MEAN_{o}", f"CI_{o}")]
    # Some folders may not contain every outcome; keep a consistent column order
    # and allow missing outcomes to appear as blank columns rather than erroring.
    wide = pd.concat([mean_pivot, ci_pivot], axis=1)
    out_xlsx_wide = wide.reindex(columns=col_order).reset_index()

    xlsx_path = folder / "ci_stats.xlsx"
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            # Exactly two sheets, as requested:
            # - stats: wide pivot (means + CI strings)
            # - stats2: long format (one row per outcome × stat)
            out_xlsx_wide.to_excel(writer, index=False, sheet_name="stats")
            # stats2: mean column shows value with *, **, or *** when CIs exclude the null.
            out_xlsx_stats2 = out_xlsx.copy()
            out_xlsx_stats2["mean"] = out_xlsx_stats2.apply(
                lambda r: _format_mean_with_sig(r["mean"], r["sig"]), axis=1
            )
            out_xlsx_stats2 = out_xlsx_stats2.drop(columns=["sig"])
            out_xlsx_stats2.to_excel(writer, index=False, sheet_name="stats2")
        print(f"  Wrote {xlsx_path} (sheets 'stats' and 'stats2')")
    except ModuleNotFoundError as e:
        if "openpyxl" in str(e):
            print(f"  Wrote {csv_path}; skipped Excel (openpyxl missing).")
        else:
            raise
    print(f"  Wrote {len(out)} rows to {csv_path}")


def run_agg_stats(dist_ci: Path, ages_only: bool = False) -> None:
    """Aggregate `*_samples.csv` stats for each contam subfolder under dist_ci."""
    allowed_outcomes = outcomes_for_analysis(ages_only)
    if not dist_ci.is_dir():
        print(f"dist_CI not found: {dist_ci}")
        return

    exp_dirs = sorted(d for d in dist_ci.iterdir() if d.is_dir())
    if not exp_dirs:
        print(f"No experiment folders in {dist_ci}")
        return

    n_written = 0
    for exp_dir in exp_dirs:
        exp_info = parse_experiment_dir_name(exp_dir.name)
        if exp_info is None:
            continue
        metric = exp_info["metric"]

        contam_dirs = sorted(d for d in exp_dir.iterdir() if d.is_dir() and parse_contam_dir_name(d.name) is not None)
        if not contam_dirs:
            continue

        for contam_dir in contam_dirs:
            df_long = collect_outcome_summaries(contam_dir)
            if df_long.empty:
                print(f"[{exp_dir.name}/{contam_dir.name}] No *_samples.csv files found, skipping.")
                continue

            # Keep only known outcomes if present; allow partial output folders.
            df_long = df_long.loc[df_long["outcome"].isin(allowed_outcomes)].copy()
            if df_long.empty:
                print(f"[{exp_dir.name}/{contam_dir.name}] No recognized outcomes found, skipping.")
                continue

            out = df_long.copy()
            out = out.rename(columns={"outcome": "outcome"}).copy()
            out["experiment"] = metric
            # match expected columns downstream
            out = out.rename(columns={"stat": "stat"})
            cols = [
                "experiment",
                "outcome",
                "stat",
                "mean",
                "ci_lo",
                "ci_hi",
                "ci_lo_99",
                "ci_hi_99",
                "ci_lo_999",
                "ci_hi_999",
            ]
            out = out[cols]

            print(f"[{exp_dir.name}/{contam_dir.name}] Aggregating {len(out)} rows...")
            _write_agg_for_folder(contam_dir, out)
            n_written += 1

    if n_written == 0:
        print(f"No generate_ci.py-style experiment folders found under {dist_ci}")


# ----- Contamination sweep plot -----

def parse_contam_pct(folder_name: str, prefix: str) -> float | None:
    """Return contamination % from folder name, or 0.0 if no contam suffix, or None if no match."""
    if folder_name == prefix:
        return 0.0
    m = re.match(r"^" + re.escape(prefix) + r"_contam([0-9.]+)pct$", folder_name)
    if m:
        return float(m.group(1))
    return None


def find_contam_folders(dist_ci: Path, seed: int, metric: str) -> list[tuple[Path, float]]:
    """
    Legacy helper for older dist_CI layouts; superseded by `find_contam_folders_v2`.
    """
    return []


def find_contam_folders_v2(experiment_dir: Path) -> list[tuple[Path, float]]:
    """Return [(contam_folder, contam_pct), ...] for a generate_ci.py experiment dir."""
    out: list[tuple[Path, float]] = []
    for d in experiment_dir.iterdir():
        if not d.is_dir():
            continue
        pct = parse_contam_dir_name(d.name)
        if pct is None:
            continue
        csv_path = d / "ci_stats.csv"
        if not csv_path.is_file():
            continue
        out.append((d, pct))
    out.sort(key=lambda x: x[1])
    return out


def load_sweep_data(dist_ci: Path, seed: int, metric: str) -> pd.DataFrame:
    """
    Legacy loader for older layouts; superseded by `load_sweep_data_v2`.
    """
    return pd.DataFrame()


def load_sweep_data_v2(experiment_dir: Path) -> pd.DataFrame:
    """Load combined DataFrame from one experiment dir (includes 95/99/99.9% CI columns when present)."""
    folders = find_contam_folders_v2(experiment_dir)
    if not folders:
        return pd.DataFrame()
    rows = []
    for folder, contam_pct in folders:
        df = _read_ci_stats_csv(folder / "ci_stats.csv")
        df = df.copy()
        df["contam_pct"] = contam_pct
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def _load_ci_agg_beta_and_intercept(contam_dir: Path, predictor_beta_stat: str) -> dict[str, dict]:
    """
    Load predictor beta and Intercept (mean, ci_lo, ci_hi) per outcome from ci_stats.csv.
    Returns dict outcome -> {"beta_mean","beta_ci_lo","beta_ci_hi","intercept_mean","intercept_ci_lo","intercept_ci_hi"}.
    """
    csv_path = contam_dir / "ci_stats.csv"
    if not csv_path.is_file():
        return {}
    df = _read_ci_stats_csv(csv_path)
    out: dict[str, dict] = {}
    for oc in df["outcome"].dropna().unique():
        sub = df[df["outcome"] == oc]
        beta_row = sub[sub["stat"] == predictor_beta_stat]
        intercept_row = sub[sub["stat"] == "Intercept"]
        if beta_row.empty:
            continue
        r = beta_row.iloc[0]
        beta_mean = float(r.get("mean", np.nan))
        beta_ci_lo = float(r.get("ci_lo", np.nan)) if pd.notna(r.get("ci_lo", np.nan)) else np.nan
        beta_ci_hi = float(r.get("ci_hi", np.nan)) if pd.notna(r.get("ci_hi", np.nan)) else np.nan
        intercept_mean = np.nan
        intercept_ci_lo, intercept_ci_hi = np.nan, np.nan
        if not intercept_row.empty:
            r2 = intercept_row.iloc[0]
            intercept_mean = float(r2.get("mean", np.nan))
            intercept_ci_lo = float(r2.get("ci_lo", np.nan)) if pd.notna(r2.get("ci_lo", np.nan)) else np.nan
            intercept_ci_hi = float(r2.get("ci_hi", np.nan)) if pd.notna(r2.get("ci_hi", np.nan)) else np.nan
        out[str(oc)] = {
            "beta_mean": beta_mean,
            "beta_ci_lo": beta_ci_lo,
            "beta_ci_hi": beta_ci_hi,
            "intercept_mean": intercept_mean,
            "intercept_ci_lo": intercept_ci_lo,
            "intercept_ci_hi": intercept_ci_hi,
        }
    return out


def _load_bootstrap_samples(
    contam_dir: Path,
    outcome: str,
    metric: str,
    predictor_beta_stat: str,
) -> pd.DataFrame | None:
    """Load `{outcome}_{metric}_samples.csv` and return columns Intercept and predictor beta stat."""
    path = contam_dir / f"{outcome}_{metric}_samples.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    if "Intercept" not in df.columns or predictor_beta_stat not in df.columns:
        return None
    return df[["Intercept", predictor_beta_stat]].dropna(how="all")


def _load_avg_predictor_per_timepoint(contam_dir: Path, outcome: str, metric: str) -> pd.DataFrame | None:
    """
    Load `{outcome}_{metric}_predictor_per_tp.csv` and return one row per (child_id,timepoint) with predictor_value.
    """
    path = contam_dir / f"{outcome}_{metric}_predictor_per_tp.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    needed = {"predictor_value", "child_id", "timepoint"}
    if not needed.issubset(df.columns):
        return None
    agg = df.groupby(["child_id", "timepoint"], as_index=False)["predictor_value"].mean()
    return agg


def plot_metric_model_fits(
    contam_dir: Path,
    metric: str,
    meta: pd.DataFrame,
    out_path: Path | None = None,
    outcomes: tuple[str, ...] | None = None,
) -> Path:
    """
    Create `metric_model_fits.png` in a contam folder.

    Each point = avg distance per (child_id,timepoint) (mean over bootstrap replicates).
    Line = Intercept_mean + beta_mean*x; band = pointwise 95% bootstrap CI from samples.
    """
    cfg = SWEEP_PREDICTOR
    predictor_beta_stat = cfg["predictor_beta_stat"]
    predictor_label = cfg["predictor_label"]
    stats_by_outcome = _load_ci_agg_beta_and_intercept(contam_dir, predictor_beta_stat=predictor_beta_stat)
    if not stats_by_outcome:
        # No aggregation present; treat as "skip" rather than hard error.
        raise FileNotFoundError(f"Missing {contam_dir / 'ci_stats.csv'}")

    outcomes = outcomes or OUTCOMES
    n_out = len(outcomes)
    fig, axes = plt.subplots(1, n_out, figsize=(4.4 * n_out, 5))
    if n_out == 1:
        axes = [axes]
    any_panel = False
    mid_idx = n_out // 2

    for panel_idx, outcome in enumerate(outcomes):
        ax = axes[panel_idx]
        y_label = OUTCOME_DISPLAY.get(outcome, outcome)
        panel_color = PANEL_COLORS[panel_idx % len(PANEL_COLORS)]

        st = stats_by_outcome.get(outcome, {})
        beta_mean = st.get("beta_mean", np.nan)
        intercept_mean = st.get("intercept_mean", np.nan)
        bs_df = _load_bootstrap_samples(
            contam_dir, outcome, metric, predictor_beta_stat=predictor_beta_stat
        )
        df_dist = _load_avg_predictor_per_timepoint(contam_dir, outcome, metric)

        if not (np.isfinite(beta_mean) and np.isfinite(intercept_mean) and bs_df is not None and df_dist is not None and not df_dist.empty and len(bs_df) > 0):
            ax.set_title(f"{y_label} (missing)", fontsize=14, fontweight="bold")
            ax.axis("off")
            continue

        df_dist = _load_avg_predictor_per_timepoint(contam_dir, outcome, metric)
        assert df_dist is not None and not df_dist.empty

        # Merge with metadata for outcome value and hearing_age (for within-child line ordering)
        if outcome == "hearing_age":
            df_meta = meta[["child_id", "timepoint", "hearing_age"]].dropna(subset=["hearing_age"])
            df_meta = df_meta.rename(columns={"hearing_age": "y_raw"})
            df_meta["hearing_age"] = df_meta["y_raw"]
        else:
            df_meta = meta[["child_id", "timepoint", outcome, "hearing_age"]].dropna(subset=[outcome])
            df_meta = df_meta.rename(columns={outcome: "y_raw"})
        df = df_dist.merge(df_meta, on=["child_id", "timepoint"], how="inner")
        if df.empty:
            ax.set_title(f"{y_label} (no data)")
            continue

        df["predictor_z"] = zscore(df["predictor_value"])
        df["y_plot"] = zscore(df["y_raw"])

        x_min, x_max = float(df["predictor_z"].min()), float(df["predictor_z"].max())
        x_line = np.linspace(x_min, x_max, 100)

        assert bs_df is not None
        inter = bs_df["Intercept"].to_numpy()
        beta = bs_df[predictor_beta_stat].to_numpy()
        fitted = inter[:, np.newaxis] + beta[:, np.newaxis] * x_line[np.newaxis, :]
        y_lo = np.nanpercentile(fitted, 2.5, axis=0)
        y_hi = np.nanpercentile(fitted, 97.5, axis=0)

        y_line = float(intercept_mean) + float(beta_mean) * x_line
        # Fit line styling: thicker and slightly darker for readability.
        ax.plot(x_line, y_line, color="#444444", alpha=0.75, linewidth=6, zorder=0)
        ax.fill_between(x_line, y_lo, y_hi, alpha=0.14, color="#444444", zorder=0)

        # Scatter by timepoint ordinal (marker), and optionally connect within-child
        sorted_tps_per_child = (
            df.groupby("child_id")["timepoint"].apply(lambda s: sorted(s.unique().tolist())).to_dict()
        )

        def _tp_ordinal(row) -> int:
            tps = sorted_tps_per_child.get(row["child_id"], [])
            try:
                return tps.index(row["timepoint"])
            except ValueError:
                return 0

        df = df.copy()
        df["tp_ordinal"] = df.apply(_tp_ordinal, axis=1)

        for ord_val in sorted(df["tp_ordinal"].unique()):
            mask = df["tp_ordinal"] == ord_val
            m = TP_MARKERS[int(ord_val) % len(TP_MARKERS)]
            ax.scatter(
                df.loc[mask, "predictor_z"],
                df.loc[mask, "y_plot"],
                alpha=0.7,
                c=panel_color,
                marker=m,
                s=65,
                zorder=5,
                edgecolors="black",
                linewidths=0.3,
            )

        connect = outcome in ("hearing_age", "mcdi_raw_wp")
        if connect:
            for cid in df["child_id"].unique():
                sub = df[df["child_id"] == cid].sort_values("hearing_age")
                if len(sub) >= 2:
                    ax.plot(
                        sub["predictor_z"].values,
                        sub["y_plot"].values,
                        color=panel_color,
                        alpha=0.35,
                        zorder=1,
                        linewidth=1.5,
                    )

        ax.set_xlabel(
            f"{predictor_label} (z)" if panel_idx == mid_idx else "",
            fontsize=22,
            fontweight="bold",
        )
        ax.set_ylabel(
            y_label if outcome == "hearing_age" else f"{y_label} (z)",
            fontsize=22,
            fontweight="bold",
        )
        ax.tick_params(axis="both", labelsize=18)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.invert_xaxis()
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        any_panel = True

    # Match z-score scaling across panels.
    for ax in axes:
        ax.set_ylim(-2, 3)

    fig.tight_layout()
    out_path = out_path or (contam_dir / "metric_model_fits.png")
    if any_panel:
        fig.savefig(out_path, dpi=150)
        # Remove dist_per_tp CSVs used only to build this plot (do not persist them).
        for outcome in outcomes:
            p = contam_dir / f"{outcome}_{metric}_predictor_per_tp.csv"
            if p.is_file():
                p.unlink()
    plt.close(fig)
    return out_path


def build_plot_csv(
    full_df: pd.DataFrame,
    seed: int,
    metric: str,
    outcomes: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Select columns and stats for the summary CSV we save (one row per contam_pct × outcome × stat)."""
    outcomes = outcomes or OUTCOMES
    stats_wanted = {s for s, _ in metric_stats()}
    sub = full_df.loc[
        full_df["outcome"].isin(outcomes) & full_df["stat"].isin(stats_wanted)
    ]
    ci_extra = ["ci_lo_99", "ci_hi_99", "ci_lo_999", "ci_hi_999"]
    base_cols = ["contam_pct", "outcome", "stat", "mean", "ci_lo", "ci_hi"]
    cols = base_cols + [c for c in ci_extra if c in sub.columns]
    sub = sub[cols].copy()
    sub = sub.sort_values(["stat", "outcome", "contam_pct"]).reset_index(drop=True)
    sub.insert(0, "seed", seed)
    sub.insert(1, "metric", metric)
    return sub


def plot_one_metric(
    df: pd.DataFrame,
    stat: str,
    title: str,
    out_path: Path,
    has_ci: bool = True,
    outcomes: tuple[str, ...] | None = None,
) -> None:
    """One figure with one subplot per outcome. X = contam_pct, Y = mean, optional CI."""
    outcomes = outcomes or OUTCOMES
    n_out = len(outcomes)
    mid_idx = n_out // 2
    # Match metric_model_fits.png layout/style as closely as possible.
    fig, axes = plt.subplots(1, n_out, figsize=(4.4 * n_out, 5), sharex=True)
    if n_out == 1:
        axes = [axes]

    for idx, outcome in enumerate(outcomes):
        ax = axes[idx]
        panel_color = PANEL_COLORS[idx % len(PANEL_COLORS)]
        sub = df.loc[(df["stat"] == stat) & (df["outcome"] == outcome)].sort_values("contam_pct")
        if sub.empty:
            ax.set_ylabel(OUTCOME_DISPLAY[outcome], fontsize=22, fontweight="bold")
            ax.axis("off")
            continue
        x = sub["contam_pct"].values
        y = sub["mean"].values
        # Line only (no point markers); CI band tinted to match line color.
        ax.plot(x, y, "-", color=panel_color, linewidth=4, alpha=0.95, zorder=5)
        if has_ci and sub["ci_lo"].notna().any() and sub["ci_hi"].notna().any():
            lo = sub["ci_lo"].values
            hi = sub["ci_hi"].values
            ax.fill_between(x, lo, hi, alpha=0.18, color=panel_color, zorder=0)

        ax.axhline(0, color="gray", linestyle="-", linewidth=1.0, alpha=0.6, zorder=0)

        # Outcome as y-label; x-label only on the middle panel.
        ax.set_ylabel(OUTCOME_DISPLAY[outcome], fontsize=22, fontweight="bold")
        ax.set_xlabel("Contamination (%)" if idx == mid_idx else "", fontsize=22, fontweight="bold")
        ax.tick_params(axis="both", labelsize=18)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        ax.xaxis.set_major_locator(MultipleLocator(20.0))

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_age_model_comparison(
    df: pd.DataFrame,
    stat: str,
    title: str,
    out_path: Path,
) -> None:
    """Bar plot of bootstrap mean ΔAIC (Model 3 − Model 2) per CLD outcome at 0% contamination."""
    fig, ax = plt.subplots(figsize=(12, 5))
    sub = df.loc[df["stat"] == stat].copy()
    if sub.empty:
        plt.close(fig)
        return
    outcomes = [o for o in CLD_OUTCOMES if o in sub["outcome"].values]
    sub = sub.set_index("outcome").reindex(outcomes).reset_index()
    x = np.arange(len(outcomes))
    colors = [PANEL_COLORS[i % len(PANEL_COLORS)] for i in range(len(outcomes))]
    means = sub["mean"].values
    yerr = None
    if sub["ci_lo"].notna().any() and sub["ci_hi"].notna().any():
        lo = sub["ci_lo"].values
        hi = sub["ci_hi"].values
        yerr = np.vstack([means - lo, hi - means])
    ax.bar(x, means, color=colors, alpha=0.9, edgecolor="black", linewidth=0.8, yerr=yerr, capsize=6)
    ax.axhline(0, color="gray", linestyle="-", linewidth=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([OUTCOME_DISPLAY[o] for o in outcomes], fontsize=16, fontweight="bold")
    ax.set_ylabel(title, fontsize=18, fontweight="bold")
    ax.set_title("0% contamination (bootstrap 95% CI)", fontsize=16, fontweight="bold")
    ax.tick_params(axis="y", labelsize=14)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def _run_age_model_comparison(experiment_dir: Path) -> None:
    """
    Summarize hearing-age vs chronological-age full models (Model 2 vs 3) at contam 0 only.
    Does not run across contamination levels.
    """
    contam0 = experiment_dir / "contam0pct"
    if not contam0.is_dir():
        print(f"  Skipping age-model comparison (no {contam0.name}/)")
        return

    df_long = collect_outcome_summaries(contam0)
    if df_long.empty:
        print(f"  Skipping age-model comparison (no samples in {contam0.name}/)")
        return

    stats_wanted = {s for s, _ in AGE_MODEL_COMPARISON_STATS}
    sub = df_long.loc[
        df_long["outcome"].isin(CLD_OUTCOMES) & df_long["stat"].isin(stats_wanted)
    ].copy()
    if sub.empty:
        print(f"  Skipping age-model comparison (no Model 2/3 ΔAIC stats in {contam0.name}/)")
        return

    out_dir = experiment_dir / "age_model_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "age_model_comparison.csv"
    sub.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(sub)} rows)")

    plot_stats = {s for s in AGE_MODEL_COMPARISON_PLOT_STATS}
    for stat, fig_title in AGE_MODEL_COMPARISON_STATS:
        if stat not in plot_stats:
            continue
        safe_name = re.sub(r"[^\w\-]", "_", stat)
        _plot_age_model_comparison(sub, stat, fig_title, out_dir / f"{safe_name}.png")
        print(f"  Saved age_model_comparison/{safe_name}.png")


def _run_contam_sweep_for_experiment(experiment_dir: Path) -> None:
    """Run contamination sweep (plots + CSV) for one experiment dir (generate_ci.py layout)."""
    active_outcomes = OUTCOMES
    info = parse_experiment_dir_name(experiment_dir.name)
    if info is None:
        raise SystemExit(f"Not a generate_ci.py experiment folder: {experiment_dir}")
    seed = info["seed"]
    metric = info["metric"]
    meta = load_processed_metadata(PROCESSED_METADATA_PATH)
    out_dir = experiment_dir / "contam_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_df = load_sweep_data_v2(experiment_dir)
    if full_df.empty:
        print(f"No contam folders with ci_stats.csv found under {experiment_dir}")
        return
    plot_df = build_plot_csv(full_df, seed, metric, outcomes=active_outcomes)
    csv_path = out_dir / "contam_sweep_data.csv"
    plot_df.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path} ({len(plot_df)} rows)")

    for stat, fig_title in metric_stats():
        safe_name = re.sub(r"[^\w\-]", "_", stat)
        plot_one_metric(
            full_df,
            stat,
            fig_title,
            out_dir / f"{safe_name}.png",
            has_ci=True,
            outcomes=active_outcomes,
        )
        print(f"  Saved {safe_name}.png")

    # Model fit panels: generate for every contamination level available; skip missing artifacts per-outcome.
    for contam_dir, _pct in find_contam_folders_v2(experiment_dir):
        try:
            out_path = plot_metric_model_fits(
                contam_dir,
                metric=metric,
                meta=meta,
                outcomes=active_outcomes,
            )
            print(f"  Saved {out_path.name} in {contam_dir.parent.name}/{contam_dir.name}")
        except FileNotFoundError:
            # Missing ci_stats.csv / samples / predictor_per_tp (or similar) - skip silently to keep batch runs going.
            continue

    print("Step 2b: Hearing vs chronological age (Model 2 vs 3, 0% contamination only)...")
    _run_age_model_comparison(experiment_dir)
    print(
        f"Done. Outputs in {experiment_dir / 'contam_summary'} "
        f"and {experiment_dir / 'age_model_comparison'}"
    )


def run_contam_sweep(dist_ci: Path, seed: int, metric: str) -> None:
    """Run contamination sweep for generate_ci.py experiment folder: write summary CSV and plot figures."""
    # Find the (unique) experiment folder matching seed+metric.
    experiment_dirs = []
    for d in dist_ci.iterdir():
        if not d.is_dir():
            continue
        info = parse_experiment_dir_name(d.name)
        if info and info["seed"] == seed and info["metric"].lower() == metric.lower():
            experiment_dirs.append(d)

    if not experiment_dirs:
        raise SystemExit(
            f"No experiment folder found for seed={seed} metric={metric} under {dist_ci}. "
            "Expected e.g. euclidean_k200_n1000_fan200_seed42/"
        )
    if len(experiment_dirs) > 1:
        names = ", ".join(sorted(d.name for d in experiment_dirs))
        raise SystemExit(
            f"Multiple experiment folders match seed={seed} metric={metric}: {names}. "
            "Please disambiguate by passing --experiment-dir."
        )

    experiment_dir = experiment_dirs[0]
    _run_contam_sweep_for_experiment(experiment_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate CI stats and generate plots for dist_CI outputs."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help=(
            "Either a single experiment directory (e.g. "
            "data/created/dist_CI/euclidean_k200_n1000_fan200_seed42) "
            "or a dist_CI root containing many experiment directories."
        ),
    )
    parser.add_argument(
        "--ages-only",
        action="store_true",
        help=(
            "CLD-only workflow: aggregate ci_stats for mcdi_raw_wp, ppvt_standard, evt_standard, "
            "gfta_standard only; skip contam_summary sweep plots and metric_model_fits."
        ),
    )
    args = parser.parse_args()

    root = args.experiment_dir.resolve()
    if not root.is_dir():
        raise SystemExit(f"--experiment-dir not found: {root}")

    # If root itself is an experiment dir, process just that; otherwise treat as dist_CI root and process all experiments.
    exp_info = parse_experiment_dir_name(root.name)
    experiment_dirs = [root] if exp_info is not None else sorted(
        d for d in root.iterdir() if d.is_dir() and parse_experiment_dir_name(d.name) is not None
    )
    if not experiment_dirs:
        raise SystemExit(f"No experiment directories found under {root}")

    print("Step 1: Aggregating CI stats (per contam folder)...")
    # run_agg_stats expects dist_CI root; call it on root if it's the dist_CI root, else on its parent.
    run_agg_stats(
        root if exp_info is None else root.parent,
        ages_only=args.ages_only,
    )

    if args.ages_only:
        print("Step 2: Skipped (--ages-only writes ci_stats only; no contam_summary sweep).")
    else:
        print("Step 2: Generating plots (sweep + metric_model_fits + age model comparison) per experiment...")
        for exp_dir in experiment_dirs:
            print(f"[{exp_dir.name}]")
            _run_contam_sweep_for_experiment(exp_dir)


if __name__ == "__main__":
    main()