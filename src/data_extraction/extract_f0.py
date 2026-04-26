#!/usr/bin/env python3
"""
Sample clips from CHN or FAN, load segment embeddings (HuBERT layers 6–8 mean),
extract f0, and write samples.csv (including segment metadata features from
segments_metadata.csv) plus embeddings.npy.

Clips are sampled from embedding metadata. Output folder: embeddings_f0_{source}_{n}_seed{seed}.
Each run is self-contained and overwrites any existing outputs for the same folder.
"""

import argparse
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

RANDOM_SEED = 42


def extract_f0_stats(clip_path: str, sr: int = 16000, fmin: float = 50.0, fmax: float = 600.0) -> tuple[float, float]:
    """
    Load a WAV clip and extract mean and std of fundamental frequency (f0) in Hz using librosa.pyin.
    Returns (mean_f0, std_f0). Returns (np.nan, np.nan) if path is empty, file missing, or extraction fails.
    """
    if not clip_path or not Path(clip_path).is_file():
        return (np.nan, np.nan)
    try:
        y, _ = librosa.load(clip_path, sr=sr, mono=True)
        f0, _, _ = librosa.pyin(y, sr=sr, fmin=fmin, fmax=fmax)
        # Only voiced frames have non-NaN f0; use nanmean/nanstd so unvoiced are ignored
        mean_f0 = float(np.nanmean(f0)) if np.any(np.isfinite(f0)) else np.nan
        std_f0 = float(np.nanstd(f0)) if np.any(np.isfinite(f0)) else np.nan
        return (mean_f0, std_f0)
    except Exception:
        print(f"Error extracting f0 for {clip_path}")
        return (np.nan, np.nan)


def discover_segment_subdir(embeddings_dir: Path, model: str) -> str | None:
    """
    Discover where per-(child_id,timepoint) embedding artifacts live under embeddings_dir / model.

    Current layout (no segments folder):
      embeddings_dir/<model>/<child_id>/{tp}_metadata.csv, layer_<N>/{tp}.npy

    Legacy layout:
      embeddings_dir/<model>/segments*/<child_id>/...

    Returns:
      - "" for current layout (directly under <model>/)
      - "segments" or "segments_samp..." for legacy layouts
      - None if model dir doesn't exist
    """
    embeddings_dir = Path(embeddings_dir).resolve()
    model_dir = embeddings_dir / model
    if not model_dir.is_dir():
        return None
    # If there is any legacy segments* directory, prefer that (for backward compatibility
    # when multiple layouts exist).
    preferred = model_dir / "segments"
    if preferred.is_dir():
        return "segments"
    for d in sorted(model_dir.iterdir(), key=lambda p: p.name):
        if not d.is_dir():
            continue
        if d.name.startswith("segments"):
            return d.name
    # Default to current layout: direct child_id folders under model_dir
    return ""


def resolve_clip_path(
    child_id: str,
    timepoint: str,
    clip_basename: str,
    diarized_clips_root: Path,
    segment_subdir: str,
) -> str:
    """
    Resolve the path to the full diarized clip (segment-level wav in diarized_clips only).
    Returns the path if the file exists, else empty string.
    """
    if not diarized_clips_root.is_dir():
        return ""
    # diarized_clips layout changed:
    # - old: <root>/segments/<child_id>/<timepoint>/<clip>.wav
    # - new: <root>/<child_id>/<timepoint>/<clip>.wav
    if segment_subdir:
        p = diarized_clips_root / segment_subdir / child_id / timepoint / f"{clip_basename}.wav"
    else:
        p = diarized_clips_root / child_id / timepoint / f"{clip_basename}.wav"
    return str(p.resolve()) if p.is_file() else ""


def discover_embeddings_index(embeddings_dir: Path, model: str) -> pd.DataFrame:
    """
    Build index of embedding paths from folder structure.

    Current layout:
      embeddings_dir/<model>/<child_id>/<tp>_metadata.csv, layer_<N>/<tp>.npy

    Legacy layout:
      embeddings_dir/<model>/segments*/<child_id>/<tp>_metadata.csv, layer_<N>/<tp>.npy

    Returns DataFrame: child_id, tp, model, layer, embedding_path, metadata_path
    """
    embeddings_dir = Path(embeddings_dir).resolve()
    model_dir = embeddings_dir / model
    if not model_dir.is_dir():
        return pd.DataFrame(columns=["child_id", "tp", "model", "layer", "embedding_path", "metadata_path"])
    rows = []
    # Choose the directory that contains child_id folders.
    seg_subdir = discover_segment_subdir(embeddings_dir, model)
    if seg_subdir is None:
        return pd.DataFrame(columns=["child_id", "tp", "model", "layer", "embedding_path", "metadata_path"])
    seg_root = (model_dir / seg_subdir) if seg_subdir else model_dir

    for child_path in sorted(seg_root.iterdir(), key=lambda p: p.name):
        if not child_path.is_dir():
            continue
        child_id = child_path.name
        for f in child_path.iterdir():
            if f.name.endswith("_metadata.csv"):
                tp = f.name[: -len("_metadata.csv")]
                metadata_path = str(f.resolve())
                for layer_dir in sorted(child_path.iterdir(), key=lambda p: p.name):
                    if not layer_dir.is_dir() or not layer_dir.name.startswith("layer_"):
                        continue
                    try:
                        layer_num = int(layer_dir.name.split("_")[1])
                    except (IndexError, ValueError):
                        continue
                    npy_path = layer_dir / f"{tp}.npy"
                    if not npy_path.is_file():
                        continue
                    rows.append({
                        "child_id": child_id,
                        "tp": tp,
                        "model": model,
                        "layer": layer_num,
                        "embedding_path": str(npy_path),
                        "metadata_path": metadata_path,
                    })
    if not rows:
        return pd.DataFrame(columns=["child_id", "tp", "model", "layer", "embedding_path", "metadata_path"])
    return pd.DataFrame(rows)


def _aggregate_layer_embeddings(layer_embeddings_dict: dict, aggregation: str = "mean") -> np.ndarray:
    """Mean over layers. layer_embeddings_dict: layer_idx -> (n_seg, dim)."""
    if not layer_embeddings_dict:
        raise ValueError("No layer embeddings provided")
    if aggregation == "mean":
        stacked = np.stack(list(layer_embeddings_dict.values()), axis=0)
        return np.mean(stacked, axis=0)
    raise ValueError(f"Unknown aggregation: {aggregation}")


def load_embeddings_from_csv_indices(
    meta_df: pd.DataFrame,
    embeddings_dir: Path,
    base_dir: Path,
    model: str,
    layers: list[int],
) -> np.ndarray:
    """
    Load embeddings from source .npy files using embedding_idx (or source_embedding_index)
    stored in samples.csv. Used when samples.csv exists but embeddings.npy doesn't.
    Returns array in CSV row order.
    """
    idx_col = "embedding_idx" if "embedding_idx" in meta_df.columns else "source_embedding_index"
    if idx_col not in meta_df.columns:
        return np.array([])
    base_dir = Path(base_dir).resolve()
    embeddings_dir = Path(embeddings_dir).resolve()
    master = discover_embeddings_index(embeddings_dir, model)
    master = master[master["layer"].isin(layers)]
    if master.empty:
        return np.array([])
    emb_list = []
    for (child_id, timepoint), group in meta_df.groupby(["child_id", "timepoint"]):
        master_sub = master[
            (master["child_id"] == child_id) & (master["tp"] == timepoint)
        ]
        if master_sub.empty:
            return np.array([])
        indices = group[idx_col].astype(int).values
        layer_embeddings_dict = {}
        for layer in layers:
            row = master_sub[master_sub["layer"] == layer]
            if row.empty:
                return np.array([])
            emb_path = Path(row["embedding_path"].iloc[0])
            if not emb_path.is_absolute():
                emb_path = base_dir / emb_path
            if not emb_path.exists():
                return np.array([])
            arr = np.load(emb_path, allow_pickle=False)
            if indices.max() >= arr.shape[0]:
                return np.array([])
            layer_embeddings_dict[layer] = arr[indices]
        if len(layer_embeddings_dict) != len(layers):
            return np.array([])
        embeddings = _aggregate_layer_embeddings(layer_embeddings_dict, aggregation="mean")
        emb_list.append(embeddings)
    if not emb_list:
        return np.array([])
    emb_stack = np.concatenate(emb_list, axis=0)
    # groupby iterates in first-occurrence order; reorder to match CSV row order
    reorder = np.empty(len(meta_df), dtype=int)
    offset = 0
    for (child_id, timepoint), group in meta_df.groupby(["child_id", "timepoint"]):
        for j, orig_i in enumerate(group.index):
            reorder[orig_i] = offset + j
        offset += len(group)
    return emb_stack[reorder]


def _normalize_utt_len(value) -> float:
    """
    Normalize utterance-length values to float seconds.
    Some values are wrapped like "P0.95S"; strip wrappers and parse numeric content.
    """
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    s = str(value).strip()
    if not s:
        return np.nan
    # ISO-8601-like duration wrappers often used in this field.
    if s[0].upper() == "P":
        s = s[1:]
    if s and s[-1].upper() == "S":
        s = s[:-1]
    s = s.strip()
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if m is None:
        return np.nan
    try:
        return float(m.group(0))
    except ValueError:
        return np.nan


def _utt_cols_for_source(source: str) -> tuple[str, str]:
    source = str(source).upper()
    if source == "FAN":
        return ("femaleAdultUttCnt", "femaleAdultUttLen")
    if source == "MAN":
        return ("maleAdultUttCnt", "maleAdultUttLen")
    # CHN and CXN both use child-style columns (CXN values are injected in chop_longform).
    return ("childUttCnt", "childUttLen")


def load_segment_metadata_features(diarized_clips_dir: Path, source: str) -> pd.DataFrame:
    """
    Load per-segment features from diarized_clips_dir/segments_metadata.csv.

    Returns DataFrame with:
      child_id, timepoint, clip_basename,
      vocalization_length, mean_dB, peak_dB, utt_count, utt_length.
    Empty DataFrame if the file is missing or required columns are absent.
    """
    path = Path(diarized_clips_dir).resolve() / "segments_metadata.csv"
    out_cols = [
        "child_id",
        "timepoint",
        "clip_basename",
        "vocalization_length",
        "mean_dB",
        "peak_dB",
        "utt_count",
        "utt_length",
    ]
    if not path.is_file():
        return pd.DataFrame(columns=out_cols)
    df = pd.read_csv(path)
    if "duration" not in df.columns:
        return pd.DataFrame(columns=out_cols)
    if "wav_filename" in df.columns:
        df = df.copy()
        df["clip_basename"] = df["wav_filename"].apply(
            lambda x: Path(x).name.replace(".wav", "") if isinstance(x, str) else x
        )
    elif "clip_basename" not in df.columns:
        return pd.DataFrame(columns=out_cols)
    utt_count_col, utt_length_col = _utt_cols_for_source(source)
    need = ["child_id", "timepoint", "clip_basename", "duration", "average_dB", "peak_dB", utt_count_col, utt_length_col]
    if not all(c in df.columns for c in need):
        return pd.DataFrame(columns=out_cols)
    out = df[need].rename(
        columns={
            "duration": "vocalization_length",
            "average_dB": "mean_dB",
            utt_count_col: "utt_count",
            utt_length_col: "utt_length",
        }
    )
    out["vocalization_length"] = pd.to_numeric(out["vocalization_length"], errors="coerce")
    out["mean_dB"] = pd.to_numeric(out["mean_dB"], errors="coerce")
    out["peak_dB"] = pd.to_numeric(out["peak_dB"], errors="coerce")
    out["utt_count"] = pd.to_numeric(out["utt_count"], errors="coerce")
    out["utt_length"] = out["utt_length"].apply(_normalize_utt_len)
    return out.drop_duplicates(subset=["child_id", "timepoint", "clip_basename"], keep="first")


def load_hearing_age_from_processed(processed_path: Path) -> pd.DataFrame:
    """
    Load hearing_age from metadata.csv (child_id, timepoint = TP{#}).
    """
    path = Path(processed_path)
    if not path.is_file():
        return pd.DataFrame(columns=["child_id", "timepoint", "hearing_age"])

    df = pd.read_csv(path)[["child_id", "timepoint", "hearing_age"]].copy()
    df = df.dropna(subset=["hearing_age"])
    return df[["child_id", "timepoint", "hearing_age"]]


def collect_and_sample_clips_from_embeddings(
    embeddings_dir: Path,
    base_dir: Path,
    model: str,
    n_sample: int,
    rng: np.random.Generator,
    exclude_by_group: dict[tuple[str, str], set[str]] | None = None,
    n_sample_by_group: dict[tuple[str, str], int] | None = None,
    groups_to_sample: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """
    Discover all clips from embedding metadata. Randomly sample n_sample clips per (child_id, timepoint).
    exclude_by_group / n_sample_by_group / groups_to_sample: for resampling.
    Returns DataFrame with columns: child_id, timepoint, clip_basename.
    """
    embeddings_dir = Path(embeddings_dir).resolve()
    base_dir = Path(base_dir).resolve()
    exclude_by_group = exclude_by_group or {}
    master = discover_embeddings_index(embeddings_dir, model)
    if master.empty:
        return pd.DataFrame()
    meta_rows = master.drop_duplicates(subset=["child_id", "tp", "metadata_path"])[
        ["child_id", "tp", "metadata_path"]
    ].drop_duplicates(subset=["child_id", "tp"])
    all_clips = []
    for _, row in meta_rows.iterrows():
        child_id, tp = row["child_id"], row["tp"]
        key = (str(child_id), str(tp))
        if groups_to_sample is not None and key not in groups_to_sample:
            continue
        n_take = n_sample_by_group.get(key, n_sample) if n_sample_by_group else n_sample
        if n_take <= 0:
            continue
        meta_path = Path(row["metadata_path"])
        if not meta_path.is_absolute():
            meta_path = base_dir / meta_path
        if not meta_path.exists():
            continue
        meta = pd.read_csv(meta_path)
        if "clip_basename" not in meta.columns and "wav_filename" in meta.columns:
            meta["clip_basename"] = meta["wav_filename"].apply(
                lambda x: Path(x).name.replace(".wav", "") if isinstance(x, str) else x
            )
        if "clip_basename" not in meta.columns:
            continue
        clip_basenames = meta["clip_basename"].dropna().unique().tolist()
        exclude = exclude_by_group.get(key, set())
        clip_basenames = [c for c in clip_basenames if c not in exclude]
        if not clip_basenames:
            continue
        n_take = min(n_take, len(clip_basenames))
        chosen = rng.choice(len(clip_basenames), size=n_take, replace=False)
        for i in chosen:
            all_clips.append({
                "child_id": child_id,
                "timepoint": tp,
                "clip_basename": clip_basenames[i],
            })
    if not all_clips:
        return pd.DataFrame()
    return pd.DataFrame(all_clips)


def load_embeddings_for_sampled_clips(
    embeddings_dir: Path,
    base_dir: Path,
    clips_df: pd.DataFrame,
    model: str,
    layers: list[int],
    hearing_age_lookup: pd.DataFrame | None,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    For each row in clips_df (child_id, timepoint, clip_basename), load segment embeddings
    (mean over layers). Return (metadata DataFrame with one row per segment, embeddings array (n_segments, dim)).
    hearing_age comes from the optional hearing_age_lookup.
    """
    base_dir = Path(base_dir).resolve()
    embeddings_dir = Path(embeddings_dir).resolve()
    master = discover_embeddings_index(embeddings_dir, model)
    if master.empty:
        return pd.DataFrame(), np.array([])
    master = master[master["layer"].isin(layers)].copy()
    if master.empty:
        return pd.DataFrame(), np.array([])
    ha_by_child_tp = None
    if hearing_age_lookup is not None and not hearing_age_lookup.empty and "child_id" in hearing_age_lookup.columns and "timepoint" in hearing_age_lookup.columns:
        ha_by_child_tp = hearing_age_lookup.set_index(["child_id", "timepoint"])

    rows_meta = []
    all_embeddings = []
    for (child_id, timepoint), group in clips_df.groupby(["child_id", "timepoint"]):
        timepoint = group["timepoint"].iloc[0]
        clip_basenames = set(group["clip_basename"].unique())
        master_sub = master[
            (master["child_id"] == child_id) & (master["tp"] == timepoint)
        ]
        if master_sub.empty:
            print(f"No embeddings found for {child_id}, {timepoint}")
            continue
        meta_path = base_dir / master_sub["metadata_path"].iloc[0] if not os.path.isabs(master_sub["metadata_path"].iloc[0]) else Path(master_sub["metadata_path"].iloc[0])
        if not meta_path.exists():
            continue
        meta = pd.read_csv(meta_path)
        if "clip_basename" not in meta.columns and "wav_filename" in meta.columns:
            meta["clip_basename"] = meta["wav_filename"].apply(
                lambda x: Path(x).name.replace(".wav", "") if isinstance(x, str) else x
            )
        if "clip_basename" not in meta.columns:
            continue
        filtered_meta = meta[meta["clip_basename"].isin(clip_basenames)].copy()
        if filtered_meta.empty:
            continue
        if "embedding_index" in filtered_meta.columns:
            indices = np.array(filtered_meta["embedding_index"].values, dtype=int)
        else:
            indices = filtered_meta.index.values
        layer_embeddings_dict = {}
        for layer in layers:
            row = master_sub[master_sub["layer"] == layer]
            if row.empty:
                break
            emb_path = Path(row["embedding_path"].iloc[0])
            if not emb_path.is_absolute():
                emb_path = base_dir / emb_path
            if not emb_path.exists():
                break
            arr = np.load(emb_path, allow_pickle=False)
            if indices.max() >= arr.shape[0]:
                break
            layer_embeddings_dict[layer] = arr[indices]
        if len(layer_embeddings_dict) != len(layers):
            continue
        embeddings = _aggregate_layer_embeddings(layer_embeddings_dict, aggregation="mean")
        # hearing_age: from summary CSV (child_id, timepoint)
        hearing_age = np.nan
        if ha_by_child_tp is not None:
            key_ct = (str(child_id), str(timepoint))
            if key_ct in ha_by_child_tp.index:
                try:
                    h = ha_by_child_tp.loc[key_ct, "hearing_age"]
                    hearing_age = h.iloc[0] if hasattr(h, "iloc") else float(h)
                except (KeyError, IndexError, TypeError):
                    print(f"No hearing age found for {child_id}, {timepoint}")
                    pass
        for i, (_, mrow) in enumerate(filtered_meta.iterrows()):
            clip_basename = mrow.get("clip_basename", "")
            segment_id = mrow.get("segment_id", "")
            row_meta = {
                "child_id": child_id,
                "timepoint": timepoint,
                "clip_basename": clip_basename,
                "segment_idx": i,
                "segment_id": segment_id,
                "hearing_age": hearing_age,
            }
            if "embedding_index" in filtered_meta.columns:
                row_meta["source_embedding_index"] = mrow["embedding_index"]
            rows_meta.append(row_meta)
        all_embeddings.append(embeddings)
    if not rows_meta or not all_embeddings:
        return pd.DataFrame(), np.array([])
    meta_df = pd.DataFrame(rows_meta)
    emb_stack = np.concatenate(all_embeddings, axis=0)
    assert emb_stack.shape[0] == len(meta_df), "Segment count mismatch"
    meta_df["embedding_row_idx"] = np.arange(len(meta_df))
    return meta_df, emb_stack


def main():
    parser = argparse.ArgumentParser(
        description="Sample clips from CHN or FAN from embedding metadata; extract HuBERT (layers 6–8) embeddings and f0; write samples.csv and embeddings.npy."
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["CHN", "FAN", "MAN", "CXN"],
        default="CHN",
        help="Embedding source: CHN or FAN (default: CHN).",
    )
    parser.add_argument(
        "--samples-per-timepoint",
        type=int,
        default=500,
        metavar="N",
        help="Number of clips to randomly sample per (child_id, timepoint) (default: 500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed for sampling (default: 42).",
    )
    parser.add_argument(
        "--age-metadata",
        type=str,
        default=None,
        help="Path to metadata.csv for hearing_age (optional). Default: data/metadata/metadata.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Parent directory for output folder (default: data/created/embeddings_f0).",
    )
    parser.add_argument(
        "--diarized-embeddings-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Root directory for diarized embeddings (layout: DIR/{source}/...). If omitted, uses data/created/diarized_embeddings/{source}.",
    )
    parser.add_argument(
        "--diarized-clips-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Root directory for diarized clips (layout: DIR/{source}/...). If omitted, uses data/created/diarized_clips/{source}.",
    )
    args = parser.parse_args()

    base_dir = Path(os.path.dirname(os.path.abspath(__file__)))
    data_dir = base_dir.parent.parent / "data"
    created_dir = data_dir / "created"
    model = "hubert"
    layers = [6, 7, 8]

    if args.diarized_embeddings_dir is not None:
        embeddings_dir = Path(args.diarized_embeddings_dir).resolve() / args.source
    else:
        # Default root for diarized embeddings is under data/created/
        embeddings_dir = (created_dir / "diarized_embeddings" / args.source).resolve()
    if not embeddings_dir.is_dir():
        raise SystemExit(f"Embeddings dir not found: {embeddings_dir}")

    if args.diarized_clips_dir is not None:
        diarized_clips_dir = Path(args.diarized_clips_dir).resolve() / args.source
    else:
        diarized_clips_dir = (created_dir / "diarized_clips" / args.source).resolve()
    if not diarized_clips_dir.is_dir():
        raise SystemExit(f"Diarized clips dir not found: {diarized_clips_dir}")

    segment_subdir = discover_segment_subdir(embeddings_dir, model)
    if segment_subdir is None:
        # Model directory missing or unreadable; keep legacy default.
        segment_subdir = "segments"
    print(f"Segment subdir: {segment_subdir}")
    # diarized clips may be either:
    # - <diarized_clips_dir>/segments/<child_id>/<timepoint>/...
    # - <diarized_clips_dir>/<child_id>/<timepoint>/...
    clip_segment_subdir = "segments" if (diarized_clips_dir / "segments").is_dir() else ""

    folder_name = f"embeddings_f0_{args.source}_{args.samples_per_timepoint}_seed{args.seed}"
    # Parent for embeddings_f0 outputs defaults to data/created/embeddings_f0
    out_parent = Path(args.output_dir or str(created_dir / "embeddings_f0"))
    out_dir = out_parent / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "samples.csv"

    rng = np.random.default_rng(args.seed)
    print(f"Collecting {args.source} clips (random sample per timepoint from embedding metadata)...")
    clips_df = collect_and_sample_clips_from_embeddings(embeddings_dir, base_dir, model, args.samples_per_timepoint, rng)
    if clips_df.empty:
        raise SystemExit("No valid clips found. Check embedding metadata and paths.")

    # Load hearing_age lookup for CHN from metadata.
    hearing_age_lookup = None
    if args.source == "CHN":
        if args.age_metadata is None:
            age_meta_path = data_dir / "metadata" / "metadata.csv"
        elif os.path.isabs(args.age_metadata):
            age_meta_path = Path(args.age_metadata)
        else:
            age_meta_path = (data_dir / args.age_metadata).resolve()
        hearing_age_lookup = load_hearing_age_from_processed(age_meta_path)
        if not hearing_age_lookup.empty:
            print(
                f"Loaded hearing_age from metadata "
                f"({len(hearing_age_lookup)} child_id/timepoint rows)."
            )

    print(f"Sampled {len(clips_df)} clips. Loading embeddings from {embeddings_dir}...")

    meta_df, emb_stack = load_embeddings_for_sampled_clips(
        embeddings_dir, base_dir, clips_df, model, layers, hearing_age_lookup, rng
    )
    if meta_df.empty:
        raise SystemExit("No embeddings loaded for sampled clips. Check model/layers and metadata.")

    meta_df["clip_path"] = meta_df.apply(
        lambda r: resolve_clip_path(
            r["child_id"],
            r["timepoint"],
            r["clip_basename"],
            diarized_clips_dir,
            clip_segment_subdir,
        ),
        axis=1,
    )

    from concurrent.futures import ThreadPoolExecutor

    n_workers = 4
    paths = meta_df["clip_path"].tolist()
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        f0_stats = list(tqdm(
            executor.map(extract_f0_stats, paths),
            total=len(paths),
            desc="Extracting f0 (mean, std) per clip",
        ))
    meta_df["mean_f0"] = [p[0] for p in f0_stats]
    meta_df["std_f0"] = [p[1] for p in f0_stats]

    max_resample_rounds = 20
    for round_idx in range(max_resample_rounds):
        grp = meta_df.groupby([meta_df["child_id"].astype(str), meta_df["timepoint"].astype(str)])
        n_valid_ser = grp["mean_f0"].apply(lambda s: s.notna().sum())
        needs_more = n_valid_ser[n_valid_ser < args.samples_per_timepoint]
        if needs_more.empty:
            break
        exclude_by_group = {}
        n_sample_by_group = {}
        groups_to_sample = set()
        n_valid_by_key = {}
        for (cid, tp), nv in needs_more.items():
            key = (str(cid), str(tp))
            n_valid_by_key[key] = int(nv)
            sub = meta_df[
                (meta_df["child_id"].astype(str) == str(cid))
                & (meta_df["timepoint"].astype(str) == str(tp))
            ]
            exclude_by_group[key] = set(sub["clip_basename"].astype(str))
            n_needed = args.samples_per_timepoint - int(nv)
            n_sample_by_group[key] = max(n_needed * 2, n_needed + 10)
            groups_to_sample.add(key)
        resample_clips = collect_and_sample_clips_from_embeddings(
            embeddings_dir, base_dir, model, args.samples_per_timepoint, rng,
            exclude_by_group=exclude_by_group,
            n_sample_by_group=n_sample_by_group,
            groups_to_sample=groups_to_sample,
        )
        if resample_clips.empty:
            print(f"Resample round {round_idx + 1}: no more clips. Stopping.")
            break
        resample_meta, resample_emb = load_embeddings_for_sampled_clips(
            embeddings_dir, base_dir, resample_clips, model, layers, hearing_age_lookup, rng
        )
        if resample_meta.empty:
            break
        resample_meta["clip_path"] = resample_meta.apply(
            lambda row: resolve_clip_path(
                row["child_id"],
                row["timepoint"],
                row["clip_basename"],
                diarized_clips_dir,
                clip_segment_subdir,
            ),
            axis=1,
        )
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            resample_f0 = list(executor.map(extract_f0_stats, resample_meta["clip_path"].tolist()))
        resample_meta["mean_f0"] = [p[0] for p in resample_f0]
        resample_meta["std_f0"] = [p[1] for p in resample_f0]

        append_parts = []
        append_emb_indices = []
        for key in sorted(groups_to_sample):
            cid, tp = key
            current_valid = n_valid_by_key.get(key, 0)
            n_add = args.samples_per_timepoint - current_valid
            if n_add <= 0:
                continue
            sub = resample_meta[
                (resample_meta["child_id"].astype(str) == cid)
                & (resample_meta["timepoint"].astype(str) == tp)
                & resample_meta["mean_f0"].notna()
            ].head(n_add)
            if sub.empty:
                continue
            append_parts.append(sub)
            for i in sub.index:
                append_emb_indices.append(resample_meta.index.get_loc(i))
        if not append_parts:
            break
        append_meta = pd.concat(append_parts, ignore_index=True)
        append_emb = resample_emb[append_emb_indices]
        offset = len(meta_df)
        append_meta["embedding_row_idx"] = np.arange(offset, offset + len(append_meta))
        meta_df = pd.concat([meta_df, append_meta], ignore_index=True)
        emb_stack = np.concatenate([emb_stack, append_emb], axis=0)
        print(f"Resample round {round_idx + 1}: added {len(append_meta)} clips with valid f0.")

    seg_meta = load_segment_metadata_features(diarized_clips_dir, args.source)
    if not seg_meta.empty:
        meta_df = meta_df.merge(
            seg_meta,
            on=["child_id", "timepoint", "clip_basename"],
            how="left",
        )
    else:
        meta_df["vocalization_length"] = np.nan
        meta_df["mean_dB"] = np.nan
        meta_df["peak_dB"] = np.nan
        meta_df["utt_count"] = np.nan
        meta_df["utt_length"] = np.nan

    if args.source != "CHN" and "hearing_age" in meta_df.columns:
        meta_df = meta_df.drop(columns=["hearing_age"])

    # Backfill hearing_age from age_metadata for rows that have f0 but missing hearing_age
    if args.source == "CHN" and "hearing_age" in meta_df.columns and hearing_age_lookup is not None and not hearing_age_lookup.empty:
        has_f0 = meta_df["mean_f0"].notna()
        missing_ha = meta_df["hearing_age"].isna()
        to_backfill = has_f0 & missing_ha
        if to_backfill.any():
            ha_lookup = hearing_age_lookup.set_index(["child_id", "timepoint"])["hearing_age"]
            backfill_keys = meta_df.loc[to_backfill, ["child_id", "timepoint"]].apply(
                lambda r: (str(r["child_id"]), str(r["timepoint"])), axis=1
            )
            meta_df.loc[to_backfill, "hearing_age"] = backfill_keys.map(
                lambda k: ha_lookup.loc[k] if k in ha_lookup.index else np.nan
            )
            backfilled_pairs = meta_df.loc[to_backfill & meta_df["hearing_age"].notna(), ["child_id", "timepoint"]].drop_duplicates()
            if len(backfilled_pairs) > 0:
                pairs_str = sorted(backfilled_pairs.apply(lambda r: f"{r['child_id']},{r['timepoint']}", axis=1).tolist())
                print(f"Backfilled hearing_age for {len(backfilled_pairs)} CHN (child_id, timepoint) pairs: {pairs_str}")

    meta_df = meta_df.sort_values(["child_id", "timepoint"])
    meta_df.to_csv(csv_path, index=False)
    print(f"Wrote {len(meta_df)} rows to {csv_path}.")

    if emb_stack.size > 0:
        npy_path = out_dir / "embeddings.npy"
        np.save(npy_path, emb_stack, allow_pickle=False)
        print(f"Wrote embeddings shape {emb_stack.shape} to {npy_path}.")

    print(f"Done. Output folder: {out_dir}")


if __name__ == "__main__":
    main()
