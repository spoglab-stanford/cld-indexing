import os
import pandas as pd
import torch
import torchaudio
import numpy as np
from transformers import AutoFeatureExtractor, HubertModel
from tqdm import tqdm

TARGET_SAMPLE_RATE = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LAYER_INDICES = [6, 7, 8]


def load_hubert():
    feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
    model.to(DEVICE).eval()
    print(f"Loaded HuBERT on {DEVICE}")
    return feature_extractor, model


def get_embeddings(audio_array, feature_extractor, model, layer_indices=None):
    inputs = feature_extractor(
        audio_array,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    all_hidden_states = outputs.hidden_states
    num_layers = len(all_hidden_states)
    indices = sorted(set(layer_indices)) if layer_indices else list(range(num_layers))
    return {
        idx: torch.mean(all_hidden_states[idx], dim=1).cpu().numpy().squeeze()
        for idx in indices
    }


def _master_row(child_id, timepoint, layer_idx, output_path, num_embeddings, metadata_path):
    return {
        "child_id": child_id,
        "tp": timepoint,
        "model": "hubert",
        "layer": layer_idx,
        "embedding_path": output_path,
        "num_embeddings": num_embeddings,
        "metadata_path": metadata_path,
    }


def _append_master_rows(master_rows, child_id, timepoint, child_dir, layers_to_extract, n_emb):
    meta_path = os.path.join(child_dir, f"{timepoint}_metadata.csv")
    for layer_idx in layers_to_extract:
        master_rows.append(_master_row(
            child_id, timepoint, layer_idx,
            os.path.join(child_dir, f"layer_{layer_idx}", f"{timepoint}.npy"),
            n_emb, meta_path,
        ))


def discover_segment_groups(base_data_dir):
    groups = []
    if not os.path.isdir(base_data_dir):
        return groups
    for child_id in sorted(os.listdir(base_data_dir)):
        child_path = os.path.join(base_data_dir, child_id)
        if not os.path.isdir(child_path):
            continue
        for timepoint in sorted(os.listdir(child_path)):
            tp_path = os.path.join(child_path, timepoint)
            if not os.path.isdir(tp_path):
                continue
            wav_files = sorted([f for f in os.listdir(tp_path) if f.lower().endswith(".wav")])
            if not wav_files:
                continue
            groups.append(((child_id, timepoint), [os.path.join(timepoint, f) for f in wav_files]))
    return groups


def load_sm_clip_filter(sm_preds_csv_path, target_classification):
    allowed_targets = {"Canonical", "Speech", "Non-Canonical"}
    if target_classification not in allowed_targets:
        raise ValueError(
            "--speech-maturity-classification must be one of: Canonical, Speech, Non-Canonical."
        )
    sm_df = pd.read_csv(sm_preds_csv_path)

    id_col = (
        "wav_filename" if "wav_filename" in sm_df.columns
        else "clip_id" if "clip_id" in sm_df.columns
        else "id" if "id" in sm_df.columns
        else None
    )
    time_col = (
        "timepoint_segmeta" if "timepoint_segmeta" in sm_df.columns
        else "timepoint" if "timepoint" in sm_df.columns
        else None
    )
    class_col = (
        "classification" if "classification" in sm_df.columns
        else "prediction_class_name" if "prediction_class_name" in sm_df.columns
        else None
    )
    needed = {"child_id"}
    if id_col is None or time_col is None or class_col is None or not needed.issubset(set(sm_df.columns)):
        raise ValueError(
            "sm_preds csv must include child_id, timepoint/timepoint_segmeta, and either "
            "wav_filename|clip_id|id and classification|prediction_class_name columns."
        )

    sm_df = sm_df[["child_id", time_col, id_col, class_col]].copy()
    sm_df["base_clip_id"] = sm_df[id_col].astype(str)
    if id_col == "wav_filename":
        sm_df["base_clip_id"] = sm_df["base_clip_id"].apply(lambda p: os.path.splitext(os.path.basename(p))[0])
    else:
        sm_df["base_clip_id"] = sm_df["base_clip_id"].str.replace(r"_segment_\d+$", "", regex=True)
    sm_df[class_col] = sm_df[class_col].astype(str)
    sm_df["timepoint_key"] = sm_df[time_col].astype(str)

    # A clip belongs to:
    # - Canonical: all segment labels are Canonical
    # - Non-Canonical: all segment labels are Non-Canonical
    # - Speech: all segment labels are in {Canonical, Non-Canonical}, and at least one exists
    clip_ok = (
        sm_df.groupby(["child_id", "timepoint_key", "base_clip_id"])[class_col]
        .apply(
            lambda s: (
                set(s.dropna().tolist()) == {target_classification}
                if target_classification != "Speech"
                else (lambda labels: bool(labels) and labels.issubset({"Canonical", "Non-Canonical"}))(
                    set(s.dropna().tolist())
                )
            )
        )
        .reset_index(name="keep")
    )
    clip_ok = clip_ok[clip_ok["keep"]]

    allowed_by_pair = {}
    for (child_id, timepoint), sub in clip_ok.groupby(["child_id", "timepoint_key"]):
        allowed_by_pair[(str(child_id), str(timepoint))] = set(sub["base_clip_id"].astype(str).tolist())
    return allowed_by_pair


def process_metadata_file(
    base_data_dir,
    feature_extractor,
    model,
    output_base_dir,
    segment_subdir,
    master_rows,
    test_single=False,
    samples_per_timepoint=None,
    sm_allowed_clip_ids_by_pair=None,
):
    print(f"\nProcessing diarized clips: {base_data_dir}")
    discovered = discover_segment_groups(base_data_dir)
    grouped = []
    for (child_id, timepoint), wav_filenames in discovered:
        group_df = pd.DataFrame([{"wav_filename": wf} for wf in wav_filenames])
        if samples_per_timepoint is not None and len(group_df) > samples_per_timepoint:
            group_df = group_df.sample(n=samples_per_timepoint, random_state=42)
        grouped.append(((child_id, timepoint), group_df))

    if test_single and grouped:
        grouped = [grouped[0]]
    if not grouped:
        print(f"No (child_id, timepoint) with wav files found under {base_data_dir}")
        return

    if samples_per_timepoint and not test_single:
        print(f"Sampled up to {samples_per_timepoint} segments per (child_id, timepoint)")
    print(f"Found {len(grouped)} unique (child_id, timepoint) combinations")

    layers_to_extract = LAYER_INDICES
    output_root_segment = os.path.join(output_base_dir, segment_subdir)

    desc = "Processing clips" if not segment_subdir else f"Processing {segment_subdir}"
    for (child_id, timepoint), group_df in tqdm(grouped, desc=desc):
        # Current layout writes directly under output_base_dir/<child_id>/...
        # (segment_subdir is kept for backward compatibility; it is "" in current pipeline.)
        child_dir = os.path.join(output_base_dir, segment_subdir, str(child_id))
        metadata_output_path = os.path.join(child_dir, f"{timepoint}_metadata.csv")
        if samples_per_timepoint and len(group_df) > samples_per_timepoint:
            group_df = group_df.sample(n=samples_per_timepoint, random_state=42)
        if sm_allowed_clip_ids_by_pair is not None:
            allowed = sm_allowed_clip_ids_by_pair.get((str(child_id), str(timepoint)), set())
            group_df = group_df[group_df["wav_filename"].apply(
                lambda p: os.path.splitext(os.path.basename(str(p)))[0] in allowed
            )]
            if group_df.empty:
                continue
        group_df = group_df.sort_values(by=["wav_filename"]).reset_index(drop=True)

        all_layers_embeddings = {idx: [] for idx in layers_to_extract}
        metadata_rows = []
        for _, row in group_df.iterrows():
            wav_path = os.path.join(base_data_dir, str(child_id), row["wav_filename"])
            if not os.path.exists(wav_path):
                print(f"Warning: File not found: {wav_path}")
                continue
            waveform, _ = torchaudio.load(wav_path)
            waveform = waveform.squeeze(0)
            try:
                layer_embeddings = get_embeddings(waveform, feature_extractor, model, layers_to_extract)
                for layer_idx, emb in layer_embeddings.items():
                    all_layers_embeddings[layer_idx].append(emb)
                row_meta = row.to_dict()
                row_meta["embedding_index"] = len(metadata_rows)
                row_meta["wav_path"] = wav_path
                metadata_rows.append(row_meta)
            except Exception as e:
                print(f"Error processing {wav_path}: {e}")

        os.makedirs(child_dir, exist_ok=True)
        pd.DataFrame(metadata_rows).to_csv(metadata_output_path, index=False)
        n_emb = len(metadata_rows)
        for layer_idx in layers_to_extract:
            if not all_layers_embeddings[layer_idx]:
                continue
            layer_dir = os.path.join(child_dir, f"layer_{layer_idx}")
            os.makedirs(layer_dir, exist_ok=True)
            output_path = os.path.join(layer_dir, f"{timepoint}.npy")
            np.save(output_path, np.stack(all_layers_embeddings[layer_idx], axis=0))
        _append_master_rows(master_rows, child_id, timepoint, child_dir, layers_to_extract, n_emb)


def main(
    test_single=False,
    samples_per_timepoint=None,
    corpus="FAN",
    output_dir=None,
    diarized_clips_dir=None,
    speech_maturity_filter=False,
    speech_maturity_classification=None,
    sm_preds_csv_path="sm_preds.csv",
):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.normpath(os.path.join(script_dir, "..", "..", "data"))
    created_root = os.path.join(data_root, "created")
    if output_dir is None:
        # Write diarized embeddings under data/created/diarized_embeddings by default
        output_dir = os.path.join(created_root, "diarized_embeddings")
    if diarized_clips_dir is None:
        # Read diarized clips from data/created/diarized_clips by default
        diarized_clips_dir = os.path.join(created_root, "diarized_clips")

    master_rows = []
    output_base_dir = os.path.join(output_dir, corpus)
    # Current output layout: no segments*/ layer at all.
    # Sampling affects file contents, not the path.
    segment_subdir = ""
    segment_dir = os.path.join(diarized_clips_dir, corpus, "segments")
    if not os.path.isdir(segment_dir):
        segment_dir = os.path.join(diarized_clips_dir, corpus)

    feature_extractor, model = load_hubert()
    output_dir_for_model = os.path.join(output_base_dir, "hubert")
    sm_allowed_clip_ids_by_pair = None
    if speech_maturity_filter:
        if not speech_maturity_classification:
            raise ValueError("--speech-maturity-classification is required when --speech-maturity-filter is set.")
        sm_allowed_clip_ids_by_pair = load_sm_clip_filter(sm_preds_csv_path, speech_maturity_classification)
        print(
            f"Speech-maturity filtering enabled: keeping clips with all segments classified as "
            f"'{speech_maturity_classification}' from {sm_preds_csv_path}"
        )

    process_metadata_file(
        base_data_dir=segment_dir,
        feature_extractor=feature_extractor,
        model=model,
        output_base_dir=output_dir_for_model,
        segment_subdir=segment_subdir,
        master_rows=master_rows,
        test_single=test_single,
        samples_per_timepoint=samples_per_timepoint,
        sm_allowed_clip_ids_by_pair=sm_allowed_clip_ids_by_pair,
    )

    print("\nDone extracting embeddings for HuBERT")
    master_df = pd.DataFrame(
        master_rows,
        columns=["child_id", "tp", "model", "layer", "embedding_path", "num_embeddings", "metadata_path"],
    )
    os.makedirs(output_base_dir, exist_ok=True)
    master_path = os.path.join(output_base_dir, "embeddings_master_metadata.csv")
    if os.path.isfile(master_path):
        existing = pd.read_csv(master_path)
        existing = existing.drop(columns=["phi"], errors="ignore")
        master_df = pd.concat([existing, master_df], ignore_index=True)
    master_df.to_csv(master_path, index=False)
    print(f"\nSaved master metadata to: {master_path}\nAll embedding extraction complete!")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Test with a single clip")
    parser.add_argument("--samples-per-timepoint", type=int, default=None, metavar="N", help="Sample up to N segments per (child_id, timepoint)")
    parser.add_argument("--spkr", type=str, choices=["CHN", "FAN", "MAN", "CXN"], default="FAN", help="Corpus (default: FAN)")
    parser.add_argument("--output-dir", type=str, default=None, metavar="DIR", help="Output directory (default: data/created/diarized_embeddings)")
    parser.add_argument("--diarized-clips-dir", type=str, default=None, metavar="DIR", help="Root of diarized clips (default: data/created/diarized_clips)")
    parser.add_argument("--speech-maturity-filter", action="store_true", help="Enable filtering clips using speech-maturity predictions")
    parser.add_argument("--speech-maturity-classification", type=str, default=None, help="Only keep clips where all segments have this speech-maturity class")
    parser.add_argument("--sm-preds-csv-path", type=str, default="sm_preds.csv", metavar="CSV", help="Path to speech-maturity predictions csv (default: sm_preds.csv)")
    args = parser.parse_args()
    main(
        test_single=args.test,
        samples_per_timepoint=args.samples_per_timepoint,
        corpus=args.spkr,
        output_dir=args.output_dir,
        diarized_clips_dir=args.diarized_clips_dir,
        speech_maturity_filter=args.speech_maturity_filter,
        speech_maturity_classification=args.speech_maturity_classification,
        sm_preds_csv_path=args.sm_preds_csv_path,
    )
