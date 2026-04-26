"""Extract segments from LENA ITS files by speaker tag (spkr)."""

import argparse
import os
import numpy as np
import pandas as pd
from lxml import etree
from pydub import AudioSegment

SPKR_OPTIONS = [
    'CHN', 'FAN', 'MAN', 'CXN', 'FAF', 'MAF', 'CXF',
    'OLN', 'OLF', 'TVN', 'TVF', 'NON', 'NOF', 'SIL',
]


def extract_time(text):
    return float(text[2:-1])


def build_chn_utt_pool(input_root, allowed_child_timepoints, filter_child=None, filter_tp=None):
    """Collect empirical (childUttCnt, childUttLen) tuples from CHN segments."""
    pool = []
    child_ids = sorted([d for d in os.listdir(input_root) if os.path.isdir(os.path.join(input_root, d))])
    if filter_child:
        child_ids = [filter_child] if filter_child in child_ids else []
    for child_id in child_ids:
        child_path = os.path.join(input_root, child_id)
        tps = sorted([d for d in os.listdir(child_path) if os.path.isdir(os.path.join(child_path, d))])
        if filter_tp:
            tps = [filter_tp] if filter_tp in tps else []
        for tp in tps:
            if (child_id, tp) not in allowed_child_timepoints:
                continue
            tp_path = os.path.join(child_path, tp)
            wav_files = sorted([f for f in os.listdir(tp_path) if f.endswith('.wav')])
            for wav_file in wav_files:
                its_path = os.path.join(tp_path, wav_file.replace('.wav', '.its'))
                if not os.path.exists(its_path):
                    continue
                try:
                    doc = etree.parse(its_path)
                except Exception:
                    continue
                for seg in doc.iter('Segment'):
                    if seg.attrib.get('spkr') != 'CHN':
                        continue
                    cnt = seg.attrib.get('childUttCnt')
                    utt_len = seg.attrib.get('childUttLen')
                    if cnt is None or utt_len is None:
                        continue
                    if str(cnt).strip() == '' or str(utt_len).strip() == '':
                        continue
                    pool.append((cnt, utt_len))
    return pool


def find_segments(its_file, timepoint, child_id, spkr_tag, rng, chn_utt_pool):
    """Parse ITS and return segment dicts for the given spkr tag."""
    out = []
    try:
        doc = etree.parse(its_file)
        its_name = os.path.basename(its_file).replace('.its', '')
        for seg_id, seg in enumerate(doc.iter('Segment')):
            if seg.attrib['spkr'] != spkr_tag:
                continue
            onset = extract_time(seg.attrib['startTime'])
            offset = extract_time(seg.attrib['endTime'])
            wav_name = f"{int(onset)}_{spkr_tag}_{child_id}_{its_name}.wav"
            child_utt_cnt = seg.attrib.get('childUttCnt')
            child_utt_len = seg.attrib.get('childUttLen')
            if spkr_tag == 'FAN':
                child_utt_cnt = seg.attrib.get('femaleAdultUttCnt')
                child_utt_len = seg.attrib.get('femaleAdultUttLen')
            elif spkr_tag == 'MAN':
                child_utt_cnt = seg.attrib.get('maleAdultUttCnt')
                child_utt_len = seg.attrib.get('maleAdultUttLen')
            elif spkr_tag == 'CXN' and chn_utt_pool:
                sampled_cnt, sampled_len = chn_utt_pool[rng.integers(len(chn_utt_pool))]
                child_utt_cnt = sampled_cnt
                child_utt_len = sampled_len
            out.append({
                'child_id': child_id, 'timepoint': timepoint,
                'seg_id': seg_id, 'onset': onset, 'offset': offset,
                'duration': offset - onset,
                'average_dB': seg.attrib.get('average_dB'),
                'peak_dB': seg.attrib.get('peak_dB'),
                'childUttCnt': child_utt_cnt,
                'childUttLen': child_utt_len,
                'childCryVfxLen': seg.attrib.get('childCryVfxLen'),
                'femaleAdultUttCnt': seg.attrib.get('femaleAdultUttCnt'),
                'femaleAdultUttLen': seg.attrib.get('femaleAdultUttLen'),
                'maleAdultUttCnt': seg.attrib.get('maleAdultUttCnt'),
                'maleAdultUttLen': seg.attrib.get('maleAdultUttLen'),
                'femaleAdultWordCnt': seg.attrib.get('femaleAdultWordCnt'),
                'femaleAdultNonSpeechLen': seg.attrib.get('femaleAdultNonSpeechLen'),
                'maleAdultWordCnt': seg.attrib.get('maleAdultWordCnt'),
                'maleAdultNonSpeechLen': seg.attrib.get('maleAdultNonSpeechLen'),
                'its_file_name': its_name,
                'source_wav': os.path.basename(its_file).replace('.its', '.wav'),
                'wav_filename': os.path.join(timepoint, wav_name),
            })
    except Exception as e:
        print(f"Error parsing {its_file}: {e}")
    return out


def export_segments(segments, tp_path, output_root, child_id, timepoint):
    """Write segment WAVs under output_root/child_id/timepoint/."""
    if not segments:
        return
    out_dir = os.path.join(output_root, child_id, timepoint)
    os.makedirs(out_dir, exist_ok=True)
    by_src = {}
    for s in segments:
        src = s.get('source_wav')
        if src:
            by_src.setdefault(src, []).append(s)
    for src_wav, segs in by_src.items():
        wav_path = os.path.join(tp_path, src_wav)
        if not os.path.exists(wav_path):
            print(f"Warning: missing {wav_path}")
            continue
        try:
            full = AudioSegment.from_wav(wav_path)
        except Exception as e:
            print(f"Warning: could not load {wav_path}: {e}")
            continue
        for s in segs:
            chunk = full[int(s['onset'] * 1000):int(s['offset'] * 1000)]
            chunk.export(os.path.join(out_dir, os.path.basename(s['wav_filename'])), format="wav", bitrate="192k")


def null_entry(child_id, timepoint, wav_filename):
    return {
        'child_id': child_id, 'timepoint': timepoint,
        'seg_id': None, 'onset': None, 'offset': None, 'duration': None,
        'average_dB': None, 'peak_dB': None, 'childUttCnt': None,
        'childUttLen': None, 'childCryVfxLen': None, 'its_file_name': None,
        'femaleAdultUttCnt': None, 'femaleAdultUttLen': None,
        'maleAdultUttCnt': None, 'maleAdultUttLen': None,
        'femaleAdultWordCnt': None, 'femaleAdultNonSpeechLen': None,
        'maleAdultWordCnt': None, 'maleAdultNonSpeechLen': None,
        'wav_filename': wav_filename,
    }


def load_metadata_child_timepoint_pairs(metadata_csv_path):
    """Return set of (child_id, timepoint) from metadata CSV."""
    df = pd.read_csv(metadata_csv_path)
    if 'child_id' not in df.columns or 'timepoint' not in df.columns:
        raise ValueError(
            f"{metadata_csv_path} must contain child_id and timepoint columns"
        )
    return set(zip(df['child_id'].astype(str), df['timepoint'].astype(str)))


def process_source(input_root, output_root, spkr_tag, filter_child, filter_tp,
                   samples_per_timepoint, rng, allowed_child_timepoints):
    """Find segments from ITS/WAV under child_id/timepoint, export WAVs, return segment list.

    Only (child_id, timepoint) pairs present in allowed_child_timepoints are processed.

    This function always reprocesses matching timepoints and overwrites any existing
    segment WAVs and metadata in the output directory.
    """
    all_segments = []
    if not os.path.exists(input_root):
        print(f"Input not found: {input_root}")
        return all_segments
    child_ids = sorted([d for d in os.listdir(input_root) if os.path.isdir(os.path.join(input_root, d))])
    if filter_child:
        if filter_child not in child_ids:
            print(f"Warning: child_id '{filter_child}' not in {input_root}")
            return all_segments
        child_ids = [filter_child]
    chn_utt_pool = build_chn_utt_pool(
        input_root, allowed_child_timepoints, filter_child=filter_child, filter_tp=filter_tp
    ) if spkr_tag == 'CXN' else []
    if spkr_tag == 'CXN':
        print(f"CXN sampling pool size from CHN utterances: {len(chn_utt_pool)}")

    for child_id in child_ids:
        child_path = os.path.join(input_root, child_id)

        tps = sorted([d for d in os.listdir(child_path) if os.path.isdir(os.path.join(child_path, d))])
        if filter_tp:
            if filter_tp not in tps:
                print(f"Warning: timepoint '{filter_tp}' not found for {child_id}")
                continue
            tps = [filter_tp]

        for tp in tps:
            if (child_id, tp) not in allowed_child_timepoints:
                continue
            tp_path = os.path.join(child_path, tp)
            wav_files = sorted([f for f in os.listdir(tp_path) if f.endswith('.wav')])
            tp_segments = []
            for wav_file in wav_files:
                its_path = os.path.join(tp_path, wav_file.replace('.wav', '.its'))
                wav_path = os.path.join(tp_path, wav_file)
                if os.path.exists(its_path):
                    tp_segments.extend(find_segments(its_path, tp, child_id, spkr_tag, rng, chn_utt_pool))
                else:
                    print(f"ITS missing for {wav_path}, adding null entry.")
                    all_segments.append(null_entry(child_id, tp, os.path.join(tp, wav_file)))
                print(f"Processed recording: {child_id}/{tp}/{wav_file}")

            if samples_per_timepoint is not None and len(tp_segments) > samples_per_timepoint:
                tp_segments = rng.choice(tp_segments, size=samples_per_timepoint, replace=False).tolist()
            export_segments(tp_segments, tp_path, output_root, child_id, tp)
            all_segments.extend(tp_segments)
    return all_segments


def main():
    parser = argparse.ArgumentParser(
        description='Extract segments from LENA ITS files by speaker tag.',
        epilog=f"Spkr tags: {', '.join(SPKR_OPTIONS)}. Default: CHN."
    )
    parser.add_argument('--spkr', '--speaker', type=str, default='CHN', choices=SPKR_OPTIONS,
                        help='Speaker tag to extract')
    parser.add_argument('--list-spkr', action='store_true', help='Print speaker tags and exit')
    parser.add_argument('--child-id', '-c', type=str, help='Process only this child_id')
    parser.add_argument('--timepoint', '-t', type=str, help='Process only this timepoint')
    parser.add_argument('--samples-per-timepoint', type=int, default=None,
                        help='Max segments per (child_id, timepoint); default all')
    parser.add_argument('--sample-seed', type=int, default=42, help='Seed for sampling')
    parser.add_argument('--data-dir', type=str, default=None,
                        help='Root with child_id/timepoint directories containing ITS and WAV (default: data/recordings).')
    parser.add_argument('--output-dir', '-o', type=str, default=None,
                        help='Directory to write segments (default: data/created/diarized_clips).')
    parser.add_argument('--metadata', type=str, default=None,
                        help='CSV with child_id,timepoint rows; only those pairs are chopped '
                        '(default: data/metadata/metadata.csv).')
    args = parser.parse_args()

    if args.list_spkr:
        for t in SPKR_OPTIONS:
            print(t)
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_root = os.path.normpath(os.path.join(script_dir, "..", "..", "data"))
    created_root = os.path.join(data_root, "created")
    if args.data_dir is None:
        args.data_dir = os.path.join(data_root, "recordings")
    if args.output_dir is None:
        # Write diarized clips under data/created/diarized_clips by default
        args.output_dir = os.path.join(created_root, "diarized_clips")
    if args.metadata is None:
        args.metadata = os.path.join(data_root, "metadata", "metadata.csv")
    if not os.path.isfile(args.metadata):
        raise FileNotFoundError(f"Metadata CSV not found: {args.metadata}")

    spkr_tag = args.spkr
    rng = np.random.default_rng(args.sample_seed)
    data_dir = args.data_dir

    # Single output dir: output_dir/spkr_tag (recordings are child_id/timepoint with ITS and WAV)
    output_root = os.path.join(args.output_dir, spkr_tag)
    os.makedirs(output_root, exist_ok=True)
    allowed_pairs = load_metadata_child_timepoint_pairs(args.metadata)
    segs = process_source(
        data_dir, output_root, spkr_tag,
        args.child_id, args.timepoint, args.samples_per_timepoint, rng,
        allowed_pairs,
    )
    if segs:
        pd.DataFrame(segs).to_csv(os.path.join(output_root, "segments_metadata.csv"), index=False)
    print(f"Extracted {len(segs)} segments (spkr={spkr_tag})")


if __name__ == '__main__':
    main()
