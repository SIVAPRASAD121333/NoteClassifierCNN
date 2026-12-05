"""
Prepare the NSynth TFRecord for training
========================================
Reads Dataset/nsynth-valid.tfrecord, analyses it, splits it into
train / validation / test = 70 / 20 / 10 (stratified by pitch class),
and writes merged mel-spectrogram caches that training_loop.py can read.

Output layout
-------------
data/
    manifest.csv            # per-clip metadata + which split it landed in
    split_indices.npz       # train_idx / val_idx / test_idx into the TFRecord
    analysis.json           # dataset statistics
    train/specs.npy         # (N_train, 64, 345) float32
    train/labels.npy        # (N_train,) int64, values 0..11
    val/specs.npy  ... etc
    test/specs.npy ... etc

Usage
-----
    python prepare_dataset.py                    # analyse + split + precompute
    python prepare_dataset.py --no-precompute    # split only (fast)
    python prepare_dataset.py --ratios 0.7 0.2 0.1 --seed 42

The mel-spectrogram settings match precompute_cache.py / training_loop.py
exactly, so the caches drop straight into the existing model pipeline.
"""

import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
import librosa
from sklearn.model_selection import train_test_split

from tfrecord_reader import iter_records, parse_example

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# Must match precompute_cache.py / training_loop.py
SR = 22050
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256
N_FRAMES = 345
FMIN = 80
FMAX = 8000


# ----------------------------------------------------------------------
# 1. Scan metadata
# ----------------------------------------------------------------------
def scan_tfrecord(path):
    """One sequential pass over the TFRecord collecting cheap metadata."""
    meta = []
    for i, raw in enumerate(iter_records(path)):
        f = parse_example(raw)

        def i64(key, default=None):
            v = f.get(key, {}).get("int64")
            return v[0] if v else default

        def s(key, default="?"):
            v = f.get(key, {}).get("bytes")
            return v[0].decode("utf-8", errors="replace") if v else default

        pitch = int(i64("pitch"))
        meta.append({
            "index": i,
            "note_str": s("note_str"),
            "pitch": pitch,
            "label": pitch % 12,
            "instrument_str": s("instrument_str"),
            "instrument_family_str": s("instrument_family_str"),
            "instrument_source_str": s("instrument_source_str"),
            "velocity": int(i64("velocity", -1)),
            "sample_rate": int(i64("sample_rate", -1)),
        })
    return meta


def build_analysis(meta):
    labels = np.array([m["label"] for m in meta], dtype=np.int64)
    pitches = np.array([m["pitch"] for m in meta])
    class_counts = Counter(labels.tolist())
    family_counts = Counter(m["instrument_family_str"] for m in meta)
    source_counts = Counter(m["instrument_source_str"] for m in meta)
    velocity_counts = Counter(m["velocity"] for m in meta)
    sample_rates = sorted(set(m["sample_rate"] for m in meta))

    return {
        "num_examples": len(meta),
        "num_unique_note_str": len(set(m["note_str"] for m in meta)),
        "num_instruments": len(set(m["instrument_str"] for m in meta)),
        "audio_samples_per_clip": 64000,          # confirmed for this TFRecord
        "sample_rate_hz": sample_rates,
        "duration_seconds": 64000 / sample_rates[0] if sample_rates else None,
        "pitch_min": int(pitches.min()),
        "pitch_max": int(pitches.max()),
        "num_distinct_pitches": int(len(set(pitches.tolist()))),
        "class_counts": {NOTE_NAMES[c]: class_counts.get(c, 0) for c in range(12)},
        "instrument_family_counts": dict(sorted(family_counts.items())),
        "instrument_source_counts": dict(sorted(source_counts.items())),
        "velocity_counts": {str(k): v for k, v in sorted(velocity_counts.items())},
    }


# ----------------------------------------------------------------------
# 2. Stratified 70 / 20 / 10 split
# ----------------------------------------------------------------------
def stratified_split(labels, ratios=(0.7, 0.2, 0.1), seed=42):
    assert abs(sum(ratios) - 1.0) < 1e-9, "ratios must sum to 1"
    idx = np.arange(len(labels))

    # First peel off (val + test), then halve that remainder proportionally.
    temp_frac = ratios[1] + ratios[2]
    train_idx, temp_idx = train_test_split(
        idx, test_size=temp_frac, stratify=labels, random_state=seed, shuffle=True)

    # test_frac within temp = ratios[2] / (ratios[1] + ratios[2])
    test_share = ratios[2] / temp_frac
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_share,
        stratify=labels[temp_idx], random_state=seed, shuffle=True)

    return (np.sort(train_idx.astype(np.int32)),
            np.sort(val_idx.astype(np.int32)),
            np.sort(test_idx.astype(np.int32)))


# ----------------------------------------------------------------------
# 3. Precompute mel spectrograms straight from the TFRecord
# ----------------------------------------------------------------------
def precompute_splits(tfrecord_path, split_indices, labels, out_dir):
    """One sequential pass over the TFRecord; each clip is written into its split."""
    split_names = ["train", "val", "test"]
    split_of = np.full(len(labels), -1, dtype=np.int8)
    pos_of = np.full(len(labels), -1, dtype=np.int32)

    specs = {}
    for si, name in enumerate(split_names):
        idx = split_indices[name]
        split_of[idx] = si
        pos_of[idx] = np.arange(len(idx), dtype=np.int32)
        specs[name] = np.empty((len(idx), N_MELS, N_FRAMES), dtype=np.float32)

    filled = Counter()
    for i, raw in enumerate(iter_records(tfrecord_path)):
        si = split_of[i]
        if si < 0:
            continue
        f = parse_example(raw)
        audio = f.get("audio", {}).get("float")
        if audio is None:
            raise RuntimeError(f"Record {i} has no float audio")
        y = np.asarray(audio, dtype=np.float32)

        orig_sr = f.get("sample_rate", {}).get("int64")
        orig_sr = int(orig_sr[0]) if orig_sr else 16000
        if orig_sr != SR:
            y = librosa.resample(y, orig_sr=orig_sr, target_sr=SR)

        S = librosa.feature.melspectrogram(
            y=y, sr=SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
            n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
        S_db = librosa.power_to_db(S, ref=np.max)

        if S_db.shape[1] >= N_FRAMES:
            S_db = S_db[:, :N_FRAMES]
        else:
            pad = N_FRAMES - S_db.shape[1]
            S_db = np.pad(S_db, ((0, 0), (0, pad)),
                          mode="constant", constant_values=S_db.min())

        s_min, s_max = S_db.min(), S_db.max()
        if s_max > s_min:
            S_db = (S_db - s_min) / (s_max - s_min)

        name = split_names[si]
        specs[name][pos_of[i]] = S_db.astype(np.float32)
        filled[name] += 1
        if (i + 1) % 1000 == 0:
            print(f"  precomputed {i + 1:,} / {len(labels):,}")

    for name in split_names:
        d = os.path.join(out_dir, name)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "specs.npy"), specs[name])
        np.save(os.path.join(d, "labels.npy"),
                labels[split_indices[name]].astype(np.int64))
        print(f"  {name:5s}: {filled[name]:5,} samples -> {d}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tfrecord", default=os.path.join("Dataset", "nsynth-valid.tfrecord"))
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--ratios", nargs=3, type=float, default=(0.7, 0.2, 0.1),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-precompute", action="store_true",
                    help="only analyse and split; skip spectrogram cache generation")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 64)
    print("Scanning TFRecord metadata ...")
    print("=" * 64)
    meta = scan_tfrecord(args.tfrecord)
    analysis = build_analysis(meta)
    labels = np.array([m["label"] for m in meta], dtype=np.int64)

    print(f"Examples            : {analysis['num_examples']:,}")
    print(f"Unique note_str      : {analysis['num_unique_note_str']:,}")
    print(f"Clip length          : {analysis['audio_samples_per_clip']:,} samples "
          f"@ {analysis['sample_rate_hz']} Hz "
          f"= {analysis['duration_seconds']:.2f}s")
    print(f"Pitch range          : {analysis['pitch_min']} .. {analysis['pitch_max']} "
          f"({analysis['num_distinct_pitches']} distinct MIDI pitches)")
    print(f"Instrument families  : {analysis['instrument_family_counts']}")
    print(f"Instrument sources   : {analysis['instrument_source_counts']}")
    print("\nPitch-class distribution:")
    for name, count in analysis["class_counts"].items():
        pct = count / len(labels) * 100
        print(f"  {name:3s} {count:5,}  {pct:5.2f}%")

    print("\n" + "=" * 64)
    print(f"Splitting {args.ratios[0]:.0%} / {args.ratios[1]:.0%} / "
          f"{args.ratios[2]:.0%} (stratified by pitch class, seed={args.seed})")
    print("=" * 64)
    train_idx, val_idx, test_idx = stratified_split(labels, args.ratios, args.seed)
    split_indices = {"train": train_idx, "val": val_idx, "test": test_idx}

    for name, idx in split_indices.items():
        counts = Counter(labels[idx].tolist())
        print(f"{name:5s}: {len(idx):5,} samples  "
              f"({len(idx) / len(labels) * 100:5.2f}%)  "
              f"classes={[counts.get(c, 0) for c in range(12)]}")

    # Persist split + metadata
    np.savez(os.path.join(args.out_dir, "split_indices.npz"), **split_indices)
    with open(os.path.join(args.out_dir, "analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(analysis, fh, indent=2)

    split_col = np.empty(len(labels), dtype=object)
    for name, idx in split_indices.items():
        split_col[idx] = name
    with open(os.path.join(args.out_dir, "manifest.csv"), "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(meta[0].keys()) + ["split"])
        writer.writeheader()
        for m in meta:
            row = dict(m)
            row["split"] = split_col[m["index"]]
            writer.writerow(row)

    print(f"\nSaved: {args.out_dir}/split_indices.npz")
    print(f"Saved: {args.out_dir}/manifest.csv")
    print(f"Saved: {args.out_dir}/analysis.json")

    if not args.no_precompute:
        print("\n" + "=" * 64)
        print("Precomputing mel spectrograms -> data/<split>/specs.npy")
        print("=" * 64)
        precompute_splits(args.tfrecord, split_indices, labels, args.out_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
