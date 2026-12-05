"""
Evaluate a trained NoteClassifierCNN
====================================
Computes accuracy, balanced accuracy, precision / recall / F1 (macro, weighted,
per class), top-k accuracy, log loss, Cohen's kappa, MCC, ROC-AUC, PR-AUC,
calibration (ECE / Brier), confusion matrices and inference speed.

Writes everything to reports/ (JSON, CSV, TXT and PNG figures).

Usage
-----
    python evaluate_metrics.py                       # test split, best weights
    python evaluate_metrics.py --split val
    python evaluate_metrics.py --weights note_classifier_weights.pt
    python evaluate_metrics.py --out-dir reports --no-plots

This script only runs inference. It never calls backward() or optimizer.step().
"""

import argparse
import csv
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    top_k_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    log_loss,
)

from sklearn.preprocessing import label_binarize

from model import NoteClassifierCNN
from training_loop import NSynthDataset

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
N_CLASSES = 12


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def load_model(weights_path, device):
    model = NoteClassifierCNN(n_mels=64, n_frames=345, n_classes=N_CLASSES)
    try:
        state = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def find_manifest_row(manifest, idx):
    return manifest.get(int(idx))


def load_manifest(path):
    if not os.path.exists(path):
        return {}
    rows = {}
    with open(path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows[int(row["index"])] = row
    return rows


def expected_calibration_error(y_true, probs, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi)
        n = int(mask.sum())
        if n:
            ece += (n / len(y_true)) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(y_true, probs):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def to_python(obj):
    if isinstance(obj, dict):
        return {str(k): to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------
def run_inference(model, loader, device):
    """Forward pass over the split; returns logits, labels and timing."""
    all_logits, all_labels = [], []
    n_samples = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            logits = model(batch_x)
            all_logits.append(logits.detach().cpu())
            all_labels.append(batch_y)
            n_samples += batch_y.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    logits = torch.cat(all_logits).numpy().astype(np.float64)
    labels = torch.cat(all_labels).numpy().astype(np.int64)
    probs = F.softmax(torch.from_numpy(logits), dim=1).numpy()

    peak_mem = (torch.cuda.max_memory_allocated() / 1e6
                if device.type == "cuda" else None)

    end_to_end = {
        "samples": n_samples,
        "total_seconds": elapsed,
        "latency_ms_per_sample": elapsed / n_samples * 1000.0,
        "throughput_samples_per_sec": n_samples / elapsed,
        "peak_gpu_memory_mb": peak_mem,
    }
    return logits, probs, labels, end_to_end


def benchmark_batch1(model, device, n_iters=100):
    """Pure forward-pass latency for a single sample (warmup + timed loop)."""
    x = torch.randn(1, 1, 64, 345, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times = []
        for _ in range(n_iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000.0)

    times = np.array(times)
    return {
        "iterations": n_iters,
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std()),
        "min_ms": float(times.min()),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
    }


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def plot_confusion(cm, out_path):
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))

    for ax, data, title, fmt in [
        (axes[0], cm, "Confusion matrix (counts)", "d"),
        (axes[1], cm_norm, "Confusion matrix (row-normalised)", ".2f"),
    ]:
        im = ax.imshow(data, cmap="Blues", vmin=0,
                       vmax=(data.max() if fmt == "d" else 1.0))
        ax.set_xticks(range(N_CLASSES))
        ax.set_yticks(range(N_CLASSES))
        ax.set_xticklabels(NOTE_NAMES)
        ax.set_yticklabels(NOTE_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        thresh = data.max() / 2.0
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                if fmt == "d":
                    text = f"{int(data[i, j])}"
                else:
                    text = f"{data[i, j]:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=7,
                        color="white" if data[i, j] > thresh else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("NoteClassifierCNN — Confusion matrix", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_per_class(precision, recall, f1, support, out_path):
    x = np.arange(N_CLASSES)
    width = 0.27
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(x - width, precision, width, label="Precision", color="steelblue")
    ax.bar(x, recall, width, label="Recall", color="darkorange")
    ax.bar(x + width, f1, width, label="F1", color="seagreen")

    for i in range(N_CLASSES):
        ax.text(x[i], 1.015, f"n={int(support[i])}", ha="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(NOTE_NAMES)
    ax.set_ylim(0, 1.10)
    ax.set_ylabel("Score")
    ax.set_title("Per-class precision / recall / F1")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_curves(y_true, probs, roc_aucs, ap_scores, out_path):
    from sklearn.metrics import roc_curve, precision_recall_curve
    from sklearn.preprocessing import label_binarize

    binary = label_binarize(y_true, classes=list(range(N_CLASSES)))
    colors = plt.cm.tab20(np.linspace(0, 1, N_CLASSES))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for c in range(N_CLASSES):
        fpr, tpr, _ = roc_curve(binary[:, c], probs[:, c])
        axes[0].plot(fpr, tpr, color=colors[c], lw=1.2,
                     label=f"{NOTE_NAMES[c]} ({roc_aucs[c]:.3f})")

        prec, rec, _ = precision_recall_curve(binary[:, c], probs[:, c])
        axes[1].plot(rec, prec, color=colors[c], lw=1.2,
                     label=f"{NOTE_NAMES[c]} ({ap_scores[c]:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (one-vs-rest)")
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves (one-vs-rest)")
    axes[1].legend(fontsize=7, ncol=2)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_confidence(y_true, probs, out_path, n_bins=15):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = pred == y_true

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(conf[correct], bins=20, alpha=0.65, label="Correct",
                 color="seagreen", edgecolor="black")
    axes[0].hist(conf[~correct], bins=20, alpha=0.65, label="Incorrect",
                 color="coral", edgecolor="black")
    axes[0].set_xlabel("Top-1 confidence")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Confidence distribution")
    axes[0].legend()

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc, bin_conf = [], []
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1])
        if mask.sum():
            bin_acc.append(correct[mask].mean())
            bin_conf.append(conf[mask].mean())
    axes[1].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    axes[1].bar(bin_conf, bin_acc, width=0.06, alpha=0.7,
                color="steelblue", label="Model")
    axes[1].set_xlabel("Mean predicted confidence")
    axes[1].set_ylabel("Empirical accuracy")
    axes[1].set_title("Reliability diagram")
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Compute performance metrics for NoteClassifierCNN")
    ap.add_argument("--weights", default="best_weights.pt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--benchmark-iters", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    if device.type == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")

    if not os.path.exists(args.weights):
        raise FileNotFoundError(
            f"Weights not found: {args.weights}. Train first with train_nsynth.py")

    cache_dir = os.path.join(args.data_dir, args.split)
    dataset = NSynthDataset(None, cache_dir, n_mels=64, n_frames=345,
                            augment=False)

    pin = device.type == "cuda"
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=pin,
        persistent_workers=(args.workers > 0),
    )

    print(f"Loading weights: {args.weights}")
    model = load_model(args.weights, device)

    print("Running inference ...")
    logits, probs, y_true, end_to_end = run_inference(model, loader, device)
    y_pred = probs.argmax(axis=1)
    n = len(y_true)
    print(f"Done: {n:,} samples in {end_to_end['total_seconds']:.2f}s")

    # ---- Core metrics ----
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    top3 = top_k_accuracy_score(y_true, probs, k=3, labels=list(range(N_CLASSES)))
    top5 = top_k_accuracy_score(y_true, probs, k=5, labels=list(range(N_CLASSES)))
    logloss = log_loss(y_true, probs, labels=list(range(N_CLASSES)))
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), average="macro", zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), average="weighted", zero_division=0)
    p_micro, r_micro, f1_micro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), average="micro", zero_division=0)

    p_cls, r_cls, f1_cls, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), average=None, zero_division=0)

    # ---- Confusion matrix ----
    cm = confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES)))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    # ---- One-vs-rest ROC / PR ----
    binary = label_binarize(y_true, classes=list(range(N_CLASSES)))
    roc_aucs = np.array([
        roc_auc_score(binary[:, c], probs[:, c]) for c in range(N_CLASSES)])
    ap_scores = np.array([
        average_precision_score(binary[:, c], probs[:, c]) for c in range(N_CLASSES)])
    roc_macro = roc_auc_score(binary, probs, average="macro", multi_class="ovr")
    roc_weighted = roc_auc_score(binary, probs, average="weighted", multi_class="ovr")
    ap_macro = float(ap_scores.mean())
    ap_weighted = float(np.average(ap_scores, weights=support))

    # ---- Calibration / confidence ----
    ece = expected_calibration_error(y_true, probs)
    brier = multiclass_brier(y_true, probs)
    conf = probs.max(axis=1)
    correct = y_pred == y_true

    # ---- Inference benchmark ----
    batch1 = benchmark_batch1(model, device, n_iters=args.benchmark_iters)

    metrics = {
        "weights": args.weights,
        "split": args.split,
        "num_samples": int(n),
        "device": str(device),
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "top3_accuracy": float(top3),
        "top5_accuracy": float(top5),
        "log_loss": float(logloss),
        "cohen_kappa": float(kappa),
        "matthews_corrcoef": float(mcc),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "precision_micro": float(p_micro),
        "recall_micro": float(r_micro),
        "f1_micro": float(f1_micro),
        "roc_auc_macro_ovr": float(roc_macro),
        "roc_auc_weighted_ovr": float(roc_weighted),
        "pr_auc_macro": ap_macro,
        "pr_auc_weighted": ap_weighted,
        "ece_15_bins": ece,
        "brier_score": brier,
        "mean_confidence": float(conf.mean()),
        "mean_confidence_correct": float(conf[correct].mean()) if correct.any() else None,
        "mean_confidence_incorrect": float(conf[~correct].mean()) if (~correct).any() else None,
        "inference_end_to_end": end_to_end,
        "inference_batch1": batch1,
        "per_class": {
            NOTE_NAMES[c]: {
                "precision": float(p_cls[c]),
                "recall": float(r_cls[c]),
                "f1": float(f1_cls[c]),
                "support": int(support[c]),
                "roc_auc_ovr": float(roc_aucs[c]),
                "pr_auc": float(ap_scores[c]),
            } for c in range(N_CLASSES)
        },
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }

    # ---- Console summary ----
    print("\n" + "=" * 60)
    print(f"Performance on {args.split} split ({n:,} samples)")
    print("=" * 60)
    print(f"Accuracy           : {acc * 100:6.2f}%")
    print(f"Balanced accuracy  : {bal_acc * 100:6.2f}%")
    print(f"Top-3 accuracy     : {top3 * 100:6.2f}%")
    print(f"Top-5 accuracy     : {top5 * 100:6.2f}%")
    print(f"Log loss           : {logloss:.4f}")
    print(f"Cohen's kappa      : {kappa:.4f}")
    print(f"MCC                : {mcc:.4f}")
    print(f"Precision (macro)  : {p_macro:.4f}")
    print(f"Recall    (macro)  : {r_macro:.4f}")
    print(f"F1        (macro)  : {f1_macro:.4f}")
    print(f"Precision (weighted): {p_weighted:.4f}")
    print(f"Recall    (weighted): {r_weighted:.4f}")
    print(f"F1        (weighted): {f1_weighted:.4f}")
    print(f"ROC-AUC (macro OvR): {roc_macro:.4f}")
    print(f"PR-AUC  (macro)    : {ap_macro:.4f}")
    print(f"ECE (15 bins)      : {ece:.4f}")
    print(f"Brier score        : {brier:.4f}")
    print(f"Mean confidence    : {conf.mean():.4f}")
    print(f"  correct / wrong  : {metrics['mean_confidence_correct']:.4f} / "
          f"{metrics['mean_confidence_incorrect']:.4f}")
    print(f"Throughput         : {end_to_end['throughput_samples_per_sec']:.1f} samples/s "
          f"({end_to_end['latency_ms_per_sample']:.3f} ms/sample end-to-end)")
    print(f"Batch-1 latency    : {batch1['mean_ms']:.3f} ± {batch1['std_ms']:.3f} ms")
    print("\nPer-class metrics:")
    print(f"  {'Class':5s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'AUC':>6s} {'AP':>6s} {'n':>6s}")
    for c in range(N_CLASSES):
        d = metrics["per_class"][NOTE_NAMES[c]]
        print(f"  {NOTE_NAMES[c]:5s} {d['precision']:6.3f} {d['recall']:6.3f} "
              f"{d['f1']:6.3f} {d['roc_auc_ovr']:6.3f} {d['pr_auc']:6.3f} "
              f"{d['support']:6d}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=list(range(N_CLASSES)),
                                target_names=NOTE_NAMES, digits=4, zero_division=0))

    print("Confusion matrix (rows = true, cols = predicted):")
    header = "      " + " ".join(f"{name:>4s}" for name in NOTE_NAMES)
    print(header)
    for c in range(N_CLASSES):
        print(f"  {NOTE_NAMES[c]:4s}" + " ".join(f"{v:4d}" for v in cm[c]))

    # ---- Write reports ----
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(to_python(metrics), fh, indent=2)

    with open(os.path.join(args.out_dir, "classification_report.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(classification_report(y_true, y_pred, labels=list(range(N_CLASSES)),
                                       target_names=NOTE_NAMES, digits=4,
                                       zero_division=0))
        fh.write("\nConfusion matrix (rows = true, cols = predicted)\n")
        fh.write(header + "\n")
        for c in range(N_CLASSES):
            fh.write(f"  {NOTE_NAMES[c]:4s}" + " ".join(f"{v:4d}" for v in cm[c]) + "\n")

    with open(os.path.join(args.out_dir, "per_class_metrics.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["class", "precision", "recall", "f1", "roc_auc_ovr", "pr_auc", "support"])
        for c in range(N_CLASSES):
            d = metrics["per_class"][NOTE_NAMES[c]]
            w.writerow([NOTE_NAMES[c], f"{d['precision']:.6f}", f"{d['recall']:.6f}",
                        f"{d['f1']:.6f}", f"{d['roc_auc_ovr']:.6f}",
                        f"{d['pr_auc']:.6f}", d["support"]])

    with open(os.path.join(args.out_dir, "confusion_matrix.csv"), "w", newline="",
              encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["true\\pred"] + NOTE_NAMES)
        for c in range(N_CLASSES):
            w.writerow([NOTE_NAMES[c]] + cm[c].tolist())

    # Per-sample predictions (mapped back to the manifest when available)
    manifest = load_manifest(os.path.join(args.data_dir, "manifest.csv"))
    split_file = os.path.join(args.data_dir, "split_indices.npz")
    split_idx = np.load(split_file)[args.split] if os.path.exists(split_file) else None

    with open(os.path.join(args.out_dir, "predictions.csv"), "w", newline="",
              encoding="utf-8") as fh:
        prob_cols = [f"prob_{name}" for name in NOTE_NAMES]
        fieldnames = (["index", "note_str", "pitch", "instrument_family_str",
                       "instrument_str", "true_label", "true_note",
                       "pred_label", "pred_note", "confidence", "correct"] + prob_cols)
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for i in range(n):
            row = {
                "true_label": int(y_true[i]),
                "true_note": NOTE_NAMES[int(y_true[i])],
                "pred_label": int(y_pred[i]),
                "pred_note": NOTE_NAMES[int(y_pred[i])],
                "confidence": f"{conf[i]:.6f}",
                "correct": int(correct[i]),
            }
            src_idx = int(split_idx[i]) if split_idx is not None else i
            meta = find_manifest_row(manifest, src_idx)
            row["index"] = src_idx
            for key in ["note_str", "pitch", "instrument_family_str", "instrument_str"]:
                row[key] = meta.get(key, "") if meta else ""
            for c, name in enumerate(NOTE_NAMES):
                row[f"prob_{name}"] = f"{probs[i, c]:.6f}"
            w.writerow(row)

    # ---- Plots ----
    if not args.no_plots:
        plot_confusion(cm, os.path.join(args.out_dir, "confusion_matrix.png"))
        plot_per_class(p_cls, r_cls, f1_cls, support,
                       os.path.join(args.out_dir, "per_class_metrics.png"))
        plot_curves(y_true, probs, roc_aucs, ap_scores,
                    os.path.join(args.out_dir, "roc_pr_curves.png"))
        plot_confidence(y_true, probs,
                        os.path.join(args.out_dir, "confidence_calibration.png"))

    print(f"\nReports written to: {args.out_dir}/")
    print("  metrics.json, classification_report.txt, per_class_metrics.csv,")
    print("  confusion_matrix.csv, predictions.csv")
    if not args.no_plots:
        print("  confusion_matrix.png, per_class_metrics.png,")
        print("  roc_pr_curves.png, confidence_calibration.png")


if __name__ == "__main__":
    main()
