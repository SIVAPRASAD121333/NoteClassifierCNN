"""
Train NoteClassifierCNN on the prepared 70/20/10 split
======================================================
Expects `prepare_dataset.py` to have produced:

    data/train/specs.npy + labels.npy
    data/val/specs.npy   + labels.npy
    data/test/specs.npy  + labels.npy

The heavy lifting (dataset, loss, train step, early stopping, plotting)
is reused from training_loop.py and model.py.

Run (this performs the actual training):

    python train_nsynth.py
    python train_nsynth.py --epochs 30 --batch-size 128 --lr 3e-4

Nothing is trained automatically by importing this module.
"""

import argparse
import json
import os
import sys

# Windows consoles often default to cp1252; avoid crashes on non-ASCII prints.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import NoteClassifierCNN
from training_loop import (
    NSynthDataset,
    setup_loss_and_optimizer,
    train,
    evaluate,
    plot_training,
)

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def build_loader(cache_dir, batch_size, augment, device, workers, max_samples=None):
    """Create a memmap-backed DataLoader for one split."""
    specs_path = os.path.join(cache_dir, "specs.npy")
    labels_path = os.path.join(cache_dir, "labels.npy")
    if not (os.path.exists(specs_path) and os.path.exists(labels_path)):
        raise FileNotFoundError(
            f"Missing cache in {cache_dir!r}. Run `python prepare_dataset.py` first.")

    ds = NSynthDataset(
        nsynth_root=None,
        cache_dir=cache_dir,
        n_mels=64,
        n_frames=345,
        max_samples=max_samples,
        augment=augment,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=augment,                 # train shuffles, eval never does
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
        drop_last=False,
    )
    return ds, loader


def main():
    ap = argparse.ArgumentParser(description="Train NoteClassifierCNN on the prepared split")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="limit each split (useful for a quick sanity check)")
    ap.add_argument("--weights-out", default="note_classifier_weights.pt")
    ap.add_argument("--history-out", default="training_history.json")
    ap.add_argument("--curves-out", default="training_curves.png")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    train_ds, train_loader = build_loader(
        os.path.join(args.data_dir, "train"),
        args.batch_size, augment=True, device=device,
        workers=args.workers, max_samples=args.max_samples)
    val_ds, val_loader = build_loader(
        os.path.join(args.data_dir, "val"),
        args.batch_size, augment=False, device=device,
        workers=args.workers, max_samples=args.max_samples)
    test_ds, test_loader = build_loader(
        os.path.join(args.data_dir, "test"),
        args.batch_size, augment=False, device=device,
        workers=args.workers, max_samples=args.max_samples)

    print(f"Split sizes -> train={len(train_ds):,}  "
          f"val={len(val_ds):,}  test={len(test_ds):,}")

    model = NoteClassifierCNN(n_mels=64, n_frames=345, n_classes=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    criterion, optimizer = setup_loss_and_optimizer(model, learning_rate=args.lr)

    print("\nStarting training...\n")
    history = train(
        model, train_loader, val_loader,
        criterion, optimizer,
        n_epochs=args.epochs,
        device=device,
        patience=args.patience,
    )

    # train() restores the best weights only when early stopping fires.
    # Load the best checkpoint unconditionally so the saved model is always
    # the best-validation-loss one.
    if os.path.exists("best_weights.pt"):
        model.load_state_dict(torch.load("best_weights.pt", map_location=device))
        print("Loaded best checkpoint: best_weights.pt")

    # Save history first so a plotting failure can never lose the run log.
    with open(args.history_out, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    print(f"Saved: {args.history_out}")

    # Plotting is optional: never abort a finished training run because a PNG
    # could not be written.
    try:
        curves_path = plot_training(history, out_path=args.curves_out)
        print(f"Training curves: {curves_path}")
    except Exception as exc:
        print(f"[WARN] Could not generate training curves: {exc}")

    torch.save(model.state_dict(), args.weights_out)
    print(f"Saved: {args.weights_out}")

    # ---- Held-out test evaluation ----
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print("\n" + "=" * 52)
    print(f"Test loss     : {test_loss:.4f}")
    print(f"Test accuracy : {test_acc * 100:.2f}%")
    print("=" * 52)

    # Per-class test accuracy (chance level = 1/12 = 8.33%)
    model.eval()
    correct = np.zeros(12, dtype=np.int64)
    total = np.zeros(12, dtype=np.int64)
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            pred = torch.argmax(model(batch_x), dim=1).cpu().numpy()
            true = batch_y.numpy()
            for c in range(12):
                mask = true == c
                total[c] += int(mask.sum())
                correct[c] += int((pred[mask] == c).sum())

    print("\nPer-class test accuracy:")
    for c in range(12):
        if total[c]:
            print(f"  {NOTE_NAMES[c]:3s} {correct[c]:4d}/{total[c]:4d} "
                  f"({correct[c] / total[c] * 100:5.1f}%)")


if __name__ == "__main__":
    main()
