"""
train_roberta.py
================

Fine-tunes roberta-base (+ a classification head) to predict the drug class of a
Reddit post, using data/processed/labelled.parquet from reddit_data_processing.py.

What one run does:
    1. Load the posts of one split (--split random | temporal) and one text column
       (--text-col text | text_masked).
    2. Tokenise once, without padding. Each batch is padded to its own longest post
       ("dynamic padding"), which is much faster than padding everything to 256.
    3. Train for --epochs epochs on split == "train". After every epoch: compute
       validation macro-F1, keep the best model, and save a checkpoint.
    4. Load the best epoch's model and predict the test set (for the temporal split
       also the "excluded" posts, marked in the `split` column of the predictions).
    5. Write predictions_test.parquet and metrics.json.

Everything is written to <out-dir>/<run-name>/ :
    best_model/                 best epoch (Hugging Face format: from_pretrained() can load it)
    checkpoint/last.pt          model + optimizer + scheduler state after the last finished epoch
    predictions_test.parquet    id, month, year, split, label, pred_label, prob_<class> ...
    metrics.json                settings, per-epoch history, test scores (overall, per class, per year)
    train.log                   copy of the console log

Resuming after a timeout:
    * Same machine / same Kaggle session: rerun the same command; it continues from
      checkpoint/last.pt.
    * New Kaggle session: add the previous run's output as input and pass
      --resume-from /kaggle/input/<that-output>/<run-name>. The run is copied to the
      new --out-dir and continues there.
    * --time-limit-hours (default 11) stops cleanly *between* epochs if the next
      epoch would not finish in time, so Kaggle's 12-hour limit never kills a run
      halfway through saving.

Examples:
    # local pilot run on 5% of the training data
    python scripts/train_roberta.py --split random --frac 0.05 --epochs 1

    # Kaggle
    !python /kaggle/input/<code-dataset>/train_roberta.py \\
        --data-dir /kaggle/input/<data-dataset> --out-dir /kaggle/working \\
        --split temporal --text-col text_masked
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

# __file__ does not exist when this code is pasted into a notebook cell.
try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # pragma: no cover
    ROOT = Path.cwd()

DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_OUT_DIR = ROOT / "outputs"
DATA_FILE = "labelled.parquet"

log = logging.getLogger("train_roberta")


# =============================================================================
# Arguments
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # What to train on
    p.add_argument("--split", choices=["random", "temporal"], required=True)
    p.add_argument("--text-col", choices=["text", "text_masked"], default="text")
    p.add_argument("--frac", type=float, default=1.0,
                   help="fraction of the training posts to use (stratified by class), for pilot runs")
    p.add_argument("--val-frac", type=float, default=1.0,
                   help="fraction of the validation posts to use; lower it to make pilot runs faster")
    # Training hyperparameters
    p.add_argument("--max-length", type=int, default=256, help="posts are truncated to this many tokens")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--warmup-ratio", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    # Paths and run management
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help=f"folder containing {DATA_FILE}")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="runs are written to <out-dir>/<run-name>/")
    p.add_argument("--run-name", default=None, help="default: <split>_<text-col>_seed<seed>[_frac<frac>]")
    p.add_argument("--model-name", default="roberta-base",
                   help="Hugging Face model id, or a local folder (e.g. a Kaggle model input without internet)")
    p.add_argument("--resume-from", type=Path, default=None,
                   help="run folder of an earlier, unfinished run (e.g. /kaggle/input/<prev-output>/<run-name>)")
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
    p.add_argument("--time-limit-hours", type=float, default=11.0,
                   help="stop between epochs if the next epoch would exceed this (0 = no limit)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=200, help="log training loss every N steps")
    args = p.parse_args(argv)

    if not 0 < args.frac <= 1 or not 0 < args.val_frac <= 1:
        p.error("--frac and --val-frac must be in (0, 1]")
    if args.run_name is None:
        args.run_name = f"{args.split}_{args.text_col}_seed{args.seed}"
        if args.frac < 1:
            args.run_name += f"_frac{args.frac:g}"
    return args


# =============================================================================
# Reproducibility and logging
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(run_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "train.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)


# =============================================================================
# Data
# =============================================================================


def load_splits(args) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Read labelled.parquet and return train / val / test DataFrames plus the class list.

    * train: split == "train". Posts marked "train_unused" (above the per-class cap
      set in reddit_data_processing.py) are not used.
    * test: split == "test", and for the temporal split also "excluded" (val/test
      posts by authors who also posted in the training period). Both are predicted;
      metrics.json reports the score without and with the excluded posts.
    """
    split_col = f"split_{args.split}"
    path = args.data_dir / DATA_FILE
    if not path.exists():
        sys.exit(f"Data file not found: {path}")
    df = pd.read_parquet(path, columns=["id", "month", "year", "label", split_col, args.text_col])
    df = df.rename(columns={split_col: "split", args.text_col: "input_text"})

    classes = sorted(df["label"].unique())
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"].isin(["test", "excluded"])]

    # Stratified subsampling: the same fraction of every class, so the class balance stays the same.
    if args.frac < 1:
        train = train.groupby("label", group_keys=False).sample(frac=args.frac, random_state=args.seed)
    if args.val_frac < 1:
        val = val.groupby("label", group_keys=False).sample(frac=args.val_frac, random_state=args.seed)

    splits = {name: part.reset_index(drop=True) for name, part in [("train", train), ("val", val), ("test", test)]}
    for name, part in splits.items():
        if part.empty:
            sys.exit(f"The {name} set of split_{args.split} is empty")
        counts = part["label"].value_counts().reindex(classes, fill_value=0)
        log.info("%-5s %7d posts | %s", name, len(part), ", ".join(f"{c}: {n}" for c, n in counts.items()))
    return splits, classes


class EncodedPosts(Dataset):
    """Tokenised posts, stored as numpy int32 arrays (no padding).

    Why numpy instead of Python lists? ~300k posts x ~150 tokens as Python ints
    take >1.5 GB of RAM; as int32 arrays about 180 MB.
    """

    def __init__(self, input_ids: list[np.ndarray], labels: np.ndarray):
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> tuple[np.ndarray, int]:
        return self.input_ids[i], int(self.labels[i])


def encode(texts: pd.Series, labels: pd.Series, tokenizer, label2id: dict, max_length: int) -> EncodedPosts:
    """Tokenise in blocks of 10k posts. Truncation keeps the start of the post (title first)."""
    ids: list[np.ndarray] = []
    texts = texts.tolist()
    for start in range(0, len(texts), 10_000):
        enc = tokenizer(texts[start:start + 10_000], truncation=True, max_length=max_length,
                        padding=False, return_attention_mask=False)
        ids.extend(np.asarray(x, dtype=np.int32) for x in enc["input_ids"])
    return EncodedPosts(ids, labels.map(label2id).to_numpy())


class PadCollator:
    """Dynamic padding: pad every batch only to the length of its longest post.

    With fixed padding, a 40-token post in a batch is still processed as 256 tokens.
    Transformer cost grows with sequence length, so padding to the batch maximum
    saves most of that wasted compute. The attention mask (1 = real token,
    0 = padding) tells the model to ignore the padded positions.

    A class instead of a nested function so it can be sent to DataLoader worker
    processes on Windows, which copy objects by pickling them.
    """

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch):
        max_len = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for row, (ids, _) in enumerate(batch):
            input_ids[row, : len(ids)] = torch.from_numpy(ids.astype(np.int64))
            attention_mask[row, : len(ids)] = 1
        labels = torch.tensor([label for _, label in batch], dtype=torch.long)
        return input_ids, attention_mask, labels


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Inverse-frequency weights w_k = N / (K * n_k).

    A class with half the average number of posts gets weight 2, so its errors
    count twice as much in the loss. Averaged over all training posts, the weight
    is exactly 1, so the loss stays on the same scale as unweighted cross-entropy.
    """
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = len(labels) / (n_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32)


# =============================================================================
# Evaluation
# =============================================================================


@torch.no_grad()
def predict(model, dataset: EncodedPosts, collator, batch_size: int, device, use_amp: bool, num_workers: int) -> np.ndarray:
    """Class probabilities for every post, in the dataset's original order.

    Posts are processed sorted by length: then each batch holds posts of similar
    length and almost no padding is needed. Afterwards the rows are put back in
    the original order.
    """
    model.eval()
    order = np.argsort([len(ids) for ids in dataset.input_ids], kind="stable")
    loader = DataLoader(dataset, batch_size=batch_size, sampler=order.tolist(), collate_fn=collator,
                        num_workers=num_workers, pin_memory=device.type == "cuda")
    chunks = []
    for input_ids, attention_mask, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probs_sorted = np.concatenate(chunks)
    probs = np.empty_like(probs_sorted)
    probs[order] = probs_sorted
    return probs


def score(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
    """Macro-F1 (the main metric), accuracy, per-class precision/recall/F1 and the confusion matrix."""
    labels = list(range(len(classes)))
    return {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": {
            "rows_true_cols_pred": classes,
            "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def score_by_year(frame: pd.DataFrame, classes: list[str]) -> dict:
    labels = list(range(len(classes)))
    return {
        str(year): {
            "n": int(len(g)),
            "macro_f1": float(f1_score(g["y_true"], g["y_pred"], labels=labels, average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(g["y_true"], g["y_pred"])),
        }
        for year, g in frame.groupby("year")
    }


# =============================================================================
# Checkpoints
# =============================================================================


def save_checkpoint(path: Path, state: dict) -> None:
    """Write to a temporary file first, then rename.

    If the session dies while writing, the previous checkpoint is still intact
    (os.replace is atomic: the file is either the old or the new version).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def save_best_model(model, tokenizer, best_dir: Path) -> None:
    tmp = best_dir.with_name(best_dir.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    if best_dir.exists():
        shutil.rmtree(best_dir)
    tmp.rename(best_dir)


def write_metrics(path: Path, metrics: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    os.replace(tmp, path)


# =============================================================================
# Main
# =============================================================================


def main(argv: list[str] | None = None) -> None:
    """Pass argv as a list to call this from a notebook: main(["--split", "random", "--frac", "0.05"])."""
    args = parse_args(argv)
    t_start = time.time()

    run_dir = args.out_dir / args.run_name
    if args.resume_from is not None and not args.fresh:
        if not (args.resume_from / "checkpoint" / "last.pt").exists():
            sys.exit(f"No checkpoint found in {args.resume_from}")
        if args.resume_from.resolve() != run_dir.resolve():
            shutil.copytree(args.resume_from, run_dir, dirs_exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "none (CPU)"
    log.info("Run %s | device: %s | torch %s", args.run_name, gpu_name, torch.__version__)
    if not use_amp:
        log.warning("No GPU found: training will be very slow. Only use this for testing the code.")

    # ---- Data ---------------------------------------------------------------
    splits, classes = load_splits(args)
    label2id = {c: i for i, c in enumerate(classes)}
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    t0 = time.time()
    data = {name: encode(df["input_text"], df["label"], tokenizer, label2id, args.max_length)
            for name, df in splits.items()}
    lengths = np.array([len(x) for x in data["train"].input_ids])
    log.info("Tokenised in %.0fs | train tokens per post: median %d, %.1f%% truncated at %d",
             time.time() - t0, np.median(lengths), 100 * np.mean(lengths >= args.max_length), args.max_length)
    if args.text_col == "text_masked":
        share = np.mean([(ids == tokenizer.mask_token_id).any() for ids in data["train"].input_ids])
        log.info("Sanity check: %.1f%% of training posts contain the <mask> token", 100 * share)

    collator = PadCollator(tokenizer.pad_token_id)

    # ---- Model, loss, optimiser --------------------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(classes),
        id2label=dict(enumerate(classes)), label2id=label2id,
    ).to(device)

    # Class weights only for the temporal split, where the class balance of
    # 2021-2022 is not equal (the per-class cap does not help classes below it).
    weights = class_weights(data["train"].labels, len(classes)) if args.split == "temporal" else None
    if weights is not None:
        log.info("Class weights: %s", ", ".join(f"{c}: {w:.2f}" for c, w in zip(classes, weights.tolist())))
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device) if weights is not None else None)

    # Standard practice for BERT-style models: no weight decay on biases and LayerNorm weights.
    no_decay = ("bias", "LayerNorm.weight")
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    steps_per_epoch = math.ceil(len(data["train"]) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    # Learning rate rises linearly from 0 during the first 6% of steps (warmup), then
    # decays linearly to 0. Warmup stops the large early gradients of the new,
    # randomly initialised classification head from damaging the pretrained weights.
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    # Mixed precision: most computation in float16 (faster and ~half the memory on
    # T4 / RTX GPUs). The GradScaler multiplies the loss before backward() so small
    # float16 gradients do not round to zero, and divides them again before the update.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- Resume -------------------------------------------------------------
    ckpt_path = run_dir / "checkpoint" / "last.pt"
    best_dir = run_dir / "best_model"
    metrics_path = run_dir / "metrics.json"
    start_epoch, best_f1, best_epoch, history = 0, -1.0, None, []
    if ckpt_path.exists() and not args.fresh:
        # weights_only=False: the checkpoint also holds optimizer state and RNG
        # states. This is safe because we only load checkpoints we wrote ourselves.
        # map_location="cpu": the RNG states must stay on the CPU; load_state_dict
        # below moves model and optimizer tensors to the GPU by itself.
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        changed = {k: (state["args"].get(k), v) for k, v in vars(args).items()
                   if k in ("split", "text_col", "frac", "max_length", "epochs", "lr", "batch_size", "seed")
                   and state["args"].get(k) != v}
        if changed:
            sys.exit(f"Settings differ from the checkpoint {changed}. Use the same settings, or --fresh.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        # Restore random number generators, so dropout continues exactly as in an uninterrupted run.
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        if use_amp and state["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        start_epoch, best_f1, best_epoch, history = state["epoch"] + 1, state["best_f1"], state["best_epoch"], state["history"]
        log.info("Resumed after epoch %d (best so far: epoch %s, val macro-F1 %.4f)", start_epoch, best_epoch, best_f1)

    metrics = {
        "status": "training",
        "config": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   "gpu": gpu_name, "classes": classes,
                   "n_train": len(data["train"]), "n_val": len(data["val"]), "n_test": len(data["test"]),
                   "class_weights": weights.tolist() if weights is not None else None},
        "history": history,
    }

    # ---- Training loop -----------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        # Stop between epochs if the next one would not finish within the time limit.
        if args.time_limit_hours and history:
            last = history[-1]
            needed = 1.15 * (last["train_seconds"] + last["val_seconds"])
            needed += last["val_seconds"] * len(data["test"]) / max(len(data["val"]), 1)  # test prediction
            if time.time() - t_start + needed > args.time_limit_hours * 3600:
                metrics["status"] = f"stopped_for_time_after_epoch_{epoch}"
                write_metrics(metrics_path, metrics)
                log.info("Stopping: epoch %d would exceed --time-limit-hours %g. "
                         "Resume with --resume-from <this run folder> in a new session.", epoch + 1, args.time_limit_hours)
                return

        model.train()
        if use_amp:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        # A new generator per epoch, seeded with seed + epoch: the shuffle order of
        # each epoch is the same whether or not the run was resumed.
        generator = torch.Generator().manual_seed(args.seed + epoch)
        loader = DataLoader(data["train"], batch_size=args.batch_size, shuffle=True, generator=generator,
                            collate_fn=collator, num_workers=args.num_workers, pin_memory=use_amp)

        t_epoch = time.time()
        running_loss, epoch_loss, n_seen = 0.0, 0.0, 0
        for step, (input_ids, attention_mask, labels) in enumerate(loader, start=1):
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits.float(), labels)  # loss in float32 for numerical stability

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # undo the scaling before clipping, so the threshold means what it says
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item()
            epoch_loss += loss.item() * len(labels)
            n_seen += len(labels)
            if step % args.log_every == 0 or step == steps_per_epoch:
                elapsed = time.time() - t_epoch
                log.info("epoch %d | step %5d/%d | loss %.4f | lr %.2e | %.0f posts/s | epoch ETA %.0f min",
                         epoch + 1, step, steps_per_epoch, running_loss / ((step - 1) % args.log_every + 1),
                         scheduler.get_last_lr()[0], n_seen / elapsed,
                         (steps_per_epoch - step) * elapsed / step / 60)
                running_loss = 0.0

        if use_amp:
            torch.cuda.synchronize()
        train_seconds = time.time() - t_epoch

        # Validation: pick the best epoch on macro-F1, the same metric as the test.
        t_val = time.time()
        val_probs = predict(model, data["val"], collator, 2 * args.batch_size, device, use_amp, args.num_workers)
        val_pred = val_probs.argmax(axis=1)
        val_f1 = f1_score(data["val"].labels, val_pred, average="macro")
        val_seconds = time.time() - t_val

        entry = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss / n_seen,
            "val_macro_f1": float(val_f1),
            "val_accuracy": float(accuracy_score(data["val"].labels, val_pred)),
            "train_seconds": round(train_seconds, 1),
            "val_seconds": round(val_seconds, 1),
            # allocated = memory used by tensors; reserved = what PyTorch holds from the
            # GPU (closer to what nvidia-smi shows). Both are peaks over this epoch.
            "peak_gpu_mem_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_amp else None,
            "peak_gpu_mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2) if use_amp else None,
        }
        history.append(entry)
        log.info("epoch %d done | train loss %.4f | val macro-F1 %.4f | train %.1f min, val %.1f min | peak GPU mem %s GB",
                 epoch + 1, entry["train_loss"], val_f1, train_seconds / 60, val_seconds / 60,
                 entry["peak_gpu_mem_allocated_gb"])

        if val_f1 > best_f1:
            best_f1, best_epoch = float(val_f1), epoch + 1
            save_best_model(model, tokenizer, best_dir)
            log.info("New best model saved (epoch %d)", best_epoch)

        save_checkpoint(ckpt_path, {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "best_f1": best_f1, "best_epoch": best_epoch, "history": history,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if use_amp else None},
        })
        metrics.update(history=history, best_epoch=best_epoch, best_val_macro_f1=best_f1)
        write_metrics(metrics_path, metrics)

    # ---- Test ---------------------------------------------------------------
    log.info("Loading best model (epoch %s) for the test set", best_epoch)
    del model, optimizer
    if use_amp:
        torch.cuda.empty_cache()
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)

    t_test = time.time()
    probs = predict(model, data["test"], collator, 2 * args.batch_size, device, use_amp, args.num_workers)
    test_df = splits["test"]
    preds = pd.DataFrame({
        "id": test_df["id"], "month": test_df["month"], "year": test_df["year"], "split": test_df["split"],
        "label": test_df["label"], "pred_label": [classes[i] for i in probs.argmax(axis=1)],
    })
    for i, c in enumerate(classes):
        preds[f"prob_{c}"] = probs[:, i].astype(np.float32)
    preds.to_parquet(run_dir / "predictions_test.parquet", index=False)

    eval_frame = pd.DataFrame({"year": test_df["year"], "split": test_df["split"],
                               "y_true": data["test"].labels, "y_pred": probs.argmax(axis=1)})
    main_test = eval_frame[eval_frame["split"] == "test"]
    metrics["test"] = score(main_test["y_true"].to_numpy(), main_test["y_pred"].to_numpy(), classes)
    metrics["test"]["by_year"] = score_by_year(main_test, classes)
    if (eval_frame["split"] == "excluded").any():
        metrics["test_including_excluded"] = score(eval_frame["y_true"].to_numpy(), eval_frame["y_pred"].to_numpy(), classes)
        metrics["test_including_excluded"]["by_year"] = score_by_year(eval_frame, classes)
    metrics["test_seconds"] = round(time.time() - t_test, 1)
    metrics["total_train_seconds"] = round(sum(h["train_seconds"] for h in history), 1)
    metrics["status"] = "completed"
    write_metrics(metrics_path, metrics)

    log.info("Test macro-F1 %.4f (accuracy %.4f, n = %d)",
             metrics["test"]["macro_f1"], metrics["test"]["accuracy"], metrics["test"]["n"])
    for year, s in metrics["test"]["by_year"].items():
        log.info("  %s: macro-F1 %.4f (n = %d)", year, s["macro_f1"], s["n"])
    log.info("Done. Outputs in %s", run_dir)


if __name__ == "__main__":
    main()
