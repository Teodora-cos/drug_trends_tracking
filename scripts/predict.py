"""
predict.py
==========

Apply a fine-tuned model (a best_model/ folder written by train_roberta.py) to the
posts in a parquet file, e.g. r/Drugs for the trend curves, or another split of
labelled.parquet.

Output: one row per post, in the same order as the input (after filtering):
    id, month, [--keep-cols ...], pred_label, prob_<class> ...
These column names are the same as in predictions_test.parquet.
Next to it, <out>.json records the model, its training settings and the text column
used; evaluate.py reads it.

Speed (same techniques as train_roberta.py):
    * fp16 on the GPU (torch.autocast)
    * dynamic padding: each batch is padded only to its longest post
    * posts sorted by length, so each batch contains posts of similar length and
      needs almost no padding; the original order is restored afterwards

Large files are processed in chunks of --chunk-size posts. Each finished chunk is
saved in <out>.parts/. If the session stops, rerunning the same command skips the
chunks that are already done. At the end the parts are merged into --out and the
.parts folder is deleted.

Examples:
    # trend data: all r/Drugs posts
    python scripts/predict.py --model-dir outputs/random_text_seed42/best_model \\
        --data data/processed/general_posts.parquet --out outputs/predictions_drugs.parquet

    # one split of the labelled data, keeping the true label and year
    python scripts/predict.py --model-dir outputs/random_text_seed42/best_model \\
        --data data/processed/labelled.parquet --split-col split_random --split-value test \\
        --keep-cols year,label --out outputs/pred_random_test.parquet

    # Kaggle
    !python /kaggle/input/<code>/predict.py \\
        --model-dir /kaggle/input/<training-output>/random_text_seed42/best_model \\
        --data /kaggle/input/<data>/general_posts.parquet \\
        --out /kaggle/working/predictions_drugs.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

log = logging.getLogger("predict")


# =============================================================================
# Arguments
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True, help="a best_model/ folder from train_roberta.py")
    p.add_argument("--data", type=Path, required=True, help="parquet file with at least id, month and the text column")
    p.add_argument("--out", type=Path, required=True, help="output parquet path")
    p.add_argument("--text-col", default=None,
                   help="text column to predict on. Default: the column the model was trained on "
                        "(read from the run's metrics.json), or 'text' if that file is not found")
    p.add_argument("--split-col", default=None, help="optional filter column, e.g. split_random")
    p.add_argument("--split-value", default=None,
                   help="keep rows where split-col equals this value; comma-separated for several (e.g. test,excluded)")
    p.add_argument("--keep-cols", default="", help="extra input columns to copy to the output, comma-separated (e.g. year,label)")
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=100_000, help="posts per saved chunk")
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args(argv)

    if (args.split_col is None) != (args.split_value is None):
        p.error("--split-col and --split-value must be given together")
    args.keep_cols = [c.strip() for c in args.keep_cols.split(",") if c.strip()]
    return args


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout)])


# =============================================================================
# Training settings check
# =============================================================================


def read_training_config(model_dir: Path) -> dict:
    """train_roberta.py writes metrics.json next to best_model/. Return its config, or {}."""
    path = model_dir.parent / "metrics.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f).get("config", {})


def resolve_settings(args, train_cfg: dict) -> None:
    """Fill in --text-col from the training run, and warn when settings differ from training.

    A model trained on text_masked has never seen drug names; applying it to the
    unmasked text (or the other way round) gives results that do not match the
    experiment you think you are running. This is allowed, but it should be deliberate.
    """
    trained_col = train_cfg.get("text_col")
    if args.text_col is None:
        args.text_col = trained_col or "text"
        log.info("Using --text-col %s (%s)", args.text_col,
                 "as in training" if trained_col else "default; training config not found")
    elif trained_col and args.text_col != trained_col:
        log.warning("The model was trained on '%s' but you are predicting on '%s'", trained_col, args.text_col)

    trained_len = train_cfg.get("max_length")
    if trained_len and trained_len != args.max_length:
        log.warning("The model was trained with --max-length %d, you are using %d", trained_len, args.max_length)


# =============================================================================
# Data
# =============================================================================


def load_posts(args) -> pd.DataFrame:
    """Read only the needed columns, then apply the optional split filter."""
    if not args.data.exists():
        sys.exit(f"Data file not found: {args.data}")
    wanted = ["id", "month", args.text_col, *args.keep_cols]
    if args.split_col:
        wanted.append(args.split_col)
    wanted = list(dict.fromkeys(wanted))  # remove duplicates, keep order

    import pyarrow.parquet as pq  # pandas uses pyarrow for parquet anyway
    available = pq.read_schema(args.data).names
    missing = [c for c in wanted if c not in available]
    if missing:
        sys.exit(f"Columns not in {args.data.name}: {missing}. Available: {available}")

    df = pd.read_parquet(args.data, columns=wanted)
    if args.split_col:
        values = [v.strip() for v in args.split_value.split(",")]
        df = df[df[args.split_col].isin(values)]
        log.info("Filter %s in %s: %d posts", args.split_col, values, len(df))
        if df.empty:
            sys.exit("No posts left after filtering. Check --split-col / --split-value.")
    return df.reset_index(drop=True)


class EncodedPosts(Dataset):
    """Token ids per post as int32 numpy arrays (no padding); see train_roberta.py."""

    def __init__(self, input_ids: list[np.ndarray]):
        self.input_ids = input_ids

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.input_ids[i]


def encode(texts: list[str], tokenizer, max_length: int) -> EncodedPosts:
    ids: list[np.ndarray] = []
    for start in range(0, len(texts), 10_000):
        enc = tokenizer(texts[start:start + 10_000], truncation=True, max_length=max_length,
                        padding=False, return_attention_mask=False)
        ids.extend(np.asarray(x, dtype=np.int32) for x in enc["input_ids"])
    return EncodedPosts(ids)


class PadCollator:
    """Dynamic padding: pad each batch to its own longest post, and build the attention mask."""

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[np.ndarray]):
        max_len = max(len(ids) for ids in batch)
        input_ids = torch.full((len(batch), max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for row, ids in enumerate(batch):
            input_ids[row, : len(ids)] = torch.from_numpy(ids.astype(np.int64))
            attention_mask[row, : len(ids)] = 1
        return input_ids, attention_mask


@torch.no_grad()
def predict_probs(model, dataset: EncodedPosts, collator, batch_size: int, device, use_amp: bool, num_workers: int) -> np.ndarray:
    """Class probabilities in the dataset's original order (computed in length order)."""
    model.eval()
    order = np.argsort([len(ids) for ids in dataset.input_ids], kind="stable")
    loader = DataLoader(dataset, batch_size=batch_size, sampler=order.tolist(), collate_fn=collator,
                        num_workers=num_workers, pin_memory=use_amp)
    chunks = []
    for input_ids, attention_mask in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=input_ids.to(device, non_blocking=True),
                           attention_mask=attention_mask.to(device, non_blocking=True)).logits
        # softmax in float32: in float16, very small probabilities round to 0
        chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probs_sorted = np.concatenate(chunks)
    probs = np.empty_like(probs_sorted)
    probs[order] = probs_sorted
    return probs


# =============================================================================
# Chunked, resumable prediction
# =============================================================================


def run_manifest(args, n_posts: int, classes: list[str]) -> dict:
    """Everything that must be identical for saved chunks to be reused."""
    return {
        "model_dir": str(args.model_dir.resolve()), "data": str(args.data.resolve()),
        "text_col": args.text_col, "split_col": args.split_col, "split_value": args.split_value,
        "keep_cols": args.keep_cols, "max_length": args.max_length, "chunk_size": args.chunk_size,
        "n_posts": n_posts, "classes": classes,
    }


def prepare_parts_dir(parts_dir: Path, manifest: dict) -> None:
    """Reuse finished chunks only if they were made with exactly the same settings."""
    manifest_path = parts_dir / "manifest.json"
    if parts_dir.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
        if old == manifest:
            done = len(list(parts_dir.glob("part_*.parquet")))
            if done:
                log.info("Resuming: %d chunks already done in %s", done, parts_dir)
            return
        log.info("Existing %s was made with other settings; starting over", parts_dir)
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Pass argv as a list to call this from a notebook: main(["--model-dir", ..., "--data", ..., "--out", ...])."""
    setup_logging()
    args = parse_args(argv)
    t_start = time.time()

    if not (args.model_dir / "config.json").exists():
        sys.exit(f"No model found in {args.model_dir} (expected config.json from save_pretrained)")
    train_cfg = read_training_config(args.model_dir)
    resolve_settings(args, train_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    log.info("Device: %s", torch.cuda.get_device_name(0) if use_amp else "CPU (slow; fine for testing)")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    # The class order is stored in the model's config by train_roberta.py (id2label).
    # After saving and loading, its keys can be strings ("0"), so sort them as integers.
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    classes = [id2label[i] for i in sorted(id2label)]
    log.info("Classes: %s", ", ".join(classes))

    df = load_posts(args)
    log.info("Predicting %d posts from %s (column %s)", len(df), args.data.name, args.text_col)

    collator = PadCollator(tokenizer.pad_token_id)
    parts_dir = args.out.with_name(args.out.name + ".parts")
    manifest = run_manifest(args, len(df), classes)
    prepare_parts_dir(parts_dir, manifest)

    n_chunks = (len(df) + args.chunk_size - 1) // args.chunk_size
    t_loop, n_done_now = time.time(), 0
    for ci in range(n_chunks):
        part_path = parts_dir / f"part_{ci:05d}.parquet"
        if part_path.exists():
            continue
        chunk = df.iloc[ci * args.chunk_size:(ci + 1) * args.chunk_size]
        texts = chunk[args.text_col].fillna("").tolist()

        data = encode(texts, tokenizer, args.max_length)
        if ci == 0 and args.text_col == "text_masked":
            share = np.mean([(ids == tokenizer.mask_token_id).any() for ids in data.input_ids])
            log.info("Sanity check: %.1f%% of posts contain the <mask> token", 100 * share)
        probs = predict_probs(model, data, collator, args.batch_size, device, use_amp, args.num_workers)

        out = chunk[["id", "month", *args.keep_cols]].copy()
        out["pred_label"] = [classes[i] for i in probs.argmax(axis=1)]
        for i, c in enumerate(classes):
            out[f"prob_{c}"] = probs[:, i].astype(np.float32)
        # Write to a temporary name first: a chunk file only exists once it is complete.
        tmp = part_path.with_suffix(".tmp")
        out.to_parquet(tmp, index=False)
        tmp.replace(part_path)

        n_done_now += len(chunk)
        rate = n_done_now / (time.time() - t_loop)
        remaining = len(df) - min((ci + 1) * args.chunk_size, len(df))
        log.info("chunk %d/%d done | %.0f posts/s | ETA %.0f min", ci + 1, n_chunks, rate, remaining / rate / 60)

    # Merge the parts in order, write the final file, remove the parts.
    result = pd.concat([pd.read_parquet(parts_dir / f"part_{ci:05d}.parquet") for ci in range(n_chunks)],
                       ignore_index=True)
    if len(result) != len(df):
        sys.exit(f"Merged {len(result)} rows but expected {len(df)}; delete {parts_dir} and rerun")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.out, index=False)
    shutil.rmtree(parts_dir)

    # Sidecar file <out>.json: which model made these predictions, on which text.
    # evaluate.py and trend_curves.py read it, so they never have to guess from file
    # names. The full training config is copied in (not just a path to it), because
    # paths from a Kaggle run do not exist on another machine.
    if not train_cfg:
        log.warning("No metrics.json found next to %s: training_config in %s will be empty, so "
                    "evaluate.py and trend_curves.py cannot identify this model automatically",
                    args.model_dir, args.out.with_suffix(".json").name)
    sidecar = {"settings": manifest, "training_config": train_cfg}
    args.out.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    counts = result["pred_label"].value_counts().reindex(classes, fill_value=0)
    log.info("Predicted classes: %s", ", ".join(f"{c}: {n}" for c, n in counts.items()))
    log.info("Wrote %s (%d posts) in %.1f min", args.out, len(result), (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
