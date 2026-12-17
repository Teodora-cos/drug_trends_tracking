"""
trend_curves.py
===============

Monthly trend curves for r/Drugs, one per drug class and method, to be compared
with the CDC overdose data.

For month t and class k:

    roberta, roberta_masked:   share_{k,t} = (posts in month t predicted as k with confidence >= tau)
                                             / (all r/Drugs posts in month t)
    keyword:                   share_{k,t} = (posts in month t with at least one class-k lexicon term)
                                             / (all r/Drugs posts in month t)

"Confidence" is the model's highest class probability, max_k p_k. Every month uses
the same denominator (all posts after cleaning, from general_month_totals.csv), so
the curves measure a *share* of the discussion and are not driven by r/Drugs
becoming more or less active overall.

Two differences between the methods to keep in mind when reading the curves:
  * Model shares of one month add up to at most 1 (each post gets one class, and
    posts below tau are not counted). Keyword shares can add up to more than 1,
    because a post that mentions two drugs counts for both classes.
  * roberta_masked never sees drug names, so it measures context only.

Inputs:
    data/processed/general_month_totals.csv     from reddit_data_processing.py
    predictions on general_posts.parquet         from predict.py, one file per model.
        Found automatically through the .json file predict.py writes next to each output:
          roberta         = model trained on text,        applied to text
          roberta_masked  = model trained on text_masked, applied to text_masked
        Pass --roberta / --roberta-masked to choose the files yourself (required when
        more than one candidate exists, e.g. a random-split and a temporal-split model).

Output: outputs/trend_curves.csv with columns month, class, method, share
(share is empty for a month without posts).

Example:
    python scripts/trend_curves.py
    python scripts/trend_curves.py --roberta outputs/pred_drugs_random_text.parquet \\
        --roberta-masked outputs/pred_drugs_random_masked.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # pragma: no cover
    ROOT = Path.cwd()

# method -> (text column the model was trained on, text column it was applied to)
MODEL_METHODS = {"roberta": ("text", "text"), "roberta_masked": ("text_masked", "text_masked")}

log = logging.getLogger("trend_curves")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--totals", type=Path, default=ROOT / "data" / "processed" / "general_month_totals.csv")
    p.add_argument("--roberta", type=Path, default=None, help="predict.py output: unmasked model on r/Drugs text")
    p.add_argument("--roberta-masked", type=Path, default=None, help="predict.py output: masked model on r/Drugs text_masked")
    p.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs", help="searched for predictions when the paths are not given")
    p.add_argument("--tau", type=float, default=0.7, help="minimum confidence for a post to count")
    p.add_argument("--subreddit", default="drugs", help="general subreddit to use (matters once there is more than one)")
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "trend_curves.csv")
    return p.parse_args(argv)


# =============================================================================
# Inputs
# =============================================================================


def load_totals(path: Path, subreddit: str) -> tuple[pd.Series, pd.DataFrame]:
    """Posts per month (the denominator) and keyword-mention counts per class.

    With one general subreddit the columns are n_posts, kw_posts_<class>; with
    several, reddit_data_processing.py prefixes them: drugs_n_posts, ...
    """
    if not path.exists():
        sys.exit(f"Not found: {path}")
    totals = pd.read_csv(path, dtype={"month": str}).set_index("month")
    prefix = f"{subreddit}_" if f"{subreddit}_n_posts" in totals else ""
    if f"{prefix}n_posts" not in totals:
        sys.exit(f"No n_posts column for r/{subreddit} in {path.name}. Columns: {list(totals.columns)}")
    n_posts = totals[f"{prefix}n_posts"]
    kw_cols = [c for c in totals if c.startswith(f"{prefix}kw_posts_")]
    kw = totals[kw_cols].rename(columns=lambda c: c[len(f"{prefix}kw_posts_"):])
    empty = n_posts.index[n_posts == 0].tolist()
    if empty:
        log.warning("Months without any r/%s posts (share left empty): %s", subreddit, ", ".join(empty))
    return n_posts, kw


def read_sidecar(pred_path: Path) -> dict | None:
    meta_path = pred_path.with_suffix(".json")
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return meta if isinstance(meta, dict) and "settings" in meta and "training_config" in meta else None


def method_of(meta: dict) -> str | None:
    """Which curve a predict.py output belongs to, from its settings (None = neither)."""
    pair = (meta["training_config"].get("text_col"), meta["settings"].get("text_col"))
    return next((m for m, expected in MODEL_METHODS.items() if pair == expected), None)


def describe(meta: dict | None) -> str:
    if meta is None:
        return "no .json settings file found"
    cfg = meta["training_config"]
    return f"model {cfg.get('run_name')} (split {cfg.get('split')}, trained on {cfg.get('text_col')}), " \
           f"applied to {meta['settings'].get('text_col')}"


def find_predictions(args) -> dict[str, Path]:
    """Prediction file per method: the given paths, else the unique matching predict.py output."""
    chosen = {"roberta": args.roberta, "roberta_masked": args.roberta_masked}
    candidates: dict[str, list[Path]] = {m: [] for m in MODEL_METHODS}
    if any(p is None for p in chosen.values()) and args.outputs_dir.exists():
        for meta_path in sorted(args.outputs_dir.rglob("*.json")):
            pred_path = meta_path.with_suffix(".parquet")
            try:
                meta = read_sidecar(pred_path)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            # Paths in the sidecar may come from Kaggle, so only the file name is compared.
            if meta and Path(meta["settings"]["data"]).name == "general_posts.parquet" and pred_path.exists():
                method = method_of(meta)
                if method:
                    candidates[method].append(pred_path)

    found = {}
    for method, path in chosen.items():
        if path is None:
            options = candidates[method]
            if len(options) > 1:
                sys.exit(f"Several candidates for {method}; choose one with --{method.replace('_', '-')}:\n  "
                         + "\n  ".join(f"{p}  [{describe(read_sidecar(p))}]" for p in options))
            if not options:
                log.warning("No predictions found for %s; its curve is skipped", method)
                continue
            path = options[0]
        if not path.exists():
            sys.exit(f"Not found: {path}")
        meta = read_sidecar(path)
        if meta is not None and method_of(meta) != method:
            log.warning("%s does not look like a %s prediction (%s)", path.name, method, describe(meta))
        log.info("%-15s %s  [%s]", method, path, describe(meta))
        found[method] = path
    return found


# =============================================================================
# Curves
# =============================================================================


def model_curve(path: Path, n_posts: pd.Series, tau: float, subreddit: str) -> pd.DataFrame:
    """share_{k,t}: posts predicted as k with max probability >= tau, divided by all posts in month t."""
    preds = pd.read_parquet(path)
    prob_cols = [c for c in preds.columns if c.startswith("prob_")]
    if not prob_cols or "month" not in preds or "pred_label" not in preds:
        sys.exit(f"{path.name} needs month, pred_label and prob_<class> columns (as written by predict.py)")
    if "subreddit" in preds:
        preds = preds[preds["subreddit"] == subreddit]
    classes = [c[len("prob_"):] for c in prob_cols]

    # The predictions should cover exactly the posts counted in the denominator.
    # Fewer posts (e.g. predict.py was run on a sample) would make every share too low.
    per_month = preds.groupby("month").size().reindex(n_posts.index, fill_value=0)
    off = per_month != n_posts
    if off.any():
        log.warning("%s: post counts differ from general_month_totals.csv in %d months (e.g. %s: %d vs %d). "
                    "Shares in those months are not comparable.", path.name, int(off.sum()),
                    off.idxmax(), per_month[off.idxmax()], n_posts[off.idxmax()])

    confidence = preds[prob_cols].to_numpy().max(axis=1)
    kept = preds[confidence >= tau]
    log.info("%s: %.1f%% of posts have confidence >= %g", path.name, 100 * len(kept) / max(len(preds), 1), tau)
    counts = (kept.groupby(["month", "pred_label"]).size().unstack(fill_value=0)
              .reindex(index=n_posts.index, columns=classes, fill_value=0))
    return shares(counts, n_posts)


def shares(counts: pd.DataFrame, n_posts: pd.Series) -> pd.DataFrame:
    """Divide counts by the month's post total; months without posts get NaN instead of a division by zero."""
    return counts.div(n_posts.where(n_posts > 0), axis=0)


def to_long(wide: pd.DataFrame, method: str) -> pd.DataFrame:
    """months x classes -> rows of (month, class, method, share)."""
    long = wide.rename_axis(index="month", columns="class").stack(future_stack=True).rename("share").reset_index()
    long["method"] = method
    return long[["month", "class", "method", "share"]]


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout)])
    args = parse_args(argv)

    n_posts, kw = load_totals(args.totals, args.subreddit)
    log.info("r/%s: %d months, %d posts in total", args.subreddit, len(n_posts), int(n_posts.sum()))

    curves = []
    for method, path in find_predictions(args).items():
        wide = model_curve(path, n_posts, args.tau, args.subreddit)
        if set(wide.columns) != set(kw.columns):
            log.warning("%s classes %s differ from keyword classes %s", method, sorted(wide.columns), sorted(kw.columns))
        curves.append(to_long(wide, method))
    curves.append(to_long(shares(kw, n_posts), "keyword"))

    out = pd.concat(curves, ignore_index=True)
    method_order = {m: i for i, m in enumerate(["roberta", "roberta_masked", "keyword"])}
    out = out.sort_values(["method", "class", "month"], key=lambda col: col.map(method_order) if col.name == "method" else col)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    # Short summary: mean monthly share per class and method.
    summary = out.pivot_table(index="class", columns="method", values="share", aggfunc="mean")
    summary = summary[[m for m in method_order if m in summary]]
    with pd.option_context("display.float_format", "{:.3f}".format):
        print(f"\nMean monthly share (tau = {args.tau:g} for the models):\n{summary}\n")
    log.info("Wrote %s (%d rows)", args.out, len(out))


if __name__ == "__main__":
    main()
