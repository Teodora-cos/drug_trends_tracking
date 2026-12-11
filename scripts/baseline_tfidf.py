"""
baseline_tfidf.py
=================

TF-IDF + logistic regression baseline for the drug-class task, on the same data
and splits as train_roberta.py.

What one run does:
    1. Load one split (--split random | temporal) and one text column (--text-col text | text_masked).
    2. Fit the TF-IDF vocabulary and weights on the training posts only.
    3. Fit one logistic regression per value of C (--c-grid) and keep the C with
       the highest validation macro-F1. Like RoBERTa, the final model is trained on
       the training set only (validation is used for selection, never for fitting).
    4. Predict the test set (temporal: also the "excluded" posts) and write
       predictions_test.parquet and metrics.json in the same format as train_roberta.py,
       so one evaluation script can read both.
    5. Print and save the highest-weighted terms per class (lexicon leak check).

Outputs in <out-dir>/<run-name>/ (default run name: tfidf_<split>_<text-col>):
    predictions_test.parquet    id, month, year, split, label, pred_label, prob_<class> ...
    metrics.json                settings, C tuning results, test scores (overall, per class, per year)
    top_terms.csv               class, rank, term, weight, in_lexicon

Example:
    python scripts/baseline_tfidf.py --split temporal --text-col text_masked
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # pragma: no cover
    ROOT = Path.cwd()

DEFAULT_DATA_DIR = ROOT / "data" / "processed"
DEFAULT_OUT_DIR = ROOT / "outputs"
DEFAULT_LEXICON = ROOT / "scripts" / "lexicon.json"
DATA_FILE = "labelled.parquet"

# How text is split into tokens. Differences from scikit-learn's default (\b\w\w+\b):
#   <mask>               one token, instead of "mask"
#   [url] [sub] [user]   the placeholders from reddit_data_processing.py stay distinct
#                        from real words (otherwise "[SUB]" becomes "sub", which is
#                        also slang for Suboxone)
#   k-hole, 7-oh, 1p-lsd hyphenated terms stay one token, as they are in the lexicon
#   k, x                 single characters are kept: some are drug slang
# (The vectorizer lowercases text before this pattern is applied.)
TOKEN_PATTERN = r"<mask>|\[(?:url|sub|user)\]|\w[\w'\-]*\w|\w"

log = logging.getLogger("baseline_tfidf")


# =============================================================================
# Arguments
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["random", "temporal"], required=True)
    p.add_argument("--text-col", choices=["text", "text_masked"], default="text")
    p.add_argument("--frac", type=float, default=1.0, help="fraction of the training posts (stratified), as in train_roberta.py")
    p.add_argument("--val-frac", type=float, default=1.0, help="fraction of the validation posts")
    p.add_argument("--c-grid", default="0.1,0.3,1,3,10,30",
                   help="comma-separated values of C (inverse regularisation strength) to try")
    p.add_argument("--ngram-max", type=int, default=2, help="1 = single words, 2 = words + word pairs")
    p.add_argument("--min-df", type=int, default=5, help="ignore terms in fewer than this many training posts")
    p.add_argument("--max-features", type=int, default=300_000, help="keep at most this many terms (most frequent)")
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--top-k", type=int, default=20, help="highest-weighted terms to report per class")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--run-name", default=None)
    p.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON,
                   help="lexicon.json, used only to flag top terms that are lexicon terms")
    args = p.parse_args(argv)

    if not 0 < args.frac <= 1 or not 0 < args.val_frac <= 1:
        p.error("--frac and --val-frac must be in (0, 1]")
    args.c_values = [float(c) for c in args.c_grid.split(",")]
    if args.run_name is None:
        args.run_name = f"tfidf_{args.split}_{args.text_col}"
        if args.frac < 1:
            args.run_name += f"_frac{args.frac:g}"
    return args


def setup_logging(run_dir: Path) -> None:
    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "train.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)


# =============================================================================
# Data (identical selection rules to train_roberta.py)
# =============================================================================


def load_splits(args) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """train = split == "train"; val = "val"; test = "test" (+ "excluded" for the temporal split)."""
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


# =============================================================================
# Metrics (same structure as train_roberta.py)
# =============================================================================


def score(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict:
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
# Lexicon leak check
# =============================================================================


def load_lexicon_terms(path: Path) -> set[str]:
    """All lexicon terms (any class), lowercased. Empty set if the file is missing."""
    if not path.exists():
        log.warning("Lexicon not found at %s; top terms will not be flagged", path)
        return set()
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {" ".join(t.lower().split()) for cls, terms in raw.items() if not cls.startswith("_") for t in terms}


def in_lexicon(term: str, lexicon: set[str]) -> bool:
    """True if the term, or any word in a word pair, is a lexicon term (plural -s/-es allowed, as in masking)."""
    candidates = {term, *term.split()}
    for c in candidates:
        if c in lexicon or (c.endswith("s") and c[:-1] in lexicon) or (c.endswith("es") and c[:-2] in lexicon):
            return True
    return False


def top_terms(model: LogisticRegression, vocab: np.ndarray, classes: list[str], k: int, lexicon: set[str]) -> pd.DataFrame:
    """The k terms with the largest positive weight for each class.

    With 2+ classes, scikit-learn fits a multinomial model: one weight per (class,
    term). A large positive weight means "this term makes this class more likely,
    relative to the other classes". Because TF-IDF vectors all have length 1, the
    weights of different terms are on a comparable scale.

    How to read it for the leak check:
      * --text-col text: expect drug names at the top. That is the shortcut that the
        masking experiment removes.
      * --text-col text_masked: lexicon terms cannot appear (they were replaced by
        <mask>), so in_lexicon should be False everywhere. Any drug name or slang
        term that still shows up is missing from the lexicon.
    """
    rows = []
    for ci, cls in enumerate(classes):
        weights = model.coef_[ci]
        for rank, ti in enumerate(np.argsort(weights)[::-1][:k], start=1):
            rows.append({"class": cls, "rank": rank, "term": vocab[ti],
                         "weight": round(float(weights[ti]), 4), "in_lexicon": in_lexicon(vocab[ti], lexicon)})
    return pd.DataFrame(rows)


def print_top_terms(table: pd.DataFrame) -> None:
    """One column per class, so all classes can be compared side by side. '*' = lexicon term."""
    wide = {}
    for cls, g in table.groupby("class", sort=False):
        wide[cls] = [f"{t}{'*' if lex else ''} ({w:.1f})" for t, w, lex in zip(g["term"], g["weight"], g["in_lexicon"])]
    frame = pd.DataFrame(wide, index=range(1, len(next(iter(wide.values()))) + 1))
    with pd.option_context("display.max_columns", None, "display.width", 250, "display.max_colwidth", 30):
        print("\nHighest-weighted terms per class (weight in brackets; * = lexicon term):")
        print(frame.to_string())
        print()


# =============================================================================
# Main
# =============================================================================


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir = args.out_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir)
    t_start = time.time()

    splits, classes = load_splits(args)
    label2id = {c: i for i, c in enumerate(classes)}
    y = {name: df["label"].map(label2id).to_numpy() for name, df in splits.items()}

    # ---- TF-IDF ---------------------------------------------------------------
    # The vocabulary and the IDF weights are learned from the training posts only;
    # val and test are only transformed. Otherwise information about the test set
    # (which words are common there) leaks into the features.
    #   sublinear_tf: use 1 + log(count) instead of count, so a word repeated 10 times
    #                 does not count 10 times as much as a word mentioned once.
    #   max_df=0.5:   drop terms in more than half of all posts (they carry little information).
    vectorizer = TfidfVectorizer(
        lowercase=True, token_pattern=TOKEN_PATTERN, ngram_range=(1, args.ngram_max),
        min_df=args.min_df, max_df=0.5, max_features=args.max_features, sublinear_tf=True, dtype=np.float32,
    )
    t0 = time.time()
    X_train = vectorizer.fit_transform(splits["train"]["input_text"])
    X_val = vectorizer.transform(splits["val"]["input_text"])
    X_test = vectorizer.transform(splits["test"]["input_text"])
    vocab = vectorizer.get_feature_names_out()
    log.info("TF-IDF: %d terms, fitted in %.0fs", len(vocab), time.time() - t0)

    # Class weights only for the temporal split, as in train_roberta.py.
    # class_weight="balanced" is exactly the same formula: w_k = N / (K * n_k).
    class_weight = "balanced" if args.split == "temporal" else None

    # ---- Tune C on validation ---------------------------------------------------
    # C is the inverse regularisation strength: small C = strong L2 penalty = simpler
    # model that relies less on any single term. The values span a factor of ~3 per step.
    tuning, best = [], None
    for C in args.c_values:
        model = LogisticRegression(C=C, class_weight=class_weight, max_iter=args.max_iter, random_state=args.seed)
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y["train"])
        fit_seconds = time.time() - t0
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        val_pred = model.predict(X_val)
        result = {
            "C": C,
            "val_macro_f1": float(f1_score(y["val"], val_pred, average="macro")),
            "val_accuracy": float(accuracy_score(y["val"], val_pred)),
            "fit_seconds": round(fit_seconds, 1),
            "converged": converged,
        }
        tuning.append(result)
        log.info("C = %-6g | val macro-F1 %.4f | accuracy %.4f | fit %.0fs%s", C, result["val_macro_f1"],
                 result["val_accuracy"], fit_seconds, "" if converged else " | NOT CONVERGED (raise --max-iter)")
        if best is None or result["val_macro_f1"] > best[0]["val_macro_f1"]:
            best = (result, model)

    best_result, model = best
    if best_result["C"] in (min(args.c_values), max(args.c_values)):
        log.warning("Best C (%g) is at the edge of --c-grid; the optimum may lie outside it. "
                    "Consider extending the grid.", best_result["C"])
    log.info("Best C = %g (val macro-F1 %.4f)", best_result["C"], best_result["val_macro_f1"])

    # ---- Test -------------------------------------------------------------------
    probs = model.predict_proba(X_test)  # columns are in class-id order, i.e. the order of `classes`
    test_df = splits["test"]
    pred_ids = probs.argmax(axis=1)
    preds = pd.DataFrame({
        "id": test_df["id"], "month": test_df["month"], "year": test_df["year"], "split": test_df["split"],
        "label": test_df["label"], "pred_label": [classes[i] for i in pred_ids],
    })
    for i, c in enumerate(classes):
        preds[f"prob_{c}"] = probs[:, i].astype(np.float32)
    preds.to_parquet(run_dir / "predictions_test.parquet", index=False)

    eval_frame = pd.DataFrame({"year": test_df["year"], "split": test_df["split"], "y_true": y["test"], "y_pred": pred_ids})
    main_test = eval_frame[eval_frame["split"] == "test"]

    # ---- Top terms ----------------------------------------------------------------
    terms = top_terms(model, vocab, classes, args.top_k, load_lexicon_terms(args.lexicon))
    terms.to_csv(run_dir / "top_terms.csv", index=False)
    print_top_terms(terms)
    if args.text_col == "text_masked" and terms["in_lexicon"].any():
        log.warning("%d lexicon terms appear among the top terms of a masked run: check the masking step",
                    int(terms["in_lexicon"].sum()))

    # ---- metrics.json ---------------------------------------------------------------
    metrics = {
        "status": "completed",
        "model": "tfidf_logreg",
        "config": {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                   "classes": classes, "n_terms": int(len(vocab)), "class_weight": class_weight,
                   "n_train": len(splits["train"]), "n_val": len(splits["val"]), "n_test": len(splits["test"])},
        "tuning": tuning,
        "best_C": best_result["C"],
        "best_val_macro_f1": best_result["val_macro_f1"],
        "test": {**score(main_test["y_true"].to_numpy(), main_test["y_pred"].to_numpy(), classes),
                 "by_year": score_by_year(main_test, classes)},
        "top_terms": {cls: g[["term", "weight", "in_lexicon"]].to_dict("records") for cls, g in terms.groupby("class")},
        "total_seconds": round(time.time() - t_start, 1),
    }
    if (eval_frame["split"] == "excluded").any():
        metrics["test_including_excluded"] = {
            **score(eval_frame["y_true"].to_numpy(), eval_frame["y_pred"].to_numpy(), classes),
            "by_year": score_by_year(eval_frame, classes),
        }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    log.info("Test macro-F1 %.4f (accuracy %.4f, n = %d)",
             metrics["test"]["macro_f1"], metrics["test"]["accuracy"], metrics["test"]["n"])
    for year, s in metrics["test"]["by_year"].items():
        log.info("  %s: macro-F1 %.4f (n = %d)", year, s["macro_f1"], s["n"])
    log.info("Done in %.0fs. Outputs in %s", time.time() - t_start, run_dir)


if __name__ == "__main__":
    main()
