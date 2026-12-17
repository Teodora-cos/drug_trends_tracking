"""
evaluate.py
===========

Collects every set of test predictions and writes the results tables and
confusion matrices for the report. All scores are recomputed here from the
prediction files, with one function, so every model is scored identically.

Sources of predictions ("rows" in the tables):
    1. outputs/**/predictions_test.parquet   written by train_roberta.py and baseline_tfidf.py;
                                            settings are read from metrics.json in the same folder
    2. outputs/**/<name>.parquet + <name>.json
                                            written by predict.py on labelled.parquet, e.g. an
                                            unmasked model applied to text_masked. Only included
                                            when the text column differs from the training one
                                            (otherwise it repeats predictions_test).
    3. keyword baseline                     computed here from the kw_<class> columns of
                                            labelled.parquet (Bowen et al., 2019 style)

Scoring rules:
    * The main score uses split == "test". For the temporal split, a second score
      also includes the "excluded" posts (authors seen in training).
    * Macro-F1 over the classes:  F1_macro = (1/K) * sum_k F1_k
    * A missing prediction (keyword baseline: no keyword, or a tie) counts as wrong
      for its true class, and as a false positive for no class.

Outputs in outputs/evaluation/ :
    results_main.csv          one row per source: macro-F1, accuracy, coverage, training cost
    results_by_year.csv       temporal sources: macro-F1 per test year (2023-2026)
    results_per_class.csv     F1 per class per source
    results_tau.csv           random-split sources: accuracy and share kept per threshold tau
    results_seed_summary.csv  mean and SD over seeds per configuration
    results.md                all tables as Markdown, ready to paste
    confusion_matrices/*.png  one per source

Example:
    python scripts/evaluate.py
    python scripts/evaluate.py --include-pilots --taus 0.5,0.6,0.7,0.8,0.9
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNG files; no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import f1_score

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # pragma: no cover
    ROOT = Path.cwd()

TEST_YEARS = [2023, 2024, 2025, 2026]
MODEL_ORDER = {"Keyword count": 0, "TF-IDF + LR": 1, "RoBERTa": 2}
NO_PREDICTION = -1

log = logging.getLogger("evaluate")


@dataclass
class Source:
    """One set of predictions on one test set, plus what produced it."""

    name: str
    model: str  # "RoBERTa", "TF-IDF + LR" or "Keyword count"
    split: str  # "random" or "temporal"
    train_text: str  # column the model was trained on ("-" for the keyword baseline)
    eval_text: str  # column it was applied to
    seed: int | None
    # Columns: year, split ("test"/"excluded"), y_true (int), y_pred (int, -1 = none), prob_<class> (optional)
    frame: pd.DataFrame
    info: dict = field(default_factory=dict)  # training cost etc., copied into results_main


# =============================================================================
# Arguments
# =============================================================================


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs", help="searched recursively for predictions")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed", help="folder with labelled.parquet")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <outputs-dir>/evaluation")
    p.add_argument("--taus", default="0.5,0.7,0.9", help="confidence thresholds for the tau check")
    p.add_argument("--include-pilots", action="store_true", help="also include runs trained with --frac < 1")
    args = p.parse_args(argv)
    args.out_dir = args.out_dir or args.outputs_dir / "evaluation"
    args.taus = [float(t) for t in args.taus.split(",")]
    return args


# =============================================================================
# Loading the sources
# =============================================================================


def load_labelled(data_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    path = data_dir / "labelled.parquet"
    if not path.exists():
        sys.exit(f"Not found: {path}")
    df = pd.read_parquet(path)
    keep = ["id", "year", "label", "split_random", "split_temporal"] + [c for c in df.columns if c.startswith("kw_")]
    df = df[keep]
    return df, sorted(df["label"].unique())


def to_frame(preds: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Convert label strings to class indices; keep year, split and the probability columns."""
    index = {c: i for i, c in enumerate(classes)}
    unknown = set(preds["label"]) - set(index)
    if unknown:
        raise ValueError(f"labels not in labelled.parquet: {unknown}")
    frame = pd.DataFrame({
        "year": preds["year"].to_numpy(),
        "split": preds["split"].to_numpy(),
        "y_true": preds["label"].map(index).to_numpy(),
        "y_pred": preds["pred_label"].map(index).fillna(NO_PREDICTION).astype(int).to_numpy(),
    })
    for c in classes:
        if f"prob_{c}" in preds:
            frame[f"prob_{c}"] = preds[f"prob_{c}"].to_numpy()
    return frame


def is_pilot(cfg: dict) -> bool:
    return (cfg.get("frac") or 1.0) < 1.0


def training_info(metrics: dict) -> dict:
    """Training cost and selected epoch / C, for the main table."""
    history = metrics.get("history") or []
    info = {}
    if history:
        info["best_epoch"] = metrics.get("best_epoch")
        info["min_per_epoch"] = round(float(np.mean([h["train_seconds"] for h in history])) / 60, 1)
        peaks = [h.get("peak_gpu_mem_allocated_gb") for h in history if h.get("peak_gpu_mem_allocated_gb") is not None]
        info["peak_gpu_gb"] = max(peaks) if peaks else None
    if "best_C" in metrics:
        info["best_C"] = metrics["best_C"]
    return info


def find_run_sources(args, classes: list[str]) -> list[Source]:
    """Every predictions_test.parquet, with settings from the metrics.json next to it."""
    sources = []
    for pred_path in sorted(args.outputs_dir.rglob("predictions_test.parquet")):
        if args.out_dir in pred_path.parents:
            continue
        run_dir = pred_path.parent
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            log.warning("Skipping %s: no metrics.json next to it", pred_path)
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        cfg = metrics.get("config", {})
        if is_pilot(cfg) and not args.include_pilots:
            log.info("Skipping pilot run %s (frac %s); use --include-pilots to include it", run_dir.name, cfg["frac"])
            continue
        model = "TF-IDF + LR" if metrics.get("model") == "tfidf_logreg" else "RoBERTa"
        sources.append(Source(
            name=run_dir.name, model=model, split=cfg["split"], train_text=cfg["text_col"],
            eval_text=cfg["text_col"], seed=cfg.get("seed"),
            frame=to_frame(pd.read_parquet(pred_path), classes), info=training_info(metrics),
        ))
    return sources


def find_extra_sources(args, labelled: pd.DataFrame, classes: list[str]) -> list[Source]:
    """predict.py outputs on labelled.parquet whose text column differs from the training column."""
    sources = []
    for meta_path in sorted(args.outputs_dir.rglob("*.json")):
        if args.out_dir in meta_path.parents or meta_path.name == "metrics.json":
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if not isinstance(meta, dict) or "training_config" not in meta or "settings" not in meta:
            continue  # not a predict.py sidecar
        settings, cfg = meta["settings"], meta["training_config"]
        if not cfg.get("split") or not cfg.get("text_col"):
            log.warning("Skipping %s: no training settings in it (the model folder had no metrics.json)", meta_path.name)
            continue
        # Paths inside the sidecar may come from Kaggle, so only the file *name* is compared.
        if Path(settings["data"]).name != "labelled.parquet":
            continue
        if settings["text_col"] == cfg.get("text_col"):
            log.info("Skipping %s: same text column as training (repeats predictions_test)", meta_path.name)
            continue
        if is_pilot(cfg) and not args.include_pilots:
            continue
        pred_path = meta_path.with_suffix(".parquet")
        if not pred_path.exists():
            log.warning("Skipping %s: %s not found next to it", meta_path.name, pred_path.name)
            continue

        # The predictions file may hold any rows of labelled.parquet. Labels, years and the
        # split come from labelled.parquet, and only test (+ excluded) rows of the
        # *training run's* split are scored.
        split_col = f"split_{cfg['split']}"
        preds = pd.read_parquet(pred_path).drop(columns=["label", "year", "month"], errors="ignore")
        preds = preds.merge(labelled[["id", "label", "year", split_col]], on="id", how="inner")
        preds = preds.rename(columns={split_col: "split"})
        preds = preds[preds["split"].isin(["test", "excluded"])]
        if preds.empty:
            log.warning("Skipping %s: no test posts of split_%s in it", pred_path.name, cfg["split"])
            continue
        sources.append(Source(
            name=f"{cfg.get('run_name') or pred_path.stem} on {settings['text_col']}", model="RoBERTa",
            split=cfg["split"], train_text=cfg["text_col"], eval_text=settings["text_col"],
            seed=cfg.get("seed"), frame=to_frame(preds, classes),
        ))
    return sources


def keyword_sources(labelled: pd.DataFrame, classes: list[str]) -> list[Source]:
    """Keyword-count baseline: predict the class whose lexicon terms occur most often.

    Uses the kw_<class> counts from reddit_data_processing.py (counted on the
    unmasked text, with the same lexicon as the masking). A post gets no prediction
    when it contains no lexicon term, or when two classes tie for the most hits.
    On masked text the baseline is meaningless (every term is masked), so it is
    only scored on the unmasked text.
    """
    kw = labelled[[f"kw_{c}" for c in classes]].to_numpy()
    best = kw.max(axis=1)
    n_at_best = (kw == best[:, None]).sum(axis=1)
    pred = np.where((best > 0) & (n_at_best == 1), kw.argmax(axis=1), NO_PREDICTION)
    index = {c: i for i, c in enumerate(classes)}

    sources = []
    for split in ("random", "temporal"):
        rows = labelled[f"split_{split}"].isin(["test", "excluded"]).to_numpy()
        frame = pd.DataFrame({
            "year": labelled.loc[rows, "year"].to_numpy(),
            "split": labelled.loc[rows, f"split_{split}"].to_numpy(),
            "y_true": labelled.loc[rows, "label"].map(index).to_numpy(),
            "y_pred": pred[rows],
        })
        test = frame["split"] == "test"
        no_hits = (best[rows] == 0)[test.to_numpy()].mean()
        ties = ((best[rows] > 0) & (n_at_best[rows] > 1))[test.to_numpy()].mean()
        log.info("Keyword baseline (%s test): %.1f%% no lexicon term, %.1f%% ties", split, 100 * no_hits, 100 * ties)
        sources.append(Source(name=f"keyword_{split}", model="Keyword count", split=split, train_text="-",
                              eval_text="text", seed=None, frame=frame,
                              info={"share_no_hits": round(float(no_hits), 4), "share_ties": round(float(ties), 4)}))
    return sources


# =============================================================================
# Scoring
# =============================================================================


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """Macro-F1, averaged over the classes that occur in y_true.

    * A -1 ("no prediction") is not in `labels`, so it lowers recall for its true
      class but is never counted as a predicted class.
    * Classes with no posts in this subset (possible for one test year, or for the
      posts kept at a high tau) are left out of the average. Otherwise they would
      count as F1 = 0 and pull the score down for a class that was never tested.
    """
    if len(y_true) == 0:
        return float("nan")
    labels = sorted(set(np.asarray(y_true).tolist()) & set(range(n_classes)))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def basic_scores(frame: pd.DataFrame, n_classes: int) -> dict:
    y_true, y_pred = frame["y_true"].to_numpy(), frame["y_pred"].to_numpy()
    covered = y_pred != NO_PREDICTION
    return {
        "n": int(len(frame)),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "accuracy": float((y_true == y_pred).mean()) if len(frame) else float("nan"),
        "coverage": float(covered.mean()) if len(frame) else float("nan"),
    }


def main_table(sources: list[Source], classes: list[str]) -> pd.DataFrame:
    rows = []
    for s in sources:
        test = s.frame[s.frame["split"] == "test"]
        sc = basic_scores(test, len(classes))
        row = {"name": s.name, "model": s.model, "split": s.split, "train_text": s.train_text,
               "eval_text": s.eval_text, "seed": s.seed, "n_test": sc["n"], "macro_f1": sc["macro_f1"],
               "accuracy": sc["accuracy"], "coverage": sc["coverage"]}
        # Coverage-only F1 for the keyword baseline: how good it is *when* it predicts.
        covered = test[test["y_pred"] != NO_PREDICTION]
        row["macro_f1_when_predicting"] = macro_f1(covered["y_true"].to_numpy(), covered["y_pred"].to_numpy(), len(classes))
        if (s.frame["split"] == "excluded").any():
            row["macro_f1_incl_excluded"] = basic_scores(s.frame, len(classes))["macro_f1"]
        rows.append({**row, **s.info})
    return pd.DataFrame(rows)


def by_year_table(sources: list[Source], classes: list[str]) -> pd.DataFrame:
    rows = []
    for s in sources:
        if s.split != "temporal":
            continue
        test = s.frame[s.frame["split"] == "test"]
        for year in TEST_YEARS:
            sc = basic_scores(test[test["year"] == year], len(classes))
            rows.append({"name": s.name, "model": s.model, "train_text": s.train_text, "eval_text": s.eval_text,
                         "seed": s.seed, "year": year, "n": sc["n"], "macro_f1": sc["macro_f1"], "accuracy": sc["accuracy"]})
    return pd.DataFrame(rows)


def per_class_table(sources: list[Source], classes: list[str]) -> pd.DataFrame:
    rows = []
    for s in sources:
        test = s.frame[s.frame["split"] == "test"]
        f1s = f1_score(test["y_true"], test["y_pred"], labels=list(range(len(classes))), average=None, zero_division=0)
        rows.append({"name": s.name, "model": s.model, "split": s.split, "eval_text": s.eval_text,
                     **{c: float(f) for c, f in zip(classes, f1s)}})
    return pd.DataFrame(rows)


def tau_table(sources: list[Source], classes: list[str], taus: list[float]) -> pd.DataFrame:
    """Confidence threshold check on the random split.

    A post is "kept" when the model's highest class probability is at least tau.
    Higher tau keeps fewer posts, but (if the probabilities are meaningful) the
    kept posts are classified more accurately. This shows what a threshold would
    cost and gain before it is used to count posts for the trend curves.
    """
    prob_cols = [f"prob_{c}" for c in classes]
    rows = []
    for s in sources:
        if s.split != "random" or not all(c in s.frame for c in prob_cols):
            continue
        test = s.frame[s.frame["split"] == "test"]
        confidence = test[prob_cols].to_numpy().max(axis=1)
        for tau in [None, *taus]:
            kept = test if tau is None else test[confidence >= tau]
            sc = basic_scores(kept, len(classes))
            rows.append({"name": s.name, "model": s.model, "eval_text": s.eval_text,
                         "tau": "none" if tau is None else tau, "share_kept": sc["n"] / len(test),
                         "n_kept": sc["n"], "accuracy_kept": sc["accuracy"], "macro_f1_kept": sc["macro_f1"]})
    return pd.DataFrame(rows)


def seed_summary(main: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "split", "train_text", "eval_text"]
    agg = main.groupby(keys, sort=False).agg(
        n_runs=("macro_f1", "size"), macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        accuracy_mean=("accuracy", "mean"),
    )
    return agg.reset_index()


# =============================================================================
# Confusion matrices
# =============================================================================

# Sequential single-hue ramp (blue, light -> dark): white means 0%.
CMAP = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
TEXT_DARK, TEXT_LIGHT = "#1f1f1f", "#ffffff"


def plot_confusion(s: Source, classes: list[str], path: Path) -> None:
    """Rows = true class, columns = predicted class. Each cell shows the share of
    the row (that is, recall on the diagonal) and the count. Row-normalising makes
    classes of different sizes comparable."""
    test = s.frame[s.frame["split"] == "test"]
    k = len(classes)
    has_none = (test["y_pred"] == NO_PREDICTION).any() or s.model == "Keyword count"
    cols = classes + (["(none)"] if has_none else [])
    counts = np.zeros((k, len(cols)), dtype=int)
    pred_col = test["y_pred"].to_numpy().copy()
    pred_col[pred_col == NO_PREDICTION] = k  # last column
    np.add.at(counts, (test["y_true"].to_numpy(), pred_col), 1)
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2.4, 0.8 * k + 1.8), dpi=150)
    ax.imshow(shares, cmap=CMAP, vmin=0, vmax=1)
    for i in range(k):
        for j in range(len(cols)):
            ax.text(j, i, f"{100 * shares[i, j]:.0f}%\n{counts[i, j]:,}", ha="center", va="center", fontsize=8,
                    color=TEXT_LIGHT if shares[i, j] > 0.55 else TEXT_DARK)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(k), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    sc = basic_scores(test, k)
    ax.set_title(f"{s.name}\nmacro-F1 {sc['macro_f1']:.3f} · n = {sc['n']:,} · rows sum to 100%",
                 fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Markdown
# =============================================================================


INT_COLUMNS = {"seed", "n", "n_test", "n_kept", "n_runs", "best_epoch"}


def md_table(df: pd.DataFrame, decimals: int = 3) -> str:
    """Small Markdown table writer (pandas.to_markdown needs the extra 'tabulate' package)."""
    df = df.copy()
    for c in INT_COLUMNS & set(df.columns):
        df[c] = df[c].astype("Int64")  # integer column that can hold missing values

    def fmt(v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return ""
        if isinstance(v, (float, np.floating)):
            return f"{v:.{decimals}f}"
        return str(v)

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_markdown(path: Path, main: pd.DataFrame, by_year: pd.DataFrame, per_class: pd.DataFrame,
                   tau: pd.DataFrame, seeds: pd.DataFrame) -> None:
    main_cols = [c for c in ["name", "model", "split", "train_text", "eval_text", "n_test", "macro_f1",
                             "macro_f1_incl_excluded", "accuracy", "coverage", "best_epoch",
                             "min_per_epoch", "peak_gpu_gb"] if c in main]
    parts = ["# Results", "", "Scores on split == \"test\". `macro_f1_incl_excluded` (temporal only) also counts "
             "posts by authors who posted in the training period. `coverage` < 1 only for the keyword baseline "
             "(posts without a lexicon term, or with a tie, get no prediction and count as wrong).", "",
             "## Main results", "", md_table(main[main_cols])]
    if not by_year.empty:
        wide = by_year.pivot_table(index=["name", "train_text", "eval_text"], columns="year", values="macro_f1",
                                   sort=False).reset_index()
        wide.columns = [str(c) for c in wide.columns]
        n_row = by_year.groupby("year")["n"].max()
        parts += ["", "## Temporal split: macro-F1 per test year", "",
                  "Posts per year: " + ", ".join(f"{y}: {n:,}" for y, n in n_row.items()), "", md_table(wide)]
    if not tau.empty:
        parts += ["", "## Confidence threshold (random split)", "",
                  "A post is kept when its highest class probability is at least tau.", "", md_table(tau)]
    parts += ["", "## F1 per class (test)", "", md_table(per_class)]
    if (seeds["n_runs"] > 1).any():
        parts += ["", "## Mean over seeds", "", md_table(seeds)]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


# =============================================================================
# Main
# =============================================================================


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout)])
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    labelled, classes = load_labelled(args.data_dir)
    sources = keyword_sources(labelled, classes)
    sources += find_run_sources(args, classes)
    sources += find_extra_sources(args, labelled, classes)
    # One fixed order for every table: split, then keyword -> TF-IDF -> RoBERTa, then text columns, then seed.
    sources.sort(key=lambda s: (s.split, MODEL_ORDER[s.model], s.train_text, s.eval_text, s.seed or 0))

    # Two runs with the same folder name (e.g. from two Kaggle downloads) would overwrite
    # each other's confusion matrix and be hard to tell apart in the tables.
    seen: dict[str, int] = {}
    for s in sources:
        seen[s.name] = seen.get(s.name, 0) + 1
        if seen[s.name] > 1:
            s.name = f"{s.name} ({seen[s.name]})"
    log.info("Scoring %d prediction sets: %s", len(sources), ", ".join(s.name for s in sources))

    main_df = main_table(sources, classes)
    by_year = by_year_table(sources, classes)
    per_class = per_class_table(sources, classes)
    tau = tau_table(sources, classes, args.taus)
    seeds = seed_summary(main_df)

    main_df.to_csv(args.out_dir / "results_main.csv", index=False)
    by_year.to_csv(args.out_dir / "results_by_year.csv", index=False)
    per_class.to_csv(args.out_dir / "results_per_class.csv", index=False)
    tau.to_csv(args.out_dir / "results_tau.csv", index=False)
    seeds.to_csv(args.out_dir / "results_seed_summary.csv", index=False)
    write_markdown(args.out_dir / "results.md", main_df, by_year, per_class, tau, seeds)

    cm_dir = args.out_dir / "confusion_matrices"
    cm_dir.mkdir(exist_ok=True)
    for s in sources:
        plot_confusion(s, classes, cm_dir / f"{safe_filename(s.name)}.png")

    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n", main_df[["name", "split", "train_text", "eval_text", "n_test", "macro_f1", "accuracy", "coverage"]]
              .to_string(index=False), "\n")
    log.info("Wrote tables and %d confusion matrices to %s", len(sources), args.out_dir)


if __name__ == "__main__":
    main()
