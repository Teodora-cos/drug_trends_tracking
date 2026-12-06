"""
reddit_data_processing.py
=========================

Turns the raw Arctic Shift Reddit dumps in ``data/`` into clean, labelled
datasets that the baseline and RoBERTa scripts can read directly.

Pipeline (each stage is one function below):

    1. discover_files        find r_<Sub>_posts*.jsonl files, group them per subreddit
    2. iter_jsonl_chunks     stream each file line by line, keep only the fields we need
    3. clean_posts           remove mod/bot/spam posts, normalise text, build the model input
    4. deduplicate           drop repeated posts (and posts that appear under two labels)
    5. assign splits         random split + temporal split, both separated by author
    6. Masker                hide target-class drug names with RoBERTa's <mask> token,
                             and count keyword hits per class (keyword baseline)
    7. general data          r/Drugs posts + monthly totals for the trend curves
    8. report                processing_report.json with every count needed for the paper

Outputs (in data/processed/):

    labelled.parquet          posts from the drug-specific subreddits, with labels and splits
    general_posts.parquet     posts from r/Drugs (unlabelled), for the trend curves
    general_month_totals.csv  posts per month in r/Drugs (+ keyword-mention counts)
    processing_report.json    how many posts each step removed, class balance, mask coverage, ...

Usage (from the repo root or from scripts/):

    python scripts/reddit_data_processing.py                 # full run
    python scripts/reddit_data_processing.py --sample 0.02   # quick test on ~2% of lines
    python scripts/reddit_data_processing.py --token-stats   # also measure RoBERTa token lengths

Requires: pandas, numpy, pyarrow (``pip install pyarrow``). Optional: orjson (faster
JSON parsing), transformers (only for --token-stats).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# orjson parses JSON ~3x faster than the standard library. It is optional:
# if it is not installed we silently fall back to json.loads.
try:
    import orjson

    _json_loads = orjson.loads
except ImportError:  # pragma: no cover
    _json_loads = json.loads


# =============================================================================
# 0. Configuration
# =============================================================================

# Paths are built from the location of this file, not from the current working
# directory, so the script works no matter where it is started from.
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RAW_DIR = ROOT / "data"
OUT_DIR = RAW_DIR / "processed"
LEXICON_PATH = SCRIPT_DIR / "lexicon.json"

# Subreddit (lowercase) -> class label. The label is the drug, not the community,
# so more communities can later be added to the same class (e.g. "cocaine": "stimulants").
LABELLED_SUBS: dict[str, str] = {
    "opiates": "opioids",
    "stims": "stimulants",
    "benzodiazepines": "benzos",
    "lsd": "lsd",
    "ketamine": "ketamine",
    "kratom": "kratom",
}
CLASSES: list[str] = sorted(set(LABELLED_SUBS.values()))

# General communities that the trained classifier will be applied to.
GENERAL_SUBS: list[str] = ["drugs"]

# Time window. The data runs until 2026-12-04; December 2026 is incomplete and
# would show up as a fake drop in the trend curves, so everything stops at the
# end of November 2026. Both bounds are UTC; END_DATE is exclusive.
START_DATE = pd.Timestamp("2021-01-01", tz="UTC")
END_DATE = pd.Timestamp("2026-12-01", tz="UTC")

# Temporal split:  train = Jan 2021 - Sep 2022
#                  val   = Oct 2022 - Dec 2022 (the last 3 months before the test period)
#                  test  = Jan 2023 - Nov 2026 (report macro-F1 per year with the `year` column)
TEMPORAL_TRAIN_END = pd.Timestamp("2022-10-01", tz="UTC")  # exclusive
TEMPORAL_VAL_END = pd.Timestamp("2023-01-01", tz="UTC")  # exclusive

# Random split proportions (train / val / test = 80 / 10 / 10).
RANDOM_TRAIN_FRAC = 0.8
RANDOM_VAL_FRAC = 0.1

# Cleaning thresholds.
MIN_WORDS = 5  # title + body together must have at least this many words

# Fields we keep from each JSON line. Everything else (awards, flair colours,
# thumbnails, ...) is discarded while reading, which is what keeps memory low.
KEEP_FIELDS = [
    "id",
    "subreddit",
    "created_utc",
    "author",
    "title",
    "selftext",
    "stickied",
    "pinned",
    "distinguished",
    "removed_by_category",
    "crosspost_parent",
]

# Bodies that mean "the text is gone". The post can still be used if its title
# is informative enough, so these are blanked rather than dropped.
REMOVED_MARKERS = {"[removed]", "[deleted]", "[deleted by user]"}

# Removals by Reddit itself (spam filters, admins, legal takedowns). These are
# mostly spam, so the whole post is dropped. Removals by subreddit moderators
# ("moderator", "automod_filtered") and deletions by the author ("deleted")
# are kept: in drug subs they are often rule-breaking but still on-topic.
DROP_REMOVAL_CATEGORIES = {
    "reddit",
    "anti_evil_ops",
    "community_ops",
    "copyright_takedown",
    "content_takedown",
}

BOT_AUTHORS = {"AutoModerator"}

# Authors that are not real people for the purpose of the author-separated
# split: thousands of unrelated posts share the author "[deleted]".
ANONYMOUS_AUTHORS = {"", "[deleted]", "[removed]", None}

# RoBERTa's own mask token. The tokenizer recognises it as one special token,
# and pretraining taught the model that it means "a word was hidden here".
MASK_TOKEN = "<mask>"

# Arctic Shift file names look like r_Drugs_posts_2021-2024.jsonl.
FILE_RE = re.compile(r"^r_(?P<sub>.+?)_posts.*\.jsonl$", re.IGNORECASE)

log = logging.getLogger("reddit_processing")


# =============================================================================
# 1. File discovery
# =============================================================================


def discover_files(raw_dir: Path) -> dict[str, list[Path]]:
    """Group the raw .jsonl files by (lowercased) subreddit name.

    r/Drugs was downloaded in two parts; both files end up in the same list
    and are merged later, with duplicates at the boundary removed by id.
    """
    files: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(raw_dir.glob("*.jsonl")):
        match = FILE_RE.match(path.name)
        if match:
            files[match["sub"].lower()].append(path)
        else:
            log.warning("Ignoring file with unexpected name: %s", path.name)
    return dict(files)


# =============================================================================
# 2. Streaming loader
# =============================================================================


def iter_jsonl_chunks(
    path: Path,
    chunk_size: int,
    sample_frac: float | None,
    seed: int,
    stats: Counter,
):
    """Yield DataFrames of at most `chunk_size` posts from one .jsonl file.

    Why stream? The raw files are several GB because every post carries ~100
    fields. Reading line by line and keeping only KEEP_FIELDS means we never
    hold the full raw file in memory.

    `encoding="utf-8"` is required: on Windows Python otherwise uses cp1252,
    which turns curly apostrophes into "â€™" (mojibake).

    `sample_frac` keeps each line with that probability, *before* parsing it,
    so test runs with --sample are fast. The random generator is seeded with
    the file name, so the same sample comes out on every run.
    """
    rng = random.Random(f"{seed}-{path.name}")
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stats["lines_read"] += 1
            if sample_frac is not None and rng.random() >= sample_frac:
                continue
            try:
                post = _json_loads(line)
            except ValueError:  # json.JSONDecodeError and orjson errors are ValueErrors
                stats["malformed_lines"] += 1
                continue
            # .get(): Reddit added and removed fields over the years, and some
            # (crosspost_parent) only exist on some posts.
            rows.append({field: post.get(field) for field in KEEP_FIELDS})
            if len(rows) >= chunk_size:
                yield pd.DataFrame(rows, columns=KEEP_FIELDS)
                rows = []
    if rows:
        yield pd.DataFrame(rows, columns=KEEP_FIELDS)


# =============================================================================
# 3. Cleaning and text normalisation
# =============================================================================

# Regular expressions are compiled once, at import time, because they are
# applied to millions of posts.
_ZERO_WIDTH_RE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_QUOTE_TABLE = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
     "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"'}
)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://|www\.|/)[^)]*\)")  # [text](url) -> text
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
# Subreddit / user mentions such as "r/opiates", "/r/Stims", "u/someone".
# A subreddit mention gives the label away ("posting this in r/kratom"), so it is
# replaced in *every* version of the data, not only the masked one. Usernames are
# replaced for privacy.
_SUB_RE = re.compile(r"(?<![\w/])/?r/[A-Za-z0-9_]+", re.IGNORECASE)
_USER_RE = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]+", re.IGNORECASE)
_MD_ESCAPE_RE = re.compile(r"\\([^\w\s])")  # "\*" -> "*", "\_" -> "_"
_MD_FORMAT_RE = re.compile(r"\*+|~~|__|`+|\^")  # bold/italic, strikethrough, code, superscript
_MD_LINE_START_RE = re.compile(r"^[ \t]*(?:#{1,6}|>+|&gt;)[ \t]*", re.MULTILINE)  # headings, quotes
_SPACES_RE = re.compile(r"[ \t\r\f\v]+")
_NEWLINES_RE = re.compile(r" ?\n[\s]*")


def normalize_text(text: str | None) -> str:
    """Clean one title or body.

    Order matters:
      * HTML entities first (Reddit stores "&amp;", "&gt;"), so later patterns see real characters.
      * Curly quotes -> straight quotes, so lexicon terms like "don't" match every spelling.
      * Markdown links before bare URLs, otherwise the URL inside [text](url) is replaced
        first and the link text is lost.
    The case is NOT lowered: RoBERTa is case-sensitive and uses capitals as information.
    """
    if not text:
        return ""
    text = html.unescape(text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.translate(_QUOTE_TABLE)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub("[URL]", text)
    text = _SUB_RE.sub("[SUB]", text)
    text = _USER_RE.sub("[USER]", text)
    text = _MD_LINE_START_RE.sub("", text)
    text = _MD_ESCAPE_RE.sub(r"\1", text)
    text = _MD_FORMAT_RE.sub("", text)
    text = _SPACES_RE.sub(" ", text)
    text = _NEWLINES_RE.sub("\n", text)
    return text.strip()


def _count_and_drop(df: pd.DataFrame, drop: pd.Series, reason: str, stats: Counter) -> pd.DataFrame:
    """Drop rows where `drop` is True and record how many were removed, and why."""
    n = int(drop.sum())
    stats[f"dropped_{reason}"] += n
    return df.loc[~drop]


def clean_posts(df: pd.DataFrame, expected_sub: str, stats: Counter) -> pd.DataFrame:
    """Apply all row-level filters to one chunk and build the model input text.

    Every filter records its count in `stats`; these numbers become the data
    description table in the report ("we started with N posts, removed ...").
    """
    stats["posts_parsed"] += len(df)

    # The label is taken from the `subreddit` field, not from the file name.
    # This assertion-like filter catches download mix-ups.
    sub = df["subreddit"].fillna("").str.lower()
    df = _count_and_drop(df, sub != expected_sub, "wrong_subreddit", stats)

    df = _count_and_drop(df, df["id"].isna() | df["created_utc"].isna(), "missing_id_or_date", stats)

    created = pd.to_datetime(pd.to_numeric(df["created_utc"], errors="coerce"), unit="s", utc=True)
    df = df.assign(created=created)
    outside = df["created"].isna() | (df["created"] < START_DATE) | (df["created"] >= END_DATE)
    df = _count_and_drop(df, outside, "outside_date_range", stats)

    df = _count_and_drop(df, df["removed_by_category"].isin(DROP_REMOVAL_CATEGORIES), "removed_by_reddit", stats)

    # Moderator announcements, megathreads and rule posts: not normal user posts.
    is_mod_post = (
        df["author"].isin(BOT_AUTHORS)
        | df["distinguished"].notna()
        | df["stickied"].eq(True)
        | df["pinned"].eq(True)
    )
    df = _count_and_drop(df, is_mod_post, "mod_or_bot", stats)

    # A crosspost copies the title of a post in another subreddit and has no body.
    # It is a duplicate by definition, and could carry another community's label.
    df = _count_and_drop(df, df["crosspost_parent"].notna(), "crosspost", stats)

    # Blank removed bodies / titles instead of dropping the post: the title of a
    # removed post is often still informative. The length filter below decides.
    title = df["title"].fillna("")
    body = df["selftext"].fillna("")
    stats["body_removed_kept_title"] += int(body.isin(REMOVED_MARKERS).sum())
    title = title.where(~title.isin(REMOVED_MARKERS), "")
    body = body.where(~body.isin(REMOVED_MARKERS), "")

    title = title.map(normalize_text)
    body = body.map(normalize_text)
    # Model input: title, blank line, body (or only the title if there is no body).
    text = np.where(body != "", title + "\n\n" + body, title)
    df = df.assign(text=pd.Series(text, index=df.index, dtype="object"))

    n_words = df["text"].str.split().str.len().fillna(0)
    df = _count_and_drop(df, n_words < MIN_WORDS, f"shorter_than_{MIN_WORDS}_words", stats)

    stats["posts_after_cleaning"] += len(df)
    return pd.DataFrame(
        {
            "id": df["id"].astype(str),
            "subreddit": expected_sub,
            "author": df["author"],
            "created": df["created"],
            "text": df["text"],
        }
    )


def load_subreddit(
    sub: str,
    files: list[Path],
    args: argparse.Namespace,
    stats: Counter,
) -> pd.DataFrame:
    """Load, clean and merge all files of one subreddit."""
    chunks = []
    for path in files:
        t0 = time.time()
        for chunk in iter_jsonl_chunks(path, args.chunk_size, args.sample, args.seed, stats):
            chunks.append(clean_posts(chunk, sub, stats))
        log.info("  %-35s done in %5.0fs (%d posts kept so far)",
                 path.name, time.time() - t0, sum(len(c) for c in chunks))

    if not chunks:
        return pd.DataFrame(columns=["id", "subreddit", "author", "created", "text"])
    df = pd.concat(chunks, ignore_index=True)

    # Same post in two files (r/Drugs was downloaded in two overlapping parts).
    df = df.sort_values(["created", "id"], kind="stable")
    before = len(df)
    df = df.drop_duplicates("id", keep="first")
    stats["dropped_duplicate_id"] += before - len(df)
    return df.reset_index(drop=True)


# =============================================================================
# 4. Deduplication
# =============================================================================


def _dedup_key(text: pd.Series) -> pd.Series:
    """Text with case and whitespace ignored, so trivially re-typed reposts also match."""
    return text.str.lower().str.split().str.join(" ")


def deduplicate_labelled(df: pd.DataFrame, stats: Counter) -> pd.DataFrame:
    """Remove repeated texts from the labelled data.

    * The same text under two *different* labels (someone posting in r/opiates and
      r/kratom) cannot be classified correctly, so all copies are dropped.
    * The same text repeated under one label: keep the earliest copy. Otherwise
      copies can end up in both train and test, which inflates test scores.
    """
    key = _dedup_key(df["text"])
    n_labels = df.groupby(key)["label"].transform("nunique")
    conflicting = n_labels > 1
    stats["dropped_text_under_multiple_labels"] += int(conflicting.sum())
    df, key = df.loc[~conflicting], key.loc[~conflicting]

    repeated = key.duplicated(keep="first")  # df is sorted by date, so the first copy is the earliest
    stats["dropped_repeated_text"] += int(repeated.sum())
    return df.loc[~repeated].reset_index(drop=True)


def deduplicate_general(df: pd.DataFrame, stats: Counter) -> pd.DataFrame:
    """Keep only the earliest copy of repeated texts in the general data (reposts, spam)."""
    repeated = _dedup_key(df["text"]).duplicated(keep="first")
    stats["dropped_repeated_text"] += int(repeated.sum())
    return df.loc[~repeated].reset_index(drop=True)


# =============================================================================
# 5. Splits
# =============================================================================


def author_groups(df: pd.DataFrame) -> pd.Series:
    """One group id per real author; anonymous posts each get their own group.

    Splitting by author prevents a prolific poster from appearing in both train
    and test, where the model could recognise their writing style instead of the
    drug context. "[deleted]" is not one person, so those posts are not grouped.
    """
    anonymous = df["author"].isin(ANONYMOUS_AUTHORS) | df["author"].isna()
    return df["author"].astype(str).where(~anonymous, "post:" + df["id"])


def _stable_uniform(keys: pd.Series, seed: int) -> pd.Series:
    """Map each key to a number in [0, 1) that depends only on (seed, key).

    Unlike rng.random(), the value of a key does not depend on which other keys
    exist or their order. Re-running with a different --sample, or adding a
    subreddit later, does not move existing authors to another split.
    """
    uniq = pd.Series(keys.unique())
    values = uniq.map(
        lambda k: int.from_bytes(hashlib.md5(f"{seed}:{k}".encode()).digest()[:8], "big") / 2**64
    )
    lookup = pd.Series(values.values, index=uniq.values)
    return keys.map(lookup)


def assign_random_split(df: pd.DataFrame, seed: int) -> pd.Series:
    """80/10/10 split in which all posts of one author land in the same part.

    Because whole authors are assigned at random (independently of the label),
    each class gets ~80/10/10 on average, but not exactly: one very active author
    moves all of their posts together. The report shows the actual label x split
    table, so check it, especially for the smaller classes.
    """
    u = _stable_uniform(author_groups(df), seed)
    split = np.select(
        [u < RANDOM_TRAIN_FRAC, u < RANDOM_TRAIN_FRAC + RANDOM_VAL_FRAC],
        ["train", "val"],
        default="test",
    )
    return pd.Series(split, index=df.index)


def assign_temporal_split(df: pd.DataFrame) -> pd.Series:
    """Split by date; val/test posts by authors who also posted in the training period are excluded.

    The cutoffs are in the configuration at the top of the file. "excluded" rows
    are kept in the file (not deleted) so you can also report the score with them,
    if needed.
    """
    split = pd.Series(
        np.select(
            [df["created"] < TEMPORAL_TRAIN_END, df["created"] < TEMPORAL_VAL_END],
            ["train", "val"],
            default="test",
        ),
        index=df.index,
    )
    groups = author_groups(df)
    train_authors = set(groups[split == "train"])
    seen = (split != "train") & groups.isin(train_authors)
    split[seen] = "excluded"
    return split


def apply_train_cap(df: pd.DataFrame, split_col: str, cap: int, seed: int) -> pd.Series:
    """Keep at most `cap` training posts per class; mark the rest 'train_unused'.

    Only the training part is capped. Validation and test keep all their posts:
    macro-F1 already weighs every class equally, and the test set should reflect
    the real data.
    """
    split = df[split_col].copy()
    if not cap:
        return split
    is_train = split == "train"
    rng = np.random.default_rng(seed)
    order = pd.Series(rng.random(len(df)), index=df.index)[is_train]
    rank = order.groupby(df.loc[is_train, "label"]).rank(method="first")
    split[rank[rank > cap].index] = "train_unused"
    return split


# =============================================================================
# 6. Masking + keyword counts
# =============================================================================


def load_lexicon(path: Path) -> dict[str, list[str]]:
    """Read lexicon.json: {"class": ["term", ...]}. Keys starting with "_" are comments."""
    if not path.exists():
        sys.exit(f"Lexicon not found: {path}")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    lexicon = {
        cls: sorted({" ".join(t.lower().split()) for t in terms if t.strip()})
        for cls, terms in raw.items()
        if not cls.startswith("_")
    }
    missing = set(CLASSES) - set(lexicon)
    extra = set(lexicon) - set(CLASSES)
    if missing:
        log.warning("Lexicon has no terms for classes: %s (nothing will be masked for them)", sorted(missing))
    if extra:
        log.warning("Lexicon classes not in LABELLED_SUBS: %s (they are still masked)", sorted(extra))
    return lexicon


class Masker:
    """Replaces every lexicon term with <mask> and counts matches per class, in one pass.

    Design choices:
      * One combined regex for all classes. A post is masked with the terms of
        *all* target classes, not only its own: an Adderall mention in an r/kratom
        post is masked too. Non-target drugs (e.g. Zoloft) stay visible on purpose.
      * Terms are sorted longest-first, so "crystal meth" wins over "meth" and
        "1p-lsd" over "lsd".
      * (?<!\\w) and (?!\\w) instead of \\b, because terms can start or end with
        non-letters ("7-oh", "m30"); \\b behaves unexpectedly there.
      * An optional plural ending (s / es) is allowed, so "benzo" also covers "benzos".
      * Spaces in a term match any whitespace ("special k" also matches across a line break).
    The same per-class counts serve the keyword-counting baseline (Bowen et al., 2019),
    so masking and the baseline use exactly the same lexicon.
    """

    def __init__(self, lexicon: dict[str, list[str]], mask_token: str = MASK_TOKEN):
        self.mask_token = mask_token
        self.classes = list(lexicon)
        self.term_to_classes: dict[str, list[str]] = defaultdict(list)
        for cls, terms in lexicon.items():
            for term in terms:
                self.term_to_classes[term].append(cls)
        self.shared_terms = {t: c for t, c in self.term_to_classes.items() if len(c) > 1}
        if self.shared_terms:
            log.warning("%d lexicon terms appear in more than one class, e.g. %s",
                        len(self.shared_terms), list(self.shared_terms)[:5])

        terms = sorted(self.term_to_classes, key=len, reverse=True)
        alternation = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in terms)
        self.regex = re.compile(rf"(?<!\w)({alternation})(?:e?s)?(?!\w)", re.IGNORECASE)

    def __call__(self, text: str) -> tuple[str, Counter]:
        counts: Counter = Counter()

        def replace(match: re.Match) -> str:
            term = " ".join(match.group(1).lower().split())
            for cls in self.term_to_classes.get(term, []):
                counts[cls] += 1
            return self.mask_token

        return self.regex.sub(replace, text), counts

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add text_masked, n_masked and one kw_<class> count column per class."""
        masked, kw_rows = [], []
        for text in df["text"]:
            m, counts = self(text)
            masked.append(m)
            kw_rows.append(counts)
        kw = pd.DataFrame(kw_rows, index=df.index, columns=self.classes).fillna(0).astype("int32")
        kw.columns = [f"kw_{c}" for c in self.classes]
        out = df.assign(text_masked=masked)
        out["n_masked"] = out["text_masked"].str.count(re.escape(self.mask_token)).astype("int32")
        return pd.concat([out, kw], axis=1)


# =============================================================================
# 7. Coverage checks and report helpers
# =============================================================================


def all_months() -> pd.Index:
    """Every month in the study period as 'YYYY-MM' strings."""
    periods = pd.period_range(START_DATE.tz_localize(None), END_DATE.tz_localize(None) - pd.Timedelta(days=1), freq="M")
    return pd.Index(periods.astype(str), name="month")


def monthly_coverage_warnings(df: pd.DataFrame, group_col: str) -> dict[str, list[str]]:
    """Months with no posts, or fewer than 25% of that subreddit's median month.

    A gap in the download looks exactly like a real drop in discussion, so these
    months must be checked before reading anything into the trend curves.
    """
    warnings = {}
    counts = df.groupby([group_col, "month"]).size().unstack(fill_value=0).reindex(columns=all_months(), fill_value=0)
    for name, row in counts.iterrows():
        threshold = 0.25 * row.median()
        low = row[row < threshold]
        if len(low):
            warnings[name] = [f"{m}: {n} posts" for m, n in low.items()]
    return warnings


def mask_coverage(df: pd.DataFrame, by: str | None) -> dict:
    """Share of posts with at least one masked term, and mean masks per post."""
    grouped = df.groupby(by) if by else df.assign(_all="all").groupby("_all")
    return {
        str(name): {
            "posts": int(len(g)),
            "share_with_mask": round(float((g["n_masked"] > 0).mean()), 4),
            "mean_masks_per_post": round(float(g["n_masked"].mean()), 3),
        }
        for name, g in grouped
    }


def crosstab_dict(rows: pd.Series, cols: pd.Series) -> dict:
    if rows.empty:
        return {}
    table = pd.crosstab(rows, cols, margins=True, margins_name="total")
    return {str(r): {str(c): int(v) for c, v in row.items()} for r, row in table.iterrows()}


def length_stats(text: pd.Series) -> dict:
    words = text.str.split().str.len()
    return {f"p{q}": int(words.quantile(q / 100)) for q in (50, 75, 90, 95, 99)}


def token_length_stats(text: pd.Series, seed: int, n: int = 5000) -> dict:
    """RoBERTa token lengths on a sample, to choose max_length for training.

    Only runs with --token-stats, because it needs `transformers` and downloads
    the tokenizer the first time.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        log.warning("transformers is not installed; skipping token length statistics")
        return {}
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")
    sample = text.sample(min(n, len(text)), random_state=seed)
    lengths = pd.Series([len(ids) for ids in tokenizer(list(sample))["input_ids"]])
    return {
        "sample_size": int(len(sample)),
        **{f"p{q}": int(lengths.quantile(q / 100)) for q in (50, 75, 90, 95, 99)},
        "share_over_256": round(float((lengths > 256).mean()), 4),
        "share_over_512": round(float((lengths > 512).mean()), 4),
    }


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(month=df["created"].dt.strftime("%Y-%m"), year=df["created"].dt.year.astype("int16"))


# =============================================================================
# 8. Pipeline
# =============================================================================


def build_labelled(files: dict[str, list[Path]], masker: Masker, args, report: dict) -> pd.DataFrame:
    log.info("=== Labelled subreddits ===")
    parts = []
    for sub, label in LABELLED_SUBS.items():
        if sub not in files:
            sys.exit(f"No files found for r/{sub} in {args.raw_dir}")
        log.info("r/%s -> %s", sub, label)
        stats: Counter = Counter()
        df = load_subreddit(sub, files[sub], args, stats)
        parts.append(df.assign(label=label))
        report["cleaning"][sub] = dict(stats)

    df = pd.concat(parts, ignore_index=True).sort_values(["created", "id"], kind="stable")
    dedup_stats: Counter = Counter()
    df = deduplicate_labelled(df, dedup_stats)
    report["cleaning"]["labelled_deduplication"] = dict(dedup_stats)
    df = add_time_columns(df)

    log.info("Assigning splits")
    df["split_random"] = assign_random_split(df, args.seed)
    df["split_temporal"] = assign_temporal_split(df)
    df["split_random"] = apply_train_cap(df, "split_random", args.cap_per_class, args.seed)
    df["split_temporal"] = apply_train_cap(df, "split_temporal", args.cap_per_class, args.seed)

    log.info("Masking %d labelled posts", len(df))
    df = masker.apply(df)

    # The author was only needed for the splits; it is not written to disk.
    df = df.drop(columns="author")

    report["labelled"] = {
        "n_posts": int(len(df)),
        "label_by_year": crosstab_dict(df["label"], df["year"]),
        "label_by_split_random": crosstab_dict(df["label"], df["split_random"]),
        "label_by_split_temporal": crosstab_dict(df["label"], df["split_temporal"]),
        "temporal_test_by_year": crosstab_dict(
            df.loc[df["split_temporal"] == "test", "label"], df.loc[df["split_temporal"] == "test", "year"]
        ),
        "mask_coverage_by_label": mask_coverage(df, "label"),
        "word_length_percentiles": length_stats(df["text"]),
        "mojibake_posts": int(df["text"].str.contains("â€", regex=False).sum()),
        "low_coverage_months": monthly_coverage_warnings(df, "subreddit"),
    }
    if args.token_stats:
        report["labelled"]["roberta_token_lengths"] = token_length_stats(df["text"], args.seed)
    return df


def build_general(files: dict[str, list[Path]], masker: Masker, args, report: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    log.info("=== General subreddits ===")
    parts = []
    for sub in GENERAL_SUBS:
        if sub not in files:
            sys.exit(f"No files found for r/{sub} in {args.raw_dir}")
        log.info("r/%s", sub)
        stats: Counter = Counter()
        df = load_subreddit(sub, files[sub], args, stats)
        df = deduplicate_general(df, stats)
        parts.append(df)
        report["cleaning"][sub] = dict(stats)

    df = add_time_columns(pd.concat(parts, ignore_index=True)).drop(columns="author")
    log.info("Masking %d general posts", len(df))
    df = masker.apply(df)

    # Monthly totals N_t: the trend curve for class k is later n_{k,t} / N_t, a share,
    # because r/Drugs activity itself rises and falls over time. kw_posts_<class> is
    # the number of posts mentioning that class at least once (Bowen et al.'s measure).
    kw_cols = [c for c in df.columns if c.startswith("kw_")]
    months = all_months()
    totals = pd.DataFrame(index=months)
    for sub, g in df.groupby("subreddit"):
        sub_totals = pd.DataFrame({"n_posts": g.groupby("month").size()})
        for col in kw_cols:
            sub_totals[col.replace("kw_", "kw_posts_")] = (g[col] > 0).groupby(g["month"]).sum()
        sub_totals = sub_totals.reindex(months, fill_value=0).astype(int)
        sub_totals.columns = [f"{sub}_{c}" if len(GENERAL_SUBS) > 1 else c for c in sub_totals.columns]
        totals = totals.join(sub_totals)
    totals = totals.reset_index()

    report["general"] = {
        "n_posts": int(len(df)),
        "posts_by_year": crosstab_dict(df["subreddit"], df["year"]),
        "mask_coverage": mask_coverage(df, "subreddit"),
        "word_length_percentiles": length_stats(df["text"]),
        "mojibake_posts": int(df["text"].str.contains("â€", regex=False).sum()),
        "low_coverage_months": monthly_coverage_warnings(df, "subreddit"),
    }
    return df, totals


def _to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="folder with the r_*_posts*.jsonl files")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="where outputs are written")
    parser.add_argument("--lexicon", type=Path, default=LEXICON_PATH, help="lexicon.json for masking")
    parser.add_argument("--sample", type=float, default=None,
                        help="keep only this fraction of lines (e.g. 0.02) for a quick test run; "
                             "output goes to <out-dir>/sample_<frac>/")
    parser.add_argument("--cap-per-class", type=int, default=50_000,
                        help="max training posts per class (0 = no cap); val/test are never capped")
    parser.add_argument("--chunk-size", type=int, default=100_000, help="posts per chunk while reading")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-general", action="store_true", help="only build the labelled dataset")
    parser.add_argument("--token-stats", action="store_true",
                        help="measure RoBERTa token lengths on a sample (needs transformers)")
    args = parser.parse_args()
    if args.sample is not None and not 0 < args.sample <= 1:
        parser.error("--sample must be between 0 and 1")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    args = parse_args()

    # Fail at the start, not after an hour of processing.
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        sys.exit("pyarrow is needed to write Parquet files: pip install pyarrow")

    out_dir = args.out_dir / f"sample_{args.sample}" if args.sample else args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    files = discover_files(args.raw_dir)
    log.info("Found files for: %s", ", ".join(f"r/{s} ({len(f)})" for s, f in files.items()))

    lexicon = load_lexicon(args.lexicon)
    masker = Masker(lexicon)
    report: dict = {
        "settings": {
            "sample": args.sample,
            "cap_per_class": args.cap_per_class,
            "seed": args.seed,
            "date_range": [str(START_DATE.date()), str(END_DATE.date()) + " (exclusive)"],
            "temporal_split": {
                "train": f"< {TEMPORAL_TRAIN_END.date()}",
                "val": f"{TEMPORAL_TRAIN_END.date()} to < {TEMPORAL_VAL_END.date()}",
                "test": f">= {TEMPORAL_VAL_END.date()}",
            },
            "min_words": MIN_WORDS,
            "mask_token": MASK_TOKEN,
            "lexicon_terms_per_class": {c: len(t) for c, t in lexicon.items()},
            "lexicon_terms_in_multiple_classes": masker.shared_terms,
        },
        "cleaning": {},
    }

    t0 = time.time()
    labelled = build_labelled(files, masker, args, report)
    labelled.to_parquet(out_dir / "labelled.parquet", index=False)
    log.info("Wrote labelled.parquet (%d posts)", len(labelled))

    if not args.skip_general:
        general, totals = build_general(files, masker, args, report)
        general.to_parquet(out_dir / "general_posts.parquet", index=False)
        totals.to_csv(out_dir / "general_month_totals.csv", index=False)
        log.info("Wrote general_posts.parquet (%d posts) and general_month_totals.csv", len(general))

    report["runtime_seconds"] = round(time.time() - t0, 1)
    with open(out_dir / "processing_report.json", "w", encoding="utf-8") as f:
        json.dump(_to_json_safe(report), f, indent=2, ensure_ascii=False)
    log.info("Wrote processing_report.json. Done in %.0f s. Output: %s", time.time() - t0, out_dir)


if __name__ == "__main__":
    main()
