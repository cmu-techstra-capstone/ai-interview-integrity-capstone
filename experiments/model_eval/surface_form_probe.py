"""How much of a text model's "real vs AI" separation is just speech surface form?

Motivation. `reports/synthetic/mit-synthetic-content-20261105.md` reported that
`spoken_style` separates real interview answers from AI-written ones almost perfectly
(inverted AUROC 0.98), and flagged the confound itself:

    "real answers are verbatim transcripts of unplanned speech; synthetic answers are
     clean text. A candidate *reading AI text aloud* produces a transcript with some
     speech noise, so this gap is likely overstated."

That caveat decides whether the text channel is usable, because the case we must catch
is exactly a candidate reading AI text aloud -- where the AI content also passes
through ASR and acquires speech noise. This experiment quantifies the confound using
real data and no new labels.

Method. Take N real verbatim interview transcripts (human speech, recorded 2016, so
pre-LLM). For each, build a disfluency-stripped twin with the SAME content: filled
pauses, multiword fillers, immediate repetitions and repair phrases removed, using the
project's own definitions in `features.linguistic` rather than an ad-hoc list. Then
train the project's actual text recipe (word 1-2gram TF-IDF -> logistic regression) to
tell original from stripped, with GroupKFold grouped by recording so a transcript and
its own twin can never straddle a fold.

Reading the result. Content is identical within a pair, so any separation is pure
surface form. High AUROC means a text classifier can near-perfectly label "spoken
form" vs "clean form" without any authorship information -- so a benchmark whose real
class is ASR output and whose AI class is clean text measures largely that, and its
headline number should not be expected to survive a read-aloud attack.

The ablation re-runs with the disfluency vocabulary removed from both classes, which
bounds how much separation survives once the obvious artifacts are gone.

This is an exploratory diagnostic on one corpus. It is NOT an AI-assistance detector,
produces no per-row prediction, and reports no accuracy for any detection claim.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from interview_integrity.features.linguistic import (  # noqa: E402
    FILLED_PAUSES,
    MULTIWORD_FILLERS,
    REPAIR_PHRASES,
    tokenize,
)

#: Elongated spellings of filled pauses that appear in verbatim transcripts
#: ("ammm", "ahhh"). Built from the project's set rather than invented separately.
_ELONGATED = re.compile(
    r"\b(?:" + "|".join(sorted({re.escape(p[0]) for p in map(tuple, FILLED_PAUSES)})) + r")[a-z]*\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']")


def _is_filled_pause(token: str) -> bool:
    low = token.lower().strip("'")
    if low in FILLED_PAUSES:
        return True
    # "ammm", "ahhh", "umm...": a filled pause with a stretched vowel/consonant.
    return bool(re.fullmatch(r"(?:u+m+|u+h+m?|a+h+|e+r+m?|h+m+|m+h*)", low))


def strip_disfluencies(text: str) -> str:
    """Remove speech artifacts, keep the content words and their order."""
    tokens = _WORD.findall(text or "")
    out: list[str] = []
    i = 0
    phrases = [tuple(p) for p in MULTIWORD_FILLERS] + [tuple(p) for p in REPAIR_PHRASES]
    while i < len(tokens):
        token = tokens[i]
        low = token.lower()

        matched_phrase = False
        for phrase in phrases:
            window = [t.lower() for t in tokens[i:i + len(phrase)]]
            if window == list(phrase):
                i += len(phrase)
                matched_phrase = True
                break
        if matched_phrase:
            continue

        if _is_filled_pause(token):
            i += 1
            continue

        # Immediate repetition: "I I did", "that that was".
        if out and low == out[-1].lower() and re.fullmatch(r"[a-z']+", low):
            i += 1
            continue

        out.append(token)
        i += 1

    text_out = " ".join(out)
    text_out = re.sub(r"\s+([.,!?;:])", r"\1", text_out)
    text_out = re.sub(r"\s*\.\s*\.\s*\.?", " ", text_out)   # ellipses used as pause marks
    return re.sub(r"\s{2,}", " ", text_out).strip()


def load_transcripts(csv_path: Path, *, min_words: int) -> list[dict]:
    rows = []
    with csv_path.open() as handle:
        for row in csv.DictReader(handle):
            text = (row.get("transcript") or "").strip()
            if len(text.split()) < min_words:
                continue
            rows.append({
                "recording_id": row.get("recording_id") or row.get("interview_id"),
                "text": text,
            })
    return rows


def build_pairs(rows: list[dict]) -> tuple[list[str], list[int], list[str], dict]:
    texts, labels, groups = [], [], []
    changed = kept = 0
    removed_tokens: list[int] = []
    for row in rows:
        stripped = strip_disfluencies(row["text"])
        before, after = len(tokenize(row["text"])), len(tokenize(stripped))
        if after < 5 or stripped == row["text"]:
            # Nothing to strip: the pair would be two identical documents, which would
            # make the task unlearnable noise rather than a measurement.
            kept += 1
            continue
        changed += 1
        removed_tokens.append(before - after)
        texts += [row["text"], stripped]
        labels += [1, 0]                      # 1 = verbatim spoken form, 0 = cleaned
        groups += [row["recording_id"]] * 2
    stats = {
        "pairs_used": changed,
        "rows_skipped_no_disfluency": kept,
        "mean_tokens_removed": round(statistics.mean(removed_tokens), 2) if removed_tokens else 0.0,
        "median_tokens_removed": statistics.median(removed_tokens) if removed_tokens else 0,
    }
    return texts, labels, groups, stats


def run(texts, labels, groups, *, folds: int, seed: int, drop_vocab: set[str] | None = None):
    """Grouped-CV AUROC for the project's TF-IDF -> LR text recipe."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline

    x = np.asarray(texts, dtype=object)
    y = np.asarray(labels)
    g = np.asarray(groups)

    n_groups = len(set(groups))
    folds = min(folds, n_groups)
    oof = np.zeros(len(y), dtype=float)

    for train, test in GroupKFold(n_splits=folds).split(x, y, g):
        assert not set(g[train]) & set(g[test]), "group leaked across the split"
        pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000,
                            sublinear_tf=True, stop_words=list(drop_vocab) if drop_vocab else None),
            LogisticRegression(C=1, max_iter=1000, solver="liblinear", random_state=seed),
        )
        pipeline.fit(x[train], y[train])
        oof[test] = pipeline.predict_proba(x[test])[:, 1]

    return float(roc_auc_score(y, oof)), oof


def bootstrap_ci(y, scores, groups, *, n: int = 1000, seed: int = 0):
    """Group bootstrap: resample recordings, not rows."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    unique = np.array(sorted(set(groups.tolist())))
    index = {g: np.where(groups == g)[0] for g in unique}
    vals = []
    for _ in range(n):
        picked = rng.choice(unique, size=len(unique), replace=True)
        rows = np.concatenate([index[g] for g in picked])
        if len(set(y[rows].tolist())) < 2:
            continue
        vals.append(roc_auc_score(y[rows], scores[rows]))
    if not vals:
        return None, None
    return round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)


def disfluency_vocabulary() -> set[str]:
    vocab = set(FILLED_PAUSES)
    for phrase in MULTIWORD_FILLERS:
        vocab.update(phrase)
    for phrase in REPAIR_PHRASES:
        vocab.update(phrase)
    # Common elongated spellings seen in verbatim transcripts.
    vocab.update({"umm", "ummm", "ammm", "ahh", "ahhh", "uhh", "uhhh", "mmm", "hmmm"})
    return vocab


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features-csv", default="processed/combined_features/michigan_deception.csv")
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="Write the aggregate report as JSON")
    args = parser.parse_args()

    csv_path = (ROOT / args.features_csv) if not Path(args.features_csv).is_absolute() else Path(args.features_csv)
    rows = load_transcripts(csv_path, min_words=args.min_words)
    if not rows:
        print(f"no transcripts with >= {args.min_words} words in {csv_path}", file=sys.stderr)
        return 2

    texts, labels, groups, stats = build_pairs(rows)
    if stats["pairs_used"] < args.folds:
        print(f"only {stats['pairs_used']} usable pairs; need >= {args.folds}", file=sys.stderr)
        return 2

    auroc, oof = run(texts, labels, groups, folds=args.folds, seed=args.seed)
    lo, hi = bootstrap_ci(labels, oof, groups, seed=args.seed)

    drop = disfluency_vocabulary()
    auroc_ablated, oof_ablated = run(texts, labels, groups, folds=args.folds,
                                     seed=args.seed, drop_vocab=drop)
    lo_a, hi_a = bootstrap_ci(labels, oof_ablated, groups, seed=args.seed)

    report = {
        "experiment": "surface_form_probe",
        "purpose": ("quantify how much real-vs-AI text separation is explained by spoken "
                    "surface form alone, with content held identical within each pair"),
        "corpus": str(Path(args.features_csv)),
        "source_rows": len(rows),
        "assistance_labels_used": None,
        "note": ("content is identical within a pair, so AUROC here measures surface form "
                 "only; this is not a detection accuracy and not an AI-assistance result"),
        **stats,
        "documents": len(texts),
        "groups": len(set(groups)),
        "folds": min(args.folds, len(set(groups))),
        "auroc_surface_form": round(auroc, 4),
        "auroc_surface_form_ci95": [lo, hi],
        "auroc_disfluency_vocab_removed": round(auroc_ablated, 4),
        "auroc_disfluency_vocab_removed_ci95": [lo_a, hi_a],
        "explained_by_disfluency_vocab": round(
            (auroc - auroc_ablated) / (auroc - 0.5), 4) if auroc > 0.5 else None,
    }

    print(json.dumps(report, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
