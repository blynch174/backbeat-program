"""Scoring the transcription, at two levels.

    Classification   onsets come from the annotations, so detection error
                     is excluded and only the drum naming is measured.

    Event level      the system runs on its own; a prediction counts only
                     if it lands close enough in time and names the right
                     drum.

Kept separate so a weak detector is not mistaken for a weak classifier.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    multilabel_confusion_matrix,
)

from .loading import LABELS

# 50 ms is the convention in onset-detection research, so the headline
# figure is comparable with published work; the tighter values show how
# precise the timing really is.
TOLERANCES_MS = [50, 25, 10]


# Classification scoring

def score_classification(y_true, y_pred, multilabel=False):
    """Per-drum precision, recall and F1, plus "macro_f1". COURSEWORK (HW3)."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=LABELS if multilabel else None,
        labels=None if multilabel else LABELS,
        output_dict=True,
        zero_division=0,
    )

    scores = {}
    for label in LABELS:
        if label in report:
            scores[label] = {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }

    scores["macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return scores


def confusion(y_true, y_pred, multilabel=False):
    """One matrix (true rows, predicted columns), or one 2x2 per drum."""
    if multilabel:
        return multilabel_confusion_matrix(y_true, y_pred)
    return confusion_matrix(y_true, y_pred, labels=LABELS)


def format_confusion(matrix):
    """Render a single-label confusion matrix as aligned text."""
    width = max(len(name) for name in LABELS) + 2
    lines = [" " * width + "".join(f"{name:>10}" for name in LABELS)]

    for name, row in zip(LABELS, matrix):
        lines.append(f"{name:<{width}}" + "".join(f"{value:>10}" for value in row))

    return "\n".join(lines)


def cooccurrence_breakdown(y_true, y_pred):
    """On windows holding more than one drum, how many were recovered."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    multiple = y_true.sum(axis=1) > 1
    if not multiple.any():
        return {"windows": 0}

    true_rows = y_true[multiple]
    pred_rows = y_pred[multiple]

    recovered = (true_rows & pred_rows).sum(axis=1)
    expected = true_rows.sum(axis=1)

    return {
        "windows": int(multiple.sum()),
        "all_recovered": int((recovered == expected).sum()),
        "partly_recovered": int(((recovered > 0) & (recovered < expected)).sum()),
        "none_recovered": int((recovered == 0).sum()),
    }


# Event-level scoring

def match_events(predicted, actual, tolerance_ms):
    """Pair (time, label) events by time, nearest first and one to one.

    Returns (pairs, unmatched_predicted, unmatched_actual).
    """
    tolerance = tolerance_ms / 1000

    candidates = []
    for i, (pred_time, _) in enumerate(predicted):
        for j, (true_time, _) in enumerate(actual):
            distance = abs(pred_time - true_time)
            if distance <= tolerance:
                candidates.append((distance, i, j))

    candidates.sort()

    used_pred, used_true, pairs = set(), set(), []
    for _, i, j in candidates:
        if i in used_pred or j in used_true:
            continue
        used_pred.add(i)
        used_true.add(j)
        pairs.append((predicted[i], actual[j]))

    unmatched_pred = [p for i, p in enumerate(predicted) if i not in used_pred]
    unmatched_true = [a for j, a in enumerate(actual) if j not in used_true]

    return pairs, unmatched_pred, unmatched_true


def score_events(predicted, actual, tolerance_ms):
    """Per-drum precision, recall and F1 at one tolerance.

    Credit counts per instrument, so a pair at the right time naming the
    wrong drum is one false positive and one false negative.
    """
    pairs, extra, missing = match_events(predicted, actual, tolerance_ms)

    tp = {label: 0 for label in LABELS}
    fp = {label: 0 for label in LABELS}
    fn = {label: 0 for label in LABELS}

    for (_, pred_label), (_, true_label) in pairs:
        for label in _as_set(pred_label) & _as_set(true_label):
            tp[label] += 1
        for label in _as_set(pred_label) - _as_set(true_label):
            fp[label] += 1
        for label in _as_set(true_label) - _as_set(pred_label):
            fn[label] += 1

    for _, label in extra:
        for name in _as_set(label):
            fp[name] += 1
    for _, label in missing:
        for name in _as_set(label):
            fn[name] += 1

    scores, f1s = {}, []
    for label in LABELS:
        precision = _ratio(tp[label], tp[label] + fp[label])
        recall = _ratio(tp[label], tp[label] + fn[label])
        f1 = _ratio(2 * precision * recall, precision + recall)
        scores[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp[label] + fn[label],
        }
        f1s.append(f1)

    scores["macro_f1"] = float(np.mean(f1s))
    return scores


def score_events_all_tolerances(predicted, actual):
    """Event-level scores at every tolerance in TOLERANCES_MS."""
    return {ms: score_events(predicted, actual, ms) for ms in TOLERANCES_MS}


# Reporting

def format_scores(scores, title=""):
    """Render a score dict as an aligned table."""
    lines = []
    if title:
        lines.append(title)

    lines.append(f"{'':<8}{'precision':>12}{'recall':>10}{'f1':>10}{'support':>10}")
    for label in LABELS:
        if label not in scores:
            continue
        row = scores[label]
        lines.append(
            f"{label:<8}{row['precision']:>12.3f}{row['recall']:>10.3f}"
            f"{row['f1']:>10.3f}{int(row['support']):>10}"
        )

    lines.append(f"{'macro F1':<8}{scores['macro_f1']:>12.3f}")
    return "\n".join(lines)


def _as_set(label):
    """Normalise a label, a set, or an indicator vector to a set of names."""
    if isinstance(label, str):
        return {label}
    if isinstance(label, (set, frozenset)):
        return set(label)
    return {LABELS[i] for i, present in enumerate(label) if present}


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0
