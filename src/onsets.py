"""Onset detection: finding when a drum was struck.

Stage one of the pipeline. Drum hits are percussive, so detection looks
for sharp rises in spectral energy.

Simultaneous hits set a ceiling on recall: a kick and a hi-hat played
together fall inside one ~11.6 ms analysis frame and are reported as a
single onset, so detected counts run below annotated counts.
"""

from __future__ import annotations

import librosa
import numpy as np

HOP_LENGTH = 512        # samples; ~11.6 ms at 44.1 kHz
DELTA = 0.03            # peak-picker threshold; higher detects fewer onsets
MIN_SEPARATION_S = 0.02  # onsets closer than this are merged


def detect_onsets(
    samples,
    sample_rate,
    hop_length=HOP_LENGTH,
    delta=DELTA,
    min_separation_s=MIN_SEPARATION_S,
):
    """Return hit times in seconds, backtracked to the start of each attack."""
    envelope = librosa.onset.onset_strength(
        y=samples,
        sr=sample_rate,
        hop_length=hop_length,
        aggregate=np.median,
    )

    frames = librosa.onset.onset_detect(
        onset_envelope=envelope,
        sr=sample_rate,
        hop_length=hop_length,
        backtrack=True,
        delta=delta,
        units="frames",
    )

    times = librosa.frames_to_time(frames, sr=sample_rate, hop_length=hop_length)
    return _enforce_separation(times, min_separation_s)


def detection_summary(detected, annotated, tolerance_s=0.05):
    """Score the detector alone, ignoring labels. Returns a dict of counts."""
    detected = np.asarray(sorted(detected), dtype=float)
    annotated_times = np.asarray(
        sorted(t for t, _ in annotated) if annotated and isinstance(annotated[0], tuple)
        else sorted(annotated),
        dtype=float,
    )

    matched_errors = []
    unmatched_detections = 0
    available = list(annotated_times)

    for t in detected:
        if not available:
            unmatched_detections += 1
            continue
        distances = [abs(t - a) for a in available]
        best = int(np.argmin(distances))
        if distances[best] <= tolerance_s:
            matched_errors.append(distances[best])
            available.pop(best)
        else:
            unmatched_detections += 1

    found = len(matched_errors)
    total = len(annotated_times)

    return {
        "annotated": total,
        "detected": len(detected),
        "matched": found,
        "missed": total - found,
        "spurious": unmatched_detections,
        "recall": found / total if total else 0.0,
        "mean_error_ms": float(np.mean(matched_errors) * 1000) if matched_errors else None,
    }


def _enforce_separation(times, min_separation_s):
    """Drop detections closer together than min_separation_s."""
    if len(times) == 0:
        return np.asarray([], dtype=float)

    kept = [float(times[0])]
    for t in times[1:]:
        if float(t) - kept[-1] >= min_separation_s:
            kept.append(float(t))
    return np.asarray(kept, dtype=float)
