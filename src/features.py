"""Turning drum hits into feature vectors.

Each onset becomes one row. A 100 ms window is cut at the onset and
described one of two ways:

    "summary"      31 hand-designed scalars (spectral shape, energy, MFCCs)
    "spectrogram"  a flattened mel spectrogram, reduced by PCA in the pipeline

The two are compared directly in the results.
"""

from __future__ import annotations

import librosa
import numpy as np

from . import loading
from .loading import LABELS

WINDOW_MS = 100       # window cut at each onset
SIMULTANEITY_MS = 20  # hits closer than this count as one event
N_MELS = 64
N_MFCC = 13


# Windowing

def extract_window(samples, sample_rate, onset_time, window_ms=WINDOW_MS):
    """Cut a fixed-length window at an onset, zero-padded at the end of a file."""
    start = max(0, int(round(onset_time * sample_rate)))
    length = int(round(window_ms / 1000 * sample_rate))

    window = samples[start : start + length]
    if len(window) < length:
        window = np.pad(window, (0, length - len(window)))

    return window


# Labels

def window_label(onset_time, hits):
    """Single-label target: the instrument nearest this onset."""
    if not hits:
        return None
    return min(hits, key=lambda h: abs(h[0] - onset_time))[1]


def window_multilabel(onset_time, hits, tolerance_ms=SIMULTANEITY_MS):
    """Multi-label target ordered as LABELS, e.g. kick + hi-hat -> [1, 0, 1]."""
    tolerance = tolerance_ms / 1000
    vector = np.zeros(len(LABELS), dtype=int)

    for time, label in hits:
        if abs(time - onset_time) <= tolerance:
            vector[LABELS.index(label)] = 1

    if not vector.any():
        nearest = window_label(onset_time, hits)
        if nearest is not None:
            vector[LABELS.index(nearest)] = 1

    return vector


def isolated_hits(hits, tolerance_ms=SIMULTANEITY_MS):
    """Keep only hits with no neighbour inside the simultaneity window."""
    tolerance = tolerance_ms / 1000
    times = [t for t, _ in hits]
    kept = []

    for i, (time, label) in enumerate(hits):
        neighbours = [
            abs(other - time) <= tolerance for j, other in enumerate(times) if j != i
        ]
        if not any(neighbours):
            kept.append((time, label))

    return kept


def simultaneity_rate(hits, tolerance_ms=SIMULTANEITY_MS):
    """Fraction of hits sharing their moment with another drum."""
    if not hits:
        return 0.0
    return 1.0 - len(isolated_hits(hits, tolerance_ms)) / len(hits)


def group_events(hits, tolerance_ms=SIMULTANEITY_MS):
    """Collapse hits struck together into (time, labels) events.

    Annotations list a simultaneous kick and hi-hat as two entries a few
    milliseconds apart; one window per entry would double-count them.
    """
    if not hits:
        return []

    tolerance = tolerance_ms / 1000
    events = []
    start, labels = hits[0][0], {hits[0][1]}

    for time, label in hits[1:]:
        if time - start <= tolerance:
            labels.add(label)
        else:
            events.append((start, labels))
            start, labels = time, {label}

    events.append((start, labels))
    return events


# Representation A: hand-designed descriptors

FEATURE_NAMES = (
    ["spectral_centroid", "spectral_rolloff", "spectral_bandwidth",
     "zero_crossing_rate", "rms_energy"]
    + [f"mfcc_{i + 1}_mean" for i in range(N_MFCC)]
    + [f"mfcc_{i + 1}_std" for i in range(N_MFCC)]
)


def summary_features(window, sample_rate, n_mfcc=N_MFCC):
    """Describe one hit as 31 scalars, in FEATURE_NAMES order."""
    spec = np.abs(librosa.stft(window, n_fft=512, hop_length=128))

    centroid = librosa.feature.spectral_centroid(S=spec, sr=sample_rate)
    rolloff = librosa.feature.spectral_rolloff(S=spec, sr=sample_rate)
    bandwidth = librosa.feature.spectral_bandwidth(S=spec, sr=sample_rate)
    zcr = librosa.feature.zero_crossing_rate(window, frame_length=512, hop_length=128)
    rms = librosa.feature.rms(S=spec, frame_length=512)

    mfcc = librosa.feature.mfcc(
        S=librosa.power_to_db(
            librosa.feature.melspectrogram(S=spec**2, sr=sample_rate, n_mels=N_MELS)
        ),
        n_mfcc=n_mfcc,
    )

    return np.concatenate(
        [
            [float(np.mean(centroid))],
            [float(np.mean(rolloff))],
            [float(np.mean(bandwidth))],
            [float(np.mean(zcr))],
            [float(np.mean(rms))],
            np.mean(mfcc, axis=1),
            np.std(mfcc, axis=1),
        ]
    )


# Representation B: mel spectrogram

def mel_spectrogram(window, sample_rate, n_mels=N_MELS):
    """Render one hit as a mel spectrogram in decibels."""
    mel = librosa.feature.melspectrogram(
        y=window, sr=sample_rate, n_fft=512, hop_length=128, n_mels=n_mels
    )
    return librosa.power_to_db(mel, ref=np.max)


def spectrogram_vector(window, sample_rate, n_mels=N_MELS):
    """Flatten a mel spectrogram into one feature vector for PCA."""
    return mel_spectrogram(window, sample_rate, n_mels).flatten()


# Building the feature table

def featurize(window, sample_rate, representation="summary"):
    """Apply the chosen representation to a single window."""
    if representation == "summary":
        return summary_features(window, sample_rate)
    if representation == "spectrogram":
        return spectrogram_vector(window, sample_rate)
    raise ValueError(f"unknown representation: {representation}")


def collect_windows(files, max_hits_per_file=None):
    """Cut windows from isolated recordings, labelled by filename.

    Returns raw audio rather than features, so windows can be summed into
    mixtures first. Returns (windows, labels, groups, sample_rate).
    """
    from .onsets import detect_onsets
    from .splits import kit_id

    windows, labels, groups = [], [], []
    sample_rate = None

    for path in files:
        label = loading.file_label(path)
        if label is None:
            continue

        samples, sample_rate = loading.load_audio(path)
        times = detect_onsets(samples, sample_rate)
        if max_hits_per_file is not None:
            times = times[:max_hits_per_file]

        for t in times:
            windows.append(extract_window(samples, sample_rate, t))
            labels.append(label)
            groups.append(kit_id(path))

    return windows, labels, groups, sample_rate


def synthesize_mixtures(
    windows, labels, groups, sample_rate, ratio=1.0, max_overlap=2, seed=0
):
    """Sum isolated windows into artificial simultaneous hits.

    Components come from the same kit, at a random gain. Returns
    (mixed_windows, multilabel_targets, groups).
    """
    rng = np.random.default_rng(seed)

    by_kit = {}
    for window, label, group in zip(windows, labels, groups):
        by_kit.setdefault(group, {}).setdefault(label, []).append(window)

    usable = [kit for kit, bank in by_kit.items() if len(bank) >= 2]
    if not usable:
        return [], [], []

    mixed, targets, mixed_groups = [], [], []

    for _ in range(int(len(windows) * ratio)):
        kit = usable[rng.integers(len(usable))]
        bank = by_kit[kit]

        chosen = rng.choice(
            list(bank.keys()), size=min(max_overlap, len(bank)), replace=False
        )

        total = None
        target = np.zeros(len(LABELS), dtype=int)

        for label in chosen:
            pool = bank[label]
            component = pool[rng.integers(len(pool))]
            gain = rng.uniform(0.6, 1.0)
            total = component * gain if total is None else total + component * gain
            target[LABELS.index(label)] = 1

        # Limit to headroom, or the energy features give away which rows
        # are synthetic.
        peak = float(np.max(np.abs(total)))
        if peak > 1.0:
            total = total / peak * 0.99

        mixed.append(total)
        targets.append(target)
        mixed_groups.append(kit)

    return mixed, targets, mixed_groups


def build_training_set(
    files,
    representation="summary",
    max_hits_per_file=None,
    multilabel=False,
    synthesize=0.0,
):
    """Feature table from isolated recordings. Returns (X, y, groups).

    synthesize is the ratio of artificial mixtures to add, and requires
    multilabel targets.
    """
    windows, labels, groups, sample_rate = collect_windows(files, max_hits_per_file)

    if multilabel:
        targets = [window_multilabel(0.0, [(0.0, label)]) for label in labels]
    else:
        targets = list(labels)

    if synthesize > 0:
        if not multilabel:
            raise ValueError("synthesis requires multilabel targets")
        extra_windows, extra_targets, extra_groups = synthesize_mixtures(
            windows, labels, groups, sample_rate, ratio=synthesize
        )
        windows = windows + extra_windows
        targets = targets + extra_targets
        groups = groups + extra_groups

    rows = [featurize(window, sample_rate, representation) for window in windows]

    return np.asarray(rows), np.asarray(targets), np.asarray(groups)


def build_evaluation_set(
    files,
    representation="summary",
    multilabel=False,
    exclude_simultaneous=False,
    annotation_dir=None,
):
    """Feature table from annotated loops. Returns (X, y, groups).

    Onsets come from the annotations, not from detection, so the
    classifier is measured independently of detection error.
    """
    from .splits import kit_id

    rows, targets, groups = [], [], []

    for path in files:
        annotation = loading.annotation_for(path, annotation_dir)
        if annotation is None:
            continue

        all_hits = loading.load_annotations(annotation)
        if not all_hits:
            continue

        samples, sr = loading.load_audio(path)

        if multilabel:
            # One window per event, so a simultaneous pair is described once.
            for time, labels in group_events(all_hits):
                if exclude_simultaneous and len(labels) > 1:
                    continue
                target = np.zeros(len(LABELS), dtype=int)
                for label in labels:
                    target[LABELS.index(label)] = 1
                rows.append(featurize(extract_window(samples, sr, time), sr,
                                      representation))
                targets.append(target)
                groups.append(kit_id(path))
        else:
            hits = isolated_hits(all_hits) if exclude_simultaneous else all_hits
            for time, label in hits:
                rows.append(featurize(extract_window(samples, sr, time), sr,
                                      representation))
                targets.append(label)
                groups.append(kit_id(path))

    return np.asarray(rows), np.asarray(targets), np.asarray(groups)
