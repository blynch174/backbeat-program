"""Generate the report's figures from the dataset.

Writes each figure to figures/ as both .svg (for slides) and .png.

    python scripts/make_figures.py
    python scripts/make_figures.py --only spectrograms
    python scripts/make_figures.py --out figures/

Figures produced:

    1  spectrograms      what the three drums look like
    2  class_balance     how often each drum is played
    3  annotated_wave    where the annotations sit, and which overlap
    4  simultaneity      how often drums are struck together
    5  sources           how the recordings are distributed
    6  separability      whether the features separate the classes
    7  confusion         which drums get mistaken for which
    8  results           how the configurations compare

Figures 7 and 8 read the run records that scripts/train.py writes into
outputs/, so run the training configurations first.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np

from src import features, figures, loading, splits
from src.figures import INSTRUMENT_COLORS, INSTRUMENT_LABELS

LABELS = loading.LABELS


# 1. What the three drums look like

def figure_spectrograms(data_root, out_dir, per_class=40, n_kits=14):
    """The average mel spectrogram of each drum, on a shared scale.

    Averaged over many strokes and several kits, not one arbitrary hit.
    """
    import librosa

    from src.onsets import detect_onsets

    collected = {label: [] for label in LABELS}
    kits_seen = set()
    sample_rate = None

    for path in loading.find_files(data_root, "train"):
        label = loading.file_label(path)
        if label is None or len(collected[label]) >= per_class:
            continue

        kits_seen.add(splits.kit_id(path))
        if len(kits_seen) > n_kits and splits.kit_id(path) not in kits_seen:
            continue

        samples, sample_rate = loading.load_audio(path)
        for onset in detect_onsets(samples, sample_rate):
            if len(collected[label]) >= per_class:
                break
            window = features.extract_window(samples, sample_rate, onset)
            mel = librosa.feature.melspectrogram(
                y=window, sr=sample_rate, n_fft=512, hop_length=128,
                n_mels=features.N_MELS,
            )
            collected[label].append(mel)

    # Average in the power domain, then convert once to decibels.
    # Averaging decibels would weight quiet frames far too heavily.
    spectrograms = {
        label: librosa.power_to_db(np.mean(stack, axis=0), ref=np.max)
        for label, stack in collected.items()
        if stack
    }

    vmin = max(min(s.min() for s in spectrograms.values()), -60.0)
    vmax = 0.0

    mel_hz = librosa.mel_frequencies(
        n_mels=features.N_MELS, fmin=0, fmax=sample_rate / 2
    )
    ticks = [0, 16, 32, 48, 63]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)

    for ax, label in zip(axes, LABELS):
        spec = spectrograms[label]
        image = ax.imshow(
            spec,
            origin="lower",
            aspect="auto",
            cmap=figures.SPECTROGRAM_CMAP,
            vmin=vmin,
            vmax=vmax,
            extent=[0, features.WINDOW_MS, 0, spec.shape[0]],
        )
        ax.set_title(
            f"{INSTRUMENT_LABELS[label]}  ({len(collected[label])} hits)",
            color=INSTRUMENT_COLORS[label],
        )
        ax.set_xlabel("time (ms)")
        ax.set_yticks(ticks)
        figures.recede_axes(ax)

    axes[0].set_yticklabels([f"{mel_hz[i] / 1000:.1f}" for i in ticks])
    axes[0].set_ylabel("frequency (kHz)")
    for ax in axes[1:]:
        ax.set_yticklabels([])

    bar = fig.colorbar(image, ax=axes, shrink=0.85, pad=0.02)
    bar.set_label("magnitude (dB)", color=figures.TEXT_SECONDARY, fontsize=9)
    bar.outline.set_visible(False)

    _save(fig, out_dir, "1_spectrograms")


# 2. How often each drum is played

def figure_class_balance(data_root, out_dir):
    """Annotated hits per drum."""
    counts = Counter()
    for path in loading.find_files(data_root, "mix"):
        annotation = loading.annotation_for(path)
        if annotation:
            counts.update(label for _, label in loading.load_annotations(annotation))

    total = sum(counts.values())
    values = [counts[label] for label in LABELS]

    fig, ax = plt.subplots(figsize=(6, 3.4), constrained_layout=True)

    bars = ax.bar(
        [INSTRUMENT_LABELS[label] for label in LABELS],
        values,
        color=[INSTRUMENT_COLORS[label] for label in LABELS],
        width=0.62,
    )

    for bar_patch, value in zip(bars, values):
        ax.text(
            bar_patch.get_x() + bar_patch.get_width() / 2,
            value + total * 0.012,
            f"{value:,}\n{100 * value / total:.1f}%",
            ha="center", va="bottom", fontsize=9.5,
            color=figures.TEXT_PRIMARY, linespacing=1.4,
        )

    ax.set_ylabel("annotated hits")
    ax.set_ylim(0, max(values) * 1.22)
    ax.set_title(f"Hits by instrument  ·  {total:,} total")
    figures.recede_axes(ax)
    figures.horizontal_grid(ax)

    _save(fig, out_dir, "2_class_balance")


# 3. Where the annotations sit

def figure_annotated_wave(data_root, out_dir, seconds=2.5):
    """A waveform with every annotated hit marked."""
    path = loading.find_files(data_root, "mix")[0]
    annotation = loading.annotation_for(path)
    hits = loading.load_annotations(annotation)
    samples, sr = loading.load_audio(path)

    n = int(seconds * sr)
    samples = samples[:n]
    times = np.arange(len(samples)) / sr
    visible = [(t, label) for t, label in hits if t <= seconds]

    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)

    ax.plot(times, samples, color="#c3c9d1", linewidth=0.6, zorder=1)

    seen = set()
    for time, label in visible:
        ax.axvline(
            time, color=INSTRUMENT_COLORS[label], linewidth=1.6, alpha=0.9,
            zorder=2, label=INSTRUMENT_LABELS[label] if label not in seen else None,
        )
        seen.add(label)

    # Mark one simultaneous pair so the reader knows what to look for.
    pairs = [
        (a[0], b[0])
        for a, b in zip(visible, visible[1:])
        if b[0] - a[0] <= features.SIMULTANEITY_MS / 1000
    ]
    if pairs:
        first, second = pairs[0]
        middle = (first + second) / 2
        ax.annotate(
            "struck together",
            xy=(middle, 0.82), xytext=(middle + seconds * 0.07, 0.95),
            fontsize=9, color=figures.TEXT_PRIMARY,
            arrowprops=dict(arrowstyle="-", color=figures.TEXT_SECONDARY,
                            linewidth=0.9),
        )

    ax.set_xlim(0, seconds)
    ax.set_ylim(-1.05, 1.15)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("amplitude")
    ax.set_title(f"Annotated hits  ·  {path.stem}")
    ax.legend(loc="lower right", ncols=3)
    figures.recede_axes(ax)

    _save(fig, out_dir, "3_annotated_wave")


# 4. How often drums are struck together

def figure_simultaneity(data_root, out_dir):
    """Distribution of per-loop simultaneity rates."""
    rates = []
    for path in loading.find_files(data_root, "mix"):
        annotation = loading.annotation_for(path)
        if annotation:
            hits = loading.load_annotations(annotation)
            if hits:
                rates.append(100 * features.simultaneity_rate(hits))

    mean = float(np.mean(rates))

    fig, ax = plt.subplots(figsize=(7, 3.4), constrained_layout=True)

    counts, _, _ = ax.hist(
        rates, bins=20, range=(0, 100), color=figures.NEUTRAL,
        edgecolor=figures.SURFACE, linewidth=1.2,
    )

    ax.set_ylim(0, counts.max() * 1.22)

    ax.axvline(mean, color=figures.TEXT_PRIMARY, linewidth=1.4,
               linestyle="--", zorder=3)
    ax.text(
        mean - 2, counts.max() * 1.14, f"mean {mean:.1f}%",
        fontsize=9.5, color=figures.TEXT_PRIMARY, ha="right",
    )

    ax.set_xlabel("hits sharing their moment with another drum (%)")
    ax.set_ylabel("loops")
    ax.set_title(f"Simultaneity across {len(rates)} loops")
    figures.recede_axes(ax)
    figures.horizontal_grid(ax)

    _save(fig, out_dir, "4_simultaneity")


# 5. How the recordings are distributed

def figure_sources(data_root, out_dir):
    """Loops per recording source."""
    counts = Counter(
        splits.source_id(path) for path in loading.find_files(data_root, "mix")
    )
    counts.pop(None, None)

    names = [name for name, _ in counts.most_common()]
    values = [counts[name] for name in names]

    descriptions = {
        "RealDrum": "acoustic kits",
        "WaveDrum": "sample libraries",
        "TechnoDrum": "synthesizers",
    }

    fig, ax = plt.subplots(figsize=(7, 2.8), constrained_layout=True)

    bars = ax.barh(
        [f"{name}\n{descriptions.get(name, '')}" for name in names],
        values, color=figures.NEUTRAL, height=0.6,
    )
    ax.invert_yaxis()

    for bar_patch, value in zip(bars, values):
        ax.text(
            value + max(values) * 0.015,
            bar_patch.get_y() + bar_patch.get_height() / 2,
            str(value), va="center", fontsize=9.5,
            color=figures.TEXT_PRIMARY,
        )

    ax.set_xlabel("annotated loops")
    ax.set_xlim(0, max(values) * 1.12)
    ax.set_title(f"Recording sources  ·  {sum(values)} loops")
    figures.recede_axes(ax)
    ax.xaxis.grid(True, color=figures.GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    _save(fig, out_dir, "5_sources")


# 6. Do the features separate the classes?

def figure_separability(data_root, out_dir, per_class=220):
    """Two hand-designed descriptors plotted against each other."""
    from src.onsets import detect_onsets

    points = {label: [] for label in LABELS}

    for path in loading.find_files(data_root, "train"):
        label = loading.file_label(path)
        if label is None or len(points[label]) >= per_class:
            continue

        samples, sr = loading.load_audio(path)
        for onset in detect_onsets(samples, sr):
            if len(points[label]) >= per_class:
                break
            window = features.extract_window(samples, sr, onset)
            row = features.summary_features(window, sr)
            points[label].append((row[0], row[3]))

    fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)

    for label in LABELS:
        if not points[label]:
            continue
        xs, ys = zip(*points[label])
        ax.scatter(
            xs, ys, s=16, alpha=0.55, linewidths=0.5,
            edgecolors=figures.SURFACE,
            color=INSTRUMENT_COLORS[label], label=INSTRUMENT_LABELS[label],
        )

    # Direct labels at each cluster centre, so identity is never colour alone.
    for label in LABELS:
        if not points[label]:
            continue
        xs, ys = zip(*points[label])
        ax.text(
            float(np.median(xs)), float(np.median(ys)),
            INSTRUMENT_LABELS[label],
            fontsize=10, fontweight="semibold", ha="center",
            color=figures.TEXT_PRIMARY,
            bbox=dict(facecolor=figures.SURFACE, edgecolor="none",
                      alpha=0.75, pad=1.5),
        )

    ax.set_xlabel("spectral centroid (Hz)")
    ax.set_ylabel("zero-crossing rate")
    ax.set_title("Two features, three drums")
    ax.legend(loc="upper left", ncols=3)
    figures.recede_axes(ax)
    figures.horizontal_grid(ax)

    _save(fig, out_dir, "6_separability")


# 7. Which drums get mistaken for which

def figure_confusion(data_root, out_dir, results_dir="outputs"):
    """Confusion heatmap: rows are the drum played, columns the model's guess."""
    record = _load_record(results_dir, want_confusion=True)
    if record is None:
        print("  skipped confusion: no single-label run record in outputs/")
        print("    run: python scripts/train.py --held-out-kits")
        return

    matrix = np.array(record["confusion"], dtype=float)
    shares = matrix / matrix.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6.6, 5.2), constrained_layout=True)

    ax.imshow(shares, cmap=figures.SPECTROGRAM_CMAP, vmin=0, vmax=1)

    names = [INSTRUMENT_LABELS[label] for label in LABELS]
    ax.set_xticks(range(len(LABELS)), names)
    ax.set_yticks(range(len(LABELS)), names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actually played")

    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(
                j, i, f"{int(matrix[i, j]):,}\n{100 * shares[i, j]:.0f}%",
                ha="center", va="center", fontsize=11, linespacing=1.5,
                color=figures.text_on(figures.SPECTROGRAM_CMAP(shares[i, j])),
            )

    representation = {"summary": "hand-designed", "spectrogram": "spectrogram"}[
        record["representation"]
    ]
    ax.set_title(f"Where single-label predictions land  ·  {representation} features")
    figures.recede_axes(ax, keep=())
    ax.tick_params(length=0)

    _save(fig, out_dir, "7_confusion")


# 8. How the configurations compare

def figure_results(data_root, out_dir, results_dir="outputs"):
    """Macro F1 across every configuration that has a run record."""
    records = _load_all_records(results_dir)
    if not records:
        print("  skipped results: no run records in outputs/")
        return

    rows = sorted(
        ((r["label"], r["scores"]["macro_f1"]) for r in records),
        key=lambda kv: kv[1],
    )
    labels = [_pretty(label) for label, _ in rows]
    values = [value for _, value in rows]
    best = max(values)

    fig, ax = plt.subplots(
        figsize=(8.4, 0.72 * len(rows) + 1.9), constrained_layout=True
    )

    # One hue for every bar. An earlier version marked the winner in the
    # hi-hat green, which collides with the instrument palette every other
    # figure teaches: green means hi-hat, not "best". The bars are sorted,
    # so the winner is already at the top; weight on its label and value
    # is enough to point at it.
    bars = ax.barh(labels, values, color=figures.NEUTRAL, height=0.62)

    for bar_patch, value, tick in zip(bars, values, ax.get_yticklabels()):
        winner = value >= best
        ax.text(
            value + 0.012, bar_patch.get_y() + bar_patch.get_height() / 2,
            f"{value:.3f}", va="center", fontsize=10.5,
            color=figures.TEXT_PRIMARY,
            fontweight="bold" if winner else "normal",
        )
        if winner:
            tick.set_color(figures.TEXT_PRIMARY)
            tick.set_fontweight("bold")

    ax.set_xlabel("macro F1")
    ax.set_xlim(0, min(1.0, best * 1.18))
    ax.set_title("Configurations compared")
    figures.recede_axes(ax)
    ax.xaxis.grid(True, color=figures.GRID, linewidth=0.8)
    ax.set_axisbelow(True)

    _save(fig, out_dir, "8_results")


def _load_all_records(results_dir):
    paths = sorted(Path(results_dir).glob("*.json"))
    records = []
    for path in paths:
        try:
            records.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return records


def _load_record(results_dir, want_confusion=False):
    """Load a run record, preferring the hand-designed single-label run."""
    records = _load_all_records(results_dir)
    if want_confusion:
        records = [r for r in records if "confusion" in r]
    if not records:
        return None

    records.sort(key=lambda r: 0 if r["representation"] == "summary" else 1)
    return records[0]


def _pretty(label):
    """Turn a record's filename-style label into something readable."""
    words = {
        "summary": "hand-designed",
        "spectrogram": "spectrogram",
        "singlelabel": "single-label",
        "multilabel": "multi-label",
        "synth": "+ synthesis",
        "heldout": "",
    }
    parts = [words.get(p, p) for p in label.split("-")]
    return ", ".join(p for p in parts if p)


def _save(fig, out_dir, name):
    """Write the figure as both .svg (for slides) and .png."""
    for suffix in (".svg", ".png"):
        fig.savefig(Path(out_dir) / f"{name}{suffix}")

    plt.close(fig)
    print(f"  wrote {name}.svg and {name}.png")


FIGURES = {
    "spectrograms": figure_spectrograms,
    "class_balance": figure_class_balance,
    "annotated_wave": figure_annotated_wave,
    "simultaneity": figure_simultaneity,
    "sources": figure_sources,
    "separability": figure_separability,
    "confusion": figure_confusion,
    "results": figure_results,
}


def main(args):
    figures.apply_style()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    chosen = [args.only] if args.only else list(FIGURES)
    print(f"writing {len(chosen)} figure(s) to {out_dir}/")

    for name in chosen:
        if name not in FIGURES:
            print(f"  unknown figure: {name}")
            continue
        FIGURES[name](args.data, out_dir)

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/idmt_smt_drums")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--only", choices=list(FIGURES),
                        help="generate a single figure")
    sys.exit(main(parser.parse_args()))
