"""Find a drum loop worth demonstrating.

Runs the complete pipeline — detection, classification, notation — over
candidate loops and ranks them, so a demonstration can be built on a
recording the system actually handles well rather than on whichever file
sorts first.

Scores here are end to end and therefore lower than the figures reported
for classification alone, because onset detection is inside the loop and
recovers about two thirds of annotated hits.

    python scripts/pick_demo.py                 held-out kits only
    python scripts/pick_demo.py --all-kits      every loop
    python scripts/pick_demo.py --top 5

Loops the model never trained on are the only honest choice for a
demonstration, so those are the default.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import joblib

from src import evaluation, loading, notation, splits
from transcribe import transcribe


def evaluate_loop(path, bundle, tolerance_ms=50):
    """Transcribe one loop and score it against its annotation."""
    annotation = loading.annotation_for(path)
    if annotation is None:
        return None

    actual = loading.load_annotations(annotation)
    if not actual:
        return None

    events = transcribe(path, bundle)
    if not events:
        return None

    scores = evaluation.score_events(events, actual, tolerance_ms)
    samples, sample_rate = loading.load_audio(path)
    engraved = notation.notate(events, samples, sample_rate)

    return {
        "path": path,
        "kit": splits.kit_id(path),
        "source": splits.source_id(path),
        "hits": len(actual),
        "detected": len(events),
        "macro_f1": scores["macro_f1"],
        "tempo": engraved["tempo_bpm"],
        "grid_ms": engraved["error"]["mean_ms"],
        "bars": _bar_count(engraved["quantized"]),
    }


def _bar_count(quantized, positions_per_bar=16):
    if not quantized:
        return 0
    return max(position for position, _ in quantized) // positions_per_bar + 1


def main(args):
    bundle = joblib.load(args.model)
    print(f"model: {bundle['name']} ({bundle['representation']} features)")

    mix_files = loading.find_files(args.data, "mix")

    if not args.all_kits:
        kits = sorted({splits.kit_id(p) for p in mix_files})
        held = splits.held_out_kits(kits)
        mix_files = [p for p in mix_files if splits.kit_id(p) in held]
        print(f"considering {len(mix_files)} loops from {len(held)} held-out kits")
    else:
        print(f"considering all {len(mix_files)} loops")

    if args.limit:
        mix_files = mix_files[: args.limit]

    print("scoring ...")
    results = []
    for path in mix_files:
        result = evaluate_loop(path, bundle)
        if result is not None:
            results.append(result)

    results.sort(key=lambda r: -r["macro_f1"])

    print()
    print("=" * 86)
    print("BEST CANDIDATES")
    print("=" * 86)
    print(f"{'loop':<26}{'source':<12}{'hits':>6}{'F1':>8}"
          f"{'tempo':>8}{'grid':>8}{'bars':>6}")
    print("-" * 86)

    for result in results[: args.top]:
        print(
            f"{result['path'].stem:<26}{result['source']:<12}"
            f"{result['hits']:>6}{result['macro_f1']:>8.3f}"
            f"{result['tempo']:>8.1f}{result['grid_ms']:>7.1f}ms"
            f"{result['bars']:>6}"
        )

    print()
    print("Pick from these, preferring a loop that is")
    print("  - mid-length (4-8 bars is enough to show the groove)")
    print("  - low grid error (under ~15 ms notates cleanly)")
    print("  - not the single highest score, which is likely the")
    print("    simplest pattern and proves the least")

    if results:
        print()
        print("=" * 86)
        print("WORST CANDIDATES — useful for the error analysis section")
        print("=" * 86)
        for result in results[-3:]:
            print(
                f"{result['path'].stem:<26}{result['source']:<12}"
                f"{result['hits']:>6}{result['macro_f1']:>8.3f}"
                f"{result['tempo']:>8.1f}{result['grid_ms']:>7.1f}ms"
                f"{result['bars']:>6}"
            )

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/idmt_smt_drums")
    parser.add_argument("--model", default="models/backbeat.joblib")
    parser.add_argument("--all-kits", action="store_true",
                        help="include kits the model trained on")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0,
                        help="score only the first N loops")
    sys.exit(main(parser.parse_args()))
