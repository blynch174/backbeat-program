"""Train on two recording sources and test on the third.

The dataset spans acoustic kits (RealDrum), commercial sample libraries
(WaveDrum) and drum synthesizers (TechnoDrum). Holding one out entirely
asks a harder question than holding out kits: does a model trained on
some kinds of drum recognise a kind it has never heard?

    python scripts/cross_source.py
    python scripts/cross_source.py --representation spectrogram --multilabel --synthesize 1.0

The sources are badly unbalanced — 70 / 14 / 11 loops — so all three
directions are reported rather than the flattering one, and each is
printed with the number of kits it trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")


from src import evaluation, features, loading, models, splits


def run_one(held_out, train_files, mix_files, args):
    """Train without one source and evaluate on it alone."""
    train_subset = [
        p for p in train_files if splits.source_id(p) != held_out
    ]
    test_subset = [
        p for p in mix_files if splits.source_id(p) == held_out
    ]

    if not train_subset or not test_subset:
        return None

    X_train, y_train, groups_train = features.build_training_set(
        train_subset,
        representation=args.representation,
        multilabel=args.multilabel,
        synthesize=args.synthesize,
    )
    X_test, y_test, _ = features.build_evaluation_set(
        test_subset,
        representation=args.representation,
        multilabel=args.multilabel,
    )

    use_pca = args.representation == "spectrogram"
    model = models.all_models(use_pca, args.multilabel)[args.model]
    model.fit(X_train, y_train)

    scores = evaluation.score_classification(
        y_test, model.predict(X_test), multilabel=args.multilabel
    )

    return {
        "held_out": held_out,
        "train_loops": len({splits.kit_id(p) for p in train_subset}),
        "test_loops": len(test_subset),
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "macro_f1": float(scores["macro_f1"]),
        "per_drum": {
            label: {k: float(v) for k, v in scores[label].items()}
            for label in loading.LABELS
            if label in scores
        },
    }


def main(args):
    started = time.time()
    data_root = Path(args.data)

    train_files = loading.find_files(data_root, "train")
    mix_files = loading.find_files(data_root, "mix")

    print(f"model {args.model}   representation {args.representation}   "
          f"targets {'multi-label' if args.multilabel else 'single-label'}")
    if args.synthesize > 0:
        print(f"synthesized mixtures at ratio {args.synthesize}")
    print()

    rows = []
    for source in splits.SOURCES:
        print(f"holding out {source} ...")
        result = run_one(source, train_files, mix_files, args)
        if result is None:
            print(f"  skipped — no {source} material in this release")
            continue
        rows.append(result)
        print(f"  trained on {result['train_loops']} kits "
              f"({result['train_rows']} rows), tested on "
              f"{result['test_loops']} loops ({result['test_rows']} rows)")

    if not rows:
        print("nothing to report")
        return 1

    print()
    print("=" * 70)
    print("CROSS-SOURCE GENERALISATION")
    print("=" * 70)
    print(f"{'held out':<14}{'train kits':>12}{'test loops':>12}{'macro F1':>12}")
    print("-" * 70)
    for row in rows:
        print(f"{row['held_out']:<14}{row['train_loops']:>12}"
              f"{row['test_loops']:>12}{row['macro_f1']:>12.3f}")

    print()
    print("Read these beside the training size, which varies by a factor of")
    print("three across the three directions. A score here reflects both how")
    print("much material was available and how hard the held-out source is")
    print("to classify in the first place — the two cannot be separated with")
    print("a split this unbalanced.")

    out_dir = Path(args.results)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cross-source.json"
    path.write_text(json.dumps({"model": args.model, "runs": rows}, indent=2))

    print()
    print(f"saved {path}")
    print(f"elapsed {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/idmt_smt_drums")
    parser.add_argument("--representation", choices=["summary", "spectrogram"],
                        default="summary")
    parser.add_argument("--multilabel", action="store_true")
    parser.add_argument("--synthesize", type=float, default=0.0)
    parser.add_argument("--model", default="soft voting",
                        help="which model from src.models.all_models to use")
    parser.add_argument("--results", default="outputs")
    sys.exit(main(parser.parse_args()))
