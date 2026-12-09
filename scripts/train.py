"""Train the drum classifier and compare the candidate models.

Training rows come from the isolated single-instrument recordings,
where every window contains exactly one drum and the label is given by
the filename. Evaluation rows come from the annotated polyphonic loops,
which are harder because drums overlap there.

    python scripts/train.py
    python scripts/train.py --representation spectrogram
    python scripts/train.py --multilabel
    python scripts/train.py --quick            (small subset, for a fast check)

The chosen model is written to models/backbeat.joblib for use by
scripts/transcribe.py, and a record of the run to outputs/, which
scripts/make_figures.py turns into the report's result figures.

COURSEWORK: the overall shape of this script — build a table, compare
several models by cross-validation, fit the winner, evaluate on held-out
data — follows the end-to-end project in Geron chapter 2, which is the
workflow used in HW1.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import joblib
import numpy as np

from src import evaluation, features, loading, models, splits


def main(args):
    data_root = Path(args.data)
    started = time.time()

    train_files = loading.find_files(data_root, "train")
    mix_files = loading.find_files(data_root, "mix")

    if args.quick:
        train_files = train_files[: args.quick]
        mix_files = mix_files[: max(4, args.quick // 8)]

    if args.held_out_kits:
        # A kit's isolated recordings and its mix loop are the same drums,
        # so whole kits are reserved for the test side.
        kits = sorted({splits.kit_id(p) for p in mix_files})
        held = splits.held_out_kits(kits)
        train_files = [p for p in train_files if splits.kit_id(p) not in held]
        mix_files = [p for p in mix_files if splits.kit_id(p) in held]
        print(f"holding out {len(held)} of {len(kits)} kits for testing")

    print(f"training files {len(train_files)}   evaluation loops {len(mix_files)}")
    print(f"representation {args.representation}   "
          f"targets {'multi-label' if args.multilabel else 'single-label'}")
    print()

    print("building training table from isolated recordings ...")
    if args.synthesize > 0:
        print(f"  adding synthesized mixtures at ratio {args.synthesize}")
    X_train, y_train, groups_train = features.build_training_set(
        train_files,
        representation=args.representation,
        multilabel=args.multilabel,
        synthesize=args.synthesize,
    )
    print(f"  {X_train.shape[0]} rows x {X_train.shape[1]} features")
    print(f"  {len(np.unique(groups_train))} distinct kits")
    if args.multilabel:
        per_drum = {
            label: int(y_train[:, i].sum())
            for i, label in enumerate(loading.LABELS)
        }
        mixed = int((y_train.sum(axis=1) > 1).sum())
        print(f"  label counts {per_drum}")
        print(f"  rows with more than one drum {mixed} "
              f"({100 * mixed / len(y_train):.1f}%)")
    else:
        counts = {label: int((y_train == label).sum()) for label in loading.LABELS}
        print(f"  class counts {counts}")
    print()

    print("building evaluation table from annotated loops ...")
    X_test, y_test, groups_test = features.build_evaluation_set(
        mix_files,
        representation=args.representation,
        multilabel=args.multilabel,
        exclude_simultaneous=args.exclude_simultaneous,
    )
    print(f"  {X_test.shape[0]} rows")
    print()

    use_pca = args.representation == "spectrogram"

    print("=" * 62)
    print("CROSS-VALIDATED MODEL COMPARISON (on training material)")
    print("=" * 62)
    print(f"{'model':<16}{'macro F1':>12}{'std':>10}")

    y_train_cv = y_train

    results = models.compare_models(
        X_train, y_train_cv, groups_train,
        use_pca=use_pca, multilabel=args.multilabel, n_folds=args.folds,
    )
    for name, (mean, std) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        print(f"{name:<16}{mean:>12.3f}{std:>10.3f}")

    best_name = max(results, key=lambda k: results[k][0])
    print(f"\nbest by cross-validation: {best_name}")
    print()

    print("=" * 62)
    print("HELD-OUT EVALUATION (annotated polyphonic loops)")
    print("=" * 62)

    best = models.all_models(use_pca, args.multilabel)[best_name]
    best.fit(X_train, y_train_cv)
    predictions = best.predict(X_test)

    scores = evaluation.score_classification(
        y_test, predictions, multilabel=args.multilabel
    )
    print(evaluation.format_scores(scores))
    print()

    if args.multilabel:
        breakdown = evaluation.cooccurrence_breakdown(y_test, predictions)
        print("simultaneous-hit windows")
        for key, value in breakdown.items():
            print(f"  {key:<20}{value:>6}")
    else:
        print("confusion matrix (rows true, columns predicted)")
        print(evaluation.format_confusion(
            evaluation.confusion(y_test, predictions)
        ))

    record = {
        "label": args.label or _default_label(args),
        "representation": args.representation,
        "multilabel": args.multilabel,
        "held_out_kits": args.held_out_kits,
        "synthesize": args.synthesize,
        "best_model": best_name,
        "cv": {name: list(value) for name, value in results.items()},
        "scores": _plain(scores),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "n_features": int(X_train.shape[1]),
    }

    if args.multilabel:
        record["cooccurrence"] = evaluation.cooccurrence_breakdown(y_test, predictions)
    else:
        record["confusion"] = evaluation.confusion(y_test, predictions).tolist()

    if args.manual_stacking and not args.multilabel:
        print()
        print("=" * 62)
        print("MANUAL STACKING (the by-hand construction from HW3)")
        print("=" * 62)
        manual = _manual_stacking(X_train, y_train_cv, X_test, y_test, use_pca)
        print(evaluation.format_scores(manual))
        record["manual_stacking"] = _plain(manual)

    if args.keras:
        print()
        print("=" * 62)
        print("KERAS NETWORK")
        print("=" * 62)
        network, scaler, pca = models.fit_keras(
            X_train, y_train_cv, multilabel=args.multilabel, epochs=args.epochs
        )
        keras_pred = models.predict_keras(
            network, scaler, pca, X_test, multilabel=args.multilabel
        )
        keras_scores = evaluation.score_classification(
            y_test, keras_pred, multilabel=args.multilabel
        )
        print(evaluation.format_scores(keras_scores))
        record["keras"] = _plain(keras_scores)

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best,
            "representation": args.representation,
            "multilabel": args.multilabel,
            "labels": loading.LABELS,
            "name": best_name,
        },
        args.out,
    )

    results_dir = Path(args.results)
    results_dir.mkdir(parents=True, exist_ok=True)
    results_path = results_dir / f"{record['label']}.json"
    results_path.write_text(json.dumps(record, indent=2))

    print()
    print(f"saved {best_name} to {args.out}")
    print(f"saved run record to {results_path}")
    print(f"elapsed {time.time() - started:.0f}s")
    return 0


def _default_label(args):
    """A short name for this configuration, used as the record's filename."""
    parts = [args.representation]
    parts.append("multilabel" if args.multilabel else "singlelabel")
    if args.synthesize > 0:
        parts.append("synth")
    if args.held_out_kits:
        parts.append("heldout")
    return "-".join(parts)


def _plain(scores):
    """Make a score dict JSON-serialisable."""
    out = {}
    for key, value in scores.items():
        out[key] = float(value) if not isinstance(value, dict) else {
            k: float(v) for k, v in value.items()
        }
    return out


def _manual_stacking(X_train, y_train, X_test, y_test, use_pca):
    """Build blender inputs by hand, then fit the blender. COURSEWORK (HW3)."""
    from sklearn.ensemble import RandomForestClassifier

    blender_train = models.manual_stacking_features(X_train, y_train)

    fitted = []
    for _, estimator in models.base_estimators():
        pipeline = models.build_pipeline(estimator, use_pca=use_pca)
        pipeline.fit(X_train, y_train)
        fitted.append(pipeline)

    blender_test = np.hstack([p.predict_proba(X_test) for p in fitted])

    blender = RandomForestClassifier(
        n_estimators=200, random_state=models.RANDOM_STATE, n_jobs=-1
    )
    blender.fit(blender_train, y_train)

    return evaluation.score_classification(y_test, blender.predict(blender_test))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/idmt_smt_drums")
    parser.add_argument("--representation", choices=["summary", "spectrogram"],
                        default="summary")
    parser.add_argument("--multilabel", action="store_true")
    parser.add_argument("--held-out-kits", action="store_true",
                        help="reserve whole drum kits for evaluation, so "
                             "no tested kit was seen in training")
    parser.add_argument("--synthesize", type=float, default=0.0,
                        help="add this many synthetic mixtures per real "
                             "window; requires --multilabel")
    parser.add_argument("--exclude-simultaneous", action="store_true",
                        help="drop overlapping hits from the evaluation set")
    parser.add_argument("--keras", action="store_true",
                        help="also train the Keras network")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--quick", type=int, default=0,
                        help="use only the first N training files")
    parser.add_argument("--manual-stacking", action="store_true",
                        help="also run the by-hand blender construction "
                             "from HW3 (single-label only)")
    parser.add_argument("--label", default="",
                        help="name for this run's record in outputs/")
    parser.add_argument("--results", default="outputs",
                        help="where to write the run record")
    parser.add_argument("--out", default="models/backbeat.joblib")
    sys.exit(main(parser.parse_args()))
