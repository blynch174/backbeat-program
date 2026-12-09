# Where the code came from

A map of which parts of this project are course material applied to a
new problem, and which were written for it. Every entry marked
**coursework** has a matching `COURSEWORK:` comment in the source, so
`grep -rn COURSEWORK src/ scripts/` lists them all.

The short version: the modelling half is coursework, the audio half is
not. That split is deliberate — the point of the project was to take
methods we had already used and apply them to data they were not taught
on.

---

## From the coursework

| Where | What | Source |
|---|---|---|
| `models.base_estimators` | Random forest / MLP / SVC compared as a trio | HW3 — letter recognition |
| `models.hard_voting` | Majority vote over the three | HW3 |
| `models.soft_voting` | Mean of the three probability estimates | HW3 |
| `models.stacking` | `StackingClassifier` with a random forest blender | HW3 |
| `models.manual_stacking_features` | The same blender built by hand with `cross_val_predict(method="predict_proba")` | HW3 |
| `models.build_pipeline` | `Pipeline` so preprocessing refits inside each fold | HW1 — Géron ch. 2 |
| `models.compare_models` | Rank candidate models by `cross_val_score` | HW1, HW3 |
| `models.PCA_VARIANCE` | PCA retaining 95% of variance | HW4 — Fashion-MNIST |
| `models.keras_network` | `Sequential`, two hidden ReLU layers, softmax + categorical cross-entropy | HW4 — Chollet ch. 2 |
| `models.fit_keras` | Scale → PCA → `to_categorical` → fit | HW4 |
| `evaluation.score_classification` | `classification_report` with `target_names` | HW3 |
| `evaluation.confusion` | `confusion_matrix` over the class list | HW3 |
| `scripts/train.py` | Overall shape: build a table, compare models, fit the winner, evaluate held-out | HW1 — Géron ch. 2 |
| `scripts/make_figures.py` | matplotlib conventions — bar charts, histograms, scatter, heatmap | CSE 2600 |

## Written for this project

| Where | Why there is no coursework equivalent |
|---|---|
| `loading.py` | Reading WAV audio and an XML annotation schema. No assignment used audio. |
| `onsets.py` | Onset detection, threshold tuning, and the detector-only diagnostic. |
| `features.py` | Windowing, spectral descriptors, mel spectrograms, and `synthesize_mixtures` — summing isolated hits into artificial overlaps. |
| `features.group_events` | Collapsing annotations struck together into one event. |
| `notation.py` | Tempo estimation, grid fitting, quantisation, drum tab and MIDI. |
| `evaluation.match_events` | Matching predictions to labels by time within a tolerance. Assignments had fixed rows; here the model can invent or miss an event. |
| `evaluation.score_events` | Per-instrument credit across matched events, at three tolerances. |
| `evaluation.cooccurrence_breakdown` | How often both drums of a simultaneous pair were recovered. |
| `splits.kit_id`, `splits.source_id` | Grouping by drum kit and recording source. The assignments had independent rows, where a plain random split is correct. |

## Adapted rather than copied

A few things started as coursework and changed enough to be worth
naming:

- **Multi-label targets.** The assignments were all single-label, so
  `MultiOutputClassifier` wrapping the ensembles, the sigmoid branch of
  the Keras network, and `multilabel_confusion_matrix` are additions.
  The wrapping order matters and is documented in `models.py`.
- **Group-aware splitting.** `train_test_split` and `cross_val_score`
  come from the coursework; `GroupShuffleSplit` and `GroupKFold` keyed
  on drum kit do not.
- **Macro F1 over accuracy.** The assignments used accuracy on roughly
  balanced classes. Here hi-hats are 53.6% of hits, so accuracy rewards
  a model that ignores the other two drums.

## Libraries

`librosa` handles audio loading, onset detection and mel spectrograms;
it was not used in any assignment. `mido` writes MIDI. Everything that
gets graded as machine learning — pipelines, scaling, PCA, the three
classifiers, voting, stacking, cross-validation, the metrics — is
scikit-learn and Keras, both of which are course material.

## Checking this list

```bash
grep -rn "COURSEWORK" src/ scripts/
```

Every hit should correspond to a row in the first table above. If the
two disagree, the comment in the source is the one to trust — it sits
next to the code it describes.
