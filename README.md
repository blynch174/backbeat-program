# BackBeat — Automatic Drum Transcription

CSE 5717, Big Data Analytics — Fall 2026
Brandon Lynch and Aman Patel

Backbeat listens to a drum recording and writes down what was played:
when each hit occurred and which drum produced it. Sheet music is easy
to find for guitar, bass, keys and vocals, and hard to find for drums —
what exists is often inaccurate or paid. This project builds the
machine learning stage that a drum-charting tool would need.

The scope for this is the three drums that make up the majority of drum grooves: kick, snare
and hi-hat.

## Live Demo

[Backbeat Live Monitor](https://blynch174.github.io/backbeat-program/backbeat-monitor/)

Explore the interactive drum transcription dashboard with synchronized audio playback,
drum hit visualizations, a spectrogram, and model performance metrics.

## How it works

Transcription is split into two stages that fail for different reasons
and are therefore measured separately.

```
audio file
   │
   ├─ onset detection ──────── when was a drum struck?
   │
   ├─ 100 ms window cut at each onset
   │
   ├─ feature extraction ───── A. hand-designed descriptors
   │                           B. mel spectrogram + PCA
   │
   ├─ classification ───────── which drum was it?
   │
   └─ transcription ───────── printed table, or a MIDI drum chart
```

## Repository layout

```
src/
  loading.py      audio and annotation readers, filename conventions
  onsets.py       onset detection and detector diagnostics
  features.py     windowing, both feature representations, table building
  splits.py       kit- and source-aware data splitting
  models.py       classifiers, ensembles, Keras network
  evaluation.py   classification and event-level scoring
  notation.py     tempo estimation, quantisation, drum tab and MIDI
  figures.py      shared plotting style — colour, type, spacing

outputs/          one JSON record per training run, read by make_figures.py

scripts/
  explore_data.py   dataset inventory and annotation statistics
  train.py          model comparison, evaluation, saves the chosen model
  transcribe.py     transcribe a recording; drum tab and MIDI output
  pick_demo.py      rank loops by end-to-end score, for demonstrations
  make_figures.py   generate the report's figures into figures/
  cross_source.py   train on two recording sources, test on the third
  check_loading.py  sanity-check the loaders against one file
```

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset into `data/` — see `data/README.md` — then:

```bash
python scripts/explore_data.py        # what is in the data

# the configurations compared in the report; each writes a record to outputs/
python scripts/train.py --held-out-kits
python scripts/train.py --held-out-kits --representation spectrogram
python scripts/train.py --held-out-kits --multilabel
python scripts/train.py --held-out-kits --multilabel --synthesize 1.0

python scripts/make_figures.py        # figures for the report
python scripts/cross_source.py        # generalisation across sources

# best configuration
python scripts/train.py --held-out-kits --representation spectrogram \
                        --multilabel --synthesize 1.0

python scripts/transcribe.py some.wav --notation --midi out.mid
```

## Dataset

[IDMT-SMT-Drums](https://zenodo.org/records/7544164), from Fraunhofer
IDMT. Three kinds of file, distinguished by a tag in the filename:

| Pattern | Contents | Role |
|---|---|---|
| `*#MIX.wav` | polyphonic drum loop, XML-annotated | evaluation |
| `*#KD#train.wav` | isolated single-instrument exemplar | training |
| `*#KD.wav` | perfectly separated track | source separation work |

Training uses the isolated recordings, where each window holds exactly
one drum and the label comes from the filename. Evaluation uses the
annotated loops, where drums overlap. The gap between the two is the
difference between recognising a drum and transcribing drumming.

Recordings come from three sound sources — `RealDrum` (acoustic kits),
`WaveDrum` (sample libraries) and `TechnoDrum` (synthesizers) — which
supports a harder question: does a model trained on some kinds of drum
recognise kinds it has never heard?

Audio is not committed to this repository. See `data/README.md`.

## Method

**Splitting is by drum kit.** `WaveDrum02_51#KD#train.wav` and
`WaveDrum02_51#MIX.wav` are the same drums recorded two ways, so
splitting file by file would let a model be tested on a kit it had
already learned. Every split groups on the kit identifier instead.

**Preprocessing lives inside the pipeline.** Standardisation and PCA
are fitted within each cross-validation fold, never once on the full
table, so no test data influences the transform.

**Macro F1 is the headline metric.** The classes are unbalanced — over
half of all annotated hits are hi-hats — so plain accuracy rewards a
model that neglects the rarer drums.

**Event-level scores are reported at three tolerances**: 50 ms, which
is the convention in onset-detection research and keeps results
comparable with published work, plus 25 ms and 10 ms to show how
precisely hits are actually placed.

## Results

Best configuration: **0.907 macro F1** on held-out drum kits — soft
voting over random forest, MLP and SVC, on PCA-reduced mel
spectrograms, with multi-label targets and synthesized mixtures in
training. Both drums recovered in 97% of simultaneous windows.

| configuration | hand-designed | spectrogram + PCA |
|---|---|---|
| single-label | 0.674 | 0.641 |
| multi-label, isolated training only | 0.707 | — |
| multi-label + synthesized mixtures | 0.866 | **0.907** |

`docs/EXPERIMENTS.md` records what was tried, what worked, and what did
not. `docs/PROVENANCE.md` maps which parts of the code come from course
assignments and which were written for this project.

## Live monitor

**[View the live demo](https://blynch174.github.io/backbeat-program/backbeat-monitor/)**

`backbeat-monitor/` is a standalone dashboard that plays a drum recording
back while showing what the model predicted for it: a scrolling waveform and
spectrogram, per-drum detection channels, a drum kit that lights up on each
predicted hit, a click-to-seek timeline, and a CSV export of the
transcription.

Inference runs before playback rather than live. An exporter script runs the
trained model over the recording and writes the predictions to a data file,
and the page synchronises them against the browser's audio clock. Nothing is
retrained and no web server is needed.

```bash
cp your_recording.wav backbeat-monitor/recording.wav

python backbeat-monitor/export_monitor.py \
  --audio backbeat-monitor/recording.wav \
  --model models/backbeat.joblib

open backbeat-monitor/index.html
```

The evaluation figures shown on the page are the held-out scores from the
best configuration. They describe the model, not the recording being played.
`backbeat-monitor/README.md` has the full description and limitations.

## Models

Following the ensemble methods in Géron, *Hands-On Machine Learning*
(ch. 7) and the Keras workflow in Chollet, *Deep Learning with Python*
(ch. 2):

1. Random forest, MLP and support vector classifier, individually
2. Hard voting — majority of the three
3. Soft voting — mean of the three probability estimates
4. Stacking — a random forest blends the three
5. A Keras dense network on the same PCA-reduced inputs

Each runs over both feature representations, and under both
single-label and multi-label targets.

## Simultaneous hits

Drummers routinely strike two drums at once; in this dataset more than
half of all annotated hits share their moment with another. That breaks
two assumptions:

- A 100 ms window cut at a kick also contains the hi-hat struck with it.
- Onset detection resolves the pair as one event, because the analysis
  frame is wider than the gap between them.

Two responses are implemented and compared. The **single-label** model
predicts one drum per onset and simply cannot represent a pair. The
**multi-label** model predicts each drum independently, so a kick and
hi-hat together is `[1, 0, 1]`, and `evaluation.cooccurrence_breakdown`
reports how often both are recovered.

## Limitations and future work

- **Three instruments.** Toms, cymbals and ride are not modelled. Real
  charts need them.
- **One dataset.** [MDB Drums](https://github.com/CarlSouthall/MDBDrums)
  — 23 real musical performances with 7,994 annotated onsets — is the
  natural next test set, and would show whether this transfers from
  isolated drum loops to drums inside full mixes. It is scoped out of
  the semester, not out of the project.
- **Drums only.** Transcribing a full song needs source separation
  first; [Demucs](https://github.com/facebookresearch/demucs) is the
  standard route.
- **Notation is rhythm only.** `--notation` estimates tempo, snaps hits
  to a sixteenth-note grid and prints readable drum tab, but assumes 4/4
  and a steady tempo. Dynamics, ties and tempo changes are not handled.
- **No playing technique.** Ghost notes, flams and open versus closed
  hi-hat are all collapsed into their parent instrument.

## AI assistance
- Audio processing with Python librosa, out-of-scope of the class

## References

- Géron, A. *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*.
- Chollet, F. *Deep Learning with Python*.
- Dittmar, C. and Gärtner, D. "Real-time transcription and separation of
  drum recordings based on NMF decomposition." DAFx, 2014. (IDMT-SMT-Drums)
- Southall, C., Wu, C.-W., Lerch, A. and Hockman, J. "MDB Drums: An
  annotated subset of MedleyDB for automatic drum transcription." ISMIR
  late-breaking demo, 2017.
- McFee, B. et al. "librosa: Audio and music signal analysis in Python."
  SciPy, 2015.

