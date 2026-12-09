# Running Backbeat — every command in one place

Everything you can do with this project, in the order you would do it.
Each section says what the command prints and roughly how long it takes,
so nothing surprises you in front of an audience.

Times are from a laptop-class machine on the full IDMT-SMT-Drums set.

---

## 0. Setup, once

```bash
cd cse5717-drums
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The data is not in the repo — it is 400 MB and the licence does not allow
redistribution. Download IDMT-SMT-Drums V2 from Zenodo, unzip it, and put
it so the layout is:

```
data/idmt_smt_drums/audio/            560 WAV files
data/idmt_smt_drums/annotation_xml/   560 XML files
```

Check it landed correctly:

```bash
python scripts/check_loading.py
```

Prints one loop's first few hits with their times and drums. If this
works, every other command will.

**If anything says `ModuleNotFoundError`, you forgot `source .venv/bin/activate`.**
That is the cause nine times out of ten.

---

## 1. Look at the data

```bash
python scripts/explore_data.py
```

*About 40 seconds.* Prints the dataset census: how many kits, how many
loops, how many hits of each drum, how many hits land close enough
together to count as simultaneous. These are the numbers quoted in the
report's data section.

Add `--limit 10` to scan only the first ten loops if you just want it to
finish fast.

---

## 2. Train a model

The one command that matters:

```bash
python scripts/train.py --held-out-kits
```

*About 90 seconds.* This is the baseline — hand-designed features, one
drum per window, whole kits reserved for testing.

It prints, in order:

1. how many kits were held out, and the train/test split
2. a cross-validation table comparing every model (random forest, MLP,
   SVC, hard voting, soft voting, stacking) by macro F1
3. the winner, refit on everything
4. held-out scores, per drum and overall
5. the confusion matrix
6. event-level scores at 50 / 25 / 10 ms tolerance

It also writes two files: the fitted model to `models/backbeat.joblib`,
and a JSON record of the run to `outputs/`. The figures read that record,
so **train before making figures**.

### The five configurations in the report

Run all five and you have every number in the results table:

```bash
python scripts/train.py --held-out-kits
python scripts/train.py --representation spectrogram --held-out-kits
python scripts/train.py --multilabel --held-out-kits
python scripts/train.py --multilabel --synthesize 1.0 --held-out-kits
python scripts/train.py --representation spectrogram --multilabel --synthesize 1.0 --held-out-kits
```

*About 12 minutes for all five.* Expected macro F1, in order:
**0.674, 0.641, 0.707, 0.866, 0.907.**

The last one is the model to demo.

### Other flags worth knowing

| flag | what it does |
|---|---|
| `--quick 20` | use only 20 training files — finishes in seconds, for checking a change didn't break anything |
| `--keras` | also train the Keras network from HW4 (adds ~2 min) |
| `--manual-stacking` | also build the blender by hand, the HW3 way (single-label only) |
| `--exclude-simultaneous` | drop overlapping hits from the test set — shows how much of the error is overlap |
| `--folds 3` | fewer cross-validation folds, faster |
| `--label NAME` | name this run's record, if you want to keep two versions side by side |

---

## 3. Transcribe a recording

This is the demo. Point it at a WAV and it prints what it heard.

```bash
python scripts/transcribe.py "data/idmt_smt_drums/audio/WaveDrum02_43#MIX.wav"
```

*About 3 seconds.* Prints every hit it found with a timestamp and a drum
name. Quote the path — the filenames contain `#`, which the shell will
otherwise treat as the start of a comment and silently truncate.

### Score it against the truth

```bash
python scripts/transcribe.py "data/idmt_smt_drums/audio/WaveDrum02_43#MIX.wav" \
  --compare "data/idmt_smt_drums/annotation_xml/WaveDrum02_43#MIX.xml"
```

Adds precision, recall and F1 at each tolerance, and lists which hits were
missed and which were invented. This is the one to run live — it shows the
model being graded rather than just asserting a number.

### Turn it into something playable

```bash
python scripts/transcribe.py "data/idmt_smt_drums/audio/WaveDrum02_43#MIX.wav" \
  --notation --midi demo.mid
```

`--notation` estimates the tempo, snaps the hits to a sixteenth-note grid,
and prints ASCII drum tab with a count line above it — readable enough to
play from. `--midi` writes a quantised MIDI file that opens in MuseScore
as a drum chart.

If the estimated tempo is wrong (it occasionally picks half or double),
override it:

```bash
--tempo 120           # force the tempo
--subdivision 2       # eighths instead of sixteenths
```

`--grid` prints a coarse time grid alongside, useful for showing that the
quantisation is doing something rather than nothing.

### Use a specific model

`transcribe.py` loads `models/backbeat.joblib`, which is whatever you
trained last. If you want the 0.907 model for the demo, train that
configuration last, or point at a saved copy:

```bash
--model models/backbeat.joblib
```

---

## 4. Pick which loop to demo

Don't choose by ear. Score the held-out loops and pick on evidence:

```bash
python scripts/pick_demo.py --top 10
```

*About 2 minutes.* Runs the full pipeline over every held-out loop and
ranks them by event-level F1. Prints the top ten with their scores, so you
can pick one that is good but not suspiciously perfect.

`--limit 20` to score fewer loops, `--all-kits` to include kits the model
trained on (don't demo one of those).

### The pick, and why

Ranked against the 0.907 model, the top of the list came out:

| loop | event F1 | tempo | grid fit | bars |
|---|---|---|---|---|
| `WaveDrum02_22#MIX` | 0.761 | 99.4 | 19.6 ms | 5 |
| `RealDrum01_06#MIX` | 0.742 | 60.1 | 18.8 ms | 5 |
| **`WaveDrum02_43#MIX`** | **0.735** | **120.2** | **6.8 ms** | **6** |
| `WaveDrum02_41#MIX` | 0.735 | 101.3 | 33.2 ms | 6 |

`WaveDrum02_43` is the one to play. It is not the highest F1, but the
grid fit is three times better than anything near it — 6.8 ms mean error
against a sixteenth-note grid, where the others sit at 18–33 ms. For the
blind-performance demo that is the number that matters: it decides
whether the printed tab is playable, not whether the score looks good.
120 BPM is also comfortable to play, which 60 and 99 are not.

Worth knowing before you present it: on this loop the model gets kick and
snare nearly perfect and hi-hat badly (F1 around 0.34), which drags the
event score down. That is a fair thing to say out loud — the hi-hats are
the quiet ghost notes, and missing them is exactly the failure mode the
report describes.

For the error-analysis section, the worst held-out loops were
`TechnoDrum01_02#MIX` (0.491), `RealDrum01_07#MIX` (0.498) and
`WaveDrum02_46#MIX` (0.546).

---

## 5. Make the figures

```bash
python scripts/make_figures.py
```

*About 3 minutes.* Writes eight figures to `figures/`, each as both
`.svg` and `.png`:

| file | what it shows |
|---|---|
| `1_spectrograms` | average spectrogram per drum — why this is separable at all |
| `2_class_balance` | how many hits of each drum |
| `3_annotated_wave` | a waveform with the annotation marks on it |
| `4_simultaneity` | how close together hits land — the overlap problem, measured |
| `5_sources` | the three kit families in the dataset |
| `6_separability` | the feature space, two dimensions of it |
| `7_confusion` | where single-label predictions land |
| `8_results` | macro F1 across all five configurations |

Figures 7 and 8 read the JSON records in `outputs/`, so train first. If
you haven't, they skip themselves and say so rather than failing.

`--only confusion` regenerates one figure instead of all eight.

### Light and dark

```bash
python scripts/make_figures.py                      # light — for the report
BACKBEAT_THEME=dark python scripts/make_figures.py  # dark — for the slides
```

The dark theme uses the Console deck palette, and its background is the
same `#0E1116` as the slide, so a figure dropped on a slide has no white
box around it. **Run both and keep both** — light text on a white report
page is invisible, which is exactly the trap if you only generate one.
They overwrite each other in `figures/`, so copy one set somewhere else
before generating the other:

```bash
python scripts/make_figures.py && cp -r figures figures-light
BACKBEAT_THEME=dark python scripts/make_figures.py && cp -r figures figures-dark
```

Use the `.svg` files on slides. PowerPoint: Insert → Pictures, then
right-click → Convert to Shape if you want to recolour pieces by hand.

### Captions

Figures no longer carry a caption inside the image. The wording lives in
`docs/FIGURE_NOTES.md` — one or two lines per figure, ready to paste into
the report body or a slide text box, and editable without regenerating
anything.

`BACKBEAT_TRANSPARENT=1` saves with no background at all, for sitting a
figure on a coloured panel rather than the slide itself.

---

## 6. Cross-source generalisation

```bash
python scripts/cross_source.py
```

*About 6 minutes.* Trains three times, each time leaving out one of the
three kit families (RealDrum, WaveDrum, TechnoDrum) and testing only on
the one left out. Prints training kits, test loops and macro F1 for each
direction.

Expect roughly **RealDrum 0.698, WaveDrum 0.888, TechnoDrum 0.650** — the
smallest training set scores highest, which is the point of the
experiment. Takes `--multilabel --synthesize 1.0` to run it on the good
configuration instead of the baseline.

---

## The demo, start to finish

If you are running this live, this is the sequence:

```bash
source .venv/bin/activate

# 1. the model exists and is the good one
python scripts/train.py --representation spectrogram --multilabel \
  --synthesize 1.0 --held-out-kits

# 2. show it transcribing something it has never heard
python scripts/transcribe.py "data/idmt_smt_drums/audio/WaveDrum02_43#MIX.wav" \
  --compare "data/idmt_smt_drums/annotation_xml/WaveDrum02_43#MIX.xml"

# 3. show that the output is playable, not just scored
python scripts/transcribe.py "data/idmt_smt_drums/audio/WaveDrum02_43#MIX.wav" \
  --notation --midi demo.mid
```

**Do step 1 before the presentation, not during it.** Ninety seconds of
silence is a long time in front of a room, and the training output scrolls
past too fast to read anyway. Train it, confirm `models/backbeat.joblib`
exists, and demo steps 2 and 3 only.

Have the audio files ready to play: the original loop, and your own
recording of the transcription. Playing them back to back is the demo —
the terminal output is the evidence behind it.

---

## When something breaks

| symptom | cause |
|---|---|
| `ModuleNotFoundError` | venv not activated |
| `No such file or directory` on a path with `#` | shell ate the `#` — quote the path |
| figures 7 and 8 skipped | no run records; train first |
| `--synthesize requires --multilabel` | synthesis makes multi-drum windows, which single-label can't represent |
| tempo is half or double what it should be | pass `--tempo` explicitly |
| transcription is worse than the report says | `models/backbeat.joblib` is from whichever configuration you trained last |
