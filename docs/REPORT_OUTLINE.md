# Final Report Outline — Backbeat

Structured to match the grading criteria exactly, section for section, so
a grader scoring against the rubric never has to hunt. Point values are
in each heading.

Target length: 12–18 pages with figures. Problem Statement and
Evaluation carry 40 of the 100 points between them — weight the writing
accordingly.

---

## Front matter

- Title: *Backbeat: Automatic Drum Transcription from Polyphonic Drum Recordings*
- Authors, course, date
- Link to the GitHub repository
- Abstract, ~150 words: the problem, the dataset, the headline result
  (0.907 macro F1 on held-out drum kits), and the one-sentence finding
  that training on synthesized mixtures was what made it work.

---

## 1. Problem Statement — 20 pts

> *Rubric: motivation and importance; goal; formulation as a
> well-defined problem; proposed performance measures.*

This is tied for the heaviest section. Four subsections, one per rubric
line.

### 1.1 Motivation

Lead with the concrete case, not a generic appeal to music technology.
The jam club handed out charts for guitar, bass, keys and vocals and
nothing for drums. Drum notation is scarce, frequently wrong, and
usually paywalled. Explain *why* it is scarce — drum parts are
percussive and polyphonic, several instruments sound at once, and
transcription by ear is slow even for experienced players.

Then widen to the three real applications: generating charts for
material that has none, timing feedback for players on acoustic kits
(electronic kits already report their own hits), and extracting drum
patterns in music production.

Name the research area — automatic drum transcription — and establish
it is an established field with a MIREX evaluation task, so the
committee sees you know where this sits.

### 1.2 Goal

State it in one sentence: given an audio recording of drums, produce the
time and instrument identity of every hit, restricted to kick, snare and
hi-hat.

Say explicitly what is out of scope and why: toms, cymbals and ride
(sparse in the dataset — in MDB Drums they are 14.5% of onsets), playing
technique, and tempo/beat-grid quantisation.

### 1.3 Problem formulation

Two connected stages, and say why they are separated:

| stage | question | type |
|---|---|---|
| onset detection | when was a drum struck? | signal processing, not learned |
| classification | which drum was it? | supervised classification |

They are measured separately so a weak detector is never mistaken for a
weak classifier.

Then the formulation choice that becomes the story of the whole project:

- **Single-label** — three mutually exclusive classes, one per window.
- **Multi-label** — three independent binary detectors, so a
  simultaneous kick and hi-hat is representable as `[1, 0, 1]`.

Say up front that the project compares both, and that the comparison is
the central result.

### 1.4 Performance measures

Justify each, do not just name them.

- **Macro F1** as the headline. Give the arithmetic that makes the case:
  hi-hats are 53.6% of annotated hits, so a model that predicts "hi-hat"
  for everything and is never otherwise right scores 53.6% accuracy and
  roughly 0.23 macro F1. Macro F1 weights each drum equally and cannot be
  gamed this way.
- **Per-drum precision and recall**, since the two failure modes matter
  differently for a transcription tool.
- **Event-level F1 at 50 ms, 25 ms and 10 ms.** 50 ms is the convention
  in onset-detection research, which keeps the headline comparable with
  published work; the tighter values show how precisely hits are
  actually placed.
- **Simultaneous-hit recovery rate** — of windows where two or more drums
  were genuinely struck together, how often both were found. Introduced
  because macro F1 alone does not reveal whether a model handles overlap.
- **Why not plain accuracy**, stated outright. Under multi-label targets
  scikit-learn scores accuracy as exact set agreement, which penalises
  two correct instruments out of three as heavily as none.

---

## 2. Data Set Description — 10 pts

> *Rubric: how the data is collected and organised; describe each
> attribute; **visualize the data to gain insight**.*

The visualisation requirement is explicit and currently unmet. See §2.5.

### 2.1 Source and collection

IDMT-SMT-Drums, Fraunhofer IDMT, released on Zenodo under CC BY-NC-ND
4.0. 44.1 kHz, mono, 16-bit WAV. Three recording sources:

| source | what it is | loops |
|---|---|---|
| RealDrum | acoustic kits recorded in a room | 14 |
| WaveDrum | commercial drum sample libraries | 70 |
| TechnoDrum | drum synthesizers | 11 |

Onsets were annotated by hand. Note the imbalance now, because it
constrains the cross-source experiment in §5.

### 2.2 Organisation

Three kinds of file, distinguished by a tag in the filename:

| pattern | contents | count | role here |
|---|---|---|---|
| `*#MIX.wav` | polyphonic drum loop, XML-annotated | 95 | evaluation |
| `*#KD#train.wav` | isolated single-instrument exemplar | 285 | training |
| `*#KD.wav` | perfectly separated track | 180 | unused |

Explain that "train" in the filename denotes an isolated timbre exemplar
supplied so a system can learn a kit's sound — **not** a train/test
partition. The dataset ships no predefined split, so one was constructed
(see §3.6).

Audio and annotation pair by exact basename:
`WaveDrum02_02#MIX.wav` ↔ `WaveDrum02_02#MIX.xml`.

### 2.3 Attributes

Two attribute sets to describe, since the rubric asks for each.

**Audio:** sample rate, bit depth, channel count, duration per file,
total duration.

**Annotation (XML):** one `<event>` per hit, carrying

| field | meaning | used? |
|---|---|---|
| `onsetSec` | attack time in seconds | yes |
| `instrument` | two-letter code — KD, SD, HH | yes |
| `offsetSec` | identical to onset; hits are modelled as instantaneous | no |
| `pitch` | always 0 for percussion | no |

Say which fields were discarded and why. That is an attribute
description, and graders look for it.

### 2.4 Summary statistics

| | |
|---|---|
| annotated loops | 95 |
| annotated hits | 7,927 |
| mean hits per loop | ~83 |
| class balance | hi-hat 53.6%, kick 27.5%, snare 18.9% |
| hits sharing their moment (within 20 ms) | **53.2%** |
| per-loop simultaneity range | 0% – 100% |

Include a short paragraph on the discrepancy between the published
description (104 loops, 608 files) and what the release actually
contains (95 loops, 560 files), verified by MD5 against the Zenodo
record. Report measured counts throughout. This is cheap credibility.

### 2.5 Visualisations — currently missing, build these

The rubric asks for this explicitly and it is the easiest unclaimed
credit in the document.

1. **Class balance bar chart** — kick / snare / hi-hat counts. Makes the
   macro-F1 argument visible in one glance.
2. **Three mel spectrograms side by side**, one per drum. This is the
   single most persuasive figure available: a kick concentrates energy
   in the lowest bands, a hi-hat spreads across the highest. It shows
   the features are separable before any model is mentioned.
3. **Waveform with annotation markers**, 2–3 seconds, lines coloured by
   instrument. Demonstrates the annotations were verified rather than
   trusted, and visibly shows simultaneous hits landing together.
4. **Histogram of per-loop simultaneity rate.** The 0%–100% spread is
   more informative than the 53.2% mean and sets up §6.
5. **Loops per sound source** — small bar chart, supports the §5
   cross-source discussion.

---

## 3. Data Preparation — 10 pts

> *Rubric: missing data; text and categorical attributes; **feature
> scaling**.*

Address all three rubric lines even where the answer is "not
applicable" — say so and say why, rather than leaving a silence a
grader reads as an omission.

### 3.1 From audio to feature table

The pipeline in order: load and resample to a fixed 44.1 kHz so a fixed
window is always the same sample count; locate onsets; cut a 100 ms
window at each; describe each window.

Justify the 100 ms window: long enough to capture attack and early
decay, short enough to avoid the next stroke at ordinary tempos.

### 3.2 Label construction

Two sources of labels, and the reason for each:

- **Training rows** come from isolated recordings, where the instrument
  is given by the filename. Every window holds exactly one drum, so
  labels are exact and uncontaminated.
- **Evaluation rows** come from the XML annotations on the polyphonic
  loops.

### 3.3 Handling simultaneous annotations

A kick and hi-hat struck together are annotated 3–6 ms apart. Taking one
window per annotated hit produced two windows overlapping by 94% with
identical targets — the same musical moment described twice. Annotations
within 20 ms are grouped into a single event, which reduced the
evaluation set from 7,927 rows to 5,952.

Justify the 20 ms threshold: the MDB Drums annotators used 50 ms for the
same purpose, and 20 ms is deliberately stricter so that fast but
genuinely separate strokes are not merged.

### 3.4 Feature scaling — explicitly required by the rubric

`StandardScaler` on every feature. Give the reason concretely: spectral
centroid is measured in thousands of hertz and zero-crossing rate lies
between 0 and 1, so without scaling the centroid dominates any
distance-based model, and SVC in particular.

State that scaling sits **inside** the scikit-learn `Pipeline`, so it is
refitted within each cross-validation fold. Fitting once on the full
table would let test data influence the transform and inflate every
score that follows. This is a leakage-prevention point and worth a
sentence of its own.

### 3.5 Missing data and categorical attributes

Both "not applicable", stated explicitly:

- No missing values — audio is continuous and every annotation carries
  both required fields. Note the files that *were* missing relative to
  the published description, which is a different kind of gap and was
  handled by reporting measured counts.
- No text or categorical input attributes. The only categorical data is
  the target itself, encoded as an index for single-label and as a
  three-element indicator vector for multi-label.

### 3.6 Constructing the split

The dataset ships no split, so one was built, grouped by **drum kit**.

Explain the hazard plainly: `WaveDrum02_51#KD#train.wav` and
`WaveDrum02_51#MIX.wav` are the same drums recorded two ways. Splitting
file by file would test the model on a kit it had already learned.

Two evaluation settings are reported throughout:

- **all kits** — every isolated recording trains, every loop tests. Matches
  the dataset's intended workflow; measures kit-adapted transcription.
- **held-out kits** — 24 of 95 kits reserved entirely for testing. The
  honest generalisation figure.

Note that the two track each other closely (0.860 vs 0.866 for the same
configuration), so the result does not depend on having heard the test
kits.

### 3.7 Synthesized training data

Introduce it here as preparation, analyse it in §7 as an improvement.

Mixtures are built by summing isolated windows drawn from the same kit,
with random per-component gain in [0.6, 1.0] and peak limiting. State
the reason for limiting: without it the summed rows are louder than
anything in the real material and the energy features alone would reveal
which rows are synthetic.

Note that IDMT ships 180 perfectly separated tracks specifically so that
mixtures can be rebuilt this way — the technique is what the dataset was
designed to support, not an improvisation.

---

## 4. Model and Technique Selection — 10 pts

> *Rubric: reason or motivation for the selection; compare different
> models.*

### 4.1 Why these models

Tie each to a property of the problem rather than listing them.

- **Random forest** — handles unscaled, heterogeneous features; gives
  feature importances, which are readable because the descriptors are
  named.
- **MLP** — can learn non-linear interactions among spectral features.
- **SVC with RBF kernel** — strong on small, dense, well-scaled tabular
  data, which is exactly this.

### 4.2 Ensemble progression

Follow Géron ch. 7 and say so: hard voting, soft voting, stacking with a
random forest blender. Explain the mechanism — voting and stacking
cancel *uncorrelated* errors — because §7 reports that they did not help
at first, and the explanation only lands if the mechanism was stated
first.

### 4.3 Two feature representations

- **A: 31 hand-designed descriptors** — spectral centroid, rolloff,
  bandwidth, zero-crossing rate, RMS, and 13 MFCCs with standard
  deviations. Compact and interpretable.
- **B: mel spectrogram, 64 bands flattened to 2,240 values**, reduced by
  PCA at 95% explained variance inside the pipeline. High-dimensional;
  lets the model find its own structure.

PCA is both a practical necessity and a direct application of the
dimensionality-reduction technique from the course.

### 4.4 Keras network

Following Chollet ch. 2: two hidden ReLU layers on PCA-reduced inputs,
softmax with categorical cross-entropy for single-label, sigmoid with
binary cross-entropy for multi-label. Included to test whether a neural
approach beats classical methods at this data scale.

---

## 5. Evaluation — 20 pts

> *Rubric: describe how the approach is evaluated; propose and use
> proper measures.*

Tied for the heaviest section. Describe the protocol before reporting
any number.

### 5.1 Protocol

- Training on isolated recordings; evaluation on annotated polyphonic
  loops. State that this is a deliberate domain shift and what it tests.
- `GroupKFold` keyed on drum kit for cross-validation; `GroupShuffleSplit`
  for the held-out set.
- Preprocessing inside the pipeline, refitted per fold.
- Fixed random seeds; note that small variation remains from parallel
  thread scheduling (runs reproduce to about ±0.001).

### 5.2 Onset detection, measured separately

| | |
|---|---|
| annotated hits | 7,927 |
| recovered | 5,286 (66.7%) |
| spurious detections | 49 across all 95 loops |
| mean timing error | **4.5 ms** |

The analysis that matters: recall did not improve with threshold tuning.
Two drums struck together fall inside one ~11.6 ms analysis frame and
are reported as one onset. Given 53.2% simultaneity, roughly 5,800 hits
are reachable at all, so detection achieved about **91% of its
ceiling**. Detection was therefore not the bottleneck and was left
alone — say this explicitly, because choosing *not* to optimise
something is a defensible decision when justified.

Note also that 4.5 ms mean error is why event-level scores are identical
at 50 ms, 25 ms and 10 ms.

### 5.3 Classification results

Headline table, held-out kits, macro F1:

| configuration | hand-designed | spectrogram + PCA |
|---|---|---|
| single-label | 0.674 | 0.641 |
| multi-label, isolated training only | 0.707 | — |
| **multi-label + synthesized mixtures** | 0.866 | **0.907** |
| Keras network, single-label | 0.597 | — |

Best configuration, per drum:

| drum | precision | recall | F1 |
|---|---|---|---|
| kick | 0.775 | 0.982 | 0.866 |
| snare | 0.877 | 0.984 | 0.927 |
| hi-hat | 0.862 | 0.995 | 0.924 |

Simultaneous-hit recovery, 516 windows: **499 both drums, 17 one drum,
0 neither.**

Include the cross-validation comparison table too, and note that CV
figures on training material are not comparable to held-out figures —
different data, and `f1_samples` rather than `f1_macro` under
multi-label.

### 5.4 Guarding against a trivial result

Check each precision figure against the always-predict baseline, which
shows the model is genuinely discriminating rather than over-reporting:

| drum | share of events | precision achieved |
|---|---|---|
| kick | 37.2% | 0.775 |
| snare | 25.3% | 0.877 |
| hi-hat | 72.9% | 0.862 |

Hi-hat's margin is narrowest, which is expected — it is the easiest
class to over-predict.

### 5.5 Cross-source generalisation *(not yet run)*

Train on two of RealDrum / WaveDrum / TechnoDrum, test on the third.
`splits.split_by_source` exists; no script calls it. Worth running if
time allows — it is the strongest remaining result available. Report the
imbalance honestly (70 / 14 / 11 loops) and all three held-out
directions, not just the flattering one.

---

## 6. Error Analysis — 10 pts

> *Rubric: describe where the model did not do well, and reflect on why.*

Three distinct failures, each with evidence and a cause.

### 6.1 Single-label: hi-hat absorbs everything

```
             kick     snare     hihat
kick         1367       194       618
snare           8       800       691
hihat         437       383      3429
```

- 618 kicks and 691 snares were labelled hi-hat — **1,309 hits lost in
  one direction**.
- 46% of all snares became hi-hat.
- Only **8** snares were called kick.

That last number is the analytical one. Kick and snare essentially never
confuse with each other, which means the features separate drums
perfectly well when they do not overlap. The errors are specifically
hi-hat contamination inside the window. The output formulation was
failing, not the features.

Include the confusion matrix as a heatmap, not only as text.

### 6.2 Multi-label without synthesis: detectors that never fire

| drum | precision | recall |
|---|---|---|
| kick | 0.909 | 0.646 |
| snare | 0.804 | 0.434 |
| hi-hat | 0.971 | 0.685 |

Both drums recovered in **12 of 516** simultaneous windows.

The diagnosis: extremely high precision, poor recall. Each detector
learned from isolated recordings only, had never encountered a kick with
a hi-hat layered over it, and stayed silent when one arrived. Making the
*output* capable of expressing overlap achieves nothing if the model has
never been shown overlap.

### 6.3 Residual errors in the best model

Precision now trails recall across all three drums — the model finds
nearly everything and over-reports. State that this trade was made *by
the training distribution*, not chosen deliberately, and note the
detector threshold is adjustable if a different operating point were
wanted. Owning that distinction is worth more than defending the result.

Argue the trade is nonetheless the right one for this application: a
drummer reading a chart can ignore a spurious ghost note more easily
than play a kick that is not written.

### 6.4 Where difficulty concentrates

Per-loop simultaneity ranges from 0% to 100%, so the test set spans
trivial to maximally hard. Identify the extreme loops by name and report
scores on each — a per-loop score distribution is more honest than a
single aggregate, and it is a plot.

---

## 7. Effort to Improve Results — 10 pts

> *Rubric: show proper effort to improve the results.*

Four interventions. Report the two that failed as fully as the two that
worked — `docs/EXPERIMENTS.md` has all of it.

**1. Ensemble methods — no improvement.** Soft voting (0.966) and
stacking (0.956) both lost to a plain SVC (0.983) on the original
configuration. The reason: all three base classifiers sat near ceiling
on clean isolated hits and failed on the same ambiguous windows, so
there were no uncorrelated errors to cancel and averaging let the weaker
members drag the strongest down. Stacking was also least stable
(std 0.041) — a blender trained on near-identical inputs has little to
learn and overfits the fold.

**2. Multi-label reformulation — made things worse.** 0.563 against 0.668
on all kits. Covered in §6.2. Keep it in the report; the failure is what
motivates intervention 3.

**3. Synthesized mixtures — the intervention that worked.** 0.563 → 0.860
on all kits, 0.707 → 0.866 held-out. Recall rose from 0.65 to 0.96 for
kick and 0.43 to 0.98 for snare. Simultaneous windows with neither drum
recovered fell to **zero**.

Note the secondary effect: soft voting won this configuration after
losing every earlier one. Once the training data contained genuine
variety, the base classifiers began making different mistakes, which is
the condition ensembles need. That retroactively confirms the
explanation given in intervention 1.

**4. Richer representation, once it could be used.** The spectrogram
representation lost under single-label (0.641 vs 0.674) and won under
multi-label with synthesis (0.907 vs 0.866). Snare precision rose from
0.732 to 0.885 — the largest single improvement on the hardest drum.

The generalisable lesson, and the best sentence available for the
conclusion: *a richer representation only pays off when the output
formulation and the training distribution can make use of it.* Evaluated
in isolation under the original setup, the spectrogram would have been
dismissed as the worse choice.

---

## 8. Conclusions and Future Work — 10 pts

### 8.1 Summary

0.907 macro F1 on 24 held-out drum kits, with both drums recovered in
97% of simultaneous windows.

The four-step arc, which is the project's actual contribution:

1. Single-label classification cannot represent a kick and hi-hat struck
   together, and loses 1,309 hits to hi-hat because of it.
2. Multi-label can represent them, but a model trained only on isolated
   drums does not recognise overlapping ones — both recovered 1.1% of
   the time.
3. Training on synthesized mixtures supplies the missing examples, and
   both drums are recovered 94%+ of the time.
4. With overlap both representable and present in training, the richer
   spectrogram representation finally beats the hand-designed one.

### 8.2 What was learned

Three results that ran against expectation, stated plainly:

- Ensembles lost to a single model until the training data gained
  variety.
- A neural network lost to classical models on small tabular data.
- The better feature representation looked worse until the formulation
  could exploit it.

And the methodological point: the limiting factor was never the model.
It was the match between the training distribution and the test
conditions.

### 8.3 Limitations

- **Synthetic mixtures are sums.** Real simultaneous strokes involve one
  drum's resonance exciting another, microphone bleed and a shared room
  response. The gain from 0.674 to 0.907 is measured partly against
  mixtures built the way the training data was.
- **Three instruments.** Real charts need toms, cymbals and ride.
- **Isolated drum loops, not music.** No bass, guitar or vocals present.
- **95 loops** is a modest dataset, with sound sources at 70 / 14 / 11.
- **MIDI, not notation.** No tempo estimation or beat-grid quantisation.

### 8.4 Future work

Ordered by value per unit of effort:

1. **Cross-source generalisation** — already implemented, not yet run.
2. **MDB Drums** — 23 real musical performances, 7,994 onsets. Would show
   whether this transfers from isolated loops to drums inside full
   mixes. Its KD/SD/HH codes already match; TT/CY/OT map to None.
3. **Threshold sweep** on the multi-label detectors, producing a
   precision/recall curve and turning the current operating point into a
   deliberate choice.
4. **More instruments**, starting with toms and ride.
5. **Source separation** via Demucs, so full songs become possible.
6. **Notation output** — tempo estimation and quantisation, which is what
   turns MIDI into the drum chart the motivation asked for.

---

## 9. References

Géron; Chollet; Dittmar & Gärtner (IDMT-SMT-Drums); Southall et al.
(MDB Drums); McFee et al. (librosa); scikit-learn. Cite the datasets
properly — CC BY-NC-ND requires attribution.

## 10. Code

Repository link, layout, and the exact commands to reproduce each table.
State that `docs/EXPERIMENTS.md` is the full experimental log.

## 11. Contributions

One short paragraph naming who did what. Teams are graded as teams, but
an explicit statement is standard and protects both of you. If AI
assistance was used, this is the natural place to describe it in a line
or two — check the course policy first.

---

## Appendix

- Full per-configuration results, including all-kits figures.
- Complete `classification_report` output for the best model.
- Feature list with names and definitions.
- Hyperparameters for every model.

---

## Before submitting

- [ ] Build the five figures in §2.5 — **the rubric asks for visualisation
      explicitly and there are currently none**
- [ ] Confusion matrix as a heatmap (§6.1)
- [ ] Results bar chart across the four configurations (§5.3)
- [ ] Run the cross-source experiment if time allows (§5.5)
- [ ] Every number traced back to a command in `EXPERIMENTS.md`
- [ ] Each rubric line answered somewhere findable, including the "not
      applicable" ones in §3.5
