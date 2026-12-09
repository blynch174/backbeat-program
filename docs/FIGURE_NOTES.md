# Figure notes

One or two lines per figure, for the report body and the slide text boxes.
These used to be drawn under the images; they read better as prose next to
the figure, and they can be edited without regenerating anything.

Figures are written to `figures/` by `scripts/make_figures.py`, as both
`.svg` (for slides) and `.png`. A dark set for the Console deck comes from
the same script with `BACKBEAT_THEME=dark`.

### 1. Average spectrogram per drum

Each panel averages many strokes across several kits. Darker means more
energy. The three drums occupy visibly different frequency ranges, which is
why this is separable at all.

### 2. Class balance

Hi-hats outnumber the other drums, so accuracy rewards a model that neglects
kick and snare. Macro F1 weights each drum equally, which is why we report
it instead.

### 3. Annotated waveform

Markers sit on the attack of each stroke. Pairs only milliseconds apart are
two drums struck at the same moment.

### 4. Simultaneity

Measured within 20 ms. Difficulty varies from loops with no overlap at all to
loops where nearly every stroke overlaps another.

### 5. Recording sources

The three kit families in IDMT-SMT-Drums, and how unevenly they are
represented: WaveDrum sample libraries 70 loops, RealDrum acoustic kits 14,
TechnoDrum synthesizers 11.

### 6. Feature separability

Each point is one isolated hit. Kicks sit low and smooth, hi-hats high and
noisy. The classifier uses thirty-one such descriptors, of which this shows
two.

### 7. Confusion matrix

Rows are the drum that was played, columns the model's guess, and each row
sums to 100%.

For the baseline run, the reading is: errors run almost entirely toward
hi-hat, and almost never between kick and snare. Snare is read as hi-hat 171
times (46% of all snares); snare is read as kick 3 times (1%). That asymmetry
is the signature of a model forced to pick one winner when two drums were
struck together — not of weak features, which would scatter errors in both
directions.

### 8. Configurations compared

Highest-scoring configuration in bold at the top. Each bar is one run
recorded in `outputs/` by `scripts/train.py`.

The pair to point at: hand-designed features beat the spectrogram under
single-label (0.674 against 0.641) and lose to it under multi-label with
synthesis (0.866 against 0.907). Which representation is better depends on
what the model is allowed to predict.
