# Backbeat Live Monitor

An interactive visualization dashboard for Backbeat's automatic drum transcription system. It analyzes a drum recording using the existing trained model, then synchronizes the exported results with audio playback in the browser. No model retraining or web server is required.

## Features

- Scrolling audio waveform and log-frequency spectrogram
- Kick, snare and hi-hat detection channels and animated drum kit
- Running instrument counts, simultaneous-hit counts and estimated tempo (BPM)
- Full recording timeline with click-to-seek navigation
- Drum hit distribution and model evaluation charts
- Playback speed controls, restart, fullscreen presentation mode and CSV transcription export

## Setup and run

Run the following from the root of the Backbeat repository, using the project's Python dependencies and the same environment as the model trainer. The supplied demo model was serialized with scikit-learn 1.10.0; use the trainer's matching environment if loading fails. Only load trusted joblib files.

1. Place a WAV drum recording at `backbeat-monitor/recording.wav`.
2. Place the trusted trained model at `models/backbeat.joblib`.
3. Generate both visualization data files:

   ```powershell
   python backbeat-monitor/export_monitor.py --audio backbeat-monitor/recording.wav --model models/backbeat.joblib
   ```

4. Open the dashboard:

   ```powershell
   start backbeat-monitor/index.html
   ```

   Alternatively, open `index.html` directly in a browser. No JavaScript packages are required.

To analyze a different recording, replace `backbeat-monitor/recording.wav`, rerun the exporter, and refresh the page. For M4A input, first convert to WAV (for example, with `ffmpeg -i recording.m4a -ac 1 -ar 44100 backbeat-monitor/recording.wav`). The browser must play the same recording that was analyzed.

## How it works

The Python exporter loads audio using Backbeat's existing loader, calls its transcription function with the trained model, estimates tempo, and exports waveform peaks and timestamped multi-label drum events to `predictions.js`. It also computes a short-time Fourier transform (STFT) heatmap and exports it to `spectrogram.js`. The dashboard uses the browser audio player's playback position to synchronize the graphs, animation and counters. Multiple instruments can be active at one onset. The CSV export contains one row per classified onset with instrument indicators.

`metrics.js` contains held-out model evaluation results from the spectrogram multi-label synthetic-training experiment. These are not accuracy measurements of the recording being played.

## Files and limitations

- `index.html`: standalone dashboard (HTML, CSS and JavaScript).
- `export_monitor.py`: reproducible prediction, waveform and spectrogram export.
- `metrics.js`: recorded model evaluation metrics.
- `recording.wav`, `predictions.js`, `spectrogram.js`: local audio and generated data; excluded from version control along with trained models.

Inference is performed before playback, not in real time. The current model supports kick, snare and hi-hat; full songs and unsupported instruments may reduce accuracy. The dashboard spectrogram is an STFT visualization, not the exact feature matrix used by the classifier. Tempo is estimated, and hit counters represent predictions rather than verified ground truth.
