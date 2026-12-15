"""Run from the Backbeat repository root. Requires the existing project dependencies."""
import argparse
import base64
import json
import sys
from pathlib import Path
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.transcribe import transcribe
from src import loading, notation

parser = argparse.ArgumentParser()
parser.add_argument('--audio', default='backbeat-monitor/recording.wav')
parser.add_argument('--model', default='models/backbeat.joblib')
args = parser.parse_args()
folder = Path(__file__).resolve().parent
bundle = joblib.load(args.model)
samples, sr = loading.load_audio(args.audio)
events = transcribe(args.audio, bundle)
tempo, _ = notation.estimate_tempo(samples, sr)
if tempo > 0 and events:
    tempo, _, _ = notation.fit_grid(events, tempo)
# Store peak amplitudes in 10 ms blocks for the scrolling waveform.
step = max(1, round(sr / 100))
peaks = [round(float(np.max(np.abs(samples[i:i+step]))), 4) for i in range(0, len(samples), step)]
data = dict(model=bundle['name'], representation=bundle['representation'], duration=len(samples)/sr, bpm=round(tempo,1), interval=step/sr, waveform=peaks, events=[dict(time=t, drums=sorted([labels] if isinstance(labels,str) else labels)) for t,labels in events])
(folder/'predictions.js').write_text('window.BACKBEAT_DATA = '+json.dumps(data)+';\n', encoding='utf-8')
print(f'Exported {len(events)} detected onset events to {folder / "predictions.js"}')

# Generate the dashboard's log-frequency STFT heatmap from the same audio.
def export_spectrogram(samples, sr, folder):
    fft_size = 2048
    hop = 512
    bands = 64
    window = np.hanning(fft_size)
    padded = np.pad(samples, (fft_size // 2, fft_size // 2))
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sr)
    target = np.geomspace(45, min(16000, sr / 2), bands)
    columns = []
    for start in range(0, len(samples), hop):
        frame = padded[start:start + fft_size] * window
        magnitude = np.abs(np.fft.rfft(frame))
        columns.append(np.interp(target, frequencies, magnitude))
    spectrum = np.array(columns).T
    # Map an 80 dB range relative to the recording's maximum to 8-bit colors.
    reference = max(float(spectrum.max()), 1e-10)
    db = 20 * np.log10(np.maximum(spectrum / reference, 1e-10))
    values = np.round(np.clip((db + 80) / 80, 0, 1) * 255).astype(np.uint8)
    payload = dict(duration=len(samples) / sr, interval=hop / sr,
                   frames=values.shape[1], bands=bands,
                   values=base64.b64encode(values.tobytes()).decode('ascii'))
    (folder / 'spectrogram.js').write_text(
        'window.BACKBEAT_SPECTRUM = ' + json.dumps(payload) + ';\n', encoding='utf-8')
    print(f'Exported spectrogram to {folder / "spectrogram.js"}')


export_spectrogram(samples, sr, folder)
