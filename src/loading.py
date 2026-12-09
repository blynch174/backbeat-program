"""Reading audio and drum-hit annotations from IDMT-SMT-Drums.

Filenames carry the file's kind after a '#':

    WaveDrum02_01#MIX.wav        polyphonic loop, annotated in XML
    WaveDrum02_01#KD#train.wav   isolated kick exemplar
    WaveDrum02_01#KD.wav         isolated kick track
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import librosa

SAMPLE_RATE = 44100

# Fixed order, used by every label array in the pipeline.
LABELS = ["kick", "snare", "hihat"]

# IDMT instrument codes. TT/CY/OT are toms, cymbals and other percussion,
# which this project does not transcribe.
LABEL_MAP = {
    "KD": "kick",
    "SD": "snare",
    "HH": "hihat",
    "TT": None,
    "CY": None,
    "OT": None,
}


def load_audio(path, sample_rate=SAMPLE_RATE):
    """Load an audio file as mono. Returns (samples, sample_rate)."""
    samples, sr = librosa.load(str(path), sr=sample_rate, mono=True)
    return samples, sr


def load_annotations(path):
    """Read an annotation XML. Returns sorted (time_seconds, label) tuples."""
    root = ET.parse(str(path)).getroot()
    hits = []

    for event in root.iter("event"):
        onset = event.findtext("onsetSec")
        code = event.findtext("instrument")
        if onset is None or code is None:
            continue

        label = LABEL_MAP.get(code.strip().upper())
        if label is not None:
            hits.append((float(onset), label))

    return sorted(hits)


def file_kind(path):
    """Return "mix", "train", "isolated", or None for an unknown filename."""
    parts = Path(path).stem.split("#")

    if len(parts) == 2 and parts[1].upper() == "MIX":
        return "mix"
    if len(parts) == 3 and parts[2].lower() == "train":
        return "train"
    if len(parts) == 2 and parts[1].upper() in LABEL_MAP:
        return "isolated"
    return None


def file_label(path):
    """Instrument label from an isolated file's name, or None for a mix."""
    parts = Path(path).stem.split("#")
    if len(parts) < 2:
        return None
    return LABEL_MAP.get(parts[1].strip().upper())


def annotation_for(audio_path, annotation_dir=None):
    """Path to a mix loop's XML annotation, or None if it has none."""
    audio_path = Path(audio_path)
    if annotation_dir is None:
        annotation_dir = audio_path.parent.parent / "annotation_xml"

    candidate = Path(annotation_dir) / f"{audio_path.stem}.xml"
    return candidate if candidate.exists() else None


def find_files(root, kind=None):
    """Sorted WAV files under root/audio, optionally filtered by file_kind."""
    files = sorted((Path(root) / "audio").glob("*.wav"))

    if kind is None:
        return files
    return [f for f in files if file_kind(f) == kind]
