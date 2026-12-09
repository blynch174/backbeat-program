"""Turning detected hits into something a drummer can read.

The classifier reports hits as timestamps. Notation needs two more steps:

    tempo estimation   how long is a beat?
    quantisation       which grid position is each hit nearest?

Output is ASCII drum tab, readable straight away, and MIDI, which opens
in notation software as a drum stave.
"""

from __future__ import annotations

import librosa
import numpy as np


SUBDIVISION = 4     # grid positions per beat; 4 = sixteenth notes
BEATS_PER_BAR = 4   # 4/4

# General MIDI percussion note numbers.
MIDI_NOTES = {"kick": 36, "snare": 38, "hihat": 42}

# Tab lanes, stacked highest instrument first.
TAB_SYMBOLS = {"hihat": "x", "snare": "o", "kick": "o"}
TAB_ORDER = ["hihat", "snare", "kick"]
TAB_LABELS = {"hihat": "HH", "snare": "SD", "kick": "KD"}


# Tempo

def estimate_tempo(samples, sample_rate):
    """Beat-track the audio. Returns (tempo_bpm, beat_times)."""
    tempo, beat_frames = librosa.beat.beat_track(
        y=samples, sr=sample_rate, units="frames"
    )
    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate)

    return float(np.atleast_1d(tempo)[0]), beat_times


def fit_grid(events, tempo_bpm, subdivision=SUBDIVISION, phase_steps=200):
    """Find the tempo and phase the hits actually sit on.

    Beat trackers often return half or double the true tempo, and a grid
    starting at the wrong moment misaligns every hit, so both are
    searched. Returns (tempo_bpm, origin, mean_error_seconds).
    """
    if not events:
        return tempo_bpm, 0.0, 0.0

    times = np.asarray([time for time, _ in events], dtype=float)

    # Error is a fraction of a grid step, not milliseconds: in
    # milliseconds a finer grid always wins and the search runs away to
    # the fastest candidate.
    def best_phase(candidate):
        step = 60.0 / candidate / subdivision
        best_error, best_origin = float("inf"), times[0]

        for k in range(phase_steps):
            origin = times[0] - step * k / phase_steps
            offsets = (times - origin) / step
            error = float(np.mean(np.abs(offsets - np.round(offsets))))
            if error < best_error:
                best_error, best_origin = error, origin

        return best_error, best_origin

    base_error, base_origin = best_phase(tempo_bpm)
    best = (tempo_bpm, base_origin, base_error)

    # Adopt a halved or doubled tempo only when it fits clearly better.
    for candidate in (tempo_bpm / 2, tempo_bpm * 2):
        if not 40 <= candidate <= 240:
            continue
        error, origin = best_phase(candidate)
        if error < best[2] * 0.85:
            best = (candidate, origin, error)

    tempo, origin, relative = best
    step = 60.0 / tempo / subdivision
    return tempo, origin, relative * step


# Quantisation

def quantize_events(events, tempo_bpm, origin=0.0, subdivision=SUBDIVISION):
    """Snap hits to the grid. Returns (position, labels), same position merged."""
    step = 60.0 / tempo_bpm / subdivision

    merged = {}
    for time, label in events:
        position = int(round((time - origin) / step))
        names = {label} if isinstance(label, str) else set(label)
        merged.setdefault(position, set()).update(names)

    return [(position, merged[position]) for position in sorted(merged)]


def quantisation_error(events, tempo_bpm, origin=0.0, subdivision=SUBDIVISION):
    """How far hits moved when snapped, in ms. Returns mean_ms and max_ms."""
    step = 60.0 / tempo_bpm / subdivision
    if not events:
        return {"mean_ms": 0.0, "max_ms": 0.0}

    shifts = []
    for time, _ in events:
        offset = (time - origin) / step
        shifts.append(abs(offset - round(offset)) * step * 1000)

    return {"mean_ms": float(np.mean(shifts)), "max_ms": float(np.max(shifts))}


# ASCII drum tab

def to_tab(
    quantized,
    subdivision=SUBDIVISION,
    beats_per_bar=BEATS_PER_BAR,
    bars_per_line=2,
):
    """Render quantised hits as drum tab.

        HH |x-x-x-x-|x-x-x-x-|
        SD |----o---|----o---|
        KD |o-------|o---o---|
    """
    if not quantized:
        return "(no hits)"

    positions_per_bar = subdivision * beats_per_bar
    last = max(position for position, _ in quantized)
    n_bars = last // positions_per_bar + 1

    lanes = {label: ["-"] * (n_bars * positions_per_bar) for label in TAB_ORDER}
    for position, labels in quantized:
        for label in labels:
            if label in lanes:
                lanes[label][position] = TAB_SYMBOLS[label]

    lines = []
    for first_bar in range(0, n_bars, bars_per_line):
        bars = range(first_bar, min(first_bar + bars_per_line, n_bars))

        for label in TAB_ORDER:
            cells = []
            for bar in bars:
                start = bar * positions_per_bar
                cells.append("".join(lanes[label][start : start + positions_per_bar]))
            lines.append(f"{TAB_LABELS[label]} |" + "|".join(cells) + "|")

        lines.append("")

    return "\n".join(lines).rstrip()


def count_line(subdivision=SUBDIVISION, beats_per_bar=BEATS_PER_BAR,
               bars_per_line=2):
    """A counting ruler for above the tab: 1 e + a 2 e + a ... Sixteenths only."""
    if subdivision != 4:
        return ""

    symbols = []
    for bar in range(bars_per_line):
        for beat in range(beats_per_bar):
            symbols.extend([str(beat + 1), "e", "+", "a"])

    per_bar = subdivision * beats_per_bar
    cells = [
        "".join(symbols[i : i + per_bar]) for i in range(0, len(symbols), per_bar)
    ]
    return "   |" + "|".join(cells) + "|"


# MIDI

def write_midi(quantized, path, tempo_bpm, subdivision=SUBDIVISION,
               ticks_per_beat=480):
    """Write quantised hits as a MIDI drum track on channel 9."""
    import mido

    ticks_per_step = ticks_per_beat // subdivision

    midi = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm)))
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))

    messages = []
    for position, labels in quantized:
        tick = position * ticks_per_step
        for label in labels:
            note = MIDI_NOTES[label]
            messages.append((tick, "note_on", note))
            messages.append((tick + ticks_per_step // 2, "note_off", note))

    messages.sort()

    previous = 0
    for tick, kind, note in messages:
        track.append(
            mido.Message(kind, note=note, velocity=90, channel=9,
                         time=tick - previous)
        )
        previous = tick

    midi.save(str(path))


# End to end

def notate(events, samples, sample_rate, tempo_bpm=None,
           subdivision=SUBDIVISION):
    """Estimate tempo, quantise, and report the grid fit.

    Returns the tempo used, the quantised hits, the tab and the error.
    """
    given = tempo_bpm is not None

    if given:
        _, origin, _ = fit_grid(events, tempo_bpm, subdivision)
    else:
        estimated, _ = estimate_tempo(samples, sample_rate)
        tempo_bpm, origin, _ = fit_grid(events, estimated, subdivision)

    quantized = quantize_events(events, tempo_bpm, origin, subdivision)

    return {
        "tempo_bpm": tempo_bpm,
        "origin": origin,
        "given": given,
        "quantized": quantized,
        "tab": to_tab(quantized, subdivision),
        "count": count_line(subdivision),
        "error": quantisation_error(events, tempo_bpm, origin, subdivision),
    }
