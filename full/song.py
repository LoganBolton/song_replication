"""Render a full stereo arrangement using only the local Python synthesizers."""

from pathlib import Path
import sys
import numpy as np
from scipy import signal
from scipy.io import wavfile
from kit import *
from voices import *
from hook import build_hook
from Levels import LEAD

DURATION = 199.907
SIZE = round(DURATION * R)
OUT = Path("render")
OUT.mkdir(exist_ok=True)
NAMES = ["Hook", "Drums", "Bass", "Strings", "Vowels", "Transitions"]
layers = {key: np.zeros((SIZE, 2), dtype=np.float32) for key in NAMES}


def add(track, pos, wave, level=1, pan=0):
    pos = int(pos)
    if pos >= SIZE:
        return
    end = min(SIZE, pos + len(wave))
    wave = wave[: end - pos]
    if wave.ndim == 1:
        wave = wave[:, None] * np.sqrt([1 - pan, 1 + pan])
    layers[track][pos:end] += level * wave


def fxsend(track, taps):
    part = layers[track]
    src = part.copy()
    for sec, gain in taps:
        shift = round(sec * R)
        part[shift:] += src[:-shift, ::-1] * gain


def space(track, level, seconds):
    src = layers[track]
    for ch in (0, 1):
        t = clock(seconds)
        ir = noise(t, 480, 6900) * np.exp(-5 * t / seconds) * np.minimum(1, t / 0.034)
        ir = ir / np.linalg.norm(ir)
        wet = signal.oaconvolve(src[:, ch], ir.astype(np.float32))[:SIZE]
        src[:, ch] += level * wet


def ramp(pos, points):
    return np.interp(pos, *zip(*points))


def rolloff(sig, low, high):
    return signal.sosfilt(
        signal.butter(3, [low, high], btype="bandpass", fs=R, output="sos"), sig, axis=0
    )


def filtered_sweep(sig, begin, end):
    t = np.linspace(0, 1, len(sig))
    return (1 - t[:, None]) * rolloff(sig, 100, begin) + t[:, None] * rolloff(sig, 100, end)


def build_easy_layers():
    # The production is built around a moving C# minor / E / B / A ostinato.
    voicings = [
        [49, 56, 61, 64, 68],
        [52, 59, 64, 68, 71],
        [47, 54, 59, 63, 66],
        [45, 52, 57, 59, 64],
    ]
    for bar in range(44, 76, 2):
        for slot, (beat, length) in enumerate([(0, 2), (2, 2), (4, 1.5), (5.5, 2.5)]):
            time = bar * BAR + round(beat * B)
            strength = ramp(
                bar + beat / 4,
                [
                    (44, 0.055),
                    (48, 0.46),
                    (52, 0.58),
                    (58, 0.82),
                    (60, 1.02),
                    (67, 1.10),
                    (68, 0.42),
                    (72, 0.13),
                    (76, 0),
                ],
            )
            for j, n in enumerate(voicings[slot]):
                add(
                    "Strings",
                    time,
                    strings(n, length * B / R, bar * 70 + slot * 9 + j),
                    strength * (0.83 if j < 3 else 0.64),
                )
                if bar >= 52 and bar < 68:
                    add("Strings", time, piano(n, length * B / R), strength * 0.47, (j - 2) * 0.12)
            if 60 <= bar < 68:
                root = voicings[slot][0] - 12
                t = clock(length * B / R + 0.06)
                ph = TAU * pitch(root) * t
                add(
                    "Bass", time, (np.sin(ph) + 0.32 * np.sin(2 * ph)) * fade(t, 0.012, 0.10), 0.125
                )
                for j in range(round(2 * length)):
                    note = voicings[slot][(j * 2 + 1) % 5] + 12
                    add("Strings", time + j * B // 2, piano(note, 0.21), 0.33, (-1) ** j * 0.42)
    # A high string counterline enters over the moving chord voices.
    for bar in range(60, 68, 2):
        for j, n in enumerate([73, 76, 73, 68, 73, 71, 73, 76, 73, 71, 73, 73, 76, 73, 71, 73]):
            add("Strings", bar * BAR + j * B // 2, strings(n, 0.18, bar * 40 + j, 0.036), 0.44)
            add("Strings", bar * BAR + j * B // 2, piano(n, 0.14), 0.38)
    for bar in (68, 70, 72, 74):
        for j, n in enumerate([76, 68, 73, 76, 71, 76, 68, 76, 75, 75, 73, 76, 76, 73, 71, 68]):
            pos = bar * BAR + j * B // 2
            add("Strings", pos, piano(n, 0.26), 0.59)
        for j, n in enumerate([64, 68, 76, 83]):
            add("Strings", bar * BAR, strings(n, 3.6, bar + j, 0.39), 0.68 if bar < 72 else 0.36)
    # The high pedal tone runs under the breakdown.
    for bar in range(40, 68, 2):
        t = np.arange(2 * BAR + 12000) / R
        ph = TAU * 415.3 * t
        tone = (
            0.44 * np.sin(ph)
            + np.sin(1.992 * ph)
            + 0.41 * np.sin(3.003 * ph)
            + 0.14 * np.sin(4 * ph)
        )
        add("Strings", bar * BAR, fade(t, 0.28, 0.41) * tone, 0.047)
    for bar in (44, 52):
        for off, dur, midi, v, bend, volume in MELODY:
            add("Vowels", bar * BAR + round(off * R), vowel(midi, dur, v, bend), 0.164 * volume)
    # Gentle breath bursts and a shorter upper register reflection.
    for bar in (44, 52):
        for off in (
            1.09,
            1.58,
            1.92,
            3.47,
            4.79,
            8.08,
            8.33,
            9.88,
            10.41,
            11.04,
            11.62,
            12.26,
            13.53,
        ):
            t = clock(0.109)
            add(
                "Vowels",
                bar * BAR + round(off * R),
                noise(t, 4800, 11900) * fade(t, 0.022, 0.079),
                0.018,
            )
    vowel_mix = layers["Vowels"]
    vowel_mix[:] = 0.89 * vowel_mix + 0.41 * rolloff(vowel_mix, 1300, 6600)
    fxsend("Vowels", [(0.023, 0.084), (0.054, 0.058), (B / R, 0.15), (2 * B / R, 0.07)])
    space("Vowels", 0.235, 2.25)
    space("Strings", 0.21, 2.45)


def build_synth(hook, lead, keys):
    chord = np.array([64, 66, 68, 71, 73])
    for start in [0, 68, 72]:
        for j in range(16):
            pos = start * BAR + j * B
            for n in chord:
                amount = (0.35 if start == 0 else 0.48) * max(0.18, 1 - j / 17)
                add("Strings", pos, strings(n, 0.35, n + j, 0.11), amount)
    for bar in range(4, 104, 4):
        if 40 <= bar < 68:
            continue
        phrase = hook.copy()
        pos = np.arange(len(phrase)) / BAR + bar
        phase = (np.arange(len(phrase)) % B) / B
        pump = ramp(
            phase, [(0, 0.36), (0.055, 0.29), (0.18, 0.55), (0.43, 1), (0.86, 1), (0.99, 0.80)]
        )
        if bar in [12, 16, 28, 32, 84, 88, 92, 96]:
            phrase *= pump[:, None] * (1.03 if bar < 32 else 1.12)
        elif bar in (68, 72):
            phrase = filtered_sweep(lead, 7700, 1850 if bar == 68 else 4900)
            phrase *= ramp(pos, [(68, 0.91), (72, 0.84), (75, 0.68), (76, 0.91)])[:, None]
        elif bar == 36:
            phrase = filtered_sweep(hook, 14800, 6400)
            phrase += 0.3 * lead
        elif bar == 100:
            phrase = filtered_sweep(hook, 11900, 720)
            phrase *= ramp(pos, [(100, 1), (102, 0.86), (103.5, 0.7), (104, 0)])[:, None]
        elif bar == 4:
            phrase = filtered_sweep(hook, 4000, 13200)
        elif bar == 76:
            phrase += 0.20 * keys
        add("Hook", bar * BAR, phrase, 0.87 if bar in (4, 8, 24, 76) else 0.99)
    # Softly gated tail before the first vocal phrase.
    add(
        "Hook",
        40 * BAR,
        filtered_sweep(hook, 4900, 580) * np.exp(-np.arange(len(hook))[:, None] / (R * 0.91)),
        0.79,
    )
    for bar in (0,):
        add("Hook", bar * BAR, filtered_sweep(lead, 2900, 1100), 0.46)
    for bar in (36, 37, 38, 39, 76, 77, 78, 79, 92, 93, 94, 95, 96, 97, 98, 99):
        for j in range(8):
            i = (bar % 4) * 8 + j
            n = LEAD[i]
            if n is None:
                continue
            add("Hook", bar * BAR + j * B // 2, piano(n + 12, 0.19), 0.48, (-1) ** j * 0.23)
    fxsend("Hook", [(0.031, 0.072), (0.119, 0.044), (0.357, 0.050)])
    space("Hook", 0.112, 1.4)


def build_drums():
    drum = kick()
    clap_hit = clap()
    sn = snare()
    hats = [(hat(False), hat(True)) for _ in range(8)]
    for bar in range(104):
        drop = 12 <= bar < 20 or 28 <= bar < 36 or 84 <= bar < 100
        for beat in range(4):
            i = bar * 4 + beat
            pos = i * B
            if drop:
                stop = bar in (15, 31, 87, 95) and beat >= 2
                if not stop:
                    add("Drums", pos, drum, 0.87)
                    bass_note = [37, 37, 40, 40, 35, 33, 33, 33][i % 8]
                    if i % 8 != 1:
                        add("Bass", pos, bass(bass_note), 0.91)
                    else:
                        add("Bass", pos, bass(bass_note), 0.32)
                if beat % 2:
                    add("Drums", pos - 240, clap_hit, 0.92)
                    add("Drums", pos + 470, clap_hit, 0.39, -0.42)
                short, long = hats[i % 8]
                add("Drums", pos + B // 2, long, 1.15, 0.16)
                add("Drums", pos + 3 * B // 4, short, 0.88, -0.34)
                add("Drums", pos + B // 4, short, 0.43, 0.28)
                if 92 <= bar < 100:
                    add("Drums", pos, short, 0.83, -0.24)
                    add("Drums", pos + B // 2 + 190, clap_hit, 0.31, 0.29)
            elif bar in (0, 4, 20, 36, 40, 60, 68, 76, 100) and beat == 0:
                add("Drums", pos, drum, 0.78)
            if (8 <= bar < 12 or 20 <= bar < 28 or 76 <= bar < 84) and beat % 2:
                add("Drums", pos, clap_hit, 0.37 if bar < 24 else 0.52)
    for end in (12, 28, 84, 100):
        for j in range(64):
            if j < 32 and j % 4:
                continue
            if 32 <= j < 48 and j % 2:
                continue
            if j >= 62:
                continue
            add(
                "Drums",
                (end - 4) * BAR + j * B // 4,
                sn,
                0.073 + 0.51 * (j / 64) ** 3,
                0.17 * (-1) ** j,
            )
    space("Drums", 0.039, 0.55)


def build_fx():
    for bar in (0, 4, 12, 20, 28, 36, 40, 60, 68, 76, 84, 92, 100):
        add("Transitions", bar * BAR, crash(), 0.93, -0.27)
        add("Transitions", bar * BAR + 340, crash(), 0.68, 0.42)
    for start, finish in [
        (0, 4),
        (8, 12),
        (17, 20),
        (22, 28),
        (32, 36),
        (36, 40),
        (56, 60),
        (64, 68),
        (72, 76),
        (76, 84),
        (88, 92),
        (96, 100),
    ]:
        n = (finish - start) * BAR
        u = np.arange(n) / n
        t = np.arange(n) / R
        white = noise(t, 2600, 14800)
        sweep = noise(t, 450, 2800)
        build = (white * u**3 + 0.62 * sweep * u**2) * np.minimum(1, (1 - u) * 49)
        add("Transitions", start * BAR, build, 0.062)
        if finish in (12, 28, 84, 92):
            phase = TAU * np.cumsum(415.3 * 2 ** (u * 1.47)) / R
            whistle = (np.sin(phase) + 0.33 * np.sin(2 * phase)) * (
                0.67 + 0.33 * np.cos(TAU * t * R / B)
            )
            add("Transitions", start * BAR, whistle * u**2 * np.minimum(1, (1 - u) * 60), 0.081)
    for bar in (0, 20, 36, 40, 60, 68, 76, 100):
        t = clock(2.7)
        phase = TAU * (39 * t + 78 * (1 - np.exp(-t / 0.64)))
        add(
            "Transitions",
            bar * BAR,
            0.26 * np.sin(phase) * np.exp(-1.83 * t) * np.minimum(1, t / 0.012),
        )
    # Last resolving chord and long release.
    for j, n in enumerate([49, 56, 61, 64, 68, 73]):
        add("Transitions", 104 * BAR, strings(n, 0.63, 144 + j, 0.042), 0.54)
        add("Transitions", 104 * BAR, piano(n, 0.85), 0.60)
    for pos in [0, 40, 68]:
        t = clock(4.5)
        bed = noise(t, 750, 8900) * np.exp(-t / 1.35) * fade(t, 0.021, 0.62)
        add("Transitions", pos * BAR, bed, 0.055)
    space("Transitions", 0.14, 1.7)


def render_song():
    parts = build_hook()
    build_synth(*parts)
    build_easy_layers()
    build_drums()
    build_fx()
    mix = sum(layers.values())
    mix = signal.sosfilt(
        signal.butter(2, 26, fs=R, btype="highpass", output="sos"), mix, axis=0
    ).astype(np.float32)
    mix = np.tanh(1.52 * mix)
    mix *= 0.965 / np.max(abs(mix))
    mix[:256] *= np.linspace(0, 1, 256)[:, None]
    mix[-R:] *= np.linspace(1, 0, R)[:, None]
    wavfile.write(OUT / "Levels-Full.wav", R, np.int16(mix * 32767))
    if "--stems" in sys.argv:
        for key, stem in layers.items():
            wavfile.write(OUT / (key + ".wav"), R, np.int16(np.clip(stem * 0.6, -1, 1) * 32767))


if __name__ == "__main__":
    render_song()
