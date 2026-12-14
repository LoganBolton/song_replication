"""Build the listening comparison, charts and recovered MIDI."""

import json
import struct
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from patch import *

R = 44100
reference_file = Path("reference.wav")
sr, decoded = wavfile.read(reference_file)
assert sr == R
n = round(PERIOD * R)
reference = decoded[:n].astype(float)
if reference.ndim == 2:
    reference = reference.mean(axis=1)
if len(reference) < n:
    raise ValueError("Reference is shorter than eight bars")


def normal(audio):
    corrected = signal.sosfiltfilt(
        signal.butter(4, 20, btype="highpass", fs=R, output="sos"), audio
    )
    return corrected / corrected.std()


params = PARAMS
ref = normal(reference)
replica = normal(render(R, params))
baseline = normal(render(R, params, held_sine=True))
gain = 0.94 / max(np.abs(ref).max(), np.abs(replica).max())


def write(file, audio):
    wavfile.write(file, R, np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16))


write("Pulse-AB.wav", gain * np.concatenate((ref, replica)))


def spectrogram(audio, size):
    return signal.stft(audio, R, nperseg=size, noverlap=3 * size // 4)


def cosine(a, b):
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


scores = {}
for label, other in [("patch", replica), ("sine", baseline)]:
    for win in (512, 2048, 8192):
        frequencies, _, a = spectrogram(ref, win)
        _, _, b = spectrogram(other, win)
        a, b = abs(a), abs(b)
        for band, mask in [
            ("full band", frequencies >= 0),
            ("above 700 Hz", frequencies >= 700),
            ("above 2 kHz", frequencies >= 2000),
        ]:
            scores.setdefault(label, {}).setdefault(band, []).append(cosine(a[mask], b[mask]))
print({key: {band: round(np.mean(v), 4) for band, v in val.items()} for key, val in scores.items()})
Path("scores.json").write_text(json.dumps(scores, indent=2) + "\n")

fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#10161f")
text_color = "#d7e2f0"
fig.text(0.08, 0.93, "Pulse-width arpeggio", fontsize=23, weight="bold", color="white")
fig.text(0.08, 0.889, "112 BPM  /  FOUR-BAR PHRASE", fontsize=10, color=text_color, weight="bold")
samples = n
freqs, times, a = spectrogram(ref[:samples], 2048)
_, _, b = spectrogram(replica[:samples], 2048)
peak = max(abs(a).max(), abs(b).max())

for spec, (left, bottom, width, height), title, color in [
    (a, (0.08, 0.567, 0.88, 0.259), "REFERENCE", "#78dfcd"),
    (b, (0.08, 0.242, 0.88, 0.259), "CODE SYNTH", "#ffd18b"),
]:
    ax = fig.add_axes([left, bottom, width, height])
    fig.text(left, bottom + height + 0.014, title, color=color, fontsize=11, weight="bold")
    ax.pcolormesh(
        times,
        freqs,
        20 * np.log10(abs(spec) / peak + 1e-8),
        shading="auto",
        vmin=-61,
        vmax=0,
        cmap="magma",
    )
    ax.set_yscale("log")
    ax.set(xlim=(0, PERIOD), ylim=(120, 8000))
    ax.set_yticks([200, 500, 1000, 2000, 4000, 8000], ["200", "500", "1k", "2k", "4k", "8k"])
    ax.yaxis.set_minor_locator(NullLocator())
    for i in range(1, 4):
        ax.axvline(i * PERIOD / 4, color="white", alpha=0.25, linewidth=0.8)
    ax.set_xticks([])
    ax.tick_params(length=0, labelsize=9, colors=text_color, pad=7)
    for edge in ax.spines.values():
        edge.set_visible(False)
ax = fig.add_axes([0.08, 0.08, 0.88, 0.105], facecolor="#192433")
for i, note in enumerate(NOTES):
    ax.broken_barh(
        [(i * STEP, STEP * 0.92)],
        (note - 0.33, 0.66),
        facecolors=["#74ceba", "#8daee0", "#ffc785", "#bcade8"][i // 16],
    )
ax.set(xlim=(0, PERIOD), ylim=(51.5, 73.5), yticks=[])
for i, name in enumerate(("Am", "F", "C", "G")):
    if i:
        ax.axvline(i * PERIOD / 4, color="white", alpha=0.3)
    ax.text(
        (i + 0.04) * PERIOD / 4, 71.7, name, color=text_color, fontsize=10, weight="bold", va="top"
    )
ax.set_xticks(np.linspace(0, PERIOD, 5), ["0 s", "2.14", "4.29", "6.43", "8.57 s"])
ax.tick_params(length=0, labelsize=10, colors=text_color, pad=7)
for edge in ax.spines.values():
    edge.set_visible(False)
fig.text(0.08, 0.199, "RECOVERED NOTES", color=text_color, fontsize=10, weight="bold")
fig.savefig("Pulse-Spectrogram.png")


def variable_length(value):
    parts = [value & 127]
    value >>= 7
    while value:
        parts.insert(0, (value & 127) | 128)
        value >>= 7
    return bytes(parts)


midi = bytearray(b"\x00\xff\x51\x03" + round(60_000_000 / BPM).to_bytes(3, "big"))
midi += bytes((0, 255, 88, 4, 4, 2, 24, 8))
for i, note in enumerate(NOTES):
    midi += variable_length(10 if i else 0) + bytes((0x90, note, 92))
    midi += variable_length(110) + bytes((0x80, note, 0))
midi += b"\x0a\xff\x2f\x00"
Path("Pulse-Notes.mid").write_bytes(
    b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(midi)) + midi
)
