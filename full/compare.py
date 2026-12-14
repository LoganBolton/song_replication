"""Compare three aligned four-bar excerpts. Requires locally decoded preview WAVs."""

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from pathlib import Path
import json

R = 44100
BAR = 84000
size = 4 * BAR


def load(file):
    sr, a = wavfile.read(file)
    assert sr == R
    return a.astype(np.float32) / 32768


def norm(a):
    y = signal.sosfiltfilt(signal.butter(4, 20, fs=R, btype="highpass", output="sos"), a, axis=0)
    return y / y.std()


def mag(y, n):
    return abs(signal.stft(y.T, R, nperseg=n, noverlap=n * 3 // 4)[2])


def score(x, y):
    out = []
    for n in [512, 2048, 8192]:
        a, b = mag(x, n), mag(y, n)
        out.append(float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))))
    return out


song = load("render/Levels-Full.wav")
radio = load("radio.wav")
extended = load("1440787349.wav")
pairs = [("Hook", 24, radio, 0), ("Drop", 12, radio, 0), ("Vocal break", 44, extended, 83.1882)]
metrics = {}
audio = []
fig, axes = plt.subplots(3, 2, figsize=(12, 7.9), facecolor="#0d1420")
fig.subplots_adjust(left=0.083, right=0.966, top=0.865, bottom=0.084, wspace=0.095, hspace=0.37)
fig.text(0.083, 0.937, "LEVELS", fontsize=23, weight="bold", color="white")
fig.text(0.225, 0.941, "Four-bar comparisons    /    126 BPM", fontsize=12, color="#c4cddb")
fig.text(0.083, 0.89, "REFERENCE", color="#7ce0ca", weight="bold")
fig.text(0.545, 0.89, "SYNTHESIZED", color="#ffc980", weight="bold")
for i, (name, k, target, offset) in enumerate(pairs):
    j = round(k * BAR - R * offset)
    a = norm(target[j : j + size])
    b = norm(song[k * BAR : k * BAR + size])
    metrics[name] = score(a, b)
    audio.extend([a, b])
    if i < 2:
        audio.append(np.zeros((R // 2, 2)))
    mats = [np.linalg.norm(mag(z, 3072), axis=0) for z in [a, b]]
    peak = max(z.max() for z in mats)
    for column, m in enumerate(mats):
        ax = axes[i, column]
        f = np.fft.rfftfreq(3072, 1 / R)
        t = np.linspace(0, size / R, m.shape[1])
        ax.pcolormesh(
            t, f, 20 * np.log10(m / peak + 1e-7), cmap="magma", vmin=-55, vmax=0, shading="auto"
        )
        ax.set_yscale("log")
        ax.set_ylim(33, 14000)
        ax.set_yticks(
            [60, 250, 1000, 4000, 12000],
            ["60", "250", "1k", "4k", "12k"] if column == 0 else [""] * 5,
        )
        ax.tick_params(colors="#bdcadc", length=0, labelsize=9, which="both")
        ax.set_title(
            name if column == 0 else f"{np.mean(metrics[name]):.3f}   spectral cosine",
            color="white",
            fontsize=11,
            loc="left",
        )
        for sp in ax.spines.values():
            sp.set_visible(False)
fig.text(
    0.083,
    0.022,
    "Time in seconds   /   Frequency in Hz   /   Shared scale per pair, −55 to 0 dB",
    color="#c4cddb",
    fontsize=10,
)
fig.savefig("Levels-Comparisons.png", dpi=135)
print({k: np.mean(v) for k, v in metrics.items()})
Path("scores.json").write_text(json.dumps(metrics, indent=2))
mix = np.concatenate(audio)
wavfile.write("Sections.wav", R, np.int16(mix / abs(mix).max() * 30900))
