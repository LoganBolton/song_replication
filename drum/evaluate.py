from drums import *
import matplotlib.pyplot as plt
from scipy.io import wavfile
import json


def read(file):
    sr, y = wavfile.read(file)
    assert sr == R and len(y) == N
    y = signal.sosfiltfilt(
        signal.butter(4, 20, fs=R, btype="highpass", output="sos"), y.astype(float)
    )
    return y / np.std(y)


def stft(y, n):
    return abs(signal.stft(y, R, nperseg=n, noverlap=n * 3 // 4)[2])


def cosine(a, b):
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


x, y = read("loop_amen.wav"), read("Break.wav")
gain = 0.94 / max(abs(x).max(), abs(y).max())
write("Drum-AB.wav", gain * np.concatenate([np.tile(z, 2) for z in (x, y, x, y)]))
metrics = {}
for n in [512, 2048, 8192]:
    a, b = stft(x, n), stft(y, n)
    freq = np.fft.rfftfreq(n, 1 / R)
    for label, mask in [
        ("Full", freq >= 0),
        ("Below 350 Hz", freq < 350),
        ("350 Hz to 2 kHz", (freq >= 350) & (freq < 2000)),
        ("Above 2 kHz", freq >= 2000),
    ]:
        metrics.setdefault(label, []).append(cosine(a[mask], b[mask]))
for k, v in metrics.items():
    print(k, np.mean(v))
open("metrics.json", "w").write(json.dumps(metrics, indent=2))
fig = plt.figure(figsize=(12.8, 7.2), facecolor="#10151e", dpi=100)


def label(x, y, s, c="white", size=14):
    fig.text(x, y, s, color=c, fontsize=size, weight="bold")


label(0.085, 0.915, "AMEN BREAK", size=25)
label(0.365, 0.921, "137 BPM    /    ONE BAR", "#aebed3", 13)
a, b = stft(x, 2048), stft(y, 2048)
peak = max(a.max(), b.max())
for m, base, title, c in [
    (a, 0.516, "01    REFERENCE", "#71e7db"),
    (b, 0.10, "02    CODE SYNTH", "#ffc777"),
]:
    ax = fig.add_axes([0.085, base, 0.86, 0.313])
    label(0.085, base + 0.329, title, c, 13)
    ax.pcolormesh(
        np.linspace(0, 1, m.shape[1]),
        np.fft.rfftfreq(2048, 1 / R),
        20 * np.log10(m / peak + 1e-8),
        vmin=-58,
        vmax=0,
        cmap="magma",
        shading="auto",
    )
    ax.set_yscale("log")
    ax.set_ylim(35, 16900)
    ax.set_yticks(
        [60, 125, 250, 500, 1000, 2000, 4000, 8000, 16000],
        ["60", "125", "250", "500", "1k", "2k", "4k", "8k", "16k"],
    )
    ax.set_xticks(np.arange(4) / 4, ["1", "2", "3", "4"] if base < 0.5 else [""] * 4)
    ax.tick_params(colors="#bacadb", which="both", length=0, pad=6, labelsize=10)
    ax.grid(axis="x", color="white", alpha=0.28)
    for sp in ax.spines.values():
        sp.set_visible(False)
label(
    0.085,
    0.023,
    "BEATS    /    FREQUENCY IN Hz    /    SHARED LEVEL SCALE   −58 TO 0 dB",
    "#acbdd0",
    10,
)
fig.savefig("Drum-Spectra.png")
