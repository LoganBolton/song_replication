from evaluate import *
import matplotlib.pyplot as plt
import struct


def delta(t):
    res = [t & 127]
    while t > 127:
        t >>= 7
        res.insert(0, 128 | (t & 127))
    return bytes(res)


def midi_track(title, channel, events):
    data = bytearray(b"\0\xff\x03" + delta(len(title)) + title.encode())
    data += b"\0\xff\x51\x03" + round(60e6 / BPM).to_bytes(3, "big")
    data += b"\0\xff\x58\x04\x04\x02\x18\x08"
    time = 0
    for tick, pitch, vel in sorted(events):
        data += delta(tick - time) + bytes([0x90 + channel, pitch, vel])
        time = tick
    data += delta(32 * 240 - time) + b"\xff\x2f\0"
    return b"MTrk" + struct.pack(">I", len(data)) + data


def write_midi():
    parts = []
    for channel, role in enumerate(["lead", "keys"]):
        events = []
        for i, kind, p in score():
            if kind != role:
                continue
            tick = 240 * i
            events.extend(
                [(tick, p, 105 if i % 2 else 74), (tick + (215 if channel == 0 else 190), p, 0)]
            )
        parts.append(midi_track(role, channel, events))
    Path("Levels-Notes.mid").write_bytes(
        b"MThd" + struct.pack(">IHHH", 6, 1, len(parts), 480) + b"".join(parts)
    )


def spectrum(a):
    f, t, z = signal.stft(a.T, RATE, nperseg=3072, noverlap=3072 - 320)
    return f, t, np.sqrt(np.mean(abs(z) ** 2, axis=0))


write_midi()
a, b = np.split(read("Levels-AB.wav"), 2)
f, t, left = spectrum(a)
_, _, right = spectrum(b)
ceiling = max(left.max(), right.max())
fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#0b1220")
paper = "#eff2fc"
mint = "#6be7cf"
gold = "#ffd182"


def text(x, y, title, sz=11, c=paper):
    fig.text(x, y, title, fontsize=sz, color=c, weight="bold")


text(0.073, 0.92, "LEVELS", 26)
text(0.216, 0.925, "Avicii   /   Instrumental hook     •     126 BPM", 13, "#bdc9e0")
for item, loc, label, color in [
    (left, 0.562, "REFERENCE", mint),
    (right, 0.25, "PYTHON SYNTH", gold),
]:
    ax = fig.add_axes([0.073, loc, 0.878, 0.249])
    text(0.073, loc + 0.016 + 0.249, label, 11, color)
    ax.pcolormesh(
        t, f, 20 * np.log10(item / ceiling + 1e-7), cmap="magma", vmin=-52, vmax=0, shading="auto"
    )
    ax.set_yscale("log")
    ax.set(xlim=(0, LENGTH / RATE), ylim=(80, 14300), xticks=[])
    ax.set_yticks(
        [125, 250, 500, 1000, 2000, 4000, 8000], ["125", "250", "500", "1k", "2k", "4k", "8k"]
    )
    ax.tick_params(which="both", colors="#bdc9e0", length=0, pad=7, labelsize=10)
    for beat in range(1, 16):
        ax.axvline(beat * 60 / BPM, color="white", alpha=0.24 if beat % 4 == 0 else 0.08, lw=1)
    for edge in ax.spines.values():
        edge.set_visible(False)
ax = fig.add_axes([0.073, 0.06, 0.878, 0.12], facecolor="#152238")
for i, role, note in score():
    if role in ("lead", "keys"):
        ax.broken_barh(
            [(i, 0.87 if role == "lead" else 0.78)],
            (note - 0.65, 1.3),
            facecolors=gold if role == "lead" else "#7295bf",
        )
for j, c in enumerate(["C♯m", "E", "B", "A"] * 2):
    i = [0, 4, 8, 11, 16, 20, 24, 27][j]
    ax.axvline(i, color="white", alpha=0.17)
    ax.text(i + 0.12, 78, c, fontsize=9, color=paper, va="top")
ax.set(xticks=[], yticks=[], xlim=(0, 32), ylim=(43, 79))
for edge in ax.spines.values():
    edge.set_visible(False)
text(0.073, 0.196, "LEAD", 10, gold)
text(0.129, 0.196, "+   CHORDS", 10, "#96bde3")
text(0.674, 0.196, "STEREO SPECTRA    /    Hz    /    −52 TO 0 dB", 9, "#bdc9e0")
fig.savefig("Levels-Spectrogram.png")
