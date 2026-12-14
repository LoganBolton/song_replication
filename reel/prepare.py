"""Rebuild the intermediate audio from the synth and a sparse optimizer trace."""

import sys
from pathlib import Path
import numpy as np
from scipy.io import wavfile

sys.path[:0] = ["../levels", "../full"]
from Levels import score, components, GAINS, STEP, LENGTH
import kit

B = 84000
gains = np.load("fit-trace.npz")["gains"]
raw = np.zeros((len(gains), LENGTH, 2))
pieces = np.zeros((4, LENGTH, 2))
layers = {k: np.zeros((LENGTH, 2)) for k in ["lead", "keys", "echo", "air"]}
start = 0
for (i, role, n), weights in zip(score(), GAINS, strict=True):
    parts = np.array(list(components(i, role, n)))
    size = len(parts)
    assert size == len(weights)
    # Sum the same note with the optimizer's gains at each checkpoint.
    block = (gains[:, start : start + size] @ parts.reshape(size, -1)).reshape(len(gains), -1, 2)
    raw[:, i * STEP : (i + 1) * STEP] += block[:, :STEP]
    nxt = (i + 1) % 32
    raw[:, nxt * STEP : (nxt + 1) * STEP] += block[:, STEP:]
    start += size
    ix = (i * STEP + np.arange(2 * STEP)) % LENGTH
    layers[role][ix] += 0.022 * parts.sum(0)
    if role == "lead":
        # The pitch dives prepend three extra components.
        for j, w in enumerate(parts):
            k = j - (size - 21)
            category = (
                0
                if k == 4
                else 1 if 14 <= k <= 18 else 2 if k in [5, 6, 7, 8, 9, 10, 11, 12, 20] else 3
            )
            pieces[category, ix] += 0.022 * w
assert start == gains.shape[1]
assert np.allclose(pieces.sum(0), layers["lead"])
np.save("components.npy", pieces)
np.save("layers.npy", np.stack(list(layers.values())).astype("f"))
np.save("raw.npy", raw.astype("f"))


def norm(a, r):
    return r * a / a.std()


def cut(name, bar, n):
    return (
        wavfile.read("../full/render/" + name + ".wav", mmap=True)[1][
            B * bar : B * (bar + n)
        ].astype(float)
        / 32768
    )


# Interpolate between checkpoints and keep their playback levels consistent.
position = np.interp(
    np.linspace(0, 1, LENGTH), [0, 0.09, 0.86, 1], [0, 0, len(raw) - 1, len(raw) - 1]
)
fit = sum(norm(z, 0.177) * np.clip(1 - abs(position - j), 0, 1)[:, None] for j, z in enumerate(raw))
parts = [0.98 * np.tanh(1.34 * fit)]
sounds = [kit.kick(), kit.hat(True), kit.clap()]
tracks = np.zeros((3, B))
for j, z in enumerate(sounds):
    z = z / abs(z).max() * [0.76, 0.42, 0.68][j]
    for k in ([0, 1, 2, 3] if j == 0 else [0.5, 1.5, 2.5, 3.5] if j == 1 else [1, 3]):
        pos = round(k * 21000)
        n = min(B - pos, len(z))
        tracks[j, pos : pos + n] += z[:n]
    solo = np.zeros(B)
    for k in range(4):
        solo[k * 21000 : k * 21000 + len(z)] = z
    parts.append(np.column_stack([solo, solo]))
np.save("tracks.npy", tracks)
kitmix = np.tile(tracks.sum(0), 2)
parts.append(np.column_stack([kitmix, kitmix]))
parts.append(norm(cut("Vowels", 44, 4), 0.149))
parts.append(0.98 * np.tanh(1.34 * norm(cut("Levels-Full", 12, 4), 0.25)))
for z in parts:
    z[:145] *= np.linspace(0, 1, 145)[:, None]
    z[-145:] *= np.linspace(1, 0, 145)[:, None]
wavfile.write("demonstrations.wav", 44100, np.int16(np.clip(np.vstack(parts), -1, 1) * 32767))
