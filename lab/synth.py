"""Standalone synthesizer. Only NumPy and the standard library required."""

import numpy as np
import wave

R = 44100
TAU = 2 * np.pi


def tone(f, t, phase=0):
    return np.sin(TAU * f * t + phase)


def hit(f, t):
    # Closely spaced oscillators beat through a decaying Gaussian envelope.
    body = np.exp(-((t / 0.69) ** 3)) * np.cos(TAU * 0.595 * t)
    bell = np.exp(-((t / 0.303) ** 1.52))
    return (
        0.52 * body * tone(f, t)
        + 0.1 * body * tone(3 * f, t, 1)
        + 0.41 * bell * tone(4 * f, t, 0.3)
        + np.exp(-((t / 0.393) ** 2)) * (0.071 * tone(9.07 * f, t) + 0.044 * tone(12 * f, t))
    )


def swell(f, t):
    u = np.minimum(t, 9.93338 - t).clip(0)
    a = np.sin(np.pi * u / 9.93338)
    return (
        0.44 * (0.7 * a + 0.3 * np.minimum(1, u / 3.7)) * tone(4 * f, t)
        + 0.125 * np.minimum(1, u / 2) * tone(2 * f, t + 0.0007 * tone(0.78, t))
        + 0.031 * np.minimum(1, u / 1.6) * tone(f, t + 0.005 * tone(1.34, t))
        + 0.034 * np.clip((u - 1.7) / 1.5, 0, 1) * tone(6 * f, t)
        + 0.069
        * np.maximum(0, np.cos((u - 4.967) * 0.94)) ** 2
        * tone(12 * f, t + 0.0002 * tone(2, t))
    )


def moog(f, t):
    # Stacked octave oscillators with small tuning offsets and filtered overtones
    x = np.zeros_like(t)
    for k in range(1, 65):
        if k * f > 16000:
            break
        gain = (1 if k == 1 else 0.56 if k % 2 else 0.9 if k == 2 else 0.56) / k
        ratio = 1 if k % 2 else 1.002
        x += (
            gain
            * tone(f * k * ratio, t, -0.04 * k if k % 2 else np.pi + 0.1 * k)
            / (1 + (k * f / 1270) ** 4) ** 0.5
        )
        if k % 4 == 0:
            x += 1.32 / k * tone(f * k * 1.0067, t, 0) / (1 + (k * f / 1450) ** 4) ** 0.5
    return x


def pluck(f, t):
    # Pitch scoop, two decay rates, short low knock and pick noise
    v = (t - 0.013).clip(0)
    p = TAU * f * (1.009 * v - 0.0011 * (1 - np.exp(-v / 0.095)) + 0.00011 * tone(6, v))
    a = 1 - np.exp(-v / 0.014)
    y = a * (
        (0.65 * np.exp(-((v / 0.097) ** 2)) + 0.277 * np.exp(-((v / 0.45) ** 2))) * np.sin(p)
        + 0.12 * np.exp(-((v / 0.41) ** 2)) * np.sin(2 * p + 0.4)
        + 0.056 * np.exp(-((v / 0.37) ** 2)) * np.sin(3 * p + 2)
    )
    knock = 0.23 * np.exp(-t / 0.083) * tone(68, t)
    noise = np.random.default_rng(27).normal(size=len(t))
    return y + knock + 0.064 * np.exp(-t / 0.037) * noise


# (note name, start in sixteenths, gate in sixteenths)
bass = [
    ("C3", 0, 3),
    ("G2", 3, 1),
    ("G3", 5, 2),
    ("C4", 7, 1),
    ("C3", 8, 3),
    ("C2", 11, 2),
    ("G2", 14, 2),
]
lead = [
    ("A3", 0, 3),
    ("C3", 3, 2),
    ("F3", 5, 2),
    ("A3", 7, 3),
    ("D4", 10, 2),
    ("B3", 12, 2),
    ("F3", 14, 2),
]


def hz(name):
    return 440 * 2 ** (
        (12 * (int(name[1]) - 4) + dict(A=0, B=2, C=-9, D=-7, F=-4, G=-2)[name[0]]) / 12
    )


def gate(x):
    t = np.arange(len(x)) / R
    return x * np.minimum(1, t / 0.002) * np.minimum(1, t[::-1] / 0.014)


def sequence(score, voice, bpm=110):
    step = R * 15 / bpm
    out = np.zeros(round(16 * step))
    for name, start, n in score:
        i, j = round(start * step), round((start + n) * step)
        out[i:j] += gate(voice(name, (j - i)))
    return out


def render():
    return [
        hit(130.81, np.arange(55418) / R),
        swell(65.406, np.arange(438062) / R),
        sequence(bass, lambda name, n: moog(hz(name) / 2, np.arange(n) / R)),
        sequence(lead, lambda name, n: pluck(hz(name), np.arange(n) / R)),
    ]


def save(path, x):
    with wave.open(path, "wb") as w:
        w.setparams((1, 2, R, 0, "NONE", "NONE"))
        w.writeframes((x / np.max(abs(x)) * 31000).astype("<i2").tobytes())


names = ["Chime", "Swell", "Moog", "Pluck"]
if __name__ == "__main__":
    for name, x in zip(names, render()):
        save(name + ".wav", x)
