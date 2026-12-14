"""Physical and additive voices for the instrumental arrangement."""

from kit import *


def pitch(n):
    return 440 * 2 ** ((n - 69) / 12)


def fade(t, attack, release):
    return np.minimum(1, t / attack) * np.minimum(1, t[::-1] / release)


def strings(n, duration, seed, attack=0.19):
    t = clock(duration + 0.32)
    gen = np.random.default_rng(seed)
    f = pitch(n)
    out = np.zeros((len(t), 2))
    for i, c in enumerate([-13, -4, 3, 11]):
        angle = TAU * f * t * 2 ** (c / 1200) + gen.random() * TAU
        angle += 0.16 * np.sin(TAU * (4.5 + 0.3 * gen.random()) * t + gen.random() * TAU)
        # Smoothed sawtooth section with gently changing bow pressure.
        voice = np.arctan2(0.89 * np.sin(angle), 1 - 0.89 * np.cos(angle))
        out[:, i % 2] += voice
        out[:, 1 - i % 2] += 0.21 * voice
    env = fade(t, attack, 0.42) * (0.86 - 0.15 * np.cos(TAU * t * 0.7))
    return out * env[:, None] * 0.062


def piano(n, duration):
    f = pitch(n)
    t = clock(duration + 0.23)
    part = np.zeros_like(t)
    for k, level in enumerate([1, 0.52, 0.27, 0.22, 0.105, 0.092, 0.046, 0.035, 0.025], 1):
        phase = TAU * f * k * t * np.sqrt(1 + 0.00012 * k * k)
        part += (
            level * (np.sin(phase) + 0.5 * np.sin(1.002 * phase)) * np.exp(-t * (1.35 + 0.71 * k))
        )
    return 0.072 * part * fade(t, 0.0025, 0.25)


def vowel(n, seconds, shape, bend=0):
    # A glottal oscillator through moving resonances. Each note is wordless.
    t = clock(seconds)
    vowels = {
        "o": (490, 880, 2430),
        "a": (810, 1270, 2820),
        "e": (510, 1870, 2690),
        "i": (340, 2200, 3010),
        "u": (385, 960, 2410),
        "eh": (650, 1640, 2660),
    }
    f = pitch(n) * 2 ** (
        (
            bend * np.exp(-t / 0.047)
            + 0.145 * np.sin(5.6 * TAU * t) * np.minimum(1, t / 0.19)
            - 0.12 * (t / seconds) ** 5
        )
        / 12
    )
    p = TAU * np.cumsum(f) / R
    out = np.zeros(len(t))
    for k in range(1, 19):
        amp = 0.07 / k
        for center, width, gain in zip(vowels[shape], [126, 177, 250], [1, 0.55, 0.38]):
            amp = amp + gain * np.exp(-0.5 * ((k * f - center) / width) ** 2)
        out += np.sin(k * p + 0.11 * k) * amp / (k**0.27)
    out += 0.042 * noise(t, 1300, 7700) * np.exp(-t / 0.083)
    env = fade(t, min(0.044, seconds * 0.22), min(0.11, seconds * 0.34))
    return out / max(0.2, np.sqrt(np.mean(out**2))) * env * (0.86 + 0.14 * np.sin(4.8 * TAU * t))


# Time from the downbeat, duration, pitch, vowel, scoop in semitones, dynamic.
MELODY = [
    (-0.045, 0.78, 68, "o", -2.2, 1),
    (0.69, 0.49, 66, "o", 0.6, 0.94),
    (1.15, 0.45, 66, "a", -0.45, 0.94),
    (1.57, 0.23, 63, "e", 0.07, 0.68),
    (1.76, 0.24, 66, "i", -1, 0.62),
    (1.97, 1.05, 61, "eh", 1.5, 0.94),
    (3.03, 0.19, 66, "u", -0.8, 0.67),
    (3.26, 0.19, 68, "a", -1, 0.63),
    (3.49, 0.18, 64, "e", -0.4, 0.62),
    (3.68, 0.37, 61, "i", -0.6, 0.81),
    (4.05, 0.68, 61, "o", -0.7, 0.8),
    (5.40, 0.19, 68, "e", -0.5, 0.52),
    (5.56, 0.18, 66, "e", 0.1, 0.48),
    (5.72, 0.32, 64, "a", 0.25, 0.41),
    (5.94, 0.18, 68, "e", -0.5, 0.32),
    (6.12, 0.20, 66, "o", 0.25, 0.24),
    (6.30, 0.38, 64, "a", 0.5, 0.20),
    (8.04, 0.21, 71, "a", -1, 0.8),
    (8.28, 0.16, 68, "e", 0.5, 0.67),
    (8.46, 0.49, 71, "e", -0.55, 0.97),
    (8.96, 0.44, 68, "a", 0.6, 0.95),
    (9.40, 0.40, 73, "i", -1.7, 1.10),
    (9.79, 0.31, 71, "e", 0.3, 0.97),
    (10.09, 0.19, 68, "o", 0.21, 0.82),
    (10.26, 0.18, 66, "o", 0.35, 0.73),
    (10.45, 0.18, 64, "e", 0.4, 0.62),
    (10.62, 0.24, 61, "a", 1, 0.77),
    (10.87, 0.18, 64, "e", 0.5, 0.67),
    (11.11, 0.21, 61, "e", -0.4, 0.63),
    (11.32, 0.20, 64, "u", -0.8, 0.62),
    (11.55, 0.16, 66, "a", -0.5, 0.65),
    (11.74, 0.28, 61, "e", 0.6, 0.68),
    (12.05, 0.18, 68, "a", 0.4, 0.58),
    (12.23, 0.23, 66, "u", 0.25, 0.62),
    (12.45, 0.51, 64, "i", 0.3, 0.79),
    (12.92, 0.24, 66, "e", -0.6, 0.74),
    (13.12, 0.55, 61, "o", -0.6, 0.89),
    (13.69, 0.24, 61, "a", -0.35, 0.82),
    (13.92, 0.26, 68, "eh", -0.55, 0.58),
    (14.17, 0.51, 64, "a", 0.42, 0.43),
]
