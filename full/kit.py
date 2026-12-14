"""Drum voices and the pumping bass. All time arguments are in seconds."""

import numpy as np
from scipy import signal

R = 44100
B = 21000
BAR = 4 * B
TAU = 2 * np.pi
rng = np.random.default_rng(127)


def clock(seconds):
    return np.arange(round(seconds * R)) / R


def noise(t, low, high):
    sos = signal.butter(3, [low, high], btype="bandpass", fs=R, output="sos")
    y = signal.sosfilt(sos, rng.normal(size=len(t)))
    return y / y.std()


def kick():
    t = clock(0.29)
    freq = 47.6 + 110 * np.exp(-t / 0.017) + 330 * np.exp(-t / 0.0035) + 6 * np.exp(-t / 0.08)
    phase = TAU * np.cumsum(freq) / R
    amp = np.interp(
        t,
        [0, 0.002, 0.024, 0.060, 0.106, 0.142, 0.18, 0.203, 0.225, 0.251],
        [0, 0.49, 0.56, 0.51, 0.36, 0.33, 0.45, 0.40, 0.22, 0],
    )
    core = np.sin(phase) + 0.135 * np.sin(2 * phase + 0.18) * np.exp(-t / 0.081)
    click = noise(t, 2000, 11900) * 0.19 * np.exp(-t / 0.005)
    return 0.85 * np.tanh(1.34 * core * amp) + click


def clap():
    t = clock(0.31)
    multi = sum(
        np.exp(-np.maximum(0, t - on) / 0.009) * (t >= on) for on in [0, 0.009, 0.016, 0.024]
    )
    return (
        0.092 * noise(t, 950, 5800) * multi
        + 0.045 * noise(t, 1400, 8600) * np.exp(-t / 0.068)
        + 0.043 * np.sin(TAU * 196 * t) * np.exp(-t / 0.041)
    )


def hat(long):
    t = clock(0.25)
    metal = sum(np.sign(np.sin(TAU * f * t)) for f in [3473, 4833, 6173, 7230, 9109, 11093])
    fizz = noise(t, 6200, 16300) + 0.13 * metal
    return (
        fizz
        * (0.106 if long else 0.054)
        * np.exp(-t / (0.052 if long else 0.017))
        * np.minimum(1, t / 0.0015)
    )


def snare():
    t = clock(0.18)
    return 0.13 * np.sin(TAU * (182 * t + 1.34 * (1 - np.exp(-t / 0.014)))) * np.exp(
        -t / 0.045
    ) + 0.092 * noise(t, 700, 9700) * np.exp(-t / 0.047)


def bass(note, beats=1):
    t = np.arange(round(beats * B)) / R
    f = 440 * 2 ** ((note - 69) / 12)
    phase = TAU * f * t
    saw = sum(np.sin(k * phase) / k for k in range(1, 12))
    wide = sum(np.sin(k * phase * 1.006) / k for k in range(1, 8))
    y = 0.18 * np.sin(phase) + 0.147 * saw + 0.051 * wide
    pump = np.interp(
        t * R / B,
        [0, 0.2, 0.38, 0.49, 0.54, 0.75, 0.92, 1],
        [0, 0.01, 0.18, 0.75, 1, 0.95, 0.83, 0],
    )
    return np.tanh(1.08 * y) * pump


def crash():
    t = clock(2.7)
    return (
        (0.062 * noise(t, 2500, 14900) + 0.026 * noise(t, 900, 9000))
        * np.exp(-t / 0.64)
        * np.minimum(1, t / 0.004)
    )
