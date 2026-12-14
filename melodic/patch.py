"""Reconstruct the pulse-width arpeggio using a shared synthesizer patch."""

import numpy as np
from scipy import signal
from scipy.io import wavfile

BPM = 112
STEP = 60 / BPM / 4
# Four bars, each with the same arpeggio shape. Reading pitches from the
# audio revealed the voicings of A minor, F major, C major and G major.
CHORDS = [(57, 60, 64, 69), (53, 57, 60, 65), (60, 64, 67, 72), (55, 59, 62, 67)]
PATTERN = (0, 1, 2, 3, 2, 1) * 3
NOTES = np.array([chord[i] for chord in CHORDS for i in PATTERN[:16]])
PERIOD = STEP * len(NOTES)


def hz(note):
    return 440 * 2 ** ((note - 69) / 12)


# Glide, gate, oscillator mix, pulse modulation, and filter controls.
PARAMS = [
    # Glide and vibrato
    0.0213910005,
    -0.00274125505,
    1.0366051,
    1.15486702,
    2.59630788,
    1.35562933,
    -1.43223161,
    # Amplitude envelope
    0.00115871585,
    0.0696633251,
    0.135491026,
    0.0942286345,
    # Pulse width and LFOs
    0.353426843,
    0.00164571655,
    1.7026777,
    -2.22376035,
    0.000922069457,
    2.18737679,
    -6.25346435,
    # Oscillator balance and low-pass filter
    0.494779192,
    0.0683989187,
    6583.2975,
    3.68577404,
    0.00421658657,
    0.885012855,
    6.58669208,
    # Echo and sub oscillator
    0.0639615382,
    0.0541796068,
    0.4927133,
    0.00121959281,
]


def voice(t, sr, params=PARAMS, held_sine=False):
    (
        glide,
        offset,
        glide_amount,
        tuning,
        vibrato,
        vib_rate,
        vib_phase,
        attack,
        release,
        gate,
        decay,
        duty,
        depth,
        pwm_rate,
        pwm_phase,
        duty2,
        pwm_rate2,
        pwm_phase2,
        saw,
        fundamental,
        cutoff,
        slope,
        sweep,
        sweep_rate,
        sweep_phase,
        wet,
        delay,
        feedback,
        sub,
    ) = params
    i = np.floor((t - offset) / STEP).astype(int)
    age = t - offset - i * STEP
    note = NOTES[i % len(NOTES)]
    previous = NOTES[(i - 1) % len(NOTES)]
    bend = (previous - note) * glide_amount * np.exp(-age / glide)
    pitch = note + bend + (tuning + vibrato * np.sin(2 * np.pi * vib_rate * t + vib_phase)) / 100
    if held_sine:
        pitch = note
    phase = 2 * np.pi * np.cumsum(hz(pitch)) / sr
    # Mix a pulse with a saw. The harmonic representation avoids aliasing.
    width = np.clip(
        duty
        + depth * np.sin(2 * np.pi * pwm_rate * t + pwm_phase)
        + duty2 * np.sin(2 * np.pi * pwm_rate2 * t + pwm_phase2),
        0.09,
        0.91,
    )
    cutoff = cutoff * np.exp(sweep * np.sin(2 * np.pi * sweep_rate * t + sweep_phase))
    cutoff = cutoff * (1.15 + 0.35 * np.exp(-age / 0.04))
    env = (1 - np.exp(-age / attack)) * (0.79 + 0.21 * np.exp(-age / decay))
    env *= np.exp(-np.maximum(0, age - gate) / release)
    # Suppress the synthetic boundary at each retrigger while preserving glide.
    env = 0.27 + 0.73 * env
    if held_sine:
        return np.sin(phase) * env
    output = np.zeros_like(t)
    for k in range(1, 25):
        filter_gain = 1 / np.sqrt(1 + (k * hz(pitch) / cutoff) ** (2 * slope))
        band_limit = np.clip((0.475 * sr - k * hz(pitch)) / (0.05 * sr), 0, 1)
        pulse = 2 * np.sin(np.pi * k * width) * np.cos(k * (phase - np.pi * width)) / np.pi
        ramp = -np.sin(k * phase) / np.pi
        output += (pulse * (1 - saw) + saw * ramp) * filter_gain * band_limit / k
    output += fundamental * np.sin(phase) + sub * np.sin(phase / 2)
    return output * env


def render(sr=44100, params=PARAMS, held_sine=False):
    samples = round(PERIOD * sr)
    t = np.arange(samples) / sr
    dry = voice(t, sr, params, held_sine)
    if held_sine:
        return dry
    wet, delay, feedback, _ = params[-4:]
    mix = dry.copy()
    for repeat in range(1, 5):
        shift = round(sr * delay * repeat)
        mix += wet * feedback ** (repeat - 1) * np.roll(dry, shift)
    # A short fade makes the boundary join cleanly on repeated playback.
    fade = round(0.0015 * sr)
    mix[:fade] *= np.linspace(0, 1, fade)
    mix[-fade:] *= np.linspace(1, 0, fade)
    return mix


if __name__ == "__main__":
    audio = render()
    wavfile.write(
        "Pulse-Reconstruction.wav",
        44100,
        np.round(audio / max(abs(audio)) * 0.95 * 32767).astype(np.int16),
    )
