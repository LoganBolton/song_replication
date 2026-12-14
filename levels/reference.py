"""Slice the local instrumental preview using the measured downbeat."""

from scipy.io import wavfile
from scipy import signal
import numpy as np
from Levels import RATE, LENGTH, save

rate, samples = wavfile.read("p3.wav")
if rate != RATE or samples.dtype != np.int16 or samples.ndim != 2 or samples.shape[1] != 2:
    raise ValueError("Expected stereo 44.1 kHz PCM16")
start = round(0.7345 * rate)
clip = samples[start : start + LENGTH].astype(float) / 32768
if len(clip) != LENGTH:
    raise ValueError("Preview must contain four complete bars")
sos = signal.butter(4, 20, fs=rate, btype="highpass", output="sos")
save("Levels-Reference.wav", signal.sosfiltfilt(sos, clip, axis=0))
