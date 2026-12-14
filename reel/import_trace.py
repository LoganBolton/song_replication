"""Replace the display inputs using a local refit and its matching reference."""

import shutil
import numpy as np
from PIL import Image
from scipy.io import wavfile
from scipy import signal

rate, ref = wavfile.read("../levels/Levels-Reference.wav")
spectrum = np.abs(
    signal.stft(ref.astype(float).mean(1), rate, nperseg=2048, noverlap=1280)[2]
)
rows = spectrum[np.geomspace(410, 2, 100).astype(int)]
pixels = np.clip(1 + 20 * np.log10(rows / rows.max() + 1e-6) / 56, 0, 1)
shutil.copyfile("../levels/refit.npz", "fit-trace.npz")
Image.fromarray(np.uint8(255 * pixels)).save("target.png")
