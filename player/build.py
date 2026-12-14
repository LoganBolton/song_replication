import numpy as np, base64, json, subprocess
from scipy import signal
from scipy.io import wavfile
from pathlib import Path

R = 44100


def load(name):
    sr, x = wavfile.read("../full/" + name + ".wav")
    return signal.sosfiltfilt(
        signal.butter(4, 20, fs=R, btype="highpass", output="sos"), x.astype(float) / 32768, axis=0
    )


radio = load("radio")
ext = load("1440787349")
synth = load("render/Levels-Full")
# Alignment measured by correlation. The instrumental edit skips eight bars.
offset = round(83.1882 * R)
skip = 8 * 84000
first = round(86.1 * R)
second = 60 * 84000
limit = 82 * 84000
ref = radio[:first].copy()


def append(x, y, fade):
    u = np.linspace(0, 1, fade)[:, None]
    return np.vstack([x[:-fade], x[-fade:] * (1 - u) + y[:fade] * u, y[fade:]])


ref = append(ref, ext[first - offset - 1102 : second - offset], 1102)
ref = append(ref, ext[second - offset + skip - 441 : limit - offset + skip], 441)
assert len(ref) == limit
# Smooth four-bar gain adjustment for the reference.
anchors = np.arange(0, len(ref), 4 * 84000)
g = np.array([np.std(synth[i : i + 336000]) / np.std(ref[i : i + 336000]) for i in anchors])
ref *= np.interp(np.arange(len(ref)), anchors + 168000, np.clip(g, 0.65, 1.5))[:, None]
gain = 0.91 / max(abs(ref).max(), abs(synth).max())


def encode(x, filename):
    wavfile.write(filename + ".wav", R, np.int16(x * gain * 32767))
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            filename + ".wav",
            "-b:a",
            "192k",
            filename + ".mp3",
        ],
        check=True,
    )
    return base64.b64encode(Path(filename + ".mp3").read_bytes()).decode()


def peaks(x):
    return (
        np.round(np.sqrt(np.mean(x[: len(x) // 1050 * 1050].reshape(-1, 2100) ** 2, axis=1)) * 100)
        .astype(int)
        .tolist()
    )


a = encode(ref, "a")
b = encode(synth, "b")
Path("data.json").write_text(json.dumps([a, b]))
Path("wave.json").write_text(json.dumps([peaks(ref), peaks(synth)]))
print(len(ref) / R, len(synth) / R, gain)
