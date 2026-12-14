from synth import *
from scipy import signal
from scipy.io import wavfile
from pathlib import Path
import json


def read(f):
    s, x = wavfile.read(Path("ref") / (f + ".wav"))
    x = x.astype(float)
    if x.ndim > 1:
        x = x.mean(1)
    if s != R:
        x = signal.resample_poly(x, R // s, 1)
    return x


def refs():
    return [
        read("melody"),
        read("000_011112-bassline"),
        sequence(bass, lambda name, n: read("m" + name)[:n]),
        sequence(lead, lambda name, n: read("p" + name)[:n]),
    ]


def rms(x):
    return np.mean(x * x) ** 0.5


def spec(x, n):
    return abs(signal.stft(x, R, nperseg=n, noverlap=3 * n // 4)[2])


def audible(x):
    return signal.sosfiltfilt(signal.butter(4, 20, btype="highpass", fs=R, output="sos"), x)


def score(x, y):
    x, y = x / rms(x), y / rms(y)
    scores = []
    for n in [512, 2048, 8192]:
        a, b = spec(x, n), spec(y, n)
        scores.append(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return np.round(scores, 5).tolist()


def baseline(i, n):
    if i < 2:
        return tone([130.81, 261.624][i], np.arange(n) / R)
    return sequence(
        [bass, lead][i - 2], lambda name, n: tone(hz(name) / (2 if i == 2 else 1), np.arange(n) / R)
    )


if __name__ == "__main__":
    results = {}
    ab = []
    for i, (name, x, y) in enumerate(zip(names, refs(), render())):
        assert len(x) == len(y)
        raw = score(x, y)
        x, y = audible(x), audible(y)
        results[name] = {
            "raw": raw,
            "patch": score(x, y),
            "sine": score(x, audible(baseline(i, len(x)))),
        }
        for z in (x, y):
            ab.extend([z / rms(z), np.zeros(round(R * 0.38))])
        ab.append(np.zeros(round(R * 0.5)))
    for prefix, train, voice, div in [("m", "C3", moog, 2), ("p", "A3", pluck, 1)]:
        for file in sorted(Path("ref").glob(prefix + "??.wav")):
            key = file.stem[1:]
            x = read(file.stem)[: round(R * 0.27)]
            y = voice(hz(key) / div, np.arange(len(x)) / R)
            results[file.stem + (" fit" if key == train else " transfer")] = score(
                audible(x), audible(y)
            )
    print(results)
    Path("scores.json").write_text(json.dumps(results, indent=2))
    save("Listen.wav", np.concatenate(ab))
