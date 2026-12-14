from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy import signal
import numpy as np, subprocess, matplotlib, os

R = 44100
a, b = [wavfile.read(f + ".wav")[1].astype(np.float32) / 32768 for f in "ab"]
a, b = a[8 * R :], b[8 * R :]
total = len(b) / R
end = len(a) / R
audio = b.copy()
first = 22 * 21000 - 8 * R
pairs = [(0, first)] + [(first + (6 + i) * R, first + (10 + i) * R) for i in range(0, 140, 10)]
pairs += [(first + 146 * R, first + 150 * R)] if first + 150 * R <= len(a) else []
for i, j in pairs:
    audio[i:j] = a[i:j]
    for point in [i, j]:
        if not point:
            continue
        n = round(0.009 * R)
        q = slice(point - n, point + n)
        u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 2 * n))[:, None]
        if point == i:
            u = 1 - u
        audio[q] = (1 - u) * a[q] + u * b[q]
audio[:600] *= np.linspace(0, 1, 600)[:, None]
wavfile.write("beat.wav", R, np.int16(audio * 30000))
W, H = 1280, 720
FPS = 24
bg = "#0c1018"
muted = "#9daaba"
white = "#f0f4f8"
colors = ["#63e2c0", "#ffb268"]
xs = [82, 694]
w = 540
top = 193
h = 347
fonts = {}


def txt(d, xy, text, size, col=white, bold=False, anchor="la"):
    k = (size, bold)
    if k not in fonts:
        fonts[k] = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
    d.text(xy, text, font=fonts[k], fill=col, anchor=anchor)


def stamp(t):
    t = int(t)
    return f"{t//60}:{t%60:02d}"


def ypos(f):
    return top + h - h * np.log(f / 35) / np.log(16000 / 35)


lut = (matplotlib.colormaps["magma"](np.arange(256))[:, :3] * 255).astype("uint8")


def spec(x, sec):
    pad = 1024
    start = sec * R
    y = np.zeros((10 * R + pad * 2, 2), np.float32)
    lo = max(0, start - pad)
    hi = min(len(x), start + 10 * R + pad)
    if hi > lo:
        y[lo - start + pad : hi - start + pad] = x[lo:hi]
    f, t, z = signal.stft(y.T, R, nperseg=2048, noverlap=2048 - 245, boundary=None, padded=False)
    power = np.mean(abs(z) ** 2, axis=0)
    bins = np.geomspace(16000, 35, h)[:, None] / (R / 2048)
    ix = bins.astype(int)
    z = (1 - (bins - ix)) * power[ix[:, 0]] + (bins - ix) * power[ix[:, 0] + 1]
    db = 10 * np.log10(z + 1e-12)
    return Image.fromarray(lut[np.clip((db + 74) * 255 / 62, 0, 255).astype("uint8")]).resize(
        (w, h), Image.Resampling.LANCZOS
    )


FPS = 30
from pathlib import Path

x = 48
w = 768
h = 228
mid = x + w // 2
tops = [110, 416]
art = (
    Image.open("art1200.jpg").convert("RGB").resize((376, 376), Image.Resampling.LANCZOS)
    if Path("art1200.jpg").exists()
    else None
)
logo = (
    Image.open("open.png")
    .convert("RGBA")
    .getchannel("A")
    .resize((34, 34), Image.Resampling.LANCZOS)
    if Path("open.png").exists()
    else None
)
Y, X = np.ogrid[:720, :1280]
g = np.exp(-(((X - 862) / 316) ** 2) - ((Y - 300) / 350) ** 2)
bg = Image.fromarray(np.uint8([10, 10, 13] + g[:, :, None] * [46, 35, 13]))
gold = "#ffda77"


def base(k, done=False):
    im = bg.copy()
    if art is not None:
        im.paste(art, (860, 122))
    else:
        cover = ImageDraw.Draw(im)
        for radius in range(175, 45, -9):
            cover.ellipse(
                (1048 - radius, 310 - radius, 1048 + radius, 310 + radius),
                outline="#a38b56",
                width=2,
            )
        cover.ellipse((1006, 268, 1090, 352), fill=gold)
        cover.ellipse((1041, 303, 1055, 317), fill="#151515")
    d = ImageDraw.Draw(im)
    for i, top in enumerate(tops):
        sel = i == k
        c = "#fffaf0" if sel else "#919196"
        y = top - 35
        if i and logo is not None:
            im.paste(c, (x, y - 17, x + 34, y + 17), logo)
        else:
            for j, size in enumerate([6, 12, 16, 8, 4]):
                d.rounded_rectangle((x + j * 7, y - size, x + j * 7 + 3, y + size), 1, c)
        txt(d, (x + 48, y), ["Original song", "GPT-6.3 Astra Recreation"][i], 27, c, True, "lm")
        if done and i == 0:
            txt(d, (x + w, y), "Preview ended", 18, c, anchor="rm")
        d.polygon(
            [(mid - 6, top - 8), (mid + 6, top - 8), (mid, top)], fill=gold if sel else "#888888"
        )
    return np.array(im)


bases = [base(0), base(1), base(1, True)]
pics = []
w = 900
for y in (a, b):
    strip = Image.new("RGB", (18000 + 768, h), "#101013")
    for sec in range(0, 200, 10):
        if sec < len(y) / R:
            strip.paste(spec(y, sec), (384 + 90 * sec, 0))
    stop = 384 + round(90 * len(y) / R)
    ImageDraw.Draw(strip).rectangle((stop, 0, strip.width, h), fill="#101013")
    pics.append(
        (
            np.asarray(strip.convert("L").point(lambda v: round(8 + 0.56 * v)).convert("RGB")),
            np.asarray(strip),
        )
    )
w = 768
track = np.pad(audio.mean(axis=1), 2048)
window = np.hanning(4096)
bins = np.unique(np.round(np.geomspace(4, 1500, 58)).astype(int))
n = len(bins) - 1
state = np.zeros(n)
proc = subprocess.Popen(
    [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        "beat.wav",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        "Levels-Beat.mp4",
    ],
    stdin=subprocess.PIPE,
)
for j in range(int(np.ceil(total * FPS))):
    t = j / FPS
    k = 0 if any(i <= t * R < z for i, z in pairs) else 1
    frame = bases[2 if t >= end else k].copy()
    for i, top in enumerate(tops):
        frame[top : top + h, x : x + w] = pics[i][int(k == i)][:, j * 3 : j * 3 + w]
        if i or t < end:
            frame[top : top + h, mid - 1 : mid + 1] = [255, 234, 173] if i == k else [145] * 3
    start = j * 1470
    freq = abs(np.fft.rfft(track[start : start + 4096] * window))
    bars = np.maximum.reduceat(freq[: bins[-1]], bins[:-1])
    level = np.clip((20 * np.log10(bars + 0.001) + 10 + np.linspace(0, 12, n)) / 64, 0, 1)
    state = np.maximum(0.65 * level + 0.35 * state, state - 0.078)
    for m, val in enumerate(state):
        q = 862 + round(371 * m / (n - 1))
        z = 1 + int(val**1.6 * 50)
        frame[561 - z : 562 + z, q : q + 4] = [255, 211, 102]
    proc.stdin.write(frame.data)
    if j % 600 == 0:
        print(t, flush=True)
proc.stdin.close()
assert proc.wait() == 0
