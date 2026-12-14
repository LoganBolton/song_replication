import numpy as np, sys, subprocess
from scipy.io import wavfile
from scipy import signal
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageFilter
from functools import lru_cache

sys.path[:0] = ["../levels", "../full"]
from Levels import LEAD, hz, envelope
from voices import MELODY

R = 44100
B = 84000
F = 30
pi = np.pi
tracks = np.load("tracks.npy")
demos = wavfile.read("demonstrations.wav")[1] / 32768
pieces = np.load("components.npy")


def scope(a):
    z = a[1200:1740, 0]
    return z / np.max(abs(z))


layers = np.load("layers.npy")
arr = layers.mean(axis=-1)
pure = np.zeros((4 * B, 2))
for i, n in enumerate(LEAD):
    if n is None:
        continue
    t = np.arange(21000) / R
    pure[(i * 10500 + np.arange(21000)) % (4 * B)] += (
        np.sin(2 * pi * hz(n) * t) * envelope(t, 0.003, 0.081, 0.214, 0.055, 0.62)
    )[:, None]
pure *= 0.132 / pure[: 2 * B].std()
lead = layers[0]
lead = np.tanh(0.169 * lead / lead[: 2 * B].std())
back = layers[1] + layers[3]
stack = layers[0] + back
stack = np.tanh(0.169 * stack / stack[: 2 * B].std())


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def blend(a, b, k, n):
    u = ease((np.arange(len(a)) - k) / n)[:, None]
    return (1 - u) * a + u * b


first = blend(pure, lead, 2 * B, 3900)
first[:350] *= ease(np.arange(350) / 350)[:, None]
second = blend(lead, stack, 2 * B, 3700)
audio = np.vstack([first, second, demos])
for bar in [8, 12, 13, 14, 15, 17, 21]:
    p = bar * B
    count = 4400 if bar in [8, 12, 17, 21] else 1200
    audio[p - count : p] *= ease(np.arange(count)[::-1] / count)[:, None]
    audio[p : p + 450] *= ease(np.arange(450) / 450)[:, None]
    # Let the outgoing sound decay across the beat without moving the next attack.
    tail = audio[p - 8400 : p].copy()
    for lag, gain in [(1390, 0.09), (2330, 0.06), (3820, 0.04)]:
        audio[p - 8400 + lag : p + lag] += (
            tail[:, ::-1] * gain * np.sin(np.linspace(0, pi, len(tail)))[:, None] ** 2
        )
audio[-6500:] *= ease(np.arange(6500)[::-1] / 6500)[:, None]
extended = np.int16(np.clip(audio, -0.998, 0.998) * 32767)
wavfile.write("smooth.wav", R, extended)
trace_data = np.load("fit-trace.npz")
idx = trace_data["iterations"]
gains = trace_data["gains"]
err = trace_data["loss"]


def spec(z):
    a = np.abs(signal.stft(z.mean(1), R, nperseg=2048, noverlap=1280)[2])
    a = a[np.geomspace(410, 2, 100).astype(int)]
    a = np.clip(1 + 20 * np.log10(a / a.max() + 1e-6) / 56, 0, 1)
    return a


orig = np.asarray(Image.open("target.png")) / 255
specs = np.array([spec(y) for y in np.load("raw.npy")])
c = ["#59eed8", "#ffba56", "#b79bff", "#ff738b", "#7abaff", "#e0fb69"]
white = "#f4f5f2"
gray = "#a5aaba"
bg = Image.new("RGB", (1080, 1080), "#0c0e15")
d = ImageDraw.Draw(bg)
for y in range(0, 1080, 36):
    for x in range(0, 1080, 36):
        d.ellipse((x - 1, y - 1, x + 1, y + 1), "#242834")


@lru_cache(None)
def font(sz, mono):
    preferred = ["SpaceGrotesk-Bold.ttf", "DMMono-Regular.ttf"][mono]
    fallback = ["DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"][mono]
    try:
        return ImageFont.truetype(preferred, sz)
    except OSError:
        return ImageFont.truetype(fallback, sz)


def txt(x, y, s, size=32, col=white, m=0):
    f = font(size, m)
    l, b, r, e = f.getbbox(s)
    d.text((x - (l + r) / 2, y - (b + e) / 2), s, font=f, fill=col)


def color(col, k):
    return tuple(int(int(col[i : i + 2], 16) * k) for i in (1, 3, 5))


def rect(x, y, w, h, col, fill="#131821", r=18):
    d.rounded_rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), r, fill, outline=col, width=3)


def node(x, y, w, s, col=white, h=86, sz=31):
    rect(x, y, w, h, color(col, 0.73))
    txt(x, y, s, sz, col)


def circle(x, y, r, col):
    d.ellipse((x - r, y - r, x + r, y + r), col)


def add(x, y, s="+"):
    circle(x, y, 35, white)
    txt(x, y, s, 45, "#10121a")


def path(points, col=white, offset=0):
    pts = np.array(points, dtype=float)
    seg = np.diff(pts, axis=0)
    length = np.linalg.norm(seg, axis=1)
    L = np.r_[0, length.cumsum()]
    d.line(points, fill=color(col, 0.58), width=4, joint="curve")
    v = seg[-1] / length[-1]
    w = np.array([-v[1], v[0]])
    d.polygon(
        [tuple(pts[-1]), tuple(pts[-1] - v * 16 + w * 9), tuple(pts[-1] - v * 16 - w * 9)], fill=col
    )


def wire(x, y, u, v, col=white):
    if x == u or y == v:
        path([(x, y), (u, v)], col)
        return
    a = np.linspace(0, 1, 50)
    path(list(zip(x + (u - x) * a, y + (v - y) * a * a * (3 - 2 * a))), col)


def title(n, t):
    txt(540, 55, "STEP " + str(n), 28, c[0], 1)
    txt(540, 122, t, 61, white, 0)


def code(s):
    rect(540, 972, 950, 94, "#323946", "#151b25")
    txt(540, 972, s, 32, c[0], 1)


def plot(x, y, w, h, z, col, width=4):
    z = np.asarray(z)
    d.line(
        list(zip(np.linspace(x - w / 2, x + w / 2, len(z)), y - z * h / 2)),
        fill=col,
        width=width,
        joint="curve",
    )


def wave(x, y, w, h, data, col, start=0):
    z = np.take(data, np.arange(start, start + 3800), mode="wrap")
    z = z.reshape(100, 38)
    z = np.max(abs(z), axis=1)
    for j, k in enumerate(z):
        X = x - w / 2 + j * w / 99
        hh = max(1, min(1, k) * h / 2)
        d.line((X, y - hh, X, y + hh), col, 3)


def chart(x, y, z, col):
    mat = (z[..., None] * np.array(color(col, 1)) * 0.95 + [8, 10, 15]).clip(0, 255).astype("uint8")
    im.paste(Image.fromarray(mat).resize((346, 128)), (x - 173, y - 64))


def drawaudio(x0, x1, y, h, z, col, scale=None):
    a = np.max(abs(z.reshape(280, -1)), axis=1)
    a /= max(a.max(), 1e-7) if scale is None else scale
    for xx, v in zip(np.linspace(x0, x1, len(a)), a):
        hh = max(1, v**0.72 * h / 2)
        d.line((xx, y - hh, xx, y + hh), col, 2)


def render(j):
    global d, im, q
    q = round(j * R / F)
    u = np.linspace(0, 1, 200)
    im = bg.copy()
    d = ImageDraw.Draw(im)
    t = q / B
    if t < 4:
        title(1, "Build the lead")
        stage = 0 if t < 2 else 4
        count = 32
        pos = t * 8
        dx = 906 / count
        for k, n in enumerate(LEAD[:count]):
            x = 87 + dx * k
            if k % 8 == 0:
                d.line((x, 199, x, 374), "#485261", 2)
            if n:
                y = 358 - (n - 59) * 10
                col = c[0] if k == int(pos) else "#525d74"
                rect(x + dx / 2, y, dx - 6, 15, col, col, 5)
        d.line((993, 199, 993, 374), "#485261", 2)
        x = 87 + pos * dx
        d.line((x, 194, x, 379), white, 3)
        if stage <= 1:
            txt(540, 443, "5 detuned sines" if stage else "Sine wave", 38, white)
            for k in range(5 if stage else 1):
                ratio = 2 ** ([0, -12, 9, -23, 21][k] / 1200)
                z = np.sin(2 * pi * u * 4 * ratio + k * 0.72)
                plot(540, 533 + 82 * k if stage else 661, 840, 53 if stage else 199, z, c[k])
            code("wave = sum(voices)" if stage else "wave = sin(2π * f * t)")
        else:
            txt(540, 448, ["Add harmonics", "Add octave layers", "Full lead"][stage - 2], 42, white)
            for k, lab in enumerate(["5 sines", "Harmonics", "Octaves", "Extra voices"]):
                y = 554 + 93 * k
                col = c[k] if k < stage else "#414b5a"
                txt(192, y, lab, 30, col)
                plot(468, y, 282, 67, scope(pieces[k]), col, 3)
                wire(622, y, 710, 694, col)
            add(745, 694)
            wire(780, 694, 831, 694)
            plot(922, 694, 175, 207, scope(pieces[:stage].sum(0))[:225], white, 3)
            code(["lead = waves + harmonics", "lead += octaves", "lead = sum(layers)"][stage - 2])
    elif t < 8:
        title(2, "Layer the sounds")
        step = int(t >= 6)
        for k, lab in enumerate(["Lead", "Chords + white noise"]):
            y = 373 + 293 * k
            col = c[k] if k <= step else "#525d74"
            txt(232, y, lab, 32, col)
            trace(432, 617, y, 135, inputs[k], col)
            wire(635, y, 720, 519, col)
        add(755, 519)
        wire(790, 519, 836, 519)
        trace(844, 1012, 519, 215, outputs[step], white)
        code("mix = lead + chords + white_noise" if step else "mix = lead")
    elif t < 12:
        title(3, "Adjust each layer’s volume")
        f = np.clip(((t - 8) / 4 - 0.09) / 0.77, 0, 1) * (len(idx) - 1)
        i = min(len(idx) - 2, int(f))
        a = f - i
        for k, s in enumerate(["Original", "Synth"]):
            x = 295 + 490 * k
            txt(x, 205, s, 32, [c[1], c[0]][k])
            chart(x, 303, orig if not k else specs[i] * (1 - a) + specs[i + 1] * a, [c[1], c[0]][k])
        txt(540, 307, "vs", 30, gray)
        txt(540, 421, "Spectral loss   %.3f" % err[round(f)], 32, white, 1)
        d.line((90, 481, 990, 481), "#3f4856", 2)
        txt(540, 544, "Lead", 38)
        z = gains[i] * (1 - a) + gains[i + 1] * a
        for k, (lab, knob) in enumerate(
            [("Fundamental", 44), ("Octave", 45), ("Wide octave", 47), ("Harmonics", 54)]
        ):
            y = 633 + k * 81
            txt(237, y, lab, 31, c[k])
            rect(644, y, 442, 10, "#333948", "#333948", 5)
            v = 423 + 442 * min(1, z[knob] / 0.11)
            d.line((423, y, v, y), c[k], 9)
            rect(v, y, 14, 38, c[k], c[k], 4)
            txt(945, y, "%.3f" % z[knob], 29, white, 1)
    elif t < 17:
        drum = t - 12
        active = int(drum)
        all_on = active >= 3
        title(4, "Layer the drums" if all_on else "Build the drums")
        for k, (a, b) in enumerate(
            [("Sine + click", "Kick"), ("Noise + metal", "Hi-hat"), ("Noise bursts", "Clap")]
        ):
            y = 262 + k * 182
            on = all_on or active == k
            col = c[k] if on else "#454b5d"
            txt(196, y - 17, b, 41, col)
            txt(196, y + 34, a, 25, col, 1)
            z = tracks[k] if all_on else demos[(4 + k) * B : (5 + k) * B, 0]
            drawaudio(386, 982, y, 125, z, col)
        if all_on:
            d.line((90, 723, 990, 723), "#444e5d", 3)
            txt(196, 824, "Mix", 41, white)
            drawaudio(386, 982, 824, 146, tracks.sum(0), white)
            code("drums = kick + hat + clap")
        else:
            txt(540, 839, ["Kick alone", "Hi-hat alone", "Clap alone"][active], 44, c[active])
            code(
                [
                    "kick = tanh(1.34 * body) + click",
                    "hat = (noise + metal) * decay",
                    "clap = bursts + tail + tone",
                ][active]
            )
        x = 386 + (drum % 1) * 596
        d.line(
            (x, 175 if all_on else 185 + active * 182, x, 900 if all_on else 339 + active * 182),
            white,
            3,
        )
    elif t < 21:
        title(5, "Create vocals")
        sec = (t - 17) * B / R
        off, dur, n, vowel, bend, volume = next(z for z in reversed(MELODY) if z[0] <= sec)
        form = {
            "o": (490, 880, 2430),
            "a": (810, 1270, 2820),
            "e": (510, 1870, 2690),
            "i": (340, 2200, 3010),
            "u": (385, 960, 2410),
            "eh": (650, 1640, 2660),
        }[vowel]
        for k, lab in enumerate(["18 harmonics", "Shape the vowel", "Add breath"]):
            y = 264 + k * 240
            node(286, y, 363, lab, c[k])
            if k < 2:
                wire(286, y + 43, 286, y + 197, c[k])
        for j in range(1, 19):
            f = hz(n) * j
            g = 0.07 / j + sum(
                sc * np.exp(-0.5 * ((f - mid) / width) ** 2)
                for mid, width, sc in zip(form, [126, 177, 250], [1, 0.55, 0.38])
            )
            x = 551 + 23 * j
            d.line((x, 332, x, 332 - 140 / j**0.36), c[0], 11)
            d.line((x, 573, x, 573 - 133 * g / j**0.27), c[1], 11)
        txt(765, 395, "“" + vowel + "”", 40, c[1])
        drawaudio(548, 987, 744, 136, demos[9 * B : 13 * B].mean(1), c[2])
        x = 548 + 439 * (t - 17) / 4
        d.line((x, 658, x, 830), white, 3)
        code("voice = sum(harmonics) + breath")
    else:
        title(6, "The full arrangement")
        for k, lab in enumerate(["Hook", "Bass", "Drums", "Strings", "Vocals", "FX"]):
            y = 263 + k * 142
            txt(140, y, lab, 35, c[k])
            for m, h in enumerate(timelines[k]):
                x = 256 + m * 1.8
                d.line((x, y - h, x, y + h), c[k] if h > 1 else "#393f50", 2)
        X = 256 + (12 + t - 21) * 756 * B / (199.907 * R)
        d.line((X, 191, X, 1043), white, 3)
    return im


def peaks(z):
    a = np.max(abs(z[: B * 2].reshape(84, -1)), axis=1)
    return a / (np.max(a) + 1e-7)


inputs = [peaks(arr[0]), peaks(arr[1] + arr[3])]
outputs = [peaks(arr[0]), peaks(arr[0] + arr[1] + arr[3])]


def trace(start, end, y, h, z, col):
    for x, v in zip(np.linspace(start, end, len(z)), z):
        d.line((x, y - h * v / 2, x, y + h * v / 2), col, 2)


timelines = []
details = []
for name in ["Hook", "Bass", "Drums", "Strings", "Vowels", "Transitions"]:
    z = wavfile.read("../full/render/" + name + ".wav", mmap=True)[1][:, 0]
    v = np.array([np.max(np.abs(t.astype(float))) for t in np.array_split(z, 420)])
    timelines.append(55 * (v / v.max()) ** 0.79)
if len(sys.argv) > 1:
    out = Image.new("RGB", (1440, 1080))
    for k, b in enumerate([0.2, 1.5, 2.2, 3.4, 4.8, 6.1, 9, 12.3, 15.4, 18, 20, 23]):
        q = int((b * B) * F / R)
        out.paste(render(q).resize((360, 360)), (360 * (k % 4), 360 * (k // 4)))
    out.save("preview.jpg", quality=93)
else:
    cmd = "ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s 1080x1080 -r 30 -i - -i smooth.wav -c:v libx264 -threads 5 -preset veryfast -crf 16 -pix_fmt yuv420p -c:a aac -b:a 256k -movflags +faststart Levels-Smooth.mp4"
    proc = subprocess.Popen(cmd.split(), stdin=subprocess.PIPE)
    cuts = [int(np.ceil(b * B / R * F)) for b in (2, 4, 6, 8, 12, 13, 14, 15, 17, 21)]
    bounds = {k: (render(k - 1), render(k)) for k in cuts}
    for j in range(round(len(extended) * F / R)):
        pic = render(j)
        for cut in cuts:
            delta = j - cut
            length = 5 if cut in cuts[5:8] else 7
            if -length <= delta < length:
                left, right = bounds[cut]
                factor = float(ease((delta + length + 0.5) / (2 * length)))
                old, new = (pic, right) if delta < 0 else (left, pic)
                cross = Image.blend(old, new, factor)
                if cut == cuts[0]:
                    cross.paste(pic.crop((0, 0, 1080, 389)), (0, 0))
                pic = cross
                break
        proc.stdin.write(pic.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
