from compare import *
import matplotlib.pyplot as plt
import base64, io

scores = json.loads(Path("scores.json").read_text())
fig, axes = plt.subplots(4, 2, figsize=(11, 9), facecolor="#111622")
fig.subplots_adjust(left=0.085, right=0.975, top=0.915, bottom=0.065, wspace=0.12, hspace=0.55)
fig.text(0.085, 0.96, "REFERENCE", color="#94e6cc", weight="bold")
fig.text(0.555, 0.96, "CODE SYNTH", color="#94e6cc", weight="bold")
pairs = []
for i, (name, x, y) in enumerate(zip(names, refs(), render())):
    x, y = audible(x), audible(y)
    x, y = x / rms(x), y / rms(y)
    a, b = [spec(z, 4096) for z in (x, y)]
    peak = max(a.max(), b.max())
    pair = []
    for j, (z, m) in enumerate(zip((x, y), (a, b))):
        ax = axes[i, j]
        f = np.fft.rfftfreq(4096, 1 / R)
        ax.pcolormesh(
            np.linspace(0, len(z) / R, m.shape[1]),
            f[:750],
            20 * np.log10(m[:750] / peak + 1e-8),
            shading="auto",
            cmap="magma",
            vmin=-65,
            vmax=0,
            rasterized=True,
        )
        ax.set_yscale("log")
        ax.set_ylim(25, 7800)
        ax.set_yticks([50, 200, 800, 3200], ["50", "200", "800", "3.2k"] if not j else [""] * 4)
        ax.tick_params(colors="#c5cdde", labelsize=8, which="both", length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(
            name if not j else "%.3f   /   spectral cosine" % np.mean(scores[name]["patch"]),
            loc="left",
            color="white",
            fontsize=11,
        )
        buf = io.BytesIO()
        wavfile.write(buf, R, (z / max(abs(x).max(), abs(y).max()) * 31000).astype("<i2"))
        pair.append(base64.b64encode(buf.getvalue()).decode())
    pairs.append(pair)
fig.text(
    0.085,
    0.014,
    "Time in seconds     /     Frequency in Hz     /     Shared scale per pair, −65 to 0 dB     /     4,096-sample Hann window",
    color="#c5cdde",
    fontsize=9,
)
fig.savefig("Spectra.png", dpi=155)
pic = base64.b64encode(Path("Spectra.png").read_bytes()).decode()
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Patch comparison</title>
<style>body{background:#111622;color:white;font:16px system-ui;max-width:960px;margin:4vw auto;padding:0 16px}h1{letter-spacing:-1px}button,select{font:inherit;background:#253044;color:white;padding:10px 14px;border:0;border-radius:8px;cursor:pointer}button.on{background:#94e6cc;color:#111622}p{color:#c5cdde;line-height:1.5}section{position:sticky;top:0;background:#111622ed;padding:14px 0;display:flex;gap:7px;flex-wrap:wrap}img{width:100%}</style>
<h1>Can you hear the difference?</h1><p>Pick a clip and press Play. Switch sources mid-loop to compare at the same point. The first two are individual sounds. The last two use the same note sequence for both versions.</p>
<section><select id="clip"><option>Chime</option><option>Swell</option><option>Moog</option><option>Pluck</option></select><button id="play">Play</button><button id="a" class="on">Reference</button><button id="b">Code synth</button></section>
<img alt="Paired spectrograms for the four clips" src="data:image/png;base64,IMAGE">
<p>The score averages magnitude spectrogram cosine similarity at three window sizes. A score of 1 means the magnitudes match up to scale. Phase and perceived similarity can differ. Both versions are filtered at 20 Hz and matched for RMS level.</p>
<script>
const files=DATA,clip=document.querySelector('select'),[play,a,b]=document.querySelectorAll('button');
let ctx,voices=[],side=0,token=0;
function choose(k){side=k;[a,b].forEach((el,i)=>el.classList.toggle('on',k===i));voices.forEach(([s,g],i)=>g.gain.setTargetAtTime(+(i===side),ctx.currentTime,.006))}
function stop(){token++;voices.forEach(([s])=>s.stop());voices=[];play.textContent='Play'}
async function start(){let id=++token;ctx??=new AudioContext();await ctx.resume();let buffers=await Promise.all(files[clip.selectedIndex].map(str=>ctx.decodeAudioData(Uint8Array.from(atob(str),c=>c.charCodeAt(0)).buffer)));if(id!==token)return;
let now=ctx.currentTime+.05;voices=buffers.map((buf,i)=>{let s=ctx.createBufferSource(),g=ctx.createGain();s.buffer=buf;s.loop=true;g.gain.value=+(i===side);s.connect(g).connect(ctx.destination);s.start(now);return [s,g]});play.textContent='Stop'}
play.onclick=()=>voices.length?stop():start();clip.onchange=()=>{let was=voices.length;stop();if(was)start()};a.onclick=()=>choose(0);b.onclick=()=>choose(1)
</script>"""
Path("Compare.html").write_text(html.replace("IMAGE", pic).replace("DATA", json.dumps(pairs)))
