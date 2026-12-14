# Song replication in Python

Can a few thousand numbers and a bank of oscillators recreate the sound of Avicii’s *Levels*? This experiment starts with a four-bar phrase and builds a 3:20 arrangement from synthesized instruments.

[Listen to the synthesized hook](docs/hook.mp3) · [Download the MIDI](levels/Levels-Notes.mid) · [See the oscillator code](levels/Levels.py) · [Inspect the optimizer](levels/refit.py)

![Three frames showing the lead oscillators, the layered waveform and the fitted gain controls](docs/walkthrough.jpg)

## Render it locally

Use Python 3.11 or newer. The audio renderer needs only NumPy and SciPy. The video and plot tools also use Pillow and Matplotlib. The example commands below use a Unix shell.

```bash
git clone https://github.com/LoganBolton/song_replication.git
cd song_replication
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py hook
```

Open **`levels/Levels-Hook.wav`** and **`levels/Levels-Lead.wav`** to hear the mix and solo. The synth never opens the MP3, MIDI or any recording. The notes, envelopes and fitted gains live in [one standalone Python file](levels/Levels.py).

| Command | Output |
| --- | --- |
| `python run.py song` | Full stereo WAV and six synchronized stems in `full/render/` |
| `python run.py reel` | 48-second animated walkthrough at `reel/Levels-Smooth.mp4` |
| `python run.py patches` | Earlier synth, drum and arpeggio experiments in their own folders |
| `python run.py player` | Offline A/B player and comparison movie, requires [local reference audio](player/README.md) |

Video commands require FFmpeg with libx264 and AAC on PATH. Allow about 1 GB of free space for renders and intermediate files. The reel and player reuse existing stems. Run `python run.py song` again after editing the synth.

## How the sound was made

1. **Transcribe.** The transcription used spectral peaks and timing to estimate the lead and chord voicings on a 126 BPM grid. The score is hand-coded. [Analysis scripts](levels/README.md) show where the pitches came from.
2. **Generate the hook.** Each note produces several candidate sounds. These include detuned sine stacks, octave layers, groups of harmonics with independent attacks, and filtered noise. The stereo voices drift in pitch and pan. The hook also has short pitch dives.
3. **Fit the blend.** For the four-bar instrumental excerpt, the optimizer adjusts 1,989 gains across 208 events. It compares the combined output with the recording using three spectrogram resolutions, then uses the gradients to update the gains with L-BFGS-B. Pitches and timing stay fixed. The code fits the mix jointly, without isolated studio tracks.
4. **Arrange.** [Drums and bass](full/kit.py), [strings, piano and vowel sounds](full/voices.py) were programmed separately. [The sequencer](full/song.py) places them around the fitted hook and adds filtering, pumping, delay, reverb and saturation. The vocal is a wordless approximation. The ending was inferred from earlier sections.
5. **Visualize.** [The explainer](reel/README.md) reconstructs intermediate sounds from the oscillator code and saved optimizer checkpoints. [The comparison player](player/README.md) aligns two recordings for synchronized switching.

## How close is it?

Each number below is the mean cosine similarity of magnitude spectrograms using 512, 2,048 and 8,192 sample windows. The comparisons remove DC and match levels. A value of 1 means the magnitude patterns align perfectly under this metric. The score does not measure phase or listener preference.

| Four-bar excerpt | Stereo cosine |
| --- | ---: |
| [Four-bar instrumental hook used for fitting](levels/scores.json) | 0.829 |
| [Arranged hook](full/scores.json) | 0.795 |
| First drop | 0.853 |
| Vocal break | 0.555 |

The hook score is in-sample. The other three scores use selected sections of the arrangement. There is no whole-song score. The weak vocal result is audible in the wordless synthesized vowels.

## Other experiments

- [Four synth patches](lab/README.md) — chime, swell, Moog-style bass and pluck.
- [Drum break](drum/README.md) — damped oscillators and filtered noise with per-hit fitting.
- [Melodic loop](melodic/README.md) — a pulse-width arpeggio with glide, inferred notes and shared patch parameters.

## Reproduction notes

Run `python -m unittest discover -s tests` for fast offline checks. Development used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0 and Matplotlib 3.10.8. Floating-point results and optimization paths can vary by platform.

The music study references *Levels* by Avicii. The included audio preview is synthesized. Source recordings, album artwork and third-party logos are excluded. Supply your own permitted copies for refitting and A/B playback. The directory guides list the expected inputs.
