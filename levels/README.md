# Levels • four-bar hook study

The 126 BPM comparison plays four bars of the instrumental preview followed by four synthesized bars. The switch is at 7.619 seconds. The reference was taken at 0.7345 seconds in [Avicii – Levels (Instrumental Radio Edit)](https://music.apple.com/us/album/levels-instrumental-radio-edit/1440787344?i=1440787352). The excerpt precedes the full kick entrance.

## Rebuild the loop

Use Python 3.10+ and install NumPy and SciPy. Run `python Levels.py` in an empty directory containing that script. It writes the full stereo loop and a solo lead with its high echo layers. Every sound starts with an oscillator or seeded noise. The script includes note events, shared synthesis algorithms and separate gain controls for each event. The fitting stage used the recording to estimate these gains. Changing the voicings can change the number of controls required.

Levels-Notes.mid contains the inferred lead and backing notes on two tracks. It uses a straight eighth-note grid with lighter downbeats and stronger offbeats. The Python instrument generates the pitch dives, stereo spread, delays, layer gains and volume changes. MIDI alone omits those effects.

## Compare and inspect

Run `python evaluate.py` for the matched-level WAV and scores. Run `python show.py` with Matplotlib installed to generate the figure and MIDI. Use `bash movie.sh` with FFmpeg including drawtext for the synchronized video. The spectral figure uses RMS magnitudes across both channels on a common decibel scale.

The reference and synth are high-passed at 20 Hz and RMS-matched. Each score averages cosine similarity across three magnitude spectrograms with 512, 2048 and 8192 sample Hann windows and 75% overlap. The stereo score retains both channels. Mono averages channels before analysis. The three frequency bands are below 700 Hz, 700–2000 Hz and above 2 kHz. The recorded mix has a more diffuse high end than the synthesized version.

## Fitting

The pitches and voicings were inferred from the preview. The chord and lead split is an interpretation of the mixed audio. The solo is a generated layer. For an optional refit run `OPENBLAS_NUM_THREADS=1 python refit.py`. It writes a new settings.py with nonnegative oscillator gains for the fixed score. The optimizer uses a downsampled stereo and mono objective. To audition an alternate fit, replace the GAINS list in a copy of Levels.py with the new list. The reported comparison measures the fitted passage itself.

## Prepare a local reference

Run these commands from `levels/`. Use a permitted 44.1 kHz stereo PCM16 decode of the instrumental preview named `p3.wav`. The alignment assumes the excerpt starts 0.7345 seconds into this file. Adjust the offset in `reference.py` if your file starts elsewhere.

```bash
python reference.py
python Levels.py
python evaluate.py
python show.py
bash movie.sh
```

`reference.py` extracts 336,000 frames and high-passes at 20 Hz. You can also provide that aligned four-bar clip directly as `Levels-Reference.wav`. For transcription diagnostics, run `python grid.py`, `python tones.py`, `python stereo.py` and `python probe.py` with the preview present. `balance.py` prints band levels for the reference and render.

## Repeat the fit

```bash
OPENBLAS_NUM_THREADS=1 python refit.py --trace
```

This writes `Levels-Refit.wav`, `settings.py` and `refit.npz`. The optimization projects each stereo component to 14.7 kHz and minimizes a frequency-weighted squared error on left, right and mono STFT magnitudes with 172, 684 and 2,732 sample windows plus a squared-gain penalty. Gains are constrained to the interval [0, 0.4]. Evaluation uses a separate full-rate cosine metric after EQ and delay. The fixed arrangement and fit make this a study of one phrase rather than a general audio transcription tool.
