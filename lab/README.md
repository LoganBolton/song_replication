# Four synth reconstructions

After running the comparison scripts, open Compare.html in a browser for synchronized switching. Listen.wav plays reference then synth for each pair in order (Chime, Swell, Moog, Pluck).

## Render without samples

Copy synth.py alone to a new folder, install NumPy and run `python synth.py`. The four mono 44.1 kHz WAVs are peak normalized. Edit bass or lead to change the notes. The Moog oscillator sounds an octave below the sample label. No stored PCM data, spectral frames, wavetables or original phases are replayed. Parameters were manually chosen using spectral peaks, harmonic phase relationships and amplitude measurements. This is a set of patches, not an automatic patch estimator.

## Reproduce the experiment

From this directory with Python 3.12 run

    python -m pip install numpy scipy matplotlib
    python synth.py
    python compare.py
    python report.py

Supply the reference files below in ref/ for evaluation. SciPy may warn about non-audio WAV metadata. The HTML embeds comparison audio for offline playback. The player and Listen.wav use matched RMS within each pair. The plots use a shared peak per pair.

Scores are unweighted means of three cosine similarities between flattened magnitude STFTs (Hann, 512, 2048, 8192 samples, 75% overlap). scores.json lists these in ascending window size. Raw scores precede filtering. Main scores use a zero-phase 4th-order Butterworth high-pass at 20 Hz on both sides to suppress DC, especially in Swell. The sine baseline holds a dominant pitch for each single sound and uses the same gates and pitches for the loops. It has no timbre or decay model. Cosine favors strong harmonics and can miss quieter texture or phase differences.

The two original phrases use known timing, identical gates and 110 BPM. Each patch was designed around one note (mC3 or pA3). Other pitches were inspected during source selection, so transfer scores are descriptive, not a blind validation. They compare the first 270 ms of each recording against a fresh oscillator at that pitch. The phrases include the design notes. No per-note level correction is applied to the source samples.

## Source recordings

https://github.com/tidalcycles/Dirt-Samples/tree/master

- Chime is ade/001_011112-melody.wav. Swell is ade/000_011112-bassline.wav.
- m files are moog/000_Mighty Moog C2.wav, 001 C3, 002 C4, 004 G2 and 005 G3 with the same naming convention.
- p files are pluck/BS A3 PI.wav and the B3, C3, D4 and F3 variants.

Name the local files `melody.wav`, `000_011112-bassline.wav`, `mC2.wav`, `mC3.wav`, `mC4.wav`, `mG2.wav`, `mG3.wav`, `pA3.wav`, `pB3.wav`, `pC3.wav`, `pD4.wav` and `pF3.wav`.
