# Amen break • one bar at 136.88 BPM

Drum-AB.mp4 and Drum-AB.wav play two bars of the original followed by two of the reconstruction, then repeat. Break.wav is the single reconstructed bar. Kick, snare and hats are separate stems with the same gain as the mix.

## Rebuild

Run `python -m pip install numpy scipy matplotlib` then `python drums.py`. The synth only needs NumPy and SciPy. It reads no audio, files or spectrograms. Change the seed in synth() to vary the noise. Each drum strike has its own damped oscillator parameters fitted to this performance. Hat and wire layers use filtered random noise. The first kick also has a delayed resonance. This is a reconstruction of one recording, not a general drum transcription model.

## Reference and analysis

Source [Sonic Pi loop_amen.flac](https://raw.githubusercontent.com/sonic-pi-net/sonic-pi/dev/etc/samples/loop_amen.flac). Supply your own reference as `loop_amen.wav` (mono PCM16, 44.1 kHz). Mono conversion used FFmpeg at 44.1 kHz. Run `python fit.py` to repeat the nonlinear least-squares modal fitting on low-passed audio. This writes modes.json for inspection. The fitted parameters are already inside drums.py. Noise layers, timing and additional resonance were tuned separately.

Run `python evaluate.py` to compute scores, matched A/B audio and plots. Run `bash video.sh` with FFmpeg and drawtext installed to create the video. Metrics use the mean of three magnitude spectrogram cosines with Hann windows of 512, 2048 and 8192 samples, 75% overlap and 20 Hz high-pass filtering. metrics.json lists values in that order. Band scores normalize independently. The main score weighs loud bins most heavily. Scores measure the fitted recording and do not represent a listening-test percentage.
