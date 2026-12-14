# Pulse-width arpeggio

Four bars at 112 BPM. The notes outline Am, F, C and G. The full A/B switches from the original to the reconstruction after 8.57 seconds. The video includes a playhead and the recovered piano roll.

## Files

- Pulse-Reconstruction.wav is the code-generated mono loop.
- Pulse-Notes.mid contains the 64 inferred notes at 112 BPM.
- Supply the 24-bit source recording as reference.wav (44.1 kHz).
- Pulse-AB.wav and Pulse-AB.mp4 compare the original and reconstruction at equal RMS.
- Pulse-Spectrogram.png shows both spectrograms on the same decibel scale.
- patch.py synthesizes the entire loop with NumPy and exports WAV using SciPy. It has no audio or MIDI input dependencies.
- extract.py estimates pitch and partial amplitudes from the recording.
- tune.py refits shared patch parameters and writes fit.json. Fit convergence depends on the starting parameters.
- present.py recomputes scores, the figure, MIDI and listening WAV. video.sh encodes the video with FFmpeg.

## Rebuild

Install NumPy, SciPy and Matplotlib. Run `python patch.py`, then `python present.py`. Run `bash video.sh` to encode the video. Use `python tune.py` for an additional round of fitting on the reference.

I inferred the notes and glide from Audio Tools' web preview. The original WAV is four bars long. The web preview repeats those bars once. I evaluated the patch against the original lossless WAV converted to mono. The sequence uses a sixteenth-note grid and one shared oscillator patch. The MIDI carries pitch and timing. The glide, envelopes, waveform and modulation live in the Python patch.

The objective matches magnitude spectrograms with mild compression and frequency weighting. The reported score is ordinary magnitude cosine averaged over 512-, 2048- and 8192-sample Hann windows with 75% overlap. The band scores are computed independently. The sine baseline uses the same note grid and amplitude envelope with fixed pitch during each note, omitting glide, harmonics and echo. The values are in-sample and primarily reflect temporal and spectral agreement. They do not measure waveform phase or express a listener preference.

Source [Audio Tools sample pack](https://audiotools.com.ar/samplepack/). The file is AT700_pwmarp_112bpm_Am_05.wav from the AT700 pack's Loops folder.
