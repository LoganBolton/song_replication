# Levels • full-length synth study

Run `python song.py --stems` with Python 3.10+, NumPy and SciPy. Run without the flag to write just the full stereo WAV in render/. No audio, sample packs, plug-ins, MIDI files or network access are needed to synthesize the track. The seed fixes the oscillator and noise variations. Each exported stem starts at zero. The six stems have shared headroom before the master high-pass filter, soft saturation and fades.

## Arrangement

The target is the 199.907-second radio edit at 126 BPM. Positions are rounded.

| Time | Section |
|---|---|
| 0:00 | Intro and filtered motif |
| 0:07.62 | Chord stabs and hook |
| 0:22.86 | First drop |
| 0:38.10 | Hook break |
| 0:53.33 | Second drop |
| 1:08.57 | Transition |
| 1:23.81 | Wordless vocal melody |
| 1:54.29 | Strings, bass and piano |
| 2:09.52 | Suspended lead |
| 2:24.76 | Hook buildup |
| 2:40.00 | Final drop |
| 3:10.48 | Outro and tail |

[Levels.py](../levels/Levels.py) contains the oscillator bank, envelopes and fitted event gains. hook.py renders the four-bar phrase. kit.py generates bass and drums. voices.py builds the strings, piano and vowel sounds. song.py sequences, processes and mixes them.

The original vocal recording is represented by pitched vowel resonances. The last drop and ending are arranged by ear and by analogy to the earlier phrases. The final arrangement is an approximation.

## Comparison

Running `python compare.py` writes `Sections.wav` and the comparison figure. The WAV plays the reference first in each pair. The pairs begin at 0:00, 0:15.74 and 0:31.48. They cover the hook, drop and vocal break. Each excerpt lasts 7.62 s. The spectral comparison uses stereo magnitude cosine with 512, 2048 and 8192 sample Hann windows, 75% overlap, 20 Hz high-pass filtering and equal RMS. The results measure only those excerpts.

For the optional analysis script, use Matplotlib and supply the 44.1 kHz stereo 16-bit WAV decodes of the 90-second Apple Music previews as radio.wav and 1440787349.wav. The script uses the radio edit for the hook and first drop, and the matching passage from the extended version for the vocal. The offset is based on audio correlation. Preview start times can change.

Reference pages
- [Radio edit](https://music.apple.com/us/song/1440787347)
- [Extended version](https://music.apple.com/us/song/1440787349)
- [Instrumental radio edit](https://music.apple.com/us/song/1440787352)
