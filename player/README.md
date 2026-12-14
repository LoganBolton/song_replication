# Synchronized A/B comparison

Render the song, then place two locally decoded stereo 44.1 kHz PCM16 WAVs in `full/`. See [source pages and arrangement](../full/README.md).

- `radio.wav` is the radio edit preview beginning at the intro.
- `1440787349.wav` is the extended version preview aligned to 83.1882 seconds of the radio edit.

Both were approximately 90 seconds. Different preview regions require changing the offsets in [build.py](build.py). The script skips eight extra bars, crossfades the joins, and adjusts relative loudness over four-bar windows. The aligned reference runs through 2:36 of the arrangement.

From the root, run `python run.py player`. It produces an offline `player/Levels-Switch.html` with embedded audio and a `player/Levels-Beat.mp4` video. For HTML alone run `python build.py` then `python pack.py` from this folder after generating the stems.

The video starts eight seconds in, switches to the synth after about 2.48 seconds, then alternates six seconds of synth with four seconds of reference. It ends on the synth when there is no complete reference interval left. Both spectrograms scroll under a fixed playhead.

Install the DejaVu Sans fonts for the video. Optional local artwork files are `art1200.jpg` (square cover) and `open.png` (logo with transparent background). The fallback uses a drawn record and equalizer marks. The generated player and comparison movie contain the supplied audio.
