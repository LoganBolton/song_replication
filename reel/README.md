# Six-step walkthrough

From the project root run `python run.py reel`. This builds the stems if missing, reconstructs the intermediate audio, and encodes the 1080 × 1080 MP4 at 30 fps with stereo AAC. FFmpeg needs libx264. Install DejaVu Sans and DejaVu Sans Mono or place `SpaceGrotesk-Bold.ttf` and `DMMono-Regular.ttf` in this directory. The latter pair matches the original typography.

| Time | What you hear |
| --- | --- |
| 0:00 | A single sine for two bars and the layered lead for two bars |
| 0:07.62 | Lead, then chords and filtered white noise |
| 0:15.24 | The hook moving through snapshots of the optimization |
| 0:22.86 | Kick, hat and clap in isolation, then combined |
| 0:32.38 | Synthesized vowel solo |
| 0:40.00 | Four bars of the full drop |

[prepare.py](prepare.py) evaluates the oscillators at twelve saved optimizer states, rebuilds four lead components, and makes the drum and vocal demonstrations. [smooth.py](smooth.py) crossfades the audio, draws each frame and streams it to FFmpeg. For a contact sheet run `python smooth.py preview` here after preparation.

The saved `fit-trace.npz` contains iteration indices, gains and regularized loss from a repeat fit. It can differ slightly from the original published gains. The animation interpolates between checkpoints. The four visible sliders track components of one note. The static wave shapes are illustrative. The score and playhead show the changing pitches.

`target.png` is a small grayscale display of the reference magnitude spectrum. It is only read when drawing the comparison. To use your own fit, run the [refit instructions](../levels/README.md) with `--trace`, then run `python import_trace.py` here before rebuilding. This updates both tracked visualization inputs. The full arrangement continues to use the published gains unless you explicitly change them.
