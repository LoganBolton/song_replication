# Avicii – Levels in Python

Recreates *Levels* from oscillators and filtered noise. The [optimizer](levels/refit.py) fit 1,989 gains to a four-bar recording of the hook. The [synth](levels/Levels.py) uses the saved gains and runs without samples.

[Listen to the hook](docs/hook.mp3) · [MIDI](levels/Levels-Notes.mid) · [Arrangement](full/song.py)

![Lead oscillators, layered waveforms and gain controls](docs/walkthrough.jpg)

```sh
python -m pip install numpy scipy
python run.py hook  # levels/Levels-Hook.wav
python run.py song  # full/render/Levels-Full.wav + 6 stems
```
