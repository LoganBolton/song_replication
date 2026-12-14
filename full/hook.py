import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "levels"))
from Levels import *


def build_hook():
    layers = render(GAINS)
    return mixdown(layers), master(layers["lead"] + layers["echo"], EQ), master(layers["keys"], EQ)
