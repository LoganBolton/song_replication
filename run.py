"""Run a demo from any working directory. Each program writes to its own folder."""

import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
JOBS = {
    "hook": [("levels", "Levels.py")],
    "song": [("full", "song.py", "--stems")],
    "patches": [("lab", "synth.py"), ("drum", "drums.py"), ("melodic", "patch.py")],
    "reel": [("reel", "prepare.py"), ("reel", "smooth.py")],
    "player": [("player", "build.py"), ("player", "pack.py"), ("player", "beat.py")],
}


def run(job):
    if job in ("reel", "player"):
        stems = (
            "Levels-Full",
            "Drums",
            "Bass",
            "Hook",
            "Strings",
            "Transitions",
            "Vowels",
        )
        if not all((ROOT / "full/render" / (stem + ".wav")).exists() for stem in stems):
            run("song")
    for folder, script, *args in JOBS[job]:
        print(f"Running {folder}/{script}", flush=True)
        subprocess.run(
            [sys.executable, script, *args],
            cwd=ROOT / folder,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=JOBS, nargs="?", default="hook")
    run(parser.parse_args().job)
