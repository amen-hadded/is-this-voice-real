"""Bring your own recordings for what cannot be published with this project (needs ffmpeg).

    python research/own_sounds.py talk stories part1.mp3 part2.mp3   # a recorded talk: a real voice
    python research/own_sounds.py video holidays film.mp4            # a video with a synthetic voice, only for the test
    python research/own_sounds.py music FOLDER                       # music to mix under the voices
    python research/own_sounds.py voices                             # background voices, from the end of the talks

The study used four recorded talks in English (89 parts, 4 hours) and 111 pieces of royalty-free
music that were already on the laptop. They are under copyright and are not in the repository. The
test also used the sound of 8 short videos made with neural voices.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RATE  # noqa: E402

TALK_END = 20  # seconds at the end of each part, never used as a voice to recognise


def read(path: Path, start: float = 0, seconds: float | None = None) -> np.ndarray:
    span = ["-ss", str(start), *(["-t", str(seconds)] if seconds else [])]
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", *span, "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    return np.frombuffer(subprocess.run(command, capture_output=True, check=True).stdout, np.int16)


def talk(name: str, *parts: str) -> None:
    if not name.isalnum():
        raise SystemExit("the name of a talk is made of letters and digits")
    (DATA / "lectures").mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(parts, 1):
        soundfile.write(DATA / "lectures" / f"{name}-{i:03d}.flac", read(Path(path)), RATE)
    print(f"{name}: {len(parts)} parts")


def video(name: str, path: str) -> None:
    sound = read(Path(path))
    (DATA / "videos").mkdir(parents=True, exist_ok=True)
    for i, start in enumerate(range(0, len(sound), 20 * RATE)):
        soundfile.write(DATA / "videos" / f"{name}-{i:02d}.wav", sound[start : start + 20 * RATE], RATE)
    print(f"{name}: {i + 1} clips of 20 seconds")


def music(folder: str) -> None:
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() in (".mp3", ".wav", ".flac", ".ogg", ".m4a"))
    with ThreadPoolExecutor(6) as pool:
        pieces = [x for x in pool.map(lambda f: read(f, 40, 10), files) if len(x) == 10 * RATE and np.abs(x.astype(int)).mean() > 100]
    np.save(DATA / "music.npy", np.stack(pieces)[np.random.default_rng(0).permutation(len(pieces))])
    print(f"{len(pieces)} pieces of music")


def voices() -> None:
    files = sorted((DATA / "lectures").glob("*.flac"))
    ends = [soundfile.read(f, dtype="int16", start=soundfile.info(str(f)).frames - TALK_END * RATE)[0] for f in files]
    np.save(DATA / "voices.npy", np.stack(ends)[np.random.default_rng(1).permutation(len(ends))])
    print(f"{len(ends)} background voices")


if __name__ == "__main__":
    steps = {"talk": talk, "video": video, "music": music, "voices": voices}
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]](*sys.argv[2:])
