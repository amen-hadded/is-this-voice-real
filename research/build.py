"""Cut the voices into windows of 4 seconds and prepare the test collection.

    python research/build.py

Three folds share no speaker, no reader, no synthetic voice and no sentence. A window keeps its fold in all
its versions, so a real voice and the copies made from it are always on the same side. The
training windows are drawn from the same folds by pool.py and draw.py.
"""

import csv
import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile
import soxr

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import conditions  # noqa: E402
import fakes  # noqa: E402
from common import DATA, ONE_VOICE, RATE, WINDOW, gentle  # noqa: E402
from voicecheck.vad import BLOCK, SpeechDetector  # noqa: E402

FOLDS = 3
TALKS = {"negotiation": 0, "stories": 1, "thinkfast": 2, "thinkfaster": 2}  # the last two share a speaker
# Several synthetic voices read the same text. A text is on one side only, or the detector could
# recognise the sentence instead of the synthesis.
TEXTS = {"ar": 0, "fr-1": 0, "ar-tn": 1, "en-1": 1, "fr-2": 1, "en-2": 2, "de": 2, "es": 2, "it": 2}
SAMPLES = {"fr": 0, "ar": 0, "it": 0, "en": 1, "de": 2, "es": 2}  # Piper has one text per language


def part(kind: str, clip: str) -> str:
    """The six Windows voices all read four texts: the first two are for training, the others for the test."""
    name = clip.split("/")[0]
    if name in ONE_VOICE:
        return "train"
    if kind != "installed":
        return "both"
    return "train" if int(name.rsplit("-", 1)[1]) < 2 else "test"


def load(path: Path) -> np.ndarray:
    x, rate = soundfile.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    return x if rate == RATE else soxr.resample(x, rate, RATE)


def speech(x: np.ndarray) -> np.ndarray:
    detector = SpeechDetector()
    return np.array([detector(x[i : i + BLOCK]) for i in range(0, len(x) - BLOCK + 1, BLOCK)])


def cut(x: np.ndarray, count: int, share: float = 0.5) -> list[np.ndarray]:
    """`count` windows spread over the sound, each with at least `share` of speech."""
    if len(x) < WINDOW:
        x = np.pad(x, (0, WINDOW - len(x)))
    talk = np.concatenate([[0], np.cumsum(speech(x) > 0.5)])
    size = -(-WINDOW // BLOCK)  # rounded up
    starts = [s for s in range(0, len(talk) - size) if talk[s + size] - talk[s] >= share * size]
    chosen, limit = [], -1
    for place in np.linspace(0, len(talk) - size - 1, count):
        free = [s for s in starts if s > limit]
        if not free:
            break
        near = min(free, key=lambda s: abs(s - place))
        chosen.append(x[near * BLOCK : near * BLOCK + WINDOW])
        limit = near + size // 2  # two windows never share more than half of their sound
    return chosen


def voices() -> list[dict]:
    """Every clean window, with where it comes from."""
    wanted = []

    def take(files, count, **about):
        wanted.extend((file, count, about) for file in files)

    def read(job):
        file, count, about = job
        sound = load(file)
        if about["set"] == "lectures":
            sound = sound[: -20 * RATE]  # the end of each part is kept for background voices
        return [{**about, "clip": f"{file.stem}/{k}", "part": part(about["set"], file.stem), "x": x} for k, x in enumerate(cut(sound, count))]

    def by_language(rows, key):
        turn = {}
        for row in rows:
            language = row.get("language") or row[key][:2]
            turn[language] = turn.get(language, -1) + 1
            yield row, language, turn[language] % FOLDS

    with (HERE / "readers.csv").open(encoding="utf-8", newline="") as file:
        for row, language, fold in by_language(csv.DictReader(file), "id"):
            take([DATA / "readers" / f"{row['id']}.wav"], 2, set="readers", voice=row["id"], language=language, fold=fold, real=1)
    with (HERE / "neural.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            take([DATA / "neural" / f"{row['voice']}.wav"], 2, set="neural", voice=row["voice"], language=row["voice"][:2], fold=TEXTS[row["text"]], real=0)
    with (HERE / "piper.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            name = "-".join(row["voice"].split("/")[1:3])
            if soundfile.info(DATA / "piper" / f"{name}.wav").frames >= WINDOW:
                take([DATA / "piper" / f"{name}.wav"], 1, set="piper", voice=name, language=row["language"], fold=SAMPLES[row["language"]], real=0)
    names = sorted({f.stem.rsplit("-", 1)[0] for f in (DATA / "installed").glob("*.wav")})
    for i, name in enumerate(names):
        take(sorted((DATA / "installed").glob(f"{name}-*.wav")), 2, set="installed", voice=name, language=name[4:6], fold=i % FOLDS, real=0)
    for file in sorted((DATA / "videos").glob("*.wav")):
        name = file.stem.split("-")[0] if not file.stem.startswith("pub") else "-".join(file.stem.split("-")[:2])
        take([file], 2, set="videos", voice=name, language="ar" if "ar" in name.split("-") else "en" if "en" in name.split("-") else "fr", fold=-1, real=0)
    for file in sorted((DATA / "lectures").glob("*.flac")):
        talk = file.stem.split("-")[0]
        take([file], 8, set="lectures", voice=talk, language="en", fold=TALKS.get(talk, number(talk) % FOLDS), real=1)
    with ThreadPoolExecutor(8) as pool:
        return [clip for clips in pool.map(read, wanted) for clip in clips]


def number(name: str) -> int:
    """A seed that depends on the name only: adding a voice changes nothing for the others."""
    return zlib.crc32(name.encode())


class Store:
    """Windows on disk as 16-bit samples, and one line of description for each."""

    def __init__(self, name: str, count: int):
        self.name, self.rows = name, [None] * count
        self.sound = np.lib.format.open_memmap(DATA / f"{name}.npy", "w+", np.int16, (count, WINDOW))

    def put(self, i: int, x: np.ndarray, **about) -> None:
        peak = max(np.abs(x).max(), 1e-6)
        self.sound[i] = np.round(x * min(1, 0.99 / peak) * 32767)
        self.rows[i] = about

    def close(self) -> None:
        self.sound.flush()
        (DATA / f"{self.name}.json").write_text(json.dumps(self.rows), encoding="utf-8")


def main() -> None:
    gentle()
    began = time.time()
    if (DATA / "clean.json").exists():  # made by an earlier run
        sound = np.load(DATA / "clean.npy", mmap_mode="r")
        rows = json.loads((DATA / "clean.json").read_text(encoding="utf-8"))
        clips = [{**row, "x": x.astype(np.float32) / 32768} for row, x in zip(rows, sound)]
    else:
        clips = voices()
        store = Store("clean", len(clips))
        for i, clip in enumerate(clips):
            store.put(i, clip["x"], **{k: v for k, v in clip.items() if k != "x"})
        store.close()
    counts = {}
    for clip in clips:
        counts[clip["set"]] = counts.get(clip["set"], 0) + 1
    print("clean windows:", counts, f"({time.time() - began:.0f} s)")
    # test: the same voices in every condition of the tables, and one copy of each reader
    lectures = [c for c in clips if c["set"] == "lectures"][3::8]
    base = [c for c in clips if c["set"] != "lectures"] + lectures
    for i, clip in enumerate([c for c in clips if c["set"] == "readers"]):
        rng = np.random.default_rng([2, number(clip["clip"])])
        kind = fakes.METHODS[i % 3]
        base.append({**clip, "set": "copies", "real": 0, "version": kind, "x": fakes.make(kind, clip["x"], rng)})
    names = list(conditions.TESTS)
    store = Store("test", len(base) * len(names))
    bank = {"music": conditions.Bank("music", "test"), "voices": conditions.Bank("voices", "test")}

    def measure(i: int) -> None:
        clip, name = base[i % len(base)], names[i // len(base)]
        about = {k: v for k, v in clip.items() if k != "x"}
        about.setdefault("version", "real" if clip["real"] else "tts")
        store.put(i, conditions.TESTS[name](clip["x"], np.random.default_rng([3, number(clip["set"] + clip["clip"] + name)]), bank), **about, condition=name)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(measure, range(len(base) * len(names))))
    store.close()
    print(f"test: {len(base)} windows in {len(names)} conditions ({time.time() - began:.0f} s)")


if __name__ == "__main__":
    main()
