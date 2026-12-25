"""Random training windows: a voice, a place in the recording, and something that happens to it.

    python research/draw.py 24000           # writes draw.npy and draw.json
    python research/draw.py 24000 varied    # writes varied.npy: more microphones, and crossed synthetic voices
"""

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soxr

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import conditions  # noqa: E402
import fakes  # noqa: E402
from common import DATA, WINDOW, gentle  # noqa: E402

BLOCK = 512
# share of each kind of sound among the windows drawn; real and synthetic voices weigh the same
SHARES = {
    ("readers", "real"): 0.27, ("lectures", "real"): 0.23,
    ("neural", "tts"): 0.20, ("piper", "tts"): 0.08, ("installed", "tts"): 0.08,
    ("readers", "neural"): 0.03, ("readers", "phase"): 0.015, ("readers", "source"): 0.015,
    ("lectures", "neural"): 0.04, ("lectures", "phase"): 0.02, ("lectures", "source"): 0.02,
}


class Pool:
    """Segments prepared by pool.py. `folds` names the folds that may be drawn.

    `varied` adds two things: the colour of a random microphone, for both classes alike, and
    synthetic voices whose last stage was replaced by another one (pool.py crossed).
    """

    def __init__(self, folds=(0, 1, 2), shares: dict = SHARES, varied: bool = False):
        self.sound = np.load(DATA / "pool.npy", mmap_mode="r")
        self.speech = np.load(DATA / "pool.speech.npy")
        self.rows = json.loads((DATA / "pool.json").read_text(encoding="utf-8"))
        self.groups = {}
        for i, row in enumerate(self.rows):
            if row["fold"] in folds and row["part"] != "test" and (row["set"], row["version"]) in shares and row["length"] >= WINDOW:
                self.groups.setdefault((row["set"], row["version"]), {}).setdefault(row["voice"], []).append(i)
        self.names = [name for name in shares if name in self.groups]
        chance = np.array([shares[name] for name in self.names])
        self.chance = chance / chance.sum()
        self.crossed = {}
        if varied:
            self.other = np.load(DATA / "pool.crossed.npy", mmap_mode="r")
            for i, row in enumerate(json.loads((DATA / "pool.crossed.json").read_text(encoding="utf-8"))):
                self.crossed.setdefault(row["source"], []).append((i, row))
        self.varied = varied
        self.bank = {"music": conditions.Bank("music", "train"), "voices": conditions.Bank("voices", "train")}

    def place(self, i: int, rng: np.random.Generator) -> int:
        """Start of a window where somebody speaks at least half of the time."""
        last = self.rows[i]["length"] - WINDOW
        talk = np.concatenate([[0], np.cumsum(self.speech[i])])
        for _ in range(8):
            start = int(rng.integers(last + 1))
            block = start // BLOCK
            if talk[min(block + WINDOW // BLOCK, len(talk) - 1)] - talk[block] >= 0.5 * (WINDOW // BLOCK):
                break
        return start

    def draw(self, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        x, row = self.voice(rng)
        return conditions.anything(x, rng, self.bank), row

    def voice(self, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
        """A window of somebody's speech, before anything happens to it."""
        voices = self.groups[self.names[rng.choice(len(self.names), p=self.chance)]]
        pieces = voices[list(voices)[rng.integers(len(voices))]]  # every voice has the same chance
        i = pieces[rng.integers(len(pieces))]
        row = self.rows[i]
        start = self.place(i, rng)
        # played a little faster or slower, a voice becomes another person; done for both classes
        size = int(WINDOW * rng.uniform(0.86, 1.16)) if rng.random() < 0.6 else WINDOW
        size = min(size, row["length"])
        start = min(start, row["length"] - size)
        sound = self.sound[i]
        if row["version"] == "tts" and self.crossed and rng.random() < 0.4:
            same = self.crossed[row["source"]]
            k, row = same[rng.integers(len(same))]
            sound = self.other[k]
        x = sound[start : start + size].astype(np.float32) / 32768
        if size != WINDOW:
            x = conditions.fit(soxr.resample(x, size, WINDOW), WINDOW)
        if row["real"] and rng.random() < 0.5:
            x = fakes.neutral(x, rng)
        if self.varied and rng.random() < 0.6:
            x = conditions.microphone(x, rng)
        return x, row


def batches(pool: Pool, count: int, size: int, seed: int, threads: int = 6):
    """`count` batches of `size` windows, prepared ahead by a few threads."""

    def one(k: int):
        return pool.draw(np.random.default_rng([seed, k]))

    with ThreadPoolExecutor(threads) as workers:
        waiting = []
        for b in range(count):
            waiting.append([workers.submit(one, b * size + j) for j in range(size)])
            if len(waiting) > 6 or b == count - 1:
                while waiting and (len(waiting) > 6 or b == count - 1):
                    done = [f.result() for f in waiting.pop(0)]
                    yield np.stack([x for x, _ in done]), [row for _, row in done]


def add_piper() -> None:
    """Add the Piper voices to the pool, and note where somebody speaks in each segment."""
    from build import SAMPLES, load, speech

    rows = json.loads((DATA / "pool.json").read_text(encoding="utf-8"))
    sound = np.load(DATA / "pool.npy", mmap_mode="r")
    if not any(row["set"] == "piper" for row in rows):
        with (HERE / "piper.csv").open(encoding="utf-8", newline="") as file:
            voices = list(csv.DictReader(file))
        out = np.lib.format.open_memmap(DATA / "pool.new.npy", "w+", np.int16, (len(rows) + len(voices), sound.shape[1]))
        out[: len(rows)] = sound
        for i, voice in enumerate(voices, 1):
            name = "-".join(voice["voice"].split("/")[1:3])
            x = load(DATA / "piper" / f"{name}.wav")[: sound.shape[1]]
            out[len(rows), : len(x)] = np.round(x / max(1, np.abs(x).max() / 0.99) * 32767)
            rows.append({"set": "piper", "voice": name, "language": voice["language"], "fold": SAMPLES[voice["language"]], "part": "both", "real": 0, "version": "tts", "length": len(x), "source": -i})
        out.flush()
        del out, sound
        (DATA / "pool.new.npy").replace(DATA / "pool.npy")
        (DATA / "pool.json").write_text(json.dumps(rows), encoding="utf-8")
        sound = np.load(DATA / "pool.npy", mmap_mode="r")
    first = {}
    for i, row in enumerate(rows):
        first.setdefault(row["source"], i)
    with ThreadPoolExecutor(6) as workers:
        found = dict(zip(first, workers.map(lambda i: speech(sound[i].astype(np.float32) / 32768) > 0.5, first.values())))
    np.save(DATA / "pool.speech.npy", np.stack([found[row["source"]] for row in rows]))


def main(count: int, name: str = "draw", size: int = 8) -> None:
    """Write `count` random windows, and what they are."""
    gentle()
    began, rows = time.time(), []
    out = np.lib.format.open_memmap(DATA / f"{name}.npy", "w+", np.int16, (count, WINDOW))
    for b, (x, about) in enumerate(batches(Pool(varied=name == "varied"), count // size, size, seed={"draw": 10, "varied": 11}[name])):
        peak = np.maximum(np.abs(x).max(1, keepdims=True), 1e-6)
        out[b * size : (b + 1) * size] = np.round(x * np.minimum(1, 0.99 / peak) * 32767)
        rows += [{k: row[k] for k in ("set", "voice", "language", "fold", "part", "real", "version", "source")} for row in about]
    out.flush()
    (DATA / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} windows, {len(rows) / (time.time() - began):.0f} per second")


if __name__ == "__main__":
    if not (DATA / "pool.speech.npy").exists():
        add_piper()
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 24000, *sys.argv[2:3])
