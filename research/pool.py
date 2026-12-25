"""Ten-second segments of every training voice, and the copies made from them.

    python research/pool.py
    python research/pool.py crossed    # synthetic voices whose last stage is replaced by another one

The training windows are random cuts of these segments, see draw.py. Folds are those of build.py.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fakes  # noqa: E402
from build import load, speech  # noqa: E402
from common import DATA, RATE, gentle  # noqa: E402

LENGTH = 10 * RATE


def segments() -> list[dict]:
    known = {}  # fold and set of each voice, decided in build.py
    for row in json.loads((DATA / "clean.json").read_text(encoding="utf-8")):
        known[row["clip"].split("/")[0]] = {k: row[k] for k in ("set", "voice", "language", "fold", "real", "part")}

    def read(file: Path) -> list[dict]:
        about = known.get(file.stem)
        if about is None:
            return []
        x = load(file)
        if about["set"] == "lectures":
            x = x[: -20 * RATE]
        pieces = [x[i : i + LENGTH] for i in range(0, max(1, len(x) - LENGTH // 2), LENGTH)]
        return [{**about, "x": p} for p in pieces if (speech(p) > 0.5).mean() > 0.6 or about["set"] != "lectures"]

    files = [f for name in ("lectures", "readers", "neural", "installed") for f in sorted((DATA / name).glob("*.*")) if f.suffix in (".flac", ".wav")]
    with ThreadPoolExecutor(4) as pool:
        return [s for found in pool.map(read, files) for s in found]


def main() -> None:
    gentle()
    began = time.time()
    fakes.hifigan()
    import torch

    torch.set_num_threads(2)
    base = segments()
    jobs = []
    for i, s in enumerate(base):
        jobs.append((i, "real" if s["real"] else "tts"))
        if s["set"] == "lectures":
            jobs += [(i, "neural"), (i, "phase" if i % 2 else "source")]
        elif s["set"] == "readers":
            jobs += [(i, kind) for kind in ("neural", "neural", "neural", "phase", "phase", "source", "source")]
    print(f"{len(base)} segments, {len(jobs)} with the copies ({time.time() - began:.0f} s)", flush=True)
    sound = np.lib.format.open_memmap(DATA / "pool.npy", "w+", np.int16, (len(jobs), LENGTH))
    rows = [None] * len(jobs)

    def write(k: int) -> None:
        i, kind = jobs[k]
        s = base[i]
        x = s["x"]
        if kind in fakes.METHODS:
            x = fakes.make(kind, x, np.random.default_rng([4, k]))
        peak = max(np.abs(x).max(), 1e-6)
        sound[k, : len(x)] = np.round(x * min(1, 0.99 / peak) * 32767)
        rows[k] = {**{key: s[key] for key in ("set", "voice", "language", "fold", "part")}, "real": int(kind == "real"), "version": kind, "length": len(x), "source": i}

    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(write, range(len(jobs))), 1):
            if n % 500 == 0:
                print(f"{n}/{len(jobs)} ({time.time() - began:.0f} s)", flush=True)
    sound.flush()
    (DATA / "pool.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"done in {time.time() - began:.0f} s")


def crossed() -> None:
    """A synthesiser has two halves: one decides how to say the sentence, the other makes the sound.

    Rebuilding a synthetic voice with the methods of fakes.py keeps the first half and changes the
    second, so that a detector cannot rely on the exact pair it met. Writes pool.crossed.npy.
    """
    gentle()
    began = time.time()
    fakes.hifigan()
    import torch

    torch.set_num_threads(1)
    rows, sound = json.loads((DATA / "pool.json").read_text(encoding="utf-8")), np.load(DATA / "pool.npy", mmap_mode="r")
    speech_there = np.load(DATA / "pool.speech.npy")
    jobs = [(i, kind) for i, row in enumerate(rows) if row["version"] == "tts" and row["part"] != "test" for kind in ("neural", "neural", "neural", "phase", "phase", "source", "source")]
    out = np.lib.format.open_memmap(DATA / "pool.crossed.npy", "w+", np.int16, (len(jobs), LENGTH))

    def write(k: int) -> dict:
        i, kind = jobs[k]
        size = rows[i]["length"]
        # the silence that completes the ten seconds stays: PyTorch keeps a plan in memory for every new length
        x = fakes.make(kind, sound[i].astype(np.float32) / 32768, np.random.default_rng([5, k]))[:size]
        out[k, :size] = np.round(x * min(1, 0.99 / max(np.abs(x).max(), 1e-6)) * 32767)
        return {**rows[i], "version": kind}

    with ThreadPoolExecutor(4) as pool:
        made = list(pool.map(write, range(len(jobs))))
    out.flush()
    np.save(DATA / "pool.crossed.speech.npy", speech_there[[i for i, _ in jobs]])
    (DATA / "pool.crossed.json").write_text(json.dumps(made), encoding="utf-8")
    print(f"{len(made)} segments in {time.time() - began:.0f} s")


if __name__ == "__main__":
    crossed() if "crossed" in sys.argv[1:] else main()
