"""Choose the settings of the detectors inside the training folds.

    python research/choose.py              # every setting below
    python research/choose.py marks        # only the table, and the choice for each fold

Learn on one third of the voices, check on another, for the six pairs. The mark of a setting is the
average of three errors: a new voice, a new engine, a new kind of recording (see PROTOCOL.md). For
the test on one third of the voices, only the pairs made of the two other thirds choose.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ONE_VOICE, gentle  # noqa: E402
from head import FAKE, REAL, Heard, fit, kinds, paint, score, weights  # noqa: E402
from measure import eer  # noqa: E402

PAIRS = [(a, b) for a in range(3) for b in range(3) if a != b]  # learn on a, check on b
ENGINES = ("neural", "piper", "installed")
VARIANTS = ("nothing", *ENGINES, *REAL)  # what is left out of the training
WAVE = (0, 1, 2, 3)

TRIED = {"wave 0-3": {"ears": {"wave": WAVE}}}  # the detector of the third round
TRIED |= {f"whisper {layer}": {"ears": {"whisper": (layer,)}} for layer in range(7)}
for first, last in ((0, 2), (1, 3), (2, 4), (0, 3), (0, 6)):
    TRIED[f"whisper {first}-{last}"] = {"ears": {"whisper": tuple(range(first, last + 1))}}
for first, last in ((0, 2), (1, 3), (0, 3)):
    TRIED[f"wave 0-3 with whisper {first}-{last}"] = {"ears": {"wave": WAVE, "whisper": tuple(range(first, last + 1))}}
# a simpler decision, see `paint` in head.py
for ear, best in (("whisper", 1), ("wave", 2)):
    for layer, soft in ((best, 0.5), (best - 1, 0.8), (best, 0.8), (best + 1, 0.8), (best, 0.95)):
        TRIED[f"portraits, {ear} {layer}, {soft}"] = {"ears": {ear: (layer,)}, "soft": soft}
# more varied training windows, see draw.py; as many steps as with the first ones
MORE = ", varied"
TRIED |= {"wave 0-3" + MORE: {"ears": {"wave": WAVE}, "windows": ("draw", "varied"), "epochs": 4},
          "whisper 1" + MORE: {"ears": {"whisper": (1,)}, "windows": ("draw", "varied"), "epochs": 4},
          "portraits, wave 2, 0.8" + MORE: {"ears": {"wave": (2,)}, "soft": 0.8, "windows": ("draw", "varied")},
          "portraits, whisper 1, 0.8" + MORE: {"ears": {"whisper": (1,)}, "soft": 0.8, "windows": ("draw", "varied")}}
# the same decision learnt again from other random numbers: is it worth asking several of them?
TRIED |= {f"whisper 1, again {seed}": {"ears": {"whisper": (1,)}, "seed": seed} for seed in (1, 2)}
# other ways of learning, on the lightest ear: forget more, learn less long, a smaller or a larger decision, more copies
LEARNING = {"forget 60 %": {"drop": 0.6}, "3 rounds": {"epochs": 3}, "inner 32": {"inner": 32}, "inner 512": {"inner": 512}, "decay 0.5": {"decay": 0.5},
            "half copies": {"fake": {"neural": 0.25, "piper": 0.15, "installed": 0.1, "copies": 0.5}}, "mix evenly": {"mix": 1.0}}
TRIED |= {f"whisper 1, {name}": {"ears": {"whisper": (1,)}, **change} for name, change in LEARNING.items()}
# several decisions trained apart, whose answers are added
EAR, WAY = ("whisper 1", "portraits, whisper 1, 0.8"), ("wave 0-3", "portraits, wave 2, 0.8")
SUMS = {"sum, whisper": EAR, "sum, wave": WAY, "sum, both networks": (EAR[0], WAY[0]), "sum, both portraits": (EAR[1], WAY[1]), "sum, all four": EAR + WAY,
        "sum, all four" + MORE: tuple(name + MORE for name in EAR + WAY)}


def attempt(name: str) -> str:
    """Scores of the checked windows, for each pair and each variant: (variants, pairs, windows)."""
    gentle()
    torch.set_num_threads(4)
    began, settings = time.time(), dict(TRIED[name])
    windows = settings.pop("windows", ("draw",))  # the first ones are also those that are checked
    rows = [json.loads((DATA / f"{w}.json").read_text(encoding="utf-8")) for w in windows]
    count = len(rows[0])
    rows = sum(rows, [])
    kind, fold = kinds(rows), np.array([row["fold"] for row in rows])
    x = Heard(windows, settings.pop("ears"))
    fake = settings.pop("fake", FAKE)
    out = np.full((len(VARIANTS), len(PAIRS), count), np.nan, np.float32)
    for learn in range(3):
        shares = [weights(kind, fold == learn, *({k: v for k, v in all.items() if k != left_out} for all in (fake, REAL))) for left_out in VARIANTS]
        for i, head in enumerate((paint if "soft" in settings else fit)(x, kind, shares, **settings)):
            for j, (a, check) in enumerate(PAIRS):
                if a == learn:
                    checked = np.flatnonzero((fold == check)[:count] & (kind != "aside")[:count])
                    out[i, j, checked] = score(head, x, checked)
    (DATA / "choose").mkdir(exist_ok=True)
    np.save(DATA / "choose" / f"{name}.npy", out)
    return f"{name}: {time.time() - began:.0f} s"


class Judge:
    def __init__(self):
        rows = json.loads((DATA / "draw.json").read_text(encoding="utf-8"))
        self.kind = kinds(rows)
        self.kind[[row["voice"] in ONE_VOICE for row in rows]] = "aside"

    def errors(self, out: np.ndarray) -> np.ndarray:
        """(new voice, new engine, new recording) for each pair."""
        table = np.zeros((len(PAIRS), 3))
        for j in range(len(PAIRS)):
            def error(left_out: str, real: str, fake: str) -> float:
                s = out[VARIANTS.index(left_out), j]
                there = ~np.isnan(s)
                return eer(s[there & (self.kind == real)], s[there & (self.kind == fake)])

            table[j] = (np.mean([error("nothing", "readers", engine) for engine in ENGINES]),
                        np.mean([error(engine, "readers", engine) for engine in ENGINES]),
                        np.mean([error(real, real, "neural") for real in REAL]))
        return table


def marks(tables: dict) -> dict:
    """Lowest mark for the application, and for the test on each fold."""
    found = {}
    for who, pairs in {"application": range(6), **{f"fold {k}": [j for j, pair in enumerate(PAIRS) if k not in pair] for k in range(3)}}.items():
        found[who] = min(tables, key=lambda name: tables[name][list(pairs)].mean())
    return found


def main(chosen: list) -> None:
    began = time.time()
    if chosen != ["marks"]:
        waiting = [name for name in TRIED if not (DATA / "choose" / f"{name}.npy").exists() and (not chosen or name in chosen)]
        with ProcessPoolExecutor(3) as pool:
            for line in pool.map(attempt, waiting):
                print(line, flush=True)
    judge, tables = Judge(), {}
    print(f"{'error in %':36s} new voice  new engine  new recording   mark   (fold 0, 1, 2)")
    for name, parts in {**{name: (name,) for name in TRIED}, **SUMS}.items():
        files = [DATA / "choose" / f"{part}.npy" for part in parts]
        if all(file.exists() for file in files):
            t = tables[name] = judge.errors(sum(np.load(file) for file in files))
            each = [t[[j for j, pair in enumerate(PAIRS) if k not in pair]].mean() for k in range(3)]
            print(f"{name:36s}" + "".join(f"{100 * v:11.1f}" for v in t.mean(0)) + f"{100 * t.mean():10.2f}   (" + ", ".join(f"{100 * v:.1f}" for v in each) + ")")
    print(marks(tables))
    (DATA / "choose.json").write_text(json.dumps({name: t.tolist() for name, t in tables.items()}, indent=1), encoding="utf-8")
    print(f"{time.time() - began:.0f} s")


if __name__ == "__main__":
    gentle()
    main(sys.argv[1:])
