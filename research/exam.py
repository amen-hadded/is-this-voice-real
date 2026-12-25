"""The first examination: clips of three collections that nothing here has learnt from, next to two large published detectors.

    python research/exam.py hear     # every clip is heard and scored by the detectors of the application that have not done it yet
    python research/exam.py          # the table, and its intervals

Made once, when everything else was decided (see PROTOCOL.md). A detector hears one window per second, as in the
application, and its answers are averaged; a clip shorter than a window is repeated.

The Speech Anti-Spoofing Arena publishes the score that the large detectors give to every clip, heard whole. Some
real clips of DeepVoice were read from the middle of a file: their place says that they are among some thirty
neighbours. The large detectors then get the scores of all these neighbours, each with a small weight.

Max came later, and the scores of its second ear on these clips had been looked at before: for it, this table is only an
indication. Its examination is exam2.py.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, RATE, WINDOW, gentle  # noqa: E402
from measure import eer  # noqa: E402
from others import FOLDER, RIVALS, TEST, lasting, listed, sound, talking  # noqa: E402
from others import table as table_of  # noqa: E402
from remote import contents  # noqa: E402

NEAR = 15  # neighbours on each side of a clip whose exact place is not known
OURS = ("xl", "large", "compact", "aasist", "max")


def clips() -> list[dict]:
    """The clips of the examination that contain speech, by the same rule as for the training."""
    import soundfile

    found = []
    for row in listed():
        if row["part"] == "test" and sound(row).exists():
            x = soundfile.read(sound(row), dtype="float32")[0]
            if talking(x) >= 0.5:
                found.append({**{key: row[key] for key in ("collection", "file", "group", "place", "real", "system", "clip")}, "x": x})
    return found


def cut(x: np.ndarray) -> np.ndarray:
    x = lasting(x)
    return np.stack([x[start : start + WINDOW] for start in range(0, len(x) - WINDOW + 1, RATE)])


def hear() -> None:
    from voicecheck.detector import Detector

    rows, began = clips(), time.time()
    windows = [cut(row.pop("x")) for row in rows]
    owner = np.repeat(np.arange(len(rows)), [len(some) for some in windows])
    x = np.concatenate(windows)
    before = json.loads((DATA / "exam.json").read_text(encoding="utf-8")) if (DATA / "exam.json").exists() else [{} for _ in rows]
    if len(before) != len(rows) or any(old and old["clip"] != row["clip"] for old, row in zip(before, rows)):
        raise SystemExit("exam.json was made with other clips")
    for row, old in zip(rows, before):  # a detector passes the examination once
        row |= {name: old[name] for name in OURS if name in old}
    print(f"{len(rows)} clips, {len(x)} windows", flush=True)
    missing, scores = [name for name in OURS if name not in rows[0]], {}
    if os.environ.get("GPU") == "1" and {"xl", "max"} <= set(missing):
        from wide import application

        scores = application(np.round(x * 32768).clip(-32768, 32767).astype(np.int16))
    for name in [name for name in missing if name not in scores]:
        detector = Detector(name)
        scores[name] = np.array([detector(window) for window in x])
        del detector  # one at a time in memory
        print(f"{name}: {time.time() - began:.0f} s", flush=True)
    for name, values in scores.items():
        for row, value in zip(rows, np.bincount(owner, values) / np.bincount(owner)):
            row[name] = float(value)
    (DATA / "exam.json").write_text(json.dumps(rows, indent=0), encoding="utf-8")


def published(rows: list) -> dict:
    """For each large detector: the scores of the clips, with the number of the clip and the weight of each score."""
    found = {}
    for name in RIVALS:
        said = {}
        for collection in TEST:
            lines = (FOLDER / "rivals" / f"{name}.{collection}.txt").read_text(encoding="utf-8").split("\n")
            said[collection] = {line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in lines if line.strip()}
        order = sorted(clip for clip in said["DeepVoice"] if clip.startswith("DEEPVOICE_REAL"))
        clip, score, weight = [], [], []
        for i, row in enumerate(rows):
            title = row["clip"].replace(" and following", "").rsplit(".", 1)[0]
            title = {"ODSS": title.replace("/", "__"), "DeepVoice": "DEEPVOICE_" + title.replace("/", "_")}.get(row["collection"], title)
            names = [title]
            if row["place"]:  # the clips of a group are in alphabetical order
                start, count = order.index(title), contents(table_of("DeepVoice", row["file"])).row_group(row["group"]).num_rows
                near = start + round(count * row["place"])
                names = order[max(start, near - NEAR) : min(start + count, near + NEAR + 1)]
            clip += [i] * len(names)
            score += [said[row["collection"]][n] for n in names]
            weight += [1 / len(names)] * len(names)
        found[name] = np.array(clip), np.array(score), np.array(weight)
    return found


def answers(rows: list, name: str) -> dict:
    """With the thresholds of the application: the shares of the clips called real, not sure and synthetic."""
    from voicecheck.detector import MODELS

    limits, said = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8")), {}
    for collection in (*TEST, "all"):
        for real, kind in ((1, "real"), (0, "synthetic")):
            s = np.array([row[name] for row in rows if row["real"] == real and collection in (row["collection"], "all")])
            above, below = float((s >= limits["real_above"]).mean()), float((s <= limits["synthetic_below"]).mean())
            said.setdefault(collection, {})[kind] = [above, 1 - above - below, below]
    return said


def table(draws: int = 1000) -> dict:
    rows = json.loads((DATA / "exam.json").read_text(encoding="utf-8"))
    every = np.arange(len(rows))
    detectors = {name: (every, np.array([row[name] for row in rows]), np.ones(len(rows))) for name in OURS if name in rows[0]} | published(rows)
    collection, real = np.array([row["collection"] for row in rows]), np.array([row["real"] for row in rows]) == 1

    def errors(name: str, times: np.ndarray) -> list[float]:
        """Error on each collection, their average, and the error with one threshold for the three. `times`: how often each clip was drawn."""
        clip, score, weight = detectors[name]
        w = weight * times[clip]

        def error(where: np.ndarray) -> float:
            a, b = where & real[clip] & (w > 0), where & ~real[clip] & (w > 0)
            return eer(score[a], score[b], w[a], w[b])

        each = [error(collection[clip] == c) for c in TEST]
        return [*each, float(np.mean(each)), error(np.ones(len(clip), bool))]

    groups = [np.flatnonzero((collection == c) & (real == r)) for c in TEST for r in (True, False)]
    rng, drawn = np.random.default_rng(0), []
    for _ in range(draws):  # the same clips for every detector
        times = np.zeros(len(rows))
        for group in groups:
            np.add.at(times, rng.choice(group, len(group)), 1)
        drawn.append({name: errors(name, times) for name in detectors})
    columns, found = (*TEST, "average", "one threshold"), {}
    print(f"{'error in %':30s}" + "".join(f"{name:>22s}" for name in columns))
    for name in detectors:
        value, low, high = errors(name, np.ones(len(rows))), *np.percentile([d[name] for d in drawn], (2.5, 97.5), axis=0)
        found[name] = {column: [value[i], float(low[i]), float(high[i])] for i, column in enumerate(columns)}
        print(f"{name:30s}" + "".join(f"{100 * value[i]:8.1f} [{100 * low[i]:3.0f} ; {100 * high[i]:3.0f}]" for i in range(len(columns))))
    for one, name in [("xl", name) for name in ("large", "compact", *RIVALS)] + [("max", name) for name in ("xl", *RIVALS) if "max" in detectors]:
        gap = np.array([np.array(d[one]) - np.array(d[name]) for d in drawn])
        value, (low, high) = np.array(errors(one, np.ones(len(rows)))) - errors(name, np.ones(len(rows))), np.percentile(gap, (2.5, 97.5), axis=0)
        found[one][f"against {name}"] = {column: [float(value[i]), float(low[i]), float(high[i])] for i, column in enumerate(columns)}
        print(f"{one + ' against ' + name:30s}" + "".join(f"{100 * value[i]:+8.1f} [{100 * low[i]:+3.0f} ; {100 * high[i]:+3.0f}]" for i in range(len(columns))))
    found["answers"] = {name: answers(rows, name) for name in OURS if name in detectors and name != "aasist"}
    for name, said in found["answers"].items():
        print(f"{name}, clips called real / not sure / synthetic in %: " + ", ".join(f"{c} {kind} " + "/".join(f"{100 * v:.0f}" for v in shares) for c, both in said.items() for kind, shares in both.items()))
    found["clips"] = {c: [int(((collection == c) & real).sum()), int(((collection == c) & ~real).sum())] for c in TEST}
    (DATA / "exam.results.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    return found


if __name__ == "__main__":
    gentle()
    hear() if sys.argv[1:] == ["hear"] else table()
