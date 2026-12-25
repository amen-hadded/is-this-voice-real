"""The tests of the earlier rounds, made again with the decisions of today: before, now, and the difference.

    python research/again.py round7    # XL and Max learnt again in the eighth round
    python research/again.py round8    # Max once more in the ninth
    python research/again.py round10   # and in the eleventh

The two examinations had been made before, once each, and the report keeps their tables as they were. This script tells
what became of them. The folder `round7`, `round8` or `round10` of the data holds what the detectors had said of the same sounds at
the end of that round.

An interval of 95 % comes with each difference: whole voices, or clips, are drawn again, the same ones before and now.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, gentle  # noqa: E402
from exam2 import error, misplaced  # noqa: E402
from measure import interval, mean_eer  # noqa: E402

BEFORE = DATA / sys.argv[1] if len(sys.argv) > 1 else DATA / "round8"
CHANGED = {"round7": ("xl", "max"), "round8": ("max",), "round10": ("max",)}  # the detectors that learnt again after this round


def ours(name: str) -> dict:
    """The voices of section 2 of the report: each kind of fake against the readers, average of the 12 conditions."""
    from evaluate import Test

    test, found = Test(), {}
    old, new = (test.table(np.load(folder / f"scores.{name}.npz")["all engines"]) for folder in (BEFORE, DATA))
    for kind in ("neural", "piper", "installed", "copies", "videos"):
        fake = test.kind == kind
        a, b = mean_eer(old, test.real, fake), mean_eer(new, test.real, fake)
        found[kind] = [a, b, b - a, *interval(new, test.real, fake, test.voice, other=old)]
    return found


def examination(old: np.ndarray, new: np.ndarray, collection: np.ndarray, real: np.ndarray, draws: int) -> dict:
    """Scores of shape (conditions, clips): the error on each collection, their average, and with one threshold for everything."""
    names = list(dict.fromkeys(collection))

    def errors(scores: np.ndarray, times: np.ndarray) -> np.ndarray:
        each = [np.mean([error(s[collection == c], real[collection == c], times[collection == c]) for s in scores]) for c in names]
        return np.array([*each, np.mean(each), error(scores.ravel(), np.tile(real, len(scores)), np.tile(times, len(scores)))])

    groups, rng, gaps = [np.flatnonzero((collection == c) & (real == kind)) for c in names for kind in (True, False)], np.random.default_rng(0), []
    for _ in range(draws):
        times = np.zeros(len(real))
        for group in groups:
            np.add.at(times, rng.choice(group, len(group)), 1)
        gaps.append(errors(new, times) - errors(old, times))
    once = np.ones(len(real))
    a, b, (low, high) = errors(old, once), errors(new, once), np.percentile(gaps, (2.5, 97.5), axis=0)
    return {c: [float(v) for v in (a[i], b[i], b[i] - a[i], low[i], high[i])] for i, c in enumerate((*names, "average", "one threshold"))}


def first(name: str) -> dict:
    old, new = (json.loads((folder / "exam.json").read_text(encoding="utf-8")) for folder in (BEFORE, DATA))
    collection, real = np.array([row["collection"] for row in new]), np.array([row["real"] for row in new]) == 1
    return examination(*(np.array([[row[name] for row in rows]]) for rows in (old, new)), collection, real, 1000)


def second(name: str) -> dict:
    from exam2 import rows

    found = rows()
    collection, real = np.array([row["collection"] for row in found]), np.array([row["real"] for row in found]) == 1
    old, new = (np.load(folder / f"exam2.{name}.npy").reshape(-1, len(found)) for folder in (BEFORE, DATA))
    clean = examination(old[:1], new[:1], collection, real, 1000)
    # clips on the wrong side of the best threshold of their collection
    clean["wrong side"] = [sum(misplaced(s[0][collection == c], real[collection == c]) for c in dict.fromkeys(collection)) for s in (old, new)]
    return {"clean": clean, "conditions": examination(old, new, collection, real, 200)}


if __name__ == "__main__":
    gentle()
    table = {}
    for name in CHANGED[BEFORE.name]:
        table[name] = {"ours": ours(name), "first examination": first(name)}
        table[name] |= {f"second examination, {part}": said for part, said in second(name).items()}
        for test, said in table[name].items():
            print(f"\n{name}, {test}: before, now, difference and its interval")
            for column, values in said.items():
                if column == "wrong side":
                    print(f"  {column:16s} {values[0]} clips, {values[1]} clips")
                else:
                    print(f"  {column:16s} {100 * values[0]:5.1f} {100 * values[1]:5.1f} {100 * values[2]:+6.1f} [{100 * values[3]:+5.1f} ; {100 * values[4]:+5.1f}]")
    (DATA / "again.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
