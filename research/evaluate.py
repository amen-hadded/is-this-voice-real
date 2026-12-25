"""Tables of results on the test windows, for every detector that has been scored.

    python research/evaluate.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, ONE_VOICE  # noqa: E402
from conditions import TESTS, UNSEEN  # noqa: E402
from measure import eer, interval, mean_eer, one_threshold, quantile, threshold  # noqa: E402

ENGINES = ("neural", "piper", "installed", "copies", "videos")
WRONG = 0.05  # share of mistakes accepted for each verdict, on one window
MAYBE = 0.15  # the same for the side that is only probable
# what each detector replaced: "zero" is from_zero.py, "before" listened with wav2vec 2.0 alone, both from the third round
BEFORE = {"compact": "zero", "large": "before", "xl": "large", "max": "xl"}


def kinds(rows: list) -> np.ndarray:
    """Kind of voice of the training windows: a set, or copies for the fakes made here."""
    return np.array(["copies" if row["set"] in ("readers", "lectures") and not row["real"] else row["set"] for row in rows])


def original_head(last: np.ndarray) -> np.ndarray:
    """Decision of the public wav2vec 2.0 model: a function of the mean of its last layer."""
    head = np.load(DATA / "original_head.npz")
    logits = (last @ head["a"].T + head["b"]) @ head["c"].T + head["d"]
    return logits[:, 1] - logits[:, 0]


def detectors() -> dict:
    """Scores of the test windows, for each detector. High means real."""
    found = {}
    aasist = DATA / "test.aasist.npy"
    if aasist.exists() and int(aasist.with_suffix(".done").read_text()) == len(np.load(aasist, mmap_mode="r")):
        found["AASIST, original"] = np.load(aasist)
    found["public wav2vec 2.0"] = original_head(np.load(DATA / "test.features.npy", mmap_mode="r")[:, 12, :768].astype(np.float32))
    for file in sorted(DATA.glob("scores.*.npz")):
        for name, values in np.load(file).items():
            found[f"{file.name.split('.')[1]}, {name}"] = values
    return found


def left_out_scores(name: str):
    """Training windows, each scored by the network that never heard its voice. None for detectors not trained here.

    A slow detector heard only some of them: the others have no score, and are left aside.
    """
    detector, _, experiment = name.partition(", ")
    file = DATA / f"draw.{detector}.npy"
    if experiment != "all engines" or not file.exists():
        return None, None
    rows, scores = json.loads((DATA / "draw.json").read_text(encoding="utf-8")), np.load(file)
    new = np.array([row["voice"] not in ONE_VOICE for row in rows]) & ~np.isnan(scores)
    return [row for row, good in zip(rows, new) if good], scores[new]


def limits(name: str, left_out: int | None = None, collections: bool = True) -> dict | None:
    """Thresholds of the application, set on training windows.

    To measure the verdicts on one fold, leave it out: its voices must not choose the thresholds either.
    A detector that also learnt from the collections of others.py, or from the windows of today.py, was asked about them
    too, by the committee that had not met them. Each of these families weighs as much as our own voices, unless
    `collections` is false: our voices then decide alone.
    """
    rows, s = left_out_scores(name)
    if rows is None:
        return None
    kept = np.array([row["fold"] != left_out for row in rows])
    families = [(s[kept & (np.array([row["real"] for row in rows]) == 1)], s[kept & (np.array([row["version"] for row in rows]) == "tts")])]
    for more in ("others", "today") if collections else ():
        file = DATA / f"{more}.{name.partition(', ')[0]}.npy"
        if file.exists() and len(scores := np.load(file)):
            rows = json.loads((DATA / f"{more}.json").read_text(encoding="utf-8"))
            ours = np.array([row.get("from") == "draw" for row in rows])  # our own voices, once more: the same rules as above
            good = ~np.isnan(scores) & ~np.array([o and (row["voice"] in ONE_VOICE or row["fold"] == left_out or row["version"] not in ("real", "tts")) for row, o in zip(rows, ours)])
            true = np.array([row["real"] for row in rows]) == 1
            families.append((scores[good & true], scores[good & ~true]))
    real, fake = (np.concatenate(some) for some in zip(*families))
    w_real, w_fake = (np.repeat([1 / len(one) for one in some], [len(one) for one in some]) if len(families) > 1 else None for some in zip(*families))
    middle = threshold(real, fake, w_real, w_fake)
    (above, below), maybe = ((max(quantile(fake, 1 - wrong, w_fake), middle), min(quantile(real, wrong, w_real), middle)) for wrong in (WRONG, MAYBE))
    return {"real_above": above, "synthetic_below": below, "middle": middle, "maybe": maybe}


def inside(name: str) -> dict | None:
    """The same error on training windows: it chooses between detectors without looking at the test."""
    rows, s = left_out_scores(name)
    if rows is None:
        return None
    kind = kinds(rows)
    return {engine: eer(s[kind == "readers"], s[kind == engine]) for engine in ENGINES if engine != "videos"}


class Test:
    def __init__(self):
        rows = json.loads((DATA / "test.json").read_text(encoding="utf-8"))
        self.names = list(TESTS)
        self.count = len(rows) // len(self.names)
        self.kind = np.array(["aside" if row["part"] == "train" else row["set"] for row in rows[: self.count]])
        self.voice = np.array([row["voice"] for row in rows[: self.count]])
        self.fold = np.array([row["fold"] for row in rows[: self.count]])
        self.real = self.kind == "readers"

    def table(self, values: np.ndarray) -> np.ndarray:
        return values.reshape(len(self.names), self.count)


def main() -> dict:
    test, results = Test(), {}
    print(f"{'error in %, average of 12 conditions':38s}" + "".join(f"{name:>10s}" for name in ENGINES) + "   | neural voices, by condition: " + ", ".join(test.names))
    for name, values in detectors().items():
        s = test.table(values)
        mean = {engine: mean_eer(s, test.real, test.kind == engine) for engine in ENGINES}
        clean = {engine: eer(s[0][test.real], s[0][test.kind == engine]) for engine in ENGINES}
        low, high = interval(s, test.real, test.kind == "neural", test.voice)
        each = {c: eer(s[i][test.real], s[i][test.kind == "neural"]) for i, c in enumerate(test.names)}
        results[name] = {"mean": mean, "clean": clean, "interval": [low, high], "by condition": each}
        results[name]["one threshold"] = {engine: one_threshold(s, test.real, test.kind == engine) for engine in ENGINES}
        results[name]["unseen conditions"] = float(np.mean([each[c] for c in UNSEEN]))
        print(f"{name:38s}" + "".join(f"{100 * mean[e]:10.1f}" for e in ENGINES) + f"   | [{100 * low:.0f} ; {100 * high:.0f}]  " + " ".join(f"{100 * v:4.0f}" for v in each.values()))
        place = limits(name)
        if place:
            own, verdicts = [limits(name, k) for k in range(3)] + [place], {}  # the last one for videos, which have no fold
            above, below = (np.array([p[side] for p in own])[test.fold] for side in ("real_above", "synthetic_below"))
            for group in ("readers", "lectures", *ENGINES):
                g = test.kind == group
                verdicts[group] = {"real": float((s > above)[:, g].mean()), "synthetic": float((s < below)[:, g].mean())}
            results[name] |= {"limits": place, "verdicts": verdicts, "inside": inside(name)}
            print("    one threshold for all conditions: " + ", ".join(f"{engine} {100 * v:.1f} %" for engine, v in results[name]["one threshold"].items()))
            print("    inside the training folds: " + ", ".join(f"{engine} {100 * v:.1f} %" for engine, v in results[name]["inside"].items()))
            print("    verdict real / synthetic, in %: " + ", ".join(f"{g} {100 * v['real']:.0f}/{100 * v['synthetic']:.0f}" for g, v in verdicts.items()))
    found = detectors()
    for new, old in BEFORE.items():
        for training, asked in (("all engines", ENGINES), *((f"without {engine}", (engine,)) for engine in ENGINES[:4])):
            if f"{new}, {training}" in found and f"{old}, {training}" in found:
                a, b, gain = test.table(found[f"{new}, {training}"]), test.table(found[f"{old}, {training}"]), {}
                for engine in asked:
                    fake = test.kind == engine
                    gain[engine] = [mean_eer(a, test.real, fake) - mean_eer(b, test.real, fake), *interval(a, test.real, fake, test.voice, other=b)]
                results[f"{new}, {training}"]["change"] = gain
                print(f"{new} against {old}, {training}, in points of error: " + ", ".join(f"{engine} {100 * v[0]:+.1f} [{100 * v[1]:+.1f} ; {100 * v[2]:+.1f}]" for engine, v in gain.items()))
    (DATA / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


if __name__ == "__main__":
    main()
