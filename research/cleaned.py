"""Is a real voice accused once a call application has removed its background noise?

    python research/cleaned.py

Microsoft voices have almost perfect silences; human recordings do not, until a call application
cleans them. The readers and the Microsoft voices of the test are cleaned (see `cleaned` in
conditions.py), then judged by the decisions that never heard them.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, gentle  # noqa: E402
from conditions import cleaned, noise  # noqa: E402
from evaluate import Test, limits  # noqa: E402
from measure import eer  # noqa: E402

CASES = {
    "as recorded": lambda x, rng: x,
    "cleaned": lambda x, rng: cleaned(x),
    "noise 15 dB, then cleaned": lambda x, rng: cleaned(noise(x, 15, rng, slope=1)),
}


def main() -> dict:
    import head
    from features import listen
    from wide import committees

    test, sound, heads = Test(), np.load(DATA / "test.npy", mmap_mode="r"), head.load()
    where = np.flatnonzero(test.real | (test.kind == "neural"))  # the first windows of the test are the clean ones
    real, fold, found = test.real[where], test.fold[where], {}
    for case, change in CASES.items():
        x = np.stack([change(sound[i].astype(np.float32) / 32768, np.random.default_rng([8, i])) for i in where])
        x *= np.minimum(1, 0.99 / np.maximum(np.abs(x).max(1, keepdims=True), 1e-6))
        x = np.round(x * 32767).astype(np.int16)
        heard, scores = listen(x), {"xl": committees(x)[fold, np.arange(len(x))]}
        scores["max"] = scores["xl"] + committees(x, detector="max")[fold, np.arange(len(x))]
        for name in ("compact", "large"):
            scores[name] = np.zeros(len(x))
            for k in range(3):
                scores[name][fold == k] = head.answer(name, heads[k], {ear: values[fold == k] for ear, values in heard.items()})
        for name, s in scores.items():
            row = {"error": eer(s[real], s[~real])}
            own = [limits(f"{name}, all engines", k) for k in range(3)]
            if own[0]:  # only the detectors trained here have thresholds
                above, below = (np.array([own[k][side] for k in fold]) for side in ("real_above", "synthetic_below"))
                for group, mask in (("readers", real), ("neural", ~real)):
                    row[group] = {"real": float((s > above)[mask].mean()), "synthetic": float((s < below)[mask].mean())}
            found.setdefault(name, {})[case] = row
    for name, rows in found.items():
        for case, row in rows.items():
            print(f"{name:20s} {case:26s} error {100 * row['error']:4.1f} %   " + "   ".join(f"{group}: real {100 * row[group]['real']:3.0f} %, synthetic {100 * row[group]['synthetic']:3.0f} %" for group in ("readers", "neural") if group in row))
    return found


if __name__ == "__main__":
    gentle()
    (DATA / "cleaned.json").write_text(json.dumps(main(), indent=1), encoding="utf-8")
