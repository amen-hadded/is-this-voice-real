"""Questions about the finished detectors.

    python research/insight.py bands     # which frequencies does the network trained from zero need?
    python research/insight.py time      # how long must one listen?
    python research/insight.py language  # is it the same in every language?
    python research/insight.py sources   # a kind of real recording left out of the training
    python research/insight.py unknown   # the network trained from zero without any Microsoft voice, next to the others
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, gentle  # noqa: E402
from measure import eer, mean_eer  # noqa: E402


def bands(width: int = 32) -> dict:
    """Hide 1 kHz of the spectrum at a time and see how much the error grows (readers against neural voices)."""
    import torch

    from from_zero import load

    torch.set_num_threads(6)
    rows = json.loads((DATA / "test.json").read_text(encoding="utf-8"))
    sound = np.load(DATA / "test.npy", mmap_mode="r")
    where = ("clean", "same codecs", "noise 20 dB", "echo", "mp3", "opus")
    chosen = [i for i, row in enumerate(rows) if row["set"] in ("readers", "neural") and row["part"] != "train" and row["condition"] in where]
    real = np.array([rows[i]["real"] for i in chosen]) == 1
    condition, fold = np.array([rows[i]["condition"] for i in chosen]), np.array([rows[i]["fold"] for i in chosen])
    starts = [None, *range(0, 256, width)]
    scores = np.zeros((len(starts), len(chosen)), np.float32)
    with torch.inference_mode():
        for k in range(3):
            network = load(str(k))
            for part in np.array_split(np.flatnonzero(fold == k), 12):
                picture = network.picture(torch.from_numpy(sound[[chosen[i] for i in part]].astype(np.float32) / 32768))
                for b, start in enumerate(starts):
                    view = picture.clone()
                    if start is not None:
                        view[:, :, start : start + width] = 0
                    y = network.decide(view)
                    scores[b, part] = (torch.logsumexp(y[:, :2], 1) - torch.logsumexp(y[:, 2:], 1)).numpy()
    found = {}
    for b, start in enumerate(starts):
        error = float(np.mean([eer(scores[b][real & (condition == c)], scores[b][~real & (condition == c)]) for c in where]))
        name = "nothing hidden" if start is None else f"{start * 31.25 / 1000:.0f}-{(start + width) * 31.25 / 1000:.0f} kHz"
        found[name] = error
        print(f"{name:16s} {100 * error:5.1f} %")
    return found


def time() -> dict:
    """Error when the application decides on the average of the first windows, one more each second."""
    from clips import owners

    rows = json.loads((DATA / "clips.json").read_text(encoding="utf-8"))
    clip, _ = owners(rows)
    kind = np.array([row["set"] for row in rows])
    condition = np.array([row["condition"] for row in rows])
    found = {}
    for name in ("zero", "before", "compact", "large", "xl", "max"):
        if not (DATA / f"clips.{name}.npy").exists():
            continue
        s, found[name] = np.load(DATA / f"clips.{name}.npy"), {}
        first = np.concatenate([np.arange(n) for n in np.bincount(clip, minlength=len(rows)) if n])
        for count in range(1, 6):
            kept = first < count
            total = np.bincount(clip[kept], s[kept], len(rows)) / np.maximum(np.bincount(clip[kept], minlength=len(rows)), 1)
            enough = np.bincount(clip, minlength=len(rows)) > 0
            each = [eer(total[enough & (kind == "readers") & (condition == c)], total[enough & (kind == "neural") & (condition == c)]) for c in dict.fromkeys(condition)]
            found[name][f"{4 + count - 1} s"] = float(np.mean(each))
        print(name, ", ".join(f"{k} {100 * v:.1f} %" for k, v in found[name].items()))
    return found


def language() -> dict:
    """Few voices per language: an order of magnitude, not a ranking."""
    from evaluate import Test, detectors

    rows, test, found = json.loads((DATA / "test.json").read_text(encoding="utf-8")), Test(), {}
    spoken = np.array([row["language"] for row in rows[: test.count]])
    for name, values in detectors().items():
        if "all engines" in name:
            s = test.table(values)
            found[name] = {}
            for code in sorted(set(spoken[test.real])):
                real, fake = test.real & (spoken == code), (test.kind == "neural") & (spoken == code)
                found[name][code] = {"error": mean_eer(s, real, fake), "readers": len(set(test.voice[real])), "voices": len(set(test.voice[fake]))}
            print(name, ", ".join(f"{c} {100 * v['error']:.0f} % ({v['readers']}+{v['voices']})" for c, v in found[name].items()))
    return found


def sources() -> dict:
    """A kind of real recording that the detector never met: will it be accused?"""
    from evaluate import Test, detectors

    test, scores, found = Test(), detectors(), {}
    for name in ("compact", "large", "xl", "max"):
        found[name] = {}
        for left_out in ("nothing", "readers", "lectures"):
            s = test.table(scores[f"{name}, " + ("all engines" if left_out == "nothing" else f"without {left_out}")])
            found[name][left_out] = {group: mean_eer(s, test.kind == group, test.kind == "neural") for group in ("readers", "lectures")}
            print(f"{name}, left out: {left_out:9s} error against Microsoft voices: " + ", ".join(f"{group} {100 * v:.1f} %" for group, v in found[name][left_out].items()))
    return found


def unknown() -> dict:
    """Needs from_zero.py train 0 --without neural. Readers of fold 0 against all the Microsoft voices, never heard."""
    import torch

    from from_zero import load
    from evaluate import Test, detectors
    from measure import interval, one_threshold

    torch.set_num_threads(4)
    rows, test = json.loads((DATA / "test.json").read_text(encoding="utf-8")), Test()
    sound, fold = np.load(DATA / "test.npy", mmap_mode="r"), np.array([row["fold"] for row in rows[: test.count]])
    real, fake = test.real & (fold == 0), test.kind == "neural"
    scores = np.zeros(len(rows), np.float32)
    needed = np.flatnonzero(np.tile(real | fake, len(test.names)))
    network = load("0-neural")
    with torch.inference_mode():
        for i in np.array_split(needed, len(needed) // 32):
            scores[i] = network(torch.from_numpy(sound[i].astype(np.float32) / 32768)).numpy()
    others, found = detectors(), {"readers": len(set(test.voice[real])), "voices": len(set(test.voice[fake]))}
    for name, values in {"zero": scores, **{name: others[f"{name}, without neural"] for name in ("compact", "large")}}.items():  # the same voices for the three
        s = test.table(values)
        found[name] = {"error": mean_eer(s, real, fake), "one threshold": one_threshold(s, real, fake), "interval": interval(s, real, fake, test.voice)}
        print(f"{name}, engine never met: {100 * found[name]['error']:.1f} % [{100 * found[name]['interval'][0]:.0f} ; {100 * found[name]['interval'][1]:.0f}]")
    return found


if __name__ == "__main__":
    gentle()
    file = DATA / "insight.json"
    table = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    for name in sys.argv[1:] or ("bands", "time", "language", "sources", "unknown"):
        table[name] = {"bands": bands, "time": time, "language": language, "sources": sources, "unknown": unknown}[name]()
    file.write_text(json.dumps(table, indent=1), encoding="utf-8")
