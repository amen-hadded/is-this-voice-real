"""Put the finished detectors in the application.

    python research/final.py compact    # voicecheck/models/compact.onnx and .json
    python research/final.py large      # voicecheck/models/large.head.npz and .json, then the ONNX file
    python research/final.py xl         # voicecheck/models/xl.head.npz and .json, then the ONNX file
    python research/final.py max        # voicecheck/models/max.head.npz and .json, then the ONNX file
    python research/final.py describe   # the .json files only, once quick.py has set the limits of the first seconds and live.py has counted

Three committees were trained, each without one third of the voices, and measured on that third. The
application uses the average of the three. Large adds its answer to the one of Compact, and Max to the
one of XL: their files only hold what the other model does not have.
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "tools")]
from common import DATA, LEANING, WINDOW, convert, gentle  # noqa: E402
from evaluate import Test, detectors, limits  # noqa: E402
from head import DETECTORS, Committees, load  # noqa: E402
from measure import one_threshold  # noqa: E402
from small import together  # noqa: E402
from voicecheck.detector import BUILT, MODELS  # noqa: E402

ABOUT = {
    "compact": {
        "name": "Compact", "source": "https://huggingface.co/Systran/faster-whisper-base", "license": "MIT",
        "note": "first layer of the ear of Whisper base, with decisions trained in this project; see docs/REPORT.md"},
    "large": {
        "name": "Large", "adds": ["compact"], "source": "https://huggingface.co/mo-thecreator/Deepfake-audio-detection", "license": "Apache-2.0",
        "note": "the compact model, and the first layers of the public network above with decisions trained in this project; see docs/REPORT.md"},
    "xl": {
        "name": "XL", "source": "https://huggingface.co/onnx-community/wav2vec2-xls-r-300m-ONNX", "license": "Apache-2.0",
        "note": "the first layers of XLS-R 300M, with decisions trained in this project, partly on clips that exclude commercial use; see docs/REPORT.md"},
    "max": {
        "name": "Max", "adds": ["xl"], "source": "https://huggingface.co/varunpadavala/cfic-pellav2-k12-int8", "license": "MIT",
        "note": "XL, and the first layers of the published detector Pellav2 (Sadanie, 2026) with decisions trained in this project, partly on clips that exclude commercial use; see docs/REPORT.md"},
}


def probable_answers(name: str) -> int | None:
    """How often an answer that is only probable was right at the end of the clips of the last examination, in %. People and
    machines weigh the same."""
    file, found = DATA / "live.results.json", []
    said = json.loads(file.read_text(encoding="utf-8")).get(name, {}).get("today", {}) if file.exists() else {}
    for groups in (("synthetic, now", "ReplayDF, synthetic, now"), ("people, now", "ReplayDF, people, now")):
        count = [sum(said[group]["all"]["count"] * said[group]["all"][word] for group in groups if group in said) for word in ("probably right", "probably wrong")]
        total = sum(said[group]["all"]["count"] for group in groups if group in said)
        found.append([one / max(total, 1) for one in count])
    right, wrong = map(sum, zip(*found))
    return round(100 * right / (right + wrong)) if right + wrong else None


def recent_voices(name: str) -> dict:
    """In the examination of recent voices, the share of the synthetic ones that are recognised, probably or not, and of the people taken for one."""
    file = DATA / "live.results.json"
    found = json.loads(file.read_text(encoding="utf-8")).get(name, {}).get("today", {}) if file.exists() else {}
    if "synthetic, now" not in found:
        return {}
    machines, people = found["synthetic, now"]["all"], found["people, now"]["all"]
    return {"recent_percent": round(100 * (machines["right"] + machines["probably right"])), "accused_percent": round(100 * (people["wrong"] + people["probably wrong"]))}


def describe(name: str) -> None:
    """Name, thresholds and measured error, read by the application."""
    test, scores, first_seconds = Test(), detectors(), DATA / "quick.json"
    values = test.table(scores[f"{name}, all engines"])
    # the application does not know the condition: one threshold serves in all of them
    engines = {engine: one_threshold(values, test.real, test.kind == engine) for engine in ("neural", "piper", "installed")}
    unknown = {engine: one_threshold(test.table(scores[f"{name}, without {engine}"]), test.real, test.kind == engine) for engine in engines}
    place = limits(f"{name}, all engines")
    fakes = test.real | np.isin(test.kind, list(engines))
    quick = json.loads(first_seconds.read_text(encoding="utf-8")) if first_seconds.exists() else {}
    known, probable = name in LEANING and name in quick and len(quick[name]["early"][-1][-1]) > 3, probable_answers(name)
    content = {
        **ABOUT[name], "samples": WINDOW,
        "real_above": round(place["real_above"], 2), "synthetic_below": round(place["synthetic_below"], 2),
        # between these two limits and the ones above, one side is only probable
        **({"maybe": [round(limit, 2) for limit in place["maybe"]]} if known else {}),
        # stricter limits for a voice that has just begun: seconds of sound, real above, synthetic below, and the same for what is probable
        **({"early": [row if known else row[:3] for row in quick[name]["early"][-1]]} if name in quick else {}),
        "measured": {
            "date": time.strftime("%Y-%m-%d"),
            "eer_percent": round(100 * float(np.mean(list(engines.values()))), 1),
            "unknown_engine_percent": round(100 * float(np.mean(list(unknown.values()))), 1),
            "real_voices": len(set(test.voice[test.real])), "synthetic_voices": len(set(test.voice[fakes & ~test.real])),
            "conditions": len(test.names), "reliable": True, **({"probable_percent": probable} if known and probable else {}),
            **recent_voices(name),
        },
    }
    text = re.sub(r"\[\s+([^][]+?)\s+\]", lambda some: f"[{' '.join(some[1].split())}]", json.dumps(content, indent=2))  # short lists on one line
    (MODELS / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


def compact() -> None:
    from whisper_ear import network

    committees = [{name: heads[name] for name in DETECTORS["compact"]} for heads in load().values()]
    convert(Committees(network(1), committees).eval(), MODELS / "compact.onnx", keep=("fourier",))  # the sines of the spectrum need all their precision
    describe("compact")


def large() -> None:
    from build_large import build

    numbers = {}
    for k, heads in load().items():
        for name in DETECTORS["wave"]:
            for key, value in heads[name].state_dict().items():
                value, place = value.numpy().astype(np.float32), f"{k}|{name}|{key}"
                if value.size > 100_000:  # on 8 bits, with the scales that `shrink` finds again later
                    numbers[place + "|scale"] = scale = np.abs(value).max(axis=0) / 127
                    value = np.round(value / scale).astype(np.int8)
                numbers[place] = value
    np.savez_compressed(MODELS / "large.head.npz", **numbers)
    print(f"decisions: {(MODELS / 'large.head.npz').stat().st_size / 1e6:.1f} MB")
    build(MODELS / "large.head.npz", BUILT / "large.onnx", download=False)
    describe("large")


def average(name: str) -> Path:
    """The average of the three committees of wide.py: one weighted sum for each layer again, or one network with the questions of all three."""
    numbers, target = dict(np.load(DATA / f"{name}.npz")), MODELS / f"{name}.head.npz"
    if "ask" in numbers:
        numbers = together(numbers)
        step = np.abs(numbers["ask"]).max(axis=1, keepdims=True) / 127
        numbers |= {"ask": np.round(numbers["ask"] / step).astype(np.int8), "ask step": step.astype(np.float32)}  # on 8 bits, four times smaller
        numbers = {name: value.astype(np.float32) if name in ("middle", "spread", "ask bias", "add", "add bias") else value for name, value in numbers.items()}
    else:
        numbers |= {"weight": numbers["weight"].mean(0), "bias": numbers["bias"].mean(0).sum()}
    np.savez_compressed(target, **numbers)
    print(f"decisions: {target.stat().st_size / 1e6:.2f} MB")
    return target


def xl() -> None:
    from build_large import build_xl

    build_xl(average("xl"), BUILT / "xl.onnx", download=False)
    describe("xl")


def maximum() -> None:
    from build_large import build_max

    build_max(average("max"), BUILT / "max.onnx", download=False)
    describe("max")


if __name__ == "__main__":
    gentle()
    for name in sys.argv[1:]:
        {"compact": compact, "large": large, "xl": xl, "max": maximum, "describe": lambda: list(map(describe, ABOUT))}[name]()
