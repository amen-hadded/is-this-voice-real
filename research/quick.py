"""Seventh round: what a detector knows after one, two or three seconds, and how clear a short sound must be to get an answer.

    python research/quick.py speech 1700           # where the speech is in the training windows, taken in a random order
    python research/quick.py hear pellav2 1 1700   # what an ear hears in their first second; also xlsr, whisper and wave, and 2 or 3 seconds
    python research/quick.py ... 4000 today        # both steps for the windows of the eighth round
    python research/quick.py share                 # how many wrong answers Max may add, to choose ADDED
    python research/quick.py limits max            # error after 1, 2, 3 and 4 seconds, and the limits for the application

Nothing is learnt here. The decisions are those of wide.py and head.py, trained on windows of four seconds. Each
window is scored by the committee that heard neither its voice nor its collection.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import AWAY, DATA, ONE_VOICE, WINDOW, gentle  # noqa: E402
from measure import eer  # noqa: E402
from small import answers  # noqa: E402

BLOCK = 512  # samples, 32 ms: the step of the application
HOME = DATA / "quick"
FILES = ("draw", "others", "called")
# for each ear: its file, the layers that decide, the word used for it in the names of the files of whole windows
EARS = {
    "pellav2": ("pellav2.6.onnx", (4, 5, 6), "pellav2"),
    "xlsr": ("xlsr7.light.onnx", (5, 6, 7), "xlsr"),
    "whisper": ("whisper6.onnx", (1,), "whisper"),
    "wave": ("backbone6.onnx", (0, 1, 2, 3), "features"),
}
ANY_LENGTH = ("pellav2", "xlsr")  # the others only take whole windows: a short sound is repeated, as the application does
DETECTORS = {"compact": ("whisper",), "large": ("whisper", "wave"), "xl": ("xlsr",), "max": ("xlsr", "pellav2")}
SECONDS = (1, 2, 3)
ADDED = 0.005  # share of wrong answers that a look at a short sound may add to those of the whole window
# how many windows set the limits: those of the earlier rounds, then those of today.py. Compact and Large never met the last ones
COUNTS = {"compact": (1700, 0), "large": (1700, 0), "xl": (6700, 6000), "max": (6700, 6000)}


def windows(today: bool = False) -> list[tuple[str, int]]:
    """Training windows in a random order: a calculation that is stopped early saw a bit of everything.

    Those of the earlier rounds are the ones that the second ear of Max could hear at that time, on the processor.
    """
    if not today and (HOME / "windows.json").exists():
        return [(name, i) for name, i in json.loads((HOME / "windows.json").read_text(encoding="utf-8"))]
    every = [(name, i) for name in (("today",) if today else FILES) for i in range(len(json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))))]
    return [every[i] for i in np.random.default_rng(41).permutation(len(every))]


def beside(what: str, today: bool) -> Path:
    return HOME / f"{what}{'.today' * today}.npy"


def cut(sound: np.ndarray, seconds: int, many: int = 1) -> np.ndarray:
    """Pieces of a window: the first one begins with it, and several cover it."""
    long = seconds * 32 * BLOCK
    return np.stack([sound[start : start + long] for start in np.linspace(0, WINDOW - long, many).astype(int)]).astype(np.float32) / 32768


def speech(count: int, today: bool = False) -> None:
    from voicecheck import vad

    HOME.mkdir(exist_ok=True)
    sounds = {name: np.load(DATA / f"{name}.npy", mmap_mode="r") for name in (("today",) if today else FILES)}

    def spoken(part: list) -> np.ndarray:
        session, found = vad.open_session(), []
        for name, place in part:
            sound, listen = sounds[name][place].astype(np.float32) / 32768, vad.SpeechDetector(session)
            found.append([round(100 * listen(block)) for block in sound[: WINDOW // BLOCK * BLOCK].reshape(-1, BLOCK)])
        return np.array(found, np.uint8)

    some = windows(today)[:count]
    with ThreadPoolExecutor(4) as pool:
        np.save(beside("speech", today), np.concatenate(list(pool.map(spoken, [some[i : i + 100] for i in range(0, len(some), 100)]))))


def hear(ear: str, seconds: int, count: int, today: bool = False) -> None:
    """What an ear hears in the first seconds of `count` windows."""
    import features

    (file, layers, _), whole = EARS[ear], ear not in ANY_LENGTH
    asked, target = windows(today), beside(f"{ear}.{seconds}s", today)
    sounds, network = {name: np.load(DATA / f"{name}.npy", mmap_mode="r") for name in (("today",) if today else FILES)}, features.ear(DATA / file)

    def heard(some: list) -> np.ndarray:
        pieces = np.concatenate([cut(sounds[name][place], seconds) for name, place in some])
        if whole:
            pieces = np.stack([np.resize(piece, WINDOW) for piece in pieces])
        return network(pieces)[:, layers]

    if not target.exists():
        np.lib.format.open_memmap(target, "w+", np.float16, (len(asked), 1, *heard(asked[:1]).shape[1:]))[:] = np.nan
    out, began = np.lib.format.open_memmap(target, "r+"), time.time()
    left = [i for i in range(min(count, len(asked))) if np.isnan(out[i, 0, 0, 0])]  # a calculation that was stopped goes on from there
    each = features.parcel(WINDOW if whole else seconds * 32 * BLOCK)
    for turn, done in enumerate(range(0, len(left), each)):
        some = left[done : done + each]
        out[some, 0] = heard([asked[i] for i in some])
        if turn % 100 == 99 or done + each >= len(left):
            out.flush()
            print(f"{ear}, {seconds} s: {min(done + each, len(left))}/{len(left)}  {(done + each) / (time.time() - began):.1f} windows/s", flush=True)


class Voices:
    """The first windows of `windows`, `count` from the earlier rounds and `recent` from today.py, with what is known about them."""

    def __init__(self, count: int, recent: int = 0):
        self.parts = [(today, some) for today, some in ((False, windows()[:count]), (True, windows(True)[:recent] if recent else [])) if some]
        self.asked = [one for _, some in self.parts for one in some]
        rows = {name: json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")) for name in {name for name, _ in self.asked}}
        rows = [rows[name][place] for name, place in self.asked]
        origin = [row.get("from", name) for (name, _), row in zip(self.asked, rows)]
        self.real, self.kind = np.array([row["real"] == 1 for row in rows]), np.array([row["set"] for row in rows])
        self.family = np.array([2 if name == "today" else 0 if o == "draw" else 1 for (name, _), o in zip(self.asked, origin)])
        self.path = np.array([row.get("path", "call" if name == "called" else "plain") for (name, _), row in zip(self.asked, rows)])
        # the committee that heard neither the voice nor the collection
        self.committee = np.array([row["fold"] if o in ("draw", "today") else next(k for k, names in enumerate(AWAY) if row["set"] in names) for row, o in zip(rows, origin)])
        # as for the usual limits: no voice reserved for one use, and synthesisers only, not the voices rebuilt here
        self.good = np.array([row["voice"] not in ONE_VOICE and (row["real"] == 1 or row["version"] == "tts") if o == "draw" else o != "rebuilt" for row, o in zip(rows, origin)])

    def weights(self, chosen: np.ndarray) -> np.ndarray:
        """Our own voices, the ten collections and the windows of today.py weigh the same, and so do real and synthetic voices."""
        w = np.zeros(len(chosen))
        for family in range(3):
            for real in (True, False):
                group = chosen & (self.family == family) & (self.real == real)
                w[group] = 1 / max(group.sum(), 1)
        return w

    def spoken(self) -> np.ndarray:
        """Which blocks of each window hold speech."""
        return np.concatenate([np.load(beside("speech", today))[: len(some)] >= 50 for today, some in self.parts])


def heard(ear: str, seconds: int, voices: Voices, piece: int = 0) -> np.ndarray:
    """What an ear heard: (windows, layers, numbers). Four seconds are the whole window, heard in earlier rounds."""
    _, layers, word = EARS[ear]
    if seconds < 4:
        return np.concatenate([np.load(beside(f"{ear}.{seconds}s", today), mmap_mode="r")[: len(some), piece] for today, some in voices.parts])
    names = {name for name, _ in voices.asked}
    known = {name: np.load(DATA / f"{name}.{word}.npy", mmap_mode="r") for name in names}
    some = {name: dict(zip(np.load(file).tolist(), range(10**6))) if (file := DATA / f"{name}.{word}.which.npy").exists() else None for name in names}
    return np.stack([known[name][place if some[name] is None else some[name][place]][list(layers)] for name, place in voices.asked])


@cache
def decisions(ear: str, old: str = "") -> dict:
    """What the three committees learnt to do with an ear, each without a third of the voices. `old` names an earlier round, for example "round7"."""
    if ear in ANY_LENGTH:
        return dict(np.load(DATA / old / {"xlsr": "xl.npz", "pellav2": "max.npz"}[ear]))
    import head

    return head.load()


def decide(ear: str, x: np.ndarray, old: str = "") -> np.ndarray:
    """What each committee says of some windows, from what an ear heard in them: (committees, windows)."""
    known = decisions(ear, old)
    if ear in ANY_LENGTH:
        return answers(known, x)
    import head

    layers = np.zeros((len(x), 7, x.shape[2]), np.float32)
    layers[:, EARS[ear][1]] = x
    return np.stack([head.answer({"whisper": "compact", "wave": "wave"}[ear], known[k], {ear: layers}) for k in range(3)])


def scores(detector: str, seconds: int, voices: Voices, piece: int = 0) -> np.ndarray:
    """Score of each window after so many seconds, by the committee that never met it."""
    found = np.zeros(len(voices.asked))
    for ear in DETECTORS[detector]:
        x = heard(ear, seconds, voices, piece)
        for some in np.array_split(np.arange(len(x)), len(x) // 2000 + 1):
            found[some] += decide(ear, x[some].astype(np.float32))[voices.committee[some], np.arange(len(some))]
    return found


def strict(scores: np.ndarray, weight: np.ndarray, wrong: np.ndarray, added: float) -> float:
    """The lowest limit such that the windows above it that are not in `wrong` weigh at most this share of all."""
    order = np.argsort(-scores)
    share = np.cumsum((weight * ~wrong)[order]) / weight.sum()
    return float(scores[order][min(np.searchsorted(share, added, side="right"), len(order) - 1)])


def early(x: np.ndarray, voices: Voices, chosen: np.ndarray, usual: tuple[float, float], added: float = ADDED) -> list[tuple[float, float]]:
    """For each length, the limits of a window alone: (real above, synthetic below).

    They are the least strict ones that add at most this share of wrong answers to those that the whole window, the last
    column of `x`, gives with the usual limits. A longer sound never has stricter limits than a shorter one.
    """
    w, end, found = voices.weights(chosen), x[:, -1], [usual]
    real, fake = chosen & voices.real, chosen & ~voices.real
    for s in x.T[-2::-1]:
        above, below = strict(s[fake], w[fake], end[fake] >= usual[0], added), -strict(-s[real], w[real], end[real] <= usual[1], added)
        found.append((max(above, found[-1][0]), min(below, found[-1][1])))
    return found[:0:-1]


def limits(detector: str, added: float = ADDED) -> dict:
    """Error and answers after 1, 2, 3 and 4 seconds, then the limits, kept for the application (see final.py).

    An answer stays: "after 3 s" counts those given after one second, two or three. The last line is the whole window alone.
    """
    from evaluate import MAYBE, WRONG
    from evaluate import limits as usual_limits

    # the last ones are for the application; for a voice of the test, those that were set without its committee
    place = [usual_limits(f"{detector}, all engines", k) for k in (0, 1, 2, None)]
    usual, maybe, voices = [(one["real_above"], one["synthetic_below"]) for one in place], [one["maybe"] for one in place], Voices(*COUNTS[detector])
    spoken, count = voices.spoken(), len(voices.asked)
    chosen = voices.good & np.all([spoken[:, : 32 * seconds].mean(1) >= 0.5 for seconds in (*SECONDS, 4)], axis=0)
    x = np.stack([scores(detector, seconds, voices) for seconds in (*SECONDS, 4)], 1)
    w, real, result = voices.weights(chosen), chosen & voices.real, {"windows": int(chosen.sum()), "seconds": [*SECONDS, 4]}
    # what is only probable may be wrong three times as often, for a short sound as for a whole window
    found, probable = ([early(x, voices, chosen & (voices.committee != k), of[k], share) for k in range(3)] + [early(x, voices, chosen, of[3], share)]
                       for of, share in ((usual, added), (maybe, added * MAYBE / WRONG)))
    said, result["answers"] = np.zeros(count, int), []

    def share(said: np.ndarray) -> dict:
        return {name: float(w[group & (said == side)].sum() / w[group].sum()) for name, group, side in (
            ("real, right", real, 1), ("real, wrong", real, -1), ("synthetic, right", chosen & ~real, -1), ("synthetic, wrong", chosen & ~real, 1))}

    def show(answers: dict) -> str:
        return "right/wrong: " + ", ".join(f"{kind} {100 * answers[kind + ', right']:.0f}/{100 * answers[kind + ', wrong']:.1f}" for kind in ("real", "synthetic"))

    for j, seconds in enumerate((*SECONDS, 4)):
        above, below = (np.array([usual[k][side] if seconds == 4 else found[k][j][side] for k in range(3)])[voices.committee] for side in (0, 1))
        new = np.where(x[:, j] > above, 1, np.where(x[:, j] < below, -1, 0))
        said = np.where(said, said, new)
        result["answers"].append({"error": eer(x[real, j], x[chosen & ~real, j], w[real], w[chosen & ~real])} | share(said))
        print(f"after {seconds} s: error {100 * result['answers'][-1]['error']:4.1f} %; answered so far, {show(result['answers'][-1])}")
    result["whole"] = share(new)
    print(f"the whole window alone: {show(result['whole'])}")
    # three whole windows, about six seconds, go back to the usual limits. After them, those of what is only probable: never stricter
    result["early"] = [[[seconds, round(above, 2), round(below, 2), round(min(above, one), 2), round(max(below, other), 2)] for seconds, (above, below), (one, other) in zip((*SECONDS, 6), (*some, end), (*more, last))]
                       for some, end, more, last in zip(found, usual, probable, maybe)]
    if added != ADDED:
        return result
    kept = DATA / "quick.json"
    everything = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}
    kept.write_text(json.dumps(everything | {detector: result}, indent=1), encoding="utf-8")
    print(f"{detector}, {result['windows']} windows; limits of a window alone, without each committee, then for the application:", *result["early"], sep="\n  ")
    return result


if __name__ == "__main__":
    gentle()
    match sys.argv[1:]:
        case ["speech", count, *today]:
            speech(int(count), today == ["today"])
        case ["hear", ear, seconds, count, *today] if ear in EARS:
            hear(ear, int(seconds), int(count), today == ["today"])
        case ["share"]:
            for added in (0.005, 0.01, 0.02, 0.03):
                print(f"\n{100 * added:.1f} % more")
                limits("max", added)
        case ["limits", detector] if detector in DETECTORS:
            limits(detector)
        case _:
            raise SystemExit(__doc__)
