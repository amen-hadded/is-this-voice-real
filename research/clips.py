"""The whole application on whole recordings: speech detection, one window per second, average, verdict.

    python research/clips.py prepare    # up to 10 seconds of every clip, in the 12 conditions
    python research/clips.py score      # each clip is scored by the decisions that never heard its voice
    python research/clips.py score zero # and by the network trained from zero
    python research/clips.py score xl   # by XL only: on the processor, about half an hour
    python research/clips.py score max  # what the ear of Max adds to XL: about half an hour too
    python research/clips.py            # table of the verdicts
"""

import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, RATE, WINDOW, gentle  # noqa: E402
from conditions import TESTS, Bank  # noqa: E402
from voicecheck import stream, vad  # noqa: E402

SECONDS = 10


def recordings() -> list[dict]:
    from build import load

    known = {}  # fold and set of each file, decided in build.py
    for row in json.loads((DATA / "clean.json").read_text(encoding="utf-8")):
        if row["part"] != "train":
            known[row["clip"].split("/")[0]] = {k: row[k] for k in ("set", "voice", "language", "fold", "real")}
    found = []
    for kind in ("readers", "neural", "piper", "installed", "videos", "lectures"):
        files = sorted(f for f in (DATA / kind).glob("*.*") if f.suffix in (".wav", ".flac") and f.stem in known)
        for file in files[1::4] if kind == "lectures" else files:
            x = load(file)
            if kind == "lectures":
                x = x[len(x) // 3 :]
            found.append({**known[file.stem], "clip": file.stem, "x": x[: SECONDS * RATE]})
    return found


class Keep:
    """Takes the place of the detector and keeps what it would have heard."""

    samples, real_above, synthetic_below, early, maybe = WINDOW, 0.0, 0.0, (), None

    def __init__(self):
        self.heard = []

    def __call__(self, audio):
        self.heard.append(np.round(np.clip(audio, -1, 1) * 32767).astype(np.int16))
        return 0.0


def spoil(x: np.ndarray, name: str, clip: str, bank: dict) -> np.ndarray:
    """The sound of a clip in one of the 12 conditions, always the same one."""
    x = TESTS[name](x, np.random.default_rng([6, zlib.crc32((clip + name).encode())]), bank)
    return x * min(1, 0.99 / max(np.abs(x).max(), 1e-6))


def prepare_one(name: str) -> tuple[list, np.ndarray]:
    """Every clip in one condition, cut by the application itself."""
    gentle()
    bank, rows, heard = {"music": Bank("music", "test"), "voices": Bank("voices", "test")}, [], []
    session = vad.open_session()
    for clip in recordings():
        x, keep = spoil(clip["x"], name, clip["set"] + clip["clip"], bank), Keep()
        readings = [reading for _, some in stream.read_recording(x, keep, session) for reading in some]
        rows.append({**{k: v for k, v in clip.items() if k != "x"}, "condition": name, "windows": [[r.time, r.speech] for r in readings]})
        heard += keep.heard
    return rows, np.stack(heard)


def prepare() -> None:
    began = time.time()
    with ProcessPoolExecutor(2) as pool:
        done = list(pool.map(prepare_one, TESTS))
    np.save(DATA / "clips.npy", np.concatenate([heard for _, heard in done]))
    (DATA / "clips.json").write_text(json.dumps([row for rows, _ in done for row in rows]), encoding="utf-8")
    print(f"{len(done[0][0])} clips, {sum(len(heard) for _, heard in done)} windows, {time.time() - began:.0f} s")


def owners(rows: list) -> tuple[np.ndarray, np.ndarray]:
    """For each scored window: the number of its clip, and the fold of its voice."""
    clip = np.array([i for i, row in enumerate(rows) for _, speech in row["windows"] if speech >= stream.MIN_SPEECH_SHARE])
    return clip, np.array([rows[i]["fold"] for i in clip])


def score() -> None:
    import torch

    import from_zero
    import head
    from features import listen

    torch.set_num_threads(4)
    began = time.time()
    rows = json.loads((DATA / "clips.json").read_text(encoding="utf-8"))
    sound = np.load(DATA / "clips.npy", mmap_mode="r")
    _, fold = owners(rows)
    assert len(fold) == len(sound)

    def by_fold(answers) -> np.ndarray:
        """Videos have no fold: they take the average of the three committees."""
        return np.where(fold < 0, np.mean(answers, axis=0), np.stack(answers)[np.maximum(fold, 0), np.arange(len(fold))])

    if larger := [name for name in ("xl", "max") if name in sys.argv[2:]]:
        from wide import committees

        for name in larger:
            kept = DATA / f"clips.{name}.part.npy"
            said = by_fold(committees(sound, kept, name))
            np.save(DATA / f"clips.{name}.npy", (said + np.load(DATA / "clips.xl.npy") if name == "max" else said).astype(np.float32))
            kept.unlink(missing_ok=True)
            print(f"{name}: {time.time() - began:.0f} s")
        return
    heads, heard = head.load(), listen(sound)
    for name in head.DETECTORS:
        np.save(DATA / f"clips.{name}.npy", by_fold([head.answer(name, heads[k], heard) for k in range(3)]).astype(np.float32))
    if "zero" in sys.argv[2:]:
        with torch.inference_mode():
            scores = [np.concatenate([network(torch.from_numpy(sound[i : i + 32].astype(np.float32) / 32768)).numpy() for i in range(0, len(sound), 32)]) for network in map(from_zero.load, "012")]
        np.save(DATA / "clips.zero.npy", by_fold(scores).astype(np.float32))
    print(f"{time.time() - began:.0f} s")


class Replay:
    """Gives back the scores computed in advance, in order."""

    samples = WINDOW

    def __init__(self, scores, limits: dict, early: list | tuple = ()):
        self.scores, self.early, self.maybe = iter(scores), early, limits.get("maybe")
        self.real_above, self.synthetic_below = limits["real_above"], limits["synthetic_below"]

    def __call__(self, audio):
        return float(next(self.scores))


def verdicts(name: str, collections: bool = True) -> list[str]:
    """What the application says about each clip. For `collections`, see `limits` in evaluate.py."""
    from evaluate import limits

    rows = json.loads((DATA / "clips.json").read_text(encoding="utf-8"))
    clip, _ = owners(rows)
    scores = np.load(DATA / f"clips.{name}.npy")
    # the thresholds for a voice are set without its fold; videos have no fold and take the last ones
    place, found = [limits(f"{name}, all engines", k, collections) for k in (0, 1, 2, None)], []
    quick = json.loads((DATA / "quick.json").read_text(encoding="utf-8")) if (DATA / "quick.json").exists() else {}
    early = quick[name]["early"] if name in quick and collections else [()] * 4  # for a window alone, see quick.py
    for i, row in enumerate(rows):
        detector = Replay(scores[clip == i], place[row["fold"]], early[row["fold"]])
        judge = stream.Judge(detector)
        found.append(stream.summary([judge(stream.Window(t, speech, None)) for t, speech in row["windows"]], detector)["verdict"])
    return found


def table() -> dict:
    rows = json.loads((DATA / "clips.json").read_text(encoding="utf-8"))
    kind, condition = np.array([row["set"] for row in rows]), np.array([row["condition"] for row in rows])
    voice, results, each = np.array([row["voice"] for row in rows]), {}, {}
    for name in ("zero", "before", "compact", "large", "xl", "xl_own", "max", "max_own"):  # "own": if only our own voices had set the thresholds
        model, own = name.removesuffix("_own"), name.endswith("_own")
        if not (DATA / f"clips.{model}.npy").exists():
            continue
        said, results[name] = np.array(verdicts(model, not own)), {}
        print(f"\n{name}: share of the clips called real / not sure / synthetic, in %")
        for group in ("readers", "lectures", "neural", "piper", "installed", "videos"):
            line = {}
            for where in ("all", *TESTS):
                these = said[(kind == group) & ((condition == where) | (where == "all"))]
                line[where] = {"real": float((these == "real").mean()), "synthetic": float(np.isin(these, ("synthetic", "partly")).mean())}
            results[name][group] = line
            count, people = ((kind == group) & (condition == "clean")).sum(), len(set(voice[kind == group]))
            cells = [f"{100 * v['real']:.0f}/{100 * abs(1 - v['real'] - v['synthetic']):.0f}/{100 * v['synthetic']:.0f}" for v in line.values()]
            print(f"  {group:10s} {count:3d} clips, {people:2d} voices   all: {cells[0]:10s} | " + "  ".join(f"{where} {cell}" for where, cell in zip(TESTS, cells[1:])))
        # is everyone wrongly judged from time to time, or always the same voices?
        found = np.isin(said, ("synthetic", "partly"))
        each[name] = {group: {str(v): int(found[(kind == group) & (voice == v)].sum()) for v in sorted(set(voice[kind == group]))} for group in ("readers", "piper")}
        for group, counts in each[name].items():
            print(f"  {group} called synthetic, number of conditions out of {len(TESTS)}: " + ", ".join(f"{v} {n}" for v, n in sorted(counts.items(), key=lambda pair: -pair[1])))
    (DATA / "clips.results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    (DATA / "clips.voices.json").write_text(json.dumps(each, indent=1), encoding="utf-8")
    return results


if __name__ == "__main__":
    gentle()
    {"prepare": prepare, "score": score, "table": table}[sys.argv[1] if len(sys.argv) > 1 else "table"]()
