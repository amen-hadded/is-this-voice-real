"""Eleventh round: does the detector hear the machine, or the tone and the voice?

    python research/twins.py makers                 # 24 neural vocoders out of one, a few seconds
    python research/twins.py windows                # training twins: twins.npy and twins.json
    python research/today.py hear pellav2 twins     # what the own ear of Max hears in them, on the graphics card with GPU=1
    python research/twins.py measure                # what moves the answer, for training voices that a committee never met
    python research/twins.py exam                   # the same question, once, on the voices of the examinations
    python research/twins.py persons                # in the older examinations, real and synthetic voices of the same people
    python research/twins.py try my-voice.wav       # the same question about one recording, for example your own voice

A detector can be right for a wrong reason: if the synthetic voices of its training speak in a flat tone, or are more often
the voices of women, it may listen to that. Twins separate the two. The same recording of a person is changed in one way:

- another tone, with the tools of tone.py. No machine speaks: the answer must not move;
- a copy, with the vocoders of fakes.py. The words, the tone, the voice and the room stay: the answer must change.

All the twins of a recording go through the same telephone, the same noise and the same codec.
"""

import collections
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import fakes  # noqa: E402
import tone  # noqa: E402
from common import AWAY, DATA, ONE_VOICE, RATE, WINDOW, gentle  # noqa: E402
from measure import eer  # noqa: E402
from voicecheck.detector import MODELS  # noqa: E402

BEFORE = "round10"  # the folder that holds Max as it was before this round
LONG = 84000  # samples kept of a recording, a little more than a window
MAKERS, FRAMES = 24, 384  # neural vocoders, and moments in the picture that they turn into a sound
PEOPLE, MACHINES = 3600, 1800  # recordings drawn for the training: four windows for each person, one for each machine
KINDS = ("voice", "tone", "copy", "tone copy")  # the four windows of a person. The two first are real
PATHS = {"plain": 0.35, "played": 0.25, "call": 0.15, "video": 0.1, "both": 0.15}  # what happens to them afterwards
COPIES = {"neural": 0.6, "phase": 0.22, "source": 0.18}  # how often each vocoder is drawn
# what `measure` and `exam` compare. The training only met the tape and the editor
CHANGES = {
    # another tone. The tape leaves no trace of its own
    "higher, on a tape": lambda x, other: tone.tape(x, tone.moved(3)),
    "lower, on a tape": lambda x, other: tone.tape(x, tone.moved(-3)),
    "flat, on a tape": lambda x, other: tone.tape(x, tone.spread(0)),
    "twice as lively, on a tape": lambda x, other: tone.tape(x, tone.spread(2)),
    "someone else's tone, on a tape": lambda x, other: tone.tape(x, tone.borrowed(other)),
    # the same change of height by tools that leave traces
    "higher, in an editor": lambda x, other: tone.edited(x, 3),
    "lower, in an editor": lambda x, other: tone.edited(x, -3),
    "higher, stretched": lambda x, other: tone.stretched(x, 3),
    "lower, stretched": lambda x, other: tone.stretched(x, -3),
    "higher, in pieces": lambda x, other: tone.pieces(x, tone.moved(3)),
    "lower, in pieces": lambda x, other: tone.pieces(x, tone.moved(-3)),
    # the traces without the change: the voice goes back to its own tone
    "editor, up and back": lambda x, other: tone.edited(tone.edited(x, 3), -3),
    "in pieces, own tone": lambda x, other: tone.pieces(x, tone.spread(1)),
}
VOCODERS = {"neural": "neural vocoder", "phase": "guessed phase", "source": "pulses", "sines": "sum of tones"}  # for people only: the traces of a machine. The training never met the last one
WAYS = ("as a file", "through a telephone")
ASSISTANTS = ("ElevenLabs", "ElevenLabs library", "GPT-4o", "Gemini", "Grok", "Grok agent")  # the engines that speak in assistants


def makers() -> None:
    """HiFi-GAN with its numbers moved at random: machines of the same family, whose traces are not at the same places.

    The three first are left as they are.
    """
    import copy

    import torch
    from torch.nn.functional import leaky_relu

    class Maker(torch.nn.Module):
        def __init__(self, network, parts, slope):
            super().__init__()
            self.network, self.parts, self.slope = network, parts, slope

        def forward(self, picture):
            x = self.network.conv_pre(picture)
            for i, up in enumerate(self.network.ups):
                x = up(leaky_relu(x, self.slope))
                x = sum(float(self.parts[i][j]) * self.network.resblocks[3 * i + j](x) for j in range(3))
            return torch.tanh(self.network.conv_post(leaky_relu(x))).squeeze(1)

    rng, folder = np.random.default_rng(1100), DATA / "makers"
    folder.mkdir(exist_ok=True)
    for k in range(MAKERS):
        network, parts, slope = copy.deepcopy(fakes.hifigan()), np.full((4, 3), 1 / 3), 0.1
        if k >= 3:
            size, parts, slope = float(rng.uniform(0.03, 0.2)), rng.dirichlet((5, 5, 5), 4), float(rng.uniform(0.05, 0.2))
            with torch.no_grad():
                for name, numbers in network.named_parameters():
                    if name.endswith("weight"):
                        numbers.mul_(1 + size * torch.from_numpy(rng.standard_normal(numbers.shape).astype(np.float32)))
        torch.onnx.export(Maker(network, parts, slope), torch.zeros(1, 80, FRAMES), str(folder / f"{k}.onnx"), input_names=["picture"], output_names=["sound"], opset_version=17)
    print(f"{MAKERS} vocoders in {folder}")


@lru_cache(3)
def maker(k: int):
    """One of these vocoders, for `fakes.neural`. PyTorch would take five times the memory in each program."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads, options.enable_cpu_mem_arena = 1, False
    session = ort.InferenceSession(str(DATA / "makers" / f"{k}.onnx"), options, providers=["CPUExecutionProvider"])

    def turn(picture: np.ndarray) -> np.ndarray:
        whole = np.full((1, 80, FRAMES), -4, np.float32)  # silence after the end
        whole[0, :, : picture.shape[1]] = picture[:, :FRAMES]
        return session.run(None, {"picture": whole})[0][0][: picture.shape[1] * 256]

    return turn


def copied(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """The same voice, made again by a machine drawn at random, whole or in part, and the name of what was done."""
    method = str(rng.choice(list(COPIES), p=list(COPIES.values())))
    y = fakes.neural(x, rng, maker(int(rng.integers(MAKERS)))) if method == "neural" else fakes.make(method, x, rng)
    y, part = fakes.partly(x, y, rng)
    return y, f"{method}, {part}"


def sources() -> tuple[list[dict], np.ndarray]:
    """Training recordings of people and of machines, with the committee that never meets each of them."""
    import glob

    import soundfile

    import assistants
    import others
    import today
    from build import speech

    found, sounds, rng = [], [], np.random.default_rng(1101)

    def put(family: str, name: str, voice: str, real: int, fold: int, x: np.ndarray) -> None:
        found.append({"family": family, "set": name, "voice": voice, "real": int(real), "fold": int(fold), "length": len(x)})
        sounds.append(np.pad(np.round(x * min(1, 0.99 / max(np.abs(x).max(), 1e-6)) * 32767).astype(np.int16), (0, LONG - len(x))))

    rows, pool, talk, voices = json.loads((DATA / "pool.json").read_text(encoding="utf-8")), np.load(DATA / "pool.npy", mmap_mode="r"), np.load(DATA / "pool.speech.npy"), {}
    for i, row in enumerate(rows):
        if row["part"] != "test" and row["version"] in ("real", "tts") and row["voice"] not in ONE_VOICE and row["length"] >= WINDOW:
            voices.setdefault((row["set"], row["voice"]), []).append(i)
    for (name, voice), places in sorted(voices.items()):
        for i in rng.permutation(places)[: 16 if name == "lectures" else 2]:  # four people gave all the lectures
            size = min(LONG, rows[i]["length"])
            starts = rng.integers(rows[i]["length"] - size + 1, size=6)
            start = max(starts, key=lambda start: talk[i][start // 512 : (start + WINDOW) // 512].mean())
            if talk[i][start // 512 : (start + WINDOW) // 512].mean() >= 0.4:
                put("our voices", name, str(voice), rows[i]["real"], rows[i]["fold"], pool[i, start : start + size].astype(np.float32) / 32768)

    def clip(file: Path, *about) -> None:
        x = soundfile.read(file, dtype="float32")[0]
        if (speech(x) > 0.5).sum() * 512 >= RATE:
            put(*about, x[:LONG])

    for row in others.listed():
        if row["part"] == "learn":
            fold, first = next(k for k, names in enumerate(AWAY) if row["collection"] in names), others.sound(row)
            for file in sorted(first.parent.glob(glob.escape(first.stem) + "*.flac")):
                if file.stem == first.stem or file.stem.startswith(first.stem + " +"):
                    clip(file, "ten collections", row["collection"], file.stem, row["real"], fold)
    recent = [row for row in today.listed() if row["part"] == "learn" and today.sound(row).exists()]
    for row, fold in zip(recent, today.committees(recent)):
        if row["collection"] != "ReplayDF":  # they already come out of a loudspeaker
            clip(today.sound(row), "recent", row["collection"], today.sound(row).stem, row["real"], fold)
    for row in assistants.listed():
        if row["part"] == "learn":
            clip(assistants.sound(row), "recent", row["source"], assistants.sound(row).stem, 0, row["fold"])
    return found, np.stack(sounds)


@cache
def shelf(name: str) -> tuple[list[dict], np.ndarray]:
    """The recordings that `windows`, `measure` or `exam` put on the disk, for each program that works on them."""
    return json.loads((DATA / f"{name}.sources.json").read_text(encoding="utf-8")), np.load(DATA / f"{name}.sources.npy", mmap_mode="r")


def recording(name: str, i: int) -> np.ndarray:
    about, sounds = shelf(name)
    return sounds[i][: about[i]["length"]].astype(np.float32) / 32768


@cache
def backgrounds() -> dict:
    import conditions

    return {name: conditions.Bank(name, "train") for name in ("music", "voices")}


def window(x: np.ndarray) -> np.ndarray:
    from others import lasting

    return lasting(x)[:WINDOW].astype(np.float32)


def whole(x: np.ndarray) -> np.ndarray:
    return np.round(x * min(1, 0.99 / max(np.abs(x).max(), 1e-6)) * 32767).astype(np.int16)


def draw(job: tuple[int, int, int, str]) -> tuple[np.ndarray, dict]:
    """The windows of one recording, before codecs and loudspeakers, and what was done to them."""
    import soxr

    import conditions

    seed, i, other, path = job
    rng, x = np.random.default_rng([1102, seed]), recording("twins", i)
    size = int(WINDOW * 1.1)
    x = x[int(rng.integers(max(1, len(x) - size + 1))) :][:size]
    if rng.random() < 0.5:  # a little faster or slower, as in draw.py
        x = soxr.resample(x, RATE, RATE / rng.uniform(0.86, 1.16))
    y, way = tone.bent(x, recording("twins", other), rng)
    twins, made = [window(y)], ""
    if shelf("twins")[0][i]["real"]:
        x = window(x)
        # the same machine, with the same settings, for both tones
        (one, made), (two, _) = (copied(sound, np.random.default_rng([1103, seed])) for sound in (x, twins[0]))
        twins = [x, *twins, one, two]
    out = []
    for x in twins:
        rng = np.random.default_rng([1104, seed])
        if path in ("plain", "call"):
            x = conditions.anything(conditions.microphone(x, rng) if rng.random() < 0.4 else x, rng, backgrounds())
        elif path in ("video", "both"):
            x = conditions.edited(x, rng, backgrounds())
        out.append(whole(x))
    return np.stack(out), {"way": way, "made": made}


def windows() -> None:
    """Every family of recordings is drawn as often, then every voice or collection of the family, then every clip."""
    import conditions

    about, sounds = sources()
    np.save(DATA / "twins.sources.npy", sounds)
    (DATA / "twins.sources.json").write_text(json.dumps(about), encoding="utf-8")
    print("recordings:", dict(collections.Counter(f"{row['family']}, {('machines', 'people')[row['real']]}" for row in about)), flush=True)
    rng, fold, began, jobs = np.random.default_rng(1105), np.array([row["fold"] for row in about]), time.time(), []
    for real, count in ((1, PEOPLE), (0, MACHINES)):
        groups = {}
        for i, row in enumerate(about):
            if row["real"] == real:
                groups.setdefault(row["family"], {}).setdefault((row["set"], row["voice"] * (row["family"] == "our voices")), []).append(i)
        for k in range(count):
            family = list(list(groups.values())[k % len(groups)].values())
            i = int(rng.choice(family[rng.integers(len(family))]))
            # the tone may come from someone else, met by the same committees
            jobs.append((len(jobs), i, int(rng.choice(np.flatnonzero((fold == fold[i]) & (np.arange(len(fold)) != i)))), str(rng.choice(list(PATHS), p=list(PATHS.values())))))
    size, rows = [len(KINDS) if about[i]["real"] else 1 for _, i, *_ in jobs], []
    first = np.concatenate([[0], np.cumsum(size)])
    out = np.lib.format.open_memmap(DATA / "twins.npy", "w+", np.int16, (first[-1], WINDOW))
    with ProcessPoolExecutor(4) as pool:
        for (seed, i, other, path), start, (made, how) in zip(jobs, first, pool.map(draw, jobs, chunksize=4)):
            out[start : start + len(made)] = made
            for k in range(len(made)):
                what = KINDS[k] if len(made) > 1 else "machine tone"
                rows.append({"from": "twins", **{name: about[i][name] for name in ("family", "set", "voice", "fold")}, "clip": about[i]["voice"], "part": "train", "version": what, "real": int(what in KINDS[:2]),
                             "job": seed, "source": i, "path": path, **how, "twin": int(start + (k + 2) % 4) if len(made) > 1 else -1})
            if seed % 500 == 499:
                print(f"{seed + 1}/{len(jobs)} recordings, {time.time() - began:.0f} s", flush=True)
    path = np.array([path for *_, path in jobs])

    def send(work: tuple[int, np.ndarray, dict]) -> None:
        b, some, known = work  # a dozen recordings with all their twins through the same codec
        places = np.concatenate([np.arange(first[j], first[j + 1]) for j in some])
        out[places] = conditions.call(out[places], list(known)[b % len(known)], np.random.default_rng([1106, b, len(known)]), known)

    def play(j: int) -> None:
        for place in range(first[j], first[j + 1]):
            out[place] = np.round(conditions.played(out[place].astype(np.float32) / 32768, np.random.default_rng([1107, j])) * 32767)

    works = [(b, some, known) for these, known in ((path == "call", conditions.CALLS), (np.isin(path, ("video", "both")), conditions.VIDEOS))
             for b, some in enumerate(np.array_split(np.flatnonzero(these), these.sum() // 12 + 1)) if len(some)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(send, works))
        list(pool.map(play, np.flatnonzero(np.isin(path, ("played", "both")))))
    out.flush()
    (DATA / "twins.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} windows in {time.time() - began:.0f} s")


def copies(x: np.ndarray, seed: int, methods: tuple | None = None) -> list[np.ndarray]:
    """A window made again by each of the vocoders, or only by those of `methods`."""
    made = []
    for k, method in enumerate(VOCODERS):
        if methods is None or method in methods:
            rng = np.random.default_rng([1110, seed, k])
            made.append(fakes.neural(x, rng, maker(0)) if method == "neural" else fakes.make(method, x, rng))
    return made


def changed(job: tuple[str, int]) -> np.ndarray:
    """A recording and all its changes, as files, then through one same imagined telephone: (2, versions, samples)."""
    import conditions

    name, i = job
    about, x = shelf(name)[0][i], recording(name, i)
    other = recording(name, about["other"])
    made = [x, *(change(x, other) for change in CHANGES.values())]
    made = [window(y) for y in made]
    if about["real"]:
        made += copies(made[0], i)
    return np.stack([[whole(y) for y in made], [whole(conditions.played(y, np.random.default_rng([1111, i]))) for y in made]])


def play(name: str, about: list[dict], sounds: np.ndarray) -> None:
    """Writes the changes of some recordings. The tone of someone else is the one of a voice of the other kind, of about the same height."""
    heights, rng = [], np.random.default_rng(1112)
    for row, sound in zip(about, sounds):
        found = tone.melody(sound[: row["length"]].astype(np.float32) / 32768)
        heights.append(np.nan if found is None else found.middle)
    kept = np.flatnonzero(~np.isnan(heights))  # without a voice that vibrates, there is no tone to change
    about, sounds, heights = [about[i] for i in kept], sounds[kept], np.array(heights)[kept]
    real = np.array([row["real"] for row in about])
    for i, row in enumerate(about):
        them = np.flatnonzero(real != real[i])
        row |= {"height": float(heights[i]), "other": int(rng.choice(them[np.argsort(np.abs(heights[them] - heights[i]))[:10]]))}
    np.save(DATA / f"{name}.sources.npy", sounds)
    (DATA / f"{name}.sources.json").write_text(json.dumps(about), encoding="utf-8")
    versions = ["as it is", *CHANGES, *VOCODERS.values()]
    rows = [{"recording": i, "version": word, "way": way} for i in range(len(about)) for way in WAYS for word in (versions if real[i] else versions[: -len(VOCODERS)])]
    out, start, began = np.lib.format.open_memmap(DATA / f"{name}.npy", "w+", np.int16, (len(rows), WINDOW)), 0, time.time()
    with ProcessPoolExecutor(4) as pool:
        for made in pool.map(changed, [(name, i) for i in range(len(about))], chunksize=2):
            out[start : start + 2 * made.shape[1]] = made.reshape(-1, WINDOW)
            start += 2 * made.shape[1]
    out.flush()
    (DATA / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(about)} recordings, {real.sum()} of people, {len(rows)} windows in {time.time() - began:.0f} s", flush=True)


def judged(name: str) -> dict[str, np.ndarray]:
    """The score of every window before and after this round: (committees, windows). XL did not change."""
    import features
    from quick import EARS, decide

    sounds, said = np.load(DATA / f"{name}.npy", mmap_mode="r"), {}
    for ear in ("xlsr", "pellav2"):
        file, layers, _ = EARS[ear]
        kept = DATA / f"{name}.{ear}.npy"
        if not kept.exists():
            network, began = features.ear(DATA / file), time.time()
            np.save(kept, np.concatenate([network(sounds[i : i + 4].astype(np.float32) / 32768)[:, list(layers)].astype(np.float16) for i in range(0, len(sounds), 4)]))
            print(f"{ear}: {len(sounds)} windows heard in {time.time() - began:.0f} s", flush=True)
        heard = np.load(kept, mmap_mode="r")
        for when, old in {"xlsr": {"xl": ""}, "pellav2": {"before": BEFORE, "now": ""}}[ear].items():
            said[when] = np.concatenate([decide(ear, heard[i : i + 1000].astype(np.float32), old) for i in range(0, len(heard), 1000)], axis=1)
    return {when: said["xl"] + said[when] for when in ("before", "now")}


def compared(name: str, committees: bool) -> dict:
    """In % of the recordings, the answers to each version, before and now, and the gap between the two with its interval of 95 %.

    With `committees`, each recording is judged by the one that never met it; otherwise by the average of the three, as in the application.
    """
    about, rows = shelf(name)[0], json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    who, version, way = np.array([row["recording"] for row in rows]), np.array([row["version"] for row in rows]), np.array([row["way"] for row in rows])
    real, height, rng, found = np.array([row["real"] for row in about]) == 1, np.array([row["height"] for row in about]), np.random.default_rng(0), {}
    answers = {}
    for when, scores in judged(name).items():
        limits = json.loads((DATA / BEFORE / "max.json" if when == "before" else MODELS / "max.json").read_text(encoding="utf-8"))
        score = scores[np.array([row["fold"] for row in about])[who], np.arange(len(who))] if committees else scores.mean(0)
        answers[when] = score, np.where(score >= limits["real_above"], 1, np.where(score <= limits["synthetic_below"], -1, 0))

    def line(places: np.ndarray, side: int) -> dict:
        """The share of the answers on one side, and the gap. The same recordings are drawn again before and now."""
        old, new = (answers[when][1][places] == side for when in ("before", "now"))
        some = rng.integers(len(places), size=(2000, len(places)))
        low, high = np.percentile(new[some].mean(1) - old[some].mean(1), (2.5, 97.5))
        return {"before": float(old.mean()), "now": float(new.mean()), "gap": [float(low), float(high)]}

    for where in WAYS:
        for word in dict.fromkeys(version):
            for name_of, kind in (("people", True), ("machines", False)):
                places = np.flatnonzero((way == where) & (version == word) & (real[who] == kind))
                if len(places):
                    found.setdefault(where, {}).setdefault(word, {})[name_of] = {"recordings": len(places), "synthetic": line(places, -1), "real": line(places, 1)}
            # how well the scores tell the two apart, whatever the limits: people and machines changed in the same way, or people and their own copies
            here = (way == where) & (version == word)
            fake = here & ~real[who] if word not in VOCODERS.values() else here
            true = here & real[who] if word not in VOCODERS.values() else (way == where) & (version == "as it is") & real[who]
            found[where][word]["error"] = {when: float(eer(score[true], score[fake])) for when, (score, _) in answers.items()}
        # does the height of a voice change the answer? People with a voice above 165 Hz, then under
        for word, these in (("high voices", height > 12 * np.log2(1.65)), ("low voices", height <= 12 * np.log2(1.65))):
            places = np.flatnonzero((way == where) & (version == "as it is") & real[who] & these[who])
            found[where][word] = {"people": {"recordings": len(places), "synthetic": line(places, -1), "real": line(places, 1)}}
    theirs = np.array([not row["real"] and row["set"] in ASSISTANTS for row in about])
    for where, word in ((where, word) for where in WAYS for word in found[where]):  # apart, for one question: does their recognition rest on their tone?
        places = np.flatnonzero((way == where) & (version == word) & theirs[who])
        if len(places):
            found[where][word]["assistants"] = {"recordings": len(places), "synthetic": line(places, -1), "real": line(places, 1)}
    for where, versions in found.items():
        print(f"\n{where + ', % called synthetic (real), before -> now':64s}{'people':>24s}{'machines':>28s}{'of them, assistants':>28s}{'error':>18s}")
        for word, kinds in versions.items():
            sides = [f"{100 * one['synthetic']['before']:7.0f} ({100 * one['real']['before']:3.0f}) -> {100 * one['synthetic']['now']:3.0f} ({100 * one['real']['now']:3.0f})" if (one := kinds.get(kind)) else "" for kind in ("people", "machines", "assistants")]
            print(f"{word:64s}{sides[0]:>24s}{sides[1]:>28s}{sides[2]:>28s}" + (f"{100 * kinds['error']['before']:11.1f} -> {100 * kinds['error']['now']:4.1f}" if "error" in kinds else ""))
    return found


def measured() -> tuple[list[dict], np.ndarray]:
    """Training recordings, at most 60 of each family and kind."""
    about, sounds = sources()
    rng, groups = np.random.default_rng(1113), {}
    for i in rng.permutation(len(about)):
        groups.setdefault((about[i]["family"], about[i]["real"]), []).append(i)
    some = sorted(i for places in groups.values() for i in places[:60])
    return [about[i] for i in some], sounds[some]


def examined() -> tuple[list[dict], np.ndarray]:
    """The voices of all the examinations, which no detector learnt: at most one recording each."""
    import soundfile

    import assistants
    import exam2
    import others
    import today

    found, sounds = [], []

    def put(family: str, name: str, voice: str, real: int, x: np.ndarray) -> None:
        x = x[:LONG]
        if others.talking(x) >= 0.5:
            found.append({"family": family, "set": name, "voice": voice, "real": int(real), "fold": -1, "length": len(x)})
            sounds.append(np.pad(whole(x), (0, LONG - len(x))))

    rows, pool, voices = json.loads((DATA / "pool.json").read_text(encoding="utf-8")), np.load(DATA / "pool.npy", mmap_mode="r"), set()
    for i, row in enumerate(rows):
        if row["part"] == "test" and row["version"] in ("real", "tts") and row["length"] >= WINDOW and (row["set"], row["voice"]) not in voices:
            voices.add((row["set"], row["voice"]))
            put("our voices", row["set"], str(row["voice"]), row["real"], pool[i, : row["length"]].astype(np.float32) / 32768)
    for family, these in (
        ("first examination", [(row["collection"], row["clip"], row["real"], others.sound(row)) for row in others.listed() if row["part"] == "test"]),
        ("second examination", [(row["collection"], row["clip"], row["real"], exam2.sound(row)) for row in exam2.rows()]),
        ("recent", [(row["collection"], row["path"], row["real"], today.sound(row)) for row in today.listed() if row["part"] == "exam" and row["collection"] != "ReplayDF"]),
        ("recent", [(row["source"], row["voice"], 0, assistants.sound(row)) for row in assistants.listed() if row["part"] == "exam"]),
    ):
        for name, voice, real, file in these:
            if file.exists():
                put(family, name, voice, real, soundfile.read(file, dtype="float32")[0])
    return found, np.stack(sounds)


def ready(name: str) -> None:
    """Makes the windows of an examination, if they are not there yet."""
    if not (DATA / f"{name}.json").exists():
        play(name, *{"moves": measured, "verdict": examined}[name]())


def measure() -> dict:
    ready("moves")
    return compared("moves", committees=True)


def exam() -> dict:
    ready("verdict")
    return compared("verdict", committees=False)


def persons() -> dict:
    """In the two first examinations, the people of whom there are both real and synthetic clips: how often has the real one the higher score?

    Between two clips of the same person, neither the voice nor its height can tell. By chance, one pair out of two is in the right order.
    """
    import exam2
    import others
    from remote import contents

    def name(row: dict) -> str:
        if row["collection"] == "InTheWild":  # politicians and actors, and what other people made them say
            group = contents(others.table("InTheWild", int(row["file"]))).row_group(int(row["group"]))
            notes = next(column for column in map(group.column, range(group.num_columns)) if column.path_in_schema == "notes").statistics
            return next((note["speaker"] for note in map(json.loads, (notes.min, notes.max)) if note["utterance_id"] == row["clip"]), "")
        if row["collection"] == "ODSS":
            return "/".join(row["clip"].split("/")[1:3])
        # "Obama-to-Biden" has the words and the tone of the first one, with the voice of the second one
        return row["clip"].split("/")[1].lower().split("_frag")[0].removesuffix("-original").split("-to-")[-1] if row["collection"] == "DeepVoice" else ""

    second, found, everywhere = exam2.rows(), {}, {}
    for when, folder in (("before", DATA / BEFORE), ("now", DATA)):
        first, later = json.loads((folder / "exam.json").read_text(encoding="utf-8")), np.load(folder / "exam2.max.npy").reshape(-1, len(second))
        for row, score in zip([*first, *second], [*(row["max"] for row in first), *later[0]]):
            if who := name(row):
                found.setdefault((row["collection"], who), {"before": ([], []), "now": ([], [])})[when][int(row["real"])].append(score)
        # the second examination exists in the twelve conditions of the test: noise, codecs, a loudspeaker
        who, real = np.array([name(row) for row in second]), np.array([row["real"] for row in second]) == 1
        pairs = [(a, b) for a in np.flatnonzero(real) for b in np.flatnonzero(~real) if who[a] and who[a] == who[b]]
        everywhere[when] = float(np.mean([scores[a] > scores[b] for scores in later for a, b in pairs]))
    both = {who: scores for who, scores in found.items() if all(scores["now"])}
    order = {when: np.array([np.mean(np.array(scores[when][1])[:, None] > np.array(scores[when][0])) for scores in both.values()]) for when in ("before", "now")}
    some = np.random.default_rng(0).integers(len(both), size=(2000, len(both)))
    result = {"people": len(both), "pairs": sum(len(scores["now"][0]) * len(scores["now"][1]) for scores in both.values()),
              **{when: {"right": float(right.mean()), "interval": np.percentile(right[some].mean(1), (2.5, 97.5)).tolist()} for when, right in order.items()},
              "gap": np.percentile((order["now"] - order["before"])[some].mean(1), (2.5, 97.5)).tolist(), "in twelve conditions": everywhere,
              "each": {" ".join(who): {when: float(order[when][i]) for when in order} for i, who in enumerate(both)}}
    print(json.dumps({key: value for key, value in result.items() if key != "each"}, indent=1))
    return result


def own(file: str) -> dict[str, float]:
    """What the application says of one voice when it is changed in one way at a time: the average of at most six windows of four seconds."""
    import others
    from voicecheck import audio, stream
    from voicecheck.detector import Detector

    if not shutil.which("ffmpeg"):
        raise SystemExit("Some of these changes are made by ffmpeg, which is not installed: https://ffmpeg.org/download.html")
    try:
        sound, detector = audio.load(Path(file)), Detector()
    except audio.AudioError as error:
        raise SystemExit(str(error)) from None
    parts = [x for start in range(0, len(sound), LONG) if len(x := sound[start : start + LONG]) >= WINDOW and others.talking(x) >= 0.5][:6]
    if not parts:
        raise SystemExit("This recording has no passage of four seconds with enough speech.")
    changes, found = dict(CHANGES), tone.melody(parts[0])
    borrowed = changes.pop("someone else's tone, on a tape")
    if found is not None and (DATA / "moves.sources.json").exists():  # a synthetic voice of about the same height, among those of `measure`
        about = shelf("moves")[0]
        machine = recording("moves", min((i for i, row in enumerate(about) if not row["real"]), key=lambda i: abs(about[i]["height"] - found.middle)))
        changes = {"the tone of a synthetic voice, on a tape": lambda x, _: borrowed(x, machine)} | changes
    versions = {"as it is": lambda x, _: x} | changes
    answers, words = {}, {"real": "real", "synthetic": "SYNTHETIC", "unsure": "not sure"}

    def tell(word: str, windows: list[np.ndarray]) -> None:
        answers[word] = float(np.mean([detector(whole(x).astype(np.float32) / 32768) for x in windows]))
        verdict, leans = stream.verdict(answers[word], detector), stream.leaning(answers[word], detector)
        print(f"{word:44s}{'probably ' + leans if verdict == 'unsure' and leans else words.get(verdict, verdict):24s}{answers[word]:6.1f}", flush=True)

    print(f"{file}: {len(parts)} passages of four seconds, heard by {detector.name}. Under {detector.synthetic_below:.1f} a voice is called synthetic, above {detector.real_above:.1f} real\n")
    for word, change in versions.items():
        tell(word, [window(change(x, None)) for x in parts])
    methods = tuple(method for method in VOCODERS if method != "neural" or (DATA / "makers" / "0.onnx").exists())
    for method, windows in zip(methods, zip(*(copies(window(x), i, methods) for i, x in enumerate(parts)))):
        tell(f"copied by a machine, {VOCODERS[method]}", list(windows))
    return answers


if __name__ == "__main__":
    steps = {"makers": makers, "windows": windows, "measure": measure, "exam": exam, "persons": persons}
    gentle()
    match sys.argv[1:]:
        case ["try", recorded]:
            own(recorded)
        case [step] if step in steps:
            if found := steps[step]():
                file = DATA / "twins.results.json"
                kept = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
                file.write_text(json.dumps(kept | {step: found}, indent=1), encoding="utf-8")
        case _:
            raise SystemExit(__doc__)
