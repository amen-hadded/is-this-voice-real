"""How soon the application answers, and how often it is wrong, with the rules of the seventh round and with those of before.

    python research/live.py talk max     # one minute of recorded talks, with the changes of sound of the training: false alarms
    python research/live.py first max    # the first seven seconds of the recordings of clips.py, each in four of the 12 conditions
    python research/live.py change max   # a real voice and then a synthetic one, or the opposite, with and without a pause
    python research/live.py public max   # the four seconds of the 208 clips of the second examination, clean and in one more condition
    python research/live.py lasting max  # training voices that last eight seconds or more: what changes when the same voice goes on
    python research/live.py today max    # the examination of the eighth round: the clips of today.py that were kept, in four situations
    python research/live.py assistants max  # the one of the ninth round: the clips of assistants.py, in the same situations
    python research/live.py conversation max  # training voices that talk with someone in front of the same microphone, for lessons.py
    python research/live.py conversation.exam max  # the same with the voices of the last two examinations
    python research/live.py              # the tables, and the recordings of ten seconds judged again with the new rules

What Max hears also gives the answers of XL, and in the same way `large` gives those of Compact. On the processor, Max
needs twenty minutes for the first seconds, and about ten for the changes or the public clips; with GPU=1, two or three.
What the ears hear is written as it comes, and a calculation that was stopped goes on from there. It is judged later, by
the decisions of the day or by older ones. Each voice is judged by the decisions that never heard it, with the limits set
without it.
"""

import json
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from clips import Replay, recordings, spoil  # noqa: E402
from common import DATA, LEANING, RATE, WINDOW, gentle  # noqa: E402
from conditions import SITUATIONS, TESTS, Bank, anything  # noqa: E402
from measure import eer  # noqa: E402
from quick import ANY_LENGTH, DETECTORS, EARS, decide  # noqa: E402
from voicecheck import stream, vad  # noqa: E402
from voicecheck.detector import MODELS as OURS  # noqa: E402
from voicecheck.lessons import Memory  # noqa: E402

HEARD = 7.0  # seconds of each recording: with the rules of before, the first answer comes after about six
BEFORE, AFTER, PAUSE = 6.0, 8.0, 1.5  # seconds of the first voice, of the second one, and between them in every other stream
KINDS = {"readers": "readers", "talks": "lectures", "Microsoft": "neural", "videos": "videos", "Windows": "installed", "Piper": "piper"}
MODELS = {"max": ("xl", "max"), "large": ("compact", "large")}  # the detectors that each of the two listens for
NUMBERS = {"xlsr": 3072, "pellav2": 1024, "whisper": 1536, "wave": 2304}  # that each ear gives for a layer
RULES = ("before", "now")
MOMENTS = np.arange(29) / 4  # seconds since the first word, for the tables and the figure
LASTING = 8.0  # seconds: the shortest voices of `lasting`


class Before:
    """The judge of the sixth round: the average of the last six seconds as soon as they hold three windows, and no answer otherwise."""

    def __init__(self, detector):
        self.detector, self.recent = detector, []

    def __call__(self, window: stream.Window) -> stream.Reading:
        score = self.detector(window.audio) if window.speech >= stream.MIN_SPEECH_SHARE else None
        self.recent = [(t, s) for t, s in (*self.recent, (window.time, score)) if s is not None and t > window.time - stream.MEMORY]
        average = float(np.mean([s for _, s in self.recent])) if len(self.recent) >= stream.MIN_SCORES else None
        return stream.Reading(window.time, window.speech, score, average, stream.verdict(average, self.detector), window.length)


JUDGES = {"before": Before, "now": stream.Judge}


class Ears:
    """The networks of a detector, as the application runs them. What they hear goes to the end of a file for each of them."""

    def __init__(self, what: str, detector: str):
        import features

        self.networks = {ear: features.ear(DATA / EARS[ear][0]) for ear in DETECTORS[detector]}
        self.files = {ear: heard(what, ear) for ear in self.networks}
        size = {ear: 2 * len(EARS[ear][1]) * NUMBERS[ear] for ear in self.networks}
        self.count = min(file.stat().st_size // size[ear] if file.exists() else 0 for ear, file in self.files.items())
        for ear, file in self.files.items():  # a program that was stopped may have written for one ear and not for the other
            if file.exists():
                with file.open("r+b") as whole:
                    whole.truncate(self.count * size[ear])

    def __call__(self, sounds: list[np.ndarray]) -> list[int]:
        """The places of these windows in the files. Those of the same length are heard together: a graphics card loses time at each new length."""
        from features import parcel

        for ear, network in self.networks.items():
            ready, found = [sound if ear in ANY_LENGTH else np.resize(sound, WINDOW) for sound in sounds], [None] * len(sounds)
            for length in sorted({len(x) for x in ready}):
                same, each = [i for i, x in enumerate(ready) if len(x) == length], parcel(length)
                for some in (same[i : i + each] for i in range(0, len(same), each)):
                    said = network(np.stack([ready[i] for i in (some * each)[:each]]))[:, list(EARS[ear][1])].astype(np.float16)
                    for i, numbers in zip(some, said):
                        found[i] = numbers
            with self.files[ear].open("ab") as file:
                file.write(np.stack(found).tobytes())
        self.count += len(sounds)
        return list(range(self.count - len(sounds), self.count))


def heard(what: str, ear: str) -> Path:
    return DATA / f"live.{what}.{ear}.bin"


def talk(banks: dict):
    """One minute of three recordings of each of the four talks. The tables of the test use other recordings of them."""
    from build import load

    known = {row["clip"].split("/")[0]: row for row in json.loads((DATA / "clean.json").read_text(encoding="utf-8")) if row["set"] == "lectures"}
    files = [file for file in sorted((DATA / "lectures").glob("*.*")) if file.stem in known]
    banks = {name: Bank(name, "train") for name in banks}
    for voice in sorted({row["voice"] for row in known.values()}):
        some = [file for i, file in enumerate(files) if i % 4 != 1 and known[file.stem]["voice"] == voice]
        for file in some[:: max(1, len(some) // 3)][:3]:
            row = {k: known[file.stem][k] for k in ("set", "voice", "language", "fold", "real")} | {"clip": file.stem, "condition": "random"}
            yield row, lambda file=file: anything(load(file)[60 * RATE : 120 * RATE], np.random.default_rng([8, *file.stem.encode()]), banks)


def first(banks: dict):
    """Each recording in four conditions, in turn. A sentence that is too short is followed by silence, as in a call."""
    clips = [clip for clip in recordings() if clip["set"] in KINDS.values()]
    for j, condition in enumerate(TESTS):
        for i, clip in enumerate(clips):
            if (i + j) % 3 == 0:
                row = {k: v for k, v in clip.items() if k != "x"} | {"condition": condition}
                yield row, lambda clip=clip, condition=condition: spoil(clip["x"], condition, clip["set"] + clip["clip"], banks)[: round(HEARD * RATE)]


def change(banks: dict):
    """In each condition and for each fold, a reader and then a synthetic voice, and the opposite. The sound is spoilt once put together."""
    clips = [clip for clip in recordings() if len(clip["x"]) >= AFTER * RATE and clip["set"] in ("readers", "neural", "installed")]
    for j, condition in enumerate(TESTS):
        for fold in range(3):
            random = np.random.default_rng([7, j, fold])
            pair = [some[random.integers(len(some))] for some in ([c for c in clips if c["fold"] == fold and c["real"] == real] for real in (1, 0))]
            for turn, (one, two) in enumerate((pair, pair[::-1])):
                pause, name = PAUSE * ((j + fold + turn) % 2), f"{one['clip']} then {two['clip']}"
                sound = np.concatenate([one["x"][: round(BEFORE * RATE)], np.zeros(round(pause * RATE)), two["x"][: round(AFTER * RATE)]]).astype(np.float32)
                row = {"set": two["set"], "clip": name, "real": two["real"], "fold": fold, "condition": condition, "pause": pause, "second": BEFORE + pause}
                yield row, lambda sound=sound, condition=condition, name=name: spoil(sound, condition, name, banks)


def public(banks: dict):
    """The clips of the second examination, clean, then each in one of the 11 other conditions, in turn. Nothing was learnt from them."""
    sounds, places, others = np.load(DATA / "exam2.npy", mmap_mode="r"), {}, [name for name in TESTS if name != "clean"]
    for i, row in enumerate(json.loads((DATA / "exam2.json").read_text(encoding="utf-8"))):
        place = places.setdefault((row["collection"], row["clip"]), len(places))
        if row["condition"] in ("clean", others[place % len(others)]):
            # up to the end of the last block, for the application to see a whole window
            sound = lambda i=i: np.pad(sounds[i].astype(np.float32) / 32768, (0, -WINDOW % vad.BLOCK))  # noqa: E731
            yield {"set": row["collection"], "clip": row["clip"], "real": row["real"], "fold": -1, "condition": row["condition"]}, sound


def situations(clips: Iterator, banks: dict):
    """Each clip in the four situations. Those of ReplayDF already come out of a loudspeaker."""
    import soundfile

    for file, about in clips:
        for name, way in SITUATIONS.items() if about["set"] != "ReplayDF" else (("as it is", SITUATIONS["as it is"]),):
            def heard(file=file, name=name, way=way) -> np.ndarray:
                x = way(soundfile.read(file, dtype="float32")[0], np.random.default_rng([84, *f"{file.stem} {name}".encode()]), banks)
                x = x * min(1, 0.99 / max(np.abs(x).max(), 1e-6))
                # as the application does with a file that does not fill a window, then up to the end of the last block
                x = np.resize(x, WINDOW) if len(x) < WINDOW else x
                return np.pad(x, (0, -len(x) % vad.BLOCK))
            yield about | {"clip": file.stem, "condition": name}, heard


def today(banks: dict):
    """The clips of today.py that were kept for the examination."""
    from today import listed, sound

    return situations(((sound(row), {"set": row["collection"], "system": row["system"], "real": row["real"], "fold": -1}) for row in listed() if row["part"] == "exam" and sound(row).exists()), banks)


def assistants(banks: dict):
    """The clips of assistants.py that were kept for the examination, and the voices sold by xAI, each judged by the committee that never met it."""
    from assistants import listed, sound

    return situations(((sound(row), {"set": row["source"], "system": row["voice"], "real": 0, "fold": row["fold"]}) for row in listed() if row["part"] == "exam" or row["source"] == "Grok"), banks)


def lasting(banks: dict):
    """Training voices that last long enough, each three times: as they are, through a loudspeaker, in a video, or both.

    Nothing of the test or of an examination is here. Each voice is judged by the committee that never heard it.
    """
    import soundfile

    from conditions import VIDEOS, call, edited, played
    from today import committees, listed, sound

    banks, sounds, voices = {name: Bank(name, "train") for name in banks}, np.load(DATA / "pool.npy", mmap_mode="r"), {}
    for i, row in enumerate(json.loads((DATA / "pool.json").read_text(encoding="utf-8"))):
        if row["part"] != "test" and (row["real"] or row["version"] == "tts") and row["length"] >= LASTING * RATE:
            about = {"set": row["set"], "clip": f"pool {i}", "real": row["real"], "fold": row["fold"]}
            voices.setdefault(row["voice"], []).append((about, lambda i=i, size=row["length"]: sounds[i, :size].astype(np.float32) / 32768))
    recent = [row for row in listed() if row["part"] == "learn"]
    for row, fold in zip(recent, committees(recent)):
        if sound(row).exists() and row["collection"] != "ReplayDF" and soundfile.info(sound(row)).duration >= LASTING:
            about = {"set": row["collection"], "clip": sound(row).stem, "real": row["real"], "fold": fold}
            voices[sound(row).stem] = [(about, lambda file=sound(row): soundfile.read(file, dtype="float32")[0])]

    def spoil(x: np.ndarray, way: str, rng: np.random.Generator) -> np.ndarray:
        if way == "plain":
            return anything(x, rng, banks)
        if way != "played":
            x = np.round(edited(x, rng, banks) * 32767).astype(np.int16)
            x = call(x[None], str(rng.choice(list(VIDEOS))), rng, VIDEOS)[0].astype(np.float32) / 32768
        return x if way == "video" else played(x, rng)

    for number, some in enumerate(voices.values()):
        most = 8 if some[0][0]["set"] == "lectures" else 2  # four speakers only, but they talk for a long time
        for k, (about, x) in enumerate(some[:: max(1, len(some) // most)][:most]):
            for turn in range(3):
                way = ("plain", "played", "video", "both")[(number + k + turn) % 4]
                rng = np.random.default_rng([85, *f"{about['clip']} {way}".encode()])
                yield about | {"condition": way}, lambda x=x, way=way, rng=rng: spoil(x()[: 12 * RATE], way, rng)


def conversation(banks: dict, part: str = "learn"):
    """A person speaks to a machine that comes out of a telephone, in front of the same microphone, and each speaks twice.

    One conversation for each synthetic voice. Two out of three have pauses of more than a second between the turns. The
    voices are those of the training, judged by the committee that never met them, or with "exam" those kept for the examinations.
    """
    import assistants
    import soundfile

    from conditions import conversation
    from today import committees, listed, sound

    pool, people, machines = np.load(DATA / "pool.npy", mmap_mode="r"), {}, {}

    def keep(real: int, voice: str, fold: int, clip) -> None:
        (people if real else machines).setdefault((voice, fold), []).append(clip)

    for i, row in enumerate(json.loads((DATA / "pool.json").read_text(encoding="utf-8")) if part == "learn" else ()):
        if row["part"] != "test" and (row["real"] or row["version"] == "tts") and row["length"] >= LASTING * RATE:
            keep(row["real"], f"{row['set']}: {row['voice']}", row["fold"], lambda i=i, size=row["length"]: pool[i, :size].astype(np.float32) / 32768)
    recent = [row for row in listed() if row["part"] == part]
    for row, fold in zip(recent, committees(recent) if part == "learn" else [-1] * len(recent)):
        if sound(row).exists() and row["collection"] != "ReplayDF":  # these already come out of a loudspeaker
            keep(row["real"], f"{row['collection']}: {row['voice']}", fold, lambda file=sound(row): soundfile.read(file, dtype="float32")[0])
    for row in assistants.listed():
        if row["part"] == part:
            keep(0, f"{row['source']}: {'the agent' if row['source'] == 'Grok agent' else row['voice']}", row["fold"], lambda file=assistants.sound(row): soundfile.read(file, dtype="float32")[0])

    def two(clips: list, rng: np.random.Generator, least: float, most: float) -> list[np.ndarray]:
        """What a voice says in its two turns: other words each time. A sound that is too short for two turns is only heard once."""
        some = [clips[i]() for i in rng.permutation(len(clips))[:2]]
        if len(some) == 1 and len(some[0]) >= LASTING * RATE:
            some = np.array_split(some[0], 2)
        return [np.resize(x, max(len(x), round(least * RATE)))[: round(rng.uniform(least, most) * RATE)] for x in some]

    def heard(row: dict, machine: tuple, rng: np.random.Generator) -> np.ndarray:
        others = sorted(name for name in people if name[1] == machine[1])
        said, asked = two(machines[machine], rng, 6, 12), two(people[others[rng.integers(len(others))]], rng, 2.5, 8)
        turns = [turn for pair in zip(((x, False) for x in asked), ((x, True) for x in said)) for turn in pair]
        pauses = rng.uniform(1.2, 2.5, len(turns)) if row["condition"] == "pauses" else rng.uniform(0.3, 0.8, len(turns))
        x, places = conversation(turns, list(pauses), rng)
        row["said"] = [[round(start, 2), round(end, 2), machine] for (start, end), (_, machine) in zip(places, turns)]
        return x

    for number, machine in enumerate(sorted(machines)):
        rng = np.random.default_rng([86, *machine[0].encode()])
        row = {"set": machine[0].split(":")[0], "clip": machine[0], "real": 0, "fold": machine[1], "condition": "quick" if number % 3 == 2 else "pauses"}
        yield row, lambda row=row, machine=machine, rng=rng: heard(row, machine, rng)


SOURCES = {"talk": talk, "first": first, "change": change, "public": public, "lasting": lasting, "today": today, "assistants": assistants,
           "conversation": conversation, "conversation.exam": lambda banks: conversation(banks, "exam")}


def listen(what: str, detector: str) -> None:
    """Cut each stream as the application does, and keep what the ears hear in its windows: the whole ones, and the short ones of the new rules."""
    file, began, session = DATA / f"live.{what}.{detector}.jsonl", time.time(), vad.open_session()
    done = {(row["set"], row["clip"], row["condition"]) for row in lines(file)}
    left = [(row, sound) for row, sound in SOURCES[what]({"music": Bank("music", "test"), "voices": Bank("voices", "test")}) if (row["set"], row["clip"], row["condition"]) not in done]

    def cut(one: tuple) -> tuple[dict, list]:
        row, x = one[0], one[1]()
        if what == "first":
            x = np.pad(x, (0, round(HEARD * RATE) - len(x)))
        asked = []
        for kind in ("whole", "short"):
            speech, windows = stream.Listener(WINDOW, RATE, session, early=kind == "short").push(x, last=True)
            row[kind] = []
            for window in windows:
                if (window.length >= stream.WHOLE) == (kind == "whole"):
                    row[kind].append([round(window.time, 3), round(window.length, 3), round(window.speech, 3), None])
                    if kind == "whole" and "said" in row:
                        row.setdefault("turns", []).append(window.turn)
                        row.setdefault("spoken", []).append(window.spoken and [round(when, 3) for when in window.spoken])
                    if window.speech >= stream.MIN_SPEECH_SHARE:
                        asked.append((row[kind][-1], window.audio))
        block = round(row.get("second", 0) * RATE / vad.BLOCK)
        row["begins"] = round((block + next((i for i, p in enumerate(speech[block:]) if p >= stream.SPEECH), 0)) * vad.BLOCK / RATE, 3)
        return row, asked

    ears, size = Ears(what, detector), 12 if what == "talk" else 24 if what.startswith("conversation") else 72  # the long streams a few at a time
    with ThreadPoolExecutor(3) as pool:
        for start in range(0, len(left), size):
            ready = list(pool.map(cut, left[start : start + size]))
            asked = [one for _, some in ready for one in some]
            for (window, _), place in zip(asked, ears([sound for _, sound in asked]) if asked else []):
                window[3] = place
            with file.open("a", encoding="utf-8") as out:
                out.write("".join(json.dumps(row) + "\n" for row, _ in ready))
            print(f"{what}, {detector}: {start + len(ready)}/{len(left)} streams, {(time.time() - began) / (start + len(ready)):.2f} s each", flush=True)


def lines(file: Path) -> list[dict]:
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


def read(what: str, detector: str, old: str = "") -> list[dict]:
    """The streams, with what each ear says of their windows: the committee that never heard the voice, or the average of
    the three for the voices that none of them heard. `old` names an earlier round, see decisions in quick.py: it had
    heard none of these voices. With Max come the signatures, by the memory of the same committee: see lessons.py."""
    rows, said = lines(DATA / f"live.{what}.{listener(detector)}.jsonl"), {}
    for ear in DETECTORS[detector] if rows else ():
        some = np.memmap(heard(what, ear), np.float16, "r").reshape(-1, len(EARS[ear][1]), NUMBERS[ear])
        said[ear] = np.concatenate([decide(ear, np.array(part, np.float32), old) for part in np.array_split(some, len(some) // 1000 + 1)], axis=1)
        said[ear] = np.vstack([said[ear], said[ear].mean(0)])  # the last line, -1, is the average
    remembers = detector == "max" and rows and not old  # the earlier rounds had no memory
    own = np.memmap(heard(what, "pellav2"), np.float16, "r").reshape(-1, len(EARS["pellav2"][1]) * NUMBERS["pellav2"]) if remembers else ()
    memories = {fold: Memory(OURS / "max.memory.npz" if fold < 0 else DATA / f"lessons.memory{fold}.npz") for fold in (0, 1, 2, -1)} if remembers else {}
    for row in rows:
        fold = -1 if old else row["fold"]
        for window in (*row["whole"], *row["short"]):
            if (place := window[3]) is not None:
                window[3] = {ear: float(each[fold, place]) for ear, each in said.items()}
                if remembers:
                    window[3]["signature"] = memories[fold].signature(own[place].astype(np.float32))
    return rows


def places(detector: str, old: str = "") -> dict:
    """For each fold, and -1 for the videos: the limits set without it, the usual ones and those of a window alone.

    Those of an earlier round are the ones that the application had.
    """
    from evaluate import limits

    if old:
        about = json.loads((DATA / old / f"{detector}.json").read_text(encoding="utf-8"))
        return dict.fromkeys((0, 1, 2, -1), (about, about["early"]))
    early = json.loads((DATA / "quick.json").read_text(encoding="utf-8"))[detector]["early"]
    found = {fold: (limits(f"{detector}, all engines", None if fold < 0 else fold), early[fold]) for fold in (0, 1, 2, -1)}
    return found if detector in LEANING else {fold: (usual | {"maybe": None}, [row[:3] for row in alone]) for fold, (usual, alone) in found.items()}


class Heard(Replay):
    """Gives back the score that comes with a window, and its signature when the detector has a memory."""

    memory = True

    def __call__(self, said):
        return said[0]

    def listen(self, said):
        return said


def windows(row: dict, rules: str, detector: str) -> dict:
    """The windows of a stream that the application scores: {end: (length, share of speech, score, signature)}."""
    def score(said):
        return (sum(said[ear] for ear in DETECTORS[detector]), said.get("signature")) if said else (None, None)

    found = {t: (WINDOW / RATE, speech, *score(said)) for t, _, speech, said in row["whole"]}
    if rules == "now":  # a short window takes the place of a whole one that ends with it
        found |= {t: (length, speech, *score(said)) for t, length, speech, said in row["short"]}
    return found


def worded(verdict: str, leans: str | None) -> str:
    """A verdict, or "probably" and the side that weak signs point to."""
    return f"probably {leans}" if leans else verdict


def judged(some: dict, rules: str, place: tuple) -> tuple[list[stream.Reading], str]:
    """What the application says after each window, then about the whole recording."""
    judge = JUDGES[rules](detector := Heard((), *place))
    readings = [judge(stream.Window(t, speech, said, length)) for t, (length, speech, *said) in sorted(some.items())]
    whole = stream.summary(readings, detector)
    return readings, worded(whole["verdict"], whole["leans"])


def answers(row: dict, rules: str, place: dict, detector: str) -> list[tuple[float, str]]:
    """What the application says, window after window: (seconds since the voice began, answer)."""
    return [(reading.time - row["begins"], worded(reading.verdict, reading.leans)) for reading in judged(windows(row, rules, detector), rules, place[row["fold"]])[0]]


def table_talk(detector: str, place: dict) -> dict:
    """While real people talk for a long time: how often the application starts to say "synthetic", and the share of the time of each answer."""
    rows, found = read("talk", detector), {}
    for rules in RULES if rows else ():
        alarms, lasted = 0, dict.fromkeys(("waiting", "real", "probably real", "unsure", "probably synthetic", "synthetic"), 0.0)
        for row in rows:
            said, before = answers(row, rules, place, detector), "waiting"
            for (t, answer), (after, _) in zip(said, said[1:]):
                alarms += answer == "synthetic" != before
                lasted[answer] += after - t
                before = answer
        minutes = sum(lasted.values()) / 60
        found[rules] = {"minutes": minutes, "alarms": int(alarms), "share": {answer: seconds / 60 / minutes for answer, seconds in lasted.items()}}
        print(f"{detector}, {minutes:.0f} minutes of talks, {rules:7s} {alarms} wrong alarms; share of the time in %: " + ", ".join(f"{answer} {100 * v:.1f}" for answer, v in found[rules]["share"].items()))
    return found


def table_first(detector: str, place: dict) -> dict:
    """Right and wrong answers second by second, the time of the first answer and how often it is wrong."""
    rows, found = read("first", detector), {}
    if not rows:
        return found
    truth, kind = np.array(["real" if row["real"] else "synthetic" for row in rows]), np.array([row["set"] for row in rows])
    right, wrong, begins, bad, probable = {}, {}, {}, {}, {}
    for rules in RULES:
        said = [answers(row, rules, place, detector) for row in rows]
        now = np.array([[next((answer for t, answer in reversed(one) if t <= seconds + 0.05), "waiting") for seconds in MOMENTS] for one in said])
        right[rules], wrong[rules] = now == truth[:, None], np.isin(now, ("real", "synthetic")) & (now != truth[:, None])
        likely = np.char.add("probably ", truth)[:, None]
        probable[rules] = now == likely, np.char.startswith(now, "probably") & (now != likely)
        start = [next(((t, answer) for t, answer in one if answer in ("real", "synthetic")), (np.inf, "")) for one in said]
        begins[rules], bad[rules] = np.array([t for t, _ in start]), np.array([answer not in ("", true) for (_, answer), true in zip(start, truth)])
    print(f"\n{detector}, {len(rows)} recordings: right/wrong answers in % after 1, 2, 3, 4, 5 and 6 seconds; first answer")
    groups = {name: kind == one for name, one in KINDS.items()} | {"every real voice": truth == "real", "every synthetic voice": truth == "synthetic", "all": np.ones(len(rows), bool)}
    groups |= {name: np.array([row["condition"] == name for row in rows]) for name in TESTS}
    for name, these in groups.items():
        for rules in RULES if name not in TESTS else ("now",):
            times = np.sort(begins[rules][these])
            found[f"{name}, {rules}"] = line = {
                "count": int(these.sum()), "median": float(times[len(times) // 2]), "wrong first": float(bad[rules][these].mean()), "none": float(np.isinf(times).mean()),
                **{side: dict(zip(map("{:g}".format, MOMENTS), of[these].mean(0).tolist())) for side, of in zip(("right", "wrong", "probably right", "probably wrong"), (right[rules], wrong[rules], *probable[rules]))}}
            print(f"  {name:22s}{line['count']:4d} {rules:7s}" + "".join(f"{100 * line['right'][s]:5.0f}/{100 * line['wrong'][s]:<4.1f}" for s in "123456")
                  + (f"  probably, at 2 and 6 s: {100 * line['probably right']['2']:.0f}/{100 * line['probably wrong']['2']:.1f}, {100 * line['probably right']['6']:.0f}/{100 * line['probably wrong']['6']:.1f}" if rules == "now" else "")
                  + f"  after {line['median']:.1f} s in the middle, wrong {100 * line['wrong first']:.1f}, none {100 * line['none']:.0f}")
    return found


def table_short(detector: str, place: dict) -> dict:
    """The final answer about these recordings if they had their short windows only, like words too far apart to fill four seconds."""
    rows, found = read("first", detector), {}
    if not rows:
        return found
    said = np.array([judged(windows(row | {"whole": []}, "now", detector), "now", place[row["fold"]])[1] for row in rows])
    real = np.array([row["real"] == 1 for row in rows])
    for name, these, right, wrong in (("every real voice", real, "real", "synthetic"), ("every synthetic voice", ~real, "synthetic", "real")):
        found[name] = {"right": float(np.mean(said[these] == right)), "wrong": float(np.mean(said[these] == wrong))}
        print(f"{detector}, short windows only, {name}: right {100 * found[name]['right']:.1f} %, wrong {100 * found[name]['wrong']:.1f} %")
    return found


def table_change(detector: str, place: dict) -> dict:
    """Seconds between the first word of the second voice and the first right answer about it."""
    rows, found = read("change", detector), {}
    if not rows:
        return found
    print(f"\n{detector}, {len(rows)} changes of voice: seconds before the new voice is recognised, and never in the {AFTER:.0f} seconds that it lasts")
    for name, chosen in {"all": rows, **{f"to {truth}, {'with' if pause else 'without'} a pause": [row for row in rows if row["real"] == real and row["pause"] == pause]
                                         for real, truth in ((0, "synthetic"), (1, "real")) for pause in (PAUSE, 0.0)}}.items():
        for rules in RULES:
            times = np.sort([next((t for t, answer in answers(row, rules, place, detector) if t > 0 and answer == ("real" if row["real"] else "synthetic")), np.inf) for row in chosen])
            found[f"{name}, {rules}"] = line = {"count": len(chosen), "median": float(times[len(times) // 2]), "never": float(np.mean(np.isinf(times)))}
            print(f"  {name:32s}{rules:7s} {line['median']:4.1f} s in the middle, never {100 * line['never']:3.0f} % of {len(chosen)}")
    return found


def table_public(detector: str, place: dict) -> dict:
    """Right and wrong answers second by second on the public clips, and those that a whole window gives alone with the usual limits."""
    rows, found = read("public", detector), {}
    if not rows:
        return found
    truth, clean = np.array(["real" if row["real"] else "synthetic" for row in rows]), np.array([row["condition"] == "clean" for row in rows])
    said = [answers(row, "now", place, detector) for row in rows]
    now = np.array([[next((answer for t, answer in reversed(one) if t <= seconds + 0.05), "waiting") for seconds in MOMENTS[: 4 * 4 + 1]] for one in said])
    start = np.array([next((t for t, answer in one if answer in ("real", "synthetic")), np.inf) for one in said])
    first = np.array([next((answer for _, answer in one if answer in ("real", "synthetic")), "") for one in said])
    usual = Heard((), *place[-1])
    alone = np.array([stream.verdict(next((score for _, speech, score, _ in windows(row, "before", detector).values() if speech >= stream.MIN_SPEECH_SHARE), None), usual) for row in rows])
    print(f"\n{detector}, public clips: right/wrong answers in % after 1, 2, 3 and 4 seconds, then from the whole window alone; first answer")
    for name, these in {f"{kind}, {where}": group & part for where, part in (("clean", clean), ("another condition", ~clean), ("both", clean | ~clean))
                        for kind, group in (("people", truth == "real"), ("synthetic", truth == "synthetic"), ("all", truth != ""))}.items():
        real, times = truth[these], np.sort(start[these])
        found[name] = line = {
            "count": int(these.sum()), "median": float(times[len(times) // 2]), "wrong first": float(np.mean((first[these] != real) & (first[these] != ""))), "none": float(np.mean(np.isinf(times))),
            "right": dict(zip(map("{:g}".format, MOMENTS), (now[these] == real[:, None]).mean(0).tolist())),
            "wrong": dict(zip(map("{:g}".format, MOMENTS), (np.isin(now[these], ("real", "synthetic")) & (now[these] != real[:, None])).mean(0).tolist())),
            "whole": [float(np.mean(alone[these] == real)), float(np.mean(np.isin(alone[these], ("real", "synthetic")) & (alone[these] != real)))]}
        print(f"  {name:30s}{line['count']:4d} " + "".join(f"{100 * line['right'][s]:5.0f}/{100 * line['wrong'][s]:<4.1f}" for s in "1234") + f" whole {100 * line['whole'][0]:.0f}/{100 * line['whole'][1]:.1f}"
              + f"  after {line['median']:.1f} s in the middle, wrong {100 * line['wrong first']:.1f}, none {100 * line['none']:.0f}")
    return found


def table_today(detector: str, place: dict, what: str = "today") -> dict:
    """The examinations of the eighth and ninth rounds: the answer at the end of each clip, with the decisions and the limits of before and of now."""
    found = {}
    # XL learnt again in the eighth round, Max in the eighth and in the ninth, the two others never
    versions = {"before": "round7"} if what == "today" and detector in ("max", "xl") else {}
    versions |= {"round 8": "round8"} if detector == "max" else {}
    for rules, old in (versions | {"now": ""}).items():
        rows = read(what, detector, old)
        if not rows:
            return found
        where = places(detector, old) if old else place
        said = np.array([judged(windows(row, "now", detector), "now", where[row["fold"]])[1] for row in rows])
        said[said == "partly"] = "synthetic"
        first = np.array([next((t for t, answer in answers(row, "now", where, detector) if answer in ("real", "synthetic")), np.inf) for row in rows])
        real, source = np.array([row["real"] == 1 for row in rows]), np.array([row["set"] for row in rows])
        way, replayed = np.array([row["condition"] for row in rows]), source == "ReplayDF"
        scores = np.array([np.mean([score for _, _, score, _ in windows(row, "before", detector).values() if score is not None] or [np.nan]) for row in rows])
        groups = {"synthetic": ~real & ~replayed, **{name: (source == name) & ~real for name in sorted(set(source[~real & ~replayed]))}, "people": real & ~replayed,
                  "ReplayDF, synthetic": replayed & ~real, "ReplayDF, people": replayed & real}
        print(f"\n{detector}, {rules}: answer at the end of the clip, right / probably right / not sure / probably wrong / wrong, in %")
        for name, these in groups.items():
            line = {}
            for one in ("all", *SITUATIONS) if these.any() else ():
                some = these & ((way == one) | (one == "all"))
                if some.any():
                    right, wrong = ("real", "synthetic") if real[some][0] else ("synthetic", "real")
                    share = {word: float(np.mean(said[some] == answer)) for word, answer in (("right", right), ("probably right", f"probably {right}"), ("probably wrong", f"probably {wrong}"), ("wrong", wrong))}
                    line[one] = {"count": int(some.sum()), "not sure": 1 - sum(share.values()), **share, "first": float(np.sort(first[some])[some.sum() // 2])}
            if not line:
                continue
            found[f"{name}, {rules}"] = line
            print(f"  {name:20s}" + "   ".join(f"{one}: " + "/".join(f"{100 * some[word]:.0f}" for word in ("right", "probably right", "not sure", "probably wrong", "wrong")) + f" ({some['count']})" for one, some in line.items()))
        there = ~np.isnan(scores)
        if not real.any():
            continue
        errors = {one: eer(scores[there & ~replayed & real & (way == one)], scores[there & ~replayed & ~real & (way == one)]) for one in SITUATIONS} | {"ReplayDF": eer(scores[there & replayed & real], scores[there & replayed & ~real])}
        found[f"error, {rules}"] = errors
        print("  error in %: " + ", ".join(f"{name} {100 * v:.1f}" for name, v in errors.items()))
    return found


def table_soon(detector: str, place: dict) -> dict:
    """Second by second, the clear answers and the ones that are only probable: right, probably right, nothing yet or not sure, probably wrong, wrong."""
    found = {}
    for what in ("first", "public", "today"):
        rows = read(what, detector)
        if not rows:
            continue
        said, people = [answers(row, "now", place, detector) for row in rows], np.array([row["real"] == 1 for row in rows])
        right, wrong = np.where(people, "real", "synthetic"), np.where(people, "synthetic", "real")
        begins = np.array([next((t for t, answer in one if answer not in ("waiting", "unsure")), np.inf) for one in said])
        for name, these in (("all", people | ~people), ("people", people), ("synthetic", ~people)):
            line = {"count": int(these.sum()), "begins": float(np.sort(begins[these])[these.sum() // 2])}
            for seconds in (1, 1.5, 2, 3, 4, 6):
                now = np.array([next((answer for t, answer in reversed(one) if t <= seconds + 0.05), "waiting") for one in said])
                share = {"right": now == right, "probably right": now == np.char.add("probably ", right), "probably wrong": now == np.char.add("probably ", wrong), "wrong": now == wrong}
                line[f"{seconds:g}"] = {word: float(some[these].mean()) for word, some in share.items()}
            found[f"{what}, {name}"] = line
            print(f"{detector}, {what}, {name}: a first word after {line['begins']:.1f} s in the middle; right/probably right/probably wrong/wrong: "
                  + ", ".join(f"{s} s " + "/".join(f"{100 * v:.0f}" for v in one.values()) for s, one in line.items() if s not in ("count", "begins")))
    return found


def table_whole(detector: str, place: dict) -> dict:
    """The verdicts of clips.py on its recordings of ten seconds, from the scores that it kept.

    They come from whole windows only. Where `first` also scored the short ones, they are added to see what they change.
    """
    rows, scores = json.loads((DATA / "clips.json").read_text(encoding="utf-8")), iter(np.load(DATA / f"clips.{detector}.npy"))
    short = {(row["set"], row["clip"], row["condition"]): row for row in read("first", detector)}
    kind, said, same = np.array([row["set"] for row in rows]), {rules: [] for rules in RULES}, []
    for row in rows:
        whole = {round(t, 3): (WINDOW / RATE, speech, float(next(scores)) if speech >= stream.MIN_SPEECH_SHARE else None, None) for t, speech in row["windows"]}
        for rules in RULES:
            said[rules].append(judged(whole, rules, place[row["fold"]])[1])
        if more := short.get((row["set"], row["clip"], row["condition"])):
            same.append(judged(whole | windows(more | {"whole": []}, "now", detector), "now", place[row["fold"]])[1] == said["now"][-1])
    said = {rules: np.array([{"partly": "synthetic", "waiting": "unsure"}.get(one, "unsure" if one.startswith("probably") else one) for one in some]) for rules, some in said.items()}
    print(f"\n{detector}, recordings of ten seconds in the 12 conditions: real / not sure / synthetic in %")
    found = {}
    for name, one in KINDS.items():
        for rules in RULES:
            found[f"{name}, {rules}"] = {word: float(np.mean(said[rules][kind == one] == word)) for word in ("real", "unsure", "synthetic")}
        print(f"  {name:10s}" + "   ".join(f"{rules} " + " / ".join(f"{100 * v:4.1f}" for v in found[f'{name}, {rules}'].values()) for rules in RULES))
    print(f"  with their short windows too: the same verdict for {sum(same)} recordings out of {len(same)}")
    return found | {"with the short windows": {"count": len(same), "same": int(sum(same))}}


def listener(detector: str) -> str:
    return next(name for name, some in MODELS.items() if detector in some)


def main() -> None:
    file = DATA / "live.results.json"
    results = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    for detector in ("max", "xl", "large", "compact"):
        if detector in json.loads((DATA / "quick.json").read_text(encoding="utf-8")):
            place = places(detector)
            results[detector] = {"talk": table_talk(detector, place), "first": table_first(detector, place), "short only": table_short(detector, place), "change": table_change(detector, place),
                                 "public": table_public(detector, place), "today": table_today(detector, place),
                                 "assistants": table_today(detector, place, "assistants"), "soon": table_soon(detector, place), "ten seconds": table_whole(detector, place)}
    file.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    gentle()
    match sys.argv[1:]:
        case [what, "max" | "large" as detector] if what in SOURCES:
            listen(what, detector)
        case []:
            main()
        case _:
            raise SystemExit(__doc__)
