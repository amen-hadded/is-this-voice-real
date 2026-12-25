"""Ninth and tenth rounds: what a few seconds of a voice teach the application. See voicecheck/lessons.py for the rules.

    python research/lessons.py memory     # voicecheck/models/max.memory.npz, from the training windows
    python research/lessons.py hear       # training clips through eight imagined telephones, and what Max hears in them
    python research/lessons.py measure    # what a lesson changes, for engines and people that a committee never met
    python research/lessons.py exam       # the same question, once, on the clips of the second examination and four other telephones

A lesson is one sentence of a voice, heard through a telephone. Then the other sentences of the same engine are judged,
whatever the voice that says them, and so are people. In the tenth round the machine is learnt while it talks with
someone: the last two steps also judge the conversations of live.py. Everything goes through the code of the application.
"""

import json
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import AWAY, DATA, WINDOW, gentle  # noqa: E402
from small import answers  # noqa: E402
from voicecheck import stream  # noqa: E402
from voicecheck.detector import MODELS  # noqa: E402
from voicecheck.lessons import SIZE, SURE, Learning, Memory, Taught, alike, pack  # noqa: E402

PEOPLE, MACHINES = 4400, 3000  # training windows that make the memory. Half of those of people come from the recent sources
RECENT = ("YODAS", "FLEURS", "ReplayDF")
BETWEEN, SOFT = 4.0, 0.5  # what differs between two recordings of people counts this much more than what changes inside one; how much the small directions are held back
PHONES = {"lessons": tuple(range(21, 29)), "lessons.exam": tuple(range(31, 35))}  # each number gives a telephone, a room and a microphone, always the same
TURNS = 8  # lessons for each engine: its clips in turn, each through a telephone drawn at random
PATIENCES = {"without a lesson": None} | {f"{n} windows": {"patience": n} for n in (4, 5, 6, 7)} | {"6 windows, any window takes the place": {"patience": 6, "sure": 1}}  # what a human-sounding voice waits, on the training conversations
CASES = {"one sentence": (1, 1, 0), "three sentences": (3, 1, 0), "one sentence, and a person": (1, 1, 1), "four machines": (1, 4, 0)}  # sentences of the engine, machines taught, people taught


def tables(windows, left_out: int | None = None) -> dict:
    """The numbers of a memory (see Memory in voicecheck/lessons.py), without the voices that one committee never heard.

    The axes are the main directions of what changes among voices of the same kind, each brought to about the same size. A
    machine then stands out by what it does unlike people, not by its loudest difference.
    """
    from wide import Shelf

    numbers, rng = dict(np.load(DATA / "max.npz")), np.random.default_rng(3)
    shelves = [Shelf([DATA / f"{name}.pellav2.npy" for name, some in windows.which.items() if len(some)], layer) for layer in numbers["layers"]]
    rows, away = [row for *_, row in windows.rows], np.array(windows.away)
    good = (away >= 0) & (away != (-1 if left_out is None else left_out)) & np.array([name not in ("rebuilt", "twins") and row.get("from") != "rebuilt" and kind != "aside" for (name, _), kind, row in windows.rows])
    real, recent = np.array([row["real"] for row in rows]) == 1, np.array([row["set"] in RECENT for row in rows])

    def some(which: np.ndarray, many: int) -> np.ndarray:
        places = np.flatnonzero(good & which)
        return rng.choice(places, min(many, len(places)), replace=False)

    def heard(places: np.ndarray) -> np.ndarray:
        return np.concatenate([((shelf[places].astype(np.float32) - middle) / spread).clip(-8, 8) for shelf, middle, spread in zip(shelves, numbers["middle"], numbers["spread"])], axis=1)

    chosen = np.concatenate([some(real & recent, PEOPLE // 2), some(real & ~recent, PEOPLE // 2)])
    people, machines = heard(chosen), heard(some(~real, MACHINES))
    together = np.cov(np.concatenate([people - people.mean(0), machines - machines.mean(0)]).T)
    # recordings of people: how far the average of each is from the average of all
    each, many = np.unique([f"{rows[i]['set']} {rows[i].get('voice', rows[i].get('clip'))}" for i in chosen], return_inverse=True, return_counts=True)[1:]
    gaps = np.zeros((len(many), people.shape[1]), np.float32)
    np.add.at(gaps, each, people)
    gaps = (gaps / many[:, None] - people.mean(0)) * np.sqrt(many / len(people))[:, None]
    values, axes = np.linalg.eigh((together + BETWEEN * gaps.T @ gaps).astype(np.float32))
    axes = axes[:, -SIZE:] / np.sqrt(values[-SIZE:] + SOFT * values[-SIZE:].mean())
    # turned so that people vary independently along each axis: a line of numbers then says how much they do
    axes = axes @ np.linalg.eigh(np.cov((people @ axes).T))[1]
    step = np.abs(axes).max(0) / 127
    small = np.round(axes / step).astype(np.int8)
    found = people @ (small * step.astype(np.float32))
    return {"middle": numbers["middle"].ravel(), "spread": numbers["spread"].ravel(), "axes": small, "axes step": step.astype(np.float32),
            "people": found.mean(0), "vary": found.var(0), "version": zlib.crc32(small.tobytes())}


def memory() -> None:
    from wide import Windows

    windows = Windows("pellav2")
    np.savez_compressed(MODELS / "max.memory.npz", **tables(windows))
    print(f"memory of the application: {(MODELS / 'max.memory.npz').stat().st_size / 1e6:.2f} MB")
    for k in range(3):  # for the measures, one that never met the voices of this committee
        np.savez_compressed(DATA / f"lessons.memory{k}.npz", **tables(windows, k))


def clips() -> list[tuple]:
    """Training clips: every person, and the engines that have two clips or more. Each comes with the committee that never met it."""
    import assistants
    import others
    import today

    known, found = {name: k for k, names in enumerate(AWAY) for name in names}, []
    for row in others.listed():
        if row["part"] == "learn" and others.sound(row).exists():
            found.append((others.sound(row), {"set": row["collection"], "engine": f"{row['collection']} {row['system']}", "real": row["real"], "fold": known[row["collection"]]}))
    recent = [row for row in today.listed() if row["part"] == "learn"]
    for row, fold in zip(recent, today.committees(recent)):
        if row["collection"] in ("YODAS", "FLEURS", "ElevenLabs", "GPT-4o", "Gemini") and today.sound(row).exists():
            engine = f"ElevenLabs {row['system']}" if row["collection"] == "ElevenLabs" else row["collection"]
            found.append((today.sound(row), {"set": row["collection"], "engine": engine, "real": row["real"], "fold": fold}))
    for row in assistants.listed():
        if row["part"] == "learn":
            found.append((assistants.sound(row), {"set": row["source"], "engine": row["source"], "real": 0, "fold": row["fold"]}))
    names = [about["engine"] for _, about in found]
    return [(file, about) for file, about in found if about["real"] or names.count(about["engine"]) > 1]


def telephones(name: str, sounds: list[tuple]) -> None:
    """Every window through every telephone. A telephone keeps its loudspeaker, its room and its microphone; only the noise is new each time."""
    import conditions

    asked, noise = [(x, about, phone) for x, about in sounds for phone in PHONES[name]], conditions.noise
    conditions.noise = lambda x, snr, rng, slope=0.0: noise(x, snr, np.random.default_rng([511, zlib.crc32(x.tobytes())]), slope)
    out = np.lib.format.open_memmap(DATA / f"{name}.npy", "w+", np.int16, (len(asked), WINDOW))

    def play(i: int) -> None:
        out[i] = np.round(conditions.played(asked[i][0], np.random.default_rng([510, asked[i][2]])) * 32767)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(play, range(len(asked))))
    conditions.noise = noise
    out.flush()
    (DATA / f"{name}.json").write_text(json.dumps([about | {"phone": phone} for _, about, phone in asked]), encoding="utf-8")
    print(f"{name}: {len(sounds)} clips, {len(asked)} windows", flush=True)


def hear() -> None:
    import others
    import soundfile

    def window(one: tuple) -> tuple | None:
        x = soundfile.read(one[0], dtype="float32")[0]
        return (others.lasting(x)[:WINDOW], one[1]) if others.talking(x) >= 0.3 else None

    with ThreadPoolExecutor(4) as pool:
        sounds = [one for one in pool.map(window, clips()) if one]
    telephones("lessons", [(x, about | {"clip": i}) for i, (x, about) in enumerate(sounds)])
    listen("lessons")


def listen(name: str) -> tuple[np.ndarray, np.ndarray]:
    """For the windows of a file: the score of Max by each committee, then on average, and what its own ear hears, one layer after the other."""
    import features
    from quick import EARS
    from wide import committees

    sounds, kept, numbers, began = np.load(DATA / f"{name}.npy", mmap_mode="r"), DATA / f"{name}.pellav2.npy", dict(np.load(DATA / "max.npz")), time.time()
    if not kept.exists():
        ear = features.ear(DATA / EARS["pellav2"][0])
        np.save(kept, np.concatenate([ear(sounds[i : i + 4].astype(np.float32) / 32768)[:, numbers["layers"]].astype(np.float16) for i in range(0, len(sounds), 4)]))
        print(f"{name}: {len(sounds)} windows heard in {time.time() - began:.0f} s", flush=True)
    heard = np.load(kept)
    own = np.concatenate([answers(numbers, heard[i : i + 500].astype(np.float32)) for i in range(0, len(heard), 500)], axis=1)
    scores = committees(sounds, DATA / f"{name}.xl.npy") + own
    return np.vstack([scores, scores.mean(0)]), heard.reshape(len(heard), -1).astype(np.float32)


class Voices:
    """The windows of a file, with their score and their signature. `committee` never met them; None is the application itself."""

    def __init__(self, name: str, scores: np.ndarray, heard: np.ndarray, committee: int | None = None):
        rows = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
        mine = np.array([committee is None or row["fold"] == committee for row in rows])
        self.memory = Memory(MODELS / "max.memory.npz" if committee is None else DATA / f"lessons.memory{committee}.npz")
        self.real, self.engine, self.clip, self.phone = (np.array([row[what] for row in rows])[mine] for what in ("real", "engine", "clip", "phone"))
        self.score, self.signature = scores[-1 if committee is None else committee][mine], self.memory.signature(heard[mine])

    def after(self, lessons: list[tuple], places: np.ndarray) -> np.ndarray:
        """The scores of some windows once these lessons are given: [(name, whether it is a machine, the windows)]."""
        taught = Taught(self.memory, None)
        for name, machine, windows in lessons:
            taught.teach(name, machine, [pack(self.signature[one]) for one in windows], 4)
        return np.array([taught.correct(self.score[i], self.signature[i], 4.0)[0] for i in places])


def judged(groups: list[Voices], limits: dict, title: str, sentences: int = 1, machines: int = 1, people: int = 0, clips: int = 2) -> dict:
    """Some sentences taught through a telephone, for each engine in turn: the answers about its other sentences, and about people.

    With `machines`, a sentence of other engines is taught too, and with `people`, of other persons, all through the same telephone.
    Only the engines that have this many `clips` are tried.
    """
    rng, engines, crowd = np.random.default_rng(5), {}, []

    def shares(scores: np.ndarray) -> tuple:
        return float(np.mean(scores <= limits["synthetic_below"])), float(np.mean(scores >= limits["real_above"]))

    for voices in groups:
        names = [name for name in np.unique(voices.engine[voices.real == 0]) if len(np.unique(voices.clip[voices.engine == name])) >= clips]
        for name in names:
            every = rng.permutation(np.unique(voices.clip[voices.engine == name]))
            for turn in range(TURNS) if len(every) > sentences else ():
                given = [every[(turn + i) % len(every)] for i in range(sentences)]
                phone, other = rng.choice(np.unique(voices.phone), 2, replace=False)
                here = voices.phone == phone
                more = rng.permutation([one for one in names if one != name])[: machines - 1]
                known = rng.permutation(np.unique(voices.clip[voices.real == 1]))[:people]
                lessons = [(name, True, np.flatnonzero(here & (voices.clip == one))) for one in given]
                lessons += [(one, True, [rng.choice(np.flatnonzero(here & (voices.engine == one)))]) for one in more]
                lessons += [(f"person {one}", False, np.flatnonzero(here & (voices.clip == one))) for one in known]
                rest, humans = (voices.engine == name) & ~np.isin(voices.clip, given), (voices.real == 1) & ~np.isin(voices.clip, known)
                line = []
                for some in (rest & here, rest & (voices.phone == other), humans & here, humans & (voices.phone == other)):
                    places = np.flatnonzero(some)
                    line.append([*shares(voices.score[places]), *shares(voices.after(lessons, places))])
                engines.setdefault(name, []).append(line[:2])
                crowd.append(line[2:])
    each, crowd = np.array([np.mean(lines, axis=0) for lines in engines.values()]), np.mean(crowd, axis=0)  # every engine counts the same
    missed = each[each[:, 0, 0] < 0.5]
    found = {"engines": len(each), "missed engines": len(missed), "lessons": sum(map(len, engines.values()))}
    for word, group in (("machines", each.mean(0)), ("missed", missed.mean(0) if len(missed) else np.zeros((2, 4))), ("people", crowd)):
        for where, line in zip(("same telephone", "other telephone"), group):
            found[f"{word}, {where}"] = {"synthetic": [float(line[0]), float(line[2])], "real": [float(line[1]), float(line[3])]}
    said = {name: "{:.0f} -> {:.0f}".format(*(100 * v for v in found[f"{name}, same telephone"]["synthetic"])) + " ({:.0f} -> {:.0f})".format(*(100 * v for v in found[f"{name}, other telephone"]["synthetic"])) for name in ("machines", "missed")}
    crowd = {where: "{:.1f} -> {:.1f}".format(*(100 * v for v in found[f"people, {where}"]["synthetic"])) for where in ("same telephone", "other telephone")}
    print(f"{title}: {found['lessons']} lessons, {len(each)} engines, called synthetic through the same telephone (another one): {said['machines']} %; the {len(missed)} engines missed before: {said['missed']} %; people: {crowd['same telephone']} ({crowd['other telephone']}) %", flush=True)
    return found


def lasting(groups: list[Voices], limits: dict) -> dict:
    """What a longer lesson brings, always to the same engines: those that have enough clips for the longest one."""
    return {f"up to {most} sentences": {str(n): judged(groups, limits, f"{n} of {most} sentences", n, clips=most + 1) for n in (1, 2, 4, 8) if n <= most} for most in (4, 8)}


def going_on(limits: dict) -> dict:
    """The voices of `lasting` in live.py, eight seconds or more: the first four are the lesson, the rest is judged."""
    import live

    scores, heard = streams("lasting")
    memories, lines = [Memory(DATA / f"lessons.memory{k}.npz") for k in range(3)], []
    for row in live.lines(DATA / "live.lasting.max.jsonl"):
        some = [(end, place) for end, _, _, place in row["whole"] if place is not None]
        later = [place for end, place in some if end - some[0][0] >= WINDOW / 16000 - 0.1]
        if later:
            committee = max(row["fold"], 0)
            signatures, taught = memories[committee].signature(heard[[some[0][1], *later]]), Taught(memories[committee], None)
            taught.teach("this voice", not row["real"], [pack(signatures[0])], 4)
            before = scores[committee][later]
            after = [taught.correct(score, signature, 4.0)[0] for score, signature in zip(before, signatures[1:])]
            lines.append((row["real"] == 1, before.mean(), np.mean(after)))
    real, before, after = map(np.array, zip(*lines))
    found = {}
    for name, these in (("people", real), ("machines", ~real)):
        found[name] = {"voices": int(these.sum())} | {when: {"synthetic": int(np.sum(some[these] <= limits["synthetic_below"])), "real": int(np.sum(some[these] >= limits["real_above"]))} for when, some in (("before", before), ("after", after))}
        print(f"the same voice goes on, {name}: {found[name]}")
    return found


def someone_else(what: str) -> dict:
    """After a pause, is it still the same person? In % of the first words of a turn, those that do not sound like the turn
    before, which was someone else, and those that do not sound like the same voice two turns earlier: see OTHER in stream.py.
    Then how much two windows of four seconds are alike, in the same cases: see ALIKE in voicecheck/lessons.py."""
    import live

    heard, memories, found, whole = streams(what)[1], [Memory(DATA / f"lessons.memory{k}.npz") for k in range(3)], {}, {}
    for row in live.lines(DATA / f"live.{what}.max.jsonl"):
        memory, turns = memories[row["fold"]], row["said"]

        def turn(end: float, length: float, turns=turns) -> int | None:
            return next((i for i, (start, stop, _) in enumerate(turns) if start - 0.3 <= end - length and end <= stop + 0.3), None)

        voices = [[place for end, length, _, place in row["whole"] if place is not None and turn(end, length) == i] for i in range(len(turns))]
        signs = [memory.signature(heard[some]) if some else [] for some in voices]
        for now in range(len(turns)):
            for before in range(now):
                who = "someone else" if turns[now][2] != turns[before][2] else "the same machine" if turns[now][2] else "the same person"
                whole.setdefault(who, []).extend(alike(one, other) for one in signs[now] for other in signs[before])
        for end, length, _, place in row["short"]:
            if place is None or (now := turn(end, length)) is None:
                continue
            for who, before in (("someone else", now - 1), ("the same voice", now - 2)):
                if before >= 0 and voices[before]:
                    other = alike(memory.signature(heard[place]), memory.signature(heard[voices[before]]).mean(0)) < np.interp(length, *stream.OTHER)
                    found.setdefault(who, {}).setdefault(f"{round(2 * length) / 2:g}", []).append(bool(other))
    found = {who: {seconds: {"count": len(some), "taken for someone else": float(np.mean(some))} for seconds, some in sorted(each.items())} for who, each in found.items()}
    for who, each in found.items():
        print(f"{who}, taken for someone else in %: " + ", ".join(f"{100 * one['taken for someone else']:.0f} after {seconds} s ({one['count']})" for seconds, one in each.items()), flush=True)
    found["alike"] = {who: {"windows": len(some)} | {str(share): float(np.percentile(some, share)) for share in (1, 10, 50, 90, 99)} for who, some in sorted(whole.items())}
    print(f"how much two windows are alike, 1, 10, 50, 90 and 99 %: {found['alike']}", flush=True)
    return found


class Ear:
    """The detector, for windows that were already heard: `hear` gives back their score and their signature. Without a memory, it cannot tell voices apart."""

    def __init__(self, limits: dict, hear, memory: Memory | None):
        self.real_above, self.synthetic_below, self.maybe, self.early = (limits[name] for name in ("real_above", "synthetic_below", "maybe", "early"))
        self.listen, self.memory = hear, memory

    def __call__(self, place: int) -> float:
        return self.listen(place)[0]


def conversations(what: str, limits: dict, title: str = "", cases: dict | None = None) -> dict:
    """Someone talks to a machine, both in front of the same microphone (see `conversation` in live.py), while the application
    learns the machine. Which voice does it learn, and what does the page say of both, second after second? The same without
    any lesson, with one that takes everything it hears, and as the application was in the ninth round. Or with other `cases`.
    """
    import live

    scores, heard = streams(what)
    memories, human = [Memory(DATA / f"lessons.memory{k}.npz") for k in range(3)] + [Memory(MODELS / "max.memory.npz")], limits["maybe"][1]
    cases = {name: how and {"human": human} | how for name, how in (cases or {"ninth round": None, "without a lesson": None, "everything learnt": {"human": np.inf, "alike": -1.0}, "with the lesson": {"sure": SURE}}).items()}
    last = list(cases)[-1]
    said, kept, right, seconds, first = {}, np.zeros((2, 2)), [], [], []
    for row in live.lines(DATA / f"live.{what}.max.jsonl"):
        memory, turns, begins = memories[row["fold"]], row["said"], next(start for start, _, machine in row["said"] if machine)
        whole = [stream.Window(end, speech if place is not None else 0, place, length, turn, spoken) for (end, length, speech, place), turn, spoken in zip(row["whole"], row["turns"], row["spoken"])]
        short = [stream.Window(end, speech if place is not None else 0, place, length) for end, length, speech, place in row["short"]]
        windows = sorted(whole + short, key=lambda one: (one.time, -one.length))

        def speaks(one: stream.Window) -> bool | None:
            """Whether a window holds the machine, or the person. None if there is too little of either, or both."""
            person, machine = (sum(max(0, min(end, one.time) - max(start, one.time - one.length)) for start, end, who in turns if who == which) for which in (False, True))
            return machine > person if max(person, machine) > 0.8 and min(person, machine) < 0.2 else None

        for case, how in cases.items():
            taught = Taught(memory, None)
            learning = Learning(taught, "the machine", **how) if how else None
            ear = Ear(limits, lambda place, memory=memory, row=row: (scores[row["fold"]][place], memory.signature(heard[place])), None if case == "ninth round" else memory)
            judge, soon = stream.Judge(ear, taught, learning), None
            for window in windows:
                reading, who = judge(window), speaks(window)
                if reading.score is None or who is None:
                    continue
                again = window.time > next((end for _, end, machine in turns if machine), 0) + 0.5
                part = ("machine, second turn" if again else "machine, first turn") if who else ("person, afterwards" if window.time > begins + 0.5 else "person, first")
                said.setdefault(part, {}).setdefault(case, []).append(reading.verdict)
                if who and not again and soon is None and reading.verdict == "synthetic":
                    soon = window.time - begins
            first.append(soon)
        learning.end(sure=True)
        mine = np.zeros((2, 2))  # whole windows of the person and of the machine: learnt or not
        for window in whole:
            if window.audio is not None and (who := speaks(window)) is not None:
                mine[int(who), int(window.turn is not None and any(start <= window.spoken[0] and window.spoken[1] <= end for start, end in (learning.learnt.times if learning.learnt else ())))] += 1
        if learning.learnt and mine[1].sum():
            kept, right, seconds = kept + mine, [*right, mine[1, 1] > mine[0, 1]], [*seconds, learning.learnt.seconds]
    soon = np.array([np.nan if one is None else one for one in first]).reshape(-1, len(cases))
    missed = np.isnan(soon[:, list(cases).index("without a lesson")])
    found = {"conversations": len(soon), "right voice": float(np.mean(right)), "seconds learnt": float(np.median(seconds)), "learnt": {"person": float(kept[0, 1] / kept[0].sum()), "machine": float(kept[1, 1] / kept[1].sum())}}
    for part, some in sorted(said.items()):
        found[part] = {"windows": len(some[last])} | {word: [float(np.mean([one == word for one in some[case]])) for case in cases] for word in ("synthetic", "real")}
    known = {case: int(some) for case, some in zip(cases, np.sum(~np.isnan(soon[missed]), 0))}
    found["missed at first"] = {"machines": int(missed.sum()), "known during their first turn": known, "seconds": float(np.nanmedian(soon[missed, -1]))}
    print(f"{title or what}, {', '.join(cases)}: {json.dumps(found, indent=1)}", flush=True)
    return found


def streams(what: str) -> tuple[np.ndarray, np.ndarray]:
    """The same as `listen`, for the windows that live.py kept."""
    from live import NUMBERS, heard

    said, ears = 0, {}
    for ear, file in (("xlsr", "xl"), ("pellav2", "max")):
        numbers, ears[ear] = dict(np.load(DATA / f"{file}.npz")), np.memmap(heard(what, ear), np.float16, "r").reshape(-1, 3, NUMBERS[ear])
        said = said + np.concatenate([answers(numbers, np.array(ears[ear][i : i + 500], np.float32)) for i in range(0, len(ears[ear]), 500)], axis=1)
    return np.vstack([said, said.mean(0)]), np.array(ears["pellav2"], np.float32).reshape(len(ears["pellav2"]), -1)


def measure() -> dict:
    limits, (scores, heard) = settings(), listen("lessons")
    groups = [Voices("lessons", scores, heard, k) for k in range(3)]
    found = {title: judged(groups, limits, title, *some) for title, some in CASES.items()}
    return found | {"longer lessons": lasting(groups, limits), "the same voice goes on": going_on(limits), "someone else": someone_else("conversation"), "conversations": conversations("conversation", limits), "patience": conversations("conversation", limits, "patience", PATIENCES)}


def exam() -> dict:
    """The clips of exam2.py, as they were published. Nobody chose anything on them, and the telephones are new too."""
    if not (DATA / "lessons.exam.json").exists():
        rows, sounds = json.loads((DATA / "exam2.json").read_text(encoding="utf-8")), np.load(DATA / "exam2.npy", mmap_mode="r")
        some = [(i, row) for i, row in enumerate(rows) if row["condition"] == "clean"]
        telephones("lessons.exam", [(sounds[i].astype(np.float32) / 32768, {"set": row["collection"], "engine": f"{row['collection']} {row['system']}", "real": row["real"], "clip": k}) for k, (i, row) in enumerate(some)])
    voices = [Voices("lessons.exam", *listen("lessons.exam"))]
    return {title: judged(voices, settings(), title, *some) for title, some in CASES.items()} | {"conversations": conversations("conversation.exam", settings())}


def settings() -> dict:
    return json.loads((MODELS / "max.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    steps = {"memory": memory, "hear": hear, "measure": measure, "exam": exam}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    gentle()
    if found := steps[sys.argv[1]]():
        file = DATA / "lessons.results.json"
        kept = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
        file.write_text(json.dumps(kept | {sys.argv[1]: found}, indent=1), encoding="utf-8")
