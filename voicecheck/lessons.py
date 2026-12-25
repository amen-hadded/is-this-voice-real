"""Voices taught by the person who uses the application.

No detector knows every machine, and new ones come out each month. But the ear of Max hears much more than its decision
uses: a few seconds of a voice are enough to know the machine again, on this computer and without any training.

- What the ear hears in a window becomes a signature, 512 numbers in which the machine counts more than the words, the
  speaker or the room. The average person is at zero. The tables come from research/lessons.py, in `max.memory.npz`.
- A voice taught gives a direction: from the average person towards this voice. Lessons with the same name make a single
  direction, which holds better what they have in common: the machine. How far a window goes that way is counted in usual
  gaps between people.
- Few people go very far towards a machine. Beyond a few gaps, the score of the window goes down, towards "synthetic".
  It takes a little more with several voices taught, because a person has then more chances to resemble one of them, and
  after a long lesson, which knows the machine better but also the room and the microphone that people share with it.

A person taken for a machine can be taught as well: the score then goes up. When a window resembles several voices, the
one that moves the score the most decides.

A voice can also be learnt while it speaks, see `Learning`: the lesson gets better every second.

Only the average signature of a lesson is kept: no sound, and nothing that could be listened to.
"""
import base64
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FILE = Path(os.environ.get("VOICECHECK_DATA", Path.home() / "voicecheck-data")) / "taught.json"
SIZE = 512  # numbers in a signature
# for a machine and for a person: the usual gaps between people from which the score moves, and by how much for each gap more
MACHINE, PERSON = (4.0, -1.5), (5.0, 1.0)
LATER = 0.5  # what is added to this start each time the number of voices of the same kind doubles, and each time a lesson lasts twice as long
LASTS = (4, 32)  # seconds of a lesson between which this counts
ALIKE = 0.4  # two windows hold the same voice when their signatures are at least this much alike: see `alike`
PATIENCE = 6  # windows, so about 6 seconds of speech, that a voice that sounds human must last before a lesson in progress counts
SURE = 3  # windows, so about 3 seconds of speech, that another voice must last before it takes the place of the one that is being learnt
SHORT = ((1.0, 2.0, 3.0, 4.0), (1.3, 1.1, 1.05, 1.0))  # seconds of sound, and how much wider the gaps between people are
MOST = 300  # lessons that can be kept


@dataclass
class Lesson:
    name: str
    machine: bool     # or a person
    seconds: float
    date: str
    signature: str    # see `pack`


class Memory:
    """What turns the numbers of the ear into a signature, and how much people differ along each of the 512 numbers."""

    def __init__(self, file: Path):
        with np.load(file) as numbers:
            self.middle, self.spread, self.people, self.vary = (numbers[name].astype(np.float32) for name in ("middle", "spread", "people", "vary"))
            self.axes, self.version = numbers["axes"].astype(np.float32) * numbers["axes step"], int(numbers["version"])

    def signature(self, heard: np.ndarray) -> np.ndarray:
        """`heard` is the average of what each layer of the ear hears, one layer after the other."""
        return ((heard - self.middle) / self.spread).clip(-8, 8) @ self.axes - self.people


class Taught:
    """The voices taught on this computer, and what they change in the scores. They stay in a small file, or nowhere if it is None."""

    def __init__(self, memory: Memory, file: Path | None = FILE):
        self._memory, self._file, self._turn = memory, file, threading.Lock()
        self._lessons = self._read()
        self._get_ready()

    def _read(self) -> list[Lesson]:
        if self._file is None or not self._file.exists():
            return []
        try:
            kept = json.loads(self._file.read_text(encoding="utf-8"))
            lessons = [Lesson(**one) for one in kept["lessons"]]
            if kept["version"] == self._memory.version and all(unpack(one.signature) is not None for one in lessons):
                return lessons
        except (ValueError, KeyError, TypeError):
            pass
        # damaged, or made with another ear: set aside, so that the next lesson does not erase it
        self._file.replace(self._file.with_suffix(f".{time.strftime('%Y%m%d-%H%M%S')}.json"))
        return []

    def _change(self, lessons: list[Lesson], save: bool = True) -> None:
        if self._file is not None and save:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            new = self._file.with_suffix(".new")
            new.write_text(json.dumps({"version": self._memory.version, "lessons": [asdict(one) for one in lessons]}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            new.replace(self._file)
        self._lessons = lessons  # once they are safe
        self._get_ready()

    def _get_ready(self) -> None:
        """One direction for each voice, as long as needed for a usual gap between people to be worth one."""
        voices = {}
        for one in self._lessons:
            voices.setdefault((one.name, one.machine), []).append(one)
        ways = np.array([np.mean([unpack(one.signature) for one in each], axis=0) for each in voices.values()], np.float32).reshape(-1, SIZE)
        gaps, kinds = np.sqrt(ways**2 @ self._memory.vary).clip(1e-6), [machine for _, machine in voices]
        starts, slopes = np.array([MACHINE if machine else PERSON for machine in kinds]).reshape(-1, 2).T
        lasting = np.clip([sum(one.seconds for one in each) for each in voices.values()], *LASTS) / LASTS[0]
        starts = starts + LATER * np.log2([kinds.count(machine) for machine in kinds]) + LATER * np.log2(lasting)
        # replaced at once: a window may be judged meanwhile
        self._ready = [name for name, _ in voices], ways / gaps[:, None], starts, slopes

    def correct(self, score: float, signature: np.ndarray, seconds: float) -> tuple[float, str | None]:
        """The score once the voices taught are taken into account, and the name of the one that changed it."""
        names, ways, starts, slopes = self._ready
        if not names:
            return score, None
        moves = slopes * np.maximum(ways @ signature / np.interp(seconds, *SHORT) - starts, 0)
        best = int(np.abs(moves).argmax())
        return (score + float(moves[best]), names[best]) if moves[best] else (score, None)

    def teach(self, name: str, machine: bool, heard: list[str], seconds: float) -> None:
        """`heard` holds the signatures of the windows of one voice, as they were given with its readings."""
        signatures = [unpack(one) for one in heard]
        if not signatures or any(one is None for one in signatures):
            raise ValueError("this lesson cannot be used")
        self.put(None, lesson(name, seconds, np.mean(signatures, axis=0), machine))
        self.save()

    def put(self, old: Lesson | None, new: Lesson | None) -> bool:
        """Adds a lesson, takes one away, or puts one in the place of another. False if the old one was forgotten meanwhile. Nothing is written: see `save`."""
        with self._turn:
            others = [one for one in self._lessons if one is not old]
            if old is not None and len(others) == len(self._lessons):
                return False
            if new is not None and len(others) >= MOST:
                raise ValueError("too many lessons")
            self._change(others if new is None else [*others, new], save=False)
        return True

    def save(self) -> None:
        with self._turn:
            self._change(self._lessons)

    def forget(self, name: str, machine: bool) -> None:
        with self._turn:
            self._change([one for one in self._lessons if (one.name, one.machine) != (name, machine)])

    def voices(self) -> list[dict]:
        """Each voice once, with the number of its lessons and their seconds."""
        found = {}
        for one in self._lessons:
            voice = found.setdefault((one.name, one.machine), {"name": one.name, "machine": one.machine, "seconds": 0.0, "lessons": 0})
            voice["seconds"], voice["lessons"] = round(voice["seconds"] + one.seconds, 1), voice["lessons"] + 1
        return list(found.values())


@dataclass(eq=False)
class Heard:
    """One of the voices that speak during a lesson."""

    total: np.ndarray = field(default_factory=lambda: np.zeros(SIZE, np.float32))  # its signatures, added up
    windows: int = 0
    scores: float = 0.0  # added up too, as they were without any lesson
    times: list[list[float]] = field(default_factory=list)  # [from, to] in seconds, for each time it spoke

    def add(self, signature: np.ndarray, score: float, start: float, end: float) -> None:
        self.total, self.windows, self.scores = self.total + signature, self.windows + 1, self.scores + score
        if self.times and start <= self.times[-1][1]:
            self.times[-1][1] = end
        else:
            self.times.append([start, end])

    @property
    def score(self) -> float:
        return self.scores / self.windows

    @property
    def seconds(self) -> float:
        return sum(end - start for start, end in self.times)


class Learning:
    """A machine learnt while it speaks: every second makes the lesson a little better, and what comes next is judged with it.

    Someone often speaks to the machine, in front of the same microphone. So the voices are told apart as they come, and only
    one is learnt: the one that sounds the least human without the lesson. When this is a mistake, `change` takes another one.

    The first to speak is often the person, who asks something. So a voice that sounds human, with a score above `human`,
    must first last longer than a short question. A machine that sounds as human as that is still learnt during its first answer.
    """

    def __init__(self, taught: Taught, name: str, human: float = 0.0, alike: float = ALIKE, patience: int = PATIENCE, sure: int = SURE):
        self._taught, self._human, self._alike, self._patience, self._sure, self._turn = taught, human, alike, patience, sure, threading.Lock()
        self.voices, self.speaks, self.over = [], None, False  # `speaks` is the last voice heard
        self._best, self._chosen, self._lesson = None, None, None
        self.change(name)

    @property
    def learnt(self) -> Heard | None:
        return self._chosen or self._best

    @property
    def counts(self) -> bool:
        """Whether what comes next is judged with this lesson."""
        return self._lesson is not None

    def hear(self, signature: np.ndarray, score: float, start: float, end: float) -> None:
        """A window of several seconds that holds one voice, which speaks from `start` to `end`, with its score without any lesson."""
        with self._turn:
            if self.over:
                return
            closest = max(self.voices, key=lambda one: alike(one.total, signature), default=None)
            new = closest is None or alike(closest.total, signature) < self._alike
            self.speaks = Heard() if new else closest
            self.speaks.add(signature, score, start, end)
            self.voices += [self.speaks] * new
            # once a lesson counts, a noise or two voices at once must not take its place: a single window can sound like anything
            able = [one for one in self.voices if one is self._best or one.windows >= self._sure] if self.counts else self.voices
            self._best = min(able, key=lambda one: one.score)
            self._teach()

    def change(self, name: str | None = None, voice: int | None = None) -> None:
        """Another name, or another of the `voices`. Also once the lesson is over."""
        with self._turn:
            if name is not None:
                self.name = lesson(name, 0, np.zeros(SIZE)).name
            if voice is not None:
                if not 0 <= voice < len(self.voices):
                    raise ValueError("this voice was not heard")
                self._chosen = self.voices[voice]
            self._teach()
            if self.over:
                self._taught.save()

    def end(self, sure: bool = False) -> None:
        """What was learnt is written on the disk. When the sound was chosen for this, the lesson is `sure`: it counts however short it is."""
        with self._turn:
            if not self.over:
                self.over = True
                if sure:
                    self._chosen = self.learnt
                self._teach()
                self._taught.save()

    def _teach(self) -> None:
        learnt, new = self.learnt, None
        if learnt and (learnt is self._chosen or learnt.score <= self._human or learnt.windows >= self._patience):
            new = lesson(self.name, learnt.seconds, learnt.total / learnt.windows)
        if self._lesson is None and new is None:
            return
        if self._taught.put(self._lesson, new):
            self._lesson = new
        else:  # this voice was forgotten in the page: the lesson starts again
            self.voices, self.speaks, self._best, self._chosen, self._lesson = [], None, None, None, None


def lesson(name: str, seconds: float, signature: np.ndarray, machine: bool = True) -> Lesson:
    if not (name := " ".join(name.split())):
        raise ValueError("a voice needs a name")
    return Lesson(name, machine, round(float(seconds), 1), time.strftime("%Y-%m-%d"), pack(signature))


def alike(one: np.ndarray, other: np.ndarray) -> float:
    """How much two signatures point the same way: 1 is exactly the same way, and two voices that share nothing are at 0."""
    return float(one @ other / max(np.linalg.norm(one) * np.linalg.norm(other), 1e-6))


def pack(signature: np.ndarray) -> str:
    """A signature as text, for the page and for the file: about 1,400 characters."""
    return base64.b64encode(np.asarray(signature, "<f2").tobytes()).decode()


def unpack(text: str) -> np.ndarray | None:
    """The opposite of `pack`, or None if this is not a signature."""
    try:
        found = np.frombuffer(base64.b64decode(text, validate=True), "<f2").astype(np.float32)
    except (ValueError, TypeError):
        return None
    return found if len(found) == SIZE and np.isfinite(found).all() and found.any() else None
