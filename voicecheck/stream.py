"""The engine: sound goes in as it arrives, readings come out once or twice per second.

The microphone, computer sound and files all go through the same code, so a recording gives
the same readings whether it is analysed at once or played live.

Every second, the last four seconds are scored, and the recent scores are averaged. A voice that has just
begun does not wait for them: it is also judged alone, on the one, two or three seconds it has lasted.
The less sound there is, the clearer the signs must be to give an answer.

Signs that are too weak for an answer may still point to one side. The readings then say which one: `leans`.

A detector with a memory also tells voices apart. When someone else begins to speak, the answer about the voice before is
forgotten at once, instead of lasting until the new voice gives clear signs.

A voice taught by the person who uses the application moves the score of the windows that resemble it: see lessons.py. It
can be learnt while it speaks: each window is judged with what was learnt before it, then learnt too.
"""
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .audio import RATE, LiveResampler
from .lessons import alike, pack
from .vad import BLOCK, SpeechDetector

HOP_BLOCKS = 31          # whole windows follow each other every 31 blocks of 32 ms, about 1 s
EARLY_BLOCKS = (34, 50, 65, 81, 96, 112)  # a voice that begins is also scored after about 1, 1.5, 2, 2.5, 3 and 3.5 s
PAUSE_BLOCKS = 31        # after this long without speech, the next words may be someone else's
LEAD_BLOCKS = 3          # a short window begins a little before the first block of speech
WHOLE = 4.0              # seconds: a shorter window holds the beginning of a voice, and nothing else
SPEECH = 0.5             # a block counts as speech above this probability
MIN_SPEECH_SHARE = 0.5   # a window with less speech than this is not scored
MEMORY = 6.0             # seconds: older scores no longer count in the average
MIN_SCORES = 3           # whole windows that make an average, about 6 s of speech
SILENCE = 4.0            # seconds after the last score: the answer is forgotten
MIN_PASSAGE = 3          # synthetic readings in a row that make a synthetic passage
OTHER = ((1.0, 1.5, 2.0), (0.1, 0.15, 0.2))  # seconds of a voice that begins, and how much it is at least like the one before: below, it is someone else


@dataclass
class Window:
    """Sound ready to be scored: the last four seconds, or all that a new voice has said."""
    time: float            # end of the window, in seconds since the start
    speech: float          # share of it that is speech, from 0 to 1
    audio: np.ndarray
    length: float = WHOLE  # in seconds
    turn: int | None = None  # which run of speech it holds, counted from 1: a pause ends one. None if it holds the end of another one too
    spoken: tuple[float, float] | None = None  # when its first word begins and its last one ends, in seconds since the start


@dataclass
class Reading:
    time: float
    speech: float
    score: float | None    # this window alone: above 0 leans real, below 0 leans synthetic
    average: float | None  # the last seconds together; with little sound, the last score pulled towards the middle
    verdict: str           # "waiting", "real", "unsure" or "synthetic"
    length: float = WHOLE  # seconds of sound in the window
    confirmed: bool = True  # the answer comes from several whole windows, not from the first signs
    leans: str | None = None  # without an answer, the side that is probably right: "real", "synthetic" or None
    like: str | None = None   # the voice taught that this window resembles
    heard: str | None = None  # its signature, to teach this voice: see lessons.py
    lesson: dict | None = None  # what the lesson in progress has learnt, this window included: see `progress`


class Listener:
    """Turns incoming sound into windows. Cheap enough to run where the sound is received.

    With `early`, a voice that begins, or that starts again after a pause, also gives short windows from its first second.
    """

    def __init__(self, window_samples: int, input_rate: int = RATE, speech_session=None, early: bool = False):
        self._resampler = LiveResampler(input_rate)
        self._speech_probability = SpeechDetector(speech_session)
        self._recent = np.zeros(window_samples, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)
        self._speech = deque(maxlen=window_samples // BLOCK)
        self._blocks = 0
        self._whole = -(-window_samples // BLOCK)  # number of blocks that fill a window
        self._early = EARLY_BLOCKS if early else ()
        self._began, self._spoke = 0, -PAUSE_BLOCKS  # number of blocks before the voice that speaks, and at its last word
        self._turn, self._before = 0, -PAUSE_BLOCKS  # runs of speech so far, and number of blocks at the last word before this one

    @property
    def seconds(self) -> float:
        return self._blocks * BLOCK / RATE

    def push(self, sound: np.ndarray, last: bool = False) -> tuple[list[float], list[Window]]:
        """Returns the speech probability of each finished block, and the windows now due."""
        self._pending = np.concatenate([self._pending, self._resampler.push(sound, last)])
        probabilities, windows = [], []
        while len(self._pending) >= BLOCK:
            block, self._pending = self._pending[:BLOCK], self._pending[BLOCK:]
            probabilities.append(self._speech_probability(block))
            self._speech.append(probabilities[-1] >= SPEECH)
            self._recent = np.concatenate([self._recent[BLOCK:], block])
            if self._speech[-1]:
                if self._blocks - self._spoke >= PAUSE_BLOCKS:
                    self._began, self._before, self._turn = max(0, self._blocks - LEAD_BLOCKS), self._spoke, self._turn + 1
                self._spoke = self._blocks + 1
            self._blocks += 1
            if self._blocks - self._began in self._early:
                windows.append(self._window((self._blocks - self._began) * BLOCK))
            elif self._blocks >= self._whole and (self._blocks - self._whole) % HOP_BLOCKS == 0:
                windows.append(self._window(len(self._recent)))
        return probabilities, windows

    def _window(self, samples: int) -> Window:
        speech = list(self._speech)[-(samples // BLOCK):]
        turn = self._turn if self._blocks - samples / BLOCK >= self._before else None
        words = [self._blocks - len(speech) + place for place, one in enumerate(speech) if one]
        spoken = (words[0] * BLOCK / RATE, (words[-1] + 1) * BLOCK / RATE) if words else None
        return Window(self.seconds, sum(speech) / len(speech), self._recent[-samples:], samples / RATE, turn, spoken)


class Judge:
    """Scores windows and turns the recent ones into a verdict. `taught` holds the voices taught on this computer, and
    `learning` the one that is being learnt, if there is one: it can change at any time."""

    def __init__(self, detector, taught=None, learning=None):
        self._detector, self._taught, self.learning = detector, taught, learning
        self._recent = deque()  # (time, score, signature) of the whole windows that count in the average
        self._since = 0.0  # when the voice that speaks began: a window that starts before holds someone else too
        self._forget()

    def _forget(self) -> None:
        self._recent.clear()
        self._last, self._average, self._answer, self._confirmed, self._voice = None, None, "waiting", False, None

    def __call__(self, window: Window) -> Reading:
        score = like = signature = None
        while self._recent and self._recent[0][0] <= window.time - MEMORY:
            self._recent.popleft()
        lesson = self.learning if self.learning and not self.learning.over else None
        learns = lesson if window.length >= WHOLE and window.turn is not None else None
        counts = window.time - window.length >= self._since - BLOCK / RATE
        if window.speech >= MIN_SPEECH_SHARE and (counts or learns):
            score, like, signature = self._listen(window, learns)
            if counts:
                self._weigh(window, score, signature)
        elif self._last is not None and window.time >= self._last + SILENCE:
            self._forget()
        leans = leaning(self._average, self._detector) if self._answer in ("waiting", "unsure") else None
        return Reading(window.time, window.speech, score, self._average, self._answer, window.length, self._confirmed, leans, like,
                       None if signature is None else pack(signature), progress(lesson, self._detector) if lesson else None)

    def _listen(self, window: Window, learning=None) -> tuple[float, str | None, np.ndarray | None]:
        """The score of a window with what was taught before it, the voice taught that it resembles, and its signature if the detector has a memory."""
        if getattr(self._detector, "memory", None) is None:
            return self._detector(window.audio), None, None
        score, signature = self._detector.listen(window.audio)
        corrected, like = (score, None) if self._taught is None else self._taught.correct(score, signature, window.length)
        if learning:
            learning.hear(signature, score, *(window.spoken or (window.time - window.length, window.time)))
        return corrected, like, signature

    def _weigh(self, window: Window, score: float, signature: np.ndarray | None) -> None:
        if window.length < WHOLE and signature is not None and self._voice is not None and alike(signature, self._voice) < np.interp(window.length, *OTHER):
            self._forget()  # the answer was about someone else
            self._since = window.time - window.length
        self._last = window.time
        worth = alone(score, window.length, self._detector)
        says = verdict(worth, self._detector)
        # someone else speaks: a voice that begins clearly says something new, or four seconds clearly say the opposite
        if says not in ("unsure", self._answer) and self._answer in (("real", "synthetic") if window.length >= WHOLE else ("real", "synthetic", "unsure")):
            self._recent.clear()
            if window.length < WHOLE:
                self._since = window.time - window.length
        if window.length >= WHOLE:
            self._recent.append((window.time, score, signature))
        if signature is not None:
            self._voice = np.mean([one for *_, one in self._recent if one is not None] or [signature], axis=0)
        if len(self._recent) >= MIN_SCORES:
            self._average = float(np.mean([s for _, s, _ in self._recent]))
            self._answer, self._confirmed = verdict(self._average, self._detector), True
        else:
            self._average = worth
            if says != "unsure":
                self._answer, self._confirmed = says, False


def alone(score: float, seconds: float, detector) -> float:
    """What a window is worth alone. It must be clearer than an average, and more so if it is short: its score is
    pulled towards the middle of "not sure", so that the same limits serve for all."""
    middle = (detector.real_above + detector.synthetic_below) / 2
    if not detector.early:
        return middle
    lengths, *limits = zip(*detector.early)
    own, usual = [np.interp(seconds, lengths, one) for one in limits], [detector.real_above, detector.synthetic_below]
    own, usual = (sorted(own), sorted((*usual, *detector.maybe))) if detector.maybe else (sorted((*own, middle)), sorted((*usual, middle)))
    if own[0] < score < own[-1]:
        return float(np.interp(score, own, usual))
    side = -1 if score > middle else 0
    return float(middle + (score - middle) * (usual[side] - middle) / (own[side] - middle))


def progress(learning, detector) -> dict:
    """A lesson, for the page: whether it already counts, and each voice heard since it began, with the answer it gets without the lesson."""
    voices, learnt = list(learning.voices), learning.learnt

    def described(place: int, voice) -> dict:
        average = voice.score if voice.windows >= MIN_SCORES else alone(voice.score, WHOLE, detector)
        answer = verdict(average, detector)
        return {"place": place, "learnt": voice is learnt, "speaks": voice is learning.speaks, "since": round(voice.times[0][0], 1), "seconds": round(voice.seconds, 1),
                "verdict": answer, "leans": leaning(average, detector) if answer == "unsure" else None}

    return {"name": learning.name, "counts": learning.counts, "voices": [described(place, voice) for place, voice in enumerate(voices) if voice is learnt or voice.windows >= MIN_SCORES]}


def verdict(average: float | None, detector) -> str:
    if average is None:
        return "waiting"
    if average >= detector.real_above:
        return "real"
    if average <= detector.synthetic_below:
        return "synthetic"
    return "unsure"


def leaning(average: float | None, detector) -> str | None:
    """The side that is probably right, though the signs are too weak for an answer."""
    if average is None or not detector.maybe:
        return None
    real, synthetic = detector.maybe
    return "real" if average > real else "synthetic" if average < synthetic else None


def read_recording(audio: np.ndarray, detector, speech_session=None, taught=None, learning=None) -> Iterator[tuple[list[float], list[Reading]]]:
    """Goes through a whole 16 kHz recording, one second at a time, as fast as the computer allows."""
    duration = len(audio) / RATE
    full = -(-detector.samples // BLOCK) * BLOCK
    short = len(audio) < full
    if short:
        # the model was trained on short clips repeated until they fill its window
        audio = np.tile(audio, -(-full // len(audio)))[:full]
    listener = Listener(detector.samples, RATE, speech_session, early=bool(detector.early) and not short)
    judge = Judge(detector, taught, learning)
    for start in range(0, len(audio), RATE):
        probabilities, windows = listener.push(audio[start:start + RATE], last=start + RATE >= len(audio))
        readings = [judge(window) for window in windows]
        for reading in readings:
            reading.time = min(reading.time, duration)
        yield probabilities, readings


def summary(readings: list[Reading], detector) -> dict:
    """One answer for a whole recording. An average alone would hide a fake passage in a real recording."""
    scored = [reading for reading in readings if reading.score is not None]
    whole = [reading for reading in scored if reading.length >= WHOLE]
    # with words too far apart to fill a window, the short ones answer, for what each is worth alone
    scores = [reading.score for reading in whole] or [reading.average for reading in scored]
    average = float(np.mean(scores)) if scores else None
    answer = verdict(average, detector)
    passage = first_synthetic_passage(whole)
    if answer != "synthetic" and passage is not None:
        answer = "partly"
    like = Counter(reading.like for reading in scored if reading.like).most_common(1)
    return {"scored": len(scores), "average": average, "verdict": answer, "passage": passage,
            "leans": leaning(average, detector) if answer == "unsure" else None, "like": like[0][0] if like else None}


def first_synthetic_passage(readings: list[Reading]) -> float | None:
    """Time of the first run of synthetic readings, in seconds."""
    run = 0
    for index, reading in enumerate(readings):
        run = run + 1 if reading.verdict == "synthetic" else 0
        if run == MIN_PASSAGE:
            return readings[index - run + 1].time
    return None
