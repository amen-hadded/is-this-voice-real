"""The tone of a voice, changed without any machine that speaks.

A detector must hear the traces of a synthesis, not a way of speaking. To check it, the melody of a recording is bent and
the rest stays: the words, the person, the room. Four tools do it, and none of them makes a voice.

    tape       the recording is played at a speed that changes every 5 ms. The timbre moves a little with the tone
    edited     the whole voice goes higher or lower with the same rhythm, by Rubber Band, which many editing programs use
    pieces     the voice is cut at each of its vibrations, and the pieces are put closer or further apart (PSOLA)
    stretched  higher or lower, then its rhythm is given back as a player does when it slows down without changing the tone (WSOLA)

The training only uses the two first ones. The others are kept to check what was learnt.

A melody is a pitch every 5 ms, in semitones above 100 Hz. A wish tells the pitch wanted at each step, from the number of the
step, the pitch that the voice has there and its middle pitch.
"""

import subprocess
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import scipy.signal as signal

from common import RATE
from fakes import match, pitch

HOP = 80  # samples in a step, 5 ms
SLOWEST, FASTEST = 0.6, 1.65  # limits of the speed of the tape
SIDE = 24  # samples read on each side of a place of the tape
# how often each tool, and each change of tone on the tape, is drawn in the training
TOOLS = {"tape": 0.6, "edited": 0.4}
WAYS = {"flat": 0.2, "lively": 0.2, "borrowed": 0.3, "wandering": 0.1, "moved": 0.2}

Wish = Callable[[int, float, float], float]


class Melody(NamedTuple):
    steps: np.ndarray   # drawn through the moments when the voice does not vibrate
    middle: float
    voiced: np.ndarray  # the steps where it vibrates


def melody(x: np.ndarray) -> Melody | None:
    """None if the voice hardly vibrates, for example when somebody whispers."""
    hertz = pitch(x.astype(np.float64), HOP)
    level = np.sqrt(np.convolve(x**2, np.ones(400) / 400, "same"))[::HOP][: len(hertz)]
    hertz = hertz[: len(level)]
    voiced, steps = (hertz > 0) & (level > 0.03 * level.max()), 12 * np.log2(np.maximum(hertz, 1) / 100)
    if voiced.sum() < 30:
        return None
    voiced &= np.abs(steps - np.median(steps[voiced])) < 10
    voiced &= signal.medfilt(voiced.astype(float), 7) > 0.5  # shorter than 20 ms, it is a mistake
    if voiced.sum() < 30:
        return None
    steps = np.interp(np.arange(len(steps)), np.flatnonzero(voiced), steps[voiced])
    steps = smooth(steps, 9)
    return Melody(steps, float(np.median(steps[voiced])), voiced)


def smooth(x: np.ndarray, size: int) -> np.ndarray:
    window = np.hanning(size)
    return np.convolve(np.pad(x, size // 2, "edge"), window / window.sum(), "valid")


def play(x: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """The recording played at a speed given for each step of the answer. It ends with the recording."""
    speed = np.interp(np.arange(len(speed) * HOP) / HOP, np.arange(len(speed)), speed)
    place = np.concatenate([[0], np.cumsum(speed)[:-1]])
    speed, place = speed[place < len(x) - 1], place[place < len(x) - 1]
    first, cut = np.floor(place).astype(int), 0.97 * np.minimum(1, 1 / speed)  # played faster, the highest sounds would fold back
    out, long = np.zeros(len(place)), np.pad(x.astype(np.float64), SIDE + 1)
    for k in range(1 - SIDE, SIDE + 1):
        far = place - first - k
        out += long[first + k + SIDE + 1] * cut * np.sinc(cut * far) * np.cos(np.pi * far / (2 * SIDE + 1)) ** 2
    return out.astype(np.float32)


def tape(x: np.ndarray, wish: Wish) -> np.ndarray:
    found = melody(x)
    if found is None:
        return x.astype(np.float32)
    place, speed = 0.0, []
    while place < len(x):
        here = float(np.interp(place / HOP, np.arange(len(found.steps)), found.steps))
        speed.append(float(np.clip(2 ** ((wish(len(speed), here, found.middle) - here) / 12), SLOWEST, FASTEST)))
        place += speed[-1] * HOP
    return play(x, smooth(np.array(speed), 7))


def pieces(x: np.ndarray, wish: Wish) -> np.ndarray:
    """As long as the recording: a voice that goes up needs more pieces, so some of them serve twice."""
    found = melody(x)
    if found is None:
        return x.astype(np.float32)
    count, long = len(x), np.pad(x.astype(np.float64), 2000)
    low = signal.sosfiltfilt(signal.butter(2, 900, fs=RATE, output="sos"), x.astype(np.float64))
    low = low if np.percentile(low, 99.5) > -np.percentile(low, 0.5) else -low

    def step(place: float) -> tuple[int, float, bool]:
        k = min(int(place) // HOP, len(found.steps) - 1)
        return k, float(np.interp(place / HOP, np.arange(len(found.steps)), found.steps)), bool(found.voiced[k])

    marks, place = [], 0
    while place < count:  # one mark on the highest point of each vibration, and one every 5 ms elsewhere
        _, note, voiced = step(place)
        period = int(RATE / (100 * 2 ** (note / 12))) if voiced else HOP
        if voiced:
            start, end = max(0, place - period // 4) if marks else place, min(count, place + period // 4 + 1)
            place = start + int(np.argmax(low[start:end]))
            if marks and place <= marks[-1] + period // 3:
                place = marks[-1] + period
        if place < count:
            marks.append(place)
        place += period
    marks = np.array(marks)
    periods = np.maximum(np.diff(marks, append=min(count, marks[-1] + HOP)), 20)
    out, weight, place = np.zeros(count + 2000), np.zeros(count + 2000), float(marks[0])
    while place < count:
        k, note, voiced = step(place)
        i = int(np.argmin(np.abs(marks - place)))
        period, window = periods[i], np.hanning(2 * periods[i] + 1)
        start = round(place) - period
        skipped = max(0, -start)
        out[start + skipped : start + len(window)] += (long[marks[i] - period + 2000 : marks[i] + period + 2001] * window)[skipped:]
        weight[start + skipped : start + len(window)] += window[skipped:]
        place += RATE / (100 * 2 ** (np.clip(wish(k, note, found.middle), note - 9, note + 9) / 12)) if voiced else period
    return match((out[:count] / np.maximum(weight[:count], 0.3)).astype(np.float32), x)


def spread(times: float) -> Wish:
    """The same melody, wider or narrower around its middle. 0 is a flat tone, 1 changes nothing."""
    return lambda step, here, middle: middle + times * (here - middle)


def borrowed(other: np.ndarray) -> Wish:
    """The melody of another recording, brought to the height of this voice."""
    found = melody(other)
    if found is None:
        return spread(1)
    return lambda step, here, middle: middle + float(np.clip(found.steps[step % len(found.steps)] - found.middle, -8, 8))


def moved(semitones: float) -> Wish:
    """The whole voice higher or lower. On a tape it is also faster or slower."""
    return lambda step, here, middle: here + semitones


def wandering(rng: np.random.Generator, count: int = 4000) -> Wish:
    """The tone goes up and down slowly, without any reason."""
    size = int(rng.integers(60, 240))
    walk = np.convolve(rng.standard_normal(count + 2 * size), np.hanning(size), "same")[size : size + count]
    walk = np.clip(walk / walk.std() * rng.uniform(0.5, 2), -6, 6)
    return lambda step, here, middle: here + walk[step % count]


def through_ffmpeg(x: np.ndarray, change: str) -> np.ndarray:
    raw = ["-f", "s16le", "-ar", str(RATE), "-ac", "1"]
    sound = np.round(np.pad(x, (0, RATE // 10)) * 32767).astype(np.int16)
    done = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", *raw, "-i", "pipe:0", "-af", change, *raw, "pipe:1"], input=sound.tobytes(), capture_output=True, check=True)
    return match(np.frombuffer(done.stdout, np.int16).astype(np.float32) / 32768, x)


def edited(x: np.ndarray, semitones: float, more: str = "") -> np.ndarray:
    """With ":formant=preserved", the timbre does not move with the tone."""
    return through_ffmpeg(x, f"rubberband=pitch={2 ** (semitones / 12):.6f}{more}")


def stretched(x: np.ndarray, semitones: float) -> np.ndarray:
    ratio = 2 ** (semitones / 12)
    return through_ffmpeg(x, f"asetrate={round(RATE * ratio)},aresample={RATE},atempo={1 / ratio:.6f}")


def bent(x: np.ndarray, other: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """A change of tone drawn at random, for the training, and its name."""
    if rng.random() < TOOLS["edited"]:
        return edited(x, float(rng.choice([-1, 1]) * rng.uniform(1, 5)), ":formant=preserved" * (rng.random() < 0.3)), "edited"
    way = str(rng.choice(list(WAYS), p=list(WAYS.values())))
    wish = {
        "flat": lambda: spread(rng.uniform(0, 0.4)), "lively": lambda: spread(rng.uniform(1.4, 2.4)), "borrowed": lambda: borrowed(other),
        "wandering": lambda: wandering(rng), "moved": lambda: moved(float(rng.choice([-1, 1]) * rng.uniform(1, 4))),
    }[way]()
    return tape(x, wish), f"tape, {way}"
