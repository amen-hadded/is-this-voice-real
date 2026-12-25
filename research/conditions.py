"""What happens to a voice between the mouth and the detector: noise, rooms, music, codecs.

TESTS lists the conditions of the result tables. `anything` draws the random conditions used in
training. Opus and the loudspeaker are never used in training: they show what happens in a
situation the detector was not prepared for.
"""

import io
import subprocess

import numpy as np
import scipy.interpolate as interpolate
import scipy.ndimage as ndimage
import scipy.signal as signal
import soundfile
import soxr

from common import DATA, RATE

UNSEEN = ("opus", "loudspeaker")


def fit(y: np.ndarray, length: int) -> np.ndarray:
    return np.pad(y, (0, max(0, length - len(y))))[:length].astype(np.float32)


def add(x: np.ndarray, other: np.ndarray, snr: float) -> np.ndarray:
    gain = np.sqrt((x**2).mean() / max((other**2).mean(), 1e-12) / 10 ** (snr / 10))
    return (x + gain * other).astype(np.float32)


def noise(x: np.ndarray, snr: float, rng: np.random.Generator, slope: float = 0.0) -> np.ndarray:
    """slope 0 is white noise, 1 pink, 2 brown."""
    spectrum = np.fft.rfft(rng.standard_normal(len(x)))
    if slope:
        spectrum[1:] /= np.arange(1, len(spectrum)) ** (slope / 2)
        spectrum[0] = 0
    return add(x, np.fft.irfft(spectrum, len(x)), snr)


class Bank:
    """Backgrounds mixed under the voices. `train` and `test` share no piece of sound."""

    def __init__(self, name: str, part: str):
        sounds = np.load(DATA / f"{name}.npy", mmap_mode="r")
        cut = len(sounds) * 3 // 4
        self.sounds = sounds[:cut] if part == "train" else sounds[cut:]

    def draw(self, length: int, rng: np.random.Generator) -> np.ndarray:
        sound = self.sounds[rng.integers(len(self.sounds))]
        if len(sound) < length:
            sound = np.resize(sound, length)  # under a longer voice, the same piece starts again
        start = rng.integers(len(sound) - length + 1)
        return sound[start : start + length].astype(np.float32) / 32768


def crowd(x: np.ndarray, snr: float, rng: np.random.Generator, voices: Bank, size: int = 5) -> np.ndarray:
    return add(x, sum(voices.draw(len(x), rng) for _ in range(size)), snr)


def echo(x: np.ndarray, seconds: float, rng: np.random.Generator, direct: float = 1.0) -> np.ndarray:
    """A room that takes `seconds` to fall silent (T60)."""
    time = np.arange(int(RATE * seconds)) / RATE
    room = rng.standard_normal(len(time)) * 10 ** (-3 * time / seconds)
    room[: int(0.004 * RATE)] = 0
    room *= 0.7 / np.sqrt((room**2).sum())
    room[0] = direct
    y = signal.fftconvolve(x, room)[: len(x)]
    return (y * np.sqrt((x**2).mean() / max((y**2).mean(), 1e-12))).astype(np.float32)


def codec(x: np.ndarray, kind: str, level: float, rate: int = RATE) -> np.ndarray:
    """MP3 or Opus and back. level 0 is the best quality, 1 the smallest file."""
    peak = max(np.abs(x).max(), 1e-6)
    y = soxr.resample(x, RATE, rate) if rate != RATE else x
    file = io.BytesIO()
    form, sub = ("MP3", "MPEG_LAYER_III") if kind == "mp3" else ("OGG", "OPUS")
    soundfile.write(file, y * 0.9 / peak, rate, format=form, subtype=sub, compression_level=level)
    file.seek(0)
    y = soundfile.read(file, dtype="float32")[0] * peak / 0.9
    y = soxr.resample(y, rate, RATE) if rate != RATE else y
    if kind == "mp3" and len(y) > len(x):  # encoder delay
        lag = int(np.argmax(signal.correlate(y[: len(x)], x, "full", "fft")[len(x) - 1 : len(x) + 2400]))
        y = y[lag:]
    return fit(y, len(x))


def telephone(x: np.ndarray) -> np.ndarray:
    """300 to 3400 Hz, 8 kHz, 8 bits on a logarithmic scale (G.711)."""
    y = signal.sosfiltfilt(signal.butter(4, [300, 3400], "band", fs=RATE, output="sos"), x)
    y = soxr.resample(y.astype(np.float32), RATE, 8000)
    peak = max(np.abs(y).max(), 1e-6)
    y = np.sign(y) * np.log1p(255 * np.abs(y) / peak) / np.log(256)
    y = np.round(y * 127) / 127
    y = np.sign(y) * (np.power(256, np.abs(y)) - 1) / 255 * peak
    return fit(soxr.resample(y.astype(np.float32), 8000, RATE), len(x))


def loudspeaker(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Played by a small loudspeaker and picked up by a microphone in the same room."""
    y = signal.sosfilt(signal.butter(2, [220, 6500], "band", fs=RATE, output="sos"), x)
    for centre in (900, 2600):  # resonances of a small box
        top, bottom = signal.iirpeak(centre, 2.0, fs=RATE)
        y = y + 0.6 * signal.lfilter(top, bottom, y)
    y = np.tanh(2.0 * y / max(np.abs(y).max(), 1e-6))
    return noise(echo(y.astype(np.float32), 0.35, rng, direct=1.2), 25, rng, slope=1)


def speed(x: np.ndarray, ratio: float, fft: int = 1024) -> np.ndarray:
    """Faster at the same pitch, as video players and short-video applications do (phase vocoder)."""
    hop = fft // 4
    long = np.resize(x, int(len(x) * ratio) + fft)
    spectrum = signal.stft(long, nperseg=fft, noverlap=fft - hop)[2]
    place = np.arange(0, spectrum.shape[1] - 1, ratio)
    base = place.astype(int)
    part = place - base
    size = (1 - part) * np.abs(spectrum[:, base]) + part * np.abs(spectrum[:, base + 1])
    turn = 2 * np.pi * hop * np.arange(fft // 2 + 1)[:, None] / fft
    change = np.angle(spectrum[:, base + 1]) - np.angle(spectrum[:, base]) - turn
    change = turn + (change + np.pi) % (2 * np.pi) - np.pi
    angle = np.cumsum(np.concatenate([np.angle(spectrum[:, :1]), change[:, :-1]], axis=1), axis=1)
    return fit(signal.istft(size * np.exp(1j * angle), nperseg=fft, noverlap=fft - hop)[1], len(x))


def suppress(x: np.ndarray, strength: float, floor: float, fft: int, smooth) -> np.ndarray:
    """Steady noise removed: it is measured in the calmest tenth of the sound and subtracted everywhere."""
    spectrum = signal.stft(x, nperseg=fft, noverlap=fft * 3 // 4)[2]
    power = np.abs(spectrum) ** 2
    level = power.mean(0)
    steady = power[:, level <= np.percentile(level, 10)].mean(1, keepdims=True)
    gain = smooth(np.clip(1 - strength * steady / np.maximum(power, 1e-14), 0, 1))
    return fit(signal.istft(spectrum * np.maximum(gain, 10 ** (floor / 20)), nperseg=fft, noverlap=fft * 3 // 4)[1], len(x))


def gate(x: np.ndarray, threshold: float, floor: float) -> np.ndarray:
    """The sound is turned down by `floor` decibels while nobody speaks."""
    level = np.sqrt(np.maximum(ndimage.uniform_filter1d(x.astype(np.float64) ** 2, 320), 0))
    is_open = level > np.percentile(level, 90) * 10 ** (threshold / 20)
    is_open = ndimage.uniform_filter1d(ndimage.maximum_filter1d(is_open.astype(np.float64), 1600), 160)
    low = 10 ** (floor / 20)
    return (x * (low + (1 - low) * is_open)).astype(np.float32)


def microphone(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Another microphone: broad bumps and dips in the frequencies, and often a volume evened out as telephones do."""
    places = np.log2([60, 120, 250, 500, 1000, 2000, 4000, 8000])
    bumps = interpolate.PchipInterpolator(places, rng.normal(0, rng.uniform(1, 6), len(places)))  # decibels
    hertz = np.log2(np.clip(np.fft.rfftfreq(len(x), 1 / RATE), 60, 8000))
    y = np.fft.irfft(np.fft.rfft(x) * 10 ** (bumps(hertz) / 20), len(x))
    if rng.random() < 0.5:
        level = np.sqrt(np.maximum(ndimage.uniform_filter1d(y**2, int(rng.uniform(0.01, 0.15) * RATE)), 0))
        y = y / np.maximum(level, 0.1 * level.max() + 1e-9) ** rng.uniform(0.2, 0.8)
    return (y * np.sqrt((x**2).mean() / max((y**2).mean(), 1e-12))).astype(np.float32)


def pushed(x: np.ndarray, ratio: float, release: float) -> np.ndarray:
    """The volume evened out, as telephones and video editors do: weak passages come up. 1 changes nothing, 0 leaves no difference."""
    level = np.sqrt(np.maximum(ndimage.uniform_filter1d(x.astype(np.float64) ** 2, int(release * RATE)), 0))
    return (x / np.maximum(level, 0.03 * level.max() + 1e-9) ** (1 - ratio)).astype(np.float32)


def small_box(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The loudspeaker of a telephone or a small speaker: no bass, two to four resonances, and distortion when it is loud."""
    y = signal.sosfilt(signal.butter(int(rng.integers(1, 4)), rng.uniform(150, 900), "high", fs=RATE, output="sos"), x)
    y = signal.sosfilt(signal.butter(int(rng.integers(1, 4)), rng.uniform(4000, 7800), "low", fs=RATE, output="sos"), y)
    for _ in range(int(rng.integers(2, 5))):
        top, bottom = signal.iirpeak(np.exp(rng.uniform(np.log(400), np.log(6000))), rng.uniform(1, 4), fs=RATE)
        y = y + rng.uniform(-0.5, 1.2) * signal.lfilter(top, bottom, y)
    push = rng.uniform(0.3, 3)
    return np.tanh(push * y / max(np.abs(y).max(), 1e-6)).astype(np.float32)


def played(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A voice that comes out of a loudspeaker or a telephone, and that a microphone picks up in the same room.

    The devices and the room are new each time. This is not what the condition "loudspeaker" of the tests does.
    """
    y = pushed(x, rng.uniform(0.4, 1), rng.uniform(0.02, 0.2)) if rng.random() < 0.6 else x
    y = microphone(echo(small_box(y, rng), rng.uniform(0.15, 0.8), rng, direct=rng.uniform(0.5, 3)), rng)
    y = noise(y, rng.uniform(8, 40), rng, slope=rng.uniform(0.5, 2))
    if rng.random() < 0.2:  # what some computers do to the sound of their microphone
        y = suppress(y, rng.uniform(0.8, 2.5), rng.uniform(-35, -10), int(rng.choice([320, 640, 1024])), lambda gain: ndimage.uniform_filter(gain, 3))
    # often far from the microphone: the sound is weak, and rounded to 16 bits
    return np.round(y / max(np.abs(y).max(), 1e-6) * np.exp(rng.uniform(np.log(0.01), np.log(0.95))) * 32767).astype(np.float32) / 32768


def conversation(turns: list[tuple[np.ndarray, bool]], pauses: list[float], rng: np.random.Generator) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Voices that speak in turn in front of the same microphone, in the same room: those of a machine come out of a telephone.

    A turn is a sound and whether it comes out of the telephone. The answer is the whole sound, and when each turn begins and ends.
    """
    box, room, seconds, near, far = rng.integers(2**32), rng.integers(2**32), rng.uniform(0.15, 0.8), rng.uniform(0.8, 3), rng.uniform(0.5, 3)
    even, ratio, release = rng.random() < 0.6, rng.uniform(0.4, 1), rng.uniform(0.02, 0.2)
    level, parts, places, now = 10 ** (rng.uniform(-10, 4) / 20), [], [], 0  # how loud the telephone is, next to the person
    for (x, machine), pause in zip(turns, pauses, strict=True):
        if machine:
            x = small_box(pushed(x, ratio, release) if even else x, np.random.default_rng(box))
        x = echo(np.pad(x, (0, round(0.3 * RATE))), seconds, np.random.default_rng(room), direct=far if machine else near)
        x = x / max(np.sqrt((x**2).mean()), 1e-6) * (level if machine else 1)
        places.append(((now + round(pause * RATE)) / RATE, (now + round(pause * RATE) + len(x)) / RATE))
        parts += [np.zeros(round(pause * RATE), np.float32), x]
        now += len(parts[-2]) + len(x)
    parts.append(np.zeros(-now % 2**14, np.float32))  # a round length is transformed faster, with less memory
    y = noise(microphone(np.concatenate(parts).astype(np.float32), rng), rng.uniform(12, 40), rng, slope=rng.uniform(0.5, 2))
    if rng.random() < 0.2:
        y = suppress(y, rng.uniform(0.8, 2.5), rng.uniform(-35, -10), int(rng.choice([320, 640, 1024])), lambda gain: ndimage.uniform_filter(gain, 3))
    return np.round(y / max(np.abs(y).max(), 1e-6) * np.exp(rng.uniform(np.log(0.05), np.log(0.95))) * 32767).astype(np.float32) / 32768, places


def edited(x: np.ndarray, rng: np.random.Generator, bank: dict) -> np.ndarray:
    """In a short video: music, voices or noises under the voice, then the volume evened out. The codec comes after, see VIDEOS."""
    kind, snr = rng.random(), rng.uniform(2, 25)
    if kind < 0.6:
        x = add(x, bank["music"].draw(len(x), rng), snr)
    elif kind < 0.75:
        x = crowd(x, snr, rng, bank["voices"], int(rng.integers(1, 7)))
    elif kind < 0.9:
        x = noise(x, snr, rng, slope=rng.uniform(0, 2))
    y = pushed(x, rng.uniform(0.5, 1), rng.uniform(0.02, 0.2))
    return np.tanh(rng.uniform(0.5, 2) * y / max(np.abs(y).max(), 1e-6)).astype(np.float32)


def cleaned(x: np.ndarray) -> np.ndarray:
    """A voice after a call application has removed its background noise. See cleaned.py."""
    return gate(suppress(x, 1.5, -30, 512, lambda gain: ndimage.median_filter(gain, (3, 5))), -32, -60)


# what calls, wireless headphones, videos and voice messages do to a voice: codec, file, sampling rates, kbit/s
CALLS = {
    "aac": ("adts", (16000, 24000, 32000, 44100), (16, 64)),
    "libvorbis": ("ogg", (16000, 24000, 32000, 44100), (24, 72)),
    "wmav2": ("asf", (16000, 22050, 32000), (24.1, 48)),
    "mp2": ("mp2", (16000, 24000), (32, 40, 48, 56, 64)),
    "g722": ("g722", (16000,), (64, 64)),
    "sbc": ("sbc", (16000, 32000), (60, 160)),
    "libopencore_amrnb": ("amr", (8000,), (4.75, 5.15, 5.9, 6.7, 7.4, 7.95, 10.2, 12.2)),
    "g726": ("wav", (8000,), (16, 24, 32, 40)),
    "g723_1": ("wav", (8000,), (6.3, 6.3)),
}
# what video sites do to a sound. Opus is one of them, and stays out of the training
VIDEOS = {
    "aac": ("adts", (32000, 44100, 48000), (48, 160)),
    "libmp3lame": ("mp3", (32000, 44100), (56, 64, 80, 96, 128)),
    "libvorbis": ("ogg", (32000, 44100), (56, 128)),
}


def call(sounds: np.ndarray, name: str, rng: np.random.Generator, known: dict = CALLS) -> np.ndarray:
    """Windows of 16-bit sound through one of CALLS or VIDEOS and back, end to end in a single file: much faster than one by one."""
    form, speeds, sizes = known[name]
    speed, size = int(rng.choice(speeds)), rng.choice(sizes) if len(sizes) > 2 or sizes[0] == sizes[1] else rng.uniform(*sizes)
    if name == "aac":  # at most 6 bits for each measure of the sound
        size = min(size, speed * 5 / 1000)
    if name == "libvorbis":  # and at least one
        size = max(size, speed * 1.2 / 1000)
    x = np.concatenate([np.zeros(RATE, np.int16), sounds.ravel(), np.zeros(RATE, np.int16)])
    quiet = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    raw = ["-f", "s16le", "-ar", str(RATE), "-ac", "1"]
    small = subprocess.run([*quiet, *raw, "-i", "pipe:0", "-ar", str(speed), "-c:a", name, "-b:a", f"{size * 1000:.0f}", "-f", form, "pipe:1"], input=x.tobytes(), capture_output=True, check=True)
    said = ["-f", form] if form in ("g722", "sbc") else []
    back = subprocess.run([*quiet, *said, "-i", "pipe:0", *raw, "pipe:1"], input=small.stdout, capture_output=True, check=True)
    y = np.frombuffer(back.stdout, np.int16)
    # codecs move the sound by a few milliseconds: find how many on the first windows
    part, most = min(len(x), 8 * RATE), 4800
    y = np.pad(y, (most, len(x)))
    both = signal.correlate(y[: part + 2 * most].astype(np.float32), x[:part].astype(np.float32), "valid", "fft")
    y = y[int(np.argmax(both)) :][RATE : len(x) - RATE]
    return y.reshape(sounds.shape).astype(np.int16)


TESTS = {
    "clean": lambda x, rng, bank: x,
    # both classes go through the two kinds of MP3 the clips came in (about 50 kbit/s)
    "same codecs": lambda x, rng, bank: codec(codec(x, "mp3", 0.3, 22050), "mp3", 0.3, 24000),
    "noise 20 dB": lambda x, rng, bank: noise(x, 20, rng),
    "noise 10 dB": lambda x, rng, bank: noise(x, 10, rng),
    "voices 15 dB": lambda x, rng, bank: crowd(x, 15, rng, bank["voices"]),
    "music 10 dB": lambda x, rng, bank: add(x, bank["music"].draw(len(x), rng), 10),
    "echo": lambda x, rng, bank: echo(x, 0.5, rng),
    "mp3": lambda x, rng, bank: codec(x, "mp3", 0.95),
    "telephone": lambda x, rng, bank: telephone(x),
    "opus": lambda x, rng, bank: codec(x, "opus", 0.97),
    "loudspeaker": lambda x, rng, bank: loudspeaker(x, rng),
    "speed": lambda x, rng, bank: speed(x, 1.15),
}


def video(x: np.ndarray, rng: np.random.Generator, bank: dict) -> np.ndarray:
    """In a video that is put on the Internet: music under the voice, then Opus at 64 kbit/s."""
    x = add(x, bank["music"].draw(len(x), rng), 15)
    return call(np.round(x / max(np.abs(x).max(), 1e-6) * 0.9 * 32767).astype(np.int16)[None], "libopus", rng, {"libopus": ("ogg", (48000,), (64, 64))})[0].astype(np.float32) / 32768


# the last examination, for voices that did not come out of a loudspeaker yet
SITUATIONS = {
    "as it is": lambda x, rng, bank: x,
    "loudspeaker": lambda x, rng, bank: loudspeaker(x, rng),
    "video": video,
    "video, loudspeaker": lambda x, rng, bank: loudspeaker(video(x, rng, bank), rng),
}


def anything(x: np.ndarray, rng: np.random.Generator, bank: dict) -> np.ndarray:
    """One random condition out of five is no change; the others mix several effects."""
    if rng.random() < 0.2:
        return x
    if rng.random() < 0.2:
        x = speed(x, rng.uniform(0.8, 1.35), int(rng.choice([512, 768, 1536, 2048])))
    if rng.random() < 0.35:
        x = echo(x, rng.uniform(0.15, 0.9), rng, direct=rng.uniform(0.6, 2.0))
    kind = rng.random()
    if kind < 0.35:
        x = noise(x, rng.uniform(5, 40), rng, slope=rng.uniform(0, 2))
    elif kind < 0.55:
        x = add(x, bank["music"].draw(len(x), rng), rng.uniform(3, 30))
    elif kind < 0.7:
        x = crowd(x, rng.uniform(5, 30), rng, bank["voices"], int(rng.integers(1, 7)))
    if rng.random() < 0.3:  # what call applications do to the sound of a microphone
        x = suppress(x, rng.uniform(0.8, 3), rng.uniform(-45, -12), int(rng.choice([320, 640, 800, 1024])), lambda gain: ndimage.uniform_filter(gain, 3))
    if rng.random() < 0.2:
        x = gate(x, rng.uniform(-45, -22), rng.uniform(-70, -15))
    kind = rng.random()
    if kind < 0.3:
        x = codec(x, "mp3", rng.uniform(0.3, 0.98), int(rng.choice([16000, 22050, 24000])))
    elif kind < 0.4:
        x = telephone(x)
    elif kind < 0.6:
        high = rng.uniform(3000, 7600)
        x = signal.sosfiltfilt(signal.butter(int(rng.integers(2, 8)), high, fs=RATE, output="sos"), x).astype(np.float32)
    return x
