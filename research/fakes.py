"""Synthetic voices made from real recordings.

Each function takes a voice at 16 kHz apart and builds it again, the way the last stage of a
speech synthesiser does. The copy says the same words with the same voice in the same room: the
only thing left to learn is the trace of the synthesis.

    neural     HiFi-GAN V2, the kind of network most current synthesisers end with
    phase      mel spectrum turned back into sound with a guessed phase (Griffin-Lim)
    source     voice modelled as pulses and noise through a filter (classic vocoder)

The eleventh round added two things: `partly`, a copy that only replaces a part of the voice, and `sines`, a fourth
vocoder that no training uses. It is there to check that a detector also knows a machine it never met.
"""

import io
import zipfile
from collections.abc import Callable
from functools import lru_cache

import numpy as np
import scipy.signal as signal
import soxr

from common import DATA, RATE

METHODS = ("neural", "phase", "source")


@lru_cache
def mel_bank(rate: int, fft: int, bands: int, low: float, high: float) -> np.ndarray:
    """Triangular mel filters with equal area, as in librosa (Slaney's scale)."""
    step, start, ratio = 200 / 3, 1000 / (200 / 3), np.log(6.4) / 27

    def to_mel(hertz):
        hertz = np.asarray(hertz, float)
        return np.where(hertz < 1000, hertz / step, start + np.log(np.maximum(hertz, 1e-9) / 1000) / ratio)

    def to_hertz(mel):
        return np.where(mel < start, mel * step, 1000 * np.exp(ratio * (mel - start)))

    edges = to_hertz(np.linspace(to_mel(low), to_mel(high), bands + 2))
    bins = np.linspace(0, rate / 2, fft // 2 + 1)
    up = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return (np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


def stft(x: np.ndarray, fft: int, hop: int) -> np.ndarray:
    return signal.stft(x, nperseg=fft, noverlap=fft - hop, window="hann", padded=True)[2] * fft / 2


def istft(spectrum: np.ndarray, fft: int, hop: int, length: int) -> np.ndarray:
    x = signal.istft(spectrum * 2 / fft, nperseg=fft, noverlap=fft - hop, window="hann")[1]
    return np.pad(x, (0, max(0, length - len(x))))[:length].astype(np.float32)


def match(copy: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Same length and same loudness as the original."""
    copy = np.pad(copy, (0, max(0, len(original) - len(copy))))[: len(original)]
    return (copy * np.sqrt((original**2).mean() / max((copy**2).mean(), 1e-12))).astype(np.float32)


def phase(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    fft, hop, bands = 1024, 256, int(rng.choice([64, 80, 100, 128]))
    spectrum = np.abs(stft(x, fft, hop))
    bank = mel_bank(RATE, fft, bands, 0, 8000)
    mel = bank @ spectrum
    guess = np.linalg.pinv(bank) @ mel
    magnitude = np.maximum(guess, 1e-6)
    angle = np.exp(2j * np.pi * rng.random(magnitude.shape))
    previous = 0
    for _ in range(int(rng.choice([8, 16, 32]))):
        again = stft(istft(magnitude * angle, fft, hop, len(x)), fft, hop)[:, : magnitude.shape[1]]
        again = np.pad(again, ((0, 0), (0, magnitude.shape[1] - again.shape[1])))
        angle = again - 0.99 / 1.99 * previous
        angle /= np.maximum(np.abs(angle), 1e-9)
        previous = again
    return match(istft(magnitude * angle, fft, hop, len(x)), x)


def pitch(x: np.ndarray, hop: int, some: int = 200) -> np.ndarray:
    """Pitch in hertz for every hop, 0 where the voice does not vibrate. A few hops at a time: all at once takes 100 MB."""
    size = 1024
    frames, shade = np.lib.stride_tricks.sliding_window_view(np.pad(x, size // 2), size)[::hop], np.hanning(size)
    window = np.fft.irfft(np.abs(np.fft.rfft(shade, 2 * size)) ** 2)[:size]
    window = np.maximum(window / window[0], 0.05)
    first, last, found = RATE // 400, RATE // 65, []
    for start in range(0, len(frames), some):
        shape = np.fft.irfft(np.abs(np.fft.rfft(frames[start : start + some] * shade, 2 * size)) ** 2)[:, :size]
        shape = shape / np.maximum(shape[:, :1], 1e-9) / window
        lag = first + shape[:, first:last].argmax(1)
        found.append(np.where(shape[np.arange(len(lag)), lag] > 0.5, RATE / lag, 0))
    return signal.medfilt(np.concatenate(found), 5)


def throat(x: np.ndarray, fft: int, hop: int, keep: int) -> np.ndarray:
    """Spectral envelope: logarithm of the spectrum with its fine structure removed."""
    spectrum = np.log(np.abs(stft(x, fft, hop)) + 1e-6)
    cepstrum = np.fft.irfft(spectrum, axis=0)
    cepstrum[keep:-keep] = 0
    return np.exp(np.fft.rfft(cepstrum, axis=0).real)


def source(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    fft, hop = 1024, 80
    note = pitch(x, hop) * rng.uniform(0.92, 1.08)
    note = np.repeat(note, hop)[: len(x)]
    note = np.pad(note, (0, len(x) - len(note)))
    turn = np.cumsum(note / RATE)
    pulses = np.zeros(len(x))
    pulses[1:] = (np.floor(turn[1:]) > np.floor(turn[:-1])) * np.sqrt(RATE / np.maximum(note[1:], 60))
    noise = rng.standard_normal(len(x))
    breath = rng.uniform(0.1, 0.35)
    high = signal.sosfilt(signal.butter(2, 3500, "high", fs=RATE, output="sos"), noise)
    drive = np.where(note > 0, pulses + breath * high, noise)
    envelope = throat(x, fft, hop, int(rng.integers(30, 60)))
    carrier = stft(drive, fft, hop)
    frames = min(carrier.shape[1], envelope.shape[1])
    return match(istft(carrier[:, :frames] * envelope[:, :frames], fft, hop, len(x)), x)


@lru_cache
def hifigan():
    """HiFi-GAN V2 trained on 109 English speakers (VCTK), rebuilt here to load only its weights."""
    import torch
    from torch import nn
    from torch.nn.functional import leaky_relu

    class Block(nn.Module):
        def __init__(self, size, kernel):
            super().__init__()
            self.convs1 = nn.ModuleList(nn.Conv1d(size, size, kernel, dilation=d, padding=d * (kernel - 1) // 2) for d in (1, 3, 5))
            self.convs2 = nn.ModuleList(nn.Conv1d(size, size, kernel, padding=(kernel - 1) // 2) for _ in range(3))

        def forward(self, x):
            for first, second in zip(self.convs1, self.convs2):
                x = x + second(leaky_relu(first(leaky_relu(x, 0.1)), 0.1))
            return x

    class Generator(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_pre = nn.Conv1d(80, 128, 7, padding=3)
            shape = ((128, 64, 16, 8), (64, 32, 16, 8), (32, 16, 4, 2), (16, 8, 4, 2))
            self.ups = nn.ModuleList(nn.ConvTranspose1d(a, b, k, s, padding=(k - s) // 2) for a, b, k, s in shape)
            self.resblocks = nn.ModuleList(Block(b, k) for _, b, _, _ in shape for k in (3, 7, 11))
            self.conv_post = nn.Conv1d(8, 1, 7, padding=3)

        def forward(self, mel):
            x = self.conv_pre(mel)
            for i, up in enumerate(self.ups):
                x = up(leaky_relu(x, 0.1))
                x = sum(self.resblocks[3 * i + j](x) for j in range(3)) / 3
            return torch.tanh(self.conv_post(leaky_relu(x))).squeeze(1)

    archive = zipfile.ZipFile(next((DATA / "vocoder").glob("*hifigan_v2.zip")))
    name = next(n for n in archive.namelist() if n.endswith(".pth"))
    saved = torch.load(io.BytesIO(archive.read(name)), map_location="cpu", weights_only=True)["model"]
    weights = {}
    for key, value in saved.items():  # weight = g * v / |v|
        if key.endswith("weight_v"):
            size = value.flatten(1).norm(dim=1).view(-1, 1, 1)
            weights[key[:-2]] = saved[key[:-1] + "g"] * value / size
        elif not key.endswith("weight_g"):
            weights[key] = value
    network = Generator()
    network.load_state_dict(weights)
    return network.eval()


def neural(x: np.ndarray, rng: np.random.Generator, network: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """`network` turns the picture of a voice, (80, moments), into its sound. HiFi-GAN if it is not given."""
    fft, hop, rate = 1024, 256, 22050
    actual = int(rng.choice([20000, 22050, 24000]))  # moves the traces of the network in frequency
    y = soxr.resample(x, RATE, actual)
    y = y * 0.95 / max(np.abs(y).max(), 1e-6)
    y = np.append(y[0], y[1:] - 0.98 * y[:-1])  # the scale this network was trained with
    padded = np.pad(y, fft // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, fft)[::hop] * np.hanning(fft + 1)[:-1]
    level = 20 * np.log10(np.maximum(mel_bank(rate, fft, 80, 0, 8000) @ np.abs(np.fft.rfft(frames)).T, 1e-5))
    mel = np.clip(8 * (level - 20 + 100) / 100 - 4, -4, 4)
    # a synthesiser predicts this spectrum: it is smoother than a measured one, and never exact
    if rng.random() < 0.5:
        width = rng.uniform(0.4, 1.2)
        kernel = np.exp(-0.5 * (np.arange(-3, 4) / width) ** 2)
        mel = signal.convolve(np.pad(mel, ((0, 0), (3, 3)), mode="edge"), (kernel / kernel.sum())[None], mode="valid")
    if rng.random() < 0.5:
        warp = rng.uniform(0.94, 1.06)
        place = np.clip(np.arange(80) * warp, 0, 79)
        low = np.minimum(place.astype(int), 78)
        mel = mel[low] * (1 - (place - low))[:, None] + mel[low + 1] * (place - low)[:, None]
    if network is None:
        import torch

        with torch.inference_mode():
            out = hifigan()(torch.from_numpy(mel.astype(np.float32))[None])[0].numpy()
    else:
        out = network(mel.astype(np.float32))
    return match(soxr.resample(out, actual, RATE), x)


def sines(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The voice drawn as a sum of pure tones, the multiples of its pitch, and a breath: neither pulses nor a network."""
    fft, hop = 1024, 80
    steps, envelope = pitch(x, hop), throat(x, fft, hop, int(rng.integers(35, 55)))
    count = min(len(steps), envelope.shape[1])
    steps, envelope, voiced = steps[:count], envelope[:, :count], steps[:count] > 0
    if not voiced.any():
        return neutral(x, rng)
    place = np.arange(len(x)) / hop
    note = np.interp(place, np.flatnonzero(voiced), steps[voiced])
    turn, loud = 2 * np.pi * np.cumsum(note / RATE), np.interp(place, np.arange(count), signal.convolve(voiced, np.ones(5) / 5, "same"))
    near, bins = np.minimum(np.round(place).astype(int), count - 1), fft / RATE
    y = np.zeros(len(x))
    for k in range(1, int(RATE / 2 / note.min())):
        height = k * note
        clear = np.clip(1.4 - height / 5000, 0.15, 1)  # the highest ones are mostly breath
        y += np.where(height < RATE / 2 - 100, envelope[np.minimum(np.round(height * bins).astype(int), fft // 2), near] * clear * np.cos(k * turn + rng.uniform(0, 2 * np.pi)), 0)
    breath = stft(rng.standard_normal(len(x)), fft, hop)
    width = min(count, breath.shape[1])
    high = np.clip(np.linspace(0, RATE / 2, fft // 2 + 1) / 5000 - 0.4, 0.03, 1)[:, None]
    breath = istft(breath[:, :width] * envelope[:, :width] * np.where(voiced[:width], high, 1), fft, hop, len(x))
    y *= loud * np.sqrt((x**2).mean() / max((y**2).mean(), 1e-12))
    return match(y + rng.uniform(0.3, 0.6) * match(breath, x), x)


def partly(x: np.ndarray, copy: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """Only a part of the voice comes from its copy: the high or the low sounds, some moments, or one of the two halves of a
    sound, how loud each frequency is and where its waves stand. In 6 cases out of 10, the whole copy. And the name of the part."""
    part = str(rng.choice(["whole", "high", "low", "moments", "waves", "levels"], p=[0.6, 0.1, 0.05, 0.1, 0.1, 0.05]))
    if part in ("high", "low"):
        cut = signal.butter(6, np.exp(rng.uniform(np.log(1000), np.log(4500))), fs=RATE, output="sos")
        below, above = (x, copy) if part == "high" else (copy, x)
        copy = signal.sosfiltfilt(cut, below) + above - signal.sosfiltfilt(cut, above)
    elif part == "moments":
        walk = np.convolve(rng.standard_normal(len(x) // 1600 + 3), np.ones(3), "same")
        mine = np.repeat(walk > np.quantile(walk, rng.uniform(0.1, 0.4)), 1600)[: len(x)].astype(float)
        mine = np.convolve(mine, np.hanning(320) / np.hanning(320).sum(), "same")
        copy = mine * copy + (1 - mine) * x
    elif part in ("waves", "levels"):
        one, other = stft(x, 1024, 256), stft(copy, 1024, 256)
        loud, turned = (one, other) if part == "waves" else (other, one)
        copy = istft(np.abs(loud) * np.exp(1j * np.angle(turned)), 1024, 256, len(x))
    return match(copy.astype(np.float32), x), part


def neutral(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The handling a fake goes through, without the synthesis, so that it cannot give it away."""
    rate = int(rng.choice([20000, 22050, 24000]))
    return match(soxr.resample(soxr.resample(np.asarray(x, np.float32), RATE, rate), rate, RATE), x)


def make(method: str, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return globals()[method](np.asarray(x, np.float32), rng)
