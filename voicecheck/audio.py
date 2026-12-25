"""Sound in, 16 kHz mono out: whole files and live streams."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

RATE = 16000


class AudioError(Exception):
    """The sound could not be read. The message is meant for the person using the program."""


def to_mono(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    return audio if audio.ndim == 1 else audio.mean(axis=1)


def load(path) -> np.ndarray:
    """Read any sound or video file. Formats libsndfile does not know go through ffmpeg if it is installed."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"File not found: {path}")
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        audio = to_mono(audio)
    except sf.LibsndfileError:
        return _load_with_ffmpeg(path)
    return audio if rate == RATE else soxr.resample(audio, rate, RATE)


def _load_with_ffmpeg(path: Path) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioError(f"{path.name}: this format needs ffmpeg, which is not installed.")
    # "file:" keeps a name such as "http:..." or "concat:..." from being read as an ffmpeg protocol
    command = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", f"file:{path}",
               "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    result = subprocess.run(command, capture_output=True)
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    if result.returncode != 0 or audio.size == 0:
        raise AudioError(f"{path.name}: no sound could be read from this file.")
    return audio


class LiveResampler:
    """Converts a stream to 16 kHz block by block, without clicks between blocks."""

    def __init__(self, input_rate: int):
        if not 8000 <= input_rate <= 192000:
            raise AudioError(f"Unsupported sample rate: {input_rate}")
        self._stream = None if input_rate == RATE else soxr.ResampleStream(input_rate, RATE, 1, dtype="float32")

    def push(self, block: np.ndarray, last: bool = False) -> np.ndarray:
        block = np.asarray(block, dtype=np.float32)
        return block if self._stream is None else self._stream.resample_chunk(block, last=last)
