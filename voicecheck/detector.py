"""Real or synthetic: an ONNX model scores up to four seconds of speech."""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .lessons import Memory

MODELS = Path(__file__).parent / "models"
# the three largest models do not fit in the repository: fetch.py brings XL and Max, and tools/build_large.py makes all of them
BUILT = Path(os.environ.get("VOICECHECK_DATA", Path.home() / "voicecheck-data")) / "models"
BEST_FIRST = ("max", "xl", "large", "compact", "aasist")  # order measured in docs/REPORT.md


def find(name: str) -> Path | None:
    return next((folder / f"{name}.onnx" for folder in (MODELS, BUILT) if (folder / f"{name}.onnx").exists()), None)


def ready(name: str) -> bool:
    """Whether the file of a model is on this computer, and those of the models it adds to its answer."""
    settings = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
    return all(find(part) for part in (name, *settings.get("adds", ())))


def available() -> list[str]:
    return [name for name in BEST_FIRST if ready(name)]


class Detector:
    """A model file and the settings stored next to it. Some models add their answer to the one of another model.

    The score is the gap between the model's two outputs: above 0 it leans towards a real voice,
    below 0 towards a synthetic one. It is not a probability.

    Beyond `real_above` and `synthetic_below`, few mistakes were made on training voices. Between them the answer is "not
    sure", but beyond the two closer limits of `maybe` one side is still right most of the time: it is given as probable.

    `early` holds stricter limits, for a window alone: (seconds of sound, real above, synthetic below, and the two of
    `maybe`). Without them, the model only answers once it has heard several whole windows.

    `memory` turns what the model hears into a signature, for the voices taught by the person who uses the application: see
    lessons.py. Only Max has one.

    Without a name, the best model present on this computer is used.
    """

    def __init__(self, name: str | None = None, threads: int = 4):
        name = name or os.environ.get("VOICECHECK_MODEL") or available()[0]
        settings = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
        self.name = settings["name"]
        self.samples = settings["samples"]
        self.real_above = settings["real_above"]
        self.synthetic_below = settings["synthetic_below"]
        self.early = settings.get("early", ())
        self.maybe = settings.get("maybe")
        self.measured = settings["measured"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._sessions = [ort.InferenceSession(str(find(part)), options, providers=["CPUExecutionProvider"]) for part in (name, *settings.get("adds", ()))]
        memory = MODELS / f"{name}.memory.npz"  # a model built before the lessons does not say what it hears
        self.memory = Memory(memory) if memory.exists() and len(self._sessions[0].get_outputs()) > 1 else None

    def __call__(self, audio: np.ndarray) -> float:
        return self.listen(audio)[0]

    def listen(self, audio: np.ndarray) -> tuple[float, np.ndarray | None]:
        """The score of a window and its signature, for the models that have a memory."""
        audio = np.asarray(audio, dtype=np.float32)
        said = [session.run(None, {"audio": self._fit(audio, session)[None]}) for session in self._sessions]
        synthetic, real = sum(one[0][0] for one in said)
        return float(real - synthetic), self.memory.signature(said[0][1][0]) if self.memory else None

    def _fit(self, audio: np.ndarray, session) -> np.ndarray:
        """Some networks only take whole windows: a shorter sound is repeated until it fills one."""
        return np.resize(audio, self.samples) if isinstance(session.get_inputs()[0].shape[1], int) else audio
