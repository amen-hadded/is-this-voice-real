"""Speech or not: Silero VAD, 32 ms at a time."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODEL = Path(__file__).parent / "models" / "silero_vad_16k.onnx"
BLOCK = 512    # samples per decision, set by the model
CONTEXT = 64   # samples of the previous block the model also looks at
RATE = np.array(16000, dtype=np.int64)


def open_session(path: Path = MODEL) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class SpeechDetector:
    """Keeps the model's memory between blocks. One per stream; the session itself can be shared."""

    def __init__(self, session: ort.InferenceSession | None = None):
        self._session = session or open_session()
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, block: np.ndarray) -> float:
        """Probability, from 0 to 1, that these 512 samples contain speech."""
        if len(block) != BLOCK:
            raise ValueError(f"expected {BLOCK} samples, got {len(block)}")
        audio = np.concatenate([self._context, block])
        self._context = audio[-CONTEXT:]
        output, self._state = self._session.run(None, {"input": audio[None], "state": self._state, "sr": RATE})
        return float(output[0, 0])
