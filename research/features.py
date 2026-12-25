"""Describe every window with the frozen network, and score the test windows with AASIST.

    python research/features.py draw         # training windows, writes draw.features.npy
    python research/features.py test         # writes test.features.npy
    python research/features.py layers       # 6,000 training windows, all the layers
    python research/features.py aasist       # writes test.aasist.npy
    python research/features.py whisper draw # the same windows with the ear of Whisper, writes draw.whisper.npy
    python research/features.py xlsr draw    # the same windows with the ear of XLS-R, writes draw.xlsr.npy

On Windows 11, with GPU=1 in the environment, the frozen networks run on the graphics card: about 8 times
faster, with the same values (see gpu.py). It is not the default, because the driver of the laptop used here
stopped twice when memory was short. AASIST needs the processor.
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, RATE, WINDOW, gentle  # noqa: E402

THREADS, BATCH = int(os.environ.get("THREADS", 4)), 8
# the ONNX file of each other frozen network, and what it returns for a window: (layers, numbers)
OTHERS = {"whisper": ("whisper6.onnx", (7, 1536)), "xlsr": ("xlsr7.onnx", (8, 3072))}


def run(windows: str, target: Path, score, shape: tuple, count: int | None = None) -> None:
    sound = np.load(DATA / f"{windows}.npy", mmap_mode="r")[:count]
    done = target.with_suffix(".done")
    done.unlink(missing_ok=True)
    out = np.lib.format.open_memmap(target, "w+", np.float16 if len(shape) > 1 else np.float32, (len(sound), *shape))
    began = time.time()
    for i in range(0, len(sound), BATCH):
        out[i : i + BATCH] = score(sound[i : i + BATCH].astype(np.float32) / 32768)
        if i // BATCH % 40 == 39 or i + BATCH >= len(sound):
            out.flush()
            done.write_text(str(min(i + BATCH, len(sound))))
            print(f"{min(i + BATCH, len(sound))}/{len(sound)}  {(i + BATCH) / (time.time() - began):.1f} windows/s", flush=True)


def session(path: Path) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.enable_cpu_mem_arena = False  # without a reserve, half the memory for the same speed
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def backbone(path: Path):
    """The frozen network, on the processor, or on the graphics card with GPU=1."""
    if os.environ.get("GPU") == "1":
        from gpu import Network

        for device in (1, 0):  # on a laptop with two graphics chips, 0 is usually the small one
            try:
                network = Network(path, device)
                network(np.zeros((BATCH, WINDOW), np.float32))
                print(f"running on graphics card {device}")
                return network
            except (OSError, AttributeError):
                pass
    network = session(path)
    return lambda x: network.run(None, {"audio": x})[0]


def parcel(samples: int) -> int:
    """How many windows of this length to give to an ear at once. A graphics card falls half asleep between small parcels: eight
    windows of two seconds take twice as long as sixteen."""
    return 4 if samples >= 4 * RATE else 8 if samples > 2.7 * RATE else 16


def ear(path: Path):
    """A frozen network and what it hears in a few windows, all of the same length. With GPU=1, on the graphics card and on 16 bits: see gpu.half."""
    if os.environ.get("GPU") == "1":
        from gpu import Network, half

        return Network(half(path), 1)
    network = session(path)
    return lambda x: np.concatenate([network.run(None, {"audio": one[None]})[0] for one in x])  # one at a time: less memory


def listen(sound: np.ndarray) -> dict:
    """What both frozen networks hear in windows of 16-bit sound: {ear: (windows, layers, numbers)}."""
    found = {}
    for ear, file in (("wave", "backbone6"), ("whisper", "whisper6")):
        network = backbone(DATA / f"{file}.onnx")
        found[ear] = np.concatenate([network(sound[i : i + BATCH].astype(np.float32) / 32768).astype(np.float16) for i in range(0, len(sound), BATCH)])
    return found


if __name__ == "__main__":
    gentle()
    what = sys.argv[1]
    if what == "aasist":
        # on the processor: this network gives wrong values on the graphics card
        network = session(HERE.parent / "voicecheck" / "models" / "aasist.onnx")
        rows = json.loads((DATA / "test.json").read_text(encoding="utf-8"))
        needed = np.array([row["set"] != "lectures" and row["part"] != "train" for row in rows])  # what the tables use
        place = iter(np.array_split(needed, range(BATCH, len(needed), BATCH)))

        def score(x):
            wanted, out = next(place), np.full(len(x), np.nan, np.float32)
            if wanted.any():
                synthetic, real = network.run(None, {"audio": x[wanted]})[0].T
                out[wanted] = real - synthetic
            return out

        run("test", DATA / "test.aasist.npy", score, ())
    elif what == "layers":
        run("draw", DATA / "layers.features.npy", backbone(DATA / "backbone12.onnx"), (13, 2304), count=6000)
    elif what in OTHERS:
        file, shape = OTHERS[what]
        network = backbone(DATA / file)
        for windows in sys.argv[2:]:
            run(windows, DATA / f"{windows}.{what}.npy", network, shape)
    else:
        layers = 12 if what == "test" else 6  # all of them for the tables, the useful ones for training
        run(what, DATA / f"{what}.features.npy", backbone(DATA / f"backbone{layers}.onnx"), (layers + 1, 2304))
