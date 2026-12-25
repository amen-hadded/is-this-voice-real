"""Convert the official AASIST checkpoint to ONNX, then check that both give the same scores.

Only needed to rebuild voicecheck/models/aasist.onnx: the application itself does not use PyTorch.

    git clone https://github.com/clovaai/aasist
    pip install torch onnx onnxscript onnxruntime soundfile
    python tools/export_aasist.py path/to/aasist voicecheck/models/aasist.onnx --check some/wav/folder
"""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

SAMPLES = 64600  # 4.04 s at 16 kHz, the length AASIST was trained on


class Logits(torch.nn.Module):
    """AASIST also returns its last hidden layer; only the two class scores are kept."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return self.model(audio)[1]


def load_aasist(repo: Path, name: str) -> torch.nn.Module:
    config = json.loads((repo / "config" / f"{name}.conf").read_text())["model_config"]
    spec = importlib.util.spec_from_file_location("aasist_model", repo / "models" / "AASIST.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(config)
    # weights_only: a checkpoint is a pickle, this refuses anything that is not a tensor
    weights = torch.load(repo / "models" / "weights" / f"{name}.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return Logits(model).eval()


def excerpts(folder: Path, count: int) -> np.ndarray:
    clips = []
    files = sorted(folder.rglob("*.wav"))
    for path in files[:: max(1, len(files) // count)][:count]:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate == 16000 and len(audio) >= SAMPLES:
            clips.append(audio[:SAMPLES, 0])
    return np.stack(clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo", type=Path, help="clone of github.com/clovaai/aasist")
    parser.add_argument("output", type=Path)
    parser.add_argument("--name", default="AASIST", choices=["AASIST", "AASIST-L"])
    parser.add_argument("--check", type=Path, help="folder of 16 kHz wav files used to compare the two versions")
    args = parser.parse_args()

    model = load_aasist(args.repo, args.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # recent PyTorch versions have a second exporter, on by default; this script uses the first one
    choice = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    with torch.no_grad():
        torch.onnx.export(
            model, (torch.randn(2, SAMPLES) * 0.05,), str(args.output), opset_version=17,
            input_names=["audio"], output_names=["logits"],
            dynamic_axes={"audio": {0: "batch"}, "logits": {0: "batch"}}, **choice,
        )
    print(f"{args.output} : {args.output.stat().st_size / 1e6:.2f} MB, "
          f"{sum(p.numel() for p in model.parameters()):,} parameters")

    clips = excerpts(args.check, 24) if args.check else np.random.default_rng(0).normal(0, 0.05, (4, SAMPLES)).astype("float32")
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        reference = model(torch.from_numpy(clips)).numpy()
    together = session.run(None, {"audio": clips})[0]
    one_by_one = np.concatenate([session.run(None, {"audio": clip[None]})[0] for clip in clips])
    gap = max(np.abs(reference - together).max(), np.abs(reference - one_by_one).max())
    print(f"largest gap between PyTorch and ONNX on {len(clips)} clips: {gap:.2e} "
          f"(scores go from {reference.min():.2f} to {reference.max():.2f})")
    if gap > 1e-3:
        raise SystemExit("The two versions disagree: do not use this file.")


if __name__ == "__main__":
    main()
