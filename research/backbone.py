"""The frozen speech network, as an ONNX file that describes a window in one pass.

    python research/backbone.py [--layers 12] [--download]

wav2vec 2.0 base learnt to listen from hours of unlabelled speech. The version used here was
fine-tuned by its author to recognise deepfakes and fails at it, but its inner layers still
describe a voice in detail. For each layer the file returns, over the window, the mean of the
768 values, their spread, and how much they move from one 20 ms step to the next.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, WINDOW, to_onnx  # noqa: E402

NAME = "mo-thecreator/Deepfake-audio-detection"  # Apache 2.0
VERSION = "e4d9874b493362149cec96ced85f00b00b1a04c0"  # the decision of the large detector only fits this one


def load(download: bool = False):
    from transformers import Wav2Vec2ForSequenceClassification

    return Wav2Vec2ForSequenceClassification.from_pretrained(NAME, revision=VERSION, local_files_only=not download, attn_implementation="eager").eval()


def describe(hidden):
    import torch

    step = (hidden[:, 1:] - hidden[:, :-1]).abs().mean(1)
    return torch.cat([hidden.mean(1), hidden.std(1), step], dim=-1)


def network(layers: int, download: bool = False):
    """The first layers of the network, from the sound to the list of what each layer hears. Also returns the whole model."""
    import torch

    model = load(download)
    listen = model.wav2vec2
    listen.encoder.layers = listen.encoder.layers[:layers]

    class Wave(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.listen = listen

        def forward(self, audio):
            audio = (audio - audio.mean(1, keepdim=True)) / torch.sqrt(audio.var(1, keepdim=True, unbiased=False) + 1e-7)
            return self.listen(audio, output_hidden_states=True).hidden_states

    return Wave().eval(), model


def write(ear, target: Path) -> None:
    """The ONNX file that describes what each layer of `ear` hears: (windows, layers, numbers)."""
    import onnxruntime
    import torch

    class Described(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ear = ear

        def forward(self, audio):
            return torch.stack([describe(x) for x in self.ear(audio)], dim=1)

    sound = torch.randn(2, WINDOW, generator=torch.Generator().manual_seed(0)) * 0.05
    with torch.no_grad():
        expected = Described().eval()(sound).numpy()
        to_onnx(Described().eval(), sound, target, "layers")
    found = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"]).run(None, {"audio": sound.numpy()})[0]
    print(f"{target}: {target.stat().st_size / 1e6:.0f} MB, output {found.shape}, largest gap with PyTorch {np.abs(expected - found).max():.1e}")


def export(layers: int, target: Path, download: bool) -> None:
    ear, model = network(layers, download)
    write(ear, target)
    # the decision of the original model, kept as a baseline: it only depends on the last mean
    head = {k: v.detach().numpy() for k, v in (("a", model.projector.weight), ("b", model.projector.bias), ("c", model.classifier.weight), ("d", model.classifier.bias))}
    np.savez(DATA / "original_head.npz", **head)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--layers", type=int, default=12)
    options.add_argument("--download", action="store_true", help="fetch the network (378 MB) if it is not on this computer")
    chosen = options.parse_args()
    export(chosen.layers, DATA / f"backbone{chosen.layers}.onnx", chosen.download)
