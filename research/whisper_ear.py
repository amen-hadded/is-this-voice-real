"""A second frozen network: the ear of Whisper base, which learnt to write down 680,000 hours of speech.

    python research/whisper_ear.py [--download]

Writes whisper6.onnx, the first six layers described like those of wav2vec 2.0.

wav2vec 2.0 listens to the wave itself; Whisper starts from a spectrogram and was trained on very
varied recordings. Its weights are read from the file published by Systran for faster-whisper
(model.bin, 145 MB, MIT licence), expected in ~/voicecheck-data/whisper-base.
"""

import hashlib
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, RATE, WINDOW  # noqa: E402
from fakes import mel_bank  # noqa: E402

FILE = DATA / "whisper-base" / "model.bin"
CHECK = "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"
LEVEL = 0.05  # loudness given to every window, so that the distance to the microphone changes nothing


def tables(path: Path = FILE, prefix: str = "encoder/") -> dict:
    """The numbers of the network, by name. Format of CTranslate2, version 6."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CHECK:
        raise SystemExit(f"{path} is not the expected file")
    place, found = 0, {}

    def number(kind: str) -> int:
        nonlocal place
        value = struct.unpack_from("<" + kind, data, place)[0]
        place += struct.calcsize(kind)
        return value

    def text() -> str:
        nonlocal place
        size = number("H")
        place += size
        return data[place - size : place - 1].decode()

    number("I"), text(), number("I")
    for _ in range(number("I")):
        name = text()
        shape = [number("I") for _ in range(number("B"))]
        kind, size = number("B"), number("I")
        if name.startswith(prefix) and kind == 4:  # 16-bit floats
            found[name[len(prefix) :]] = np.frombuffer(data, np.float16, size // 2, place).reshape(shape).astype(np.float32)
        place += size
    return found


def network(layers: int):
    """The first layers of the encoder, from the sound to the list of what each layer hears."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    given = tables()

    class Ear(nn.Module):
        def __init__(self):
            super().__init__()
            wave = np.arange(201)[:, None] * np.arange(400)[None] * 2 * np.pi / 400
            window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
            fourier = np.concatenate([np.cos(wave), np.sin(wave)]) * window  # a convolution, for the graphics card
            self.register_buffer("fourier", torch.from_numpy(fourier[:, None].astype(np.float32)))
            self.register_buffer("mel", torch.from_numpy(mel_bank(RATE, 400, 80, 0, RATE / 2)))
            given["position_encodings/encodings"] = given["position_encodings/encodings"][: WINDOW // 320 + 1]  # one place every 20 ms
            for name, value in given.items():
                if not name.startswith("layer_") or int(name.split("/")[0][6:] if name[6].isdigit() else 0) < layers:
                    self.register_buffer(name.replace("/", "_"), torch.from_numpy(value))

        def spectrum(self, audio):
            wave = F.conv1d(F.pad(audio[:, None], (200, 200), mode="reflect"), self.fourier, stride=160)[:, :, :-1]
            power = torch.matmul(self.mel, wave[:, :201] ** 2 + wave[:, 201:] ** 2)
            x = torch.log10(power.clamp(min=1e-10))
            return (torch.maximum(x, x.amax((1, 2), keepdim=True) - 8) + 4) / 4

        def part(self, name: str):
            return getattr(self, name + "_weight"), getattr(self, name + "_bias")

        def calm(self, x, name: str):
            return F.layer_norm(x, (512,), getattr(self, name + "_gamma"), getattr(self, name + "_beta"))

        def layer(self, x, i: int):
            one = f"layer_{i}_self_attention"
            q, k, v = F.linear(self.calm(x, one + "_layer_norm"), *self.part(one + "_linear_0")).chunk(3, dim=-1)
            q, k, v = (t.reshape(t.shape[0], t.shape[1], 8, 64).transpose(1, 2) for t in (q, k, v))
            seen = torch.matmul(torch.softmax(torch.matmul(q, k.transpose(2, 3)) / 8, dim=-1), v)
            x = x + F.linear(seen.transpose(1, 2).flatten(2), *self.part(one + "_linear_1"))
            two = f"layer_{i}_ffn"
            y = F.gelu(F.linear(self.calm(x, two + "_layer_norm"), *self.part(two + "_linear_0")))
            return x + F.linear(y, *self.part(two + "_linear_1"))

        def listen(self, spectrum) -> list:
            x = F.gelu(F.conv1d(spectrum, *self.part("conv1"), padding=1))
            x = F.gelu(F.conv1d(x, *self.part("conv2"), padding=1, stride=2)).transpose(1, 2)
            heard = [x + self.position_encodings_encodings[: x.shape[1]]]
            for i in range(layers):
                heard.append(self.layer(heard[-1], i))
            return heard

        def level(self, audio):
            audio = audio - audio.mean(1, keepdim=True)
            return audio * LEVEL / torch.sqrt((audio**2).mean(1, keepdim=True) + 1e-10)

        def forward(self, audio):
            return self.listen(self.spectrum(self.level(audio)))

    return Ear().eval()


if __name__ == "__main__":
    from backbone import write

    if not FILE.exists():
        if "--download" not in sys.argv[1:]:
            raise SystemExit(f"{FILE} is missing. Add --download to fetch it (145 MB).")
        from huggingface_hub import hf_hub_download

        hf_hub_download("Systran/faster-whisper-base", FILE.name, local_dir=FILE.parent)
    write(network(6), DATA / "whisper6.onnx")
