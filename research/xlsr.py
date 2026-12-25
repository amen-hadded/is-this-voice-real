"""The ear of a large speech network: the first layers of XLS-R 300M.

    python research/xlsr.py [--layers 7] [--download]

Writes xlsr7.onnx, its first layers described like those of the two other frozen networks, and xlsr7.light.onnx,
the same with its large tables on 4 bits, which takes five times less memory on the processor.

XLS-R (Babu et al., 2021, Apache 2.0) learnt to listen from 436,000 hours of speech in 128 languages,
without any label. The best published detectors start from it. Its 300 million numbers weigh 1.2 GB;
here they are read from a copy whose large tables are stored on 4 bits, published by onnx-community,
and only the beginning of that file is fetched: 25 MB, then 7 MB for each layer.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, any_length, shrink  # noqa: E402

VERSION = "5df20da4bea52327e909de3517ab675e4dc67e4b"
URL = f"https://huggingface.co/onnx-community/wav2vec2-xls-r-300m-ONNX/resolve/{VERSION}/onnx/model_q4f16.onnx"
FILE = DATA / "xls-r" / "model_q4f16.part"
BASE, LAYER = 25_823_610, 7_105_959  # bytes before the first layer, and for each layer


def fetch(layers: int) -> None:
    """The beginning of the file, in pieces of 4 MB. An interrupted download starts again where it stopped."""
    import requests

    from remote import Remote

    end = BASE + layers * LAYER
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILE.open("ab") as file, requests.Session() as session:
        if file.tell() >= end:
            return
        remote = Remote(session, URL, "XLS-R")
        while (start := file.tell()) < end:
            size = min(4_000_000, end - start)
            file.write(remote.get(f"{start}-{start + size - 1}", size))
            print(f"{file.tell() / 1e6:.0f} of {end / 1e6:.0f} MB", flush=True)


def unpack(small: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Lines cut into blocks of 32 numbers on 4 bits, each block with its own scale. In a byte, the low half comes first."""
    pairs = np.stack([small & 15, small >> 4], axis=-1).reshape(*small.shape[:2], 32).astype(np.float32) - 8
    return (pairs * scales.astype(np.float32).reshape(*small.shape[:2], 1)).reshape(len(small), -1)


def tables(layers: int):
    """The numbers of the network, one table after the other, with its name. xlsr.tables.json gives its place in the file."""
    if not FILE.exists() or FILE.stat().st_size < BASE + layers * LAYER:
        raise SystemExit(f"{FILE} is missing or too short. Add --download to fetch it ({(BASE + layers * LAYER) / 1e6:.0f} MB).")
    places = json.loads((HERE / "xlsr.tables.json").read_text(encoding="utf-8"))
    data = np.memmap(FILE, np.uint8, "r")

    def read(name: str) -> np.ndarray:
        start, shape, kind = places[name]
        size = int(np.prod(shape)) * np.dtype(kind).itemsize
        return np.frombuffer(data[start : start + size].tobytes(), kind).reshape(shape)

    for name, (_, shape, kind) in places.items():
        if name.endswith(".scales") or name.startswith("encoder.layers.") and int(name.split(".")[2]) >= layers:
            continue
        x = read(name)
        yield name, (unpack(x, read(name.replace(".weight", ".scales"))) if kind == "u1" else x).astype(np.float32)


def network(layers: int):
    """The first layers of the network, from the sound to the list of what each layer hears."""
    import torch
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    settings = Wav2Vec2Config(hidden_size=1024, num_attention_heads=16, intermediate_size=4096, num_hidden_layers=layers, do_stable_layer_norm=True,
                              feat_extract_norm="layer", conv_bias=True, attn_implementation="eager", layerdrop=0.0)
    model = Wav2Vec2Model(settings).eval()
    place = model.encoder.pos_conv_embed.conv
    if hasattr(place, "parametrizations"):
        torch.nn.utils.parametrize.remove_parametrizations(place, "weight")
    else:
        torch.nn.utils.remove_weight_norm(place)
    places = dict(model.named_parameters())
    with torch.no_grad():
        for name, x in tables(layers):  # one at a time: the whole takes 400 MB
            places.pop(name).copy_(torch.from_numpy(x))
    if set(places) - {"masked_spec_embed", "encoder.layer_norm.weight", "encoder.layer_norm.bias"}:
        raise SystemExit(f"missing tables: {set(places)}")

    class Ear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.sound, self.project, self.place, self.layers = model.feature_extractor, model.feature_projection, model.encoder.pos_conv_embed, model.encoder.layers

        def forward(self, audio):
            audio = (audio - audio.mean(1, keepdim=True)) / torch.sqrt(audio.var(1, keepdim=True, unbiased=False) + 1e-7)
            x = self.project(self.sound(audio).transpose(1, 2))[0]
            heard = [x + self.place(x)]
            for layer in self.layers:
                heard.append(layer(heard[-1])[0])
            return heard

    return Ear().eval()


if __name__ == "__main__":
    from backbone import write

    options = argparse.ArgumentParser()
    options.add_argument("--layers", type=int, default=7)
    options.add_argument("--download", action="store_true", help="fetch the beginning of the file (75 MB for 7 layers) if it is not on this computer")
    chosen = options.parse_args()
    if chosen.download:
        fetch(chosen.layers)
    target = DATA / f"xlsr{chosen.layers}.onnx"
    write(network(chosen.layers), target)
    shrink(shutil.copyfile(target, light := target.with_suffix(".light.onnx")), blocks=True)
    any_length(light)
