"""The ear of a published detector that was trained to hear synthetic voices: the first layers of Pellav2.

    python research/pellav2.py [--layers 6] [--download]                # writes pellav2.6.onnx: the average of what each layer hears
    python research/pellav2.py --layers 10 --hear others draw called test  # the same for some of the windows, see SHARE

Pellav2 (Sadanie, 2026, MIT licence) has the second lowest average error of the 74 detectors shown by the Speech
Anti-Spoofing Arena, which does not rank it because no paper describes it. It is w2v-BERT 2.0, 24 layers and 580
million numbers, trained again from end to end to recognise synthetic voices. Its training voices are not published.
It weighs 2.3 GB, too much for a live detector and for a modest connection.
Someone published its first 12 layers on 8 bits (cfic-pellav2-k12-int8, 293 MB). Only the layers that are asked are
fetched: 24 MB each. Max uses six of them; the ten that were tried first are described in PROTOCOL.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, RATE, WINDOW, gentle  # noqa: E402

VERSION = "7e07beb19629efd2edd959112d2cebf57cbcfb91"
URL = f"https://huggingface.co/varunpadavala/cfic-pellav2-k12-int8/resolve/{VERSION}/293mb/pellav2_k12_int8_final.pt"
FILE = DATA / "pellav2" / "k12.part"
BASE, LAYER = 312_400, 24_376_064  # bytes before the first layer, and for each layer
EDGE, FRAMES = (WINDOW - 4 * RATE) // 2, 199  # it hears four seconds, cut into steps of 20 ms, or less: what is dropped on each side, and the largest number of steps
REACH = 1600  # samples on each side, for the filter that removes the rumble


def fetch(layers: int) -> None:
    """The beginning of the file, in pieces of 4 MB. An interrupted download starts again where it stopped."""
    import requests

    from remote import Remote

    end = BASE + layers * LAYER
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILE.open("ab") as file, requests.Session() as session:
        if file.tell() >= end:
            return
        remote = Remote(session, URL, "Pellav2")
        while (start := file.tell()) < end:
            size = min(4_000_000, end - start)
            file.write(remote.get(f"{start}-{start + size - 1}", size))
            file.flush()
            print(f"{file.tell() / 1e6:.0f} of {end / 1e6:.0f} MB", flush=True)


def tables(layer: int | None = None) -> dict:
    """The numbers of one layer, or of what comes before and after the layers, by name. pellav2.tables.json gives their places."""
    need = BASE if layer is None else BASE + (layer + 1) * LAYER
    if not FILE.exists() or FILE.stat().st_size < need:
        raise SystemExit(f"{FILE} is missing or too short. Add --download to fetch it ({need / 1e6:.0f} MB).")
    places, data, found = json.loads((HERE / "pellav2.tables.json").read_text(encoding="utf-8")), np.memmap(FILE, np.uint8, "r"), {}
    for name, (start, shape, kind, *step) in places["front" if layer is None else "layer"].items():
        if start >= BASE and layer is None:  # the end of the file: its numbers are in pellav2.decision.npz, see `published`
            continue
        start += (layer or 0) * LAYER
        x = np.frombuffer(data[start : start + int(np.prod(shape)) * np.dtype(kind).itemsize].tobytes(), kind).reshape(shape).astype(np.float32)
        found[name] = x * np.float32(step[0] if step else places["steps"][name][layer] if name in places["steps"] else 1)
    return found


def spectrum() -> tuple[np.ndarray, np.ndarray]:
    """What turns 25 ms of sound into 80 bands, as the Kaldi toolkit does: (514 filters of 400 samples, 257 x 80 weights).

    Removing the mean, reinforcing the treble, the window and the Fourier transform make one filter. The cosines and the
    logarithms come from mpmath, which PyTorch brings along: with those of the system, or with a product of matrices, the
    last digit depends on the computer, and the file of the model must be the same everywhere.
    """
    from math import fsum

    from mpmath import mp

    size, n, treble = 400, 512, 0.97
    with mp.workdps(30):
        turn = np.array([float(mp.cospi(mp.mpf(2 * i) / n)) for i in range(n)])
        window = np.array([float(mp.sinpi(mp.mpf(i) / (size - 1)) ** mp.mpf("1.7")) for i in range(size)])
        mel = [float(1127 * mp.log(1 + f / 700)) for f in (mp.mpf(20), mp.mpf(RATE) / 2, *(mp.mpf(i * RATE) / n for i in range(n // 2)))]
    angle = np.outer(np.arange(n // 2 + 1), np.arange(size))
    waves = np.concatenate([turn[angle % n], turn[(angle + n // 4) % n]]) * window  # the cosine, then the opposite of the sine
    mean = np.array([fsum(row) for row in waves])[:, None] * (1 - treble) / size
    waves[:, 0] *= 1 - treble
    waves[:, :-1] -= treble * waves[:, 1:]
    edges, at = mel[0] + (mel[1] - mel[0]) * (np.arange(82) / 81), np.array(mel[2:])[:, None]
    up, down = (at - edges[:-2]) / (edges[1:-1] - edges[:-2]), (edges[2:] - at) / (edges[2:] - edges[1:-1])
    return (waves - mean).astype(np.float32), np.pad(np.minimum(up, down).clip(0), ((0, 1), (0, 0))).astype(np.float32)


def rumble() -> np.ndarray:
    """The filter that removes what is below 20 Hz without delay, as one list of numbers: a Butterworth of order 2, forward then backward."""
    from mpmath import mp

    with mp.workdps(30):
        k = mp.tan(mp.pi * 20 / RATE)
        low = 1 + mp.sqrt(2) * k + k * k
        gain, one, two = float(1 / low), float(2 * (k * k - 1) / low), float((1 - mp.sqrt(2) * k + k * k) / low)
    x = [0.0] * (4 * REACH + 1)
    x[2 * REACH] = 1.0
    for _ in ("forward", "backward"):
        y = [0.0, 0.0]
        for older, old, now in zip([0.0, 0.0, *x], [0.0, *x], x):
            y.append(gain * (now - 2 * old + older) - one * y[-1] - two * y[-2])
        x = y[:1:-1]
    return np.array(x[REACH : 3 * REACH + 1], np.float32)


def front():
    """From the sound to what enters the first layer."""
    import torch
    from torch.nn import functional as F

    waves, bands = spectrum()
    given = tables()

    class Front(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, x in (("rumble", rumble()[None, None]), ("waves", waves[:, None]), ("bands", bands), ("scale", given["feature_projection.layer_norm.weight"]), ("shift", given["feature_projection.layer_norm.bias"]),
                            ("weight", given["feature_projection.projection.weight"].T), ("bias", given["feature_projection.projection.bias"])):
                self.register_buffer(name, torch.from_numpy(np.array(x)))

        def features(self, audio):
            x = F.conv1d((audio - audio.mean(1, keepdim=True)).unsqueeze(1), self.rumble, padding=REACH)
            x = F.conv1d(x[:, :, EDGE:-EDGE] * 32768, self.waves, stride=RATE // 100).transpose(1, 2)
            x = torch.log((x[..., :257] ** 2 + x[..., 257:] ** 2) @ self.bands + 1.1920929e-07)
            x = (x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True, unbiased=True) + 1e-7)
            return x[:, : x.shape[1] // 2 * 2].reshape(x.shape[0], -1, 160)

        def forward(self, audio):
            return F.layer_norm(self.features(audio), (160,), self.scale, self.shift) @ self.weight + self.bias

    return Front().eval()


def layer(number: int):
    """One layer of the network: a conformer, with the tables of the file."""
    import torch
    from torch.nn import functional as F

    given = tables(number)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name, x in given.items():
                name = name.replace(".", "_")
                self.register_buffer(name, torch.from_numpy(np.array(x if "depthwise" in name or x.ndim < 2 or "distance" in name else x.T)))
            far = torch.arange(FRAMES)[None] - torch.arange(FRAMES)[:, None]
            self.register_buffer("far", far.clamp(-64, 8) + 64)

        def norm(self, x, name):
            return F.layer_norm(x, (1024,), getattr(self, f"{name}_weight"), getattr(self, f"{name}_bias"))

        def times(self, x, name, bias=True):
            x = x @ getattr(self, f"{name}_weight")
            return x + getattr(self, f"{name}_bias") if bias else x

        def step(self, x, name):
            return x + 0.5 * self.times(F.silu(self.times(self.norm(x, f"{name}_layer_norm"), f"{name}_intermediate_dense")), f"{name}_output_dense")

        def attention(self, x):
            many, steps = x.shape[:2]
            q, k, v = (self.times(x, f"self_attn_linear_{one}").reshape(many, steps, 16, 64) for one in "qkv")
            near = self.self_attn_distance_embedding_weight[self.far[:steps, :steps]]  # (from, to, 64)
            place = torch.matmul(q.transpose(0, 1).reshape(steps, -1, 64), near.transpose(1, 2))  # one product for each moment
            place = place.reshape(steps, many, 16, steps).permute(1, 2, 0, 3)
            q, k, v = (one.transpose(1, 2) for one in (q, k, v))
            x = ((q @ k.transpose(2, 3) + place) / 8).softmax(-1) @ v
            return self.times(x.transpose(1, 2).reshape(many, steps, 1024), "self_attn_linear_out")

        def convolution(self, x):
            x = F.glu(self.times(self.norm(x, "conv_module_layer_norm"), "conv_module_pointwise_conv1", bias=False), dim=-1).transpose(1, 2)
            x = F.conv1d(F.pad(x, (30, 0)), self.conv_module_depthwise_conv_weight, groups=1024).transpose(1, 2)
            return self.times(F.silu(self.norm(x, "conv_module_depthwise_layer_norm")), "conv_module_pointwise_conv2", bias=False)

        def forward(self, x):
            x = self.step(x, "ffn1")
            x = x + self.attention(self.norm(x, "self_attn_layer_norm"))
            x = self.step(x + self.convolution(x), "ffn2")
            return self.norm(x, "final_layer_norm")

    return Layer().eval()


def pack(x: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of the file again, on 8 bits, in blocks of 32 for ONNX Runtime: (small, scales). Nothing is lost."""
    small = np.round(x / np.float32(step))
    if np.abs(small * np.float32(step) - x).max() > 1e-6:
        raise SystemExit("these numbers do not come from the file")
    return (small + 128).astype(np.uint8).reshape(len(x), -1, 32), np.full(x.size // 32, step, np.float32)


def convert(what: int | None, target: Path) -> None:
    """Write what comes before the layers, or one layer, as an ONNX file whose large tables stay on 8 bits."""
    import inspect

    import onnx
    import torch
    from onnx import helper, numpy_helper

    network, sound = (front(), torch.zeros(1, WINDOW)) if what is None else (layer(what), torch.zeros(1, FRAMES, 1024))
    older = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    names = ("audio", "heard") if what is None else ("x", "y")
    free = {name: {0: "batch", 1: "samples" if name == "audio" else "steps"} for name in names}
    with torch.no_grad():
        torch.onnx.export(network, (sound,), str(target), opset_version=17, input_names=names[:1], output_names=names[1:], dynamic_axes=free, **older)
    if what is None:
        return
    steps = {name.replace(".", "_"): step[what] for name, step in json.loads((HERE / "pellav2.tables.json").read_text(encoding="utf-8"))["steps"].items()}
    model = onnx.load(str(target))
    known = {table.name: table for table in model.graph.initializer}
    for node in model.graph.node:
        name = node.input[1] if node.op_type == "MatMul" else ""
        if name in steps:
            x = numpy_helper.to_array(known.pop(name))
            for end, table in zip((".small", ".scale"), pack(x.T, steps[name])):
                known[name + end] = numpy_helper.from_array(table, name + end)
            node.op_type, node.domain, node.input[:] = "MatMulNBits", "com.microsoft", [node.input[0], name + ".small", name + ".scale"]
            node.attribute.extend(helper.make_attribute(key, value) for key, value in (("K", x.shape[0]), ("N", x.shape[1]), ("bits", 8), ("block_size", 32), ("accuracy_level", 4)))
    del model.graph.initializer[:]
    model.graph.initializer.extend(known.values())
    model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.save(model, str(target))


def published(layers: int) -> dict:
    """The decision of Pellav2 itself, cut after some layers. It gives almost the same weight to every layer.

    A decision is a table of numbers, `weight`, that multiplies the average of what some layers hear, and one to add, `bias`.
    The score is positive for a real voice here; it is the opposite in the original.
    """
    numbers = np.load(HERE / "pellav2.decision.npz")
    share = np.exp(numbers["share"][: layers + 1])
    return {"layers": np.arange(layers + 1), "weight": -share[:, None] / share.sum() * numbers["weight"], "bias": -float(numbers["bias"][0])}


def join(layers: int, target: Path, decision: dict | None = None) -> None:
    """One file from the sound to the average of what each layer hears, or to two scores (synthetic, real) when a decision is given.

    The decisions made here (wide.py) first bring the numbers to the same scale, with `middle` and `spread`, and limit them.
    Then comes a weighted sum, or a small network when there is a table `ask`: see small.py. The averages that the decision
    starts from are given too, after the scores: the application learns new voices from them (voicecheck/lessons.py).
    """
    import onnx
    from onnx import helper, numpy_helper

    parts = [FILE.with_name("front.onnx"), *(FILE.with_name(f"layer{k}.onnx") for k in range(layers))]
    for what, part in zip((None, *range(layers)), parts):
        if not part.exists():  # a conversion that was stopped leaves nothing behind
            convert(what, part.with_suffix(".new"))
            part.with_suffix(".new").replace(part)
    whole, last, means = onnx.load(str(parts[0])), "heard", []
    graph = whole.graph
    del graph.output[:], graph.value_info[:]
    for k in range(layers + 1):
        if k:
            part = onnx.load(str(parts[k])).graph
            new = lambda name: last if name == "x" else f"{k}/{name}" if name else name  # noqa: B023, E731
            for node in part.node:
                node.input[:], node.output[:], node.name = [new(name) for name in node.input], [f"{k}/{name}" for name in node.output], node.name and f"{k}/{node.name}"
            for table in part.initializer:
                table.name = new(table.name)
            graph.node.extend(part.node)
            graph.initializer.extend(part.initializer)
            last = f"{k}/y"
        if decision is None or k in decision["layers"]:
            graph.node.append(helper.make_node("ReduceMean", [last], [f"mean {k}"], axes=[1], keepdims=int(decision is None)))
            means.append(f"mean {k}")
    if decision is None:
        graph.node.append(helper.make_node("Concat", means, ["means"], axis=1))
        output, shape = "means", ["batch", layers + 1, 1024]
    else:
        weight, bias = (np.asarray(decision[name]).ravel() / 2 for name in (("add", "add bias") if "ask" in decision else ("weight", "bias")))
        steps, tables = [], {"decision": np.stack([-weight, weight], 1), "add": np.concatenate([-bias, bias])}
        if "middle" in decision:
            steps, tables = [("Sub", "middle"), ("Div", "spread"), ("Clip", "low", "high")], tables | {"middle": decision["middle"].ravel(), "spread": decision["spread"].ravel(), "low": np.array(-8.0), "high": np.array(8.0)}
        if "ask" in decision:
            steps, tables = steps + [("MatMul", "ask"), ("Add", "ask bias"), ("Relu",)], tables | {"ask": decision["ask"].T, "ask bias": decision["ask bias"]}
        graph.node.append(helper.make_node("Concat", means, ["step 0"], axis=1))
        for i, (kind, *names) in enumerate((*steps, ("MatMul", "decision"), ("Add", "add"))):
            graph.node.append(helper.make_node(kind, [f"step {i}", *names], [f"step {i + 1}"]))
        graph.node.append(helper.make_node("Identity", [f"step {len(steps) + 2}"], ["scores"]))
        graph.initializer.extend(numpy_helper.from_array(np.asarray(x, np.float32), name) for name, x in tables.items())
        output, shape = "scores", ["batch", 2]
    graph.output.append(helper.make_tensor_value_info(output, onnx.TensorProto.FLOAT, shape))
    if decision is not None:
        graph.node.append(helper.make_node("Identity", ["step 0"], ["averages"]))
        graph.output.append(helper.make_tensor_value_info("averages", onnx.TensorProto.FLOAT, ["batch", 1024 * len(means)]))
    if not any(one.domain == "com.microsoft" for one in whole.opset_import):
        whole.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(whole, str(target))


# A window takes a third of a second, and a few windows of each voice teach as much as all of them: how many are heard.
SHARE = {"others": 4, "draw": {"draw": 1 / 6}, "called": {"others": 1 / 4, "draw": 1 / 8}}  # windows of each clip, or share of the windows by origin


def some(name: str, rows: list) -> np.ndarray:
    """The windows of a file that are heard. For the test, all but those of the voices kept for the training."""
    rng = np.random.default_rng(31)
    if name == "test":
        return np.array([i for i, row in enumerate(rows) if row["part"] != "train"])
    if name == "others":
        places = {}
        for i, row in enumerate(rows):
            places.setdefault(row["clip"], []).append(i)
        return np.sort(np.concatenate([rng.permutation(found)[: SHARE[name]] for found in places.values()]))
    chance = rng.random(len(rows))
    return np.flatnonzero([chance[i] < SHARE[name].get(row.get("from", name), 0) for i, row in enumerate(rows)])


def hear(name: str, ear: Path) -> None:
    """The average of what each layer hears, for some windows. A calculation that was stopped goes on where it was."""
    from features import session

    sound, rows = np.load(DATA / f"{name}.npy", mmap_mode="r"), json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    network, which, kept = session(ear), some(name, rows), DATA / f"{name}.pellav2.npy"
    np.save(DATA / f"{name}.pellav2.which.npy", which)
    if not kept.exists():
        np.save(kept, np.full((len(which), network.get_outputs()[0].shape[1], 1024), np.nan, np.float16))
    out = np.lib.format.open_memmap(kept, "r+")
    left, began = np.flatnonzero(np.isnan(out[:, 0, 0])), time.time()
    for done, i in enumerate(left, 1):
        out[i] = network.run(None, {"audio": sound[which[i]][None].astype(np.float32) / 32768})[0][0]
        if done % 200 == 0 or done == len(left):
            out.flush()
            print(f"{name}: {done}/{len(left)}  {done / (time.time() - began):.1f} windows/s", flush=True)


if __name__ == "__main__":
    gentle()
    options = argparse.ArgumentParser()
    options.add_argument("--layers", type=int, default=6)
    options.add_argument("--download", action="store_true", help="fetch the beginning of the file (147 MB for 6 layers) if it is not on this computer")
    options.add_argument("--hear", nargs="+", default=(), metavar="WINDOWS", help="others, draw, called, test")
    chosen = options.parse_args()
    if chosen.download:
        fetch(chosen.layers)
    target = DATA / f"pellav2.{chosen.layers}.onnx"
    if not target.exists():
        join(chosen.layers, target)
        print(f"{target}: {target.stat().st_size / 1e6:.0f} MB")
    for windows in chosen.hear:
        hear(windows, target)
