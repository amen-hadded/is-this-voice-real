"""A published decision that listens through the same ear as XL: the co-trained detector of Codecfake.

    python research/codecfake.py --download   # 1.9 MB, from the authors' repository; writes codecfake.onnx
    python research/codecfake.py hear others  # what it says of the windows of others.npy

Xie et al. (2024, arXiv 2405.04880) froze XLS-R 300M, kept what its fifth layer hears, and trained on top of it a
small graph network of the AASIST family (Jung et al., 2022), with ASVspoof 2019 and more than 700,000 clips rebuilt
by seven neural codecs. XL already computes that layer, so this second opinion would cost it 0.45 million numbers. Added
to XL it brought nothing (see PROTOCOL.md). It now stands for light published detectors in the second examination, exam2.py.

The authors published no licence. Their file is therefore fetched from their repository, never copied here.
It is a pickle, a format that can run code: it is opened by a reader that knows how to rebuild numbers and nothing else.
"""

import argparse
import hashlib
import json
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, gentle  # noqa: E402

URL = "https://raw.githubusercontent.com/xieyuankun/Codecfake/72c32e2840eef95fbeade349425fa9c5391fa11e/pretrained_model/cotrain_w2v2aasist_CSAM/anti-spoofing_feat_model.pt"
SHA256 = "86876e2c0eb98d6e60ecf2f1139112206adf47b1562aee72530d0c22e04c644a"
FILE = DATA / "codecfake" / "cotrain.pt"
LAYER = 5  # the layer of XLS-R it listens to


def fetch() -> None:
    import requests

    from get_data import CONNECTION, note, reserve

    if FILE.exists():
        return
    reserve(1_920_000)
    content = requests.get(URL, timeout=60).content
    note("Codecfake, co-trained decision", len(content) + CONNECTION)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit("this is not the expected file, it was not kept")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(content)


class Part:
    """Stands for any piece of the network of the authors: it only keeps what the file says of it."""

    def __init__(self, *_):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


def numbers() -> dict:
    """The tables of the published network, by name. No code of the file is ever run."""
    if hashlib.sha256(FILE.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{FILE} is not the expected file")
    archive = zipfile.ZipFile(FILE)
    root = archive.namelist()[0].split("/")[0]
    kinds = {"FloatStorage": np.float32, "LongStorage": np.int64}

    def tensor(storage, offset, size, stride, *_):
        return np.lib.stride_tricks.as_strided(storage[offset:], size, [step * storage.itemsize for step in stride]).copy()

    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch" and name in kinds:
                return kinds[name]
            known = {"_rebuild_tensor_v2": tensor, "_rebuild_parameter": lambda data, *_: data, "OrderedDict": dict, "set": set}
            if name in known and module in ("torch._utils", "collections", "__builtin__", "builtins"):
                return known[name]
            if module == "model" or module.startswith("torch.nn.modules."):
                return Part
            raise pickle.UnpicklingError(f"refused: {module}.{name}")

        def persistent_load(self, about):
            _, kind, key, *_ = about
            return np.frombuffer(archive.read(f"{root}/data/{key}"), kind)

    found = {}

    def walk(part, name: str) -> None:
        for some in (part._parameters, part._buffers):
            found.update({name + key: value for key, value in some.items() if value is not None})
        for key, inside in part._modules.items():
            walk(inside, f"{name}{key}.")

    walk(Reader(archive.open(f"{root}/data.pkl")).load(), "")
    return found


class Graph(nn.Module):
    """Every node listens to all the others."""

    def __init__(self, size: int, out: int):
        super().__init__()
        self.att_proj, self.proj_with_att, self.proj_without_att = (nn.Linear(size, out) for _ in range(3))
        self.att_weight, self.bn = nn.Parameter(torch.randn(out, 1)), nn.BatchNorm1d(out)

    def forward(self, x):
        x = F.dropout(x, 0.2, self.training)
        links = ((torch.tanh(self.att_proj(x.unsqueeze(2) * x.unsqueeze(1))) @ self.att_weight).squeeze(-1) / 2).softmax(-1)
        x = self.proj_with_att(links @ x) + self.proj_without_att(x)
        return F.selu(self.bn(x.transpose(1, 2)).transpose(1, 2))


class Mixed(nn.Module):
    """The same between two kinds of nodes, moments and pitches, with one more node that listens to all of them."""

    def __init__(self, size: int, out: int):
        super().__init__()
        self.proj_type1, self.proj_type2 = nn.Linear(size, size), nn.Linear(size, size)
        for name in ("att_proj", "att_projM", "proj_with_att", "proj_without_att", "proj_with_attM", "proj_without_attM"):
            setattr(self, name, nn.Linear(size, out))
        for name in ("11", "22", "12", "M"):
            setattr(self, f"att_weight{name}", nn.Parameter(torch.randn(out, 1)))
        self.bn = nn.BatchNorm1d(out)

    def forward(self, a, b, master):
        n = a.shape[1]
        x = F.dropout(torch.cat([self.proj_type1(a), self.proj_type2(b)], 1), 0.2, self.training)
        pairs = torch.tanh(self.att_proj(x.unsqueeze(2) * x.unsqueeze(1)))
        above = torch.cat([pairs[:, :n, :n] @ self.att_weight11, pairs[:, :n, n:] @ self.att_weight12], 2)
        below = torch.cat([pairs[:, n:, :n] @ self.att_weight12, pairs[:, n:, n:] @ self.att_weight22], 2)
        links = (torch.cat([above, below], 1).squeeze(-1) / 100).softmax(-1)
        heard = ((torch.tanh(self.att_projM(x * master)) @ self.att_weightM) / 100).softmax(1).transpose(1, 2) @ x
        master = self.proj_with_attM(heard) + self.proj_without_attM(master)
        x = self.proj_with_att(links @ x) + self.proj_without_att(x)
        x = F.selu(self.bn(x.transpose(1, 2)).transpose(1, 2))
        return x[:, :n], x[:, n:], master


class Keep(nn.Module):
    """Keep the more useful half of the nodes."""

    def __init__(self, size: int):
        super().__init__()
        self.proj = nn.Linear(size, 1)

    def forward(self, x):
        use = torch.sigmoid(self.proj(F.dropout(x, 0.3, self.training)))
        best = use.topk(max(x.shape[1] // 2, 1), dim=1).indices
        return (x * use).gather(1, best.expand(-1, -1, x.shape[2]))


class Block(nn.Module):
    def __init__(self, a: int, b: int, first: bool):
        super().__init__()
        self.conv1, self.bn2 = nn.Conv2d(a, b, (2, 3), padding=(1, 1)), nn.BatchNorm2d(b)
        self.conv2 = nn.Conv2d(b, b, (2, 3), padding=(0, 1))
        if not first:
            self.bn1 = nn.BatchNorm2d(a)  # in the file, but the original network never uses its result
        self.conv_downsample = nn.Conv2d(a, b, (1, 3), padding=(0, 1)) if a != b else nn.Identity()

    def forward(self, x):
        return self.conv2(F.selu(self.bn2(self.conv1(x)))) + self.conv_downsample(x)


class Decision(nn.Module):
    """From what a layer hears (windows, moments, 1024) to 160 numbers and two scores: real, synthetic."""

    def __init__(self):
        super().__init__()
        self.LL, self.first_bn, self.first_bn1 = nn.Linear(1024, 128), nn.BatchNorm2d(1), nn.BatchNorm2d(64)
        sizes = ((1, 32), (32, 32), (32, 64), (64, 64), (64, 64), (64, 64))
        self.encoder = nn.Sequential(*(nn.Sequential(Block(a, b, first=i == 0)) for i, (a, b) in enumerate(sizes)))
        self.attention = nn.Sequential(nn.Conv2d(64, 128, 1), nn.SELU(), nn.BatchNorm2d(128), nn.Conv2d(128, 64, 1))
        self.pos_S, self.master1, self.master2 = nn.Parameter(torch.randn(1, 42, 64)), nn.Parameter(torch.randn(1, 1, 64)), nn.Parameter(torch.randn(1, 1, 64))
        self.GAT_layer_S, self.GAT_layer_T, self.pool_S, self.pool_T = Graph(64, 64), Graph(64, 64), Keep(64), Keep(64)
        for i in "12":
            setattr(self, f"HtrgGAT_layer_ST{i}1", Mixed(64, 32))
            setattr(self, f"HtrgGAT_layer_ST{i}2", Mixed(32, 32))
            setattr(self, f"pool_hS{i}", Keep(32))
            setattr(self, f"pool_hT{i}", Keep(32))
        self.out_layer = nn.Linear(160, 2)

    def forward(self, heard):
        return self.judge(self.LL(heard))

    def judge(self, x):
        x = F.selu(self.first_bn(F.max_pool2d(x.transpose(1, 2).unsqueeze(1), 3)))
        x = F.selu(self.first_bn1(self.encoder(x)))
        weight = self.attention(x)
        pitches = self.pool_S(self.GAT_layer_S((x * weight.softmax(-1)).sum(-1).transpose(1, 2) + self.pos_S))
        moments = self.pool_T(self.GAT_layer_T((x * weight.softmax(-2)).sum(-2).transpose(1, 2)))
        found = []
        for i in "12":
            t, s, master = getattr(self, f"HtrgGAT_layer_ST{i}1")(moments, pitches, getattr(self, f"master{i}"))
            s, t = getattr(self, f"pool_hS{i}")(s), getattr(self, f"pool_hT{i}")(t)
            more = getattr(self, f"HtrgGAT_layer_ST{i}2")(t, s, master)
            found.append([F.dropout(a + b, 0.2, self.training) for a, b in zip((t, s, master), more)])
        t, s, master = (torch.maximum(a, b) for a, b in zip(*found))
        last = torch.cat([t.abs().amax(1), t.mean(1), s.abs().amax(1), s.mean(1), master.squeeze(1)], 1)
        return last, self.out_layer(F.dropout(last, 0.5, self.training))


def decision() -> Decision:
    network = Decision()
    network.load_state_dict({name: torch.from_numpy(np.array(x)) for name, x in numbers().items()}, strict=True)
    return network.eval()


def graft(ear: Path, target: Path) -> None:
    """Plug the decision on the ONNX file of the ear, where its fifth layer ends.

    The output, `second`: the 160 numbers of the last layer, then the score, positive for a real voice.
    """
    import inspect

    import onnx
    from onnx import compose, helper, utils

    class Told(nn.Module):
        def __init__(self):
            super().__init__()
            self.decision = decision()

        def forward(self, heard):
            last, scores = self.decision(heard)
            return torch.cat([last, scores[:, :1] - scores[:, 1:]], 1)

    older = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    small = target.with_suffix(".decision.onnx")
    torch.onnx.export(Told().eval(), (torch.randn(2, 201, 1024),), str(small), opset_version=17, input_names=["heard"], output_names=["second"],
                      dynamic_axes={"heard": {0: "batch"}, "second": {0: "batch"}}, **older)
    end = f"/ear/layers.{LAYER - 1}/Add_1_output_0"
    model = onnx.load(str(ear))
    model.graph.output.append(helper.make_tensor_value_info(end, onnx.TensorProto.FLOAT, ["batch", 201, 1024]))
    whole = compose.merge_models(model, compose.add_prefix(onnx.load(str(small)), "second/"), [(end, "second/heard")])
    onnx.save(utils.Extractor(whole).extract_model(["audio"], ["second/second"]), str(target))
    small.unlink()


def hear(name: str, network: Path) -> None:
    """What the decision says of the windows of a file: (windows, 161), empty lines for those that were not heard.

    One window in three is enough for our own voices. A calculation that was stopped goes on where it was.
    """
    from features import session

    sound, rows = np.load(DATA / f"{name}.npy", mmap_mode="r"), json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    wanted = np.array([name == "test" or row.get("from", name) == "others" for row in rows]) | (np.random.default_rng(31).random(len(rows)) < 1 / 3)
    kept, second = DATA / f"{name}.codecfake.npy", session(network)
    if not kept.exists():
        np.save(kept, np.full((len(rows), 161), np.nan, np.float32))
    out = np.lib.format.open_memmap(kept, "r+")
    left, began = np.flatnonzero(wanted & np.isnan(out[:, -1])), time.time()
    for done, i in enumerate(left, 1):
        out[i] = second.run(None, {"audio": sound[i : i + 1].astype(np.float32) / 32768})[0][0]
        if done % 400 == 0 or done == len(left):
            out.flush()
            print(f"{name}: {done}/{len(left)}  {done / (time.time() - began):.1f} windows/s", flush=True)


if __name__ == "__main__":
    gentle()
    torch.set_num_threads(4)
    options = argparse.ArgumentParser()
    options.add_argument("--download", action="store_true", help="fetch the published decision (1.9 MB) if it is not on this computer")
    options.add_argument("hear", nargs="*", help="hear, then the names of the windows to score")
    chosen = options.parse_args()
    if chosen.download:
        fetch()
    target = DATA / "codecfake.onnx"
    if not target.exists():
        graft(DATA / "xlsr7.light.onnx", target)
        print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")
    for name in chosen.hear[1:]:
        hear(name, target)
