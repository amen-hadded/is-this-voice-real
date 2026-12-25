"""A network of 0.6 million numbers, trained from nothing on a laptop processor.

    python research/from_zero.py train 0                   # leaves the voices of fold 0 out; same for 1 and 2
    python research/from_zero.py train 0 --without neural  # leaves a whole engine out too
    python research/from_zero.py score                     # scores each test window with the network that never heard its voice

It was the small model of the application until the ear of Whisper did better. It stays as a comparison:
what can be learnt without any network trained by others? Like the other detectors it names the kind of
voice, then adds up the real and the synthetic kinds.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, gentle  # noqa: E402
from head import KINDS, REAL, kinds  # noqa: E402
from measure import eer  # noqa: E402

FFT, HOP = 512, 256
PASS = 16000  # new windows between two reports


class Block(nn.Module):
    def __init__(self, inside: int, outside: int, step: int):
        super().__init__()
        self.norm1, self.norm2 = nn.BatchNorm2d(inside), nn.BatchNorm2d(outside)
        self.conv1 = nn.Conv2d(inside, outside, 3, step, 1, bias=False)
        self.conv2 = nn.Conv2d(outside, outside, 3, 1, 1, bias=False)
        self.skip = nn.Conv2d(inside, outside, 1, step, bias=False) if step > 1 or inside != outside else nn.Identity()

    def forward(self, x):
        y = self.conv1(F.relu(self.norm1(x)))
        return self.skip(x) + self.conv2(F.relu(self.norm2(y)))


class FromZero(nn.Module):
    """Spectrogram, one convolution, six blocks of two with shortcuts, then an average that chooses its moments."""

    def __init__(self, sizes=(16, 24, 48, 96), inner: int = 128):
        super().__init__()
        a, b, c, d = sizes
        self.first = nn.Conv2d(2, a, 5, 2, 2, bias=False)
        self.blocks = nn.Sequential(Block(a, b, 2), Block(b, b, 1), Block(b, c, 2), Block(c, c, 1), Block(c, d, 2), Block(d, d, 1), nn.BatchNorm2d(d), nn.ReLU())
        self.join = nn.Sequential(nn.Conv1d(d * FFT // 32, inner, 1), nn.BatchNorm1d(inner), nn.ReLU(), nn.Dropout(0.2))
        self.look = nn.Sequential(nn.Conv1d(inner, 32, 1), nn.Tanh(), nn.Conv1d(32, inner, 1))
        self.end = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * inner, len(KINDS)))
        window = torch.hann_window(FFT)
        turn = 2 * np.pi * torch.arange(FFT)[None] * torch.arange(1, FFT // 2 + 1)[:, None] / FFT
        self.register_buffer("wave", (torch.cat([torch.cos(turn), torch.sin(turn)]) * window)[:, None].float(), persistent=False)

    def picture(self, audio):
        """Two views of the logarithm of the spectrum: as it is, and without its average colour."""
        audio = audio / torch.sqrt((audio**2).mean(1, keepdim=True) + 1e-9)
        parts = F.conv1d(audio[:, None], self.wave, stride=HOP)
        power = parts[:, : FFT // 2] ** 2 + parts[:, FFT // 2 :] ** 2
        level = torch.log(power + 1e-3)
        flat = level - level.mean(2, keepdim=True)
        return torch.stack([level / 4, flat / 2], dim=1)

    def decide(self, picture):
        x = self.blocks(self.first(picture))
        x = self.join(x.flatten(1, 2))
        weight = torch.softmax(self.look(x), dim=2)
        mean = (weight * x).sum(2)
        spread = torch.sqrt(((weight * x**2).sum(2) - mean**2).clamp(min=1e-5))
        return self.end(torch.cat([mean, spread], dim=1))

    def forward(self, audio):
        """Logarithm of the odds that the voice is real."""
        y = self.decide(self.picture(audio))
        return torch.logsumexp(y[:, : len(REAL)], 1) - torch.logsumexp(y[:, len(REAL) :], 1)


def hide(picture, rng):
    """Hide a few bands and moments, so that no single detail is enough to decide."""
    for i in range(len(picture)):
        for size, axis in ((40, 1), (40, 1), (50, 2)):
            width = int(rng.integers(0, size))
            start = int(rng.integers(0, picture.shape[axis + 1] - width))
            if axis == 1:
                picture[i, :, start : start + width] = 0
            else:
                picture[i, :, :, start : start + width] = 0
    return picture


def train(left_out: str, passes: int, threads: int, without: str = "", first: int = 0, size: int = 32) -> None:
    from draw import SHARES, Pool, batches

    name = f"{left_out}-{without}" if without else left_out
    shares = {key: share for key, share in SHARES.items() if key[0] != without}

    torch.set_num_threads(threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    folds = [k for k in range(3) if str(k) != left_out]
    # windows of the voices left out, only to follow the training: its length is fixed in advance
    rows = json.loads((DATA / "draw.json").read_text(encoding="utf-8"))
    kind, fold = kinds(rows), np.array([row["fold"] for row in rows])
    look = np.flatnonzero(~np.isin(fold, folds) & np.isin(kind, ("readers", "neural")))[:1000]
    sound, kind = np.load(DATA / "draw.npy", mmap_mode="r")[look], kind[look]
    network = FromZero().to(memory_format=torch.channels_last)  # faster on a processor
    each = PASS // size
    settings = torch.optim.AdamW(network.parameters(), lr=2e-3, weight_decay=0.02)
    pace = torch.optim.lr_scheduler.OneCycleLR(settings, 3e-3, total_steps=each * passes, pct_start=0.15)
    if first:  # go on from saved weights, with other windows
        network.load_state_dict(torch.load(DATA / f"zero.{name}.pt", weights_only=True))
        for _ in range(first * each):
            pace.step()
    began, total = time.time(), 0.0
    network.train()
    for step, (x, about) in enumerate(batches(Pool(folds, shares), each * (passes - first), size, seed=20 + first, threads=2), 1):
        answer = torch.tensor([KINDS.index(name) for name in kinds(about)])
        goal = F.one_hot(answer, len(KINDS)).float() * 0.94 + 0.01
        with torch.no_grad():
            picture = hide(network.picture(torch.from_numpy(x)), rng)
            part = float(rng.beta(0.3, 0.3))  # mix pairs of windows
            other = torch.from_numpy(rng.permutation(size))
            picture, goal = part * picture + (1 - part) * picture[other], part * goal + (1 - part) * goal[other]
        loss = F.cross_entropy(network.decide(picture.contiguous(memory_format=torch.channels_last)), goal)
        settings.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 5)
        settings.step()
        pace.step()
        total += loss.item()
        if step % each == 0:
            torch.save(network.state_dict(), DATA / f"zero.{name}.pt")
            text = f"without {name}: pass {first + step // each}/{passes}, loss {total / each:.3f}, {step * size / (time.time() - began):.0f} windows/s"
            if len(look):
                network.eval()
                with torch.inference_mode():
                    s = np.concatenate([network(torch.from_numpy(part.astype(np.float32) / 32768)).numpy() for part in np.array_split(sound, 30)])
                text += f", error on fold {left_out}: {100 * eer(s[kind == 'readers'], s[kind == 'neural']):.1f} %"
                network.train()
            print(text, flush=True)
            total = 0.0


def load(name: str) -> FromZero:
    network = FromZero()
    network.load_state_dict(torch.load(DATA / f"zero.{name}.pt", weights_only=True))
    return network.eval()


def score() -> None:
    rows = json.loads((DATA / "test.json").read_text(encoding="utf-8"))
    sound = np.load(DATA / "test.npy", mmap_mode="r")
    fold = np.array([row["fold"] for row in rows])
    out = np.zeros((3, len(rows)), np.float32)
    with torch.inference_mode():
        for k in range(3):
            network, mine = load(str(k)), np.flatnonzero((fold == k) | (fold < 0))
            for i in np.array_split(mine, len(mine) // 32 + 1):
                out[k, i] = network(torch.from_numpy(sound[i].astype(np.float32) / 32768)).numpy()
        np.savez(DATA / "scores.zero.npz", **{"all engines": np.where(fold < 0, out.mean(0), out[np.maximum(fold, 0), np.arange(len(rows))])})
        # training windows, each by the network that left it out: they set the thresholds
        rows = json.loads((DATA / "draw.json").read_text(encoding="utf-8"))
        sound, fold = np.load(DATA / "draw.npy", mmap_mode="r"), np.array([row["fold"] for row in rows])
        out = np.zeros(len(rows), np.float32)
        for k in range(3):
            network, mine = load(str(k)), np.flatnonzero(fold == k)
            for i in np.array_split(mine, len(mine) // 32 + 1):
                out[i] = network(torch.from_numpy(sound[i].astype(np.float32) / 32768)).numpy()
        np.save(DATA / "draw.zero.npy", out)


if __name__ == "__main__":
    gentle()
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("step", choices=("train", "score"))
    options.add_argument("left_out", nargs="?", default="0", choices=("0", "1", "2"))
    options.add_argument("--without", default="", choices=("neural", "piper", "installed"))
    options.add_argument("--passes", type=int, default=12, help="16,000 new windows each")
    options.add_argument("--after", type=int, default=0, metavar="PASS", help="go on from the weights saved after this pass")
    options.add_argument("--threads", type=int, default=8)
    chosen = options.parse_args()
    if chosen.step == "train":
        train(chosen.left_out, chosen.passes, chosen.threads, chosen.without, chosen.after)
    else:
        score()
