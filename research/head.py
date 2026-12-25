"""The decisions of the finished detectors, on top of the frozen networks.

    python research/head.py          # three times, each without one third of the voices; scores the test
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA, gentle  # noqa: E402

# The head names the kind of voice. Each way of making a synthetic voice leaves its own traces:
# asking for a single "synthetic" answer forces them into one direction and works less well.
KINDS = ("readers", "lectures", "neural", "piper", "installed", "copies")
# share of each kind of voice in the training
REAL = {"readers": 0.6, "lectures": 0.4}
FAKE = {"neural": 0.4, "piper": 0.2, "installed": 0.15, "copies": 0.25}

EARS = {"wave": "features", "whisper": "whisper"}  # the frozen networks, and the name of the file that holds what they heard
# A decision listens to some layers of one frozen network. It is made in one of two ways: `fit`, or `paint` when `soft` is given.
DECISIONS = {
    "wave": {"ears": {"wave": (0, 1, 2, 3)}},
    "wave, portraits": {"ears": {"wave": (2,)}, "soft": 0.8},
    "whisper": {"ears": {"whisper": (1,)}},
    "whisper, portraits": {"ears": {"whisper": (1,)}, "soft": 0.8},
}
# The answer of a detector is the sum of its decisions, see choose.py. "wave" is only there for the tables.
DETECTORS = {"compact": ("whisper", "whisper, portraits"), "wave": ("wave", "wave, portraits"), "large": tuple(DECISIONS)}


class Heard:
    """What the chosen layers of the frozen networks heard in each window: one line per window.

    `windows` is the name of one or several sets of windows, or what the networks have just heard: {ear: (windows, layers, numbers)}.
    """

    def __init__(self, windows: str | tuple | dict, ears: dict):
        if isinstance(windows, dict):
            sets = [windows]
        else:
            names = (windows,) if isinstance(windows, str) else windows
            sets = [{ear: np.load(DATA / f"{name}.{EARS[ear]}.npy", mmap_mode="r") for ear in ears} for name in names]
        counts = [len(next(iter(heard.values()))) for heard in sets]
        x, line = np.empty((sum(counts), sum(sets[0][ear].shape[2] * len(layers) for ear, layers in ears.items())), np.float16), 0
        for heard, count in zip(sets, counts):
            np.concatenate([heard[ear][:, layer] for ear, layers in ears.items() for layer in layers], axis=1, out=x[line : line + count], casting="same_kind")
            line += count
        self.x = torch.from_numpy(np.nan_to_num(x, copy=False))  # 16-bit floats
        self.size = self.x.shape[1]

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i) -> torch.Tensor:
        return self.x[torch.as_tensor(i)].float()


class Head(nn.Module):
    def __init__(self, size: int, inner: int = 128, drop: float = 0.4, names: tuple = KINDS):
        super().__init__()
        self.register_buffer("middle", torch.zeros(size))
        self.register_buffer("spread", torch.ones(size))
        self.body = nn.Sequential(nn.Dropout(drop), nn.Linear(size, inner), nn.ReLU(), nn.Dropout(drop), nn.Linear(inner, len(names)))
        self.real = [i for i, name in enumerate(names) if name in REAL]
        self.fake = [i for i, name in enumerate(names) if name not in REAL]

    def name(self, x):
        return self.body(((x - self.middle) / self.spread).clamp(-8, 8))

    def forward(self, x):
        """Logarithm of the odds that the voice is real."""
        y = self.name(x)
        return torch.logsumexp(y[:, self.real], 1) - torch.logsumexp(y[:, self.fake], 1)


def kinds(rows: list) -> np.ndarray:
    """readers, lectures, neural, piper, installed, or copies for the fakes made here from real voices. Test sentences are set aside."""
    return np.array(["aside" if row["part"] == "test" else "copies" if row["set"] in REAL and not row["real"] else row["set"] for row in rows])


def weights(kind: np.ndarray, chosen: np.ndarray, fake: dict = FAKE, real: dict = REAL) -> np.ndarray:
    w = np.zeros(len(kind), np.float32)
    for shares in (real, fake):
        there = {name: share for name, share in shares.items() if (chosen & (kind == name)).any()}
        for name, share in there.items():
            mask = chosen & (kind == name)
            w[mask] = share / sum(there.values()) / mask.sum()
    return w


def fit(x: Heard, kind: np.ndarray, shares: list, inner: int = 128, decay: float = 0.05, epochs: int = 8, seed: int = 0, drop: float = 0.4, mix: float = 0.4) -> list:
    """Several decisions trained side by side, one for each list of weights. Windows are drawn according to their weight."""
    torch.manual_seed(seed)
    many, size, kept = len(shares), 256, 1 - drop
    used = np.flatnonzero(np.any(shares, axis=0))
    y = F.one_hot(torch.tensor([KINDS.index(name) for name in kind[used]]), len(KINDS)).float()
    p = torch.from_numpy(np.stack([w[used] / w.sum() for w in shares])).float()
    middle, square = torch.zeros(many, x.size), torch.zeros(many, x.size)
    for part in torch.arange(len(used)).split(2000):
        rows = x[used[part.numpy()]]
        middle += p[:, part] @ rows
        square += p[:, part] @ rows**2
    spread = torch.sqrt((square - middle**2).clamp(min=0)) + 1e-4
    sizes = ((many, inner, x.size), (many, 1, inner), (many, len(KINDS), inner), (many, 1, len(KINDS)))
    numbers = [((torch.rand(shape) * 2 - 1) / (x.size if k < 2 else inner) ** 0.5).requires_grad_() for k, shape in enumerate(sizes)]
    chance = (torch.rand(1 << 24) < kept).float() / kept  # which numbers are forgotten: drawn once, read from random places

    def forget(a):
        start = int(torch.randint(len(chance) - a.shape[-1] * a.shape[-2] * 2, ()))
        lines = [chance[start + int(s) :][: a[0].numel()].view(a.shape[1:]) for s in torch.randint(a[0].numel(), (many,))]
        return a * torch.stack(lines)

    steps = epochs * (int((np.stack(shares) > 0).sum(1).max()) // size)
    settings = torch.optim.AdamW(numbers, lr=1e-3, weight_decay=decay)
    pace = torch.optim.lr_scheduler.OneCycleLR(settings, 1.5e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.multinomial(p, size, replacement=True)
        a, goal = ((x[used[i.flatten().numpy()]].view(many, size, -1) - middle[:, None]) / spread[:, None]).clamp(-8, 8), y[i]
        part = torch.distributions.Beta(mix, mix).sample((many, size, 1))  # mix pairs of windows
        j = torch.randperm(size)
        a, goal = torch.lerp(a[:, j], a, part), torch.lerp(goal[:, j], goal, part)
        a = torch.relu(torch.baddbmm(numbers[1], forget(a), numbers[0].transpose(1, 2)))
        a = torch.baddbmm(numbers[3], forget(a), numbers[2].transpose(1, 2))
        loss = -(goal * torch.log_softmax(a, -1)).sum(-1).mean(1).sum()
        settings.zero_grad()
        loss.backward()
        settings.step()
        pace.step()
    found = []
    for k in range(many):
        head = Head(x.size, inner, drop)
        head.load_state_dict({"middle": middle[k], "spread": spread[k], "body.1.weight": numbers[0][k].detach(), "body.1.bias": numbers[1][k, 0].detach(),
                              "body.4.weight": numbers[2][k].detach(), "body.4.bias": numbers[3][k, 0].detach()})
        found.append(head.eval())
    return found


class Portraits(nn.Module):
    """A simpler decision: one average portrait for each kind of voice, and the same freedom around all of them.

    The odds of each kind follow from the distance to its portrait (linear discriminant analysis). They are
    about ten times larger than those of the network above, hence the division.
    """

    def __init__(self, size: int):
        super().__init__()
        for name, shape in (("middle", (size,)), ("spread", (size,)), ("weight", (len(KINDS), size)), ("bias", (len(KINDS),))):
            self.register_buffer(name, torch.zeros(shape))
        self.real, self.fake = ([i for i, name in enumerate(KINDS) if (name in REAL) == wanted] for wanted in (True, False))

    def forward(self, x):
        y = F.linear(((x - self.middle) / self.spread).clamp(-8, 8), self.weight, self.bias)
        return (torch.logsumexp(y[:, self.real], 1) - torch.logsumexp(y[:, self.fake], 1)) / 10


def paint(x: Heard, kind: np.ndarray, shares: list, soft: float = 0.8) -> list:
    """`soft` replaces that share of the measured freedom by the same one in every direction."""
    found = []
    for w in shares:
        used = np.flatnonzero(w)
        p, z = torch.from_numpy(w[used] / w[used].sum()).float(), x[used]
        head = Portraits(x.size)
        head.middle.copy_(p @ z)
        head.spread.copy_(torch.sqrt((p @ z**2 - head.middle**2).clamp(min=0)) + 1e-4)
        z = ((z - head.middle) / head.spread).clamp(-8, 8)
        who = torch.tensor([KINDS.index(name) for name in kind[used]])
        portraits = torch.zeros(len(KINDS), x.size)
        for k in range(len(KINDS)):
            if (who == k).any():
                portraits[k] = p[who == k] @ z[who == k] / p[who == k].sum()
        z -= portraits[who]
        freedom = z.T @ (z * p[:, None])
        freedom = (1 - soft) * freedom + soft * freedom.trace() / x.size * torch.eye(x.size)
        head.weight.copy_(torch.linalg.solve(freedom, portraits.T).T)
        head.bias.copy_(-0.5 * (head.weight * portraits).sum(1))
        head.bias[[not (who == k).any() for k in range(len(KINDS))]] = -1e4  # kinds that were left out
        found.append(head.eval())
    return found


def score(head: nn.Module, x: Heard, chosen: np.ndarray | None = None) -> np.ndarray:
    chosen = np.arange(len(x)) if chosen is None else chosen
    with torch.inference_mode():
        return np.concatenate([head(x[part]).numpy() for part in np.array_split(chosen, len(chosen) // 1000 + 1)])


class Committees(nn.Module):
    """A frozen network and the decisions of the three committees. The application expects two scores: synthetic, real.

    `heads` are the decisions of each committee, by name (see DECISIONS); their answers are added, then averaged.
    """

    def __init__(self, ear: nn.Module, heads: list):
        super().__init__()
        self.ear, self.names = ear, list(heads[0])
        self.heads = nn.ModuleList(committee[name] for name in self.names for committee in heads)
        self.layers = [next(iter(DECISIONS[name]["ears"].values())) for name in self.names]

    def forward(self, audio):
        from backbone import describe

        heard = self.ear(audio)
        described = {layer: describe(heard[layer]) for layer in sorted({layer for layers in self.layers for layer in layers})}
        many = len(self.heads) // len(self.names)
        score = sum(head(torch.cat([described[layer] for layer in self.layers[i // many]], 1)) for i, head in enumerate(self.heads)) / many
        return torch.stack([-score / 2, score / 2], dim=1)


ENGINES = ("neural", "piper", "installed", "copies")
# Training windows of each committee: the rule of PROTOCOL.md kept the varied ones for the third only, see choose.py
WINDOWS = {0: ("draw",), 1: ("draw",), 2: ("draw", "varied")}
# what is left out of the training in each experiment
EXPERIMENTS = {"all engines": (), **{f"without {name}": (name,) for name in (*ENGINES, *REAL)}, "copies only": ("neural", "piper", "installed")}


def learn(k: int) -> tuple:
    """Every decision of every experiment, trained without fold k. The test and fold k are then scored."""
    gentle()
    torch.set_num_threads(4)
    rows = [json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")) for name in WINDOWS[k]]
    count, rows = len(rows[0]), sum(rows, [])
    kind, fold = kinds(rows), np.array([row["fold"] for row in rows])
    shares = [weights(kind, fold != k, *({name: share for name, share in all.items() if name not in out} for all in (FAKE, REAL))) for out in EXPERIMENTS.values()]
    states, test, left = {}, {}, {}
    for name, settings in DECISIONS.items():
        ears, others = settings["ears"], {key: value for key, value in settings.items() if key != "ears"}
        x, seen = Heard(WINDOWS[k], ears), Heard("test", ears)
        # as many steps whatever the number of windows
        heads = paint(x, kind, shares, **others) if others else fit(x, kind, shares, epochs=8 // len(WINDOWS[k]))
        states[name], left[name] = heads[0].state_dict(), score(heads[0], x, np.flatnonzero(fold[:count] == k))
        test[name] = np.stack([score(head, seen) for head in heads])
    return states, test, left


def rebuild(name: str, state: dict) -> nn.Module:
    """A decision, from its numbers."""
    head = Portraits(len(state["middle"])) if "soft" in DECISIONS[name] else Head(len(state["middle"]))
    head.load_state_dict(state)
    return head.eval()


def load() -> dict:
    """The decisions trained without each fold."""
    return {k: {name: rebuild(name, state) for name, state in states.items()} for k, states in torch.load(DATA / "heads.pt", weights_only=True).items()}


def answer(detector: str, heads: dict, heard: dict) -> np.ndarray:
    """Scores of a detector for new windows, from what the frozen networks heard in them."""
    return sum(score(heads[name], Heard(heard, DECISIONS[name]["ears"])) for name in DETECTORS[detector])


def main() -> None:
    began = time.time()
    with ProcessPoolExecutor(3) as pool:
        states, test, left = zip(*pool.map(learn, range(3)))
    torch.save(dict(enumerate(states)), DATA / "heads.pt")
    fold = np.array([row["fold"] for row in json.loads((DATA / "draw.json").read_text(encoding="utf-8"))])
    place = np.array([row["fold"] for row in json.loads((DATA / "test.json").read_text(encoding="utf-8"))])
    for detector, names in DETECTORS.items():
        # training windows, each scored by the decisions that never heard its voice: they set the thresholds
        out = np.empty(len(fold), np.float32)
        for k in range(3):
            out[fold == k] = sum(left[k][name] for name in names)
        np.save(DATA / f"draw.{detector}.npy", out)
        # the same for the test; the videos belong to no fold, they take the average of the three
        scores = np.stack([sum(test[k][name] for name in names) for k in range(3)])  # (folds, experiments, windows)
        scores = np.where(place < 0, scores.mean(0), scores[np.maximum(place, 0), :, np.arange(len(place))].T)
        np.savez(DATA / f"scores.{detector}.npz", **dict(zip(EXPERIMENTS, scores)))
    print(f"done in {time.time() - began:.0f} s")


if __name__ == "__main__":
    gentle()
    main()
