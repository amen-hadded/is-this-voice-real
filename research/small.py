"""How Max decides from what its own ear hears: a small network in place of a weighted sum.

A weighted sum asks one question about every voice. What it gained on the engines of 2025 and 2026, it lost on the older
ones. This network asks 384 questions about three layers together, then adds up the answers. Each committee has its own.

`train` needs PyTorch. `answers` does not: the application and the measures only multiply tables.
"""

import numpy as np

INNER = 384  # questions
STEPS, BATCH = 2500, 256  # how many times the network is corrected, and windows seen each time
FORGET = 0.2  # share of the numbers hidden at each step, so that no answer hangs on a few of them
MIXED = 0.4  # pairs of windows are mixed, in proportions drawn from a beta law with this parameter
PAIRED = 0.5  # how often a window that has a twin is mixed with it: between the two, only what a machine leaves in a voice changes
PACE, DECAY = 2e-3, 0.05
SURE = 0.95  # the network is never asked to be more certain than this


def train(heard: np.ndarray, real: np.ndarray, chance: np.ndarray, seed: int = 0, steps: int = STEPS, inner: int = INNER, twin: np.ndarray | None = None) -> dict:
    """The tables of a network that tells real voices, whose answer is above 0, from synthetic ones.

    `heard` holds what the ear heard in each window, already on the same scale: (windows, layers, numbers). `chance` tells
    how often each window is drawn, and `twin` where its twin is, or -1 (see twins.py). All that is random comes from
    `seed`, so several networks can learn at the same time.
    """
    import torch
    import torch.nn.functional as F

    random, used = np.random.default_rng(seed), np.flatnonzero(chance)
    size, limits = int(np.prod(heard.shape[1:])), np.cumsum(chance[used] / chance[used].sum())

    def table(*shape: int, of: int) -> torch.Tensor:
        return torch.from_numpy(random.uniform(-1, 1, shape).astype(np.float32) / of**0.5).requires_grad_()

    def forget(x: torch.Tensor) -> torch.Tensor:
        kept = np.frombuffer(random.bytes(x.numel()), np.uint8).reshape(x.shape) >= FORGET * 256
        return x * torch.from_numpy(kept) / (1 - FORGET)

    ask, ask_bias, add, add_bias = tables = table(inner, size, of=size), table(inner, of=size), table(inner, of=inner), table(1, of=inner)
    settings = torch.optim.AdamW(tables, PACE, weight_decay=DECAY)
    pace = torch.optim.lr_scheduler.OneCycleLR(settings, PACE, total_steps=steps)

    def windows(some: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(np.asarray(heard[some])).float().reshape(len(some), -1) / 3, torch.from_numpy(real[some].astype(np.float32))

    for _ in range(steps):
        some = used[np.searchsorted(limits, random.random(BATCH) * limits[-1]).clip(max=len(used) - 1)]
        x, goal = windows(some)
        part, other = torch.from_numpy(random.beta(MIXED, MIXED, BATCH).astype(np.float32)), torch.from_numpy(random.permutation(BATCH))
        others, goals = x[other], goal[other]
        if twin is not None and len(mine := np.flatnonzero((random.random(BATCH) < PAIRED) & (twin[some] >= 0))):
            others[mine], goals[mine] = windows(twin[some[mine]])
        x, goal = torch.lerp(others, x, part[:, None]), torch.lerp(goals, goal, part)
        said = forget(F.relu(F.linear(forget(x), ask, ask_bias))) @ add + add_bias
        loss = F.binary_cross_entropy_with_logits(said, goal * (2 * SURE - 1) + 1 - SURE)
        settings.zero_grad()
        loss.backward()
        settings.step()
        pace.step()
    ask, ask_bias, add, add_bias = (one.detach().numpy() for one in tables)
    return {"ask": ask / 3, "ask bias": ask_bias, "add": add, "add bias": add_bias[0]}


def answers(numbers: dict, heard: np.ndarray) -> np.ndarray:
    """What each committee says of some windows: (committees, windows). `heard` is what the ear gives, (windows, layers, numbers).

    It works for both ways of deciding: the weighted sum of XL, one for each layer, and the network of Max.
    """
    x = ((heard - numbers["middle"]) / numbers["spread"]).clip(-8, 8)
    if "ask" not in numbers:
        return np.einsum("klj,ilj->ki", numbers["weight"], x) + numbers["bias"].sum(1)[:, None]
    x = x.reshape(len(x), -1).astype(np.float32)
    return np.stack([np.maximum(x @ ask.T + a, 0) @ add + b for ask, a, add, b in zip(*(numbers[name] for name in ("ask", "ask bias", "add", "add bias")))])


def together(numbers: dict) -> dict:
    """One network that gives the average of the answers of the three committees: all their questions, then one sum."""
    return {**{name: numbers[name] for name in ("layers", "middle", "spread")}, "ask": np.concatenate(numbers["ask"]), "ask bias": np.concatenate(numbers["ask bias"]),
            "add": np.concatenate(numbers["add"]) / len(numbers["add"]), "add bias": np.mean(numbers["add bias"])}
