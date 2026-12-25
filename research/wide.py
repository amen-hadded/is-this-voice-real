"""The third and fourth detectors, XL and Max: larger ears, and the voices of many more synthesisers (others.py).

    python research/wide.py judge xl 6 [called=0 soft=0.3]  # the two numbers of PROTOCOL.md, for one layer and one setting
    python research/wide.py table xl                        # the settings judged so far, and the sums of several layers
    python research/wide.py learn xl                        # the three committees; scores the test of the fourth round
    python research/wide.py ... max                         # the same for Max, once XL is learnt
    python research/wide.py mix xl                          # what the committees say with more or less of the voices and paths of today.py
    python research/wide.py mix                             # once both ears are done, the errors with each of these settings

XL listens with XLS-R (xlsr.py). Max also listens with the first layers of a published detector (pellav2.py), and
adds what it finds there to the answer of XL.

The decision is a weighted sum of what a layer hears: the one that best separates the two kinds of voices, as
`paint` does in head.py with only two portraits. There is one for each layer, and their answers are added.

What the ears heard stays on the disk, and is read one group of windows at a time.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from choose import PAIRS, VARIANTS, Judge  # noqa: E402
from common import AWAY, DATA, gentle  # noqa: E402
from head import ENGINES, EXPERIMENTS, FAKE, REAL, kinds  # noqa: E402
from measure import eer  # noqa: E402
from small import answers  # noqa: E402

FILES = ("draw", "others", "rebuilt", "called", "today", "assistants", "twins")  # the training windows. Only the own ear of Max heard the two last files
EARS = {"xl": ("xlsr", (5, 6, 7)), "max": ("pellav2", (4, 5, 6))}  # for each detector, its ear and the layers that decide
LAYERS = {"xl": (5, 6, 7, 4, 3, 2), "max": (4, 5, 6, 3, 2)}  # those that `mix` compares
TWICE = 2  # in Max, what its own ear says counts twice, and what XL says once
SETTING = {
    "new": 0.4,  # share of the ten collections in the training, for real and synthetic voices alike
    "rebuilt": 0.0,  # among their synthetic voices, share of their real voices rebuilt by fakes.py: tried, not kept
    "called": 0.3,  # share of the windows sent through the codecs of calls
    "between": 4.0,  # what differs from one recording to the next, among voices of the same kind, counts this much more than what changes inside one
    "soft": 0.5,  # as in head.paint
}
# eighth round: share of the recent sources, those of today.py and assistants.py, in the training, and share of the windows that went through a loudspeaker or a video
TODAY = {"today": 0.45, "path": 0.3}
MAX_TODAY = {"today": 0.6, "path": 0.45}  # the same for the own ear of Max
# eleventh round, for the own ear of Max only: share of the twins in the training, then the part of each kind among the real ones and among the synthetic ones
MAX_TWINS = 0.1
TWINS = {"voice": 0.5, "tone": 0.5}, {"copy": 0.4, "tone copy": 0.4, "machine tone": 0.2}
OWN = 3  # since the eighth round, how many times the answer of this ear counts, once it is on the same scale as the one of XL
KEPT = ("draw", "others", "today")  # the windows whose scores set the limits
LEARNING = DATA / "learning.npy"  # what the networks of Max learn from: 400 MB that stay on the disk while it lasts, a small computer has no room for them
MIXES = [(0, 0), (0, 0.3), (0.3, 0), (0.15, 0.3), (0.3, 0.15), (0.3, 0.3), (0.3, 0.45), (0.45, 0.3), (0.45, 0.45), (0.6, 0.45)]


class Shelf:
    """The numbers of one layer, for the windows of several files put end to end. They are read from the disk when asked."""

    def __init__(self, files: list[Path], layer: int):
        self.files, self.layer = [np.load(file, mmap_mode="r") for file in files], layer
        self.starts = np.cumsum([0, *map(len, self.files)])
        self.shape = (int(self.starts[-1]), self.files[0].shape[2])

    def __getitem__(self, places: np.ndarray) -> np.ndarray:
        out = np.empty((len(places), self.shape[1]), np.float16)
        for file, start in zip(self.files, self.starts):
            mine = np.flatnonzero((places >= start) & (places < start + len(file)))
            if len(mine):
                out[mine] = file[places[mine] - start, self.layer]
        return out


class Windows:
    """The training windows, sorted into groups: (kind, fold) for our own voices, (collection, real, fake or rebuilt) for
    those of others.py, (source, real or fake, fold) for those of today.py and assistants.py, ("twins", version, fold, kind or collection) for twins.py.

    A last word in the name of a group tells whether its windows went through a call ("call"), through a loudspeaker or a
    video ("path"), or neither (""). `ear` is the network that heard them. A slow one heard only some of them, and `which`
    tells which ones.
    """

    def __init__(self, ear: str = "xlsr"):
        rows = {name: json.loads(file.read_text(encoding="utf-8")) if (file := DATA / f"{name}.json").exists() else [] for name in FILES}
        self.ear, self.which = ear, {name: which(name, ear, len(some)) for name, some in rows.items()}
        place = {(name, i): j for name, some in self.which.items() for j, i in enumerate(some.tolist())}
        every = asked(rows["others"], rows["called"])
        self.asked = [(file, place[file, i], row) for file, i, row in every if (file, i) in place]
        self.among = np.array([j for j, (file, i, _) in enumerate(every) if (file, i) in place])  # where they are in the list of an ear that heard everything
        rows = {name: [some[i] for i in self.which[name]] for name, some in rows.items()}
        self.others = rows["others"]
        found, sources, self.rows, self.away = {}, [], [], []
        for name in FILES:
            for i, row, kind in zip(self.which[name].tolist(), rows[name], kinds(rows[name])):
                origin, word = row.get("from", name), ("fake", "real")[row["real"]]
                if origin == "twins":
                    group = ("twins", row["version"], row["fold"], row["set"])
                else:
                    group = (str(kind), row["fold"]) if origin == "draw" else (row["set"], word, row["fold"]) if origin == "today" else (row["set"], "rebuilt" if origin == "rebuilt" else word)
                    group = *group, "call" if name == "called" else "path" * (row.get("path", "plain") != "plain")
                if kind != "aside" or origin != "draw":
                    found.setdefault(group, []).append(len(sources))
                sources.append(str(row["voice"] if origin == "draw" else row["clip"]))
                self.rows.append(((name, i), str(kind), row))
                # the committee that never meets this window
                self.away.append(row["fold"] if origin in ("draw", "today", "twins") else next((k for k, names in enumerate(AWAY) if row["set"] in names), -1))
        self.groups = {group: np.array(places) for group, places in sorted(found.items(), key=str)}
        self.source = np.unique(sources, return_inverse=True)[1]
        self.own = np.sort(np.concatenate([places for group, places in self.groups.items() if isinstance(group[1], int) and not group[-1]]))
        self.twin = np.full(len(self.rows), -1)
        self.first = {name: sum(len(rows[before]) for before in FILES[:i]) for i, name in enumerate(FILES)}
        for i, row in enumerate(rows["twins"]):
            if row["twin"] >= 0:
                self.twin[self.first["twins"] + i] = self.first["twins"] + row["twin"]
        self.shape = next(np.load(DATA / f"{name}.{ear}.npy", mmap_mode="r").shape[2] for name in FILES if len(self.which[name]))
        self.collections, self.sources = sorted({row["set"] for row in rows["others"]}), sorted({row["set"] for name in ("today", "assistants") for row in rows[name] if row["from"] == "today"})

    def listen(self, layer: int) -> None:
        """Choose a layer, and measure the scale of its numbers on our own training windows."""
        self.x = Shelf([DATA / f"{name}.{self.ear}.npy" for name in FILES if len(self.which[name])], layer)
        self.middle, self.spread = scale(self.x, self.own)

    def heard(self, places) -> torch.Tensor:
        return ready(self.x[places], self.middle, self.spread)

    def answers(self, places: np.ndarray, decisions: list) -> np.ndarray:
        """Score of each window, for each decision."""
        weight, bias = torch.stack([a for a, _ in decisions], 1), torch.tensor([b for _, b in decisions])
        return np.concatenate([(self.heard(part) @ weight + bias).numpy() for part in np.array_split(places, len(places) // 1000 + 1)]).T

    def shares(self, out: tuple = (), folds: tuple = (0, 1, 2), new: float = 0.4, rebuilt: float = 0.2, called: float = 0.3, today: float = 0, path: float = 0, twins: float = 0) -> dict:
        """Weight of each group. Real and synthetic voices weigh the same; `out` names the kinds and the collections that are left out.

        `new` is the share of the ten collections in what is left by the sources of today.py. The twins take theirs first.
        """
        found = {}

        def put(group: tuple, share: float) -> None:
            parts = {word: part for word, part in (("call", called), ("path", path)) if (*group, word) in self.groups}
            for word, part in {"": 1 - sum(parts.values()), **parts}.items():
                if share * part:
                    found[(*group, word)] = share * part / 2

        for word, own in (("real", REAL), ("fake", FAKE)):
            kept = {kind: share for kind, share in own.items() if kind not in out}
            for kind, share in kept.items():
                count = {fold: len(self.groups[kind, fold, ""]) for fold in folds}
                for fold in folds:
                    put((kind, fold), (1 - today) * (1 - new) * share / sum(kept.values()) * count[fold] / sum(count.values()))
            for what, part in ((word, 1.0),) if word == "real" else ((word, 1 - rebuilt), ("rebuilt", rebuilt)):
                names = [name for name in self.collections if name not in out and (name, what, "") in self.groups]
                for name in names:
                    put((name, what), (1 - today) * new * part / len(names))
            there = {name: {fold: len(self.groups[name, word, fold, ""]) for fold in folds if (name, word, fold, "") in self.groups} for name in self.sources if name not in out}
            there = {name: count for name, count in there.items() if count}  # a committee never hears some of the sources
            for name, count in there.items():
                for fold, size in count.items():
                    put((name, word, fold), today / len(there) * size / sum(count.values()))
        if twins:
            found = {group: (1 - twins) * share for group, share in found.items()}
            for parts in TWINS:
                for version, part in parts.items():
                    count = {group: len(places) for group, places in self.groups.items() if group[:2] == ("twins", version) and group[2] in folds and group[3] not in out}
                    found |= {group: twins * part / 2 * size / sum(count.values()) for group, size in count.items()}
        return found

    def decide(self, jobs: list, between: float = 4.0, soft: float = 0.5) -> list:
        """One decision for each job, a list of shares: the numbers that multiply what the layer hears, and the one to add."""
        # a few jobs at a time: each asks for a square of numbers, 38 MB for XL
        return [solve(*sums, soft) for i in range(0, len(jobs), 5) for sums in zip(*self.gather(jobs[i : i + 5], between))]

    def gather(self, jobs: list, between: float = 4.0) -> tuple:
        """What a decision is made of, for each job: how the numbers vary together, their average for each kind of voice, and the weight of each kind."""
        size = self.x.shape[1]
        square, middle, weight = torch.zeros(len(jobs), size, size), torch.zeros(len(jobs), 2, size), torch.zeros(len(jobs), 2)
        for group, places in self.groups.items():
            users = [(j, job[group]) for j, job in enumerate(jobs) if group in job]
            if not users:
                continue
            x, real = self.heard(places), int(group[0] in REAL or group[1] == "real")
            mean, p = x.mean(0), x.T @ x / len(x)
            if between != 1:
                each = torch.from_numpy(np.unique(self.source[places], return_inverse=True)[1])
                many = torch.bincount(each).float()
                gap = (torch.zeros(len(many), size).index_add_(0, each, x) / many[:, None] - mean) * torch.sqrt(many / len(x))[:, None]
                p.addmm_(gap.T, gap, alpha=between - 1)
            for j, share in users:
                square[j].add_(p, alpha=share)
                middle[j, real] += share * mean
                weight[j, real] += share
        return square, middle, weight


class Wide(torch.nn.Module):
    """The ear and its decisions. The application expects two scores: synthetic, real.

    The three committees share the same scale, so the average of their answers is again one weighted sum for each layer.
    """

    def __init__(self, ear, numbers: dict):
        super().__init__()
        self.ear, self.layers = ear, [int(layer) for layer in numbers["layers"]]
        for name in ("middle", "spread", "weight", "bias"):
            self.register_buffer(name, torch.from_numpy(np.asarray(numbers[name], np.float32)))

    def forward(self, audio):
        from backbone import describe

        heard = self.ear(audio)
        x = torch.stack([describe(heard[layer]) for layer in self.layers], dim=1)
        score = (((x - self.middle) / self.spread).clamp(-8, 8) * self.weight).sum((1, 2)) + self.bias
        return torch.stack([-score / 2, score / 2], dim=1)


def solve(freedom: torch.Tensor, m: torch.Tensor, w: torch.Tensor, soft: float) -> tuple[torch.Tensor, float]:
    """The weighted sum that best separates the two kinds of voices."""
    size, m = len(freedom), m / w[:, None]
    freedom = freedom.sub_(m.T @ (m * w[:, None])).mul_(1 - soft)
    freedom.diagonal().add_(soft / (1 - soft) * freedom.trace() / size)
    a = torch.linalg.solve(freedom, m.T).T
    return (a[1] - a[0]) / 10, float(-0.05 * (a[1] @ m[1] - a[0] @ m[0]))


def which(name: str, ear: str, count: int) -> np.ndarray:
    """The windows of a file that an ear heard: all of them, a list, or none."""
    some = DATA / f"{name}.{ear}.which.npy"
    return np.load(some) if some.exists() else np.arange(count if (DATA / f"{name}.{ear}.npy").exists() else 0)


def scale(x: np.ndarray, places: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    total, square = torch.zeros(x.shape[1], dtype=torch.float64), torch.zeros(x.shape[1], dtype=torch.float64)
    for part in np.array_split(places, len(places) // 2000 + 1):
        rows = torch.from_numpy(np.nan_to_num(x[part].astype(np.float32))).double()
        total += rows.sum(0)
        square += (rows**2).sum(0)
    middle = total / len(places)
    return middle.float(), (torch.sqrt((square / len(places) - middle**2).clamp(min=0)) + 1e-4).float()


def ready(x: np.ndarray, middle: torch.Tensor, spread: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(np.nan_to_num(np.array(x, np.float32), copy=False)).sub_(middle).div_(spread).clamp_(-8, 8)


def committees(sound: np.ndarray, kept: Path | None = None, detector: str = "xl") -> np.ndarray:
    """What each of the three committees says of windows of 16-bit sound: (3, windows). For Max, only what its own ear adds to XL.

    On the processor, a few windows per second; about 90 with GPU=1. With `kept`, the answers go to this file as they
    come, and a calculation that was stopped goes on from there.
    """
    import features

    files = {"xl": f"xlsr{max(EARS['xl'][1])}.light.onnx", "max": f"pellav2.{max(EARS['max'][1])}.onnx"}
    ear, numbers = features.ear(DATA / files[detector]), dict(np.load(DATA / f"{detector}.npz"))
    scores = np.load(kept) if kept and kept.exists() else np.full((3, len(sound)), np.nan, np.float32)
    left, began = np.flatnonzero(np.isnan(scores[0])), time.time()
    for done in range(0, len(left), 4):
        some = left[done : done + 4]
        scores[:, some] = answers(numbers, ear(sound[some].astype(np.float32) / 32768)[:, numbers["layers"]])
        if done % 400 == 396:
            if kept:
                np.save(kept, scores)
            print(f"{done + 4}/{len(left)}  {(done + 4) / (time.time() - began):.1f} windows/s", flush=True)
    if kept and len(left):
        np.save(kept, scores)
    return scores


def application(sound: np.ndarray) -> dict:
    """What XL and Max answer to windows of 16-bit sound: the average of the three committees, which is what their files hold. For the graphics card."""
    xl = committees(sound).mean(0)
    return {"xl": xl, "max": xl + committees(sound, detector="max").mean(0)}


def asked(others: list, called: list) -> list[tuple]:
    """The windows of the new collections: (file, place, row). First without a call, then those that went through one."""
    return [("others", i, row) for i, row in enumerate(others)] + [("called", i, row) for i, row in enumerate(called) if row["from"] == "others"]


def judged(detector: str, layer: int, setting: dict) -> Path:
    folder = DATA / "wide" if detector == "xl" else DATA / "wide" / detector
    return folder / f"layer {layer}, {', '.join(f'{name} {value:g}' for name, value in setting.items())}.npz"


def judge(detector: str, layer: int, setting: dict) -> None:
    """Scores on each collection never met, and those of the six pairs of choose.py. Nothing is done twice."""
    target = judged(detector, layer, setting)
    if target.exists():
        return
    began, w = time.time(), Windows(EARS[detector][0])
    w.listen(layer)
    shares = {name: setting[name] for name in ("new", "rebuilt", "called")}
    rest = {name: setting[name] for name in ("between", "soft")}
    places, others = np.array([w.first[file] + i for file, i, _ in w.asked]), np.array([row["set"] for *_, row in w.asked])
    # without the new collections, the same decision serves for all of them
    unknown = np.empty(len(others), np.float32)
    for name, decision in zip(w.collections, w.decide([w.shares((name,), **shares) for name in w.collections], **rest) if setting["new"] else w.decide([w.shares(**shares)], **rest) * len(w.collections)):
        unknown[others == name] = w.answers(places[others == name], [decision])[0]
    rows, heard = json.loads((DATA / "draw.json").read_text(encoding="utf-8")), w.which["draw"]
    kind, fold = kinds(rows)[heard], np.array([row["fold"] for row in rows])[heard]
    known = np.full((len(VARIANTS), len(PAIRS), len(rows)), np.nan, np.float32)
    for learnt in range(3):
        decisions = w.decide([w.shares(() if left_out == "nothing" else (left_out,), (learnt,), **shares) for left_out in VARIANTS], **rest)
        for j, (a, check) in enumerate(PAIRS):
            if a == learnt:
                places = np.flatnonzero((fold == check) & (kind != "aside"))
                known[:, j, heard[places]] = w.answers(places, decisions)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, unknown=unknown, known=known)
    print(f"{detector}, {target.stem}: {time.time() - began:.0f} s")


def collections(scores: np.ndarray, rows: list) -> dict:
    """Error on each collection that holds both real and synthetic voices."""
    name, real = np.array([row["set"] for row in rows]), np.array([row["real"] for row in rows]) == 1
    both = [c for c in sorted(set(name)) if len(set(real[name == c])) == 2]
    return {c: eer(scores[(name == c) & real], scores[(name == c) & ~real]) for c in both}


def sums(detector: str) -> dict:
    """What was judged, by setting and layers: the same two tables as `judge`, for one layer and for the sum of the layers of a setting."""
    found, out = {}, {}
    for file in sorted(judged(detector, 0, SETTING).parent.glob("layer *.npz")):
        layer, _, setting = file.stem.partition(", ")
        found.setdefault(setting, {})[int(layer.split()[1])] = file
    for setting, files in found.items():
        for layers in [(layer,) for layer in sorted(files)] + ([EARS[detector][1]] if set(EARS[detector][1]) <= set(files) else []):
            loaded = [np.load(files[layer]) for layer in layers]
            out[f"{'+'.join(map(str, layers))}, {setting}"] = [sum(a[part] for a in loaded) for part in ("unknown", "known")]
    return out


def table(detector: str) -> dict:
    """The mark of each setting: the average of the error on a collection never met and of the fourth-round mark.

    The last column is not in the mark: a collection never met, after the codec of a call. Other detectors come first:
    for XL, the two of the fourth round, that learnt from none of these collections; for Max, XL on the windows that
    the ear of Max heard, and the published decision of this ear.
    """
    w, results, mark = Windows(EARS[detector][0]), {}, Judge()
    rows, first = [row for *_, row in w.asked], sum(file == "others" for file, *_ in w.asked)
    heard = np.isin(np.arange(len(mark.kind)), w.which["draw"])

    def line(name: str, scores: np.ndarray, known: np.ndarray) -> None:
        unknown, call = (collections(scores[part], rows[part]) for part in (slice(first), slice(first, None)))
        met, call = (float(np.mean(list(each.values()))) for each in (unknown, call))
        known = known if known.ndim == 1 else mark.errors(np.where(heard, known, np.nan)).mean(0)
        results[name] = {"never met": met, "each": unknown, "known": known.tolist(), "mark": (met + float(known.mean())) / 2, "in a call": call}
        print(f"{name:74s}{100 * met:9.1f}" + "".join(f"{100 * v:12.1f}" for v in known) + f"{50 * (met + known.mean()):11.2f}{100 * call:11.1f}")

    print(f"{'error in %':74s} never met   new voice  new engine  new recording   mark   in a call")
    if detector == "xl":
        import head

        calls = [i for file, i, _ in w.asked if file == "called"]
        said = {ear: np.concatenate([np.load(DATA / f"others.{file}.npy", mmap_mode="r"), np.load(DATA / f"called.{file}.npy", mmap_mode="r")[calls]]) for ear, file in head.EARS.items()}
        marks = json.loads((DATA / "choose.json").read_text(encoding="utf-8"))
        for name, setting in (("compact", "sum, whisper"), ("large", "sum, all four")):
            pieces = [{ear: x[i : i + 1000] for ear, x in said.items()} for i in range(0, len(w.asked), 1000)]  # all at once takes more than a gigabyte
            line(name, np.mean([np.concatenate([head.answer(name, heads, piece) for piece in pieces]) for heads in head.load().values()], axis=0), np.mean(marks[setting], axis=0))
        for name, tables in sums("xl").items():
            line(name, *tables)
    else:
        from pellav2 import published

        unknown, known = sums("xl")[f"{'+'.join(map(str, EARS['xl'][1]))}, {', '.join(f'{name} {value:g}' for name, value in SETTING.items())}"]
        xl = unknown[w.among], known
        line("xl", *xl)
        means = {name: np.load(DATA / f"{name}.{w.ear}.npy") for name in ("others", "called", "draw")}
        for layers in (6, 8, 10):
            if layers >= means["draw"].shape[1]:  # heard with the first layers only
                break
            decision = published(layers)
            said = {name: np.einsum("ikj,kj->i", x[:, : layers + 1].astype(np.float32), decision["weight"]) + decision["bias"] for name, x in means.items()}
            known = np.full(len(mark.kind), np.nan, np.float32)
            known[w.which["draw"]] = said["draw"]
            line(f"published decision, {layers} layers", np.array([said[file][i] for file, i, _ in w.asked]), pairs(known))
        for name, tables in sums("max").items():
            line(name, *tables)
            if "+" in name.split(",")[0]:
                line("the same, twice, and xl", *(TWICE * a + b for a, b in zip(tables, xl)))
    (DATA / ("wide.json" if detector == "xl" else f"wide.{detector}.json")).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def pairs(scores: np.ndarray) -> np.ndarray:
    """The scores of a detector that learnt nothing here, on our own windows, laid out like those of `judge`."""
    fold = np.array([row["fold"] for row in json.loads((DATA / "draw.json").read_text(encoding="utf-8"))])
    return np.stack([np.stack([np.where(fold == check, scores, np.nan) for _, check in PAIRS])] * len(VARIANTS))


def mix(detector: str) -> None:
    """What the three committees say of the windows that none of their voices, sources or collections share, for each layer and each setting of MIXES.

    What a decision is made of only has to be gathered four times for each committee: the settings are sums of these.
    """
    (ear, _), corner, rest = EARS[detector], SETTING["called"], {name: SETTING[name] for name in ("between", "soft")}
    w, began = Windows(ear), time.time()
    slow = {name: set(which(name, "pellav2", 0).tolist()) for name in FILES if (DATA / f"{name}.pellav2.which.npy").exists()}  # both ears heard them
    asked = np.array([name in ("draw", "others", "called", "today") and row.get("from") != "rebuilt" and (name not in slow or i in slow[name]) and not (row.get("from", name) == "draw" and kind == "aside") for (name, i), kind, row in w.rows])
    away = np.where(asked, w.away, -1)
    known = np.flatnonzero(away >= 0)
    (DATA / f"mix.{detector}.json").write_text(json.dumps([w.rows[i] for i in known]), encoding="utf-8")
    for layer in LAYERS[detector]:
        if (target := DATA / f"mix.{detector}.{layer}.npy").exists():
            continue
        scores = np.zeros((len(MIXES), len(w.rows)), np.float32)
        w.listen(layer)
        for k in range(3):
            places, folds = np.flatnonzero(away == k), tuple(f for f in range(3) if f != k)
            # corners: with or without the new sources, with or without the paths
            jobs = [w.shares(AWAY[k], folds, SETTING["new"], 0, corner, today, path) for today in (0, 1) for path in (0, 1 - corner)]
            sums, decisions = w.gather(jobs, rest["between"]), []
            for today, path in MIXES:
                part = path / (1 - corner)
                weights = ((1 - today) * (1 - part), (1 - today) * part, today * (1 - part), today * part)
                decisions.append(solve(*(sum(a * x for a, x in zip(weights, some)) for some in sums), rest["soft"]))
            scores[:, places] = w.answers(places, decisions)
        np.save(target, scores[:, known])
        print(f"{detector}, layer {layer}: {time.time() - began:.0f} s", flush=True)


def chosen() -> dict:
    """The errors for each setting: how much the sources of today.py count, and how often a voice goes through a loudspeaker or a video."""
    (about, xl), (same, own) = ((json.loads((DATA / f"mix.{detector}.json").read_text(encoding="utf-8")), sum(np.load(DATA / f"mix.{detector}.{layer}.npy") for layer in layers)) for detector, (_, layers) in EARS.items())
    assert [name for name, *_ in about] == [name for name, *_ in same]
    found = {f"{name}, new {today:g}, path {path:g}": x[m] for name, x in (("xl", xl), ("max", xl + TWICE * own)) for m, (today, path) in enumerate(MIXES)}
    results = marks(about, found)
    (DATA / "mix.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def families(about: list) -> dict:
    """The questions asked to a committee about what it never met: {name: pairs of groups of windows, the real ones and the synthetic ones}."""
    files = np.array([name for (name, _), *_ in about])
    kind, sets = np.array([kind for _, kind, _ in about]), np.array([row["set"] for *_, row in about])
    origin = np.array([row.get("from", name) for (name, _), _, row in about])
    real, path = np.array([row["real"] for *_, row in about]) == 1, np.array([row.get("path", "plain") for *_, row in about]) != "plain"
    new = (files == "today") & (origin == "today")
    people, found = np.isin(sets, ("YODAS", "FLEURS")) & new, {}
    found["our voices"] = [((files == "draw") & (kind == "readers"), (files == "draw") & (kind == engine)) for engine in ENGINES if engine in ("neural", "piper", "installed")]
    found["ten collections"] = [((files == "others") & (sets == name) & real, (files == "others") & (sets == name) & ~real) for name in sorted(set(sets[files == "others"]))]
    found["in a call"] = [((files == "called") & (origin == "others") & real, (files == "called") & (origin == "others") & ~real)]
    found["recent engines"] = [(people & ~path, new & ~path & (sets == name)) for name in sorted(set(sets[new & ~real & path]))]
    found["replayed, measured"] = [(new & (sets == "ReplayDF") & real, new & (sets == "ReplayDF") & ~real)]
    found["paths, recent engines"] = [(people & path, new & path & ~real)]
    found["paths, the others"] = [((files == "today") & (origin == name) & real, (files == "today") & (origin == name) & ~real) for name in ("draw", "others")]
    return {name: [pair for pair in some if pair[0].any() and pair[1].any()] for name, some in found.items()}


def marks(about: list, scores: dict) -> dict:
    """The error on each family, and their average, for several detectors."""
    asked = families(about)
    found = {name: {family: float(np.mean([eer(x[a], x[b]) for a, b in some])) for family, some in asked.items() if some} for name, x in scores.items()}
    width = max(map(len, found))
    print(" " * width + "".join(f"{family:>24s}" for family in asked) + "    mark")
    for name, each in found.items():
        each["mark"] = float(np.mean(list(each.values())))
        print(f"{name:{width}s}" + "".join(f"{100 * value:24.1f}" for family, value in each.items() if family != "mark") + f"{100 * each['mark']:8.2f}")
    return found


def by_sums(w: Windows, layers: tuple, tested: np.ndarray, seen: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """The decisions of XL: one weighted sum for each layer.

    Returns the numbers of the three committees, the score of every training window by the committee that never met it, and
    what each committee says of the test windows after each experiment.
    """
    shares, rest = ({name: SETTING[name] for name in names} for names in (("new", "rebuilt", "called"), ("between", "soft")))
    numbers, scores, said, began = {"layers": np.array(layers), "bias": np.zeros((3, len(layers)), np.float32)}, np.zeros(len(w.rows), np.float32), np.zeros((3, len(EXPERIMENTS), len(tested)), np.float32), time.time()
    for i, layer in enumerate(layers):
        w.listen(layer)
        if not i:
            numbers |= {name: np.zeros((*shape, len(layers), w.x.shape[1]), np.float32) for name, shape in (("weight", (3,)), ("middle", ()), ("spread", ()))}
        numbers["middle"][i], numbers["spread"][i] = w.middle.numpy(), w.spread.numpy()
        for k in range(3):
            decisions = w.decide([w.shares((*out, *AWAY[k]), tuple(f for f in range(3) if f != k), **shares, **TODAY) for out in EXPERIMENTS.values()], **rest)
            numbers["weight"][k, i], numbers["bias"][k, i] = decisions[0][0].numpy(), decisions[0][1]
            for places in np.array_split(np.arange(len(tested)), 6):
                x = ready(seen[places, layer], w.middle, w.spread)
                said[k][:, places] += np.stack([(x @ weight + bias).numpy() for weight, bias in decisions])
            if len(places := np.flatnonzero(np.array(w.away) == k)):
                scores[places] += w.answers(places, decisions[:1])[0]
        print(f"layer {layer}: {time.time() - began:.0f} s", flush=True)
    return numbers, scores, said


def by_networks(w: Windows, layers: tuple, tested: np.ndarray, seen: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    """The decisions of Max about what its own ear hears: one small network that listens to the layers together (small.py)."""
    import small

    scale, began = [], time.time()
    x = np.lib.format.open_memmap(LEARNING, "w+", np.float16, (len(w.rows), len(layers), w.shape))
    for i, layer in enumerate(layers):
        w.listen(layer)
        scale.append((w.middle.numpy(), w.spread.numpy()))
        for places in np.array_split(np.arange(len(x)), len(x) // 2000 + 1):
            x[places, i] = w.heard(places).numpy()
    numbers = {"layers": np.array(layers), "middle": np.stack([middle for middle, _ in scale]), "spread": np.stack([spread for _, spread in scale])}
    real, away = np.array([row["real"] for *_, row in w.rows]), np.array(w.away)
    scores, said = np.zeros(len(w.rows), np.float32), np.zeros((3, len(EXPERIMENTS), len(tested)), np.float32)

    def score(network: dict, heard: np.ndarray, places: np.ndarray) -> np.ndarray:
        plain = {name: np.stack([value]) for name, value in network.items()} | {"middle": 0, "spread": 1}
        return np.concatenate([small.answers(plain, heard[some].astype(np.float32))[0] for some in np.array_split(places, len(places) // 1000 + 1)])

    asked = np.concatenate([((np.asarray(part[:, list(layers)], np.float32) - numbers["middle"]) / numbers["spread"]).clip(-8, 8).astype(np.float16) for part in np.array_split(seen, len(seen) // 1000 + 1)])

    def one(job: tuple) -> dict:
        k, e, out = job
        chance = np.zeros(len(x))
        for group, share in w.shares((*out, *AWAY[k]), tuple(f for f in range(3) if f != k), SETTING["new"], 0, SETTING["called"], **MAX_TODAY, twins=MAX_TWINS).items():
            chance[w.groups[group]] = share / len(w.groups[group])
        network = small.train(x, real, chance, seed=k, twin=w.twin)
        said[k, e] = score(network, asked, np.arange(len(asked)))
        if not e and len(places := np.flatnonzero(away == k)):
            scores[places] = score(network, x, places)
        print(f"committee {k}, experiment {e}: {time.time() - began:.0f} s", flush=True)
        return network

    with ThreadPoolExecutor(3) as pool:  # one committee for each thread
        tables = list(pool.map(one, [(k, e, out) for e, out in enumerate(EXPERIMENTS.values()) for k in range(3)]))[:3]
    return numbers | {name: np.stack([network[name] for network in tables]) for name in tables[0]}, scores, said


def learn(detector: str) -> None:
    """Three committees, each without a third of our voices and a third of the new collections. They score what they never heard."""
    ear, layers = EARS[detector]
    w, test = Windows(ear), json.loads((DATA / "test.json").read_text(encoding="utf-8"))
    count, tested, group = {name: len(json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))) for name in FILES if len(w.which[name])}, which("test", ear, len(test)), np.array([row["fold"] for row in test])
    numbers, scores, said = (by_sums if detector == "xl" else by_networks)(w, layers, tested, np.load(DATA / f"test.{ear}.npy", mmap_mode="r"))
    LEARNING.unlink(missing_ok=True)
    scores = np.where(np.array(w.away) < 0, np.nan, scores)
    # each voice is scored by the committee that never heard it; the videos belong to no fold, they take the average of the three
    group = group[tested]
    said = np.where(group < 0, said.mean(0), said[np.maximum(group, 0), :, np.arange(len(group))].T)

    def place(name: str) -> slice:
        return slice(w.first[name], w.first[name] + len(w.which[name]))

    if detector == "max":
        xl = np.concatenate([np.load(DATA / f"{name}.xl.npy")[w.which[name]] if name in KEPT and name in count else np.full(len(w.which[name]), np.nan) for name in FILES])
        both = ~np.isnan(xl + scores)
        times = OWN * xl[both].std() / scores[both].std()  # both answers on the same scale, then the own ear counts more
        for name in ("add", "add bias"):
            numbers[name] = numbers[name] * times
        scores, said = xl + times * scores, times * said + np.stack([np.load(DATA / "scores.xl.npz")[name][tested] for name in EXPERIMENTS])

    def whole(x: np.ndarray, places: np.ndarray, size: int) -> np.ndarray:  # nothing where the ear did not listen
        out = np.full((*x.shape[:-1], size), np.nan, np.float32)
        out[..., places] = x
        return out

    np.savez(DATA / f"{detector}.npz", **numbers)
    for name in KEPT:
        if name in count:
            np.save(DATA / f"{name}.{detector}.npy", whole(scores[place(name)], w.which[name], count[name]))
    np.savez(DATA / f"scores.{detector}.npz", **dict(zip(EXPERIMENTS, whole(said, tested, len(test)))))
    print("error on the collections that a committee never met: " + ", ".join(f"{name} {100 * v:.0f} %" for name, v in collections(scores[place("others")], w.others).items()))


if __name__ == "__main__":
    gentle()
    torch.set_num_threads(4)
    what, detector = (*sys.argv[1:3], "", "")[:2]
    if what == "mix" and detector in EARS:
        mix(detector)
    elif what == "mix":
        chosen()
    elif what == "judge" and detector in EARS:
        judge(detector, int(sys.argv[3]), SETTING | {name: float(value) for name, value in (word.split("=") for word in sys.argv[4:])})
    elif what in ("table", "learn") and detector in EARS:
        {"table": table, "learn": learn}[what](detector)
    else:
        raise SystemExit(__doc__)
