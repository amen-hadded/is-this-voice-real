"""Which layer of the speech network holds the traces of synthesis?

    python research/features.py layers    # the first 6,000 training windows, all 13 layers
    python research/layers.py             # layers.json
    python research/layers.py shared      # layers.shared.json: the same with a mistake left in, see below

One decision per layer, learnt on one fold and checked on the two others. The test windows are not used.

The first version of the study separated the voices but not the sentences: several synthetic
voices read the same text, on both sides. `shared` puts this mistake back, to measure what it hid.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, ONE_VOICE, gentle  # noqa: E402
from head import ENGINES, fit, kinds, score, weights  # noqa: E402
from measure import eer  # noqa: E402


def with_shared_sentences(rows: list) -> list:
    """Folds by voice only, as in the first version."""
    fold, turn = {}, {}
    with (HERE / "neural.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            language = row["voice"][:2]
            turn[language] = turn.get(language, -1) + 1
            fold[row["voice"]] = turn[language] % 3
    with (HERE / "piper.csv").open(encoding="utf-8", newline="") as file:
        for i, row in enumerate(csv.DictReader(file)):
            fold["-".join(row["voice"].split("/")[1:3])] = i % 3
    return [{**row, "part": "both", "fold": fold.get(row["voice"], row["fold"])} for row in rows]


def main(shared: bool) -> None:
    x = np.load(DATA / "layers.features.npy", mmap_mode="r")
    rows = json.loads((DATA / "draw.json").read_text(encoding="utf-8"))[: len(x)]
    rows = with_shared_sentences(rows) if shared else rows
    kind, fold, table = kinds(rows), np.array([row["fold"] for row in rows]), {}
    new = np.array([row["voice"] not in ONE_VOICE for row in rows])
    for layer in range(x.shape[1]):
        one, found = np.nan_to_num(np.asarray(x[:, layer : layer + 1])), {engine: [] for engine in ENGINES}
        for learn in range(3):
            head = fit(one, kind, weights(kind, fold == learn), (layer,), inner=128, epochs=32)
            for other in range(3):
                if other != learn:
                    s, k = score(head, one[new & (fold == other)]), kind[new & (fold == other)]
                    for engine in ENGINES:
                        found[engine].append(eer(s[k == "readers"], s[k == engine]))
        table[f"layer {layer}"] = {engine: float(np.mean(values)) for engine, values in found.items()}
        print(f"layer {layer:2d}: " + ", ".join(f"{engine} {100 * v:.1f} %" for engine, v in table[f"layer {layer}"].items()) + f", average {100 * np.mean(list(table[f'layer {layer}'].values())):.1f} %", flush=True)
    (DATA / f"layers{'.shared' if shared else ''}.json").write_text(json.dumps(table, indent=1), encoding="utf-8")


if __name__ == "__main__":
    gentle()
    torch.set_num_threads(4)
    main("shared" in sys.argv[1:])
