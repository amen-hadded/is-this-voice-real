"""Build the Max, XL or Large model on this computer. They are too heavy for the repository.

    pip install torch transformers onnx requests
    python tools/build_large.py xl --download       # 76 MB to download once
    python tools/build_large.py max --download      # 147 MB to download once, on top of XL
    python tools/build_large.py large --download    # 378 MB to download once

They are the first layers of a public speech network followed by the decisions trained in this project,
which are in voicecheck/models. XL listens with XLS-R 300M. Max listens with Pellav2, a published detector,
and adds its answer to the one of XL. Large listens with wav2vec 2.0 base, and adds its answer to the one of
the compact model. This script writes them in ~/voicecheck-data/models, where the application finds them.
Without --download only the copy already on this computer is used.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent.parent
sys.path[:0] = [str(HERE), str(HERE / "research")]
from backbone import network  # noqa: E402
from common import convert  # noqa: E402
from head import Committees, rebuild  # noqa: E402
from voicecheck.detector import BUILT, MODELS  # noqa: E402


def decisions(file: Path) -> list:
    """The decisions of the three committees, from their numbers: see `large` in research/final.py."""
    import torch

    numbers, states = dict(np.load(file)), {}
    for place in sorted(numbers):
        committee, name, key, *scale = place.split("|")
        if not scale:
            value = numbers[place] * numbers[place + "|scale"] if place + "|scale" in numbers else numbers[place]
            states.setdefault(committee, {}).setdefault(name, {})[key] = torch.from_numpy(value)
    return [{name: rebuild(name, state) for name, state in committee.items()} for committee in states.values()]


def build(head_file: Path, target: Path, download: bool) -> None:
    committees = decisions(head_file)
    layers = max(max(layers) for layers in Committees(None, committees).layers)
    convert(Committees(network(layers, download)[0], committees).eval(), target)


def build_xl(head_file: Path, target: Path, download: bool) -> None:
    import xlsr
    from wide import Wide

    numbers = dict(np.load(head_file))
    layers = int(max(numbers["layers"]))
    if download:
        xlsr.fetch(layers)
    convert(Wide(xlsr.network(layers), numbers).eval(), target, blocks=True, short=True)


def build_max(head_file: Path, target: Path, download: bool) -> None:
    import pellav2

    if not (BUILT / "xl.onnx").exists():
        build_xl(MODELS / "xl.head.npz", BUILT / "xl.onnx", download)
    decision = dict(np.load(head_file))
    if "ask step" in decision:
        decision["ask"] = decision["ask"] * decision.pop("ask step")
    layers = int(max(decision["layers"]))
    if download:
        pellav2.fetch(layers)
    pellav2.join(layers, target, decision)
    print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("model", choices=("max", "xl", "large"))
    options.add_argument("--download", action="store_true", help="fetch the speech network if it is not on this computer")
    chosen = options.parse_args()
    {"max": build_max, "xl": build_xl, "large": build}[chosen.model](MODELS / f"{chosen.model}.head.npz", BUILT / f"{chosen.model}.onnx", chosen.download)
