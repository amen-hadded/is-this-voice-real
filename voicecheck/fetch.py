"""Fetches the best models, ready to use, from the page of the project.

This is the only part of the application that uses the Internet, and only when it is asked, with --download. The size
and the fingerprint of each file are known in advance (models/release.json): any other file is refused.
"""
import hashlib
import json
import sys
import urllib.request
from http.client import HTTPException
from pathlib import Path

from .detector import BUILT, MODELS, find

RELEASE = json.loads((MODELS / "release.json").read_text(encoding="utf-8"))
PIECE = 1 << 18


class FetchError(Exception):
    """A model that could not be fetched, said in one sentence."""


def missing(name: str) -> dict[str, dict]:
    """The files that this model needs and that are not on this computer yet, with their size and their fingerprint."""
    settings = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
    absent = [part for part in (name, *settings.get("adds", ())) if not find(part)]
    if unknown := [part for part in absent if part not in RELEASE["files"]]:
        raise FetchError(f"The model {unknown[0]} is not published ready to use. To build it: python tools/build_large.py {unknown[0]} --download")
    return {part: RELEASE["files"][part] for part in absent}


def fetch(name: str) -> None:
    files = missing(name)
    if files:
        print(f"{sum(about['bytes'] for about in files.values()) / 1e6:.0f} MB to fetch, once, from {RELEASE['address']}", flush=True)
    for part, about in files.items():
        _fetch(f"{RELEASE['address']}/{part}.onnx", BUILT / f"{part}.onnx", about["bytes"], about["sha256"])


class Progress:
    """One line that changes in a terminal, or one line for each tenth in a file."""

    def __init__(self, name: str, size: int):
        self.name, self.size, self.shown = name, size, -1

    def __call__(self, done: int) -> None:
        share, terminal = 100 * done // self.size, sys.stdout.isatty()
        if self.shown == (shown := share if terminal else share // 10):
            return
        self.shown, line = shown, f"  {self.name}   {share:3d} %   {done / 1e6:.0f} of {self.size / 1e6:.0f} MB"
        if terminal:
            print("\r" + line, end="\n" if done >= self.size else "", flush=True)
        else:
            print(line, flush=True)


def _fetch(address: str, target: Path, size: int, fingerprint: str) -> None:
    """What was received before an interruption is kept, and the next try goes on from there."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part, progress = target.with_suffix(".part"), Progress(target.name, size)
    try:
        with part.open("ab") as file:
            if (have := file.tell()) < size:
                request = urllib.request.Request(address, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(request, timeout=60) as answer:
                    if have and answer.status != 206:  # this server starts again from the first byte
                        file.truncate(0)
                    while piece := answer.read(PIECE):
                        file.write(piece)
                        progress(file.tell())
    except (OSError, HTTPException) as error:
        raise FetchError(f"{target.name} could not be fetched ({error}). Start again with the same command: it goes on where it stopped.") from None
    if part.stat().st_size < size:
        raise FetchError(f"The connection stopped before the end of {target.name}. Start again with the same command: it goes on where it stopped.")
    found = hashlib.sha256()
    with part.open("rb") as file:
        while piece := file.read(PIECE):
            found.update(piece)
    if part.stat().st_size != size or found.hexdigest() != fingerprint:
        part.unlink()
        raise FetchError(f"The file received is not the {target.name} of this version. It was deleted. Update the project, then try again.")
    part.replace(target)
