"""Fetch the few voices the study needs, and count every byte.

    python research/get_data.py readers    # 30 LibriVox readers, 9 seconds each
    python research/get_data.py neural     # 30 Microsoft neural voices (needs edge-tts)
    python research/get_data.py piper      # 12 voices of the free synthesiser Piper, 9 seconds each
    python research/get_data.py vocoder    # HiFi-GAN V2, 3.5 MB

Everything goes to ~/voicecheck-data, or to the folder named by VOICECHECK_DATA. Files already
there are not fetched again. The script stops before the total reaches LIMIT.
"""

import asyncio
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, RATE  # noqa: E402

LIMIT = 562_000_000  # 310 MB for the published layers of pellav2.py and the second examination, 150 for the voices of today.py, the last 6 for those of assistants
CONNECTION = 6_000  # rough cost of opening a secure connection, on top of the content
LOG = DATA / "downloads.csv"
TURN = threading.Lock()  # several downloads may run side by side
PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
VOCODER = "https://github.com/coqui-ai/TTS/releases/download/v0.6.1_models/vocoder_models--en--vctk--hifigan_v2.zip"


def used() -> int:
    if not LOG.exists():
        return 0
    with TURN, LOG.open(encoding="utf-8", newline="") as file:
        return sum(int(row["bytes"]) for row in csv.DictReader(file))


def note(what: str, size: int) -> None:
    with TURN, LOG.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if file.tell() == 0:
            writer.writerow(["date", "what", "bytes"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M"), what, size])


def reserve(size: int) -> None:
    if used() + size > LIMIT:
        raise SystemExit(f"Stopped: {used() / 1e6:.2f} MB used, {size / 1e6:.2f} MB more would pass the limit.")


def to_wav(source: Path, target: Path, skip: float = 0.0) -> float:
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source), "-ss", str(skip), "-ac", "1", "-ar", str(RATE), str(target)]
    subprocess.run(command, check=True)
    import soundfile

    return soundfile.info(str(target)).duration


def readers(seconds: float = 9.0) -> None:
    import requests

    folder = DATA / "readers"
    folder.mkdir(parents=True, exist_ok=True)
    with (HERE / "readers.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    with requests.Session() as session:
        for row in rows:
            mp3 = folder / f"{row['id']}.mp3"
            if not mp3.exists():
                first = int(row["start"]) * 8000  # LibriVox publishes at 64 kbit/s
                size = int(seconds * 8000)
                reserve(size + CONNECTION)
                answer = session.get(row["url"], headers={"Range": f"bytes={first}-{first + size - 1}"}, timeout=40, stream=True)
                if answer.status_code != 206:
                    answer.close()
                    note(f"refused {row['id']}", CONNECTION)
                    print(f"{row['id']}: no partial download ({answer.status_code}), skipped")
                    continue
                mp3.write_bytes(answer.content)
                note(f"reader {row['id']}", len(answer.content) + CONNECTION)
            # the first frames of a cut MP3 are incomplete
            print(f"{row['id']:10s} {to_wav(mp3, mp3.with_suffix('.wav'), 0.2):5.1f} s")


def neural() -> None:
    import edge_tts

    folder = DATA / "neural"
    folder.mkdir(parents=True, exist_ok=True)
    texts = json.loads((HERE / "texts.json").read_text(encoding="utf-8"))
    with (HERE / "neural.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    async def say(row: dict, turn: asyncio.Semaphore) -> None:
        mp3 = folder / f"{row['voice']}.mp3"
        if mp3.exists():
            return
        async with turn:
            reserve(80_000)
            sound, extra = b"", 0
            async for piece in edge_tts.Communicate(texts[row["text"]], row["voice"]).stream():
                if piece["type"] == "audio":
                    sound += piece["data"]
                    extra += 130  # header of each message
                else:
                    extra += 400
            mp3.write_bytes(sound)
            note(f"neural {row['voice']}", len(sound) + extra + CONNECTION)

    async def everything() -> None:
        turn = asyncio.Semaphore(3)
        done = await asyncio.gather(*(say(row, turn) for row in rows), return_exceptions=True)
        for row, result in zip(rows, done):
            if isinstance(result, BaseException):
                print(f"{row['voice']}: {type(result).__name__} {result}")

    asyncio.run(everything())
    for mp3 in sorted(folder.glob("*.mp3")):
        print(f"{mp3.stem:24s} {to_wav(mp3, mp3.with_suffix('.wav')):5.1f} s")


def piper(size: int = 36_000) -> None:
    import requests

    folder = DATA / "piper"
    folder.mkdir(parents=True, exist_ok=True)
    with (HERE / "piper.csv").open(encoding="utf-8", newline="") as file, requests.Session() as session:
        for row in csv.DictReader(file):
            mp3 = folder / ("-".join(row["voice"].split("/")[1:3]) + ".mp3")
            if not mp3.exists():
                reserve(size + CONNECTION)
                answer = session.get(f"{PIPER}/{row['voice']}/samples/speaker_0.mp3", headers={"Range": f"bytes=0-{size - 1}"}, timeout=40, stream=True)
                if answer.status_code != 206:
                    answer.close()
                    note(f"refused {mp3.stem}", CONNECTION)
                    print(f"{mp3.stem}: refused ({answer.status_code})")
                    continue
                mp3.write_bytes(answer.content)
                note(f"piper {mp3.stem}", len(answer.content) + CONNECTION)
            print(f"{mp3.stem:20s} {to_wav(mp3, mp3.with_suffix('.wav')):5.1f} s")


def vocoder() -> None:
    import requests

    target = DATA / "vocoder" / Path(VOCODER).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        reserve(3_600_000)
        answer = requests.get(VOCODER, timeout=120)
        answer.raise_for_status()
        target.write_bytes(answer.content)
        note("HiFi-GAN V2", len(answer.content) + 2 * CONNECTION)
    print(target, target.stat().st_size)


if __name__ == "__main__":
    steps = {"readers": readers, "neural": neural, "piper": piper, "vocoder": vocoder}
    chosen = sys.argv[1:]
    if not chosen or any(name not in steps for name in chosen):
        print(__doc__)
        raise SystemExit(f"{used() / 1e6:.2f} MB used so far")
    for name in chosen:
        steps[name]()
    print(f"{used() / 1e6:.2f} MB used so far, limit {LIMIT / 1e6:.0f} MB")
