"""Ninth round: the voices of assistants. ChatGPT was recognised, but never Claude nor Grok.

    python research/assistants.py fetch               # the first seconds of the clips of assistants.csv, 5 MB
    python research/assistants.py windows             # training windows: assistants.npy and assistants.json
    python research/today.py hear pellav2 assistants  # what the own ear of Max hears in them
    python research/assistants.py compare             # what the committees say of voices they never met, before and now
    python research/live.py assistants max            # the examination: through the application, in four situations

Claude speaks with the voices of ElevenLabs, a company that Anthropic names among its subcontractors. The application of
Grok has a voice agent of its own. No public collection holds the application of Claude, so the voices that ElevenLabs
offers stand for it. For Grok there are both: the voices that xAI sells, and a few minutes of the agent on a telephone line.

Of the voices of ElevenLabs, 38 are for the training and 8 for the examination. The 8 voices sold by xAI are for the
training. The agent of Grok is only in the examination.
"""

import csv
import json
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, RATE, gentle  # noqa: E402

FOLDER, LIST = DATA / "assistants", HERE / "assistants.csv"
ROWS = "https://datasets-server.huggingface.co/rows"
SOURCES = {  # where it is, licence, column that holds the sound
    "ElevenLabs library": ("WpythonW/elevenlabs-0.9test", "Apache 2.0", "audio_path"),
    "Grok": ("twangodev/radiotalk-us-audio-grok-clean", "CC BY 4.0", "audio"),
    "Grok agent": ("samtiz/tau2-voice-grok-tool-mentor-trajectories", "not stated", ""),
}
CALL = "trajectories/grok-voice-tool-mentor-airline/artifacts/task_0/sim_d705beeb-2d78-4e8f-b72f-e1ad84088041/audio/both.wav"  # two sides at 8 kHz; the agent is on the second one
WINDOWS = {"ElevenLabs library": 16, "Grok": 24}  # of each clip, as they are and as many through a loudspeaker or a video


def listed() -> list[dict]:
    """The clips, each with the committee that never hears it: the voices of a source go to the three committees in turn."""
    with LIST.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    turn = dict.fromkeys(SOURCES, 0)
    for row in rows:
        row["fold"] = turn[row["source"]] % 3 if row["part"] == "learn" else -1
        turn[row["source"]] += row["part"] == "learn"
    return rows


def sound(row: dict) -> Path:
    return FOLDER / f"{row['source']} {zlib.crc32(row['voice'].encode()):08x}.flac"


def fetch() -> None:
    """`place` is a row of the collection, or a second of the call."""
    import requests
    import soundfile
    import soxr

    from get_data import CONNECTION, note, reserve, used
    from remote import REQUEST, decode

    FOLDER.mkdir(parents=True, exist_ok=True)
    left, session = [row for row in listed() if not sound(row).exists()], requests.Session()
    if left:
        note("huggingface.co, connections", 2 * CONNECTION)
    for row in left:
        (name, _, column), place, size, url, start = SOURCES[row["source"]], int(row["place"]), int(row["size"]), None, 0
        reserve(size + 5 * REQUEST)
        if column:
            answer = session.get(ROWS, params={"dataset": name, "config": "default", "split": "train", "offset": place, "length": 1}, timeout=60)
            note(f"{name}, row {place}", len(answer.content) + REQUEST)
            url = answer.json()["rows"][0]["row"][column][0]["src"]
        else:
            url, start = f"https://huggingface.co/datasets/{name}/resolve/main/{CALL}", 44 + place * 4 * 8000
        with session.get(url, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=60, stream=True) as answer:
            if answer.status_code != 206:  # never accept a whole file
                raise SystemExit(f"{row['voice']}: no partial download ({answer.status_code})")
            data = answer.content
        note(f"{name}, {row['voice']}", len(data) + REQUEST)
        x = decode(data) if column else soxr.resample(np.frombuffer(data[: len(data) // 4 * 4], np.int16).reshape(-1, 2)[:, 1].astype(np.float32) / 32768, 8000, RATE)
        soundfile.write(sound(row), x, RATE, subtype="PCM_16")
        print(f"{row['source']:20s}{row['voice'][:44]:46s}{len(x) / RATE:5.1f} s", flush=True)
    print(f"{sum(sound(row).exists() for row in listed())} clips, {used() / 1e6:.2f} MB used so far")


def windows() -> None:
    """The recipe of the eighth round: see `windows` and `prepare` in today.py."""
    from today import prepare

    jobs = []
    for row in listed():
        if row["part"] == "learn":
            about = {"from": "today", "set": row["source"], "system": row["source"], "real": 0, "voice": row["voice"], "clip": sound(row).stem, "fold": row["fold"], "part": "train", "version": "tts"}
            jobs += [(sound(row), about | {"path": path}) for path in ("plain", "") for _ in range(WINDOWS[row["source"]])]
    prepare("assistants", jobs, 90)


def compare() -> None:
    """The share of the windows of recent voices that get a clear answer, at the limits of the application, with the decisions
    of the eighth round and with the new ones. Each window is judged by the committee that never met its voice."""
    from small import answers
    from wide import committees

    rows, heard = json.loads((DATA / "assistants.json").read_text(encoding="utf-8")), np.load(DATA / "assistants.pellav2.npy", mmap_mode="r")
    xl, fold, places = committees(np.load(DATA / "assistants.npy", mmap_mode="r"), DATA / "assistants.xl.npy"), [row["fold"] for row in rows], np.arange(len(rows))
    older = json.loads((DATA / "today.json").read_text(encoding="utf-8"))
    mine = np.array([row["from"] == "today" for row in older])
    every, found = [*rows, *(row for row in older if row["from"] == "today")], {}
    name, way = np.array([row["set"] + ", people" * row["real"] for row in every]), np.array([row["path"] == "plain" for row in every])
    for when, folder, about in (("before", DATA / "round8", DATA / "round8" / "max.json"), ("now", DATA, HERE.parent / "voicecheck" / "models" / "max.json")):
        numbers, limits = dict(np.load(folder / "max.npz")), json.loads(about.read_text(encoding="utf-8"))
        own = np.concatenate([answers(numbers, heard[some][:, numbers["layers"]].astype(np.float32)) for some in np.array_split(places, 4)], axis=1)
        scores = np.concatenate([(xl + own)[fold, places], np.load(folder / "today.max.npy")[mine]])
        for one in sorted(set(name)):
            for where, these in (("as it is", way), ("loudspeaker or video", ~way)):
                if (some := (name == one) & these & ~np.isnan(scores)).any():
                    line = found.setdefault(f"{one}, {where}", {"windows": int(some.sum())})
                    line[when] = {"synthetic": float(np.mean(scores[some] <= limits["synthetic_below"])), "real": float(np.mean(scores[some] >= limits["real_above"]))}
    for one, line in found.items():
        print(f"{one:44s}{line['windows']:6d} windows   " + "   ".join(f"{when}: synthetic {100 * line[when]['synthetic']:3.0f} %, real {100 * line[when]['real']:3.0f} %" for when in ("before", "now")))
    (DATA / "assistants.results.json").write_text(json.dumps(found, indent=1), encoding="utf-8")


if __name__ == "__main__":
    steps = {"fetch": fetch, "windows": windows, "compare": compare}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    gentle(2**28 if sys.argv[1] == "fetch" else 2**30)
    steps[sys.argv[1]]()
