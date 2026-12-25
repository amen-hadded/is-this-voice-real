"""Last examination: engines that the training never heard.

    python research/external.py fetch           # the clips below, about 0.09 MB each
    python research/external.py fetch --more 5  # 5 clips of every reachable group, for a better connection
    python research/external.py score
    python research/external.py matlab "C:/Program Files/MATLAB/R2024b/toolbox/audio/samples"

The clips come from SONAR (Li et al., 2024), a public benchmark of recent synthesisers, in the
copy published by SpeechAntiSpoofingBenchmarks on Hugging Face (CC BY-NC 4.0). The two files weigh
527 MB. Each one is a list of groups of 100 clips, and the first clips of a group can be read
alone (remote.py), so only the first 4 seconds of a few clips are fetched. The list was written before
any of them was heard or scored. The limit of get_data.py stopped it after 9 clips out of 12.

The examples of MATLAB's audio toolbox are a third source of human voices, recorded by others with
other microphones, at 8 to 44 kHz. They cannot be redistributed. The list is every file whose name
announces a voice and which lasts five seconds or more; it was written before any was scored.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, RATE, WINDOW, gentle  # noqa: E402
from get_data import used  # noqa: E402
from remote import Remote, begin, decode, first  # noqa: E402

FOLDER = DATA / "external"
FILES = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SONAR/resolve/main/data/test-0000{}-of-00002.parquet"
# (file, group): the first clip of the group. Kinds alternate, in case the limit stops the list
CLIPS = {
    "OpenAI alloy": (0, 3), "real 1": (0, 11), "VALL-E": (0, 9), "real 2": (0, 16), "VoiceBox": (0, 10), "real 3": (1, 4),
    "XTTS 1": (1, 14), "real 4": (1, 9), "FlashSpeech": (0, 1), "real 5": (1, 12), "OpenAI onyx": (0, 7), "XTTS 2": (1, 17),
}

HUMANS = ("Counting-16-44p1-mono-15secs.wav", "FemaleVolumeUp-16-mono-11secs.ogg", "Hey-16-mono-6secs.ogg", "MaleVolumeUp-16-mono-6secs.ogg",
          "MultipleSpeakers-16-8-4channel-5secs.flac", "MusicAndSpeech-16-mono-14secs.ogg", "NoisySpeech-16-22p5-mono-5secs.wav",
          "Rainbow-16-8-mono-114secs.wav", "RainbowNoisy-16-8-mono-114secs.wav", "SpeechDFT-16-8-mono-5secs.wav")


def fetch(more: int) -> None:
    import requests
    import soundfile

    FOLDER.mkdir(parents=True, exist_ok=True)
    wanted = {name: (*place, 1) for name, place in CLIPS.items()}
    if more:
        wanted = {f"file {f} group {g}": (f, g, more) for f in (0, 1) for g in range(20)}
    files = {}
    with requests.Session() as session:
        for name, (f, g, count) in wanted.items():
            target = FOLDER / f"{name}.json"
            if target.exists():
                continue
            remote = files.get(f) or files.setdefault(f, Remote(session, FILES.format(f), f"SONAR file {f}"))
            group = remote.groups(FOLDER / f"footer{f}.bin").row_group(g)
            start, sound = begin(group.column(0)), begin(group.column(1))
            data, size = b"", sound - start + (56_000 if count == 1 else count * 160_000)
            for _ in range(4):  # the louder the voice, the more bytes per second
                data += remote.get(f"{start + len(data)}-{start + size - 1}", size - len(data))
                sounds = [decode(clip) for clip in first(data[sound - start :], count)]
                heard = len(sounds[-1])
                if heard >= WINDOW or count > 1:
                    break
                size += max(2_000, int((WINDOW - heard) / max(heard, RATE) * (size - sound + start) * 1.03))
            names = [label.decode() for label in first(data, count)]
            for i, x in enumerate(sounds):
                soundfile.write(FOLDER / f"{name}{f' {i}' if count > 1 else ''}.wav", x[: 10 * RATE], RATE, subtype="PCM_16")
            target.write_text(json.dumps(names), encoding="utf-8")
            print(f"{name:14s} {names[0]:50s} {heard / RATE:5.2f} s, {len(data)} bytes", flush=True)
    print(f"{used() / 1e6:.2f} MB used so far")


def judge(sounds: dict, target: Path) -> None:
    """What the application says about each sound, with every model present on this computer. `sounds`: {name: (real, sound)}."""
    from voicecheck import stream
    from voicecheck.detector import Detector, available

    models, table = available(), [{"clip": label, "real": real} for label, (real, _) in sounds.items()]
    for name in models:  # one model in memory at a time
        detector = Detector(name)
        for row, (_, x) in zip(table, sounds.values()):
            readings = [reading for _, some in stream.read_recording(x, detector) for reading in some]
            result = stream.summary(readings, detector)
            row[name] = {"score": result["average"], "verdict": result["verdict"]}
        del detector
    table.sort(key=lambda row: (row["real"], row["clip"]))
    print(f"{'':46s}" + "".join(f"{name:>22s}" for name in models))
    for row in table:
        cells = [f"{row[name]['verdict']} {row[name]['score']:+.1f}" if row[name]["score"] is not None else row[name]["verdict"] for name in models]
        print(f"{row['clip']:46s}" + "".join(f"{cell:>22s}" for cell in cells))
    for name in models:
        for real in (False, True):
            said = [row[name]["verdict"] for row in table if row["real"] == real]
            if said:
                print(f"{name}: {len(said)} {'real' if real else 'synthetic'} voices, called " + ", ".join(f"{word} {said.count(word)}" for word in ("synthetic", "partly", "unsure", "real", "waiting")))
    target.write_text(json.dumps(table, indent=1), encoding="utf-8")


def score() -> None:
    import soundfile

    sounds = {}
    for labels in sorted(FOLDER.glob("*.json")):
        names = json.loads(labels.read_text(encoding="utf-8"))
        for i, label in enumerate(names):
            sounds[label] = label.startswith("real_samples/"), soundfile.read(FOLDER / f"{labels.stem}{f' {i}' if len(names) > 1 else ''}.wav", dtype="float32")[0]
    judge(sounds, DATA / "external.json")


def matlab(folder: Path) -> None:
    from voicecheck import audio

    judge({name: (True, audio.load(folder / name)) for name in HUMANS}, DATA / "external.matlab.json")


if __name__ == "__main__":
    gentle()
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("step", choices=("fetch", "score", "matlab"))
    options.add_argument("folder", nargs="?", type=Path, help="audio examples of MATLAB")
    options.add_argument("--more", type=int, default=0)
    chosen = options.parse_args()
    if chosen.step == "matlab":
        matlab(chosen.folder)
    else:
        fetch(chosen.more) if chosen.step == "fetch" else score()
