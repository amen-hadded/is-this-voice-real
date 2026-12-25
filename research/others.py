"""Clips of many other synthesisers, from collections published by other laboratories.

    python research/others.py contents       # the tables of contents, about 3 MB
    python research/others.py plan           # chooses the clips by fixed rules, writes others.csv
    python research/others.py fetch learn    # the clips used for the training, about 17 MB
    python research/others.py fetch test     # the clips of the examination, about 12 MB
    python research/others.py windows        # training windows made from the clips: others.npy and others.json
    python research/others.py windows rebuilt   # the same for the real clips, rebuilt by the three methods of fakes.py
    python research/others.py called         # a third of the training windows once more, after the codecs of calls
    python research/others.py rivals         # the scores that published detectors gave to the clips of the examination

Real and synthetic voices are taken from the same collection each time, so that the sound of a
collection does not tell the answer. Three collections are kept for the examination only: they are
those where the large published detectors were measured. Only the first seconds of each clip are
fetched, see remote.py. Licences are listed in COLLECTIONS; no sound is published here.
"""

import csv
import glob
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, RATE, WINDOW, gentle  # noqa: E402
from get_data import CONNECTION, note, reserve, used  # noqa: E402
from remote import REQUEST, Remote, begin, contents, decode, first, middle  # noqa: E402

FOLDER = DATA / "others"
LIST = HERE / "others.csv"
BENCHMARKS = "https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/{}/resolve/main/data/test-{:05d}-of-{:05d}.parquet"
RUSSIAN = "https://huggingface.co/datasets/lab260/{}/resolve/main/data/raw-{:05d}-of-{:05d}.parquet"
# files that are opened, number of files, bytes asked for each clip, licence
COLLECTIONS = {
    "ASVspoof5": ((3, 90, 170), 200, 64_000, "ODC-By"),
    "ASVspoof2021_DF": ((10,), 80, 56_000, "ODbL"),
    "RuASD": (tuple(range(23)), 23, 76_000, "CC BY-NC 4.0"),
    "CVoiceFake_small": ((0, 3, 6, 7, 9, 12), 14, 33_000, "CC BY 4.0"),
    "SCDF": ((20, 27, 38, 40, 44, 49, 58, 75, 82, 83), 86, 66_000, "CC0"),
    "CD-ADD": ((6, 7), 8, 72_000, "CC BY 4.0"),
    "CFAD": ((0, 3, 6, 8, 11), 14, 64_000, "CC BY 4.0"),
    "DFADD": ((0, 1), 2, 80_000, "MIT"),
    "LibriSeVoc": ((1, 3, 5, 7), 8, 68_000, "CC BY-SA 4.0"),
    "EmoSpoofTTS": ((1, 4, 7), 9, 96_000, "CC BY 4.0"),
    # examination
    "InTheWild": ((1, 3, 5), 8, 66_000, "Apache 2.0"),
    "ODSS": ((1, 3, 4, 6), 8, 84_000, "CC BY-SA 4.0"),
    "DeepVoice": ((0, 1), 2, 66_000, "MIT"),
}
TEST = ("InTheWild", "ODSS", "DeepVoice")
# two large detectors (Ge et al., 2025), and the score they gave to every clip of a collection
RIVALS = ("Wav2Vec2-Small-AntiDeepfake", "MMS-300M-AntiDeepfake")
SCORES = "https://huggingface.co/SpeechAntiSpoofingBenchmarks/{0}/resolve/main/.eval_results/SpeechAntiSpoofingBenchmarks/{1}/scores.txt"
COLUMNS = ("part", "stage", "collection", "file", "group", "place", "real", "system", "clip")
SHUFFLED = {"ASVspoof5": 105, "ASVspoof2021_DF": 77, "InTheWild": 78}  # not sorted: what the first clip of so many groups is must be asked
# clips wanted: {pattern of the system: number of clips for each system it matches}
WANTED = {
    "RuASD": {"fake .*": 1, "real (CommonVoice|GOLOS|SOVA-YT)": 3, "real OpenSTT": 4, "real RuLS": 2, "real (Deep-Speech|M-AILABS|RUSLAN|SOVA-AB|SOVA-D)": 1},
    "CVoiceFake_small": {"(de|it) real": 6, "fr real": 8, ".*(griffin_lim|melgan|wavegan|world).*": 2},
    "SCDF": {".*(vc|tts|v2)": 1, "(en|es)_.*real": 2, "fr_male_real": 2, "fr_female_real": 4},
    "CD-ADD": {"real": 10, "(openvoice|yourTTS|seamless|whisperSpeech|valle)": 3},
    "CFAD": {"fake_clean .*": 1, "real (aishell1|magicread)": 3, "real thchs30": 2},
    "DFADD": {"real": 6, "[^r].*": 2},
    "LibriSeVoc": {"real": 4, "[^r].*": 2},
    "EmoSpoofTTS": {"CosyVoice": 2, "(StyleTTS2|F5TTS)": 1},
    "ASVspoof5": {"real": 14, "A.*": 2},
    "ASVspoof2021_DF": {"real": 4, "[^r].*": 1},
    "InTheWild": {".*": 78},
    "ODSS": {"real (hifi-tts|hui-acg|openslr-es)": 7, "fastpitch-hifigan hifi-tts": 2, "(fastpitch-hifigan|vits) (hui-acg|openslr-es)": 5},
    "DeepVoice": {"FAKE": 23, "real": 21},
}
# Microsoft, Piper and Windows voices are already among ours, and each is left out in turn to play the unknown synthesiser
OURS = ("edge_tts", "piperTTS", "pyx3TTS")


def url(name: str, file: int) -> str:
    return (RUSSIAN if name == "RuASD" else BENCHMARKS).format(name, file, COLLECTIONS[name][1])


def table(name: str, file: int) -> Path:
    return FOLDER / "contents" / f"{name}.{file}.bin"


def system(name: str, path: str) -> str:
    """What made the clip, from its path; "real" for a human voice."""
    part = path.split("/")
    if name == "DFADD":
        found = part[0].replace("DATASET_", "")
    elif name == "CVoiceFake_small":
        found = f"{part[0]} {part[1].replace('_generated', '')}"
    elif name == "CD-ADD":
        found = part[-1].split(".")[0]
    elif name == "CFAD":
        found = part[1].replace("real_clean", "real") + " " + part[2]
    elif name in ("EmoSpoofTTS", "LibriSeVoc"):
        found = part[0]
    elif name == "SCDF":
        found = re.sub(r"_\d+_\d+\.flac$", "", part[1])
    elif name == "ODSS":
        found = " ".join(part[:2])
    else:
        found = part[0]
    return re.sub(r"\b(VCTK_BONAFIDE|Bonafide|natural|gt|REAL)\b", "real", found)


def main_contents() -> None:
    import requests

    def read(k: tuple) -> None:
        name, file = k
        if not table(name, file).exists():
            with requests.Session() as session:
                Remote(session, url(name, file), f"{name} {file}").groups(table(name, file))

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(read, [(name, file) for name, (files, *_) in COLLECTIONS.items() for file in files]))
    print(f"{used() / 1e6:.2f} MB used so far")


def groups() -> list[dict]:
    """Every group whose first clip can be fetched, with the first and the last path when the collection is sorted."""
    found = []
    for name, (files, *_) in COLLECTIONS.items():
        for file in files:
            about = contents(table(name, file))
            for g in range(about.num_row_groups):
                columns = [about.row_group(g).column(c) for c in range(about.num_columns)]
                known = columns[0].statistics
                row = {"collection": name, "file": file, "group": g, "first": known.min, "last": known.max}
                if name not in SHUFFLED:
                    row["system"], last = system(name, known.min), system(name, known.max)
                    if name == "RuASD":  # this one has a column for that
                        label, subset = (next(c.statistics for c in columns if c.path_in_schema == wanted) for wanted in ("label", "subset"))
                        row["system"], last = f"{label.min} {subset.min}", f"{label.max} {subset.max}"
                    row["pure"] = row["system"] == last
                found.append(row)
    return found


def spread(items: list, count: int) -> list:
    """`count` items at equal distances."""
    count = min(count, len(items))
    return [items[int((k + 0.5) * len(items) / count)] for k in range(count)]


def ask(rows: list) -> None:
    """In a collection that is not sorted, what the first clip of a group is: the beginning of its last column says it."""
    import requests

    kept = FOLDER / "first.json"
    known = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}

    def read(file: tuple) -> dict:
        name, number = file
        waiting = [row for row in rows if (row["collection"], row["file"]) == file and f"{name} {number} {row['group']}" not in known]
        if not waiting:
            return {}
        about, found = contents(table(name, number)), {}
        with requests.Session() as session:
            remote = Remote(session, url(name, number), f"{name} {number}")
            for row in waiting:
                start = begin(about.row_group(row["group"]).column(4))
                found[f"{name} {number} {row['group']}"] = json.loads(first(remote.get(f"{start}-{start + 479}", 480))[0])
        return found

    with ThreadPoolExecutor(3) as pool:
        for found in pool.map(read, sorted({(row["collection"], row["file"]) for row in rows})):
            known |= found
            kept.write_text(json.dumps(known, indent=0), encoding="utf-8")
    for row in rows:
        said = known[f"{row['collection']} {row['file']} {row['group']}"]
        row["clip"] = said["utterance_id"]
        if row["collection"] == "InTheWild":
            row["system"] = "real" if said["label"].startswith("bona") else "fake"
        else:
            attack = said.get("attack_id", "")
            row["system"] = f"{attack} {said.get('source', '')}".strip() if attack not in ("", "-", "bonafide", None) else "real"


def plan() -> None:
    """Choose the clips. No sound is needed for that, and the choice only depends on this file."""
    every, chosen = groups(), []
    for name in COLLECTIONS:
        rows = [row for row in every if row["collection"] == name]
        if name in SHUFFLED:
            rows = spread(rows, SHUFFLED[name])
            ask(rows)
        by = defaultdict(list)
        for row in rows:
            if name not in SHUFFLED:
                row["clip"] = row["first"]
                if not row["pure"] and name != "CD-ADD" and not row["system"].endswith("real"):
                    continue
                row["share"] = 1.0 if row["pure"] else 0.35  # of the group that is certainly the same thing
            by[row["system"]].append(row)
        for what, rows in by.items():
            count = next((n for pattern, n in WANTED[name].items() if re.fullmatch(pattern, what)), 0)
            if any(word in what for word in OURS):
                count = 0
            flac = name in ("SCDF", "DeepVoice") and "real" in what
            for k, row in enumerate(spread(rows, count) if not flac else rows):
                times = -(-count // len(rows)) if flac else 1  # too few groups: several places in each of them
                for n in range(times):
                    place = round(row["share"] * n / times, 3) if flac else 0
                    chosen.append({**row, "part": "test" if name in TEST else "learn", "place": place, "real": int("real" in what.split() or what.endswith("_real")), "n": k * times + n})
                    if place:
                        chosen[-1]["clip"] = f"{row['clip']} and following"
    # first stage: half of the clips for the training, in every collection and for most systems
    counts = defaultdict(int)
    for row in chosen:
        key = row["collection"], row["real"]
        row["stage"] = 0 if row["part"] == "test" else 1 + counts[key] % 2
        counts[key] += 1
    with LIST.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(chosen)
    for name in COLLECTIONS:
        rows = [row for row in chosen if row["collection"] == name]
        cost = len(rows) * (COLLECTIONS[name][2] + 2_500) / 1e6
        print(f"{name:18s} {sum(row['real'] for row in rows):3d} real, {sum(not row['real'] for row in rows):3d} synthetic by {len({row['system'] for row in rows if not row['real']}):2d} systems, about {cost:4.1f} MB")
    print(f"{len(chosen)} clips, {used() / 1e6:.2f} MB used so far")


def listed() -> list[dict]:
    with LIST.open(encoding="utf-8", newline="") as file:
        return [{**row, **{k: int(row[k]) for k in ("stage", "file", "group", "real")}, "place": float(row["place"])} for row in csv.DictReader(file)]


def sound(row: dict) -> Path:
    return FOLDER / "clips" / f"{row['collection']} {row['file']} {row['group']} {row['place']:g}.flac"


def take(remote: Remote, group, row: dict) -> list[np.ndarray]:
    """The beginning of a clip. In a group made of a single thing, a short clip leaves room for the next one."""
    column = group.column(1)
    size, start, packed = COLLECTIONS[row["collection"]][2], begin(column), column.compression != "UNCOMPRESSED"
    if row["place"] and not row["pure"]:  # does this place still belong to the same voices?
        paths = begin(group.column(0))
        names = [system(row["collection"], path.decode()) for path in first(remote.get(f"{paths}-{start - 1}", start - paths), 10_000)]
        if names[int(min(1, row["place"] * 1.6) * len(names))] != row["system"]:
            print(f"{sound(row).stem}: too close to other voices, left out")
            return []
    start += int(row["place"] * column.total_compressed_size)
    data = remote.get(f"{start}-{start + size - 1}", size)
    if row["place"]:
        return [decode(middle(data))]
    return [decode(clip) for clip in first(data, 3 if row["pure"] and row["part"] == "learn" else 1, packed)]


def fetch(part: str, stage: str = "") -> None:
    import requests
    import soundfile

    pure = {(row["collection"], row["file"], row["group"]): row.get("pure", False) for row in groups()}
    rows = [{**row, "pure": pure[row["collection"], row["file"], row["group"]]} for row in listed() if row["part"] == part and stage in ("", str(row["stage"]))]
    (FOLDER / "clips").mkdir(exist_ok=True)

    def read(file: tuple) -> list[str]:
        name, number = file
        waiting, said = [row for row in rows if (row["collection"], row["file"]) == file and not sound(row).exists()], []
        if waiting:
            about = contents(table(name, number))
            with requests.Session() as session:
                remote = Remote(session, url(name, number), f"{name} {number}")
                for row in waiting:
                    found = [x for x in take(remote, about.row_group(row["group"]), row) if len(x)]
                    for k, x in enumerate(found):
                        if k == 0 or len(x) >= 1.5 * RATE:
                            soundfile.write(sound(row).with_stem(sound(row).stem + f" +{k}" * bool(k)), x, RATE, subtype="PCM_16")
                    said.append(f"{sound(row).stem:28s} {row['system']:32s} " + " ".join(f"{len(x) / RATE:.1f}" for x in found) + " s")
        return said

    with ThreadPoolExecutor(3) as pool:
        for said in pool.map(read, sorted({(row["collection"], row["file"]) for row in rows})):
            for line in said:
                print(line, flush=True)
    print(f"{used() / 1e6:.2f} MB used so far")


def talking(x: np.ndarray) -> float:
    """Seconds of speech in a clip, for the detector of speech of the application. Clips with less than half a second are useless."""
    from build import speech

    return float((speech(x) > 0.5).sum() * 512 / RATE)


def lasting(x: np.ndarray) -> np.ndarray:
    """A clip shorter than a window is repeated."""
    return np.tile(x, -(-WINDOW // len(x)))[:WINDOW] if len(x) < WINDOW else x


def windows(what: str = "others", each: int = 24) -> None:
    """Training windows: each clip `each` times, under the random conditions of the other training windows.

    With "rebuilt", the real clips only, each rebuilt by the three methods of fakes.py: synthetic voices
    that share the speaker, the room and the microphone of the real ones.
    """
    import soundfile
    import soxr

    import conditions
    import fakes

    clips = [(row, file) for row in listed() if row["part"] == "learn" for file in sorted(sound(row).parent.glob(glob.escape(sound(row).stem) + "*.flac"))
             if file.stem == sound(row).stem or file.stem.startswith(sound(row).stem + " +")]
    silent = [file.stem for _, file in clips if talking(soundfile.read(file, dtype="float32")[0]) < 0.5]  # too short to judge anything
    clips = [(row, file) for row, file in clips if file.stem not in silent]
    print(f"{len(silent)} clips without speech: {silent}", flush=True)
    sounds = {file: soundfile.read(file, dtype="float32")[0] for _, file in clips}
    if what == "rebuilt":
        import torch

        torch.set_num_threads(1)
        fakes.hifigan()
        methods = tuple(fakes.METHODS) * 2
        clips = [(row, file) for row, file in clips if row["real"]]
        names = [(file, i) for _, file in clips for i in range(len(methods))]

        def rebuild(k: int) -> np.ndarray:
            x = sounds[names[k][0]][: 6 * RATE]
            # always six seconds: PyTorch keeps a plan in memory for every new length
            return fakes.make(methods[names[k][1]], np.pad(x, (0, 6 * RATE - len(x))), np.random.default_rng([22, k]))[: len(x)]

        with ThreadPoolExecutor(6) as pool:
            sounds = dict(zip(names, pool.map(rebuild, range(len(names)))))
        print(f"{len(names)} copies made", flush=True)
    bank = {"music": conditions.Bank("music", "train"), "voices": conditions.Bank("voices", "train")}

    def make(k: int) -> tuple[np.ndarray, dict]:
        rng = np.random.default_rng([20 if what == "others" else 21, k])
        row, file = clips[k // each]
        x, version = sounds.get(file), "real" if row["real"] else "tts"
        if what == "rebuilt":
            x, version = sounds[file, k % len(methods)], methods[k % len(methods)]
        if rng.random() < 0.6:  # a little faster or slower, as in draw.py
            x = soxr.resample(x, RATE, RATE / rng.uniform(0.86, 1.16))
        x = lasting(x)
        start = int(rng.integers(len(x) - WINDOW + 1))
        x = x[start : start + WINDOW]
        if rng.random() < 0.4:
            x = conditions.microphone(x, rng)
        x = conditions.anything(x, rng, bank)
        about = {"set": row["collection"], "system": row["system"], "real": row["real"], "stage": row["stage"], "clip": file.stem, "part": "train", "version": version}
        if what == "rebuilt":
            about |= {"real": 0, "system": version}
        return np.round(x * min(1, 0.99 / max(np.abs(x).max(), 1e-6)) * 32767).astype(np.int16), about

    began = time.time()
    out = np.lib.format.open_memmap(DATA / f"{what}.npy", "w+", np.int16, (len(clips) * each, WINDOW))
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for k, (x, about) in enumerate(pool.map(make, range(len(out)))):
            out[k] = x
            rows.append(about)
    out.flush()
    (DATA / f"{what}.json").write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(clips)} clips, {len(rows)} windows in {time.time() - began:.0f} s")


def rivals() -> None:
    """The scores that two large detectors gave to every clip of the examination, published with them."""
    import gzip

    import requests

    (FOLDER / "rivals").mkdir(exist_ok=True)
    for name in RIVALS:
        for collection in TEST:
            target = FOLDER / "rivals" / f"{name}.{collection}.txt"
            if not target.exists():
                reserve(700_000)
                with requests.get(SCORES.format(name, collection), headers={"Accept-Encoding": "gzip"}, stream=True, timeout=60) as answer:
                    answer.raise_for_status()
                    raw = answer.raw.read()
                note(f"scores of {name} on {collection}", len(raw) + CONNECTION + REQUEST)
                target.write_bytes(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
                print(f"{target.stem}: {len(raw) / 1e6:.2f} MB")
    print(f"{used() / 1e6:.2f} MB used so far")


def called(share: float = 1 / 3, size: int = 64) -> None:
    """A third of the training windows once more, after the codecs of calls, headphones and videos (conditions.CALLS).

    Real and synthetic voices are shuffled together, so that no codec goes with one of the two answers.
    """
    import conditions

    rng = np.random.default_rng(23)
    names = ("draw", "others", "rebuilt")
    sounds = {name: np.load(DATA / f"{name}.npy", mmap_mode="r") for name in names}
    rows = {name: json.loads((DATA / f"{name}.json").read_text(encoding="utf-8")) for name in names}
    places = [(name, int(i)) for name in names for i in rng.permutation(len(rows[name]))[: int(len(rows[name]) * share)]]
    places = [places[i] for i in rng.permutation(len(places))[: len(places) // size * size]]
    codecs, began = list(conditions.CALLS), time.time()
    out = np.lib.format.open_memmap(DATA / "called.npy", "w+", np.int16, (len(places), WINDOW))

    def send(b: int) -> str:
        x = np.stack([sounds[name][i] for name, i in places[b * size : (b + 1) * size]])
        out[b * size : (b + 1) * size] = conditions.call(x, codecs[b % len(codecs)], np.random.default_rng([24, b]))
        return codecs[b % len(codecs)]

    with ThreadPoolExecutor(5) as pool:
        used = list(pool.map(send, range(len(places) // size)))
    out.flush()
    about = [rows[name][i] | {"from": name, "window": i, "call": used[k // size]} for k, (name, i) in enumerate(places)]
    (DATA / "called.json").write_text(json.dumps(about), encoding="utf-8")
    print(f"{len(about)} windows in {time.time() - began:.0f} s")


if __name__ == "__main__":
    gentle()
    steps = {"contents": main_contents, "plan": plan, "fetch": fetch, "windows": windows, "called": called, "rivals": rivals}
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]](*sys.argv[2:])
