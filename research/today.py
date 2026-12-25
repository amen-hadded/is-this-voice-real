"""Eighth round: the voices of today, and voices that come out of a loudspeaker.

    python research/today.py plan      # chooses the clips by fixed rules, before any is heard: today.csv, 1 MB of lists
    python research/today.py fetch     # the first seconds of each clip, about 100 MB
    python research/today.py windows   # training windows: today.npy and today.json
    python research/today.py hear xlsr today      # what an ear hears in them; also pellav2. Goes on where it stopped

Someone held a telephone in front of the computer, with the voices of ChatGPT and Claude, and played videos made by a
machine. The answers were "not sure" and "sounds real". The detectors had learnt neither these engines nor this path.

The voices come from public collections that ask for no agreement (SOURCES). One clip out of three is kept for the last
examination. What is kept is a whole loudspeaker, a whole engine or a whole voice, never another clip of the same one.
"""

import csv
import json
import re
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import DATA, RATE, WINDOW, gentle  # noqa: E402
from get_data import CONNECTION, note, reserve, used  # noqa: E402
from remote import REQUEST, begin, contents, decode, first  # noqa: E402

FOLDER, LIST = DATA / "today", HERE / "today.csv"
API, FILES = "https://huggingface.co/api/datasets/{}/tree/main/{}", "https://huggingface.co/datasets/{}/resolve/main/{}"
SECONDS = 5.0  # what is kept of a clip: a window, and a little more to choose where it begins
COLUMNS = ("part", "collection", "real", "system", "voice", "path", "start", "size")
SOURCES = {  # where it is, licence
    "ReplayDF": ("mueller91/ReplayDF", "CC BY-NC-SA 4.0"),
    "ElevenLabs": ("laion/elevenlabs-v4-five-language-voice-acting", "CC BY 4.0"),
    "GPT-4o": ("laion/laions_got_talent", "Apache 2.0"),
    "Gemini": ("laion/gemini-2.5-pro-tts-voice-profiles", "CC BY 4.0"),
    "VoiceHub": ("kadirnar/voicehub-arena-seed-tts-eval", "not stated"),
    "Trelis": ("Trelis/tricky-tts-", "not stated"),
    "Videos": ("YUANHENG666/sora2_output", "not stated"),
    "YODAS": ("espnet/yodas", "CC BY 4.0"),
    "FLEURS": ("google/fleurs", "CC BY 4.0"),
}
LANGUAGES = ("en", "fr", "de", "es", "it", "pl")  # of ReplayDF
ENGINES = ("xtts_v2", "bark", "vits", "xtts_v1.1")
TRELIS = ("elevenlabs", "gpt-4o-mini-tts", "cartesia-sonic-3", "gemini-flash-tts", "gemini-pro-tts", "mistral", "orpheus", "kokoro", "chatterbox")
LONG = 12.0  # seconds kept of the clips of the examination, where the source has long ones: what the application says as time passes
# each committee of wide.py never hears one of the three makers, and a third of the devices, engines, voices and languages of the rest
MAKER = {"ElevenLabs": 0, "GPT-4o": 1, "Sora 2": 1, "Gemini": 2}
PATHS = {"played": 0.4, "video": 0.25, "both": 0.35}  # what happens to a voice before it reaches the application
PART = 1024  # windows prepared and written together
YOUTUBE = {"ar": 6, "fr": 8, "en": 10, "es": 4, "de": 4, "it": 4, "ru": 3, "pt": 3, "tr": 3, "hi": 3}  # real people on YouTube: files opened for each language
READ = ("ar_eg", "fr_fr", "en_us", "es_419", "de_de", "it_it", "ru_ru", "pt_br", "tr_tr", "hi_in", "sw_ke", "cmn_hans_cn")  # sentences read on telephones and computers


class Web:
    """Requests counted one by one, on a connection that stays open."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        note("huggingface.co, connection", CONNECTION)

    def list(self, place: str, path: str, count: int = 1000) -> list[dict]:
        """The names and sizes in a folder. Kept on the disk: a list is asked once."""
        kept = FOLDER / "lists" / (re.sub(r"[^\w.-]+", "_", f"{place} {path} {count}") + ".json")
        if not kept.exists():
            answer = self.session.get(API.format(place, path), params={"limit": count}, timeout=40)
            note(f"list of {place} {path}", len(zlib.compress(answer.content)) + REQUEST)
            if answer.status_code != 200:
                return []
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps([{k: row.get(k) for k in ("type", "path", "size")} for row in answer.json()]), encoding="utf-8")
        return json.loads(kept.read_text(encoding="utf-8"))

    def piece(self, place: str, path: str, start: int, size: int) -> bytes:
        reserve(size + REQUEST)
        note(f"{place} {path[-60:]}", size + REQUEST)  # before the answer: a program that is stopped on the way has counted it
        with self.session.get(FILES.format(place, path), headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=60, stream=True) as answer:
            if answer.status_code != 206:  # never accept a whole file
                raise OSError(f"{path}: no partial download ({answer.status_code})")
            return answer.content


def spread(items: list, count: int) -> list:
    """`count` items at equal distances."""
    count = min(count, len(items))
    return [items[int((k + 0.5) * len(items) / count)] for k in range(count)]


def plan() -> None:
    web, rows = Web(), []

    def put(collection: str, real: int, system: str, voice: str, path: str, start: int = 0, size: int = 0) -> None:
        rows.append(dict(zip(COLUMNS, ("", collection, real, system, voice, path, start, size))))

    # loudspeakers and microphones: for each pair, a person and a machine, the languages and the engines in turn
    place = SOURCES["ReplayDF"][0]
    for i, pair in enumerate(row["path"].split("/")[1] for row in web.list(place, "wav") if row["type"] == "directory"):
        said = FOLDER / "rooms" / f"{pair}.txt"
        if not said.exists():
            said.parent.mkdir(parents=True, exist_ok=True)
            try:
                said.write_bytes(web.piece(place, f"aux/{pair}/info.txt", 0, 200))
            except OSError:
                said.write_text("unknown\nunknown", encoding="utf-8")
        speaker = said.read_text(encoding="utf-8", errors="replace").strip().splitlines()[0].strip()
        for real, folder in ((1, f"benign/{LANGUAGES[i % 6]}"), (0, f"spoof/{ENGINES[i % 4]}/{LANGUAGES[(i // 4 + i) % 6]}")):
            if some := [row for row in web.list(place, f"wav/{pair}/{folder}", 1) if row["type"] == "file"]:
                put("ReplayDF", real, "played" if real else f"{folder.split('/')[1]}, played", speaker, some[0]["path"], 0, int(44 + SECONDS * 44_100))
    # voices of ChatGPT: two files for each voice
    names = [row["path"] for row in web.list(SOURCES["GPT-4o"][0], "") if row["path"].endswith(".tar")]
    for voice in ("alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"):
        for name in spread([name for name in names if re.search(rf"[-_]{voice}[-_+]", name)], 2):
            put("GPT-4o", 0, "GPT-4o", voice, name, 0, int(556 + SECONDS * 48_000))
    # ElevenLabs: two clips in each file. Their names, with the language and the voice, are written before the sound
    kept = FOLDER / "lists" / "elevenlabs.json"
    known = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}
    for row in web.list(SOURCES["ElevenLabs"][0], "raw"):
        at = 0
        for _ in range(2):
            if f"{row['path']} {at}" not in known:
                head = web.piece(SOURCES["ElevenLabs"][0], row["path"], at, 512)
                known[f"{row['path']} {at}"] = head[:100].rstrip(b"\0").decode(), int(head[124:136].rstrip(b"\0 "), 8)
                kept.write_text(json.dumps(known), encoding="utf-8")
            name, size = known[f"{row['path']} {at}"]
            put("ElevenLabs", 0, f"ElevenLabs v4, {name.split('-')[3]}", Path(name).stem.split("-")[-1], row["path"], at, int(1_024 + SECONDS * 16_400))
            at += 512 + (size + 511) // 512 * 512
    for row in spread([row for row in web.list(SOURCES["Gemini"][0], "") if row["path"].endswith(".tar")], 21):
        put("Gemini", 0, "Gemini 2.5 Pro", Path(row["path"]).stem, row["path"], 0, int(24_000 + SECONDS * 48_000))
    for row in web.list(SOURCES["VoiceHub"][0], "audio_shards"):  # 33 engines, one voice for each
        put("VoiceHub", 0, Path(row["path"]).stem, Path(row["path"]).stem, row["path"], 0, min(780_000, int(row["size"] / 1088 * 1.05)))
    for name in TRELIS:
        for k in range(4):
            put("Trelis", 0, name, f"{name} {k}", f"data/train-00000-of-00001.parquet#{k}")
    for k in range(1, 51):  # fifty videos, whose sound is also in a file of its own
        put("Videos", 0, "Sora 2", f"video {k}", f"video_{k:03d}/video_{k:03d}_audio.mp3", 0, 125_000)
    for language, count in YOUTUBE.items():
        for row in spread(web.list(SOURCES["YODAS"][0], f"data/{language}000/audio"), count):
            put("YODAS", 1, "person", row["path"], row["path"], 0, 190_000)
    for language in READ:
        for part in ("dev", "test"):
            put("FLEURS", 1, "person", f"{language} {part}", f"data/{language}/audio/{part}.tar.gz", 0, 230_000)
    share(rows)
    with LIST.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for name in SOURCES:
        some = [row for row in rows if row["collection"] == name]
        print(f"{name:12s}{len(some):4d} clips, {sum(row['part'] == 'exam' for row in some):3d} for the examination, about {sum(row['size'] + REQUEST for row in some) / 1e6:5.1f} MB")
    print(f"{used() / 1e6:.2f} MB used so far")


def share(rows: list) -> None:
    """Whole loudspeakers, engines or voices are kept for the examination, a third of the clips, and all those of Trelis."""
    for name in SOURCES:
        some, kept = [row for row in rows if row["collection"] == name], 0
        for voice in sorted({row["voice"] for row in some}, key=lambda voice: zlib.crc32(f"{name} {voice}".encode())):
            mine = [row for row in some if row["voice"] == voice]
            away = name == "Trelis" or kept + len(mine) <= -(-len(some) // 3)
            kept += away * len(mine)
            for row in mine:
                row["part"] = "exam" if away else "learn"


def members(data: bytes) -> list[tuple[str, bytes]]:
    """The files of the beginning of a tar archive. The last one may be cut."""
    i, found = 0, []
    while i + 512 <= len(data) and data[i]:
        size = int(data[i + 124 : i + 136].rstrip(b"\0 ") or b"0", 8)
        if data[i + 156 : i + 157] in (b"0", b"\0"):
            found.append((data[i : i + 100].rstrip(b"\0").decode(errors="replace"), data[i + 512 : i + 512 + size]))
        i += 512 + (size + 511) // 512 * 512
    return found


def sound(row: dict) -> Path:
    place = zlib.crc32(f"{row['path']} {row['start']}".encode())
    return FOLDER / "clips" / f"{row['collection']} {place:08x}.flac"


def take(web: Web, row: dict) -> np.ndarray:
    """The first seconds of a clip, at 16 kHz."""
    name, place = row["collection"], SOURCES[row["collection"]][0]
    exam = name == "YODAS" and row["part"] == "exam"
    data = web.piece(place, row["path"], int(row["start"]), int(row["size"]) * (2 if exam else 1))
    if name in ("ReplayDF", "Videos"):
        return decode(data)
    if name in ("YODAS", "FLEURS"):
        data = zlib.decompressobj(31).decompress(data)
    # long names are cut in these archives, without their extension: a sound is known by its first bytes
    some = [file for _, file in members(data) if file.startswith((b"RIFF", b"ID3", b"\xff\xfb", b"\xff\xf3", b"fLaC"))]
    sounds = [decode(file) for file in (some if exam else some[: 3 if name == "YODAS" else 1])]
    return np.concatenate(sounds) if sounds else np.zeros(0, np.float32)


def sheets(web: Web, name: str) -> list[np.ndarray]:
    """The first four clips of a set of Trelis, a small Parquet file."""
    place, path = SOURCES["Trelis"][0] + name, "data/train-00000-of-00001.parquet"
    size = next(row["size"] for row in web.list(place, "data"))
    kept = FOLDER / "lists" / f"{name}.bin"
    if not kept.exists():
        length = struct.unpack("<I", web.piece(place, path, size - 8, 8)[:4])[0]
        kept.write_bytes(web.piece(place, path, size - 8 - length, length + 8))
    group = contents(kept).row_group(0)
    column = next(group.column(c) for c in range(group.num_columns) if group.column(c).path_in_schema.endswith("bytes"))
    each = column.total_compressed_size / group.num_rows
    data = web.piece(place, path, begin(column), min(column.total_compressed_size, int(5 * each)))
    return [decode(file) for file in first(data, 4, column.compression != "UNCOMPRESSED")]


def fetch() -> None:
    import soundfile

    rows = listed()
    (FOLDER / "clips").mkdir(parents=True, exist_ok=True)
    web = Web()

    def keep(row: dict, x: np.ndarray) -> str:
        if len(x) >= RATE:
            soundfile.write(sound(row), x[: int((LONG if row["part"] == "exam" or row["collection"] == "Videos" else SECONDS + 3) * RATE)], RATE, subtype="PCM_16")
        else:  # never asked twice
            sound(row).with_suffix(".nothing").touch()
        return f"{row['collection']:11s} {row['system']:28s} {len(x) / RATE:5.1f} s"

    def read(row: dict) -> str:
        try:
            return keep(row, take(web, row))
        except (OSError, ValueError, StopIteration, IndexError, TypeError, struct.error, zlib.error) as error:
            sound(row).with_suffix(".nothing").touch()
            return f"{row['collection']:11s} {row['path'][-50:]}: {type(error).__name__} {error}"

    def asked(row: dict) -> bool:
        return sound(row).exists() or sound(row).with_suffix(".nothing").exists()

    with ThreadPoolExecutor(2) as pool:
        for said in pool.map(read, [row for row in rows if row["collection"] != "Trelis" and not asked(row)]):
            print(said, flush=True)
    for name in TRELIS:
        some = [row for row in rows if row["system"] == name and row["collection"] == "Trelis"]
        if not all(asked(row) for row in some):
            for row, x in zip(some, sheets(web, name)):
                print(keep(row, x), flush=True)
    print(f"{sum(sound(row).exists() for row in rows)} clips out of {len(rows)}, {used() / 1e6:.2f} MB used so far")


def unit(row: dict) -> str:
    """What is met or not as a whole: a language for the recordings of people, a loudspeaker, an engine or a voice for the others."""
    if row["collection"] == "YODAS":
        return row["voice"].split("/")[1][:2]
    return row["voice"][:2] if row["collection"] == "FLEURS" else row["voice"]


def committees(rows: list[dict]) -> list[int]:
    """For each clip of the training, the committee that never hears it."""
    every = {name: sorted({unit(row) for row in rows if row["collection"] == name}, key=lambda word: zlib.crc32(word.encode())) for name in SOURCES}
    return [MAKER.get(row["system"], MAKER.get(row["collection"], every[row["collection"]].index(unit(row)) % 3)) for row in rows]


def windows(plain: int = 16, path: int = 16, older: int = 8, own: int = 6000) -> None:
    """Training windows. The new clips, `plain` times each under the random conditions of the earlier rounds and `path`
    times through a loudspeaker, a video or both; the clips of others.py, `older` times through the same paths; and `own`
    windows of our own voices. Every kind of voice goes through every path, so that no path tells the answer.
    """
    import glob

    import others

    jobs = []
    new = [row for row in listed() if row["part"] == "learn" and sound(row).exists()]
    for row, fold in zip(new, committees(new)):
        about = {"from": "today", "set": row["collection"], "system": row["system"], "real": row["real"], "voice": row["voice"], "clip": sound(row).stem, "fold": fold, "part": "train", "version": "real" if row["real"] else "tts"}
        played = row["collection"] == "ReplayDF"  # these already come out of a loudspeaker
        jobs += [(sound(row), about | {"path": "plain" if k < plain or played else ""}) for k in range(plain + (path if not played else 4))]
    for row in others.listed():
        if row["part"] == "learn":
            for file in sorted(others.sound(row).parent.glob(glob.escape(others.sound(row).stem) + "*.flac")):
                if file.stem == others.sound(row).stem or file.stem.startswith(others.sound(row).stem + " +"):
                    about = {"from": "others", "set": row["collection"], "system": row["system"], "real": row["real"], "stage": row["stage"], "clip": file.stem, "part": "train", "version": "real" if row["real"] else "tts"}
                    jobs += [(file, about | {"path": ""})] * older
    jobs += [(None, {"from": "draw", "path": ""})] * own
    prepare("today", jobs, 80)


def prepare(name: str, jobs: list, seed: int) -> None:
    """Writes the windows and what is known about each. A job is a file, or None for one of our own voices, and what to write
    about it. Where its path is empty, one of PATHS is drawn. All that is random comes from `seed`."""
    import time

    import soundfile
    import soxr

    import conditions
    import others
    from build import speech
    from draw import Pool

    rng, names, chance = np.random.default_rng(seed), list(PATHS), list(PATHS.values())
    jobs = [(file, about | {"path": about["path"] or names[rng.choice(len(names), p=chance)]}) for file, about in jobs]
    sounds, talk, silent = {}, {}, set()
    for file in {file for file, _ in jobs if file}:
        x = soundfile.read(file, dtype="float32")[0]
        said = speech(x) > 0.5
        if said.sum() * 512 < 0.5 * RATE:
            silent.add(file)
        sounds[file], talk[file] = x, np.concatenate([[0], np.cumsum(said)])
    print(f"{len(silent)} clips without speech: {sorted(file.stem for file in silent)}", flush=True)
    jobs = [(file, about) for file, about in jobs if file not in silent]
    jobs = [jobs[i] for i in rng.permutation(len(jobs))]  # any part of the file holds a little of everything
    pool, bank = Pool() if any(file is None for file, _ in jobs) else None, {name: conditions.Bank(name, "train") for name in ("music", "voices")}
    codecs, began = list(conditions.VIDEOS), time.time()

    def whole(x: np.ndarray) -> np.ndarray:
        return np.round(x * min(1, 0.99 / max(np.abs(x).max(), 1e-6)) * 32767).astype(np.int16)

    def begin(i: int) -> tuple[np.ndarray, dict]:
        """The voice, and what a video adds to it."""
        rng, (file, about) = np.random.default_rng([seed + 1, i]), jobs[i]
        if file is None:
            x, row = pool.voice(rng)
            about = {k: row[k] for k in ("set", "voice", "language", "fold", "part", "real", "version", "source")} | about
        else:
            x, said = sounds[file], talk[file]
            for _ in range(8):  # a place where somebody speaks
                start = int(rng.integers(max(1, len(x) - WINDOW + 1)))
                if said[min(len(said) - 1, (start + WINDOW) // 512)] - said[start // 512] >= 0.4 * min(WINDOW, len(x)) / 512:
                    break
            x = x[start : start + int(WINDOW * 1.2)]
            if rng.random() < 0.6:  # a little faster or slower, as in draw.py
                x = soxr.resample(x, RATE, RATE / rng.uniform(0.86, 1.16))
            x = others.lasting(x)[:WINDOW]
        if about["path"] == "plain":
            x = conditions.anything(conditions.microphone(x, rng) if rng.random() < 0.4 else x, rng, bank)
        elif about["path"] != "played":
            x = conditions.edited(x, rng, bank)
        return whole(x), about

    def finish(part: int, workers: ThreadPoolExecutor) -> list[dict]:
        """A part of the file: every voice, then the codecs of the videos, then the loudspeakers."""
        places = range(part * PART, min(len(jobs), (part + 1) * PART))
        sound, about = zip(*workers.map(begin, places))
        out = np.stack(sound)
        some = np.array([k for k, row in enumerate(about) if row["path"] in ("video", "both")])

        def send(b: int) -> None:  # real and synthetic voices together, so that no codec goes with one of the two answers
            these = some[b * 64 : (b + 1) * 64]
            out[these] = conditions.call(out[these], codecs[(part + b) % len(codecs)], np.random.default_rng([seed + 2, part, b]), conditions.VIDEOS)

        def play(k: int) -> None:
            out[k] = np.round(conditions.played(out[k].astype(np.float32) / 32768, np.random.default_rng([seed + 3, places[k]])) * 32767)

        list(workers.map(send, range(-(-len(some) // 64))))
        list(workers.map(play, [k for k, row in enumerate(about) if row["path"] in ("played", "both")]))
        with target.open("r+b") as file:  # ordinary writes: a file seen as memory would fill it
            np.lib.format.read_magic(file)
            np.lib.format.read_array_header_1_0(file)
            file.seek(places[0] * WINDOW * 2, 1)
            file.write(out.tobytes())
        return list(about)

    target, kept = DATA / f"{name}.npy", DATA / f"{name}.part.json"
    rows = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else []
    if not rows:
        with target.open("wb") as file:
            np.lib.format.write_array_header_1_0(file, {"descr": "<i2", "fortran_order": False, "shape": (len(jobs), WINDOW)})
    with ThreadPoolExecutor(4) as workers:
        for part in range(len(rows) // PART, -(-len(jobs) // PART)):
            rows += finish(part, workers)
            kept.write_text(json.dumps(rows), encoding="utf-8")
            print(f"{len(rows)}/{len(jobs)} {time.time() - began:.0f} s", flush=True)
    kept.replace(DATA / f"{name}.json")
    print(f"{len(rows)} windows in {time.time() - began:.0f} s")


def hear(ear: str, name: str) -> None:
    """What an ear hears in every window of a file. Goes on where it stopped."""
    import time

    import features
    from quick import EARS

    network, sounds, target = features.ear(DATA / EARS[ear][0]), np.load(DATA / f"{name}.npy", mmap_mode="r"), DATA / f"{name}.{ear}.npy"

    def heard(i: int) -> np.ndarray:
        return network(sounds[i : i + 4].astype(np.float32) / 32768)

    if not target.exists():
        np.lib.format.open_memmap(target, "w+", np.float16, (len(sounds), *heard(0).shape[1:])).flush()
        target.with_suffix(".done").write_text("0")
    out, done, began = np.lib.format.open_memmap(target, "r+"), int(target.with_suffix(".done").read_text()), time.time()
    for i in range(done, len(sounds), 4):
        out[i : i + 4] = heard(i)
        if i % 1000 == 996 or i + 4 >= len(sounds):
            assert np.isfinite(out[max(0, i - 996) : i + 4]).all()
            out.flush()
            target.with_suffix(".done").write_text(str(min(i + 4, len(sounds))))
            print(f"{ear}, {name}: {min(i + 4, len(sounds))}/{len(sounds)}  {(i + 4 - done) / (time.time() - began):.1f} windows/s", flush=True)


def listed() -> list[dict]:
    with LIST.open(encoding="utf-8", newline="") as file:
        return [{**row, "real": int(row["real"])} for row in csv.DictReader(file)]


if __name__ == "__main__":
    steps = {"plan": plan, "fetch": fetch, "windows": windows, "hear": hear}
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    gentle(2**28 if sys.argv[1] in ("plan", "fetch") else 2**30)
    steps[sys.argv[1]](*sys.argv[2:])
