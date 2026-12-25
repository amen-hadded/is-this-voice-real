"""The second examination: clips of eight collections, next to the best published detectors.

    python research/exam2.py plan     # chooses the clips by fixed rules, writes exam2.csv (tables of contents: 2 MB)
    python research/exam2.py fetch    # the first four seconds of each clip, about 20 MB
    python research/exam2.py rivals   # what the published detectors answered to the same clips, about 5 MB
    python research/exam2.py hear     # every clip, in the twelve conditions of the test, is heard by the detectors that run here
    python research/exam2.py table    # the results, and their intervals

Seven of the collections were never opened before: Arabic (ArAD), Japanese (J-SPAW), Russian (PyAra), Spanish (HABLA),
Chinese and English (DECRO), emotions given to a voice (EmoFake), seven languages (XMAD). The eighth is InTheWild, with the
groups that the first examination did not take. Nothing here has learnt from them, and no choice was made on them.

A clip gives one window: its first four seconds, or less if it is shorter, repeated then. The scores published by the
Arena were given to whole clips.
"""

import csv
import json
import os
import re
import struct
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import DATA, RATE, WINDOW, gentle  # noqa: E402
from get_data import CONNECTION, note, reserve, used  # noqa: E402
from measure import eer, threshold  # noqa: E402
from others import BENCHMARKS, FOLDER, contents, lasting, listed, spread, table  # noqa: E402
from remote import REQUEST, Remote, begin, decode, expand, first, header  # noqa: E402

LIST = HERE / "exam2.csv"
EACH = 12  # real clips of each collection, and as many synthetic ones
# files that are opened, number of files, groups whose first clips must be asked because real and synthetic voices are mixed, licence
COLLECTIONS = {
    "ArAD": ((0,), 1, 36, "ODC-By"),
    "J-SPAW_LA": ((0,), 1, 24, "non-commercial"),
    "EmoFake_test": ((0, 1, 2), 3, 60, "CC BY 4.0"),
    "DECRO": (tuple(range(8)), 8, 0, "CC BY 4.0"),
    "HABLA": ((3, 9, 16, 22, 25, 29, 35), 40, 0, "CC BY 4.0"),
    "PyAra": ((8, 24, 41, 58, 74, 91), 100, 0, "CC BY-NC-SA 4.0"),
    "XMAD": ((4, 12, 29, 45, 62, 79, 95, 112, 129, 145, 162, 179, 195), 200, 0, "CC BY-NC-SA 4.0"),
    "InTheWild": ((1, 3, 5), 8, 1000, "Apache 2.0"),
}
COLUMNS = ("collection", "file", "group", "rank", "real", "system", "clip")
# the five detectors with the lowest error on average over the 22 collections of the Speech Anti-Spoofing Arena, and the best one under 100 million numbers
RIVALS = ("Pellav3", "Pellav2", "Forensics-WavLM-Base", "tropa-voice-mini", "Forensics-WavLM-OCSoftmax", "Codecfake-W2V2-AASIST-CoTrain")
# those that are heard here: the detectors of the application, then two published ones, the first ten layers of Pellav2 with its own decision, and Codecfake
HERE_TOO = ("max", "xl", "large", "compact", "aasist", "pellav2", "codecfake")
SUSPECT = "J-SPAW_LA"  # the Arena warns that Pellav2 may have learnt from it
TOTALS = ("average", "one threshold", f"without {SUSPECT}")
SCORES = "https://huggingface.co/SpeechAntiSpoofingBenchmarks/{0}/resolve/main/.eval_results/SpeechAntiSpoofingBenchmarks/{1}/scores.txt"


def url(name: str, file: int) -> str:
    return BENCHMARKS.format(name, file, COLLECTIONS[name][1])


def about(name: str, said: dict, label: int | None = None) -> tuple[int, str]:
    """(real, what made the clip), from the notes of the collection."""
    if name == "ArAD":
        return int(said["source_label_name"] != "fake"), said["source_label_name"]
    if name == "J-SPAW_LA":
        return int(said["attack"] == "bonafide"), said["attack"]
    if name == "EmoFake_test":
        return int(said["original_label"] == "bonafide"), said.get("method") or "real"
    if name == "InTheWild":
        return int(said["label"].startswith("bona")), said.get("speaker", "")
    real = int(label == 0)
    if name == "DECRO":
        return real, f"{said['language']} {said['system_id']}"
    if name == "HABLA":
        return real, said["source_subdir"].split("/")[1] if real else said["system"]
    if name == "PyAra":
        return real, said["algorithm"]
    return real, f"{said['corpus']} {said['attack']}"  # XMAD


def candidates(name: str) -> list[dict]:
    """The first clip of every group that may be chosen. Groups that mix both kinds of voices are asked, for their two first clips; the others are known."""
    import requests

    files, _, asked, _ = COLLECTIONS[name]
    taken = {(row["file"], row["group"]) for row in listed() if row["collection"] == name}  # by the first examination
    kept = FOLDER / "first2.json"
    known, found = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}, []
    with requests.Session() as session:
        for file in files:
            if not table(name, file).exists():
                Remote(session, url(name, file), f"{name} {file}").groups(table(name, file))
        places = [(file, group) for file in files for group in range(contents(table(name, file)).num_row_groups) if (file, group) not in taken]
        for file in files:
            tables, remote = contents(table(name, file)), None
            for group in [g for f, g in (spread(places, asked) if asked else places) if f == file]:
                columns = [tables.row_group(group).column(i) for i in range(tables.num_columns)]
                label = next(column.statistics for column in columns if column.path_in_schema == "label")
                if asked:
                    title = f"{name} {file} {group}"
                    if title not in known:
                        remote = remote or Remote(session, url(name, file), f"{name} {file}")
                        start = begin(columns[-1])
                        known[title] = [json.loads(text) for text in first(remote.get(f"{start}-{start + 599}", 600), 3)[:2]]
                        kept.write_text(json.dumps(known, indent=0), encoding="utf-8")
                    said = known[title]
                elif label.min != label.max:
                    continue
                else:
                    said = [json.loads(columns[-1].statistics.min)]
                for rank, one in enumerate(said):
                    real, system = about(name, one, label.min)
                    if not system.endswith("asv19"):  # this part of DECRO comes from ASVspoof 2019, whose synthesisers are in our training
                        found.append({"collection": name, "file": file, "group": group, "rank": rank, "real": real, "system": system, "clip": one["utterance_id"]})
    return found


def choose(found: list[dict], each: int) -> list[dict]:
    """Each synthesiser or corpus in turn, and groups at equal distances for each of them."""
    by = defaultdict(list)
    for row in found:
        by[row["system"]].append(row)
    count = dict.fromkeys(sorted(by), 0)
    while sum(count.values()) < min(each, len(found)):
        for system in count:
            if sum(count.values()) < each and count[system] < len(by[system]):
                count[system] += 1
    return [row for system, n in count.items() for row in spread(by[system], n)]


def plan() -> None:
    """Choose the clips: as many real as synthetic ones. No sound is needed for that.

    The second clip of a group costs twice as much. It is taken only when the first ones are not enough.
    """
    chosen = []
    for name in COLLECTIONS:
        found = candidates(name)
        for real in (1, 0):
            leading, second = ([row for row in found if row["real"] == real and row["rank"] == rank] for rank in (0, 1))
            if name == "InTheWild":  # all that is left
                chosen += leading
            else:
                chosen += choose(leading, EACH)
                chosen += choose(second, EACH - min(EACH, len(leading)))
        rows = [row for row in chosen if row["collection"] == name]
        print(f"{name:14s} {sum(row['real'] for row in rows):3d} real, {sum(not row['real'] for row in rows):3d} synthetic: {', '.join(sorted({row['system'] for row in rows if not row['real']}))[:150]}")
    with LIST.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(chosen)
    print(f"{len(chosen)} clips, {used() / 1e6:.2f} MB used so far")


def rows() -> list[dict]:
    with LIST.open(encoding="utf-8", newline="") as file:
        return [{**row, **{key: int(row[key]) for key in ("file", "group", "rank", "real")}} for row in csv.DictReader(file)]


def sound(row: dict) -> Path:
    return FOLDER / "exam2" / f"{row['collection']} {row['file']} {row['group']}{' +1' * row['rank']}.flac"


def take(remote: Remote, group, rank: int = 0) -> np.ndarray:
    """The first window of the first or second clip of a group: a look at its beginning says how many bytes that is."""
    column = group.column(1)
    start, seconds = begin(column), 1.01 * WINDOW / RATE
    data = remote.get(f"{start}-{start + 399}", 400)
    clip, i = expand(data[header(data)[1] :]), 4
    size = struct.unpack_from("<I", clip)[0]
    if clip[i : i + 4] == b"fLaC":
        word = int.from_bytes(clip[i + 18 : i + 26], "big")
        share = min(1.0, 1.1 * seconds * (word >> 44) / max(word & (1 << 36) - 1, 1))
    else:  # WAV
        share = min(1.0, (100 + seconds * struct.unpack_from("<I", clip, i + 28)[0]) / size)
    wanted = size * share if rank == 0 else size + 130_000  # of the second one, nothing is known: four seconds at 16 kHz
    packed = column.total_compressed_size / column.total_uncompressed_size
    end = min(start + int(1.03 * wanted * packed) + 500, start + column.total_compressed_size)
    return decode(first(data + remote.get(f"{start + 400}-{end - 1}", end - start - 400), rank + 1)[rank])[:WINDOW]


def fetch() -> None:
    import requests
    import soundfile

    (FOLDER / "exam2").mkdir(exist_ok=True)

    def read(file: tuple) -> None:
        name, number = file
        waiting = [row for row in rows() if (row["collection"], row["file"]) == file and not sound(row).exists()]
        if waiting:
            tables = contents(table(name, number))
            with requests.Session() as session:
                remote = Remote(session, url(name, number), f"{name} {number}")
                for row in waiting:
                    x = take(remote, tables.row_group(row["group"]), row["rank"])
                    soundfile.write(sound(row), x, RATE, subtype="PCM_16")
                    print(f"{sound(row).stem:24s} {row['real']} {row['system']:32s} {len(x) / RATE:.1f} s", flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(read, sorted({(row["collection"], row["file"]) for row in rows()})))
    print(f"{used() / 1e6:.2f} MB used so far")


def ranks() -> dict:
    """{collection: ({clip: its line in the published lists}, number of lines)}. The lists follow the order of the files."""
    found = {}
    for name, (files, count, *_) in COLLECTIONS.items():
        size = {file: contents(table(name, file)).num_rows for file in files}
        before = np.cumsum([0] + [size[min(size, key=lambda other: abs(other - file))] for file in range(count)])
        found[name] = {row["clip"]: int(before[row["file"]]) + 100 * row["group"] + row["rank"] for row in rows() if row["collection"] == name}, int(before[-1])
    return found


def answers(session, name: str, collection: str, wanted: dict, total: int, places: dict) -> dict:
    """What a detector said of some clips, read in the list it published for a whole collection: a few hundred bytes for each clip.

    All the lists have the same clips in the same order, that of the files or that of their names. The first list that is read says where each
    clip is, and `places` keeps it for the others.
    """
    address, found, cost, are_sorted = SCORES.format(name, collection), {}, CONNECTION, collection in ("DECRO", "HABLA", "PyAra", "XMAD")

    def ask(start: int, end: int) -> tuple[int, str, int]:
        nonlocal cost
        answer = session.get(address, headers={"Range": f"bytes={max(start, 0)}-{end}"}, timeout=40)
        if answer.status_code != 206:
            raise OSError(f"{name}, {collection}: no partial download ({answer.status_code})")
        cost += len(answer.content) + REQUEST // 2
        return max(start, 0), answer.content.decode("utf-8", "replace"), int(answer.headers["Content-Range"].split("/")[1])

    try:
        size, drift = ask(0, 200)[2], 0
        for clip, rank in sorted(wanted.items(), key=lambda one: one[1]):
            guess = places[clip] + rank / total * (size - places["size"]) if clip in places else rank / total * size + drift
            low, high, reach, step = 0, size, 350, 0
            for _ in range(40):
                guess = min(max(guess, 0), size - 1)
                start, text, _ = ask(int(guess) - reach, min(int(guess) + reach, size - 1))
                if match := re.search(rf"(?:^|\n){re.escape(clip)} (\S+)\n", text):
                    break
                if not are_sorted:  # look further on both sides
                    reach *= 4
                    continue
                there = [line.rsplit(" ", 1)[0] for line in text.split("\n")[1:-1]]
                if clip < there[0]:
                    high, step = start + 200, min(step, 0) * 3 or -3_000
                else:
                    low, step = start + len(text) - 200, max(step, 0) * 3 or 3_000
                # longer and longer steps in the same direction, then between the two last places
                guess = guess + step if low < guess + step < high else (low + high) / 2
            else:
                raise SystemExit(f"{clip} is not where it should be in the list of {name}")
            found[clip], here = float(match[1]), start + match.start()
            drift = here - rank / total * size
            places.setdefault(f"{clip}, new", here)
        if "size" not in places:
            places |= {"size": size} | {clip: places[f"{clip}, new"] for clip in wanted}
    finally:
        note(f"scores of {name} on {len(wanted)} clips of {collection}", cost)
    return found


def rivals() -> None:
    import requests

    kept = FOLDER / "rivals" / "exam2.json"
    known, places = json.loads(kept.read_text(encoding="utf-8")) if kept.exists() else {}, defaultdict(dict)
    with requests.Session() as session:
        for name in RIVALS:
            for collection, (wanted, total) in ranks().items():
                if f"{name}, {collection}" not in known:
                    reserve(300_000)
                    known[f"{name}, {collection}"] = answers(session, name, collection, wanted, total, places[collection])
                    kept.write_text(json.dumps(known, indent=0), encoding="utf-8")
            print(f"{name}: {used() / 1e6:.2f} MB used so far", flush=True)


def windows() -> None:
    """One window for each clip in each condition of the test, written once: all the detectors hear the same sounds."""
    import soundfile

    import conditions
    from build import Store, number

    found = rows()
    store = Store("exam2", len(found) * len(conditions.TESTS))
    bank = {name: conditions.Bank(name, "test") for name in ("music", "voices")}
    for j, row in enumerate(found):
        x = lasting(soundfile.read(sound(row), dtype="float32")[0])[:WINDOW]
        for i, (name, change) in enumerate(conditions.TESTS.items()):
            rng = np.random.default_rng([6, number(row["collection"] + row["clip"] + name)])
            store.put(i * len(found) + j, change(x, rng, bank), **row, condition=name)
    store.close()


def detector(name: str):
    """From a window to a score, high for a real voice."""
    from features import session
    from pellav2 import join, published
    from voicecheck.detector import Detector

    if name not in ("pellav2", "codecfake"):
        return Detector(name)
    file = DATA / {"pellav2": "pellav2.published.onnx", "codecfake": "codecfake.onnx"}[name]  # the second one is made by codecfake.py
    if name == "pellav2" and not file.exists():
        join(10, file, published(10))
    network = session(file)

    def score(window: np.ndarray) -> float:
        said = network.run(None, {"audio": window[None]})[0][0]
        return float(said[-1] - said[0]) if name == "pellav2" else float(said[-1])

    return score


def hear() -> None:
    """Each detector scores every window. A calculation that was stopped goes on where it was, and nothing is scored twice."""
    import time

    if not (DATA / "exam2.json").exists():
        windows()
    sounds = np.load(DATA / "exam2.npy", mmap_mode="r")
    if os.environ.get("GPU") == "1" and not any((DATA / f"exam2.{name}.npy").exists() for name in ("xl", "max")):
        from wide import application

        for name, scores in application(sounds).items():
            np.save(DATA / f"exam2.{name}.npy", scores.astype(np.float64))
    for name in HERE_TOO:
        kept, began = DATA / f"exam2.{name}.npy", time.time()
        scores = np.load(kept) if kept.exists() else np.full(len(sounds), np.nan)
        left = np.flatnonzero(np.isnan(scores))
        score = detector(name) if len(left) else None
        for done, i in enumerate(left, 1):
            scores[i] = score(sounds[i].astype(np.float32) / 32768)
            if done % 100 == 0 or done == len(left):
                np.save(kept, scores)
        print(f"{name}: {len(left)} windows, {time.time() - began:.0f} s", flush=True)


def error(scores: np.ndarray, real: np.ndarray, times: np.ndarray) -> float:
    a, b = real & (times > 0), ~real & (times > 0)
    return eer(scores[a], scores[b], times[a], times[b])


def misplaced(scores: np.ndarray, real: np.ndarray) -> int:
    """Clips on the wrong side of the best threshold. With so few of them, it says more than a percentage."""
    return min(int(((scores > place) != real).sum()) for place in (-np.inf, *np.unique(scores)))


def drift(scores: np.ndarray, real: np.ndarray) -> float:
    """How much the best threshold moves from one condition to another (standard deviation), as a share of the distance between real and synthetic voices."""
    return float(np.std([threshold(s[real], s[~real]) for s in scores]) / (scores[:, real].mean() - scores[:, ~real].mean()))


def results(draws: int = 1000) -> dict:
    """Errors of every detector, of the differences with the first one, and their intervals when the clips are drawn again."""
    from conditions import TESTS

    found, conditions = rows(), list(TESTS)
    collection, real = np.array([row["collection"] for row in found]), np.array([row["real"] for row in found]) == 1
    said = json.loads((FOLDER / "rivals" / "exam2.json").read_text(encoding="utf-8"))
    here = {name: np.load(DATA / f"exam2.{name}.npy").reshape(len(conditions), -1) for name in HERE_TOO}
    there = {name: np.array([said[f"{name}, {row['collection']}"][row["clip"]] for row in found])[None] for name in RIVALS}
    parts = {"clean": {**{name: s[:1] for name, s in here.items()}, **there}, "conditions": here}
    groups = [np.flatnonzero((collection == c) & (real == kind)) for c in COLLECTIONS for kind in (True, False)]

    def errors(scores: np.ndarray, times: np.ndarray) -> list[float]:
        """On each collection, on average for them, with one threshold for all the collections and conditions, then on average without SUSPECT."""
        each = [float(np.mean([error(s[collection == c], real[collection == c], times[collection == c]) for s in scores])) for c in COLLECTIONS]
        others = [value for c, value in zip(COLLECTIONS, each) if c != SUSPECT]
        return [*each, float(np.mean(each)), error(scores.ravel(), np.tile(real, len(scores)), np.tile(times, len(scores))), float(np.mean(others))]

    columns, out = (*COLLECTIONS, *TOTALS), {}
    for part, scores in parts.items():
        rng, drawn = np.random.default_rng(0), {name: [] for name in scores}
        for _ in range(draws if part == "clean" else draws // 5):  # the same clips for every detector
            times = np.zeros(len(found))
            for group in groups:
                np.add.at(times, rng.choice(group, len(group)), 1)
            for name, s in scores.items():
                drawn[name].append(errors(s, times))
        out[part], best = {}, HERE_TOO[0]
        values = {name: np.array(errors(s, np.ones(len(found)))) for name, s in scores.items()}
        for name in scores:
            low, high = np.percentile(drawn[name], (2.5, 97.5), axis=0)
            gap, (less, more) = values[best] - values[name], np.percentile(np.array(drawn[best]) - np.array(drawn[name]), (2.5, 97.5), axis=0)
            out[part][name] = {column: [float(v[i]) for v in (values[name], low, high, gap, less, more)] for i, column in enumerate(columns)}
    out["by condition"] = {name: {c: float(np.mean([error(s[i][collection == k], real[collection == k], np.ones(int((collection == k).sum()))) for k in COLLECTIONS])) for i, c in enumerate(conditions)} for name, s in here.items()}
    # clean clips: one threshold for each collection, then one for all
    out["misplaced"] = {name: [sum(misplaced(s[0][collection == c], real[collection == c]) for c in COLLECTIONS), misplaced(s[0], real)] for name, s in parts["clean"].items()}
    out["drift"] = {name: drift(s, real) for name, s in here.items()}
    out["answers"] = {name: verdicts(name, here[name], real) for name in HERE_TOO[:4]}
    out["clips"] = {c: [int(((collection == c) & real).sum()), int(((collection == c) & ~real).sum())] for c in COLLECTIONS}
    (DATA / "exam2.results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def verdicts(name: str, scores: np.ndarray, real: np.ndarray) -> dict:
    """With the thresholds of the application: shares of the windows called real, not sure and synthetic."""
    from voicecheck.detector import MODELS

    limits, said = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8")), {}
    for part, s in (("clean", scores[:1]), ("conditions", scores)):
        for kind, mask in (("real", real), ("synthetic", ~real)):
            above, below = float((s[:, mask] >= limits["real_above"]).mean()), float((s[:, mask] <= limits["synthetic_below"]).mean())
            said.setdefault(part, {})[kind] = [above, 1 - above - below, below]
    return said


def show() -> None:
    out = results()
    for part in ("clean", "conditions"):
        print(f"\n{part + ', error in %':28s}" + "".join(f"{c[:9]:>10s}" for c in COLLECTIONS) + "".join(f"{c:>22s}" for c in TOTALS))
        for name, line in out[part].items():
            print(f"{name:28s}" + "".join(f"{100 * line[c][0]:10.1f}" for c in COLLECTIONS) + "".join(f"{100 * line[c][0]:8.1f} [{100 * line[c][1]:4.1f} ; {100 * line[c][2]:4.1f}]" for c in TOTALS))
        best = HERE_TOO[0]
        for total in TOTALS:
            print(f"{total}, difference between {best} and: " + ", ".join(f"{name} {100 * line[total][3]:+.1f} [{100 * line[total][4]:+.1f} ; {100 * line[total][5]:+.1f}]" for name, line in out[part].items() if name != best))
    print("\nby condition")
    for name, line in out["by condition"].items():
        print(f"{name:28s}" + " ".join(f"{100 * v:5.1f}" for v in line.values()))
    print("\nhow much the best threshold moves with the condition, as a share of the distance between real and synthetic: " + ", ".join(f"{name} {v:.2f}" for name, v in out["drift"].items()))
    print(f"clean clips on the wrong side, out of {sum(map(sum, out['clips'].values()))}, one threshold for each collection / for all: " + ", ".join(f"{name} {each}/{one}" for name, (each, one) in out["misplaced"].items()))
    for name, said in out["answers"].items():
        print(f"{name}, real / not sure / synthetic in %: " + ", ".join(f"{part}, {kind} " + "/".join(f"{100 * v:.0f}" for v in shares) for part, both in said.items() for kind, shares in both.items()))


if __name__ == "__main__":
    gentle()
    steps = {"plan": plan, "fetch": fetch, "rivals": rivals, "hear": hear, "table": show}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    steps[sys.argv[1]]()
