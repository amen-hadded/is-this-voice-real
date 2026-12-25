"""The parts of the study that can be checked without its data."""
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile

sys.path.insert(0, str(Path(__file__).parent.parent / "research"))
from common import ONE_VOICE, pack, shrink  # noqa: E402
from measure import eer, interval, mean_eer, one_threshold, quantile, threshold  # noqa: E402

RESEARCH = Path(__file__).parent.parent / "research"


def test_error_rate_on_known_cases():
    random = np.random.default_rng(0)
    assert eer([2, 3, 4], [-1, 0, 1]) == 0
    assert eer([-1, 0, 1], [2, 3, 4]) == 1
    assert eer(np.ones(10), np.ones(10)) == pytest.approx(0.5)
    # two bell curves two deviations apart cross at 15.87 %
    real, fake = random.normal(2, 1, 200_000), random.normal(0, 1, 200_000)
    assert eer(real, fake) == pytest.approx(0.1587, abs=0.003)
    assert threshold(real, fake) == pytest.approx(1.0, abs=0.02)


def test_a_small_group_of_windows_can_weigh_as_much_as_a_large_one():
    few, many = np.arange(10.0), np.arange(100.0, 200.0)
    together, w = np.concatenate([many, few]), np.repeat([1 / 100, 1 / 10], [100, 10])
    assert [quantile(together, share, w) for share in (0.225, 0.7475)] == [4, 149]
    assert quantile(few, 0.25) == pytest.approx(2.25)
    random = np.random.default_rng(12)
    real, fake = random.normal(2, 1, 1000), random.normal(0, 1, 1000)
    assert threshold(real, fake, np.ones(1000), np.ones(1000)) == threshold(real, fake)
    assert threshold(real, fake, None, np.where(fake > 1, 5.0, 1.0)) > threshold(real, fake)


def test_one_threshold_is_harder_than_one_per_condition():
    """Two conditions, each perfect with its own threshold, but shifted: together they overlap."""
    scores, real = np.array([[2.0, 3.0, 0.0, 1.0], [0.0, 1.0, -2.0, -1.0]]), np.array([True, True, False, False])
    assert mean_eer(scores, real, ~real) == 0
    assert one_threshold(scores, real, ~real) == pytest.approx(0.25)  # one real voice out of four refused, one fake let pass


def test_a_recording_is_never_on_both_sides():
    """Two entries of the catalogue led to the same recording once. They are not measured any more."""
    with (RESEARCH / "readers.csv").open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["id"] not in ONE_VOICE]
    assert len(rows) == 27
    for column in ("url", "reader"):
        assert len({row[column] for row in rows}) == len(rows), column


@pytest.mark.parametrize("blocks, size, change", [(False, 0.3, 0.02), (True, 0.3, 0.1)])
def test_shrinking_a_model_changes_almost_nothing(blocks, size, change, tmp_path):
    onnx = pytest.importorskip("onnx")
    import onnxruntime
    from onnx import TensorProto, helper, numpy_helper

    random = np.random.default_rng(5)
    kernel = random.normal(0, 1, (64, 8, 40)).astype(np.float32) * np.geomspace(0.01, 10, 64)[:, None, None].astype(np.float32)
    matrix = random.normal(0, 1, (64, 1000)).astype(np.float32)
    nodes = [helper.make_node("Conv", ["x", "kernel"], ["y"]), helper.make_node("ReduceMean", ["y"], ["z"], axes=[2], keepdims=0), helper.make_node("MatMul", ["z", "matrix"], ["out"])]
    graph = helper.make_graph(nodes, "small", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 100])], [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1000])],
                              [numpy_helper.from_array(kernel, "kernel"), numpy_helper.from_array(matrix, "matrix")])
    path = tmp_path / "small.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
    x = {"x": random.normal(0, 1, (1, 8, 100)).astype(np.float32)}

    def run():
        return onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, x)[0]

    before, whole = run(), path.stat().st_size
    shrink(path, blocks=blocks)
    assert path.stat().st_size < size * whole
    assert (run() - before).std() < change * before.std()


@pytest.fixture
def torch():
    found = pytest.importorskip("torch")
    try:
        found.zeros(1).numpy()
    except RuntimeError:
        pytest.skip("this version of PyTorch does not work with this version of NumPy")
    return found


def test_both_ways_of_deciding_learn_what_separates_the_kinds(torch):
    import head

    random = np.random.default_rng(7)
    kind = np.repeat(list(head.KINDS), 200)
    real = np.isin(kind, list(head.REAL))
    heard = random.normal(0, 1, (len(kind), 1, 30)).astype(np.float16)
    heard[~real, 0, :3] += 2  # three numbers out of thirty tell the difference; the best possible error is 4.2 %
    x, all_of_them = head.Heard({"whisper": heard}, {"whisper": (0,)}), head.weights(kind, np.ones(len(kind), bool))
    for decide, more in ((head.fit, {"epochs": 100}), (head.paint, {})):
        score = head.score(decide(x, kind, [all_of_them], **more)[0], x)
        assert eer(score[real], score[~real]) < 0.08, decide.__name__
    without_piper = head.weights(kind, np.ones(len(kind), bool), {name: share for name, share in head.FAKE.items() if name != "piper"})
    assert without_piper[kind == "piper"].sum() == 0 and without_piper[real].sum() == pytest.approx(without_piper[~real].sum())


def test_interval_draws_whole_voices():
    """Twenty copies of one window are not twenty voices."""
    random = np.random.default_rng(1)
    score, real = random.normal(0, 1, 40), np.arange(40) < 20
    score[real] += 1.5
    alone = interval(score[None], real, ~real, np.arange(40))
    repeated = interval(np.repeat(score, 20)[None], np.repeat(real, 20), ~np.repeat(real, 20), np.repeat(np.arange(40), 20))
    assert repeated == pytest.approx(alone, abs=0.03)
    assert alone[0] < mean_eer(score[None], real, ~real) < alone[1]


def test_conditions_keep_the_length_and_the_level():
    pytest.importorskip("scipy")
    import conditions

    random = np.random.default_rng(2)
    time = np.arange(64600) / 16000
    voice = (0.1 * np.sin(2 * np.pi * 150 * time) * (1 + np.sin(2 * np.pi * 3 * time)) + 0.002 * random.standard_normal(64600)).astype(np.float32)

    class Quiet:
        def draw(self, length, rng):
            return rng.standard_normal(length).astype(np.float32) * 0.01

    for name, change in conditions.TESTS.items():
        changed = change(voice, np.random.default_rng(3), {"music": Quiet(), "voices": Quiet()})
        assert len(changed) == len(voice) and np.isfinite(changed).all(), name
    for seed in range(12):  # what the training does to a voice: a loudspeaker in a room, a video
        for name, changed in {"played": conditions.played(voice, np.random.default_rng(seed)), "edited": conditions.edited(voice, np.random.default_rng(seed), {"music": Quiet(), "voices": Quiet()})}.items():
            assert len(changed) == len(voice) and np.isfinite(changed).all() and 0 < np.abs(changed).max() <= 1, name
    noisy = conditions.noise(voice, 10, random)
    assert 10 * np.log10((voice**2).mean() / ((noisy - voice) ** 2).mean()) == pytest.approx(10, abs=0.1)


def test_the_tone_changes_and_the_rest_stays():
    pytest.importorskip("scipy")
    import tone

    speech = soundfile.read(Path(__file__).parent / "data" / "speech.flac", dtype="float32")[0]
    voice, other = speech[:64600], speech[64600:129200]
    before = tone.melody(voice)

    def lively(melody) -> float:
        return float(np.std(melody.steps[melody.voiced]))

    for tool in (tone.tape, tone.pieces):
        flat, higher = (tone.melody(tool(voice, wish)) for wish in (tone.spread(0), tone.moved(3)))
        assert lively(flat) < 0.4 * lively(before) and flat.middle == pytest.approx(before.middle, abs=0.5), tool.__name__
        assert higher.middle - before.middle == pytest.approx(3, abs=0.5), tool.__name__
    # with the wish of its own melody, a voice keeps it; and a tape at its own speed gives the same sound
    same = tone.melody(tone.pieces(voice, tone.spread(1)))
    assert np.median(np.abs(same.steps - before.steps)[before.voiced]) < 0.3
    assert np.abs(tone.play(voice, np.ones(700))[:56000] - voice[:56000]).max() < 0.02 * np.abs(voice).max()
    assert tone.melody(np.random.default_rng(0).standard_normal(64600).astype(np.float32) * 0.1) is None  # nothing vibrates
    if not shutil.which("ffmpeg"):
        pytest.skip("the other tools need ffmpeg")
    for tool, wanted in ((tone.edited, 3), (tone.stretched, -3)):
        changed = tool(voice, wanted)
        assert len(changed) == len(voice) and tone.melody(changed).middle - before.middle == pytest.approx(wanted, abs=0.5), tool.__name__
    names = set()
    for seed in range(16):
        changed, name = tone.bent(voice, other, np.random.default_rng(seed))
        names.add(name.split(",")[0])
        assert len(changed) > 0.6 * len(voice) and np.isfinite(changed).all(), name
    assert names == set(tone.TOOLS)


def test_a_copy_can_replace_a_part_of_a_voice_only():
    pytest.importorskip("scipy")
    import fakes

    voice = soundfile.read(Path(__file__).parent / "data" / "speech.flac", dtype="float32")[0][:64600]
    copy, seen = fakes.make("phase", voice, np.random.default_rng(1)), {}
    for seed in range(60):
        seen.setdefault(*fakes.partly(voice, copy, np.random.default_rng(seed))[::-1])
    assert set(seen) == {"whole", "high", "low", "moments", "waves", "levels"} and np.array_equal(seen["whole"], fakes.match(copy, voice))

    def kept(part: str) -> float:  # share of the tenths of a second that did not change
        return float(np.mean([np.corrcoef(a, b)[0, 1] > 0.98 for a, b in zip(voice[:64000].reshape(-1, 1600), seen[part][:64000].reshape(-1, 1600))]))

    assert kept("whole") == kept("waves") == 0 and 0.1 < kept("moments") < 0.9
    assert kept("high") > 0.1 and kept("low") == 0  # speech has most of its strength in the low sounds
    sines = fakes.make("sines", voice, np.random.default_rng(1))
    assert len(sines) == len(voice) and (sines**2).mean() == pytest.approx((voice**2).mean(), rel=0.01)


def test_the_twins_of_a_recording_only_differ_by_what_was_changed(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    pytest.importorskip("scipy")
    import twins

    speech = soundfile.read(Path(__file__).parent / "data" / "speech.flac", dtype="int16")[0]
    sounds = np.stack([speech[: twins.LONG], speech[60000 : 60000 + twins.LONG], speech[-twins.LONG :]])
    about = [{"real": real, "length": twins.LONG, "other": 1 - i % 2} for i, real in enumerate((1, 0, 1))]
    np.save(tmp_path / "twins.sources.npy", sounds)
    (tmp_path / "twins.sources.json").write_text(json.dumps(about), encoding="utf-8")
    monkeypatch.setattr(twins, "DATA", tmp_path)
    monkeypatch.setattr(twins, "backgrounds", dict)
    monkeypatch.setattr(twins, "COPIES", {"source": 1.0})  # the neural ones need a network
    twins.shelf.cache_clear()
    for seed in range(4):
        made, how = twins.draw((seed, 0, 2, "played"))  # a path that comes later: until then, nothing hides the difference
        voice, tone, copy, tone_copy = made.astype(float)
        assert made.shape == (4, 64600) and how["made"].startswith("source") and how["way"]
        assert min(np.abs(a - b).max() for a, b in ((voice, tone), (voice, copy), (tone, tone_copy))) > 500, how
        again, _ = twins.draw((seed, 0, 2, "played"))
        assert (again == made).all()
    made, how = twins.draw((9, 1, 0, "played"))  # there is nothing to copy in a synthetic voice
    assert made.shape == (1, 64600) and not how["made"]
    monkeypatch.setattr(twins, "VOCODERS", {"source": "pulses", "sines": "sum of tones"})
    versions = 1 + len(twins.CHANGES)
    person, machine = twins.changed(("twins", 0)), twins.changed(("twins", 1))
    assert person.shape == (2, versions + 2, 64600) and machine.shape == (2, versions, 64600)
    assert (person[0, 0] == speech[:64600]).mean() > 0.9 and all((sound != person[way, 0]).any() for way in (0, 1) for sound in person[way, 1:])
    twins.shelf.cache_clear()


def test_what_moves_the_answer_is_counted_before_and_now(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import twins

    about = [{"real": int(i < 8), "height": 5.0 + 6 * (i % 2), "fold": i % 3, "length": 5, "set": "Gemini" if i in (0, 11) else "others"} for i in range(12)]
    rows = [{"recording": i, "version": word, "way": way} for i in range(12) for way in twins.WAYS for word in ("as it is", "flat")]
    np.save(tmp_path / "some.sources.npy", np.zeros((12, 5), np.int16))
    for name, content in (("some.sources", about), ("some", rows), ("max", {"real_above": 1, "synthetic_below": -1})):
        (tmp_path / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    (tmp_path / twins.BEFORE).mkdir()
    shutil.copyfile(tmp_path / "max.json", tmp_path / twins.BEFORE / "max.json")
    monkeypatch.setattr(twins, "DATA", tmp_path)
    monkeypatch.setattr(twins, "MODELS", tmp_path)
    twins.shelf.cache_clear()
    # before, a flat tone was enough to accuse a person; now it is not. The two other committees, which met the voice, say nonsense
    real, flat, fold = np.array([about[row["recording"]]["real"] for row in rows]), np.array([row["version"] == "flat" for row in rows]), np.array([row["recording"] % 3 for row in rows])
    answers = {"before": np.where(real & ~flat, 2, -2), "now": np.where(real, 2, -2)}
    monkeypatch.setattr(twins, "judged", lambda name: {when: np.where(np.arange(3)[:, None] == fold, said, 0) for when, said in answers.items()})
    found = twins.compared("some", committees=True)["through a telephone"]
    assert found["flat"]["people"]["synthetic"] == {"before": 1, "now": 0, "gap": [-1, -1]} and found["flat"]["people"]["real"]["now"] == 1
    assert found["as it is"]["people"]["synthetic"]["before"] == 0 and found["flat"]["machines"]["synthetic"] == {"before": 1, "now": 1, "gap": [0, 0]}
    assert found["high voices"]["people"]["recordings"] == found["low voices"]["people"]["recordings"] == 4
    # whatever the limits, flat people could not be told from machines before
    assert found["as it is"]["error"] == {"before": 0, "now": 0} and found["flat"]["error"] == {"before": 0.5, "now": 0}
    assert found["flat"]["assistants"]["recordings"] == 1 and found["flat"]["assistants"]["synthetic"]["now"] == 1  # a machine, not the person of the same collection
    # the application has the average of the three: here, a third of the answer, under the limits
    assert twins.compared("some", committees=False)["as a file"]["flat"]["people"]["synthetic"]["before"] == 0
    twins.shelf.cache_clear()


@pytest.mark.skipif(sys.platform != "win32", reason="the limit on the memory is the one of Windows")
def test_a_long_calculation_starts_again_with_few_threads(tmp_path):
    program = tmp_path / "program.py"
    program.write_text("import os, sys; sys.path.insert(0, sys.argv[1]); from common import gentle; gentle(0); "
                       "print(os.environ['OPENBLAS_NUM_THREADS'], os.environ['VOICECHECK_LIMITED'], sys.argv[2]); sys.exit(3)", encoding="utf-8")
    around = {key: value for key, value in os.environ.items() if key not in ("OPENBLAS_NUM_THREADS", "VOICECHECK_LIMITED")}
    done = subprocess.run([sys.executable, str(program), str(RESEARCH), "two words"], env=around, capture_output=True, text=True)
    assert done.returncode == 3, done.stderr  # the end of the calculation is the one of the program
    assert done.stdout.startswith("2 ") and done.stdout.strip().endswith("GB two words") and done.stdout.count("two words") == 1


def test_anyone_can_try_the_versions_of_a_recording(tmp_path, monkeypatch, capsys):
    pytest.importorskip("scipy")
    if not shutil.which("ffmpeg"):
        pytest.skip("the editor and the player need ffmpeg")
    import twins
    import voicecheck.detector

    heard = []

    class Fake:
        name, real_above, synthetic_below, maybe = "Fake", 1, -1, (0.5, -0.5)

        def __call__(self, sound):
            heard.append(sound)
            return 2 if len(heard) == 1 else -0.7

    sound, rate = soundfile.read(Path(__file__).parent / "data" / "speech.flac", dtype="float32")
    soundfile.write(tmp_path / "voice.wav", sound[: twins.LONG], rate)
    monkeypatch.setattr(voicecheck.detector, "Detector", Fake)
    monkeypatch.setattr(twins, "DATA", tmp_path)  # without the voices of the study, no tone to borrow, and no neural vocoder
    answers = twins.own(str(tmp_path / "voice.wav"))
    assert list(answers) == ["as it is", *(word for word in twins.CHANGES if "someone else" not in word), *(f"copied by a machine, {word}" for word in ("guessed phase", "pulses", "sum of tones"))]
    assert len(heard) == len(answers) and all(len(sound) == twins.WINDOW and 0 < np.abs(sound).max() <= 1 for sound in heard)
    lines = capsys.readouterr().out.splitlines()
    assert "real" in lines[2] and "probably synthetic" in lines[3]


def test_in_a_conversation_each_voice_speaks_where_it_is_said_to():
    pytest.importorskip("scipy")
    import conditions

    time = np.arange(32000) / 16000
    voice = (np.sin(2 * np.pi * 100 * time) + np.sin(2 * np.pi * 1000 * time)).astype(np.float32)
    turns, pauses = [(voice, False), (voice, True), (voice[:24000], False)], [1.0, 0.5, 2.0]
    for seed in range(6):
        sound, places = conditions.conversation(turns, pauses, np.random.default_rng(seed))
        assert np.isfinite(sound).all() and 0 < np.abs(sound).max() <= 1 and len(sound) >= round(places[-1][1] * 16000)
        assert [round(begin - end, 3) for (begin, _), end in zip(places, [0, *[end for _, end in places]])] == pauses
        first, machine, last = (np.abs(np.fft.rfft(sound[round((begin + 0.2) * 16000) :][:16000])) for begin, _ in places)
        silence = sound[round((places[-1][0] - 0.5) * 16000) : round((places[-1][0] - 0.1) * 16000)]
        assert np.sqrt((silence**2).mean()) < 0.35 * np.sqrt((sound[round(places[0][0] * 16000) :][:16000] ** 2).mean())
        # the loudspeaker of a telephone has almost no bass; the person keeps theirs, each time they speak
        bass = [tone[90:111].max() / tone[990:1011].max() for tone in (first, machine, last)]
        assert bass[1] < 0.5 * min(bass[0], bass[2]), (seed, bass)


def test_the_new_clips_are_shared_by_whole_loudspeakers_engines_and_voices():
    """The list was fixed before anything was heard: nothing of the examination is met in the training."""
    import today

    rows, seen = today.listed(), {}
    for row in rows:
        seen.setdefault((row["collection"], row["voice"]), set()).add(row["part"])
    assert all(len(parts) == 1 for parts in seen.values())
    for name in today.SOURCES:
        some = [row["part"] for row in rows if row["collection"] == name]
        assert some.count("exam") == len(some) if name == "Trelis" else 0.3 < some.count("exam") / len(some) < 0.4, name
    learnt = [row for row in rows if row["part"] == "learn"]
    away, places = today.committees(learnt), {}
    for row, k in zip(learnt, away):
        places.setdefault((row["collection"], today.unit(row)), set()).add(k)
    assert all(len(some) == 1 for some in places.values())  # what a committee never hears, it never hears at all
    for row, k in zip(learnt, away):
        assert row["collection"] not in today.MAKER or k == today.MAKER[row["collection"]]


def test_the_beginning_of_an_archive_gives_its_first_files():
    import tarfile

    from today import members

    whole = io.BytesIO()
    with tarfile.open(fileobj=whole, mode="w") as archive:
        for name, size in (("one.wav", 700), ("two.wav", 512), ("three.wav", 3000)):
            about = tarfile.TarInfo(name)
            about.size = size
            archive.addfile(about, io.BytesIO(name[:1].encode() * size))
    found = members(whole.getvalue()[: 512 * 6 + 1000])
    assert [(name, len(data)) for name, data in found] == [("one.wav", 700), ("two.wav", 512), ("three.wav", 1000)]
    assert found[0][1] == b"o" * 700


def test_small_tables_give_the_same_answers_on_16_bits(tmp_path):
    onnx = pytest.importorskip("onnx")
    import onnxruntime
    from gpu import half
    from onnx import TensorProto, helper, numpy_helper

    random, path = np.random.default_rng(21), tmp_path / "small.onnx"
    table, scale = random.integers(0, 256, (6, 2, 32)).astype(np.uint8), random.uniform(0.001, 0.01, (6, 2)).astype(np.float32)
    node = helper.make_node("MatMulNBits", ["x", "table", "scale"], ["y"], domain="com.microsoft", K=64, N=6, bits=8, block_size=32)
    graph = helper.make_graph([node], "small", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 5, 64])], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 5, 6])],
                              [numpy_helper.from_array(table, "table"), numpy_helper.from_array(scale.ravel(), "scale")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("com.microsoft", 1)], ir_version=8), str(path))
    x = random.normal(0, 1, (1, 5, 64)).astype(np.float32)
    said = onnxruntime.InferenceSession(str(half(path)), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert said == pytest.approx(x @ ((table.astype(np.float32) - 128) * scale[..., None]).reshape(6, 64).T, abs=0.02)


def test_removing_the_noise_empties_the_pauses_and_keeps_the_voice():
    pytest.importorskip("scipy")
    import conditions

    time = np.arange(64600) / 16000
    beat = np.sin(np.pi * time)  # one second of voice, one second of pause
    voice = (0.2 * np.sin(2 * np.pi * 150 * time) * (beat > 0)).astype(np.float32)
    noisy = conditions.noise(voice, 15, np.random.default_rng(6))
    cleaned = conditions.cleaned(noisy)
    voiced, pause = beat > 0.5, beat < -0.5
    assert len(cleaned) == len(voice)
    assert (cleaned[pause] ** 2).mean() < 1e-4 * (noisy[pause] ** 2).mean()
    assert np.corrcoef(cleaned[voiced], voice[voiced])[0, 1] > 0.99


def test_reading_a_piece_of_a_remote_file():
    """Only the first bytes of a group are fetched: they must be enough to rebuild its first values."""
    arrow, parquet = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    from remote import begin, first

    random = np.random.default_rng(4)
    sounds = [random.integers(0, 256, 50_000, dtype=np.uint8).tobytes() for _ in range(6)]
    table = arrow.table({"path": [f"clip-{i}" for i in range(6)], "audio": sounds})
    for form, packed, listed, pages in (("snappy", True, True, "1.0"), ("none", False, False, "1.0"), ("none", False, False, "2.0"), ("snappy", True, False, "2.0")):
        file, plain = io.BytesIO(), {} if listed else {"column_encoding": "PLAIN"}
        parquet.write_table(table, file, row_group_size=3, compression=form, dictionary_pagesize_limit=1 << 28, use_dictionary=listed, data_page_version=pages, **plain)
        groups = parquet.ParquetFile(file).metadata
        for group in (0, 1):
            names, audio = begin(groups.row_group(group).column(0)), begin(groups.row_group(group).column(1))
            piece = file.getvalue()[names : audio + 70_000]
            assert first(piece, 3, packed) == [f"clip-{3 * group + i}".encode() for i in range(3)]
            found = first(piece[audio - names :], 2, packed)
            assert found[0] == sounds[3 * group]
            assert len(found[1]) > 15_000 and sounds[3 * group + 1].startswith(found[1])


def test_a_flac_file_can_be_read_from_the_middle():
    """The frames found in a piece of a file, checked by their control numbers, give back the same sound."""
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    from remote import decode, middle

    random = np.random.default_rng(8)
    sound = np.cumsum(random.normal(0, 200, 160_000)).astype(np.float64)
    sound = (sound - np.convolve(sound, np.ones(400) / 400, "same")).clip(-30_000, 30_000).astype(np.int16)
    file = io.BytesIO()
    soundfile.write(file, sound, 16000, format="FLAC", subtype="PCM_16")
    data = file.getvalue()
    heard = np.round(decode(middle(data[len(data) // 3 : len(data) * 2 // 3])) * 32768).astype(np.int64)
    assert len(heard) > 40_000
    places = [i for i in range(0, 160_000 - len(heard), 4096) if (sound[i : i + len(heard)] == heard).all()]
    assert len(places) == 1


def test_codecs_of_calls_keep_the_voice_in_place():
    if not shutil.which("ffmpeg"):
        pytest.skip("needs ffmpeg")
    pytest.importorskip("scipy")
    import conditions

    speech = soundfile.read(Path(__file__).parent / "data" / "speech.flac", dtype="int16")[0]
    windows = np.stack([speech[:64600], speech[64600:129200]])

    def loud(x):
        return np.log((x[:64000].astype(float).reshape(-1, 320) ** 2).mean(1) + 100)

    known = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout.split()
    codecs = [name for name in ("libopencore_amrnb", "aac", "sbc") if name in known]  # some systems leave out the first one
    assert len(codecs) >= 2
    for name in codecs:
        changed = conditions.call(windows, name, np.random.default_rng(0))
        assert changed.shape == windows.shape and (changed != windows).any()
        assert min(np.corrcoef(loud(a), loud(b))[0, 1] for a, b in zip(windows, changed)) > 0.85, name


@pytest.fixture
def small_study(torch, tmp_path, monkeypatch):
    """Invented training windows, heard by an ear with two layers: only the second one tells real voices from synthetic ones."""
    import wide

    random = np.random.default_rng(9)
    own = [{"set": kind, "voice": f"{kind} {fold}", "fold": fold, "part": "train", "real": int(kind in ("readers", "lectures")), "version": "real" if kind in ("readers", "lectures") else "tts"}
           for kind in ("readers", "lectures", "neural", "piper", "installed") for fold in range(3) for _ in range(40)]
    own += [{**row, "real": 0, "version": "copy"} for row in own if row["set"] == "readers"]
    others = [{"set": name, "clip": f"{name} {real} {clip}", "part": "train", "real": real} for name in ("A", "B", "C") for real in (0, 1) for clip in range(6) for _ in range(10)]
    rows = {"draw": own, "others": others, "rebuilt": [{**row, "real": 0} for row in others if row["real"]]}
    rows["called"] = [{**row, "from": name} for name, some in rows.items() for row in some[::3]]
    for name, some in rows.items():
        heard = random.normal(0, 1, (len(some), 2, 30)).astype(np.float16)
        heard[:, 1, :3] -= 2 * np.array([row["real"] for row in some])[:, None]  # the second layer tells the difference
        np.save(tmp_path / f"{name}.xlsr.npy", heard)
        (tmp_path / f"{name}.json").write_text(json.dumps(some), encoding="utf-8")
    monkeypatch.setattr(wide, "DATA", tmp_path)
    return rows


def test_the_largest_detector_learns_from_every_collection_but_the_ones_left_out(small_study):
    import wide

    others, windows = small_study["others"], wide.Windows()
    windows.listen(1)
    every, some = windows.shares(), windows.shares(("A", "piper"), (0, 1), rebuilt=0, called=0)
    for shares in (every, some):
        real = sum(share for group, share in shares.items() if group[0] in ("readers", "lectures") or group[1] == "real")
        assert real == pytest.approx(0.5) and sum(shares.values()) == pytest.approx(1)
    assert {group[0] for group in every} - {group[0] for group in some} == {"A", "piper"}
    assert not any(group[1] in (2, "rebuilt") or group[2] for group in some)
    places, real = windows.first["others"] + np.arange(len(others)), np.array([row["real"] for row in others]) == 1
    for score in windows.answers(places, windows.decide([every, some])):
        assert eer(score[real], score[~real]) < 0.08  # the best possible error is 4.2 %


def test_a_small_network_learns_what_a_weighted_sum_cannot_say(torch):
    import small

    random = np.random.default_rng(18)
    heard, real = random.normal(0, 1, (6000, 2, 10)).astype(np.float16), np.arange(6000) % 2
    # the synthetic voices are of two opposite kinds: far on one side or on the other, and the real ones in the middle
    heard[:, 0, 0] = np.where(real, random.normal(0, 0.5, 6000), random.choice([-3, 3], 6000) + random.normal(0, 0.5, 6000))
    networks = [small.train(heard[:4000], real[:4000], np.ones(4000), seed=k, steps=300, inner=32) for k in range(3)]
    three = {name: np.stack([one[name] for one in networks]) for name in networks[0]} | {"layers": np.arange(2), "middle": np.zeros((2, 10)), "spread": np.ones((2, 10))}
    said = small.answers(three, heard[4000:])
    assert said.shape == (3, 2000) and max(eer(one[real[4000:] == 1], one[real[4000:] == 0]) for one in said) < 0.05
    one = small.together(three)
    assert small.answers({name: value[None] if name[:3] in ("ask", "add") else value for name, value in one.items()}, heard[4000:])[0] == pytest.approx(said.mean(0), abs=1e-4)
    # a window that is never drawn teaches nothing
    wrong = small.train(heard[:4000], np.where(np.arange(4000) < 2000, real[:4000], 1 - real[:4000]), np.arange(4000) < 2000, steps=300, inner=32)
    said = small.answers({name: value[None] for name, value in wrong.items()} | {"middle": 0, "spread": 1}, heard[4000:])[0]
    assert eer(said[real[4000:] == 1], said[real[4000:] == 0]) < 0.05


def test_twins_teach_to_hear_the_machine_and_not_the_voice(torch):
    """In the training, the synthetic voices are more often of one kind, as if they were the voices of women. Elsewhere they are not."""
    import small

    random, count = np.random.default_rng(31), 3000
    real = np.arange(count) % 2

    def windows(real: np.ndarray, kind: np.ndarray) -> np.ndarray:
        heard = random.normal(0, 1, (len(real), 1, 12)).astype(np.float32)
        heard[:, 0, 0] += 4 * kind  # the kind of voice is loud
        heard[:, 0, 1] += 2 * (1 - real)  # what the machine leaves is not
        return heard

    ordinary = windows(real, np.where(random.random(count) < 0.95, 1 - real, real))
    # the same voice twice, once made again by a machine
    people, kinds = np.ones(count // 2, int), random.integers(0, 2, count // 2)
    voices = windows(people, kinds)
    copies = voices.copy()
    copies[:, 0, 1] += 2
    heard, label = np.concatenate([ordinary, voices, copies]), np.concatenate([real, people, 0 * people])
    twin = np.concatenate([np.full(count, -1), np.arange(count // 2) + count * 3 // 2, np.arange(count // 2) + count])
    new, new_real = windows(real, random.integers(0, 2, count)), real == 1

    def error(chance: np.ndarray, twin: np.ndarray | None) -> float:
        network = small.train(heard, label, chance, steps=300, inner=16, twin=twin)
        said = small.answers({name: value[None] for name, value in network.items()} | {"middle": 0, "spread": 1}, new)[0]
        return eer(said[new_real], said[~new_real])

    alone, together = error(np.arange(len(heard)) < count, None), error(np.ones(len(heard)), twin)
    assert alone > 0.25 and together < 0.2  # the best possible error is 15.9 %


def test_twins_take_their_share_of_the_training_and_know_each_other(small_study, tmp_path):
    import wide

    kinds, rows = ("voice", "tone", "copy", "tone copy"), []
    for job in range(9):
        rows += [{"from": "twins", "set": "readers", "clip": f"person {job}", "fold": job % 3, "part": "train", "version": kind, "real": int(k < 2), "path": "played", "twin": 4 * job + (k + 2) % 4} for k, kind in enumerate(kinds)]
        rows.append({"from": "twins", "set": ("piper", "neural", "D")[job // 3], "clip": f"machine {job}", "fold": job % 3, "part": "train", "version": "machine tone", "real": 0, "path": "plain", "twin": -1})
    rows.sort(key=lambda row: row["twin"] < 0)  # people first, then machines
    (tmp_path / "twins.json").write_text(json.dumps(rows), encoding="utf-8")
    np.save(tmp_path / "twins.xlsr.npy", np.zeros((len(rows), 2, 30), np.float16))
    windows = wide.Windows()
    first = windows.first["twins"]
    assert [windows.rows[i][2]["version"] for i in windows.twin[first : first + 4]] == ["copy", "tone copy", "voice", "tone"]
    assert (windows.twin[:first] == -1).all() and (windows.twin[first + 36 :] == -1).all() and [windows.away[first + 4 * job] for job in range(3)] == [0, 1, 2]
    shares = windows.shares(("A", "piper"), (0, 1), twins=0.2)
    mine = {group: share for group, share in shares.items() if group[0] == "twins"}
    assert {group[3] for group in mine if group[1] == "machine tone"} == {"neural", "D"}  # an engine that is left out is also left out here
    assert sum(mine.values()) == pytest.approx(0.2) and sum(shares.values()) == pytest.approx(1) and not any(group[2] == 2 for group in mine)
    assert sum(share for group, share in mine.items() if group[1] in ("voice", "tone")) == pytest.approx(0.1)
    assert not any(group[0] == "twins" for group in windows.shares())


def test_a_slow_ear_hears_some_windows_and_adds_what_it_says_to_xl(small_study, tmp_path, monkeypatch):
    import evaluate
    import small
    import wide

    test = [{**row, "part": "both"} for row in small_study["draw"]]
    (tmp_path / "test.json").write_text(json.dumps(test), encoding="utf-8")
    shutil.copyfile(tmp_path / "draw.xlsr.npy", tmp_path / "test.xlsr.npy")
    monkeypatch.setattr(wide, "AWAY", (("A",), ("B",), ("C",)))
    monkeypatch.setattr(wide, "EARS", {"xl": ("xlsr", (1,)), "max": ("slow", (0, 1))})
    monkeypatch.setattr(evaluate, "DATA", tmp_path)
    random, heard = np.random.default_rng(13), {}
    for name, count in {**{name: len(rows) for name, rows in small_study.items()}, "test": len(test)}.items():
        heard[name] = np.sort(random.permutation(count)[: count * 2 // 3]) if name != "rebuilt" else np.zeros(0, int)
        np.save(tmp_path / f"{name}.slow.which.npy", heard[name])
        np.save(tmp_path / f"{name}.slow.npy", np.load(tmp_path / f"{name}.xlsr.npy")[heard[name]])
    windows = wide.Windows("slow")
    every = wide.asked(small_study["others"], small_study["called"])
    assert [row for *_, row in windows.asked] == [every[place][2] for place in windows.among] and len(windows.asked) < len(every)
    monkeypatch.setattr(small, "STEPS", 200)
    monkeypatch.setattr(small.train, "__defaults__", (0, 200, 16, None))
    for name in ("xl", "max"):
        wide.learn(name)
    xl, both, numbers = np.load(tmp_path / "others.xl.npy"), np.load(tmp_path / "others.max.npy"), np.load(tmp_path / "max.npz")
    assert (np.flatnonzero(~np.isnan(both)) == heard["others"]).all()
    # window by window: what the committee that never met the collection says of both layers, added to XL
    committee = np.array(["ABC".index(row["set"]) for row in small_study["others"]])[heard["others"]]
    own = small.answers(numbers, np.load(tmp_path / "others.slow.npy"))[committee, np.arange(len(committee))]
    assert both[heard["others"]] == pytest.approx(xl[heard["others"]] + own, abs=0.02)
    # its thresholds come from the windows that were heard, and from them only
    rows, scores = evaluate.left_out_scores("max, all engines")
    assert len(rows) == len(scores) == len(heard["draw"]) and not np.isnan(scores).any()
    assert evaluate.limits("max, all engines")["synthetic_below"] < evaluate.limits("max, all engines")["real_above"]


def test_the_ear_of_max_starts_from_the_same_numbers_everywhere():
    """They are computed again on each computer, and the file of the model must be the same to the last bit."""
    pytest.importorskip("mpmath")
    signal = pytest.importorskip("scipy.signal")
    import hashlib

    import pellav2

    (waves, bands), high = pellav2.spectrum(), pellav2.rumble()
    sound = np.random.default_rng(3).normal(5, 1, 400)
    x = sound - sound.mean()
    x = (x - 0.97 * np.concatenate([x[:1], x[:-1]])) * (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399)) ** 0.85
    usual = np.fft.rfft(x, 512)
    assert np.abs(waves @ sound - np.concatenate([usual.real, usual.imag])).max() < 1e-4
    assert np.allclose(bands[4:245].sum(1), 1) and bands.min() == 0
    pulse = np.eye(1, 6401, 3200)[0]
    assert np.abs(high - signal.sosfiltfilt(signal.butter(2, 20.0, btype="highpass", fs=16000, output="sos"), pulse)[1600:4801]).max() < 1e-7
    assert [hashlib.sha256(table.tobytes()).hexdigest()[:12] for table in (waves, bands, high)] == ["b615581616ef", "1ce32af4bdc3", "58f2944dafb2"]


def test_the_parts_of_the_second_ear_are_joined_in_one_file(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    import onnxruntime
    import pellav2
    from onnx import TensorProto, helper, numpy_helper

    random = np.random.default_rng(14)
    tables = [random.normal(0, 1, (4, 1024)).astype(np.float32), *(random.normal(0, 0.04, (1024, 1024)).astype(np.float32) for _ in range(2))]
    for name, table, (start, end) in zip(("front", "layer0", "layer1"), tables, (("audio", "heard"), ("x", "y"), ("x", "y"))):
        nodes = [helper.make_node("MatMul", [start, "table"], ["product"]), helper.make_node("Tanh", ["product"], [end])]
        shapes = [helper.make_tensor_value_info(one, TensorProto.FLOAT, ["batch", 5, size]) for one, size in ((start, len(table)), (end, 1024))]
        graph = helper.make_graph(nodes, name, shapes[:1], shapes[1:], [numpy_helper.from_array(table, "table")])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(tmp_path / f"{name}.onnx"))
    monkeypatch.setattr(pellav2, "FILE", tmp_path / "file.part")
    sound = random.normal(0, 1, (3, 5, 4)).astype(np.float32)
    heard = [np.tanh(sound @ tables[0])]
    for table in tables[1:]:
        heard.append(np.tanh(heard[-1] @ table))
    means = np.stack([x.mean(1) for x in heard], 1)

    def run(target):
        return onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"]).run(None, {"audio": sound})[0]

    pellav2.join(2, tmp_path / "means.onnx")
    assert np.abs(run(tmp_path / "means.onnx") - means).max() < 1e-4
    decision = {"layers": np.array([1, 2]), "bias": 0.3, "middle": random.normal(0, 0.1, (2, 1024)), "spread": np.full((2, 1024), 0.01), "weight": random.normal(0, 0.1, (2, 1024))}
    pellav2.join(2, tmp_path / "scores.onnx", decision)
    expected = (((means[:, 1:] - decision["middle"]) / decision["spread"]).clip(-8, 8) * decision["weight"]).sum((1, 2)) + 0.3
    synthetic, real = run(tmp_path / "scores.onnx").T
    assert real - synthetic == pytest.approx(expected, abs=0.02) and real == pytest.approx(-synthetic, abs=1e-4)
    # the same with a small network in place of the weighted sum
    network = {name: decision[name] for name in ("layers", "middle", "spread")} | {"ask": random.normal(0, 0.05, (16, 2048)), "ask bias": random.normal(0, 1, 16), "add": random.normal(0, 0.3, 16), "add bias": 0.2}
    pellav2.join(2, tmp_path / "scores.onnx", network)
    synthetic, real = run(tmp_path / "scores.onnx").T
    x = ((means[:, 1:] - decision["middle"]) / decision["spread"]).clip(-8, 8).reshape(3, -1)
    assert real - synthetic == pytest.approx(np.maximum(x @ network["ask"].T + network["ask bias"], 0) @ network["add"] + 0.2, abs=0.02)


def test_numbers_on_8_bits_are_kept_as_they_are():
    import pellav2

    step = 0.0123
    x = (np.random.default_rng(15).integers(-128, 128, (3, 64)) * np.float32(step)).astype(np.float32)
    small, scales = pellav2.pack(x, step)
    assert small.shape == (3, 2, 32) and np.abs((small.astype(np.float32) - 128) * scales[0] - x.reshape(3, 2, 32)).max() < 1e-6
    with pytest.raises(SystemExit):
        pellav2.pack(x + 0.004, step)
    published = pellav2.published(10)
    assert published["weight"].shape == (11, 1024) and np.isfinite(published["weight"]).all()


def test_a_foreign_file_cannot_run_code(torch, tmp_path, monkeypatch):
    import hashlib
    import pickle
    import zipfile

    import codecfake

    class Trap:
        def __reduce__(self):
            return Path.touch, (tmp_path / "touched",)

    file = tmp_path / "cotrain.pt"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("archive/data.pkl", pickle.dumps(Trap()))
    monkeypatch.setattr(codecfake, "FILE", file)
    with pytest.raises(SystemExit):  # another file than the published one
        codecfake.numbers()
    monkeypatch.setattr(codecfake, "SHA256", hashlib.sha256(file.read_bytes()).hexdigest())
    with pytest.raises(pickle.UnpicklingError):
        codecfake.numbers()
    assert not (tmp_path / "touched").exists()


def test_the_finished_detector_adds_the_answers_of_its_layers(torch):
    import wide
    from backbone import describe

    random = np.random.default_rng(10)
    heard = [torch.from_numpy(random.normal(0, 1, (2, 50, 10)).astype(np.float32)) for _ in range(3)]
    numbers = {"layers": np.array([1, 2]), "bias": 0.25, **{name: np.abs(random.normal(1, 0.2, (2, 30))) for name in ("middle", "spread", "weight")}}
    scores = wide.Wide(lambda audio: heard, numbers)(None).numpy()
    expected = 0.25 + sum(((describe(heard[layer]).numpy() - numbers["middle"][i]) / numbers["spread"][i]).clip(-8, 8) @ numbers["weight"][i] for i, layer in enumerate((1, 2)))
    assert scores[:, 1] - scores[:, 0] == pytest.approx(expected, abs=1e-4)


def test_numbers_on_4_bits_are_read_back():
    from xlsr import unpack

    small, scales = np.array([[[0x80, 0x1F] + [0x88] * 14]], np.uint8), np.array([0.5], np.float32)  # one line, one block of 32 numbers
    assert unpack(small, scales)[0, :6].tolist() == [-4.0, 0.0, 3.5, -3.5, 0.0, 0.0]
    x = np.random.default_rng(11).normal(0, 1, (5, 96)).astype(np.float32)
    once = unpack(*pack(x))
    assert np.abs(once - x).max() < np.abs(x).max() / 8
    assert (unpack(*pack(once)) == once).all()  # nothing more is lost the second time


def test_a_finished_detector_can_take_shorter_sounds(tmp_path):
    onnx = pytest.importorskip("onnx")
    import onnxruntime
    from common import any_length
    from onnx import TensorProto, helper

    shapes = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in (("audio", ["batch", 8]), ("scores", ["batch", 1]))]
    graph = helper.make_graph([helper.make_node("ReduceMean", ["audio"], ["scores"], axes=[1])], "mean", shapes[:1], shapes[1:])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(tmp_path / "x.onnx"))

    def run(size):
        return onnxruntime.InferenceSession(str(tmp_path / "x.onnx"), providers=["CPUExecutionProvider"]).run(None, {"audio": np.arange(size, dtype=np.float32)[None]})[0].item()

    assert run(8) == 3.5
    with pytest.raises(Exception, match="dimension"):
        run(4)
    any_length(tmp_path / "x.onnx")
    assert run(8) == 3.5 and run(4) == 1.5


def test_a_detector_made_for_short_sounds_is_the_same_as_its_original(torch, tmp_path):
    import onnxruntime
    from common import RATE, WINDOW, convert

    class Small(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ear, self.decision = torch.nn.Conv1d(1, 16, 400, 320), torch.nn.Linear(16, 2)

        def forward(self, audio):
            return self.decision(self.ear(audio[:, None]).abs().mean(-1))

    torch.manual_seed(0)
    network = Small().eval()
    convert(network, tmp_path / "small.onnx", short=True)
    session = onnxruntime.InferenceSession(str(tmp_path / "small.onnx"), providers=["CPUExecutionProvider"])
    for size in (RATE, 2 * RATE, WINDOW):
        sound = torch.randn(1, size) * 0.1
        assert np.allclose(session.run(None, {"audio": sound.numpy()})[0], network(sound).detach().numpy(), atol=0.01)


def test_a_short_sound_adds_few_wrong_answers_to_those_of_the_whole_window():
    from quick import cut, early

    class Group:
        real = np.arange(4000) % 2 == 0

        def weights(self, chosen):
            return chosen / 2000

    random, group, usual = np.random.default_rng(16), Group(), (1.0, -1.0)
    voice = np.where(group.real, 4.0, -4.0) + random.normal(0, 2, 4000)
    heard = np.stack([voice + random.normal(0, spread, 4000) for spread in (4, 2, 1, 0)], 1)  # one, two, three seconds, and the whole window
    found = early(heard, group, np.ones(4000, bool), usual, 0.01)
    assert len(found) == 3 and found[0][0] >= found[1][0] >= found[2][0] >= 1 and found[0][1] <= found[1][1] <= found[2][1] <= -1
    for s, (above, below) in zip(heard.T, found):
        assert np.mean((s > above) & (voice < 1.0) & ~group.real) * 2 <= 0.0101
        assert np.mean((s < below) & (voice > -1.0) & group.real) * 2 <= 0.0101
    assert np.mean((heard[:, 0] >= found[0][0])[group.real]) > 0.25  # and a good part of the voices already have their answer
    pieces = cut(np.arange(64600), 1, 4)
    assert pieces.shape == (4, 16384) and pieces[0, 0] == 0 and pieces[-1, -1] == np.float32(64599 / 32768)


def test_the_new_rules_answer_sooner_and_end_with_the_same_answer():
    import live

    usual, heard = {"real_above": 1.0, "synthetic_below": -1.0}, [{"xlsr": 3.0, "pellav2": 2.0}] * 3
    whole = [[at, 4.0, 0.9, said] for at, said in zip((4.1, 5.1, 6.1), heard)]
    row = {"fold": 0, "begins": 0.1, "whole": whole, "short": [[1.1, 1.1, 0.9, {"xlsr": 3.0, "pellav2": 0.5}], [1.6, 1.6, 0.4, None], [2.1, 2.1, 0.9, heard[0]]]}
    place = {0: (usual, ((1.0, 4.0, -4.0), (6.0, 1.0, -1.0)))}
    assert [answer for _, answer in live.answers(row, "before", place, "max")] == ["waiting", "waiting", "real"]
    assert [answer for _, answer in live.answers(row, "now", place, "max")] == ["waiting", "waiting", "real", "real", "real", "real"]
    assert live.answers(row, "now", place, "max")[2][0] == pytest.approx(2.0)  # seconds since the first word
    assert live.judged(live.windows(row | {"whole": []}, "now", "max"), "now", place[0])[1] == "real"  # the short windows alone


def test_each_voice_is_judged_live_by_the_committee_that_never_heard_it(tmp_path, monkeypatch):
    import features
    import live
    import quick

    weight = np.arange(3)[:, None, None] * np.ones((3, 3, 4))
    monkeypatch.setattr(quick, "decisions", lambda ear, old="": {"middle": 0, "spread": 1, "weight": weight, "bias": np.zeros((3, 3))})
    monkeypatch.setattr(live, "DATA", tmp_path)
    monkeypatch.setattr(live, "NUMBERS", {"xlsr": 4})
    monkeypatch.setattr(live, "MODELS", {"xl": ("xl",)})
    monkeypatch.setattr(features, "ear", lambda path: lambda sounds: sounds[:, :1, None] * np.ones((1, 8, 4), np.float32))
    ears = live.Ears("some", "xl")
    assert ears([np.full(size, 1, np.float32) for size in (16000, 32000, 16000)]) == [0, 1, 2] and ears([np.full(16000, 0.5, np.float32)]) == [3]
    with live.heard("some", "xlsr").open("ab") as file:
        file.write(b"stopped here")
    assert live.Ears("some", "xl").count == 4  # what a stopped program wrote by halves is dropped
    rows = [{"fold": fold, "whole": [[4.0, 4.0, 0.9, place], [5.0, 4.0, 0.1, None]], "short": []} for place, fold in enumerate((0, 1, 2, -1))]
    (tmp_path / "live.some.xl.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    said = [[window[3] for window in row["whole"]] for row in live.read("some", "xl")]
    assert said == [[{"xlsr": 0.0}, None], [{"xlsr": 12.0}, None], [{"xlsr": 24.0}, None], [{"xlsr": 6.0}, None]]  # videos take the average


def test_a_short_clip_of_the_examination_is_repeated():
    from exam import cut

    assert cut(np.arange(30_000)).shape == (1, 64600) and cut(np.arange(100_000)).shape == (3, 64600)
    assert cut(np.arange(100_000))[2, 0] == 32_000


def test_the_thresholds_split_the_clips_of_the_examination(tmp_path, monkeypatch):
    import exam
    from voicecheck import detector

    monkeypatch.setattr(detector, "MODELS", tmp_path)
    (tmp_path / "some.json").write_text(json.dumps({"real_above": 1.0, "synthetic_below": -1.0}))
    rows = [{"collection": name, "real": real, "some": score} for name in exam.TEST for real, score in ((1, 2.0), (1, 0.0), (0, -1.0), (0, -3.0), (0, 0.5), (0, 1.0))]
    said = exam.answers(rows, "some")
    for name in (*exam.TEST, "all"):
        assert said[name]["real"] == [0.5, 0.5, 0.0]
        assert said[name]["synthetic"] == [0.25, 0.25, 0.5]


def test_a_stopped_calculation_goes_on_where_it_was(torch, tmp_path, monkeypatch):
    import features
    import wide

    class Ear:
        """Hears the first number of the window, everywhere."""

        heard = 0

        def run(self, _, sound):
            self.heard += 1
            return [np.full((1, 8, 4), sound["audio"][0, 0] * 32768, np.float32)]

    monkeypatch.delenv("GPU", raising=False)
    random, ear = np.random.default_rng(12), Ear()
    layers = np.array([5, 6, 7])
    np.savez(tmp_path / "xl.npz", layers=layers, middle=np.zeros((3, 4)), spread=np.full((3, 4), 2.0), weight=np.ones((3, 3, 4)) * np.array([1, 2, 3])[:, None, None], bias=np.ones((3, 3)))
    monkeypatch.setattr(wide, "DATA", tmp_path)
    monkeypatch.setattr(features, "session", lambda path: ear)
    sound = random.integers(-10, 10, (6, 1)).astype(np.int16)
    whole = wide.committees(sound)
    assert whole == pytest.approx(3 + 12 * np.outer([1, 2, 3], sound[:, 0] / 2))  # 3 layers of 4 numbers, each one is half of the sound
    kept, some = tmp_path / "some.npy", whole.copy()
    some[:, 4:] = np.nan
    np.save(kept, some)
    ear.heard = 0
    assert (wide.committees(sound, kept) == whole).all() and ear.heard == 2


@pytest.mark.parametrize("collection", ["HABLA", "InTheWild"])  # a list in the order of the names, and one in the order of the files
def test_published_scores_are_found_with_small_requests(collection, monkeypatch):
    import exam2

    random, counted = np.random.default_rng(16), []
    monkeypatch.setattr(exam2, "note", lambda what, size: counted.append(size))
    names = [f"{random.choice(list('abcxyz'))}_{i * 7919 % 100_003:06d}" for i in range(20_000)]
    if collection == "HABLA":
        names.sort()
    lists = {who: {name: float(score) for name, score in zip(names, random.normal(0, 9, len(names)).round(6))} for who in ("one", "two")}

    class Session:
        def get(self, address, headers, timeout):
            text = "".join(f"{name} {score:.6f}\n" for name, score in next(some for who, some in lists.items() if f"/{who}/" in address).items()).encode()
            start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            return type("Answer", (), {"status_code": 206, "content": text[start : end + 1], "headers": {"Content-Range": f"bytes {start}-{end}/{len(text)}"}})

    rank = {name: i for i, name in enumerate(names)}
    wanted, places = {names[i]: rank[names[i]] for i in random.integers(0, len(names), 12)}, {}
    if collection == "HABLA":  # the files are in another order than the names
        wanted = {name: (i * 37) % len(names) for name, i in wanted.items()}
    for who, some in lists.items():
        assert exam2.answers(Session(), who, collection, wanted, len(names), places) == {name: some[name] for name in wanted}
    whole = len("".join(f"{name} {score:.6f}\n" for name, score in lists["one"].items()))
    assert counted[1] <= counted[0] and counted[1] < whole / 5  # the first list says where the clips are in the second


def test_the_clips_of_an_examination_are_spread_over_the_synthesisers():
    from exam2 import choose

    found = [{"system": name, "group": group} for name, count in (("A", 30), ("B", 3), ("C", 10)) for group in range(count)]
    chosen = choose(found, 12)
    count = {name: sum(row["system"] == name for row in chosen) for name in "ABC"}
    assert count == {"A": 5, "B": 3, "C": 4}
    assert len({(row["system"], row["group"]) for row in chosen}) == 12 and len(choose(found[:4], 12)) == 4


def test_the_second_examination_compares_the_detectors_on_the_same_clips(tmp_path, monkeypatch):
    import exam2
    from conditions import TESTS

    rows = exam2.rows()
    real, collection = np.array([row["real"] for row in rows]) == 1, np.array([row["collection"] for row in rows])
    assert {(c, bool(kind)) for c, kind in zip(collection, real)} == {(c, kind) for c in exam2.COLLECTIONS for kind in (True, False)}
    random = np.random.default_rng(17)
    good, bad = (random.normal(0, 1, (len(TESTS), len(rows))) + strength * real for strength in (9, 1))
    good[:, collection == exam2.SUSPECT] *= -1  # it is only wrong there, always
    np.save(tmp_path / "exam2.max.npy", good.ravel())
    np.save(tmp_path / "exam2.xl.npy", bad.ravel())
    (tmp_path / "rivals").mkdir()
    published = {f"Rival, {c}": {row["clip"]: float(row["real"]) for row in rows if row["collection"] == c} for c in exam2.COLLECTIONS}
    (tmp_path / "rivals" / "exam2.json").write_text(json.dumps(published), encoding="utf-8")
    for name, value in (("DATA", tmp_path), ("FOLDER", tmp_path), ("HERE_TOO", ("max", "xl")), ("RIVALS", ("Rival",))):
        monkeypatch.setattr(exam2, name, value)
    found = exam2.results(draws=50)
    for part, names in (("clean", ["max", "xl", "Rival"]), ("conditions", ["max", "xl"])):
        assert list(found[part]) == names
        value, low, high, gap, less, more = zip(*(found[part]["max"][total] for total in exam2.TOTALS))
        assert value[0] == pytest.approx(1 / 8, abs=0.01) and value[2] == pytest.approx(0, abs=0.01) and set(gap) == {0}
        gap, less, more = found[part]["xl"]["average"][3:]  # Max against XL
        assert gap == pytest.approx(found[part]["max"]["average"][0] - found[part]["xl"]["average"][0]) and less < gap < more < 0
    assert found["clean"]["Rival"]["average"][0] == 0 and found["clean"]["Rival"]["average"][3] > 0
    # the collection where it is always wrong has as many clips of each kind: calling all of them real is wrong for half
    assert found["misplaced"]["Rival"] == [0, 0] and found["misplaced"]["max"][0] == found["clips"][exam2.SUSPECT][1]
    assert found["misplaced"]["xl"][1] >= found["misplaced"]["xl"][0] > 0
    moved = 9.0 * real + random.normal(0, 1, (len(TESTS), len(rows))) + 3 * (np.arange(len(TESTS)) % 2)[:, None]  # the noise adds 3 to every score, one condition out of two
    assert exam2.drift(moved, real) == pytest.approx(1.5 / 9, abs=0.05) and exam2.drift(moved - moved.mean(1, keepdims=True), real) < 0.05
    assert sum(found["answers"]["xl"]["conditions"]["real"]) == pytest.approx(1)
