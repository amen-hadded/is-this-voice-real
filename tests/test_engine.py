import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import soxr

from voicecheck import audio, detector, stream
from voicecheck.__main__ import caution
from voicecheck.detector import MODELS, Detector, ready

SPEECH = Path(__file__).parent / "data" / "speech.flac"


@pytest.fixture(scope="session")
def speech():
    return audio.load(SPEECH)


@pytest.fixture(scope="session")
def aasist():
    return Detector("aasist")


@pytest.fixture(scope="session")
def compact():
    return Detector("compact")


class FixedDetector:
    """Gives a chosen score, so that the rules can be tested without a model."""
    samples, real_above, synthetic_below, early, maybe = 64600, 2.0, -2.0, (), None

    def __init__(self, score=5.0):
        self.score = score

    def __call__(self, sound):
        return self.score


def windows(count, start=4.0, speech=1.0):
    return [stream.Window(start + i, speech, np.zeros(1)) for i in range(count)]


def readings(sound, detector):
    return [reading for _, some in stream.read_recording(sound, detector) for reading in some]


def test_model_gives_the_scores_of_the_original_pytorch_version(speech, aasist):
    # computed with the official code and weights, see tools/export_aasist.py
    for start, expected in ((0, -8.69117), (64000, -2.32409), (128000, -4.07456)):
        assert aasist(speech[start:start + aasist.samples]) == pytest.approx(expected, abs=1e-3)


def test_compact_model_gives_the_scores_of_its_pytorch_version(speech, compact):
    # computed with the class Committees of research/head.py, before the weights were stored on 8 bits, which moves the scores a little
    for start, expected in ((0, 7.465), (64000, 7.875), (128000, 6.769)):
        assert compact(speech[start:start + compact.samples]) == pytest.approx(expected, abs=0.25)


@pytest.mark.parametrize("name, scores", [("large", (17.107, 15.993, 14.114)), ("xl", (1.500, 2.153, 1.995)), ("max", (6.004, 6.693, 8.466))])
def test_heavy_models_give_the_scores_they_were_built_with(name, scores, speech):
    if not ready(name):
        pytest.skip(f"the model {name} was not built on this computer")
    heavy = Detector(name)  # the scores of XL and Max come from research/quick.py, which does not use the files of the application
    for start, expected in zip((0, 64000, 128000), scores):
        assert heavy(speech[start:start + heavy.samples]) == pytest.approx(expected, abs=0.05)
    assert heavy(speech[3000:3000 + audio.RATE]) > 0  # one second is enough to lean towards the right side


def test_a_model_can_add_its_answer_to_the_one_of_another(speech, aasist, tmp_path, monkeypatch):
    for name in ("aasist.onnx", "aasist.json"):
        shutil.copyfile(MODELS / name, tmp_path / name)
    shutil.copyfile(MODELS / "aasist.onnx", tmp_path / "pair.onnx")
    settings = json.loads((MODELS / "aasist.json").read_text(encoding="utf-8"))
    (tmp_path / "pair.json").write_text(json.dumps({**settings, "adds": ["aasist"]}), encoding="utf-8")
    monkeypatch.setattr(detector, "MODELS", tmp_path)
    window = speech[:aasist.samples]
    assert Detector("pair")(window) == pytest.approx(2 * aasist(window), abs=1e-4)


def test_a_human_voice_never_used_in_training_sounds_real(speech, compact):
    assert stream.summary(readings(speech, compact), compact)["verdict"] == "real"


def test_every_model_has_thresholds_and_a_measured_error():
    for file in set(MODELS.glob("*.json")) - {MODELS / "release.json"}:  # this one says where to fetch the largest two
        settings = json.loads(file.read_text(encoding="utf-8"))
        assert settings["synthetic_below"] < settings["real_above"], file.name
        assert 0 < settings["measured"]["eer_percent"] < 100, file.name
        if settings["measured"]["reliable"]:
            assert settings["measured"]["unknown_engine_percent"] > 0, file.name
            assert 0 <= settings["measured"]["recent_percent"] <= 100 and 0 <= settings["measured"]["accused_percent"] <= 100, file.name


def test_a_model_that_misses_recent_voices_says_so():
    def said(**more):
        return caution(SimpleNamespace(name="Some", measured={"reliable": True, "eer_percent": 5, "unknown_engine_percent": 8, **more}))

    assert "Some misses most recent voices" in said(recent_percent=30, accused_percent=11) and "30 %" in said(recent_percent=30, accused_percent=11)
    assert "recognised 93 %" in said(recent_percent=93, accused_percent=4) and "took 4 % of the people" in said(recent_percent=93, accused_percent=4)
    assert "wrong for 5 %" in said()  # a model that never heard these voices


def test_the_model_can_be_chosen(monkeypatch):
    monkeypatch.setenv("VOICECHECK_MODEL", "aasist")
    assert Detector().name == "AASIST"
    monkeypatch.delenv("VOICECHECK_MODEL")
    assert Detector().name == next(title for name, title in (("max", "Max"), ("xl", "XL"), ("large", "Large"), ("compact", "Compact")) if ready(name))


def test_a_model_is_only_offered_with_the_ones_it_adds(tmp_path, monkeypatch):
    monkeypatch.setattr(detector, "MODELS", tmp_path)
    monkeypatch.setattr(detector, "BUILT", tmp_path)
    for name in detector.BEST_FIRST:
        shutil.copyfile(MODELS / f"{name}.json", tmp_path / f"{name}.json")
    for name in ("max", "compact"):  # Max without XL cannot answer
        (tmp_path / f"{name}.onnx").touch()
    assert detector.available() == ["compact"]
    (tmp_path / "xl.onnx").touch()
    assert detector.available() == ["max", "xl", "compact"]


def test_result_does_not_depend_on_how_the_sound_is_cut(speech):
    def detector(sound):
        return float(sound.sum())  # sensitive to a shift of a single sample

    random = np.random.default_rng(1)
    whole, pieces = stream.Listener(64600), stream.Listener(64600)
    probabilities, expected = whole.push(speech)
    got_probabilities, got, position = [], [], 0
    while position < len(speech):
        size = int(random.integers(1, 5000))
        some_probabilities, some = pieces.push(speech[position:position + size])
        got_probabilities += some_probabilities
        got += some
        position += size
    assert got_probabilities == probabilities
    assert [(w.time, w.speech, detector(w.audio)) for w in got] == [(w.time, w.speech, detector(w.audio)) for w in expected]
    assert len(expected) == 1 + (len(speech) // 512 - 127) // stream.HOP_BLOCKS


@pytest.mark.parametrize("rate", [44100, 48000])
def test_live_sound_is_converted_like_a_whole_file(speech, rate):
    original = soxr.resample(speech, audio.RATE, rate)
    converter = audio.LiveResampler(rate)
    parts = [converter.push(original[i:i + 2048], i + 2048 >= len(original)) for i in range(0, len(original), 2048)]
    live, whole = np.concatenate(parts), soxr.resample(original, rate, audio.RATE)
    assert abs(len(live) - len(whole)) <= 1
    size = min(len(live), len(whole))
    assert np.abs(live[:size] - whole[:size]).max() < 1e-3


def test_only_speech_is_scored(speech, aasist):
    noise = np.random.default_rng(0).normal(0, 0.02, 10 * audio.RATE).astype(np.float32)
    for sound in (np.zeros(10 * audio.RATE, np.float32), noise):
        result = readings(sound, aasist)
        assert result and all(reading.score is None and reading.verdict == "waiting" for reading in result)
        assert stream.summary(result, aasist)["verdict"] == "waiting"
    assert any(reading.score is not None for reading in readings(speech, aasist))


def test_verdict_needs_several_windows_and_forgets_old_ones():
    judge = stream.Judge(FixedDetector())
    assert [judge(window).verdict for window in windows(4)] == ["waiting", "waiting", "real", "real"]
    silence = [judge(window) for window in windows(8, start=8.0, speech=0.0)]
    assert [reading.score for reading in silence] == [None] * 8
    assert silence[-1].average is None and silence[-1].verdict == "waiting"


@pytest.mark.parametrize("score, expected", [(2.0, "real"), (1.9, "unsure"), (-1.9, "unsure"), (-2.0, "synthetic")])
def test_thresholds(score, expected):
    judge = stream.Judge(FixedDetector(score))
    assert [judge(window) for window in windows(3)][-1].verdict == expected


class EarlyDetector(FixedDetector):
    early = ((1.0, 6.0, -8.0), (4.0, 3.0, -4.0))


@pytest.fixture
def spoken(monkeypatch):
    """Sound in which every block that is not silent counts as speech."""
    monkeypatch.setattr(stream, "SpeechDetector", lambda session: lambda block: float(np.abs(block).max() > 0.5))
    return lambda *seconds: np.concatenate([np.full(round(length * audio.RATE / 512) * 512, voice, np.float32) for length, voice in seconds])


def test_a_clear_voice_is_answered_after_one_second(spoken):
    for score, expected in ((6.5, "real"), (-8.5, "synthetic")):
        result = readings(spoken((8, 1)), EarlyDetector(score))
        assert [round(reading.time, 1) for reading in result[:8]] == [1.1, 1.6, 2.1, 2.6, 3.1, 3.6, 4.1, 5.1]
        assert {reading.verdict for reading in result} == {expected}
        assert [reading.confirmed for reading in result] == [False] * 8 + [True] * (len(result) - 8)  # by the third whole window


def test_a_short_sound_must_be_clearer(spoken):
    result = readings(spoken((12, 1)), EarlyDetector(4.0))
    assert [reading.verdict for reading in result[:4]] == ["waiting"] * 4  # 5.5 is needed after 1.5 s, and 4 after 3 s
    assert result[4].verdict == "real" and result[4].time == pytest.approx(3.07, abs=0.01)
    # the average starts near the middle of "not sure", and reaches the score when three whole windows agree
    averages = [reading.average for reading in result]
    assert averages == sorted(averages) and averages[0] == pytest.approx(4 * 2 / 6, abs=0.1) and averages[-1] == 4.0
    weak = readings(spoken((12, 1)), EarlyDetector(1.0))
    assert [reading.verdict for reading in weak] == ["waiting"] * 8 + ["unsure"] * (len(weak) - 8)


class ProbableDetector(FixedDetector):
    """Its closer limits: 1 and -0.5 for several windows, 3 and -2 for one second alone."""
    early, maybe = ((1.0, 6.0, -8.0, 3.0, -2.0), (6.0, 2.0, -2.0, 1.0, -0.5)), (1.0, -0.5)


def test_weak_signs_still_tell_which_side_is_probable(spoken):
    for score, early, late in ((1.5, None, "real"), (-1.0, None, "synthetic"), (0.0, None, None), (4.0, "real", None), (-3.0, "synthetic", None)):
        result = readings(spoken((12, 1)), ProbableDetector(score))
        assert result[0].leans == early and result[0].verdict == "waiting"
        assert result[-1].leans == late and result[-1].verdict == ("unsure" if abs(score) < 2 else "real" if score > 0 else "synthetic")
        assert all(reading.leans is None for reading in result if reading.verdict in ("real", "synthetic"))
        assert stream.summary(result, ProbableDetector())["leans"] == late
    # the four limits of a short window fall on those of an average, and what is clearer stays clearer
    worth = [stream.alone(score, 1.0, ProbableDetector()) for score in (-9, -8, -5, -2, 0, 3, 4.5, 6, 7)]
    assert worth == sorted(worth) and [round(worth[i], 6) for i in (1, 3, 5, 7)] == [-2, -0.5, 1, 2] and worth[0] < -2 and worth[-1] > 2


def test_someone_else_is_judged_from_their_first_second(spoken):
    class Voices(EarlyDetector):
        def __call__(self, sound):
            return 9 - 18 * float((sound == 2).sum() / (sound > 0).sum())  # what the window holds of the second voice

    for pause, sooner, later in ((1.5, 0.9, 1.1), (0.0, 2.8, 3.9)):  # without a pause, three quarters of a window are needed
        result = readings(spoken((10, 1), (pause, 0), (8, 2)), Voices())
        first = next(reading for reading in result if reading.verdict == "synthetic")
        assert sooner <= first.time - 10 - pause <= later
        assert {reading.verdict for reading in result if reading.time > first.time} == {"synthetic"}
        assert not first.confirmed and result[-1].confirmed


def test_the_answer_about_a_voice_does_not_last_when_someone_else_speaks(spoken):
    class Remembers(EarlyDetector):
        """The first voice is clear, the second one gives no clear sign, and their signatures have little in common."""
        memory = "one"

        def listen(self, sound):
            second = float((sound == 2).sum() / max((sound > 0).sum(), 1))
            return 9 - 9 * second, np.array([1 - second, second + 0.05 * (1 - second)], np.float32)

        def __call__(self, sound):
            return self.listen(sound)[0]

    class Forgets(Remembers):
        memory = None

    talk = spoken((10, 1), (1.5, 0), (8, 2))
    lasts = {kind: next(reading.time for reading in readings(talk, kind()) if reading.time > 11.6 and reading.verdict != "real") - 11.5 for kind in (Remembers, Forgets)}
    assert 0.9 <= lasts[Remembers] <= 1.1 and lasts[Forgets] > 4
    after = [reading for reading in readings(talk, Remembers()) if reading.time > 12.6]
    assert after[0].verdict == "waiting" and {reading.verdict for reading in after} == {"waiting", "unsure"}
    # the same voice after a pause: the answer stays
    assert {reading.verdict for reading in readings(spoken((10, 1), (1.5, 0), (8, 1)), Remembers())} == {"real"}


def test_short_sentences_are_heard_together_as_before(spoken):
    sentences = spoken(*[(2.4, 1), (1.2, 0)] * 8)  # never four seconds without a pause that could announce someone else
    before, now = readings(sentences, FixedDetector(1.5)), readings(sentences, EarlyDetector(1.5))
    whole = [reading for reading in now if reading.length >= stream.WHOLE]
    assert len(now) > len(whole) and len(before) - 3 <= len(whole) <= len(before)  # a short window takes the place of a whole one now and then
    assert before[-1].verdict == whole[-1].verdict == "unsure" and whole[-1].confirmed and whole[-1].average == 1.5
    assert stream.summary(now, EarlyDetector()) | {"scored": 0} == stream.summary(before, FixedDetector()) | {"scored": 0}


@pytest.mark.parametrize("score, expected", [(6.5, "real"), (-8.5, "synthetic"), (3.0, "unsure")])
def test_isolated_words_are_judged_on_their_short_windows(spoken, score, expected):
    words = spoken(*[(1.1, 1), (3.0, 0)] * 3)  # never half of a window of four seconds
    assert stream.summary(readings(words, FixedDetector(score)), FixedDetector())["verdict"] == "waiting"
    result = stream.summary(readings(words, EarlyDetector(score)), EarlyDetector())
    assert result["verdict"] == expected and result["scored"] == 9 and result["passage"] is None  # each word after 1, 1.5 and 2 s


def test_each_window_says_which_run_of_speech_it_holds(spoken):
    """A pause of a second ends a run: what follows may be someone else, and a lesson must not learn both together."""
    sound = spoken((10, 1), (1.2, 0), (4, 1), (0.6, 0), (4, 1), (3, 0), (6, 1))
    for cut in (512, 1600, len(sound)):
        listener, found = stream.Listener(64600, early=True), []
        for start in range(0, len(sound), cut):
            found += listener.push(sound[start : start + cut], last=start + cut >= len(sound))[1]
        whole = [one for one in found if one.length >= stream.WHOLE]
        begins = {1: 0, 2: 11.2, 3: 22.8}  # the pause of 0.6 s is not one
        assert {one.turn for one in found} == {1, 2, 3, None}
        for one in whole:
            start = one.time - one.length
            inside = [turn for turn, begin in begins.items() if begin < one.time - 0.05]
            ends = {1: 10, 2: 19.8, 3: 28.8}
            previous = ends.get(inside[-1] - 1, -1)
            assert one.turn == (inside[-1] if start >= previous - 0.05 else None), (one.time, one.turn)
        assert all(one.turn is not None for one in found if one.length < stream.WHOLE)


def test_each_window_says_when_the_voice_speaks(spoken):
    """The silence around a voice is not counted in the seconds of a lesson."""
    found = stream.Listener(64600, early=True).push(spoken((3, 0), (5, 1), (6, 0)), last=True)[1]
    assert {one.spoken for one in found if one.speech == 0} == {None}
    begins, ends = zip(*(one.spoken for one in found if one.speech >= stream.MIN_SPEECH_SHARE))
    assert min(begins) == pytest.approx(3, abs=0.05) and max(ends) == pytest.approx(8, abs=0.05)
    assert all(one.time - one.length - 0.05 <= one.spoken[0] < one.spoken[1] <= one.time for one in found if one.spoken)


def test_an_answer_is_forgotten_after_a_silence(spoken):
    result = readings(spoken((3, 1), (12, 0)), EarlyDetector(9.0))
    last = max(reading.time for reading in result if reading.score is not None)
    assert {reading.verdict for reading in result if reading.time < last + stream.SILENCE} == {"real"}
    assert {reading.verdict for reading in result if reading.time >= last + stream.SILENCE} == {"waiting"}


def test_a_fake_passage_is_not_hidden_by_the_average():
    detector = FixedDetector(6.0)
    judge = stream.Judge(detector)
    result = [judge(window) for window in windows(30)]
    assert stream.summary(result, detector)["verdict"] == "real"
    detector.score = -6.0
    result += [judge(window) for window in windows(9, start=34.0)]
    answer = stream.summary(result, detector)
    assert answer["average"] > 2 and answer["verdict"] == "partly"
    assert 34 <= answer["passage"] <= 40


def test_short_recording_is_repeated(speech):
    result = readings(speech[:2 * audio.RATE], FixedDetector())
    assert len(result) == 1 and result[0].time == 2.0 and result[0].score is not None


def test_reads_common_formats(tmp_path, speech):
    stereo = np.stack([speech, speech], axis=1)[:3 * audio.RATE]
    for name, options in {"a.wav": {}, "b.flac": {}, "c.mp3": {}, "d.ogg": {"subtype": "OPUS"}}.items():
        sf.write(tmp_path / name, stereo, audio.RATE, **options)
        assert len(audio.load(tmp_path / name)) == pytest.approx(3 * audio.RATE, rel=0.05)
    (tmp_path / "notes.txt").write_text("not a sound")
    for name in ("notes.txt", "missing.wav"):
        with pytest.raises(audio.AudioError):
            audio.load(tmp_path / name)
