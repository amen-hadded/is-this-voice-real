import json
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voicecheck import audio, detector, server, stream
from voicecheck.lessons import LATER, MACHINE, PATIENCE, PERSON, SIZE, SURE, Learning, Memory, Taught, pack, unpack

SPEECH = Path(__file__).parent / "data" / "speech.flac"
NUMBERS = 600  # what the ear of these tests hears in a window
random = np.random.default_rng(0)


@pytest.fixture
def memory(tmp_path):
    """An ear whose numbers are the signature itself, among people who all vary as much."""
    axes = np.zeros((NUMBERS, SIZE), np.int8)
    np.fill_diagonal(axes, 1)
    np.savez(tmp_path / "memory.npz", middle=np.full(NUMBERS, 2), spread=np.full(NUMBERS, 0.5), axes=axes, **{"axes step": np.ones(SIZE)}, people=np.zeros(SIZE), vary=np.ones(SIZE), version=7)
    return Memory(tmp_path / "memory.npz")


def voice(place, far):
    """A signature that goes `far` in one direction, among small differences."""
    found = random.normal(0, 0.01, SIZE)
    found[place] = far
    return found.astype(np.float32)


def test_a_signature_is_measured_from_the_average_person(memory):
    heard = np.full(NUMBERS, 3.0)
    heard[0] = 100  # no number may weigh too much
    assert np.allclose(memory.signature(heard), [8, *[2] * (SIZE - 1)])
    signature = voice(3, 5)
    assert np.abs(unpack(pack(signature)) - signature).max() < 0.01
    for bad in ("", "not a signature", pack(signature)[:-8], pack(np.full(SIZE, np.nan)), pack(np.zeros(SIZE)), None, 5):
        assert unpack(bad) is None


def test_a_machine_is_known_again_and_people_are_left_alone(memory):
    taught = Taught(memory, None)
    assert taught.correct(3.0, voice(1, 9), 4.0) == (3.0, None)  # nothing was taught
    taught.teach("Alloy", True, [pack(voice(1, 10)), pack(voice(1, 12))], 4)
    score, like = taught.correct(3.0, voice(1, 9), 4.0)
    assert like == "Alloy" and score == pytest.approx(3 + MACHINE[1] * (9 - MACHINE[0]), abs=0.1)
    assert taught.correct(3.0, voice(1, MACHINE[0] - 0.2), 4.0) == (3.0, None)
    assert taught.correct(3.0, voice(2, 9), 4.0) == (3.0, None)  # far from people, but another way
    assert taught.correct(3.0, voice(1, -9), 4.0) == (3.0, None)
    short, _ = taught.correct(3.0, voice(1, 9), 1.0)  # people differ more in one second of sound
    assert score < short < 3


def test_lessons_with_the_same_name_make_one_voice(memory):
    """Two speakers of the same machine: what they share stays, and what belongs to each of them fades."""
    first, second, other = voice(1, 9) + voice(2, 7), voice(1, 9) + voice(3, 7), voice(1, 9) + voice(4, 7)
    apart, together = Taught(memory, None), Taught(memory, None)
    for i, one in enumerate((first, second)):
        apart.teach(f"Alloy {i}", True, [pack(one)], 4)
        together.teach("Alloy", True, [pack(one)], 4)
    assert together.correct(3.0, other, 4.0)[0] < apart.correct(3.0, other, 4.0)[0] < 3


def test_more_voices_ask_for_more_resemblance(memory):
    taught, heard = Taught(memory, None), voice(1, 9)
    for known in range(4):
        taught.teach(f"machine {known}", True, [pack(voice(1 + known, 10))], 4)
        assert taught.correct(3.0, heard, 4.0)[0] == pytest.approx(3 + MACHINE[1] * (9 - MACHINE[0] - LATER * np.log2(known + 1)), abs=0.1)
    taught.teach("someone", False, [pack(voice(9, 10))], 4)  # people are counted apart
    assert taught.correct(3.0, heard, 4.0)[0] == pytest.approx(3 + MACHINE[1] * (9 - MACHINE[0] - 2 * LATER), abs=0.1)


def test_a_longer_lesson_asks_for_more_resemblance(memory):
    """It knows the machine better, but also the room and the microphone that people share with it."""
    for seconds, more in ((2, 0), (4, 0), (8, 1), (16, 2), (32, 3), (600, 3)):
        taught = Taught(memory, None)
        taught.teach("Alloy", True, [pack(voice(1, 10))], seconds)
        assert taught.correct(3.0, voice(1, 9), 4.0)[0] == pytest.approx(3 + MACHINE[1] * (9 - MACHINE[0] - LATER * more), abs=0.1), seconds
    twice = Taught(memory, None)
    for _ in range(2):
        twice.teach("Alloy", True, [pack(voice(1, 10))], 4)
    assert twice.correct(3.0, voice(1, 9), 4.0)[0] == pytest.approx(3 + MACHINE[1] * (9 - MACHINE[0] - LATER), abs=0.1)  # two lessons last together


def test_a_person_taken_for_a_machine_can_be_taught(memory):
    taught = Taught(memory, None)
    taught.teach("Alloy", True, [pack(voice(1, 10))], 4)
    both = voice(1, 6) + voice(2, 9)  # the same telephone, and someone else
    assert taught.correct(-3.0, both, 4.0)[0] < -3
    taught.teach("Mum", False, [pack(voice(2, 10))], 4)
    score, like = taught.correct(-3.0, both, 4.0)  # what moves the score the most decides
    assert like == "Mum" and score == pytest.approx(-3 + PERSON[1] * (9 - PERSON[0]), abs=0.1)
    assert taught.correct(3.0, voice(1, 9), 4.0)[1] == "Alloy"


def test_lessons_stay_on_this_computer(memory, tmp_path):
    file = tmp_path / "folder" / "taught.json"
    taught = Taught(memory, file)
    assert taught.voices() == [] and not file.exists()
    taught.teach("  Alloy  Voice ", True, [pack(voice(1, 10))], 4.04)
    taught.teach("Alloy Voice", True, [pack(voice(3, 10))], 6)
    taught.teach("Émile, 2", False, [pack(voice(2, 10))], 5)
    again = Taught(memory, file)
    assert again.voices() == [{"name": "Alloy Voice", "machine": True, "seconds": 10.0, "lessons": 2}, {"name": "Émile, 2", "machine": False, "seconds": 5, "lessons": 1}]
    assert again.correct(3.0, voice(1, 9), 4.0)[1] == again.correct(3.0, voice(3, 9), 4.0)[1] == "Alloy Voice"
    again.forget("Alloy Voice", False)
    assert len(again.voices()) == 2
    again.forget("Alloy Voice", True)
    assert [one["name"] for one in Taught(memory, file).voices()] == ["Émile, 2"] and again.correct(3.0, voice(1, 9), 4.0) == (3.0, None)
    assert [one.name for one in file.parent.iterdir()] == ["taught.json"]


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"version": 7, "lessons": [1]}', '{"version": 7, "lessons": [{"name": "x"}]}', '{"version": 6, "lessons": []}'])
def test_a_file_that_cannot_be_used_is_set_aside(content, memory, tmp_path):
    file = tmp_path / "taught.json"
    file.write_text(content, encoding="utf-8")
    taught = Taught(memory, file)
    assert taught.voices() == [] and not file.exists()
    taught.teach("Alloy", True, [pack(voice(1, 10))], 4)
    assert len(Taught(memory, file).voices()) == 1
    assert [one.read_text(encoding="utf-8") for one in tmp_path.glob("taught.2*.json")] == [content]


@pytest.mark.parametrize("name, heard", [("  ", [pack(voice(1, 9))]), ("Alloy", []), ("Alloy", ["nonsense"]), ("Alloy", [pack(voice(1, 9)), ""])])
def test_a_lesson_that_cannot_be_used_is_refused(name, heard, memory, tmp_path):
    taught = Taught(memory, tmp_path / "taught.json")
    with pytest.raises(ValueError):
        taught.teach(name, True, heard, 4)
    assert not taught.voices() and not (tmp_path / "taught.json").exists()


def speak(learning, signature, score, windows, start=0.0):
    """A voice that goes on: one window of four seconds, each second."""
    for i in range(windows):
        learning.hear(signature, score, start + i, start + i + 4)


def test_a_machine_is_learnt_while_it_speaks(memory, tmp_path):
    file, heard = tmp_path / "taught.json", voice(1, 9)
    taught = Taught(memory, file)
    learning, scores = Learning(taught, " Alloy  Voice ", human=-1.0), []
    assert taught.voices() == [] and learning.learnt is None and not learning.counts
    for i in range(6):
        scores.append(taught.correct(-1.5, heard, 4.0)[0])
        speak(learning, heard + voice(2 + i, 6), -1.5, 1, start=i)  # the words change, the machine stays
    assert scores[0] == -1.5 > scores[1] > scores[2] > scores[4]  # already doubtful: it counts from its first window, and better and better
    assert taught.voices() == [{"name": "Alloy Voice", "machine": True, "seconds": 9.0, "lessons": 1}] and not file.exists()
    learning.end()
    speak(learning, voice(9, 9), -5.0, 5)  # too late
    assert taught.voices() == Taught(memory, file).voices() == [{"name": "Alloy Voice", "machine": True, "seconds": 9.0, "lessons": 1}]
    Learning(taught, "Alloy Voice").end()  # nothing was heard: nothing changes
    assert len(taught.voices()) == 1 and taught.voices()[0]["lessons"] == 1


def test_a_voice_that_sounds_human_must_last_before_it_counts(memory):
    """It may be the person who asks something to the machine."""
    taught = Taught(memory, None)
    learning = Learning(taught, "Alloy", human=-1.0)
    for i in range(1, PATIENCE + 2):
        speak(learning, voice(1, 9), 3.0, 1, start=i)
        assert learning.counts == (i >= PATIENCE) == bool(taught.voices())
    for sure in (False, True):  # a short sound is learnt only if it was chosen for this
        taught = Taught(memory, None)
        short = Learning(taught, "Alloy", human=-1.0)
        speak(short, voice(1, 9), 3.0, 2)
        short.end(sure)
        assert short.counts == bool(taught.voices()) == sure
    assert short.over and taught.voices()[0]["seconds"] == 5


def test_the_person_who_talks_to_a_machine_is_not_learnt(memory):
    taught, person, machine = Taught(memory, None), voice(2, 9), voice(1, 9)
    learning = Learning(taught, "Alloy", human=-1.0)
    speak(learning, person, 3.5, PATIENCE)
    assert taught.correct(3.5, person, 4.0)[1] == "Alloy"  # alone for a long time: nothing tells yet that it is not the machine
    speak(learning, machine, 1.0, SURE, start=20)
    assert not learning.counts and taught.correct(3.5, person, 4.0) == (3.5, None)  # another voice sounds less human
    speak(learning, machine, 1.0, PATIENCE - SURE, start=20 + SURE)
    speak(learning, person, 3.5, 4, start=40)
    assert learning.counts and taught.correct(3.5, person, 4.0) == (3.5, None) and taught.correct(1.0, machine, 4.0)[1] == "Alloy"
    assert [(one.windows, one.seconds, one is learning.learnt) for one in learning.voices] == [(PATIENCE + 4, PATIENCE + 10, False), (PATIENCE, PATIENCE + 3, True)] and learning.speaks is learning.voices[0]
    learning.end()
    learning.change(voice=0)  # the page may know better, also afterwards
    assert taught.correct(3.5, person, 4.0)[1] == "Alloy" and taught.correct(1.0, machine, 4.0) == (1.0, None)
    assert [one["seconds"] for one in taught.voices()] == [PATIENCE + 10]
    with pytest.raises(ValueError):
        learning.change(voice=2)


def test_an_odd_window_does_not_take_the_place_of_the_voice_that_is_being_learnt(memory):
    """A noise, or two voices at once, can get any score. Another voice must last to be the machine."""
    taught, machine, other = Taught(memory, None), voice(1, 9), voice(2, 9)
    learning = Learning(taught, "Alloy", human=-1.0)
    speak(learning, machine, 1.0, PATIENCE)
    speak(learning, other, -8.0, SURE - 1, start=12)
    assert learning.learnt is learning.voices[0] and taught.correct(1.0, machine, 4.0)[1] == "Alloy" and taught.correct(-8.0, other, 4.0)[1] is None
    speak(learning, other, -8.0, 1, start=11 + SURE)
    assert learning.learnt is learning.voices[1] and taught.correct(1.0, machine, 4.0)[1] is None and taught.correct(-8.0, other, 4.0)[1] == "Alloy"
    assert taught.voices()[0]["lessons"] == 1


def test_a_lesson_can_be_renamed_and_forgotten(memory, tmp_path):
    file = tmp_path / "taught.json"
    taught = Taught(memory, file)
    taught.teach("Alloy", True, [pack(voice(5, 9))], 4)
    learning = Learning(taught, "AI voice 1")
    speak(learning, voice(1, 9), -3.0, 3)
    learning.change("Grok")
    assert [one["name"] for one in taught.voices()] == ["Alloy", "Grok"]
    taught.forget("Grok", True)
    speak(learning, voice(1, 9), -3.0, 1)  # the lesson starts again, from the next window
    assert not learning.counts and not learning.voices and len(taught.voices()) == 1
    speak(learning, voice(1, 9), -3.0, 1)
    assert [one["seconds"] for one in taught.voices()] == [4, 4]
    learning.end()
    learning.change("Grok, agent")
    assert [one["name"] for one in Taught(memory, file).voices()] == ["Alloy", "Grok, agent"]
    taught.forget("Grok, agent", True)
    learning.change("Grok")  # once forgotten, another name does not bring it back
    assert [one["name"] for one in Taught(memory, file).voices()] == ["Alloy"]
    for bad in ("", "  "):
        with pytest.raises(ValueError):
            learning.change(bad)
        with pytest.raises(ValueError):
            Learning(taught, bad)


class Ear:
    """A detector that finds every voice real, and hears the same thing in all of them."""

    name, measured, samples, real_above, synthetic_below, maybe, early = "Ear", {}, 64600, 1.0, -2.0, (0.0, -1.0), ((1.0, 2.0, -3.0, 1.0, -2.0), (6.0, 1.0, -2.0, 0.0, -1.0))
    signature = voice(1, 10)
    memory = "one"

    def __call__(self, sound):
        return 3.0

    def listen(self, sound):
        return 3.0, self.signature


@pytest.fixture
def client(memory, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "detector", Ear())
    monkeypatch.setattr(server, "taught", Taught(memory, tmp_path / "taught.json"))
    with TestClient(server.app) as client:
        yield client


def analysed(client, **options):
    return [json.loads(line) for line in client.post("/api/recording", content=SPEECH.read_bytes(), params={"suffix": ".flac", **options}).text.splitlines()]


def test_the_page_teaches_a_voice_from_what_was_heard(client):
    assert client.get("/api/about").json()["taught"] == []
    readings, summary = [m for m in analysed(client) if m["type"] == "reading"], analysed(client)[-1]
    assert summary["verdict"] == "real" and summary["like"] is None and all(one["like"] is None for one in readings)
    heard = [one["heard"] for one in readings if one["heard"]]
    assert len(heard) == sum(one["score"] is not None for one in readings) > 5
    lesson = {"name": "Alloy", "machine": True, "seconds": 8, "heard": heard}
    known = [{"name": "Alloy", "machine": True, "seconds": 8, "lessons": 1}]
    assert client.post("/api/taught", json=lesson).json() == known == client.get("/api/about").json()["taught"]
    messages = analysed(client)
    assert messages[-1]["verdict"] == "synthetic" and messages[-1]["like"] == "Alloy"
    assert client.post("/api/taught/forget", json={"name": "Alloy", "machine": True}).json() == []
    assert analysed(client)[-1] == summary


def test_a_live_voice_is_known_as_soon_as_it_is_taught(client):
    sound = audio.load(SPEECH)
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE}))
        said, lesson = [], None
        for start in range(0, len(sound) // 1600 * 1600, 1600):
            socket.send_bytes(sound[start : start + 1600].tobytes())
            while (message := socket.receive_json())["type"] != "speech":
                said.append(message)
            if not lesson and said and said[-1]["heard"]:
                lesson = {"name": "Alloy", "machine": True, "seconds": 4, "heard": [said[-1]["heard"]]}
                assert said[-1]["verdict"] == "real" and client.post("/api/taught", json=lesson).status_code == 200
    assert lesson and said[-1]["verdict"] == "synthetic" and said[-1]["like"] == "Alloy"


def test_a_machine_is_learnt_from_a_recording_as_it_is_read(client, tmp_path):
    readings = [m for m in analysed(client, learn="Alloy") if m["type"] == "reading"]
    lessons = [one["lesson"] for one in readings if one["length"] >= stream.WHOLE and one["heard"]]
    assert [one["counts"] for one in lessons[:PATIENCE + 1]] == [False] * (PATIENCE - 1) + [True] * 2
    assert lessons[0]["name"] == "Alloy" and lessons[0]["voices"] == [{"place": 0, "learnt": True, "speaks": True, "since": 0.0, "seconds": 4.0, "verdict": "real", "leans": None}]
    assert readings[0]["verdict"] == "real" and readings[-1]["verdict"] == "synthetic"  # each window is judged with what was learnt before it
    assert client.get("/api/about").json()["taught"] == [{"name": "Alloy", "machine": True, "seconds": pytest.approx(lessons[-1]["voices"][0]["seconds"], abs=0.1), "lessons": 1}]
    assert (tmp_path / "taught.json").exists() and analysed(client)[-1]["like"] == "Alloy"


def test_the_silence_around_a_voice_is_not_counted_in_its_lesson(client):
    words = audio.load(SPEECH)[: 6 * audio.RATE]
    lesson = server.begin("Alloy")
    for _ in server.recording_messages(np.concatenate([np.zeros(3 * audio.RATE, np.float32), words, np.zeros(3 * audio.RATE, np.float32)]), lesson):
        pass
    assert server.taught.voices()[0]["seconds"] == pytest.approx(6, abs=0.2) and lesson.learnt.times[0][0] == pytest.approx(3, abs=0.1)


def test_a_recording_stopped_in_the_middle_teaches_no_more_than_a_live_sound(client):
    """A voice that sounds human is learnt at once from a file that was read until its end, but not if the reading was stopped."""
    lesson = server.begin("Alloy")
    messages = server.recording_messages(audio.load(SPEECH), lesson)
    while not lesson.voices:
        next(messages)
    messages.close()
    assert lesson.over and not lesson.counts and server.taught.voices() == []


def played(socket, sound, until=lambda said: False):
    """Plays a sound live, until its end or until the page has heard enough. The answers to each piece are awaited."""
    said = []
    for start in range(0, len(sound) // 1600 * 1600, 1600):
        socket.send_bytes(sound[start : start + 1600].tobytes())
        while (message := socket.receive_json())["type"] != "speech":
            said.append(message)
        if until(said):
            break
    return said


def test_a_machine_is_learnt_live(client, tmp_path):
    sound = audio.load(SPEECH)
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE, "learn": "AI voice 1"}))
        said = played(socket, sound)
        assert said[0]["verdict"] == "real" and said[-1]["verdict"] == "synthetic" and said[-1]["lesson"]["counts"]
        answer = client.post("/api/lesson", json={"over": True}).json()
        assert answer["lesson"]["voices"][0]["seconds"] >= said[-1]["lesson"]["voices"][0]["seconds"] and answer["taught"][0]["name"] == "AI voice 1"
        assert json.loads((tmp_path / "taught.json").read_text(encoding="utf-8"))["lessons"][0]["seconds"] == answer["taught"][0]["seconds"]
        after = played(socket, sound)  # the page goes on listening
        assert after[-1]["lesson"] is None and after[-1]["like"] == "AI voice 1" and client.get("/api/about").json()["taught"] == answer["taught"]
    answer = client.post("/api/lesson", json={"name": "Alloy"}).json()
    assert answer["lesson"]["name"] == answer["taught"][0]["name"] == "Alloy" and len(answer["taught"]) == 1
    assert client.post("/api/taught/forget", json={"name": "Alloy", "machine": True}).json() == []
    assert client.post("/api/lesson", json={"name": "Grok"}).json() == {"lesson": {"name": "Grok", "counts": False, "voices": []}, "taught": []}


def test_a_lesson_can_begin_at_any_time_and_is_kept_when_the_page_is_closed(client, tmp_path):
    sound = audio.load(SPEECH)
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE}))
        before = played(socket, sound, until=lambda said: len(said) > 8)
        assert all(one["lesson"] is None for one in before) and before[-1]["verdict"] == "real"
        socket.send_text(json.dumps({"learn": "Alloy"}))
        during = played(socket, sound)
        assert during[-1]["lesson"]["counts"] and not (tmp_path / "taught.json").exists()
    for _ in range(100):  # the page is gone, and the program has still to notice it
        if (tmp_path / "taught.json").exists():
            break
        time.sleep(0.05)
    assert client.get("/api/about").json()["taught"][0]["name"] == "Alloy"


def test_a_lesson_that_cannot_begin_is_refused(client, monkeypatch):
    monkeypatch.setattr(server, "learning", None)
    assert client.post("/api/lesson", json={"over": True}).status_code == 404
    for bad in ("", "x" * 61):
        assert client.post("/api/recording", content=SPEECH.read_bytes(), params={"learn": bad}).status_code == 422
    assert client.post("/api/recording", content=SPEECH.read_bytes(), params={"learn": "  "}).status_code == 422
    for bad in ("", "  ", "x" * 61, 5):
        with client.websocket_connect("/api/live") as socket:
            socket.send_text(json.dumps({"rate": audio.RATE, "learn": bad}))
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_text()
        assert closed.value.code == 1003
    assert analysed(client, learn="Alloy")[-1]["type"] == "summary"
    for bad in ({"voice": 5}, {"voice": -1}, {"name": ""}, {"name": "x" * 61}):
        assert client.post("/api/lesson", json=bad).status_code == 422, bad
    assert client.post("/api/lesson", json={"over": True}, headers={"origin": "https://example.org"}).status_code == 403


def test_what_the_page_sends_is_checked(client):
    lesson = {"name": "Alloy", "machine": True, "seconds": 4, "heard": [pack(voice(1, 10))]}
    for bad in ({"name": ""}, {"name": "x" * 61}, {"name": "   "}, {"machine": "perhaps"}, {"seconds": -1}, {"heard": []}, {"heard": ["nonsense"]}, {"heard": "nonsense"}):
        assert client.post("/api/taught", json=lesson | bad).status_code == 422, bad
    for path in ("/api/taught", "/api/taught/forget"):
        assert client.post(path, json=lesson, headers={"origin": "https://example.org"}).status_code == 403
        assert client.post(path, content=json.dumps(lesson), headers={"origin": "null"}).status_code == 403
        assert client.post(path, json={}, headers={"origin": "https://example.org"}).status_code == 403  # who asks comes before what is asked
    assert client.get("/api/about").json()["taught"] == []


def test_a_model_without_a_memory_learns_nothing(client, monkeypatch):
    monkeypatch.setattr(server, "taught", None)
    monkeypatch.setattr(Ear, "memory", None)
    assert client.get("/api/about").json()["taught"] is None
    assert client.post("/api/taught", json={"name": "Alloy", "machine": True, "heard": [pack(voice(1, 10))]}).status_code == 403
    assert analysed(client)[-1]["verdict"] == "real" and all(one.get("heard") is None for one in analysed(client))
    assert client.post("/api/recording", content=SPEECH.read_bytes(), params={"learn": "Alloy"}).status_code == 422
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE, "learn": "Alloy"}))
        with pytest.raises(WebSocketDisconnect):
            socket.receive_text()


@pytest.mark.skipif(not detector.find("max") or not detector.ready("max"), reason="Max is not on this computer")
def test_max_knows_a_voice_again():
    """The reader of the tests is taught as a machine from the first four seconds: what follows is known, and loses many points."""
    ear = detector.Detector("max")
    if ear.memory is None:
        pytest.skip("this file of Max was built before the lessons")
    sound, taught = audio.load(SPEECH)[: 13 * audio.RATE], Taught(ear.memory, None)
    before = [reading for _, some in stream.read_recording(sound, ear, taught=taught) for reading in some if reading.score is not None]
    assert [round(one.score, 3) for one in before] == [round(reading.score, 3) for _, some in stream.read_recording(sound, ear) for reading in some if reading.score is not None]
    first = next(one for one in before if one.length >= stream.WHOLE)
    taught.teach("this reader", True, [first.heard], 4)
    after = [reading for _, some in stream.read_recording(sound, ear, taught=taught) for reading in some if reading.score is not None]
    later = [(one.score, two.score, two.like) for one, two in zip(before, after) if one.length >= stream.WHOLE and one.time - one.length >= first.time - 0.1]
    assert later and all(two < one - 4 and like == "this reader" for one, two, like in later)
    # the same, learnt while this person speaks: nothing changes until the lesson counts, then the answers do
    learning = Learning(taught := Taught(ear.memory, None), "this reader", human=ear.maybe[1])
    during = [reading for _, some in stream.read_recording(sound, ear, taught=taught, learning=learning) for reading in some if reading.score is not None]
    counts = next(i for i, one in enumerate(during) if one.lesson["counts"])
    assert [one.score for one in during[: counts + 1]] == [one.score for one in before[: counts + 1]] and len(learning.voices) == 1
    assert all(two.score < one.score - 4 for one, two in zip(before[counts + 1 :], during[counts + 1 :], strict=True) if one.length >= stream.WHOLE)
