import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voicecheck import audio, server

SPEECH = Path(__file__).parent / "data" / "speech.flac"


@pytest.fixture
def client():
    with TestClient(server.app) as client:
        yield client


def post(client, content, **options):
    return client.post("/api/recording", content=content, **options)


def played(client, expected):
    """The answers when the same recording is played live. Each window gets its sound, then its answer is awaited."""
    sound, sent, got = audio.load(SPEECH), 0, []
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE}))
        for reading in expected:
            end = round(reading["time"] * audio.RATE)
            socket.send_bytes(sound[sent:end].tobytes())
            sent = end
            assert socket.receive_json()["type"] == "speech"
            got.append(socket.receive_json())
    return got


def test_live_and_recording_agree(client):
    answer = post(client, SPEECH.read_bytes(), params={"suffix": ".flac"})
    messages = [json.loads(line) for line in answer.text.splitlines()]
    expected = [m for m in messages if m["type"] == "reading"]
    assert messages[0]["type"] == "sound" and messages[-1]["type"] == "summary" and len(expected) > 5
    for one, other in zip(played(client, expected), expected, strict=True):
        assert {key: one[key] for key in other} == other
        assert one["dropped"] == 0 and one["delay"] >= 0


def test_a_voice_is_answered_from_its_first_second(client, monkeypatch):
    class Sure:
        name, measured = "sure", {}
        samples, real_above, synthetic_below, early = 64600, 2.0, -2.0, ((1.0, 4.0, -4.0, 1.5, 0.0), (6.0, 2.0, -2.0, 1.0, 0.5))
        maybe = (1.0, 0.5)

        def __call__(self, sound):
            return 4.5

    monkeypatch.setattr(server, "detector", Sure())
    about = client.get("/api/about").json()
    assert about["early"] is True and about["maybe"] == [1.0, 0.5]
    messages = [json.loads(line) for line in post(client, SPEECH.read_bytes()).text.splitlines()]
    expected = [m for m in messages if m["type"] == "reading"]
    assert expected[0]["time"] < 2 and expected[0]["length"] == pytest.approx(1.09, abs=0.01) and expected[0]["verdict"] == "real"
    assert [one["verdict"] for one in played(client, expected)] == [one["verdict"] for one in expected]


def test_a_short_window_and_a_whole_one_can_wait_together(client, monkeypatch):
    class Heard:
        samples, real_above, synthetic_below, early = 64600, 2.0, -2.0, ((1.0, 4.0, -4.0), (6.0, 2.0, -2.0))
        maybe = None

        def __call__(self, sound):
            return len(sound) / audio.RATE

    monkeypatch.setattr(server, "detector", Heard())
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE}))
        socket.send_bytes(audio.load(SPEECH)[: 4 * audio.RATE + 1600].tobytes())  # all at once: six short windows, then a whole one
        assert socket.receive_json()["type"] == "speech"
        readings = [socket.receive_json() for _ in range(2)]
    assert [round(one["score"], 1) for one in readings] == [3.6, 4.0] and readings[-1]["dropped"] == 5


def test_a_slow_computer_skips_windows_instead_of_falling_behind(client, monkeypatch):
    class Slow:
        samples, real_above, synthetic_below, early, maybe = 64600, 2.0, -2.0, (), None

        def __call__(self, sound):
            time.sleep(0.4)
            return 5.0

    monkeypatch.setattr(server, "detector", Slow())
    sound = audio.load(SPEECH)
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(json.dumps({"rate": audio.RATE}))
        for start in range(0, len(sound), 8000):
            socket.send_bytes(sound[start:start + 8000].tobytes())
        latest = 0
        while latest < 15:
            message = socket.receive_json()
            if message["type"] == "reading":
                latest = message["time"]
    assert message["dropped"] > 0
    assert message["delay"] < 1.0


@pytest.mark.parametrize("first", ["", "nonsense", "{}", '{"rate": "fast"}', '{"rate": 3}', "[]"])
def test_bad_first_message_closes_the_socket(client, first):
    with client.websocket_connect("/api/live") as socket:
        socket.send_text(first)
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_text()
    assert closed.value.code == 1003


def test_other_sites_are_refused(client):
    elsewhere = {"origin": "https://example.com"}
    assert post(client, b"", headers=elsewhere).status_code == 403
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/api/live", headers=elsewhere):
        pass
    assert post(client, SPEECH.read_bytes(), headers={"origin": "http://testserver"}).status_code == 200


def test_files_that_cannot_be_analysed(client, tmp_path):
    assert post(client, b"not a sound").json() == {"detail": "unreadable"}
    import soundfile as sf
    sf.write(tmp_path / "short.wav", audio.load(SPEECH)[:8000], audio.RATE)
    assert post(client, (tmp_path / "short.wav").read_bytes()).json() == {"detail": "too-short"}
    assert post(client, b"", params={"suffix": "/../x"}).status_code == 422


def test_page(client):
    assert "<title>Voice check</title>" in client.get("/").text
    about = client.get("/api/about").json()
    assert about["detector"] == "Compact" and about["measured"]["reliable"] is True
    assert about["synthetic_below"] < about["real_above"]
    # after an update, the browser must not keep old files
    script = client.get("/app.js")
    assert script.headers["cache-control"] == "no-cache"
    assert client.get("/app.js", headers={"If-None-Match": script.headers["etag"]}).status_code == 304


@pytest.mark.parametrize("page, opened", [(b'{"detector": "Max"}', True), (b"<html>something else</html>", False)])
def test_starting_twice_opens_the_page_that_is_already_there(page, opened, monkeypatch, capsys):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from voicecheck import __main__ as program

    class Page(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *_):
            pass

    visited = []
    monkeypatch.setattr(program.webbrowser, "open", visited.append)
    other = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    Thread(target=other.serve_forever, daemon=True).start()
    monkeypatch.setattr("sys.argv", ["start.py", "--port", str(other.server_port)])
    try:
        if opened:
            program.main()
            assert visited == [f"http://127.0.0.1:{other.server_port}"] and "already open, with Max" in capsys.readouterr().out
        else:
            with pytest.raises(SystemExit, match="Another program uses port"):
                program.main()
            assert not visited
    finally:
        other.shutdown()
        other.server_close()
