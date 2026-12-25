"""The only part of the application that uses the Internet, tried with a server on this computer."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from voicecheck import __main__ as program
from voicecheck import detector, fetch

FILES = {"max": bytes(range(256)) * 4000, "xl": b"sound" * 150_000}


@pytest.fixture
def page(tmp_path, monkeypatch):
    """The page of the project: it can stop in the middle of a file, or ignore where the last try stopped."""
    class Page(BaseHTTPRequestHandler):
        asked, stops_after, goes_on = [], None, True

        def do_GET(self):
            data = FILES[self.path.rsplit("/", 1)[-1].removesuffix(".onnx")]
            start = int(self.headers.get("Range", "bytes=0-")[6:-1]) if Page.goes_on else 0
            Page.asked.append((self.path, start))
            self.send_response(206 if start else 200)
            self.end_headers()
            self.wfile.write(data[start : Page.stops_after and start + Page.stops_after])

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Page)
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(detector, "BUILT", tmp_path / "models")
    monkeypatch.setattr(fetch, "BUILT", tmp_path / "models")
    monkeypatch.setattr(fetch, "RELEASE", {"address": f"http://127.0.0.1:{server.server_port}/files", "files": {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in FILES.items()}})
    yield Page
    server.shutdown()
    server.server_close()


def test_max_comes_with_the_model_it_adds_its_answer_to(page, tmp_path, capsys):
    fetch.fetch("max")
    assert {file.name: file.read_bytes() for file in (tmp_path / "models").iterdir()} == {f"{name}.onnx": data for name, data in FILES.items()}
    said = capsys.readouterr().out
    assert said.startswith("2 MB to fetch, once, from ") and "max.onnx   100 %" in said and "xl.onnx   100 %" in said
    fetch.fetch("max")  # nothing is missing any more
    assert len(page.asked) == 2 and not capsys.readouterr().out


@pytest.mark.parametrize("goes_on", (True, False))
def test_an_interrupted_download_goes_on_where_it_stopped(page, tmp_path, goes_on):
    page.stops_after, page.goes_on = 300_000, goes_on
    with pytest.raises(fetch.FetchError, match="goes on where it stopped"):
        fetch.fetch("xl")
    assert not (tmp_path / "models" / "xl.onnx").exists()
    page.stops_after = None
    fetch.fetch("xl")
    assert (tmp_path / "models" / "xl.onnx").read_bytes() == FILES["xl"]
    assert [start for _, start in page.asked] == [0, 300_000 if goes_on else 0]


def test_another_file_than_the_expected_one_is_refused(page, tmp_path):
    fetch.RELEASE["files"]["xl"]["sha256"] = "0" * 64
    with pytest.raises(fetch.FetchError, match="It was deleted"):
        fetch.fetch("xl")
    assert not list((tmp_path / "models").iterdir())


def test_the_command_says_what_went_wrong(page, monkeypatch):
    for words, said in ((["--model", "large"], "tools/build_large.py large"), (["--model", "max"], "could not be fetched")):
        monkeypatch.setitem(fetch.RELEASE, "address", "http://127.0.0.1:9")  # nobody answers there
        monkeypatch.setattr("sys.argv", ["start.py", "--download", *words])
        with pytest.raises(SystemExit, match=said):
            program.main()
    monkeypatch.setattr("sys.argv", ["start.py", "--model", "xl"])
    with pytest.raises(SystemExit, match="add --download"):
        program.main()
