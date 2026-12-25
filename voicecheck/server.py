"""Local web server: the page, the live audio socket, the analysis of recordings and the voices taught."""
import asyncio
import json
import tempfile
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import audio, stream, vad
from .detector import Detector
from .lessons import Learning, Taught

WEB = Path(__file__).parent / "web"
MAX_FILE = 300_000_000    # bytes
MAX_BLOCK = 192_000 * 4   # one second of float32 sound at the highest rate

app = FastAPI(title="Voice check", docs_url=None, redoc_url=None, openapi_url=None)
detector = Detector()
taught = Taught(detector.memory) if detector.memory else None  # None: this model cannot learn a voice
learning: Learning | None = None  # the lesson in progress, or the last one: its name and its voice can still be changed
speech_session = vad.open_session()


def from_this_page(headers) -> bool:
    """Any site open in the browser can reach 127.0.0.1, so requests coming from other pages are refused."""
    origin = headers.get("origin")
    return origin is None or urlsplit(origin).netloc == headers.get("host")


def ours(request: Request) -> None:
    """Who asks is checked before what is asked."""
    if not from_this_page(request.headers):
        raise HTTPException(403)


def message(kind: str, **content) -> str:
    rounded = {key: round(value, 3) if isinstance(value, float) else value for key, value in content.items()}
    return json.dumps({"type": kind, **rounded})


@app.get("/api/about")
def about():
    return {
        "detector": detector.name, "measured": detector.measured,
        "real_above": detector.real_above, "synthetic_below": detector.synthetic_below,
        "maybe": detector.maybe, "early": bool(detector.early), "block": vad.BLOCK / audio.RATE,
        "taught": None if taught is None else taught.voices(),
    }


class Voice(BaseModel):
    """A voice to forget, or to learn when `heard` holds the signatures that came with its readings."""
    name: str = Field(min_length=1, max_length=60)
    machine: bool
    seconds: float = Field(0, ge=0, le=36_000)
    heard: list[str] = Field([], max_length=2_000)


@app.post("/api/taught", dependencies=[Depends(ours)])
def teach(voice: Voice):
    """Learn a voice from windows that were just scored. The answer is the list of the voices taught."""
    return change(lambda: taught.teach(voice.name, voice.machine, voice.heard, voice.seconds))


@app.post("/api/taught/forget", dependencies=[Depends(ours)])
def forget(voice: Voice):
    return change(lambda: taught.forget(voice.name, voice.machine))


def change(step) -> list[dict]:
    if taught is None:
        raise HTTPException(403)
    try:
        step()
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return taught.voices()


def begin(name: str | None) -> Learning | None:
    """A lesson that goes on while a machine speaks, if a name is given."""
    global learning
    if name is None:
        return None
    if taught is None or len(name) > 60:
        raise ValueError("this voice cannot be learnt")
    learning = Learning(taught, name, human=detector.maybe[1] if detector.maybe else 0.0)
    return learning


class Lesson(BaseModel):
    """What changes in the lesson in progress, or in the last one."""
    name: str | None = Field(None, min_length=1, max_length=60)
    voice: int | None = Field(None, ge=0)  # its place among the voices heard
    over: bool = False


@app.post("/api/lesson", dependencies=[Depends(ours)])
def change_lesson(asked: Lesson):
    """The answer is the lesson as it is now, and the list of the voices taught."""
    current = learning
    if current is None:
        raise HTTPException(404)

    def step():
        if asked.over:
            current.end()
        if asked.name is not None or asked.voice is not None:
            current.change(asked.name, asked.voice)

    voices = change(step)
    return {"lesson": stream.progress(current, detector), "taught": voices}


@app.post("/api/recording", dependencies=[Depends(ours)])
async def recording(request: Request, suffix: str = Query("", pattern=r"^(\.[A-Za-z0-9]{1,7})?$"), learn: str | None = Query(None, min_length=1, max_length=60)):
    """The body is the file itself. The answer is one JSON message per line, sent as the analysis advances. With `learn`, the machine that speaks is learnt under this name."""
    with tempfile.TemporaryDirectory(prefix="voicecheck-") as folder:
        path = Path(folder) / f"sound{suffix}"
        size = 0
        with path.open("wb") as copy:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_FILE:
                    raise HTTPException(413, "too-large")
                copy.write(chunk)
        try:
            sound = await asyncio.to_thread(audio.load, path)
        except audio.AudioError:
            raise HTTPException(415, "unreadable") from None
    if len(sound) < audio.RATE:
        raise HTTPException(415, "too-short")
    try:
        lesson = begin(learn)
    except ValueError as error:
        raise HTTPException(422, str(error)) from None
    return StreamingResponse(recording_messages(sound, lesson), media_type="application/x-ndjson")


def recording_messages(sound: np.ndarray, lesson: Learning | None = None) -> Iterator[str]:
    blocks = sound[:len(sound) // vad.BLOCK * vad.BLOCK].reshape(-1, vad.BLOCK)
    yield message("sound", duration=len(sound) / audio.RATE, levels=np.abs(blocks).max(axis=1).round(3).tolist()) + "\n"
    everything = []
    try:
        for speech, readings in stream.read_recording(sound, detector, speech_session, taught, lesson):
            yield message("speech", speech=[round(p, 2) for p in speech]) + "\n"
            for reading in readings:
                yield message("reading", **asdict(reading)) + "\n"
            everything += readings
        if lesson:
            lesson.end(sure=True)  # someone chose this file for it
    finally:
        if lesson:
            lesson.end()  # the reading may have been stopped in the middle
    yield message("summary", **stream.summary(everything, detector)) + "\n"


@app.websocket("/api/live")
async def live(socket: WebSocket):
    """First message: {"rate": 48000}. Then blocks of mono float32 sound. Readings come back as JSON.

    With {"learn": "a name"}, in the first message or between two blocks, the machine that speaks from then on is learnt.
    """
    if not from_this_page(socket.headers):
        await socket.close(1008)
        return
    await socket.accept()
    judge, judging = stream.Judge(detector, taught), None
    try:
        asked = json.loads(await socket.receive_text())
        listener = stream.Listener(detector.samples, int(asked["rate"]), speech_session, early=bool(detector.early))
        judge.learning = begin(asked.get("learn"))
        judging = LiveJudge(socket, judge)
        while (received := await socket.receive())["type"] != "websocket.disconnect":
            if (asked := received.get("text")) is not None:
                if judge.learning:
                    judge.learning.end()
                judge.learning = begin(json.loads(asked)["learn"])
                continue
            block = received["bytes"]
            if len(block) > MAX_BLOCK:
                raise ValueError("block too long")
            speech, windows = listener.push(np.nan_to_num(np.frombuffer(block, dtype=np.float32)))
            if speech:
                await socket.send_text(message("speech", speech=[round(p, 2) for p in speech]))
            for window in windows:
                judging.submit(window)
    except WebSocketDisconnect:
        pass
    except (ValueError, KeyError, TypeError, AttributeError, audio.AudioError):
        await socket.close(1003)
    finally:
        if judging:
            judging.stop()
        if judge.learning:
            judge.learning.end()  # also when the page is closed in the middle of it


class LiveJudge:
    """Scores windows beside the reception. If the computer falls behind, a window that waits gives way to the next one of its kind."""

    def __init__(self, socket: WebSocket, judge: stream.Judge):
        self._socket = socket
        self._judge = judge
        self._waiting = {}  # at most one short window and one whole window
        self._ready = asyncio.Event()
        self._dropped = 0
        self._task = asyncio.create_task(self._run())

    def submit(self, window: stream.Window):
        whole = window.length >= stream.WHOLE
        self._dropped += whole in self._waiting
        self._waiting[whole] = window, time.perf_counter()
        self._ready.set()

    async def _run(self):
        try:
            while True:
                await self._ready.wait()
                window, received = self._waiting.pop(min(self._waiting, key=lambda kind: self._waiting[kind][0].time))
                if not self._waiting:
                    self._ready.clear()
                reading = await asyncio.to_thread(self._judge, window)
                delay = time.perf_counter() - received
                await self._socket.send_text(message("reading", delay=delay, dropped=self._dropped, **asdict(reading)))
        except (WebSocketDisconnect, RuntimeError):
            pass  # the page was closed while a window was being scored

    def stop(self):
        self._task.cancel()


class Page(StaticFiles):
    """The browser asks each time whether a file has changed: after an update, it must not mix old and new ones."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", Page(directory=WEB, html=True), name="web")
