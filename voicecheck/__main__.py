"""python start.py              opens the application
python start.py --download   the same, after fetching the best model, once
python start.py sound.mp3    analyses one or more recordings in the terminal"""
import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from dataclasses import asdict
from pathlib import Path

PORT = 8795
COMMAND = "voicecheck" if Path(sys.argv[0]).stem == "voicecheck" else "python start.py"  # installed, or in the folder of the project
WORDS = {"real": "sounds real", "synthetic": "sounds synthetic", "partly": "partly synthetic",
         "unsure": "not sure", "waiting": "not enough speech"}
PROBABLE = {"real": "probably real", "synthetic": "probably synthetic"}


def main():
    parser = argparse.ArgumentParser(prog=COMMAND, description=__doc__.replace("python start.py", COMMAND), formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="*", help="sound or video files; none: open the application")
    parser.add_argument("--json", action="store_true", help="print every reading as JSON")
    parser.add_argument("--download", action="store_true", help="first fetch the best model, once: 263 MB, or 81 MB with --model xl")
    parser.add_argument("--model", choices=("max", "xl", "large", "compact", "aasist"), help="default: the best one present on this computer")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    options = parser.parse_args()
    try:
        if options.download:
            download(options.model or "max")
        if options.model:
            choose(options.model)
        analyse(options) if options.recordings else serve(options)
    except ModuleNotFoundError as error:
        sys.exit(f"The Python package '{error.name}' is missing. Install everything with:\n"
                 f"    python -m pip install -r requirements.txt")


def download(name):
    from .fetch import FetchError, fetch

    try:
        fetch(name)
    except FetchError as error:
        sys.exit(f"\n{error}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. The same command goes on from here.")


def choose(name):
    from .detector import ready

    if not ready(name):
        sys.exit("This model is not on this computer yet. " + {
            "max": "To fetch it, once: add --download", "xl": "To fetch it, once: add --download",
            "large": "To build it: python tools/build_large.py large --download"}.get(name, f"The file voicecheck/models/{name}.onnx is missing."))
    os.environ["VOICECHECK_MODEL"] = name


def analyse(options):
    from . import audio, stream
    from .detector import Detector
    from .lessons import Taught

    detector = Detector()
    taught = Taught(detector.memory) if detector.memory else None
    failures = 0
    for path in options.recordings:
        try:
            sound = audio.load(path)
        except audio.AudioError as error:
            print(error, file=sys.stderr)
            failures += 1
            continue
        started = time.perf_counter()
        readings = [reading for _, some in stream.read_recording(sound, detector, taught=taught) for reading in some]
        result = stream.summary(readings, detector)
        if options.json:
            print(json.dumps({"file": path, **result, "readings": [{key: value for key, value in asdict(reading).items() if key != "heard"} for reading in readings]}))
            continue
        print(f"\n{path}\n{len(sound) / audio.RATE:.1f} s of sound, analysed in {time.perf_counter() - started:.1f} s")
        for reading in readings:
            score = "     -" if reading.score is None else f"{reading.score:6.2f}"
            sure = "" if reading.confirmed or (reading.verdict == "waiting" and not reading.leans) else ", first signs"
            like = f", like {reading.like}" if reading.like else ""
            print(f"  {reading.time:7.1f} s   window {reading.length:.1f} s   speech {reading.speech:4.0%}   score {score}   {PROBABLE.get(reading.leans, WORDS[reading.verdict])}{sure}{like}")
        average = "" if result["average"] is None else f" (average score {result['average']:.2f} over {result['scored']} windows)"
        print(f"Whole recording: {PROBABLE.get(result['leans'], WORDS[result['verdict']])}{average}")
        if result["passage"] is not None:
            print(f"First synthetic passage: around {result['passage']:.0f} s")
        if result["like"]:
            print(f"It resembles {result['like']}, a voice taught on this computer")
    if failures < len(options.recordings) and not options.json:
        print(f"\n{caution(detector)}")
    if failures:
        sys.exit(1)


def caution(detector) -> str:
    measured = detector.measured
    if not measured["reliable"]:
        return (f"Do not rely on this verdict: {detector.name} was wrong for {measured['eer_percent']} % of the voices "
                f"in our test. Chance is 50 %.")
    if (recent := measured.get("recent_percent")) is not None:
        if recent < 50:
            return (f"{detector.name} misses most recent voices: in our tests, it recognised {recent} % of the synthetic voices of 2025 and 2026.\n"
                    f"Max does much better. To fetch it, once: add --download")
        return (f"A hint, not proof. In our tests, {detector.name} recognised {recent} % of the synthetic voices of 2025 and 2026,\n"
                f"and took {measured['accused_percent']} % of the people for synthetic voices.")
    return (f"A hint, not proof. In our tests, {detector.name} was wrong for {measured['eer_percent']} % of the 4-second windows,\n"
            f"and for {measured['unknown_engine_percent']} % when the synthesiser had been left out of our training.")


def already_open(address) -> str | None:
    """The model of the application that answers there, if it is this one."""
    try:
        with urllib.request.urlopen(f"{address}/api/about", timeout=3) as answer:
            return json.load(answer)["detector"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def serve(options):
    import uvicorn

    from .detector import ready

    address = f"http://127.0.0.1:{options.port}"
    with socket.socket() as probe:
        taken = probe.connect_ex(("127.0.0.1", options.port)) == 0
    if taken and (model := already_open(address)):
        print(f"Voice check is already open, with {model}: {address}", flush=True)
        return None if options.no_browser else webbrowser.open(address)
    if taken:
        sys.exit(f"Another program uses port {options.port}. Choose another one: {COMMAND} --port {options.port + 1}")
    print(f"Voice check: {address}   (Ctrl+C to stop)", flush=True)
    if not ready("max"):
        print("The best model is not on this computer yet. To fetch it, once (263 MB): stop, then add --download", flush=True)
    if not options.no_browser:
        threading.Timer(2.0, webbrowser.open, [address]).start()
    uvicorn.run("voicecheck.server:app", host="127.0.0.1", port=options.port, log_level="warning")


if __name__ == "__main__":
    main()
