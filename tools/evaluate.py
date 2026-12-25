"""Measure the detector on your own voices: one folder of real ones, one folder of synthetic ones.

    python tools/evaluate.py real/ synthetic/
    python tools/evaluate.py real/ synthetic/ --noise 20

Always run it with noise as well. Some detectors only recognise clean studio sound: they look excellent
until a little background noise makes every synthetic voice pass for a real one.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voicecheck import audio, stream, vad  # noqa: E402
from voicecheck.detector import Detector, available  # noqa: E402

SPACING = 5  # keep one window out of five: neighbours overlap and say the same thing


def add_noise(sound: np.ndarray, decibels: float, seed: int) -> np.ndarray:
    noise = np.random.default_rng(seed).standard_normal(len(sound))
    noise *= np.sqrt(np.mean(np.square(sound, dtype=np.float64)) / 10 ** (decibels / 10))
    return (sound + noise).astype(np.float32)


def scores(folder: Path, detector, session, noise: float | None) -> dict[str, list[float]]:
    result = {}
    for number, path in enumerate(sorted(p for p in folder.rglob("*") if p.is_file())):
        try:
            sound = audio.load(path)
        except audio.AudioError as error:
            print(f"skipped: {error}", file=sys.stderr)
            continue
        _, windows = stream.Listener(detector.samples, speech_session=session).push(sound, last=True)
        spoken = [window.audio for window in windows[::SPACING] if window.speech >= stream.MIN_SPEECH_SHARE]
        if noise is not None:
            spoken = [add_noise(clip, noise, seed=number) for clip in spoken]
        if spoken:
            result[str(path.relative_to(folder))] = [detector(clip) for clip in spoken]
    return result


def equal_error_rate(real: np.ndarray, synthetic: np.ndarray) -> float:
    """The error rate at the threshold where real voices are refused as often as synthetic ones are accepted."""
    thresholds = np.concatenate([real, synthetic])
    refused = np.array([(real < t).mean() for t in thresholds])
    accepted = np.array([(synthetic >= t).mean() for t in thresholds])
    best = np.argmin(np.abs(refused - accepted))
    return float((refused[best] + accepted[best]) / 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("real", type=Path)
    parser.add_argument("synthetic", type=Path)
    parser.add_argument("--noise", type=float, metavar="DB", help="add white noise at this signal-to-noise ratio")
    parser.add_argument("--model", choices=available(), help="default: the best one present on this computer")
    parser.add_argument("--files", action="store_true", help="also print the average score of each file")
    options = parser.parse_args()

    detector, session = Detector(options.model), vad.open_session()
    groups = {}
    for name in ("real", "synthetic"):
        files = scores(getattr(options, name), detector, session, options.noise)
        if not files:
            sys.exit(f"No speech was found in {getattr(options, name)}")
        groups[name] = np.concatenate(list(files.values()))
        print(f"{name:10s} {len(files):4d} files  {len(groups[name]):5d} windows  "
              f"median score {np.median(groups[name]):6.2f}  (80 % between {np.percentile(groups[name], 10):.2f} "
              f"and {np.percentile(groups[name], 90):.2f})")
        if options.files:
            for path, values in files.items():
                print(f"    {np.mean(values):7.2f}  {path}")
    real, synthetic = groups["real"], groups["synthetic"]
    noise = "" if options.noise is None else f", with noise at {options.noise:g} dB"
    print(f"\n{detector.name}{noise}")
    print(f"equal error rate            {equal_error_rate(real, synthetic):6.1%}   (50 % is chance)")
    print(f"real voices accused         {(real <= detector.synthetic_below).mean():6.1%}   with the thresholds of the application")
    print(f"synthetic voices let pass   {(synthetic >= detector.real_above).mean():6.1%}")


if __name__ == "__main__":
    main()
