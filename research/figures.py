"""Figures of the report, drawn from the result files.

    python research/figures.py        # writes docs/*.png
"""

import json
import sys
from pathlib import Path
from textwrap import fill

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from common import DATA  # noqa: E402

DOCS = Path(__file__).parent.parent / "docs"
OLD = DATA / "round7"  # what the detectors said before the eighth round
INK, SOFT, LINE, PAPER = "#191919", "#666666", "#e3e3e3", "#ffffff"
OURS, OTHER, SECOND = "#257de0", "#a3a3a3", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
    "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.grid": False,
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER, "savefig.dpi": 170, "xtick.major.size": 0, "ytick.major.size": 0,
})
NAMES = {
    "AASIST, original": "AASIST, public weights",
    "public wav2vec 2.0": "wav2vec 2.0, public weights",
    "zero, all engines": "network, trained from zero",
    "before, all engines": "wav2vec 2.0, new decision",
    "compact, all engines": "Compact",
    "large, all engines": "Large",
    "xl, all engines": "XL",
    "max, all engines": "Max",
}
APPLICATION = ("compact, all engines", "large, all engines", "xl, all engines", "max, all engines")  # the others are there for comparison
# the detectors of the first examination, see exam.py
EXAMINED = {
    "aasist": "AASIST, public weights",
    "compact": "Compact",
    "large": "Large",
    "xl": "XL",
    "Wav2Vec2-Small-AntiDeepfake": "Wav2Vec2-Small-AntiDeepfake",
    "MMS-300M-AntiDeepfake": "MMS-300M-AntiDeepfake",
}
# those of the second one, see exam2.py: heard here, then known by the scores that the Arena publishes
HEARD = {"max": "Max", "xl": "XL", "large": "Large", "compact": "Compact", "pellav2": "Pellav2, first ten layers", "codecfake": "Codecfake, co-trained", "aasist": "AASIST, public weights"}
TOLD = {name: name for name in ("Pellav3", "Pellav2", "Forensics-WavLM-Base", "Forensics-WavLM-OCSoftmax", "tropa-voice-mini")} | {"Codecfake-W2V2-AASIST-CoTrain": "Codecfake, co-trained"}
ENGINES = {"neural": "Microsoft neural", "installed": "Windows, older", "piper": "Piper"}  # the copies made here resemble some clips that XL learnt from


def title(axes, text: str, below: str) -> None:
    axes.set_title(text, loc="left", fontsize=12.5, fontweight="semibold", pad=26)
    axes.text(0, 1.0, below, transform=axes.transAxes, ha="left", va="bottom", color=SOFT, fontsize=9.5, position=(0, 1.015))


def bar(axes, place, value, colour, height=0.5, across=0.6):
    """A bar with a rounded end, square at the baseline."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as Outline

    low, high, across, up = place - height / 2, place + height / 2, min(across, value), 0.07
    corners = [(0, low), (value - across, low), (value, low), (value, low + up), (value, high - up), (value, high), (value - across, high), (0, high), (0, low)]
    codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY]
    axes.add_patch(PathPatch(Outline(corners, codes), linewidth=0, facecolor=colour, zorder=2))


def ranking(rows: list, unit: str, name: str, *words: str, reach: int = 62) -> None:
    """One bar for each detector. `rows`: (its name, error, bounds of the interval, whether it was trained here). `reach`: end of the axis, in %."""
    figure, axes = plt.subplots(figsize=(7.6, 0.55 * len(rows) + 1.5))
    for i, (_, mean, low, high, ours) in enumerate(rows):
        bar(axes, -i, 100 * mean, OURS if ours else OTHER, across=0.6 * reach / 62)
        axes.plot([100 * low, 100 * high], [-i, -i], color=INK, linewidth=1.2, zorder=3)
        axes.text(51.2 if reach > 50 and 44.5 < 100 * high < 50 else 100 * high + 1.2 * reach / 62, -i, f"{100 * mean:.1f} %", va="center", fontweight="semibold")
    if reach > 50:
        axes.axvline(50, color=SOFT, linewidth=1.5, dashes=(4, 2.7), zorder=1)
        axes.text(50.8, 0.52, "chance, 50 %", color=SOFT, fontsize=9, va="center")
    axes.set(yticks=[-i for i in range(len(rows))], yticklabels=[row[0] for row in rows], xlim=(0, reach), ylim=(-len(rows) + 0.45, 0.75), xticks=range(0, min(41, reach), 10))
    axes.xaxis.grid(True, color=LINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.set_xlabel(f"equal error rate in %, {unit}")
    title(axes, *words)
    figure.savefig(DOCS / f"{name}.png", bbox_inches="tight")


def comparison(results: dict) -> None:
    rows = [(NAMES[name], results[name]["mean"]["neural"], *results[name]["interval"], name in APPLICATION) for name in NAMES if name in results]
    ranking(rows, "windows of 4 seconds", "comparison", "Synthetic voices never heard in training",
            "27 human readers against 30 Microsoft neural voices, 6 languages, average of 12 conditions. Thin line: 95 % interval")


def first_examination(found: dict) -> None:
    rows = [(text, *found[name]["average"], name in ("compact", "large", "xl")) for name, text in EXAMINED.items()]
    ranking(rows, "whole clips", "first-examination", "Three collections that nothing here has learnt from",
            f"{sum(map(sum, found['clips'].values()))} clips of InTheWild, ODSS and DeepVoice, average of the three errors. Blue: trained here. Line: 95 % interval")


def second_examination(found: dict) -> None:
    clips, ours = sum(map(sum, found["clips"].values())), ("max", "xl", "large", "compact")

    def rows(part: str, names: dict) -> list:
        return sorted(((text, *found[part][name]["average"][:3], name in ours) for name, text in names.items()), key=lambda row: row[1])

    ranking(rows("conditions", HEARD), "windows of 4 seconds", "examination", "Eight collections kept out of the training, as a call or a room would change them",
            f"{clips} clips, average of the collections and of 12 conditions. Blue: trained here. Line: 95 % interval")
    # what a detector says of clean clips when it runs here does not matter if its published answers are known
    ranking(rows("clean", {**{name: text for name, text in HEARD.items() if name in (*ours, "aasist")}, **TOLD}), "clean clips", "clean", "The same clips, clean",
            f"{clips} clips, average of the eight collections. Grey: published detectors. Blue: trained here. Line: 95 % interval")


def conditions(results: dict) -> None:
    names = [name for name in NAMES if name in results]
    where = list(results[names[0]]["by condition"])
    values = np.array([[100 * results[name]["by condition"][c] for name in names] for c in where])
    figure, axes = plt.subplots(figsize=(7.6, 5.2))
    axes.imshow(values, cmap=BLUES, vmin=0, vmax=60, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        axes.text(j, i, f"{v:.0f}", ha="center", va="center", color="#ffffff" if v > 27 else INK)
    for k in range(1, len(names)):
        axes.axvline(k - 0.5, color=PAPER, linewidth=2)
    for k in range(1, len(where)):
        axes.axhline(k - 0.5, color=PAPER, linewidth=2)
    unseen = ("opus", "loudspeaker")
    axes.set(xticks=range(len(names)), xticklabels=[fill(NAMES[name], 12) for name in names], yticks=range(len(where)), yticklabels=[c + (" *" if c in unseen else "") for c in where])
    axes.tick_params(axis="x", colors=INK, labelsize=9)
    axes.spines["bottom"].set_visible(False)
    title(axes, "Where each detector fails", "Equal error rate in %, same voices in every row. 50 is chance.  * never used in training")
    figure.savefig(DOCS / "conditions.png", bbox_inches="tight")


def unknown(results: dict) -> None:
    figure, axes = plt.subplots(figsize=(7.6, 2.6))
    shown = {"large": ("Large", OTHER), "xl": ("XL", SOFT), "max": ("Max", OURS)}
    for i, engine in enumerate(ENGINES):
        values = {name: 100 * results[f"{name}, without {engine}"]["mean"][engine] for name in shown}
        axes.plot([min(values.values()), max(values.values())], [-i, -i], color=LINE, linewidth=2, zorder=1)
        for name, value in values.items():
            axes.plot(value, -i, "o", markersize=9, color=shown[name][1], markeredgecolor=PAPER, markeredgewidth=1.5, zorder=3 if name == "max" else 2)
            axes.text(value, -i + 0.33, f"{value:.0f}", ha="center", va="center", fontweight="semibold" if name == "max" else "normal")
    axes.axvline(50, color=SOFT, linewidth=1.5, dashes=(4, 2.7), zorder=1)
    axes.text(49.2, 0.55, "chance, 50 %", color=SOFT, fontsize=9, ha="right", va="center")
    axes.set(yticks=[-i for i in range(len(ENGINES))], yticklabels=list(ENGINES.values()), xlim=(-1, 55), ylim=(-len(ENGINES) + 0.5, 0.85), xticks=range(0, 41, 10))
    axes.xaxis.grid(True, color=LINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.set_xlabel("equal error rate in %, average of 12 conditions")
    for text, colour in shown.values():
        axes.plot([], [], "o", markersize=8, color=colour, label=text)
    axes.legend(loc="upper left", bbox_to_anchor=(-0.012, -0.26), ncols=3, frameon=False, handletextpad=0.3, columnspacing=1.6)
    title(axes, "An engine left out of the training", "Each engine in turn, then used for the test")
    figure.savefig(DOCS / "unknown.png", bbox_inches="tight")


def steps(table: dict, rows: dict, name: str, text: str, reach: int) -> None:
    """The same questions about what was never met, asked to several detectors. `rows`: {its name in the table of wide.py: what to write}, the last one in blue."""
    questions = {"a collection left out": lambda row: row["never met"], "an engine left out": lambda row: row["known"][1], "a kind of recording left out": lambda row: row["known"][2]}
    figure, sides = plt.subplots(1, 3, figsize=(9.6, 0.42 * len(rows) + 1.2), sharey=True)
    for axes, (question, read) in zip(sides, questions.items()):
        for i, title in enumerate(rows):
            value = 100 * read(table[title])
            bar(axes, -i, value, OURS if i == len(rows) - 1 else OTHER)
            axes.text(value + 0.018 * reach, -i, f"{value:.0f} %", va="center", fontweight="semibold")
        axes.set(yticks=[-i for i in range(len(rows))], yticklabels=list(rows.values()), xlim=(0, reach), ylim=(0.45 - len(rows), 0.6), xticks=range(0, reach, 10))
        axes.xaxis.grid(True, color=LINE, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.set_title(question, loc="left", fontsize=10.5, pad=6)
    low = axes.get_position().y0 - 0.42 / figure.get_figheight()
    figure.text(0.125, low, "equal error rate in %, windows of 4 seconds in random conditions, inside the training voices", color=SOFT, fontsize=9.5, va="top")
    figure.suptitle(text, x=0.125, y=0.89 + 0.5 / figure.get_figheight(), ha="left", fontsize=12.5, fontweight="semibold")
    figure.subplots_adjust(wspace=0.08)
    figure.savefig(DOCS / f"{name}.png", bbox_inches="tight")


def layers(right: dict, shared: dict) -> None:
    figure, axes = plt.subplots(figsize=(7.6, 3.4))
    places = range(len(right))
    for found, colour, text in ((shared, SECOND, "same sentences on both sides"), (right, OURS, "no sentence in common")):
        values = [100 * found[f"layer {k}"]["neural"] for k in places]
        axes.plot(places, values, color=colour, linewidth=2, solid_capstyle="round", label=text, zorder=2 if colour == OURS else 1)
        axes.plot(places, values, "o", color=colour, markersize=8, markeredgecolor=PAPER, markeredgewidth=1.5, zorder=3 if colour == OURS else 2)
        best = int(np.argmin(values))
        axes.text(best, values[best] - 3.4, f"{values[best]:.0f} %", ha="center", fontweight="semibold")
    axes.set(xticks=places, ylim=(0, 40), yticks=range(0, 31, 10), xlabel="layer of wav2vec 2.0 (0 is before the first one)")
    axes.yaxis.grid(True, color=LINE, linewidth=0.8)
    axes.tick_params(axis="y", colors=SOFT)
    axes.set_axisbelow(True)
    axes.legend(loc="upper left", frameon=False, handlelength=1.4)
    title(axes, "The traces of synthesis are in the first layers", "Equal error rate in % on Microsoft voices when the decision only sees one layer, inside the training folds")
    figure.savefig(DOCS / "layers.png", bbox_inches="tight")


def verdicts(clips: dict, name: str) -> None:
    where = ["all", *[c for c in next(iter(clips[name].values())) if c != "all"]]
    figure, sides = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    for axes, group, text in zip(sides, ("readers", "neural"), ("27 human readers", "30 Microsoft neural voices")):
        for i, c in enumerate(where):
            real, fake = 100 * clips[name][group][c]["real"], 100 * clips[name][group][c]["synthetic"]
            start = 0
            for value, colour in ((real, OURS), (100 - real - fake, "#d0d0d0"), (fake, SECOND)):
                if value > 0.05:
                    wide = max(value - 0.6, 0.3)
                    axes.barh(-i - (0.35 if i else 0), wide, left=min(start, 99.4 - wide), height=0.62, color=colour, linewidth=0)
                    if value >= 9:
                        axes.text(start + 1.5, -i - (0.35 if i else 0), f"{value:.0f}", va="center", fontsize=8.5, color="#ffffff" if colour == OURS else INK)
                start += value
        axes.set(xlim=(0, 100), xticks=[], yticks=[-i - (0.35 if i else 0) for i in range(len(where))], yticklabels=["all conditions", *where[1:]])
        axes.spines["bottom"].set_visible(False)
        axes.set_title(text, loc="left", fontsize=11, pad=6)
    for colour, text in ((OURS, "sounds real"), ("#d0d0d0", "not sure"), (SECOND, "sounds synthetic")):
        sides[0].plot([], [], "s", markersize=9, color=colour, label=text)
    figure.legend(*sides[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.11, 0.0), ncols=3, frameon=False, handletextpad=0.3)
    figure.suptitle("What the application answers after about 9 seconds", x=0.125, y=1.03, ha="left", fontsize=12.5, fontweight="semibold")
    figure.text(0.125, 0.955, f"Share of the clips in %, with {name.capitalize()}, voices never heard in training", color=SOFT, fontsize=9.5)
    figure.subplots_adjust(wspace=0.06)
    figure.savefig(DOCS / "verdicts.png", bbox_inches="tight")


def first_seconds(found: dict, name: str) -> None:
    """Right and wrong answers while the voice speaks, with the rules of the seventh round and with those of before."""
    figure, sides = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for axes, group, text in zip(sides, ("every real voice", "every synthetic voice"), ("Human voices", "Synthetic voices")):
        for rules, side, colour, style, word in (("before", "right", OTHER, "-", "right, before"), ("before", "wrong", OTHER, ":", "wrong, before"),
                                                 ("now", "right", OURS, "-", "right, now"), ("now", "wrong", SECOND, "-", "wrong, now")):
            line = found[f"{group}, {rules}"][side]
            axes.plot([float(s) for s in line], [100 * v for v in line.values()], style, color=colour, linewidth=2, label=word, zorder=3 if rules == "now" else 2)
        axes.set(xlim=(0, 7), ylim=(0, 100), xticks=range(8), yticks=range(0, 101, 20), xlabel="seconds since the first word")
        axes.grid(axis="y", color=LINE, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.set_title(f"{text}, {found[f'{group}, now']['count']} recordings", loc="left", fontsize=11, pad=6)
    figure.legend(*sides[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.115, -0.05), ncols=4, frameon=False, handlelength=1.6)
    figure.suptitle("Most answers now come within three seconds, not six", x=0.125, y=1.06, ha="left", fontsize=12.5, fontweight="semibold")
    figure.text(0.125, 0.975, f"Share of the recordings with a right or a wrong answer in %, with {name.capitalize()}, voices never heard in training, 12 conditions", color=SOFT, fontsize=9.5)
    figure.subplots_adjust(wspace=0.08, bottom=0.14)
    figure.savefig(DOCS / "first-seconds.png", bbox_inches="tight")
    plt.close(figure)


def voices_of_today(found: dict, name: str) -> None:
    """The examination of the eighth round: the answer at the end of each clip, with the detector of before and with the one of now."""
    words = {"right": OURS, "probably right": "#a9cdf5", "not sure": "#d9d9d9", "probably wrong": "#fbc7a8", "wrong": SECOND}
    names = {"ElevenLabs": "ElevenLabs", "GPT-4o": "GPT-4o", "Gemini": "Gemini 2.5", "Trelis": "nine engines, one text", "VoiceHub": "open engines", "Videos": "videos by Sora 2", "synthetic": "all of them", "people": "people"}
    rows = [(names[group], group) for group in names if f"{group}, now" in found]
    figure, axes = plt.subplots(figsize=(9.6, 0.62 * len(rows) + 0.5))
    for i, (text, group) in enumerate(rows):
        for j, rules in enumerate(("before", "now")):
            place, start, line = -i - 0.36 * j - (0.2 if group in ("synthetic", "people") else 0) - (0.2 if group == "people" else 0), 0, found[f"{group}, {rules}"]["all"]
            axes.text(-1, place, f"{text}   {rules}" if not j else rules, ha="right", va="center", fontsize=9.5 if not j else 9, color=INK if not j else SOFT)
            for word, colour in words.items():
                value = 100 * line.get(word, 0)
                if value > 0.05:
                    axes.barh(place, max(value - 0.5, 0.3), left=start, height=0.3, color=colour, linewidth=0)
                    if value >= 7:
                        axes.text(start + 1.2, place - 0.01, f"{value:.0f}", va="center", fontsize=8.5, color="#ffffff" if colour == OURS else INK)
                start += value
    axes.set(xlim=(0, 100), xticks=[], yticks=[])
    axes.spines["bottom"].set_visible(False)
    for word, colour in words.items():
        axes.plot([], [], "s", markersize=9, color=colour, label=word)
    figure.legend(*axes.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.115, 0.0), ncols=5, frameon=False, handletextpad=0.3)
    figure.suptitle("Voices of 2025 and 2026, before and after learning from such voices", x=0.125, y=1.0, ha="left", fontsize=12.5, fontweight="semibold")
    figure.text(0.125, 0.925, f"Answers of {name.capitalize()} at the end of clips never heard in training, in %: as they are, in a video, through a loudspeaker, and both", color=SOFT, fontsize=9.5)
    figure.savefig(DOCS / "voices-of-today.png", bbox_inches="tight")
    plt.close(figure)


def lessons(found: dict) -> None:
    """The examination of the ninth round: windows called synthetic before one sentence was taught, and after."""
    groups = {"machines": "the machine that was taught", "missed": "the same, only the machines\nthat Max missed most often", "people": "people"}
    figure, sides = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
    for axes, telephone in zip(sides, ("the same telephone", "another telephone")):
        for i, group in enumerate(groups):
            for j, value in enumerate(found[f"{group}, {telephone.replace('the same', 'same').replace('another', 'other')}"]["synthetic"]):
                place, colour = -i - 0.34 * j, OTHER if not j else SECOND if group == "people" else OURS
                bar(axes, place, 100 * value, colour, height=0.28)
                axes.text(100 * value + 1.5, place, f"{100 * value:.0f} %" + ("  before" if not j else "  after"), va="center", fontsize=9, color=SOFT if not j else INK)
        axes.set(yticks=[-i - 0.17 for i in range(len(groups))], yticklabels=list(groups.values()), xlim=(0, 105), ylim=(-len(groups) + 0.45, 0.35), xticks=range(0, 101, 20))
        axes.xaxis.grid(True, color=LINE, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.set_title(f"through {telephone}", loc="left", fontsize=10.5, pad=6)
    figure.suptitle("What one sentence teaches, and what it costs", x=0.125, y=1.13, ha="left", fontsize=12.5, fontweight="semibold")
    figure.text(0.125, 1.0, f"Windows of 4 seconds that Max calls synthetic, in %: {found['engines']} machines that it never learnt from, eight lessons for each", color=SOFT, fontsize=9.5)
    figure.subplots_adjust(wspace=0.08)
    figure.savefig(DOCS / "lessons.png", bbox_inches="tight")
    plt.close(figure)


def what_moves_the_answer(found: dict) -> None:
    """The examination of the eleventh round: the same people, changed in one way at a time, before this round and now."""
    groups = {
        "": {"as it is": "nothing changed"},
        "Another tone, no other trace": {"higher, on a tape": "higher", "lower, on a tape": "lower", "flat, on a tape": "flat", "twice as lively, on a tape": "twice as lively", "someone else's tone, on a tape": "the tone of a synthetic voice"},
        "Retouched, no machine speaks": {"higher, stretched": "higher, by stretching", "lower, stretched": "lower, by stretching", "higher, in an editor": "higher, in an editor", "lower, in an editor": "lower, in an editor", "higher, in pieces": "higher, in pieces", "lower, in pieces": "lower, in pieces"},
        "Same words, same tone, a machine speaks": {"guessed phase": "guessed phase", "neural vocoder": "neural vocoder", "pulses": "pulses", "sum of tones": "sum of tones"},
    }
    places, texts, place = {}, {}, 0.0
    for heading, versions in groups.items():
        if heading:
            place -= 0.45
            texts[place] = heading
            place -= 0.95
        for version, name in versions.items():
            places[version] = place, name
            place -= 0.8
    figure, sides = plt.subplots(1, 2, figsize=(9.6, 0.27 * len(places) + 1.9), sharey=True)
    for axes, (way, text) in zip(sides, {"as a file": "as files", "through a telephone": "through an imagined telephone"}.items()):
        for version, (y, _) in places.items():
            old, new = (100 * found[way][version]["people"]["synthetic"][when] for when in ("before", "now"))
            axes.plot([old, new], [y, y], color="#cfcfcf", linewidth=2, zorder=1, solid_capstyle="round")
            axes.plot(old, y, "o", markersize=8, color=PAPER, markeredgecolor=OTHER, markeredgewidth=1.8, zorder=2)
            axes.plot(new, y, "o", markersize=9, color=OURS, markeredgecolor=PAPER, markeredgewidth=1.5, zorder=3)
            right = max(old, new)
            axes.text(*((right + 3, y) if right < 88 else (min(old, new) - 3, y)), f"{new:.0f} %", ha="left" if right < 88 else "right", va="center", fontsize=9)
        axes.set(xlim=(-3, 103), ylim=(place + 0.3, 0.6), xticks=range(0, 101, 20), yticks=[y for y, _ in places.values()], yticklabels=[name for _, name in places.values()])
        axes.xaxis.grid(True, color=LINE, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.set_title(text, loc="left", fontsize=10.5, pad=6)
    for y, heading in texts.items():
        sides[0].text(-0.03, y, heading, transform=sides[0].get_yaxis_transform(), ha="right", va="center", fontsize=9.5, fontweight="semibold")
    sides[0].plot([], [], "o", markersize=8, color=PAPER, markeredgecolor=OTHER, markeredgewidth=1.8, label="before this round")
    sides[0].plot([], [], "o", markersize=9, color=OURS, label="now")
    height = figure.get_figheight()
    figure.subplots_adjust(wspace=0.06, top=1 - 0.75 / height, bottom=0.6 / height)
    figure.legend(*sides[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.115, 0), ncols=2, frameon=False, handletextpad=0.3)
    figure.suptitle("The traces of a machine accuse a voice, its tone hardly does", x=0.125, y=1 + 0.02 / height, ha="left", fontsize=12.5, fontweight="semibold")
    count = found["as a file"]["as it is"]["people"]["recordings"]
    figure.text(0.125, 1 - 0.36 / height, f"{count} people that Max never learnt from, each changed in one way at a time: windows of 4 seconds called synthetic, in %", color=SOFT, fontsize=9.5)
    figure.savefig(DOCS / "traces.png", bbox_inches="tight")
    plt.close(figure)


# the two figures of the README have the colours of the application: green for a person, red for a machine
PAGE, PEN, GREY, GREEN, RED = "#e9ede6", "#16211e", "#53625c", "#0a6557", "#ad2d14"


def front(name: str, height: float, heading: str, below: str, left: float, bottom: float):
    """The page, the title and the axes of a figure of the README, 9.6 inches wide. `left`: where the axes begin, `bottom`: what is kept under them, in inches."""
    figure = plt.figure(figsize=(9.6, height), facecolor=PAGE)
    axes = figure.add_axes((left, bottom / height, 0.965 - left, 1 - (bottom + 1.02) / height), facecolor="none")
    axes.set(yticks=[])
    figure.text(0.03, 1 - 0.36 / height, heading, ha="left", va="center", fontsize=15, fontweight="semibold", color=PEN)
    figure.text(0.03, 1 - 0.67 / height, below, ha="left", va="center", fontsize=10, color=GREY)

    def save() -> None:
        figure.savefig(DOCS / f"{name}.png", facecolor=PAGE)
        plt.close(figure)

    return figure, axes, save


def front_voices(found: dict) -> None:
    """What the application says of recent voices, in its own words and colours."""
    said = {"sounds synthetic": RED, "probably synthetic": "#dc9a85", "not sure": "#efe0a0", "probably real": "#7ab4a6", "sounds real": GREEN}
    words = ("right", "probably right", "not sure", "probably wrong", "wrong")
    rows = {"Videos": "Sora 2", "Trelis": "nine engines, one text", "GPT-4o": "GPT-4o", "Gemini": "Gemini 2.5", "VoiceHub": "open engines", "ElevenLabs": "ElevenLabs", "people": "people"}
    clips = {group: found[f"{group}, now"]["as it is"]["count"] for group in ("synthetic", "people")}
    figure, axes, save = front("front-voices", 4.5, "Voices of 2025 and 2026, never heard in training",
                               f"{clips['synthetic']} synthetic clips and {clips['people']} people, as files, in a video, through a loudspeaker, and both. Answers at the end of each clip, in %", 0.2, 0.62)
    for i, (group, text) in enumerate(rows.items()):
        place, start, line = -i - (0.35 if group == "people" else 0), 0.0, found[f"{group}, now"]["all"]
        axes.text(-1.5, place, text, ha="right", va="center", fontsize=11, color=PEN, fontweight="semibold" if group == "people" else "normal")
        for word, colour in zip(words, list(said.values())[:: -1 if group == "people" else 1]):
            value = 100 * line.get(word, 0)
            if value > 0.05:
                axes.barh(place, max(value - 0.35, 0.3), left=start, height=0.66, color=colour, linewidth=0)
                if value >= 4:
                    axes.text(start + value / 2 - 0.2, place - 0.02, f"{value:.0f}", ha="center", va="center", fontsize=10, color="#ffffff" if colour in (RED, GREEN) else PEN)
            start += value
    axes.set(xlim=(0, 100), xticks=[], ylim=(-len(rows) - 0.05, 0.5))
    axes.spines["bottom"].set_visible(False)
    for word, colour in said.items():
        axes.plot([], [], "s", markersize=9, color=colour, label=word)
    figure.legend(*axes.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.19, 0.015), ncols=5, frameon=False, handletextpad=0.2, columnspacing=1.5, fontsize=10, labelcolor=PEN)
    save()


def front_machine(found: dict) -> None:
    """Every change of the examination of the eleventh round, one point each: only a machine takes the points to the right."""
    rows = {
        "as recorded": ("as it is",),
        "higher or lower": ("higher, on a tape", "lower, on a tape", "higher, stretched", "lower, stretched"),
        "flat, livelier, or with the\nmelody of a synthetic voice": ("flat, on a tape", "twice as lively, on a tape", "someone else's tone, on a tape"),
        "retouched in an audio editor": ("higher, in an editor", "lower, in an editor", "editor, up and back"),
        "retouched in pieces, as some\npitch correctors do": ("higher, in pieces", "lower, in pieces", "in pieces, own tone"),
        "made again by a machine": ("guessed phase", "neural vocoder", "pulses", "sum of tones"),
    }
    now = {version: 100 * found["as a file"][version]["people"]["synthetic"]["now"] for versions in rows.values() for version in versions}
    figure, axes, save = front("front-machine", 4.5, "The same person, the same words: what makes the answer change?",
                               f"{found['as a file']['as it is']['people']['recordings']} people that Max never learnt from, changed in one way at a time. Share called synthetic, one point for each way", 0.29, 0.42)
    for i, (text, versions) in enumerate(rows.items()):
        machine, values = i == len(rows) - 1, sorted(now[version] for version in versions)
        axes.plot([values[0], values[-1]], [-i, -i], color=RED if machine else GREY, linewidth=2, alpha=0.45, zorder=2)
        axes.plot(values, [-i] * len(values), "o", markersize=11, color=RED if machine else GREEN, markeredgecolor=PAGE, markeredgewidth=1.5, zorder=3, clip_on=False)
        axes.text(-3.5, -i, text, ha="right", va="center", fontsize=11, color=PEN, fontweight="semibold" if machine else "normal", linespacing=1.15)
        low, high = (f"{value:.1f}".removesuffix(".0") if 99 < value < 100 else f"{value:.0f}" for value in (values[0], values[-1]))
        axes.text(*((values[0] - 3, -i) if machine else (values[-1] + 3, -i)), f"{low} %" if low == high else f"{low} to {high} %", ha="right" if machine else "left", va="center", fontsize=11, color=PEN, fontweight="semibold")
    axes.set(xlim=(-1.5, 101.5), ylim=(-len(rows) + 0.4, 0.6), xticks=range(0, 101, 25), xticklabels=[f"{x} %" for x in range(0, 101, 25)])
    axes.tick_params(axis="x", labelcolor=GREY, labelsize=9.5)
    axes.xaxis.grid(True, color="#cdd8ca", linewidth=0.9)
    axes.set_axisbelow(True)
    axes.spines["bottom"].set_visible(False)
    save()


def read(name: str, folder: Path = OLD) -> dict:
    """The older figures keep the numbers of their round, as the tables of the report that go with them."""
    file = folder / name
    return json.loads((file if file.exists() else DATA / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    results = read("results.json")
    comparison(results)
    conditions(results)
    unknown(results)
    layers(read("layers.json"), read("layers.shared.json"))
    setting = "new 0.4, rebuilt 0, called 0.3, between 4, soft 0.5"  # see wide.py
    steps(read("wide.json"),
          {"large": "Large", "5+6+7, new 0, rebuilt 0, called 0, between 1, soft 0.5": "network of XL, voices of Large", f"5+6+7, {setting}": "XL: ten more collections"},
          "steps", "A larger ear and more voices do not help at the same place", 45)
    steps(read("wide.max.json"),
          {"published decision, 10 layers": "Pellav2, 10 layers, its own decision", "xl": "XL", f"4+5+6, {setting}": "Pellav2, 6 layers, decision made here", "the same, twice, and xl": "Max: the two above together"},
          "second-ear", "The ear of a published detector, with a decision made here", 25)
    first_examination(read("exam.results.json"))
    second_examination(read("exam2.results.json"))
    verdicts(read("clips.results.json"), "max")
    first_seconds(read("live.results.json")["max"]["first"], "max")
    voices_of_today(read("live.results.json", DATA)["max"]["today"], "max")
    lessons(read("lessons.results.json", DATA / "round10")["exam"]["one sentence"])
    what_moves_the_answer(read("twins.results.json", DATA)["exam"])
    front_voices(read("live.results.json", DATA)["max"]["today"])
    front_machine(read("twins.results.json", DATA)["exam"])
    print("\n".join(f"{file.name}: {file.stat().st_size // 1024} KB" for file in sorted(DOCS.glob("*.png"))))
