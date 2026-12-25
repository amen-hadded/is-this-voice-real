<p align="right">English | <a href="README.fr.md">Français</a></p>

# Is this voice real?

**Someone calls with a voice you know. A video makes someone say something surprising. Voice check listens, and tells you while the voice is still speaking whether it is a person or an AI.**

It runs on your own computer, sends your sound nowhere, and can learn a new AI voice on the spot.

[![Tests](https://github.com/amen-hadded/is-this-voice-real/actions/workflows/tests.yml/badge.svg)](https://github.com/amen-hadded/is-this-voice-real/actions/workflows/tests.yml)
[![Python 3.10 or later](https://img.shields.io/badge/python-3.10%2B-0a6557)](https://www.python.org/)
[![Windows, Linux, macOS](https://img.shields.io/badge/runs_on-Windows%2C_Linux%2C_macOS-0a6557)](#try-it)
[![Code under the MIT licence](https://img.shields.io/badge/code-MIT-0a6557)](#licence)

![The application in real time. A person reads: "Probably real", then "Sounds real". GPT-4o speaks: "Probably synthetic", then "Sounds synthetic"](docs/demo.webp)

<sub>The application itself, in real time. It hears a video through a (simulated) loudspeaker and a microphone: first a person, then GPT-4o. It never learnt from either voice.</sub>

| | |
|---:|:---|
| **94 %** | of recent AI voices recognised: 86 % clearly, the others as "probably synthetic". ElevenLabs, GPT-4o, Gemini 2.5, Sora 2 and 15 other engines, in 64 clips that it never learnt from |
| **1.5&nbsp;s** | of speech before its first answer, half of the time |
| **4 %** | of the people taken for a machine: one person out of 24 |
| **15 s** | of a new AI voice are enough to teach it |
| **0&nbsp;bytes** | of your sound leaves your computer |

## Try it

You need [Python](https://www.python.org/downloads/) 3.10 or later.

```bash
git clone https://github.com/amen-hadded/is-this-voice-real
cd is-this-voice-real
pip install -r requirements.txt
python start.py --download
```

The page opens in your browser. Press **Computer sound** for a call or a video, **Microphone** for a voice in the room, **Recording** for a file.

`--download` fetches the two best models, 263 MB, once. After that, no Internet is needed. On a slower computer, `python start.py --download --model xl` only fetches 81 MB and answers in half the time.

A file can also be checked in the terminal, with `python start.py interview.mp3`. And with [uv](https://docs.astral.sh/uv/), one line is enough, without cloning anything:

```bash
uvx --from git+https://github.com/amen-hadded/is-this-voice-real voicecheck --download
```

[The guide](docs/GUIDE.md) tells the rest: which model to choose, how to check a video, how to read the answers.

## Is it good enough for the voices of today?

![Answers about recent voices, engine by engine](docs/front-voices.png)

ElevenLabs is the hardest. The clips are few, and were heard again after each change of the model: take these numbers as an order of magnitude.

Here is Max, the best model of the project, next to published detectors, on 208 clips from eight public collections of deepfakes in Arabic, Chinese, English, Japanese, Russian, Spanish and other languages. Nothing was learnt from them here. Equal error rate, lower is better:

| | Clean clips | With noise, echo, a telephone, a loudspeaker... | The same, with one threshold for everything |
|---|:---:|:---:|:---:|
| **Max, the best model of this project** | 2.1 % | **6.4 %** | **8.0 %** |
| [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2), first ten layers | **0.8 %** | **6.4 %** | 11.9 % |
| XL, the lighter model of this project | 5.8 % | 12.0 % | 15.7 % |
| [Codecfake](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Codecfake-W2V2-AASIST-CoTrain), co-trained | 5.0 % | 13.7 % | 22.9 % |
| [AASIST](https://github.com/clovaai/aasist), a common baseline | 36.9 % | 41.0 % | 42.7 % |

The last column is the closest to real use: an application does not know where a voice comes from. On clean clips, the five best detectors of a [public leaderboard](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena) do better than Max, with 0 to 1 % of errors. Only their published scores were used, so they were not tried in noise.

## Does it hear the machine, or only the tone?

A detector can be right for the wrong reason. If the AI voices of its training sound flat, it may only have learnt that flat means fake. So 220 people were changed in one way at a time, and Max was asked again:

![Share of people called synthetic: 1 to 4 % when their tone changes, 80 to 99.5 % when a machine makes their voice again](docs/front-machine.png)

Another pitch or another melody, even the melody of an AI voice, and at most 4 % of these people are accused. Let a machine make the same voice again, with the same words and the same tone, and 80 to 99.5 % are. And in 275 pairs of a real clip and a deepfake of the same person, the real one always has the higher score.

You can ask the same question about your own voice, with [ffmpeg](https://ffmpeg.org/) and `pip install scipy`:

```bash
python research/twins.py try my-voice.wav
```

## Teach it a voice

No detector knows every AI voice, and a company can change its own overnight. When Voice check misses one, press **Listen and learn** and let the machine talk for about fifteen seconds.

![A lesson in progress. The voice of the person is set aside, the agent of Grok is learnt and called synthetic](docs/lesson.png)

<sub>A conversation between a person and the agent of Grok. The person is set aside, the machine is learnt, and the page shows what the answer would be without the lesson.</sub>

There is no training to wait for: the lesson works while the voice is speaking, and is kept for the next time as a short signature, never as sound. If you talk to the machine, your own voice is told apart.

- In 59 imagined conversations with machines it had never met, they were recognised 95 % of the time when they spoke again, instead of 81 %.
- For the machines that it misses most often, one sentence takes it from 23 to 61 %.

## How it works

![From the sound to the answer: speech is found, the last seconds go through the first layers of two speech networks, and small decisions trained here give the answer](docs/how.png)

1. Your browser hands the raw sound to a small program on your computer. [Silero VAD](https://github.com/snakers4/silero-vad) finds the speech in it.
2. When a voice begins, everything it has said is judged every half second. After four seconds, the last four are judged every second, and the answer comes from the average of the last six.
3. Two published speech networks listen: the first layers of [XLS-R](https://huggingface.co/facebook/wav2vec2-xls-r-300m) and of [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2). The traces of a machine are in the first layers, so the others are left out. This is why it can run on a laptop.
4. What was trained here decides, from sound that went through noise, rooms, telephones, videos and loudspeakers. When the signs are weak, the page says "probably" or "not sure".

One answer takes a third of a second on the processor of a laptop. No graphics card is needed.

## What it cannot do

**An answer is a hint, not proof. Do not use it against someone.**

- It accuses people too, about one in 24 in our tests. The same people tend to meet the same mistakes: try your own voice first.
- A telephone line hides a part of the traces. In one test, 63 % of the AI voices were recognised through it.
- It hears every machine, also those that only retouch. After a change of pitch in an editor, or with some pitch correctors, 9 to 29 % of real people were called synthetic.
- Some voices are harder than others: 79 % of the ElevenLabs clips are recognised, and 62 % of a call with the agent of Grok.
- The tests are small. Singing, children and strong accents were not tested, and most conditions were simulated.
- Without `--download`, the application runs with Compact, a model of 5.7 MB which is only there to try it: it recognises 23 % of the recent voices.

## For researchers

Everything was trained on one laptop, with 562 MB of downloads for the whole project. Every number of this page comes from a script of this repository, and the rules of each examination were written before it was run. The full story is in [the report](docs/REPORT.md) and in [the protocol](research/PROTOCOL.md). Some of what it says:

- **Public detectors had learnt clean sound.** One of them, based on wav2vec 2.0, goes from 11 % of errors on clean clips to 43 % with a light noise, and 56 % with echo, where a coin gives 50.
- **A loudspeaker hides recent voices from a detector that never heard one.** Before it learnt from such voices, Max recognised 77 % of the recent clips as they are, and 27 % after a video and a loudspeaker. Now it is 92 and 80 %.
- **Fakes made at home do not prepare for real synthesisers.** Trained only on recordings taken apart and built again, a detector recognises them, and does no better than chance on Microsoft voices.
- **What was missing was many synthesisers, not much sound.** 320 short clips made by some 140 systems did more than a larger speech network.
- **Four mistakes of ours were caught on the way.** Two of them made the results look better than they were. [Section 6](docs/REPORT.md#6-four-mistakes-caught-on-the-way) tells what they hid.

## Help it get better

The most useful thing you can bring is a voice that fools it. [Tell us which one](https://github.com/amen-hadded/is-this-voice-real/issues/new/choose): the engine, how it was heard, and what the page said. [CONTRIBUTING.md](CONTRIBUTING.md) says how to run the tests and how to change the model.

If you find it useful, a star helps other people to find it.

## Licence

The code is under the [MIT licence](LICENSE). The decisions of the two best models, XL and Max, are for **non-commercial use** ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)), because two of the collections of voices that taught them ask for it. The details, file by file, are in [licenses](licenses/README.md).

To cite this work, use the "Cite this repository" button or [CITATION.cff](CITATION.cff).

It stands on the work of others: [AASIST](https://arxiv.org/abs/2110.01200), [Silero VAD](https://github.com/snakers4/silero-vad), [Whisper](https://arxiv.org/abs/2212.04356), [wav2vec 2.0](https://arxiv.org/abs/2006.11477), [XLS-R](https://arxiv.org/abs/2111.09296), [w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0) and [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2). The full credits, with the collections of voices, are in [the report](docs/REPORT.md).
