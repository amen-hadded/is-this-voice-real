# Guide

How to use Voice check, how it decides, and what was measured. The short version is in [the README](../README.md), the whole study in [the report](REPORT.md).

- [Run it](#run-it)
- [Listen](#listen) and [read the answers](#read-the-answers)
- [Teach it a voice](#teach-it-a-voice)
- [Four models](#four-models)
- [How it decides](#how-it-decides)
- [What was measured](#what-was-measured)
- [What the study found](#what-the-study-found)
- [Limits](#limits)
- [Try it on your own voices](#try-it-on-your-own-voices)
- [Change the model](#change-the-model)
- [Where things are](#where-things-are)
- [Credits](#credits)

## Run it

Python 3.10 or later.

```bash
pip install -r requirements.txt
python start.py --download             # fetches the best models once, 263 MB, then opens the application
python start.py                        # opens it, with the best model present on this computer
python start.py interview.mp3          # analyses a recording in the terminal
python start.py interview.mp3 --json   # the same, with every reading as JSON
```

| Option | |
|---|---|
| `--download` | fetches Max and XL from [the releases](https://github.com/amen-hadded/is-this-voice-real/releases), checks them, and goes on where it stopped if the connection is lost |
| `--model xl` | forces a model: `max`, `xl`, `large`, `compact` or `aasist`, the public detector the project started with |
| `--port 8800` | another address than `http://127.0.0.1:8795` |
| `--no-browser` | does not open the page |

The application only answers to this computer. The models and the voices that you teach are kept in the folder `voicecheck-data` of your user folder. To put it somewhere else, set the variable `VOICECHECK_DATA`.

Formats such as MP4 or M4A also need [ffmpeg](https://ffmpeg.org/).

## Listen

- **Computer sound**, for a call or a video. It needs Chrome or Edge. Choose a tab or the entire screen, and turn on the option to share its audio. This is the best way to check a video: the sound does not go through a loudspeaker and a microphone.
- **Microphone**, for a voice in the room or a telephone held near the computer.
- **Recording**, for a file. A recording gives the same readings whether it is analysed at once or played live.

"Save the sound" keeps what the detector heard on your computer, as a WAV file, to be tried again later. "Save the readings" gives a table with every window and its score.

## Read the answers

| The page says | It means |
|---|---|
| **Sounds real**, **Sounds synthetic** | the signs are clear |
| Probably real, Probably synthetic | the signs lean to one side. On the recent voices of the tests, such an answer of Max is right 71 % of the time |
| Not sure | the signs are too weak. Let the voice go on |
| Partly synthetic | in a recording, a passage sounds synthetic and the rest does not. The page gives its time |

Before about six seconds of speech, the page adds "first signs": the answer rests on a short sound, and the next seconds will confirm it or not. Wait for a steady answer.

**An answer is a hint, not proof. Do not use it against someone.** Before you trust it, try your own voice, in the same place and with the same microphone.

## Teach it a voice

No detector knows every machine, and a company can change its voice overnight. With Max, there are two ways to teach one.

![A lesson in progress. The voice of the person is set aside, and the agent of Grok is called synthetic](lesson.png)

### While it speaks

1. Press "Listen and learn", give the voice a name, and say where it speaks: in front of the microphone, on this computer, or in a recording such as a voice message.
2. Let it talk for about fifteen seconds. It is learnt second by second, and the page shows the answer with the lesson and without it.
3. End the lesson. The application knows this voice from then on. There is no training, and nothing leaves your computer.

To make a machine speak, one speaks to it, so the microphone hears two voices. The application tells them apart and only learns the one that sounds the most like a machine. The other one is set aside, and one click takes it instead if this was wrong. This was tried on 59 imagined conversations, a person and a machine in front of the same microphone, with voices that Max never learnt from. The machine was the voice learnt in all of them. Answers that say "sounds synthetic", in %:

| | Without the lesson | With it |
|---|---|---|
| the machine speaks for the first time, and is being learnt | 65 | 69 |
| the machine speaks again | 81 | **95** |
| the person, before the machine has spoken | 1 | 1 |
| the person, afterwards | 7 | 9 |

These are not the numbers of a first look. Four aims were written before: two were reached and two were half missed. Four rules were then changed, on other conversations, and these ones were heard again. The first look is in [the report](REPORT.md).

### Afterwards

When an answer was wrong, open "Wrong answer? Teach it this voice", and say whether the voice that just spoke is a machine or a person. What one sentence of a machine brings was measured on the 208 clips described below, played by imagined telephones:

| Called synthetic, in % of the other sentences | Before the lesson | After |
|---|---|---|
| the same machine, through the same telephone | 59 | **81** |
| only the machines that Max misses most of the time | 23 | **61** |
| the same machine, through another telephone | 58 | 67 |
| people, through the same telephone | 1 | **6** |
| people, through another telephone | 1 | 2 |

The other sentences may be said by another voice of the same machine. The lesson has a price, the fourth line. If a person is then taken for a machine, teach it this person.

## Four models

| | Compact | Large | XL | Max |
|---|---|---|---|---|
| To fetch, once | nothing, it is in the repository: 5.7 MB | 378 MB, to build a file of 35 MB | 81 MB | 182 MB more |
| Listens with | the first layer of Whisper | the same, and three layers of wav2vec 2.0 | seven layers of XLS-R | the same, and six layers of Pellav2 |
| Error on eight collections kept out of the training, clean clips | 29.4 % | 25.6 % | 5.8 % | **2.1 %** |
| The same clips in 12 conditions, average | 32.8 % | 31.3 % | 12.0 % | **6.4 %** |
| First clear answer in 12 conditions, half of the time | after 2.0 s | after 1.6 s | after 2.5 s | after 1.6 s |
| Recent synthetic voices recognised, probably or not | 23 % | 26 % | 91 % | **94 %** |
| People recognised there, probably or not | 62 % | 64 % | 80 % | **83 %** |
| It can learn a voice | no | no | no | **yes** |
| Error on Microsoft voices, none of them in training | 31 % | 28 % | 13 % | 7 % |
| Error on new Microsoft voices, others in training | 4.9 % | 3.3 % | 6.6 % | 2.3 % |
| Error on new Piper voices, others in training | 12.2 % | 11.6 % | 18.0 % | 10.1 % |
| Time for one answer, Ryzen 7 7745HX, 4 threads | 8 ms | 108 ms | 178 ms | 330 ms |

The decisions of all four were trained here. The application takes the best one that it finds. **Max is the one to use.** On a slower computer, XL answers in half the time. Compact is enough to see how the application works, but it misses most recent voices.

The files that `--download` fetches are built and checked by [a workflow of this repository](../.github/workflows/models.yml). You can also build them on your computer, from the same public networks:

```bash
pip install torch transformers onnx requests
python tools/build_large.py max --download   # the beginning of XLS-R, 76 MB, and of Pellav2, 147 MB
```

With the versions that the workflow names, these are the same files to the last bit, on Windows and on Linux.

## How it decides

![From the sound to the answer](how.png)

1. The browser sends raw sound, with its own noise and echo cleaning turned off: a cleaned voice is harder to judge.
2. [Silero VAD](https://github.com/snakers4/silero-vad) finds the speech. Windows that are mostly silence or noise are not scored.
3. About once per second, the detector scores the last 4 seconds. The answer comes from the average of the last 6.
4. A voice that has just begun does not wait for that. From its first second, everything it has said is scored every half second, and clear signs give an answer at once. The page adds that the next seconds will confirm it or not.
5. With XL and Max, when the signs lean to one side without being clear, the page says "probably real" or "probably synthetic", with a thinner line. On the recent voices above, such an answer of Max is right 71 % of the time. In between, it says "not sure".
6. After a pause of one second, the next words are scored alone in the same way, because someone else may be speaking. With Max, if they do not sound like the voice before, the old answer goes away at once.
7. A recording that is real except for one passage is reported as partly synthetic, with the time. If its words are too far apart to fill windows of 4 seconds, the short ones decide.
8. A lesson keeps 512 numbers drawn from what the own ear of Max hears, never the sound, in the file `taught.json` of the folder `voicecheck-data`. They give a direction, from the average person towards this voice. A window that goes further that way than people usually do loses points, or gains some if the lesson is a person. Lessons with the same name are averaged, so give the same name to the voices of the same machine.
9. While a voice is being learnt, each window of 4 seconds joins the voice that it resembles, and only the voice that sounds the most like a machine counts. If this voice sounds human, it must first speak for about six seconds, so a short question is not learnt. Each window is judged before it is learnt, so what the page shows is an honest trial.

Next to the answer, the page says what its model did on the recent voices of the table above. On the older ones its error is 5 % for Max, 10 % for XL, 9 % for Large and 10 % for Compact, then 7, 13, 22 and 25 % on a synthesiser left out of our training. These are averages over Microsoft, Piper and older Windows voices, on windows of 4 seconds, with one threshold for 12 conditions such as noise, music, echo or telephone.

If the computer falls behind, late windows are skipped instead of piling up. A recording gives the same readings whether it is analysed at once or played live.

## What was measured

### The voices of today

Max was tried on 64 synthetic clips that it never learnt from, from ElevenLabs, GPT-4o, Gemini 2.5, Sora 2 and 15 other engines, and on clips of 24 people. Each was heard as it is, through a loudspeaker, in a video, and in a video played by a loudspeaker. At the end of the clip, in %:

| | Right | Probably right | Not sure | Probably wrong | Wrong |
|---|---|---|---|---|---|
| synthetic voices | **86** | 7 | 4 | 3 | **0** |
| the same, before it learnt from such voices | 52 | | 30 | | 18 |
| people | **79** | 4 | 12 | 0 | **4** |
| the same, before | 76 | | 22 | | 2 |

ElevenLabs is the hardest: 56 % right, 23 % probably right. The clips are few, and the wrong answers about people all concern one person.

![Answers about recent voices, before and after learning from such voices](voices-of-today.png)

### The machine, not the tone

A detector can be right for a wrong reason. If the synthetic voices of its training speak in a flat tone, it may only know this tone. So 220 people that Max never learnt from were changed in one way at a time, and Max was asked again:

![Share of the people called synthetic when their tone is changed, when their voice is retouched, and when a machine copies it](traces.png)

- **A machine alone is enough.** The same person, with the same words and the same melody, is called synthetic in 80 to 99.5 % of the cases once a machine has made the voice again, instead of 1 %. One of the four machines, the sum of tones, was never met in the training.
- **The tone alone is not.** Higher, lower, flat, livelier, or with the melody of a synthetic voice, at most 4 % of these people are accused. This last melody accused 11 % of them until Max learnt from *twins*: the same recording with another tone, and copied by a machine. It can still make Max hesitate: 66 % are called real with it, and 94 % with their own.
- **Nor is the voice.** 25 politicians, actors and readers are heard in public collections both for real and in deepfakes. In all 275 pairs of a real clip and a deepfake of the same person, the real one has the higher score.

This has a price. Through a telephone, Max now recognises 63 % of the synthetic voices of this test instead of 67.

The same question can be asked about any recording, your own voice for example. This command changes it in one way at a time and prints the answer to each version. It needs SciPy and ffmpeg. Two versions, the borrowed melody and the neural vocoder, also need the data of the study:

```bash
python research/twins.py try my-voice.wav
```

### The voices of assistants

Somebody held a telephone in front of the computer, with three applications that speak. ChatGPT was recognised, the two others were not. Max then learnt 46 more voices, 38 from the library of ElevenLabs and 8 that the maker of Grok sells. On other voices, never learnt, in the same four situations:

| Right or probably right, then "sounds real", in % | Before | Now |
|---|---|---|
| 8 other voices of the library of ElevenLabs | 75, 19 | **81**, 6 |
| 4 moments of a call with the agent of Grok | 62, 6 | **62**, 6 |

These voices are still the hardest. Right after it learnt them, Max reached 88 and 75 %. Learning to ignore the tone took two answers back from each, and the agent of Grok is where it was. For a machine that Max misses, there are [the lessons](#teach-it-a-voice).

### Eight public collections of deepfakes

208 short clips in Arabic, Chinese, English, Japanese, Russian, Spanish and other languages. Nothing was learnt from them here.

- **Clean clips: 2 of them are on the wrong side.** The five detectors with the lowest error on a [public leaderboard](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena) have none, none, one, two and two there, and the best of its small models seven.
- **The same clips with noise, echo, a telephone line or a loudspeaker: 6.4 % of errors** on average over 12 conditions. Of the seven detectors that were run here, only the first ten layers of Pellav2 do as well, with 6.4 %. With one threshold for everything, as in an application, they make 11.9 % of errors and Max 8.0.

These are equal error rates: the threshold is placed where both kinds of mistake are equally frequent. The test is small. It was first made before Max learnt from recent voices, with one clip on the wrong side and 5.9 % of errors ([the figure](examination.png)), then made again after each change. The whole of Pellav2 was not tried in noise: it is too heavy for this laptop.

Max listens with the first layers of two published speech networks, and one of them, Pellav2, had already learnt to recognise synthetic voices. What was trained here is what decides, on one laptop, with 562 MB of downloads for the whole project.

### After nine seconds

After about 9 seconds of speech never heard before, in the same 12 conditions, Max answers:

| | sounds real | not sure | sounds synthetic |
|---|---|---|---|
| 27 human readers | 88 % | 10 % | 2 % |
| 4 recorded talks | 84 % | 15 % | 1 % |
| 30 Microsoft neural voices | 0 % | 2 % | 98 % |
| 8 videos with other neural voices | 0 % | 1 % | 99 % |
| 6 older Windows voices | 0 % | 0 % | 100 % |
| 11 Piper voices | 15 % | 30 % | 55 % |

Out of 324 answers about human readers, 8 of Max are wrong accusations, 6 of them about the same person. XL has 8 and is "not sure" more often; Large has 12 and Compact 9. The training had other voices from Microsoft, Piper and Windows.

### From the first second

The same recordings, played from their first word, each in four of the 12 conditions. Right answers of Max in %, clear + only probable, then the wrong ones of both kinds:

| Seconds since the first word | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| 196 recordings of people, right | 8 + 6 | 25 + 19 | 43 + 14 | 70 + 14 | 81 + 8 | 86 + 7 |
| wrong | 2 | 2 | 4 | 5 | 3 | 5 |
| 404 of synthetic voices, right | 25 + 16 | 50 + 26 | 67 + 17 | 87 + 8 | 93 + 3 | 96 + 2 |
| wrong | 1 | 3 | 4 | 3 | 3 | 2 |

The first answer, clear or only probable, comes after 1.1 seconds in the middle of these recordings, and after 1.5 with the recent voices. The weak engine is Piper: the first clear answer is wrong for 7 of its 44 recordings.

## What the study found

- **A loudspeaker hides a recent voice from a detector that never heard one.** Before this was learnt, Max recognised 77 % of the recent synthetic clips as they are, and 27 % once they had gone through a video and a loudspeaker. It now recognises 92 and 80 %.
- **It is not free.** People are accused a little more often than before, and on one of the older examinations the error went from 2.3 to 5.9 %. It is 4.4 % today.
- **A detector hears more than it says.** On 10 of the 23 machines of the test of the lessons, Max was right less than half of the time. One sentence was enough to go from 23 to 61 %: the trace was in what it heard, and the decision did not use it.
- **A detector of traces hears the tool, not the change.** Three semitones higher, a real voice is called synthetic in 4 % of the cases on a tape that turns faster, 3 % when the tape is then stretched back to its length, 9 % in an editor and 29 % when the voice is cut in pieces. The new tone is the same each time.
- **What gives a machine away also says who is speaking.** When a person and a machine take turns in front of the same microphone, the change is noticed 90 % of the time after one second and 98 % after two, with the numbers that the lessons use and no other network. This is how a question asked to a machine is not learnt as a machine.
- **The last step matters as much as the network.** With its own decision, Pellav2 cut after ten layers does no better than XL on the training voices. With a decision learnt here, from windows that went through noise, rooms and codecs, six of its layers made 28 % fewer errors. The scores also keep the same meaning when the sound changes: with one threshold for the eight collections and the 12 conditions, 8.0 % of errors instead of 11.9.
- **One second says less than four, and often enough.** On training voices, the error of Max goes from 11.8 % after four seconds to 15.4 after two and 22.0 after one. By asking for clearer signs when little has been heard, the application gives its first clear answer after 1.6 seconds, in the middle of the recordings, where it needed 6.0.
- **What was missing was many synthesisers, not much sound.** Large is wrong for 28.4 % of the Microsoft voices when none was in its training. With 320 short clips made by some 140 systems, XL came down to 14.6 %. Its larger speech network alone had given almost nothing there.
- **The larger network helps elsewhere,** on collections recorded by other people. With the same training voices, the error went from 37.8 to 23.1 %.
- **Public detectors had learnt clean sound, not synthesis.** The first two that we tried fail on ordinary conditions. One, based on wav2vec 2.0, makes 11 % of errors on clean clips, 43 % with a light noise and 56 % with echo.
- **The traces are in the first layers of a speech network.** With wav2vec 2.0, a decision that sees layer 2 or 3 makes half as many mistakes as one that sees the last layer, which is what the public model does. With Whisper the first layer is the best. With XLS-R the sixth did best among the seven that were tried, out of 24, and with Pellav2 the fourth among eight, out of 24 too.
- **Fakes made at home do not prepare for real synthesisers.** Trained only on recordings taken apart and built again, Large recognises them, and falls to 55 % on Microsoft voices: chance.
- **A new kind of real recording is accused more often.** On talks, the error of Large goes from 3 to 12 % when none was in the training, and the error of Max from 1.5 to 5.1 %.
- **A cleaned voice looks synthetic.** Machines leave perfect silences, and so do the applications that remove background noise. With this put into the training, Large still accuses 17 % of the cleaned human windows, XL 6 % and Max none of the 54. A synthetic voice whose noise was removed is also harder to spot: Max recognises 80 % of them.
- **Repetition hides everywhere.** Voices that read the same sentence, catalogue entries that lead to the same person: each one made the results look better until it was removed.

## Limits

- **The tests are small.** 64 recent synthetic clips and 24 people, 208 clips from eight collections, 162 from three others, then 27 readers, 30 Microsoft voices, 11 Piper voices and 6 Windows voices. This is enough to compare detectors, not to promise a result on your calls.
- **A borrowed ear.** The voices that taught Pellav2 are not published. Some of the collections used for the tests may be among them, and so may the Microsoft or Piper voices. "Never met" is certain for what was trained here, not for this ear. XL has no such doubt: XLS-R learnt to listen, not to recognise synthetic voices.
- **Voice assistants.** The applications themselves are in no public collection that we know of. The voices of GPT-4o in the test come from the interface for programmers, those of ElevenLabs from its library, and those of Grok from what its maker sells and from one call by telephone. Which engine and which voices speak in some applications is not public.
- **Retouched voices.** Max hears every trace, also those of a program that changes a voice. After a change of height in an editor, 9 to 17 % of real people are called synthetic, for 32 to 37 % before the twins, and 26 to 29 % with a program that cuts the voice in pieces, as some pitch correctors do.
- **Machines in disguise.** A synthetic voice that is given the melody of a person afterwards is recognised in 77 % of the cases as a file, instead of 89, and in 39 % through a telephone, instead of 63.
- **Lessons.** They help most with the telephone and the room where they were given. Every machine taught adds a few accusations of people heard through the same telephone: from 1 to 9 % with four of them. The telephones and the conversations of these tests are imagined, and real ones were not tried yet. One lesson learns one voice: two machines need two lessons.
- **False alarms.** In twelve minutes of recorded talks, spoilt by noise and codecs, Max gave none. It gave one, about three seconds long, before its last training. Wait for a steady answer.
- **The first seconds.** Before about six seconds the answer rests on one short sound, and the page calls it "first signs". Wait for the next seconds before you believe it.
- **Changed sounds.** On the eight collections Max is wrong for 20 % of the 4-second windows when the voice is accelerated by 15 %, as video players do, 10 % with echo and 10 % through a small loudspeaker.
- **Converted voices.** When a person speaks with somebody else's voice, the rhythm and the breath stay human. On the Arabic clips of this kind, over the 12 conditions, Max makes 20.8 % of errors, for 8.6 % with the ten layers of Pellav2.
- **Other microphones.** On ten human recordings from another source, the audio examples of MATLAB, two had too little speech for an answer. Of the eight others, Max called seven real and was not sure of one, where several people speak at once. XL and Large called that one synthetic, and Large one more. Try your own voice first.
- **The same people meet the same mistakes.** One reader out of 27 is called synthetic by Large in 7 conditions out of 12, by Compact in 5, and by Max in 6 since it learnt from recent voices. We did not find why.
- Large has the same doubt as Max: its layers of wav2vec 2.0 come from a version that its author had adjusted on deepfakes we do not know.
- Two of the collections that taught XL and Max, RuASD and ReplayDF, exclude commercial use, and the licence of three other sources is not stated or was not checked. Compact and Large did not learn from them.
- The noise removal tried in the study is a simple one. The networks that real call applications use were not tried.
- Professional studio voices, singing, children and strong accents were not tested.
- The page was checked in Chromium on Windows 11, with injected sound. It was tried twice with a real telephone in front of a real microphone, and this is what the eighth and ninth rounds of the study answer. "Listen and learn" and the last training came after. Other browsers and other systems have not been checked yet.

## Try it on your own voices

Put real voices in one folder, synthetic ones in another, and always try them with noise too:

```bash
python tools/evaluate.py real/ synthetic/
python tools/evaluate.py real/ synthetic/ --noise 20
```

## Change the model

A model is two files in `voicecheck/models`: an ONNX file that takes `audio` (batch, samples) at 16 kHz and returns two scores (synthetic, real), and a JSON file with its window length, thresholds and measured error. Under `early`, stricter thresholds for one, two and three seconds of sound let a model answer before it has heard three whole windows. Under `maybe`, two looser thresholds give the answers that are only probable. If its file only takes whole windows, a shorter sound is repeated. Under `adds`, a model can name others whose answer is added to its own: this is how Large completes Compact, and Max completes XL. If the ONNX file has a second output, the numbers that its decision starts from, and if a file `NAME.memory.npz` made by `research/lessons.py` is next to it, voices can be taught.

## Where things are

| Folder | |
|---|---|
| `voicecheck` | the application: the listener, the detector, the lessons, the server and, in `web`, the page, without any framework |
| `voicecheck/models` | the small models and the decisions trained here |
| `tools` | to build the large models, and to try a model on your own voices |
| `research` | the study: the lists of the clips, the training, the examinations, the figures. Section 8 of [the report](REPORT.md) says how to run it again |
| `tests` | the engine, the server, the scores of the models, the lessons, the download, the error measures, the test conditions and the changes of tone |
| `licenses` | who made what, file by file |

## Credits

- [AASIST](https://arxiv.org/abs/2110.01200), Jung et al., NAVER and EURECOM, MIT licence
- [Silero VAD](https://github.com/snakers4/silero-vad), Silero Team, MIT licence; `tests/data/speech.flac` is an excerpt of its test file
- [Whisper](https://arxiv.org/abs/2212.04356), Radford et al., OpenAI, MIT licence, in the version published by [Systran](https://huggingface.co/Systran/faster-whisper-base): its first layer is inside `compact.onnx`
- [wav2vec 2.0](https://arxiv.org/abs/2006.11477), Baevski et al., in the version published by [mo-thecreator](https://huggingface.co/mo-thecreator/Deepfake-audio-detection), Apache 2.0 licence
- [XLS-R](https://arxiv.org/abs/2111.09296), Babu et al., Apache 2.0 licence, in the 4-bit version published by [onnx-community](https://huggingface.co/onnx-community/wav2vec2-xls-r-300m-ONNX): XL listens with its first seven layers
- [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2), Sadanie, MIT licence, in the 8-bit version of its first layers published by [varunpadavala](https://huggingface.co/varunpadavala/cfic-pellav2-k12-int8): Max listens with six of them. It was made from [w2v-BERT 2.0](https://huggingface.co/facebook/w2v-bert-2.0), Meta, MIT licence
- Short clips of ten public collections of synthetic voices, then of recent voices, of the voices of assistants and of real loudspeakers ([ReplayDF](https://arxiv.org/abs/2505.14862), Müller et al.), taught XL and Max. They are listed with their licences in [the report](REPORT.md). RuASD and ReplayDF exclude commercial use: keep both models for research and for yourself
- The published detectors of the comparison: [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2), [Pellav3](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav3), [Forensics-WavLM-Base](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Forensics-WavLM-Base), [Forensics-WavLM-OCSoftmax](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Forensics-WavLM-OCSoftmax), [tropa-voice-mini](https://huggingface.co/SpeechAntiSpoofingBenchmarks/tropa-voice-mini), [Codecfake](https://arxiv.org/abs/2405.04880), Xie et al., and the [AntiDeepfake](https://arxiv.org/abs/2506.21090) models, Ge et al., National Institute of Informatics. What they say of each clip is published by the [Speech Anti-Spoofing Arena](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena)
- [HiFi-GAN](https://arxiv.org/abs/2010.05646), Kong et al., with the weights of [Coqui TTS](https://github.com/coqui-ai/TTS), used to make training clips
- Voices of the study: volunteers of [LibriVox](https://librivox.org) (public domain), samples of [Piper](https://github.com/rhasspy/piper), Microsoft neural voices, and nine clips of [SONAR](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SONAR) (Li et al.). The ten collections of the two examinations are listed with their licences in [the report](REPORT.md). None of these voices is in the repository

The licences of the files included here are in `licenses/`.
