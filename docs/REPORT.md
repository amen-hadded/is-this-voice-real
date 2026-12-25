# Telling synthetic voices from human ones, on one laptop and a thin connection

25 December 2026. The rules were written before the first training, and every later change is listed with its reason in [research/PROTOCOL.md](../research/PROTOCOL.md).

## In short

- Somebody tried the application for real, with a telephone held in front of the computer. The first time, the voices of ChatGPT and Claude stayed "not sure", and videos made by a machine were said to be real. The eighth round answered with voices of 2025 and 2026 and with loudspeakers. The second time, ChatGPT was recognised, and Claude and Grok were not. The ninth round answered this. Then it detected well, and the question became *why*: does it hear the traces of a machine, or only a tone and a voice? This is the eleventh round.
- **It hears the machine, and hardly the tone.** 220 people that Max never learnt from were changed in one way at a time. Copied by a machine, with the same words and the same melody, they are called synthetic in 80 to 99.5 % of the cases instead of 1 %. With the melody of a synthetic voice and no machine, in 3 %. Between a real clip and a deepfake of the same person, the real one has the higher score in all of 275 pairs.
- **But the fear was right on one point, and Max learnt again.** Before this round, the melody of a synthetic voice was enough to accuse 11 % of these people, and a simple change of height in an editor 32 to 37 %. Max learnt from *twins*: the same recording with another tone, and copied by a machine. It is now 3 %, and 9 to 17 %. In exchange it is more careful: through a telephone it recognises 63 % of the synthetic voices of this examination instead of 67.
- *Max*, our best detector, was tried on 64 recent synthetic clips that it never learnt from (ElevenLabs, GPT-4o, Gemini, Sora 2, open engines), as they are, through a loudspeaker, in a video, and both. The answer at the end of the clip is right for **86 %** of them, instead of 52 before the eighth round, and "probably" right for 7 % more. It is plainly wrong for 0 %, instead of 18.
- **The voices of assistants.** Claude has its voice from ElevenLabs. Max learnt 38 voices of the library of this company and was tried on 8 others: 81 % of the answers are right or probably right instead of 75, and 6 % say "sounds real" instead of 19. The agent of Grok, never learnt, stays at 62 %, and is still missed half of the time through a loudspeaker. The ninth round had reached 88 and 75 %, on 32 and 16 answers. The eleventh one gave two of each back.
- **A voice can now be taught.** No detector knows every machine. So whoever gets a wrong answer can say "this voice is a machine", and the application knows it from then on, without any training. On 23 machines that Max never learnt from, one sentence takes the windows recognised from 59 to **81 %**, and from 23 to **61 %** for the ones that it missed most often. In exchange, 6 % of the windows of people heard through the same telephone are accused, instead of 1.
- **It can be learnt while it speaks.** A button, "Listen and learn", does it in real time. One speaks to a machine to make it speak, so the application tells the voices apart, and only learns the one that sounds the most like a machine. On 59 imagined conversations with machines that Max never learnt from, this was the right voice every time. When the machine speaks again, 95 % of the answers say "sounds synthetic" instead of 81. The person, in front of the same microphone, is called synthetic in 9 % of them instead of 7. At the first look, two of the four aims were half missed. Four rules were then changed, so these numbers come from later looks.
- A first answer, clear or only probable, comes 1.5 seconds after the voice begins, in the middle of the recent clips. After three seconds, 90 % of the synthetic ones and 79 % of the people have a right or a probably right answer.
- The two small models, *Compact* and *Large*, miss most of these recent voices. The page says so to whoever uses them.
- This has a price. Among 24 people, one is called synthetic. On the first of two older examinations, the error of Max went from 2.3 to 5.9 % in the eighth round, and is now 4.4 %.
- In the sixth round, Max was put next to the best published detectors on 208 short clips of eight public collections. Nothing was learnt from them here. On clean clips it made **0.5 %** of errors (equal error rate, average of the collections, 95 % interval: 0 to 1 %), with one clip on the wrong side. Five of the six published detectors have between none and two clips there, and the sixth has seven. These clips are too few and too easy to say which of the first six detectors is the best. Max now makes 2.1 %, with two clips on the wrong side.
- The same clips were then changed as a call, a noisy room or a loudspeaker would change them. Over 12 conditions, Max made 5.9 % of errors in the sixth round and makes **6.4 %** now. The three published detectors that fit on this laptop make 6.4, 13.7 and 41.0 %. The first of them, Pellav2 cut after ten layers, is as good as Max there. Chance is 50 %.
- Part of this comes from a borrowed ear. Max listens with the beginning of two published networks. One, XLS-R, only learnt to listen. The other, Pellav2, learnt to recognise synthetic voices, from recordings that its author does not name: some of these collections may be among them.
- The decision learnt here also counts. With one threshold for all the collections and conditions, as in an application, Max makes 8.0 % of errors; the first ten layers of Pellav2, with their own decision, make 11.9 %.
- The weak points: ElevenLabs, the agent of Grok, a real voice retouched by some programs (9 to 29 % of these people are accused), a voice accelerated by 15 % (20 % of errors on the eight collections), echo (10 %), a small loudspeaker (10 %), and real voices converted into somebody else's once the sound is changed (20.8 % on ArAD). The application gives a hint, not a proof.
- Four mistakes of ours were found on the way, two of which made the results look better than they were. Section 6 shows what they hid.

![Error on eight collections kept out of the training, in 12 conditions](examination.png)

## 1. The trap

The first version of this application used AASIST with its public weights. They make 0.83 % of errors in the laboratory test they were trained for, and 39.1 % here. A second public model, based on wav2vec 2.0, looked excellent on our first clips: 7 % of error. With a little noise added, it recognised 1 synthetic clip out of 24. The real clips came from lecture halls and the synthetic ones were clean. It had learnt to recognise clean sound.

Real and synthetic clips rarely come from the same place, so a detector can reach a good score by looking at something other than the synthesis: the room, the file format, the speaker, the sentence. Most of the work of this study was to close these doors one after the other.

## 2. The voices

| Set | What it is | Voices | Test windows |
|---|---|---|---|
| Readers | real, volunteers of [LibriVox](https://librivox.org) in 6 languages | 27 | 54 |
| Talks | real, four recorded talks in English | 4 | 88 |
| Microsoft | synthetic, neural voices in the same 6 languages, two of them Tunisian | 30 | 60 |
| Piper | synthetic, a free neural engine for small computers | 11 | 11 |
| Windows | synthetic, the older voices that come with Windows | 6 | 24 |
| Copies | synthetic, the readers taken apart and built again here | 27 | 54 |
| Videos | synthetic, the sound of short videos made with other neural voices, never used in training | 4 | 96 |

The 6 languages are Arabic, English, French, German, Italian and Spanish, as announced by the catalogues. Readers and Microsoft voices are the fair pair: same languages, one voice per person, both clean. The main results compare these two.

Each test window exists in 12 versions: clean; both classes through the same MP3 codecs; white noise at 20 and 10 dB; background voices at 15 dB; music at 10 dB; echo; MP3 at 25 kbit/s; telephone; Opus at 15 kbit/s; played by a small loudspeaker and recorded again; speed changed by 15 %. All of them are computed. Training uses random mixtures of the same families with other settings, other music and other background voices. Opus and the loudspeaker are never used in training.

The voices are split in three thirds. **No person, no synthetic voice and no sentence is on both sides.** Three committees are trained, each without one third, and each voice is judged by the committee that never heard it. The application uses the average of the three.

### Voices of other laboratories

Four rounds of detectors only heard the voices above, and missed the engines they had not met. The fifth one adds short clips of ten public collections, made by some 140 different systems, 320 clips in all:

| Collection | Real clips | Synthetic clips | Systems | Licence |
|---|---|---|---|---|
| [ASVspoof5](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof5) | 14 | 32 | 16 | ODC-By |
| [ASVspoof2021_DF](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ASVspoof2021_DF) | 4 | 55 | 55 | ODbL |
| [RuASD](https://huggingface.co/datasets/lab260/RuASD), in Russian | 22 | 33 | 33 | CC BY-NC 4.0 |
| [CVoiceFake_small](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CVoiceFake_small), in 5 languages | 26 | 29 | 5 | CC BY 4.0 |
| [SCDF](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SCDF), in 4 languages | 12 | 15 | 4 | CC0 |
| [CD-ADD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CD-ADD) | 10 | 14 | 5 | CC BY 4.0 |
| [CFAD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/CFAD), in Chinese | 10 | 8 | 8 | CC BY 4.0 |
| [DFADD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DFADD) | 6 | 10 | 5 | MIT |
| [LibriSeVoc](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/LibriSeVoc) | 4 | 12 | 6 | CC BY-SA 4.0 |
| [EmoSpoofTTS](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/EmoSpoofTTS) | 0 | 4 | 3 | CC BY 4.0 |

The clips were chosen by rules, listed in [research/others.csv](../research/others.csv) before any was fetched or heard. Each file weighs hundreds of megabytes; [research/remote.py](../research/remote.py) finds a clip inside it and fetches its first seconds only. Real and synthetic voices come from the same collection each time, so that the sound of a collection does not give the answer. Each clip gives 24 windows, under the same random conditions as the others.

Two examinations use other collections, and nothing here learns from them. The first one was made for XL: [InTheWild](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild) (public figures, 77 clips, Apache 2.0), [ODSS](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ODSS) (English, German and Spanish, 43 clips, CC BY-SA 4.0) and [DeepVoice](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DeepVoice) (voices converted into somebody else's, 42 clips, MIT).

The second one was made for Max, with eight collections. Seven of them had never been opened; of InTheWild, it takes clips that the first one had not used:

| Collection | Voices | Real clips | Synthetic clips | Made by | Licence |
|---|---|---|---|---|---|
| [ArAD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/ArAD) | Arabic | 10 | 12 | conversion of real voices | ODC-By |
| [J-SPAW_LA](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/J-SPAW_LA) | Japanese | 12 | 12 | 2 systems | non-commercial |
| [EmoFake_test](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/EmoFake_test) | the emotion of a real voice is changed | 12 | 12 | 5 systems | CC BY 4.0 |
| [DECRO](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/DECRO) | Chinese and English | 12 | 12 | 12 systems | CC BY 4.0 |
| [HABLA](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/HABLA) | Spanish of Latin America | 12 | 12 | 4 systems | CC BY 4.0 |
| [PyAra](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/PyAra) | Russian | 12 | 12 | 4 systems | CC BY-NC-SA 4.0 |
| [XMAD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/XMAD) | 7 languages | 12 | 12 | 12 chains, most of them ending with a conversion | CC BY-NC-SA 4.0 |
| [InTheWild](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/InTheWild) | public figures | 27 | 15 | not said | Apache 2.0 |

Each of these 208 clips is heard in the 12 conditions above. They are listed in [research/exam2.csv](../research/exam2.csv).

Downloads for the whole study: 561.63 MB, counted byte by byte by `research/get_data.py`, which stops before a limit. The first layers of two speech networks described below are 76 MB (XLS-R) and 244 MB (Pellav2) of them, the clips of other laboratories 26 MB, those of the first examination 13 MB, those of the second 28 MB with the published scores, the voices of today 148 MB, and the voices of assistants 5 MB. The talks, the music and the two other speech networks (378 and 145 MB) were already on the laptop.

### The voices of today

The eighth round started from a failure. Somebody held a telephone in front of the computer, with the voices of ChatGPT and of Claude, and the answer stayed "not sure". Videos made by a machine were then played, and some of them were said to be real. Two things were missing from the training: the engines of 2025 and 2026, and the loudspeaker through which most people will play a doubtful voice.

461 more clips were fetched, chosen by rules before any was heard ([research/today.csv](../research/today.csv)). One third of them is kept for an examination: a loudspeaker, an engine or a voice is never on both sides.

| Source | What it holds | Clips | Kept for the examination | Licence |
|---|---|---|---|---|
| [ReplayDF](https://huggingface.co/datasets/mueller91/ReplayDF) | people and four engines, played by 29 loudspeakers and recorded again by many microphones, in six languages | 220 | 74, from 10 other loudspeakers | non-commercial |
| [ElevenLabs v4](https://huggingface.co/datasets/laion/elevenlabs-v4-five-language-voice-acting) | 5 voices, five languages | 34 | 12, from 2 other voices | CC BY 4.0 |
| [GPT-4o](https://huggingface.co/datasets/laion/laions_got_talent) | 11 voices of the OpenAI interface | 22 | 8, from 4 other voices | not checked |
| [Gemini 2.5 Pro](https://huggingface.co/datasets/laion/gemini-2.5-pro-tts-voice-profiles) | 21 voices | 21 | 7 other voices | CC BY 4.0 |
| [VoiceHub](https://huggingface.co/datasets/kadirnar/voicehub-arena-seed-tts-eval) | one voice of 33 open engines | 33 | 11 other engines | not stated |
| [Trelis](https://huggingface.co/Trelis) | the same text by nine engines, among them Cartesia Sonic 3, Mistral, ElevenLabs and Gemini | 9 | 9 | not stated |
| [Sora 2](https://huggingface.co/datasets/YUANHENG666/sora2_output) | the sound of fifty videos | 50 | 17 | not stated |
| [YODAS](https://huggingface.co/datasets/espnet/yodas) | people on YouTube, ten languages | 48 | 16 | CC BY 4.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | people who read sentences on their own devices, twelve languages | 24 | 8 | CC BY 4.0 |

The voices of GPT-4o are those of the interface for programmers. The voices of the ChatGPT application have other names, and those of Claude are in no public collection that we know of: neither was heard here.

The training windows of these clips go through the same random conditions as the others. Three more paths were added, for old and new voices, real and synthetic alike: played by a loudspeaker and picked up by a microphone, put under the music and the codec of a video, or both one after the other. They weigh 30 % of what XL learns from and 45 % of what the second ear of Max learns from; the new voices weigh 45 and 60 %. The loudspeaker, the room and the microphone are imagined, and new each time. The loudspeaker of our tests and the codec Opus are still kept out.

### The voices of assistants

After the eighth round the same person tried again. ChatGPT was recognised. Claude and Grok never were.

Anthropic uses ElevenLabs for the voice of Claude ([The Decoder](https://the-decoder.com/anthropics-claude-uses-elevenlabs-technology-for-speech-features-rather-than-an-in-house-model/)), without saying which engine nor which voices. xAI sells voices to programmers, and the application of Grok speaks with a voice agent of its own ([xAI](https://x.ai/news/grok-voice-think-fast-1)). No public collection that we know of holds the applications themselves. Three come close, for 5 MB in all ([research/assistants.csv](../research/assistants.csv)):

| Source | What it holds | Clips | Kept for the examination | Licence |
|---|---|---|---|---|
| [ElevenLabs library](https://huggingface.co/datasets/WpythonW/elevenlabs-0.9test) | the voices that ElevenLabs offers, one clip of each | 46 | 8 voices, drawn beforehand | Apache 2.0 |
| [Grok](https://huggingface.co/datasets/twangodev/radiotalk-us-audio-grok-clean) | the voices sold by xAI, one clip of each | 8 | none | CC BY 4.0 |
| [Grok agent](https://huggingface.co/datasets/samtiz/tau2-voice-grok-tool-mentor-trajectories) | the agent of Grok on a telephone line, four moments of one call | 4 | 4 | not stated |

The voices sold by xAI were first meant for the examination. Max already recognised them, so they went to the training once this had been seen. Each voice gives 16 windows (24 for those of xAI) as they are, and as many through a loudspeaker or a video.

## 3. The four detectors

All listen with the first layers of speech networks trained by others, kept as they are. For each layer and over the 4 seconds, they keep the mean of its values, their spread, and how much they move from one step of 20 ms to the next (Max only keeps the mean for its second ear). Decisions trained here do the rest.

**Compact** listens with the first layer of Whisper base, a network that learnt to write down 680,000 hours of speech. That is 4 million numbers out of the 72 million of the original.

**Large** adds the opinion of the first three layers of wav2vec 2.0 base, which learnt from many hours of speech without labels. The version used here was then adjusted by its author to recognise deepfakes, on clips we do not know. It is the one that was already on the laptop.

**XL** listens with the first seven layers of XLS-R 300M, which learnt from 436,000 hours of speech in 128 languages, without labels. Many published detectors start from networks of this family. XL and Max are the only ones here that learnt from the collections of other laboratories. Its decision is the simplest of all: for each of the layers 5, 6 and 7, one weighted sum of what the layer hears, the one that best separates real voices from synthetic ones. The three answers are added.

**Max** gives XL a second ear, [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2) (Sadanie, 2026). This published detector is w2v-BERT 2.0, 24 layers and 580 million numbers, trained again from end to end to recognise synthetic voices. Of the 74 detectors shown by the Speech Anti-Spoofing Arena, described below, only one has a lower average error. The Arena does not rank it, because no paper describes it, and its training voices are not published. It is too heavy for a live answer on this laptop, so Max only uses its first six layers, stored on 8 bits, and leaves its decision aside. A small neural network learnt here listens to the layers 4, 5 and 6 together, with 384 questions. Its answer counts three times, and the answer of XL once. Until the eighth round there was one weighted sum for each layer, as for XL. Max is also the only one that can be taught a voice (see below).

**Two ways of deciding** are used by Compact and Large on each network, and their answers are added:

- a small neural network with 128 units inside;
- an average portrait of each kind of voice, and the distance to it (linear discriminant analysis, with a strong regularisation).

Both name the kind of voice (reader, talk, Microsoft, Piper, Windows, copy) and add up the kinds. A single answer, "synthetic", worked less well: each engine leaves its own traces, and one direction cannot fit them all.

### How Compact and Large were chosen

They come from the fourth round. Its rules were written before its first training: a mark, the average of three errors on training voices (a new voice, a new engine, a new kind of recording), learning on one third of the voices and checking on another. The third of the voices used for a test never takes part in the choice that is tested on it.

| Listening with | Neural network | Portraits | Both added |
|---|---|---|---|
| wav2vec 2.0 | 22.8 | 24.0 | 21.4 |
| Whisper | 24.3 | 25.2 | **23.0** (Compact) |
| both, answers added | 20.9 | 22.3 | **20.0** (Large) |

Marks in %, lower is better. The large detector of the third round is the first cell. Adding answers helped more than anything else. One decision that sees both networks at once only gets 22.2. Seven other ways of learning, other random starts and training windows twice as varied moved the mark of Compact by less than one point. [PROTOCOL.md](../research/PROTOCOL.md) has the list, with what was given up.

Each of the three committees takes the settings with the lowest mark on its own two thirds of the voices. All of them add the four answers. The third one also learnt from windows twice as varied: random microphones, and synthetic voices whose last stage was replaced by another one.

Two rules decided what enters the application. Large had to lower the mark by at least 10 %, because it is slower: it does so by 12 %. Compact had to make fewer errors than the previous one on the training voices, each scored by the committee that never heard it, for the four kinds of fakes, and to answer in less than 15 ms: it does.

### How XL was chosen

The fifth round keeps these three questions and adds one: the error on a whole collection that the training did not contain. Its mark is the average of this error and of the old mark. All in %, on training voices and in random conditions:

| | Collection left out | New voice | New engine | New recording | Mark | Left out, after a call |
|---|---|---|---|---|---|---|
| Compact | 38.1 | 15.9 | 29.1 | 24.1 | 30.6 | 40.3 |
| Large | 37.8 | 12.5 | 25.5 | 22.0 | 28.9 | 40.2 |
| Seven layers of XLS-R, same voices as Large | 23.1 | 14.2 | 24.7 | 25.1 | 22.2 | 27.9 |
| the same, with the ten collections | 19.9 | 10.7 | 15.6 | 13.0 | 16.5 | 23.6 |
| the same, what differs between recordings counts four times more | 19.6 | 10.6 | 15.7 | 11.4 | 16.1 | 24.0 |
| the same, 30 % of the windows after the codec of a call: **XL** | 20.2 | 10.7 | 15.9 | 11.5 | 16.4 | 21.9 |

The last line does not have the lowest mark. A rule added while comparing decided for it: between two settings less than half a point apart, the one that does best after a call is kept, because calls are what the application is for. Opus, the codec of most calls over the internet, was kept out of the training and stays in the test.

XL had to lower the mark of Large by at least 10 % and to answer in less than half a second. It lowers it by 43 % and answers in 178 ms.

### How Max was chosen

*This is the choice of the sixth round. The next part tells what the eighth one changed.* The sixth round kept the questions, the mark and the setting of the fifth. The second ear is slow, so it heard 6,797 of the training windows, and every line of this table is measured on these windows. That is why XL does not have exactly the numbers of the previous table. In %:

| | Collection left out | New voice | New engine | New recording | Mark | Left out, after a call |
|---|---|---|---|---|---|---|
| XL | 21.2 | 11.1 | 16.3 | 12.0 | 17.2 | 17.6 |
| The first ten layers of Pellav2, its own decision | 18.0 | 15.4 | 15.4 | 18.1 | 17.2 | 18.9 |
| Its layers 4 to 6, a decision made here | 14.0 | 9.6 | 11.1 | 11.0 | 12.3 | 12.9 |
| twice the same, and XL: **Max** | 13.4 | 8.1 | 10.6 | 9.0 | 11.3 | 9.8 |

![A second ear, on training voices](second-ear.png)

Cut after ten layers and heard through noise, rooms and codecs, the published detector gets the same mark as XL: it does better on a collection left out of our training, which it may have met, and worse on new voices and on new kinds of recording. The same ear, with a decision learnt here from the same windows as XL, lowers the mark of both by more than a quarter. XL still adds something to it, mostly on new voices, on new recordings and after a call.

Little else mattered. Other settings of the decision, more or fewer windows, three measures of each layer instead of one, or a small neural network instead of the weighted sums: the mark stays between 11.0 and 11.6. The setting of XL was kept as it was. Max had to do 10 % better than XL and to answer in less than half a second. It does 34 % better and answers in 330 ms.

### How XL and Max learnt again

*This is the choice of the eighth round. The next two parts tell what the ninth and the eleventh ones added.*

The eighth round added the voices of today and three paths, by a loudspeaker, in a video, or both (section 2). The two networks that listen did not change. Only the decisions did, and the choice was made as before, by the three committees on training voices. One committee never hears ElevenLabs, another never hears OpenAI (GPT-4o and Sora 2), the third never hears Gemini; each also misses a third of the loudspeakers, of the open engines and of the languages. The mark is now the average of seven errors. In %:

| | Our voices | Ten collections | In a call | Recent engines | Real loudspeakers | The three paths, recent voices | The same, other voices | Mark |
|---|---|---|---|---|---|---|---|---|
| XL, as before | 9.6 | 21.8 | 20.0 | 24.1 | 40.3 | 31.2 | 20.6 | 23.9 |
| **XL**, weighted sums with the new windows | 9.9 | 24.0 | 21.8 | 10.9 | 28.2 | 15.5 | 21.1 | 18.8 |
| Max, as before | 7.4 | 14.3 | 13.1 | 18.6 | 23.2 | 25.0 | 13.7 | 16.5 |
| Max, weighted sums with the new windows | 9.6 | 15.0 | 15.0 | 10.5 | 19.9 | 12.6 | 14.8 | 13.9 |
| **Max**, a small network with the new windows | 6.2 | 12.4 | 15.5 | 9.9 | 14.8 | 13.1 | 12.8 | 12.1 |

**The weighted sum was full.** With it, what Max learns about the new voices is paid for on the old ones: 9.6 % of errors on our voices instead of 7.4. A small network does not have this problem. It asks 384 questions about the three layers together and adds up the answers. In the sixth round, with fewer kinds of voices, such a network had changed nothing. Its answer is put on the same scale as the one of XL, then counted three times.

**The second ear had only heard one window in six.** The graphics card made it possible to hear them all, 45,000 in place of 6,800. This gives 0.3 point.

**What was not kept.** Closer attention to the main directions of what the ear hears, or the same weight for all of them: 14.3 to 16.2 %. The useful signs are weak and spread. Training 60 % longer, or giving the recent voices a smaller share: 12.4 %. Adding the spread and the movement of each measure to its average gains 0.4 point when learnt from half of the windows, but everything would have to be heard again. For XL, a small network that hears the average of the three layers gets 20.0 %, and the weighted sums 18.8: the sums stay.

### How Max learnt the voices of assistants

In the ninth round only the small network behind the second ear learnt again, with 46 more voices and the recipe of the eighth round: same paths, same shares, same number of steps. XL did not move. The voices of each source were dealt to the three committees in turn, so that each voice is judged by a committee that never met it. Windows of 4 seconds called synthetic, then real, in %, each round with its own limits:

| | As they are, before | Now | Through a loudspeaker or a video, before | Now |
|---|---|---|---|---|
| ElevenLabs library, 38 voices | 49, 17 | **58**, 12 | 28, 26 | **44**, 16 |
| Grok, 8 voices | 91, 1 | **95**, 1 | 80, 1 | **92**, 1 |
| ElevenLabs v4 | 39, 17 | 30, 22 | 20, 30 | 14, 34 |
| GPT-4o | 96, 0 | 96, 0 | 98, 0 | 97, 0 |
| Gemini 2.5 Pro | 68, 7 | 73, 6 | 49, 12 | 53, 9 |
| Sora 2, videos | 80, 2 | 85, 1 | 71, 2 | 84, 0 |
| ReplayDF, synthetic | 57, 12 | 52, 14 | | |
| people, YouTube | 11, 77 | 11, 77 | 9, 76 | 8, 75 |

The new voices gain, and something is given back elsewhere: ElevenLabs v4, another engine of the same company, and the loudspeakers of ReplayDF lose a few points. The voices of xAI were already well known: what is hard in Grok is its agent.

**What was not kept.** More weight for the synthetic voices of ReplayDF. The average of two networks, which doubles the file for 0.2 point. Learning XL again with the same voices, which brings nothing to Max.

### How Max learnt from twins

The person who tries the application was afraid that Max recognises the tone and the voice of the machines, and not what they leave in the sound. To find out, recordings of the training were changed in one way at a time, and each was judged by the committee that never met it ([research/twins.py](../research/twins.py)). "Sounds synthetic", in % of 163 people and 173 synthetic voices, as files, at the end of the tenth round:

| | People | Synthetic voices |
|---|---|---|
| nothing changed | 4 | 90 |
| 3 semitones higher, on a tape that turns faster | 5 | 89 |
| a flat tone, on a tape whose speed follows the voice | 7 | 82 |
| the melody of a voice of the other kind, on the same tape | **20** | 90 |
| 3 semitones higher, by stretching the sound (WSOLA) | 4 | 93 |
| 3 semitones higher, in an editor (Rubber Band) | **43** | 95 |
| 3 semitones higher, in pieces (PSOLA) | **50** | 96 |
| the same words and melody, made again by a neural vocoder | 99 | |

The last line answers most of the question: only the machine was added, and almost everybody becomes synthetic. The height of a voice does not count either. The same three semitones give four different answers, one for each program: Max hears the program. But two things were not acceptable. The melody of a synthetic voice was enough to accuse a real person in 20 % of the cases, and a simple retouch in an editor in 43 %.

**The twins.** So the small network behind the second ear learnt again, with windows that can only be told apart by the machine. A recording of a person gives four of them: as it is, with another tone, copied by a vocoder, and both. The two first are called real and the two others synthetic. They share the person, the words, the room, the telephone and the codec. 3,600 recordings drawn from the training make 14,400 such windows, and 1,800 synthetic voices with another tone are added. They weigh 10 % of what the network learns from. One time out of two, a window is mixed with its own twin, so that the network sees every shade between a voice and its copy, and nothing else moves. Half of this idea is not new: [Wang and Yamagishi](https://arxiv.org/abs/2210.10570) trained detectors on recordings next to their copies by vocoders. The other half is what the question asked for: changes that are *not* a machine.

**What it costs on training voices.** Hardly anything: the average of the seven errors of the ninth round goes from 12.8 to 12.9 %, and two draws of the same recipe differ by 0.1. The gain is elsewhere, on the tone and on the editor, see section 4.

**What was not kept.** Calling real the voices retouched in pieces and by a phase vocoder too: they are accused five times less, but the average error goes up to 13.7 %, because these programs leave almost the same traces as some synthesisers. Asking for a doubt instead, half way between real and synthetic: 13.0 %. Twins that weigh twice as much: 13.1 %. A rule that forces the same answer on two tones of one voice: 13.0 %.

### How a voice is taught

No list of engines will ever be complete, and a company can change its voice overnight. But the second ear hears much more than the decision uses. In a first trial, the voices sold by xAI were enough to know the agent of Grok again, in every window, and none of 24 people was taken for it. So the person who listens can now teach a voice ([voicecheck/lessons.py](../voicecheck/lessons.py)).

1. *What the ear hears becomes 512 numbers.* They are combinations of the 3,072 numbers that the decision receives, chosen on 4,400 training windows of people and 3,000 of machines, so that what changes much from one person to another counts less.
2. *A lesson is a direction*, from the average person to the voice taught. Lessons that have the same name are averaged: what remains is what they share, the machine.
3. *A window is measured along it*, in units of the usual gap between people. Beyond 4 units, it loses 1.5 on its score for each unit more. If the voice taught is a person, a window that goes beyond 5 units gains 1 for each unit more. When several voices are taught, the start goes up a little, and the one that moves the score the most decides. It also goes up by 0.5 each time a lesson lasts twice as long, from 4 to 32 seconds: a longer lesson knows the machine better, but also the room and the microphone that people share with it.
4. A sound of one, two or three seconds is less precise: its measure is divided by 1.3, 1.1 and 1.05.

The sound itself is not kept, only these numbers. They were chosen with 337 training clips played through eight imagined telephones, each engine and each person judged by the committee that never met them:

| On the training voices, through the same telephone, windows called synthetic in % | The machine taught, before | After | People, before | After |
|---|---|---|---|---|
| one sentence taught, 56 engines | 50 | **78** | 9 | 12 |
| three sentences, 6 engines | 39 | **86** | 6 | 9 |
| one sentence, and one of a person | 50 | **77** | 9 | 11 |
| four machines at once, one sentence each | 47 | **75** | 9 | 15 |

When the very voice that was taught goes on speaking, it is easier. Of 221 synthetic voices, 194 were recognised before a lesson of four seconds, and all of them after. Of 174 people, 151 were called real before, 169 after, and the three who were accused no longer are.

**How long a lesson should be.** Four sentences of four seconds are enough. On the 5 engines of the training that have the most clips, the windows called synthetic go from 39 % to 74 with one sentence, 83 with two and 85 with four, and through another telephone from 41 to 51, 52 and 57. Only 3 of them have enough clips for eight sentences, and there eight are worth no more than two. This is why the page says after 16 seconds that a voice is well known.

**What was not kept.** A fixed limit on the resemblance, which ignores the score: 17 people more accused in a hundred. The ear of XL, or the nearest neighbours. Removing what is common to a telephone, or estimating it from the lessons: it changed nothing.

### How a voice is learnt while it speaks

In the ninth round a lesson came afterwards: listen, stop, and choose the seconds to learn from. The tenth round learns while the voice speaks. The hard part is not to learn, it is to know from whom. To make a machine speak, one speaks to it, and the microphone hears both.

The rules were chosen on 161 imagined conversations. A person and a synthetic voice of the training speak in turn in front of the same microphone, the machine through the loudspeaker of a telephone, twice each when their recordings are long enough. Each conversation is judged by the committee that never met its voices.

1. *Voices are told apart.* Each window of four seconds gives the 512 numbers of a lesson. On a scale where 1 is the same direction, two windows of the same machine, from two different turns, are at 0.59 in half of the cases and above 0.43 in nine out of ten. A person and a machine are at 0.04, and under 0.21 in 99 cases out of 100. So a window joins the voice that it resembles most, from 0.4 on, or else begins a new one. A window that holds two turns separated by a pause is left out.
2. *Only one is learnt*: the one whose windows have the lowest average score without the lesson. The page shows the voices that were heard, and one click takes another one.
3. *A voice that sounds human must last.* The person often speaks first. A voice that sounds human counts after six windows, that is after about six seconds of speech. So a short question is not learnt, and after a longer one, the machine that answers takes its place. A voice that already leans towards a machine counts at once.
4. *A noise does not take the place of a voice.* Once a lesson counts, another voice must last three windows before it replaces the one being learnt.
5. *Each window is judged before it is learnt.* So the answer shown during a lesson is an honest trial of what was learnt so far.
6. *The answer goes away when someone else begins.* After a pause of one second, the first words are compared with the voice that the answer is about. If they do not sound like it, this answer is forgotten at once, with or without a lesson. When the person and the machine take turns, the change is noticed 90 % of the time after one second and 98 % after two. The same voice is taken for another one 7 and 5 % of the time, and then the page only waits for a new answer.

How long a voice that sounds human must wait is a compromise. Answers "sounds synthetic" on the conversations of the training, in %:

| Counts after | The machine speaks for the first time | It speaks again | The person, before the machine has spoken |
|---|---|---|---|
| no lesson | 59.4 | 72.0 | 1.7 |
| 4 windows | 65.3 | 96.8 | 5.2 |
| 5 windows | 64.6 | 96.5 | 3.8 |
| **6 windows** | 64.8 | 95.2 | 3.1 |
| 7 windows | 65.3 | 94.2 | 2.9 |

**What was not kept.** Learning everything that is heard. It is faster, but it calls the person synthetic in 37 % of the answers before the machine has said a word.

### The rest

**The network trained from zero**, the previous Compact, stays in the tables as a comparison. It has a spectrogram, one convolution, six blocks of two convolutions with shortcuts, then an average that chooses the moments that matter. Each of its three versions has 0.6 million numbers and heard 192,000 windows, never the same one twice.

Everything was trained on the processor. The graphics card only ran the frozen layers for the training windows, through the copy of ONNX Runtime that Windows 11 ships for its own use ([research/gpu.py](../research/gpu.py)). Nothing had to be installed.

In the application the weights are stored on 8 bits. On 160 test windows the scores of Compact move by 0.10 on average, for a spread of 4.7, and no answer changes. XL keeps the 4 bits of the copy of XLS-R that was fetched: its scores move by 0.02 on average, for a spread of 2.3. Max keeps the 8 bits of the copy of Pellav2, and its own tables are on 8 bits too: on 40 windows its scores move by 0.02 on average, for a spread of 5.1.

## 4. Results

### The machine, not the tone: the examination of the eleventh round

The rules, the voices and the aims were written before ([PROTOCOL.md](../research/PROTOCOL.md)). The voices of all the earlier examinations, from which nothing was ever learnt, give one recording each: 220 people and 252 synthetic voices. Each is changed in one way at a time, then heard as a file and through an imagined telephone, by Max as it was at the end of the tenth round and by Max as it is now.

![Share of the people called synthetic when their tone is changed, when their voice is retouched, and when a machine copies it](traces.png)

"Sounds synthetic", in %, before → now. The borrowed melody is the one of a synthetic voice for the people, and the one of a person for the synthetic voices:

| | People, as files | People, telephone | Synthetic voices, as files | Synthetic voices, telephone |
|---|---|---|---|---|
| **nothing changed** | 2 → **1** | 3 → **2** | 89 → **89** | 67 → **63** |
| *another tone, on the tape:* 3 semitones higher | 4 → **4** | 7 → **6** | 88 → **87** | 62 → **58** |
| 3 semitones lower | 1 → **1** | 3 → **1** | 85 → **81** | 56 → **52** |
| flat | 3 → **2** | 4 → **2** | 79 → **73** | 45 → **40** |
| twice as lively | 5 → **3** | 4 → **4** | 91 → **85** | 57 → **45** |
| **a borrowed melody** | 11 → **3** | 10 → **2** | 88 → **77** | 62 → **39** |
| *retouched:* 3 semitones higher, stretched | 3 → **3** | 4 → **4** | 88 → **85** | 51 → **45** |
| 3 semitones lower, stretched | 3 → **3** | 5 → **2** | 92 → **90** | 65 → **59** |
| 3 semitones higher, in an editor | 32 → **9** | 22 → **11** | 94 → **88** | 78 → **63** |
| 3 semitones lower, in an editor | 37 → **17** | 20 → **7** | 95 → **92** | 82 → **70** |
| up in the editor, then back down | 28 → **15** | 15 → **10** | 94 → **86** | 79 → **73** |
| 3 semitones higher, in pieces | 30 → **29** | 27 → **24** | 97 → **96** | 83 → **81** |
| 3 semitones lower, in pieces | 30 → **26** | 23 → **21** | 97 → **98** | 84 → **83** |
| in pieces, with its own tone | 9 → **9** | 15 → **11** | 96 → **96** | 78 → **74** |
| **copied by a machine:** neural vocoder | 95 → **100** | 77 → **90** |  |  |
| the phase being guessed | 56 → **80** | 43 → **58** |  |  |
| from pulses | 100 → **100** | 83 → **90** |  |  |
| from a sum of pure tones, never met in the training | 93 → **96** | 61 → **75** |  |  |

**So what does Max hear?**

- *The machine.* The person, the words, the melody and the room stay the same, and the people called synthetic go from 1 % to between 80 and 100 % once a vocoder has made the voice again.
- *Not who is speaking.* The two first examinations hold real and synthetic clips of the same 25 people, politicians, actors and readers. In all 275 pairs made of a real and a synthetic clip of one person, the real one has the higher score, before as now. When the clips go through the 12 conditions, this is true of 96.0 % of the pairs, for 96.2 before.
- *Not the height.* People with a high voice are not accused more often than the others: 1 and 2 %. Three semitones on the tape change little.
- *A little of the tone, and this was the fault.* With the melody of a synthetic voice, 11 % of the people were accused; now 3 %. The tone no longer accuses, but it still makes Max hesitate: 66 % are called real, instead of 94 % with their own melody. Before, it was 45 %.
- *The program that retouches.* The same three semitones up accuse 4 % of the people on the tape, 3 % by stretching, 9 % in the editor and 29 % in pieces. The editor is much better than before, the pieces are not: they were not in the training, see section 3.
- *The voices of assistants were already known by their traces.* Among the synthetic clips, 39 come from ElevenLabs, GPT-4o, Gemini and the agent of Grok. At the end of the tenth round, Max recognised 92 % of them as they are and 90 % with the melody of a person; through a telephone, 64 and 62 %. This was only counted after the examination.

**Of the seven aims, five are reached.**

1. *People with the tone of a synthetic voice are accused at most 5 points more often than when nothing is changed.* Reached: +1.8 points as files and -0.5 through a telephone. Before, it was +9.1 and +7.3.
2. *People retouched in the editor are accused at most half as often as before, as files.* Reached: from 32 to 9 % higher, from 37 to 17 % lower. A voice sent up and back is just above the half, from 28 to 15 %.
3. *Copies are recognised at least as often as before for each vocoder, and at least 5 points more often on average through a telephone.* Reached: +8.2 points on average as files, +12.5 through a telephone.
4. *When nothing is changed, synthetic voices are recognised at most 2 points less often, and people accused at most 1 point more often.* **Missed through a telephone**: -4.8 points for the synthetic voices [-8.3 to -1.2]. As files it is +0.4. People are accused less often in both.
5. *Synthetic voices are still recognised in at least 80 % of the cases as files, whatever the change on the tape.* **Missed**: 73 % when they are made flat, 77 % with the melody of a person. The three other changes stay above 80.
6. *On the older tests, at most half a point more on the second examination, and at most 2 points of right answers lost on the recent voices.* Reached, see below.
7. *At least 99 % of the pairs of the same person in the right order.* Reached.

**What was gained on people is partly paid on machines.** Max became more careful: what the twins teach it to forgive a person, a machine benefits from too. Set the limits aside and only look at the order of the scores: it separates people from synthetic voices as well as before, with 3.6 % of errors instead of 4.1 as files, and 13.6 instead of 13.2 through a telephone. Averaged over the 13 changes of tone and retouches, applied to both sides, the error goes from 9.3 to 8.3 % as files, and does not move through a telephone, at 18.9. The case that loses most is a machine with the melody of a person, through a telephone: 25.0 % of errors instead of 21.4.

**Tried afterwards, and not kept.** Other shares of the twins were tried on training voices: more synthetic voices with another tone, less of the tone, the average of two networks. They move the errors from one side to the other, and none is better everywhere. So the network of the examination is the one of the application. The trials are in [PROTOCOL.md](../research/PROTOCOL.md).

### What the eleventh round changes elsewhere

The older tests were made again with the new decision. They are no longer examinations, only checks. Errors in %:

| | End of the tenth round | Now | Difference, 95 % interval |
|---|---|---|---|
| Our voices, 12 conditions: Microsoft | 1.9 | 2.3 | +0.4 [-0.8 to +1.3] |
| Piper | 11.0 | 10.1 | -0.9 [-2.9 to +3.1] |
| Windows | 0.2 | 0.3 | +0.2 [-0.3 to +0.8] |
| copies | 5.1 | 3.7 | -1.4 [-2.2 to -0.2] |
| videos | 1.2 | 1.4 | +0.2 [-0.3 to +0.7] |
| First examination, three collections | 5.9 | 4.4 | -1.5 [-4.4 to +0.0] |
| Second examination, eight collections, clean | 1.7 | 2.1 | +0.4 [-1.4 to +1.7] |
| the same in 12 conditions | 6.5 | 6.4 | -0.1 [-1.2 to +0.6] |
| 12 conditions, one threshold for all | 8.1 | 8.0 | -0.1 [-0.7 to +0.7] |

Only the copies move by more than chance could explain, and they were what the twins teach. The answers of the application at the end of a clip, in %:

| Four situations together | Right | Probably right | Not sure | Probably wrong | Wrong |
|---|---|---|---|---|---|
| synthetic voices of the eighth round, before | 86 | 8 | 4 | 2 | 1 |
| **now** | **86** | 7 | 4 | 3 | **0** |
| people of the eighth round, before | 75 | 8 | 12 | 1 | 3 |
| **now** | **79** | 4 | 12 | 0 | **4** |
| ElevenLabs library, ninth round, before | 62 | 25 | 0 | 9 | 3 |
| **now** | **62** | 19 | 0 | 12 | **6** |
| the agent of Grok, ninth round, before | 25 | 50 | 0 | 19 | 6 |
| **now** | **25** | 38 | 0 | 31 | **6** |

![Answers about the recent voices, before the eighth round and now](voices-of-today.png)

**The voices of assistants give something back.** Two answers out of 32 for the library of ElevenLabs, and two out of 16 for the agent of Grok, are no longer right or probably right. This is few, but the training voices say the same: through a loudspeaker or in a video, the committees recognise 39 % of the windows of this library instead of 44, and 86 % of those of Grok instead of 92. ElevenLabs v4 gains instead, from 14 to 18 %. We do not know why. It is not that they were known by their tone, see above.

**People.** Our readers are accused in 8 answers out of 324 instead of 5, and 6 of them are about the same person. In the recorded talks, the only false alarm is gone. The accusations of the eighth round all concern one person, now in the four situations instead of three.

**Lessons.** They stay valid: they rest on the 512 numbers of the ear, which did not learn again. The machines that Max misses most often gain a little more from one sentence, from 23 to 61 % instead of from 25 to 58. When a machine is learnt while it speaks, 95 % of the answers are right when it speaks again, as before.

**The word "probably" is worth a little less.** On the recent voices, a probable answer is right 71 % of the time instead of 79.

### A machine learnt while it speaks: the examination of the tenth round

The rules, the conversations and the aims were written before ([PROTOCOL.md](../research/PROTOCOL.md)). The voices kept for the examinations of the eighth and ninth rounds, from which nothing was ever learnt, make 59 conversations like those of section 3: voices of ElevenLabs, OpenAI, Gemini, VoiceHub, Trelis, videos, and one with the agent of Grok. The application hears each of them as if "Listen and learn" had been pressed at the beginning.

**The first look.** Answers "sounds synthetic", in %. "Everything learnt" is what would happen if the application did not tell the voices apart:

| | Answers | Without the lesson | Everything learnt | With the lesson |
|---|---|---|---|---|
| the machine speaks for the first time | 489 | 66 | 87 | **73** |
| the machine speaks again | 221 | 76 | 94 | **95** |
| the person, before the machine has spoken | 365 | 1 | 34 | **3** |
| the person, afterwards | 154 | 24 | 55 | **34** |

1. *The voice learnt is the machine in at least 90 % of the conversations.* Reached: in 100 %.
2. *When the machine speaks again, at least 90 % of the answers are "sounds synthetic".* Reached: 95 %.
3. *The person is called synthetic at most 5 points more often than without the lesson, before as well as afterwards.* **Half reached**: +2.5 points before, +10.9 afterwards.
4. *A lesson of three sentences accuses at most 4 points more of the people heard through the same telephone, and still brings at least 20 points for the machines.* **Half reached**: +5.1 points and +31.8.

**What was wrong.** Without any lesson, the person who spoke after the machine was already called synthetic in 24 % of the answers. The answer about the machine stayed on the page for about two seconds, while somebody else was speaking. The lesson made this answer clearer, and the fault worse. Rule 6 of section 3 comes from there. Rule 4, the six windows of rule 3 instead of four, and the seconds of a lesson, which no longer count the silence around the voice, come from trials in the page. All were set on the conversations of the training. The protocol said that nothing would change after the examination: this promise was not kept.

**Now.** The same conversations were heard again, which is no longer an examination. The last two columns are the conversations of the training:

| | Answers | Without the lesson | Everything learnt | With the lesson | Training, without | Training, with |
|---|---|---|---|---|---|---|
| the machine speaks for the first time | 514 | 67 | 77 | **71** | 59 | 65 |
| the machine speaks again | 241 | 76 | 90 | **95** | 72 | 95 |
| the person, before the machine has spoken | 365 | 1 | 38 | **1** | 2 | 3 |
| the person, afterwards | 164 | 7 | 34 | **9** | 2 | 3 |

Before the machine has spoken, the person is accused no more often than without the lesson. Afterwards it is +1.6 points. In the training, the right voice was learnt in 97 % of the conversations.

**The first answer of a machine gains little.** The lesson is worth its time when the machine speaks again. While it is being learnt, 71 % of the answers are right instead of 67: a machine that sounds human must first speak for about six seconds. Of the 11 machines that were missed at first, 4 are known before the end of their first turn, 5.4 seconds after their first word in the middle. At the first look it was 8. Patience explains most of this: in the training, 14 of the 35 missed machines are known during their first turn, and 20 would be with four windows.

**In the page.** One of these conversations was played to the application as a microphone would: a person asks something for six seconds, the agent of Grok answers for six, then each speaks again. The first time, the page said "Probably synthetic" of this agent. The second time, without the lesson, it said "Probably real" and then "Sounds real". With the lesson, "Sounds synthetic" came two seconds after the agent had begun to speak again. In between, the person was "Sounds real" ([the picture](teach.jpg)). On this laptop, a recording of 34 seconds was learnt in 13.

### What the tenth round changes elsewhere

Rule 6 also works when nothing is taught, with Max only. The tables of the live answers were made again. There is still a single false alarm in 12 minutes of recorded talks. When someone else begins after a pause, the old answer goes away sooner, and the right one comes at the same time. Without a pause, it takes 4.0 seconds to recognise a person after a machine instead of 3.8, and 11 % of the 18 are not recognised within eight seconds instead of 6: one more. No other answer of Max changes for more than one recording, and the three other detectors do not have this rule.

### The voices of assistants: the examination of the ninth round

The rules, the clips and the aims were written before ([PROTOCOL.md](../research/PROTOCOL.md)). The clips go through the application, in the four situations of the eighth round: as they are, through the loudspeaker of our tests, in a video, and in a video played by this loudspeaker. "Before" is Max at the end of the eighth round. Answers at the end of the clip, in %:

| Four situations together | Answers | Right | Probably right | Not sure | Probably wrong | Wrong |
|---|---|---|---|---|---|---|
| ElevenLabs library, 8 voices never heard, before | 32 | 53 | 22 | 0 | 6 | 19 |
| **ElevenLabs library, 8 voices never heard, now** | 32 | **62** | 25 | 0 | 9 | **3** |
| the agent of Grok, 4 moments, before | 16 | 12 | 50 | 0 | 31 | 6 |
| **the agent of Grok, 4 moments, now** | 16 | **25** | 50 | 0 | 19 | **6** |
| voices sold by xAI, 8 voices, before | 32 | 91 | 9 | 0 | 0 | 0 |
| **voices sold by xAI, 8 voices, now** | 32 | **91** | 9 | 0 | 0 | **0** |

The voices sold by xAI were learnt this time, so each is judged by the committee that never met it. Right or probably right answers, before and now, in %:

| | As they are | Loudspeaker | Video | Video, loudspeaker |
|---|---|---|---|---|
| ElevenLabs library | 100, **100** | 62, **75** | 75, **100** | 62, **75** |
| the agent of Grok | 100, **100** | 25, **50** | 75, **100** | 50, **50** |

**So the person was right, and it is the loudspeaker.** As files, all these voices were already recognised. Through a loudspeaker, three of the eight ElevenLabs voices sounded real, and three also did in a video played by it. Now a single answer says so, and three more say "probably real". The agent of Grok only gets better by a little: four moments of one call are few, and nothing like them was in the training.

### Lessons

The 208 clips of the second examination, from which nothing was ever learnt, were played by four imagined telephones that had not been used before. Each engine that has several clips gave eight lessons: one of its clips is taught, then the other clips of this engine are judged, and all the people. This was done once in the ninth round. In the tenth one the start went up with the length of a lesson, so the three sentences were judged again: a second look. With the rule of before, the three columns "after" were 80, 83 and 8 % through the same telephone. Windows of 4 seconds called synthetic, before the lesson and after, in %:

| Through the same telephone | The machine taught, before | After | The machines missed most often, before | After | People, before | After |
|---|---|---|---|---|---|---|
| one sentence | 60 | **81** | 25 | **58** | 1 | **6** |
| three sentences | 45 | **77** | 30 | **78** | 1 | **6** |
| one sentence, and one of a person | 60 | **81** | 25 | **58** | 1 | **6** |
| four machines at once, one sentence each | 62 | **82** | 25 | **55** | 1 | **10** |

| Through another telephone | The machine taught, before | After | The machines missed most often, before | After | People, before | After |
|---|---|---|---|---|---|---|
| one sentence | 61 | **69** | 27 | **39** | 1 | **2** |
| three sentences | 49 | **64** | 36 | **59** | 1 | **3** |
| one sentence, and one of a person | 61 | **69** | 27 | **39** | 1 | **2** |
| four machines at once, one sentence each | 58 | **67** | 25 | **38** | 1 | **3** |

![What one sentence teaches, and what it costs](lessons.png)

"Missed most often" means recognised in less than half of the windows before the lesson: 9 engines out of 23. Three sentences could only be tried with the 6 engines that have enough clips, which is why the first column changes.

**One sentence already changes a lot for a machine that was missed, and three do more.** The gain is largest where it is needed. With another telephone, a little more than a third of it is left after one sentence, and about half after three: part of what is learnt is the telephone and the room. This is also what it costs: people heard through the same telephone go from 1 to 6 % of windows called synthetic, and to 10 % with four machines. Through another telephone they hardly move. Teaching one person as well changes almost nothing for the others.

**In the page.** In the ninth round, the agent of Grok, through the loudspeaker of our tests, was played to the application as a microphone would. It said "Probably synthetic". After nine seconds the voice was taught, and "Sounds synthetic" came less than a second later. With this lesson in place, a recording of people played by the same loudspeaker still "sounds real".

### What the ninth round changes elsewhere

The clips of the eighth round were judged again. They are no longer an examination, only a check. In %:

| Four situations together | Right | Probably right | Not sure | Probably wrong | Wrong |
|---|---|---|---|---|---|
| synthetic voices, eighth round | 86 | 7 | 4 | 3 | 0 |
| **synthetic voices, now** | **86** | 8 | 4 | 2 | **1** |
| of them, ElevenLabs v4, eighth round | 62 | 15 | 12 | 10 | 0 |
| **of them, ElevenLabs v4, now** | **58** | 19 | 12 | 6 | **4** |
| of them, Gemini 2.5 Pro, eighth round | 75 | 14 | 0 | 11 | 0 |
| **of them, Gemini 2.5 Pro, now** | **82** | 11 | 0 | 7 | **0** |
| people, eighth round | 75 | 8 | 12 | 0 | 4 |
| **people, now** | **75** | 8 | 12 | 1 | **3** |
| ReplayDF, synthetic, eighth round | 68 | 19 | 5 | 5 | 3 |
| **ReplayDF, synthetic, now** | **65** | 22 | 5 | 5 | **3** |
| ReplayDF, people, eighth round | 81 | 14 | 3 | 3 | 0 |
| **ReplayDF, people, now** | **84** | 8 | 3 | 5 | **0** |

And the older tests, errors in %:

| | Eighth round | Now | Difference, 95 % interval |
|---|---|---|---|
| Our voices, 12 conditions: Microsoft | 2.2 | 1.9 | -0.3 [-0.7 to +0.7] |
| Piper | 9.8 | 11.0 | +1.2 [-1.7 to +2.2] |
| Windows | 0.3 | 0.2 | -0.2 [-0.3 to +0.0] |
| copies | 4.5 | 5.1 | +0.6 [-1.2 to +1.1] |
| videos | 1.2 | 1.2 | +0.0 [-0.5 to +0.3] |
| First examination, three collections | 5.9 | 5.9 | +0.0 [-1.4 to +1.7] |
| Second examination, eight collections, clean | 1.7 | 1.7 | +0.0 [-0.6 to +2.1] |
| the same in 12 conditions | 6.1 | 6.5 | +0.4 [-0.1 to +1.3] |
| 12 conditions, one threshold for all | 7.5 | 8.1 | +0.6 [-0.3 to +1.2] |

Nothing moves by more than chance could explain. Four lines go up a little and two go down, and three of the 208 clean clips are now on the wrong side instead of two. In the 12 conditions, Max is no longer better than the first ten layers of Pellav2 (6.4 %). ElevenLabs v4 is recognised a little less well than before: two of its 48 answers now say "sounds real", where none did.

**Of the four aims, three are reached.**

1. *Voices of ElevenLabs through a loudspeaker or in a video: at most half as many "sounds real".* Reached: from 6 answers out of 24 to 1.
2. *At most 5 % of the people of the eighth round called synthetic.* Reached, with 3 %, and 1 % "probably synthetic". They are all about the same person.
3. *After one sentence, at least 20 points more for the machine, at most 4 points more of people accused.* Half reached: +21.1 points for the machines, and +5.4 for the people.
4. *On the older tests, at most one point more on average.* Reached.

### The voices of today: the examination of the eighth round

*In this part and in the next one, "now" means the end of the eighth round.*

The clips kept apart in section 2 were judged once, on 24 December 2026, when everything else was decided. They go through the application itself, with its cuts, its rules and its limits ([research/live.py](../research/live.py), `today`), and what counts is the answer at the end of the clip. Each one is heard in four situations: as it is; through the loudspeaker of our tests, which the training never used; in a video, under music and after Opus at 64 kbit/s; and in this video, played by that loudspeaker. "Before" is Max as the seventh round left it.

| Four situations together, in % | Answers | Right | Probably right | Not sure | Probably wrong | Wrong |
|---|---|---|---|---|---|---|
| synthetic voices, before | 256 | 52 | | 30 | | 18 |
| **synthetic voices, now** | 256 | **86** | 7 | 4 | 3 | **0** |
| people, before | 96 | 76 | | 22 | | 2 |
| **people, now** | 96 | **75** | 8 | 12 | 0 | **4** |
| ReplayDF, synthetic, before | 37 | 59 | | 35 | | 5 |
| **ReplayDF, synthetic, now** | 37 | **68** | 19 | 5 | 5 | **3** |
| ReplayDF, people, before | 37 | 70 | | 30 | | 0 |
| **ReplayDF, people, now** | 37 | **81** | 14 | 3 | 3 | **0** |

The clips of ReplayDF come out of real loudspeakers, recorded by real microphones. They are heard once, as they are.

An answer is now "probably real" or "probably synthetic" when the signs lean to one side without being clear. In this examination such an answer is right 81 % of the time, people and machines weighing the same.

Right answers, those that are only probable included, before and now, in % of the clips:

| | Clips | As they are | Loudspeaker | Video | Video, loudspeaker |
|---|---|---|---|---|---|
| ElevenLabs, 2 voices | 12 | 8, **92** | 0, **75** | 0, **75** | 0, **67** |
| GPT-4o, 4 voices | 8 | 88, **100** | 25, **100** | 62, **100** | 0, **100** |
| Gemini 2.5 Pro, 7 voices | 7 | 86, **100** | 0, **86** | 57, **100** | 0, **71** |
| Trelis, 9 engines | 9 | 100, **100** | 100, **100** | 100, **100** | 100, **100** |
| VoiceHub, 11 engines, 8 of them never met | 11 | 91, **91** | 55, **91** | 64, **91** | 27, **91** |
| Sora 2, sound of videos | 17 | 94, **100** | 59, **100** | 88, **100** | 29, **100** |
| people, YouTube and FLEURS | 24 | 75, **83** | 71, **83** | 79, **83** | 79, **83** |

Equal error rate, before and now: 9.5 and 1.7 % as they are, 19.0 and 4.8 % through the loudspeaker, 9.5 and 4.8 % in a video, 20.3 and 4.8 % for both, 9.4 and 6.2 % on ReplayDF.

**Two of the four models should not be used for these voices.** Compact and Large learnt nothing new. They were given the same clips afterwards, for comparison. In %, over the four situations:

| | Compact | Large | XL | Max |
|---|---|---|---|---|
| synthetic voices, right or probably right | 23 | 26 | 91 | **93** |
| synthetic voices, wrong or probably wrong | 45 | 43 | 3 | **3** |
| people, right or probably right | 62 | 64 | 80 | **83** |
| people, wrong or probably wrong | 7 | 11 | 6 | **4** |
| ReplayDF, synthetic, right or probably right | 3 | 3 | 41 | **86** |
| ReplayDF, people, right or probably right | 84 | 84 | 81 | **95** |

They recognise about one recent voice in four, take nearly half of them for people, and recognise almost none of those of ReplayDF. "Probably" was tried with them as well: on these clips, such an answer was right 44 and 50 % of the time, no better than a coin. So they do not say it, and the page warns whoever uses them. XL is close to Max on the computed loudspeaker, and far behind on the real ones of ReplayDF.

**What the person had seen is there.** Before this round, a recent voice played by a loudspeaker was recognised in 42 % of the cases, and in 27 % when it came from a video. One in three was then said to be real. There, ElevenLabs passed for a person nearly every time.

**Three of the four aims written beforehand are reached.**

1. *Recent engines: at most half as many "real", at most half as many "not sure".* Reached. "Real" goes from 18 to 0 %, or 3 % with "probably real". "Not sure" goes from 30 to 4 %.
2. *At most 5 % of people called synthetic.* Reached, with 4 %, but it was 2 % before. It is one person out of 24, a voice on YouTube, in the four situations. Three others speak too little for an answer, and are counted as "not sure".
3. *At most 15 % of errors on ReplayDF.* Reached, with 6.2 %.
4. *At most one point lost on the older tests.* Missed, see the next part.

**ElevenLabs stays the hardest.** 62 % of the answers are right, 15 % probably right, and 10 % say "probably real". Through a loudspeaker, one or two of the seven voices of Gemini also get "probably real".

**How soon the answer comes.** Half of these clips, those of ReplayDF included, get a first answer, clear or only probable, within 1.5 seconds of the first word:

| Seconds since the first word | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| synthetic: right, or probably right | 27 | 55 | 75 | 87 | 91 | 92 |
| synthetic: wrong, or probably wrong | 0 | 0 | 1 | 1 | 3 | 3 |
| people: right, or probably right | 29 | 48 | 65 | 77 | 82 | 83 |
| people: wrong, or probably wrong | 2 | 4 | 5 | 8 | 6 | 5 |

**In the page.** A person of this examination, then a GPT-4o voice, both in a video through the loudspeaker, were played to the application as a microphone would ([the picture](live.jpg)). "Probably real" came 2.9 seconds after the first word of the person and "Sounds real" after 4.0. "Sounds synthetic" came 1.9 seconds after the first word of the machine.

This examination is small: 64 synthetic clips and 24 of people, then 37 pairs of ReplayDF. The four situations are the same clips four times. The voices of the ChatGPT and Claude applications were not heard.

### The tests of before, made again

XL and Max learnt again, so the tests of the earlier rounds were made again ([research/again.py](../research/again.py)). The next parts of this section keep the tables of the day they were made, with the decisions of that day. This is what became of them. Errors in %:

| | XL, before | XL, now | Max, before | Max, now | Max: difference, 95 % interval |
|---|---|---|---|---|---|
| Our voices, 12 conditions: Microsoft | 5.8 | 6.6 | 3.2 | 2.2 | -1.0 [-2.6 to +0.5] |
| Piper | 16.4 | 18.0 | 10.0 | 9.8 | -0.2 [-5.1 to +4.5] |
| Windows | 1.4 | 1.5 | 0.2 | 0.3 | +0.2 [-0.5 to +0.3] |
| copies | 13.1 | 16.2 | 7.6 | 4.5 | -3.1 [-5.7 to +0.6] |
| videos | 4.1 | 3.7 | 2.6 | 1.2 | -1.4 [-2.7 to -0.1] |
| Second examination, eight collections, clean | 5.6 | 5.8 | 0.5 | 1.7 | +1.2 [+0.0 to +3.1] |
| the same in 12 conditions | 12.2 | 12.0 | 5.9 | 6.1 | +0.2 [-1.2 to +1.5] |
| 12 conditions, one threshold for all | 16.3 | 15.7 | 7.2 | 7.5 | +0.3 [-1.2 to +1.6] |
| **First examination, three collections** | 9.4 | 11.7 | 2.3 | **5.9** | **+3.6** [+0.6 to +7.6] |

**The fourth aim is missed.** It allowed one point. On the first examination the error of Max moves by +3.6 points, and the interval does not contain zero. Most of it comes from ODSS: two of its 21 readers are now called synthetic, where none was. The clean clips of the second one lose a little more than a point too: two of them out of 208 are on the wrong side, instead of one. In the 12 conditions almost nothing moves, and our own voices gain a little. The protocol said that nothing would be changed after the examination, and nothing was.

**The balance has moved.** Max now catches more synthetic voices, and accuses people a little more often. On the recordings of ten seconds of the older test, in 12 conditions:

| Answers of Max, in % | Before | Now |
|---|---|---|
| Microsoft voices recognised | 86 | 97 |
| videos recognised | 90 | 99 |
| Piper voices recognised | 55 | 56 |
| readers called real | 90 | 90 |
| readers called synthetic | 0 (1 answer out of 324) | 2 (6 out of 324) |
| talks called synthetic | 0 | 1 |

Four of these 6 accusations fall on the same reader, the one that Large and Compact already accused. In twelve minutes of recorded talks, with the random changes of sound of the training, Max now gives 2 false alarms, where it gave none.

**The first seconds** of 600 recordings, right / wrong answers of Max in %, clear ones only:

| | 1 s | 2 s | 3 s | 4 s | 6 s |
|---|---|---|---|---|---|
| before | 21 / 0.7 | 55 / 1.3 | 78 / 1.5 | 84 / 1.8 | 86 / 1.0 |
| **now** | 13 / 0.7 | 58 / 1.5 | 82 / 1.8 | 90 / 2.0 | 93 / 1.5 |

A real voice waits longer for a clear answer than before: after two seconds, 39 % of the people have it instead of 59. With "probably real" they are 59 %. The first answer, clear or only probable, comes after 1.1 seconds in the middle of these recordings.

### The second examination: eight collections, next to the best published detectors

*From here to the end of section 6, the numbers of XL and Max are those of the sixth and seventh rounds, before they learnt again. The parts above say what changed.*

208 clips, listed in section 2, were chosen by rules, then scored once, when Max was finished ([research/exam2.py](../research/exam2.py)). The rivals and the two aims were written before, in [PROTOCOL.md](../research/PROTOCOL.md).

The rivals come from the [Speech Anti-Spoofing Arena](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena), which tries detectors on 22 collections and publishes what they say of every clip. We took the five with the lowest average error, and the best one under 100 million numbers, Codecfake. Equal error rate in %, clean clips:

| Detector | ArAD | J-SPAW | EmoFake | DECRO | HABLA | PyAra | XMAD | InTheWild | Average of the eight | One threshold for all | Clips on the wrong side |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0 to 0] | 0.0 | 0 |
| [Pellav3](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav3) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0 to 0] | 0.9 | 0 |
| **Max** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 3.7 | 0.5 [0 to 1] | 2.0 | 1 |
| [Forensics-WavLM-Base](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Forensics-WavLM-Base) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.3 | 0.0 | 1.0 [0 to 3] | 2.0 | 2 |
| [Forensics-WavLM-OCSoftmax](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Forensics-WavLM-OCSoftmax) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 8.3 | 0.0 | 1.0 [0 to 3] | 1.8 | 2 |
| [tropa-voice-mini](https://huggingface.co/SpeechAntiSpoofingBenchmarks/tropa-voice-mini) | 8.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 [0 to 2] | 1.0 | 1 |
| [Codecfake, co-trained](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Codecfake-W2V2-AASIST-CoTrain) | 16.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 16.7 | 3.7 | 4.6 [2 to 8] | 4.0 | 7 |
| XL | 10.0 | 8.3 | 0.0 | 0.0 | 0.0 | 0.0 | 8.3 | 18.5 | 5.6 [2 to 9] | 11.0 | 10 |
| Large | 40.0 | 50.0 | 16.7 | 25.0 | 25.0 | 0.0 | 33.3 | 14.8 | 25.6 [18 to 32] | 30.3 | 37 |
| Compact | 40.0 | 50.0 | 16.7 | 25.0 | 33.3 | 16.7 | 33.3 | 20.0 | 29.4 [21 to 35] | 30.3 | 42 |
| AASIST, public weights | 33.3 | 50.0 | 16.7 | 50.0 | 33.3 | 33.3 | 41.7 | 37.0 | 36.9 [29 to 43] | 39.4 | 58 |

In brackets, the 95 % interval, obtained by drawing the clips again. The last column counts the clips, out of 208, that are on the wrong side of the best threshold of their collection. The published detectors heard whole clips, ours the first four seconds.

**The first aim is reached.** It was an average error at most 3 points above the lowest of the six published detectors. Max is 0.5 point above it. Six detectors make almost no mistake here, and their intervals overlap. With so few clips, nothing more can be said about their order.

![Error on the clean clips](clean.png)

The application is made for calls, rooms and noise. So the same clips went through the 12 conditions of section 2, for all the detectors that this laptop can run. Two published ones were added for this: the first ten layers of Pellav2, with their own decision, and Codecfake, with the first layers of XLS-R stored on 4 bits. On clean clips they make 0.8 and 5.0 % of errors, where the originals make 0.0 and 4.6 %. Average of the 12 conditions, in %:

| Detector | ArAD | J-SPAW | EmoFake | DECRO | HABLA | PyAra | XMAD | InTheWild | Average of the eight | One threshold for all |
|---|---|---|---|---|---|---|---|---|---|---|
| **Max** | 16.8 | 2.1 | 5.6 | 4.2 | 1.4 | 1.4 | 7.6 | 8.1 | 5.9 [3 to 7] | 7.2 |
| Pellav2, first ten layers | 8.6 | 2.1 | 10.4 | 8.3 | 2.8 | 2.1 | 4.9 | 11.9 | 6.4 [4 to 8] | 11.9 |
| XL | 25.6 | 11.8 | 6.9 | 9.0 | 9.0 | 1.4 | 16.0 | 17.7 | 12.2 [9 to 15] | 16.3 |
| Codecfake, co-trained | 30.1 | 1.4 | 6.9 | 14.6 | 9.0 | 13.2 | 25.0 | 9.6 | 13.7 [11 to 17] | 22.9 |
| Large | 36.5 | 48.6 | 28.5 | 24.3 | 37.5 | 6.3 | 41.0 | 27.4 | 31.3 [26 to 36] | 33.8 |
| Compact | 36.1 | 48.6 | 25.7 | 27.1 | 38.9 | 16.7 | 43.1 | 26.4 | 32.8 [28 to 39] | 35.5 |
| AASIST, public weights | 37.9 | 47.2 | 30.6 | 34.7 | 40.3 | 43.1 | 45.1 | 49.1 | 41.0 [36 to 46] | 42.7 |

**The second aim is reached against two detectors out of three.** It was a lower average error than each published detector that runs here, with a 95 % interval of the difference that excludes zero. Compared with Codecfake, the error of Max moves by -7.8 points (-11.4 to -5.4), and compared with AASIST by -35.1 (-40.6 to -29.7). Compared with the ten layers of Pellav2, it only moves by -0.5 (-2.7 to +1.2): this may be chance. What the whole Pellav2 or Pellav3 would do in these conditions is not known; they are too heavy for this laptop.

An application does not know where a voice comes from, nor what changed its sound. With one threshold for all the collections and conditions, the difference with the ten layers of Pellav2 becomes clear: -4.8 points (-6.1 to -2.7). Section 5 looks closer. Compared with XL, the error of Max moves by -6.3 points on average (-9.3 to -4.2), and by -9.2 with one threshold (-11.4 to -6.6).

One collection goes the other way. On ArAD, real voices converted into others in Arabic, Max makes 16.8 % of errors and the ten layers of Pellav2 8.6 %.

Average of the eight collections in each condition, in %:

| | Max | Pellav2, ten layers | XL | Codecfake |
|---|---|---|---|---|
| clean | 0.5 | 0.8 | 5.6 | 5.0 |
| same codecs | 1.7 | 0.5 | 5.6 | 6.1 |
| noise 20 dB | 3.6 | 2.9 | 7.1 | 9.8 |
| noise 10 dB | 4.6 | 3.6 | 13.5 | 15.6 |
| voices 15 dB | 4.1 | 4.4 | 10.2 | 12.0 |
| music 10 dB | 4.8 | 5.3 | 10.2 | 18.3 |
| echo | 11.7 | 15.8 | 18.5 | 18.1 |
| MP3 | 3.6 | 1.7 | 8.5 | 7.8 |
| telephone | 5.4 | 5.3 | 10.6 | 8.2 |
| Opus | 1.7 | 0.8 | 10.2 | 10.0 |
| loudspeaker | 9.7 | 12.3 | 20.9 | 17.6 |
| speed | 19.4 | 23.1 | 25.0 | 36.5 |

An accelerated voice is the hardest for all four: changing the speed without changing the pitch takes a voice apart and builds it again, as a synthesiser would (see section 6).

With the thresholds of the application, set on training voices only, one window of four seconds is called, in % real / not sure / synthetic:

| | Real clips, XL | Real clips, Max | Synthetic clips, XL | Synthetic clips, Max |
|---|---|---|---|---|
| clean | 76 / 24 / 0 | 96 / 4 / 0 | 4 / 23 / 73 | 2 / 8 / 90 |
| 12 conditions | 60 / 37 / 3 | 88 / 10 / 2 | 7 / 33 / 60 | 4 / 24 / 72 |

Max is "not sure" less often than XL, and wrong less often too.

Two reservations. There are about 12 clips of each kind in a collection, enough to tell Max from XL, not to rank detectors that are almost never wrong. And nobody but its author knows the training voices of Pellav2. The Arena warns that J-SPAW may be one of its sources, since its scores are perfect there. Without this collection the averages of the 12 conditions become 6.4 % for Max and 7.0 % for the ten layers, 12.2 % for XL, which has no such doubt. It could be true of the seven others too.

### The first examination: three collections, next to two large detectors

It was made for XL, in the fifth round: 165 clips of three other public collections, chosen by rules, then scored once ([research/exam.py](../research/exam.py)). Three of them had less than half a second of speech and were set aside by the rule used for the training: 162 remain. They are compared with what the Arena publishes for two large detectors, the [AntiDeepfake](https://arxiv.org/abs/2506.21090) models. The three collections are not in the list of those that taught them. Equal error rate in %, whole clips:

| Detector | Numbers inside | InTheWild | ODSS | DeepVoice | Average of the three | One threshold for all |
|---|---|---|---|---|---|---|
| AASIST, public weights | 0.3 million | 38.8 | 47.6 | 45.0 | 43.8 [36 to 53] | 43.3 |
| Compact | 5 million | 22.4 | 31.8 | 40.9 | 31.7 [24 to 41] | 31.9 |
| Large | 39 million | 17.9 | 28.6 | 36.4 | 27.6 [22 to 37] | 29.2 |
| **XL** | 101 million | 3.6 | 9.5 | 15.0 | 9.4 [5 to 17] | 13.9 |
| Wav2Vec2-Small-AntiDeepfake | 95 million | 2.0 | 4.8 | 16.8 | 7.9 [4 to 13] | 13.9 |
| MMS-300M-AntiDeepfake | 300 million | 0.0 | 9.1 | 6.9 | 5.3 [2 to 9] | 4.2 |
| Max, as an indication | 246 million | 2.0 | 4.8 | 0.0 | 2.3 [0 to 5] | 4.4 |

For Max this is no longer an examination: what Pellav2 says of these clips had been looked at before its ear was chosen. The line shows what its second ear changes, no more.

![Error on the three collections of the first examination](first-examination.png)

On the whole of these collections, the published errors are 11.3 % on average for [the smaller one](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Wav2Vec2-Small-AntiDeepfake) and 5.6 % for [the larger one](https://huggingface.co/SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake), so these clips are rather easy for the first.

The aim written beforehand was to come within 3 points of the smaller published detector. XL does it: the difference is +1.5 points on average. Its 95 % interval goes from -5.1 to +9.9, so these clips cannot tell which of the two is better. MMS-300M is still ahead. The difference is +4.0 points on average, and +9.7 (+4.2 to +15.7) when one threshold serves for the three collections. Compared with Large, the error of XL moves by -18.2 points (-27.8 to -10.0).

The means are not the same. The published detectors were trained on [56,000 hours of real speech and 18,000 hours of artificial speech](https://arxiv.org/abs/2506.21090), in more than a hundred languages. The decision of XL learnt in about a minute, on the processor of a laptop, from what its ear had heard of the voices of section 2. This ear is borrowed: it comes from the same family of networks as theirs, and had learnt to listen from 436,000 hours of speech.

With the thresholds of the application, set on training voices only, the same clips are called, in % real / not sure / synthetic:

| | Real clips, Large | Real clips, XL | Synthetic clips, Large | Synthetic clips, XL |
|---|---|---|---|---|
| InTheWild, public figures | 94 / 6 / 0 | 90 / 8 / 2 | 43 / 29 / 29 | 0 / 39 / 61 |
| ODSS, three languages | 33 / 38 / 29 | 43 / 48 / 10 | 9 / 27 / 64 | 0 / 36 / 64 |
| DeepVoice, converted voices | 95 / 5 / 0 | 90 / 10 / 0 | 91 / 9 / 0 | 27 / 64 / 9 |
| All | 80 / 13 / 7 | 79 / 18 / 3 | 47 / 22 / 31 | 8 / 46 / 46 |

This is what changes for the user. Large took 47 % of these synthetic clips for real voices; XL takes 8 %, all of them converted voices. XL is also "not sure" twice as often in front of a synthetic clip. A conversion keeps the breath, the rhythm and the words of a person, and only changes the sound of the voice: 9 % of these are called synthetic.

### Voices never heard, engines known

Equal error rate in %, average of the 12 conditions, windows of 4 seconds:

| Detector | Microsoft | Piper | Windows | Videos | Copies |
|---|---|---|---|---|---|
| AASIST, public weights | 39.1 [31 to 47] | 32.3 | 15.2 | 54.6 | 34.1 |
| wav2vec 2.0, public weights | 31.1 [26 to 37] | 35.7 | 26.1 | 27.6 | 21.5 |
| Network trained from zero (third round) | 18.8 [12 to 26] | 27.3 | 16.0 | 17.4 | 15.6 |
| wav2vec 2.0, new decision (third round) | 6.8 [4 to 10] | 19.1 | 4.2 | 4.4 | 10.8 |
| **Compact** | 4.9 [3 to 7] | 12.2 | 9.7 | 6.0 | 12.7 |
| **Large** | 3.3 [2 to 5] | 11.6 | 3.6 | 3.2 | 9.0 |
| **XL** | 5.8 [3 to 9] | 16.4 | 1.4 | 4.1 | 13.1 |
| **Max** | 3.2 [1 to 5] | 10.0 | 0.2 | 2.6 | 7.6 |

In brackets, the 95 % interval, obtained by drawing whole voices again.

![Error of the detectors on voices never heard](comparison.png)

What the fourth round gained, on the same voices: compared with the large detector of the third round, the error of Large moves by -3.5 points on Microsoft voices (95 % interval: -5.9 to -1.3) and by -7.4 on Piper (-13.8 to -1.7). On the three other sets it is also lower, but the interval contains zero. Compared with the network it replaces, the error of Compact moves by -13.8 points on Microsoft voices (-20.2 to -7.7) and by -15.1 on Piper (-30.9 to -4.6).

The fifth round gained nothing here. Compared with Large, the error of XL moves by +2.5 points on Microsoft voices (-0.3 to +5.9), +4.8 on Piper (-4.1 to +12.4) and -2.3 on Windows voices (-4.7 to +0.5). Every interval contains zero. Large was made for these engines, XL for the ones it does not know.

The sixth round gained on the five sets. Compared with XL, the error of Max moves by -2.5 points on Microsoft voices (-5.1 to -0.6), -6.5 on Piper (-12.3 to -0.4), -1.2 on Windows voices (-2.4 to -0.2), -1.5 on the videos (-3.7 to -0.1) and -5.6 on the copies (-10.3 to -2.3). No interval contains zero. On Microsoft voices this only brings it back to the level of Large.

An application does not know the condition it is in. With a single threshold for all of them, the error on Microsoft voices goes from 4.9 to 7.5 % for Compact, from 3.3 to 5.1 % for Large, from 5.8 to 7.8 % for XL and from 3.2 to 4.5 % for Max.

Piper stays the hardest engine. Its 11 voices are uneven: in the application, Large calls 8 of them synthetic in at least 8 conditions out of 12, and 2 almost never. There are only 7 or 8 short clips of Piper in each training.

![Error by condition](conditions.png)

The public wav2vec 2.0 detector does well on clean sound (11 %), loses it with a light noise (43 %) and is worse than chance with echo (56 %). Compact loses most through the loudspeaker (17 %), a condition it never met in training, and over other voices (12 %). Large stays between 0 and 10 %. XL holds through the loudspeaker (6 %), but a strong noise takes it to 15 %, more than the two others. Max stays between 0 and 10 %; the accelerated voice (10 %) and the loudspeaker (9 %) are its worst cases, and noise at 10 dB costs it 5 %. On clean sound Compact, Large and Max make no mistake on these 57 voices, which does not mean that they never do.

Could they be recognising the file format of each source instead of the synthesis? Readers come from MP3 files and Microsoft voices too, with other settings. After a heavy MP3, telephone or Opus compression applied to both classes, little is left of the first format, and the error stays at 0, 2 and 2 % for Compact, 0, 0 and 0 % for Large, 2, 2 and 2 % for XL, and 0, 0 and 0 % for Max.

### In the application

After about six seconds of speech, the answer comes from the average of several windows, and can be "not sure". What is said before that is measured in the next part. The thresholds are set on training voices, each scored by a committee that had not heard it, so that at most 5 % of the windows of one kind pass for the other. For XL and Max, the voices of the ten collections count as much as ours.

![Answers of the application](verdicts.png)

The figure is for Max. In % of the clips called real, not sure and synthetic, over the 12 conditions:

| | Compact | Large | XL | Max |
|---|---|---|---|---|
| 27 readers | 84 / 14 / 3 | 85 / 11 / 4 | 78 / 21 / 1 | 90 / 10 / 0 |
| 4 talks | 80 / 18 / 2 | 84 / 13 / 2 | 84 / 16 / 0 | 89 / 11 / 0 |
| 30 Microsoft voices | 1 / 6 / 93 | 2 / 5 / 94 | 0 / 22 / 78 | 1 / 13 / 86 |
| videos | 1 / 9 / 90 | 0 / 3 / 97 | 0 / 16 / 84 | 0 / 10 / 90 |
| 6 older Windows voices | 6 / 16 / 78 | 3 / 3 / 94 | 0 / 3 / 97 | 0 / 0 / 100 |
| 11 Piper voices | 12 / 17 / 70 | 16 / 13 / 71 | 11 / 41 / 48 | 13 / 33 / 55 |

Max is the best of the four for human voices. It recognises 90 % of the readers, and 1 of its 324 answers is a wrong accusation. XL has 3, Compact 9 and Large 12. For Microsoft voices it stands between XL and Large: 86 % are recognised, against 78 and 94. On clean sound it calls the 27 readers real and the 30 Microsoft voices synthetic, without a doubt.

It is not perfect. Out of 360 answers about Microsoft voices, two say "real": the same Egyptian voice, with a strong noise and with music. The accelerated readers get a "not sure" in 41 % of the cases, and the only reader who is accused is one of them. Piper remains the weak engine: 55 % of its voices are recognised, 13 % pass for a person. Its voices are uneven: 6 out of 11 are called synthetic in at least 8 conditions out of 12, and 3 never.

The three others show what the thresholds do. XL is almost as careful as Max but pays for it with doubt: it is "not sure" of 21 % of the readers and 22 % of the Microsoft voices, where Large hesitates over 11 and 5 %. The ten collections are harder to judge than our own voices, and keeping the mistakes on both under 5 % puts the two thresholds further apart. If our own voices had set them alone, as they do for Compact and Large, XL would answer almost like Large: 86 / 10 / 4 for the readers, 0 / 6 / 94 for the Microsoft voices, and 14 accusations instead of 3. Max would lose less: 93 / 6 / 1 and 1 / 3 / 96, with 3 accusations.

The accusations of Compact and Large are not spread evenly. They fall, for Large, on 3 readers out of 27, and **the same person is accused by Large in 7 conditions out of 12, and by Compact in 5.** We did not find why: this voice has an ordinary level, ordinary pauses and ordinary frequencies. XL is "not sure" of it in the 12 conditions. Max calls it real in 10 of them and is "not sure" in the two others. With a weaker ear, someone whose voice or microphone resembles a synthesiser may never get a clear answer.

### From the first second

Until the sixth round the application waited for three windows of four seconds, so its first answer came after about six seconds. A voice that begins is now also scored alone, after 1, 1.5, 2, 2.5, 3 and 3.5 seconds, and a short sound must give clearer signs to get an answer. The limits for one, two and three seconds were set on training voices, so that each look adds at most 0.5 % of wrong answers. Nothing was learnt again. Once there are three windows of four seconds, their average and the usual limits decide, exactly as before.

![Right and wrong answers during the first seconds](first-seconds.png)

The 150 recordings of the table above were played from their first word, each in four of the 12 conditions. Right / wrong answers of Max in %, the rest being "not sure" or no answer yet:

| | 1 s | 1.5 s | 2 s | 3 s | 4 s | 6 s |
|---|---|---|---|---|---|---|
| Rules of before, all voices | 0 / 0.0 | 0 / 0.0 | 0 / 0.0 | 0 / 0.0 | 0 / 0.0 | 80 / 0.3 |
| **New rules, all voices** | **21 / 0.7** | **43 / 1.2** | **55 / 1.3** | **78 / 1.5** | **84 / 1.8** | **86 / 1.0** |
| readers | 11 / 0.0 | 35 / 1.9 | 60 / 1.9 | 74 / 0.0 | 86 / 0.9 | 90 / 0.0 |
| talks | 11 / 0.0 | 38 / 0.0 | 58 / 1.1 | 76 / 1.1 | 84 / 1.1 | 89 / 0.0 |
| Microsoft voices | 31 / 0.0 | 36 / 0.0 | 42 / 0.0 | 80 / 0.0 | 88 / 0.0 | 87 / 0.0 |
| videos | 21 / 0.0 | 51 / 0.0 | 59 / 0.0 | 81 / 0.0 | 85 / 0.0 | 88 / 0.0 |
| older Windows voices | 48 / 0.0 | 79 / 0.0 | 94 / 0.0 | 100 / 0.0 | 100 / 0.0 | 100 / 0.0 |
| Piper voices | 2 / 9.1 | 14 / 11.4 | 14 / 11.4 | 41 / 18.2 | 50 / 20.5 | 55 / 13.6 |

**Three seconds now do what took six.** The first answer comes after 2.0 seconds in the middle of the recordings, instead of 6.0. After three seconds 78 % of them have the right answer, almost as many as after six with the rules of before (80 %), and after four seconds there are more (84 %).

**The price is a few wrong answers.** The first one is wrong for 13 recordings out of 600, instead of 2. Nine of them are Piper voices, the weak engine; four of these sentences are too short for three whole windows, and the application used to say nothing about them. In the four others a real person is called synthetic for a moment. Seven seconds after the first word, the application says "real" for three of them and "not sure" for the last one.

**A clean sound is enough very soon, a damaged one takes longer.** Each line holds 50 recordings:

| Sound | Right / wrong after 2 s | after 3 s | First answer, middle |
|---|---|---|---|
| clean | 82 / 0.0 | 96 / 0.0 | 1.1 s |
| both classes through the same codecs | 78 / 2.0 | 94 / 2.0 | 1.1 s |
| MP3 at 25 kbit/s | 76 / 4.0 | 94 / 2.0 | 1.1 s |
| Opus at 15 kbit/s | 70 / 0.0 | 88 / 0.0 | 1.1 s |
| white noise, 20 dB | 64 / 0.0 | 88 / 0.0 | 1.6 s |
| telephone | 56 / 0.0 | 80 / 0.0 | 2.0 s |
| background voices, 15 dB | 52 / 2.0 | 76 / 2.0 | 2.0 s |
| speed changed by 15 % | 46 / 2.0 | 74 / 2.0 | 2.1 s |
| small loudspeaker | 38 / 4.0 | 62 / 4.0 | 2.5 s |
| echo | 32 / 0.0 | 66 / 2.0 | 2.6 s |
| music, 10 dB | 36 / 0.0 | 56 / 0.0 | 2.8 s |
| white noise, 10 dB | 32 / 2.0 | 56 / 4.0 | 3.0 s |

The same recordings with the four detectors, in the 12 conditions together:

| | 1.5 s | 2 s | 3 s | 6 s | 6 s, before | First answer, middle | First answer wrong | before |
|---|---|---|---|---|---|---|---|---|
| Compact | 39 / 1.5 | 52 / 2.0 | 70 / 2.7 | 85 / 3.5 | 77 / 2.2 | 2.0 s | 4.7 % | 2.2 % |
| Large | 46 / 2.0 | 59 / 2.7 | 78 / 3.5 | 90 / 3.8 | 82 / 2.8 | 1.6 s | 5.8 % | 2.8 % |
| XL | 30 / 0.8 | 39 / 1.0 | 58 / 1.7 | 77 / 1.8 | 71 / 1.2 | 2.5 s | 2.2 % | 1.2 % |
| Max | 43 / 1.2 | 55 / 1.3 | 78 / 1.5 | 86 / 1.0 | 80 / 0.3 | 2.0 s | 2.2 % | 0.3 % |

**When somebody else speaks.** In 72 streams a reader gives way to a synthetic voice, or the opposite. Seconds between the first word of the new voice and the first right answer about it, in the middle of each group, for Max:

| | Rules of before | New rules |
|---|---|---|
| all 72 | 6.0 | **2.8** |
| to a synthetic voice, after a pause of 1.5 s | 5.4 | 2.3 |
| to a synthetic voice, without a pause | 7.0 | 3.8 |
| to a real voice, after a pause of 1.5 s | 5.4 | 1.5 |
| to a real voice, without a pause | 6.0 | 3.7 |

After a pause, the new voice is judged alone from its first second. Without one, nothing says that somebody else has begun, and the answer changes with the first window of four seconds that clearly says the opposite. In 8 % of the changes the new voice is not recognised during the eight seconds that it lasts, instead of 15.

**In the page.** One stream was played to the application as a microphone would, with Max on the processor: a reader, a silence, then a synthetic voice. "Sounds real" came less than 1.4 seconds after the first voice began, "Sounds synthetic" less than 1.4 seconds after the second one, where the former rules needed about five. The calculation takes 0.1 second of it for one second of sound, and 0.35 for four.

**In a long call.** Judging short sounds could give more false alarms. Over 12 minutes of recorded talks by four people, with the random changes of sound of the training, Max never said "synthetic", with the rules of before or with the new ones. It said "real" 95 % of the time instead of 90.

**Voices of other laboratories.** The 208 clips of the second examination were played in the same way, clean, then each in one of the 11 other conditions, in turn. They last four seconds, so the former rules would have said nothing. Right / wrong answers of Max in %:

| | 1.5 s | 2 s | 3 s | 4 s | The whole window, usual limits | First answer, middle |
|---|---|---|---|---|---|---|
| 109 clips of people, clean | 84 / 0.0 | 94 / 0.0 | 97 / 0.0 | 98 / 0.0 | 91 / 0.0 | 1.0 s |
| 99 synthetic clips, clean | 72 / 0.0 | 78 / 0.0 | 92 / 1.0 | 93 / 1.0 | 85 / 2.0 | 1.0 s |
| the same clips of people, in another condition | 61 / 0.9 | 79 / 0.9 | 87 / 0.9 | 88 / 0.9 | 83 / 0.9 | 1.5 s |
| the same synthetic clips, in another condition | 47 / 1.0 | 55 / 1.0 | 71 / 3.0 | 78 / 5.1 | 72 / 2.0 | 2.0 s |

On clean clips the answer is there after one second in the middle, and 95 % of them have the right one after three. In another condition they are 79 %, and one synthetic clip in twenty is first called real. The limits had been set on training voices, and they hold here for people.

**When words are far apart.** A recording of isolated words may never fill half of a window of four seconds with speech. It used to get no answer. It is now judged on its short windows, each counted for what it is worth alone. If the 600 recordings had only these, the final answer of Max would be right for 72 % of the real voices and 70 % of the synthetic ones, and wrong for 0.0 and 2.0 %.

**After ten seconds, nothing is lost.** The 1,800 recordings of up to ten seconds were judged again. With Max, no kind of voice has fewer right answers or more wrong ones. The Microsoft voices go from 86.1 to 86.4 % of right answers and the videos from 88.7 to 89.6, because a synthetic passage can now be seen in three windows in a row, where it took five. Adding the short windows changes the verdict of 5 of the 600 recordings above: one synthetic voice is recognised instead of "not sure", and a talk full of pauses, which had no answer in four conditions, gets "real" once and "not sure" three times. The three other detectors pay for the same gain with a few accusations. Readers called synthetic, before and now: 0.3 and 0.9 % with XL, 3.7 and 3.7 % with Large, 2.2 and 2.8 % with Compact.

### An engine left out of the training

The same training again, with one engine left out completely, then tested on it. In brackets, the error when other voices of the engine are in the training:

| Engine left out | Compact | Large | XL | Max | XL against Large | Max against XL |
|---|---|---|---|---|---|---|
| Microsoft | 31.2 (4.9) | 28.4 (3.3) | 14.6 (5.8) | **7.2** (3.2) | -13.8 [-22.2 to -7.2] | -7.4 [-11.3 to -3.0] |
| Piper | 17.3 (12.2) | 17.2 (11.6) | 22.7 (16.4) | **11.6** (10.0) | +5.5 [-10.6 to +16.8] | -11.1 [-17.3 to -4.8] |
| Windows, older | 23.0 (9.7) | 15.9 (3.6) | 2.5 (1.4) | **0.2** (0.2) | -13.3 [-21.8 to -2.6] | -2.4 [-3.9 to -0.8] |
| Copies made here (see below) | 46.0 (12.7) | 43.8 (9.0) | 25.9 (13.1) | **12.7** (7.6) | -17.9 [-28.1 to -10.2] | -13.3 [-16.5 to -8.0] |

![Error on an engine left out](unknown.png)

The fourth round had this as its first aim, and failed: compared with the third, Large moves by -1.7 points on Microsoft voices (-5.7 to +2.7). A second network, a second way of deciding, more varied fakes and other ways of learning made the detector better at what it had met, not at what it had not. We wrote then that more engines in the training would probably be needed.

The fifth round brought them. The error is halved on Microsoft voices, and small on the older Windows ones. Piper is the exception, although its voices are made by [VITS](https://arxiv.org/abs/2106.06103) networks and so are those of several of the 140 systems. It is a small engine with uneven voices, 11 of them here, and the interval is wide. The copies are no longer a real test for XL: some clips of the ten collections were rebuilt by the same three methods.

With a second ear the error is halved once more, on Piper too. But the question is no longer quite the same: the engine was left out of our decision, and nobody can say whether it was in the training of Pellav2.

This is also the fair comparison with the two public detectors of the first rounds, since we do not know whether they met these voices: 14.6 % on Microsoft voices for XL, against 31.1 and 39.1 %. Compact and Large were hardly better than them. For XL, whose ear never learnt what is synthetic, one doubt remains: two of the ten collections, both of ASVspoof, only give their systems a number. None of the names given by the others is Microsoft, Piper or Windows.

The network trained from zero was trained once more in the same way, without Microsoft voices, and judged on the 9 readers it had not heard. It makes 42 % of errors, close to chance. On the same voices Compact and Large both make 21 %.

### A kind of recording left out of the training

The same question can be asked for real voices: what about a microphone, a room or a way of speaking that the training did not contain? In %, against Microsoft voices, with the normal training in brackets:

| Left out of the training, then judged | Compact | Large | XL | Max |
|---|---|---|---|---|
| the talks | 16.0 (6.1) | 12.3 (3.1) | 5.2 (1.5) | 2.5 (0.7) |
| the readers | 15.7 (4.9) | 15.4 (3.3) | 9.2 (5.8) | 5.5 (3.2) |

When the readers are left out, Compact and Large only have the talks to learn what a real voice is. XL and Max also have the 108 real clips of the ten collections. A new kind of recording is a risk too, this time of accusing a real person. Here the new clips help: the error of Large grows by 9 to 12 points, the error of XL by 3 or 4, the error of Max by about 2.

### Nineteen recordings, one by one

[SONAR](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/SONAR) is a public collection of recent synthesisers. Nine of its clips were fetched during the third round and scored again at the end of each round: five synthetic voices and four real ones. Each lasts 4 seconds, so the answer rests on a single window. Nothing was changed because of them.

| Clip | Compact | Large | XL | Max |
|---|---|---|---|---|
| VALL-E | synthetic | synthetic | synthetic | synthetic |
| OpenAI, voice alloy | synthetic | synthetic | synthetic | synthetic |
| XTTS | **real** | not sure | synthetic | synthetic |
| VoiceBox | not sure | **real** | not sure | not sure |
| FlashSpeech | **real** | **real** | not sure | not sure |
| four real voices | 4 real | 4 real | 3 real, 1 not sure | 4 real |

These are the answers of today. Max recognises three synthetic voices out of five, like XL, and takes none for a person. Until the tenth round it also recognised VoiceBox. Compact and Large take two for a person. XL and Max had met VALL-E and XTTS, or versions of them, in three of the ten collections. As far as their names tell, the three others are new to our training. All five are new to Compact and Large. The four real voices are an easy case: their names are those of LibriTTS, a collection made from LibriVox like our readers. Nine clips are an example, not a measure. Twelve were planned, and the limit on downloads stopped the list.

Another source of human voices was found on the laptop: the audio examples of MATLAB, recorded by others at 8 to 44 kHz. The ten files whose name announces a voice and which last at least five seconds were listed first, in the fourth round. They are scored again at the end of each round, like the nine others.

| Recording | Compact | Large | XL | Max |
|---|---|---|---|---|
| Rainbow, 114 s at 8 kHz | real | real | real | real |
| Rainbow, the same with noise | **partly synthetic** | **synthetic** | not sure | real |
| MaleVolumeUp | real | real | real | real |
| MusicAndSpeech | real | real | real | real |
| NoisySpeech | not sure | real | not sure | real |
| SpeechDFT, 8 kHz | not sure | not sure | real | real |
| MultipleSpeakers, 8 kHz, several people at once | not sure | **synthetic** | **synthetic** | not sure |
| FemaleVolumeUp | real | real | real | real |
| Counting, Hey | not enough speech | not enough speech | not enough speech | not enough speech |

Out of the eight recordings that get an answer, Max recognises seven and is not sure of the last one. Compact accuses a real person in one, Large in two, XL in one and Max in none. The two hard ones are at 8 kHz with something else on top: noise, or other people speaking. Noise and telephone sound were each tested alone, not together.

## 5. What we learnt about the traces

### A larger ear and more voices do not help at the same place

![What each step gives](steps.png)

Between Large and XL two things change, so they were separated, on training voices. With the network of XL and the voices of Large, the error on a collection left out goes from 37.8 to 23.1 %, but on an engine left out it hardly moves, from 25.5 to 24.7 %. With clips of ten more collections, they become 20.2 and 15.9 %.

320 clips of a few seconds are enough for this. It is not the amount of sound that was missing, but the number of ways to make a voice.

### They are in the first layers

![Error by layer](layers.png)

wav2vec 2.0 has 12 layers. A decision that only sees one of them makes the fewest mistakes with layers 2 and 3 (about 16 % on Microsoft voices) and more than twice as many with the last one (34 %). The public wav2vec 2.0 detector decides from the last one. The last layers are known to follow what is said; the first ones still hold the grain of the sound.

Whisper says the same thing, more clearly. With a decision that sees one of its layers, the mark of section 3 is 28.3 % at the entrance, 24.3 % after the first layer, then 27.1, 32.6, 35.2, 40.0 and 45.5 % after the sixth. Two networks trained by different people for different purposes agree: the deeper the layer, the less it keeps of how a voice was made. XLS-R, much larger, has its best layers further in: on a collection never met, a decision that sees one of its layers makes 30.9 % of errors with the third, then 26.2, 22.2, 20.3 with the sixth and 21.6 with the seventh. The next ones, up to 24, were not fetched. As a consequence, Large throws away nine of the twelve layers of wav2vec 2.0, and Compact five of the six layers of the ear of Whisper and its whole writing half.

Pellav2, trained to recognise synthetic voices, agrees too. A decision learnt here that sees one of its layers gets a mark of 31.3 % with the first, then 26.1 and 16.9, and from 12.5 to 13.7 % with the fourth to the eighth, where XL gets 17.2. One layer of it, a sixth of the way in, does better than the whole of XL.

### A borrowed ear, a decision made here

What does the decision made here add to an ear that others had trained for the same purpose? On training voices, a lot. With its own decision, Pellav2 cut after ten layers gets the same mark as XL, 17.2 %. Six of its layers with a decision learnt here get 12.3 %. The ear is the same, only the last step changed.

On the second examination, the gain is a steadier scale. When each collection and each condition has its own threshold, the two are close: 5.9 and 6.4 % of errors. With a single one, they are not: 7.2 and 11.9 %. For Pellav2, the best threshold moves with the sound: from one condition to another, its standard deviation is 0.33 times the distance between real and synthetic voices. For Max it is 0.11, for XL 0.16 and for Codecfake 0.49.

The reason was not isolated. Our decision learnt from windows that went through noise, rooms and codecs, real and synthetic alike, and it gives more weight to what differs from one recording to another. The result matters more than the last point of error: an application has one threshold, and does not know where it is.

### The ear hears more than the decision uses

Before a lesson, Max recognised 25 % of the windows of the 9 machines that it missed most often. After one sentence it is 58 %. Nothing was trained in between: the ear is the same, and so is the decision. What gave these machines away was therefore already in the numbers that the decision receives, and it did not use it.

Our reading: a decision keeps the directions that the engines of its training share, and lets go of those that a single engine has for itself. A new engine that is missed is not always one that leaves no trace. It may leave a trace that nobody has pointed at yet.

The same numbers say who is speaking. When a person and a machine take turns in front of the same microphone, the change is noticed after one second 90 % of the time, with no other network. These numbers were chosen to give more weight to the machine and less to what changes from one person to another. Two people would probably be harder to tell apart, and this was not measured.

### Fakes made at home do not prepare for real ones

The first plan was to train without any synthetic voice: take real recordings apart, build them again, and learn the difference. The two versions share speaker, words and room, so nothing else can serve as a shortcut. Three methods were used: a small neural vocoder (HiFi-GAN V2), a phase guessed from the spectrum (Griffin-Lim) and a classic source and filter vocoder.

Large learns to recognise these copies very well, with 4 % of error, and nothing else: 55 % on Microsoft voices and 60 % on Piper, no better than chance. Added to the synthetic voices, the copies change little: 4.1 % without them on Microsoft voices, 3.3 % with them. This is a negative result for these three vocoders, which are small or old. Newer ones could behave differently.

The fifth round says it once more. The real clips of the ten collections were rebuilt by the same three methods and added to the training of XL: the error on a collection never met went from 20.2 to 20.4 %, and on an engine left out from 15.9 to 16.8 %. They were not kept.

### Where they are in the spectrum

We hid one band of 1 kHz at a time from the network trained from zero, in six of the conditions, and measured readers against Microsoft voices. Its error goes from 15.7 to 25.0 % without the lowest band, and moves by about 2 points at most without any other one. What it uses most is below 1 kHz, where the pitch and the loudest harmonics are, not in the high frequencies. This fits its weak points: the telephone (23 %) and the small loudspeaker (37 %) both cut the lowest frequencies. The experiment was not repeated on the two others.

### How long one must listen

A short sound says less. 1,250 training windows were cut after one, two and three seconds, and judged by the committees that had heard neither the voice nor its collection. They carry the random changes of sound of the training, and half of the weight is given to the ten collections, so these errors cannot be compared with those of the test.

| Seconds heard | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Compact, error in % | 35.6 | 29.9 | 29.4 | 27.8 |
| Large, error in % | 33.9 | 30.0 | 27.5 | 27.2 |
| XL, error in % | 27.5 | 20.3 | 17.8 | 17.6 |
| Max, error in % | 19.2 | 14.7 | 13.1 | 11.8 |

This is why the application asks for clearer signs when it has heard little.

Beyond four seconds, it averages one window per second. On the clips of the test, the error on Microsoft voices, averaged over the 12 conditions, is:

| Seconds heard | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| Compact, error in % | 4.6 | 3.2 | 2.3 | 2.7 | 2.3 |
| Large, error in % | 1.7 | 1.5 | 1.7 | 2.1 | 2.3 |
| XL, error in % | 5.7 | 4.7 | 3.7 | 3.2 | 3.0 |
| Max, error in % | 2.6 | 2.4 | 2.4 | 1.7 | 1.4 |

Compact gains from two more seconds, XL and Max from four, Large gains nothing. The windows overlap, and a voice that resembles the other side in its first seconds still does in the next ones.

## 6. Four mistakes caught on the way

**The same sentences on both sides.** The first split separated the voices. But 30 Microsoft voices read only 9 texts, so a detector could recognise a sentence it had heard from another voice. In the figure above, the orange curve has this mistake and the blue one does not. With it, layers 3, 4 and 5 look equally good, at about 15 %. Without it, layer 5 goes up to 21 % and layer 2 is the best, at 16 %. The deeper layers follow what is said, and they were rewarded for it. Each text has one language, so separating the sentences also separates most languages: part of the gap may come from there.

**The same person on both sides.** Each reader was one entry of the LibriVox catalogue. Two entries lead to the same recording, and a third one very probably to the same voice. They were in three different thirds, so each detector had already heard the person it was judged on. These three entries are now left out of every measure.

**The accelerated voice.** With the second round of detectors, 93 % of the real windows accelerated by 15 % were called synthetic. Changing the speed without changing the pitch takes the voice apart and builds it again, which leaves traces close to those of a synthesiser. Video players do this every day. Training now includes it, for both classes, and the error in this condition is 2 % for Compact and Large. For XL it is 7 %, and in the application an accelerated human voice gets a "not sure" in 59 % of the cases.

**The cleaned voice.** One reader was accused in almost every condition. While looking for the reason, we compared the silences: they are 85 dB below the voice for Microsoft (median of 30 voices, never less than 65), and 38 dB below for the readers (median of 27). A call application that removes background noise gives a real voice the same perfect silences. So we removed the noise of the clean test windows, 54 of readers and 60 of Microsoft voices, and asked again:

| 4-second windows | Error, public wav2vec 2.0 | Error, large of the third round, before | Same, after | Readers called synthetic, before | Same, after |
|---|---|---|---|---|---|
| as recorded | 11.1 % | 1.9 % | 3.7 % | 6 % | 4 % |
| noise removed | 33.3 % | 10.0 % | 7.4 % | 24 % | 7 % |
| noise added at 15 dB, then removed | 57.4 % | 15.0 % | 10.0 % | 28 % | 2 % |

The public detector falls into the same trap, and deeper. The correction ("after" in the table) is to remove noise in training too, for both classes, with other settings than in this test.

It has a price. The error of that detector on Microsoft voices went from 5.4 to 6.8 % over the 12 conditions, and from 22.5 to 30.0 % when none of them was in the training. Part of what it seemed to know about a new engine was probably only that a machine leaves its pauses empty.

The four detectors of today, trained with the same correction, on the same windows:

| 4-second windows | Error, Compact | Error, Large | Error, XL | Error, Max | Readers called synthetic, Compact | Same, Large | Same, XL | Same, Max |
|---|---|---|---|---|---|---|---|---|
| as recorded | 0.0 % | 0.0 % | 1.9 % | 0.0 % | 0 % | 0 % | 2 % | 0 % |
| noise removed | 5.6 % | 5.0 % | 3.7 % | 0.0 % | 15 % | 17 % | 4 % | 0 % |
| noise added at 15 dB, then removed | 15.0 % | 7.4 % | 14.8 % | 1.9 % | 0 % | 0 % | 0 % | 0 % |

Large still accuses 17 % of the 54 cleaned windows of readers, more than in the third round, although its error is lower. On the 402 training windows of readers whose pauses are perfectly empty, each scored by the committee that never heard the voice, the large detectors of both rounds accuse 8.0 %, so this difference may be chance. The thresholds were not moved after seeing it.

XL accuses 4 % of them and is "not sure" of 24 %; its thresholds are further apart, see section 4. Max accuses none, and calls 96 % of them real. The last line is a weakness of all four: once a voice is noisy and then cleaned, a synthetic one is often missed. Max then calls 53 % of the Microsoft voices synthetic, XL 20, Compact 48 and Large 68.

All the results of this report were computed after these corrections.

## 7. Limits

- **The applications of ChatGPT, Claude and Grok themselves are in no collection.** The voices of GPT-4o come from the interface for programmers, those of ElevenLabs from its library, those of Grok from what xAI sells and from one call. Which engine and which voices speak in the application of Claude is not public. What is measured here comes close to these applications, and does not replace a test with them.
- **The examinations of the eighth and ninth rounds are small**: 64 synthetic clips and 24 of people, each in four situations, 37 pairs of ReplayDF, then 8 voices of ElevenLabs and 4 moments of the agent of Grok. One clip more or less moves a line of the table by several points.
- **A lesson also teaches the telephone and the room.** It helps less elsewhere, and people heard in the same way are accused more often. The telephones of this examination are imagined. No lesson was tried yet with a real one.
- **The conversations of the tenth round are imagined too.** Two recordings speak in turn, never at the same time, and the person does not answer what the machine says. One lesson learns one voice, so two machines need two lessons. A person whom Max already takes for a machine would be learnt as one, and the page then offers the other voice.
- **Lessons were only made for Max**, whose second ear hears enough for that. The one of XL did not.
- **Max accuses real people now and then**: 8 answers out of 324 about our readers, 6 of them about the same person, one of the 21 readers of ODSS, and one of the 24 people of the eighth round in every situation. In twelve minutes of recorded talks it gives no false alarm; it gave one until the tenth round.
- **Retouched voices.** Max hears every trace, and a program that changes a voice leaves some. A person whose voice was moved by three semitones in an editor is called synthetic in 9 to 17 % of the cases, and in 26 to 29 % when the program cuts the voice in pieces, as some pitch correctors do. The answer cannot tell a retouch from a machine.
- **Machines in disguise.** A synthetic voice whose tone is changed afterwards is recognised less often than before the eleventh round: 77 % instead of 88 with the melody of a person, and 39 instead of 62 through a telephone. Somebody who wants to hide a machine can use this. The other ways to fool a detector were not studied.
- **The tones of the eleventh round are computed.** Nobody was asked to speak in a flat tone or to imitate a machine, and a tape whose speed changes also moves the timbre a little.
- **The training voices of Pellav2 are not published.** Some collections of the examinations, the Microsoft voices or those of Piper may be among them. "Never met" is certain for the decisions trained here, not for the ear of Max. Nor is it for Large: the layers of wav2vec 2.0 that it uses were adjusted by their author on deepfakes we do not know. Compact and XL have no such doubt. Whisper learnt to write down speech and XLS-R to listen to it, and nobody told them which voices were synthetic.
- **The best published detectors were only compared on clean clips.** Whole, they are too heavy for this laptop, and nobody here knows what they do in a call or in a noisy room. Among those that were heard in the 12 conditions, Pellav2 was cut after ten layers.
- The examinations of the fifth and sixth rounds have 162 and 208 clips of a few seconds. It is enough to tell Max from XL and XL from Large, not to rank detectors that are almost never wrong, nor to give the second digit of an error. Their intervals come from drawing clips, and several clips come from the same person, so they are a little too narrow.
- 27 readers and 30 voices of the main engine are few. The intervals are wide, and results by language would mean nothing.
- What the application says before six seconds rests on one sound. It is wrong a little more often than what comes after, and it can change. The page says so.
- An engine that was not in the training is missed more often, and a kind of recording that was not there is accused more often. For Compact and Large, the real voices of the training come from two sources only.
- A real voice converted into somebody else's is hard as soon as the sound is changed: on ArAD, over the 12 conditions, Max makes 20.8 % of errors. XL already fails on clean ones: in the first examination, it calls 14 % of them synthetic and is not sure for 77 %.
- On the eight collections, an accelerated voice takes the error of Max to 20 %, echo to 10 % and a small loudspeaker to 10 %.
- The collections of the examinations are new, but not every kind of synthesiser in them. ODSS was made with VITS, and with FastPitch followed by HiFi-GAN; some of the 140 systems use the same kinds of network, with other voices.
- ODSS, in the first examination, contains volunteers of LibriVox, like our own readers and some of the ten collections. Its four German readers have a name, and are not among ours. The others only have a number, and ASVspoof5 hides who speaks: the same person may be on both sides.
- Two of the collections that taught XL and Max, RuASD and ReplayDF, exclude commercial use, and the licence of three other sources is not stated or was not checked (section 2). Compact and Large did not learn from them.
- Mistakes and doubts fall on the same people again and again. One reader out of 27 is called synthetic by Large in 7 conditions out of 12, by Compact in 5 and, since it learnt again, by Max in 6.
- A real voice is accused more often once its noise has been removed, and a synthetic one is missed more often, see section 6.
- Professional studio voices, singing, whispering, children and strong accents were not tested.
- The conditions are computed, not recorded, and no real telephone call was tried. The clips of ReplayDF are the only ones that went through real loudspeakers and microphones.
- The test windows were seen during the earlier rounds, and two of the mistakes of section 6 were found with them. The choices of the fourth round were made without them, and its detectors were scored once, but these windows are no longer completely new. The two examinations of the fifth and sixth rounds have now been scored four times, and the people and machines of the eleventh one come from the earlier examinations: their changed versions were new, their clips were not.
- The noise removal of the training and of the test is a simple one, written here. The networks that real call applications use were not tried.

## 8. Do it again

The [research](../research) folder holds the whole chain, for Windows 11. Each script explains itself with its first lines. The data goes to `~/voicecheck-data`, about 40 GB.

Run one script at a time. A program and those it starts take at most half of the memory that was free, and stop with an error beyond that: three of ours side by side made the laptop restart, twice. The frozen networks run on the processor; with `GPU=1` in the environment they run on the graphics card, about eight times faster ([research/gpu.py](../research/gpu.py)).

```bash
pip install -r requirements.txt -r research/requirements.txt

# voices: 9 MB, and what your computer already has
python research/get_data.py readers neural piper vocoder
powershell -File research/windows_voices.ps1 $HOME/voicecheck-data/installed
python research/own_sounds.py talk NAME part1.mp3 part2.mp3
python research/own_sounds.py music FOLDER
python research/own_sounds.py voices

# windows for the test, then for the training
python research/build.py
python research/pool.py
python research/pool.py crossed
python research/draw.py 24000
python research/draw.py 24000 varied

# the two frozen networks, 378 and 145 MB, and what they hear in every window
python research/backbone.py --layers 6 --download
python research/backbone.py --layers 12
python research/whisper_ear.py --download
python research/features.py draw
python research/features.py varied
python research/features.py test
python research/features.py layers
python research/features.py whisper draw varied test

# the layers, the choice of the settings, then Compact and Large
python research/layers.py
python research/layers.py shared
python research/choose.py
python research/head.py
python research/final.py compact large

# fifth round: short clips of ten collections, 26 MB, the first layers of XLS-R, 76 MB, and what the networks hear in them
python research/others.py contents
python research/others.py fetch learn
python research/others.py windows
python research/others.py windows rebuilt
python research/others.py called
python research/xlsr.py --download
python research/features.py xlsr draw others rebuilt called test
python research/features.py whisper others called
python research/features.py others
python research/features.py called

# the choice of the settings, one layer at a time, then XL
python research/wide.py judge xl 5
python research/wide.py judge xl 6
python research/wide.py judge xl 7
python research/wide.py table xl
python research/wide.py learn xl
python research/final.py xl

# the first examination: 13 MB of clips, and the scores published by others
python research/others.py fetch test
python research/others.py rivals
python research/exam.py hear
python research/exam.py

# sixth round: ten layers of Pellav2, 244 MB, what they hear in one window out of six, then the choice, and Max
python research/pellav2.py --layers 10 --download --hear others draw called test
python research/pellav2.py --layers 6
python research/wide.py judge max 4
python research/wide.py judge max 5
python research/wide.py judge max 6
python research/wide.py table max
python research/wide.py learn max
python research/final.py max

# the second examination: 28 MB of clips and published scores, and 2 MB for a rival that runs here
python research/exam2.py plan
python research/exam2.py fetch
python research/exam2.py rivals
python research/codecfake.py --download
python research/exam2.py hear
python research/exam2.py table

# seventh round: what the ears know after one, two and three seconds, and the limits of the first seconds
python research/quick.py speech 1700
python research/quick.py hear pellav2 1 1700    # then 2 and 3 seconds, and the same for xlsr, whisper and wave
python research/quick.py share
python research/quick.py limits max             # then xl, large and compact
python research/final.py describe

# eighth round: 148 MB of recent voices, the training windows, what the ears hear in them, then XL and Max again
python research/today.py plan
python research/today.py fetch
python research/today.py windows
python research/today.py hear xlsr today
python research/today.py hear pellav2 today     # then draw, others and called: the windows that this ear had not heard
python research/quick.py speech 4000 today      # then `hear` and 1, 2, 3 seconds with the same two words at the end
python research/wide.py mix xl                  # then max: more or less of the new voices and paths
python research/wide.py mix
python research/wide.py learn xl                # then max
python research/live.py lasting max
python research/evaluate.py
python research/quick.py limits xl              # then max
python research/final.py xl max
python research/live.py today max               # the examination: its clips, in four situations; then large, for comparison
python research/live.py
python research/again.py round7                 # needs what the detectors of the seventh round had said, in the folder round7
python research/final.py describe

# ninth round: 5 MB of voices of assistants, the small network of Max once more, then the lessons
python research/assistants.py fetch
python research/assistants.py windows
python research/today.py hear pellav2 assistants
python research/wide.py learn max
python research/evaluate.py
python research/quick.py limits max
python research/final.py max
python research/lessons.py memory               # what the application needs to be taught a voice
python research/lessons.py hear
python research/lessons.py measure
python research/live.py assistants max          # the examination, then the clips of the eighth round again
python research/live.py today max
python research/live.py
python research/lessons.py exam                 # once
python research/assistants.py compare
python research/again.py round8                 # needs what Max had said at the end of the eighth round, in the folder round8
python research/final.py describe

# tenth round: a person and a machine in front of the same microphone, and the machine learnt while it speaks
python research/live.py conversation max
python research/lessons.py measure
python research/live.py conversation.exam max   # the examination
python research/lessons.py exam
python research/live.py talk max                # then first, change, public, today and assistants again: the answer that goes away
python research/live.py

# eleventh round: the same recordings with another tone, retouched, or copied by a machine, then Max once more
python research/twins.py makers
python research/twins.py windows
python research/today.py hear pellav2 twins
python research/wide.py learn max
python research/evaluate.py
python research/quick.py limits max
python research/final.py max
python research/twins.py measure               # needs what Max was at the end of the tenth round, in the folder round10
python research/twins.py exam                  # the examination
python research/twins.py persons
python research/twins.py try my-voice.wav      # the same question about one recording, for example your own voice
python research/live.py                        # and the other tests again: exam.py and exam2.py hear, then their tables
python research/again.py round10
python research/final.py describe

# for comparison, the network trained from zero: more than an hour for the three together
python research/from_zero.py train 0
python research/from_zero.py train 1
python research/from_zero.py train 2
python research/from_zero.py train 0 --without neural
python research/from_zero.py score

# measures and figures
python research/features.py aasist
python research/clips.py prepare
python research/clips.py score zero
python research/clips.py score xl
python research/clips.py score max
python research/clips.py
python research/evaluate.py
python research/insight.py
python research/cleaned.py
python research/live.py talk max                # second by second: then first, change and public, and the first three for large
python research/live.py
python research/figures.py

# nineteen recordings one by one: nine clips, less than 1 MB, then the audio examples of MATLAB if you have it
python research/external.py fetch
python research/external.py score
python research/external.py matlab FOLDER
```

With other talks and other music the numbers will move a little. The version of NumPy counts too: the first 1,024 training windows of the eighth round, made again with version 2.1, are the same to the last bit. With version 1.26, 382 are the same, 433 differ by one unit of rounding, and the others by more. The large detector of the third round, shown in some tables for comparison, is no longer in the code: its lines will be missing.
