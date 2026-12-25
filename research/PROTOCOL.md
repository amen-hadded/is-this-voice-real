# Protocol

Written on 24 December 2026, before any detector of this project was trained. Changes made afterwards are listed at the end, with their reason.

## Question

Can one laptop, without a graphics card and with 10 MB of downloads, train a detector that recognises synthetic voices it has never heard, and that still works with noise, echo and compression?

## Why the usual result is misleading

A public model reached 7 % of error on our first clips, then recognised 1 synthetic clip out of 24 once a little noise was added. The real clips came from lecture halls and the synthetic ones were clean studio sound: it had learnt the room. Three rules follow.

1. **Real voices are recorded in clean conditions too**, not only in lecture halls.
2. **Training fakes are made from the real recordings themselves**, by taking them apart and synthesising them again. The two versions share speaker, words, room and microphone, so none of these can serve as a shortcut.
3. **Every result is given for clean sound and for degraded sound**, with the same degradation on real and synthetic clips.

## Voices

| Set | Real | Synthetic | Windows of 4 s |
|---|---|---|---|
| `lectures` | 4 recorded talks in English, 4 hours | | 703 |
| `readers` | 30 LibriVox volunteers in 6 languages, 9 s each | | 60 |
| `neural` | | 30 Microsoft neural voices in the same 6 languages, two of them Tunisian | 60 |
| `installed` | | 6 voices that come with Windows, an older technology | 48 |
| `videos` | | the sound track of 8 short videos with neural voices, some with effects | 96 |
| `copies` | | the readers, taken apart and synthesised again here | 60 |

Readers are the first of each language in the LibriVox catalogue with a recording of at least a minute, taken at 40 % of the recording. No clip was replaced after listening to it.

Copies are made in three ways (`research/fakes.py`): a small neural network (HiFi-GAN V2), a phase guessed from the mel spectrum (Griffin-Lim), and a classic source and filter vocoder.

## Scenarios

- **A, no synthetic voice in training.** The only fakes are copies made here. The settings are chosen on copies too.
- **B, some synthetic voices in training.** Copies, plus the neural and installed voices of the training folds.

Three folds. No speaker, no reader, no talk and no synthetic voice is ever in both training and test. `videos` is only used for testing: its voices are not in the list of training voices.

## Conditions

Clean; same codecs for both classes; white noise at 20 and 10 dB; background voices at 15 dB; music at 10 dB; echo; MP3 at 25 kbit/s; telephone; Opus at 15 kbit/s; loudspeaker picked up by a microphone; speed changed by 15 %.

Training uses random mixtures of noise, music, voices, echo, MP3, telephone and low-pass filters, with other settings and other background sounds than the tests. **Opus, the loudspeaker and the change of speed are never used in training.**

## Measures

- Main measure: equal error rate (EER) on windows of 4 seconds, `readers` against `neural`, with the scores of the three folds put together, averaged over the 12 conditions. 50 % is chance. This pair is the fair one: same languages, same kind of text, both clean, and one voice per person.
- The same measure against `installed`, `videos` and `copies`, and `lectures` accused by mistake at the same threshold.
- 95 % intervals by drawing whole readers and voices again, not windows: windows of one voice are alike.
- Speed on the processor and size of the file.

## Choices

Layer, regularisation and every other setting are chosen inside the training folds, by holding out one part of them. The test fold is used once, for the tables.

Baselines: AASIST with its original weights, and the public wav2vec 2.0 model mentioned above.

---

# Changes made afterwards

The text above is unchanged. It was followed for a first round of detectors: a straight-line decision on one layer of the speech network, trained on 4,444 windows. Those were scored on the test windows, so **the test table had been seen once before the changes below**. Every later choice was made inside the training folds.

| Change | Reason |
|---|---|
| The graphics card runs the frozen speech network. Training stays on the processor. | The owner of the laptop allowed it, and Windows 11 already contains what is needed (`research/gpu.py`). Same values, 8 times faster. |
| 24,000 random training windows instead of 4,444 prepared ones, and new ones at every step for the detector trained from zero. | The first round had one or two degradations per window; each window now has its own. |
| 12 voices of a second neural synthesiser, Piper, in training and test. One was dropped because its sample lasts 2.3 s. | A single neural engine says nothing about other engines. |
| New experiment: leave one engine out of the training, test on it. | It answers the question that matters for a real call: what about an engine nobody has seen? |
| New experiment, after everything else: leave one source of real voices out of the training, readers or talks (`research/insight.py sources`). | The same question for a microphone or a room nobody has recorded. |
| Voices are played up to 16 % faster or slower in training, both classes alike. | 20 readers are few; this makes new speakers. |
| Speed changed at constant pitch in training, both classes alike, with other settings than the test. | Second round: 93 % of the real voices accelerated by 15 % were called synthetic. Video players do this every day. **The change of speed is therefore no longer an unseen condition.** Opus and the loudspeaker still are. |
| The decision names the kind of voice (reader, talk, or one of four kinds of synthesis), then adds up the kinds. | With one "synthetic" answer, copies and neural voices pulled the decision in opposite directions. |
| A second detector, trained from zero on spectrograms. | To know whether the large speech network is needed, and to have a model small enough for the repository. |
| Test windows drawn again: same voices, same conditions, other noise. | Each random draw now depends on the name of the clip only, so adding Piper changes nothing for the other sets. |
| No sentence on both sides either. Neural voices are split by text, Piper by language, and the Windows voices are tested on two of their four texts, the other two being for training. | The protocol separated voices but not sentences: 30 neural voices read only 9 texts. In the second round a detector could have recognised a sentence it had heard from another voice. Found while checking, before the final training. |
| Three readers are kept for training only, 27 are left for the test. | Two entries of the LibriVox catalogue lead to the same recording, and a third one very probably to the same voice. They were in three different folds. Found while the last training was running: they stay in it, but nothing is measured on them. |
| The thresholds used to measure the verdicts on one fold are set on the two others. | Each training window was already scored by the network that had not heard its voice, but the thresholds themselves were set with the voices they were measured on. |
| Noise removal in training, both classes alike, with other settings than its test (`research/cleaned.py`). | Third round: one reader was accused in almost every condition. While looking for the reason, we found that Microsoft voices have almost perfect silences, and that real voices whose noise is removed, as call applications do, were called synthetic in 24 % of the windows instead of 6. The compact detector had done 7 of its 12 passes: noise removal is in the last 5 only, and in the last 8 of 9 for the one trained without Microsoft voices. The comparison of settings was done again afterwards: layers 2 to 4 do as well as layers 0 to 3 (13.9 and 14.0 % inside the training folds), so nothing was changed. This was found on the test voices, so the noise removal of the training was written once and not adjusted afterwards. |
| The application keeps the large detector alone. | A rule fixed before the compact detector was finished said to add the two scores if the pair made at least 10 % fewer errors on the training voices, each scored by the network that never heard it. It made 13 % fewer. But the rule only looked at engines met in training. On an engine never met, the pair makes more errors, and it accuses more real voices whose noise was removed. **This is the only choice between detectors that looked at the test voices**, and it raises the main error from 5.4 to 6.8 %. |
| Second measure of error, with one threshold for the 12 conditions together. | An application does not know the condition it is in. |
| Last examination on a few clips of another study (`research/external.py`), scored once, after everything else. | The test table had been seen. These clips come from engines that the training never heard. |
| Scenario A is kept as the experiment "copies only". | It failed in the first round: 63 % of error on neural voices, worse than chance. |

---

# Fourth round: the rules, written before its first training

24 December 2026, 6 a.m. The aim is to make fewer mistakes on engines and recordings never met, then to answer faster. No download.

**What is tried.** A second frozen network, the ear of Whisper base (`research/whisper_ear.py`), alone or beside wav2vec 2.0. Nobody adjusted it on deepfakes, which removes a doubt of the third round. Then the layers, the size of the decision, and more varied fakes in the training.

**How a setting is judged.** On training windows only. Learn on one third of the voices, check on another, for the six pairs. The mark of a setting is the average of three errors, one for each question the application will face:

1. *new voice*: readers against Microsoft, Piper and Windows voices, engines met in training;
2. *new engine*: the same, each engine being left out of the training in turn;
3. *new recording*: readers, then talks, against Microsoft voices, when this kind of real recording was left out of the training.

**How one is chosen.** For the test on one third of the voices, the setting with the lowest mark on the two other thirds, so that the choice never sees the voices it is measured on. For the application, the lowest mark on the three thirds. A detector heavier or slower than the present one must lower the mark by at least 10 %.

**The test windows** are those of the third round. They are scored once, at the end, with the settings chosen this way, and the result is given whatever it is.

---

# Fourth round: what the comparison gave, and what will be measured

Written before any test window was scored by the new detectors. Marks in %, lower is better; the detector of the third round has 22.8.

| Tried | Mark | Kept |
|---|---|---|
| Whisper alone, one layer at a time | 24.3 for the first layer, 45.5 for the sixth | the first layer |
| Both networks in one decision | 22.2 | no |
| A second way of deciding, *portraits*: the distance to the average portrait of each kind of voice | 24.0 on wav2vec 2.0, 25.2 on Whisper | added to the first way |
| Whisper, both ways of deciding added | 23.1 | **the new Compact** |
| Whisper and wav2vec 2.0, both ways, the four answers added | 20.0 | **the new Large** |
| Training windows twice as varied: random microphones, and synthetic voices rebuilt by another vocoder | 20.1 for the four | for the third committee only |
| Seven other ways of learning, several random starts | 22.8 to 23.8 for the new Compact | no |
| Listening only where somebody speaks; how the 512 numbers of the layer vary together | 27.8 and 36.0, against 24.3 | no, and the code was removed |

Adding the answers of separate decisions helps more than any other change. The answers of the portraits are ten times larger than the others, so they count for one tenth.

The detector is made of three committees, each trained on two thirds of the voices and measured on the last third. Each one takes the setting that has the lowest mark on its own two thirds: the four answers for all of them, with the varied windows for the third (20.0 against 20.5). The application uses the average of the three.

**Rules for the application.**

- *Large*: its mark must be at least 10 % lower than that of the third round, because it is a little slower.
- *Compact*, the model kept in the repository: the new one replaces the network trained from zero if it makes fewer errors on the four kinds of fakes inside the training folds, each voice being scored by the decisions that never heard it, and if an answer takes less than 15 ms.

**The last examination** gets a second part: human voices found in the audio examples of MATLAB (`toolbox/audio/samples`), which no script had opened before. They are a third source of real recordings, by unknown microphones. They cannot be redistributed, so only the result is given. The clips of SONAR are scored a second time; they had been seen in the third round.

---

# Fourth round: what the test gave

Error in % on voices never heard, average of 12 conditions. In brackets, the change since the third round in points, with its 95 % interval.

| | Microsoft | Piper | Windows | Copies | Videos |
|---|---|---|---|---|---|
| Large, third round | 6.8 | 19.1 | 4.2 | 10.8 | 4.4 |
| Large | 3.3 (-3.5 [-5.9 ; -1.3]) | 11.6 (-7.4 [-13.8 ; -1.7]) | 3.6 (-0.6 [-2.5 ; +1.0]) | 9.0 (-1.9 [-4.2 ; +0.3]) | 3.2 (-1.2 [-2.5 ; +0.3]) |
| Compact, third round | 18.8 | 27.3 | 16.0 | 15.6 | 17.4 |
| Compact | 4.9 (-13.8 [-20.2 ; -7.7]) | 12.2 (-15.1 [-30.9 ; -4.6]) | 9.7 (-6.3 [-15.4 ; +1.5]) | 12.7 (-2.9 [-10.3 ; +2.8]) | 6.0 (-11.4 [-18.0 ; -4.9]) |

**The first aim is missed.** On an engine never met, Large goes from 30.0 to 28.4 % on Microsoft voices, from 19.2 to 17.2 % on Piper, and stays at 15.9 % on Windows voices. The recordings never met are misjudged less often: from 25.0 to 15.4 % for the readers and from 14.6 to 12.3 % for the talks.

**The rules for the application.** The mark of Large is 12 % lower, more than the 10 % required. Inside the training folds Compact makes 10.1, 14.5, 9.4 and 13.8 % of errors on Microsoft, Piper, Windows and copies, against 17.3, 28.6, 10.8 and 15.6 for the network trained from zero, and it answers in 8 ms, less than the 15 allowed. Both enter the application.

**What got worse.** More cleaned readers are called synthetic by Large: 17 % of 54 windows, against 7 in the third round. On five clips of recent engines, two are now recognised instead of one, but two are called real instead of one. The thresholds were not moved after these examinations.

The whole account is in [docs/REPORT.md](../docs/REPORT.md).

---

# Fifth round: the rules, written before its first training

**Aim.** On voices and synthesisers never met, come close to the large published detectors. "Close" means: on the examination below, an average error at most 3 points above that of Wav2Vec2-Small-AntiDeepfake, a detector of 95 million parameters trained on thousands of hours.

**What is new.**

- *A larger ear.* The first seven layers of XLS-R 300M, a network that learnt to listen in 128 languages (`research/xlsr.py`). Only the beginning of the file is fetched, 76 MB on 4 bits instead of 1.2 GB. Published work found that these layers are the most useful ones, and that a frozen network with a simple decision meets new synthesisers better than a network adjusted from end to end.
- *Many more synthesisers.* 309 short clips from ten public collections, by about 150 systems (`research/others.py`, `research/others.csv`). Each collection gives real and synthetic voices, except one. The clips were chosen by rules before any was fetched or heard. Each one gives 24 windows, under the same random conditions as the other training windows.

**The examination.** 165 clips of three collections that nothing here has learnt from, and that take no part in any choice: InTheWild (public figures), ODSS (English, German and Spanish), DeepVoice (voices converted into the voice of somebody else). They are chosen by the same rules, and scored once, when everything else is decided. The authors of two large detectors publish the score of every clip, Wav2Vec2-Small-AntiDeepfake and MMS-300M-AntiDeepfake (300 million parameters): all three are compared on the same clips. The large ones heard them whole, ours hears the first seconds. The result is given whatever it is.

**How a setting is judged.** On training clips only, by the average of two numbers:

1. *collection never met*: learn from everything except one collection, then tell its real voices from its synthetic ones; average of the nine collections that hold both;
2. the mark of the fourth round: new voice, new engine, new kind of recording.

**Fetching in two halves.** The second half of the training clips is only fetched if the first one lowers the error on a collection never met by at least a tenth, and if half of the first half does less well than all of it.

**The committees.** Three, as before. Each one leaves out a third of our own voices, and a third of the new collections. What a committee says of the voices it never heard sets the thresholds.

**The test of the fourth round** is scored again with the final detectors, to check that nothing is lost.

---

# Fifth round: what the comparison gave, and what will be measured

Written before any clip of the examination was heard or scored by a detector of this project. Errors in % on training voices, lower is better. The first number and the three next ones are those of the rules above; the mark is the average of the first number and of the average of the three others.

| Tried | Collection never met | New voice | New engine | New recording | Mark | Never met, after a call | Kept |
|---|---|---|---|---|---|---|---|
| Compact, fourth round | 38.1 | 15.9 | 29.1 | 24.1 | 30.6 | 40.3 | |
| Large, fourth round | 37.8 | 12.5 | 25.5 | 22.0 | 28.9 | 40.2 | |
| XLS-R, layers 5, 6 and 7, without the new collections | 23.1 | 14.2 | 24.7 | 25.1 | 22.2 | 27.9 |  |
| the same, new collections 40 % of the training | 19.9 | 10.7 | 15.6 | 13.0 | 16.5 | 23.6 | yes |
| the same, what differs between recordings counts four times more | 19.6 | 10.6 | 15.7 | 11.4 | 16.1 | 24.0 | yes |
| the same, 30 % of the windows after the codec of a call | 20.2 | 10.7 | 15.9 | 11.5 | 16.4 | 21.9 | **yes, this is XL** |
| the same, eight times more instead of four | 20.9 | 10.7 | 15.9 | 11.2 | 16.7 | 22.2 | no |
| the same, real clips of the collections rebuilt by the three methods of the first round | 20.4 | 11.4 | 16.8 | 11.8 | 16.9 | 22.3 | no |

The decision is a weighted sum of what one layer hears, the one that best separates real voices from synthetic ones; there is one for each layer and the three answers are added.

Smaller trials, made one after the other on the first number. Each line changes one thing, so its numbers compare with each other and not with the table:

- one layer of XLS-R at a time: 30.9 % for the third, 26.2 for the fourth, 22.2, 20.3 and 21.6 for the fifth, sixth and seventh;
- one layer of Whisper: 33.5 to 36.0 %; one layer of wav2vec 2.0: 34.9 to 38.6 %; their answers added to those of XLS-R lower the mark by 0.1 point at best, so XL listens with one network;
- a small neural network instead of the weighted sum: 22.1 to 23.6 % instead of 20.4;
- the new collections between 20 and 80 % of the training, other regularisations: no clear difference;
- half of the new clips: 23.1 and 21.1 % for two random halves, 21.6 with all of them.

**The two rules for fetching the second half of the clips were met**: with the first half, the error on a collection never met went from 30.4 to 27.2 % for one layer, and half of that half did less well than all of it (23.5 and 24.0 % instead of 22.4).

**One rule was added while comparing, and it decided one line of the table.** The mark does not see calls, which are what the application is for. So, between settings less than half a point apart, the error on a collection never met after the codec of a call decides (AAC, Vorbis, WMA, MP2, G.722, SBC, AMR, G.726 and G.723.1; Opus is kept out, as in the test). The setting with the lowest mark has no call in its training. The one kept is 0.3 point behind and makes 2 points fewer errors after a call.

**The committees** leave out a third of our own voices each, and three collections: ASVspoof2021_DF, CD-ADD and DFADD for the first; ASVspoof5, CFAD and SCDF for the second; CVoiceFake_small, EmoSpoofTTS, LibriSeVoc and RuASD for the third. The application uses the average of the three.

**Rules for the application.** XL enters it if its mark is at least 10 % lower than that of Large, and if an answer takes less than half a second on the processor of the laptop. The application uses first the detector with the lowest mark. The thresholds let at most 5 % of the windows of one kind pass for the other, as before, among windows scored by a committee that heard neither the voice nor the collection; our own voices and the collections weigh the same.

**What will be measured, once.** The examination, then the test of the fourth round, the clips of SONAR and MATLAB, and the cleaned voices, which were seen in earlier rounds. The results are given whatever they are.

---

# Fifth round: what was done

The examination was started twice. The first time, the limit on memory stopped it once Large, Compact and AASIST had listened, before XL had, and before any score was shown or written. XL was then scored with the file of the application, like the others. In this file the large tables of XLS-R stay on 4 bits: on training windows its scores move by 0.02 on average, for a spread of 2.3.

The scores of the two large detectors are published by the Speech Anti-Spoofing Arena, not by their authors as written above. The three collections are not among those that taught them.

Three clips out of 165 have less than half a second of speech, and were set aside by the rule already used for the training.

The aim was to come within 3 points of the smaller of the two published detectors. The difference between XL and this one is +1.5 points on average (95 % interval: -5.1 to +9.9). With the larger one it is +4.0.

Two measures were added after the results were known: what the thresholds of the application say of the same clips, and the intervals of the differences on an engine left out. They changed nothing in the detectors. The results are in [docs/REPORT.md](../docs/REPORT.md).

While writing them, we noticed that some clips of the new collections were rebuilt by the same three methods as our own copies. "Copies left out" is therefore not a test of the unknown for XL, and the report says so.

---

# Sixth round: what was tried, and the rules of the second examination

Written before any clip of the second examination was scored by a detector that runs here, and before the test of the fourth round was looked at again.

**Aim.** Make fewer errors than the published detectors. The best ones make almost no error on clean clips, so two questions are asked separately: clean clips, where the best published scores are the reference, and the sound of calls, noise and rooms, which is what the application is for.

**A second ear.** XL listens with a network that learnt to listen, not to recognise synthetic voices. Pellav2 (Sadanie, 2026, MIT licence) was trained for that from end to end: 24 layers, 580 million numbers, 2.3 GB, the second lowest average error of the 74 detectors shown by the Speech Anti-Spoofing Arena, which does not rank it because no paper describes it. Somebody published its first twelve layers on 8 bits. We fetched the first ten, 244 MB, one group after the other: the ninth and tenth added nothing once XL was there, so the last two were left. Only six are used in the end, 147 MB.

**How it was judged.** Like the fifth round, on training voices only, by the same two numbers and with the same setting. This ear is slow: it heard one of our own training windows in six, four of each new clip out of 24, and an eighth to a quarter of those that went through a call. Every line of this table is measured on the same windows, so XL does not have exactly the numbers of the fifth round. Errors in %.

| Tried | Collection never met | New voice | New engine | New recording | Mark | Never met, after a call | Kept |
|---|---|---|---|---|---|---|---|
| XL | 21.2 | 11.1 | 16.3 | 12.0 | 17.2 | 17.6 | |
| Pellav2 cut after 6 layers, its own decision | 20.1 | 16.1 | 16.1 | 18.4 | 18.5 | 21.6 | |
| Pellav2 cut after 10 layers, its own decision | 18.0 | 15.4 | 15.4 | 18.1 | 17.2 | 18.9 | |
| its layer 4, decision made here | 13.6 | 10.4 | 12.8 | 11.2 | 12.5 | 16.6 | |
| its layer 5, decision made here | 14.8 | 9.6 | 11.4 | 11.9 | 12.9 | 11.8 | |
| its layer 6, decision made here | 14.8 | 10.4 | 11.8 | 11.6 | 13.1 | 13.8 | |
| these three layers together | 14.0 | 9.6 | 11.1 | 11.0 | 12.3 | 12.9 | |
| twice the same, and XL once | 13.4 | 8.1 | 10.6 | 9.0 | 11.3 | 9.8 | **yes, this is Max** |

The decision of the authors reads the average of what each layer hears. Ours reads the same averages, but learnt from the windows of this project, that went through noise, rooms and codecs.

Smaller trials. The mark of Max is 11.3:

- the layers alone: 31.3 for the first, 26.1 and 16.9 for the next two, then 12.5 to 13.7 from the fourth to the eighth;
- the other settings of the decision (regularisation, share of the new collections, share of the calls, weight of what differs between recordings), with XL added: from 11.1 to 11.6. No difference can be trusted, so the setting of XL is kept as it was;
- a quarter, half or three quarters of the windows: 11.1 to 11.5. Listening to more of them would not help;
- three measures of each layer, as in XL, instead of its average: 11.1;
- a small neural network instead of the weighted sum: 11.0; both together: 11.1;
- the decision of Pellav2 added to these: 12.0 to 12.4;
- a third opinion, the published decision of Codecfake on the fifth layer of XLS-R (Xie et al., 2024), added to XL on windows of the new collections: 19.1 % of errors instead of 19.3. Not kept.

**The second examination.** 208 clips of eight collections of the Arena (`research/exam2.py`, `research/exam2.csv`). Seven were never opened before: ArAD (Arabic), J-SPAW (Japanese), PyAra (Russian), HABLA (Spanish), DECRO (Chinese and English), EmoFake (emotions given to a voice) and XMAD (seven languages). The eighth is InTheWild, with the groups that the first examination did not take. The clips were chosen by fixed rules, from the tables of contents alone. Left out: the collections of our training; ASVspoof 2019 and 2021 LA, and the part of DECRO that comes from them, whose synthesisers are in it; SONAR, heard in earlier rounds; those that publish no sound (ADD 2022 and 2023) or no real voice (LRLspoof).

Each clip is scored once, clean and in the eleven other conditions of the test (`TESTS` in `research/conditions.py`): noise, other voices, music, echo, MP3, telephone, Opus, a loudspeaker, a faster speech. A detector that runs here hears the first four seconds.

**The rivals.** Two groups:

1. the scores that the Arena publishes for the same clips, heard whole: the five detectors with the lowest average error on its 22 collections (Pellav3, Pellav2, Forensics-WavLM-Base, tropa-voice-mini, Forensics-WavLM-OCSoftmax), and the best one under 100 million numbers (Codecfake-W2V2-AASIST-CoTrain). Clean clips only;
2. the published detectors that this laptop can run, in all the conditions: the first ten layers of Pellav2 with its own decision, Codecfake with the first layers of XLS-R on 4 bits, and AASIST. They stand for detectors of their kind. The whole Pellav2 is not among them: it is 2.3 GB to fetch, and too heavy for this laptop.

**What would be a success.**

1. On clean clips, an average error at most 3 points above the lowest one of the six published detectors.
2. In the twelve conditions, a lower average error than each published detector that runs here, with a 95 % interval of the difference that excludes zero.

**What this examination cannot say.** With about 12 clips of each kind in a collection, it cannot rank detectors that are almost never wrong. And the training voices of Pellav2 are not published. The Arena warns that they may include some of these collections, J-SPAW for instance, where its scores are perfect. Max listens with its first layers, so what it gains on clean clips may come partly from there. The average is therefore also given without J-SPAW.

**The first examination is no longer one for Max**: the published scores of Pellav2 on its clips were looked at before this ear was chosen. It is scored again as an indication.

**Rules for the application**, as in the fifth round. Max enters it if its mark is at least 10 % lower than that of XL, and if an answer takes less than half a second on the processor of the laptop. The thresholds let at most 5 % of the windows of one kind pass for the other, among windows scored by a committee that heard neither the voice nor the collection.

**What will be measured, once.** The second examination, then the test of the fourth round, the recordings of ten seconds, the clips of SONAR and MATLAB and the cleaned voices, seen in earlier rounds. The results are given whatever they are.

---

# Sixth round: what was done

The seven detectors that run here scored the second examination once, one after the other, on 24 December 2026. The number of windows already scored was the only thing read before the last one had finished. The calculation stopped three times for lack of memory and went on where it was; no window was scored twice.

**Aim 1, clean clips: reached.** The average error of Max is 0.5 %, for 0.0 % for the lowest of the six published detectors. The limit was 3 points.

**Aim 2, twelve conditions: reached against two detectors out of three.** The average error of Max is 5.9 %. The difference is -7.8 points with Codecfake (95 % interval: -11.4 to -5.4) and -35.1 with AASIST (-40.6 to -29.7). With the first ten layers of Pellav2 it is -0.5 (-2.7 to +1.2): the interval contains zero, so this part of the aim is missed. With one threshold for all the collections and conditions, the other total announced in the script, the difference is -4.8 (-6.1 to -2.7).

**Out of order.** Two numbers of the test of the fourth round, 5.9 and 8.1 %, were computed before the examination instead of after it: the application shows them, and its file must be complete before a detector can run. They changed nothing. Two sentences about Pellav2 were also corrected in the section above after it was written, and before any result was read: its place in the ranking of the Arena, and why the whole of it does not run here.

**Weight.** The clips and the published scores took 28 MB instead of the 15 that were expected, because the clips are far from one another inside large files.

**Added once the results were known.** The number of clean clips on the wrong side, and how much the best threshold moves from one condition to another. They describe the results and changed nothing in the detectors. The first examination, the recordings of ten seconds, the cleaned voices and the nineteen single recordings were then given to Max. All the results are in [docs/REPORT.md](../docs/REPORT.md).

---

# Seventh round: answering sooner, and what will be measured

**Why.** Until now the first answer came after about six seconds of speech: a window holds four seconds, there is a new one every second, and three are needed. Can the application answer from the first second and stay as good?

**What was tried, on training windows only** (`research/quick.py`). 1,700 of the 6,797 windows that the second ear of Max heard were drawn at random. They went through noise, rooms and codecs, and some of them through a call. Each one is scored by the committee that met neither its voice nor its collection. Those with enough speech from the first second are kept: 1,250. The limits for the voices of a committee are set on those of the two others.

| Max has heard | 1 s | 2 s | 3 s | the whole window, 4 s |
|---|---|---|---|---|
| error in % | 19.2 | 14.7 | 13.1 | 11.8 |

- **Short windows cannot replace the long ones.** Where the four seconds are full of speech, 958 windows, the average of four windows of one second is wrong for 16.1 %, and the whole window for 13.3 %.
- **There is nothing to learn again.** On windows of one second, for the second ear alone, a decision learnt on windows of one second makes 18.3 % of errors and the present one 18.6. The models keep their numbers. Only their files change, to accept shorter sounds.

**The new rules of the application.**

1. Nothing changes for the windows of four seconds. There is one per second. As soon as the last six seconds hold three of them, their average gives the answer with the usual limits.
2. A voice that begins, or that starts again after a pause of one second, is also scored alone after 1, 1.5, 2, 2.5, 3 and 3.5 seconds, on a window that holds nothing else.
3. Without three whole windows, a window decides alone, and must be clearer. For 1, 2 and 3 seconds, the limits are the least strict ones that add at most 0.5 % of wrong answers, on each side, to those that the whole window gives with the usual limits. Between these lengths they follow a straight line, and they join the usual limits at six seconds. The share was chosen among 0.5, 1, 2 and 3 %, on the same training windows. With 0.5 %, after two seconds 66 % of the real voices and 44 % of the synthetic ones have the right answer. After four seconds there is one point more of wrong answers than with the whole window alone (7.6 % of the real voices and 6.0 % of the synthetic ones, instead of 6.5 and 5.0), and two or three points more of right ones. With 1 %, there are more than two points more of wrong answers.
4. When a short window clearly says something else than the current answer, somebody else is speaking: the scores that came before are forgotten, and the windows of four seconds wait until they hold this voice only. The scores are also forgotten when a window of four seconds clearly says the opposite of the answer. This could give false alarms in a long call. One minute of 12 recorded talks, with the random changes of sound of the training, was played to Max and XL: they never said "synthetic", with the rules of before, with these ones or with four more careful versions of this last one. The simplest was kept.

In a first version of these rules, the windows of four seconds started again with each voice. Short sentences between pauses of one second would then never have filled one. It was replaced while the sounds of the test were being scored, before any of the results was read.

The limits of the three other detectors are set in the same way.

**What will be measured, once** (`research/live.py`), with the rules of before and the new ones. Each voice is scored by the decisions that never heard it, with limits set without it.

1. The first seven seconds of the 150 recordings of the application's table, each in four of the 12 conditions in turn: 600 streams. A recording that is shorter is followed by silence. Seconds are counted from the first word.
2. 72 changes of voice. In each condition and for each third of the voices: six seconds of a reader, then eight seconds of a Microsoft or an older Windows voice, and the opposite. Half of them have a pause of 1.5 seconds in between.
3. The 1,800 recordings of up to ten seconds of the sixth round, judged again from the scores that are already there.
4. Added while the first measure was running, before any result was read: the 208 clips of the second examination, clean, then each in one of the 11 other conditions, in turn. These 416 streams of four seconds are played to Max as the application runs it. No aim is set for them. They will say whether limits set on training voices also hold for the voices of other laboratories.

The aims are for Max. The first three tables will also be given for the other detectors.

**What would be a success, for Max.**

1. Two seconds after a voice begins, at least half of the voices have the right answer, all kinds and conditions together. With the rules of before, none has one.
2. Nothing is lost later. After six seconds, and for the recordings of ten seconds, the right answers are at most one point fewer than before, and the wrong ones at most one point more.
3. The first answer is wrong at most two points more often than before.
4. A new voice is recognised at least two seconds sooner than before, in the middle of the 72 changes.

The results are given whatever they are.

---

# Seventh round: what was done

The streams were scored on 24 December 2026. Only the number of streams already scored was read before the first measure had finished. The short windows are the same in the two versions of the rules, and the whole ones are those of before, so nothing had to be scored again when the rules were corrected.

**Aim 1, two seconds: reached.** Two seconds after the first word, 55 % of the 600 recordings have the right answer and 1.3 % the wrong one. With the rules of before, no recording has an answer yet.

**Aim 2, nothing lost: reached.** After six seconds, 86.5 % of the recordings have the right answer and 1.0 % a wrong one, instead of 80.2 and 0.3. On the recordings of ten seconds, no kind of voice has fewer right answers or more wrong ones: the largest changes are the videos, from 88.7 to 89.6 % of right answers, and the Microsoft voices, from 86.1 to 86.4.

**Aim 3, the first answer: reached.** It is wrong in 2.2 % of the recordings, instead of 0.3.

**Aim 4, a new voice: reached.** In the middle of the 72 changes, the new voice is recognised 2.8 seconds after its first word, instead of 6.0.

**The public clips, without an aim.** On the 208 clean clips, 95 % have the right answer after three seconds and 0.5 % a wrong one. In another condition, 79 and 1.9 %. The limits set on training voices hold for the people of other laboratories: 0.5 % are called synthetic after four seconds. One synthetic clip in twenty is called real when its sound is changed.

**Two rules about whole recordings were changed after the measures.** A test of the program, not a result, showed what was wrong.

- A synthetic passage needs three windows in a row that say so. Windows without speech counted too, as long as the last answer was still displayed, so one short window followed by a silence could be enough. Only the windows that are scored count now. This changes nothing for Max on the recordings of ten seconds. The tables of the report use the corrected rule in both columns.
- A recording made of words too far apart to fill half of a window of four seconds had no answer. It is now judged on its short windows.

**Added once the results were known.** The detail by condition, the list of the first answers that are wrong, and the ten-second verdicts with the short windows. They describe the results and changed nothing in the rules. Nothing was downloaded for this round. The tables are in [docs/REPORT.md](../docs/REPORT.md).

---

# Eighth round: the voices of today, and voices that come out of a loudspeaker

*Written on 24 December 2026, before any of the new clips was given to a detector.*

**Why.** Somebody tried the application for real. A telephone was held in front of the computer, with the voices of ChatGPT and of Claude: the answer stayed "not sure". Videos made by a machine were played: some of them were said to be real. The detectors had never learnt the engines of 2025 and 2026, and the table of conditions said that a loudspeaker had been left out of the training on purpose. Two things were missing, and they come together.

**New clips, chosen by fixed rules before any was heard** (`research/today.py plan`, list in `research/today.csv`). They come from public collections that ask for no agreement. Only the first seconds of each file were fetched.

| Source | What it holds | Clips |
|---|---|---|
| ReplayDF | people and four engines, played by 29 loudspeakers and recorded again by many microphones, 110 pairs in all, in six languages | 110 of people, 110 synthetic |
| ElevenLabs v4 | 5 voices, five languages | 34 |
| GPT-4o | 11 voices of the OpenAI interface; those of the ChatGPT application have other names | 22 |
| Gemini 2.5 Pro | 21 voices | 21 |
| VoiceHub | one voice of 33 open engines | 33 |
| Trelis | the same text by nine engines, among them Cartesia Sonic 3, Mistral, ElevenLabs and Gemini | 9 |
| Sora 2 | the sound of fifty videos | 50 |
| YODAS | people on YouTube, ten languages | 48 |
| FLEURS | people who read sentences on their own devices, twelve languages | 24 |

Three things did not go as planned, and all of them were settled before any detector heard a clip. Another collection of videos made by Sora 2 and Veo 3.1 was listed first: ten of the thirteen clips that were fetched hold no speech, and the videos of Veo have no sound at all, so it was replaced. The list asked for four texts of Trelis, and the download limit of this round was reached after the first one. For the same reason, the clicks that the authors of ReplayDF recorded to measure their loudspeakers were left out.

**One third is kept for an examination.** What is kept is whole: a loudspeaker, an engine or a voice is never on both sides. All the clips of Trelis are kept, so that some engines are never met at all.

**What is learnt again.** Only the decisions of XL and Max. The two networks that listen stay as they are, and so do Compact and Large. The training windows of the earlier rounds are still there. The new ones are:

- the new clips, under the random conditions of the earlier rounds;
- the new clips, those of the ten collections and our own voices, through three paths: played by a loudspeaker and picked up by a microphone, under the music and the codec of a video, or both one after the other. The loudspeaker, the room and the microphone are imagined, and new each time. The function that plays the loudspeaker in our tests, and the codec Opus, are still not used.

Every kind of voice goes through every path, so that a path says nothing about the answer.

**How the choices are made.** By the three committees, on what each of them never met. One committee never hears ElevenLabs, another never hears OpenAI (GPT-4o and Sora 2), the third never hears Gemini. Each also misses a third of the loudspeakers, of the open engines and of the languages, on top of what it missed before. How much the new voices count is chosen among ten settings, by the average error on seven questions: our own voices, the ten collections, calls, the recent engines, the replayed clips, and the paths for new and for older voices.

**The limits.** As before, a limit accepts 5 % of mistakes on one window, for people and for machines. Until now, our own voices and the ten collections weighed the same in this count. The windows of this round are a third family, with the same weight as each of the two others. The limits of a short sound are set again as in the seventh round, with the new decisions.

**When the answer stays "not sure".** Two changes are studied, on training voices only, each judged by the committee that never met it.

1. *Closer limits as the same voice goes on.* After 10, 20 and 30 seconds, more sound has been heard, and the same share of mistakes may allow closer limits. This is kept if it gives at least five more answers in a hundred.
2. *The side that the voice leans to.* After about six seconds, the application says "probably synthetic" or "probably real" in place of a plain "not sure", with how often such an answer is right. It never replaces a clear answer.

**The examination.** The clips that were kept are scored once, at the end, with the decisions and the limits of the seventh round and with the new ones. They go through the application itself: the same cuts, the same rules, the same limits. Each clip that is not already a recording of a loudspeaker is heard in four situations:

- as it is;
- through the loudspeaker of our tests, which the training does not use;
- in a video: music of the test part, 15 dB below the voice, then Opus at 64 kbit/s;
- in a video, played by that loudspeaker. This is what the person who tried the application did.

What is reported is the answer at the end of the clip: right, wrong or not sure. Nothing is changed after this examination.

**What we aim for.**

1. Among the synthetic voices of recent engines, at most half as many answers "real" as before, and at most half as many "not sure", over the four situations.
2. At most 5 % of people called synthetic, over the four situations.
3. On the clips of ReplayDF, recorded again through loudspeakers that were never met, an error of 15 % or less.
4. On the tests of the earlier rounds, an average error at most one point higher than before.

---

# Eighth round: what was done

**The decision of Max became a small network.** The rules above speak of ten settings for the share of the new voices. All ten were tried with the weighted sums of the earlier rounds. What Max gained on recent voices, it lost on ours: 9.6 % of errors instead of 7.4. A small network over the layers 4, 5 and 6 together was then compared with these sums, by the same three committees and with the same mark. The marks, on training voices only, are in section 3 of [docs/REPORT.md](../docs/REPORT.md). Three other things were settled in the same way: the second ear heard all the older windows, 45,000 of them instead of 6,800; the network asks 384 questions and is corrected 2,500 times; its answer counts three times, on the scale of XL. The new voices weigh 60 % of what it learns from, and the three paths 45 %. For XL they weigh 45 and 30 %.

**What was tried and not kept**, on the same training voices:

- the main directions of what the ear hears, or the same weight for all of them: 14.3 to 16.2 %, for 13.9 with the sums;
- a network that learns 60 % longer, or gives the new voices a smaller share: 12.4 %, for 12.1;
- the spread and the movement of each measure, next to its average: 0.4 point better when learnt from half of the windows, but everything would have to be heard again;
- a small network for XL, from the averages of its three layers: 20.0 %, for 18.8 with the sums. The version that sees all its measures was stopped before the end: it was too slow to learn 24 times on this laptop.

**When the answer stays "not sure".** The first change was not kept: closer limits after 10, 20 and 30 seconds were studied up to ten seconds, and brought almost nothing, because a voice that is misjudged stays so. What happens later could not be studied: few clips last more than twelve seconds. The second one was kept, and goes further than announced. An answer that leans to one side is called "probably real" or "probably synthetic" at every length, not only after six seconds. For a window of four seconds, the limits of these answers accept 15 % of mistakes instead of 5. For a shorter one, they accept three times more added mistakes than a clear answer does.

**The examination** was judged once, on 24 December 2026, after everything above. Its clips had been heard by the two networks before that, and only the number of clips already heard had been read. A first reading of the table was followed by a check, because the line about people showed the same shares in the four situations: their scores do differ, and the shares are a coincidence.

1. **Recent engines: reached.** Over the four situations, "real" goes from 18 to 0 % of the answers, or 3 % with "probably real", and "not sure" from 30 to 4 %.
2. **People called synthetic: reached.** 4 %, for a limit of 5. It was 2 % before.
3. **ReplayDF: reached.** 6.2 % of errors, for a limit of 15.
4. **The older tests: missed.** The average error of Max moves by +3.6 points on the first examination, and by +1.2 on the clean clips of the second one, for a limit of one point. In the 12 conditions of the second one it moves by +0.2, and on Microsoft voices by -1.0.

Nothing was changed after these results.

**Added once the results were known.** The two older examinations were scored a second time, with the new decisions, and the differences were given an interval (`research/again.py`). Their first tables stay in the report as they were. Also added: the share of the answers that are only probable, second by second, and how often they are right in this examination (81 %), which the page shows.

**Decided after the examination, for Compact and Large only.** The rules said that these two would stay as they are. They had been given the answer "probably" like the others, and then the same clips, for comparison. On them, that answer was right 44 and 50 % of the time. It was taken away, so both are again exactly what they were in the seventh round, and the page now says which share of the recent voices its model recognises. XL and Max were not touched.

**Weight.** 148 MB for a limit of 150.

---

# Ninth round: the voices of assistants, and voices taught by the person who listens

*Written on 24 December 2026, before the examination described below.*

**Why.** The person who tries the application held their telephone in front of the computer again. The voice of ChatGPT is now recognised. Those of Claude and of Grok never are.

**Where these voices come from.** Anthropic names ElevenLabs among its subcontractors, for the voice of Claude. Which engine and which voices is not public. xAI sells a set of voices, but its application speaks with a voice agent of its own. No public collection holds the application of Claude. Three collections come close, and ask for no agreement (`research/assistants.py`, list in `research/assistants.csv`, 5 MB):

| Source | What it holds | Clips |
|---|---|---|
| ElevenLabs library | samples of the voices that ElevenLabs offers, one clip of each | 46 |
| Grok | voices sold by xAI, one clip of each | 8 |
| Grok agent | the agent of Grok on a telephone line, four moments of one call | 4 |

**The failure, measured first.** The detector of the eighth round heard 8 of the ElevenLabs voices, drawn beforehand, and all the clips of Grok, in the four situations of the previous examination. It knows the voices of ElevenLabs when the file is given to it. Through a loudspeaker, three out of eight "sound real". The voices sold by xAI are recognised almost always. The agent of Grok is recognised one time in four, and never through a loudspeaker. So the report was right, and Grok fails by its agent.

**What is learnt again.** Only the network that decides from the own ear of Max. It has 38 more voices of ElevenLabs, and the 8 voices sold by xAI. The latter were first kept for the examination; as the detector already knew them, they went to the training once this had been seen. The recipe is the one of the eighth round: the same paths, the same shares, the same number of steps. Three changes were tried on training voices and not kept: more weight for the synthetic voices of ReplayDF, the average of two networks, which doubles the file for 0.2 point, and learning XL again, which brings nothing to Max.

**A voice can be taught.** No list of engines will ever be complete, and a company can change its voice overnight. But what a voice leaves in the own ear of Max is much richer than what the decision uses. In a first trial, the voices sold by xAI were enough to know the agent of Grok again, in every window, and none of 24 people was taken for it: the mark is there, and the decision misses it. So the application gets a new function: the person who listens says "this voice is a machine", and four seconds are enough to know it again.

The rule is in `voicecheck/lessons.py`. What the ear hears becomes 512 numbers, chosen so that what changes little from one person to another counts more. A lesson is the direction from the average person to the voice taught. A window that goes further than 4 usual gaps between people in this direction loses 1.5 on its score for each gap more. A person taken for a machine can be taught too: beyond 5 gaps, the score gains 1 for each gap more. Lessons with the same name are averaged: what remains is what they share, the machine. With 2, 4 or 8 voices of the same kind the start goes up by 0.5, 1 and 1.5 gaps, because a person has then more chances to resemble one of them. The voice that moves the score the most decides. For a sound of 1, 2 or 3 seconds, the gaps are counted 1.3, 1.1 and 1.05 times wider.

These numbers were chosen on training clips, 337 of them, through eight imagined telephones. Each engine and each person was judged by the committee that never met them, with axes made without them. A fixed limit on the resemblance, without the score, accused 17 people more in a hundred. The ear of XL, the nearest neighbours, or removing what is common to a telephone brought nothing. One choice was made with the voices of the examination in view: 512 numbers rather than 256, because the agent of Grok was known better. For lessons, the four moments of this agent are therefore an example, and the real examination is the third one below.

**The examination.**

1. *Assistants.* The 8 voices of ElevenLabs and the 4 moments of the agent of Grok, through the application, in the four situations, with the decisions of the eighth round and with the new ones. A first version, that had only learnt the 38 voices of ElevenLabs, was scored on them once, to know whether the idea was worth the work. No setting comes from it.
2. *What it costs.* The clips of the eighth round and the older tests, before and now. They have been seen in earlier rounds: they are no longer an examination, only a check.
3. *Lessons.* The 208 clips of the second examination, from which nothing was ever learnt, through four telephones that were not used before. Each engine that has several clips gives eight lessons, its clips in turn, each through a telephone drawn at random. The other clips of this engine and all the people are then judged. This is done once.

**What we aim for.**

1. Of the voices of ElevenLabs played by a loudspeaker or in a video, at most half as many "sounds real" as before.
2. At most 5 % of the people of the eighth round called synthetic.
3. After a lesson of one sentence, at least 20 points more of the windows of the same engine recognised through the same telephone, and at most 4 points more of people accused.
4. On the older tests, an average error at most one point higher than in the eighth round.

Nothing is changed after this examination.

**Changed between the first and the third examination.** The answers about the assistants were known by then, those about the lessons were not. On the training clips, four machines taught through the same telephone accused too many people: 9.5 points more, and 16 points with eight machines. The average of the lessons that have the same name, and the start that goes up with the number of voices, were added for this reason. Estimating what the telephone alone adds to a voice, from the lessons themselves, was tried too and changed nothing.

**The results**, known on 25 December 2026.

1. **ElevenLabs through a loudspeaker or in a video: reached.** "Sounds real" goes from 6 answers out of 24 to 1.
2. **People called synthetic: reached.** 3 %, for a limit of 5.
3. **Lessons: half reached.** +21.1 points for the machines, for a goal of 20. +5.4 points for people heard through the same telephone, for a limit of 4.
4. **The older tests: reached.** The average error of Max moves by +0.0 points on the first examination, by +0.0 on the clean clips of the second one, by +0.4 in its 12 conditions, and by -0.3 on Microsoft voices, for a limit of one point.

**Added once the results were known.** The recordings of ten seconds, the cleaned voices and the nineteen recordings taken one by one were scored again with the decisions of today, and a figure shows the lessons. In the page, the buttons of the lesson no longer move when the answer gets shorter, and nothing sticks out of the frame on a telephone. Nothing changed in the detection.

# Tenth round: a machine learnt while it speaks

*Written on 25 December 2026, before the examination described below.*

**Why.** The person who tries the application asked for a button: one gives an artificial voice to the application, and it learns this voice in real time. Until now a lesson came afterwards: listen, stop, choose the seconds to learn from.

**What had to be solved.** To make a machine speak, one speaks to it. The microphone then hears two voices, and the one of the person must not be learnt as a machine. The conversations of training show that this is not a detail. An application that learns everything it hears calls the person synthetic in 33 % of its answers before the machine has said a word, instead of 2.

**The conversations.** `research/live.py conversation` imagines them: a person and a machine in turn, in front of the same microphone and in the same room, the machine through the loudspeaker of a telephone. Each speaks twice when its recordings are long enough: 2.5 to 8 seconds for the person, 6 to 12 for the machine. In two conversations out of three, more than a second goes by between the turns; in the others, less than one. There is one conversation for each of 161 synthetic voices of the training. Everything goes through the code of the application, with the committee that never met these voices.

**The rules**, in `voicecheck/lessons.py`, chosen on these conversations:

- *Voices are told apart.* Two windows of four seconds of the same machine point the same way in the 512 numbers: 0.56 on a scale where 1 is the same direction, in half of the cases. A person and a machine have almost nothing in common, even in front of the same microphone: 0.05, and less than 0.28 in 99 cases out of 100. So a window joins the voice that it resembles most, from 0.4 on, or else makes a new voice. A window that holds two turns of speech separated by a pause is left out.
- *Only one is learnt*: the one with the lowest average score, without the lesson. It was the machine in 128 conversations out of 132 where both could be heard alone. The page shows the voices it heard, and one click takes the other one.
- *Patience.* The person often speaks first, to ask something. A voice that sounds human only counts after four windows, about 7 seconds. A voice that already leans towards a machine counts at once.
- *Each window is judged before it is learnt.* What the page shows during the lesson is therefore an honest trial of what was learnt so far.
- *A longer lesson asks for more resemblance.* It knows the machine better, but also the room and the microphone that people share with it. The start, 4 usual gaps between people after 4 seconds, goes up by 0.5 each time the lesson lasts twice as long, up to 32 seconds. This also holds for the lessons of the ninth round that share a name. On the training clips, with three sentences, the machines recognised go from 91 % to 86 % through the same telephone, and the people accused from 4.9 points more to 2.6.

**The examination.** The voices kept for the examinations of the eighth and ninth rounds, from which nothing was ever learnt, make 59 other conversations: the voices of the videos, Trelis, ElevenLabs, OpenAI, Gemini, VoiceHub, and one with the agent of Grok. The clips are known: how often the detector alone recognises them has been measured before. The conversations, the learning and its rules are not. The application itself judges them. Then the third examination of the ninth round is made again, because the start now goes up with the length of the lesson. That is a second look, and it is said so.

**What we aim for.**

1. The voice learnt is the machine in at least 90 % of the conversations.
2. When the machine speaks for the second time, at least 90 % of the answers are "sounds synthetic".
3. The person is called synthetic at most 5 points more often than without the lesson, before the machine has spoken as well as afterwards.
4. A lesson of three sentences accuses at most 4 points more of the people heard through the same telephone, and still brings at least 20 points for the machines.

Nothing is changed after this examination.

**The results of the first look**, known on 25 December 2026.

1. **The right voice: reached.** It was the machine in 100 % of the 59 conversations.
2. **The machine when it speaks again: reached.** 95 % of the answers say "sounds synthetic", instead of 76 without the lesson.
3. **The person: half reached.** +2.5 points before the machine has spoken, but **+10.9 afterwards**, for a limit of 5.
4. **Three sentences: half reached.** +5.1 points for the people, for a limit of 4, and +31.8 for the machines, for a goal of 20.

**Changed after the examination.** It had been said that nothing would be. The third miss had another cause than the lesson: without any, the person who spoke after the machine was already called synthetic in 24 % of the answers, because the one about the machine stayed on the page for about two seconds. To leave a known fault in the application would have helped nobody. So the promise was not kept, and four rules changed:

- *The answer goes away when someone else begins.* After a pause of one second, if the first words do not sound like the voice that the answer is about, this answer is forgotten at once: under 0.1 on the scale above after one second, 0.15 after one and a half, 0.2 from two on. In the conversations of training, someone else is noticed in 90 % of the cases after one second and 98 % after two. The same voice is taken for another one in 7 and 5 %, which only means waiting for a new answer. This also works without any lesson, with Max only.
- *More patience.* A voice that sounds human counts after six windows instead of four. A window is scored as soon as half of it is speech, so this is about six seconds of speech instead of four. In the page, someone who asked a question of six seconds saw their own voice called synthetic.
- *One odd window changes nothing.* In the page, a single window took the place of a voice that was already well known. Once a lesson counts, another voice must now last three windows to take its place. The conversations of training hardly see the difference: 65.6 % of the answers without this rule and 64.8 with it, when the machine speaks for the first time.
- *Only speech is counted.* The seconds of a lesson, which decide how much resemblance it asks for, also counted the silence around the voice: the page said 18 seconds for a machine that had spoken for 12.6. This moves the numbers below by about one point at most.

The last three faults were seen while two conversations of the examination were played to the page. The values were all chosen on the conversations of training. Those of the examination were then heard again, after each change: what follows is no longer an examination.

| "Sounds synthetic", in % of the answers | First look, without the lesson | With it | Now, without the lesson | With it |
|---|---|---|---|---|
| the machine speaks for the first time | 66 | 73 | 67 | 71 |
| the machine speaks again | 76 | 95 | 76 | 95 |
| the person, before the machine has spoken | 1 | 3 | 1 | 1 |
| the person, afterwards | 24 | 34 | 7 | 9 |

On the conversations of training, in the same order: 58, 73, 59 and 65 for the first line, then 69, 96, 72 and 95, then 2, 5, 2 and 3, and 23, 26, 2 and 3 for the last one.

The patience has a price. Of the 11 machines that were missed at first, 4 are now known before the end of their first turn. With the rules of the first look, 8 were. On the conversations of training, 14 of the 35 missed machines are, and 20 would be with four windows.

**Added once the results were known.** The tables of the live answers were made again with the rule about someone else (`research/live.py`): the false alarms on recorded talks are the same. A voice that takes over without a pause is recognised a little later, see the report. The length of a lesson was also measured on training clips: a lesson of eight sentences of four seconds is worth no more than one of four, so the page says after 16 seconds that the voice is well known. The resemblance of two windows, first measured on other training sounds, was measured on the conversations themselves: 0.59 for two turns of the same machine, 0.04 for a person and a machine, under 0.21 in 99 cases out of 100.

# Eleventh round: the traces of the machine, or the tone and the voice?

*Written on 25 December 2026, before the examination described below.*

**Why.** The person who tries the application says that Max recognises synthetic voices well, and is afraid that it recognises their tone and their voice, not the traces of the machine. The fear is reasonable. If most of the synthetic voices of a training speak in the same flat tone, a detector can learn this tone, and be right in every test made of such voices. None of the earlier rounds could tell.

**How to tell.** One thing is changed at a time in a recording (`research/twins.py`). All its versions then go through the same telephone and the same noise.

- *Another tone, and no machine* (`research/tone.py`). The recording is played on a tape whose speed changes every 5 ms: higher, lower, flat, twice as lively, or with the melody of a synthetic voice. If the answer changes, the detector listens to the tone.
- *Retouched.* The same change of height, 3 semitones up or down, by programs that keep the rhythm: an editor (Rubber Band), a stretching of the sound (WSOLA), and pieces of voice put closer or further apart (PSOLA). No machine speaks, but each program leaves traces of its own.
- *Copied by a machine* (`research/fakes.py`). Four vocoders make the voice again. The words, the melody, the timbre and the room stay. If the answer does not change, the detector does not hear the machine.

There is also a natural test. The two first examinations hold real and synthetic clips of the same 25 people: politicians, actors, readers. Between two clips of one person, neither the voice nor its height can tell.

**What was measured first**, on 163 people and 173 synthetic voices of the training, each judged by the committee that never met it. With Max as it was, "sounds synthetic", in % of the recordings:

| | People, as files | through a telephone | Synthetic voices, as files | through a telephone |
|---|---|---|---|---|
| nothing changed | 4 | 6 | 90 | 67 |
| flat, on the tape | 7 | 12 | 82 | 47 |
| the tone of a voice of the other kind, on the tape | 20 | 21 | 90 | 57 |
| 3 semitones higher: on the tape | 5 | 7 | 89 | 68 |
| the same, by stretching | 4 | 4 | 93 | 55 |
| the same, in the editor | 43 | 29 | 95 | 76 |
| the same, in pieces | 50 | 39 | 96 | 86 |
| copied by a neural vocoder | 99 | 88 |  |  |
| copied, the phase being guessed | 64 | 50 |  |  |
| copied from pulses | 99 | 87 |  |  |

- *Max does hear the machine.* The same person, with the same words and the same tone, goes from 4 % to 99 % when a neural vocoder makes the voice again. And of the 275 pairs of the natural test, 100 % are in the right order: the real clip has the higher score.
- *It does not hear the height.* Three semitones higher on the tape or by stretching, people are not accused more than before.
- *The fear is right on one point.* The melody of a synthetic voice, laid on a person, is enough to accuse 20 % of them.
- *And there is another fault, that nobody had seen.* Max hears every trace, also those of a retouch. The same change of height, made in an editor, accuses 43 % of the people.

**What is learnt again.** Only the small network that decides from the own ear of Max. It now also learns from twins. 3,600 times, a recording of a person is drawn, and four windows are made of it: as it is, with another tone, copied by a machine, and both. The two first are real, the two others synthetic, and all four go through the same path. With 1,800 windows of synthetic voices whose tone was changed, they weigh 10 % of the training. One time out of two, a window is mixed with its own twin instead of any other window: between the two, only what the machine leaves in the voice changes. The tone is changed by the tape six times out of ten, and by the editor otherwise. The neural vocoder exists in 24 versions, whose numbers were moved at random, so that its traces are not always at the same places. The rest is the recipe of the ninth round: the same windows, the same shares, the same number of steps.

**Never used in the training**, to see what is really learnt: the stretching, the pieces, and one of the four vocoders, a sum of pure tones.

**Tried on training voices and not kept.** The mark is the average of seven errors: our voices, the ten collections, calls, recent engines, real loudspeakers, and the imagined paths for both. It was 12.8 % before this round, and 12.8 with the recipe above. Two draws of the same recipe differ by 0.1.

- Twins retouched in pieces and by a phase vocoder, both called real like the others: people changed in this way are accused five times less, but the mark goes up to 13.7. What these programs leave in a voice is too close to what some synthesisers leave.
- The same, with the goal half way between real and synthetic: 13.0, and half of the accusations stay.
- Twins that weigh twice as much: 13.1.
- The tape only: 13.0, and the editor accuses as many people as before.
- A rule that asks the network for the same answer to two tones, and for a gap between a voice and its copy: 13.0.

**The examination.** The voices of all the earlier examinations, from which nothing was ever learnt, at most one recording each. The clips are known: how Max answers to them as they are has been measured before. Their changed versions are not. Max as it was at the end of the tenth round and Max as it is now hear the same windows of four seconds, as files, then through an imagined telephone. The older examinations are then made again with the new decision, which is a second look, and it is said so.

**What we aim for.**

1. *The tone.* People who are given the tone of a synthetic voice, on the tape, are called synthetic at most 5 points more often than when nothing is changed, as files and through a telephone.
2. *The editor.* People retouched in the editor are called synthetic at most half as often as before, as files.
3. *The machine.* Copies of people are called synthetic at least as often as before for each of the four vocoders, and at least 5 points more often on average through a telephone.
4. *Nothing lost.* When nothing is changed, synthetic voices are recognised at most 2 points less often than before, and people accused at most 1 point more often, as files and through a telephone.
5. *Machines that change their tone.* Synthetic voices are still recognised in at least 80 % of the cases as files, whatever the change on the tape.
6. *The older examinations.* The average error of the second examination goes up by at most 0.5 point, for clean clips and over the twelve conditions, and the recent voices of the eighth round lose at most 2 points of right or probable answers.
7. *The same person, real and synthetic.* At least 99 % of the pairs are in the right order, as before.

**The results of the examination**, known on 25 December 2026. The whole table is in the report. Before → now, "sounds synthetic", in %:

| | People, as files | through a telephone | Synthetic voices, as files | through a telephone |
|---|---|---|---|---|
| nothing changed | 2 → 1 | 3 → 2 | 89 → 89 | 67 → 63 |
| flat, on the tape | 3 → 2 | 4 → 2 | 79 → 73 | 45 → 40 |
| the tone of a voice of the other kind, on the tape | 11 → 3 | 10 → 2 | 88 → 77 | 62 → 39 |
| 3 semitones higher, in the editor | 32 → 9 | 22 → 11 | 94 → 88 | 78 → 63 |
| 3 semitones lower, in the editor | 37 → 17 | 20 → 7 | 95 → 92 | 82 → 70 |
| 3 semitones higher, in pieces | 30 → 29 | 27 → 24 | 97 → 96 | 83 → 81 |
| copied by a neural vocoder | 95 → 100 | 77 → 90 |  |  |
| copied, the phase being guessed | 56 → 80 | 43 → 58 |  |  |
| copied from pulses | 100 → 100 | 83 → 90 |  |  |
| copied from a sum of pure tones | 93 → 96 | 61 → 75 |  |  |

1. **The tone: reached.** +1.8 points as files, -0.5 through a telephone, for a limit of 5. It was +9.1 and +7.3.
2. **The editor: reached** for the two changes of height. For a voice sent up and back to its own height, from 27.7 to 15.0 %, it is just above the half.
3. **The machine: reached.** No vocoder is recognised less often, and the average goes up by +12.5 points through a telephone.
4. **Nothing lost: missed through a telephone.** -4.8 points for the synthetic voices, for a limit of 2, with an interval from -8.3 to -1.2. As files nothing is lost, and people are accused less often in both.
5. **Machines that change their tone: missed.** 73 % when they are flat and 77 % with the tone of a person, for a goal of 80. The three others are above.
6. **The older examinations: reached.** +0.4 and -0.1 point on the second one. On the recent voices, 94 % of the answers are right or probably right instead of 93.
7. **The same person, real and synthetic: reached.** 100 % of the pairs, as before.

**Nothing was changed after the examination.** The network that passed it is the one of the application.

**Added once the results were known.**

- *Why the fourth aim is missed.* Whatever the limits, the scores tell people from synthetic voices as well as before: 3.6 % of errors instead of 4.1 as files, 13.6 instead of 13.2 through a telephone. The answers became more careful, on both sides.
- *The voices of assistants* are recognised a little less well than after the ninth round, see the report. A first idea was that Max knew them by their tone, and had to forget it. It is wrong: before this round it recognised 92 % of the 39 clips of ElevenLabs, GPT-4o, Gemini and Grok of this examination as they are, and 90 % with the tone of a person.
- *Other shares of the twins* were then tried on training voices, to see if these voices could be had back. The recordings are the ones of the first trials, not those of the table above. In %:

| | Mark | People with a borrowed tone accused: files, telephone | Machines with a borrowed tone recognised: files, telephone | People accused in the editor, files: higher, lower | Through a loudspeaker or in a video: ElevenLabs library | Grok |
|---|---|---|---|---|---|---|
| before this round | 12.8 | 23, 23 | 92, 68 | 44, 46 | 44 | 92 |
| **the recipe of this round** | 12.9 | 7, 10 | 86, 44 | 11, 17 | 39 | 86 |
| recent voices keep all the weight they had | 13.0 | 7, 9 | 88, 46 | 12, 17 | 40 | 86 |
| the same, another draw | 13.0 | 8, 8 | 85, 45 | 13, 18 | 40 | 84 |
| synthetic voices with another tone: a third of the synthetic twins instead of a fifth | 12.9 | 10, 10 | 88, 47 | 13, 17 | 40 | 87 |
| half of them | 13.0 | 9, 11 | 88, 51 | 13, 19 | 41 | 89 |
| half of them, and fewer real voices with another tone | 12.9 | 11, 13 | 89, 54 | 13, 21 | 40 | 89 |

  Each one gives a little to the machines and takes it from the people, or the other way round. The average of the networks before and after this round gives 42 and 90 in the last two columns, but only half of what was gained on the tone. None was kept.
