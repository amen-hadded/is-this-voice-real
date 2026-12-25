# Licences

The code is under the [MIT licence](../LICENSE). The models are made of parts that come from others, and of decisions trained here.

| File | What it is | Licence |
|---|---|---|
| `aasist.onnx` | AASIST, the public detector the project started with | [MIT](AASIST-LICENSE.txt), NAVER and EURECOM |
| `silero_vad_16k.onnx`, `tests/data/speech.flac` | Silero VAD, which finds the speech, and a part of its test recording | [MIT](SILERO-VAD-LICENSE.txt), Silero Team |
| `compact.onnx` | the first layer of Whisper base, then a decision trained here | [MIT](WHISPER-LICENSE.txt), OpenAI, then MIT |
| `large.head.npz` | a decision trained here | MIT |
| `xl.head.npz`, `max.head.npz`, `max.memory.npz` | the decisions of XL and Max, trained here | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): **no commercial use** |
| `research/pellav2.decision.npz`, `research/pellav2.tables.json` | numbers of Pellav2 | [MIT](PELLAV2-LICENSE.txt), Sadanie |

Two of the collections of voices that taught XL and Max, RuASD and ReplayDF, exclude commercial use. This is why their decisions do too. Compact and Large did not learn from them.

The two files that `python start.py --download` fetches are put together from these decisions and from public networks:

| File | The network in it | What was changed | Licence of the network |
|---|---|---|---|
| `xl.onnx` | the first seven layers of [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m), Meta, read from the 4-bit version of [onnx-community](https://huggingface.co/onnx-community/wav2vec2-xls-r-300m-ONNX) | the other layers are left out, the decision of XL is added, the file is written again as one ONNX graph | [Apache 2.0](APACHE-2.0.txt) |
| `max.onnx` | the first six layers of [Pellav2](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Pellav2), Sadanie, made from w2v-BERT 2.0, Meta, read from the 8-bit version of [varunpadavala](https://huggingface.co/varunpadavala/cfic-pellav2-k12-int8) | the same, with the decision of Max | [MIT](PELLAV2-LICENSE.txt) |

Because of the decisions they hold, both files are for non-commercial use. No recording of the study is in this repository.
