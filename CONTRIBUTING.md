# Contributing

## A voice that fools it

This is the most useful thing you can bring. [Open an issue](https://github.com/amen-hadded/is-this-voice-real/issues/new/choose), in English or in French, and say:

- which engine or application was speaking, or that it was a person;
- how it was heard: the sound of the computer, a telephone in front of the microphone, a file;
- which model answered, and what the page said. "Save the readings (CSV)" gives every score.

Only attach a sound if the person who speaks in it agreed, and if you have the right to share it. Never send the voice of someone who does not know about it. A description is already a great help.

## Run the tests

```bash
pip install -r requirements.txt pytest httpx scipy onnx pyarrow ruff==0.11.4
ruff check .
pytest -rs
```

The tests that need the best models or PyTorch are skipped when these are absent, and `-rs` says which ones. To run them all, first fetch the models with `python start.py --download`, and install `torch` and `transformers`.

## Change something

- **The page** is plain HTML, CSS and JavaScript, without a framework or a build. Its words are in `voicecheck/web/texts.js`, in English and in French: please change both, or say in the pull request that one is missing.
- **The model.** [The guide](docs/GUIDE.md#change-the-model) says what a model is made of, and section 8 of [the report](docs/REPORT.md) how to run the study again. A new number must come from a script of `research`, on voices that the model never learnt from. Write what you expect in `research/PROTOCOL.md` before you look at the result: this is how four mistakes were found.
- **The rest.** A small pull request that does one thing is the easiest to accept.

## Publish the large models

XL and Max are built and checked by GitHub, in the workflow "Models". Started by hand, it shows their sizes and their fingerprints, which go into `voicecheck/models/release.json`. A tag that begins with `models-` then builds them again, and publishes them only if they are the same files, to the last bit.

```bash
git tag models-2 && git push origin models-2
```
