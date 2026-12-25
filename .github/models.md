The two best detectors of the project, 263 MB together. Nothing to do by hand: this command fetches them once, checks them and opens the application.

```bash
python start.py --download
```

They were put together by [this workflow](https://github.com/amen-hadded/is-this-voice-real/blob/main/.github/workflows/models.yml) from public networks and from the decisions trained in this project, and gave the scores of the study before they were published.

- `max.onnx` holds the first six layers of Pellav2 (Sadanie, MIT) and the decision of Max. It adds its answer to the one of XL.
- `xl.onnx` holds the first seven layers of XLS-R 300M (Meta, Apache 2.0) and the decision of XL.

For non-commercial use, because of two of the collections of voices that taught them. The details are in [licenses](https://github.com/amen-hadded/is-this-voice-real/tree/main/licenses).
