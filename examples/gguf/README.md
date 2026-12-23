# GGUF examples

Each program makes a tiny model by itself, works in its own `demo-...` folder and ends within a few seconds. Nothing is downloaded or
uploaded. You need mlcodec 0.2.13 with `zstandard`, see [Getting started](../../docs/gguf/getting-started.md#install).

| Program | Shows | Guide |
| --- | --- | --- |
| [demo_model.py](demo_model.py) | Makes weights, three quants and an importance matrix | [Getting started](../../docs/gguf/getting-started.md) |
| [keep_many_quants.sh](keep_many_quants.sh) | Pack, look inside, unpack one or all | [a](../../docs/gguf/how-to.md#a-keep-many-quants-of-one-model) |
| [check_download.sh](check_download.sh) | An honest file, a changed one, one without its matrix, and the exit codes | [b](../../docs/gguf/how-to.md#b-check-a-downloaded-file) |
| [publish_recipe.py](publish_recipe.py) | A recipe folder and its way back, with a pretended Hub | [c](../../docs/gguf/how-to.md#c-publish-a-recipe-folder-on-hugging-face) |
| [build_on_demand.py](build_on_demand.py) | A small web server that builds a quant at the first request | [d](../../docs/gguf/how-to.md#d-build-a-quant-on-demand-on-a-server) |
| [repeat_experiment.py](repeat_experiment.py) | Notes that bring back exactly the same model file | [e](../../docs/gguf/how-to.md#e-repeat-an-old-experiment-exactly) |

```bash
sh examples/gguf/keep_many_quants.sh
python examples/gguf/publish_recipe.py
```

The demo weights are random numbers. Sizes and times of the demo say nothing about real models. Those are in
[Sizes and speed](../../docs/GGUF_REPO.md).
