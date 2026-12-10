# PolyStrata

PolyStrata runs as its own server kind, `polystrata` (`adapters.PolyStrataServer`): the app starts PolyStrata's
OpenAI server (`serve/server.py --engine strata`) as its child process, waits on `/health`, and stops it and
everything under it at the end, like llama-server. Until 2026-11-26 it was served as kind `llamacpp` through
`poly-serve.py` in the research folder, which translated a llama-server launch; that script is gone.

## Setting it up

On the Servers page, add a server of kind `polystrata` whose executable is PolyStrata's `terminal` folder
(for example `C:/tools/PolyStrata-main/terminal`), on a port of its own (8093 here).

From that folder the app uses `.venv/Scripts/python.exe`, `serve/server.py`, `engine-poly/strata-poly.exe` (and
`strata-vision.exe`), `tools/strata_tokenizer.py`, the CUDA libraries under `.venv/Lib/site-packages/nvidia/cu13`,
and `engine-poly/BUILD.json` for the version a run records. Never give it port 8080 or 8081 (the brain's).

What a start writes goes to `<MODELBENCH_HOME>/polystrata/`: `config-<port>.json` (the run config the server reads),
`engine-<port>.log` (the engine's own log, also copied into the run's log as source `strata-poly`), and
`tokenizers/<model stem>-<size>/`, the tokenizer and chat template extracted from the GGUF the first time a model
starts (a `tokenizer/` folder beside the model is used instead when it has `vocab.json`).

The name the server reports for its model (what omp asks for) is the model's `served_as` entry, else its own name:

    uv run modelbench served-as Inkling-2-Mini-APEX-I-MiniPlus-V2.1 polystrata Inkling-2-APEX-PolyStrata

## Flags

A profile's flags and the server's go to strata-poly as they are, with these exceptions:

| Flag | What it does |
|---|---|
| `--reasoning-effort X`, `--reasoning-budget N` | the config's `reasoning_effort`, `reasoning_budget_tokens` |
| `--poly-vision` | the picture reader: strata-vision on the CPU, the `mmproj*.gguf` beside the model, 300 tokens, 8 threads |
| `--poly-mtp` | the `mtp*.gguf` beside the model as `--draft-model` |
| `--poly-name NAME` | the name the server reports, over `served_as` |
| `--poly-tokenizer DIR` | a tokenizer folder instead of the extracted one |
| `--poly-chat-template FILE` | replaces `chat_template.jinja` in the tokenizer folder (the shared, extracted one) |
| `--poly-gpu N` | the GPU, as nvidia-smi numbers them (default 0) |

llama-server's own `--parallel`, `--metrics`, `--no-webui`, `--log-colors` and `-lv` are dropped; its other flags
mean nothing here. PolyStrata has no `/tokenize`, so a speed run sizes its prompts by calibration. A sampler arm's
sampler reaches PolyStrata through the request proxy only (it takes no sampler flags), and is refused on a profile
with `--poly-mtp`, as on any drafting server.
