# modelbench

[![tests](https://github.com/j0nez/modelbench/actions/workflows/tests.yml/badge.svg)](https://github.com/j0nez/modelbench/actions/workflows/tests.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776ab)
![Windows](https://img.shields.io/badge/platform-Windows-0a7d72)
[![MIT](https://img.shields.io/badge/licence-MIT-555)](LICENSE)

**Which language model, on which engine, gives the best results on a PC with an 8 GB graphics card?**
modelbench is a local app that answers this by measuring. It starts a model, tests its speed and quality, watches
memory and temperature, and shows which differences are real and which are noise.

![Comparison of one model on two engines: pass rate per tool-use test, with real differences marked](docs/img/compare-engines.png)

*The same model and sampler settings on two engines, 287 samples each: 68 % against 84 %. The gap is almost all in two tests, "several
calls at once" and "several tools, several calls", where the first engine scores 0 of 25. When the model writes the
same calls as plain JSON text, that engine reaches 96 %. So the model can do it, and the engine's handling of parallel
tool calls is the place to look. A single total score would have hidden that.*

## What it does

| | |
|---|---|
| **Speed** | Reading and writing speed at several prompt lengths, time to the first token |
| **System load** | RAM, VRAM (including what spills into normal RAM), power, clocks, temperatures |
| **Quality** | Tool use (BFCL, xLAM), instructions (IFEval, IFBench), code (HumanEval+, MBPP+, Exercism), recall in long texts, agent tasks (AgentDojo), run on [Inspect](https://inspect.aisi.org.uk/) |
| **Comparison** | Runs side by side against a reference, sample by sample, with a check against run-to-run noise |
| **Agent trials** | A coding agent builds something from a brief in its own workspace, with process limits; automatic checks decide whether the result counts |

It works with llama.cpp, bmoe, LM Studio, PolyStrata and Pro-Strata.

## Built for a PC at its limit

Large models fill the memory of a small PC, and that can take the whole machine down. So modelbench

- **stops a run** before RAM or the commit limit runs out,
- **never touches a server it didn't start**, and refuses to start a second one beside it,
- **records what it used** for every run: model, server version, flags, driver and memory, so a result can be traced.

![A 45-minute run with RAM, VRAM, load and temperature over time; the dashed line is the limit at which a run is stopped](docs/img/run-page.png)

*A 45-minute run. RAM peaks at 89.2 %, just below the 90 % line where modelbench would have stopped it.*

## How it works

```mermaid
flowchart LR
    UI["App and command line"] --> Q["Queue<br/>one run at a time"]
    Q --> S["Model server<br/>llama.cpp, bmoe, ..."]
    T["Speed and quality tests"] --> S
    S --> D[("SQLite<br/>every answer, score<br/>and reading")]
    G["Telemetry and<br/>memory guard"] -- "stops the run" --> S
    G --> D
    D --> C["Results, comparison, export"]
```

Python 3.13 with [NiceGUI](https://nicegui.io/) for the interface and SQLite for the data. Everything runs locally on
`127.0.0.1`.

## Try it

You need Windows, [uv](https://docs.astral.sh/uv/), an NVIDIA graphics card, and an inference server with a model.

```
git clone https://github.com/j0nez/modelbench
cd modelbench
uv sync
copy local.example.toml local.toml     # then enter where your servers and logs are
uv run modelbench init
uv run modelbench ui
```

`uv run modelbench --help` lists everything the command line can do. `MODELBENCH_HOME` sets where the database, logs
and exports live (default: `data/`).

## Tests

```
uv run pytest -q
uv run ruff check .
```

More than 800 tests run on every push. None of them loads a real model: `tests/fake_server.py` plays the inference
servers, and `tests/fixtures/` holds recorded logs.

## How it was built

I built modelbench in November and December 2026 by directing AI coding agents (Claude Code). I planned the work as
tickets; each one was built test-first and reviewed against its ticket before it was merged. [`AGENTS.md`](AGENTS.md)
holds the rules the agents work by, [`GLOSSARY.md`](GLOSSARY.md) the terms used throughout the project.

It is made for my own PC and my own questions, so expect rough edges on other machines.

## Licence

MIT, see [`LICENSE`](LICENSE). The bundled test data and scoring code keep their own licences, listed in
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).
