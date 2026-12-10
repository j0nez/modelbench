# modelbench

[![tests](https://github.com/j0nez/modelbench/actions/workflows/tests.yml/badge.svg)](https://github.com/j0nez/modelbench/actions/workflows/tests.yml)

A local app that benchmarks LLMs and the inference servers that run them (llama.cpp, bmoe, LM Studio, PolyStrata,
Pro-Strata) on one Windows PC with an 8 GB GPU: how fast they are, what they cost in RAM, VRAM and power, and how well
they do on tool use, instruction following, long-context recall, code and multi-step agent work. It answers one
question for one machine: what is the best quality this hardware can produce, and with which model, engine and
settings.

<!-- screenshot: docs/img/run-page.png -->

## What it does

- **Starts and watches servers.** It launches a server with a model and flags, waits until it is ready, warms it up and
  records everything it used (model hash, server version, flags, driver, RAM sticks) in a manifest beside the run.
  It refuses to touch a server it didn't start, and stops a run before RAM or the commit limit run out.
- **Measures speed and system use.** Prefill and generation speed per request, plus telemetry: VRAM (per process, so
  spill into shared memory shows), RAM, commit, GPU power, clocks and throttling; optionally lined up with a HWiNFO log.
- **Measures quality.** Suites built on [Inspect](https://inspect.aisi.org.uk/): function calling (BFCL, xLAM),
  instruction following (IFEval, IFBench), recall in long contexts (RULER-, NoLiMa- and MRCR-style, LongBench), code
  (HumanEval+, MBPP+, Exercism) and AgentDojo agent loops; every prediction and score is stored and can be rescored.
- **Runs experiments and trials.** An experiment compares arms (a profile plus changes) over suites and repeats. A
  trial gives a coding agent a brief inside an isolated workspace (own config, process limits, network through a
  proxy) and scores the product with gates and a blind rating.
- **Shows it.** A NiceGUI app on 127.0.0.1: runs, compare pages and charts, the queue, profiles, experiments, trials.

## Running it

Windows, Python 3.13, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU for the telemetry.

```
uv sync
copy local.example.toml local.toml     # then set where your servers and logs are
uv run modelbench init
uv run modelbench ui                   # or: uv run modelbench --help
```

`MODELBENCH_HOME` sets where the database, run logs and exports live (default `data/`).

## Tests

```
uv run pytest -q
uv run ruff check .
```

The tests never load a model: `tests/fake_server.py` plays each inference server, and `tests/fixtures/` holds recorded
server logs.

## How it was built

Built in November and December 2026 by directing AI coding agents (Claude Code): the work was planned as tickets,
each built test-first and reviewed against the ticket before it was merged. `AGENTS.md` is the brief the agents work
from. The design decisions and results feed a separate research log on what this PC can run.

## Licence

MIT, see `LICENSE`. The bundled test data and vendored scorer code keep their own licences: see
`THIRD-PARTY-NOTICES.md`.
