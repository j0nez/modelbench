# Benchmarking with modelbench: what to run, when, and what to change

This page is the playbook for the owner and for agents. The words are defined in `GLOSSARY.md`; the design decisions
behind it are in `.scratch/benchmarking/grilling-notes.md`, and the work to build it is in
`.scratch/benchmarking/issues/`. Parts of it describe pages and commands those tickets have not built yet; each
section names its ticket.

## The four situations

| You want to | Do this | Where |
|---|---|---|
| Try a new model | **First look now** (about 20 min on a 9B), **Full baseline** tonight | model page (06) |
| Answer a research question | Research page → the row's proposed experiment → check the arms → Queue | Research (12, 38) |
| Try your own idea (a prompt, a flag, a sampler) | Experiments → New: one arm for a quick try, several to compare | Experiments (03, 32) |
| Compare with published numbers | Queue the model's benchmarks overnight | Experiments or the model page (10) |

Every run is started by hand. The queue stops, without failing anything, when another model server is running or
RAM is above the limit, and the morning summary says why (07).

## Writing an experiment

Until the Experiments page (32), an experiment is a TOML file: `modelbench experiment new exp.toml` checks it whole
and stores it, `experiment queue <id>` adds its runs to the Queue (arm by arm, repeats together), `experiment show
<id>` lists its arms and runs (`--toml` writes the file back).

```toml
question = "Does -ub 1024 decode faster on the 9B?"
origin = "own"            # or the backlog row it answers, "B117"
suites = ["speed", "tool-use"]
repeats = { speed = 3 }   # or one number for every suite; a suite left out runs once
# seed = 1234             # repeat k runs with seed + k - 1 on every arm; left out, a random one is stored

[[arms]]
label = "ub512"
profile = "qwen3.5-9b"

[[arms]]
label = "ub1024"
profile = "qwen3.5-9b"
changes = { start = { ubatch = 1024 } }
```

An arm's `changes`: `start` (the profile's server settings), `flags` (added after the profile's), `sampler`, `ctx`,
`system_prompt`, `thinking`, `suite` (any setting of the suites' runner, such as `limit` or `output_tokens`), and
`request` (the request proxy's rules, below). Refused before anything queues: a change the suite's runner or the
profile rejects, a sampler change on a suite that pins its sampler, a sampler change on a server started with `--mtp`
or `--ngram` (drafting needs greedy decoding), a sampler key bmoe-server has no flag for (it takes `temperature`,
`top_k`, `top_p` and `seed`), and quality or sessions repeats on an arm that decodes greedily (speed repeats are
fine). On bmoe-server the arm is greedy unless its flags set `--temp` above 0, and always with `--mtp` or `--ngram`;
the repeat's seed replaces any `--seed` in its flags, since bmoe takes the seed only as a flag.

An arm's `sampler` reaches every client of the run, not only modelbench's own requests: the run's whole sampler, with
the repeat's seed, becomes the server's start flags (`--temp`, `--top-k`, `--top-p`, `--seed`, ...) where the server
takes them, and is forced by the request proxy on every request.

### The request proxy

Every suite run's clients (modelbench's requests, omp in a sessions run, a trial's agent) reach the server through a
pass-through on a free local port. An arm's `request` sets its rules: `set` adds a field the client left out, `force`
replaces whatever the client sent, `drop` removes one. A field no rule names arrives as the client sent it; streamed
answers pass back unchanged and in order. Each request is a line of `runs/<id>/requests.jsonl`, named in `run.json`
(`logs.request_proxy`): the time (UTC), the body received and the body forwarded, the status, prompt and output tokens,
and the bytes of the tool definitions. `modelbench requests <run>` shows it (`--bodies` adds both bodies, `--json` the
rows).

B117, `parallel_tool_calls` false, true and left out, as one experiment:

```toml
question = "Does parallel_tool_calls change the parallel tool-use tests?"
origin = "B117"
suites = ["tool-use"]

[[arms]]
label = "false"
profile = "qwen3.5-9b"
changes = { request = { force = { parallel_tool_calls = false } } }

[[arms]]
label = "true"
profile = "qwen3.5-9b"
changes = { request = { force = { parallel_tool_calls = true } } }

[[arms]]
label = "omitted"
profile = "qwen3.5-9b"
changes = { request = { drop = ["parallel_tool_calls"] } }
```

## How long things take on this PC

Seconds per sample on a 9B, from finished runs: tool calls about 5 (AgentDojo agent tasks 8-27), following rules
about 10, long context about 6, writing code about 11, fixing code with tools about 21. A sessions run is about
24 min, speed 2-5 min. The 35B takes about twice as long.

| What | 9B | 35B | Interval |
|---|---|---|---|
| First look (about 25 samples per capability, speed, no sessions) | ~20 min | ~40 min | about ±20 points |
| Full baseline (about 100 per capability, sessions, speed) | ~2 h | ~4 h | about ±10 points |
| One benchmark at full size | 1-3 h | 2-6 h | about ±3-5 points |

The first look's samples are the start of the full baseline's, so the full baseline only runs the rest.

## What the baseline holds

| Capability | Quick suite | Samples |
|---|---|---|
| Tool calls | `tool-use`: its 12 tests, 8 each | 96 |
| Following rules | `instructions`: 50 IFEval + 50 IFBench | 100 |
| Long context | `recall`: 1 per length and depth | about 120 |
| Writing code | `code`: 50 HumanEval+ + 50 MBPP+ | 100 |
| Fixing code with tools | `edit`: Exercism, two attempts | 100 |
| A project over sessions | `sessions` on `todo` | 1 (n = 1) |
| Speed | `speed` | - |

Every model gets one baseline profile, made when the model is added. Changing that profile, or the engine build it
runs on, starts a new baseline version; the old one stays as history on the scorecard.

## Benchmarks

`bfcl`, `ifeval`, `ifbench`, `humaneval-plus`, `mbpp-plus` and `aider-python` follow the published method of the
number they are compared with, at full size. The published numbers live in `published.toml`, each with its metric,
settings and source; a model without one shows "no published number", and a number measured on settings we don't
have shows "not comparable". A benchmark run on other sampler or thinking settings than the model card's gets the note
"settings differ from published", no penalty.

## Reading a result

- **Within noise**: a difference smaller than the spread between repeats. One repeat says "too few repeats to tell".
- **Better arm found**: an arm beat the baseline on the quick suite and again on held-out samples. Only then does the
  scorecard mark it (33). This follows the research program's rule as the owner adapted it: the held-out win counts
  at least 100 samples (or the whole pool where it is smaller, marked "small pool"), a sampled arm has three
  repeats (a greedy one needs none), both arms use the same sample set and the same handler, and the held-out
  samples are other samples of the same tests, not a topic-disjoint split.
- Greedy arms give the same answer every time, so quality and agent repeats on a greedy arm are refused; speed
  repeats are allowed.

## What you can change

An arm can change anything below. The research program groups them into levers (the research vault's
`levers/index.md`, the `research_dir` setting), in its order of attack:

| Lever | Arm changes in modelbench | Findings to read first |
|---|---|---|
| Scaffold | system prompt, tool list (`tool_mode`, `catalog`), tool kind (script or harness tool), edit format, workflow and its steps, omp settings | F002, F001, F011, F077, F084, F086 |
| Test-time compute | best-of-N with a visible-test filter, thinking on or off, reasoning cap | F002, F005 |
| Prompt evolution | system prompt variants | F005 |
| Memory and handoff | sessions harness settings | F004 |
| Cascade | a model per workflow step | F007, F072, F073 |
| Speed | server, engine, engine build, flags (`--n-cpu-moe`, `--moe-cache-mib`, KV types, `--mtp`), context | F006, F040, F042, F092, F094 |

Two settings matter more than their names suggest:

- **Request fields**: `parallel_tool_calls` decides whether a server's grammar allows more than one tool call
  (F093, F095); bmoe's 11-point loss in F046 is likely this. An arm can set, drop or force any request field, and the
  run records the body the agent sent and the body the server got.
- **The sampler under `--mtp` or `--ngram`**: bmoe needs greedy decoding there, so a sampler arm on such a server is
  refused.

## Trials

A trial carries out a brief (prompt, references, gate) with a workflow (steps and tools), with settings such as the
model for each step. It runs omp's TUI on the trial page, so you can watch it; typing into it marks the trial
intervened, and an intervened trial joins a comparison only when you add it. A trial uses its own omp settings folder,
started from the repo's template, never your own settings, and runs with the network soft-off unless its brief turns
it on. Gates are built from a gate library and can build on each other (a gameplay gate on the web game gate). A new
gate check warns until it has been calibrated on stored trials with a known verdict. Tickets 19-29 and 34-36, 39.

### A trial's own omp settings (ticket 19)

`trial_isolation.Trial` starts the trial's server through the serve session (a `serve` run whose config names the
trial; another model server or a taken port refuses the trial, the memory guard ends it `aborted-memory`), the
request proxy in front of it (`<trial>/requests.jsonl`), then writes the agent folder. omp starts with:

- `PI_CODING_AGENT_DIR=<trial>/agent`: `config.yml` is `modelbench/library/omp/config.yml` with the arm's omp changes
  deep-merged on top and `modelRoles.default: modelbench-trial/<model>`; `models.yml` has the one provider
  `modelbench-trial`, the proxy, keyless. No `auth.json`.
- `USERPROFILE` and `HOME` at `<trial>/home`: omp's `~/.omp` root (which `PI_CONFIG_DIR` can only rename),
  `~/.agents` and `~/.claude` are the trial's, empty; so are `APPDATA`, `LOCALAPPDATA` and `HOMEDRIVE`/`HOMEPATH`.
  omp's native addon (~140 MB) is hard-linked from `<MODELBENCH_HOME>/omp-natives` (`isolation.json` says whether
  the link worked).
- None of your `PI_*`/`OMP_*` variables, other tools' config folders or API keys; the implicit llama.cpp, Ollama and
  LM Studio providers are off, and their URLs point at the proxy, never at the brain's `:8080`.
- `--no-title`, and `composer.predictions: false` in the template: in the interactive TUI omp 19 sends a prediction
  request over the whole conversation after every completed turn, and titles are side calls (B122, the Answer of
  ticket 19).

An arm cannot add extensions, skill folders, user-level skills or foreign sources (`Refused`): harness tools, the
brain's among them, come in only through ticket 36. The workspace is checked: its own non-empty `.omp/`, Claude
settings, MCP files, and, when it is not a repository root, the context files above it are reported.
`<trial>/isolation.json` records the omp executable (path, `--version`, sha256), the folder omp reports it reads
(refused unless it is the trial's), the variables set and dropped, and what the workspace holds;
`<trial>/omp-settings.json` is `omp config list --json` in the workspace. The trial page shows how the trial's
settings differ from your live omp config (`omp_live_config` in `local.toml`'s `[machine]` table, read only); a trial or loop run without the record
says "settings not separated" (the workflow loop's `run.json` says so in `omp_settings`).

### Starting a trial (ticket 22)

The Trials page (`/trials/new`) and `modelbench trial <brief> --profile <p>` queue the same record: a run of kind
`trial` whose config names the brief, the workflow (`one-session`: one omp session in goal mode), the profile, the
arm (`models` per step, `changes`: start, flags, ctx, sampler, request, omp; `tools`: the ticked ones), notes and
tags. It waits in the Queue like a suite run; a queued trial can be cancelled, a running one stopped, and one an app
restart cut off is marked interrupted (in `trial.json` too).

```powershell
uv run modelbench trial threejs-voxel --profile <profile> --tools shot --notes "first look" --tag smoke
uv run modelbench trial deep-game --profile <profile> --changes '{"omp": {"compaction": {"enabled": true}}}'
```

- **Tools** come from `modelbench/library/tools/<name>/` (`tool.toml`: kind, one-line description, the definition
  the model reads, its files). The `script` kind is a file the agent runs with bash: `shot` (`shot.mjs`, the one copy
  the loop scripts in `experiments/` also read) and `browse` (`browse.mjs`, a persistent headless browser). Only
  ticked tools reach the workspace; the brief's and the workflow's are ticked first.
- **Briefs** may add a `system_prompt` file (given to omp as `--system-prompt`), `workspace/` files copied in as they
  lie, `tools`, and `asset_paths` (an asset at the path the prompt imports it from). `deep-game` (from
  an earlier hand-run omp session) uses all four; here it runs as one session (its plan-then-task loop is ticket 28's). A
  path that leads outside the brief's folder or the workspace (`..`, absolute, a link) is refused.
- A trial runs a workflow of one step for now; one of several steps, or a model for a step it lacks, is refused.
- The run ends `done` only when omp exits with 0; another exit code, or any error on the way, ends it `failed` with
  the reason (on the run and in `trial.json`), and the queue goes on.
- **The trial folder** `<MODELBENCH_HOME>/trials/<run id>/`: `workspace/` (a git repository: `PROMPT.md` with the
  tools' definitions after the prompt, `references/`, the assets, the brief's files, the tools, in one first commit),
  `sessions/` (omp's session log, outside the workspace), `terminal.log`, and the copies the trial ran with, each with
  its hash in `copies.json` and in `run.json`'s `trial` part: `brief/`, `gate.json` (resolved), `workflow.toml`,
  `tools/<name>/`, `agent/`. Editing a brief, gate, workflow or tool later changes none of them.
- The trial's omp is the `omp_exe` setting, else `omp` on PATH.

## Where to look when analysing a run

- `data/runs/<id>/run.json`: everything the run used, by id and by name: model and file hash, server and command,
  profile and its version, suite and its version, experiment and arm, baseline version, engine build, times in UTC
  and local, the HWiNFO CSV and the row range covering the run, the idle reading, and the paths below. `modelbench
  show run <id>` prints it (02).
- The server log, the inspect logs and the request proxy's log (bodies received and forwarded) are in the run folder
  or named by path in `run.json`.
- A trial's folder also holds copies of its brief, gate, workflow, tools and omp settings, each with its hash.
- `modelbench bundle run <id>` and `modelbench bundle experiment <id>` write a folder that holds all of it, with the
  HWiNFO rows and predictions, so an agent can analyse it without the database (13).
- `modelbench.db` is the source behind all of these; read it only when the manifest doesn't answer the question.
