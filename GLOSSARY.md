# modelbench

modelbench measures local models and their inference servers on this one PC: speed, system usage and quality. It
asks questions about them as experiments, keeps every model's baseline so a change is measured against the same thing
every time, and runs agents through workflows to build things from a brief.

## Language

### What runs

**Suite**:
What a run runs: tests or a workload, with their settings. A benchmark is the locked kind; every other suite can be
changed, and its scores compare only with our own runs.

**Benchmark**:
A suite locked to a published test method (its dataset, prompt, scoring and sample set), so its scores sit beside
public ones. A copy of a benchmark is an ordinary suite.
_Avoid_: calling the app, llama-bench or our own suites a benchmark

**Quick suite**:
A suite sized to fit the baseline: about a hundred samples for one capability, spread evenly over its tests.
_Avoid_: mini, lite, subset

**Agreement**:
How often an arm's most likely next token matches a reference arm's on the same prompts, and where they first part.
_Avoid_: accuracy, equivalence

**Capability**:
What a suite measures, such as tool calls or long context.
_Avoid_: measures, category, kind

**Test**:
One named set of samples, scored one way, such as `bfcl.simple`.
_Avoid_: check, task

**Sample**:
One item of a test: one prompt and how its answer is judged.
_Avoid_: case, problem, item

**Held-out samples**:
Samples of a test that no quick suite asks, kept for confirming a result found on the quick suite.
_Avoid_: test set, holdout

**Run**:
One suite on one arm, once, with a record of everything that served it.

**Run manifest**:
The record of a run that names everything it used and where its logs and readings are.
_Avoid_: run info, metadata

**Profile**:
A saved way to serve a model: server, model, context, flags, sampler and system prompt.

**Repeat**:
Another run of the same arm and suite, to see how far a result moves by chance.
_Avoid_: epoch, rerun

**Within noise**:
A difference between arms smaller than the spread their repeats show.
_Avoid_: not significant, tie

### Asking questions

**Experiment**:
A question answered by runs: its arms, its suites and how many repeats each gets. It comes from a backlog row or
is the owner's own.
_Avoid_: sweep, group, spec, batch

**Own experiment**:
An experiment no backlog row asked for, such as a quick try of a prompt or a setting.
_Avoid_: ad-hoc run, test

**Arm**:
One variant within an experiment: a profile plus the changes that set it apart from the other arms, from server
flags and request fields to the tool list, workflow or network.
_Avoid_: variant, value, config

**Proposed experiment**:
An experiment a research agent wrote for a backlog row, waiting for the owner to queue it.

**Better arm found**:
An arm that beat a model's baseline in an experiment and again on held-out samples.
_Avoid_: winner, best config

### Baselines and the scorecard

**Baseline**:
The fixed set of runs every model gets on its baseline profile, one quick suite per capability, so improvements are
tracked against the same thing.
_Avoid_: reference (in this sense), idle reading

**First look**:
The first part of a model's baseline: a few samples per capability, quick enough to run right away, with wide
intervals. The full baseline adds the rest.
_Avoid_: quick baseline, preview, smoke test

**Baseline profile**:
The one profile a model's baseline runs on. Changing it, or the engine build it runs on, starts a new baseline
version.

**Idle reading**:
The PC's memory and GPU use measured before a run's server starts.
_Avoid_: baseline

**Reference run**:
The run a comparison measures the others against.
_Avoid_: baseline

**Scorecard**:
How all models compare: each model's baseline results by capability, with published numbers beside benchmarks.
_Avoid_: overview, leaderboard

**Published number**:
A score a model card or leaderboard reports for a benchmark, with its source and the settings it was measured on.
_Avoid_: reference score, official score

**Job**:
Something the owner needs a model for. Not defined yet: it gets its own design session.

**Recommended setup**:
The arm that does a job best, ready to adopt outside modelbench.
_Avoid_: best config, default

### Building things

**Brief**:
The idea a trial builds from: a prompt, its references and the gate the finished product must pass.
_Avoid_: build suite, project type, game

**Gate**:
The checks that decide whether a trial's product counts as built. A gate can build on other gates and take checks
from them.
_Avoid_: test, rubric, smoke check

**Gate check**:
One check of a gate, at one of two levels: fail decides the verdict, warn only reports.

**Workflow**:
The steps that take a brief to a finished product, with the tools the agent gets.
_Avoid_: harness, loop, pipeline

**Step**:
One stage of a workflow, such as one agent session.

**Tool**:
Something an agent can call in a workflow: a script it runs or a harness tool it is given.
_Avoid_: toolkit (for one tool), function

**Trial**:
A brief carried out by a workflow, with its settings such as the model for each step.
_Avoid_: build run

**Intervened**:
Said of a trial the owner typed into after it started.
_Avoid_: manual, assisted

**Rating**:
The owner's blind score of a trial's product, given before the arm is shown.
_Avoid_: review, grade

### Decoding

**Sampler**:
The values that pick each next token from the model's choices (temperature, top-k, top-p, seed).

**Greedy**:
Decoding that always takes the most likely next token, so the same prompt always gives the same answer.
_Avoid_: temperature 0 (one way to get it, not the only one)

### The research

**Backlog row**:
One proposed experiment in the research program's backlog, with its lever, payoff, cost and status.

**Finding**:
A written-up result in the research program, with its evidence and what would falsify it.

**Lever**:
A family of settings the research expects to move results, such as the scaffold or test-time compute.

**Decision**:
A dated choice in the research program's decision log, with the findings behind it.
