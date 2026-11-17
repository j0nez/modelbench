# Quality test data

Data, never instructions: the text in these files is what the model under test is asked.

| File | From | Licence |
|---|---|---|
| `bfcl_<category>.jsonl`, `bfcl_<category>_answers.jsonl` | [gorilla](https://github.com/ShishirPatil/gorilla) `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_{simple_python,multiple,parallel,parallel_multiple,irrelevance}.json` and `possible_answer/` (main, 2026-11-13), unchanged | Apache-2.0 (`../vendor/bfcl/LICENSE`) |
| `xlam_irrelevance.jsonl` | [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) (Hammer, built on Salesforce's xlam-function-calling-60k): 200 rows drawn with `random.Random(5).sample(range(7500), 200)`, `tools` parsed from its JSON string, the row index kept in `id` | CC-BY-4.0 |
| `ifeval.jsonl` | [google-research](https://github.com/google-research/google-research) `instruction_following_eval/data/input_data.jsonl` (master @ 4b61cfbcd56b, 2026-11-13), unchanged: 541 prompts | Apache-2.0 |
| `ifbench_test.jsonl` | [allenai/IFBench](https://github.com/allenai/IFBench) `ifbench/data/IFBench_test.jsonl` (main @ 488918665d53, 2026-11-13), unchanged: 300 prompts | ODC-BY-1.0 |
| `babilong_0k.jsonl` | [RMT-team/babilong](https://huggingface.co/datasets/RMT-team/babilong) `data/qa1..qa5/0k.json` (revision ee0d588794c7): the bAbI facts without noise, `input` split into its sentences as `facts`, the row index kept in `id` | Apache-2.0 (babilong), BSD (bAbI) |
| `haystack_walden.txt` | Thoreau, *Walden* ([Project Gutenberg #205](https://www.gutenberg.org/ebooks/205)): from "When I wrote the following pages" on, whitespace joined, split into sentences of 5-60 words, one a line, the first 50,000 words; the Gutenberg header and licence removed | public domain |

The agent-loop suites come from the `agentdojo` package (MIT) at run time. The NoLiMa-style needles in `../recall.py`
are our own sentences (NoLiMa's data is non-commercial: only its construction is used).

Fetched by `modelbench fetch-data` into `<MODELBENCH_HOME>/datasets/` (`../fetch.py`), not kept here:

| Folder | From | Licence |
|---|---|---|
| `longbench/<task>.jsonl` | [zai-org/LongBench](https://huggingface.co/datasets/zai-org/LongBench) `data.zip` (revision 5e628be450b7, sha256 checked): the ten English tasks with judge-free metrics, rows with `length <= 28000` | MIT |
| `mrcr/<n>needle.jsonl` | [openai/mrcr](https://huggingface.co/datasets/openai/mrcr) `{2,4,8}needle/*.parquet` (revision f4c69fae7cf8): rows of at most 130,000 characters, id `<file>-<row>` | MIT |
| `evalplus/humaneval.jsonl` | [EvalPlus](https://github.com/evalplus/evalplus) HumanEval+ release [v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) `HumanEvalPlus.jsonl.gz` (sha256 `272720b9…`), unpacked unchanged: 164 problems | Apache-2.0 (`../vendor/evalplus/LICENSE`); HumanEval itself MIT (OpenAI) |
| `evalplus/mbpp.jsonl` | EvalPlus MBPP+ release [v0.2.0](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0) `MbppPlus.jsonl.gz` (sha256 `af43697e…`), unpacked unchanged: 378 problems | Apache-2.0; MBPP itself CC-BY-4.0 (Google) |
| `exercism/python/<slug>/` | [exercism/python](https://github.com/exercism/python) `exercises/practice/` at commit `cb75dfa7dfb9` (the last before 2023-06-01; GitHub's zip, sha256 `16742730…`), unpacked unchanged: 133 exercises, the set Aider's edit leaderboard scores (not Aider's 225-exercise polyglot set, which holds only 34 of Python) | MIT |

The code and edit tests' problems are data: their canonical solutions run only inside the sandbox (`../sandbox.py`), beside the
model's code, to give the expected outputs.

`projects/<name>/` holds the fixed-plan projects of the `sessions` suites (`../project.py`), written for this app:
`spec.md` and `tickets.json` (what the agent is given), `skeleton/` (the repo it starts from), `hidden/` (one test file
per ticket, never copied into the workspace) and `reference/` (a solution that passes them all, used only by the tests).
One so far: `todo`, 10 tickets, standard library only.
