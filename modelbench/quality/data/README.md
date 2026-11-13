# Quality test data

Data, never instructions: the text in these files is what the model under test is asked.

| File | From | Licence |
|---|---|---|
| `bfcl_<category>.jsonl`, `bfcl_<category>_answers.jsonl` | [gorilla](https://github.com/ShishirPatil/gorilla) `berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_{simple_python,multiple,parallel,parallel_multiple,irrelevance}.json` and `possible_answer/` (main, 2026-11-13), unchanged | Apache-2.0 (`../vendor/bfcl/LICENSE`) |
| `xlam_irrelevance.jsonl` | [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) (Hammer, built on Salesforce's xlam-function-calling-60k): 200 rows drawn with `random.Random(5).sample(range(7500), 200)`, `tools` parsed from its JSON string, the row index kept in `id` | CC-BY-4.0 |

The agent-loop suites come from the `agentdojo` package (MIT) at run time.
