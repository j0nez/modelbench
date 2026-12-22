# Third-party notices

modelbench's own code is MIT (`LICENSE`). These parts come from others and keep their licences.

## Bundled test data (`modelbench/quality/data/`)

`modelbench/quality/data/README.md` names each file's source, revision and what was changed.

| Data | Source | Licence |
|---|---|---|
| BFCL v4 categories and answers | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla), Berkeley Function Calling Leaderboard | Apache-2.0 |
| xLAM irrelevance (200-row sample) | [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k), built on Salesforce's xlam-function-calling-60k | CC-BY-4.0 |
| IFEval prompts | [google-research/instruction_following_eval](https://github.com/google-research/google-research) | Apache-2.0 |
| IFBench test prompts | [allenai/IFBench](https://github.com/allenai/IFBench) | ODC-BY-1.0 |
| BABILong 0k (bAbI facts) | [RMT-team/babilong](https://huggingface.co/datasets/RMT-team/babilong); bAbI by Facebook AI Research | Apache-2.0; BSD |
| Walden haystack | H. D. Thoreau, *Walden*, via [Project Gutenberg #205](https://www.gutenberg.org/ebooks/205) (Gutenberg header and licence removed) | public domain |

Data that `modelbench fetch-data` downloads at run time (LongBench, openai/mrcr, HumanEval+, MBPP+, Exercism) is not
redistributed here; its sources and licences are listed in the same README.

## Vendored code (`modelbench/quality/vendor/`)

Scorers and generators adapted from these projects; each folder holds the project's `LICENSE`.

| Folder | Project |
|---|---|
| `babilong/` | [booydar/babilong](https://github.com/booydar/babilong) |
| `bfcl/` | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla) (BFCL) |
| `evalplus/` | [evalplus/evalplus](https://github.com/evalplus/evalplus) |
| `ifbench/` | [allenai/IFBench](https://github.com/allenai/IFBench) |
| `longbench/` | [THUDM/LongBench](https://github.com/THUDM/LongBench) |
| `mrcr/` | [openai/mrcr](https://huggingface.co/datasets/openai/mrcr) |
| `ruler/` | [NVIDIA/RULER](https://github.com/NVIDIA/RULER) |

## Bundled browser code (`modelbench/library/briefs/`)

| Files | Project | Licence |
|---|---|---|
| `threejs-voxel/assets/three.module.min.js` | [three.js](https://github.com/mrdoob/three.js) r169 (`three.LICENSE` beside it) | MIT |
| `deep-game/assets/three.module.js`, `three.core.js` | [three.js](https://github.com/mrdoob/three.js) r187, copied into a deep-game workspace (`three.LICENSE` beside them) | MIT |

## Libraries

Installed from PyPI under their own licences, listed with their purpose in `pyproject.toml`.
