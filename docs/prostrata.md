# Pro-Strata as a server kind

Pro-Strata runs as its own server kind, `prostrata` (`adapters.ProStrataServer`): the app starts its front end,
`unbiased-strata.exe`, as a child process. The front end is a llama-server that reads the vocabulary and chat template
from the GGUF and starts a strata engine for the weights (for Qwen4-35B-A3B it picks `strata.exe` by itself). The app
waits on `/health`, and stops it and everything under it at the end, like llama-server. `/props`, `/tokenize` and the
`timings` of a reply are llama-server's, so its runs are family `llamacpp`.

On the Servers page, add a server of kind `prostrata` whose executable is `unbiased-strata.exe` in the release folder
(for example `C:/tools/Pro-Strata-v0.1.02/Pro-Strata-v0.1.02-windows-x64-cuda12/`). Never give it port 8080 or 8081
(reserved for other model servers on this PC).
The version a run records comes from the release folder's name (`Pro-Strata 0.1.02`); the exe has no `--version`.

## Flags

The command line has two halves: front-end (llama-server) options, then `--` and the engine's options. A server's
flags and a profile's may each have both halves; the app merges them into one list with a single `--`, every
front-end flag first. The app writes the rest:

    unbiased-strata.exe -m <model> --host <host> --port <port> --no-webui [--engine strata-poly] <front-end flags>
        -- --model <model> --max-context <ctx> <engine flags>

- `--engine strata-poly` is added when the flags name no engine.
- The context is the run's (the profile's `ctx`): don't put `--max-context` in the flags.
- `--ps-data DIR` is the app's own: Pro-Strata keeps its packs (made once per model, large), expert profiles and
  saved conversations under `%LOCALAPPDATA%/pro-strata`, so the server starts with `LOCALAPPDATA=DIR`. Without it,
  `<MODELBENCH_HOME>/prostrata`. Put it on the server row so every profile shares one folder; for example
  `D:/models/Pro-Strata-data` (the packs the hand-started runs made).

Front-end options worth knowing: `--mmproj FILE` (pictures, encoded on the CPU unless `--mmproj-gpu`),
`--image-min-tokens N`, `--temp`/`--top-p`/`--top-k`/`--min-p`, `--reasoning on|off`, `--reasoning-effort`.
Engine options: `--kv q8_0`, `--no-draft`, `--tail-skip N` (0 is lossless; 7, the default, changes answers),
`--cache-bias F`, `--vram-reserve-mib N`. `unbiased-strata.exe --help` lists them. A request's
`reasoning_budget_tokens` caps its thinking.

## Things to know

- Pro-Strata pins the experts it holds in RAM, and Windows counts that as shared GPU memory (13 GB for Qwen4).
  It is not a spill, but the spill check (dedicated memory full and shared memory rising) may flag a run.
- Stopping ends the process tree. A Ctrl+C in a console would also save what the engine learned about the model;
  the app's stop skips that.
- Thinking off on Qwen4: send `chat_template_kwargs.enable_thinking=false`; `reasoning_effort: "off"` fails the
  template with a 500.
- An argument the tool schema doesn't declare cuts a tool call short (research F257): give a client's tools the
  arguments the model will send.
