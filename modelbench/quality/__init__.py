"""The quality suite (ticket 05): tool-call correctness and loops, run through inspect_ai against a server the app
started. `loops` detects loops in agent traces and text; `calls` parses tool calls; `datasets` builds the samples;
`scoring` scores a stored prediction (so `rescore` needs no model); `tasks` are the inspect tasks; `suite` runs a
queued quality run end to end."""
