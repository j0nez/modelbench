"""A default system prompt for every client of a llama-server: its chat template with a block in front that inserts a
system message when a request has none (one that brings its own keeps it).

llama-server has no system-prompt flag (`--system-prompt-file` was removed upstream), so the way is the model's own
template (the GGUF's `tokenizer.chat_template`) wrapped and passed as `--jinja --chat-template-file`. The prompt goes in
as a single-quoted string literal with only the escapes every Jinja engine knows (`\\\\`, `\\'`, `\\n`, `\\r`), so
llama.cpp's own engine reads it the same as jinja2.
"""

from pathlib import Path

from . import gguf

FILE = "chat_template.jinja"
FLAGS = ("--chat-template", "--chat-template-file")  # the owner's own template, which this one would replace


def _literal(text):
    escaped = text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n").replace("\r", "\\r")
    return f"'{escaped}'"


def with_default_system(template, prompt):
    """`template` with `prompt` as the system message of every request that has none."""
    # one `set` at the top, no block around it: no engine's scoping rules can hide the new list from the template
    return (f"{{%- set messages = ([{{'role': 'system', 'content': {_literal(prompt)}}}] + messages) "
            "if not messages or messages[0]['role'] != 'system' else messages -%}\n" + template)


def for_model(model_path, prompt):
    """The model's own template (from its GGUF header) wrapped with `prompt`. ValueError when the file has none."""
    try:
        template = gguf.read_header(model_path)["kv"].get("tokenizer.chat_template")
    except (OSError, ValueError) as exc:
        raise ValueError(f"can't read the chat template of {Path(model_path).name}: {exc}") from exc
    if not template:
        raise ValueError(f"{Path(model_path).name} has no chat template to add a system prompt to")
    return with_default_system(template, prompt)
