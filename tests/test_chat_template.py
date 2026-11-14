"""The default system prompt wrapped around a model's own chat template, rendered with jinja2 the way Hugging Face
renders templates (llama.cpp's own engine is checked by the owner's real start)."""

import pytest
from conftest import FIXTURES
from jinja2 import nodes
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from modelbench import chat_template

TEMPLATES = sorted((FIXTURES / "templates").glob("*.jinja"))
PROMPT = "You are Ada.\nAnswer in 'one' line,\t\\no \"slang\" {{ here }} {% if %} {# not a comment #}."


def _raise(message):
    raise TemplateError(message)


class Generation(Extension):
    """Hugging Face's `{% generation %}` block (it marks the assistant's tokens): renders its body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


def render(template, messages):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
    env.globals["raise_exception"] = _raise
    return env.from_string(template).render(messages=messages, add_generation_prompt=True, bos_token="<s>")


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_a_request_without_a_system_message_gets_the_default(path):
    template = chat_template.with_default_system(path.read_text(encoding="utf-8"), PROMPT)
    out = render(template, [{"role": "user", "content": "hi"}])
    assert PROMPT in out and out.index(PROMPT) < out.index("hi")


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.stem)
def test_a_request_with_its_own_system_message_keeps_it(path):
    template = chat_template.with_default_system(path.read_text(encoding="utf-8"), PROMPT)
    out = render(template, [{"role": "system", "content": "Be Bob."}, {"role": "user", "content": "hi"}])
    assert "Be Bob." in out and "Ada" not in out
    assert out == render(path.read_text(encoding="utf-8"),
                         [{"role": "system", "content": "Be Bob."}, {"role": "user", "content": "hi"}])
