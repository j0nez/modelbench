"""What every benchmark request of a run carries from the run's config, on speed and quality runs alike: the
sampler, the thinking switch and the system prompt.

The sampler keys and ranges are the brain's (`brain/model_settings.py` KEYS), so a profile can mirror a brain profile,
plus the seed and the penalties the suites pin. A key not set is not sent: the server's own default holds.
"""

# key: (lowest, highest or None, whole numbers only)
SAMPLER = {
    "temperature": (0, 2, False),
    "top_k": (0, 1000, True),
    "top_p": (0, 1, False),
    "min_p": (0, 1, False),
    "presence_penalty": (-2, 2, False),
    "frequency_penalty": (-2, 2, False),
    "repeat_penalty": (0.5, 2, False),
    "dry_multiplier": (0, None, False),
    "seed": (0, None, True),
}
# greedy decoding, the same on every server: what the research pinned on every suite, and the default sampler shipped
GREEDY = {"temperature": 0.0, "top_p": 1.0, "seed": 1234, "repeat_penalty": 1.0, "dry_multiplier": 0.0,
          "frequency_penalty": 0.0, "presence_penalty": 0.0}
# llama.cpp's own request fields beside OpenAI's (an OpenAI client sends them in its extra body)
LLAMACPP_FIELDS = ("top_k", "min_p", "repeat_penalty", "dry_multiplier")
THINKING = ("on", "off")
# A sampler as a server's own start flags (ticket 04), so every client gets it. llama-server takes each key; bmoe-server
# only these four (it drops request sampler fields, F102). A kind not listed takes none: the request proxy forces them.
START_FLAGS = {
    "llamacpp": {"temperature": "--temp", "top_k": "--top-k", "top_p": "--top-p", "min_p": "--min-p",
                 "presence_penalty": "--presence-penalty", "frequency_penalty": "--frequency-penalty",
                 "repeat_penalty": "--repeat-penalty", "dry_multiplier": "--dry-multiplier", "seed": "--seed"},
    "bmoe-server": {"temperature": "--temp", "top_k": "--top-k", "top_p": "--top-p", "seed": "--seed"},
}


def sampler_flags(kind, sampler):
    """`sampler` as a `kind` server's start flags, in START_FLAGS order; ValueError for a key the server has no flag
    for, when it takes sampler flags at all."""
    known = START_FLAGS.get(kind)
    if known is None:
        return []
    if missing := [k for k in sampler if k not in known]:
        raise ValueError(f"{kind} takes no start flag for {missing[0]}; its sampler flags are {', '.join(known)}")
    return [arg for key, flag in known.items() if key in sampler for arg in (flag, str(sampler[key]))]


def check_sampler(sampler):
    """ValueError naming the first bad sampler setting: an unknown key, a value out of its range or not whole."""
    for key, value in sampler.items():
        if key not in SAMPLER:
            raise ValueError(f"sampler: unknown setting {key!r}; the settings are {', '.join(SAMPLER)}")
        low, high, whole = SAMPLER[key]
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if not number or (whole and not isinstance(value, int)) or value < low or (high is not None and value > high):
            kind = "a whole number" if whole else "a number"
            raise ValueError(f"{key}: {kind} from {low}" + (f" to {high}" if high is not None else " up"))


def thinking_fields(config):
    """The request fields that turn thinking off (llama.cpp's Jinja templates read `enable_thinking`), or none: `on`
    is the model's default."""
    return {"chat_template_kwargs": {"enable_thinking": False}} if config.get("thinking") == "off" else {}


def with_system(messages, prompt):
    """`messages` with the run's system prompt first: a message of its own, or ahead of the sample's own system
    message (a tool list, an agent's instructions), which it keeps."""
    if not prompt:
        return messages
    if messages and messages[0]["role"] == "system":
        return [{**messages[0], "content": f"{prompt}\n\n{messages[0]['content']}"}, *messages[1:]]
    return [{"role": "system", "content": prompt}, *messages]
