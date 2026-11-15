"""Colours from tokens: the theme (system, light or dark), the accent and the background tone become CSS custom
properties on :root, Quasar's brand colours and an ECharts theme, all from the same values (the prototype's).

"system" follows the browser: a script in the page writes the scheme it prefers to a cookie and reloads when it
differs, so the server builds the page, and its charts, in that scheme. Without the cookie the page is dark."""

import weakref

from nicegui import ui

from .. import app

THEMES = ("system", "light", "dark")
# accent -> (light, dark): the dark scheme takes the lighter shade
ACCENTS = {"teal": ("#0d9488", "#2dd4bf"), "indigo": ("#4f46e5", "#818cf8"), "sky": ("#0284c7", "#38bdf8"),
           "forest": ("#15803d", "#4ade80"), "amber": ("#b45309", "#fbbf24"), "ember": ("#e2571a", "#fb923c"),
           "rose": ("#e11d48", "#fb7185"), "violet": ("#7c3aed", "#a78bfa")}
TONE_KEYS = ("bg", "surface", "surface-2", "sunken", "field", "border", "border-strong", "text", "text-2", "text-3",
             "side")
TONES = {
    "slate": {"light": ("#f6f7f9", "#ffffff", "#f9fafb", "#eef0f3", "#ffffff", "#e1e4e8", "#cfd4da", "#1b2129",
                        "#56606b", "#8a939d", "#f1f3f5"),
              "dark": ("#0d1117", "#11161d", "#141a22", "#0a0e13", "#0d1218", "#20272f", "#2e3640", "#e6edf3",
                       "#9ba6b2", "#646f7c", "#0a0e13")},
    "neutral": {"light": ("#ffffff", "#ffffff", "#fafafa", "#f4f4f5", "#ffffff", "#e8e8eb", "#d6d6db", "#18181b",
                          "#55555e", "#8b8b94", "#f8f8f9"),
                "dark": ("#121214", "#17171a", "#1b1b1f", "#0f0f11", "#141417", "#26262b", "#34343a", "#ececf0",
                         "#a3a3ad", "#6f6f79", "#0f0f11")},
    "warm": {"light": ("#f4f3ef", "#ffffff", "#faf9f6", "#f1efe9", "#ffffff", "#e7e3da", "#d8d2c5", "#1f1d1a",
                       "#5f5a51", "#948d80", "#fbfaf7"),
             "dark": ("#151412", "#1e1c19", "#22201c", "#191815", "#191815", "#2e2b26", "#3d3932", "#f1eee8",
                      "#b0a99c", "#7d766a", "#191815")},
    "midnight": {"light": ("#f3f5fb", "#ffffff", "#f8f9fd", "#e9edf7", "#ffffff", "#dde2ef", "#c9d0e2", "#141a2e",
                           "#4f5875", "#8790aa", "#eef1f9"),
                 "dark": ("#0a0e1f", "#10152a", "#141a31", "#080b19", "#0c1124", "#1e2541", "#2b3355", "#e4e8f6",
                          "#9aa3c2", "#5f6889", "#080b19")},
    "black": {"light": ("#ffffff", "#ffffff", "#fafafa", "#f2f2f2", "#ffffff", "#e6e6e6", "#d4d4d4", "#000000",
                        "#4d4d4d", "#8a8a8a", "#fafafa"),
              "dark": ("#000000", "#0a0a0a", "#101010", "#000000", "#0a0a0a", "#1f1f1f", "#2c2c2c", "#f5f5f5",
                       "#a3a3a3", "#6b6b6b", "#000000")},
}
# good / warn / bad, the chart series 1-5 (the dataviz reference palette) and the rail, per scheme
FIXED = {
    "light": {"good": "#16803c", "warn": "#b25e09", "bad": "#c93c37", "s1": "#2a78d6", "s2": "#eb6834",
              "s3": "#1baf7a", "s4": "#eda100", "s5": "#e87ba4", "rail": "#1b2129"},
    "dark": {"good": "#3fb950", "warn": "#e3a33b", "bad": "#f0706a", "s1": "#3987e5", "s2": "#d95926",
             "s3": "#199e70", "s4": "#c98500", "s5": "#d55181", "rail": "#080b0f"},
}
DEFAULTS = {"theme": "dark", "accent": "teal", "tone": "slate"}
COOKIE = "mb_scheme"

# for theme "system": keep the cookie on the browser's scheme; reload once when it differs (not again if cookies
# don't stick), and whenever the system switches
SYSTEM_SCRIPT = f"""<script>(() => {{
  const query = matchMedia('(prefers-color-scheme: dark)'), want = () => query.matches ? 'dark' : 'light';
  const keep = v => document.cookie = '{COOKIE}=' + v + '; path=/; max-age=31536000; SameSite=Lax';
  const have = (document.cookie.match(/(?:^|; ){COOKIE}=(\\w+)/) || [])[1];
  if (have !== want() && !sessionStorage.getItem('{COOKIE}')) {{
    sessionStorage.setItem('{COOKIE}', '1'); keep(want()); location.reload();
  }}
  query.addEventListener('change', () => {{ keep(want()); location.reload(); }});
}})();</script>"""


CHOICES = {"theme": THEMES, "accent": ACCENTS, "tone": TONES}
_PAGES = weakref.WeakKeyDictionary()  # client -> its page's tokens, set by apply()


def _valid(key, value):
    """Whether `value` is one of the colour setting `key`'s choices (an accent may also be a #rrggbb colour)."""
    return value in CHOICES[key] or (key == "accent" and _is_hex(value))


def look():
    """The owner's theme, accent and tone (the settings table), an unknown value read as the default."""
    with app.store() as s:
        chosen = {key: s.setting(key, default) for key, default in DEFAULTS.items()}
    return {key: value if _valid(key, value) else DEFAULTS[key] for key, value in chosen.items()}


def save(**values):
    """Store theme, accent or tone (an accent is a name of ACCENTS or a #rrggbb colour)."""
    for key, value in values.items():
        if key not in DEFAULTS:
            raise ValueError(f"{key}: not a colour setting")
        if not _valid(key, value):
            raise ValueError(f"{key}: one of {', '.join(CHOICES[key])}" + (" or #rrggbb" if key == "accent" else ""))
    with app.store() as s:
        for key, value in values.items():
            s.set_setting(key, value)


def _is_hex(value):
    return isinstance(value, str) and len(value) == 7 and value[0] == "#" and all(
        c in "0123456789abcdefABCDEF" for c in value[1:])


def scheme(chosen=None):
    """'light' or 'dark' for this page: the theme, or for 'system' what the browser said (its cookie)."""
    chosen = chosen or look()
    if chosen["theme"] != "system":
        return chosen["theme"]
    request = ui.context.client.request
    said = request.cookies.get(COOKIE) if request is not None else None
    return said if said in ("light", "dark") else "dark"


def tokens(chosen=None, mode=None):
    """Every colour token's value for this page: the tone's greys, the accent and its ink, status, series, rail."""
    chosen = chosen or look()
    mode = mode or scheme(chosen)
    out = dict(zip(TONE_KEYS, TONES[chosen["tone"]][mode], strict=True))
    accent = chosen["accent"]
    out["accent"] = ACCENTS[accent][mode == "dark"] if accent in ACCENTS else accent
    out["accent-fg"] = "#06201c" if _luminance(out["accent"]) > 0.4 else "#ffffff"
    out.update(FIXED[mode])
    return out


def _luminance(hex_colour):
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def current():
    """This page's tokens: the ones apply() set, or read now for a page built without the shell."""
    client = ui.context.client
    if client not in _PAGES:
        _PAGES[client] = tokens()
    return _PAGES[client]


def series(t):
    """The chart series colours, slot 1 first."""
    return [t[f"s{i}"] for i in range(1, 6)]


def chart_theme(t):
    """ECharts' theme from the tokens: ink and grid lines on the page's background, the series colours in order."""
    axis = {"axisLine": {"lineStyle": {"color": t["border-strong"]}},
            "axisTick": {"lineStyle": {"color": t["border-strong"]}}, "axisLabel": {"color": t["text-2"]},
            "splitLine": {"lineStyle": {"color": t["border"]}}, "nameTextStyle": {"color": t["text-2"]}}
    return {"color": series(t), "backgroundColor": "transparent", "textStyle": {"color": t["text-2"]},
            "title": {"textStyle": {"color": t["text"]}},
            "legend": {"textStyle": {"color": t["text-2"]}, "pageTextStyle": {"color": t["text-2"]}},
            "tooltip": {"backgroundColor": t["surface"], "borderColor": t["border"], "textStyle": {"color": t["text"]}},
            "toolbox": {"iconStyle": {"borderColor": t["text-2"]}},
            **{f"{kind}Axis": axis for kind in ("value", "category", "time", "log")}}


def apply():
    """Put this page in the owner's colours: the tokens on :root, Quasar's dark mode and brand colours. Returns the
    scheme ('light' or 'dark')."""
    chosen = look()
    mode = scheme(chosen)
    t = _PAGES[ui.context.client] = tokens(chosen, mode)
    ui.dark_mode(mode == "dark")
    ui.colors(primary=t["accent"], secondary=t["text-2"], accent=t["accent"], dark=t["surface"],
              dark_page=t["bg"], positive=t["good"], negative=t["bad"], warning=t["warn"], info=t["s1"])
    ui.add_css(":root{" + ";".join(f"--{name}:{value}" for name, value in t.items()) + "}")
    if chosen["theme"] == "system":
        ui.add_head_html(SYSTEM_SCRIPT)
    return mode
