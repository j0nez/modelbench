"""A three-ticket project fixture for tests of the multi-session harness: `write(root)` makes `<root>/calc/` in the
layout quality/project.py reads. The real fixtures (modelbench/quality/data/projects/) have their own tests."""

import json

NAME = "calc"
SPEC = "# calc\n\nA module `calc.py` of small arithmetic functions, one per ticket.\n"
TICKETS = [
    {"id": "T1", "title": "add", "description": "calc.add(a, b) returns the sum.",
     "steps": ["calc.add(1, 2) == 3"], "depends_on": [], "test": "test_t1_add.py"},
    {"id": "T2", "title": "sub", "description": "calc.sub(a, b) returns the difference.",
     "steps": ["calc.sub(5, 2) == 3"], "depends_on": ["T1"], "test": "test_t2_sub.py"},
    {"id": "T3", "title": "mul", "description": "calc.mul(a, b) returns the product.",
     "steps": ["calc.mul(2, 3) == 6"], "depends_on": ["T1"], "test": "test_t3_mul.py"},
]
SKELETON = {
    "calc.py": '"""Arithmetic."""\n',
    "tests/test_calc.py": "import calc\n\n\ndef test_module():\n    assert calc.__doc__\n",
}
ADD = "\n\ndef add(a, b):\n    return a + b\n"
SUB = "\n\ndef sub(a, b):\n    return a - b\n"
MUL = "\n\ndef mul(a, b):\n    return a * b\n"
REFERENCE = {**SKELETON, "calc.py": SKELETON["calc.py"] + ADD + SUB + MUL}
HIDDEN = {
    "helper.py": "def check(got, want):\n    assert got == want\n",
    "test_t1_add.py": "import calc\nfrom helper import check\n\n\ndef test_add():\n    check(calc.add(1, 2), 3)\n",
    "test_t2_sub.py": "import calc\nfrom helper import check\n\n\ndef test_sub():\n    check(calc.sub(5, 2), 3)\n",
    "test_t3_mul.py": "import calc\nfrom helper import check\n\n\ndef test_mul():\n    check(calc.mul(2, 3), 6)\n",
}


def write(root, tickets=TICKETS):
    """Write the fixture under `root`; its name."""
    folder = root / NAME
    for part, files in (("skeleton", SKELETON), ("reference", REFERENCE), ("hidden", HIDDEN)):
        for name, text in files.items():
            (folder / part / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / part / name).write_text(text, encoding="utf-8", newline="\n")
    (folder / "spec.md").write_text(SPEC, encoding="utf-8", newline="\n")
    (folder / "tickets.json").write_text(json.dumps(tickets, indent=2), encoding="utf-8")
    return NAME
