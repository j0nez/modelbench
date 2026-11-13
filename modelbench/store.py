"""The SQLite database: models, servers, settings, runs and their log lines.

One connection per thread: the log writer opens its own (WAL mode lets it write while another connection reads).
JSON columns (flags, command, provenance, summary, fields) come back as Python objects.
"""

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path

MIGRATIONS = [
    """
    CREATE TABLE models (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        path TEXT NOT NULL,
        size_bytes INTEGER,
        mtime REAL,
        sha256 TEXT,                -- valid only while size_bytes and mtime match the file
        quant TEXT,                 -- from the file name until the GGUF header is read
        ctx INTEGER,                -- the context a run uses unless it says otherwise
        notes TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL
    );
    CREATE TABLE servers (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('llamacpp', 'bmoe-server', 'bmoe-cli')),
        exe TEXT NOT NULL,
        host TEXT NOT NULL DEFAULT '127.0.0.1',
        port INTEGER,               -- NULL for a CLI runner
        flags TEXT NOT NULL DEFAULT '[]',   -- JSON list, added to every start
        notes TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL         -- JSON
    );
    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL,         -- check | cli | import
        status TEXT NOT NULL,       -- running | done | failed | interrupted
        model_id INTEGER REFERENCES models(id),
        server_id INTEGER REFERENCES servers(id),
        family TEXT,                -- the log dialect its lines are parsed with
        command TEXT,               -- JSON argv, exactly as started
        ctx INTEGER,
        started_at REAL NOT NULL,   -- unix seconds
        ready_s REAL,               -- load time: start to ready
        ended_at REAL,
        exit_code INTEGER,
        backend TEXT,               -- CUDA | Vulkan | CPU | mixed | NULL when undetermined
        backend_evidence TEXT NOT NULL DEFAULT '[]',
        flags TEXT NOT NULL DEFAULT '[]',
        provenance TEXT NOT NULL DEFAULT '{}',
        summary TEXT NOT NULL DEFAULT '{}',
        error TEXT
    );
    CREATE TABLE log_lines (
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        t REAL NOT NULL,            -- unix seconds when the line was read
        t_rel REAL NOT NULL,        -- seconds since the run started
        source TEXT NOT NULL,       -- the process: llama-server, bmoe-cli, ..., or modelbench for its own events
        stream TEXT NOT NULL,       -- stdout | stderr | app
        text TEXT NOT NULL,         -- the raw line without its line ending
        kind TEXT,                  -- parsed kind, NULL when no rule knows the line
        fields TEXT,                -- parsed fields, JSON
        PRIMARY KEY (run_id, seq)
    );
    CREATE INDEX log_lines_kind ON log_lines (run_id, kind);
    """,
]

JSON_COLUMNS = {"flags", "command", "provenance", "summary", "fields", "backend_evidence"}

_QUANT = re.compile(r"(?:^|[-_.])(I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4)(?=[-_.]|$)", re.IGNORECASE)


def quant_of(file_name):
    """The quantisation named in a GGUF file name (Q4_K_M, IQ3_XXS, MXFP4, F16), or None."""
    found = _QUANT.findall(Path(file_name).stem)
    return found[-1].upper() if found else None


def _row(row):
    if row is None:
        return None
    out = dict(row)
    for key in JSON_COLUMNS & out.keys():
        if out[key] is not None:
            out[key] = json.loads(out[key])
    return out


def _file_facts(path):
    try:
        stat = Path(path).stat()
        return stat.st_size, stat.st_mtime
    except OSError:
        return None, None


class Store:
    MIGRATIONS = MIGRATIONS

    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = Path(path)
        self.db = sqlite3.connect(path, timeout=10, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.db.close()

    def _migrate(self):
        version = self.db.execute("PRAGMA user_version").fetchone()[0]
        for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
            self.db.executescript(f"BEGIN; {script}; PRAGMA user_version = {number}; COMMIT;")

    # models

    def add_model(self, name, path, ctx=None, notes=""):
        size, mtime = _file_facts(path)
        self.db.execute("INSERT INTO models (name, path, size_bytes, mtime, quant, ctx, notes, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (name, str(path), size, mtime, quant_of(path), ctx, notes, time.time()))
        return self.model(name)

    def model(self, name):
        return _row(self.db.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone())

    def model_by_id(self, model_id):
        return _row(self.db.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone())

    def models(self):
        return [_row(r) for r in self.db.execute("SELECT * FROM models ORDER BY name")]

    def import_brain_models(self, models_json):
        """Add the brain's model profiles (scripts/models.json: name, file, ctx) not yet here; their names."""
        profiles = json.loads(Path(models_json).read_text(encoding="utf-8"))["profiles"]
        added = []
        for p in profiles:
            if self.model(p["name"]) is None:
                self.add_model(p["name"], p["file"], ctx=int(p["ctx"]), notes="from the brain's models.json")
                added.append(p["name"])
        return added

    def hash_model(self, name, chunk=8 << 20):
        """SHA-256 of the model's file, stored with the size and mtime it belongs to."""
        model = self.model(name)
        digest = hashlib.sha256()
        with open(model["path"], "rb") as f:
            while block := f.read(chunk):
                digest.update(block)
        size, mtime = _file_facts(model["path"])
        self.db.execute("UPDATE models SET sha256 = ?, size_bytes = ?, mtime = ? WHERE id = ?",
                        (digest.hexdigest(), size, mtime, model["id"]))
        return digest.hexdigest()

    def model_provenance(self, model):
        """The model file as it is now: path, size, mtime, and its hash when the stored one still matches."""
        size, mtime = _file_facts(model["path"])
        same = size == model["size_bytes"] and mtime == model["mtime"]
        return {"name": model["name"], "path": model["path"], "size_bytes": size, "mtime": mtime,
                "quant": model["quant"], "sha256": model["sha256"] if same else None}

    # servers and settings

    def add_server(self, name, kind, exe, port=None, host="127.0.0.1", flags=(), notes=""):
        self.db.execute("INSERT INTO servers (name, kind, exe, host, port, flags, notes) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (name, kind, str(exe), host, port, json.dumps(list(flags)), notes))
        return self.server(name)

    def server(self, name):
        return _row(self.db.execute("SELECT * FROM servers WHERE name = ?", (name,)).fetchone())

    def servers(self):
        return [_row(r) for r in self.db.execute("SELECT * FROM servers ORDER BY name")]

    def setting(self, key, default=None):
        row = self.db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def set_setting(self, key, value):
        self.db.execute("INSERT INTO settings (key, value) VALUES (?, ?) "
                        "ON CONFLICT (key) DO UPDATE SET value = excluded.value", (key, json.dumps(value)))

    def import_defaults(self, defaults):
        """Add the servers and settings of `defaults` that aren't here yet; (servers added, settings added)."""
        servers = settings = 0
        for name, s in defaults["servers"].items():
            if self.server(name) is None:
                self.add_server(name, s["kind"], s["exe"], port=s.get("port"), host=s.get("host", "127.0.0.1"),
                                flags=s.get("flags", []), notes=s.get("notes", ""))
                servers += 1
        for key, value in defaults["settings"].items():
            if self.db.execute("SELECT 1 FROM settings WHERE key = ?", (key,)).fetchone() is None:
                self.set_setting(key, value)
                settings += 1
        return servers, settings

    # runs and their logs

    def new_run(self, kind, family=None, model_id=None, server_id=None, command=None, ctx=None, started_at=None):
        cursor = self.db.execute(
            "INSERT INTO runs (kind, status, model_id, server_id, family, command, ctx, started_at) "
            "VALUES (?, 'running', ?, ?, ?, ?, ?, ?)",
            (kind, model_id, server_id, family, json.dumps(command) if command is not None else None, ctx,
             started_at or time.time()))
        return cursor.lastrowid

    def update_run(self, run_id, **values):
        if not values:
            return
        values = {k: json.dumps(v) if k in JSON_COLUMNS else v for k, v in values.items()}
        columns = ", ".join(f"{k} = ?" for k in values)
        self.db.execute(f"UPDATE runs SET {columns} WHERE id = ?", (*values.values(), run_id))

    def finish_run(self, run_id, status, **values):
        self.update_run(run_id, status=status, ended_at=time.time(), **values)

    def run(self, run_id):
        return _row(self.db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone())

    def runs(self, limit=50):
        return [_row(r) for r in self.db.execute(
            "SELECT runs.*, models.name AS model, servers.name AS server FROM runs "
            "LEFT JOIN models ON models.id = runs.model_id LEFT JOIN servers ON servers.id = runs.server_id "
            "ORDER BY runs.id DESC LIMIT ?", (limit,))]

    def delete_run(self, run_id):
        """Remove a run and its log lines (a start that was refused before anything ran)."""
        self.db.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def mark_interrupted(self):
        """Runs left `running` by an app that stopped are `interrupted`; their ids."""
        ids = [r[0] for r in self.db.execute("SELECT id FROM runs WHERE status = 'running'")]
        for run_id in ids:
            self.finish_run(run_id, "interrupted", error="the app stopped while this run was running")
        return ids

    def add_lines(self, run_id, lines):
        """Store (seq, t, t_rel, source, stream, text, kind, fields) rows in one transaction."""
        rows = [(run_id, seq, t, t_rel, source, stream, text, kind, None if fields is None else json.dumps(fields))
                for seq, t, t_rel, source, stream, text, kind, fields in lines]
        with self.db:
            self.db.execute("BEGIN")
            self.db.executemany("INSERT INTO log_lines (run_id, seq, t, t_rel, source, stream, text, kind, fields) "
                                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def set_parsed(self, run_id, parsed):
        """Replace the parsed kind and fields of lines: (seq, kind, fields) rows."""
        with self.db:
            self.db.execute("BEGIN")
            self.db.executemany("UPDATE log_lines SET kind = ?, fields = ? WHERE run_id = ? AND seq = ?",
                                [(kind, None if fields is None else json.dumps(fields), run_id, seq)
                                 for seq, kind, fields in parsed])

    def lines(self, run_id, grep=None, kind=None, after=None, limit=None):
        """A run's log lines in order; `grep` matches text case-insensitively, `after` is a seq (for a live tail)."""
        sql, args = "SELECT * FROM log_lines WHERE run_id = ?", [run_id]
        if grep:
            sql, args = sql + " AND text LIKE ? ESCAPE '\\'", args + [
                "%" + grep.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"]
        if kind:
            sql, args = sql + " AND kind = ?", args + [kind]
        if after is not None:
            sql, args = sql + " AND seq > ?", args + [after]
        sql += " ORDER BY seq"
        if limit:
            sql, args = sql + " LIMIT ?", args + [limit]
        return [_row(r) for r in self.db.execute(sql, args)]
