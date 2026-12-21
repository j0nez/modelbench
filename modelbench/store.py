"""The SQLite database: models, servers, settings, suites, runs, and per run its log lines, samples, telemetry and
HWiNFO rows, and its quality predictions with their scores.

One connection per thread: the log writer opens its own (WAL mode lets it write while another connection reads).
JSON columns (flags, command, provenance, summary, fields, config, result, ...) come back as Python objects.
"""

import hashlib
import json
import re
import sqlite3
import statistics
import time
from pathlib import Path

from . import machine, request


def _renamed_suites(db):
    """Ticket 10: the tool-use suite was called `quality`; it and its runs take the new name. The instructions and
    recall suites get `thinking` off unless they already say."""
    if db.execute("SELECT 1 FROM suites WHERE name = 'tool-use'").fetchone() is None:
        db.execute("UPDATE suites SET name = 'tool-use' WHERE name = 'quality'")
        db.execute("UPDATE runs SET suite = 'tool-use' WHERE suite = 'quality'")
    for name, config in db.execute("SELECT name, config FROM suites WHERE name IN ('instructions', 'recall')"
                                   ).fetchall():
        config = json.loads(config)
        if "thinking" not in config:
            db.execute("UPDATE suites SET config = ? WHERE name = ?", (json.dumps({**config, "thinking": "off"}), name))


def _machine_before_ticket_11(db):
    """Ticket 11: runs from before the machine was recorded get the config they were measured on, marked inferred.
    Imported logs may come from anywhere and stay without one."""
    for run_id, prov in db.execute("SELECT id, provenance FROM runs WHERE kind != 'import'").fetchall():
        prov = json.loads(prov)
        if "machine" not in prov:
            db.execute("UPDATE runs SET provenance = ? WHERE id = ?",
                       (json.dumps({**prov, "machine": machine.BEFORE_TICKET_11}), run_id))


def _sampler_source(db):
    """UI redesign ticket 10: a suite run says where its sampler came from (`sampler_source`, worker.run_sampler) in
    place of `profile_sampler`. Before, the suite's pin was the sampler unless the profile changed it; a run with none
    sent none (`server`: the server's own defaults)."""
    for run_id, config in db.execute("SELECT id, config FROM runs WHERE kind = 'suite'").fetchall():
        config = json.loads(config)
        if "sampler_source" not in config:
            changed = config.pop("profile_sampler", False)
            config["sampler_source"] = "profile" if changed else "suite" if config.get("sampler") else "server"
            db.execute("UPDATE runs SET config = ? WHERE id = ?", (json.dumps(config), run_id))


NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")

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
    """
    -- runs.kind gains `suite`; runs.status gains queued | cancelled | aborted-memory
    ALTER TABLE runs ADD COLUMN suite TEXT;
    ALTER TABLE runs ADD COLUMN config TEXT NOT NULL DEFAULT '{}';      -- the suite's config with the run's overrides
    ALTER TABLE runs ADD COLUMN queued_at REAL;
    ALTER TABLE runs ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE runs ADD COLUMN baseline TEXT NOT NULL DEFAULT '{}';    -- telemetry with the server stopped (median)
    ALTER TABLE runs ADD COLUMN result TEXT NOT NULL DEFAULT '{}';      -- percentiles, timing check, memory, spill
    CREATE TABLE suites (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('speed')),
        config TEXT NOT NULL DEFAULT '{}',
        notes TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE samples (           -- one per request
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        rung INTEGER,                -- the prompt size asked for, in tokens
        rep INTEGER,                 -- repetition; the warmup is -1
        warmup INTEGER NOT NULL DEFAULT 0,   -- left out of every statistic
        t REAL NOT NULL,             -- unix seconds when the request was sent
        prompt_tokens INTEGER,
        output_tokens INTEGER,
        cache_n INTEGER,             -- prompt tokens the server took from its cache; a measured prefill needs 0
        ttft_ms REAL,                -- to the first output token (a role-only chunk doesn't count)
        ttst_ms REAL,                -- to the second
        e2e_ms REAL,
        prefill_tps REAL,            -- prompt tokens / TTFT
        decode_tps REAL,             -- (output tokens - 1) / (last token - first token)
        itl_p50_ms REAL, itl_p90_ms REAL, itl_p95_ms REAL, itl_p99_ms REAL,
        itl_ms TEXT,                 -- JSON list: every gap between two token chunks
        reasoning_tokens INTEGER,
        reasoning_text TEXT,
        answer_text TEXT,
        finish_reason TEXT,
        server_timings TEXT,         -- JSON: the server's own numbers for this request
        nonconforming INTEGER NOT NULL DEFAULT 0,  -- a warm prompt cache served part of the prefill
        error TEXT,                  -- a failed request, or an empty answer with finish_reason stop
        PRIMARY KEY (run_id, seq)
    );
    CREATE TABLE telemetry (         -- one row per sampler tick
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        t REAL NOT NULL,
        t_rel REAL NOT NULL,
        phase TEXT NOT NULL,         -- baseline | loading | steady | stopping
        ram_pct REAL, ram_used_mib REAL,
        commit_mib REAL, commit_limit_mib REAL, commit_pct REAL,
        proc_count INTEGER,          -- the server and its children
        proc_ws_mib REAL,            -- working set (an mmap'd GGUF lands here)
        proc_private_mib REAL,       -- private bytes (--no-mmap lands here)
        proc_page_faults INTEGER,
        gpu_used_mib REAL, gpu_total_mib REAL,          -- NVML: the whole card
        gpu_util_pct REAL, gpu_mem_util_pct REAL, gpu_power_w REAL, gpu_clock_mhz REAL, gpu_mem_clock_mhz REAL,
        gpu_temp_c REAL, gpu_throttle INTEGER,
        adapter_dedicated_mib REAL, adapter_shared_mib REAL,  -- PDH GPU Adapter Memory
        proc_dedicated_mib REAL, proc_shared_mib REAL, proc_nonlocal_mib REAL, proc_committed_mib REAL,  -- PDH per pid
        proc_gpu_util_pct REAL,
        PRIMARY KEY (run_id, seq)
    );
    CREATE TABLE hwinfo (            -- the rows of an HWiNFO CSV that cover a run's minutes
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        t REAL NOT NULL,
        source TEXT NOT NULL,        -- the CSV file
        "values" TEXT NOT NULL,      -- JSON: column name -> value
        PRIMARY KEY (run_id, seq)
    );
    """,
    # 3: a development build of migration 2 named samples.server_timings `server`, which clashes with the `server`
    # name runs() joins in; that build reached the owner's database
    lambda db: [db.execute("ALTER TABLE samples RENAME COLUMN server TO server_timings")
                for row in db.execute("PRAGMA table_info(samples)").fetchall() if row[1] == "server"],
    """
    -- the queue's order: a queued run's place, its id until the owner moves it
    ALTER TABLE runs ADD COLUMN queue_pos REAL;
    """,
    """
    -- suites.kind gains `quality` (ticket 05): SQLite changes a CHECK only by rebuilding the table
    CREATE TABLE suites_new (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('speed', 'quality')),
        config TEXT NOT NULL DEFAULT '{}',
        notes TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO suites_new (id, name, kind, config, notes) SELECT id, name, kind, config, notes FROM suites;
    DROP TABLE suites;
    ALTER TABLE suites_new RENAME TO suites;
    CREATE TABLE predictions (       -- what the model did on one quality sample; scored apart (cache, then rescore)
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        test TEXT NOT NULL,          -- dataset.category[.variant]: bfcl.simple.text, agentdojo.banking, ...
        sample_id TEXT NOT NULL,
        epoch INTEGER NOT NULL DEFAULT 1,
        target TEXT NOT NULL,        -- JSON: what the sample asked, all a scorer needs
        prediction TEXT NOT NULL,    -- JSON: calls or steps, answer, reasoning, finish reason, termination, error
        input_tokens INTEGER,
        output_tokens INTEGER,
        time_s REAL,
        error TEXT,                  -- the sample failed in inspect (a stop, a bug)
        PRIMARY KEY (run_id, seq)
    );
    CREATE TABLE scores (
        run_id INTEGER NOT NULL,
        seq INTEGER NOT NULL,
        value REAL NOT NULL,         -- 0..1
        passed INTEGER NOT NULL,
        explanation TEXT,
        metrics TEXT,                -- JSON: loop report, text metrics, termination
        scorer TEXT NOT NULL,        -- the scorer's version
        PRIMARY KEY (run_id, seq),
        FOREIGN KEY (run_id, seq) REFERENCES predictions (run_id, seq) ON DELETE CASCADE
    );
    CREATE INDEX predictions_test ON predictions (run_id, test);
    """,
    """
    -- where a running run is (phase, requests or samples done of total, what it is on), for the progress bar
    ALTER TABLE runs ADD COLUMN progress TEXT NOT NULL DEFAULT '{}';
    -- the CPU beside the GPU: load from psutil; temperature, package power and clock from HWiNFO's live CSV log
    ALTER TABLE telemetry ADD COLUMN cpu_pct REAL;
    ALTER TABLE telemetry ADD COLUMN cpu_temp_c REAL;
    ALTER TABLE telemetry ADD COLUMN cpu_power_w REAL;
    ALTER TABLE telemetry ADD COLUMN cpu_clock_mhz REAL;
    """,
    _renamed_suites,
    """
    -- servers.kind gains the servers of ticket 07 (a CHECK changes only by rebuilding the table; runs refer to its ids,
    -- which stay)
    CREATE TABLE servers_new (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('llamacpp', 'bmoe-server', 'bmoe-cli', 'ollama', 'lmstudio', 'lemonade',
                                           'llama-bench')),
        exe TEXT NOT NULL,          -- for Ollama its ollama.exe, for LM Studio its lms CLI (the app uses, never starts)
        host TEXT NOT NULL DEFAULT '127.0.0.1',
        port INTEGER,               -- NULL for a CLI runner
        flags TEXT NOT NULL DEFAULT '[]',   -- JSON list, added to every start
        notes TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO servers_new (id, name, kind, exe, host, port, flags, notes)
        SELECT id, name, kind, exe, host, port, flags, notes FROM servers;
    DROP TABLE servers;
    ALTER TABLE servers_new RENAME TO servers;
    -- what a server that serves many models calls this one, by server kind: {"ollama": "brain-9b:latest", ...}; a
    -- kind not listed uses the model's own name
    ALTER TABLE models ADD COLUMN served_as TEXT NOT NULL DEFAULT '{}';
    CREATE TABLE bench_rows (        -- llama-bench's in-process numbers: the reference row per model x quant x offload
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        model_id INTEGER REFERENCES models(id),
        quant TEXT,
        ngl INTEGER,                 -- -ngl: layers on the GPU
        fa INTEGER,                  -- -fa: flash attention, 1 on, 0 off, -1 auto
        ub INTEGER,                  -- -ub: the micro-batch
        n_prompt INTEGER,            -- a prefill test (pp) when > 0 and n_gen is 0
        n_gen INTEGER,               -- a decode test (tg)
        avg_ts REAL,                 -- tokens per second, mean over the repetitions
        stddev_ts REAL,
        raw TEXT NOT NULL,           -- JSON: the row as llama-bench wrote it
        PRIMARY KEY (run_id, seq)
    );
    """,
    _machine_before_ticket_11,
    """
    -- ticket 13: saved run configurations; a run queued from one copies its values into its config and keeps its name
    CREATE TABLE profiles (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        server_id INTEGER NOT NULL REFERENCES servers(id),
        model_id INTEGER NOT NULL REFERENCES models(id),
        ctx INTEGER,                 -- NULL: the model's
        start TEXT NOT NULL DEFAULT '{}',    -- JSON: server-start settings (profiles.START), flags at a start
        flags TEXT NOT NULL DEFAULT '[]',    -- JSON list: extra flags, typed by hand
        sampler TEXT NOT NULL DEFAULT '{}',  -- JSON: the keys set override the suite's sampler
        thinking TEXT NOT NULL DEFAULT '',   -- '' the suite's, on, off
        system_prompt TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT ''
    );
    """,
    """
    -- ticket 16: one setting of a base profile over several values; each run of it has config.sweep (this id) and
    -- config.sweep_value
    CREATE TABLE sweeps (
        id INTEGER PRIMARY KEY,
        created_at REAL NOT NULL,
        profile TEXT NOT NULL,       -- the base profile's name when the sweep was queued
        base TEXT NOT NULL,          -- JSON: the base profile's values then (a later edit doesn't change the sweep)
        setting TEXT NOT NULL,       -- sweeps.settings(): ctx, a start setting, kv_cache or a sampler key
        "values" TEXT NOT NULL,      -- JSON list, in the order queued
        suites TEXT NOT NULL         -- JSON list
    );
    """,
    """
    -- UI redesign ticket 02: the dark_mode switch becomes the theme (system, light or dark), carried over
    INSERT INTO settings (key, value) SELECT 'theme', CASE WHEN value = 'true' THEN '"dark"' ELSE '"light"' END
        FROM settings WHERE key = 'dark_mode' AND NOT EXISTS (SELECT 1 FROM settings WHERE key = 'theme');
    DELETE FROM settings WHERE key = 'dark_mode';
    """,
    """
    -- UI redesign ticket 09: the Chat page's conversations, kept per model
    CREATE TABLE chats (
        id INTEGER PRIMARY KEY,
        model_id INTEGER NOT NULL REFERENCES models(id),
        title TEXT NOT NULL,
        messages TEXT NOT NULL DEFAULT '[]',  -- JSON: [{role, content, reasoning?, meta?}], a system message first
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    );
    """,
    """
    -- agentic ticket 03: suites.kind gains `sessions` (a CHECK changes only by rebuilding the table)
    CREATE TABLE suites_new (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('speed', 'quality', 'sessions')),
        config TEXT NOT NULL DEFAULT '{}',
        notes TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO suites_new (id, name, kind, config, notes) SELECT id, name, kind, config, notes FROM suites;
    DROP TABLE suites;
    ALTER TABLE suites_new RENAME TO suites;
    CREATE TABLE sessions (          -- one session of a multi-session run: what the agent did, and what the hidden
        run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,  -- tests say of the workspace it left
        seq INTEGER NOT NULL,        -- the session's number, from 1
        started_at REAL NOT NULL,
        time_s REAL,
        end_reason TEXT NOT NULL,    -- ended | no-call | max-steps | context-full | cut-reply | timeout | looping |
                                     -- memory | cancelled | error
        turns INTEGER NOT NULL,      -- model replies
        steps INTEGER NOT NULL,      -- tool calls
        input_tokens INTEGER,        -- prompt tokens, summed over the session's requests
        output_tokens INTEGER,
        rediscovery_steps INTEGER,   -- tool calls before the first change to a project file; NULL: it changed none
        rediscovery_tokens INTEGER,  -- the prompt tokens of the request whose reply made that change
        commits INTEGER NOT NULL,
        test_runs INTEGER NOT NULL,
        files_changed TEXT NOT NULL, -- JSON list: against the session before
        claimed TEXT NOT NULL,       -- JSON list: ticket ids marked `passes` when it ended (after the guard)
        flags TEXT NOT NULL,         -- JSON list: tampered, violation, uncommitted, progress-rewritten
        loop TEXT NOT NULL,          -- JSON: the loop detector's report
        transcript TEXT NOT NULL,    -- JSON: {calls: [{turn, name, arguments, result, error}], answer, reasoning,
                                     -- finish_reason, error, tampered: [what the guard put back]}
        diff TEXT NOT NULL,          -- the workspace against the session before, unified
        bundle TEXT NOT NULL,        -- the session's git bundle: a file name in the run's folder
        -- what `rescore` writes again from the bundle, with no model:
        verified TEXT NOT NULL,      -- JSON list: ticket ids whose hidden tests pass
        regressions TEXT NOT NULL,   -- JSON list: verified after the session before, failing now
        checks TEXT NOT NULL,        -- JSON: {ticket id: {passed, output, seconds}}, each hidden test file's run
        PRIMARY KEY (run_id, seq)
    );
    """,
    """
    -- agentic ticket 04: what the workflow's harness did in a session (JSON: guard, handoff, lesson, fault, clearing)
    ALTER TABLE sessions ADD COLUMN harness TEXT NOT NULL DEFAULT '{}';
    """,
    """
    -- UI redesign ticket 10: the built-in suites are defaults.toml's, fixed and taken from it at every start
    -- (import_defaults); the owner's own start from a template (the built-in they come from; NULL: started empty)
    ALTER TABLE suites ADD COLUMN builtin INTEGER NOT NULL DEFAULT 0;
    ALTER TABLE suites ADD COLUMN template TEXT;
    -- what the suite measures, a short label ('': its template's)
    ALTER TABLE suites ADD COLUMN measures TEXT NOT NULL DEFAULT '';
    """,
    _sampler_source,
    """
    -- the idle reading (telemetry with the server stopped, median) was `baseline`; the word now means the fixed set
    -- of runs per model. telemetry.phase: idle | loading | steady | stopping (was baseline | ...); a running run's
    -- progress phase follows, so its progress bar reads idle too
    ALTER TABLE runs RENAME COLUMN baseline TO idle_reading;
    UPDATE telemetry SET phase = 'idle' WHERE phase = 'baseline';
    UPDATE runs SET progress = json_set(progress, '$.phase', 'idle')
        WHERE json_extract(progress, '$.phase') = 'baseline';
    """,
    """
    -- benchmarking ticket 03: a question answered by runs, its arms (a profile plus changes), suites and repeats; a
    -- run belongs to at most one experiment and arm, and keeps its repeat and seed in config.repeat / config.seed
    CREATE TABLE experiments (
        id INTEGER PRIMARY KEY,
        question TEXT NOT NULL,
        origin TEXT NOT NULL DEFAULT 'own',  -- own, or the backlog row it answers (B117)
        created_at REAL NOT NULL,
        notes TEXT NOT NULL DEFAULT '',
        suites TEXT NOT NULL,        -- JSON list, in the order queued
        repeats TEXT NOT NULL,       -- JSON: {suite: repeats per arm}
        seed INTEGER NOT NULL        -- the base seed: repeat k of every arm and suite runs with seed + k - 1
    );
    CREATE TABLE arms (
        id INTEGER PRIMARY KEY,
        experiment_id INTEGER NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,        -- its place in the experiment, from 1: the order its runs queue in
        label TEXT NOT NULL,
        profile TEXT NOT NULL,       -- the profile's name; its values are copied into each run when queued
        changes TEXT NOT NULL DEFAULT '{}',  -- JSON: experiments.CHANGES
        UNIQUE (experiment_id, label)
    );
    ALTER TABLE runs ADD COLUMN experiment_id INTEGER REFERENCES experiments(id);
    ALTER TABLE runs ADD COLUMN arm_id INTEGER REFERENCES arms(id);
    """,
    """
    -- servers.kind gains polystrata: PolyStrata's own server, its exe the PolyStrata terminal folder (a CHECK changes
    -- only by rebuilding the table; runs refer to its ids, which stay)
    CREATE TABLE servers_new (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('llamacpp', 'bmoe-server', 'bmoe-cli', 'ollama', 'lmstudio', 'lemonade',
                                           'llama-bench', 'polystrata')),
        exe TEXT NOT NULL,          -- for Ollama its ollama.exe, for LM Studio its lms CLI (used, never started),
                                    -- for PolyStrata its terminal folder
        host TEXT NOT NULL DEFAULT '127.0.0.1',
        port INTEGER,               -- NULL for a CLI runner
        flags TEXT NOT NULL DEFAULT '[]',   -- JSON list, added to every start
        notes TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO servers_new (id, name, kind, exe, host, port, flags, notes)
        SELECT id, name, kind, exe, host, port, flags, notes FROM servers;
    DROP TABLE servers;
    ALTER TABLE servers_new RENAME TO servers;
    """,
    """
    -- servers.kind gains prostrata: Pro-Strata's front end (unbiased-strata.exe), which starts a strata engine
    CREATE TABLE servers_new (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('llamacpp', 'bmoe-server', 'bmoe-cli', 'ollama', 'lmstudio', 'lemonade',
                                           'llama-bench', 'polystrata', 'prostrata')),
        exe TEXT NOT NULL,          -- for Ollama its ollama.exe, for LM Studio its lms CLI (used, never started),
                                    -- for PolyStrata its terminal folder, for Pro-Strata its unbiased-strata.exe
        host TEXT NOT NULL DEFAULT '127.0.0.1',
        port INTEGER,               -- NULL for a CLI runner
        flags TEXT NOT NULL DEFAULT '[]',   -- JSON list, added to every start
        notes TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO servers_new (id, name, kind, exe, host, port, flags, notes)
        SELECT id, name, kind, exe, host, port, flags, notes FROM servers;
    DROP TABLE servers;
    ALTER TABLE servers_new RENAME TO servers;
    """,
    """
    -- benchmarking ticket 43: suites.kind gains `brain` (the brain's eval runner); a CHECK changes only by rebuilding
    -- the table
    CREATE TABLE suites_new (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        kind TEXT NOT NULL CHECK (kind IN ('speed', 'quality', 'sessions', 'brain')),
        config TEXT NOT NULL DEFAULT '{}',
        notes TEXT NOT NULL DEFAULT '',
        builtin INTEGER NOT NULL DEFAULT 0,
        template TEXT,
        measures TEXT NOT NULL DEFAULT ''
    );
    INSERT INTO suites_new (id, name, kind, config, notes, builtin, template, measures)
        SELECT id, name, kind, config, notes, builtin, template, measures FROM suites;
    DROP TABLE suites;
    ALTER TABLE suites_new RENAME TO suites;
    """,
]

QUEUE_ORDER = "COALESCE(queue_pos, id), id"

JSON_COLUMNS = {"flags", "command", "provenance", "summary", "fields", "backend_evidence", "config", "idle_reading",
                "result", "itl_ms", "server_timings", "values", "target", "prediction", "metrics", "progress",
                "served_as", "raw", "start", "sampler", "base", "suites", "messages", "files_changed", "claimed",
                "loop", "transcript", "verified", "regressions", "checks", "harness", "repeats", "changes"}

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
        for number, step in enumerate(MIGRATIONS[version:], start=version + 1):
            if callable(step):  # a migration that has to look at the schema first
                self.db.execute("BEGIN")
                step(self.db)
                self.db.execute(f"PRAGMA user_version = {number}")
                self.db.execute("COMMIT")
            else:
                # foreign keys off around the step: a table rebuild drops a table others refer to
                self.db.execute("PRAGMA foreign_keys = OFF")
                try:
                    self.db.executescript(f"BEGIN; {step}; PRAGMA user_version = {number}; COMMIT;")
                finally:
                    if self.db.in_transaction:
                        self.db.rollback()
                    self.db.execute("PRAGMA foreign_keys = ON")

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
        """Add the brain's model profiles (scripts/models.json: name, file, ctx) not yet here; their names. ValueError
        when no file is named (the `brain_models_json` setting is empty)."""
        if not models_json:
            raise ValueError("no models.json named: set brain_models_json on the Settings page or in local.toml")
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

    def update_model(self, name, /, **values):
        """Change a model's name, path, ctx, notes or served_as; the row. A new path reads the file again and drops the
        hash."""
        model = self.model(name)
        if "path" in values and str(values["path"]) != model["path"]:
            values["path"] = str(values["path"])
            values["size_bytes"], values["mtime"] = _file_facts(values["path"])
            values["quant"], values["sha256"] = quant_of(values["path"]), None
        self._update("models", model["id"], values)
        return self.model_by_id(model["id"])

    def delete_model(self, name):
        """Remove a model; ValueError while runs refer to it (they keep its provenance) or chats are kept with it."""
        model_id = self.model(name)["id"]
        chats = self.db.execute("SELECT COUNT(*) FROM chats WHERE model_id = ?", (model_id,)).fetchone()[0]
        if chats:
            raise ValueError(f"model {name!r} has {chats} chat{'s' if chats > 1 else ''}; delete them first")
        self._delete("models", "model_id", model_id, f"model {name!r}")

    def _update(self, table, row_id, values):
        if values:
            values = {k: json.dumps(v) if k in JSON_COLUMNS else v for k, v in values.items()}
            self.db.execute(f"UPDATE {table} SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?",
                            (*values.values(), row_id))

    def _delete(self, table, ref, row_id, what):
        used = self.db.execute(f"SELECT COUNT(*) FROM runs WHERE {ref} = ?", (row_id,)).fetchone()[0]
        if used:
            raise ValueError(f"{what} has {used} run{'s' if used > 1 else ''}; it stays so they keep their meaning")
        self.db.execute(f"DELETE FROM {table} WHERE id = ?", (row_id,))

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

    def set_server_flags(self, name, flags):
        """Replace the flags every start of server `name` gets; the server row, or None when there is none."""
        self.db.execute("UPDATE servers SET flags = ? WHERE name = ?", (json.dumps(list(flags)), name))
        return self.server(name)

    def update_server(self, name, /, **values):
        """Change a server's name, kind, exe, host, port, flags or notes; the row."""
        server = self.server(name)
        if "exe" in values:
            values["exe"] = str(values["exe"])
        self._update("servers", server["id"], values)
        return self.server_by_id(server["id"])

    def delete_server(self, name):
        """Remove a server; ValueError while runs refer to it."""
        self._delete("servers", "server_id", self.server(name)["id"], f"server {name!r}")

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
        """Add the servers and settings of `defaults` that aren't here yet, and take its suites as the built-in ones
        (`_builtin_suites`); how many of each were added."""
        servers = settings = suites = 0
        for name, s in defaults["servers"].items():
            if self.server(name) is None:
                self.add_server(name, s["kind"], s["exe"], port=s.get("port"), host=s.get("host", "127.0.0.1"),
                                flags=s.get("flags", []), notes=s.get("notes", ""))
                servers += 1
        for key, value in defaults["settings"].items():
            if self.db.execute("SELECT 1 FROM settings WHERE key = ?", (key,)).fetchone() is None:
                self.set_setting(key, value)
                settings += 1
        suites = self._builtin_suites(defaults["suites"])
        return servers, settings, suites

    def _builtin_suites(self, suites):
        """Write `suites` (defaults.toml's) as the built-in suites, replacing what is stored: an app update reaches
        them. A suite of that name stored before suites were fixed and changed since (by hand) is kept first as the
        owner's `<name>-edited`. How many were added."""
        added = 0
        for name, suite in suites.items():  # every built-in pinned greedy before: with it, it is unedited
            config = {k: v for k, v in suite.items() if k not in ("kind", "notes", "measures")}
            values = (suite["kind"], json.dumps(config), suite.get("notes", ""), suite.get("measures", ""))
            row = self.suite(name)
            if row is None:
                self.db.execute("INSERT INTO suites (kind, config, notes, measures, builtin, name) "
                                "VALUES (?, ?, ?, ?, 1, ?)", (*values, name))
                added += 1
                continue
            if not row["builtin"] and row["config"] not in (config, {**config, "sampler": request.GREEDY}):
                self.add_suite(self.unused_suite_name(f"{name}-edited"), row["kind"], row["config"], notes=row["notes"],
                               template=name)
            self.db.execute("UPDATE suites SET kind = ?, config = ?, notes = ?, measures = ?, builtin = 1 "
                            "WHERE name = ?", (*values, name))
        return added

    def unused_suite_name(self, name):
        """`name`, or `name-2`, `name-3` ... the first no suite has."""
        candidate, n = name, 2
        while self.suite(candidate) is not None:
            candidate, n = f"{name}-{n}", n + 1
        return candidate

    def server_by_id(self, server_id):
        return _row(self.db.execute("SELECT * FROM servers WHERE id = ?", (server_id,)).fetchone())

    # suites

    def add_suite(self, name, kind, config, notes="", template=None, measures=""):
        """One of the owner's suites; `template` is the built-in it comes from (None: started empty)."""
        self.db.execute("INSERT INTO suites (name, kind, config, notes, template, measures) VALUES (?, ?, ?, ?, ?, ?)",
                        (name, kind, json.dumps(config), notes, template, measures))
        return self.suite(name)

    def make_suite(self, name, kind, config, notes="", template=None, measures=""):
        """`add_suite` under a name the owner typed: ValueError unless it is valid and unused."""
        self._free_name("suite", name)
        return self.add_suite(name, kind, config, notes=notes, template=template, measures=measures)

    def _own(self, name):
        """ValueError when `name` is a built-in suite: those come from defaults.toml and stay as it says."""
        suite = self.suite(name)
        if suite is not None and suite["builtin"]:
            raise ValueError(f"{name} is a built-in suite: it stays as the app ships it; make your own from it")

    def update_suite(self, name, config):
        """Replace a suite's config."""
        self._own(name)
        self.db.execute("UPDATE suites SET config = ? WHERE name = ?", (json.dumps(config), name))

    def set_suite_notes(self, name, notes):
        """Replace a suite's description."""
        self._own(name)
        self.db.execute("UPDATE suites SET notes = ? WHERE name = ?", (notes, name))

    def set_suite_measures(self, name, measures):
        """Replace what a suite says it measures ('': its template's)."""
        self._own(name)
        self.db.execute("UPDATE suites SET measures = ? WHERE name = ?", (measures, name))

    def _free_name(self, what, name):
        """ValueError unless `name` is a valid, unused name of a `what` (suite, profile)."""
        if not NAME.match(name or ""):
            raise ValueError(f"{name!r}: a {what} name is 1-40 letters, digits, '.', '_' or '-', starting with a "
                             "letter or digit")
        if self.db.execute(f"SELECT 1 FROM {what}s WHERE name = ?", (name,)).fetchone():
            raise ValueError(f"there is a {what} {name!r} already")

    def copy_of(self, name):
        """What a suite made from `name` starts with: its kind, config and description, its template (`name` when it
        is built-in, else the one `name` came from) and its label (a built-in's is the template's)."""
        suite = self.suite(name)
        builtin = bool(suite["builtin"])
        return {"kind": suite["kind"], "config": suite["config"], "notes": suite["notes"],
                "template": name if builtin else suite["template"], "measures": "" if builtin else suite["measures"]}

    def copy_suite(self, name, new_name):
        """One of the owner's suites made from `name` (`copy_of`)."""
        start = self.copy_of(name)
        return self.make_suite(new_name, start["kind"], start["config"], notes=start["notes"],
                               template=start["template"], measures=start["measures"])

    def rename_suite(self, name, new_name):
        """Rename a suite; its runs take the new name."""
        self._own(name)
        self._free_name("suite", new_name)
        self.db.execute("BEGIN")
        self.db.execute("UPDATE suites SET name = ? WHERE name = ?", (new_name, name))
        self.db.execute("UPDATE runs SET suite = ? WHERE suite = ?", (new_name, name))
        self.db.execute("COMMIT")

    def delete_suite(self, name):
        """Delete a suite that no run used (a used one stays, so its runs keep their meaning)."""
        self._own(name)
        used = self.db.execute("SELECT COUNT(*) FROM runs WHERE suite = ?", (name,)).fetchone()[0]
        if used:
            raise ValueError(f"suite {name!r} has {used} run{'s' if used > 1 else ''}; it stays so they keep their "
                             "meaning (rename it instead)")
        self.db.execute("DELETE FROM suites WHERE name = ?", (name,))

    def suite(self, name):
        return _row(self.db.execute("SELECT * FROM suites WHERE name = ?", (name,)).fetchone())

    def suites(self):
        return [_row(r) for r in self.db.execute("SELECT * FROM suites ORDER BY name")]

    def suite_runs(self):
        """Per suite name: how many runs it has, and the median seconds of its finished ones (None: none yet)."""
        out = {}
        for name, status, started, ended in self.db.execute(
                "SELECT suite, status, started_at, ended_at FROM runs WHERE suite IS NOT NULL"):
            row = out.setdefault(name, {"runs": 0, "took": []})
            row["runs"] += 1
            if status == "done" and ended:
                row["took"].append(ended - started)
        return {name: {"runs": r["runs"], "took_s": statistics.median(r["took"]) if r["took"] else None}
                for name, r in out.items()}

    # profiles: saved run configurations (ticket 13)

    PROFILE_SQL = ("SELECT profiles.*, servers.name AS server, servers.kind AS server_kind, models.name AS model "
                   "FROM profiles JOIN servers ON servers.id = profiles.server_id "
                   "JOIN models ON models.id = profiles.model_id")

    def _profile_refs(self, values):
        """`server` and `model` names in `values` as their ids."""
        for key, find in (("server", self.server), ("model", self.model)):
            if key in values:
                name = values.pop(key)
                row = find(name)
                if row is None:
                    raise ValueError(f"no {key} {name!r}")
                values[f"{key}_id"] = row["id"]
        return values

    def add_profile(self, name, server, model, **values):
        """A new profile of server and model (names); `values`: ctx, start, flags, sampler, thinking, system_prompt,
        notes."""
        self._free_name("profile", name)
        values = self._profile_refs({"name": name, "server": server, "model": model, **values})
        values = {k: json.dumps(v) if k in JSON_COLUMNS else v for k, v in values.items()}
        self.db.execute(f"INSERT INTO profiles ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                        tuple(values.values()))
        return self.profile(name)

    def update_profile(self, name, /, **values):
        """Change a profile's server, model (names), ctx, start, flags, sampler, thinking, system_prompt or notes."""
        profile = self.profile(name)
        self._update("profiles", profile["id"], self._profile_refs(values))
        return self.profile(name)

    def copy_profile(self, name, new_name):
        """A new profile with every value of `name`'s."""
        p = self.profile(name)
        return self.add_profile(new_name, p["server"], p["model"], **{k: p[k] for k in (
            "ctx", "start", "flags", "sampler", "thinking", "system_prompt", "notes")})

    def rename_profile(self, name, new_name):
        """Rename a profile; the runs still waiting for it take the new name (finished ones keep the name they ran
        under, like the rest of their copied config)."""
        self._free_name("profile", new_name)
        with self.db:
            self.db.execute("BEGIN")
            self.db.execute("UPDATE profiles SET name = ? WHERE name = ?", (new_name, name))
            self.db.execute("UPDATE runs SET config = json_set(config, '$.profile', ?) "
                            "WHERE status IN ('queued', 'running') AND json_extract(config, '$.profile') = ?",
                            (new_name, name))

    def delete_profile(self, name):
        """Delete a profile; ValueError while a queued or running run uses it (finished runs keep its values in their
        config)."""
        waiting = self.db.execute("SELECT COUNT(*) FROM runs WHERE status IN ('queued', 'running') AND "
                                  "json_extract(config, '$.profile') = ?", (name,)).fetchone()[0]
        if waiting:
            raise ValueError(f"profile {name!r} has {waiting} queued or running run{'s' if waiting > 1 else ''}; "
                             "cancel them or let them finish first")
        self.db.execute("DELETE FROM profiles WHERE name = ?", (name,))

    def profile(self, name):
        """A profile with its server's name and kind and its model's name, or None."""
        return _row(self.db.execute(self.PROFILE_SQL + " WHERE profiles.name = ?", (name,)).fetchone())

    def profiles(self):
        return [_row(r) for r in self.db.execute(self.PROFILE_SQL + " ORDER BY profiles.name")]

    # sweeps

    def add_sweep(self, profile, setting, values, suites):
        """A new sweep of `profile` (a row as `profile()` returns it, kept as its base): its id."""
        return self.db.execute('INSERT INTO sweeps (created_at, profile, base, setting, "values", suites) '
                               "VALUES (?, ?, ?, ?, ?, ?)",
                               (time.time(), profile["name"], json.dumps(profile), setting, json.dumps(values),
                                json.dumps(suites))).lastrowid

    def sweep(self, sweep_id):
        """A sweep with its base profile's values, values and suites, or None."""
        return _row(self.db.execute("SELECT * FROM sweeps WHERE id = ?", (sweep_id,)).fetchone())

    def sweeps(self):
        """Every sweep, newest first."""
        return [_row(r) for r in self.db.execute("SELECT * FROM sweeps ORDER BY id DESC")]

    def runs_of_sweep(self, sweep_id):
        """The ids of a sweep's runs, in the order they were queued."""
        return [r[0] for r in self.db.execute(
            "SELECT id FROM runs WHERE json_extract(config, '$.sweep') = ? ORDER BY id", (sweep_id,))]

    # experiments

    def add_experiment(self, experiment):
        """A new experiment with its arms, as `experiments.create` checked it (`experiments.load`'s shape, with its
        seed): its id."""
        with self.db:
            self.db.execute("BEGIN")
            experiment_id = self.db.execute(
                "INSERT INTO experiments (question, origin, created_at, notes, suites, repeats, seed) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (experiment["question"], experiment["origin"], time.time(), experiment["notes"],
                 json.dumps(experiment["suites"]), json.dumps(experiment["repeats"]), experiment["seed"])).lastrowid
            self.db.executemany(
                "INSERT INTO arms (experiment_id, seq, label, profile, changes) VALUES (?, ?, ?, ?, ?)",
                [(experiment_id, i, a["label"], a["profile"], json.dumps(a["changes"]))
                 for i, a in enumerate(experiment["arms"], start=1)])
        return experiment_id

    def experiment(self, experiment_id):
        return _row(self.db.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone())

    def experiments(self):
        """Every experiment, newest first."""
        return [_row(r) for r in self.db.execute("SELECT * FROM experiments ORDER BY id DESC")]

    def arms(self, experiment_id):
        """An experiment's arms in their order."""
        return [_row(r) for r in self.db.execute("SELECT * FROM arms WHERE experiment_id = ? ORDER BY seq",
                                                 (experiment_id,))]

    def arm(self, arm_id):
        return _row(self.db.execute("SELECT * FROM arms WHERE id = ?", (arm_id,)).fetchone())

    def runs_of_experiment(self, experiment_id):
        """The ids of an experiment's runs, in the order they were queued."""
        return [r[0] for r in self.db.execute("SELECT id FROM runs WHERE experiment_id = ? ORDER BY id",
                                              (experiment_id,))]

    # chats

    CHAT_SQL = "SELECT chats.*, models.name AS model FROM chats JOIN models ON models.id = chats.model_id"

    def add_chat(self, model, title, messages):
        """A new chat with the model `model` (a name): its id."""
        now = time.time()
        return self.db.execute("INSERT INTO chats (model_id, title, messages, created_at, updated_at) "
                               "VALUES (?, ?, ?, ?, ?)",
                               (self.model(model)["id"], title, json.dumps(messages), now, now)).lastrowid

    def chat(self, chat_id):
        """A chat with its model's name and its messages, or None."""
        return _row(self.db.execute(self.CHAT_SQL + " WHERE chats.id = ?", (chat_id,)).fetchone())

    def chats(self, model=None):
        """The chats (of the model `model` when given), the last one written to first."""
        where, args = (" WHERE models.name = ?", (model,)) if model else ("", ())
        order = " ORDER BY chats.updated_at DESC, chats.id DESC"
        return [_row(r) for r in self.db.execute(self.CHAT_SQL + where + order, args)]

    def set_chat_messages(self, chat_id, messages):
        self.db.execute("UPDATE chats SET messages = ?, updated_at = ? WHERE id = ?",
                        (json.dumps(messages), time.time(), chat_id))

    def rename_chat(self, chat_id, title):
        self.db.execute("UPDATE chats SET title = ? WHERE id = ?", (title, chat_id))

    def delete_chat(self, chat_id):
        self.db.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    # runs and their logs

    def new_run(self, kind, family=None, model_id=None, server_id=None, command=None, ctx=None, started_at=None,
                status="running", **values):
        """A new run's id; `values` sets further columns (suite, config, queued_at)."""
        values = {"kind": kind, "status": status, "model_id": model_id, "server_id": server_id, "family": family,
                  "command": command, "ctx": ctx, "started_at": started_at or time.time(), **values}
        values = {k: json.dumps(v) if k in JSON_COLUMNS and v is not None else v for k, v in values.items()}
        cursor = self.db.execute(f"INSERT INTO runs ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                                 tuple(values.values()))
        return cursor.lastrowid

    def update_run(self, run_id, **values):
        if not values:
            return
        values = {k: json.dumps(v) if k in JSON_COLUMNS else v for k, v in values.items()}
        columns = ", ".join(f"{k} = ?" for k in values)
        self.db.execute(f"UPDATE runs SET {columns} WHERE id = ?", (*values.values(), run_id))

    def set_progress(self, run_id, **values):
        """Merge `values` into the run's progress (phase, done, total, current, measuring_at) in one statement."""
        self.db.execute("UPDATE runs SET progress = json_patch(progress, ?) WHERE id = ?", (json.dumps(values), run_id))

    def finish_run(self, run_id, status, **values):
        self.update_run(run_id, status=status, ended_at=time.time(), **values)

    def run(self, run_id):
        return _row(self.db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone())

    def runs(self, limit=50, status=(), ids=(), profile=None, kind=None):
        """The latest runs with their model's and server's names, newest first; only those in `status` and `ids`, of
        the profile named `profile` (the name it ran under) and of the `kind`, if given."""
        where = [f"runs.status IN ({', '.join('?' * len(status))})"] if status else []
        where += ["runs.kind = ?"] if kind else []
        where += [f"runs.id IN ({', '.join('?' * len(ids))})"] if ids else []
        where += ["json_extract(runs.config, '$.profile') = ?"] if profile else []
        return [_row(r) for r in self.db.execute(
            "SELECT runs.*, models.name AS model, servers.name AS server FROM runs "
            "LEFT JOIN models ON models.id = runs.model_id LEFT JOIN servers ON servers.id = runs.server_id "
            f"{'WHERE ' + ' AND '.join(where) + ' ' if where else ''}ORDER BY runs.id DESC LIMIT ?",
            (*status, *([kind] if kind else []), *ids, *([profile] if profile else []), limit))]

    def profile_use(self):
        """{profile name: (runs under that name, when the latest started)}, for the profiles that ran."""
        return {name: (n, last) for name, n, last in self.db.execute(
            "SELECT json_extract(config, '$.profile') AS p, COUNT(*), MAX(started_at) FROM runs "
            "WHERE p IS NOT NULL GROUP BY p")}

    def run_count(self):
        """How many runs the store holds, in any state."""
        return self.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]

    def queued(self):
        """The queued runs' ids in the order they will run."""
        return [r[0] for r in self.db.execute(f"SELECT id FROM runs WHERE status = 'queued' ORDER BY {QUEUE_ORDER}")]

    def next_queued(self):
        """The queued run that runs next, or None."""
        queued = self.queued()
        return queued[0] if queued else None

    def move_queued(self, run_id, step):
        """Move a queued run `step` places (-1 earlier, +1 later) within the queue."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            rows = self.db.execute(f"SELECT id, COALESCE(queue_pos, id) FROM runs WHERE status = 'queued' "
                                   f"ORDER BY {QUEUE_ORDER}").fetchall()
            ids, places = [r[0] for r in rows], [r[1] for r in rows]
            if run_id not in ids:
                return
            i = ids.index(run_id)
            j = min(max(i + step, 0), len(ids) - 1)
            ids.insert(j, ids.pop(i))
            self.db.executemany("UPDATE runs SET queue_pos = ? WHERE id = ?", zip(places, ids, strict=True))

    def delete_run(self, run_id):
        """Remove a run and its log lines (a start that was refused before anything ran)."""
        self.db.execute("DELETE FROM runs WHERE id = ?", (run_id,))

    def mark_interrupted(self, kind=None):
        """Runs left `running` by an app that stopped are `interrupted` (only those of `kind` if given); their ids."""
        ids = [r[0] for r in self.db.execute(
            "SELECT id FROM runs WHERE status = 'running' AND kind = COALESCE(?, kind)", (kind,))]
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
        """A run's log lines in order; `grep` matches the raw text or the parsed fields case-insensitively, `after`
        is a seq (for a live tail)."""
        sql, args = "SELECT * FROM log_lines WHERE run_id = ?", [run_id]
        if grep:
            pattern = "%" + grep.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            sql, args = sql + " AND (text LIKE ? ESCAPE '\\' OR fields LIKE ? ESCAPE '\\')", args + [pattern] * 2
        if kind:
            sql, args = sql + " AND kind = ?", args + [kind]
        if after is not None:
            sql, args = sql + " AND seq > ?", args + [after]
        sql += " ORDER BY seq"
        if limit:
            sql, args = sql + " LIMIT ?", args + [limit]
        return [_row(r) for r in self.db.execute(sql, args)]

    def line_count(self, run_id):
        return self.db.execute("SELECT COUNT(*) FROM log_lines WHERE run_id = ?", (run_id,)).fetchone()[0]

    def last_line(self, run_id, kind):
        """A run's latest log line of `kind` (a server's last request timing, say), or None."""
        return _row(self.db.execute("SELECT * FROM log_lines WHERE run_id = ? AND kind = ? ORDER BY seq DESC LIMIT 1",
                                    (run_id, kind)).fetchone())

    # samples, telemetry, HWiNFO rows

    def _insert(self, table, rows):
        """Insert dicts (all with the same keys) into `table` in one transaction, JSON columns encoded."""
        if not rows:
            return
        columns = list(rows[0])
        names = ", ".join(f'"{c}"' for c in columns)
        with self.db:
            self.db.execute("BEGIN")
            self.db.executemany(f"INSERT INTO {table} ({names}) VALUES ({', '.join('?' * len(columns))})",
                                [[json.dumps(r[c]) if c in JSON_COLUMNS and r[c] is not None else r[c]
                                  for c in columns] for r in rows])

    def _select(self, table, run_id, after=None):
        """A run's rows of `table` in order; only those past seq `after` if given (a live view's next rows)."""
        return [_row(r) for r in self.db.execute(f"SELECT * FROM {table} WHERE run_id = ? AND seq > ? ORDER BY seq",
                                                 (run_id, -1 if after is None else after))]

    def add_sample(self, run_id, sample):
        seq = self.db.execute("SELECT COUNT(*) FROM samples WHERE run_id = ?", (run_id,)).fetchone()[0]
        self._insert("samples", [{"run_id": run_id, "seq": seq, **sample}])

    def samples(self, run_id):
        return self._select("samples", run_id)

    def add_bench_rows(self, run_id, rows):
        """llama-bench rows of a run, each a dict of the bench_rows columns but run_id and seq."""
        self._insert("bench_rows", [{"run_id": run_id, "seq": i, **row} for i, row in enumerate(rows)])

    def bench_rows(self, run_id=None, model_id=None):
        """llama-bench rows, of one run or of every run of one model, newest run first."""
        sql = "SELECT * FROM bench_rows WHERE run_id = COALESCE(?, run_id) AND model_id IS COALESCE(?, model_id)"
        return [_row(r) for r in self.db.execute(sql + " ORDER BY run_id DESC, seq", (run_id, model_id))]

    def add_telemetry(self, run_id, rows):
        """Sampler ticks, each with its own `seq`."""
        self._insert("telemetry", [{"run_id": run_id, **row} for row in rows])

    def telemetry(self, run_id, after=None):
        return self._select("telemetry", run_id, after)

    def first_telemetry(self, run_id):
        """The run's first telemetry row (the machine before its server), or None."""
        return _row(self.db.execute("SELECT * FROM telemetry WHERE run_id = ? ORDER BY seq LIMIT 1",
                                    (run_id,)).fetchone())

    def set_hwinfo(self, run_id, source, rows):
        """Replace the run's HWiNFO rows with `rows`, (t, {column: value}) pairs read from `source`."""
        self.db.execute("DELETE FROM hwinfo WHERE run_id = ?", (run_id,))
        self._insert("hwinfo", [{"run_id": run_id, "seq": i, "t": t, "source": str(source), "values": values}
                                for i, (t, values) in enumerate(rows)])

    def hwinfo(self, run_id):
        return self._select("hwinfo", run_id)

    # quality predictions and their scores

    def add_predictions(self, run_id, rows):
        """Store quality samples (tasks.rows: test, sample_id, epoch, target, prediction, tokens, time_s, error, and
        a `score`) after the run's earlier ones."""
        seq = self.db.execute("SELECT COUNT(*) FROM predictions WHERE run_id = ?", (run_id,)).fetchone()[0]
        numbered = list(enumerate(rows, start=seq))
        self._insert("predictions", [{"run_id": run_id, "seq": i, **{k: v for k, v in r.items() if k != "score"}}
                                     for i, r in numbered])
        self.set_scores(run_id, [(i, r["score"]) for i, r in numbered], replace=False)

    def set_scores(self, run_id, scores, replace=True):
        """Store (seq, score) pairs, a score as scoring.score returns it; `replace` drops the run's old scores."""
        if replace:
            self.db.execute("DELETE FROM scores WHERE run_id = ?", (run_id,))
        self._insert("scores", [{"run_id": run_id, "seq": seq, "value": s["value"], "passed": int(s["passed"]),
                                 "explanation": s["explanation"], "metrics": s["metrics"], "scorer": s["scorer"]}
                                for seq, s in scores])

    def predictions(self, run_id):
        """A run's quality samples in order, each with its score's columns (None when unscored)."""
        return [_row(r) for r in self.db.execute(
            "SELECT p.*, s.value, s.passed, s.explanation, s.metrics, s.scorer FROM predictions p LEFT JOIN scores s "
            "ON s.run_id = p.run_id AND s.seq = p.seq WHERE p.run_id = ? ORDER BY p.seq", (run_id,))]

    # the sessions of a multi-session run (agentic ticket 03)

    def add_session(self, run_id, session):
        """Store one session (the sessions columns but run_id; `seq` is its number, from 1)."""
        self._insert("sessions", [{"run_id": run_id, **session}])

    def sessions(self, run_id):
        """A run's sessions in order."""
        return self._select("sessions", run_id)

    def set_session_checks(self, run_id, seq, verified, regressions, checks):
        """Replace what the hidden tests say of one session (a rescore)."""
        self.db.execute("UPDATE sessions SET verified = ?, regressions = ?, checks = ? WHERE run_id = ? AND seq = ?",
                        (json.dumps(verified), json.dumps(regressions), json.dumps(checks), run_id, seq))
