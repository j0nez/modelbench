"""Processes on this PC: the refusal to start while another model server runs, and stopping what the app started.

The app never stops, restarts or measures a process it didn't start: the brain's llama-servers and an owner's
bmoe-server may be in use at any time.
"""

import socket

import psutil

# Image names of the model servers and runners the app manages; one of these running means the GPU and RAM are
# taken, whoever started it.
# Ollama and LM Studio aren't here: they idle in the tray with no model loaded, and the app uses them only when the
# owner chooses them.
MODEL_PROCESSES = {"llama-server.exe", "bmoe-server.exe", "bmoe-cli.exe", "llama-bench.exe", "lemond.exe",
                   "llama-server", "bmoe-server", "bmoe-cli", "llama-bench", "lemond",
                   "unbiased-strata.exe", "strata.exe", "strata-poly.exe", "strata-dsv41.exe"}  # Pro-Strata, PolyStrata

# ports that belong to others on this PC: never the UI's, never a server's of ours
RESERVED_PORTS = {8080: "the brain's llama-server", 8081: "the brain's embeddings server",
                  8765: "bmoe-server's default and the brain's dashboard", 9931: "this llama.cpp build's default"}


class Busy(RuntimeError):
    """Another model server runs or the port is taken: the app won't start one."""


def running_model_servers():
    """(name, pid) of every running model server process."""
    found = []
    for proc in psutil.process_iter(["name", "pid"]):
        name = (proc.info["name"] or "").lower()
        if name in MODEL_PROCESSES:
            found.append((proc.info["name"], proc.info["pid"]))
    return sorted(found, key=lambda p: p[1])


def port_taken(host, port):
    """Whether something accepts connections on host:port."""
    try:
        socket.create_connection((host, port), timeout=0.5).close()
        return True
    except OSError:
        return False


def listening_pid(host, port):
    """The pid of the process listening on `port` (a server the owner runs, for telemetry), or None."""
    try:
        for conn in psutil.net_connections(kind="tcp"):
            listening = conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port
            if listening and conn.pid and conn.laddr.ip in (host, "0.0.0.0", "::"):
                return conn.pid
    except (psutil.AccessDenied, OSError):
        pass
    return None


def refuse_if_busy(host=None, port=None):
    """Raise Busy when a model server process runs or host:port is taken, naming what is in the way."""
    running = running_model_servers()
    if running:
        listed = ", ".join(f"{name} (pid {pid})" for name, pid in running)
        raise Busy(f"another model server is running: {listed}. Stop it yourself first; the app never stops a "
                   "server it didn't start")
    if port is not None and port_taken(host, port):
        raise Busy(f"something already listens on {host}:{port}; choose another port for this server")


def stop_tree(proc, timeout=10):
    """Stop `proc` (a Popen the app started) and every process under it: terminate, then kill what is left.
    Its exit code, or None when it could not be read."""
    try:
        parent = psutil.Process(proc.pid)
        family = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        family = []
    for p in family:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(family, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=timeout)
    try:
        return proc.wait(timeout)
    except Exception:
        return None
