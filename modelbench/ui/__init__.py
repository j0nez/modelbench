"""The app's pages (NiceGUI): results, a run's live and stored detail, compare, the overview, the queue and sweeps,
the system, models, servers, profiles, suites, settings; one module per page group, `shared` holds what they share.

Pages read and write through the same Store, worker and runs calls the CLI uses; anything slow (a server's start, a
model's hash, the file picker) runs on a thread so the page stays live. A running run's page polls the database every
second for new telemetry ticks, samples and log lines (the sampler and the log capture write them as they come).
"""

from .shared import SESSIONS
from .shell import root
from .system import MONITOR

__all__ = ["MONITOR", "SESSIONS", "root"]
