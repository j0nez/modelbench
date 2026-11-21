"""Stub interactive agent for the trial terminal tests: prints a tick every 0.2 s, echoes each typed line."""

import sys
import threading
import time


def ticker():
    n = 0
    while True:
        n += 1
        sys.stdout.write(f"tick {n}\r\n")
        sys.stdout.flush()
        time.sleep(0.2)


threading.Thread(target=ticker, daemon=True).start()
print("stub agent ready")
for line in sys.stdin:
    print(f"you typed: {line.strip()!r}")
