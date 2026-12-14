"""Cross-process locks for runs in parallel on one node (for `run_batch`).

* `card_lock(card)`: one process at a time between reading a card's free memory and the GPU job
  it starts actually holding that memory, so two jobs that each fit cannot both read the same
  free memory and overfill the card together (`pipeline._run`).
* `api_slot()`: at most `AGENT_API_SLOTS` model calls in flight across every process on the
  node, so a large batch queues for the API instead of meeting rate limits and spending the
  backend's retries; unset or 0 means no cap, which is how a single run behaves.

`flock` on node-local files (`LOCK_DIR`, under `/tmp` unless `AGENT_LOCK_DIR` is set), never the
repository, which may sit on a network file system where locks are not to be trusted. A lock dies
with its process, so a killed run cannot leave a card or a slot taken.
"""

import fcntl
import getpass
import os
import time
from contextlib import contextmanager

LOCK_DIR = os.environ.get("AGENT_LOCK_DIR") or f"/tmp/oska-locks-{getpass.getuser()}"


def _path(*parts):
    path = os.path.join(LOCK_DIR, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


@contextmanager
def card_lock(card, blocking=True):
    """Hold the card's admission lock; with `blocking=False`, yield False at once when another
    process holds it."""
    f = open(_path("gpu", f"card{card}.lock"), "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    finally:
        f.close()


def api_slots():
    """The node-wide cap on model calls in flight, from `AGENT_API_SLOTS`; 0 is no cap."""
    try:
        return max(0, int(os.environ.get("AGENT_API_SLOTS", "0") or 0))
    except ValueError:
        return 0


@contextmanager
def api_slot(slots=None, poll=0.5, sleep=time.sleep):
    """Hold one of the node's API slots for the length of a call, waiting for a free one; the
    slot's index is yielded, or None when there is no cap."""
    n = api_slots() if slots is None else slots
    if n <= 0:
        yield None
        return
    while True:
        for i in range(n):
            f = open(_path("api", f"slot{i}.lock"), "a+")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        sleep(poll)
