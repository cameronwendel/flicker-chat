"""Independent local reconciliation of expired durable work.

The watchdog owns its own database connection. It never dispatches, retries,
or grants authority. A failed archive verification stops reconciliation.
"""
import threading

from . import runs


class Watchdog:
    def __init__(self, open_db, verify, on_failure, *, interval=1.0):
        if interval <= 0:
            raise ValueError("A positive watchdog interval is required.")
        self.open_db = open_db
        self.verify = verify
        self.on_failure = on_failure
        self.interval = interval
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._work, name="flicker-watchdog")

    def start(self):
        self.thread.start()

    def close(self):
        self.stopped.set()
        if self.thread.ident is not None:
            self.thread.join()

    def _work(self):
        try:
            while not self.stopped.is_set():
                self.verify()
                with self.open_db() as db:
                    # Recheck after opening the archive, before any mutation.
                    self.verify()
                    runs.sweep(db)
                self.stopped.wait(self.interval)
        except Exception:
            self.on_failure()
