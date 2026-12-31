"""Synchronize synthetic failures with an operation's named checkpoint."""

from threading import Event, Lock


class InjectedFault(RuntimeError):
    """The test deliberately interrupted an operation at its checkpoint."""


class FaultCheckpoint:
    """Pause the first matching callback until the test releases it.

    Pass this object as the operation's checkpoint callback. The test thread
    calls wait_until_reached() before inspecting state or starting competing
    work, then calls release(). Competing calls and retries pass through after
    the first hit has been claimed. Both waits are bounded so a missing
    callback or cleanup cannot strand the test.
    """

    def __init__(self, name: str, *, fail: bool = False, timeout: float = 5.0):
        self._name = name
        self._fail = fail
        self._timeout = timeout
        self._reached = Event()
        self._released = Event()
        self._claim = Lock()

    def __call__(self, name: str) -> None:
        if name != self._name:
            return
        with self._claim:
            if self._reached.is_set():
                return
            self._reached.set()
        if not self._released.wait(self._timeout):
            raise TimeoutError(f"Test did not release checkpoint {self._name!r}")
        if self._fail:
            raise InjectedFault(self._name)

    def wait_until_reached(self) -> None:
        if not self._reached.wait(self._timeout):
            raise TimeoutError(f"Operation did not reach checkpoint {self._name!r}")

    def release(self) -> None:
        self._released.set()
