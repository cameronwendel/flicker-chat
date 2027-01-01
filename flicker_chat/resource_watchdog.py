"""Sampled RSS watchdog for trusted local process groups.

RSS sums can double-count shared pages. Sampling can miss short spikes and
processes can escape a process group. This is a best-effort operational limit,
not an OS memory ceiling or a sandbox for untrusted code.

Q7a sampler races (disclosed, not solved): a group scan is not atomic
proof of emptiness or membership. A member can fork or join after a scan,
or live and exit between samples -- even between the final scan and
finish() -- and escape observation; escaped process groups remain an open
limitation. Keeping a group attached after an ambiguous scan reduces
premature detachment but never makes sampled RSS a hard ceiling.

Linux note: the structured fresh-scan evidence hook is macOS-specific.
Linux retains the prior fail-closed signal-0 behavior (a PermissionError
from the non-destructive probe is not deferred) and is runtime-unverified
for the zombie-group transitions fixed here; do not read macOS zombie
handling into Linux.

On macOS, finish() performs a fresh process-group scan before clean completion. On non-macOS, it detaches without a fresh scan or kill attempt and relies on the caller having terminated and reaped the managed child. A completed receipt does not establish that descendants have exited; descendants missed by sampling are not detected at finish.

Linux resource-watchdog behavior, including sampling and finish(), is runtime-unverified in this campaign. No Linux runner has executed the suite here; Linux is not qualified by these results.

Q9 synchronization/kill-idempotence notes: ``_sampling`` serializes
lifecycle decisions (sampling round, finish scan, close cleanup pass,
and failure cleanup kills) while ``_lock`` protects only the registry
and committed state in brief sections; lock order is ``_sampling``
before ``_lock`` and ``_lock`` is never held across sampling,
enumeration, signal-0 probing/fresh scans, killpg, or joins. A kill
attempt reserves the exact registered ``_Group`` object through
validation-to-killpg so a legitimate finish/replacement cannot cross
that boundary; this does not eliminate OS-level PGID reuse by external
processes after a group ends, which remains a residual race.
``kill_accepted`` records only that a SIGKILL was accepted by killpg
for that exact object and ``group_absent`` only that killpg reported
ProcessLookupError; neither proves every descendant died or that none
can later appear. Repeated ``close()`` after a recorded pass does not
re-signal (no new kill/scan syscalls for the close pass) and does not
prove termination; a descendant surviving or appearing after an
accepted signal remains a limitation. ``finish()`` after ``close()``
still performs its macOS fresh-scan obligation.
"""
import errno
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from functools import lru_cache


class SamplingUnavailable(RuntimeError):
    """A reliable sample could not be obtained."""


class ResourceExceeded(RuntimeError):
    """A sampled process-group or aggregate limit was exceeded."""


@dataclass(frozen=True, slots=True)
class ResourceReceipt:
    pgid: int
    peak_group_bytes: int
    peak_aggregate_bytes: int
    group_limit_bytes: int
    aggregate_limit_bytes: int
    reason: str
    samples: int
    # Sticky once a killpg attempt for this group fails (other than
    # ProcessLookupError): cleanup of that group is unconfirmed even
    # though a successful killpg would only mean the signal was accepted,
    # not that process-tree death was proven. cleanup_error retains a
    # secret/path-free diagnostic (exception type and errno/strerror).
    cleanup_unconfirmed: bool = False
    cleanup_error: str | None = None


@dataclass
class _Group:
    limit: int
    peak: int = 0
    aggregate_peak: int = 0
    samples: int = 0
    reason: str | None = None
    cleanup_unconfirmed: bool = False
    cleanup_error: str | None = None
    cleanup_exc: BaseException | None = None
    # Internal diagnostic only (never in the receipt): the most recent
    # tick observed no live member for this group. Set on the Q7a fresh-
    # scan deferral path and on the signal-0 ESRCH-gone path; cleared by
    # any tick that samples the group. It is not proof the group ended:
    # the group stays attached and finish() re-validates with a fresh scan.
    no_live_member_observed: bool = False
    # Q9b per-object kill markers (monotonic, private; never in the
    # receipt). kill_accepted is set only on a successful
    # killpg(SIGKILL) for this exact object; group_absent only on
    # ProcessLookupError from that kill. Neither clears a prior
    # cleanup_unconfirmed/reason. A new _Group for a reused PGID has
    # independent markers. kill_reserved is set through the
    # validation-to-killpg window for this object.
    kill_accepted: bool = False
    group_absent: bool = False
    kill_reserved: bool = False


@dataclass(frozen=True)
class _GroupEvidence:
    """Structured result of one fresh, complete macOS group scan (Q7a).

    ``complete`` is False when enumeration failed or may be truncated at
    the capacity limit; an incomplete scan is never empty evidence.
    ``rss`` is the summed resident size and is present only when at
    least one pid was sampled (``sampled`` > 0). ``gone`` counts pids
    whose outcome was ESRCH/gone (including pids no longer in the group).
    ``errors`` holds non-ESRCH inspection/enumeration failures with
    their causes. A complete scan with sampled == 0 and no errors is
    all-gone or enumeration-empty evidence.
    """
    complete: bool
    rss: int | None = None
    sampled: int = 0
    gone: int = 0
    errors: tuple = ()


def _cleanup_error_text(exc):
    if type(exc).__name__ == "TimeoutExpired" and hasattr(exc, "timeout"):
        # subprocess.TimeoutExpired str() embeds the command/argv.
        return f"TimeoutExpired: timeout={exc.timeout!r}"[:200]
    if isinstance(exc, OSError):
        detail = exc.strerror or str(exc)
        return f"{type(exc).__name__}: errno={exc.errno} {detail}"[:200]
    return f"{type(exc).__name__}: {str(exc)[:120]}"[:200]


def _kill_outcome(pgid):
    """Signal SIGKILL; return ``(exc_or_None, accepted, absent)``.

    accepted is True only when killpg succeeds; absent is True only on
    ProcessLookupError (not described as an accepted kill). Any other
    failure is returned as exc, never suppressed (Q1b/Q7a: a snapshot
    never suppresses an actual SIGKILL failure).
    """
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return None, False, True
    except Exception as exc:
        return exc, False, False
    return None, True, False


def _kill(pgid):
    """Signal a group; return the failure exception, or None if accepted/gone.

    ProcessLookupError means no such group (confirmed gone for signalling
    purposes). Any other failure is returned, never suppressed: callers
    record it as cleanup_unconfirmed for that group (decision ii). There
    is no per-PID fallback and no membership-scan suppression.
    """
    exc, _accepted, _absent = _kill_outcome(pgid)
    return exc


def _add_note(exc, text):
    try:
        exc.add_note(text)
    except AttributeError:
        pass


def _linux_samples():
    page = os.sysconf("SC_PAGE_SIZE")
    groups = {}
    try:
        with os.scandir("/proc") as entries:
            for index, entry in enumerate(entries):
                if index >= 131072:
                    raise SamplingUnavailable("Process table exceeds the sampling limit.")
                if not entry.name.isdigit():
                    continue
                try:
                    with open(entry.path + "/stat", "rb") as stream:
                        data = stream.read(8193)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                if len(data) > 8192:
                    raise SamplingUnavailable("Process metadata exceeds the sampling limit.")
                # comm may contain spaces and parentheses. Fields after its
                # final ')' start at field 3 (state).
                fields = data[data.rfind(b")") + 2:].split()
                if len(fields) < 22:
                    raise SamplingUnavailable("Process metadata is incomplete.")
                pgid, rss = int(fields[2]), int(fields[21])
                if pgid > 0:
                    groups[pgid] = groups.get(pgid, 0) + max(0, rss) * page
    except (OSError, ValueError) as exc:
        raise SamplingUnavailable("Process sampling is unavailable.") from exc
    return groups


@lru_cache(maxsize=1)
def _macos_api():
    import ctypes

    class TaskInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "virtual_size", "resident_size", "total_user", "total_system",
            "threads_user", "threads_system")] + [
            (name, ctypes.c_int32) for name in (
                "policy", "faults", "pageins", "cow_faults", "messages_sent",
                "messages_received", "syscalls_mach", "syscalls_unix", "csw",
                "threadnum", "numrunning", "priority")]

    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    list_pids = lib.proc_listpids
    list_pids.argtypes = (ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int)
    list_pids.restype = ctypes.c_int
    task_info = lib.proc_pidinfo
    task_info.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int)
    task_info.restype = ctypes.c_int
    return list_pids, task_info, TaskInfo


def _macos_samples(pgids, *, probe_pid=None):
    """Read only the requested groups with macOS libproc."""
    import ctypes
    import errno

    try:
        list_pids, task_info, TaskInfo = _macos_api()
        groups = {}
        for pgid in pgids:
            capacity = 256
            while True:
                pids = (ctypes.c_int * capacity)()
                ctypes.set_errno(0)
                size = list_pids(2, pgid, pids, ctypes.sizeof(pids))  # PROC_PGRP_ONLY
                error = ctypes.get_errno()
                if size < 0 or (size == 0 and error) or size % ctypes.sizeof(ctypes.c_int):
                    raise SamplingUnavailable("Process group enumeration is unavailable.")
                if size < ctypes.sizeof(pids):
                    break
                capacity *= 2
                if capacity > 131072:
                    raise SamplingUnavailable("Process group exceeds the sampling limit.")
            for pid in pids[:size // ctypes.sizeof(ctypes.c_int)]:
                if pid <= 0 or (probe_pid is not None and pid != probe_pid):
                    continue
                try:
                    if os.getpgid(pid) != pgid:
                        continue
                    info = TaskInfo()
                    ctypes.set_errno(0)
                    count = task_info(pid, 4, 0, ctypes.byref(info), ctypes.sizeof(info))  # PROC_PIDTASKINFO
                    if count != ctypes.sizeof(info):
                        if ctypes.get_errno() == errno.ESRCH:
                            continue
                        # A process can disappear between enumeration and inspection.
                        try:
                            os.getpgid(pid)
                        except ProcessLookupError:
                            continue
                        raise SamplingUnavailable("Process resident memory is unavailable.")
                    groups[pgid] = groups.get(pgid, 0) + info.resident_size
                except ProcessLookupError:
                    continue
        return groups
    except (OSError, AttributeError, ValueError) as exc:
        raise SamplingUnavailable("Process sampling is unavailable.") from exc


def _macos_group_evidence(pgid):
    """One fresh complete scan of a group as structured Q7a evidence.

    Mirrors ``_macos_samples`` enumeration/inspection, but reports the
    per-pid outcome (sampled-with-RSS / ESRCH-gone / error-with-cause)
    instead of collapsing to a bare RSS map. Enumeration failure or a
    result that may be truncated at the capacity limit returns
    ``complete=False`` -- never empty evidence. This never signals the
    group: a snapshot is not atomic proof (a member can fork/join after
    the scan), and kill semantics are untouched (Q1b).
    """
    import ctypes

    try:
        list_pids, task_info, TaskInfo = _macos_api()
    except Exception as exc:
        return _GroupEvidence(False, None, 0, 0, (exc,))
    capacity = 256
    while True:
        pids = (ctypes.c_int * capacity)()
        ctypes.set_errno(0)
        size = list_pids(2, pgid, pids, ctypes.sizeof(pids))  # PROC_PGRP_ONLY
        error = ctypes.get_errno()
        if size < 0 or (size == 0 and error) or size % ctypes.sizeof(ctypes.c_int):
            return _GroupEvidence(False, None, 0, 0, (
                SamplingUnavailable("Process group enumeration is unavailable."),))
        if size < ctypes.sizeof(pids):
            break
        capacity *= 2
        if capacity > 131072:
            return _GroupEvidence(False, None, 0, 0, (
                SamplingUnavailable("Process group enumeration is truncated."),))
    sampled = 0
    gone = 0
    sampled_rss = 0
    errors = []
    for pid in pids[:size // ctypes.sizeof(ctypes.c_int)]:
        if pid <= 0:
            continue
        try:
            try:
                if os.getpgid(pid) != pgid:
                    gone += 1  # left the group between enumeration and inspection
                    continue
            except ProcessLookupError:
                gone += 1  # ESRCH-gone (e.g. an unreaped zombie leader)
                continue
            info = TaskInfo()
            ctypes.set_errno(0)
            count = task_info(pid, 4, 0, ctypes.byref(info), ctypes.sizeof(info))  # PROC_PIDTASKINFO
            if count != ctypes.sizeof(info):
                if ctypes.get_errno() == errno.ESRCH:
                    gone += 1
                    continue
                try:
                    os.getpgid(pid)
                except ProcessLookupError:
                    gone += 1
                    continue
                errors.append(SamplingUnavailable("Process resident memory is unavailable."))
                continue
            sampled += 1
            sampled_rss += info.resident_size
        except ProcessLookupError:
            gone += 1
            continue
        except Exception as exc:  # non-ESRCH inspection error, cause retained
            errors.append(exc)
    return _GroupEvidence(True, sampled_rss if sampled else None,
                          sampled, gone, tuple(errors))


def _fresh_group_evidence(pgid):
    """Fresh-scan evidence hook (Q7a). Platform-specific: macOS only.

    Linux has no structured evidence hook; it returns incomplete
    evidence so callers fail closed, retaining the prior Linux
    behavior. Linux zombie-group handling is runtime-unverified.
    Tests inject evidence by patching ``_macos_group_evidence`` (with
    the platform patched to darwin) or this dispatcher.
    """
    if sys.platform == "darwin":
        return _macos_group_evidence(pgid)
    return _GroupEvidence(False, None, 0, 0, (
        SamplingUnavailable("Fresh group scan is unavailable on this platform."),))


def _samples(pgids=(), *, probe_pid=None):
    if sys.platform == "linux":
        return _linux_samples()
    if sys.platform == "darwin":
        return _macos_samples(pgids, probe_pid=probe_pid)
    raise SamplingUnavailable("Process sampling is unsupported on this platform.")


def _positive(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Memory limits must be positive integer bytes.")
    return value


class ResourceWatchdog:
    """Share one instance across all trusted process groups to enforce aggregate checks.

    Enter before launching. Attach only new-session process-group leaders and
    finish after terminating/reaping them. check() is a live status check.

    Q7a tick semantics: a tick with no RSS for a group probes the group
    with signal 0. ESRCH keeps the legacy gone path. On macOS only, an
    EPERM from that *non-destructive* probe (the unreaped-zombie case)
    triggers a fresh complete scan: sampled members are accounted and
    supervision continues; a complete all-gone/empty scan records
    no-live-member-observed and keeps the group attached for later
    ticks (no _failure, no kill that tick, never a terminal detach on
    an empty snapshot); any inspection error or incomplete/truncated
    scan fails closed through sampling_failed and the Q1b cleanup
    path. A successful signal-0 probe with no usable sample likewise
    re-scans and fails closed if a live group still cannot be sampled.
    Linux retains fail-closed signal-0 EPERM behavior (runtime-
    unverified; see module docstring). This narrow treatment applies
    only to signal 0: a PermissionError from an actual
    killpg(SIGKILL) is never suppressed or cleared by a snapshot (Q1b),
    and prior failure reasons/cleanup_unconfirmed are sticky.
    """
    def __init__(self, *, group_limit_bytes, aggregate_limit_bytes, interval=0.05):
        self.group_limit = _positive(group_limit_bytes)
        self.aggregate_limit = _positive(aggregate_limit_bytes)
        if type(interval) not in (int, float) or not 0 < interval <= 10:
            raise ValueError("Invalid sampling interval.")
        self.interval = interval
        self._groups = {}
        self._lock = threading.Lock()
        self._sampling = threading.Lock()
        self._stop = threading.Event()
        self._failed = False
        self._failure_exc = None
        self._thread = None
        # Q9 close latch/outcome. _closed is latched promptly under
        # _lock at the start of the first close(); the cleanup pass is
        # serialized by _sampling and its outcome recorded once at
        # watchdog level so repeated closes make no new kill/scan
        # syscalls for the close pass (clean: no-op success;
        # unconfirmed: still SamplingUnavailable, even after finish()
        # pops the group).
        self._closed = False
        self._close_pass_done = False
        self._close_unconfirmed = False
        self._close_exc = None
        self._close_notes = ()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        # Inspect the exc tuple: exc[1] is the body exception, if any.
        # Always call close() so thread stop/kills are attempted. A body
        # exception (including BaseException such as KeyboardInterrupt)
        # remains primary; an ordinary cleanup Exception (including
        # SamplingUnavailable) from close() is attached to it via notes
        # and never replaces it. With no body exception, a cleanup
        # SamplingUnavailable propagates exactly as close() raises it.
        # BaseExceptions raised by close() itself (e.g. KeyboardInterrupt
        # / SystemExit) are not caught here as cleanup notes: only
        # ordinary Exception subclasses are noted, so such a close()
        # BaseException propagates (chained over the body exception).
        primary = exc[1] if len(exc) > 1 else None
        if primary is None:
            self.close()
            return False
        try:
            self.close()
        except Exception as cleanup_exc:
            noted = False
            with self._lock:
                snapshots = [(pgid, group.cleanup_unconfirmed,
                              group.cleanup_error, group.cleanup_exc)
                             for pgid, group in self._groups.items()]
            for pgid, unconfirmed, cleanup_error, cleanup_exc in snapshots:
                if unconfirmed:
                    detail = cleanup_error
                    if detail is None and cleanup_exc is not None:
                        detail = _cleanup_error_text(cleanup_exc)
                    if detail is None:
                        detail = _cleanup_error_text(cleanup_exc)
                    _add_note(primary, "Watchdog cleanup unconfirmed for pgid "
                              f"{pgid}: {detail}")
                    noted = True
            if not noted:
                cause = cleanup_exc.__cause__
                if isinstance(cause, OSError):
                    detail = (f"{type(cleanup_exc).__name__} from "
                              f"{type(cause).__name__}: errno={cause.errno} "
                              f"{cause.strerror or str(cause)}")
                elif cause is not None:
                    detail = (f"{type(cleanup_exc).__name__} from "
                              f"{type(cause).__name__}: {str(cause)[:120]}")
                elif isinstance(cleanup_exc, OSError):
                    detail = _cleanup_error_text(cleanup_exc)
                else:
                    detail = f"{type(cleanup_exc).__name__}: {str(cleanup_exc)[:120]}"
                _add_note(primary, f"Watchdog cleanup failed: {detail}")
        return False

    def start(self):
        if self._thread is not None or self._stop.is_set():
            raise RuntimeError("Watchdog cannot be restarted.")
        # Fail before the caller launches a process if sampling is unavailable.
        try:
            # The launcher may share a group with protected macOS processes.
            # Exercise enumeration and RSS on ourselves. Attached groups
            # always require a full sample, including every live member.
            pgid = os.getpgrp()
            sample = _samples((pgid,), probe_pid=os.getpid())
            if pgid not in sample:
                raise SamplingUnavailable("The current process cannot be sampled.")
        except Exception as exc:
            raise SamplingUnavailable("Process sampling is unavailable.") from exc
        self._thread = threading.Thread(target=self._work, name="flicker-resource-watchdog")
        self._thread.start()

    def _attempt_kill(self, pgid, group):
        """Attempt killpg for one group; never raise Exception. Return failure or None.

        Callers hold ``_sampling`` (the lifecycle serializer); ``_lock``
        is taken only briefly to identity-revalidate/reserve before the
        syscall and to record the outcome on the same group object
        after it. Reservation (``kill_reserved``) plus the still-
        registered identity prevents a legitimate finish()/same-PGID
        replacement from crossing validation-to-killpg; it cannot
        eliminate OS-level PGID reuse by external processes. Outcomes
        are monotonic per object: success sets ``kill_accepted``,
        ProcessLookupError sets ``group_absent`` (not accepted), and
        any other failure sets sticky ``cleanup_unconfirmed`` retaining
        the first diagnostic. Neither marker clears prior sticky state.
        A stale object (no longer registered as this pgid's group) is
        not signalled at all.
        """
        with self._lock:
            if self._groups.get(pgid) is not group:
                return None
            if group.kill_reserved:
                return None
            group.kill_reserved = True
        try:
            exc, accepted, absent = _kill_outcome(pgid)
        except BaseException:
            with self._lock:
                group.kill_reserved = False
            raise
        with self._lock:
            group.kill_reserved = False
            if accepted:
                group.kill_accepted = True
            if absent:
                group.group_absent = True
            if exc is not None:
                group.cleanup_unconfirmed = True
                if group.cleanup_exc is None:
                    group.cleanup_exc = exc
                    group.cleanup_error = _cleanup_error_text(exc)
        return exc

    def _failure(self, primary=None):
        # Preserve the sampling reason/primary error; attempt cleanup for
        # EVERY attached group even if one kill fails, record per-group,
        # and never let a cleanup exception escape (watchdog thread).
        # _failure_exc check-and-set is under _lock (first failure kept).
        with self._lock:
            if primary is not None and self._failure_exc is None:
                self._failure_exc = primary
            self._failed = True
            groups = list(self._groups.items())
            for _pgid, group in groups:
                if group.reason is None:
                    group.reason = "sampling_failed"
        errors = []
        # Serialize kill attempts through _sampling (never held with
        # _lock). Groups already accepted/absent are not re-signalled
        # here; their sticky state (if any) is preserved.
        with self._sampling:
            for pgid, group in groups:
                with self._lock:
                    if self._groups.get(pgid) is not group:
                        continue
                    if group.kill_accepted or group.group_absent:
                        continue
                exc = self._attempt_kill(pgid, group)
                if exc is not None:
                    errors.append(exc)
        return errors

    def _fresh_scan_rss(self, pgid):
        """Account one fresh Q7a scan. RSS int, or None to defer this tick.

        None means a complete all-gone/empty scan: the caller records
        no-live-member-observed and keeps the group attached (no
        _failure, no kill on this tick). Incomplete scans and non-ESRCH
        inspection errors raise SamplingUnavailable (fail closed into
        sampling_failed/Q1b cleanup in the caller).
        """
        try:
            evidence = _fresh_group_evidence(pgid)
        except Exception as exc:
            raise SamplingUnavailable(
                "A live process group could not be sampled.") from exc
        if not evidence.complete or evidence.errors:
            cause = evidence.errors[0] if evidence.errors else None
            if cause is None:
                cause = SamplingUnavailable("Process group scan is incomplete.")
            elif not isinstance(cause, BaseException):
                cause = SamplingUnavailable(str(cause))
            raise SamplingUnavailable(
                "A live process group could not be sampled.") from cause
        if evidence.sampled:
            if evidence.rss is None:
                raise SamplingUnavailable(
                    "A live process group could not be sampled.") from SamplingUnavailable(
                    "Process group scan reported a sampled member without RSS.")
            return evidence.rss
        return None

    def _probe_missing_sample(self, pgid):
        """Resolve a no-RSS tick via signal 0 (Q7a). RSS int or None (defer/gone).

        ProcessLookupError keeps the legacy gone path. On macOS only, a
        signal-0 PermissionError with errno exactly EPERM triggers a
        fresh complete scan instead of failing -- narrowly for this
        non-destructive probe only. A PermissionError with any other
        errno (including None) propagates fail-closed. Linux and other
        errors keep the prior fail-closed behavior (the exception
        propagates into sampling_failed). A successful probe with no
        usable sample re-scans on macOS and fails closed if a live
        group still cannot be sampled; off macOS it fails closed
        immediately, as before.
        """
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return None
        except PermissionError as exc:
            if sys.platform != "darwin" or exc.errno != errno.EPERM:
                raise
            return self._fresh_scan_rss(pgid)
        if sys.platform != "darwin":
            raise SamplingUnavailable("A live process group could not be sampled.")
        return self._fresh_scan_rss(pgid)

    def _sample_once(self):
        # Q9a finish-like discipline: _sampling serializes the round;
        # _lock is held only briefly to snapshot (pgid, group) pairs and
        # to commit revalidated results. Sampling, signal-0 probing and
        # fresh scans, and killpg all run outside _lock. A scan
        # exception propagates (releasing _sampling) with no partial
        # commit; the caller (worker/attach) commits the applicable
        # failure via _failure().
        with self._sampling:
            with self._lock:
                snapshot = tuple(self._groups.items())
                snapshot_reasons = {pgid: group.reason for pgid, group in snapshot}
            pgids = tuple(pgid for pgid, _group in snapshot)
            samples = _samples(pgids)
            results = {}
            for pgid, _group in snapshot:
                rss = samples.get(pgid)
                if rss is None and snapshot_reasons[pgid] is None:
                    # Q7a: signal-0 probe + (macOS) fresh complete scan.
                    # None defers this tick with the group kept attached;
                    # an int is accounted exactly like a primary sample.
                    # Runs outside _lock; the result is dropped at commit
                    # if this exact group object is no longer registered.
                    rss = self._probe_missing_sample(pgid)
                results[pgid] = rss
            to_kill = []
            with self._lock:
                # Revalidate identity before any accounting/mutation,
                # limit decision, or kill-target selection. Stale
                # results are dropped completely (no count/peak/
                # aggregate/reason/flag/kill); groups attached after
                # the snapshot are not in this round. Aggregate is
                # recomputed from revalidated members only, and
                # samples/peaks/limits commit together here.
                revalidated = [(pgid, group) for pgid, group in snapshot
                               if self._groups.get(pgid) is group]
                total = sum(results.get(pgid) or 0 for pgid, _group in revalidated)
                for pgid, group in revalidated:
                    rss = results.get(pgid)
                    if rss is not None:
                        group.samples += 1
                        group.peak = max(group.peak, rss)
                        group.no_live_member_observed = False
                    elif group.reason is None:
                        group.no_live_member_observed = True
                    group.aggregate_peak = max(group.aggregate_peak, total)
                    if group.reason is None and rss is not None and rss > group.limit:
                        group.reason = "group_limit"
                        to_kill.append((pgid, group))
                if total > self.aggregate_limit:
                    for pgid, group in revalidated:
                        if group.reason is None:
                            group.reason = "aggregate_limit"
                            to_kill.append((pgid, group))
                        elif (pgid, group) not in to_kill and not (
                                group.kill_accepted or group.group_absent):
                            # Affected by the aggregate limit even though an
                            # earlier reason is primary: retry cleanup so a
                            # previously unconfirmed group is re-attempted
                            # (never re-signalled once accepted/absent).
                            to_kill.append((pgid, group))
            # Kills run outside _lock (identity is reserved/revalidated
            # inside _attempt_kill immediately before killpg) but inside
            # _sampling, so finish()/replacement cannot cross the
            # validation-to-kill boundary. A failed kill retains the
            # primary group_limit/aggregate_limit reason and sets
            # cleanup_unconfirmed; _sample_once does not raise for it.
            for pgid, group in to_kill:
                if group.kill_accepted or group.group_absent:
                    continue
                self._attempt_kill(pgid, group)

    def _work(self):
        while not self._stop.wait(self.interval):
            try:
                self._sample_once()
            except Exception as exc:
                self._failure(exc)
                return

    def ready(self):
        with self._lock:
            if (self._thread is None or not self._thread.is_alive()
                    or self._stop.is_set() or self._failed or self._closed):
                raise SamplingUnavailable("The watchdog is unavailable.")

    def attach(self, pgid):
        self.ready()
        if type(pgid) is not int or pgid <= 1 or pgid == os.getpgrp():
            raise ValueError("A separate process-group leader is required.")
        try:
            if os.getpgid(pgid) != pgid:
                raise ValueError("The process must start a new session.")
        except ProcessLookupError:
            raise SamplingUnavailable("The process exited before attachment.") from None
        with self._lock:
            if (self._thread is None or not self._thread.is_alive()
                    or self._stop.is_set() or self._failed or self._closed):
                raise SamplingUnavailable("The watchdog is unavailable.")
            if pgid in self._groups:
                # Same-PGID attach rejects while the current object is
                # registered or reserved (registration needs only this
                # brief _lock, never _sampling, so a different PGID can
                # register during a blocked scan; its sampling waits).
                raise ValueError("Process group is already attached.")
            self._groups[pgid] = _Group(self.group_limit)
        try:
            self._sample_once()
        except Exception as exc:
            cleanup_errors = self._failure(exc)
            try:
                self.finish(pgid)
            except Exception:
                pass
            error = SamplingUnavailable("Process sampling failed.")
            for cleanup_exc in cleanup_errors:
                _add_note(error, "Cleanup unconfirmed for attached group: "
                          + _cleanup_error_text(cleanup_exc))
            raise error from exc

    def check(self, pgid):
        # Q9a: reads last committed state only, under a brief _lock.
        # An in-progress _sample_once scan (holding _sampling, not
        # _lock) neither blocks this check nor creates a new failure:
        # committed limit -> ResourceExceeded below; committed
        # sampling failure / unconfirmed cleanup / closed watchdog /
        # no successful sample -> SamplingUnavailable; otherwise the
        # last committed healthy result (no freshness guarantee).
        with self._lock:
            group = self._groups.get(pgid)
            if group is None:
                raise SamplingUnavailable("A current process sample is unavailable.")
            if self._failed or group.reason == "sampling_failed" or not group.samples:
                raise SamplingUnavailable(
                    "A current process sample is unavailable.") from self._failure_exc
            if group.cleanup_unconfirmed:
                raise SamplingUnavailable(
                    "Process group cleanup is unconfirmed.") from group.cleanup_exc
            if self._closed:
                raise SamplingUnavailable(
                    "The watchdog is closed.") from self._close_exc
            if group.reason is not None:
                raise ResourceExceeded("The sampled memory limit was exceeded.")

    def finish(self, pgid):
        """Detach a group after the owner terminated/reaped it; return its receipt.

        Q8a limitation (non-macOS): On macOS, finish() performs a fresh process-group scan before clean completion. On non-macOS, it detaches without a fresh scan or kill attempt and relies on the caller having terminated and reaped the managed child. A completed receipt does not establish that descendants have exited; descendants missed by sampling are not detected at finish.

        Linux resource-watchdog behavior, including sampling and finish(), is runtime-unverified in this campaign. No Linux runner has executed the suite here; Linux is not qualified by these results.

        On non-macOS, ``completed`` is allowed only under that caller
        contract with at least one prior successful sample, no prior
        failure reason, and ``cleanup_unconfirmed`` False. A sticky
        prior reason is preserved unchanged, and sticky
        ``cleanup_unconfirmed`` (with its ``cleanup_error``) is never
        upgraded to a clean completion: with no prior reason it yields
        ``unobserved``, mirroring the macOS complete-empty handling in
        ``_validate_finish_scan``. That guard is the only non-macOS
        receipt-mapping change for Q8a; no scan or kill attempt is
        added on the clean pop (or elsewhere on this branch).

        Q7a validation (macOS): before any clean completion is
        reported, finish() takes a fresh complete scan while the group
        stays REGISTERED in ``_groups``. Lock order matches
        ``_sample_once`` (``_sampling`` before ``_lock``): the pgid is
        looked up under a brief ``_lock`` (unknown/duplicate/wrong-type
        pgids raise ValueError), ``_sampling`` is acquired, identity is
        re-validated under a brief ``_lock``, and the scan runs without
        holding ``_lock`` -- so a duplicate attach of the same pgid is
        refused while the scan is in progress and sampling/check/close
        never observe a half-detached group. The group is popped under
        ``_lock`` only at the terminal decision, after any required
        kill attempt. On a sampled live member (with or without RSS) or
        a failed/incomplete/error scan, finish() attempts the Q1b
        ``killpg(SIGKILL)`` cleanup via ``_attempt_kill`` (outside
        ``_lock``), keeps the trigger reason (``group_limit`` if over
        the limit else ``sampling_failed``; a prior sticky reason
        wins), and records sticky cleanup_unconfirmed on kill failure;
        such a finish never reports ``completed``. A complete
        empty/all-gone scan may finish ``completed`` only with at least
        one prior successful sample and no prior sticky failure
        reason/cleanup_unconfirmed, otherwise ``unobserved`` (a prior
        reason stays sticky). Prior failure reasons and
        cleanup_unconfirmed are never cleared by a later scan. Off
        macOS there is no evidence hook (Linux is runtime-unverified
        for these transitions) and the pop is serialized through
        ``_sampling`` with identity revalidation (still no scan/kill
        on this branch), subject to the Q8a cleanup_unconfirmed guard
        above. The scan is not atomic proof; see the module docstring
        race disclosure.
        """
        if sys.platform != "darwin":
            with self._lock:
                group = self._groups.get(pgid) if type(pgid) is int else None
            if group is None:
                raise ValueError("Unknown process group.")
            with self._sampling:
                with self._lock:
                    if self._groups.get(pgid) is not group:
                        raise ValueError("Unknown process group.")
                    del self._groups[pgid]
                    # Q8a minimal guard (no scan/kill added on this branch):
                    # sticky cleanup_unconfirmed with no prior reason must
                    # never be upgraded to "completed"; mirror the macOS
                    # complete-empty handling ("unobserved") in
                    # _validate_finish_scan. Prior reasons stay sticky.
                    if group.reason is not None:
                        reason = group.reason
                    elif group.cleanup_unconfirmed:
                        reason = "unobserved"
                    elif group.samples:
                        reason = "completed"
                    else:
                        reason = "unobserved"
                    return ResourceReceipt(pgid, group.peak, group.aggregate_peak, group.limit,
                                           self.aggregate_limit, reason,
                                           group.samples, group.cleanup_unconfirmed, group.cleanup_error)
        with self._lock:
            group = self._groups.get(pgid) if type(pgid) is int else None
        if group is None:
            raise ValueError("Unknown process group.")
        with self._sampling:
            with self._lock:
                if self._groups.get(pgid) is not group:
                    raise ValueError("Unknown process group.")
            if self._validate_finish_scan(pgid, group):
                self._attempt_kill(pgid, group)
            with self._lock:
                if self._groups.get(pgid) is not group:
                    raise ValueError("Unknown process group.")
                del self._groups[pgid]
                return ResourceReceipt(pgid, group.peak, group.aggregate_peak, group.limit,
                                       self.aggregate_limit,
                                       group.reason or ("completed" if group.samples else "unobserved"),
                                       group.samples, group.cleanup_unconfirmed, group.cleanup_error)

    def _validate_finish_scan(self, pgid, group):
        """Apply one fresh complete scan to a still-registered group (Q7a finish).

        The caller holds ``_sampling`` but not ``_lock``; the scan
        itself runs unlocked and only brief ``_lock`` sections mutate
        the group. Returns True when a Q1b kill attempt is required
        (sampled live member or failed/incomplete/error scan), False
        for a complete empty/all-gone scan. A sampled live member is
        accounted (samples/peak) when RSS is present before the
        verdict; prior reasons and cleanup_unconfirmed are sticky.
        """
        try:
            evidence = _fresh_group_evidence(pgid)
        except Exception as exc:
            evidence = _GroupEvidence(False, None, 0, 0, (exc,))
        if evidence.complete and not evidence.errors and evidence.sampled:
            with self._lock:
                if self._groups.get(pgid) is group:
                    if evidence.rss is not None:
                        group.samples += 1
                        group.peak = max(group.peak, evidence.rss)
                    group.no_live_member_observed = False
                    if group.reason is None:
                        group.reason = ("group_limit"
                                        if evidence.rss is not None and evidence.rss > group.limit
                                        else "sampling_failed")
            return True
        if evidence.complete and not evidence.errors:
            # Complete empty/all-gone: receipt builder yields completed
            # only if a prior successful sample exists and no sticky
            # state is present, else unobserved. Prior reason/cleanup
            # state is left untouched (sticky).
            with self._lock:
                if self._groups.get(pgid) is group:
                    group.no_live_member_observed = True
                    if group.reason is None and group.cleanup_unconfirmed:
                        group.reason = "unobserved"
            return False
        # Failed, incomplete, or error scan: never clean completion.
        with self._lock:
            if self._groups.get(pgid) is group and group.reason is None:
                group.reason = "sampling_failed"
        return True

    def close(self):
        # Q9: latch closed promptly under a brief _lock (attach/check
        # fail from committed state while a scan is still in
        # progress), stop the worker, and join it outside locks --
        # never join while holding a lock the worker needs. Then, under
        # _sampling, run exactly one cleanup pass over still-registered
        # groups and record the pass outcome at watchdog level.
        # Groups are retained after close so finish() stays callable;
        # a closed watchdog rejects attaches (ready()/attach recheck).
        #
        # Repeated close(): after a clean first pass, later closes and
        # exit-after-explicit-close are no-op successes with zero new
        # kill/scan syscalls for the close pass. After an unconfirmed
        # first pass, later closes make zero new kill syscalls and
        # still raise SamplingUnavailable (chained from the first
        # cleanup error, with notes for other groups), including after
        # finish() pops the group. Repeated close does not re-signal
        # or prove termination; a descendant surviving/appearing after
        # an accepted signal remains a limitation. __exit__ preserves
        # a body primary and notes this failure (F1).
        with self._lock:
            self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None and threading.current_thread() is not thread:
            thread.join()
        with self._sampling:
            with self._lock:
                if self._close_pass_done:
                    unconfirmed = self._close_unconfirmed
                    first_exc = self._close_exc
                    notes = self._close_notes
                else:
                    unconfirmed = None  # sentinel: run the first pass below
            if unconfirmed is None:
                with self._lock:
                    groups = list(self._groups.items())
                    for _pgid, group in groups:
                        if group.reason is None:
                            group.reason = "watchdog_closed"
                for pgid, group in groups:
                    with self._lock:
                        if self._groups.get(pgid) is not group:
                            continue
                        if group.kill_accepted or group.group_absent:
                            continue
                    # Attempt SIGKILL only for groups not already
                    # accepted/absent; a snapshot never suppresses an
                    # actual first-attempt failure (Q7a/Q1b). _sampling
                    # (held here) plus _attempt_kill reservation
                    # serialize this attempt.
                    self._attempt_kill(pgid, group)
                with self._lock:
                    still = [(pgid, group) for pgid, group in groups
                             if self._groups.get(pgid) is group
                             and group.cleanup_unconfirmed]
                    self._close_pass_done = True
                    if still:
                        self._close_unconfirmed = True
                        first_exc = None
                        notes_list = []
                        for pgid, group in still:
                            if group.cleanup_exc is not None:
                                if first_exc is None:
                                    first_exc = group.cleanup_exc
                                else:
                                    notes_list.append(
                                        f"Cleanup unconfirmed for pgid {pgid}: "
                                        + _cleanup_error_text(group.cleanup_exc))
                            elif group.cleanup_error is not None and first_exc is not None:
                                notes_list.append(
                                    f"Cleanup unconfirmed for pgid {pgid}: "
                                    + group.cleanup_error)
                        if first_exc is None:
                            first_exc = SamplingUnavailable(
                                "Process group cleanup is unconfirmed.")
                        self._close_exc = first_exc
                        self._close_notes = tuple(notes_list)
                        unconfirmed = True
                        notes = self._close_notes
                    else:
                        self._close_unconfirmed = False
                        self._close_exc = None
                        self._close_notes = ()
                        unconfirmed = False
                        notes = ()
            if unconfirmed:
                error = SamplingUnavailable("Process group cleanup is unconfirmed.")
                for note in notes:
                    _add_note(error, note)
                raise error from first_exc
