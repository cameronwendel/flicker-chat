"""Offline clean-venv source smoke check (no Docker, no installs, no network).

Creates a ``python -I -B -m venv --without-pip`` in a temporary directory, stages a
copy of the ``flicker_chat`` package and a focused offline test subset
*outside* the repository, then runs the staged code with that venv's python
under ``-I -B`` with a temporary HOME/TMPDIR and no PYTHONPATH reliance.

Deliberate limits (do not over-claim from a passing run):

* source smoke is not package-install proof -- nothing is built, installed,
  or fetched; there is no pip in the venv and no install step at all.
* Linux unverified -- Linux is only verified by an actual run on a real
  Linux runner; ``report["platform"]`` says where this run happened.
* trusted != sandbox -- network prevention here is by construction (no
  installs, stdlib-only imports, focused tests that mock transports), not
  OS sandboxing.
* sampled != ceiling -- the focused subset is a sample, not a coverage
  ceiling for the whole suite.
* startup baseline -- the primary import probe snapshots the non-stdlib
  modules already loaded at interpreter startup *before* importing the
  exact imported roots in ``IMPORT_MODULES`` (``flicker_chat``,
  ``flicker_chat.native_runtime``, ``flicker_chat.trusted_workspace``,
  ``flicker_chat.providers``) -- only those roots, not the whole staged
  package. Those baseline modules are reported separately (names and
  origins) from imports attributable to importing those exact roots, and
  are excluded only when an origin proves they sit outside the staged
  tree and outside the clean venv. A baseline name alone never proves
  importing those exact roots does not use that module.
* startup-isolated probe -- a second probe imports the same exact
  imported roots under ``python -S``. ``-S`` disables the ``site``
  module, hence ``sitecustomize``/``usercustomize`` do not load and no
  startup module needs (or gets) a baseline exclusion: any non-stdlib
  module present after importing those exact roots, or an import that
  fails without site packages on ``sys.path``, fails closed. This is
  what stops a dependency of those exact roots preloaded by a
  hostile/disabled-on-purpose host ``sitecustomize`` from silently
  passing as a baseline exclusion. (Under ``-S`` the venv
  is not detected -- ``sys.prefix == sys.base_prefix`` -- so this probe
  does not assert ``in_venv``; the primary probe proves the venv.)
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

IMPORT_MODULES = (
    "flicker_chat",
    "flicker_chat.native_runtime",
    "flicker_chat.trusted_workspace",
    "flicker_chat.providers",
)

HOST_SITE_MODULE_NAMES = frozenset({"sitecustomize", "usercustomize"})

FOCUSED_TEST_MODULES = (
    "test_native_runtime",
    "test_trusted_workspace",
    "test_providers",
)
FOCUSED_TEST_FILES = tuple(name + ".py" for name in FOCUSED_TEST_MODULES)

LIMITATIONS = (
    "source smoke is not package-install proof",
    "Linux unverified without a real Linux runner (see report platform)",
    "trusted != sandbox; network prevention is by construction, not OS sandboxing",
    "sampled != ceiling; the focused subset is a sample, not full coverage",
    "no network or package installation is attempted",
)

_OUTPUT_TAIL = 2000
_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")
_RAN_RE = re.compile(r"Ran (\d+) tests?")
_COUNT_RE = re.compile(r"(failures|errors|skipped)=(\d+)")


def default_repo_root():
    return Path(__file__).resolve().parent.parent


def _default_runner(argv, *, cwd=None, env=None, timeout=None):
    return subprocess.run(
        [str(part) for part in argv],
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        timeout=timeout,
        capture_output=True,
        text=True,
        check=False,
    )


def _invoke(runner, argv, *, cwd=None, env=None, timeout=None):
    """Run via the runner seam; launch failures become failed results."""
    try:
        return runner(argv, cwd=cwd, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, returncode=124, stdout="", stderr="timeout")
    except OSError:
        return subprocess.CompletedProcess(argv, returncode=127, stdout="", stderr="launch_failed")


def _text(result, attr):
    value = getattr(result, attr, "")
    return value if isinstance(value, str) else ""


def _tail(result):
    combined = _text(result, "stdout") + _text(result, "stderr")
    return combined[-_OUTPUT_TAIL:]


def venv_create_command(python_exe, venv_dir):
    return [str(python_exe), "-I", "-B", "-m", "venv", "--without-pip", str(venv_dir)]


def venv_python_path(venv_dir):
    venv_dir = Path(venv_dir)
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def clean_env(*, home, tmpdir, base_env=None):
    """Allowlisted child environment: temp HOME/TMPDIR, no PYTHONPATH/secrets."""
    base = os.environ if base_env is None else base_env
    env = {
        "HOME": str(home),
        "TMPDIR": str(tmpdir),
        "PATH": base.get("PATH") or os.defpath,
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LANG": base.get("LANG") or "C.UTF-8",
    }
    if sys.platform == "win32" and base.get("SystemRoot"):
        env["SystemRoot"] = base["SystemRoot"]
    return env


def _is_path_under(path, root):
    if not isinstance(path, str) or not isinstance(root, str) or not root:
        return False
    try:
        return Path(os.path.realpath(path)).is_relative_to(
            Path(os.path.realpath(root)))
    except (OSError, ValueError):
        return False


def classify_extra_modules(extra_origins, *, base_prefix=None, prefix=None,
                           cwd=None):
    """Split extra top-level modules into (failing, host_site) by origin.

    A ``sitecustomize``/``usercustomize`` counts as a host-site module only
    when its ``__file__`` resolves under the base interpreter prefix, outside
    both the clean venv prefix (when distinct) and the staged tree (cwd).
    Every other extra module -- including a site-customization name resolved
    inside the venv or the staged tree -- remains a failure.
    """
    failing = []
    host = []
    if not isinstance(extra_origins, dict):
        return failing, host
    distinct_prefix = bool(
        isinstance(prefix, str) and isinstance(base_prefix, str) and prefix
        and base_prefix
        and os.path.realpath(prefix) != os.path.realpath(base_prefix))
    for name in sorted(extra_origins):
        origin = extra_origins[name]
        if (
            name in HOST_SITE_MODULE_NAMES
            and isinstance(origin, str)
            and _is_path_under(origin, base_prefix)
            and not _is_path_under(origin, cwd)
            and not (distinct_prefix and _is_path_under(origin, prefix))
        ):
            host.append(name)
        else:
            failing.append(name)
    return failing, host


def classify_startup_baseline(baseline_origins, *, base_prefix=None,
                              prefix=None, cwd=None):
    """Split pre-import startup modules into (failing, excluded) by origin.

    A baseline module is excluded only when its origin is a path that
    resolves outside both the staged tree (cwd) and -- when the venv
    prefix is distinct from the base prefix -- the clean venv prefix.
    Origin-less modules fail: without an origin there is no proof the
    module did not come from the staged tree. Exclusion here only means
    "loaded before importing the exact roots in ``IMPORT_MODULES`` in
    the primary probe"; the startup-isolated (-S) probe separately
    decides whether importing those exact roots itself imports the
    module.
    """
    failing = []
    excluded = []
    if not isinstance(baseline_origins, dict):
        return failing, excluded
    distinct_prefix = bool(
        isinstance(prefix, str) and isinstance(base_prefix, str) and prefix
        and base_prefix
        and os.path.realpath(prefix) != os.path.realpath(base_prefix))
    for name in sorted(baseline_origins):
        origin = baseline_origins[name]
        if (
            isinstance(origin, str)
            and not _is_path_under(origin, cwd)
            and not (distinct_prefix and _is_path_under(origin, prefix))
        ):
            excluded.append(name)
        else:
            failing.append(name)
    return failing, excluded


def _import_snippet():
    # Baseline first: the only imports before the snapshot are stdlib
    # (importlib/json/os/sys), so the snapshot is exactly what interpreter
    # startup (site/sitecustomize) loaded -- it is not circular and it
    # precedes both the cwd insertion and any import of the exact
    # imported roots below.
    modules = repr(list(IMPORT_MODULES))
    return "\n".join([
        "import importlib,json,os,sys",
        "baseline=sorted({n.split('.')[0] for n in list(sys.modules)}"
        "-set(sys.stdlib_module_names)-{'flicker_chat','__main__'})",
        "borigins={}",
        "for _n in baseline:",
        "    _m=sys.modules.get(_n)",
        "    _f=getattr(_m,'__file__',None)",
        "    borigins[_n]=os.path.realpath(_f) if isinstance(_f,str) else None",
        "sys.path.insert(0,os.getcwd())",
        f"mods={modules}",
        "[importlib.import_module(m) for m in mods]",
        "extra=sorted({n.split('.')[0] for n in list(sys.modules)}"
        "-set(sys.stdlib_module_names)-{'flicker_chat','__main__'})",
        "origins={}",
        "for _n in extra:",
        "    _m=sys.modules.get(_n)",
        "    _f=getattr(_m,'__file__',None)",
        "    origins[_n]=os.path.realpath(_f) if isinstance(_f,str) else None",
        "print(json.dumps({'imported':mods,"
        "'in_venv':sys.prefix!=sys.base_prefix,"
        "'base_prefix':sys.base_prefix,'prefix':sys.prefix,"
        "'cwd':os.getcwd(),'extra_modules':extra,"
        "'extra_module_origins':origins,"
        "'startup_baseline_modules':baseline,"
        "'startup_baseline_module_origins':borigins,"
        "'version':list(sys.version_info[:2])}))",
    ])


def isolated_module_command(python_exe, module, *args):
    """Venv command under -I -B that finds the staged tree via cwd, not PYTHONPATH.

    ``-I`` removes cwd/script dir from sys.path and ignores PYTHONPATH, so the
    bootstrap inserts ``os.getcwd()`` (the staging root) explicitly.
    """
    argv_repr = repr([module, *args])
    snippet = (
        "import os,runpy,sys;"
        "sys.path.insert(0,os.getcwd());"
        f"sys.argv={argv_repr};"
        f"runpy.run_module({module!r},run_name='__main__',alter_sys=False)"
    )
    return [str(python_exe), "-I", "-B", "-c", snippet]


def isolated_import_command(python_exe):
    return [str(python_exe), "-I", "-B", "-c", _import_snippet()]


def startup_isolated_import_command(python_exe):
    """Import probe with site disabled (``-S``), hence no sitecustomize.

    This is the anti-gameability probe: a third-party module that a host
    ``sitecustomize`` preloads (and importing the exact roots in
    ``IMPORT_MODULES`` then imports) is a baseline exclusion in the
    primary probe, but here it is not preloaded -- importing those
    exact roots either fails (site-packages are not on ``sys.path``) or
    leaves the module as a non-stdlib extra. Either way the isolated
    parse fails. Note ``-S`` also disables venv detection,
    so ``sys.prefix == sys.base_prefix`` here; ``in_venv`` is therefore
    not required of this probe (the primary probe proves the venv).
    """
    return [str(python_exe), "-S", "-I", "-B", "-c", _import_snippet()]


def stage_source(repo_root, staging_root):
    """Copy package + focused tests to staging. Returns staged file count.

    Only named trees are copied, so ``.data/``, ``.git/`` and bytecode caches
    in the repo are never read into the staging area.
    """
    repo_root = Path(repo_root)
    staging_root = Path(staging_root)
    package_src = repo_root / "flicker_chat"
    if not package_src.is_dir():
        raise FileNotFoundError("flicker_chat package missing")
    staging_root.mkdir(parents=True, exist_ok=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.py[cod]", ".DS_Store")
    shutil.copytree(package_src, staging_root / "flicker_chat", ignore=ignore)
    staged = sum(1 for p in (staging_root / "flicker_chat").rglob("*") if p.is_file())

    tests_src = repo_root / "tests"
    tests_dst = staging_root / "tests"
    tests_dst.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", *FOCUSED_TEST_FILES):
        src = tests_src / name
        if not src.is_file():
            raise FileNotFoundError(f"focused test file missing: {name}")
        shutil.copy2(src, tests_dst / name)
        staged += 1

    return staged


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_repo_state(repo_root, *, runner=None, timeout=30):
    """Read-only repo fingerprint: git status text + GPT_review.md hash.

    Only the existence of a top-level ``.data`` entry is noted; its contents
    are never listed or read.
    """
    runner = runner or _default_runner
    repo_root = Path(repo_root)
    gpt = repo_root / "GPT_review.md"
    try:
        gpt_hash = _sha256(gpt) if gpt.is_file() else None
    except OSError:
        gpt_hash = None
    git_available = False
    git_status = None
    result = _invoke(
        runner,
        ["git", "-C", str(repo_root), "status", "--porcelain=v1",
         "--untracked-files=all"],
        timeout=timeout,
    )
    if getattr(result, "returncode", None) == 0:
        git_available = True
        git_status = _text(result, "stdout")
    return {
        "git_available": git_available,
        "git_status": git_status,
        "gpt_review_sha256": gpt_hash,
        "data_dir_present": (repo_root / ".data").exists(),
    }


def _repo_unchanged(before, after):
    return (
        before.get("git_status") == after.get("git_status")
        and before.get("gpt_review_sha256") == after.get("gpt_review_sha256")
        and before.get("data_dir_present") == after.get("data_dir_present")
    )


def parse_doctor_output(stdout, exit_code):
    """Classify native_runtime doctor output. Exit 2 is blocked, never passed."""
    failed = {"status": "failed", "reason": "doctor_output_invalid",
              "platform": None, "exit_code": exit_code, "checks": {}}
    lines = [line for line in (stdout or "").splitlines() if line.strip()]
    if not lines:
        return failed
    try:
        data = json.loads(lines[-1])
    except ValueError:
        return failed
    if not isinstance(data, dict) or data.get("status") not in ("passed", "blocked"):
        return failed
    checks = {}
    raw_checks = data.get("checks")
    if isinstance(raw_checks, dict):
        for name, ok in raw_checks.items():
            if isinstance(name, str) and _CODE_RE.fullmatch(name) and isinstance(ok, bool):
                checks[name] = ok
    reason = data.get("reason") if isinstance(data.get("reason"), str) else None
    platform = data.get("platform") if isinstance(data.get("platform"), str) else None
    if exit_code == 0 and data["status"] == "passed":
        status = "passed"
    elif exit_code == 2 and data["status"] == "blocked":
        status = "blocked"
    else:
        return {"status": "failed", "reason": "doctor_exit_mismatch",
                "platform": platform, "exit_code": exit_code, "checks": checks}
    return {"status": status, "reason": reason, "platform": platform,
            "exit_code": exit_code, "checks": checks}


def parse_unittest_output(stdout, stderr, exit_code):
    combined = (stdout or "") + (stderr or "")
    match = _RAN_RE.search(combined)
    ran = int(match.group(1)) if match else None
    counts = {"failures": 0, "errors": 0, "skipped": 0}
    for name, value in _COUNT_RE.findall(combined):
        counts[name] = int(value)
    passed = exit_code == 0 and ran is not None
    return {"tests_run": ran, "passed": passed, **counts}


def parse_import_output(stdout, exit_code, *, isolated=False):
    """Parse one import-probe payload.

    Primary mode (default): extras that were already in the pre-import
    startup baseline are classified by origin (outside staged tree and
    distinct venv prefix) and reported as startup-baseline modules,
    distinctly from ``host_site_modules``; newly imported extras keep
    the origin-based host-site classification. Legacy payloads without
    a baseline key keep the previous conservative behaviour.

    Isolated mode (the ``-S`` probe): site/sitecustomize never loaded,
    so there is nothing to exclude -- every non-stdlib extra fails, no
    host-site exemption applies, and ``in_venv`` is not required (``-S``
    disables venv detection). The baseline is still reported, but it
    excuses nothing, so baseline capture cannot become circular here:
    every baseline name counts as failing and gates the pass, even if a
    payload omits the name from ``extra_module_origins``. Both probes
    import only the exact roots in ``IMPORT_MODULES``; neither says
    anything about modules that only other staged code (not those
    roots) would import.
    """
    lines = [line for line in (stdout or "").splitlines() if line.strip()]
    data = None
    if lines:
        try:
            data = json.loads(lines[-1])
        except ValueError:
            data = None
    empty_baseline = {
        "startup_baseline_modules": [],
        "startup_baseline_module_count": 0,
        "startup_baseline_module_origins": {},
        "startup_baseline_excluded_modules": [],
        "startup_baseline_excluded_module_count": 0,
        "startup_baseline_excluded_module_origins": {},
        "startup_baseline_failing_modules": [],
    }
    if not isinstance(data, dict):
        invalid = {"passed": False, "reason": "import_output_invalid"}
        invalid.update(empty_baseline)
        return invalid
    imported = data.get("imported")
    origins = data.get("extra_module_origins")
    raw_baseline = data.get("startup_baseline_module_origins")
    has_baseline = isinstance(raw_baseline, dict)
    baseline_origins = {}
    if has_baseline:
        for name, origin in raw_baseline.items():
            if isinstance(name, str):
                baseline_origins[name] = origin if isinstance(origin, str) else None
    baseline_excluded = []
    baseline_failing = []
    if isinstance(origins, dict):
        clean_origins = {
            name: (origin if isinstance(origin, str) else None)
            for name, origin in origins.items() if isinstance(name, str)
        }
        if isolated:
            # No baseline exclusion under -S: baseline names are failing
            # names, and they join the failing set even when a payload
            # lists them only in the baseline (not in the extras), so
            # ``passed`` can never be true alongside a non-empty
            # ``startup_baseline_failing_modules``.
            failing = sorted(set(clean_origins) | set(baseline_origins))
            host = []
            baseline_failing = sorted(baseline_origins)
        else:
            new_origins = {name: origin for name, origin in clean_origins.items()
                           if name not in baseline_origins}
            failing_new, host_new = classify_extra_modules(
                new_origins,
                base_prefix=data.get("base_prefix"),
                prefix=data.get("prefix"),
                cwd=data.get("cwd"),
            )
            baseline_failing, baseline_excluded = classify_startup_baseline(
                baseline_origins,
                base_prefix=data.get("base_prefix"),
                prefix=data.get("prefix"),
                cwd=data.get("cwd"),
            )
            # A baseline sitecustomize/usercustomize only counts as a
            # host-site module under the same origin rules as before
            # (under base_prefix, outside venv/staged); other excluded
            # baseline modules are reported as baseline, not host-site.
            baseline_host_candidates = {
                name: baseline_origins[name]
                for name in baseline_excluded
                if name in HOST_SITE_MODULE_NAMES
            }
            _bf, host_from_baseline = classify_extra_modules(
                baseline_host_candidates,
                base_prefix=data.get("base_prefix"),
                prefix=data.get("prefix"),
                cwd=data.get("cwd"),
            )
            failing = sorted(set(failing_new) | set(baseline_failing))
            host = sorted(set(host_new) | set(host_from_baseline))
        origins = clean_origins
    elif isinstance(data.get("non_stdlib_imports"), list):
        # Legacy probe without origins: stay conservative -- nothing counts
        # as a host-site module, so a bare ``sitecustomize`` still fails.
        failing = [name for name in data["non_stdlib_imports"]
                   if isinstance(name, str)]
        host = []
        origins = {}
        if isolated and has_baseline:
            baseline_failing = sorted(baseline_origins)
            failing = sorted(set(failing) | set(baseline_failing))
    else:
        failing, host, origins = None, [], {}
        if isolated and has_baseline:
            baseline_failing = sorted(baseline_origins)
    host_source = dict(baseline_origins)
    if isinstance(origins, dict):
        host_source.update(origins)
    host_origins = {name: host_source.get(name) for name in host}
    passed = (
        exit_code == 0
        and imported == list(IMPORT_MODULES)
        and failing == []
        and not baseline_failing
        and (isolated or data.get("in_venv") is True)
    )
    result = {
        "passed": passed,
        "imported": imported if isinstance(imported, list) else [],
        "in_venv": data.get("in_venv") is True,
        "non_stdlib_imports": failing,
        "host_site_modules": host,
        "host_site_module_count": len(host),
        "host_site_module_origins": host_origins,
        "extra_module_origins": origins if isinstance(origins, dict) else {},
        "version": data.get("version"),
    }
    result.update({
        "startup_baseline_modules": sorted(baseline_origins) if has_baseline else [],
        "startup_baseline_module_count": (
            len(baseline_origins) if has_baseline else 0),
        "startup_baseline_module_origins": baseline_origins,
        "startup_baseline_excluded_modules": baseline_excluded,
        "startup_baseline_excluded_module_count": len(baseline_excluded),
        "startup_baseline_excluded_module_origins": {
            name: baseline_origins.get(name) for name in baseline_excluded},
        "startup_baseline_failing_modules": baseline_failing,
    })
    return result


def combine_import_summaries(primary, isolated):
    """Merge primary + startup-isolated parses into the report summary.

    Both probes must pass, and neither probe's failing baseline may be
    non-empty: an isolated parse reporting ``passed`` alongside a
    non-empty ``startup_baseline_failing_modules`` is contradictory and
    fails closed here too (the parse itself already gates on it).
    ``preloaded_project_dependencies`` names the gameability case
    explicitly: modules the primary probe excluded as startup baseline
    that importing the exact roots in ``IMPORT_MODULES`` nevertheless
    imports when site/sitecustomize is disabled. Isolated-probe fields
    are surfaced under distinct ``isolated_*`` keys (including
    ``isolated_reason`` and the isolated baseline-failing list) so an
    isolated failure is never hidden behind the primary summary.
    """
    combined = dict(primary) if isinstance(primary, dict) else {}
    isolated = isolated if isinstance(isolated, dict) else {}
    primary_failing = (
        primary.get("non_stdlib_imports") if isinstance(primary, dict)
        else None)
    isolated_failing = isolated.get("non_stdlib_imports")
    primary_baseline_raw = (
        primary.get("startup_baseline_failing_modules")
        if isinstance(primary, dict) else None)
    primary_baseline_failing = (
        primary_baseline_raw if isinstance(primary_baseline_raw, list)
        else None)
    isolated_baseline_raw = isolated.get("startup_baseline_failing_modules")
    isolated_baseline_failing = (
        isolated_baseline_raw if isinstance(isolated_baseline_raw, list)
        else [])
    isolated_failing_all = sorted(
        {name for name in (isolated_failing or []) if isinstance(name, str)}
        | {name for name in isolated_baseline_failing
           if isinstance(name, str)})
    failing = sorted(
        {name for name in (primary_failing or []) if isinstance(name, str)}
        | {name for name in (primary_baseline_failing or [])
           if isinstance(name, str)}
        | set(isolated_failing_all))
    if primary_failing is None and not failing:
        failing = None
    baseline_excluded = combined.get("startup_baseline_excluded_modules") or []
    preloaded = sorted(
        set(isolated_failing_all)
        & {name for name in baseline_excluded if isinstance(name, str)})
    combined.update({
        "passed": bool(
            primary.get("passed") if isinstance(primary, dict) else False)
        and bool(isolated.get("passed"))
        and not isolated_baseline_failing
        and not primary_baseline_failing,
        "non_stdlib_imports": failing,
        "isolated_passed": bool(isolated.get("passed")),
        "isolated_reason": (
            isolated.get("reason")
            if isinstance(isolated.get("reason"), str) else None),
        "isolated_imported": isolated.get("imported") or [],
        "isolated_in_venv": isolated.get("in_venv") is True,
        "isolated_non_stdlib_imports": isolated_failing,
        "isolated_extra_module_origins": isolated.get("extra_module_origins") or {},
        "isolated_host_site_modules": isolated.get("host_site_modules") or [],
        "isolated_startup_baseline_modules": (
            isolated.get("startup_baseline_modules") or []),
        "isolated_startup_baseline_module_count": (
            isolated.get("startup_baseline_module_count") or 0),
        "isolated_startup_baseline_module_origins": (
            isolated.get("startup_baseline_module_origins") or {}),
        "isolated_startup_baseline_excluded_modules": (
            isolated.get("startup_baseline_excluded_modules") or []),
        "isolated_startup_baseline_failing_modules": (
            isolated_baseline_failing
            if isinstance(isolated_baseline_failing, list) else []),
        "isolated_version": isolated.get("version"),
        "preloaded_project_dependencies": preloaded,
    })
    return combined


def classify_overall(*, hard_failed, doctor_status, repo_unchanged):
    """Exit 1 = failed, 2 = blocked (doctor only), 0 = passed.

    Exit 2 is reserved for a doctor-blocked run with every other step
    passed; a failed/absent doctor, a hard failure, or a repo mutation is
    always exit 1. Blocked is not passed.
    """
    if hard_failed or not repo_unchanged:
        return "failed", 1
    if doctor_status == "blocked":
        return "blocked", 2
    if doctor_status == "passed":
        return "passed", 0
    return "failed", 1


def _step(name, status, exit_code, result=None, **extra):
    step = {"name": name, "status": status, "exit_code": exit_code}
    step.update(extra)
    if status == "failed" and result is not None:
        step["output_tail"] = _tail(result)
    return step


def run_check(repo_root=None, *, runner=None, python_exe=None, base_env=None,
              timeout_seconds=180, temp_parent=None):
    runner = runner or _default_runner
    repo_root = Path(repo_root) if repo_root is not None else default_repo_root()
    python_exe = str(python_exe) if python_exe is not None else sys.executable
    timeout = int(timeout_seconds)

    before = snapshot_repo_state(repo_root, runner=runner)
    steps = []
    doctor = {"status": "failed", "reason": "not_run", "platform": None,
              "exit_code": None, "checks": {}}
    import_summary = None
    test_summary = None
    staged_files = 0
    venv_version = None
    hard_failed = False

    try:
        with tempfile.TemporaryDirectory(
                prefix="flicker-clean-install-", dir=temp_parent) as tmp:
            tmp_path = Path(tmp)
            home = tmp_path / "home"
            tmpdir = tmp_path / "tmp"
            staging = tmp_path / "src"
            venv_dir = tmp_path / "venv"
            home.mkdir(parents=True)
            tmpdir.mkdir(parents=True)
            env = clean_env(home=home, tmpdir=tmpdir, base_env=base_env)

            try:
                staged_files = stage_source(repo_root, staging)
            except (OSError, ValueError) as exc:
                hard_failed = True
                steps.append(_step("stage_source", "failed", 1,
                                   error=type(exc).__name__))
            else:
                steps.append(_step("stage_source", "passed", 0,
                                   staged_files=staged_files))

            if not hard_failed:
                venv_result = _invoke(
                    runner, venv_create_command(python_exe, venv_dir),
                    cwd=str(tmp_path), env=env, timeout=timeout)
                venv_rc = getattr(venv_result, "returncode", 1)
                if venv_rc != 0:
                    hard_failed = True
                    steps.append(_step("venv_create", "failed", venv_rc, venv_result))
                else:
                    steps.append(_step("venv_create", "passed", 0,
                                       without_pip=True))
                    venv_py = venv_python_path(venv_dir)

                    import_result = _invoke(
                        runner, isolated_import_command(venv_py),
                        cwd=str(staging), env=env, timeout=timeout)
                    primary_summary = parse_import_output(
                        _text(import_result, "stdout"),
                        getattr(import_result, "returncode", 1))
                    # Startup-isolated (-S) probe: site/sitecustomize do
                    # not load, so a dependency of the exact imported
                    # roots preloaded at startup in the primary probe
                    # cannot hide in its baseline.
                    isolated_result = _invoke(
                        runner, startup_isolated_import_command(venv_py),
                        cwd=str(staging), env=env, timeout=timeout)
                    isolated_summary = parse_import_output(
                        _text(isolated_result, "stdout"),
                        getattr(isolated_result, "returncode", 1),
                        isolated=True)
                    import_summary = combine_import_summaries(
                        primary_summary, isolated_summary)
                    if import_summary.get("version"):
                        venv_version = import_summary["version"]
                    import_extra = {k: v for k, v in import_summary.items()
                                    if k != "passed"}
                    import_rc = getattr(import_result, "returncode", 1)
                    isolated_rc = getattr(isolated_result, "returncode", 1)
                    if (import_rc == 0 and isolated_rc == 0
                            and import_summary["passed"]):
                        steps.append(_step("imports", "passed", 0,
                                           **import_extra))
                    else:
                        hard_failed = True
                        step_rc = import_rc if import_rc != 0 else isolated_rc
                        # Surface each probe's failure diagnostics
                        # distinctly: ``output_tail`` (from the primary
                        # result passed to _step) is the primary probe's
                        # tail, so an isolated-only failure (e.g. an
                        # import error under -S whose traceback is in
                        # the isolated stderr) must carry its own tail
                        # and exit code instead of hiding behind it.
                        failed_extra = dict(import_extra)
                        failed_extra["primary_exit_code"] = import_rc
                        failed_extra["isolated_exit_code"] = isolated_rc
                        if import_rc != 0 or not primary_summary.get("passed"):
                            failed_extra["primary_output_tail"] = (
                                _tail(import_result))
                        if isolated_rc != 0 or not isolated_summary.get("passed"):
                            failed_extra["isolated_output_tail"] = (
                                _tail(isolated_result))
                        steps.append(_step("imports", "failed", step_rc,
                                           import_result, **failed_extra))

                    doctor_result = _invoke(
                        runner,
                        isolated_module_command(
                            venv_py, "flicker_chat.native_runtime", "doctor"),
                        cwd=str(staging), env=env, timeout=timeout)
                    doctor = parse_doctor_output(
                        _text(doctor_result, "stdout"),
                        getattr(doctor_result, "returncode", 1))
                    doctor_rc = doctor["exit_code"]
                    doctor_extra = {k: v for k, v in doctor.items()
                                    if k not in ("exit_code", "status")}
                    if doctor["status"] == "passed":
                        steps.append(_step("doctor", "passed", doctor_rc,
                                           **doctor_extra))
                    elif doctor["status"] == "blocked":
                        steps.append(_step("doctor", "blocked", doctor_rc,
                                           **doctor_extra))
                    else:
                        hard_failed = True
                        steps.append(_step("doctor", "failed", doctor_rc,
                                           doctor_result, **doctor_extra))

                    test_result = _invoke(
                        runner,
                        isolated_module_command(
                            venv_py, "unittest", "-q",
                            *[f"tests.{m}" for m in FOCUSED_TEST_MODULES]),
                        cwd=str(staging), env=env, timeout=timeout)
                    test_summary = parse_unittest_output(
                        _text(test_result, "stdout"), _text(test_result, "stderr"),
                        getattr(test_result, "returncode", 1))
                    test_rc = getattr(test_result, "returncode", 1)
                    if test_summary["passed"] and test_rc == 0:
                        steps.append(_step("focused_tests", "passed", 0,
                                           **test_summary))
                    else:
                        hard_failed = True
                        steps.append(_step("focused_tests", "failed", test_rc,
                                           test_result, **test_summary))
    except (OSError, ValueError) as exc:
        hard_failed = True
        steps.append(_step("clean_venv", "failed", 1,
                           error=type(exc).__name__))

    after = snapshot_repo_state(repo_root, runner=runner)
    unchanged = _repo_unchanged(before, after)
    overall, exit_code = classify_overall(
        hard_failed=hard_failed, doctor_status=doctor["status"],
        repo_unchanged=unchanged)

    platform_is_linux = sys.platform.startswith("linux")
    linux_verified = bool(
        platform_is_linux
        and overall == "passed"
        and exit_code == 0
        and doctor.get("status") == "passed"
        and test_summary is not None
        and test_summary.get("passed")
    )
    report = {
        "version": 1,
        "scope": "offline_clean_venv_source_smoke",
        "status": overall,
        "platform": sys.platform,
        "platform_is_linux": platform_is_linux,
        "linux_verified": linux_verified,
        "python": {"outer_executable_version": list(sys.version_info[:2]),
                   "venv_version": venv_version,
                   "without_pip": True},
        "staged_files": staged_files,
        "focused_test_modules": [f"tests.{m}" for m in FOCUSED_TEST_MODULES],
        "focused_tests": test_summary,
        "imports": import_summary,
        "doctor": doctor,
        "steps": steps,
        "repo": {
            "unchanged": unchanged,
            "git_available": after.get("git_available"),
            "gpt_review_sha256_before": before.get("gpt_review_sha256"),
            "gpt_review_sha256_after": after.get("gpt_review_sha256"),
            "data_dir_present_before": before.get("data_dir_present"),
            "data_dir_present_after": after.get("data_dir_present"),
        },
        "limitations": list(LIMITATIONS),
    }
    return report, exit_code


class _ArgumentParser(argparse.ArgumentParser):
    """Argparse usage errors exit 1, never 2.

    Exit 2 is reserved for a doctor-blocked run; the workflow treats an
    exit-2 only as blocked after verifying the JSON status, but usage
    errors must not collide with that code in the first place.
    """

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv=None, *, runner=None):
    parser = _ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="Repository root to stage from (default: parent of scripts/)")
    parser.add_argument("--timeout-seconds", type=int, default=180,
                        help="Per-step timeout (default: 180)")
    args = parser.parse_args(argv)
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if args.repo_root is not None and not args.repo_root.is_dir():
        parser.error("--repo-root does not exist or is not a directory")
    report, exit_code = run_check(
        args.repo_root, runner=runner, timeout_seconds=args.timeout_seconds)
    print(json.dumps(report, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
