"""Paired synthetic repair evaluation. Default adapters are deterministic fakes.

This offline diagnostic compares candidate source ASTs with frozen references.
It does not execute submitted code or prove functional correctness. Real agent
trials require separate OS isolation and an independently isolated grader.
"""

import argparse
import ast
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import tempfile
import time


@dataclass(frozen=True)
class Task:
    name: str
    source: str
    request: str
    reference: str


TASKS = (
    Task("addition", "def add(a, b):\n    return a - b\n", "Fix addition.",
         "def add(a, b):\n    return a + b\n"),
    Task("boundary", "def allowed(n):\n    return n < 10\n", "Allow values through 10 inclusive.",
         "def allowed(n):\n    return n <= 10\n"),
    Task("empty", "def first(xs):\n    return xs[0]\n", "Return None for an empty list.",
         "def first(xs):\n    return xs[0] if xs else None\n"),
)


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    cost: str | None = None
    currency: str | None = None
    rate_source: str | None = None
    rate_date: str | None = None
    cost_kind: str | None = None

    def __post_init__(self):
        for n in (self.input_tokens, self.output_tokens, self.cache_read_tokens, self.cache_write_tokens):
            if n is not None and (type(n) is not int or n < 0):
                raise ValueError("Invalid token count.")
        if self.cost is not None:
            amount = Decimal(self.cost)
            if (not amount.is_finite() or amount < 0 or not self.currency
                    or self.cost_kind not in ("reported", "estimated")):
                raise ValueError("Invalid cost.")
        elif self.cost_kind is not None:
            raise ValueError("Cost kind requires a cost.")


@dataclass(frozen=True)
class Outcome:
    status: str
    usage: tuple[Usage, ...] = ()
    tool_errors: int = 0

    def __post_init__(self):
        if self.status not in ("finished", "timeout", "denied", "failed", "uncertain"):
            raise ValueError("Invalid trial status.")


def _ast(text):
    return ast.dump(ast.parse(text), include_attributes=False)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _fake_baseline(workspace, request):
    # Deliberately no model, tools, or network.
    return Outcome("finished")


def _fake_candidate(workspace, request):
    from flicker_chat import provider_tools, tool_loop
    from flicker_chat.projects import ProjectSnapshot

    replacements = {
        "Fix addition.": ("return a - b", "return a + b"),
        "Allow values through 10 inclusive.": ("return n < 10", "return n <= 10"),
        "Return None for an empty list.": ("return xs[0]", "return xs[0] if xs else None"),
    }
    path = workspace / "module.py"
    if request in replacements:
        old, new = replacements[request]
        source = path.read_text()
        snapshot = ProjectSnapshot.create("synthetic", {"module.py": source})
        names = dict(zip((d.name for d in sorted(tool_loop.TOOLS, key=lambda d: d.name)),
                         (t["function"]["name"] for t in
                          provider_tools.encode("openai", tool_loop.TOOLS, supports_tools=True)[0])))
        count = 0

        def respond(body):
            nonlocal count
            count += 1
            if count == 1:
                tool, args = "project.read", dict(path="module.py", start=1, end=2)
            else:
                tool, args = "project.propose", dict(path="module.py", start=1,
                    end=len(source.splitlines()), replacement=source.replace(old, new))
            return {"choices": [{"message": {"tool_calls": [{"id": f"call_{count}",
                "type": "function", "function": {"name": names[tool],
                                                   "arguments": json.dumps(args)}}]}}]}

        plan = tool_loop.plan(snapshot, request, respond)
        # This is a synthetic in-memory edit, copied only into the trial fixture.
        path.write_text(plan.edit.apply(snapshot).content("module.py"))
    return Outcome("finished")


def run(arms, *, tasks=TASKS, seed=42, repeats=1, settings=None):
    """Run trusted test adapters in fresh temporary workspaces.

    Adapters receive only the workspace and request. They are Python callables
    and are not security-isolated. Never pass untrusted code as an adapter.
    """
    if (len(arms) != 2 or type(repeats) is not int or repeats < 1 or not tasks
            or len({task.name for task in tasks}) != len(tasks)):
        raise ValueError("Two arms, tasks and positive repeats are required.")
    rng = random.Random(seed)
    records = []
    for trial in range(repeats):
        for task in tasks:
            order = list(arms)
            rng.shuffle(order)
            for arm in order:
                with tempfile.TemporaryDirectory(prefix="flicker-agent-eval-") as directory:
                    workspace = Path(directory)
                    path = workspace / "module.py"
                    path.write_text(task.source)
                    started = time.monotonic()
                    try:
                        outcome = arms[arm](workspace, task.request)
                        if type(outcome) is not Outcome:
                            raise ValueError("Invalid outcome.")
                    except Exception:
                        outcome = Outcome("failed")
                    elapsed = time.monotonic() - started
                    try:
                        # References stay outside the trial workspace.
                        matched = _ast(path.read_text()) == _ast(task.reference)
                    except (OSError, SyntaxError, ValueError, UnicodeError):
                        matched = False
                    records.append(dict(task=task.name, repeat=trial, arm=arm,
                        status=outcome.status, reference_match=matched,
                        success=outcome.status == "finished" and matched,
                        elapsed_seconds=elapsed, tool_errors=outcome.tool_errors,
                        usage=[asdict(u) for u in outcome.usage]))
    names = list(arms)
    by_pair = {}
    for row in records:
        by_pair.setdefault((row["task"], row["repeat"]), {})[row["arm"]] = row["success"]
    gains = sum(not v[names[0]] and v[names[1]] for v in by_pair.values())
    losses = sum(v[names[0]] and not v[names[1]] for v in by_pair.values())
    summary = {}
    for arm in names:
        rows = [r for r in records if r["arm"] == arm]
        usage = [u for r in rows for u in r["usage"]]
        costs = {}
        for u in usage:
            if u["cost"] is not None:
                currency = u["currency"] + ":" + u["cost_kind"]
                costs[currency] = costs.get(currency, Decimal(0)) + Decimal(u["cost"])
        complete_cost = (bool(usage) and all(r["usage"] for r in rows)
                         and all(u["cost"] is not None for u in usage) and len(costs) == 1)
        success = sum(r["success"] for r in rows)
        tokens = {}
        for field in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            known = [u[field] for u in usage if u[field] is not None]
            tokens[field] = dict(known_sum=sum(known), unknown=len(usage) - len(known))
        summary[arm] = dict(assigned=len(rows), successes=success, tokens=tokens,
            statuses={status: sum(r["status"] == status for r in rows)
                      for status in ("finished", "timeout", "denied", "failed", "uncertain")},
            known_costs={k: str(v) for k, v in costs.items()},
            cost_complete=complete_cost,
            cost_per_success=(str(next(iter(costs.values())) / success)
                              if complete_cost and success else None))
    return dict(protocol="synthetic-ast-reference-v1", seed=seed, repeats=repeats,
                corpus_digest=_digest([asdict(t) for t in tasks]), settings=settings or {},
                arms=summary, paired=dict(gains=gains, losses=losses, pairs=len(by_pair)),
                records=records,
                limitations=["Trusted in-process adapters only", "AST reference match is not a test execution",
                             "No model or cache behavior measured by default fakes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run({"baseline": _fake_baseline, "candidate": _fake_candidate},
                         seed=args.seed, repeats=args.repeats,
                         settings={"model": "deterministic-fake"}), indent=2))


if __name__ == "__main__":
    main()
