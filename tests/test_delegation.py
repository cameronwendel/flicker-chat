"""Negative tests for offline delegation and review contracts."""

from dataclasses import replace
import threading
import unittest

from flicker_chat.delegation import Delegations, Scope, Review, Reviews


class DelegationTests(unittest.TestCase):
    def setUp(self):
        self.now = 10
        self.registry = Delegations(clock=lambda: self.now)
        self.scope = Scope("thread", frozenset({"fs.read", "fs.write", "secret.use", "spend"}),
                           frozenset({"a" * 64}), frozenset({"local"}))
        self.read = Scope("thread", frozenset({"fs.read"}), frozenset(), frozenset())
        self.root = self.registry.root("root", "profile-a", self.scope, 2, 100, 100)

    def delegate(self, **changes):
        args = dict(run_id="child", profile_revision="profile-b", profile_scope=self.read,
                    requested=self.read, max_depth=1, expires=90, budget=60, owner_approved=True)
        args.update(changes)
        return self.registry.delegate(self.root.grant_id, **args)

    def test_no_widening_or_unapproved_grant(self):
        for changes in (dict(owner_approved=False), dict(requested=replace(self.read, thread="other")),
                        dict(requested=self.scope), dict(budget=101), dict(expires=101),
                        dict(expires=float("nan")), dict(max_depth=3),
                        dict(profile_scope=replace(self.read, capabilities=frozenset()))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.delegate(**changes)
        for cap in ("secret.use", "spend", "memory.promote"):
            scope = replace(self.read, capabilities=frozenset({cap}))
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                self.delegate(requested=scope, profile_scope=scope)

    def test_budget_and_revocation_cascade(self):
        child = self.delegate(max_depth=2)
        self.registry.charge(self.root.grant_id, 40)
        with self.assertRaises(ValueError):
            self.registry.charge(self.root.grant_id, 1)
        grand = self.registry.delegate(child.grant_id, run_id="grand", profile_revision="c",
                 profile_scope=self.read, requested=self.read, max_depth=2, expires=80,
                 budget=50, owner_approved=True)
        self.registry.charge(grand.grant_id, 50)
        with self.assertRaises(ValueError):
            self.registry.charge(child.grant_id, 11)
        self.registry.revoke(self.root.grant_id)
        with self.assertRaises(ValueError):
            self.registry.active(grand.grant_id)

    def test_expiry(self):
        child = self.delegate()
        self.now = 90
        with self.assertRaises(ValueError):
            self.registry.active(child.grant_id)

    def test_review_binds_artifact_checks_and_latest_verdict(self):
        digest = "a" * 64
        review = Review("producer", "p", "reviewer", "q", digest, digest,
                        (("tests", "pass", digest),), "pass")
        binding = dict(producer_run="producer", producer_profile="p", reviewer_run="reviewer",
                       reviewer_profile="q", spec_digest=digest, artifact_digest=digest,
                       required_checks={"tests": digest}, reviewer_scope=self.read, thread="thread")
        reviews = Reviews()
        reviews.record(review)
        self.assertTrue(reviews.passes(**binding))
        for changes in (dict(artifact_digest="b" * 64), dict(required_checks={"tests": "b" * 64}),
                        dict(reviewer_scope=self.scope), dict(thread="other"), dict(reviewer_run="other")):
            self.assertFalse(reviews.passes(**dict(binding, **changes)))
        with self.assertRaises(ValueError):
            replace(review, reviewer_run="producer")
        with self.assertRaises(ValueError):
            replace(review, reviewer_profile="p")
        reviews.record(replace(review, verdict="fail", checks=(("tests", "fail", digest),)))
        self.assertFalse(reviews.passes(**binding))


class DelegationHardeningTests(unittest.TestCase):
    """Delphi Q3(a): sibling conflicts, aggregate cap, thread safety."""

    def setUp(self):
        self.now = 10
        self.digest_a = "a" * 64
        self.digest_b = "b" * 64
        self.read = Scope("thread", frozenset({"fs.read"}), frozenset(), frozenset())
        self.write_a = Scope("thread", frozenset({"fs.read", "fs.write"}),
                             frozenset({self.digest_a}), frozenset({"local"}))
        self.write_b = Scope("thread", frozenset({"fs.read", "fs.write"}),
                             frozenset({self.digest_b}), frozenset({"remote"}))

    def registry(self, **kwargs):
        return Delegations(clock=lambda: self.now, **kwargs)

    def root(self, registry, **changes):
        args = dict(run_id="root", profile_revision="profile-a",
                    scope=Scope("thread",
                                frozenset({"fs.read", "fs.write", "net.send",
                                           "secret.use", "spend"}),
                                frozenset({self.digest_a, self.digest_b}),
                                frozenset({"local", "remote"})),
                    max_depth=3, expires=100, budget=100)
        args.update(changes)
        return registry.root(**args)

    def delegate(self, registry, parent_id, requested, *, run_id,
                 budget=10, expires=90, max_depth=2):
        return registry.delegate(parent_id, run_id=run_id, profile_revision="profile-b",
                                 profile_scope=requested, requested=requested,
                                 max_depth=max_depth, expires=expires, budget=budget,
                                 owner_approved=True)

    def test_max_active_validation_and_unlimited_default(self):
        for bad in (True, False, 0, -1, 1.5, "2"):
            with self.subTest(max_active=bad), self.assertRaises(ValueError):
                self.registry(max_active=bad)
        registry = self.registry()  # max_active=None: unlimited legacy behavior
        roots = [self.root(registry, run_id=f"root-{i}") for i in range(5)]
        self.assertEqual(len(roots), 5)
        self.assertEqual(len(registry._grants), 5)

    def test_sibling_effectful_capability_conflict_leaves_state_unchanged(self):
        registry = self.registry()
        root = self.root(registry)
        self.delegate(registry, root.grant_id, self.write_a, run_id="child-1")
        remaining_before = registry._remaining[root.grant_id]
        grants_before = dict(registry._grants)
        # write_b shares only the effectful fs.write capability with child-1;
        # tool digest and destination are both different.
        with self.assertRaises(ValueError):
            self.delegate(registry, root.grant_id, self.write_b, run_id="child-2")
        self.assertEqual(registry._remaining[root.grant_id], remaining_before)
        self.assertEqual(registry._grants, grants_before)
        self.assertNotIn("child-2", registry._runs)
        # The rejected run_id was not consumed: a read-only sibling may reuse it.
        child = self.delegate(registry, root.grant_id, self.read, run_id="child-2")
        self.assertEqual(child.run_id, "child-2")
        self.assertEqual(registry._remaining[root.grant_id], remaining_before - 10)

    def test_sibling_tool_and_destination_conflicts_leave_state_unchanged(self):
        read_tool_a = Scope("thread", frozenset({"fs.read"}),
                            frozenset({self.digest_a}), frozenset())
        read_tool_a_again = read_tool_a
        read_dest_local = Scope("thread", frozenset({"fs.read"}),
                                frozenset(), frozenset({"local"}))
        read_dest_local_again = Scope("thread", frozenset({"fs.read"}),
                                      frozenset({self.digest_b}),
                                      frozenset({"local"}))
        # First case overlaps only on an identical tool digest (fs.read is
        # shared but not effectful); second only on an identical destination.
        for name, first, second in (("tool", read_tool_a, read_tool_a_again),
                                    ("destination", read_dest_local, read_dest_local_again)):
            with self.subTest(overlap=name):
                self.now = 10
                registry = self.registry()
                root = self.root(registry)
                self.delegate(registry, root.grant_id, first, run_id="child-1")
                remaining_before = registry._remaining[root.grant_id]
                grants_before = dict(registry._grants)
                with self.assertRaises(ValueError):
                    self.delegate(registry, root.grant_id, second, run_id="child-2")
                self.assertEqual(registry._remaining[root.grant_id], remaining_before)
                self.assertEqual(registry._grants, grants_before)
                self.assertNotIn("child-2", registry._runs)

    def test_read_only_siblings_allowed(self):
        registry = self.registry()
        root = self.root(registry)
        first = self.delegate(registry, root.grant_id, self.read, run_id="reader-1")
        second = self.delegate(registry, root.grant_id, self.read, run_id="reader-2")
        self.assertNotEqual(first.grant_id, second.grant_id)
        self.assertEqual(registry._remaining[root.grant_id], 80)

    def test_expired_sibling_does_not_conflict(self):
        registry = self.registry()
        root = self.root(registry)
        self.delegate(registry, root.grant_id, self.write_a, run_id="child-1", expires=50)
        self.now = 50  # child-1 expires at 50: expires <= now is inactive
        child = self.delegate(registry, root.grant_id, self.write_a,
                              run_id="child-2", expires=90)
        self.assertEqual(child.run_id, "child-2")

    def test_revoked_sibling_does_not_conflict(self):
        registry = self.registry()
        root = self.root(registry)
        first = self.delegate(registry, root.grant_id, self.write_a, run_id="child-1")
        registry.revoke(first.grant_id)
        child = self.delegate(registry, root.grant_id, self.write_a, run_id="child-2")
        self.assertEqual(child.run_id, "child-2")

    def test_ancestor_descendant_overlap_is_not_a_sibling_conflict(self):
        registry = self.registry()
        root = self.root(registry)
        child = self.delegate(registry, root.grant_id, self.write_a,
                              run_id="child", budget=50)
        grand = self.delegate(registry, child.grant_id, self.write_a,
                              run_id="grand", budget=10, max_depth=2)
        self.assertEqual(grand.parent_id, child.grant_id)

    def test_cross_parent_overlap_is_not_covered_by_sibling_guard(self):
        # Documented limitation: the guard compares only grants sharing a
        # parent_id, so identical scopes under different roots both pass.
        registry = self.registry()
        root_a = self.root(registry, run_id="root-a")
        root_b = self.root(registry, run_id="root-b")
        self.delegate(registry, root_a.grant_id, self.write_a, run_id="child-a")
        child_b = self.delegate(registry, root_b.grant_id, self.write_a, run_id="child-b")
        self.assertEqual(child_b.parent_id, root_b.grant_id)

    def test_duplicate_run_id_rejected_without_debit(self):
        registry = self.registry()
        root = self.root(registry)
        self.delegate(registry, root.grant_id, self.read, run_id="child")
        remaining_before = registry._remaining[root.grant_id]
        with self.assertRaises(ValueError):
            self.delegate(registry, root.grant_id, self.read, run_id="child")
        self.assertEqual(registry._remaining[root.grant_id], remaining_before)

    def test_active_cap_enforced_in_delegate_before_budget_movement(self):
        registry = self.registry(max_active=2)
        root = self.root(registry)
        self.delegate(registry, root.grant_id, self.read, run_id="child-1")
        remaining_before = registry._remaining[root.grant_id]
        grants_before = dict(registry._grants)
        with self.assertRaises(ValueError):
            self.delegate(registry, root.grant_id, self.read, run_id="child-2")
        self.assertEqual(registry._remaining[root.grant_id], remaining_before)
        self.assertEqual(registry._grants, grants_before)
        self.assertNotIn("child-2", registry._runs)

    def test_active_cap_enforced_in_root_and_revocation_releases_slot(self):
        registry = self.registry(max_active=1)
        root = self.root(registry, run_id="root-1")
        with self.assertRaises(ValueError):
            self.root(registry, run_id="root-2")
        self.assertNotIn("root-2", registry._runs)
        registry.revoke(root.grant_id)  # non-refunding; frees the active slot
        replacement = self.root(registry, run_id="root-2")
        self.assertEqual(replacement.run_id, "root-2")

    def test_active_cap_revocation_releases_delegate_slot_without_refund(self):
        registry = self.registry(max_active=2)
        root = self.root(registry)
        child = self.delegate(registry, root.grant_id, self.read, run_id="child-1")
        with self.assertRaises(ValueError):
            self.delegate(registry, root.grant_id, self.read, run_id="child-2")
        registry.revoke(child.grant_id)
        # Revoke is non-refunding: the first child's 10 units stay debited.
        self.assertEqual(registry._remaining[root.grant_id], 90)
        self.delegate(registry, root.grant_id, self.read, run_id="child-2")
        self.assertEqual(registry._remaining[root.grant_id], 80)

    def test_active_cap_released_by_expiry(self):
        registry = self.registry(max_active=2)
        root = self.root(registry, expires=100)
        self.delegate(registry, root.grant_id, self.read, run_id="child-1", expires=40)
        with self.assertRaises(ValueError):
            self.delegate(registry, root.grant_id, self.read, run_id="child-2")
        self.now = 40  # child-1 expired; root remains active until 100
        self.delegate(registry, root.grant_id, self.read, run_id="child-2")

    def test_active_cap_released_by_root_expiry(self):
        registry = self.registry(max_active=1)
        self.root(registry, run_id="root-1", expires=50)
        with self.assertRaises(ValueError):
            self.root(registry, run_id="root-2")
        self.now = 50
        replacement = self.root(registry, run_id="root-2", expires=90)
        self.assertEqual(replacement.run_id, "root-2")

    def test_concurrent_charges_never_overspend_or_lose_a_debit(self):
        registry = self.registry()
        root = self.root(registry)
        thread_count, attempts = 8, 25
        barrier = threading.Barrier(thread_count)
        successes = [0] * thread_count
        failures = [0] * thread_count

        def worker(index):
            barrier.wait()
            for _ in range(attempts):
                try:
                    registry.charge(root.grant_id, 1)
                    successes[index] += 1
                except ValueError:
                    failures[index] += 1

        threads = [threading.Thread(target=worker, args=(i,))
                   for i in range(thread_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sum(successes), 100)
        self.assertEqual(sum(failures), thread_count * attempts - 100)
        self.assertEqual(registry._remaining[root.grant_id], 0)

    def test_concurrent_delegates_never_overspend_or_lose_a_debit(self):
        registry = self.registry()
        root = self.root(registry)
        thread_count, attempts = 8, 5
        barrier = threading.Barrier(thread_count)
        granted = [[] for _ in range(thread_count)]
        failures = [0] * thread_count

        def worker(index):
            barrier.wait()
            for attempt in range(attempts):
                try:
                    granted[index].append(self.delegate(
                        registry, root.grant_id, self.read,
                        run_id=f"child-{index}-{attempt}"))
                except ValueError:
                    failures[index] += 1

        threads = [threading.Thread(target=worker, args=(i,))
                   for i in range(thread_count)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        children = [grant for batch in granted for grant in batch]
        self.assertEqual(len(children), 10)  # 100 budget / 10 per grant
        self.assertEqual(sum(failures), thread_count * attempts - 10)
        self.assertEqual(registry._remaining[root.grant_id], 0)
        self.assertEqual(sum(grant.budget for grant in children), 100)
        self.assertEqual(len(registry._grants), 1 + len(children))

    def test_concurrent_charge_and_delegate_accounting_invariant(self):
        registry = self.registry()
        root = self.root(registry)
        charger_count, delegate_count = 4, 4
        barrier = threading.Barrier(charger_count + delegate_count)
        charge_successes = [0] * charger_count
        charge_failures = [0] * charger_count
        granted = [[] for _ in range(delegate_count)]
        delegate_failures = [0] * delegate_count

        def charger(index):
            barrier.wait()
            for _ in range(25):
                try:
                    registry.charge(root.grant_id, 1)
                    charge_successes[index] += 1
                except ValueError:
                    charge_failures[index] += 1

        def delegator(index):
            barrier.wait()
            for attempt in range(5):
                try:
                    granted[index].append(self.delegate(
                        registry, root.grant_id, self.read,
                        run_id=f"mixed-{index}-{attempt}"))
                except ValueError:
                    delegate_failures[index] += 1

        threads = ([threading.Thread(target=charger, args=(i,))
                    for i in range(charger_count)]
                   + [threading.Thread(target=delegator, args=(i,))
                      for i in range(delegate_count)])
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        children = [grant for batch in granted for grant in batch]
        debited = sum(charge_successes) + sum(grant.budget for grant in children)
        self.assertEqual(sum(charge_successes) + sum(charge_failures),
                         charger_count * 25)
        self.assertEqual(len(children) + sum(delegate_failures),
                         delegate_count * 5)
        self.assertLessEqual(debited, 100)
        self.assertGreaterEqual(registry._remaining[root.grant_id], 0)
        # No lost debit: every successful charge/delegate is reflected once.
        self.assertEqual(registry._remaining[root.grant_id], 100 - debited)
        self.assertEqual(len(registry._grants), 1 + len(children))
