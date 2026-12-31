import unittest

from flicker_chat.capabilities import REGISTRY, Capability


class CapabilityRegistryTests(unittest.TestCase):
    def test_registry_pins_exact_entries(self):
        expected = {
            "fs.read": ("workspace", "read", frozenset({"project"}), False),
            "fs.write": ("workspace_edits", "write", frozenset({"project"}), False),
            "trusted.exec": ("development", "irreversible", frozenset({"project"}), False),
            "exec": ("sandbox", "irreversible", frozenset({"project"}), True),
            "net_egress": ("egress", "irreversible",
                           frozenset({"session", "conversation", "worker", "project"}), False),
            "data.disclose": ("egress", "irreversible",
                              frozenset({"session", "conversation", "worker", "project"}), False),
            "secret.use": ("secrets", "irreversible",
                           frozenset({"session", "conversation", "project"}), False),
            "spend": ("spend", "spend",
                      frozenset({"session", "conversation", "project"}), False),
            "memory.promote": ("project_memory", "write", frozenset({"project"}), False),
            "mcp.call": ("mcp_client", "irreversible", frozenset({"project"}), False),
        }
        self.assertEqual(set(REGISTRY), set(expected))
        for name, (entry_point, effect, scopes, isolation) in expected.items():
            with self.subTest(capability=name):
                rule = REGISTRY[name]
                self.assertEqual(
                    (rule.entry_point, rule.effect_class, rule.scopes, rule.requires_isolation),
                    (entry_point, effect, scopes, isolation))

    def test_registry_is_immutable(self):
        with self.assertRaises(TypeError):
            REGISTRY["new.effect"] = REGISTRY["fs.read"]
        with self.assertRaises(TypeError):
            del REGISTRY["fs.read"]

    def test_capability_rejects_invalid_fields(self):
        valid = {"entry_point": "fixture", "effect_class": "read",
                 "scopes": frozenset({"project"})}
        for changes in (
                {"entry_point": ""}, {"entry_point": None}, {"entry_point": 7},
                {"entry_point": "x" * 129},
                {"effect_class": "bogus"}, {"effect_class": None}, {"effect_class": 1},
                {"scopes": "project"}, {"scopes": b"project"}, {"scopes": None},
                {"scopes": 7}, {"scopes": frozenset()}, {"scopes": frozenset({"bogus"})},
                {"scopes": frozenset({1})}, {"scopes": frozenset({"project", "bogus"})},
                {"requires_isolation": 1}, {"requires_isolation": "yes"},
                {"requires_isolation": None},
        ):
            with self.subTest(changes={k: type(v).__name__ for k, v in changes.items()}):
                with self.assertRaises(ValueError):
                    Capability(**{**valid, **changes})

    def test_capability_normalizes_scopes_to_frozenset(self):
        for scopes in ({"project"}, ["project"], ("project",), frozenset({"project"})):
            with self.subTest(scopes=type(scopes).__name__):
                rule = Capability("fixture", "read", scopes)
                self.assertEqual(rule.scopes, frozenset({"project"}))
                self.assertIs(type(rule.scopes), frozenset)
        duplicated = Capability("fixture", "read", ["project", "project", "session"])
        self.assertEqual(duplicated.scopes, frozenset({"project", "session"}))


if __name__ == "__main__":
    unittest.main()
