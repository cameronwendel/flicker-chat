import unittest
from unittest.mock import patch

from flicker_chat import calibration, semantic


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(model="test", port=8000, profile="e5", revision="1", threshold=.5)
        self.examples = [
            dict(split=split, query=f"{split} {n}", user=f"{split} document {n}", relevant=bool(n))
            for split in ("train", "holdout") for n in (0, 1)
        ]

    def test_metrics_and_production_prefixes(self):
        calls = []
        def embed(model, port, inputs):
            calls.append(inputs)
            return [([1., 0.] if " 1" in text else [0., 1.]) if text.startswith("passage:")
                    else [1., 0.] for text in inputs]
        with patch("flicker_chat.semantic._embed", side_effect=embed):
            report = calibration.calculate(self.settings, self.examples)
        self.assertEqual(report["threshold"], 1.)
        self.assertEqual((report["holdout"]["tp"], report["holdout"]["tn"]), (1, 1))
        self.assertTrue(calls[0][0].startswith("query: "))
        self.assertTrue(calls[1][0].startswith("passage: User: "))

    def test_disjoint_queries_and_both_classes_required(self):
        self.examples[2]["query"] = self.examples[0]["query"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            calibration.calculate(self.settings, self.examples)
        self.examples[2]["query"] = "new query"
        self.examples[2]["user"] = self.examples[0]["user"]
        with self.assertRaisesRegex(ValueError, "sources must be distinct"):
            calibration.calculate(self.settings, self.examples)
        self.examples[2]["user"] = "unique holdout source"
        self.examples[2]["relevant"] = True
        with self.assertRaisesRegex(ValueError, "both relevant"):
            calibration.calculate(self.settings, self.examples)

    def test_boolean_and_size_validation(self):
        self.examples[0]["relevant"] = 0
        with self.assertRaises(ValueError):
            calibration.calculate(self.settings, self.examples)
        with self.assertRaises(ValueError):
            calibration.calculate(self.settings, self.examples * 100)

    def test_prepared_overlap_is_rejected_before_embedding(self):
        for field, limit in (("query", semantic._USER_LIMIT), ("user", semantic._USER_LIMIT),
                             ("assistant", semantic._ASSISTANT_LIMIT)):
            with self.subTest(field=field), patch("flicker_chat.semantic._embed") as embed:
                examples = [dict(item) for item in self.examples]
                if field == "assistant":
                    examples[2]["user"] = examples[0]["user"]
                for item in (examples[0], examples[2]):
                    item[field] = "x" * limit + item["split"]
                with self.assertRaisesRegex(ValueError, "distinct"):
                    calibration.calculate(self.settings, examples)
                embed.assert_not_called()

    def test_equal_prepared_query_and_source_across_splits(self):
        self.settings["profile"] = "plain"
        self.examples[2]["query"] = "User: " + self.examples[0]["user"]
        with patch("flicker_chat.semantic._embed") as embed, self.assertRaisesRegex(ValueError, "distinct"):
            calibration.calculate(self.settings, self.examples)
        embed.assert_not_called()

    def test_width_pinned_across_batches_and_splits(self):
        for size in (1, 2):
            with self.subTest(batch_size=size), patch("flicker_chat.semantic._BATCH_LIMIT", size):
                # Both vectors change together, so checking each pair alone would pass.
                batches = [[[1., 0.]] * size] * 2 + [[[1., 0., 0.]] * size] * 2
                with patch("flicker_chat.semantic._embed", side_effect=batches) as embed:
                    with self.assertRaisesRegex(RuntimeError, "dimensions changed"):
                        calibration.calculate(self.settings, self.examples)
                self.assertEqual(3, embed.call_count)
