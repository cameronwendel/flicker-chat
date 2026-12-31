# Embedding threshold calibration

The similarity threshold is model-specific. The default 0.50 is only a starting
point. A higher threshold can reject irrelevant pairs, but it can also exclude
useful evidence. Text search remains independent of this threshold. Reusing a
threshold with a different model, profile or revision is not calibration.

In Model settings, select a local embedding model and profile. Under **Calibrate
using labeled examples**, provide a JSON array. Each item describes a question
and a potential source exchange. Mark `relevant` true only if that source is
useful evidence for the question. Both splits must contain both labels, and
their question and source text must be distinct. This small example demonstrates the
format, not a sufficient evaluation set:

```json
[
  {"split":"train", "query":"Where is the map?", "user":"The map is in the drawer.", "relevant":true},
  {"split":"train", "query":"Where is the map?", "user":"The kettle is on the stove.", "relevant":false},
  {"split":"holdout", "query":"Who checks the bridge?", "user":"Ada checks the bridge.", "assistant":"Understood.", "relevant":true},
  {"split":"holdout", "query":"Who checks the bridge?", "user":"The river is high.", "relevant":false}
]
```

Use many independently labeled examples from representative conversations,
including difficult unrelated and partially relevant pairs. Keep scenarios as
well as wording distinct across the two splits. The app chooses a threshold
from the training pairs and reports true and false positives and negatives on
the holdout. It embeds the examples through the selected loopback server and
does not save them. Copying the suggestion and applying settings are explicit
actions. Embedding settings currently last only until the server restarts.

Pair-level results are not end-to-end retrieval or generated-answer accuracy.
They do not account for ranking across many candidates, lexical results,
conversation context, correction handling, or whether an answer is supported.
The separate case studies exercise those paths. Private examples are sent to
the configured local embedding server, so use only a trusted local service.
