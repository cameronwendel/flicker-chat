# Fictional conversation evidence benchmark

This offline study checks the evidence Flicker supplies to a model. It has
54 fictional conversations, 1,422 speaker messages and 311 probes. Each
conversation has a home domain, simulated timestamps, and at least one exact,
paraphrased, absent and ambiguous question. The 48 development threads and
six separately authored holdout threads are frozen together in
`corpus.jsonl`. The previous Hermes draft remains separate.

## Reproduce the comparison

Run from the repository root with Python 3.11+ and SQLite FTS5. Use the same
interpreter for both runs. The commands below extract only the baseline
product files into a temporary directory and use the same harness on both.
The output files are exclusive-create. Keep them outside version control.

```sh
set -eu
study=case_studies.hermes_diverse_v2
out="$(mktemp -d)"
mkdir -p "$out/base/case_studies"
git archive cec3737ac578574f4eae7c5f6c435d318ba10772 flicker_chat | tar -x -C "$out/base"
cp -R case_studies/hermes_diverse_v2 "$out/base/case_studies/"
python3 -B -m "$study.evaluator" validate > "$out/validation.json"
python3 -B -m "$study.import_continuation" > "$out/continuation.json"
for split in dev holdout
do
  (cd "$out/base" && python3 -B -m "$study.benchmark" --split "$split" --output "$out/$split-before.json")
  python3 -B -m "$study.benchmark" --split "$split" --against "$out/$split-before.json" --output "$out/$split-after.json"
  python3 -B -m "$study.extended" --against "$out/$split-after.json" --output "$out/$split-extended.json"
done
echo "$out"
```

The extended run turns on the extra short exchange and compares it with
the updated default. For per-probe evidence and visible context, run
`python3 -B -m case_studies.hermes_diverse_v2.evaluator replay --split dev --context 4096 --target 512`.
Run the additional mocked-send tests with
`python3 -B -m unittest case_studies.hermes_diverse_v2.test_import_continuation -q`.

## What changed

Each cell counts probes with a complete acceptable source set. Development
has 184 answerable questions, holdout has 19. Input changes cover **all**
280 development and 31 holdout queries, including negative and ambiguous
queries. Token counts are estimates. The fallback row uses bytes.

| Input target | Dev before → default → extended | Holdout before → default → extended | Default input change, dev / holdout | Extra input with extension, dev / holdout |
| --- | --- | --- | --- | --- |
| 512 tokens | 85 → 102 → 103 | 11 → 11 → 11 | −181 / +34 | +536 / 0 |
| 1,024 tokens | 136 → 138 → 144 | 14 → 14 → 14 | +2,715 / 0 | +1,691 / +300 |
| 4,096 tokens | 138 → 138 → 144 | 14 → 14 → 14 | 0 / 0 | +1,691 / +300 |
| 8,192 bytes | 138 → 138 → 144 | 14 → 14 → 14 | 0 / 0 | +3,882 / +712 |

No previously covered positive probe was lost in the default native runs.
At 512 tokens, both latest exchanges appeared intact for 159 → 256 of 280
development queries and 19 → 25 of 31 holdout queries. An exchange excluded
by a correction also counts as absent from that pair. A more complete recent
window did not improve holdout evidence coverage. Six holdout stories are
too few to infer a general improvement.

The separate legacy context benchmark still supplied 593 of 609 exact
spans, with 3,212,736 estimated lexical input tokens for 5,390 sends.
The adversarial diagnostic stayed at 13/17. All four misses admitted a
topic-related source for a question whose specific answer was absent.

## Labels, provenance and limits

- One turn here is one speaker message. Alternating messages form 711
  exchanges. There are 42 short threads, nine medium, two long and one
  398-message thread. Filler accounts for 251 messages (17.65%). Some
  exchanges were inserted specifically for that target. There are 51
  adjacent gaps of at least 14 days. Timestamps simulate an archive.
  Recent context ages by exchange count. Short stories dominate the set.
- AI authors and separate Terra High reviewers worked on the development
  and holdout stories. The holdout author received a schema and suggested
  domains without development examples. A separate reviewer received only
  questions and the final six messages for the surface judgments. These
  judgments estimate reader expectations. No human review or real user data
  is represented. The holdout has now been evaluated and is a regression
  set for future changes. Reserve new unseen stories for fresh claims.
- The review record binds the exact corpus bytes to that review scope.
  It records the process without proving independence or semantic truth.
  A different corpus needs its own review. Validation checks roles, IDs,
  time order, corrections, split separation, quotations and offsets,
  coverage of required probe types, length tiers and filler fraction.
  The benchmark refuses incomplete data. Exploratory replay is separate.
- The native path uses in-memory `memory.append` and `memory.build`. Seven
  explicit corrections apply whole-exchange ledger replacements when the
  new turn arrives. The 25 implicit corrections remain ordinary text.
  `recent` uses recent-only packing. `text_only` replays the same text as
  native exchanges without ledger operations. No fixture IDs, labels or
  expected answers enter the prompt.
- `all_positive` reports evidence coverage over all 203 answerable probes.
  `supplied` and `scored` use the 193 whose surface judgment was positive.
  A match requires the correct thread, exchange, speaker and entire character
  range for every required span in one acceptable set. Equivalent unlisted
  phrasings can still count as misses. A nonliteral answer can be a valid
  paraphrase or translation. The 54 absent and 54 ambiguous probes remain
  unscored for answer behavior. This study measures neither generated-answer
  accuracy nor provider bills, embeddings, feedback learning or routing speed.
- The importer independently reads all 54 conversations in synthetic ChatGPT,
  Claude and Open WebUI formats. It checks text, roles, IDs, order, parent
  links, timestamps and available active nodes after save. The separate
  continuation check uses the real send path and a mocked model with a short
  and long conversation per format. Imported histories stay quarantined.
  Continuing locally quotes only the selected message. Full imported-chat
  retrieval and fidelity on real provider exports remain untested.
