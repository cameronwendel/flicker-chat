# Case studies

The app's Case studies view uses a checked-in run over synthetic conversations.
Open it to inspect the supplied source notes and recorded outcomes without
making a model request. The runnable probes use generated fixtures.

To run the offline retrieval diagnostic from the repository root:

```sh
python3 -m case_studies.adversarial_recall
```

For the other probes, read each script's `--help` and identify its model
destination before running it. Hosted probes can send prompts and use paid API
credits. Keep new outputs outside version control, and record the model,
settings, data, metrics and failed cases when sharing results. Retrieval
coverage alone does not measure the accuracy of generated answers.
