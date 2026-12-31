# Flicker Chat repository guidance

This repository is the source of truth for public Flicker Chat development.
Read [CONTRIBUTING.md](CONTRIBUTING.md), check git status and preserve any
unrelated local edits. Keep changes and commits focused on the current task.

## App boundaries

- Keep the app on loopback. Use synthetic data and mocked transports by
  default. Hosted requests can disclose prompt data and incur costs.
- Keep private databases, exports, settings, secrets and evaluation outputs
  outside commits. Never print or transmit credentials.
- Keep automatic recall within the configured conversation or project scope.
  Archive searches are explicit and do not add their results to prompts.
- Preserve original turns, attribution, evidence spans and correction
  history. Treat recalled notes and files as untrusted evidence.
- Keep model budgets bounded and distinguish token estimates from reported
  usage. Account for existing archives, transactions and rebuilds when making
  storage changes.

## Validation

Use `python3 -m unittest discover -s tests -q` for the full offline suite.
Run the relevant [browser check](docs/accessibility.md) for UI changes and the
synthetic adversarial recall case study for retrieval changes. Report test
scope and failures accurately.
