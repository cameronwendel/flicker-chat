# Contributing to Flicker Chat

The public repository is the home for product development. Branch from its
`main` for changes to the app, documentation, tests and release tooling.
Use a focused pull request that explains the user-visible change, testing and
any known limitations.

Python 3.11+ and SQLite with FTS5 are required. The core app runs without
third-party Python dependencies.

```sh
python3 -m flicker_chat
python3 -m unittest discover -s tests -q
```

Use temporary databases and synthetic conversations for tests. Keep runtime
archives, credentials, user exports, private evaluations and raw provider
responses outside commits and issue attachments. Use the [browser
check](docs/accessibility.md) for changes to the interface. The
[case studies](case_studies/README.md) describe offline diagnostics.

Preserve conversation and project isolation, source attribution and request
budgets. For changes to storage or deletion, verify both fresh and existing
archives. Document migration and recovery steps when they change.
