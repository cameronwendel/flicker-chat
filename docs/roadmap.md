# Roadmap

Reviewed 2027-01-01. Exploratory items describe directions under consideration.
See the [README](../README.md) for setup and current limits.

## Available

- **Chat and projects.** Inspect recall and its sources, correct earlier
  decisions, and keep project chats and files in their own context.
  [Project guide](../README.md#work-in-a-project)
- **Portability and recovery.** Export a readable Markdown transcript or
  versioned JSON. Re-import native JSON as read-only records with correction
  and evidence provenance. Use verified SQLite backup and restore for recovery
  of the full chat archive. [Formats and limits](chat-portability.md)
- **Workflow documents.** Preview ExecPlan and Repo Context templates against a
  user-supplied repository revision, or add a checkpoint to any project.
  [Project guide](../README.md#work-in-a-project)

## Preview

- **Adaptive preferences.** Choose model strengths, confirm the selected
  destination and rate answers. [Routing guide](adaptive-preferences.md)
- **Direct project edits.** Review and undo a local proposal for one
  working file from ordinary chat. [Edit guide](managed-edits.md)
- **Read-only delegation.** Give a local reviewer one supplied source and
  a bounded share of a parent budget. [CLI guide](read-only-delegation.md)

- **Agent rehearsal.** A synthetic rehearsal demonstrates review, receipts, checks
  and undo in memory. [Rehearsal guide](agent-mode.md)
- **Managed project CLI.** Import supplied text into a separate store, preview
  and apply edits, export and undo. [Managed project guide](agent-mode.md#work-on-a-durable-project-copy)
- **Trusted checkout CLI.** Inspect a checkout, test in temporary copies, and
  approve edits. Commands run with your account's file and network privileges.
  [Trusted checkout guide](agent-mode.md#trusted-checkout-cli)

- **Skills and reviewed edits.** Invoke a declarative skill in a project chat.
  A configured local model proposes a replacement for one Working folder file.
  Review and approve the diff before it is applied to the managed copy.
  [Skills guide](agent-mode.md#declarative-skills-in-project-chat)

## Exploring

- **Persistent agents and delegation.** Start with on-demand profiles, scoped
  correctable memory and run history. Integrate the standalone reviewer
  with durable authorization, cancellation and recovery before scheduling
  unattended runs.
- **Action visibility.** Show possible instruction conflicts as advisory alerts,
  alongside distinct events for provider refusals, blocked actions and verified
  effects. Enforce tool and edit permissions before effects. Keep optional
  reasoning summaries outside automatic recall.
- **Interoperability.** Try outbound agent-to-agent (A2A) requests with visible
  data sharing. Start with a built-in exporter interface, then explore isolated
  third-party plugins with scoped access and approval.
- **Media creation.** Explore a dedicated workspace for images, then video,
  with job history and explicit attachment to chat.

Repository discovery starts with user selection. Agent observations enter
durable project memory only after user confirmation.
