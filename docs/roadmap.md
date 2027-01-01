# Roadmap

Reviewed 2026-12-31 against public revision `13791f5`. The next and exploratory
items describe directions under consideration. See the [README](../README.md)
for setup and current limits.

## Available

- **Chat and projects.** Inspect recall and its sources, correct earlier
  decisions, and keep project chats and files in their own context.
  [Project guide](../README.md#work-in-a-project)
- **Portability and recovery.** Import supported external chat exports, download
  versioned native JSON or normalized imported-chat JSON, and use verified
  SQLite backup and restore for the chat archive. The importer accepts supported
  external formats. Native re-import is planned. [Formats and limits](chat-portability.md)

## Preview

- **Agent rehearsal.** A synthetic rehearsal demonstrates review, receipts, checks
  and undo in memory. [Rehearsal guide](agent-mode.md)
- **Managed project CLI.** Import supplied text into a separate store, preview
  and apply edits, export and undo. [Managed project guide](agent-mode.md#work-on-a-durable-project-copy)
- **Trusted checkout CLI.** Inspect a checkout, test in temporary copies, and
  approve edits. Commands run with your account's file and network privileges.
  [Trusted checkout guide](agent-mode.md#trusted-checkout-cli)

## Next

- **Skills and reviewed edits.** Choose a local folder of existing declarative
  skills, select the origin when names collide, and invoke a slash command in
  chat. Pin and show the skill's origin and revision for each run. Keep one-shot
  instructions separate from user text, the stable prompt prefix and retained
  memory. Preview a diff
  in a managed copy and apply it only after approval of the exact targets, base
  revision and patch. Invalidate approval if the skill or patch inputs change.
  Verify that cancellation leaves files intact and the receipt reports which
  checks actually ran.
- **Portable archives.** Add readable Markdown export and native JSON re-import.
  Verify round trips preserve corrections, attribution and evidence links,
  and that re-importing the same export avoids duplicates.
- **Opt-in project templates.** After the reviewed-edit flow, offer ExecPlan and
  Repo Context for explicitly connected Git repositories, plus a lightweight
  checkpoint for other projects. Show the repository revision the notes describe
  and preview updates for approval.

## Exploring

- **Persistent agents and delegation.** Start with on-demand profiles, scoped
  correctable memory and run history. Try one read-only subagent with fresh
  context and a share of the parent budget. Test cancellation and recovery
  before scheduling unattended runs.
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
