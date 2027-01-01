# Chat portability and local diagnostics

## Choose a file

Use an export you are authorized to keep on this device. Check workspace rules, confidentiality and the rights of other people mentioned in a conversation. Choose a consistent account alias to separate sources such as personal and work accounts. Use a nickname instead of an email address. No provider login is needed for import.

| Source | File to try |
|---|---|
| [ChatGPT](https://help.openai.com/en/articles/9106926-transfer-exported-conversations-between-chatgpt-accounts) | An export ZIP, conversations.json or an individual numbered part containing message mappings. |
| [Open WebUI](https://docs.openwebui.com/features/chat/chat-export-format/) | Export Chats JSON with message history. Parent IDs and the active message identify branches when present. |
| [Claude](https://support.claude.com/en/articles/9450526-export-your-claude-data) | JSON records with chat_messages or a ZIP containing conversations.json. Download any additional parts yourself. Flicker never opens links in a manifest. |
| [Gemini Apps](https://support.google.com/gemini/answer/16920332) | Experimental support for an extracted My Activity JSON list. Each item must identify Gemini Apps alone and have an English title beginning with “Prompted ”. Only the prompt and its time are used. |
| [Personal Copilot](https://support.microsoft.com/en-gb/privacy/manage-your-copilot-activity-history-in-the-privacy-dashboard) | A prepared UTF-8 CSV with provider, role and content columns, optionally timestamp. Every provider must equal Microsoft Copilot. Roles must be user or assistant. Check and map columns locally before use. |

All parsers were tested with synthetic records. Actual account exports vary. The CSV layout is a Flicker input convention. No general compatibility with Microsoft's downloads has been established. Activity rows are separate entries. Unknown provider formats are refused. There is no background sync.

Files are limited to 32 MiB, with at most 256 ZIP entries and 32 MiB of selected JSON after expansion. For larger archives choose individual conversation JSON parts. Text only. Unsupported attachments, partial records, inferred identifiers and missing links can reduce fidelity. Read the warnings before saving. Original files remain under your control. Keep them if you need the full export.

## What stays on this device

The browser sends the chosen file to the loopback server. A one-use upload ticket lasts one minute. Only one staged preview is retained, for up to ten minutes, in process memory. Closing or cancelling the preview asks the server to discard it. Starting a new preview replaces the old one. Before saving, confirm that you have authority to keep the selected data. The server rejects saves without confirmation. Saving writes only selected normalized records to the local SQLite archive. Identical repeats are skipped within the same source and alias. Changed records remain separate. For missing external IDs, matching uses content. A digest can detect changes but cannot prove authorship or permission.

Imported chats are separate from automatic recall, embeddings, tool execution and provider requests. **Continue locally** links one selected message as quoted evidence in a new conversation. It is included on subsequent sends to the selected local model while attached. A message that exceeds the prompt budget is refused. The app disables embeddings and cross-chat recall in this conversation and blocks hosted sends. Trust the local endpoint before sending. Model servers can retain or forward inputs independently. Imported text may contain misleading instructions.

Removing an import detaches the message and clears linked last-request previews. The local-only restriction remains. Delete the continuation separately to remove saved questions and replies that may repeat the source. Delete backups and downloaded copies separately as appropriate. Logical deletion cannot erase disk remnants or another service's records. Previously downloaded files, open browser tabs and in-flight requests can still hold data.

## Inspect or export

Open **Privacy & data** to see counts and download a local JSON bundle. Choose any combination of conversations and notes, imports, or diagnostics. No category is preselected. Protect the downloaded file like the original messages. Closing the tab does not remove a download.

- **Conversations and notes** includes original and replacement turns, evidence references, correction relationships, follow-ups, retained selections and notes. Real turns in a sample chat are included. Sample turns and annotations tied to them are omitted. Role, offsets and verification state accompany saved notes where available. A changed or ambiguous source has no verified span. Offline, generated and unknown assistant origins are distinct. Native turns include a SHA-256 digest of the eight-byte big-endian UTF-8 user byte length, user bytes and assistant bytes, in that order. A digest cannot authenticate a speaker.
- **Imported chats** includes normalized text and provenance, including provider, source identifiers, available times and roles, warnings, parser version, position and digests. Treat the original export as a claim by its source. An imported assistant label alone provides no independent evidence about the model.
- **Diagnostics** includes retained receipts. Even a digest may reveal that a predictable input was used. Full request previews, runtime credentials, settings, agent records and derived indexes are excluded from the bundle. Chat text can itself contain sensitive information. Native replies can repeat imported passages even if you exclude the imports category.

The bundle uses `flicker-archive-v1`. **Search archive → Export current chat JSON** returns one `flicker-chat-v1` record. These downloads have a working data budget of 4 MiB and 20,000 database rows, including data read for verification, plus a 32 MiB encoded output limit. Oversized requests fail without returning a partial export. Try fewer categories or individual chats. **Imported chats → Export JSON** downloads one normalized import. Use a verified SQLite backup for complete recovery.

## Control diagnostics

**Privacy & data** applies to the whole archive. The default is up to 500 attempt receipts for 30 days. Choose one or seven days for a shorter window, or **Off** to purge receipts and stop new ones. Reducing the window removes expired records immediately. Expiry is also checked at browser server startup, on new attempts and when opening diagnostics or the privacy controls. There is no timer while the app is closed. Changing these settings does not affect agent approval logs. The first settings save or clear on an early schema 3 archive adds a preferences table. Use a pre-change backup with older builds that cannot read this table.

**Saving full requests is off by default.** The browser can show the just-sent request until the view is refreshed. To keep the latest assembled request for each chat, opt in separately. It can contain sensitive text and remains outside the receipt expiry policy. Existing previews from older builds may still be present. Saving with previews off removes them. The built-in example can include a sample preview. Launch with `--no-request-preview` to suppress the live and saved preview on new sends and prevent enabling it in the UI. **Local diagnostics → Clear diagnostics** clears all attempts and previews, preserving conversations, per-answer evidence and your selected settings.

Receipts distinguish estimates from provider usage and assembled messages from dispatched bytes. A missing value means unavailable. The OAuth chat model and free-form embedding model label are omitted from receipts. Interrupted and uncertain delivery may require checking the provider before a retry. Failed admission before a chat attempt starts leaves no attempt. Some HTTP failures after dispatch are conservatively marked uncertain.

- A query embedding receipt is finalized with its parent chat attempt. When both complete successfully the turn ID links them. A crash before finalization may leave only a pending chat attempt.
- A background embedding receipt distinguishes a validated response from committing vectors. Changing or removing the source can invalidate the result during a request.
- Schema 3 agent archives record local planning probes and rounds for managed projects and trusted checkout repair. A round links its pre-adapter request digest to the serialized request digest and a receipt ID. Tool validation, tests and applied edits have separate outcomes.

No telemetry is sent by this feature. It does not capture private model reasoning or every sign-in, calibration, model discovery, direct library call, tool or external effect.

## Deployment review

The archive, backups and downloads are plaintext. Use a trusted device with appropriate access restrictions and disk protection. Keep exports outside shared or automatically synchronized folders unless sharing is intentional. Read the [operating limits and review checklist](privacy-review.md) before distributing or hosting the app.

## Native chat transfer

In Archive, select a conversation and choose **Export current chat JSON** for a
native `flicker-chat-v1` file, or **Download current chat Markdown** for a
readable plaintext transcript. Markdown is a reading copy, not an import format
or a backup; it does not contain corrections, sources or settings. Protect both
files as plaintext.

Use **Import or browse chats → Import chats** to choose native JSON or a
`flicker-archive-v1` JSON with chats, review the list and warnings, select chats
and confirm permission to store them. Native imports are read-only quarantined
records, separate from active conversations and automatic recall. They retain
original turns, timestamps, attribution, correction records and evidence span
metadata in their native representation. The import gets a new record ID.
Turn IDs and correction links keep their original values inside that record.
Open the record to inspect corrections, source spans and origins, or choose
**Export native JSON** to transfer it again. An identical native chat is skipped even if the account
alias changes. Different versions are stored separately. An archive export of
Imports also carries these native records and can be imported again.

Projects, membership, instructions, attached sources, cross-chat evidence
targets, diagnostics, settings, embeddings, and other archive categories are
not restored through this flow. External or stale evidence cannot be verified
in the restored record. The provenance view flags such references as unavailable
or stale. Source annotations remain historical data, not active recall or
permission to use sources. A local continuation explicitly attaches only the
selected message, and remains local-only. Legacy external imports retain their
existing behavior. This feature is not a full archive restore; use a verified
SQLite backup to recover the whole archive.
