# Flicker Chat

**Local-first AI chat with memory you can inspect.**

Pick up a long conversation, recover an earlier decision, and open the exact
message it came from. Flicker keeps the complete archive on your machine and
builds each model request from recent exchanges and relevant older passages.
Sending less repeated context can lower input costs as conversations grow.

[Try the demo](#try-the-demo) · [Quick start](#quick-start) · [Memory and request building](#how-a-request-is-built) · [Benchmarks](#what-smaller-requests-can-save) · [Roadmap](docs/roadmap.md)

## Try the demo

Run this command from the checkout with Python 3.11+ and SQLite FTS5.

```sh
python3 -m flicker_chat --demo
```

Where should the crew record the foghorn? In **North Point field notes**,
Flicker finds the east pier in turn 5. The demo records a new decision in
turn 13 and marks turn 5 as replaced. Three unrelated notes move the update
out of recent context. When the demo repeats the question, the old wording
leads to the **sheltered west steps**.

The terminal prints the source turns for both searches.
The sample replies are prewritten. Recall runs locally with no model, key
or account. Each run uses a fresh in-memory archive and exits without
opening your chat database.

## What Flicker gives you

- **Recall you can check.** See which messages went into a reply, jump to the
  original source, and mark a decision as replaced so future recall can use
  the correction. Word and identifier search works out of the box, with
  optional local embeddings for semantic recall.
- **Projects with their own context.** Keep chats, instructions, reference
  files and editable working copies together. Each project starts with
  project-only recall.
- **Choice of models.** Connect a local model or bring an API key. Pin a model,
  rotate keys, or let Adaptive routing choose among eligible models using
  session budgets and available rate-limit signals.
- **An archive you control.** Import supported chat exports, search and export
  your data, and use Recall only without an account. If you choose a hosted
  model, it receives the selected context for each request.

## What smaller requests can save

### Live API results

A historical OpenRouter test used Mistral 5 Nano on the same 360-exchange
synthetic conversation for both strategies. The table compares sending
full history with Flicker’s lexical recall.

| Condition | Reported API charges, full history → Flicker | Correct recall answers | Usable responses |
|---|---:|---:|---:|
| Continuous replay | $0.04612 → $0.04812 (**4.3% higher**) | 48/48 → 46/48 | 394/408 → 374/408 |
| After ~38 minutes idle, measured follow-ups | $0.12691 → $0.04874 (**61.6% lower**) | 47/48 → 46/48 | 399/407 → 363/407 |

Flicker used about **94% fewer input tokens** in both runs. In continuous
replay, roughly 90% of full-history input was served from cache and Flicker
generated more output. After idle gaps, neither arm reported cache reads
on the measured follow-ups. Flicker answered one or two fewer recall probes
correctly and returned fewer usable responses in both runs.

The [showcase benchmark report](https://github.com/cameronwendel/flicker-chat-showcase/blob/main/BENCHMARKS.md)
includes the exact charges, cache reads, output counts, grading method, and
cost per correct answer. These historical results cover one workload and
model.

### Offline replay on the public app

In a reproducible offline replay of **5,390 synthetic sends**, Flicker’s
lexical recall used **86.4% fewer estimated input tokens** than sending raw
full history. The estimate dropped from **23.5 million to 3.21 million** input
tokens. With the same scripted outputs and illustrative uncached rates, the
estimated total went from **$18.07 to $2.81**.

The replay measures request size and retrieval. It supplied **593 of 609**
labeled source spans in a separate set of recall probes. Real costs depend
on the model, output length, conversation and provider caching.
[Read the benchmark and reproduce it locally](docs/context-cost-benchmark.md).

## Quick start

Run the app from the checkout on macOS or Linux with Python 3.11+ and SQLite FTS5.

```sh
python3 -m flicker_chat
```

Open the loopback URL printed in the terminal. This starts regular chat.
**Recall only** saves each message and shows an extract from the top older
match when available. Use **Model settings** to connect a model.

To repeat the demo yourself, open **North Point field notes** in a new
archive. Regular chat saves these changes.

1. Ask “Where should we record the foghorn to avoid wind noise?” Open turn 5
   to see the original east pier decision, then close the source view.
2. Send “Move the recorder to the sheltered west steps.” Open turn 5 again,
   choose turn 13 and select **Mark as replaced**. Both originals stay readable.
3. Send three separate notes about packing a dry bag, labeling spare cables
   and bringing the tide chart. Repeat the first question.
   The top match should now point to turn 13.

For the scripted repair or work on a real checkout, see
[Choose a workflow](docs/agent-mode.md#choose-a-workflow). Review the
[contributing guide](CONTRIBUTING.md) before working on the source.

## Native runtime

Flicker targets macOS and Linux with Python 3.11+ and SQLite FTS5. No
container service is required. Run `python3 -m flicker_chat.native_runtime doctor`
for [fixed host diagnostics](docs/agent-mode.md#native-runtime-diagnostics).
A blocked execution check still allows chat and managed project inspection.
The separate [trusted checkout CLI](docs/agent-mode.md#trusted-checkout-cli)
supports reversible edits, persistent Python and shell sessions, and unittest
repair. Executed code has your account's file and network access.

## Bring your chats into Flicker

Choose **Imported chats → Import chats**, or open **Search archive → Import or browse chats**.
Drop one file, check the preview, filter by title, select chats, confirm your authority to store them and choose
**Import selected**. The imported archive has its own search. **Undo this import** removes
only newly saved records from the batch. You can also remove one imported chat or export
it as JSON. Flicker JSON imports reopen as read-only records with their saved
provenance. Use **Search archive** to download the current chat as Markdown or
JSON. See [formats, data use and deletion](docs/chat-portability.md).

Open **Privacy & data** to count records, export selected categories, set diagnostic
retention (off, one, seven or thirty days) or opt into saving the latest full request
for each conversation. The live inspector can show a request just after you send it.
Use `--no-request-preview` to disable both live and saved previews on new sends.
**Local diagnostics → Clear diagnostics** removes older previews and attempt receipts.
The original conversation and evidence references remain available.
See the [privacy and deployment review](docs/privacy-review.md) before sharing an archive or operating a service.

This version uses **schema 3**. For an existing ordinary archive follow the
[verified upgrade instructions](#verify) before starting. The upgrade uses a new
copy and a separate recovery backup. Existing version 2 agent pairs keep their
previous features. Keep the pair together and use a fresh agent archive for the new features.

## Work in a project

Choose **Projects → New project** in the sidebar. Enter a name, choose whether
to include personal recall on local models, and add optional project-only
model instructions. Drop files or folders, or use either file picker. Open a
project to see just its chats. Its name in the sidebar opens files and settings.
Choose **Chats** to return to personal conversations.

- **Reference files** are read-only copies. **Working folder** files can be
  created or edited in Flicker. Both preserve relative subfolder paths and
  can be downloaded as ZIPs. Flicker never edits the original upload or runs
  its code. The browser workspace accepts up to 80 UTF-8 text files, 64 KB
  each and 512 KB total per project.
- **Project only** is the default. Automatic memory can use relevant recent
  or older turns from this project's chats. **Project and personal chats on
  local models** requires confirmation before personal recall is enabled. A project chat
  that uses a personal source becomes local-only. Personal chats never draw
  automatically on project chats. **Forget personal links** restores project-only
  recall, removes direct personal-source links and clears affected request
  previews. It keeps earlier replies and the original chats. Affected chats
  stay local-only and are excluded as sources for other project chats while
  personal recall is off.
- A send can include matching project file excerpts. Open a file and choose
  **Use in next message** to select an excerpt explicitly. File text is quoted
  as evidence. The provider you choose can receive the relevant excerpts and
  project instructions. Saved turns record paths, span offsets and digests of
  files supplied. Editing or removing a file marks its historical sources stale.
- **Workflow documents** offers optional ExecPlan and Repo Context templates
  for a user-described repository snapshot, and a checkpoint for any project.
  Enter the repository label, revision and working-tree status yourself; Flicker
  does not inspect Git or verify those assertions. A revision checkpoint records
  the binding but does not update or verify earlier notes. Changes to other
  managed project files make the binding stale until you update it. Review each
  proposed addition before applying it; existing text is preserved. Opted-in
  workflow documents are excluded from automatic recall, while unrelated files
  retain their existing behavior. Open a workflow document and explicitly attach
  it to include it in a message. Project downloads and exports include the files.
- **Propose file edit.** Type a change in project chat, choose one Working
  folder file and review a local model's diff. Apply or undo the change
  on the managed copy. [Edit guide](docs/managed-edits.md)
- **Skills preview.** Choose a local skill folder and invoke a declarative skill
  in project chat. A trusted local model proposes a change to one Working
  folder file for you to review and approve. [Skills guide](docs/agent-mode.md#declarative-skills-in-project-chat)
- **Privacy & data** can export projects, instructions and files, and the
  archive backup includes all project data. Deleting a project deletes its
  chats and files after confirmation. A file excerpt already incorporated in
  a saved reply or retained request preview may still appear there until that
  chat or preview is deleted.

## Run with oMLX

Start the server in the oMLX app and run this from the project directory.

```sh
python3 -m flicker_chat --omlx
```

Open [Flicker Chat](http://127.0.0.1:8765). The preset selects `Granite-4.0-H-Tiny-4bit-DWQ` on loopback port 8000, a 32,768-token context window and up to 512 output tokens. Install the model in oMLX first, or adjust the model and limits to match your local server. Stop Flicker Chat with Control-C. Run one server per database.

Add `--offline-only` to refuse hosted model connections while allowing local
loopback models, including embeddings. For example, run
`python3 -m flicker_chat --omlx --offline-only`. This restricts Flicker Chat
model transports; it is not a network sandbox for other software or for the
local model server. Per-request terminal approvals and an audit trail are
available in the separate agent preview.

## Try the agent preview

For a scripted repair, follow the [browser rehearsal](docs/agent-mode.md#browser-rehearsal)
instructions to start a separate agent archive. The built-in example checks
and undoes an edit in memory. Regular chat and project Skills use the
[ordinary launch command](#quick-start).

For a single [read-only review](docs/read-only-delegation.md), supply one
text source to a local model with a bounded share of a parent budget.

To check a proposed Python edit in memory, use the [headless client](docs/agent-mode.md#inspect-and-check-your-own-python-edit).
Choose the [managed project CLI](docs/agent-mode.md#work-on-a-durable-project-copy)
to edit a stored copy, or the [trusted checkout CLI](docs/agent-mode.md#trusted-checkout-cli)
to work with selected files on disk. The latter can run code with your
account’s permissions and write approved edits back to the checkout.

## Connect another model

Click the model name in the composer. Choose the provider, enter the model ID and supply a key when required. Local discovery checks the selected loopback port via `GET /v1/models`. Select **Find models** or enter an ID manually. **Generation controls** offers optional sampling and reasoning overrides.
Blank fields keep server defaults. Unknown model support is labeled and the
endpoint may reject a setting. **Apply settings** validates the fields. Sending the next message tests inference. Selecting a hosted destination sends the current input and selected history to that provider on every subsequent send in this browser session, including when you change conversations. Provider charges may apply.

The server also accepts a default provider configuration at startup. Use `--provider` and `--model`, and set only the corresponding environment variable through your shell or secret manager. Do not paste keys into chat, command arguments or repository files.

| Selection | CLI provider | Server environment variable | Protocol |
|---|---|---|---|
| Local | `local` | `FLICKER_CHAT_LOCAL_KEY` if needed | Loopback chat completions |
| OpenAI | `openai` | `OPENAI_API_KEY` | [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | [Messages](https://platform.claude.com/docs/en/api/messages/create) |
| Google Gemini | `google` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | [generateContent](https://ai.google.dev/api/generate-content) |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | [Chat Completions](https://openrouter.ai/docs/api/reference/overview) |
| Grok | `xai` | `XAI_API_KEY` | [Grok Responses](https://docs.grok.com/developers/rest-api-reference/inference/responses) |
| Groq | `groq` | `GROQ_API_KEY` | [Chat completions](https://console.groq.com/docs/api-reference#chat-create) |
| Together AI | `together` | `TOGETHER_API_KEY` | [Chat completions](https://docs.together.ai/docs/inference/chat/overview) |
| Mistral | `mistral` | `MISTRAL_API_KEY` | [Chat](https://docs.mistral.ai/api/endpoint/chat) |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | [Chat completions](https://api-docs.deepseek.com/api/create-chat-completion) |

```sh
python3 -m flicker_chat --provider local --model MODEL_ID --model-port 1234 --context 32768
python3 -m flicker_chat --provider openai --model MODEL_ID --context 128000 --target 6000 --max-output 1024
```

Text adapters send a fresh request with no provider conversation ID. ChatGPT plan usage streams through the Responses API and displays the complete answer. The inspector displays common messages before provider-specific formatting. Server failures leave the saved exchange unchanged. Hosted destinations use fixed HTTPS endpoints. Local servers must support `/v1/chat/completions`.

Typed keys stay in the server process. The browser retains an opaque session ID in session storage. To discard the session override, apply **Recall only**. Closing a tab alone may leave its key in server memory until eviction or process shutdown. Restarting clears pasted keys. Startup credentials remain available to new sessions until the server stops. This is a single-user loopback app. Run it on a trusted device. Conversations, local vectors, imports, diagnostic receipts and any saved request previews are stored unencrypted in the Git-ignored `.data/harness.sqlite3`. Deletion removes the conversation and dependent app records. Backups, disk remnants and model-server logs are outside its control.

### Choose a model or let Flicker route each turn

Use **Chat model** below the message box. **Choose a model…** opens the ordinary settings for a single provider or a local server. **Adaptive** and **Round robin** open setup the first time. You can also open **API key routing** from the sidebar.

Enter two to six hosted model IDs, their API keys, context and output limits, and session token budgets. You can use one key for different models from the same provider. Give those entries the same session budget. They share usage, holds and cooldowns. Confirm that each destination may receive your messages and selected conversation context. The composer shows the next model and host. Saved replies identify the provider and model used.

- **Adaptive** compares the fraction of each session budget left with any reported request and token limits. It chooses the model with the largest remaining share of its tightest limit and rotates ties by default. The routing panel shows each exact fraction, limiting windows and expiry times. During setup, you can let the lowest mean observed latency break exact ties once every tied model has three successful samples. Timing depends on the request and reply lengths. The same model can handle consecutive turns.
- **Round robin** takes turns across eligible models. Two available models alternate A → B → A.
- **A specific model** stays selected until you switch. If it becomes unavailable, sending stops. Even models excluded from automatic routing can be selected manually.
- **Optional content preferences** let Adaptive favor the models you choose for code, math, corrections, long messages or general chat. Only eligible routes with at least 98% of the best headroom compete. You confirm the destination before each send. [Signals, answer ratings and reset](docs/adaptive-preferences.md)
- **Manage routing…** lets you check which models participate in Adaptive and Round robin. Saving the choices keeps keys and usage counters and resets reasoning effort to the provider default.
- **Effort** controls reasoning for compatible adapters. **Default** omits the override. Automatic modes offer the levels shared by all included adapters. If the control is hidden, choose a compatible model or adjust membership. Direct Anthropic, Google and ChatGPT plan connections do not expose this control in Flicker. A particular model may still reject a level. Check the model documentation, for example [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [OpenRouter reasoning](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) or [Grok reasoning](https://docs.grok.com/developers/model-capabilities/text/reasoning).
- **Refresh usage** rechecks local eligibility after cooldowns. Flicker uses response metadata without querying account balances. Providers may share limits across keys. The panel separates reported tokens from estimated holds for missing usage or uncertain delivery. Each request needs room for its input allowance and maximum output. Actual usage can exceed estimates. Set spending limits with the provider.
- **Disable routing** clears the pool and its counters and returns to Recall only. Enabling a pool replaces the current chat settings. Keys live in server memory and may outlast a closed tab. Restart the server to clear all sessions.

Routing is opt-in for ordinary hosted chat. It excludes provider sign-in, offline-only mode, agent mode and local-only chats. A failed message is never automatically sent again. Local recall rebuilds context for each turn. Switching providers, keys or models can reduce prompt-cache hits and increase cost. See [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) and [OpenRouter prompt caching](https://openrouter.ai/docs/guides/best-practices/prompt-caching).

### Provider sign-in

Open Flicker Chat at the `http://127.0.0.1` address printed at startup. In **Model settings**, choose a provider and select **Provider sign-in**. For OpenAI, approve in the provider tab first. For other providers, enter a model ID before approval. Sign-in credentials live in the server process for the browser session. Restart to clear local credentials. **Disconnect** switches the session to Recall only. It attempts remote session revocation for ChatGPT. Manage other grants and keys in the provider account. `--offline-only` and `--agent-mode` disable provider sign-in.

| Provider | Setup and billing |
|---|---|
| OpenRouter | Available without server configuration. Approve the inference key and review its credit limit and suggested one-day expiry. OpenRouter bills the selected account or workspace. [OpenRouter OAuth](https://openrouter.ai/docs/guides/overview/auth/oauth) |
| OpenAI | Install optional `PyJWT[crypto]` in the server’s Python environment. Generate a UUIDv4 URN once with `python3 -c 'import uuid; print(uuid.uuid4().urn)'` and set `FLICKER_CHAT_OPENAI_HOST_ID` to that value for subsequent launches. Inference uses eligible models and usage under the selected ChatGPT plan. Repeat sign-in within the same server session reuses the issued registration. [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source) |
| Anthropic | Configure a Claude Platform linked-billing app with an operator service account, a default workspace, and an active customer profile. Set `FLICKER_CHAT_CLAUDE_OAUTH_CLIENT_ID` and `FLICKER_CHAT_CLAUDE_OAUTH_USER_PROFILE_ID`. Provide either `FLICKER_CHAT_CLAUDE_OAUTH_CLIENT_SECRET` or `FLICKER_CHAT_CLAUDE_OAUTH_ASSERTION_FILE`, an absolute path to an owner-only file kept current by your identity provider. Register `http://127.0.0.1:8765/auth/callback` with Claude, adjusting the port to match the server. Sign in again when the short-lived token expires. Deployments that enable Offline access in Claude may also set `FLICKER_CHAT_CLAUDE_OAUTH_OFFLINE_ACCESS=1` for in-session refresh. If that refresh token is lost when the process stops, an administrator must unlink the customer before issuing another. [Claude linked billing](https://platform.claude.com/docs/en/manage-claude/oauth-apps/linked-billing/link-and-bill-a-customer) |
| Google Gemini | Configure a Google OAuth **Desktop app** and set `FLICKER_CHAT_GOOGLE_CLIENT_ID`, `FLICKER_CHAT_GOOGLE_CLIENT_SECRET` and `FLICKER_CHAT_GOOGLE_PROJECT`. Enable billing and the Vertex AI API for that project and grant the Google user inference access. Inference uses the project’s global Vertex AI endpoint and charges that project. [Google desktop OAuth](https://developers.google.com/identity/protocols/oauth2/native-app), [Vertex AI endpoints](https://docs.cloud.google.com/gemini/platform/resources/locations) |
| Grok | Use a Grok API key. The public inference API documents key-based access. Grok Build’s partner OAuth authorizes the separate Grok Build API. [Grok inference authentication](https://docs.grok.com/developers/rest-api-reference/inference), [Grok Build OAuth](https://docs.grok.com/build/agents-window/security/oauth-applications) |

#### ChatGPT plan selection and testing

After approval, select a model from the [account catalog](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference) and choose **Apply settings**. Each new sign-in requires a fresh selection. **Refresh models** checks the current account again. To use a different account, disconnect and open the app in a fresh browser session. Signing in again in the original session reuses its registration.

**Output reserve** leaves space for a reply when packing a known context window. ChatGPT can generate more tokens. The [plan route](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations) omits the output cap and generation overrides. The inspector retains the original messages. Only the leading system instruction moves into the Responses `instructions` field.

To check the connection, use a disposable archive. With `FLICKER_CHAT_OPENAI_HOST_ID` set and `PyJWT[crypto]` installed, run the following from the repository root.

```sh
(
  set -eu
  umask 077
  python3 -c 'from flicker_chat.oauth_openai import load; assert load() is not None'
  run_dir="$(mktemp -d)"
  printf 'Test directory %s\n' "$run_dir"
  python3 -m case_studies.oauth_stream_diagnostic \
    --diagnostic-output "$run_dir/events.jsonl" -- \
    --db "$run_dir/synthetic.sqlite3" --port 18766 --max-output 4096
)
```

1. Sign in and apply an available model. **Test saved model** sends only `What is 2 + 3?` and checks for a completed stream with the exact answer `5` after trimming whitespace. It saves no exchange.
2. Select **Done** and **New conversation**, then send the same question through chat. This adds Flicker’s trusted instruction and should save one exchange. Both sends use the selected plan or credits. Neither automatically switches to an API key.
3. On failure, check the displayed category and [recovery guidance](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery). The optional JSONL file records only status and allowlisted error categories. An empty file alone cannot establish success. **Disconnect** and stop the server with Control-C.

## How a request is built

1. **Budget** — With a known model window the automatic target is 10% of context, rounded down, bounded to 512–4,096 estimated input tokens and reduced as needed to reserve output. An explicit input target overrides the automatic cap if it fits. The estimator counts compact JSON at one token per three ASCII bytes plus one per non-ASCII byte, 32 tokens per request and eight per message. The inspector also shows actual input usage when the endpoint reports it. Provider tokenization may differ. The app does not silently truncate the current message.
2. **Fallback** — With an unknown window, the old 8,192-byte messages limit and 3,072-byte encoded current-input limit remain. These are reproducible engineering limits. They have no special relationship to model token windows. A separate 1 MiB HTTP body limit applies to the local app.
3. **Hot** — By default the last three exchanges receive age-based retention scores. A two-turn half-life brings the score below 40% after three turns. On eviction the app stores an extractive Q&A record and indexes the original exchange. When space is tight, Flicker tries to keep the latest two complete exchanges, then one, while preserving selected evidence and visible user terms matching the question. The inspector separates system and input costs and identifies excerpts and turns skipped for space.
4. **Active** — Search older text within the current conversation. Match identifiers, rank by coverage and speaker, and choose excerpts near query terms. Where enabled, combine local vector and lexical results by reciprocal rank fusion. Follow explicit replacements and deduplicate sources before packing.
5. **Active-passive** — Show associations from shared terms one hop away. They spend zero input budget until relevant on a later turn.
6. **Passive** — Keep the rest on disk, available for later retrieval.

Open **Request plan** in the inspector to see which sources fit and why others stayed out. Full corrections and fallback excerpts show separate costs against the room available at each decision. The final totals include framing and any space returned to recent turns. The plan stays in the local request preview and follows its storage setting. It adds no model input.

Under **Recall options for this tab**, choose a recent window of 3, 4, 6 or 8 exchanges for this conversation. The corresponding half-lives are 2, 3, 4 and 6 exchanges. Longer windows may send more history to the selected provider and leave less room for recall. The search index still starts after three exchanges. **Extend short exchanges** can use spare room for one more exchange of at most 96 estimated tokens when the full window averages at most 48. This extension starts off.

Rate a recalled turn **Useful** or **Not useful** to reorder existing matches for similar questions. Ratings also order eligible linked sources and sources in an already selected cross-chat pair. They cannot expand the search scope, resolve an ambiguous association, override a correction or force an oversized pair into the request. The tab keeps up to 32 ratings per conversation. Clear them from the inspector or reload the page. Reloading also resets the window choice. A saved preview can still show which rating affected that request. For an incorrect fact, mark a replacement instead.

Open a source and choose **Pin exchange** to include both speakers in future requests in this chat. Up to five pins are stored in the archive. If intact pins cannot fit, the send stops. Changed or replaced pins become inactive and remain removable. A pin can send the full exchange to a hosted model. Native imports preserve pins as read-only provenance.

Saved notes retain the selected speaker and character range. Older notes without a range can be used only if the words occur once across the entire exchange. Ambiguous notes remain stored but hidden. Select and save the intended passage again to use it. When a query names an identifier such as `UL-109`, an automatically recalled note or retained passage must contain a matching identifier. Explicit one-time selections still work across identifiers. Lexical recall skips indexed exchanges whose text no longer matches the archive. An edit during generation marks the original receipt stale.

To correct a decision, send its replacement as a new message, click the earlier turn number, select the later exchange and choose **Mark as replaced**. The whole older exchange is suppressed from future requests, including while recent. A later search matching the old wording can bring back the replacement. The originals remain readable and the link can be undone. The last request stays as it was sent. Repeated mentions in unrelated exchanges are unaffected.

When a replacement changes only part of an earlier message, open the replaced turn, select the words that still apply, and confirm **Include selected passage once**. The next request includes that selection and the complete current replacement. The selection is not automatically attached to later messages. Both source references are saved with the answer. If the source or replacement changes, select the passage again. Messages containing CRLF line endings cannot currently be selected safely in this control. The model may repeat supplied text in its answer, and that answer can later appear in conversation history.

### Follow up on a question or commitment

Click a turn number, then **Open question** or **Commitment**. The inspector lists tracked items in the current conversation. Tracking does not add extra context on its own. The message can still appear through ordinary recent history or a search match.

- Choose **Include my note in next message** to send the original user text once, without its prior assistant reply. The selected note counts against the budget. If the full note cannot fit, the app stops before sending. Remove the attachment or raise the target.
- Open the item, choose a later exchange and use **Mark resolved**. You can reopen it, inspect the resolution or stop tracking. To select a resolution outside the visible page, load earlier turns first.
- Replacing a tracked source hides the old item until you undo that correction. Replacing its resolution reopens the item for review. The original conversation and any saved last-request trace remain intact.

Tracking is explicit and covers one user message per item. The app does not automatically classify promises or infer completion.

### Optional semantic recall

```sh
python3 -m flicker_chat --omlx --embedding-model EMBEDDING_ID --embedding-port 1234
```

For queries with codes such as `UL-109`, a vector boost requires all requested codes in the source. After fusion, Flicker checks the actual excerpt, tries centering it on the codes if needed and drops a vector-backed excerpt that still lacks them. Lexical matches can cover separate parts of a comparison. An explicit replacement can omit the obsolete code. Matching a code alone does not establish that a requested detail exists.

This experimental adapter is off by default. In Model settings, enable semantic recall and choose a local model, port, input profile, revision and threshold independently of the chat model. Settings apply to all conversations while the server runs and reset on restart. Use a trusted local server that supports `/v1/embeddings`. The embedding model is independent of chat generation. The background worker indexes cooled exchanges after a successful send and retries failures. Queries search vectors from the current conversation and fall back to lexical retrieval if the server fails. Existing conversations are queued when a new message is successfully sent with embeddings enabled. The 0.50 similarity cutoff is experimental.

If embedding settings change or are disabled while the background worker is processing a batch, that batch can still finish using the previous local endpoint. Browser sends and settings changes reject stale embedding settings; worker dispatch cancellation and scoped grants remain planned work.

Start Flicker Chat with `--association-pilot` to try one extra source in local
chat or offline recall. The pilot stays within the current conversation and
uses space left after recent and directly relevant turns. A current saved
`supports` or `resolves` link gets priority and works without embeddings.

With semantic recall enabled, the pilot also checks up to three turns similar
to the older sources in the prompt. If no saved link was added, one matching
user message can appear as a **possible connection**. It must share a name
or identifier with the visible user text and mention a requested detail
missing from it. For example, a concert booking names a venue and a separate
message about that venue names the adapter to bring. This English-language
heuristic can miss connections or make mistakes. The inspector shows the
source, similarity, shared name or ID, and matched words. Competing matches
and general `related` links remain suggestions.

Choose the correct `--embedding-profile` for the encoder (`plain`, `bge`, `minilm`, `e5`, `qwen3` or `embeddinggemma`). Set `--embedding-revision` to identify the exact model weights and change it whenever they change. The server cannot verify a same-width weight change. Embedding inputs include local conversation text. The endpoint must be trusted.

### Automatic recall across chats

Add `--cross-chat` to your normal launch command to let local and offline
sends search eligible native conversations. Samples, imported records and
continuations of imported messages are excluded. Some archives lack the extra source table.
To enable the feature on one, use the verified `--upgrade-from` procedure
below and launch with `--db` pointing to the new copy. This example uses
a current archive and EmbeddingGemma on a trusted local server.

```sh
python3 -m flicker_chat --omlx --association-pilot --cross-chat --embedding-model EMBEDDING_ID --embedding-port 8000 --embedding-profile embeddinggemma
```

Use the ID and profile for your trusted local embedding server. With embeddings
enabled, the background worker indexes **user messages from eligible native
chats**, including short conversations and recent turns. This uses additional
disk space and local inference. Word and identifier matching also works while
the index fills or when embeddings are off. The association pilot for the
current conversation is an independent option.

Even the first question in a new chat can draw on another conversation.
After packing current context, Flicker can include up to two whole user
messages. It can follow one shared name or identifier to a detail in a
different chat. Open an **Other chat** source to see the original. Chat
letters identify sources within one request. Check the passages before
relying on a connection.

Restart without `--cross-chat` to stop automatic archive retrieval and
processing of its index queue. Stored vectors and prior replies remain.
When a reply uses cross-chat evidence, the destination conversation becomes
local-only. This restriction survives deletion of the original source.
Start a fresh conversation to use a hosted provider. Older replies whose
source links were already deleted before upgrading cannot be identified.

### Archive search

The archive search can browse the current conversation or all non-sample conversations, filter by local dates, and open a dated turn in its surrounding context. Search reads the local database and does not add cross-conversation results to a model request. Older turns without a recorded timestamp remain undated. New successful turns record start and completion times.

## Verify

See [accessibility checks](docs/accessibility.md) for the optional keyboard, layout and synthetic routing browser test.

To create a verified, unencrypted snapshot without starting the app, provide
explicit paths to an existing archive and a new backup file:

```sh
python3 -m flicker_chat --db /path/to/archive.sqlite3 --backup-to /path/to/new-backup.sqlite3
python3 -m flicker_chat --restore-from /path/to/new-backup.sqlite3 --db /path/to/new-directory/restored.sqlite3
```

The destination directory must already exist. Restore requires a fresh path and
writes a `restore_report.json` beside it. Backups may contain private or deleted
conversation data and are not encrypted. These maintenance commands do not yet
provide a full app-data backup. Startup refuses archives that need an upgrade
instead of automatically changing them. To upgrade a supported older archive,
stop older Flicker Chat processes first and choose two new paths:

```sh
python3 -m flicker_chat --upgrade-from /path/to/old.sqlite3 --db /path/to/new.sqlite3 --recovery-backup /path/to/new-backup.sqlite3
```

The upgrade creates a recovery backup and validates a new archive, leaving the
original in place. Stop older Flicker Chat processes before using an archive: the
new lease coordinates updated processes, not older versions. A hard stop during
publication can leave partial artifacts. Before opening an upgraded archive,
confirm that the command completed successfully and wrote a verified
`<database>.upgrade_report.json` beside the new database. If the upgrade was
interrupted, preserve the original, recovery backup and partial outputs. Avoid
starting the app at the interrupted destination. If the file is absent, startup
can initialize an empty archive there. With old processes stopped, retry the
upgrade from the original using a fresh destination and a fresh recovery backup
path. Open the newly verified archive by passing its path with `--db`.

```sh
python3 -m unittest discover -v
python3 benchmark.py
python3 -m case_studies --context 32768
```

The [context and cost benchmark](docs/context-cost-benchmark.md) compares synthetic request sizes, recall coverage and illustrative API costs.

The 10,000-turn test uses fixed-width filler and one target. The 1,200-exchange retrieval benchmark compares lexical ranking with token overlap on the latest 20 exchanges. The 24 case studies compare the actual three-turn request builder with and without archive retrieval. Open **Case studies** in the app to compare saved Granite answers and required evidence without making another model call.

## License

Flicker Chat is available under the [MIT License](LICENSE).
