# Using the local agent preview

## Choose a workflow

For [regular chat](../README.md#quick-start), run `python3 -m flicker_chat`.
For a quick look at recall and corrections, run
[`python3 -m flicker_chat --demo`](../README.md#try-the-demo). The demo
finishes in the terminal and discards its in-memory chat.

| Goal | Where to start | What can change |
| --- | --- | --- |
| Chat, recall or use [Skills](#declarative-skills-in-project-chat) | Regular chat in the browser | Your chat archive and managed project copies. Uploaded originals stay on disk unchanged. |
| [Rehearse a repair](#browser-rehearsal) | Separate server with `--agent-mode` | A scripted edit to a built-in example is undone in memory. The agent archive keeps the run history. |
| [Check a proposed edit](#inspect-and-check-your-own-python-edit) | Agent CLI with `--headless` | Supplied text is checked in memory. The agent archive keeps job metadata. |
| [Keep versions of supplied files](#work-on-a-durable-project-copy) | `python3 -m flicker_chat.project_cli` | A separate SQLite store keeps the imported copies and revisions. |
| [Test or edit a real checkout](#trusted-checkout-cli) | `python3 -m flicker_chat.checkout` | Inspection is read-only. Trusted commands can run code with your privileges and approved edits can change selected files on disk. |

## Browser rehearsal

Use Python 3.11 or later with SQLite FTS5. Stop regular chat with Control-C
if it is using port 8765. Start a fresh agent archive in a private directory
and keep this shell open for later examples. The agent database, audit
files, backups and saved terminal output are unencrypted. Keep them out of
version control.

```sh
agent_dir=$(mktemp -d)
python3 -m flicker_chat --agent-mode --db "$agent_dir/agent.sqlite3"
```

Open [Flicker Chat](http://127.0.0.1:8765), choose **Agent rehearsal** and
select **Start a rehearsal**. The script finds a Python function in the
bundled example, reads its lines and proposes a change. Close the tab,
reopen the app and select the waiting run. **Inspect receipt** shows the three synthetic request and
response pairs, timings, tool results and hashes. A change to a pinned fixture
omits the affected raw value until reviewed. The preview waits for up to five
minutes from submission. **Apply in memory, check and undo** compares the
syntax tree with the expected one and restores the original bytes in memory.
The rehearsal runs no project code and cannot edit a checkout. Cancelling a
run prevents later results from taking effect.

The local server must be running for background work. Stop it with Control-C
before opening the same archive in another process. A restart preserves the
rehearsal's event wait until expiry. Lost running claims become uncertain and
never retry automatically. A watchdog thread checks deadlines independently
of the worker. It cannot terminate a hung interpreter or keep the laptop awake.

To return to regular chat, stop the agent server with Control-C and run
`python3 -m flicker_chat` with your usual chat archive.

## Inspect and check your own Python edit

The command-line client accepts one UTF-8 JSON line per invocation. The
`files` object is the whole snapshot. Paths name entries in that object.
There is no working-directory scan, model request, import or disk edit.
Provide only the text you intend to inspect. Standard output can contain your
source, instructions and diff. Keep it private. The archive retains job metadata,
hashes and verification counts. Status and the browser cannot retrieve that source.

First create the [agent archive](#browser-rehearsal), then stop that server
with Control-C. Run these commands in the same shell. Use a new submission
ID when repeating the example.

```sh
agent_job() {
  python3 -m flicker_chat --agent-mode --db "$agent_dir/agent.sqlite3" --headless
}
agent_job <<'JSON'
{"operation":"inspect","files":{"calc.py":"def square(n):\n    return n+n\n"},"path":"calc.py","query":"square","pattern":"**/*.py"}
JSON
agent_job <<'JSON'
{"operation":"plan","submission":"edit1","files":{"calc.py":"def square(n):\n    return n+n\n"},"path":"calc.py","start":2,"end":2,"replacement":"    return n*n\n"}
JSON
```

`inspect` returns matching paths, search hits, numbered lines, Python symbols
and applicable root-to-directory AGENTS.md text where supplied. Treat that text
as untrusted. Optional `start` and `end` bound the read to at most 200 lines.
`plan` takes a replacement you provide and previews an inclusive, one-based
line range. Keep or omit the final newline deliberately. Review the diff and
diagnostics. Copy the actual `run`, numeric `generation` and `digest` from the
last status into the next command. Replace the example values below.

```sh
agent_job <<'JSON'
{"operation":"check","run":"RUN_FROM_PLAN","generation":3,"digest":"DIGEST_FROM_PLAN","files":{"calc.py":"def square(n):\n    return n+n\n"},"path":"calc.py","start":2,"end":2,"replacement":"    return n*n\n"}
JSON
```

A change to any supplied file or edit invalidates the preview. On success,
`content` is the updated file. This result certifies only Python AST parsing and
exact in-memory undo. A syntactically valid edit can still be wrong. On syntax
failure the output includes diagnostics and withholds the edited file.
Use `{"operation":"status","run":"RUN_FROM_PLAN"}` or
`{"operation":"cancel","run":"RUN_FROM_PLAN"}` for either job type.

Commands are capped at 8,192 bytes including framing, with 1,024 extra bytes
for `check` to carry the receipt. A job response replays its events in order
and ends in one versioned status. Exit 0 means a successful operation, 2 means
waiting or blocked, 3 means invalid, failed or cancelled, and 4 means uncertain.
Startup and argument errors precede that protocol and use stderr.

For the browser's scripted task, use `{"operation":"submit","submission":"demo"}`,
then `{"operation":"resume","run":"…","generation":3,"digest":"…"}` with the
current generation and waiting event's `artifact_hash`. `{"operation":"list"}`
lists the 20 latest scripted jobs only. A resume event grants no external access.

## Model requests and archive recovery

Agent mode allows only loopback model destinations. Ordinary chat still uses
its existing transport settings. In agent mode keep the controlling terminal
available for any local chat, discovery, calibration or embedding request.
Each required permission has its own one-use challenge. For disclosure, type
`view` to inspect the escaped payload before deciding. Enter denies the
request. Missing terminal access, an expired challenge, a body over 64 KiB
or a detected secret blocks disclosure. Indexing denied by policy stays
blocked until you reapply the embedding settings for that conversation.
Check the local server and its own privacy settings separately.

Stop all writers, including older releases. For an existing current-schema
chat archive, use fresh names for the destination and recovery backup.
Upgrade older schemas with the ordinary documented upgrade first. The
following example uses a different destination from the preview above.

```sh
python3 -m flicker_chat --agent-mode --upgrade-from CURRENT_CHAT --db "$agent_dir/adopted.sqlite3" --recovery-backup "$agent_dir/recovery.sqlite3"
python3 -m flicker_chat --agent-mode --db "$agent_dir/adopted.sqlite3" --backup-to "$agent_dir/bundle"
python3 -m flicker_chat --agent-mode --db "$agent_dir/restored.sqlite3" --restore-from "$agent_dir/bundle"
```

Keep the archive, audit database and anchor together. A mismatched or missing
anchor blocks startup. Preserve interrupted outputs and restore a verified
bundle to a fresh path. Restore advances the archive epoch. Do not recreate
a missing anchor. To return to ordinary chat, stop the agent server and
reopen the unchanged original chat archive.

## Developer checks

- `python3 -B -m case_studies.agent_sandbox` explicitly tests a fixed synthetic
  repair on supported macOS hosts. It probes isolation, reopens a temporary
  rehearsal archive and checks the exact fixture before running two unit tests
  before and after the change. Unsupported or nested hosts can report blocked.
  No other supplied project or command can be selected.
- `python3 -B -m case_studies.agent_eval --repeats 2` compares a no-op with a
  scripted patch on three synthetic examples. This checks the evaluation
  plumbing. It measures neither model quality nor functional correctness.


## Work on a durable project copy

Use `python3 -m flicker_chat.project_cli` when you want to retain imported
source and successive versions. This separate CLI stores plaintext source and
notes in a dedicated private SQLite file. Keep the database and its outputs
private. The agent archive backup does not include this store. The CLI never
scans or writes to the original checkout.

```sh
project_dir=$(mktemp -d)
project_command() {
  python3 -m flicker_chat.project_cli --store "$project_dir/project.sqlite3" "$@"
}
project_command <<'JSON'
{"operation":"import","files":{"calc.py":"def square(x):\n    return x+x\n"}}
JSON
```

Save the returned project ID. Replace `PROJECT` in each example with that ID.
Send one JSON line per invocation. A fresh import needs an unused filename.

```sh
project_command <<'JSON'
{"operation":"inspect","project":"PROJECT","path":"calc.py","query":"square"}
JSON
project_command <<'JSON'
{"operation":"preview","project":"PROJECT","path":"calc.py","find":"x+x","replacement":"x*x"}
JSON
```

Review the diff. The `find` text must occur exactly once. For line replacements
use one-based inclusive `start` and `end` instead. To accept a preview, send
the returned `apply` object as the next command. Python parse errors withhold
this object. The review digest detects changed input. Anyone with direct access
to the store can construct commands, so protect the account and directory.
Applying an edit does not run tests. Use `{"operation":"export","project":"PROJECT"}`
to read the current file map. To undo, send the following with the digest and
revision from the applied state.

```json
{"operation":"undo","project":"PROJECT","revision":1,"digest":"CURRENT_DIGEST"}
```

Undo appends another revision, so an earlier preview cannot be reused even
when its original bytes return. Limits include 200 files, 1 MiB total source,
64 KiB per file, 128 revisions including undo and 16 MiB of version content.
At the quota, export the current files and import them into a fresh store.
Export excludes history and notes. Keep the original for those records.

### Notes and interactive planning

Use the current numeric revision with `remember`. Supply either `text` for a
manual note or `path`, `start` and `end` for one source span. Span offsets
count characters starting at zero and exclude the end. Use `notes` to list
retained content and stale flags. Use `forget` with the note's `id` to remove
it. All commands require `project`. Removing a note leaves the file history
and any separate copies intact. Only IDs explicitly selected in a planning
request enter its prompt. A changed source invalidates the selection.

For an interactive model-generated preview, stop the server and supply an
existing agent archive, an exact model ID and a trusted loopback port. This
requires a controlling terminal and an OpenAI-compatible server with keyless
discovery and native tools. Each HTTP request needs its own approval.
Choose a model whose context can accommodate the request. The client limits
requests to 8,192 serialized bytes and asks for up to 512 output tokens.
It checks discovery and a synthetic tool-call probe before sending the goal.

```sh
project_command --agent-db /path/to/agent.sqlite3 --model MODEL_ID --port 1234 <<'JSON'
{"operation":"plan","project":"PROJECT","goal":"Read calc.py and correct square(x).","notes":[]}
JSON
```

Planning returns a reviewable preview only. It can use up to eight rounds
and checks a ten-minute deadline between calls. Denial, stale input or failed
capability checks stop planning. No hosted fallback, automatic application or
general project test execution is available.

## Native runtime diagnostics

The host app stays in Python. Neither the model gateway nor the SQLite
stores need a container or host networking bridge. Run the optional checks
from the repository root on macOS or Linux with Python 3.11 or newer.

```sh
python3 -m flicker_chat.native_runtime doctor
```

The command runs fixed synthetic operations locally. It requires no project,
model, archive, credentials or external service. It prints one JSON report.
Exit 0 means the platform's synthetic checks passed. Exit 2 with a blocked
report means at least one requirement was unmet. Look at `reason` and
`checks` to distinguish the failures. A passing result grants no permissions.
The two platforms check different prerequisites and neither enables general
project execution.

- macOS checks the existing sandbox profile, then tests address-space
  enforcement separately and checks the stricter test profile. The trusted
  unittest control runs only if all those prerequisites pass. A nested
  sandbox can cause an earlier refusal. `address_space_unavailable` means
  the required virtual address limit could not be demonstrated.
- Linux runs a disposable interpreter to exercise per-process resource
  limits and check namespace creation, privilege restrictions and Landlock.
  Kernel and user policy can block these checks. They do not demonstrate
  aggregate limits for a process tree or complete filesystem confinement.

Managed project Python previews and applies use a separate interpreter with
isolated Python startup, a minimal environment and time and output limits.
It compiles supplied text and discards the code object without executing it.
An unsuccessful check prevents application. Python isolated mode alone
does not provide OS confinement. The supervisor can stop a process group,
but cannot guarantee termination of descendants that leave that group.

The GitHub Actions workflow **Native Python runtime** runs the offline
suite and reports diagnostics on macOS and Ubuntu with Python 3.11 and 3.13.
A blocked diagnostic produces a warning. Inspect the actual report before
claiming support for a particular host.

## Trusted checkout CLI

Use this terminal workflow only for projects and commands you trust. A
temporary copy limits accidental edits. Code still runs with your account's
privileges, including access to files and network. Review generated code
before agreeing to run it. The browser cannot grant these approvals.

Create a [separate agent archive](#browser-rehearsal) and stop its server
with Control-C. You can skip the scripted repair. In the same shell,
`$agent_dir` should still point to the directory containing `agent.sqlite3`.
Keep that directory and the private checkpoints outside the checkout.

Run from the trusted Flicker installation. Substitute your checkout’s
canonical path and selected files below. Run the first block to inspect
the selected files without executing them. Keep captured output private.

```sh
mkdir -m 700 "$agent_dir/checkpoints"
checkout_command() {
  python3 -m flicker_chat.checkout "$@" --root /absolute/path/to/project \
    --file arithmetic.py --file test_arithmetic.py \
    --checkpoints "$(cd "$agent_dir/checkpoints" && pwd -P)" \
    --agent-db "$agent_dir/agent.sqlite3"
}
checkout_command inspect
```

**The commands below request trusted access.** Choose one operation at a
time. Tests and sessions run in temporary copies with your file and network
access. An approved `edit` or `undo` writes to the actual checkout. A
`repair` needs `--apply` and a separate write approval to do so.

```sh
checkout_command test --profile trusted
checkout_command repair --profile trusted --target arithmetic.py \
  --model MODEL_ID --port 8000 --goal 'Correct addition' --attempts 2
printf '    return a + b\n' | checkout_command edit --profile trusted \
  --target arithmetic.py --base DIGEST_FROM_INSPECT --start 2 --end 2
checkout_command undo --profile trusted --checkpoint TOKEN_FROM_EDIT
printf '%s\n' '{"code":"x=42"}' '{"code":"print(x)"}' |
  checkout_command session --profile trusted --language python
```

- Default read-only mode permits inspection. Strict mode refuses execution
  until stronger containment is qualified. Trusted operations require an
  existing agent archive and fresh terminal challenges for each effect.
- Edits replace inclusive one-based lines using exact stdin bytes. Use the
  same file selection for undo. Preserve the checkpoint directory across
  restarts. Avoid concurrent writers. File modes survive replacement, but
  ACLs and extended attributes may be lost. A conflict requires review.
- Test discovers standard-library unittest cases in selected files in a fresh
  copy with an eight-second deadline and bounded output. Empty, skipped or
  changed test trees cannot pass. Reports are development evidence only.
  Repair sends bounded failure text and selected source as needed to the
  approved local model. It stops on repeated candidates or after the attempt
  budget. Add `--apply` to request separate write approval after a pass.
- Session accepts one JSON object per line, with up to 32 commands in one
  temporary copy. Use `--language sh` for a POSIX shell. Each command has
  ten seconds and a 16 KiB framed output budget. Input expires after 120
  seconds. Session changes are discarded on close.
- The watchdog samples process-group resident memory through macOS libproc
  or Linux /proc. Defaults are `--memory-mib 512 --aggregate-mib 1024`.
  Aggregate accounting covers groups in one watchdog, excluding separate
  CLI invocations and the model server. Overruns trigger group termination.
  Shared pages may count twice, short spikes can escape observation and
  detached processes can escape supervision. No hard memory ceiling is
  guaranteed. Unavailable sampling blocks supervised work.

## Declarative skills in project chat

Start [regular chat](../README.md#quick-start) without `--agent-mode`.
In a project chat, open Project and choose **Choose skill folder**.
The browser reads bounded `SKILL.md` files from that folder and shows their
origins and SHA-256 revisions. Folder access stays in that tab. The server
checks the supplied text against its hash. It relies on the browser for the
folder location and catalog, so a receipt cannot verify a path on disk.
When a live read-only directory handle is unavailable, reselect the same
folder before generating and again before approving.

Enter `/skill-name task` and choose one Working folder file. If names collide,
choose an origin. One request sends the task, selected skill text and file to
the configured trusted local model. This preview uses a separate request from
chat history and recall. The local endpoint can have its own retention policy.

Compare the complete replacement with the managed file in the diff. Approval
applies only the reviewed replacement to the managed copy. The project,
conversation, model settings and file revision must still match. The browser
rechecks the skill folder immediately before approval using the live handle or
the files you reselect. The review lists which checks ran. Tests run: zero.
Use **Cancel proposal** to discard the preview. Pending edits expire after ten
minutes or when the app closes. Download the Working folder if you want the
edited copy outside Flicker.

Skill and template approvals are single-use and cover only managed project
copies. A failed apply requires a new preview. Browser sessions cannot issue
owner grants for agents, subagents or plugins.
