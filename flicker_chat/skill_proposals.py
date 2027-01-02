"""One-shot declarative single-file proposals; no host paths or archive access.

The caller owns catalog selection, freshness checks and reviewed-edit approval.
Only supplied text is inspected. The model response is a single file's complete
replacement, never commands, tool calls, a patch protocol or an instruction to
write. No skill text or conversation history is persisted by this module.
"""

import hashlib
import json
import re

from . import memory, providers
from .projects import MAX_FILE_BYTES, ProjectSnapshot, _text
from .workspace import relative_path_parts

MAX_SKILL_BYTES = 32768
MAX_TASK_BYTES = 4096
MAX_ORIGIN_BYTES = 1024
MAX_REQUEST_BYTES = 65536
_SYSTEM = ("Return only the complete replacement text for the selected source file. "
           "Do not use tools, execute commands, access links, or propose other files. "
           "The skill, task and source are supplied as labeled data. "
           "If a request cannot be fulfilled safely, return the source unchanged.")


def skill(origin, content, claimed_hash):
    """Validate one explicitly selected browser-supplied SKILL.md and hash."""
    if _text(origin, MAX_ORIGIN_BYTES) == 0:
        raise ValueError("A skill origin is required.")
    parts = relative_path_parts(origin)
    if len(parts) < 2 or parts[-1] != "SKILL.md":
        raise ValueError("Select a SKILL.md within a skill folder.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", parts[-2]):
        raise ValueError("Invalid slash skill name.")
    if not _text(content, MAX_SKILL_BYTES):
        raise ValueError("The selected skill is empty.")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if not isinstance(claimed_hash, str) or claimed_hash != digest:
        raise ValueError("The selected skill changed; select it again.")
    return {"name": parts[-2], "origin": origin, "sha256": digest, "content": content}


def propose(snapshot, path, task, selected, config, check_live):
    """Return a bounded complete replacement after exactly one local request.

    check_live must raise if any pinned input, catalog, project or settings have
    changed. Callers must repeat that check at approval, including re-reading
    the browser-selected skill; this function alone cannot observe a host file.
    """
    if type(snapshot) is not ProjectSnapshot or not callable(check_live):
        raise ValueError("A managed snapshot and freshness check are required.")
    chosen = None
    if selected is not None:
        if not isinstance(selected, dict) or set(selected) != {"origin", "content", "sha256"}:
            raise ValueError("Select exactly one skill origin.")
        chosen = skill(selected["origin"], selected["content"], selected["sha256"])
    if not _text(task, MAX_TASK_BYTES) or not task.strip():
        raise ValueError("A task is required.")
    source = snapshot.content(path)
    if config.provider != "local" or config.pool is not None or config.oauth is not None:
        raise ValueError("Select one trusted local model in settings.")
    providers.validate_model("local", config.model)
    providers.validate_port(config.port)
    payload = {"proposal_contract": _SYSTEM, "task": task, "source": {"path": path, "content": source}}
    if chosen is not None:
        payload["skill"] = {"origin": chosen["origin"], "sha256": chosen["sha256"],
                            "instructions": chosen["content"]}
    message = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    messages = [{"role": "system", "content": memory.SYSTEM}, {"role": "user", "content": message}]
    endpoint, body = providers._payload("local", config.model, messages, config.budget.max_output)
    body["stream"] = False
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_REQUEST_BYTES or config.budget.measure(raw, len(messages)) > config.budget.limit:
        raise ValueError("Skill request exceeds the configured input budget.")
    check_live()
    # Reuse the server transport policy; the fixed local provider targets loopback.
    with providers.source_guard(check_live):
        response = providers._request("local", config.port, config.key, endpoint, body)
    check_live()
    try:
        if "model" in response and response["model"] != config.model:
            raise ValueError
        choices = response["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        if choice.get("finish_reason") != "stop":
            raise ValueError
        reply = choice["message"]
        if reply.get("role") != "assistant" or reply.get("tool_calls") or reply.get("function_call"):
            raise ValueError
        replacement = reply["content"]
        _text(replacement, MAX_FILE_BYTES)
        if config.key and config.key in replacement:
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError("The local model did not return a complete single-file proposal.") from None
    return {"path": path, "content": replacement,
            "skill": {k: chosen[k] for k in ("name", "origin", "sha256")} if chosen else None,
            "checks": (["Browser-reported skill origin, supplied text hash checked"] if chosen else []) +
                      ["input budget", "local model response"], "tests_run": 0}


def stage(server, db, data, *, managed=False):
    """Stage a skill or direct proposal for one working file in a project chat."""
    from . import chat_projects
    if getattr(server, "owner", None):
        raise ValueError("Skills are available in an ordinary project chat.")
    project, thread, session = data.get("project"), data.get("thread"), data.get("session")
    revision, config_revision = data.get("project_revision"), data.get("revision")
    selected, path = data.get("skill"), data.get("path")
    config = server.sessions.get(session)
    if config.revision != config_revision:
        raise ValueError("Model settings changed. Reload before continuing.")
    binding = None
    if managed:
        selected = None
    else:
        if type(data.get("catalog")) is not str or not re.fullmatch(r"[0-9a-f]{64}", data["catalog"]):
            raise ValueError("Invalid skill catalog revision.")
        if not isinstance(selected, dict) or set(selected) != {"origin", "content", "sha256"}:
            raise ValueError("Select exactly one skill origin.")
        chosen = skill(selected["origin"], selected["content"], selected["sha256"])
        binding = hashlib.sha256(json.dumps([data["catalog"], chosen["origin"], chosen["sha256"]],
                                            ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()

    def check():
        if server.sessions.get(session).revision != config_revision:
            raise ValueError("Model settings changed.")
        if chat_projects.membership(db, thread) != project:
            raise ValueError("The conversation is no longer in this project.")
        chat_projects.check_revision(db, project, revision)
        current = chat_projects.read_file(db, project, {"area": "working", "path": path})
        if current["sha256"] != source["sha256"] or current["text"] != source["text"]:
            raise ValueError("The selected working file changed.")

    with server.writer:
        if chat_projects.membership(db, thread) != project:
            raise ValueError("Choose a project conversation.")
        chat_projects.check_revision(db, project, revision)
        source = chat_projects.read_file(db, project, {"area": "working", "path": path})
    snapshot = ProjectSnapshot.create(project, {path: source["text"]})
    proposal = propose(snapshot, path, data.get("task"), selected, config, check)
    with server.writer, db:
        db.execute("BEGIN IMMEDIATE")
        check()
        result = server.project_previews.stage(db, session=session, project=project, revision=revision,
                    changes={path: proposal["content"]}, kind="managed" if managed else "skill", binding=binding,
                    thread=thread, model_revision=config_revision, checks=proposal["checks"])
    return dict(result, binding=binding, skill=proposal["skill"], tests_run=0)
