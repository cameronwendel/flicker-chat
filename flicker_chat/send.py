"""Snapshot, generate and conditionally commit one conversation exchange.

No database transaction or writer lock spans a model call or approval wait.
The caller supplies a live settings accessor, read while holding the writer.
"""

import hashlib
import time
from contextlib import closing
from functools import partial

from . import chat_imports, chat_projects, chat_trace, cross_recall, egress, evidence, memory, privacy_policy, providers, routing, semantic
from .settings import effort_choices


def _stamp(db, key, generation):
    """Constant-time thread revision and sequence fence.

    Without a server generation counter, SQLite's connection-local change
    indicators conservatively invalidate on any other committed database write.
    """
    if not key:
        return None
    memory.thread(db, key)
    latest = db.execute("SELECT seq FROM turns WHERE thread=? ORDER BY seq DESC LIMIT 1",
                        (key,)).fetchone()
    version = (generation() if generation is not None else
               (db.execute("PRAGMA data_version").fetchone()[0], db.total_changes))
    return version, latest[0] if latest else 0


def _check_evidence(db, key, trace, cross_chat=False, *, hosted=False):
    """Verify only supplied spans' source versions, bounded by the prompt."""
    if trace is None:
        return
    if trace.get("import_ref") != chat_imports.reference(db, key):
        raise ValueError("The attached import changed. Reload before sending again.")
    for ref in trace["evidence"]:
        if cross_chat and ref["tier"] == "cross" and ref["thread"] != key:
            evidence.check_cross(db, ref)
            if hosted:
                chat_imports.check_hosted(db, ref["thread"])
            continue
        role = ref["role"]
        if role not in ("user", "assistant") or ref["thread"] != key:
            raise ValueError("Conversation evidence changed. Reload before sending again.")
        row = db.execute(f"SELECT {role} FROM turns WHERE thread=? AND seq=?",
                         (key, ref["seq"])).fetchone()
        if row is None or hashlib.sha256(row[0].encode()).hexdigest() != ref["source_hash"]:
            raise ValueError("Conversation evidence changed. Reload before sending again.")


def _finish_attempt(db, state, status, thread, turn_id=None):
    chat_trace.finish(db, state["id"], status, state, thread=thread, turn_id=turn_id)
    query = state.get("query")
    if not query or not query.get("status"):
        return
    # The parent attempt is durable before either call. Record the query at
    # finalization, only if that parent survived deletion, expiry or clearing.
    row = db.execute("SELECT started_ms FROM chat_attempts WHERE id=?", (state["id"],)).fetchone()
    if row:
        ident = chat_trace.start(db, thread, "local", None, row[0])
        chat_trace.finish(db, ident, query["status"], query, thread=thread, turn_id=turn_id)


def _perform(db, writer, current, key, data, state, *, generation=None, associations=False,
             cross_chat=False, store_preview=True, live_preview=None):
    """Return (key, config, embedding snapshot) after a successful send."""
    started_ms = time.time_ns() // 1000000
    user = data["text"]
    if not isinstance(user, str):
        raise ValueError("Expected a text message.")
    user = user.strip()
    user.encode()
    with writer, db:
        db.execute("BEGIN")
        config, snapshot = current()
        if data.get("revision") != config.revision:
            raise ValueError("Model settings changed. Reload before sending another message.")
        if data.get("embedding_revision") != snapshot.revision:
            raise ValueError("Embedding settings changed. Reload and check the local model and endpoint.")
        session_config = config
        project_id = chat_projects.membership(db, key)
        if data.get("open_project") is not None and data["open_project"] != project_id:
            raise ValueError("Choose a conversation in this project before sending.")
        project = chat_projects.check_revision(db, project_id, data.get("project_revision")) if project_id else None
        selection = data.get("project_files")
        if selection is not None and project is None:
            raise ValueError("Project files can only be attached in their project.")
        pool = config.pool
        if pool is not None:
            pool.check_text(user)
            if key:
                chat_imports.check_hosted(db, key)
            scores = None
            if data.get("adaptive_preferences") is not None:
                flags = routing.shape(db, key, user)
                if pool.mode != "adaptive" or data.get("adaptive_shapes") != flags:
                    raise ValueError("Conversation changed. Review the destination before sending again.")
                scores = routing.preference_scores(pool, data["adaptive_preferences"], flags)
            config = pool.claim(data.get("route_index"), config.revision, scores)
            state["pool"] = pool
        if config.key and len(config.key) >= 8 and config.key in user:
            raise ValueError("Remove the connection key from the message before sending.")
        if key:
            memory.thread(db, key)
        if key and config.provider not in ("offline", "local"):
            chat_imports.check_hosted(db, key)
        plan = config.provider == "openai" and config.oauth is not None
        if plan:
            # A completed sign-in awaits explicit selection. Never save a
            # recall-only turn or send with a model removed from the catalog.
            config.oauth.require_model(config.model)
        memory.validate_input(user, config.budget)
        if config.model:
            if config.oauth is not None and config.provider == "google":
                providers.check_chat_transport(config.provider, config.port, "oauth")
            else:
                providers.check_chat_transport(config.provider, config.port)
        policy = privacy_policy.read(db, allowed=store_preview)
        if chat_trace.available(db):
            safe_model = None if (config.oauth is not None or (config.key and config.key in config.model)) else config.model
            state["id"] = chat_trace.start(db, key, config.provider, safe_model, started_ms)
            state["thread"] = key
        stamp = _stamp(db, key, generation)
        continuation = chat_imports.imported_thread(db, key)
        embedding = None if continuation else snapshot.settings
        files = chat_projects.excerpts(db, project_id, user, selection) if project else ()
        cross_chat = (cross_chat and not continuation and config.provider in ("local", "offline")
                      and (not key or not memory.thread(db, key)["sample"]))
        use_other_chats = cross_chat or project is not None
        hosted = config.provider not in ("offline", "local")

    def check_project():
        if project:
            chat_projects.check_revision(db, project_id, project["revision"])

    trace = None

    def check():
        with writer, db:
            db.execute("BEGIN")
            live_config, live_embedding = current()
            if live_config.revision != config.revision or live_embedding.revision != snapshot.revision:
                raise ValueError("Settings changed during the send. Reload before sending again.")
            if plan:
                config.oauth.require_model(config.model)
            try:
                actual = _stamp(db, key, generation)
            except LookupError:
                raise ValueError("Conversation changed during the send. Reload before sending again.") from None
            if actual != stamp:
                raise ValueError("Conversation changed during the send. Reload before sending again.")
            check_project()
            _check_evidence(db, key, trace, use_other_chats, hosted=hosted)

    warning = None
    vector = None

    def observe_chat(fields):
        state.update(fields)
        if pool is not None and fields.get("dispatched"):
            state["route_dispatch_ns"] = time.monotonic_ns()

    with providers.source_guard(check), providers.chat_observer(observe_chat):
        if embedding and (key or cross_chat):
            query = state["query"] = {}
            try:
                with providers.embedding_observer(query.update):
                    vector = semantic.query_vector(db, key, user, cross_chat=cross_chat, **embedding)
                if vector is not None:
                    query["status"] = "query_embedding_received"
            except RuntimeError as exc:
                query["status"] = ("query_embedding_uncertain" if query.get("dispatched")
                                   else "query_embedding_failed_before_dispatch")
                if isinstance(exc, egress.EgressDenied):
                    raise
                warning = str(exc)
        check()
        with writer, db:
            db.execute("BEGIN")
            # Check again in this same snapshot after acquiring the writer.
            live_config, live_embedding = current()
            if (live_config.revision != config.revision or live_embedding.revision != snapshot.revision
                    or _stamp(db, key, generation) != stamp):
                raise ValueError("Conversation or settings changed during the send. Reload before sending again.")
            check_project()

            def other_chats(anchors):
                # First sends build in a disposable DB. Read sources from the real snapshot.
                return cross_recall.find(db, key, user, anchors, embedding=embedding, vector=vector,
                                         project=project_id, hosted=hosted,
                                         personal=bool(project and project["memory"] == "personal" and not hosted))

            def build(conn, thread, hits):
                enabled = associations and config.provider in ("local", "offline")
                neighbors = (partial(semantic.associations, conn, thread, **embedding)
                             if enabled and embedding and warning is None else None)
                return memory.build(conn, thread, user, budget=config.budget, vector_hits=tuple(hits),
                                    extend_recent=data.get("extend_recent") is True,
                                    half_life=data.get("half_life", memory.HALF_LIFE),
                                    ratings=data.get("recall_ratings"),
                                    followup_id=data.get("followup_id"),
                                    preserved_passage=data.get("preserved_passage"),
                                    associations=enabled, association_neighbors=neighbors,
                                    other_chats=other_chats if use_other_chats else None,
                                    project=project, files=files, require_files=selection is not None)
            if key:
                hits = (semantic.search(db, key, user, **embedding, query_vector=vector)
                        if embedding and warning is None else ())
                trace = build(db, key, hits)
            else:
                # A new thread exists only in this disposable database until commit.
                with closing(memory.connect(":memory:")) as temp:
                    memory.install(temp)
                    temp_key = memory.create(temp)
                    trace = build(temp, temp_key, ())
        trace.update(provider=config.provider, model=config.model, context=config.budget.context,
                     max_output=config.budget.max_output, embedding_warning=warning)
        state.update(assembly_sha256=hashlib.sha256(memory.encode(trace["messages"])).hexdigest(),
                     input_size=trace["used"], input_unit=trace["unit"], input_limit=trace["budget"],
                     output_reserve=config.budget.max_output, source_count=len(trace["evidence"]),
                     imported_source=trace.get("import_ref", {}).get("source"))
        if config.controls.reasoning_effort in effort_choices(config):
            trace["reasoning_effort"] = config.controls.reasoning_effort
        if pool is not None:
            for message in trace["messages"]:
                pool.check_text(message["content"])
            trace["routing"] = dict(mode=pool.mode, index=data["route_index"])
        reply = ""
        if config.model:
            if config.key and len(config.key) >= 8 and any(
                    config.key in message["content"] for message in trace["messages"]):
                raise ValueError("Remove the connection key from the selected context before sending.")
            options = dict(api_key=config.key, port=config.port, max_output=config.budget.max_output,
                           **config.generation_options())
            if config.oauth is not None:
                check()
                token = config.oauth.access_token()
                providers.validate_key(config.provider, token, config.model)
                if any(token in message["content"] for message in trace["messages"]):
                    raise ValueError("Remove the connection credential from the conversation before sending.")
                options["api_key"] = token
            if plan:
                from . import oauth_openai

                reply, usage = oauth_openai.generate(config.model, trace["messages"], **options)
            else:
                if config.oauth is not None and config.provider in ("anthropic", "google"):
                    options["auth_method"] = "oauth"
                if config.oauth is not None and config.provider == "google":
                    options["billing_project"] = config.oauth.project
                reply, usage = providers.generate(config.provider, config.model, trace["messages"], **options)
            state["response_received"] = True
            if pool is not None and "route_dispatch_ns" in state:
                state["route_latency_ns"] = time.monotonic_ns() - state["route_dispatch_ns"]
            if pool is not None:
                pool.check_text(reply)
            if type(usage) is int and 0 <= usage < 2**63:
                state["input_tokens"] = usage
            trace["input_tokens"] = usage

    with writer, db:
        db.execute("BEGIN IMMEDIATE")
        live_config, live_embedding = current()
        if (live_config.revision != config.revision or live_embedding.revision != snapshot.revision
                or _stamp(db, key, generation) != stamp):
            raise ValueError("Conversation or settings changed during the send. Reload before sending again.")
        if plan:
            config.oauth.require_model(config.model)
        check_project()
        _check_evidence(db, key, trace, use_other_chats, hosted=hosted)
        if not key:
            key = memory.create(db)
        same_policy = policy == privacy_policy.read(db, allowed=store_preview)
        memory.append(db, key, user, reply, trace, "model" if config.model else "offline",
                      started_ms=started_ms, store_preview=same_policy and policy["request_preview"])
        if live_preview is not None and same_policy and store_preview:
            live_preview.update(trace)
        if state.get("id"):
            turn_id = db.execute("SELECT id FROM turns WHERE thread=? AND seq=?", (key, trace["seq"])).fetchone()[0]
            _finish_attempt(db, state, "committed", key, turn_id)
        if embedding and cross_chat:
            semantic.enqueue_archive(db, embedding)
        if embedding:
            semantic.enqueue(db, key, embedding)
    return key, session_config, snapshot


def perform(db, writer, current, key, data, *, generation=None, associations=False,
             cross_chat=False, store_preview=True, live_preview=None):
    """Run a send and persist a bounded outcome without recording its contents."""
    state = {}
    try:
        return _perform(db, writer, current, key, data, state, generation=generation,
                        associations=associations, cross_chat=cross_chat, store_preview=store_preview,
                        live_preview=live_preview)
    except BaseException:
        if state.get("id"):
            status = ("response_not_committed" if state.get("response_received") else
                      "dispatch_uncertain" if state.get("dispatched") else "failed_before_dispatch")
            # The thread may have been deleted while the network call was in flight.
            with writer, db:
                db.execute("BEGIN IMMEDIATE")
                thread = state.get("thread")
                if thread and not db.execute("SELECT 1 FROM threads WHERE id=?", (thread,)).fetchone():
                    thread = None
                _finish_attempt(db, state, status, thread)
        raise
    finally:
        if "pool" in state:
            state["pool"].settle(state)
