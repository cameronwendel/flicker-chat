"""Browser-session authorization for fixed hosted inference providers."""

import base64
import hashlib
import re
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from urllib.parse import parse_qsl, urlencode

from . import providers

CALLBACK = "/auth/callback"
LIFETIME = 600
_STATE = re.compile(r"[0-9a-f]{48}")


def parse_callback(query):
    if len(query) > 8192:
        raise ValueError("Invalid provider callback.")
    fields = parse_qsl(query, keep_blank_values=True, max_num_fields=16, errors="strict")
    result = dict(fields)
    if len(fields) != len(result) or not _STATE.fullmatch(result.get("state", "")):
        raise ValueError("Invalid provider callback.")
    if ("error" in result) == bool(result.get("code")):
        raise ValueError("Invalid provider callback.")
    return result


def cookie_name(state):
    return "flicker_oauth_" + state


def pkce_challenge(verifier):
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


@dataclass(frozen=True)
class OpenRouterCredential:
    key: str = field(repr=False)

    def access_token(self):
        return self.key


class OpenRouter:
    def begin(self, redirect_uri, state, verifier):
        query = urlencode(dict(callback_url=redirect_uri, state=state, code_challenge=pkce_challenge(verifier),
                               code_challenge_method="S256", key_label="Flicker Chat",
                               expiration="1-day"))
        return "https://openrouter.ai/auth?" + query, None

    def finish(self, redirect_uri, verifier, query, context):
        payload = dict(code=query["code"], code_verifier=verifier, code_challenge_method="S256")
        response = providers._request("openrouter", 1234, "", "/api/v1/auth/keys", payload)
        key = response.get("key")
        providers.validate_key("openrouter", key)
        return OpenRouterCredential(key)


def drivers():
    from . import oauth_anthropic, oauth_google, oauth_openai

    entries = dict(openrouter=OpenRouter(), anthropic=oauth_anthropic.load(),
                   openai=oauth_openai.load(), google=oauth_google.load())
    return {name: driver for name, driver in entries.items() if driver is not None}


@dataclass(repr=False)
class Attempt:
    session: str
    revision: str
    callback: str
    browser: str
    verifier: str
    draft: object
    expires: float
    context: object = None
    status: str = "starting"


class BrowserOAuth:
    def __init__(self, sessions, writer, port, drivers):
        self.sessions = sessions
        self.writer = writer
        self.port = port
        self.drivers = drivers
        self._lock = threading.Lock()
        self._pending = {}
        self._openai_registrations = {}

    def _prune(self):
        now = time.monotonic()
        self._pending = {state: item for state, item in self._pending.items() if item.expires > now}

    def _clear_session(self, session):
        self._pending = {key: item for key, item in self._pending.items() if item.session != session}

    def settings_changed(self, session):
        """Invalidate an outstanding callback when the user applies other settings."""
        with self._lock:
            self._clear_session(session)

    def cancel(self, session, state):
        self.sessions.get(session)
        with self._lock:
            attempt = self._pending.get(state)
            if attempt is not None and attempt.session == session and attempt.status != "connected":
                del self._pending[state]
        return {}

    def begin(self, data):
        session = data.get("session")
        provider = data.get("provider")
        driver = self.drivers.get(provider)
        if driver is None or data.get("auth_method") != "oauth" or data.get("api_key") or data.get("reuse"):
            raise ValueError("Account sign-in is unavailable for this selection.")
        providers.check_chat_transport(provider, 1234, "oauth")
        with self.writer:
            current = self.sessions.get(session)
            if current.revision != data.get("revision"):
                raise ValueError("Model settings changed. Reopen settings and try again.")
            # A new ChatGPT grant must select from its own catalog, even if a
            # client submitted a model from a previous account.
            if provider == "openai":
                data = dict(data, model="")
            # The driver is a placeholder until a grant is verified.
            draft = current.configure(data, oauth=driver)
            state = secrets.token_hex(24)
            attempt = Attempt(session, current.revision, f"http://127.0.0.1:{self.port}{CALLBACK}",
                              secrets.token_urlsafe(32), secrets.token_urlsafe(48), draft,
                              time.monotonic() + LIFETIME)
            with self._lock:
                self._prune()
                self._clear_session(session)
                if len(self._pending) >= 64:
                    self._pending.pop(next(iter(self._pending)))
                self._pending[state] = attempt
                registration = self._openai_registrations.get(session) if provider == "openai" else None
        try:
            options = {"registration": registration} if registration is not None else {}
            url, context = driver.begin(attempt.callback, state, attempt.verifier, **options)
        except (ValueError, RuntimeError, OSError):
            with self._lock:
                self._pending.pop(state, None)
            raise RuntimeError("Could not start provider sign-in. Check the provider setup and try again.") from None
        with self._lock:
            if self._pending.get(state) is not attempt:
                raise ValueError("This sign-in was replaced. Try again from model settings.")
            attempt.context = context
            attempt.status = "pending"
        return dict(url=url, state=state), attempt.browser

    def status(self, session, state):
        self.sessions.get(session)
        with self._lock:
            self._prune()
            attempt = self._pending.get(state)
            if attempt is None or attempt.session != session:
                return {"status": "expired"}
            status = attempt.status
        result = {"status": status}
        if status == "connected":
            result["connection"] = self.sessions.get(session).public()
        return result

    def finish(self, query, browser):
        state = query["state"]
        with self.writer, self._lock:
            self._prune()
            attempt = self._pending.get(state)
            if (attempt is None or attempt.status != "pending"
                    or not secrets.compare_digest(attempt.browser, browser)):
                return False
            if "error" in query or self.sessions.get(attempt.session).revision != attempt.revision:
                attempt.status = "failed"
                attempt.verifier = attempt.browser = ""
                attempt.context = None
                return False
            attempt.status = "exchanging"
        try:
            provider = attempt.draft.provider
            providers.check_chat_transport(provider, attempt.draft.port, "oauth")
            credential = self.drivers[provider].finish(attempt.callback, attempt.verifier, query, attempt.context)
            updated = replace(attempt.draft, oauth=credential)
        except (ValueError, RuntimeError, OSError):
            updated = None
        with self.writer, self._lock:
            self._prune()
            attempt.verifier = attempt.browser = ""
            attempt.context = None
            if self._pending.get(state) is attempt:
                if updated is not None and self.sessions.get(attempt.session).revision == attempt.revision:
                    self.sessions.set(attempt.session, updated)
                    if provider == "openai":
                        self._openai_registrations[attempt.session] = credential.registration
                        if len(self._openai_registrations) > 64:
                            self._openai_registrations.pop(next(iter(self._openai_registrations)))
                    attempt.status = "connected"
                    return True
                attempt.status = "failed"
        if updated is not None and provider == "openai":
            credential.revoke()
        return False

    def chatgpt(self, data, *, test=False):
        """List models or check the saved choice without opening the archive."""
        from . import oauth_openai, openai_catalog

        if data.keys() - {"session", "revision", "embedding_revision", "thread"}:
            raise ValueError("Unexpected ChatGPT request fields.")
        session = data.get("session")
        with self.writer:
            current = self.sessions.get(session)
            if (current.revision != data.get("revision") or current.provider != "openai"
                    or not isinstance(current.oauth, oauth_openai.Credential)):
                raise ValueError("Check the current ChatGPT sign-in and reopen Model settings.")
            if not test:
                current.oauth.catalog_generation += 1
                generation = current.oauth.catalog_generation

        def check():
            if self.sessions.get(session) is not current:
                raise ValueError("Model settings changed. Reopen settings and try again.")
            if test:
                current.oauth.require_model(current.model)
            elif current.oauth.catalog_generation != generation:
                raise ValueError("A newer model list was requested. Refresh to try again.")

        # Never hold the writer across token refresh or provider I/O. Verify
        # the same browser grant before HTTP dispatch and before using results.
        with providers.source_guard(check):
            check()
            if test:
                providers.check_chat_transport("openai", current.port, "oauth")
                reply, _ = oauth_openai.generate(
                    current.model, [{"role": "user", "content": "What is 2 + 3?"}],
                    api_key=current.oauth.access_token(), port=current.port,
                    max_output=current.budget.max_output)
                check()
                return {"passed": reply.strip() == "5"}
            labels = openai_catalog.list_models(current.oauth, current.port)
            with self.writer:
                check()
                current.oauth.visible_models = frozenset(labels)
            return {"models": list(labels), "labels": labels}

    def disconnect(self, data):
        session = data.get("session")
        with self.writer:
            current = self.sessions.get(session)
            if current.revision != data.get("revision") or current.oauth is None:
                raise ValueError("Model settings changed. Reopen settings and try again.")
            providers.check_chat_transport(current.provider, current.port, "oauth")
            updated = type(current)(budget=current.budget)
            self.sessions.set(session, updated)
            with self._lock:
                self._clear_session(session)
        # Claude revocation unlinks an organization-wide customer connection.
        # OpenRouter key administration requires a separate management credential.
        revoked = current.provider == "openai" and current.oauth.revoke()
        return dict(connection=updated.public(), revoked=revoked is True)
