"""Public SIWC OSS registration and Responses transport.

Requires PyJWT with cryptography and a stable per-host FLICKER_CHAT_OPENAI_HOST_ID
(urn:uuid:<uuid4>). No credentials are written to disk by this adapter.
"""
import http.client
import json
import math
import os
import secrets
import threading
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from urllib.parse import urlencode

from . import egress, oauth_openai_errors, providers
from .oauth import pkce_challenge

_ISSUER = "https://auth.openai.com"
_AUTH = _ISSUER + "/api/accounts/authorize"
_RESOURCE = "https://api.openai.com/v1"
_SCOPE = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
_LIMIT = 1_048_576


def _host_id():
    value = os.environ.get("FLICKER_CHAT_OPENAI_HOST_ID", "")
    try:
        parsed = uuid.UUID(value.removeprefix("urn:uuid:"))
        if parsed.version == 4 and value == "urn:uuid:" + str(parsed):
            return value
    except ValueError:
        pass
    return None


def load():
    """Return None until PyJWT[crypto] and a persisted host UUID are configured."""
    try:
        import jwt
        import cryptography  # noqa: F401
    except ImportError:
        return None
    host = _host_id()
    return Driver(host, jwt) if host else None


def _auth_request(path, form=None):
    """Direct fixed-host request, with no redirects and bounded response."""
    headers = {"Accept": "application/json"}
    body = None
    if form is not None:
        body = urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    try:
        with closing(http.client.HTTPSConnection("auth.openai.com", timeout=15)) as conn:
            conn.request("GET" if form is None else "POST", path, body, headers)
            response = conn.getresponse()
            egress.reject_redirect(response.status)
            if response.status != 200:
                raise RuntimeError("OpenAI authorization request failed.")
            raw = response.read(_LIMIT + 1)
            if len(raw) > _LIMIT:
                raise RuntimeError("OpenAI authorization response too large.")
            return raw
    except (OSError, http.client.HTTPException):
        raise RuntimeError("Cannot reach OpenAI authorization service.") from None


def _token(form):
    try:
        data = json.loads(_auth_request("/api/accounts/oauth/token", form))
        if not isinstance(data, dict):
            raise ValueError
        return data
    except (ValueError, TypeError, RecursionError):
        raise RuntimeError("Invalid OpenAI token response.") from None


@dataclass(frozen=True, repr=False)
class _Attempt:
    nonce: str
    registration: tuple | None


class Driver:
    def __init__(self, host, jwt):
        self.host = host
        self.jwt = jwt

    def begin(self, redirect_uri, state, verifier, *, registration=None):
        if registration is not None and (
                not isinstance(registration, tuple) or len(registration) != 2
                or not isinstance(registration[0], str)
                or not registration[0].startswith("oaiapp_")
                or not isinstance(registration[1], str) or not registration[1]):
            raise RuntimeError("Invalid ChatGPT registration.")
        nonce = secrets.token_urlsafe(32)
        params = dict(client_id="dynamic_agent_client", agent_name_hint="Flicker Chat",
                      ext_agent_host_id=self.host, response_type="code",
                      redirect_uri=redirect_uri, scope=_SCOPE, resource=_RESOURCE,
                      state=state, nonce=nonce, code_challenge_method="S256",
                      code_challenge=pkce_challenge(verifier))
        if registration is not None:
            params["client_id"] = registration[0]
            del params["agent_name_hint"]
        return _AUTH + "?" + urlencode(params), _Attempt(nonce, registration)

    def _verify(self, token, client_id, nonce=None):
        try:
            # Only the fixed published JWKS URI is consulted. Ignore token URLs.
            jwks = json.loads(_auth_request("/.well-known/jwks.json"))
            header = self.jwt.get_unverified_header(token)
            if header.get("alg") != "RS256" or not isinstance(header.get("kid"), str):
                raise ValueError
            keys = [k for k in jwks["keys"] if k.get("kid") == header["kid"]
                    and k.get("kty") == "RSA" and k.get("use", "sig") == "sig"
                    and k.get("alg", "RS256") == "RS256"]
            if len(keys) != 1:
                raise ValueError
            key = self.jwt.PyJWK.from_dict(keys[0], algorithm="RS256").key
            claims = self.jwt.decode(token, key, algorithms=["RS256"], audience=client_id,
                                     issuer=_ISSUER, options={"require": ["iss", "aud", "exp", "sub"]})
            if not isinstance(claims["sub"], str) or not claims["sub"]:
                raise ValueError
            if nonce is not None and not secrets.compare_digest(claims.get("nonce", ""), nonce):
                raise ValueError
            return claims
        except Exception:
            raise RuntimeError("OpenAI identity verification failed.") from None

    def finish(self, redirect_uri, verifier, query, context):
        if not isinstance(context, _Attempt):
            raise RuntimeError("Invalid ChatGPT authorization attempt.")
        expected = context.registration
        client = query.get("client_id", expected[0] if expected else "")
        code = query.get("code", "")
        if (query.get("error") or not code or not client.startswith("oaiapp_")
                or len(client) > 256 or (expected and client != expected[0])):
            raise RuntimeError("OpenAI registration was not completed.")
        data = _token(dict(grant_type="authorization_code", client_id=client, code=code,
                           code_verifier=verifier, redirect_uri=redirect_uri, resource=_RESOURCE))
        credential = self._credential(data, client, context.nonce)
        if expected and credential.registration != expected:
            raise RuntimeError("ChatGPT account did not match the selected registration.")
        return credential

    def _credential(self, data, client, nonce=None, prior=None):
        try:
            access = data["access_token"]
            refresh = data.get("refresh_token", prior._refresh if prior else None)
            scopes = data.get("scope", "").split() if "scope" in data else (prior._scopes if prior else [])
            expires = data["expires_in"]
            if (not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh
                    or type(expires) not in (int, float) or not 0 < expires <= 86400
                    or not math.isfinite(expires)
                    or data.get("token_type", "").lower() != "bearer"
                    or "chatgpt.tokens.use.direct" not in scopes or "resource.invoke" not in scopes):
                raise ValueError
            providers.validate_key("openai", access)
            identity = self._verify(data["id_token"], client, nonce) if data.get("id_token") else None
            if prior is None and identity is None:
                raise ValueError
            if prior and identity and identity["sub"] != prior._subject:
                raise ValueError
            return Credential(self, client, identity["sub"] if identity else prior._subject,
                              access, refresh, scopes, time.time() + expires)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError):
            raise RuntimeError("OpenAI plan permission or token response is invalid.") from None


class Credential:
    def __init__(self, driver, client, subject, access, refresh, scopes, expires):
        self._driver, self._client, self._subject = driver, client, subject
        self._access, self._refresh, self._scopes, self._expires = access, refresh, scopes, expires
        self._lock = threading.Lock()
        # BrowserOAuth replaces this snapshot under the session writer. A new
        # grant always starts without any models, even on reauthorization.
        self.visible_models = frozenset()
        self.catalog_generation = 0

    def require_model(self, model):
        if not model or model not in self.visible_models:
            raise ValueError("Choose an available model from your ChatGPT account in Model settings.")

    @property
    def registration(self):
        return self._client, self._subject

    def access_token(self):
        with self._lock:
            if not self._access:
                raise RuntimeError("ChatGPT session is disconnected.")
            if time.time() >= self._expires - 30:
                # A failed response may have consumed the rotating refresh token.
                refresh = self._refresh
                self._access = self._refresh = ""
                if not refresh:
                    raise RuntimeError("Reconnect ChatGPT to continue.")
                data = _token(dict(grant_type="refresh_token", client_id=self._client,
                                   refresh_token=refresh, resource=_RESOURCE))
                fresh = self._driver._credential(data, self._client, prior=self)
                self._access, self._refresh = fresh._access, fresh._refresh
                self._scopes, self._expires = fresh._scopes, fresh._expires
            return self._access

    def revoke(self):
        with self._lock:
            try:
                if not self._refresh:
                    return False
                _auth_request("/api/accounts/oauth/revoke", dict(token=self._refresh,
                              token_type_hint="refresh_token", client_id=self._client))
                return True
            except RuntimeError:
                return False
            finally:
                self._access = self._refresh = ""


def _completed_response(event, reply):
    """A terminal snapshot, when present, must agree with all streamed text."""
    result = event.get("response", {})
    for envelope in (event, result):
        if (not isinstance(envelope, dict) or envelope.get("status", "completed") != "completed"
                or envelope.get("error") is not None or envelope.get("incomplete_details") is not None
                or envelope.get("output_text", reply) != reply):
            raise ValueError
    output = result.get("output", [])
    if not isinstance(output, list):
        raise ValueError
    snapshot = []
    for item in output:
        if not isinstance(item, dict):
            raise ValueError
        if item.get("type") != "message":
            continue
        if (item.get("role", "assistant") != "assistant" or item.get("status", "completed") != "completed"
                or not isinstance(item.get("content"), list)):
            raise ValueError
        for part in item["content"]:
            if not isinstance(part, dict):
                raise ValueError
            if part.get("type") == "output_text":
                if not isinstance(part.get("text"), str):
                    raise ValueError
                snapshot.append(part["text"])
    if snapshot and "".join(snapshot) != reply:
        raise ValueError
    return result


def generate(model, messages, *, api_key, port, max_output, profile=None, resolved_controls=None):
    """Stream the public Responses endpoint and require a completed terminal event."""
    providers.validate_model("openai", model)
    providers.check_chat_transport("openai", port)
    providers.validate_key("openai", api_key, model)
    fragment = providers._validated_fragment(profile, resolved_controls)
    if fragment:
        raise ValueError(f"{next(iter(fragment))} overrides are disabled for ChatGPT plan requests.")
    # The output reserve affects local packing only. Keep validation and the
    # shared trace intact, including any recalled evidence in the user text.
    providers._payload("openai", model, messages, max_output, None)
    body = dict(model=model, input=messages, store=False, stream=True)
    if messages[0]["role"] == "system":
        body.update(instructions=messages[0]["content"], input=messages[1:])
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream",
               "Authorization": "Bearer " + api_key}
    try:
        with closing(providers.model_connection("api.openai.com", "chat", timeout=90)) as conn:
            providers.send_request(conn, "api.openai.com", "chat", "POST", "/v1/responses",
                                   encoded, headers, api_key=api_key)
            response = conn.getresponse()
            egress.reject_redirect(response.status)
            if response.status != 200:
                raise oauth_openai_errors.http_error(response)
            return _read_stream(response, api_key)
    except (OSError, http.client.HTTPException):
        raise RuntimeError("Cannot reach OpenAI Responses service.") from None


def _read_stream(response, api_key):
    """Only malformed provider events are translated into stream errors."""
    try:
        parts = []
        data_lines = []
        event_name = None
        total = 0
        completed = False
        tokens = None
        while True:
            line = response.readline(_LIMIT + 1)
            total += len(line)
            if total > _LIMIT:
                raise RuntimeError("OpenAI response exceeded 1 MiB.")
            if not line:
                if data_lines or event_name:
                    raise ValueError
                break
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data_lines.append(line[5:].lstrip(b" "))
            elif line.startswith(b"event:"):
                event_name = line[6:].strip().decode("utf-8")
            elif not line and not data_lines:
                event_name = None
            elif not line and data_lines:
                event = json.loads(b"\n".join(data_lines))
                data_lines.clear()
                if not isinstance(event, dict) or completed:
                    raise ValueError
                kind = event.setdefault("type", event_name)
                if not isinstance(kind, str) or not kind or (event_name and event_name != kind):
                    raise ValueError
                event_name = None
                if kind in oauth_openai_errors.EVENTS:
                    raise oauth_openai_errors.stream_error(event)
                if kind == "response.output_text.delta":
                    delta = event.get("delta")
                    if not isinstance(delta, str):
                        raise ValueError
                    parts.append(delta)
                elif kind == "response.completed":
                    result = _completed_response(event, "".join(parts))
                    completed = True
                    usage = result.get("usage") or {}
                    count = usage.get("input_tokens")
                    if type(count) is int and 0 <= count <= 2**63 - 1:
                        tokens = count
                    output = usage.get("output_tokens")
                    details = usage.get("input_tokens_details") or {}
                    cached = details.get("cached_tokens") if isinstance(details, dict) else None
                    providers.chat_metadata(input_tokens=tokens,
                        output_tokens=output if type(output) is int and 0 <= output <= 2**63 - 1 else None,
                        cached_input_tokens=cached if type(cached) is int and 0 <= cached <= 2**63 - 1 else None,
                        finish_reason="completed")
        reply = "".join(parts)
        if not completed or not reply.strip() or api_key in reply:
            raise RuntimeError("OpenAI response did not complete with usable text.")
        reply.encode("utf-8")
        return reply, tokens
    except (ValueError, TypeError, AttributeError, RecursionError):
        raise RuntimeError("Invalid OpenAI response stream.") from None
