"""Claude Platform linked billing. Requires an operator-registered OAuth app.

This is distinct from Claude subscription or CLI authentication. Credentials
live only in the caller's session. See the Claude Platform OAuth endpoints
and linked-billing documentation for registration and identity requirements.
"""
import http.client
import json
import os
import re
import stat
import threading
import time
from urllib import error, parse, request

from .oauth import pkce_challenge

_ORIGIN = "https://auth.claude.com"
_ISSUER = "https://identity.anthropic.com/users"
_ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
_LIMIT = 65536


class ClaudeOAuthError(ValueError):
    """Safe to display without exposing provider responses or credentials."""


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(path, body, status):
    if path not in ("/v1/oauth/par", "/v1/oauth/token"):
        raise ClaudeOAuthError("Claude OAuth request failed.")
    try:
        req = request.Request(_ORIGIN + path, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json",
                                       "Accept": "application/json"}, method="POST")
        opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
        with opener.open(req, timeout=10) as response:
            if response.status != status:
                raise ValueError()
            raw = response.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ValueError()
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError()
        return result
    except (OSError, ValueError, error.URLError, http.client.HTTPException, OverflowError, RecursionError):
        raise ClaudeOAuthError("Claude OAuth request failed.") from None


def _text(value, limit=8192):
    if not isinstance(value, str) or not 0 < len(value) <= limit or any(
            ord(c) < 33 or ord(c) > 126 for c in value):
        raise ClaudeOAuthError("Invalid Claude OAuth response or configuration.")
    return value


def _assertion_file(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise ValueError()
            raw = f.read(_LIMIT + 1)
        if len(raw) > _LIMIT:
            raise ValueError()
        return _text(raw.decode("ascii").strip(), _LIMIT)
    except (OSError, ValueError):
        raise ClaudeOAuthError("Claude client authentication is unavailable.") from None


class Driver:
    def __init__(self, client_id, profile_id, secret=None, assertion_file=None, *, renewable=False):
        self._client_id = client_id
        self._profile_id = profile_id
        self._secret = secret
        self._assertion_file = assertion_file
        self._renewable = renewable

    def _auth(self):
        if self._secret:
            return {"client_id": self._client_id, "client_secret": self._secret}
        return {"client_id": self._client_id, "client_assertion_type": _ASSERTION_TYPE,
                "client_assertion": _assertion_file(self._assertion_file)}

    def begin(self, redirect_uri, state, verifier):
        result = _post("/v1/oauth/par", {
            **self._auth(), "response_type": "code", "redirect_uri": redirect_uri,
            "scope": "billing:attribution offline_access" if self._renewable else "billing:attribution",
            "connection_type": "organization_shared", "connection_auth_target": "platform",
            "user_profile_id": self._profile_id, "state": state,
            "code_challenge": pkce_challenge(verifier), "code_challenge_method": "S256",
        }, 201)
        uri = _text(result.get("request_uri"))
        url = _ORIGIN + "/oauth/authorize?" + parse.urlencode(
            {"client_id": self._client_id, "request_uri": uri})
        return url, None

    def finish(self, redirect_uri, verifier, query, context):
        if query.get("iss") != _ISSUER or "error" in query:
            raise ClaudeOAuthError("Claude authorization was declined or could not be verified.")
        code = _text(query.get("code"))
        result = _post("/v1/oauth/token", {
            **self._auth(), "grant_type": "authorization_code", "code": code,
            "redirect_uri": redirect_uri, "code_verifier": verifier,
        }, 200)
        return Credential(self, result)


def _tokens(result, require_refresh):
    token = _text(result.get("access_token"))
    if str(result.get("token_type", "")).lower() != "bearer" or result.get("scope") != "workspace:inference":
        raise ClaudeOAuthError("Invalid Claude token response.")
    seconds = result.get("expires_in")
    if type(seconds) is not int or not 0 < seconds <= 3600:
        raise ClaudeOAuthError("Invalid Claude token response.")
    refresh = result.get("refresh_token")
    if require_refresh or refresh is not None:
        refresh = _text(refresh)
    return token, refresh, time.monotonic() + seconds


class Credential:
    def __init__(self, driver, result):
        self._driver = driver
        if not _text(result.get("connection_id")).startswith("ocon_"):
            raise ClaudeOAuthError("Invalid Claude connection.")
        self._token, self._refresh, self._expires = _tokens(result, driver._renewable)
        self._lock = threading.Lock()

    def access_token(self):
        with self._lock:
            if time.monotonic() < self._expires - (30 if self._refresh else 0):
                return self._token
            if not self._refresh:
                raise ClaudeOAuthError("Reconnect Claude to continue.")
            auth = self._driver._auth()
            # A lost response may have consumed this single-use token. Never
            # reuse it after an ambiguous failure.
            refresh, self._refresh = self._refresh, None
            result = _post("/v1/oauth/token", {
                **auth, "grant_type": "refresh_token", "refresh_token": refresh,
            }, 200)
            self._token, self._refresh, self._expires = _tokens(result, True)
            return self._token


def load():
    """Return a configured driver only for a registered operator deployment."""
    client = os.environ.get("FLICKER_CHAT_CLAUDE_OAUTH_CLIENT_ID", "")
    profile = os.environ.get("FLICKER_CHAT_CLAUDE_OAUTH_USER_PROFILE_ID", "")
    secret = os.environ.get("FLICKER_CHAT_CLAUDE_OAUTH_CLIENT_SECRET", "")
    path = os.environ.get("FLICKER_CHAT_CLAUDE_OAUTH_ASSERTION_FILE", "")
    if not re.fullmatch(r"clid_[A-Za-z0-9]+", client) or not re.fullmatch(r"uprof_[A-Za-z0-9]+", profile):
        return None
    if bool(secret) == bool(path) or (path and not os.path.isabs(path)):
        return None
    try:
        _text(client)
        _text(profile)
        if secret:
            _text(secret)
    except ClaudeOAuthError:
        return None
    renewable = os.environ.get("FLICKER_CHAT_CLAUDE_OAUTH_OFFLINE_ACCESS") == "1"
    return Driver(client, profile, secret or None, path or None, renewable=renewable)
