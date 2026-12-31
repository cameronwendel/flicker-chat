"""Google desktop OAuth for Gemini on Vertex AI. Credentials live only in memory."""

import http.client
import json
import math
import os
import re
import threading
import time
from contextlib import closing
from urllib.parse import urlencode, urlsplit

from .oauth import pkce_challenge

_AUTH = "https://accounts.google.com/o/oauth2/v2/auth"
_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_LIMIT = 1_048_576


def _config():
    client = os.environ.get("FLICKER_CHAT_GOOGLE_CLIENT_ID", "")
    secret = os.environ.get("FLICKER_CHAT_GOOGLE_CLIENT_SECRET", "")
    project = os.environ.get("FLICKER_CHAT_GOOGLE_PROJECT", "")
    if (not re.fullmatch(r"[0-9]+-[A-Za-z0-9_-]+\.apps\.googleusercontent\.com", client)
            or not re.fullmatch(r"[!-~]{8,256}", secret)
            or not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project)):
        return None
    return client, secret, project


def load():
    config = _config()
    return Driver(*config) if config else None


def _token(form):
    """Exchange at Google's fixed token endpoint without following redirects."""
    try:
        with closing(http.client.HTTPSConnection("oauth2.googleapis.com", timeout=15)) as conn:
            conn.request("POST", "/token", urlencode(form).encode(),
                         {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError("Google token exchange failed. Reconnect the account.")
            raw = response.read(_LIMIT + 1)
            if len(raw) > _LIMIT:
                raise ValueError
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError
            return data
    except (OSError, http.client.HTTPException, ValueError, RecursionError):
        raise RuntimeError("Google token exchange failed. Reconnect the account.") from None


def _valid_token(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[!-~]{1,8192}", value))


def _credentials(data, prior_refresh=None):
    try:
        access = data["access_token"]
        refresh = data.get("refresh_token", prior_refresh)
        expires = data["expires_in"]
        scopes = data.get("scope", _SCOPE)
        if (not _valid_token(access) or not _valid_token(refresh)
                or data.get("token_type", "").lower() != "bearer"
                or type(expires) not in (int, float) or not math.isfinite(expires) or expires <= 0
                or _SCOPE not in scopes.split()):
            raise ValueError
        return access, refresh, time.time() + expires
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        raise RuntimeError("Google did not grant usable Cloud Platform credentials.") from None


class Driver:
    def __init__(self, client, secret, project):
        self._client, self._secret, self.project = client, secret, project

    def begin(self, redirect_uri, state, verifier):
        uri = urlsplit(redirect_uri)
        if (uri.scheme != "http" or uri.hostname != "127.0.0.1" or not uri.port
                or uri.path != "/auth/callback" or uri.query or uri.fragment
                or uri.netloc != f"127.0.0.1:{uri.port}"):
            raise ValueError("Google requires the local loopback callback.")
        params = dict(client_id=self._client, redirect_uri=redirect_uri, response_type="code",
                      scope=_SCOPE, state=state, code_challenge=pkce_challenge(verifier),
                      code_challenge_method="S256", access_type="offline", prompt="consent")
        return _AUTH + "?" + urlencode(params), None

    def finish(self, redirect_uri, verifier, query, context):
        if (query.get("error") or not query.get("code")
                or query.get("iss", "https://accounts.google.com") != "https://accounts.google.com"):
            raise RuntimeError("Google authorization was not completed.")
        data = _token(dict(grant_type="authorization_code", client_id=self._client,
                           client_secret=self._secret, code=query["code"], code_verifier=verifier,
                           redirect_uri=redirect_uri))
        return Credential(self, *_credentials(data))


class Credential:
    def __init__(self, driver, access, refresh, expires):
        self._driver = driver
        self.project = driver.project
        self._access, self._refresh, self._expires = access, refresh, expires
        self._lock = threading.Lock()

    def access_token(self):
        with self._lock:
            if time.time() >= self._expires - 30:
                data = _token(dict(grant_type="refresh_token", client_id=self._driver._client,
                                   client_secret=self._driver._secret, refresh_token=self._refresh))
                self._access, self._refresh, self._expires = _credentials(data, self._refresh)
            return self._access
