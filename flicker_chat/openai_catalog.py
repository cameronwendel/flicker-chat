"""List visible ChatGPT models for a single server-held OAuth credential."""

import http.client
import json
from contextlib import closing

from . import egress, oauth_openai, providers
from .oauth_openai_errors import http_error

_LIMIT = 1_048_576


def list_models(credential, port) -> dict[str, str]:
    """Map visible slugs to plain labels in account order, without caching."""
    providers.validate_port(port)
    method, path = "GET", "/v1/models"
    destination = providers.check_openai_catalog_transport("api.openai.com", method, path)
    if not isinstance(credential, oauth_openai.Credential):
        raise ValueError("Sign in with ChatGPT to list available models.")
    token = credential.access_token()
    try:
        providers.validate_key("openai", token)
    except ValueError:
        raise RuntimeError("ChatGPT credential is invalid. Sign in again.") from None
    headers = {"Accept": "application/json", "Authorization": "Bearer " + token}
    try:
        with closing(http.client.HTTPSConnection(destination.host, timeout=15)) as conn:
            conn.set_debuglevel(0)
            providers.send_request(conn, destination.host, "openai_catalog", method, path,
                                   None, headers, api_key=token)
            response = conn.getresponse()
            egress.reject_redirect(response.status)
            if response.status != 200:
                raise http_error(response)
            raw = response.read(_LIMIT + 1)
            if len(raw) > _LIMIT:
                raise RuntimeError("ChatGPT model catalog exceeded 1 MiB.")
    except (OSError, http.client.HTTPException):
        raise RuntimeError("Cannot reach the ChatGPT model catalog.") from None
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise RuntimeError("Invalid ChatGPT model catalog.") from None
    if not isinstance(data, dict) or data.get("error") or not isinstance(data.get("models"), list):
        raise RuntimeError("Invalid ChatGPT model catalog.")
    models = {}
    for item in data["models"]:
        if not isinstance(item, dict) or item.get("visibility") != "list":
            continue
        slug = item.get("slug")
        try:
            providers.validate_model("openai", slug)
        except ValueError:
            continue
        if token in slug or slug in models:
            continue
        label = item.get("display_name")
        if (not isinstance(label, str) or not 1 <= len(label) <= 128 or not label.isprintable()
                or not label.strip() or "<" in label or ">" in label or token in label):
            label = slug
        models[slug] = label.strip()
    return models
