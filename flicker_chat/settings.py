"""One in-memory connection per browser session. Never serialize credentials."""

import os
import re
import secrets
import threading
from dataclasses import dataclass, field

from .budget import Budget
from . import model_profile, providers

KEY_NAMES = {
    "local": "FLICKER_CHAT_LOCAL_KEY", "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY", "google": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY", "xai": "XAI_API_KEY",
    "groq": "GROQ_API_KEY", "together": "TOGETHER_API_KEY",
    "mistral": "MISTRAL_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
}
OAUTH_PROVIDERS = frozenset({"openai", "anthropic", "google", "openrouter"})


# Adapter vocabulary, not a promise about an arbitrary model ID. In automatic
# modes only expose values that every selected adapter can put on the wire.
EFFORT_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_EFFORTS = {
    "local": EFFORT_LEVELS[:-1], "openai": EFFORT_LEVELS, "openrouter": EFFORT_LEVELS,
    "groq": EFFORT_LEVELS, "mistral": EFFORT_LEVELS, "together": ("low", "medium", "high"),
    "deepseek": ("none", "low", "high", "max"), "xai": ("low", "medium", "high"),
}


def effort_choices(config):
    if config.provider == "openai" and config.oauth is not None:
        return ()
    if config.provider == "xai":
        if config.model == "grok-4.3":
            return ("none", "low", "medium")
        if config.model in ("grok-4.6", "grok-4.7", "grok-4.20-multi-agent"):
            return ("low", "medium", "high", "xhigh")
    return _EFFORTS.get(config.provider, ())


def deployment_profile(provider, model, port, auth_method="api_key"):
    """Adapter capabilities only. Never infer a model limit from a budget."""
    controls = ()
    if provider == "openai" and auth_method == "oauth":
        controls = tuple(model_profile.ControlSpec(name, model_profile.Support.UNSUPPORTED)
                         for name in model_profile.CONTROL_NAMES)
    elif provider in ("anthropic", "google"):
        controls = (model_profile.ControlSpec("reasoning_effort", model_profile.Support.UNSUPPORTED),)
    elif provider in ("xai", "groq", "deepseek"):
        controls = (model_profile.ControlSpec("top_k", model_profile.Support.UNSUPPORTED),)
    return model_profile.ModelProfile(
        provider, model, deployment_route=providers._model_target(provider, port, auth_method), controls=controls)


def control_support():
    result = {}
    for provider in KEY_NAMES:
        profile = deployment_profile(provider, "unselected", 1234)
        result[provider] = {name: profile.control(name).support.value
                            for name in model_profile.CONTROL_NAMES}
    return result


@dataclass(frozen=True)
class Connection:
    provider: str = "offline"
    model: str = ""
    port: int = 1234
    budget: Budget = Budget()
    key: str = field(default="", repr=False)
    revision: str = field(default_factory=lambda: secrets.token_hex(16))
    controls: model_profile.ControlValues = field(default_factory=model_profile.ControlValues)
    oauth: object = field(default=None, repr=False)
    pool: object = field(default=None, repr=False)

    def __post_init__(self):
        providers.validate_port(self.port)
        if self.provider == "offline":
            if self.model or self.key or self.oauth is not None or self.controls.present_values():
                raise ValueError("Offline mode accepts no model or API key.")
            return
        # The ChatGPT catalog is account-specific. Sign in before choosing a slug.
        if self.provider == "openai" and self.oauth is not None and self.model == "":
            if self.controls.present_values():
                raise ValueError("ChatGPT sign-in does not support generation overrides.")
        else:
            providers.validate_model(self.provider, self.model)
        if self.oauth is None:
            providers.validate_key(self.provider, self.key, self.model)
        elif self.provider not in OAUTH_PROVIDERS or self.key:
            raise ValueError("Select a single supported authentication method.")
        effort = self.controls.reasoning_effort
        if effort and (not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", effort)
                       or (self.key and self.key in effort)):
            raise ValueError("Invalid reasoning effort.")
        self.generation_options()

    def generation_options(self):
        # Settings describe a deployment, never evidence of a model's limits.
        if not self.model:
            return {}
        method = "oauth" if self.oauth is not None else "api_key"
        profile = deployment_profile(self.provider, self.model, self.port, method).with_manual_overrides(self.controls)
        return dict(profile=profile, resolved_controls=model_profile.resolve(profile))

    def public(self):
        result = dict(provider=self.provider, model=self.model, port=self.port,
                      has_key=bool(self.key), revision=self.revision, **self.budget.public())
        if levels := effort_choices(self):
            result["effort_choices"] = list(levels)
        if self.oauth is not None:
            result["auth_method"] = "oauth"
            if self.provider == "openai" and self.model and self.model not in self.oauth.visible_models:
                result["model_available"] = False
        if self.controls.present_values():
            result["controls"] = self.controls.public()
        return result

    def credential(self, data):
        if data.get("reuse"):
            if self.provider != data["provider"] or (self.provider == "local" and self.port != data["port"]):
                raise ValueError("Enter a separate key for this destination.")
            return self.key
        return data.get("api_key", "")

    def configure(self, data, *, oauth=None):
        if self.pool is not None:
            raise ValueError("Disable API key routing before changing models or signing in.")
        budget = Budget(data["context"], data["max_output"], data["target"])
        controls = data.get("controls", {})
        if type(controls) is not dict or set(controls) - set(model_profile.CONTROL_NAMES):
            raise ValueError("Unknown model controls.")
        try:
            values = model_profile.ControlValues(**controls)
        except (ValueError, TypeError, OverflowError):
            raise ValueError("Invalid sampling or reasoning control.") from None
        method = data.get("auth_method", "api_key")
        if method == "oauth":
            if data.get("api_key") or data.get("reuse"):
                raise ValueError("Select a single authentication method.")
            if oauth is None:
                if self.provider != data["provider"] or self.oauth is None:
                    raise ValueError("Sign in to the selected provider first.")
                if self.provider == "openai" and not data["model"]:
                    raise ValueError("Choose a model from your ChatGPT account.")
                oauth = self.oauth
            return Connection(data["provider"], data["model"], data["port"], budget,
                              controls=values, oauth=oauth)
        if method != "api_key" or oauth is not None:
            raise ValueError("Unknown authentication method.")
        return Connection(data["provider"], data["model"], data["port"], budget,
                          self.credential(data), controls=values)

    @classmethod
    def from_cli(cls, args):
        provider = args.provider or ("local" if args.model else "offline")
        key_name = KEY_NAMES.get(provider)
        key = os.environ.get(key_name, "") if key_name else ""
        if provider == "google" and not key:
            key = os.environ.get("GOOGLE_API_KEY", "")
        if provider not in ("offline", "local") and not key:
            raise ValueError(f"Set {key_name} in the server environment for this provider.")
        return cls(provider, args.model or "", args.model_port,
                   Budget(args.context, args.max_output, args.target), key)


@dataclass(frozen=True)
class EmbeddingConnection:
    """Replace the shared settings and browser revision as a single snapshot.

    The browser revision changes independently of the encoder's model revision.
    """
    settings: dict | None = None
    revision: str = field(default_factory=lambda: secrets.token_hex(16))


class Sessions:
    def __init__(self, default):
        self.default = default
        self._entries = {}
        self._lock = threading.Lock()

    def get(self, token):
        if not isinstance(token, str) or not re.fullmatch("[0-9a-f]{32}", token):
            raise ValueError("Reload Flicker Chat to start a browser session.")
        with self._lock:
            return self._entries.get(token, self.default)

    def set(self, token, connection):
        with self._lock:
            if token not in self._entries and len(self._entries) >= 64:
                self._entries.pop(next(iter(self._entries)))
            self._entries[token] = connection
