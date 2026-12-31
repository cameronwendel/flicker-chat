"""Pack against a supplied context window or a reproducible byte fallback."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    context: int = 0
    max_output: int = 512
    target: int = 0

    def __post_init__(self):
        for name in ("context", "max_output", "target"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer.")
        if self.context and self.context < 2048:
            raise ValueError("Context must be at least 2,048 tokens or 0 for unknown.")
        if self.max_output < 64:
            raise ValueError("Reserve at least 64 output tokens.")
        if self.target and not self.context:
            raise ValueError("Set a context window before specifying a token target.")
        if self.target and self.target < 512:
            raise ValueError("Input target must be at least 512 tokens or 0 for automatic.")
        if self.context and self.max_output + (self.target or 512) > self.context:
            raise ValueError("Input target and output reserve exceed the context window.")

    @property
    def limit(self):
        if not self.context:
            return 8192
        return self.target or min(max(512, self.context // 10), 4096,
                                  self.context - self.max_output)

    @property
    def unit(self):
        return "estimated tokens" if self.context else "bytes"

    def public(self):
        return dict(context=self.context, max_output=self.max_output, target=self.target,
                    limit=self.limit, unit=self.unit)

    def count(self, data: bytes):
        """Estimate one token per three ASCII bytes and one per other UTF-8 byte."""
        if not self.context:
            return len(data)
        ascii_size = len(data) if data.isascii() else sum(b < 128 for b in data)
        return (ascii_size + 2) // 3 + len(data) - ascii_size

    def measure(self, data: bytes, message_count: int):
        """Include a template allowance. Actual tokenization depends on the server."""
        overhead = 32 + 8 * message_count if self.context else 0
        return self.count(data) + overhead
