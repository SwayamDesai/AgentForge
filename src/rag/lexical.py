"""Versioned code-aware lexical normalization for BM25."""

from __future__ import annotations

import re

LEXICAL_TOKENIZER_VERSION = "2"

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")


def code_tokens(text: str, *, path: str = "", symbol: str | None = None) -> list[str]:
    """Return stable code/search tokens including identifier components and path terms."""
    values = [text, path, symbol or ""]
    tokens: list[str] = []
    for value in values:
        for identifier in _IDENTIFIER.findall(value):
            normalized = identifier.casefold()
            tokens.extend(_variants(normalized))
            parts = [part for part in normalized.split("_") if part]
            if len(parts) > 1:
                for part in parts:
                    tokens.extend(_variants(part))
            camel_parts = [part.casefold() for part in _CAMEL.findall(identifier)]
            if len(camel_parts) > 1:
                for part in camel_parts:
                    tokens.extend(_variants(part))
    return tokens


def lexical_document(text: str, *, path: str = "", symbol: str | None = None) -> str:
    return " ".join(code_tokens(text, path=path, symbol=symbol))


def _variants(token: str) -> list[str]:
    """Add conservative identifier morphology without a language-specific stemmer."""
    variants = [token]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        variants.append(token[:-1])
    if len(token) > 5 and token.endswith("ed"):
        variants.append(token[:-2])
    if len(token) > 6 and token.endswith("ing"):
        variants.append(token[:-3])
    return variants
