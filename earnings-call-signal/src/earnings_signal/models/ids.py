"""Deterministic IDs for imported entities whose source keys are stable."""

from uuid import NAMESPACE_URL, uuid5


def stable_id(kind: str, *parts: str) -> str:
    if not kind or not parts or any(not part for part in parts):
        raise ValueError("kind and all ID parts are required")
    return str(uuid5(NAMESPACE_URL, "earnings-signal:" + ":".join((kind, *parts))))
