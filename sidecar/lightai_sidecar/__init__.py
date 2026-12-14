"""LightAI Python sidecar protocol host.

This package is a thin JSON-Lines bridge between the Rust core and Python-only
model SDKs. It does not contain the legacy LightAI engine. Users own the Python
environment and may add any dependencies they need.

Protocol v1 (one JSON object per line, stderr is logging only):

    {"id": 1, "method": "initialize", "params": {"protocol": 1, "config": {...}}}
    {"id": 1, "result": {"protocol": 1, "python": "3.14.0", "adapter": "echo"}}

    {"id": 2, "method": "health"}
    {"id": 2, "result": {"status": "healthy", "detail": "..."}}

    {"id": 3, "method": "generate", "params": {"messages": [...], "params": {...}}}
    {"id": 3, "event": "delta", "delta": "partial"}
    {"id": 3, "result": {"content": "...", "usage": {...}}}

    {"id": 4, "method": "cancel", "params": {"request_id": 3}}
    {"id": 4, "result": {"cancelled": true}}
"""

from __future__ import annotations

PROTOCOL_VERSION = 1
