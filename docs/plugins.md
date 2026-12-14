# Plugins

Every model integration is a plugin: a TOML manifest plus a compiled-in adapter kind. Manifests
are declarative and cannot execute arbitrary code by themselves.

## Manifest

```toml
[plugin]
id = "qwen_coder"                 # unique, stable identifier
name = "Qwen Coder"
version = "0.1.0"
description = "Code-focused processor"
vendor = "local"
capabilities = ["code", "reasoning"]
stages = ["process"]              # sense | reflex | process | move
streaming = true
tools = false
priority = 5                      # higher runs first
enabled = true

[backend]
kind = "openai_compat"
base_url = "${QWEN_BASE_URL}"
model = "qwen2.5-coder"
context_window = 32768
timeout_seconds = 900

[defaults]
temperature = 0.3
max_tokens = 2048
top_p = 1.0
stop = []
system_prompt = """
You are a precise coding assistant.
"""

[ui]
order = ["base_url", "model", "temperature", "max_tokens", "system_prompt"]
secret_fields = ["api_key"]
```

`${ENV_VAR}` and `$ENV_VAR` references are expanded at load time. Missing variables are a
validation error so failures are actionable instead of silently empty.

## Adapters

| Kind | Fields | Notes |
| :--- | :--- | :--- |
| `openai_compat` | `base_url`, `model`, `api_key`, `context_window`, `timeout_seconds` | HTTP `/v1/chat/completions`, optional SSE streaming. |
| `python_sidecar` | `module`, `entrypoint`, `command`, `project`, `timeout_seconds` | Spawns a user-owned Python process. |
| `cactus_sidecar` | same as `python_sidecar` plus `cactus_weights`, `cactus_mode`, `max_new_tokens` | Preset that selects the Cactus adapter. |
| `mock` | `mock_response`, optional keyword map | Deterministic offline tests and demos. |
| `strip_think` | none | Removes `<think>...</think>` blocks. Intended for `move`. |

### OpenAI-compatible

Any server that implements `/v1/chat/completions` works: llama.cpp, vLLM, LM Studio, Ollama,
OpenAI, or the RWKV OpenAI-compatible server. The adapter sends `messages`, `temperature`,
`max_tokens`, `top_p`, and `stop`; `api_key` becomes a bearer token.

### Python sidecar

Python is never bundled. The adapter resolves an interpreter in this order:

1. `command` from the manifest.
2. `LIGHTAI_PYTHON`.
3. `<project>/.venv/bin/python`.
4. `uv run --project <project> python -m lightai_sidecar`.
5. `python3 -m lightai_sidecar` on `PATH`.

`project` defaults to `LIGHTAI_PYTHON_PROJECT`, then `[sidecar] project` in `lightai.toml`.
`lightai doctor` prints the resolved command for every sidecar plugin.

The protocol host is [`sidecar/lightai_sidecar`](../sidecar/lightai_sidecar). It speaks JSON
Lines over stdio with `initialize`, `health`, `generate`, `cancel`, and `shutdown`. stdout is
protocol-only; logs go to stderr. A user plugin is any object with:

```python
def generate(messages: list[dict], params: dict) -> str | dict: ...
def health() -> bool | tuple[str, str]: ...   # optional
```

Point a manifest at it with `entrypoint = "my_package.my_plugin:MyPlugin"`. The class is
instantiated with no arguments, and `generate` may be sync or async.

## Discovery and precedence

- `./plugins/*.toml` (project)
- `$XDG_CONFIG_HOME/lightai/plugins/*.toml` (user)
- built-ins

Project manifests override user manifests with the same ID. Overriding a built-in requires
`allow_override = true`. Unknown adapter kinds are rejected with the list of supported kinds.

## Health

`lightai plugins check` calls each enabled plugin. Statuses are `healthy`, `degraded`,
`unreachable`, or `disabled`. OpenAI-compatible plugins probe `/v1/models`; sidecars perform a
protocol handshake; deterministic adapters are always healthy.

## Adding a plugin

1. Choose an adapter kind.
2. Write `plugins/my_model.toml`.
3. Add the plugin to an ensemble in `ensembles/`, or select it in the GUI.
4. Run `lightai plugins list` and `lightai doctor`.

No recompilation is needed for a new manifest. A new adapter kind is a Rust change in
`lightai-plugin` plus a registry entry.
