# Plugins

Every model integration is a plugin: a TOML manifest plus a compiled-in adapter kind. Manifests
are declarative and cannot execute arbitrary code by themselves.

## Manifest

```toml
[plugin]
id = "my_coder"                   # unique, stable identifier
name = "My Coder"
version = "0.1.0"
description = "Code-focused processor"
vendor = "local"
capabilities = ["code", "reasoning"]
streaming = true
tools = false
priority = 5                      # higher runs first
enabled = true

[backend]
kind = "openai_compat"
base_url = "${MODEL_BASE_URL}"
model = "my-coder"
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

Plugins have no stage categories: any enabled or disabled plugin can be selected to run alone or
in any combination from the CLI (`--plugin`) or GUI.

## Adapters

| Kind | Fields | Notes |
| :--- | :--- | :--- |
| `openai_compat` | `base_url`, `model`, `api_key`, `context_window`, `timeout_seconds`, `reasoning_effort`, `thinking`, `reasoning_budget` | HTTP `/v1/chat/completions`, optional SSE streaming. |
| `python_sidecar` | `module`, `entrypoint`, `command`, `project`, `timeout_seconds` | Spawns a user-owned Python process. |
| `cactus_sidecar` | same as `python_sidecar` plus `cactus_weights`, `cactus_mode`, `max_new_tokens`, `cactus_tools` | Preset that selects the Cactus/Needle 3 adapter (stateless agent, complete/run modes). |
| `rwkv_sidecar` | same as `python_sidecar` plus `base_url`, `model`, `api_key`, `reasoning_effort`, `thinking`, `reasoning_budget`, `max_new_tokens` | Preset that uses the official `openai` Python package for RWKV-7 G1m. |
| `paradee_sidecar` | same as `python_sidecar` plus `paradee_voice`, `paradee_speed`, `paradee_output_dir` | Preset for Paradee 1.3 local TTS voice output (24 kHz `.wav`). |
| `mock` | `mock_response`, optional keyword map | Deterministic offline tests and demos. |
| `strip_think` | none | Removes `<think>...</think>` blocks from a response. |

### OpenAI-compatible

Any server that implements `/v1/chat/completions` works: llama.cpp, vLLM, LM Studio, Ollama,
OpenAI, or the RWKV OpenAI-compatible server. The adapter sends `messages`, `temperature`,
`max_tokens`, `top_p`, and `stop`; `api_key` becomes a bearer token.

Optional reasoning controls are forwarded when present:

- `reasoning_effort = "none" | "minimal" | "low" | "medium" | "high"`
- `thinking = true | false` (also mirrored in `chat_template_kwargs`)
- `reasoning_budget = <tokens>`

Bounded reasoning (`reasoning_content`) returned by the server is captured in
`GenerateResponse.metadata.reasoning_content` instead of being mixed into the answer.

In the GUI, select an `openai_compat` or `rwkv_sidecar` plugin node to edit its
`[backend].base_url` directly. The URL must start with `http://` or `https://`; saving rewrites
only that value in the manifest source file (preserving TOML comments and other fields) and
reloads runtime health checks without discarding the current graph. Manifests loaded without a
source path (legacy YAML imports) are written to the first configured plugin directory.

### RWKV-7 G1m (`rwkv_sidecar`)

RWKV G1m is connected through the official Python `openai` package in your own environment.
Add it with `uv add openai` in your sidecar project and set `base_url` to your RWKV server
(RWKV-Infer-Next, llama.cpp, or any OpenAI-compatible endpoint). The adapter normalizes
`base_url` to `<base_url>/v1`, streams chat completions, calls `models.list()` for health, and
passes `reasoning_effort`, `thinking`, `reasoning_budget`, and `chat_template_kwargs` via
`extra_body`.

`plugins/rwkv7_g1m.toml` defaults to `reasoning_effort = "low"` for faster responses; use
`"none"` to disable thinking entirely or `"medium"`/`"high"` for harder tasks. The
`rwkv-low-reasoning` ensemble runs G1m alone in low reasoning mode. Streaming deltas go to the
GUI live panes, and `reasoning_content` is preserved in metadata for inspection.

### Cactus / Needle 3 (`cactus_sidecar`)

The adapter requires `cactus-compute` in your environment. It keeps one stateless Cactus/Needle
agent per system prompt and weights path, calls `complete` (or `run` with `cactus_mode = "run"`)
with `max_new_tokens`, and emits the content or JSON envelope once while preserving structured
tool-call output.

### Paradee 1.3 (`paradee_sidecar`)

`plugins/voice.toml` uses [Paradee 1.3](https://github.com/sahilmahendrakar/paradee), an
8M-parameter local TTS model distilled from Kokoro-82M. Install it (plus `soundfile`) in your
Python/uv environment:

```bash
pip install git+https://github.com/sahilmahendrakar/paradee soundfile
```

It is disabled by default so offline demos do not fail before installation. When enabled, it
writes a 24 kHz `.wav` file to `paradee_output_dir` (default: `$TMPDIR/lightai-paradee`), keeps
the text response intact, and records `metadata.audio_path`.

### Python sidecar

Python is never bundled. The adapter resolves an interpreter in this order:

1. `command` from the manifest.
2. explicit interpreter: `[sidecar] python` / `LIGHTAI_PYTHON` (relative config paths are
   anchored to the project directory).
3. `<project>/.venv/bin/python`, where `project` comes from the backend manifest,
   `LIGHTAI_PYTHON_PROJECT`, or `[sidecar] project`.
4. `$VIRTUAL_ENV/bin/python`.
5. `uv run --project <project> python -m lightai_sidecar` for an existing project.
6. `python3 -m lightai_sidecar` on `PATH`.

A configured interpreter or project path that does not exist is reported before spawning.
`lightai doctor` prints the resolved command for every sidecar plugin, plus its
`reasoning_effort` when configured. If a sidecar exits before answering a request, the error
includes its exit status and the last stderr lines. `cactus_sidecar` and `rwkv_sidecar` are
sidecar presets, so `module` may be omitted; the protocol host selects the adapter from `kind`.

The checked-in `lightai.toml` uses `python = ".venv/bin/python"`. Install optional SDKs into
that environment (with `uv pip install --python .venv/bin/python ...`), including:
`cactus-compute`, `git+https://github.com/sahilmahendrakar/paradee`, and `soundfile`. Cactus 4.x
returns tool-call envelopes; the adapter supplies a plain responder tool and extracts its
answer, while returning other declared function calls as JSON.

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
protocol handshake (the RWKV adapter calls `models.list()`); deterministic adapters are always
healthy. When `/v1/models` reports a model identifier, LightAI uses it as the plugin's display
name in the CLI, GUI, and daemon instead of the manifest's static name.

## Adding a plugin

1. Choose an adapter kind.
2. Write `plugins/my_model.toml`.
3. Add the plugin to an ensemble in `ensembles/` or place it in a GUI graph.
4. Run `lightai plugins list` and `lightai doctor`.

No recompilation is needed for a new manifest. A new adapter kind is a Rust change in
`lightai-plugin` plus a registry entry.
