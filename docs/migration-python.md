# Migrating from the Python reference

The Python implementation is frozen under [`legacy/python/`](../legacy/python). It receives no
new features and is deleted at 1.0. The `legacy/python-ref` tag preserves the snapshot.

## Why

The Rust core removes the Python runtime from the critical path, gives the GUI a native event
loop, and makes every model integration a declarative plugin. Python remains available where it
is genuinely needed: inside a user-owned sidecar environment.

## Convert a config

```bash
cargo run -p lightai-cli -- migrate legacy/python/lightai.example.yaml --out migrated/
```

The command writes:

```
migrated/
  lightai.toml
  plugins/<id>.toml
  ensembles/default.toml
```

A legacy YAML file is also accepted directly:

```bash
lightai run "prompt" --config legacy/python/lightai.example.yaml --trace
```

## Field mapping

| Legacy YAML | New TOML |
| :--- | :--- |
| `name` | project `name` |
| `default_process_mode` | default ensemble `mode` |
| `default_processor_id` | default plugin (moved first in the default ensemble) |
| `modules[].id` | `plugin.id` |
| `modules[].name` | `plugin.name` |
| `modules[].stage` | ignored; every enabled module is an independent plugin |
| `modules[].adapter` | `backend.kind` |
| `modules[].model` | `backend.model` |
| `modules[].base_url` | `backend.base_url` |
| `modules[].api_key` | `${ENV_VAR}` expansion or keyring (later) |
| `modules[].capabilities` | `plugin.capabilities` |
| `modules[].system_prompt` | `defaults.system_prompt` |
| `modules[].temperature` | `defaults.temperature` |
| `modules[].max_tokens` | `defaults.max_tokens` |
| `modules[].context_window` | `backend.context_window` |
| `modules[].timeout_seconds` | `backend.timeout_seconds` |
| `modules[].priority` | `plugin.priority` |
| `modules[].enabled` | `plugin.enabled` |

The legacy `cactus` adapter becomes `cactus_sidecar` with
`module = "lightai_sidecar.adapters.cactus"` and `entrypoint = "cactus"`.

## Intentional differences

- **Python is not bundled.** Cactus, Hugging Face, and torch plugins require the user's own
  `uv` project. `lightai doctor` reports the resolved interpreter and the install command.
- **The stage pipeline is gone.** `sense`/`reflex`/`process`/`move` categories from the
  Python reference are dropped; all imported modules become independent plugins that can run
  alone or in any combination.
- **`compare` mode is new.** It returns per-member outputs and requires `merge = "none"`.
- **`race` and `best_of` are new.**
- **Plugin manifests replace inline module configuration.** One file per plugin; presets are
  separate ensemble files.
- **The daemon is optional.** The GUI runs the engine in-process. `lightai serve` exposes an
  OpenAI-compatible endpoint and an SSE run stream when a remote client is needed.
- **The GTK shell is gone.** The desktop app is GPUI only.
- **Sensible validation is stricter.** Unknown members, invalid merges, and missing sidecar
  modules fail at load time instead of at the first run.

## Parity plan

1. Run the frozen Python test suite from `legacy/python/`.
2. Replay its mock scenarios against the Rust engine.
3. Compare final answers, trace ordering, branch merges, and error behavior.
4. Document any remaining differences here.
5. Delete `legacy/python/` at 1.0.

Legacy tests:

```bash
cd legacy/python
uv sync --extra dev
uv run pytest -v
```
