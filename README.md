# LightAI

LightAI is a native Rust core for composing small language models into one system.
Every model integration is a **plugin**, and plugins can run alone or together in an
**ensemble** on a shared `Thread`.

The desktop app is built with **GPUI** (no GTK shell). The same engine powers the CLI, the
optional HTTP daemon, and the GUI.

```
stimulus
  -> one plugin, or any combination of plugins
  -> optional merge strategy (concat, synthesize, vote, best_of, ...)
  -> answer
```

## Requirements

- Rust 1.85+ (the workspace pins stable in `rust-toolchain.toml`).
- On Linux, the GUI needs Wayland/X11 development headers and `libasound2-dev` for native audio
  playback; see [docs/gui.md](docs/gui.md#linux-dependencies).

Python is **not** bundled. Plugins that need Python use the user's own `uv` project and
environment; see [sidecar/README.md](sidecar/README.md).

## Quick start

The checked-in `lightai.toml` is an offline demo profile that uses deterministic mock
plugins, so it runs without any model server:

```bash
cargo run -p lightai-cli -- plugins list
cargo run -p lightai-cli -- ensembles list
cargo run -p lightai-cli -- run "Explain the plugin pipeline." --ensemble demo-parallel --trace
cargo run -p lightai-cli -- doctor
```

To use a real model, start an OpenAI-compatible server and point
[`plugins/rwkv7_g1m.toml`](plugins/rwkv7_g1m.toml) at it:

```bash
llama-server -m RWKV7-G1m-2.9B-Q4_K_M.gguf --port 8081 -c 65536
cargo run -p lightai-cli -- run "Summarize this note." --ensemble coding-crew --trace
```

Interact in a terminal with the line-based chat:

```bash
cargo run -p lightai-cli -- chat --config lightai.toml
```

Launch the desktop app with `cargo run -p lightai-gui -- --config lightai.toml`, or through
the CLI once both binaries are built. In the GUI, click a plugin in the library to place a
node, wire its ports to other plugins or a Combine node, edit model URLs in the inspector,
save the graph under `graphs/`, and run it from the composer (generated audio such as Paradee
`.wav` files plays automatically):

```bash
cargo build -p lightai-gui
cargo run -p lightai-cli -- gui --config lightai.toml
```

## Commands

```bash
lightai run "<prompt>" [--config lightai.toml] [--ensemble ID] [--mode MODE] [--merge MERGE] [--plugin ID] [--trace]
lightai chat [...]
lightai plugins list
lightai plugins check
lightai ensembles list
lightai migrate <legacy.yaml> --out migrated/
lightai doctor
lightai serve [--host 127.0.0.1] [--port 8000]
lightai gui
```

`--mode` accepts `single`, `parallel`, `sequential`, `race`, or `compare`.
`--merge` accepts `concat`, `synthesize`, `vote`, `best_of`, `first_success`, or `none`.
`--plugin` is repeatable and restricts a run to specific plugin IDs.

## Plugins

A plugin is a TOML manifest plus a compiled-in adapter kind. Manifests are data; they cannot
execute arbitrary code. Ships with seven adapters:

| Kind | Purpose |
| :--- | :--- |
| `openai_compat` | llama.cpp, vLLM, LM Studio, Ollama, OpenAI, RWKV server |
| `python_sidecar` | Hugging Face, torch, or your own Python code |
| `cactus_sidecar` | Preset of `python_sidecar` for Cactus / Needle 3 |
| `rwkv_sidecar` | Preset of `python_sidecar` for RWKV-7 G1m via the `openai` Python package |
| `paradee_sidecar` | Preset of `python_sidecar` for [Paradee 1.3](https://github.com/sahilmahendrakar/paradee) local TTS voice (24 kHz `.wav`) |
| `mock` | Deterministic offline demos and tests |
| `strip_think` | Remove `<think>...</think>` blocks from responses |

Example:

```toml
[plugin]
id = "rwkv7_g1m"
name = "RWKV-7 G1m"
capabilities = ["reasoning", "long_context", "general"]

[backend]
kind = "rwkv_sidecar"        # uses the `openai` Python package in your environment
base_url = "http://localhost:8081"
model = "rwkv7-g1m"
context_window = 65536
reasoning_effort = "low"     # low reasoning mode: short thinking, faster answers

[defaults]
temperature = 0.7
max_tokens = 2048
```

`reasoning_effort` accepts `none`, `minimal`, `low`, `medium`, or `high`; `thinking` and
`reasoning_budget` are also supported. Install optional sidecar SDKs in your own environment:

```bash
uv add openai                                                       # for RWKV
uv add cactus-compute                                               # for Needle 3
pip install git+https://github.com/sahilmahendrakar/paradee soundfile  # for Paradee 1.3 voice
```

User manifests load from `./plugins/*.toml` and `$XDG_CONFIG_HOME/lightai/plugins/*.toml`.
Project manifests override user manifests with the same ID. See [docs/plugins.md](docs/plugins.md).

## Ensembles

An ensemble is a named set of plugins with a mode and a merge strategy. Presets live in
[`ensembles/`](ensembles) and are shared by the CLI. The GUI authors equivalent
dataflow graphs in `graphs/*.toml` (input, plugin, combine, and result nodes).

| Mode | Behavior |
| :--- | :--- |
| `single` | Run one member. |
| `parallel` | Fan out on forked threads, wait for all, then merge. |
| `sequential` | Chain members, each seeing the previous draft. |
| `race` | First successful non-empty response wins; cancel losers. |
| `compare` | Run all members and return separate outputs, never merged. |

Merges: `concat`, `synthesize`, `vote`, `best_of`, `first_success`, `none`.
See [docs/ensembles.md](docs/ensembles.md).

## Python-backed plugins

`python_sidecar` starts a user-owned Python process lazily and speaks JSON Lines over stdio.
Interpreter resolution is explicit and diagnosable:

1. `command` in the manifest.
2. `LIGHTAI_PYTHON`.
3. `<project>/.venv/bin/python`.
4. `uv run --project <project> python -m lightai_sidecar`.
5. `python3 -m lightai_sidecar` on `PATH`.

The protocol host ships in [`sidecar/lightai_sidecar/`](sidecar/lightai_sidecar); it is not the legacy
engine. Add any Python dependency you need to your own project, then point a manifest at your
module with `entrypoint = "my_package:MyPlugin"`.

## Repository layout

```
crates/
  lightai-core      Thread, messages, traces
  lightai-config    TOML/YAML manifests, ensembles, migration
  lightai-plugin    plugin trait, registry, adapters
  lightai-engine    plugin execution, modes, merges
  lightai-runtime   facade used by CLI, daemon, and GUI
  lightai-cli       `lightai` binary
  lightai-daemon    optional axum HTTP/SSE server
  lightai-gui       GPUI desktop app
plugins/            example plugin manifests
ensembles/          example ensemble presets
sidecar/            Python protocol host
legacy/python/      frozen Python reference implementation
docs/               architecture, guides, and ADRs
```

## Migration

The previous Python implementation is frozen under [`legacy/python/`](legacy/python) as a
behavioral reference. It receives no new features. Convert legacy YAML with:

```bash
cargo run -p lightai-cli -- migrate legacy/python/lightai.example.yaml --out migrated/
```

`lightai` still loads legacy YAML directly during the transition. See
[docs/migration-python.md](docs/migration-python.md).

## Development

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python -m pytest sidecar/tests
(cd legacy/python && PYTHONPATH=src python -m pytest)
```

The project roadmap is in [PLAN.md](PLAN.md), and architecture decisions are recorded in
[`docs/adr/`](docs/adr).
