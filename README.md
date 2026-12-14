# LightAI

An artificial intelligence made up of smaller artificial intelligences connected together by a shared **`Thread`**.

LightAI models a **living body**:

| Stage | Role | Behavior |
| :--- | :--- | :--- |
| **`sense`** | Input / Perception | Reads the incoming stimulus, extracts signals, and optionally selects which `process` modules and mode (`single`, `parallel`, `sequential`) to run. |
| **`reflex`** | Fast-Path Action | Handles quick tool calls or structured extraction (e.g., **Needle 3**) and short-circuits slow `process` modules. Escalates automatically if no action fires. |
| **`process`** | Core Reasoning | Runs one or more specialist models (e.g., **RWKV-7 G1m**) singly, concurrently on forked `Thread`s, or sequentially. |
| **`move`** | Output / Voice | Synthesizes or formats the final response (e.g., `strip_think` removes `<think>...</think>` reasoning blocks). |

Every module (`ModelModule`) is **hot-swappable at runtime** via `ModuleManager` (`register`, `swap`, `enable`, `disable`, `unregister`) or the HTTP API.

---

## Installation

```bash
# Core package
uv sync

# With Cactus Compute SDK (for Needle 3)
uv sync --extra cactus

# With optional FastAPI HTTP server
uv sync --extra server

# Development (pytest, ruff)
uv sync --extra dev
```

---

## Quickstart: Needle 3 (Reflex) + RWKV-7 G1m (Processing)

1. **Start RWKV-7 G1m via `llama.cpp`** with its native `65536` recurrent context window:

```bash
llama-server -m RWKV7-G1m-2.9B-Q4_K_M.gguf --port 8081 -c 65536
```

2. **Run LightAI** with [lightai.rwkv7-needle3.yaml](lightai.rwkv7-needle3.yaml):

```bash
uv run --extra cactus lightai run "Summarize and extract tasks from this note..." \
  -c lightai.rwkv7-needle3.yaml --trace
```

- `needle3` runs first in `Stage.REFLEX` via `cactus-compute`. If it produces a tool call, it short-circuits `Stage.PROCESS`; otherwise (`function_calls: []`), it escalates to `rwkv7_g1m`.
- `strip_think` runs in `Stage.MOVE` to strip `<think>...</think>` blocks from the final output.

---

## CLI Commands

```bash
# One-shot stimulus
uv run lightai run "Your prompt" -c lightai.example.yaml --trace

# Interactive multi-turn chat sharing one Thread
uv run lightai chat -c lightai.example.yaml --trace

# List Sense / Reflex / Process / Move modules and check health
uv run lightai modules -c lightai.example.yaml

# Start OpenAI-compatible HTTP server (requires --extra server)
uv run --extra server lightai serve -c lightai.example.yaml --port 8000
```

---

## Runtime Hot-Swapping (Python API & HTTP)

Swap, enable, or disable any module live without restarting:

```python
from lightai import LightAI, MockBackend, ModelModule, Stage

ai = LightAI.from_config("lightai.rwkv7-needle3.yaml")

# Swap a module at runtime
await ai.modules.swap(
    "rwkv7_g1m",
    ModelModule(
        id="rwkv7_g1m",
        name="Faster Model",
        stage=Stage.PROCESS,
        backend=MockBackend("quick answer"),
    ),
)

reply, thread = await ai.chat("Hello!")
```

HTTP endpoints when running `lightai serve`:
- `POST /v1/chat/completions` — OpenAI-compatible chat endpoint
- `GET /v1/modules` — List modules grouped by `sense`, `reflex`, `process`, `move`
- `POST /v1/modules/{module_id}/toggle` — Enable/disable a module at runtime
- `PUT /v1/modules/{module_id}` — Swap a module's model, endpoint, or prompt at runtime
- `GET /health` — Health check across all registered modules

---

## Running Tests

```bash
uv run --extra dev pytest -v
```
