# LightAI Python sidecar

This directory contains the **protocol host**, not the legacy LightAI engine.
It lets a plugin manifest run Python-only SDKs (Cactus/Needle 3, Hugging Face,
torch, or your own code) inside the Python environment that you own.

> No Python interpreter is bundled with LightAI. The Rust binary resolves one
> from your environment and starts this package lazily on first use.

## Environment resolution

The `python_sidecar` adapter tries, in order:

1. `command` from the plugin manifest.
2. `LIGHTAI_PYTHON`.
3. `<project>/.venv/bin/python`.
4. `uv run --project <project> python -m lightai_sidecar`.
5. `python3 -m lightai_sidecar` on `PATH`.

`LIGHTAI_PYTHON_PROJECT` and `[sidecar] project` in `lightai.toml` set the
user-owned project. `LIGHTAI_SIDECAR_PATH` can point at this directory; the
adapter also discovers `sidecar/` next to the executable or in the checkout.

## Add your own plugin

Create a module in your environment whose object exposes:

```python
def generate(messages: list[dict], params: dict) -> str | dict:
    ...

def health() -> bool | tuple[str, str]:  # optional
    return True
```

Then point a manifest at it:

```toml
[plugin]
id = "my_plugin"
name = "My Plugin"

[backend]
kind = "python_sidecar"
module = "lightai_sidecar"
entrypoint = "my_package.my_plugin:MyPlugin"
project = "~/lightai-python"
```

`entrypoint` accepts `module` or `module:attribute`; a class is instantiated
with no arguments. `generate` may be sync or async and may return either a
string or a dictionary with `content`, `usage`, and `metadata`.

## Protocol

JSON Lines over stdio. stdout is protocol-only; logs go to stderr. Methods:
`initialize`, `health`, `generate`, `cancel`, `shutdown`. Deltas are emitted as
`{"id": ..., "event": "delta", "delta": "..."}` before the final result. One
in-flight request per process; the Rust adapter terminates the process after a
cancellation grace period.

## Try it

```bash
python3 -m lightai_sidecar
# {"id":1,"method":"initialize","params":{"protocol":1,"config":{}}}
```

The default adapter echoes the last message, which is useful for protocol tests.

### Built-in adapters

- **Cactus / Needle 3**: selected by `kind = "cactus_sidecar"` or `entrypoint = "cactus"`.
  Requires `cactus-compute` in your environment. Uses a stateless Cactus/Needle agent
  (`cactus_mode = "complete"` or `"run"`), passes `max_new_tokens`, and forwards content or a
  JSON envelope once while preserving structured tool-call output.
- **RWKV-7 G1m**: selected by `kind = "rwkv_sidecar"` or `entrypoint = "rwkv"`. Requires the
  official `openai` package (`uv add openai`). The adapter streams `/v1/chat/completions`,
  normalizes `base_url` to end in `/v1`, calls `models.list()` for health, and forwards
  `reasoning_effort`, `thinking`, `reasoning_budget`, and `chat_template_kwargs` through
  `extra_body`. `reasoning_content` is returned in metadata; `content` stays clean (or can be
  stripped by the `strip_think` plugin). Low reasoning mode uses
  `reasoning_effort = "low"`. The adapter reports the model ID returned by `/v1/models` so
  LightAI can display the server's model name.

### Tests

```bash
python -m pytest sidecar/tests
```

The tests start a local fake OpenAI-compatible server for the RWKV adapter and use a fake
`cactus` module for the Cactus adapter.
