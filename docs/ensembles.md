# Ensembles

An ensemble is a named group of plugins attached to a stage. It carries a combine mode and a
merge strategy, so the same plugin set can be run as a single model, a fan-out, a chain, a race,
or a side-by-side comparison.

## Preset format

```toml
[ensemble]
id = "coding-crew"
name = "Coding Crew"
stage = "process"
mode = "parallel"
merge = "synthesize"
synthesizer = "voice"
timeout_seconds = 300
max_parallel = 3
enabled = true
description = "Fan out to code models, then synthesize one answer."

[[members]]
plugin_id = "rwkv7_g1m"

[[members]]
plugin_id = "qwen_coder"
overrides = { temperature = 0.2, max_tokens = 1024 }

[[members]]
plugin_id = "needle3"
enabled = false
```

Members are ordered. Result ordering is always manifest order, regardless of completion order.

## Modes

| Mode | Behavior |
| :--- | :--- |
| `single` | Run one enabled member (the first, or one restricted with `--plugin`). |
| `parallel` | Fan out on forked threads, wait for all non-cancelled members, merge. |
| `sequential` | Chain members; each receives prior thoughts and the current draft. |
| `race` | First successful non-empty response wins; cancel the remaining members. |
| `compare` | Run all members in parallel and return separate outputs. No merge. |

Rules:

- `compare` requires `merge = "none"`.
- `race` uses `first_success`; other merges are ignored.
- Empty or whitespace-only output is a failure for `race` and `first_success`.
- A member failure does not fail a run if another succeeds. All-fail returns an aggregate error.
- A per-member timeout overrides the ensemble timeout.
- Cancellation always wins.
- A synthesizer or judge must exist, be enabled, and support the stage. Synthesis depth is
  capped at one.

## Merge strategies

| Strategy | Behavior |
| :--- | :--- |
| `concat` | Labeled blocks: `[plugin_id]: text`. Default for parallel. |
| `synthesize` | Send all member outputs to a synthesizer plugin (typically a `move` model or `voice`). |
| `vote` | Normalize short answers and take the majority; ties fall back to member order. |
| `best_of` | A judge plugin scores candidates; highest score wins; ties fall back to order. |
| `first_success` | First successful member in deterministic order. |
| `none` | No merged text; intended for compare. |

`vote` and `best_of` are best for short or structured answers. `synthesize` is the
general-purpose merge for long responses.

## Stage ensembles

Every stage can have an ensemble:

- `sense`: perception and routing.
- `reflex`: a race of fast-path plugins.
- `process`: the main fan-out. This is the ensemble the GUI edits by default.
- `move`: a chain of formatters/voice plugins; the last successful output wins.

## Running

```bash
lightai run "prompt" --ensemble coding-crew --trace
lightai run "prompt" --ensemble demo-compare
lightai run "prompt" --ensemble demo-parallel --mode sequential
lightai run "prompt" --ensemble demo-parallel --merge vote
lightai run "prompt" --ensemble coding-crew --plugin rwkv7_g1m --plugin qwen_coder
```

The GUI loads the same files from `ensembles/`. A preset saved by the GUI is a normal TOML file
that the CLI can run unchanged.
