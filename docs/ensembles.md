# Ensembles

An ensemble is a named group of plugins. It carries a combine mode and a merge strategy, so the
same plugin set can be run as a single model, a fan-out, a chain, a race, or a side-by-side
comparison. Any plugin can also run alone without a preset.

## Preset format

```toml
[ensemble]
id = "coding-crew"
name = "Coding Crew"
mode = "parallel"
merge = "concat"
timeout_seconds = 300
max_parallel = 3
enabled = true
description = "Fan out to code models in parallel."

[[members]]
plugin_id = "rwkv7_g1m"

[[members]]
plugin_id = "mock_alpha"
overrides = { temperature = 0.2, max_tokens = 1024 }

[[members]]
plugin_id = "needle3"
enabled = false
```

Members are ordered. Result ordering is always manifest order, regardless of completion order.

## Modes

| Mode | Behavior |
| :--- | :--- |
| `single` | Run one enabled member (`default_plugin` if listed among the members, otherwise the first; `--plugin` restricts the member list). |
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
- A synthesizer or judge must be a registered plugin. Synthesis depth is capped at one.

## Merge strategies

| Strategy | Behavior |
| :--- | :--- |
| `concat` | Labeled blocks: `[plugin_id]: text`. Default for parallel. |
| `synthesize` | Send all member outputs to a synthesizer plugin (typically a voice, formatter, or judge). |
| `vote` | Normalize short answers and take the majority; ties fall back to member order. |
| `best_of` | A judge plugin scores candidates; highest score wins; ties fall back to order. |
| `first_success` | First successful member in deterministic order. |
| `none` | No merged text; intended for compare. |

`vote` and `best_of` are best for short or structured answers. `synthesize` is the
general-purpose merge for long responses.

## Custom combinations

The GUI composes plugins explicitly as a node graph; see [docs/gui.md](gui.md).
Saved graphs live in `graphs/*.toml` and keep node positions, port connections, and combine
strategies.

## Running

```bash
lightai run "prompt" --ensemble coding-crew --trace
lightai run "prompt" --ensemble demo-compare
lightai run "prompt" --ensemble demo-parallel --mode sequential
lightai run "prompt" --ensemble demo-parallel --merge vote
lightai run "prompt" --ensemble coding-crew --plugin rwkv7_g1m --plugin mock_alpha
```

The CLI runs presets from `ensembles/`; a GUI graph is saved as a normal TOML file under
`graphs/` and can be opened by any GUI instance.
