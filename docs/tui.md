# Terminal UI (Ratatui)

`lightai-tui` is the interactive terminal frontend. It is built with `ratatui` 0.29 and the
`crossterm` 0.28 backend (the version Ratatui 0.29 shares, avoiding a duplicate terminal crate).
It runs the same in-process engine and `Thread` as the CLI and GPUI app.

## Launching

```bash
lightai chat --config lightai.toml          # Ratatui TUI when stdin/stdout are a TTY
lightai chat --config lightai.toml --plain  # line-based fallback for pipes/scripts
lightai tui --config lightai.toml           # explicit TUI; errors if not a terminal
```

`--ensemble`, `--mode`, `--merge`, `--plugin`, and `--trace` work the same way as with `run`.
`--trace` also prints trace details under each timeline row.

## Layout

```
┌──────────────────────────────────────────────────────────────────────────┐
│ LightAI · project · ensemble (mode/merge)              status          │
├─────────────────┬────────────────────────────────────────┬───────────────┤
│ Library         │ Conversation                           │ Members/Trace │
│ PLUGINS         │  you › prompt                          │ LIVE MEMBERS  │
│  ● healthy      │  lightai › streaming answer            │  ◐ plugin …   │
│  ○ disabled     │  [module · latency · tokens]           │ ───────────── │
│ ENSEMBLES       │                                        │ TRACE         │
│  ▸ demo-parallel│                                        │ [1] process … │
├─────────────────┴────────────────────────────────────────┴───────────────┤
│ Prompt ──────────────────────────────────────────────────────────────────│
│ Ask LightAI…                                                             │
└──────────────────────────────────────────────────────────────────────────┘
│ keys hint                                              mode/merge        │
```

- Width ≥ 104 shows Library, Conversation, and Members/Trace.
- Width ≥ 76 shows Library and Conversation.
- Narrower terminals show only the Conversation.
- Plugin health dots: green healthy, yellow degraded, red unreachable, hollow disabled. A `↯`
  marks plugins with `reasoning_effort` configured.
- Live member panes show streaming deltas, completion latency/tokens, or failures. The trace
  panel lists the current turn's steps with action, latency, and token counts.

## Keys

| Key | Action |
| :--- | :--- |
| `Enter` | Send prompt, or execute a `/command`. |
| `Ctrl+C` | Cancel the active run; quit when idle. |
| `Esc` | Close help, cancel the active run, or clear the input. |
| `F1` | Toggle help. |
| `F5` | Reload config, plugins, and ensembles (when idle). |
| `Ctrl+L` | Refresh plugin health. |
| `Up` / `Down` | Browse prompt history. |
| `PgUp` / `PgDn` | Scroll the conversation; scrolling up disables follow mode. |
| `Ctrl+U` / `Ctrl+K` / `Ctrl+W` | Clear before cursor / kill to end / delete word. |
| `Ctrl+A` / `Ctrl+E` / `Home` / `End` | Move cursor to start/end. |
| `Left` / `Right` / `Backspace` / `Delete` | Edit the prompt. |
| `Ctrl+D` | Quit when the prompt is empty. |

Bracketed paste is enabled; newlines in pasted text become spaces because the editor is a single
line.

## Slash commands

| Command | Effect |
| :--- | :--- |
| `/ensemble [id\|default\|list]` | Pick a process ensemble or restore the default. |
| `/mode single\|parallel\|sequential\|race\|compare\|default` | Override the combine mode. |
| `/merge concat\|synthesize\|vote\|best_of\|first_success\|none\|default` | Override the merge strategy. |
| `/plugins` | List plugins by stage with health and reasoning mode. |
| `/ensembles` | List ensemble presets, stages, modes, and members. |
| `/health` | Re-run health checks. |
| `/reload` | Reload config, plugins, and ensembles. |
| `/clear` | Clear the visible transcript, current thread, and trace. |
| `/help` | Show the help overlay. |
| `/quit`, `/exit` | Leave the TUI. |

## Behavior notes

- Terminal state is restored on normal exit, errors, and panics.
- Cancelling stops the run but keeps the `Thread` and traces; cancelled and failed runs are
  reported in the transcript.
- Reload is refused while a run is active to keep the in-flight registry stable.
- Streaming updates are coalesced in a Tokio task and drawn on a short tick, so a slow terminal
  does not back-pressure the engine.

## Tests

The TUI is headless-testable with Ratatui's `TestBackend`. The crate tests cover wrapping, input
editing and history, slash-command state changes, and rendering the full layout.
