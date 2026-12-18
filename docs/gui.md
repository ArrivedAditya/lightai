# Desktop app (GPUI)

`lightai-gui` is a native GPUI 0.3 shell. It owns a Tokio runtime, loads the same project
profile as the CLI, and runs the engine in-process. There is no GTK shell.

## Layout

```
┌────────────────────────────────────────────────────────────────────────┐
│ lightai · status · plugins                Run   Cancel   Reload        │
├──────────────┬────────────────────────────────────┬────────────────────┤
│ Plugin       │ Conversation                       │ Ensemble rack      │
│ library      │  messages + final merged answer    │  preset chips      │
│ by stage     │                                    │  mode + merge      │
│ health dots  │                                    │  members + status  │
│              │  message input                     │  live outputs      │
├──────────────┴────────────────────────────────────┴────────────────────┤
│ Trace timeline: step · stage · plugin · action · latency · tokens      │
└────────────────────────────────────────────────────────────────────────┘
```

## Behavior

- Click a plugin to toggle it. Changes apply to the in-memory registry immediately.
- Select an ensemble preset, then optionally override its mode or merge strategy.
- Type a message and press Enter (or click Run). The engine streams member deltas into the live
  output panes and the final answer into the conversation.
- Press Esc or click Cancel to cancel the active run.
- Reload re-reads `lightai.toml`, plugins, and ensembles.
- Health checks run on load and are shown as colored dots.

The input is a small custom text field (key down handling) rather than a full editor. It supports
Enter to run, Esc to cancel, Backspace, Space, and printable characters.

## Running

```bash
cargo run -p lightai-gui -- --config lightai.toml
```

or, with both binaries built:

```bash
cargo build -p lightai-gui
cargo run -p lightai-cli -- gui --config lightai.toml
```

`LIGHTAI_GUI_BIN` overrides the binary path used by `lightai gui`.

## Linux dependencies

```bash
sudo apt install build-essential pkg-config libfontconfig-dev \
  libwayland-dev libxkbcommon-dev libxcb1-dev libxkbcommon-x11-dev libvulkan1
```

GPUI uses Wayland or X11 directly. A headless CI can build the crate; smoke tests need a display.

## Design notes

- `gpui` and `gpui_platform` are pinned to `=0.3.0` because GPUI is pre-1.0.
- All GPUI API usage is confined to `lightai-gui`; the core crates remain headless and testable.
- Engine events cross from Tokio to GPUI through `async_channel`; the UI task calls `cx.notify()`.
- The GUI and CLI/TUI share `lightai-runtime`, so the same preset and prompt produce the same
  final answer.
- For terminals, use the Ratatui TUI documented in [docs/tui.md](tui.md).
