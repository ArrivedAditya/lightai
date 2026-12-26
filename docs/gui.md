# Desktop app (GPUI)

`lightai-gui` is a native GPUI 0.3 shell. It owns a Tokio runtime, loads the same project
profile as the CLI, and runs saved graphs in-process. There is no GTK shell.

## Layout

```
┌──────────────────┬─────────────────────────────────────────────────────┐
│ Plugin library   │ Graph toolbar: name · − 100% + Fit · New · Save     │
│  + Plugin A  ●   │                                                     │
│  + Plugin B  ●   │   INPUT ──────► plugin ──────► RESULT               │
│                  │          context / combine wires                    │
│ SAVED GRAPHS     │ Node inspector (selected node, model URL, strategies)│
├──────────────────┴─────────────────────────────────────────────────────┤
│ OUTPUT: conversation / streamed member preview                         │
│ message input (click to focus, visible caret) · Run · Cancel · Reload  │
├────────────────────────────────────────────────────────────────────────┤
│ lightai 0.1.0                                      plugins · status    │
└────────────────────────────────────────────────────────────────────────┘
```

The window has no top header bar, no right-side ensemble rack, and no combination preset
controls. The root is pure black (`#000000`). Panels, nodes, and the canvas use neutral dark
graphite with a warm bronze accent — no slate or navy boxes. The library sidebar lists plugins
flat (no stage groups).

## Building a graph

- Click a plugin in the library to place a node on the graph canvas. Any plugin can run alone
  or with any other plugin. Manifest enablement controls defaults and health checks, not
  whether a node can execute.
- A plugin node has a required `prompt` input, an optional repeatable `context` input, and a
  `response` output. Input supplies the composer message. Result collects one or more response
  edges; multiple responses are returned as a labelled concatenation.
- Drag from either end of a connection: an output port to an input port, or an input port to
  an output port. Click an output and then an input (or vice versa) to connect without holding
  the mouse. While dragging, a live Bézier wire follows the pointer and snaps to compatible
  sockets; press Esc to cancel a pending wire. Dragging from a connected input port detaches
  its most recent incoming wire: drop it on another compatible input port to reconnect it,
  drop it on empty canvas to remove it, or press Esc to restore the original wire. Drag node
  cards to move them.
- Select a node and press `Delete` (or `Backspace`) while the canvas is focused to delete it.
  The Input and Result nodes are fixed and cannot be deleted.
- Graph navigation follows Blender conventions: opened and new graphs are framed automatically,
  middle-drag or right-drag pans the canvas, and Space+left-drag pans after clicking the canvas
  to focus it. The mouse wheel zooms around the cursor; trackpad scrolling pans and
  Ctrl/Cmd+scroll or pinch zooms. The toolbar **−**, zoom percentage (click for 100%), **+**, and
  **Fit** buttons work without a trackpad or gesture support. Keys: `+`/`-` zoom, `0` resets
  zoom to 100%, `Home` fits the graph, `F` frames the selected node, and `Delete` removes the
  selected node. Socket hit and snap targets stay screen-sized at every zoom level.
- **+ Combine** adds a fan-in node. Its policies are `concat`, `vote`, `best_of`, `synthesize`,
  and `first_success`. `best_of` requires a judge plugin and `synthesize` requires a synthesizer
  plugin. This makes parallel, vote, compare, and synthesis runs explicit topology rather than
  global mode/merge switches.
- A graph must contain exactly one Input and one Result, every plugin needs one prompt edge,
  every node must lie on a path from Input to Result, and cycles are rejected. These checks run
  on Save and Run with the error shown above the composer.
- **Save** writes `<id>.toml` into the first configured `graph_dirs` directory (default
  `graphs/`) with nodes, positions, edges, and combine settings. **New** starts a blank
  Input → Result graph. Click a saved graph in the sidebar to reopen it; graphs are loaded from
  every configured `graph_dirs` directory.
- Legacy ensemble presets remain available to the CLI; the GUI does not toggle
  combinations or edit ensembles directly.

## Model URLs

Selecting an `openai_compat` or `rwkv_sidecar` plugin node shows a **Model URL** field in the
inspector. Click the field, type an `http://` or `https://` endpoint, and press Enter or click
**Save URL** (Esc reverts the draft). LightAI validates the URL, writes
`[backend].base_url` back to that plugin's manifest file, and reloads the plugin runtime and
health check while keeping the current graph, unsaved graph edits, selection, and viewport.
Saving preserves comments and unrelated fields in the manifest; legacy manifests without a
source file are written to the first configured plugin directory. Edits to a manifest that
uses `${ENV_VAR}` in `base_url` replace the placeholder with the literal URL.

## Running

- Type a message and click Run (or press Enter). Engine events stream member deltas into the
  live preview; the final response and any `[audio: <path>]` metadata appear in OUTPUT.
- When a plugin returns `metadata.audio_path` (for example Paradee), the generated `.wav` plays
  automatically through the native audio output after the run finishes. Starting a new run,
  cancelling, or reloading stops the current playback; playback errors are shown in the status
  area without removing the response.
- Press Esc or click Cancel to cancel the active run.
- Reload re-reads `lightai.toml`, plugins, ensembles, and graphs.
- Health checks run on load and are shown as colored dots. Plugin display names update to the
  model reported by `/v1/models` (for example the RWKV server model name).
- The bottom status bar shows `lightai 0.1.0` on the left and graph/run status on the right.

The message box is click-to-focus: clicking anywhere in it focuses the field and shows a warm
caret. It supports Enter to run, Esc to cancel, Backspace/Delete, Space, Ctrl+U (clear),
Ctrl+W (delete word), Ctrl+C (cancel run), and printable characters. The app does not autofocus
the composer on startup.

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
sudo apt install build-essential pkg-config libfontconfig-dev libasound2-dev \
  libwayland-dev libxkbcommon-dev libxcb1-dev libxkbcommon-x11-dev libvulkan1
```

GPUI uses Wayland or X11 directly, and native WAV playback uses ALSA on Linux. A headless CI
can build the crate with the headers installed; display- and audio-dependent smoke tests need a
display and an audio device.

## Design notes

- `gpui` and `gpui_platform` are pinned to `=0.3.0` because GPUI is pre-1.0.
- All GPUI API usage is confined to `lightai-gui`; the core crates remain headless and testable.
- Graph schema and validation live in `lightai-config::graph`; execution lives in
  `lightai-engine`; GPUI only edits and renders the shared model.
- Engine events cross from Tokio to GPUI through `tokio::sync::mpsc`; the UI task calls `cx.notify()`.
- The GUI and CLI share `lightai-runtime`, so the same plugin manifests and sidecars are used.
