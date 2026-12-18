# ADR 0004: GPUI desktop shell

- Status: accepted
- Date: 2026-12-14

## Context

The previous GUI direction depended on GTK. A hybrid Rust/Python UI would add a second event
loop and another runtime to package and debug.

## Decision

Build the desktop app with GPUI 0.3, pinned to `=0.3.0`, using the `gpui_platform` crate with
Wayland and X11 features. All GPUI API usage stays inside `lightai-gui`.

The app owns a Tokio runtime. Engine events cross into GPUI through `tokio::sync::mpsc`; a GPUI task
updates state and calls `cx.notify()`.

## Consequences

- One native binary, no GTK dependency, no webview.
- GPUI is pre-1.0, so the version is pinned and API usage is isolated.
- Linux build dependencies are Wayland/X11/Vulkan/fontconfig, documented in the README.
- GUI integration tests need a display; CI only builds the crate.
