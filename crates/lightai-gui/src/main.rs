//! GPUI desktop shell. All GPUI API usage is confined to this crate.

mod audio;
mod graph_canvas;

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use gpui::{
    canvas, div, point, prelude::*, px, rgb, size, App, Bounds, Context, CursorStyle, Div,
    FocusHandle, Focusable, KeyDownEvent, KeyUpEvent, MouseButton, MouseDownEvent, MouseExitEvent,
    MouseMoveEvent, MouseUpEvent, PathBuilder, PinchEvent, Pixels, Point, Render, ScrollDelta,
    ScrollEvent, SharedString, Task, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use graph_canvas::{
    fit_view_rect, graph_world_bounds, hit_node, hit_port, node_height, node_world_bounds,
    port_radius_px, port_world_pos, ports_for_node, snap_target, PortDirection, PortRef, Viewport,
    CLICK_DRAG_THRESHOLD_PX, FRAME_MARGIN, NODE_BODY_TOP, NODE_HEADER, NODE_ROW_H, NODE_W,
    PORT_HIT_RADIUS_PX, PORT_SNAP_RADIUS_PX,
};
use lightai_config::graph::CONTEXT_PORT;
use lightai_config::{persist_plugin_base_url, GraphEdge, GraphFile, GraphNode, PluginManifest};
use lightai_core::{MergeStrategy, Thread};
use lightai_engine::{EngineEvent, RunOutcome};
use lightai_runtime::LightAi;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use audio::AudioPlayback;

// Dark, neutral graphite palette with a warm bronze accent. The window root is
// pure black; none of the surfaces use slate/navy/blue.
const BG: u32 = 0x000000;
const CANVAS: u32 = 0x080808;
const PANEL: u32 = 0x111111;
const PANEL_ALT: u32 = 0x0c0c0c;
const SURFACE: u32 = 0x191919;
const SURFACE_ALT: u32 = 0x222222;
const BORDER: u32 = 0x2b2b2b;
const BORDER_STRONG: u32 = 0x414141;
const TEXT: u32 = 0xf0f0f0;
const MUTED: u32 = 0xa0a0a0;
const ACCENT: u32 = 0xdfa15a;
const ACCENT_DIM: u32 = 0x47331e;
const WIRE: u32 = 0x8f8f8f;
const WIRE_ACTIVE: u32 = 0xdfa15a;
const OK: u32 = 0x7dbb7d;
const WARN: u32 = 0xdfa15a;
const ERR: u32 = 0xe07a7a;
const ERROR_BG: u32 = 0x2a1717;
const GRID: u32 = 0x141414;
const GRID_MAJOR: u32 = 0x1d1d1d;

#[derive(Debug, Clone)]
struct PluginInfo {
    id: String,
    name: String,
    enabled: bool,
    kind: String,
    manifest: PluginManifest,
}

#[derive(Debug, Clone)]
struct ChatLine {
    role: String,
    content: String,
}

#[derive(Debug, Clone, Default)]
struct LivePane {
    content: String,
    error: Option<String>,
}

#[derive(Debug, Clone)]
struct DetachedWire {
    index: usize,
    edge: GraphEdge,
    was_dirty: bool,
}

#[derive(Debug, Clone)]
struct WireState {
    origin: PortRef,
    start: [f32; 2],
    cursor: [f32; 2],
    dragging: bool,
    target: Option<PortRef>,
    detached: Option<DetachedWire>,
}

#[derive(Debug, Clone)]
enum Interaction {
    Idle,
    Wire(WireState),
    Pending(WireState),
    NodeDrag { node_id: String, last: [f32; 2] },
    Pan { button: MouseButton, last: [f32; 2] },
}

impl Interaction {
    fn wire(&self) -> Option<&WireState> {
        match self {
            Interaction::Wire(wire) | Interaction::Pending(wire) => Some(wire),
            Interaction::Idle | Interaction::NodeDrag { .. } | Interaction::Pan { .. } => None,
        }
    }

    fn is_connecting(&self) -> bool {
        matches!(self, Interaction::Wire(_) | Interaction::Pending(_))
    }
}

enum UiEvent {
    Engine(EngineEvent),
    Finished(Box<RunOutcome>, Thread),
    Failed(String, Thread),
    Health(Vec<(String, String)>, BTreeMap<String, String>),
    AudioFailed(String),
}

struct LightAiApp {
    config_path: PathBuf,
    runtime: tokio::runtime::Runtime,
    ai: Option<Arc<RwLock<LightAi>>>,
    plugins: Vec<PluginInfo>,
    health: BTreeMap<String, String>,
    saved_graphs: Vec<GraphFile>,
    graph_dirs: Vec<PathBuf>,
    plugin_dirs: Vec<PathBuf>,
    graph: GraphFile,
    graph_path: Option<PathBuf>,
    graph_dirty: bool,
    selected_node: Option<String>,
    viewport: Viewport,
    interaction: Interaction,
    hover_port: Option<PortRef>,
    hover_node: Option<String>,
    space_held: bool,
    pending_fit: bool,
    fit_canvas_size: Option<[f32; 2]>,
    canvas_focus: FocusHandle,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    messages: Vec<ChatLine>,
    thread: Option<Thread>,
    live: BTreeMap<String, LivePane>,
    input: String,
    input_focus: FocusHandle,
    url_edit: String,
    url_edit_plugin: Option<String>,
    url_focus: FocusHandle,
    audio: AudioPlayback,
    status: String,
    error: Option<String>,
    running: bool,
    cancel: CancellationToken,
    ui_tx: UnboundedSender<UiEvent>,
    _event_task: Task<()>,
}

impl LightAiApp {
    fn new(cx: &mut Context<Self>, config_path: PathBuf) -> Self {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime");
        let (ui_tx, ui_rx) = tokio::sync::mpsc::unbounded_channel();
        let mut app = Self {
            config_path,
            runtime,
            ai: None,
            plugins: Vec::new(),
            health: BTreeMap::new(),
            saved_graphs: Vec::new(),
            graph_dirs: Vec::new(),
            plugin_dirs: Vec::new(),
            graph: GraphFile::new("graph-1", "Graph 1"),
            graph_path: None,
            graph_dirty: false,
            selected_node: None,
            viewport: Viewport::default(),
            interaction: Interaction::Idle,
            hover_port: None,
            hover_node: None,
            space_held: false,
            pending_fit: true,
            fit_canvas_size: None,
            canvas_focus: cx.focus_handle(),
            canvas_bounds: Rc::new(Cell::new(Bounds::default())),
            messages: Vec::new(),
            thread: None,
            live: BTreeMap::new(),
            input: String::new(),
            input_focus: cx.focus_handle(),
            url_edit: String::new(),
            url_edit_plugin: None,
            url_focus: cx.focus_handle(),
            audio: AudioPlayback::default(),
            status: "loading configuration".into(),
            error: None,
            running: false,
            cancel: CancellationToken::new(),
            ui_tx: ui_tx.clone(),
            _event_task: Task::ready(()),
        };
        app.load_config(cx);
        app._event_task = Self::spawn_event_loop(cx, ui_rx);
        app
    }

    fn spawn_event_loop(
        cx: &mut Context<Self>,
        mut receiver: UnboundedReceiver<UiEvent>,
    ) -> Task<()> {
        cx.spawn(async move |this, cx| {
            while let Some(event) = receiver.recv().await {
                let updated = this.update(cx, |this, cx| this.handle_event(event, cx));
                if updated.is_err() {
                    break;
                }
            }
        })
    }

    fn load_config(&mut self, cx: &mut Context<Self>) {
        self.load_config_inner(false, cx);
    }

    /// Reload the runtime after a config/runtime change while keeping the
    /// current graph (including unsaved edits), selection, and viewport.
    fn reload_config(&mut self, cx: &mut Context<Self>) {
        self.load_config_inner(true, cx);
    }

    fn load_config_inner(&mut self, preserve_editing: bool, cx: &mut Context<Self>) {
        if self.running {
            self.cancel.cancel();
            self.running = false;
        }
        self.audio.stop();
        self.live.clear();
        let previous_id = self.graph.graph.id.clone();
        match LightAi::from_config(&self.config_path) {
            Ok(ai) => {
                let names = ai.plugin_display_names();
                self.plugins = ai
                    .plugins()
                    .into_iter()
                    .map(|manifest| {
                        let name = names
                            .get(&manifest.plugin.id)
                            .cloned()
                            .unwrap_or_else(|| manifest.plugin.name.clone());
                        PluginInfo {
                            id: manifest.plugin.id.clone(),
                            name,
                            enabled: manifest.plugin.enabled,
                            kind: manifest.backend.kind.as_str().to_owned(),
                            manifest,
                        }
                    })
                    .collect();
                self.saved_graphs = ai.project.graphs.clone();
                self.graph_dirs = ai.project.graph_dirs.clone();
                self.plugin_dirs = ai.project.plugin_dirs.clone();
                if preserve_editing {
                    if self
                        .selected_node
                        .as_ref()
                        .is_some_and(|id| self.graph.node(id).is_none())
                    {
                        self.selected_node = None;
                    }
                } else {
                    if let Some(saved) = self
                        .saved_graphs
                        .iter()
                        .find(|graph| graph.graph.id == previous_id)
                        .cloned()
                    {
                        self.graph_path = saved
                            .source_path
                            .clone()
                            .or_else(|| Some(self.graph_file_path(&saved.graph.id)));
                        self.graph = saved;
                        self.graph_dirty = false;
                    } else if let Some(saved) = self.saved_graphs.first().cloned() {
                        self.graph_path = saved
                            .source_path
                            .clone()
                            .or_else(|| Some(self.graph_file_path(&saved.graph.id)));
                        self.graph = saved;
                        self.graph_dirty = false;
                    } else if self.graph_path.is_none() {
                        self.graph = GraphFile::new(self.next_graph_id(), "Graph 1");
                    }
                    self.selected_node = None;
                    self.viewport = Viewport::default();
                    self.pending_fit = true;
                }
                self.url_edit.clear();
                self.url_edit_plugin = None;
                self.reset_canvas_state();
                self.health.clear();
                let ai = Arc::new(RwLock::new(ai));
                self.ai = Some(ai.clone());
                self.status = "checking health…".into();
                self.error = None;
                self.spawn_health_check(ai);
            }
            Err(error) => {
                if preserve_editing && self.ai.is_some() {
                    self.status = "configuration error".into();
                    self.error = Some(error.to_string());
                } else {
                    self.ai = None;
                    self.plugins.clear();
                    self.saved_graphs.clear();
                    self.graph_dirs.clear();
                    self.plugin_dirs.clear();
                    self.status = "configuration error".into();
                    self.error = Some(error.to_string());
                }
            }
        }
        cx.notify();
    }

    fn plugin_by_id(&self, id: &str) -> Option<&PluginInfo> {
        self.plugins.iter().find(|plugin| plugin.id == id)
    }

    fn current_plugin_url(&self, plugin_id: &str) -> String {
        self.plugin_by_id(plugin_id)
            .and_then(|plugin| plugin.manifest.backend.base_url.clone())
            .unwrap_or_default()
    }

    fn url_edit_text(&self, plugin_id: &str) -> String {
        if self.url_edit_plugin.as_deref() == Some(plugin_id) {
            self.url_edit.clone()
        } else {
            self.current_plugin_url(plugin_id)
        }
    }

    fn sync_url_editor(&mut self, plugin_id: &str) {
        if self.url_edit_plugin.as_deref() != Some(plugin_id) {
            self.url_edit = self.current_plugin_url(plugin_id);
            self.url_edit_plugin = Some(plugin_id.to_owned());
        }
    }

    fn save_plugin_url(&mut self, plugin_id: &str, cx: &mut Context<Self>) {
        let Some(plugin) = self.plugin_by_id(plugin_id).cloned() else {
            self.error = Some(format!("plugin '{plugin_id}' is not loaded"));
            cx.notify();
            return;
        };
        let draft = if self.url_edit_plugin.as_deref() == Some(plugin_id) {
            self.url_edit.clone()
        } else {
            self.current_plugin_url(plugin_id)
        };
        match persist_plugin_base_url(&plugin.manifest, &draft, &self.plugin_dirs) {
            Ok(path) => {
                self.reload_config(cx);
                if self.ai.is_some() {
                    self.status = format!("saved model URL · {}", path.display());
                }
            }
            Err(error) => {
                self.error = Some(format!("failed to save model URL: {error}"));
                cx.notify();
            }
        }
    }

    fn handle_url_key(&mut self, plugin_id: &str, event: &KeyDownEvent, cx: &mut Context<Self>) {
        self.sync_url_editor(plugin_id);
        let keystroke = &event.keystroke;
        if keystroke.modifiers.control || keystroke.modifiers.platform {
            match keystroke.key.as_str() {
                "enter" => self.save_plugin_url(plugin_id, cx),
                "u" => {
                    self.url_edit.clear();
                    cx.notify();
                }
                "w" => {
                    while let Some(ch) = self.url_edit.pop() {
                        if ch.is_whitespace() {
                            break;
                        }
                    }
                    cx.notify();
                }
                _ => {}
            }
            return;
        }
        match keystroke.key.as_str() {
            "enter" => self.save_plugin_url(plugin_id, cx),
            "escape" => {
                self.url_edit_plugin = None;
                self.url_edit.clear();
                cx.notify();
            }
            "backspace" | "delete" => {
                self.url_edit.pop();
                cx.notify();
            }
            "space" => {
                self.url_edit.push(' ');
                cx.notify();
            }
            "tab" => {}
            _ => {
                if let Some(text) = &keystroke.key_char {
                    if !text.is_empty() {
                        self.url_edit.push_str(text);
                        cx.notify();
                    }
                }
            }
        }
    }

    fn spawn_health_check(&self, ai: Arc<RwLock<LightAi>>) {
        let sender = self.ui_tx.clone();
        self.runtime.spawn(async move {
            let ai = ai.read().await;
            let health = ai.health().await;
            let names = ai.plugin_display_names();
            let list = health
                .into_iter()
                .map(|(id, status)| (id, status.to_string()))
                .collect();
            let _ = sender.send(UiEvent::Health(list, names));
        });
    }

    fn next_graph_id(&self) -> String {
        let ids: BTreeSet<&str> = self
            .saved_graphs
            .iter()
            .map(|graph| graph.graph.id.as_str())
            .collect();
        let mut index = 1usize;
        loop {
            let id = format!("graph-{index}");
            if !ids.contains(id.as_str()) && self.graph_path.is_none() {
                return id;
            }
            if !ids.contains(id.as_str()) {
                return id;
            }
            index += 1;
        }
    }

    fn graph_file_path(&self, id: &str) -> PathBuf {
        let directory = self.graph_dirs.first().cloned().unwrap_or_else(|| {
            self.config_path
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .unwrap_or_else(|| std::path::Path::new("."))
                .join("graphs")
        });
        directory.join(format!("{id}.toml"))
    }

    fn plugin_name(&self, id: &str) -> String {
        self.plugins
            .iter()
            .find(|plugin| plugin.id == id)
            .map(|plugin| plugin.name.clone())
            .unwrap_or_else(|| format!("missing plugin: {id}"))
    }

    fn plugin_known(&self, id: &str) -> bool {
        self.plugins.iter().any(|plugin| plugin.id == id)
    }

    fn validate_graph(&self) -> Result<(), String> {
        self.graph.validate()?;
        for node in &self.graph.nodes {
            match node {
                GraphNode::Plugin { plugin_id, .. } => {
                    if !self.plugin_known(plugin_id) {
                        return Err(format!("graph references unknown plugin '{plugin_id}'"));
                    }
                }
                GraphNode::Combine {
                    strategy,
                    synthesizer,
                    judge,
                    ..
                } => match strategy {
                    MergeStrategy::Synthesize => {
                        let id = synthesizer.as_deref().unwrap_or("");
                        if id.is_empty() {
                            return Err("synthesize combine needs a synthesizer plugin".into());
                        }
                        if !self.plugin_known(id) {
                            return Err(format!("unknown synthesizer plugin '{id}'"));
                        }
                    }
                    MergeStrategy::BestOf => {
                        let id = judge.as_deref().unwrap_or("");
                        if id.is_empty() {
                            return Err("best_of combine needs a judge plugin".into());
                        }
                        if !self.plugin_known(id) {
                            return Err(format!("unknown judge plugin '{id}'"));
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        Ok(())
    }

    fn new_graph(&mut self, cx: &mut Context<Self>) {
        let id = self.next_graph_id();
        let number = id
            .trim_start_matches("graph-")
            .parse::<usize>()
            .unwrap_or(1);
        self.graph = GraphFile::new(id, format!("Graph {number}"));
        self.graph_path = None;
        self.graph_dirty = false;
        self.selected_node = None;
        self.viewport = Viewport::default();
        self.pending_fit = true;
        self.reset_canvas_state();
        self.error = None;
        self.status = "new graph".into();
        cx.notify();
    }

    fn open_graph(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(saved) = self
            .saved_graphs
            .iter()
            .find(|graph| graph.graph.id == id)
            .cloned()
        {
            self.graph_path = saved
                .source_path
                .clone()
                .or_else(|| Some(self.graph_file_path(id)));
            self.graph = saved;
            self.graph_dirty = false;
            self.selected_node = None;
            self.viewport = Viewport::default();
            self.pending_fit = true;
            self.reset_canvas_state();
            self.error = None;
            self.status = format!("opened graph {id}");
            cx.notify();
        }
    }

    fn save_graph(&mut self, cx: &mut Context<Self>) {
        if let Err(error) = self.validate_graph() {
            self.error = Some(format!("cannot save graph: {error}"));
            cx.notify();
            return;
        }
        let path = self
            .graph
            .source_path
            .clone()
            .or_else(|| self.graph_path.clone())
            .unwrap_or_else(|| self.graph_file_path(&self.graph.graph.id));
        let Some(parent) = path.parent() else {
            self.error = Some("graph path has no parent directory".into());
            cx.notify();
            return;
        };
        if let Err(error) = std::fs::create_dir_all(parent) {
            self.error = Some(format!("failed to create {}: {error}", parent.display()));
            cx.notify();
            return;
        }
        let text = match toml::to_string_pretty(&self.graph) {
            Ok(text) => text,
            Err(error) => {
                self.error = Some(format!("failed to encode graph: {error}"));
                cx.notify();
                return;
            }
        };
        if let Err(error) = std::fs::write(&path, text) {
            self.error = Some(format!("failed to write {}: {error}", path.display()));
            cx.notify();
            return;
        }
        self.graph.source_path = Some(path.clone());
        if let Some(existing) = self
            .saved_graphs
            .iter_mut()
            .find(|saved| saved.graph.id == self.graph.graph.id)
        {
            *existing = self.graph.clone();
        } else {
            self.saved_graphs.push(self.graph.clone());
        }
        self.graph_path = Some(path.clone());
        self.graph_dirty = false;
        self.error = None;
        self.status = format!("saved {}", path.display());
        cx.notify();
    }

    fn add_plugin_node(&mut self, plugin_id: &str, cx: &mut Context<Self>) {
        let count = self
            .graph
            .nodes
            .iter()
            .filter(|node| matches!(node, GraphNode::Plugin { .. } | GraphNode::Combine { .. }))
            .count();
        let position = [
            260.0 + (count % 2) as f32 * 220.0,
            124.0 + (count / 2) as f32 * 140.0,
        ];
        let id = self.graph.add_plugin(plugin_id, position);
        self.selected_node = Some(id);
        self.graph_dirty = true;
        self.error = None;
        self.status = format!("added {} · connect its ports", self.plugin_name(plugin_id));
        cx.notify();
    }

    fn add_combine_node(&mut self, cx: &mut Context<Self>) {
        let count = self
            .graph
            .nodes
            .iter()
            .filter(|node| matches!(node, GraphNode::Combine { .. }))
            .count();
        let position = [450.0, 250.0 + count as f32 * 96.0];
        let id = self.graph.add_combine(MergeStrategy::Concat, position);
        self.selected_node = Some(id);
        self.graph_dirty = true;
        self.error = None;
        self.status = "added combine node".into();
        cx.notify();
    }

    fn delete_selected(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_node.clone() else {
            return;
        };
        if matches!(
            self.graph.node(&id),
            Some(GraphNode::Input { .. } | GraphNode::Result { .. })
        ) {
            self.error = Some("the input and result nodes are fixed".into());
            cx.notify();
            return;
        }
        self.graph.nodes.retain(|node| node.id() != id);
        self.graph
            .edges
            .retain(|edge| edge.from != id && edge.to != id);
        self.selected_node = None;
        self.reset_canvas_state();
        self.graph_dirty = true;
        self.error = None;
        cx.notify();
    }

    fn restore_detached(&mut self, detached: DetachedWire) {
        self.graph.restore_edge(detached.index, detached.edge);
        self.graph_dirty = detached.was_dirty;
    }

    /// Cancel the active canvas interaction. A detached connection is restored
    /// to its original edge and position. Returns whether anything was active.
    fn cancel_interaction(&mut self) -> bool {
        let was_active = !matches!(self.interaction, Interaction::Idle);
        let detached = match &self.interaction {
            Interaction::Wire(wire) | Interaction::Pending(wire) => wire.detached.clone(),
            _ => None,
        };
        if let Some(detached) = detached {
            self.restore_detached(detached);
        }
        self.interaction = Interaction::Idle;
        self.hover_port = None;
        self.hover_node = None;
        was_active
    }

    /// Finish a dragged wire at the current pointer position. A wire detached
    /// from an input reconnects when dropped on an input, stays untouched when
    /// returned to its original input, and is removed on an empty drop.
    fn finish_wire(&mut self, wire: WireState, local: Option<[f32; 2]>, cx: &mut Context<Self>) {
        let target = local.and_then(|point| {
            snap_target(
                &self.graph,
                &self.viewport,
                &wire.origin,
                point,
                PORT_SNAP_RADIUS_PX,
            )
        });
        self.interaction = Interaction::Idle;
        self.hover_port = None;
        self.hover_node = None;
        if let Some(detached) = wire.detached {
            if let Some(target) = target {
                if target.direction == PortDirection::Input
                    && target.node_id == detached.edge.to
                    && target.name == detached.edge.to_port
                {
                    self.restore_detached(detached);
                    self.error = None;
                    cx.notify();
                    return;
                }
                if self.connect_ports(wire.origin, target, cx) {
                    return;
                }
                self.restore_detached(detached);
                cx.notify();
                return;
            }
            self.graph_dirty = true;
            self.error = None;
            self.status = "removed wire".into();
            cx.notify();
            return;
        }
        if let Some(target) = target {
            self.connect_ports(wire.origin, target, cx);
        } else {
            cx.notify();
        }
    }

    fn reset_canvas_state(&mut self) {
        self.interaction = Interaction::Idle;
        self.hover_port = None;
        self.hover_node = None;
        self.space_held = false;
    }

    fn connect_ports(&mut self, first: PortRef, second: PortRef, cx: &mut Context<Self>) -> bool {
        let (from, to) = match (first.direction, second.direction) {
            (PortDirection::Output, PortDirection::Input) => (first, second),
            (PortDirection::Input, PortDirection::Output) => (second, first),
            _ => {
                self.error = Some("connect an output port to an input port".into());
                self.interaction = Interaction::Idle;
                self.hover_port = None;
                cx.notify();
                return false;
            }
        };
        self.interaction = Interaction::Idle;
        self.hover_port = None;
        self.hover_node = None;
        let connected = match self.graph.connect(&from.node_id, &to.node_id, &to.name) {
            Ok(()) => {
                self.graph_dirty = true;
                self.error = None;
                self.selected_node = Some(to.node_id.clone());
                self.status = format!("connected {} → {}", from.node_id, to.node_id);
                true
            }
            Err(error) => {
                self.error = Some(error);
                false
            }
        };
        cx.notify();
        connected
    }

    fn canvas_size(&self) -> Option<[f32; 2]> {
        let bounds = self.canvas_bounds.get();
        let width = bounds.size.width.as_f32();
        let height = bounds.size.height.as_f32();
        (width > 1.0 && height > 1.0).then_some([width, height])
    }

    fn canvas_center(&self) -> [f32; 2] {
        self.canvas_size()
            .map(|[width, height]| [width * 0.5, height * 0.5])
            .unwrap_or([420.0, 280.0])
    }

    fn canvas_local(&self, position: Point<Pixels>) -> Option<[f32; 2]> {
        let bounds = self.canvas_bounds.get();
        if bounds.size.width.as_f32() <= 1.0 || bounds.size.height.as_f32() <= 1.0 {
            return None;
        }
        Some([
            (position.x - bounds.origin.x).as_f32(),
            (position.y - bounds.origin.y).as_f32(),
        ])
    }

    fn zoom_around(&mut self, cursor: [f32; 2], factor: f32, cx: &mut Context<Self>) {
        self.viewport.zoom_by_around(cursor, factor);
        cx.notify();
    }

    fn zoom_center(&mut self, factor: f32, cx: &mut Context<Self>) {
        let center = self.canvas_center();
        self.zoom_around(center, factor, cx);
    }

    fn reset_zoom(&mut self, cx: &mut Context<Self>) {
        let center = self.canvas_center();
        let factor = 1.0 / self.viewport.zoom;
        self.zoom_around(center, factor, cx);
    }

    fn fit_view(&mut self, cx: &mut Context<Self>) {
        let Some(canvas_size) = self.canvas_size() else {
            self.viewport = Viewport::default();
            cx.notify();
            return;
        };
        if let Some(rect) = graph_world_bounds(&self.graph) {
            self.viewport = fit_view_rect(rect, canvas_size, FRAME_MARGIN);
            self.pending_fit = false;
        }
        cx.notify();
    }

    fn frame_selected(&mut self, cx: &mut Context<Self>) {
        let Some(id) = self.selected_node.clone() else {
            self.fit_view(cx);
            return;
        };
        let Some(node) = self.graph.node(&id) else {
            self.fit_view(cx);
            return;
        };
        let Some(canvas_size) = self.canvas_size() else {
            return;
        };
        self.viewport = fit_view_rect(node_world_bounds(node), canvas_size, FRAME_MARGIN);
        cx.notify();
    }

    fn handle_canvas_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(local) = self.canvas_local(event.position) else {
            return;
        };
        window.focus(&self.canvas_focus, cx);
        let clicked_port = hit_port(&self.graph, &self.viewport, local, PORT_HIT_RADIUS_PX);
        match event.button {
            MouseButton::Middle | MouseButton::Right => {
                self.interaction = Interaction::Pan {
                    button: event.button,
                    last: local,
                };
                self.hover_port = None;
                self.hover_node = None;
                cx.notify();
                return;
            }
            MouseButton::Left => {}
            _ => return,
        }
        if self.space_held {
            self.interaction = Interaction::Pan {
                button: MouseButton::Left,
                last: local,
            };
            self.hover_port = None;
            self.hover_node = None;
            cx.notify();
            return;
        }
        if let Interaction::Pending(wire) = self.interaction.clone() {
            if let Some(port) = clicked_port.clone() {
                if port == wire.origin {
                    self.interaction = Interaction::Idle;
                    self.hover_port = None;
                } else if wire.origin.compatible_with(&port) {
                    self.connect_ports(wire.origin, port, cx);
                    return;
                } else if wire.origin.direction == port.direction {
                    self.selected_node = Some(port.node_id.clone());
                    self.hover_port = Some(port.clone());
                    self.interaction = Interaction::Pending(WireState {
                        origin: port,
                        start: local,
                        cursor: local,
                        dragging: false,
                        target: None,
                        detached: None,
                    });
                    self.error = None;
                } else {
                    self.interaction = Interaction::Idle;
                    self.hover_port = None;
                }
                cx.notify();
                return;
            }
            self.interaction = Interaction::Idle;
            self.hover_port = None;
            self.hover_node = None;
        }
        if let Some(port) = clicked_port {
            self.selected_node = Some(port.node_id.clone());
            self.hover_port = Some(port.clone());
            self.hover_node = None;
            self.error = None;
            if port.direction == PortDirection::Input {
                if let Some((index, edge)) =
                    self.graph.detach_latest_incoming(&port.node_id, &port.name)
                {
                    let detached = DetachedWire {
                        index,
                        edge: edge.clone(),
                        was_dirty: self.graph_dirty,
                    };
                    let origin = PortRef::new(
                        edge.from.clone(),
                        PortDirection::Output,
                        edge.from_port.clone(),
                    );
                    self.interaction = Interaction::Wire(WireState {
                        origin,
                        start: local,
                        cursor: local,
                        dragging: false,
                        target: None,
                        detached: Some(detached),
                    });
                    cx.notify();
                    return;
                }
            }
            self.interaction = Interaction::Wire(WireState {
                start: local,
                cursor: local,
                dragging: false,
                target: None,
                origin: port,
                detached: None,
            });
            cx.notify();
            return;
        }
        if let Some(node_id) = hit_node(&self.graph, &self.viewport, local) {
            self.selected_node = Some(node_id.clone());
            self.hover_port = None;
            self.hover_node = Some(node_id.clone());
            self.error = None;
            self.interaction = Interaction::NodeDrag {
                node_id,
                last: local,
            };
            cx.notify();
            return;
        }
        self.selected_node = None;
        self.interaction = Interaction::Idle;
        self.hover_port = None;
        self.hover_node = None;
        cx.notify();
    }

    fn handle_canvas_mouse_move(&mut self, event: &MouseMoveEvent, cx: &mut Context<Self>) {
        let Some(local) = self.canvas_local(event.position) else {
            return;
        };
        match self.interaction.clone() {
            Interaction::Wire(mut wire) => {
                if event.pressed_button != Some(MouseButton::Left) {
                    if wire.dragging {
                        self.finish_wire(wire, Some(local), cx);
                    } else {
                        if let Some(detached) = wire.detached {
                            self.restore_detached(detached);
                        }
                        self.interaction = Interaction::Idle;
                        self.hover_port = None;
                        self.hover_node = None;
                        cx.notify();
                    }
                    return;
                }
                if !wire.dragging {
                    let dx = local[0] - wire.start[0];
                    let dy = local[1] - wire.start[1];
                    if dx * dx + dy * dy > CLICK_DRAG_THRESHOLD_PX * CLICK_DRAG_THRESHOLD_PX {
                        wire.dragging = true;
                    }
                }
                wire.cursor = local;
                wire.target = if wire.dragging {
                    snap_target(
                        &self.graph,
                        &self.viewport,
                        &wire.origin,
                        local,
                        PORT_SNAP_RADIUS_PX,
                    )
                } else {
                    None
                };
                self.interaction = Interaction::Wire(wire);
                self.hover_port = None;
                self.hover_node = None;
                cx.notify();
            }
            Interaction::Pending(mut wire) => {
                wire.cursor = local;
                wire.target = snap_target(
                    &self.graph,
                    &self.viewport,
                    &wire.origin,
                    local,
                    PORT_SNAP_RADIUS_PX,
                );
                self.interaction = Interaction::Pending(wire);
                self.hover_port = None;
                self.hover_node = None;
                cx.notify();
            }
            Interaction::NodeDrag { node_id, last } => {
                if event.pressed_button != Some(MouseButton::Left) {
                    self.interaction = Interaction::Idle;
                    self.hover_node = None;
                    cx.notify();
                    return;
                }
                let zoom = self.viewport.zoom;
                let dx = (local[0] - last[0]) / zoom;
                let dy = (local[1] - last[1]) / zoom;
                if dx != 0.0 || dy != 0.0 {
                    if let Some(node) = self.graph.node_mut(&node_id) {
                        let position = node.position_mut();
                        position[0] = (position[0] + dx).clamp(-2000.0, 8000.0);
                        position[1] = (position[1] + dy).clamp(-2000.0, 8000.0);
                    }
                    if let Interaction::NodeDrag { last, .. } = &mut self.interaction {
                        *last = local;
                    }
                    self.graph_dirty = true;
                    cx.notify();
                }
            }
            Interaction::Pan { button, last } => {
                if event.pressed_button != Some(button) {
                    self.interaction = Interaction::Idle;
                    cx.notify();
                    return;
                }
                let dx = local[0] - last[0];
                let dy = local[1] - last[1];
                if dx != 0.0 || dy != 0.0 {
                    self.viewport.pan_by(dx, dy);
                    if let Interaction::Pan { last, .. } = &mut self.interaction {
                        *last = local;
                    }
                    cx.notify();
                }
            }
            Interaction::Idle => {
                let port = hit_port(&self.graph, &self.viewport, local, PORT_HIT_RADIUS_PX);
                let node = if port.is_none() {
                    hit_node(&self.graph, &self.viewport, local)
                } else {
                    None
                };
                if self.hover_port != port || self.hover_node != node {
                    self.hover_port = port;
                    self.hover_node = node;
                    cx.notify();
                }
            }
        }
    }

    fn handle_canvas_mouse_up(&mut self, event: &MouseUpEvent, cx: &mut Context<Self>) {
        if event.button != MouseButton::Left {
            if matches!(
                &self.interaction,
                Interaction::Pan { button, .. } if *button == event.button
            ) {
                self.interaction = Interaction::Idle;
                cx.notify();
            }
            return;
        }
        let local = self.canvas_local(event.position);
        match self.interaction.clone() {
            Interaction::Wire(wire) => {
                if wire.dragging {
                    self.finish_wire(wire, local, cx);
                } else if let Some(detached) = wire.detached {
                    self.restore_detached(detached);
                    self.interaction = Interaction::Idle;
                    self.hover_port = None;
                    self.hover_node = None;
                    cx.notify();
                } else {
                    let cursor = local.unwrap_or(wire.cursor);
                    self.interaction = Interaction::Pending(WireState {
                        origin: wire.origin,
                        start: cursor,
                        cursor,
                        dragging: false,
                        target: None,
                        detached: None,
                    });
                    self.hover_port = None;
                    self.hover_node = None;
                    cx.notify();
                }
            }
            Interaction::NodeDrag { .. } => {
                self.interaction = Interaction::Idle;
                self.hover_node = None;
                cx.notify();
            }
            Interaction::Pan {
                button: MouseButton::Left,
                ..
            } => {
                self.interaction = Interaction::Idle;
                cx.notify();
            }
            Interaction::Idle | Interaction::Pending(_) | Interaction::Pan { .. } => {}
        }
    }

    fn handle_canvas_mouse_up_out(&mut self, event: &MouseUpEvent, cx: &mut Context<Self>) {
        match self.interaction.clone() {
            Interaction::Wire(wire) if event.button == MouseButton::Left => {
                if wire.dragging {
                    let local = self.canvas_local(event.position);
                    self.finish_wire(wire, local, cx);
                } else {
                    if let Some(detached) = wire.detached {
                        self.restore_detached(detached);
                    }
                    self.interaction = Interaction::Idle;
                    self.hover_port = None;
                    self.hover_node = None;
                    cx.notify();
                }
            }
            Interaction::Pending(_) | Interaction::NodeDrag { .. }
                if event.button == MouseButton::Left =>
            {
                self.cancel_interaction();
                cx.notify();
            }
            Interaction::Pan { button, .. } if button == event.button => {
                self.interaction = Interaction::Idle;
                self.hover_port = None;
                self.hover_node = None;
                cx.notify();
            }
            _ => {}
        }
    }

    fn handle_canvas_mouse_exit(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.interaction, Interaction::Idle) {
            return;
        }
        if self.hover_port.is_some() || self.hover_node.is_some() {
            self.hover_port = None;
            self.hover_node = None;
            cx.notify();
        }
    }

    fn handle_canvas_scroll(&mut self, event: &ScrollEvent, cx: &mut Context<Self>) {
        let Some(local) = self.canvas_local(event.position) else {
            return;
        };
        match &event.delta {
            ScrollDelta::Lines(delta) => {
                if delta.y.abs() > f32::EPSILON {
                    let factor = (delta.y * 0.14).exp();
                    self.viewport.zoom_by_around(local, factor);
                    cx.notify();
                } else if delta.x.abs() > f32::EPSILON {
                    self.viewport.pan_by(delta.x * 18.0, 0.0);
                    cx.notify();
                }
            }
            ScrollDelta::Pixels(delta) => {
                let dx = delta.x.as_f32();
                let dy = delta.y.as_f32();
                if event.modifiers.control || event.modifiers.platform {
                    let factor = (dy * 0.0025).exp();
                    self.viewport.zoom_by_around(local, factor);
                } else {
                    self.viewport.pan_by(dx, dy);
                }
                cx.notify();
            }
        }
    }

    fn handle_canvas_pinch(&mut self, event: &PinchEvent, cx: &mut Context<Self>) {
        if !event.delta.is_finite() || event.delta.abs() < f32::EPSILON {
            return;
        }
        let Some(local) = self.canvas_local(event.position) else {
            return;
        };
        let factor = (1.0 + event.delta).max(0.1);
        self.viewport.zoom_by_around(local, factor);
        cx.notify();
    }

    fn handle_canvas_key_down(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        let key = event.keystroke.key.as_str();
        let modifiers = event.keystroke.modifiers;
        if modifiers.control || modifiers.platform {
            match key {
                "=" | "+" => self.zoom_center(1.25, cx),
                "-" => self.zoom_center(0.8, cx),
                "0" => self.reset_zoom(cx),
                _ => {}
            }
            return;
        }
        match key {
            "escape" => {
                if self.cancel_interaction() {
                    cx.notify();
                } else if self.running {
                    self.cancel_run(cx);
                }
            }
            "space" => {
                if !self.space_held {
                    self.space_held = true;
                    cx.notify();
                }
            }
            "home" => self.fit_view(cx),
            "f" => self.frame_selected(cx),
            "=" | "+" | "plus" => self.zoom_center(1.25, cx),
            "-" | "_" | "minus" => self.zoom_center(0.8, cx),
            "0" => self.reset_zoom(cx),
            "delete" | "backspace" if self.selected_node.is_some() => {
                self.delete_selected(cx);
            }
            _ => {}
        }
    }

    fn handle_canvas_key_up(&mut self, event: &KeyUpEvent, cx: &mut Context<Self>) {
        if event.keystroke.key == "space" && self.space_held {
            self.space_held = false;
            cx.notify();
        }
    }

    fn submit(&mut self, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        let prompt = self.input.trim().to_owned();
        if prompt.is_empty() {
            self.error = Some("Write a message before running.".into());
            cx.notify();
            return;
        }
        let Some(ai) = self.ai.clone() else {
            self.error = Some("configuration is not loaded".into());
            cx.notify();
            return;
        };
        if let Err(error) = self.validate_graph() {
            self.error = Some(format!("graph is not runnable: {error}"));
            cx.notify();
            return;
        }

        self.audio.stop();
        self.input.clear();
        self.messages.push(ChatLine {
            role: "user".into(),
            content: prompt.clone(),
        });
        self.messages.push(ChatLine {
            role: "assistant".into(),
            content: String::new(),
        });
        self.live.clear();
        self.error = None;
        self.running = true;
        self.status = "running graph".into();
        self.cancel = CancellationToken::new();
        let cancel = self.cancel.clone();
        let graph = self.graph.clone();
        let sender = self.ui_tx.clone();
        let (engine_tx, mut engine_rx) = tokio::sync::mpsc::unbounded_channel();
        let bridge_sender = sender.clone();
        self.runtime.spawn(async move {
            while let Some(event) = engine_rx.recv().await {
                if bridge_sender.send(UiEvent::Engine(event)).is_err() {
                    break;
                }
            }
        });
        let mut thread = self.thread.take().unwrap_or_default();
        self.runtime.spawn(async move {
            let result = {
                let ai = ai.read().await;
                ai.engine
                    .run_graph_cancellable(&mut thread, &graph, prompt, Some(engine_tx), cancel)
                    .await
            };
            match result {
                Ok(outcome) => {
                    let _ = sender.send(UiEvent::Finished(Box::new(outcome), thread));
                }
                Err(error) => {
                    let _ = sender.send(UiEvent::Failed(error.to_string(), thread));
                }
            }
        });
        cx.notify();
    }

    fn play_audio(&mut self, audio_path: &str, cx: &mut Context<Self>) {
        if audio_path.trim().is_empty() {
            return;
        }
        self.audio.stop();
        let path = Path::new(audio_path);
        let sender = self.ui_tx.clone();
        match AudioPlayback::start(path, move |error| {
            let _ = sender.send(UiEvent::AudioFailed(error));
        }) {
            Ok(playback) => {
                self.audio = playback;
            }
            Err(error) => {
                self.error = Some(format!("audio playback failed: {error}"));
                cx.notify();
            }
        }
    }

    fn cancel_run(&mut self, cx: &mut Context<Self>) {
        self.audio.stop();
        if self.running {
            self.cancel.cancel();
            self.status = "cancelling".into();
            cx.notify();
        }
    }

    fn handle_event(&mut self, event: UiEvent, cx: &mut Context<Self>) {
        match event {
            UiEvent::Engine(event) => self.handle_engine_event(event),
            UiEvent::Finished(outcome, thread) => {
                self.running = false;
                self.status = "ready".into();
                self.thread = Some(thread);
                let mut text = outcome.response.content.clone();
                let audio_path = outcome
                    .response
                    .metadata
                    .get("audio_path")
                    .and_then(|value| value.as_str())
                    .map(ToOwned::to_owned);
                if let Some(audio_path) = &audio_path {
                    text.push_str(&format!("\n\n[audio: {audio_path}]"));
                }
                if let Some(line) = self
                    .messages
                    .iter_mut()
                    .rev()
                    .find(|line| line.role == "assistant")
                {
                    line.content = text;
                }
                if let Some(audio_path) = audio_path {
                    self.play_audio(&audio_path, cx);
                }
            }
            UiEvent::Failed(error, thread) => {
                self.running = false;
                self.thread = Some(thread);
                self.status = if error.to_ascii_lowercase().contains("cancel") {
                    "cancelled".into()
                } else {
                    "failed".into()
                };
                self.error = Some(error);
                if let Some(line) = self
                    .messages
                    .iter_mut()
                    .rev()
                    .find(|line| line.role == "assistant" && line.content.is_empty())
                {
                    line.content = "(no response)".into();
                }
            }
            UiEvent::Health(list, names) => {
                self.health = list.into_iter().collect();
                for plugin in &mut self.plugins {
                    if let Some(name) = names.get(&plugin.id) {
                        plugin.name = name.clone();
                    }
                }
                if !self.running && self.status == "checking health…" {
                    self.status = "ready".into();
                }
            }
            UiEvent::AudioFailed(error) => {
                self.error = Some(format!("audio playback failed: {error}"));
            }
        }
        cx.notify();
    }

    fn handle_engine_event(&mut self, event: EngineEvent) {
        match event {
            EngineEvent::RunStarted { ensemble_id, .. } => {
                self.status = format!("running · {ensemble_id}");
            }
            EngineEvent::MemberStarted { member_id, .. } => {
                self.live.entry(member_id).or_default();
            }
            EngineEvent::MemberDelta {
                member_id, delta, ..
            } => {
                self.live
                    .entry(member_id)
                    .or_default()
                    .content
                    .push_str(&delta);
            }
            EngineEvent::MemberCompleted {
                member_id,
                response,
                ..
            } => {
                let pane = self.live.entry(member_id).or_default();
                pane.content = response.content;
            }
            EngineEvent::MemberFailed {
                member_id, error, ..
            } => {
                self.live.entry(member_id).or_default().error = Some(error);
            }
            EngineEvent::Merged { .. } | EngineEvent::RunFinished { .. } => {}
            EngineEvent::RunFailed { error, .. } => {
                self.error = Some(error);
            }
        }
    }

    fn live_preview(&self) -> String {
        let multiple = self.live.len() > 1;
        self.live
            .iter()
            .filter_map(|(id, pane)| {
                if let Some(error) = &pane.error {
                    Some(format!("[{id}] failed: {error}"))
                } else if pane.content.trim().is_empty() {
                    None
                } else if multiple {
                    Some(format!("[{id}] {}", pane.content))
                } else {
                    Some(pane.content.clone())
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    fn handle_key(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        let keystroke = &event.keystroke;
        if keystroke.modifiers.control || keystroke.modifiers.platform {
            match keystroke.key.as_str() {
                "enter" => self.submit(cx),
                "c" if self.running => self.cancel_run(cx),
                "u" => {
                    self.input.clear();
                    cx.notify();
                }
                "w" => {
                    while let Some(ch) = self.input.pop() {
                        if ch.is_whitespace() {
                            break;
                        }
                    }
                    cx.notify();
                }
                _ => {}
            }
            return;
        }
        match keystroke.key.as_str() {
            "escape" => self.cancel_run(cx),
            "enter" => self.submit(cx),
            "backspace" => {
                self.input.pop();
                cx.notify();
            }
            "delete" => {
                self.input.pop();
                cx.notify();
            }
            "space" => {
                self.input.push(' ');
                cx.notify();
            }
            "tab" => {}
            _ => {
                if let Some(text) = &keystroke.key_char {
                    if !text.is_empty() {
                        self.input.push_str(text);
                        cx.notify();
                    }
                }
            }
        }
    }

    fn save_graph_list(&self) -> Vec<GraphFile> {
        self.saved_graphs.clone()
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> Div {
        let mut rows = div().flex().flex_col().gap_1();
        if self.plugins.is_empty() {
            rows = rows.child(
                div()
                    .text_sm()
                    .text_color(rgb(MUTED))
                    .child("No plugins loaded."),
            );
        }
        for plugin in &self.plugins {
            let health = self
                .health
                .get(&plugin.id)
                .map(String::as_str)
                .unwrap_or("unknown");
            let dot = if !plugin.enabled || health.starts_with("disabled") {
                MUTED
            } else if health.starts_with("healthy") {
                OK
            } else if health.starts_with("degraded") || health == "unknown" {
                WARN
            } else {
                ERR
            };
            let plugin_id = plugin.id.clone();
            rows = rows.child(
                div()
                    .id(SharedString::from(format!("library-{}", plugin.id)))
                    .flex()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .py_2()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(SURFACE))
                    .border_1()
                    .border_color(rgb(BORDER))
                    .hover(|style| style.bg(rgb(SURFACE_ALT)).border_color(rgb(BORDER_STRONG)))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.add_plugin_node(&plugin_id, cx);
                    }))
                    .child(div().text_sm().text_color(rgb(ACCENT)).child("+"))
                    .child(div().size_2().rounded_full().bg(rgb(dot)))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w(px(0.))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(rgb(TEXT))
                                    .child(plugin.name.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .child(format!("{} · {}", plugin.id, plugin.kind)),
                            ),
                    ),
            );
        }

        let mut graph_rows = div().flex().flex_col().gap_1();
        for graph in self.save_graph_list() {
            let selected = graph.graph.id == self.graph.graph.id && self.graph_path.is_some();
            let id = graph.graph.id.clone();
            graph_rows = graph_rows.child(
                div()
                    .id(SharedString::from(format!("saved-{}", graph.graph.id)))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(if selected { ACCENT_DIM } else { PANEL }))
                    .border_1()
                    .border_color(rgb(if selected { ACCENT } else { BORDER }))
                    .on_click(cx.listener(move |this, _, _, cx| this.open_graph(&id, cx)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .child(graph.graph.name),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child(format!("{} nodes", graph.nodes.len())),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .w(px(258.))
            .h_full()
            .gap_2()
            .p_3()
            .bg(rgb(PANEL))
            .border_r_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_sm()
                            .text_color(rgb(TEXT))
                            .child("Plugin library"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child(format!("{} plugins", self.plugins.len())),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child("Click a plugin to place a node, then wire its ports."),
            )
            .child(
                div()
                    .id("plugin-library-scroll")
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .child(rows),
            )
            .child(
                div()
                    .border_t_1()
                    .border_color(rgb(BORDER))
                    .pt_2()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(div().text_xs().text_color(rgb(MUTED)).child("SAVED GRAPHS"))
                    .child(
                        div()
                            .id("saved-graph-scroll")
                            .max_h(px(150.))
                            .overflow_y_scroll()
                            .child(graph_rows),
                    ),
            )
    }

    fn render_graph_toolbar(&self, cx: &mut Context<Self>) -> Div {
        let graph_id = self.graph.graph.id.clone();
        let dirty = if self.graph_dirty { " · unsaved" } else { "" };
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .px_3()
            .py_2()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .items_center()
                    .gap_2()
                    .min_w(px(0.))
                    .overflow_hidden()
                    .child({
                        let mut title = div()
                            .flex()
                            .flex_1()
                            .items_center()
                            .gap_2()
                            .min_w(px(0.))
                            .overflow_hidden()
                            .child(
                                div()
                                    .flex_none()
                                    .whitespace_nowrap()
                                    .text_sm()
                                    .text_color(rgb(TEXT))
                                    .child(self.graph.graph.name.clone()),
                            );
                        if self.canvas_size().is_some_and(|[width, _]| width > 620.0) {
                            title = title.child(
                                div()
                                    .min_w(px(0.))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_xs()
                                    .text_color(rgb(MUTED))
                                    .child(format!("{graph_id}{dirty} · drag ports")),
                            );
                        }
                        title
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .id("zoom-out")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .hover(|style| style.border_color(rgb(BORDER_STRONG)))
                            .on_click(cx.listener(|this, _, _, cx| this.zoom_center(0.8, cx)))
                            .child("−"),
                    )
                    .child(
                        div()
                            .id("zoom-reset")
                            .min_w(px(46.))
                            .px_1()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(PANEL_ALT))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_center()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .hover(|style| style.border_color(rgb(BORDER_STRONG)))
                            .on_click(cx.listener(|this, _, _, cx| this.reset_zoom(cx)))
                            .child(format!("{}%", (self.viewport.zoom * 100.0).round() as i32)),
                    )
                    .child(
                        div()
                            .id("zoom-in")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .hover(|style| style.border_color(rgb(BORDER_STRONG)))
                            .on_click(cx.listener(|this, _, _, cx| this.zoom_center(1.25, cx)))
                            .child("+"),
                    )
                    .child(
                        div()
                            .id("zoom-fit")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .hover(|style| style.border_color(rgb(BORDER_STRONG)))
                            .on_click(cx.listener(|this, _, _, cx| this.fit_view(cx)))
                            .child("Fit"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .id("graph-new")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .hover(|style| style.border_color(rgb(BORDER_STRONG)))
                            .on_click(cx.listener(|this, _, _, cx| this.new_graph(cx)))
                            .child("New"),
                    )
                    .child(
                        div()
                            .id("graph-combine")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .hover(|style| style.border_color(rgb(BORDER_STRONG)))
                            .on_click(cx.listener(|this, _, _, cx| this.add_combine_node(cx)))
                            .child("+ Combine"),
                    )
                    .child(
                        div()
                            .id("graph-save")
                            .px_3()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(ACCENT))
                            .text_xs()
                            .text_color(rgb(0x16100a))
                            .on_click(cx.listener(|this, _, _, cx| this.save_graph(cx)))
                            .child("Save"),
                    ),
            )
    }

    fn render_node_inspector(&self, window: &Window, cx: &mut Context<Self>) -> Option<Div> {
        let id = self.selected_node.clone()?;
        let node = self.graph.node(&id)?.clone();
        let title = match &node {
            GraphNode::Input { .. } => "Input".to_owned(),
            GraphNode::Result { .. } => "Result".to_owned(),
            GraphNode::Plugin { plugin_id, .. } => {
                format!("Plugin · {}", self.plugin_name(plugin_id))
            }
            GraphNode::Combine { strategy, .. } => {
                format!("Combine · {}", merge_label(*strategy))
            }
        };
        let plugin_id_for_url = match &node {
            GraphNode::Plugin { plugin_id, .. }
                if self
                    .plugin_by_id(plugin_id)
                    .is_some_and(|plugin| plugin.manifest.backend.kind.supports_base_url()) =>
            {
                Some(plugin_id.clone())
            }
            _ => None,
        };

        let mut row = div()
            .flex()
            .flex_col()
            .gap_1()
            .px_3()
            .py_2()
            .bg(rgb(PANEL_ALT))
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(div().text_xs().text_color(rgb(MUTED)).child(title));

        if let GraphNode::Combine {
            strategy,
            synthesizer,
            judge,
            ..
        } = node
        {
            let strategies = [
                ("concat", MergeStrategy::Concat),
                ("vote", MergeStrategy::Vote),
                ("best_of", MergeStrategy::BestOf),
                ("synthesize", MergeStrategy::Synthesize),
                ("first_success", MergeStrategy::FirstSuccess),
            ];
            let mut strategy_row = div().flex().flex_wrap().items_center().gap_1();
            for (label, value) in strategies {
                let selected = strategy == value;
                let node_id = id.clone();
                strategy_row = strategy_row.child(
                    div()
                        .id(SharedString::from(format!("strategy-{label}")))
                        .px_2()
                        .py_1()
                        .rounded_md()
                        .cursor_pointer()
                        .bg(rgb(if selected { ACCENT_DIM } else { SURFACE }))
                        .border_1()
                        .border_color(rgb(if selected { ACCENT } else { BORDER }))
                        .text_xs()
                        .text_color(rgb(if selected { TEXT } else { MUTED }))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if let Some(GraphNode::Combine { strategy, .. }) =
                                this.graph.node_mut(&node_id)
                            {
                                *strategy = value;
                                this.graph_dirty = true;
                                this.error = None;
                                cx.notify();
                            }
                        }))
                        .child(label),
                );
            }
            row = row.child(strategy_row);
            if matches!(strategy, MergeStrategy::Synthesize | MergeStrategy::BestOf) {
                let is_synth = strategy == MergeStrategy::Synthesize;
                let current = if is_synth {
                    synthesizer.clone()
                } else {
                    judge.clone()
                };
                let label = if is_synth { "Synthesizer" } else { "Judge" };
                let mut picker = div().flex().flex_wrap().items_center().gap_1();
                picker = picker.child(div().text_xs().text_color(rgb(MUTED)).child(label));
                for plugin in &self.plugins {
                    let selected = current.as_deref() == Some(plugin.id.as_str());
                    let node_id = id.clone();
                    let plugin_id = plugin.id.clone();
                    picker = picker.child(
                        div()
                            .id(SharedString::from(format!("helper-{label}-{}", plugin.id)))
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(if selected { ACCENT_DIM } else { SURFACE }))
                            .border_1()
                            .border_color(rgb(if selected { ACCENT } else { BORDER }))
                            .text_xs()
                            .text_color(rgb(if selected { TEXT } else { MUTED }))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                if let Some(GraphNode::Combine {
                                    strategy,
                                    synthesizer,
                                    judge,
                                    ..
                                }) = this.graph.node_mut(&node_id)
                                {
                                    if matches!(strategy, MergeStrategy::Synthesize) {
                                        *synthesizer = Some(plugin_id.clone());
                                    } else {
                                        *judge = Some(plugin_id.clone());
                                    }
                                    this.graph_dirty = true;
                                    this.error = None;
                                    cx.notify();
                                }
                            }))
                            .child(plugin.name.clone()),
                    );
                }
                row = row.child(picker);
            }
        } else {
            row = row.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(node_hint(&node)),
            );
        }
        if let Some(plugin_id) = plugin_id_for_url {
            row = row.child(self.render_url_editor(&plugin_id, window, cx));
        }
        Some(row)
    }

    fn render_url_editor(&self, plugin_id: &str, window: &Window, cx: &mut Context<Self>) -> Div {
        let text = self.url_edit_text(plugin_id);
        let focused = self.url_focus.is_focused(window);
        let mouse_plugin = plugin_id.to_owned();
        let key_plugin = plugin_id.to_owned();
        let save_plugin = plugin_id.to_owned();
        let placeholder = text.is_empty();
        div()
            .flex()
            .flex_col()
            .gap_1()
            .pt_1()
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child("Model URL (http:// or https://)"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .id("model-url-input")
                            .flex()
                            .flex_1()
                            .min_w(px(0.))
                            .items_center()
                            .gap_1()
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(if focused { ACCENT } else { BORDER }))
                            .track_focus(&self.url_focus)
                            .focusable()
                            .cursor(CursorStyle::IBeam)
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.sync_url_editor(&mouse_plugin);
                                    window.focus(&this.url_focus, cx);
                                    cx.stop_propagation();
                                    cx.notify();
                                }),
                            )
                            .on_key_down(cx.listener(move |this, event: &KeyDownEvent, _, cx| {
                                this.handle_url_key(&key_plugin, event, cx);
                            }))
                            .child(
                                div()
                                    .min_w(px(0.))
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_xs()
                                    .text_color(rgb(if placeholder { 0x6f6f6f } else { TEXT }))
                                    .child(if placeholder {
                                        "http://localhost:8081".to_owned()
                                    } else {
                                        text
                                    }),
                            )
                            .child(div().w(px(2.)).h(px(14.)).bg(rgb(if focused {
                                ACCENT
                            } else {
                                0x000000
                            }))),
                    )
                    .child(
                        div()
                            .id("model-url-save")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(ACCENT))
                            .text_xs()
                            .text_color(rgb(0x16100a))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.save_plugin_url(&save_plugin, cx);
                            }))
                            .child("Save URL"),
                    ),
            )
            .child(
                div().text_xs().text_color(rgb(MUTED)).child(
                    "Pressing Save URL persists [backend].base_url and reloads model health.",
                ),
            )
    }

    fn render_node(&self, node: GraphNode) -> Div {
        let id = node.id().to_owned();
        let pos = node.position();
        let zoom = self.viewport.zoom;
        let screen = self.viewport.world_to_screen(pos);
        let width = NODE_W * zoom;
        let height = node_height(&node) * zoom;
        let font = (11.0 * zoom).clamp(6.0, 24.0);
        let selected = self.selected_node.as_deref() == Some(id.as_str());
        let hovered = self.hover_node.as_deref() == Some(id.as_str());
        let wire = self.interaction.wire();
        let droppable = wire.is_some_and(|wire| {
            ports_for_node(&node)
                .iter()
                .any(|port| wire.origin.compatible_with(port))
        });
        let header_color = match &node {
            GraphNode::Input { .. } => 0x2c2218,
            GraphNode::Plugin { .. } => 0x1e2a20,
            GraphNode::Combine { .. } => 0x2d2222,
            GraphNode::Result { .. } => 0x252525,
        };
        let title = match &node {
            GraphNode::Input { .. } => "INPUT".to_owned(),
            GraphNode::Result { .. } => "RESULT".to_owned(),
            GraphNode::Plugin { plugin_id, .. } => self.plugin_name(plugin_id),
            GraphNode::Combine { strategy, .. } => {
                format!("COMBINE · {}", merge_label(*strategy))
            }
        };
        let border_color = if selected {
            ACCENT
        } else if droppable {
            WIRE_ACTIVE
        } else if hovered {
            BORDER_STRONG
        } else {
            BORDER
        };

        let mut header = div()
            .h(px(NODE_HEADER * zoom))
            .flex()
            .items_center()
            .justify_between()
            .gap_1()
            .px(px((8.0 * zoom).max(3.0)))
            .bg(rgb(header_color))
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .min_w(px(0.))
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .text_size(px(font))
                    .text_color(rgb(TEXT))
                    .child(title),
            );
        if zoom >= 0.55 {
            header = header.child(
                div()
                    .flex_none()
                    .whitespace_nowrap()
                    .text_size(px(font))
                    .text_color(rgb(MUTED))
                    .child(node_kind_label(&node)),
            );
        }

        let mut card = div()
            .absolute()
            .left(px(0.))
            .top(px(0.))
            .w(px(width))
            .h(px(height))
            .flex()
            .flex_col()
            .rounded_md()
            .bg(rgb(SURFACE))
            .border_1()
            .border_color(rgb(border_color))
            .overflow_hidden()
            .child(header);

        match &node {
            GraphNode::Plugin { .. } => {
                card = card
                    .child(node_port_label("prompt", 0, zoom, font, false))
                    .child(node_port_label("context", 1, zoom, font, false))
                    .child(node_port_label("response", 2, zoom, font, true));
            }
            GraphNode::Combine { .. } => {
                card = card
                    .child(node_port_label("in", 0, zoom, font, false))
                    .child(node_port_label("out", 0, zoom, font, true));
            }
            GraphNode::Input { .. } => {
                card = card.child(node_port_label("message", 0, zoom, font, true));
            }
            GraphNode::Result { .. } => {
                card = card.child(node_port_label("response", 0, zoom, font, false));
            }
        }

        let mut wrapper = div()
            .absolute()
            .left(px(screen[0]))
            .top(px(screen[1]))
            .w(px(width))
            .h(px(height))
            .child(card);

        for port in ports_for_node(&node) {
            let Some(world) = port_world_pos(&node, &port) else {
                continue;
            };
            let rel_x = (world[0] - pos[0]) * zoom;
            let rel_y = (world[1] - pos[1]) * zoom;
            let hovered = self.hover_port.as_ref() == Some(&port);
            let snap = wire
                .and_then(|wire| wire.target.as_ref())
                .is_some_and(|target| target == &port);
            let origin = wire.is_some_and(|wire| wire.origin == port);
            let compatible = wire.is_some_and(|wire| wire.origin.compatible_with(&port));
            let base_radius = port_radius_px(zoom);
            let radius = if snap || origin || hovered {
                base_radius + 1.5
            } else {
                base_radius
            };
            let fill = if snap || origin || hovered {
                ACCENT
            } else if compatible {
                ACCENT_DIM
            } else {
                SURFACE_ALT
            };
            let ring = if snap || origin || hovered || compatible {
                ACCENT
            } else {
                WIRE
            };
            wrapper = wrapper.child(
                div()
                    .absolute()
                    .left(px(rel_x - radius))
                    .top(px(rel_y - radius))
                    .w(px(radius * 2.0))
                    .h(px(radius * 2.0))
                    .rounded_full()
                    .bg(rgb(fill))
                    .border_1()
                    .border_color(rgb(ring)),
            );
        }

        wrapper
    }

    fn render_graph(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let graph = self.graph.clone();
        let bounds_cell = self.canvas_bounds.clone();
        let paint_graph = graph.clone();
        let paint_viewport = self.viewport;
        let paint_selected = self.selected_node.clone();
        let paint_wire_state = self.interaction.wire().cloned();
        let wires = canvas(
            move |bounds, _window, _cx| {
                bounds_cell.set(bounds);
            },
            move |bounds: Bounds<Pixels>, _, window, _cx| {
                paint_grid(window, bounds, &paint_viewport);
                for edge in &paint_graph.edges {
                    let (Some(from_node), Some(to_node)) =
                        (paint_graph.node(&edge.from), paint_graph.node(&edge.to))
                    else {
                        continue;
                    };
                    let from_port = PortRef::new(
                        edge.from.clone(),
                        PortDirection::Output,
                        edge.from_port.clone(),
                    );
                    let to_port =
                        PortRef::new(edge.to.clone(), PortDirection::Input, edge.to_port.clone());
                    let (Some(start), Some(end)) = (
                        port_world_pos(from_node, &from_port),
                        port_world_pos(to_node, &to_port),
                    ) else {
                        continue;
                    };
                    let selected_edge = paint_selected
                        .as_deref()
                        .is_some_and(|id| edge.from == id || edge.to == id);
                    let color = if selected_edge {
                        WIRE_ACTIVE
                    } else if edge.to_port == CONTEXT_PORT {
                        0x9a8b76
                    } else {
                        WIRE
                    };
                    let thickness =
                        if selected_edge { 2.6 } else { 1.9 } * paint_viewport.zoom.max(0.5);
                    paint_wire(
                        window,
                        bounds,
                        &paint_viewport,
                        start,
                        end,
                        color,
                        thickness.clamp(1.2, 4.5),
                    );
                }
                if let Some(wire) = &paint_wire_state {
                    if let Some(origin_node) = paint_graph.node(&wire.origin.node_id) {
                        if let Some(origin_world) = port_world_pos(origin_node, &wire.origin) {
                            let end_world = wire
                                .target
                                .as_ref()
                                .and_then(|target| {
                                    paint_graph
                                        .node(&target.node_id)
                                        .and_then(|node| port_world_pos(node, target))
                                })
                                .unwrap_or_else(|| paint_viewport.screen_to_world(wire.cursor));
                            let thickness = (2.4 * paint_viewport.zoom).clamp(1.5, 4.5);
                            paint_wire(
                                window,
                                bounds,
                                &paint_viewport,
                                origin_world,
                                end_world,
                                WIRE_ACTIVE,
                                thickness,
                            );
                        }
                    }
                }
            },
        )
        .absolute()
        .size_full();

        let mut nodes = div().absolute().size_full();
        for node in &graph.nodes {
            nodes = nodes.child(self.render_node(node.clone()));
        }

        let cursor = if matches!(self.interaction, Interaction::Pan { .. }) {
            CursorStyle::ClosedHand
        } else if self.space_held {
            CursorStyle::OpenHand
        } else if self.interaction.is_connecting() {
            CursorStyle::Crosshair
        } else if self.hover_port.is_some() {
            CursorStyle::PointingHand
        } else if self.hover_node.is_some() {
            CursorStyle::OpenHand
        } else {
            CursorStyle::Arrow
        };

        let canvas_area = div()
            .id("graph-canvas")
            .track_focus(&self.canvas_focus)
            .relative()
            .flex_1()
            .min_h(px(0.))
            .overflow_hidden()
            .bg(rgb(CANVAS))
            .cursor(cursor)
            .on_any_mouse_down(cx.listener(|this, event: &MouseDownEvent, window, cx| {
                this.handle_canvas_mouse_down(event, window, cx);
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                this.handle_canvas_mouse_move(event, cx);
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_canvas_mouse_up(event, cx);
                }),
            )
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_canvas_mouse_up(event, cx);
                }),
            )
            .on_mouse_up(
                MouseButton::Right,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_canvas_mouse_up(event, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_canvas_mouse_up_out(event, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Middle,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_canvas_mouse_up_out(event, cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Right,
                cx.listener(|this, event: &MouseUpEvent, _, cx| {
                    this.handle_canvas_mouse_up_out(event, cx);
                }),
            )
            .on_mouse_exit(cx.listener(|this, _: &MouseExitEvent, _, cx| {
                this.handle_canvas_mouse_exit(cx);
            }))
            .on_scroll(cx.listener(|this, event: &ScrollEvent, _, cx| {
                this.handle_canvas_scroll(event, cx);
            }))
            .on_pinch(cx.listener(|this, event: &PinchEvent, _, cx| {
                this.handle_canvas_pinch(event, cx);
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                this.handle_canvas_key_down(event, cx);
            }))
            .on_key_up(cx.listener(|this, event: &KeyUpEvent, _, cx| {
                this.handle_canvas_key_up(event, cx);
            }))
            .child(wires)
            .child(nodes);

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .min_h(px(0.))
            .child(self.render_graph_toolbar(cx))
            .child(canvas_area)
            .children(self.render_node_inspector(window, cx))
    }

    fn render_composer(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let focused = self.input_focus.is_focused(window);
        let placeholder = self.input.is_empty();
        let input_box = div()
            .id("message-input")
            .flex()
            .items_center()
            .gap_1()
            .min_h(px(34.))
            .px_2()
            .py_1()
            .rounded_md()
            .border_1()
            .border_color(rgb(if focused { ACCENT } else { BORDER }))
            .bg(rgb(SURFACE))
            .track_focus(&self.input_focus)
            .focusable()
            .cursor(CursorStyle::IBeam)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| {
                    window.focus(&this.input_focus, cx);
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .on_click(cx.listener(|this, _, window, cx| {
                window.focus(&this.input_focus, cx);
                cx.notify();
            }))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                this.handle_key(event, cx);
            }))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(if placeholder { 0x6f6f6f } else { TEXT }))
                    .child(if placeholder {
                        "Message LightAI…".to_owned()
                    } else {
                        self.input.clone()
                    }),
            )
            .child(
                div()
                    .w(px(2.))
                    .h(px(18.))
                    .bg(rgb(if focused { ACCENT } else { 0x000000 }))
                    .child(""),
            );

        let controls = div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child("click to type · Enter runs the graph · Esc cancels"),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .id("run")
                            .px_3()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(if self.running { ACCENT_DIM } else { ACCENT }))
                            .text_xs()
                            .text_color(rgb(0x16100a))
                            .on_click(cx.listener(|this, _, _, cx| this.submit(cx)))
                            .child("Run"),
                    )
                    .child(
                        div()
                            .id("cancel")
                            .px_3()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(if self.running { ERROR_BG } else { SURFACE }))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(if self.running { TEXT } else { MUTED }))
                            .on_click(cx.listener(|this, _, _, cx| this.cancel_run(cx)))
                            .child("Cancel"),
                    )
                    .child(
                        div()
                            .id("reload")
                            .px_2()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(SURFACE))
                            .border_1()
                            .border_color(rgb(BORDER))
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .on_click(cx.listener(|this, _, _, cx| this.load_config(cx)))
                            .child("Reload"),
                    ),
            );

        div()
            .flex()
            .flex_col()
            .gap_2()
            .p_2()
            .border_t_1()
            .border_color(rgb(BORDER))
            .bg(rgb(PANEL))
            .child(input_box)
            .child(controls)
    }

    fn render_output_dock(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let live_preview = if self.running {
            self.live_preview()
        } else {
            String::new()
        };
        let mut conversation = div().flex().flex_col().gap_2();
        if self.messages.is_empty() {
            conversation = conversation.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child("Wire Input → plugin → Result, then write a message below."),
            );
        }
        for line in &self.messages {
            let (name, color) = if line.role == "user" {
                ("you", ACCENT)
            } else {
                ("lightai", OK)
            };
            let content = if line.role == "assistant"
                && line.content.is_empty()
                && !live_preview.is_empty()
            {
                live_preview.clone()
            } else if line.content.is_empty() {
                "…".to_owned()
            } else {
                line.content.clone()
            };
            conversation = conversation.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(SURFACE))
                    .child(div().text_xs().text_color(rgb(color)).child(name))
                    .child(div().text_sm().text_color(rgb(TEXT)).child(content)),
            );
        }

        div()
            .flex()
            .flex_col()
            .h(px(245.))
            .flex_none()
            .border_t_1()
            .border_color(rgb(BORDER))
            .bg(rgb(PANEL_ALT))
            .child(
                div()
                    .flex()
                    .items_center()
                    .px_3()
                    .py_1()
                    .border_b_1()
                    .border_color(rgb(BORDER))
                    .child(div().text_xs().text_color(rgb(MUTED)).child("OUTPUT")),
            )
            .child(
                div()
                    .id("conversation-scroll")
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .p_2()
                    .child(conversation),
            )
            .children(self.error.as_ref().map(|error| {
                div()
                    .px_3()
                    .py_1()
                    .bg(rgb(ERROR_BG))
                    .text_xs()
                    .text_color(rgb(ERR))
                    .child(error.clone())
            }))
            .child(self.render_composer(window, cx))
    }

    fn render_status_bar(&self) -> Div {
        let status_color = match self.status.as_str() {
            "running" | "cancelling" => WARN,
            "failed" | "configuration error" => ERR,
            _ => MUTED,
        };
        div()
            .flex()
            .items_center()
            .justify_between()
            .px_3()
            .py_1()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(ACCENT))
                    .child(format!("lightai {}", env!("CARGO_PKG_VERSION"))),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                        "{} plugins · {} edges",
                        self.plugins.len(),
                        self.graph.edges.len()
                    )))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(status_color))
                            .child(self.status.clone()),
                    ),
            )
    }
}

fn row_center_y(row: usize, zoom: f32) -> f32 {
    (NODE_HEADER + NODE_BODY_TOP + (row as f32 + 0.5) * NODE_ROW_H) * zoom
}

fn node_port_label(text: &'static str, row: usize, zoom: f32, font: f32, align_right: bool) -> Div {
    let line_height = font * 1.25;
    let label = div()
        .absolute()
        .top(px(row_center_y(row, zoom) - line_height * 0.5))
        .h(px(line_height))
        .flex()
        .items_center()
        .text_size(px(font))
        .text_color(rgb(MUTED))
        .whitespace_nowrap()
        .child(text);
    let inset = (12.0 * zoom).max(5.0);
    if align_right {
        label.right(px(inset))
    } else {
        label.left(px(inset))
    }
}

fn paint_grid(window: &mut Window, bounds: Bounds<Pixels>, viewport: &Viewport) {
    let width = bounds.size.width.as_f32();
    let height = bounds.size.height.as_f32();
    if width <= 0.0 || height <= 0.0 {
        return;
    }
    let zoom = viewport.zoom.max(0.01);
    let mut step_world = 28.0;
    while step_world * zoom < 12.0 {
        step_world *= 2.0;
    }
    while step_world * zoom > 80.0 {
        step_world *= 0.5;
    }
    let step = step_world * zoom;
    let mut minor = PathBuilder::stroke(px(1.0));
    let mut major = PathBuilder::stroke(px(1.0));

    let first_kx = ((-viewport.pan_x) / step).ceil() as i64;
    let last_kx = ((width - viewport.pan_x) / step).floor() as i64 + 1;
    for k in first_kx..=last_kx {
        let x = viewport.pan_x + k as f32 * step;
        if x < 0.0 || x > width {
            continue;
        }
        let abs_x = bounds.left() + px(x);
        if k.rem_euclid(5) == 0 {
            major.move_to(point(abs_x, bounds.top()));
            major.line_to(point(abs_x, bounds.bottom()));
        } else {
            minor.move_to(point(abs_x, bounds.top()));
            minor.line_to(point(abs_x, bounds.bottom()));
        }
    }

    let first_ky = ((-viewport.pan_y) / step).ceil() as i64;
    let last_ky = ((height - viewport.pan_y) / step).floor() as i64 + 1;
    for k in first_ky..=last_ky {
        let y = viewport.pan_y + k as f32 * step;
        if y < 0.0 || y > height {
            continue;
        }
        let abs_y = bounds.top() + px(y);
        if k.rem_euclid(5) == 0 {
            major.move_to(point(bounds.left(), abs_y));
            major.line_to(point(bounds.right(), abs_y));
        } else {
            minor.move_to(point(bounds.left(), abs_y));
            minor.line_to(point(bounds.right(), abs_y));
        }
    }

    if let Ok(path) = minor.build() {
        window.paint_path(path, rgb(GRID));
    }
    if let Ok(path) = major.build() {
        window.paint_path(path, rgb(GRID_MAJOR));
    }
}

fn paint_wire(
    window: &mut Window,
    bounds: Bounds<Pixels>,
    viewport: &Viewport,
    start_world: [f32; 2],
    end_world: [f32; 2],
    color: u32,
    thickness_px: f32,
) {
    let start_local = viewport.world_to_screen(start_world);
    let end_local = viewport.world_to_screen(end_world);
    let start = point(
        bounds.left() + px(start_local[0]),
        bounds.top() + px(start_local[1]),
    );
    let end = point(
        bounds.left() + px(end_local[0]),
        bounds.top() + px(end_local[1]),
    );
    let control = ((end.x - start.x).as_f32().abs() * 0.5).max(36.0);
    let mut builder = PathBuilder::stroke(px(thickness_px));
    builder.move_to(start);
    builder.cubic_bezier_to(
        end,
        point(start.x + px(control), start.y),
        point(end.x - px(control), end.y),
    );
    if let Ok(path) = builder.build() {
        window.paint_path(path, rgb(color));
    }
}

fn node_kind_label(node: &GraphNode) -> &'static str {
    match node {
        GraphNode::Input { .. } => "source",
        GraphNode::Plugin { .. } => "plugin",
        GraphNode::Combine { .. } => "merge",
        GraphNode::Result { .. } => "sink",
    }
}

fn node_hint(node: &GraphNode) -> String {
    match node {
        GraphNode::Input { .. } => {
            "Outputs the composer message. Drag its output port to a prompt or text input.".into()
        }
        GraphNode::Result { .. } => {
            "Collects response edges. Multiple inputs are shown as a combined result.".into()
        }
        GraphNode::Plugin { .. } => {
            "prompt is the request; context accepts optional prior responses.".into()
        }
        GraphNode::Combine { .. } => "Merge multiple responses using the selected policy.".into(),
    }
}

fn merge_label(strategy: MergeStrategy) -> &'static str {
    match strategy {
        MergeStrategy::Concat => "concat",
        MergeStrategy::Synthesize => "synthesize",
        MergeStrategy::Vote => "vote",
        MergeStrategy::BestOf => "best_of",
        MergeStrategy::FirstSuccess => "first_success",
        MergeStrategy::None => "none",
    }
}

impl Focusable for LightAiApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.input_focus.clone()
    }
}

impl Render for LightAiApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.pending_fit {
            if let Some(size) = self.canvas_size() {
                if let Some(rect) = graph_world_bounds(&self.graph) {
                    self.viewport = fit_view_rect(rect, size, FRAME_MARGIN);
                }
                if self.fit_canvas_size == Some(size) {
                    self.pending_fit = false;
                } else {
                    self.fit_canvas_size = Some(size);
                    cx.on_next_frame(window, |_, _, cx| cx.notify());
                }
            } else {
                cx.on_next_frame(window, |_, _, cx| cx.notify());
            }
        }
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_hidden()
                    .child(self.render_sidebar(cx))
                    .child(self.render_graph(window, cx)),
            )
            .child(self.render_output_dock(window, cx))
            .child(self.render_status_bar())
    }
}

fn parse_config_arg() -> Result<Option<PathBuf>, String> {
    let mut args = std::env::args().skip(1);
    let mut config = PathBuf::from("lightai.toml");
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            return Ok(None);
        } else if arg == "--config" || arg == "-c" {
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {arg}"))?;
            config = PathBuf::from(value);
        } else if let Some(value) = arg.strip_prefix("--config=") {
            if value.is_empty() {
                return Err("missing value for --config=".to_owned());
            }
            config = PathBuf::from(value);
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }
    Ok(Some(config))
}

fn main() {
    let config = match parse_config_arg() {
        Ok(Some(config)) => config,
        Ok(None) => {
            println!("Usage: lightai-gui [--config <path>]");
            return;
        }
        Err(error) => {
            eprintln!("error: {error}");
            eprintln!("Usage: lightai-gui [--config <path>]");
            std::process::exit(2);
        }
    };
    application().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1280.), px(840.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            move |_window, cx| cx.new(|cx| LightAiApp::new(cx, config.clone())),
        )
        .detach_and_log_err(cx);
        cx.activate(true);
    });
}
