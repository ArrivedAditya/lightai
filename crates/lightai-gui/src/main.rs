//! GPUI desktop shell. All GPUI API usage is confined to this crate.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use gpui::{
    div, prelude::*, px, rgb, size, App, Bounds, Context, Div, FocusHandle, Focusable,
    KeyDownEvent, Render, SharedString, Task, Window, WindowBounds, WindowOptions,
};
use gpui_platform::application;
use lightai_core::{CombineMode, MergeStrategy, Stage, Thread, TraceEvent};
use lightai_engine::{EngineEvent, RunOutcome, RunOverrides};
use lightai_runtime::LightAi;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

const BG: u32 = 0x0b1120;
const PANEL: u32 = 0x111827;
const PANEL_ALT: u32 = 0x0f172a;
const BORDER: u32 = 0x1f2937;
const TEXT: u32 = 0xe5e7eb;
const MUTED: u32 = 0x94a3b8;
const ACCENT: u32 = 0x38bdf8;
const ACCENT_DIM: u32 = 0x0e7490;
const OK: u32 = 0x22c55e;
const WARN: u32 = 0xf59e0b;
const ERR: u32 = 0xef4444;

#[derive(Debug, Clone)]
struct PluginInfo {
    id: String,
    name: String,
    stages: Vec<Stage>,
    enabled: bool,
    kind: String,
}

#[derive(Debug, Clone)]
struct EnsembleInfo {
    id: String,
    name: String,
    mode: CombineMode,
    merge: MergeStrategy,
    members: Vec<String>,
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
    done: bool,
}

enum UiEvent {
    Engine(EngineEvent),
    Finished(Box<RunOutcome>, Thread),
    Failed(String),
    Health(Vec<(String, String)>),
}

struct LightAiApp {
    config_path: PathBuf,
    runtime: tokio::runtime::Runtime,
    ai: Option<Arc<RwLock<LightAi>>>,
    plugins: Vec<PluginInfo>,
    ensembles: Vec<EnsembleInfo>,
    selected_ensemble: Option<String>,
    mode_override: Option<CombineMode>,
    merge_override: Option<MergeStrategy>,
    health: BTreeMap<String, String>,
    messages: Vec<ChatLine>,
    thread: Option<Thread>,
    traces: Vec<TraceEvent>,
    live: BTreeMap<String, LivePane>,
    final_output: Option<String>,
    input: String,
    input_focus: FocusHandle,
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
            ensembles: Vec::new(),
            selected_ensemble: None,
            mode_override: None,
            merge_override: None,
            health: BTreeMap::new(),
            messages: Vec::new(),
            thread: None,
            traces: Vec::new(),
            live: BTreeMap::new(),
            final_output: None,
            input: String::new(),
            input_focus: cx.focus_handle(),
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
        match LightAi::from_config(&self.config_path) {
            Ok(ai) => {
                self.plugins = ai
                    .plugins()
                    .into_iter()
                    .map(|manifest| PluginInfo {
                        id: manifest.plugin.id,
                        name: manifest.plugin.name,
                        stages: manifest.plugin.stages,
                        enabled: manifest.plugin.enabled,
                        kind: manifest.backend.kind.as_str().to_owned(),
                    })
                    .collect();
                self.ensembles = ai
                    .ensembles()
                    .iter()
                    .map(|ensemble| EnsembleInfo {
                        id: ensemble.ensemble.id.clone(),
                        name: ensemble.ensemble.name.clone(),
                        mode: ensemble.ensemble.mode,
                        merge: ensemble.effective_merge(),
                        members: ensemble.enabled_member_ids(),
                    })
                    .collect();
                self.selected_ensemble = ai
                    .project
                    .default_process_ensemble
                    .clone()
                    .or_else(|| self.ensembles.first().map(|ensemble| ensemble.id.clone()));
                self.health.clear();
                let ai = Arc::new(RwLock::new(ai));
                self.ai = Some(ai.clone());
                self.status = "ready".into();
                self.error = None;
                self.spawn_health_check(ai);
            }
            Err(error) => {
                self.ai = None;
                self.plugins.clear();
                self.ensembles.clear();
                self.status = "configuration error".into();
                self.error = Some(error.to_string());
            }
        }
        cx.notify();
    }

    fn spawn_health_check(&self, ai: Arc<RwLock<LightAi>>) {
        let sender = self.ui_tx.clone();
        self.runtime.spawn(async move {
            let ai = ai.read().await;
            let health = ai.health().await;
            let list = health
                .into_iter()
                .map(|(id, status)| (id, status.to_string()))
                .collect();
            let _ = sender.send(UiEvent::Health(list));
        });
    }

    fn submit(&mut self, cx: &mut Context<Self>) {
        if self.running {
            return;
        }
        let prompt = self.input.trim().to_owned();
        if prompt.is_empty() {
            return;
        }
        let Some(ai) = self.ai.clone() else {
            self.error = Some("configuration is not loaded".into());
            cx.notify();
            return;
        };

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
        self.final_output = None;
        self.error = None;
        self.running = true;
        self.status = "running".into();
        self.cancel = CancellationToken::new();
        let cancel = self.cancel.clone();

        let overrides = RunOverrides {
            ensemble: self.selected_ensemble.clone(),
            mode: self.mode_override,
            merge: self.merge_override,
            member_ids: None,
        };
        let thread = self.thread.take();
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

        self.runtime.spawn(async move {
            let result = {
                let ai = ai.read().await;
                ai.chat_with_events(prompt, thread, overrides, Some(engine_tx), cancel)
                    .await
            };
            match result {
                Ok((outcome, thread)) => {
                    let _ = sender.send(UiEvent::Finished(Box::new(outcome), thread));
                }
                Err(error) => {
                    let _ = sender.send(UiEvent::Failed(error.to_string()));
                }
            }
        });
        cx.notify();
    }

    fn cancel_run(&mut self, cx: &mut Context<Self>) {
        if self.running {
            self.cancel.cancel();
            self.status = "cancelling".into();
            cx.notify();
        }
    }

    fn toggle_plugin(&mut self, id: String, cx: &mut Context<Self>) {
        let enabled = self
            .plugins
            .iter()
            .position(|plugin| plugin.id == id)
            .map(|index| {
                let enabled = !self.plugins[index].enabled;
                self.plugins[index].enabled = enabled;
                enabled
            });
        let Some(enabled) = enabled else {
            return;
        };
        let Some(ai) = self.ai.clone() else {
            return;
        };
        self.runtime.spawn(async move {
            let mut ai = ai.write().await;
            let _ = ai.set_plugin_enabled(&id, enabled);
        });
        cx.notify();
    }

    fn handle_event(&mut self, event: UiEvent, cx: &mut Context<Self>) {
        match event {
            UiEvent::Engine(event) => self.handle_engine_event(event),
            UiEvent::Finished(outcome, thread) => {
                self.running = false;
                self.status = "ready".into();
                self.final_output = Some(outcome.response.content.clone());
                self.traces = thread.traces.clone();
                self.thread = Some(thread);
                if let Some(line) = self
                    .messages
                    .iter_mut()
                    .rev()
                    .find(|line| line.role == "assistant")
                {
                    line.content = outcome.response.content;
                }
            }
            UiEvent::Failed(error) => {
                self.running = false;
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
            UiEvent::Health(list) => {
                self.health = list.into_iter().collect();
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
                pane.done = true;
            }
            EngineEvent::MemberFailed {
                member_id, error, ..
            } => {
                let pane = self.live.entry(member_id).or_default();
                pane.error = Some(error);
                pane.done = true;
            }
            EngineEvent::Merged { output, .. } => {
                self.final_output = Some(output.content);
            }
            EngineEvent::RunFinished { response, .. } => {
                self.final_output = Some(response.content);
            }
            EngineEvent::RunFailed { error, .. } => {
                self.error = Some(error);
            }
        }
    }

    fn selected_ensemble(&self) -> Option<&EnsembleInfo> {
        self.selected_ensemble
            .as_ref()
            .and_then(|id| self.ensembles.iter().find(|ensemble| &ensemble.id == id))
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> Div {
        let mut stages: BTreeMap<&'static str, Vec<&PluginInfo>> = BTreeMap::new();
        for plugin in &self.plugins {
            for stage in &plugin.stages {
                stages.entry(stage.as_str()).or_default().push(plugin);
            }
        }
        stages.entry("sense").or_default();
        stages.entry("reflex").or_default();
        stages.entry("process").or_default();
        stages.entry("move").or_default();

        let mut list = div().flex().flex_col().gap_3();
        for (stage, plugins) in stages {
            let mut section = div().flex().flex_col().gap_1().child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child(stage.to_ascii_uppercase()),
            );
            if plugins.is_empty() {
                section = section.child(div().text_sm().text_color(rgb(MUTED)).child("(none)"));
            }
            for plugin in plugins {
                let id = plugin.id.clone();
                let health = self
                    .health
                    .get(&plugin.id)
                    .cloned()
                    .unwrap_or_else(|| "unknown".into());
                let healthy = health.starts_with("healthy")
                    || health.starts_with("degraded")
                    || health == "unknown";
                let dot = if plugin.enabled {
                    if healthy {
                        OK
                    } else {
                        ERR
                    }
                } else {
                    MUTED
                };
                section = section.child(
                    div()
                        .id(SharedString::from(format!(
                            "plugin-{}-{}",
                            plugin.id, stage
                        )))
                        .flex()
                        .items_center()
                        .gap_2()
                        .px_2()
                        .py_1()
                        .rounded_md()
                        .cursor_pointer()
                        .hover(|style| style.bg(rgb(PANEL_ALT)))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.toggle_plugin(id.clone(), cx);
                        }))
                        .child(div().size_2().rounded_full().bg(rgb(dot)))
                        .child(
                            div()
                                .flex_1()
                                .text_sm()
                                .text_color(rgb(if plugin.enabled { TEXT } else { MUTED }))
                                .child(plugin.name.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(MUTED))
                                .child(plugin.kind.clone()),
                        ),
                );
            }
            list = list.child(section);
        }

        div()
            .flex()
            .flex_col()
            .w(px(280.))
            .h_full()
            .gap_3()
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
                            .child(format!("{} modules", self.plugins.len())),
                    ),
            )
            .child(
                div()
                    .id("plugin-list-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(list),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .pt_2()
                    .border_t_1()
                    .border_color(rgb(BORDER))
                    .child(div().text_xs().text_color(rgb(MUTED)).child("capsule"))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(TEXT))
                            .child(self.config_path.display().to_string()),
                    ),
            )
    }

    fn render_ensemble_rack(&self, cx: &mut Context<Self>) -> Div {
        let mut rack = div()
            .flex()
            .flex_col()
            .w(px(330.))
            .h_full()
            .gap_3()
            .p_3()
            .bg(rgb(PANEL))
            .border_l_1()
            .border_color(rgb(BORDER));

        rack = rack.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(div().text_sm().text_color(rgb(TEXT)).child("Ensemble rack"))
                .child(
                    div().text_xs().text_color(rgb(MUTED)).child(
                        self.selected_ensemble
                            .clone()
                            .unwrap_or_else(|| "none".into()),
                    ),
                ),
        );

        let mut chips = div().flex().flex_wrap().gap_1();
        for ensemble in &self.ensembles {
            let id = ensemble.id.clone();
            let selected = self.selected_ensemble.as_deref() == Some(ensemble.id.as_str());
            chips = chips.child(
                div()
                    .id(SharedString::from(format!("ensemble-{}", ensemble.id)))
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(if selected { ACCENT_DIM } else { PANEL_ALT }))
                    .text_color(rgb(if selected { TEXT } else { MUTED }))
                    .text_xs()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.selected_ensemble = Some(id.clone());
                        cx.notify();
                    }))
                    .child(ensemble.name.clone()),
            );
        }
        rack = rack.child(chips);

        let modes = [
            ("single", CombineMode::Single),
            ("parallel", CombineMode::Parallel),
            ("sequential", CombineMode::Sequential),
            ("race", CombineMode::Race),
            ("compare", CombineMode::Compare),
        ];
        let mut mode_row = div().flex().flex_wrap().gap_1();
        for (label, mode) in modes {
            let selected = self
                .selected_ensemble()
                .map(|ensemble| self.mode_override.unwrap_or(ensemble.mode) == mode)
                .unwrap_or(false);
            mode_row = mode_row.child(
                div()
                    .id(SharedString::from(format!("mode-{label}")))
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(if selected { ACCENT_DIM } else { PANEL_ALT }))
                    .text_color(rgb(if selected { TEXT } else { MUTED }))
                    .text_xs()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.mode_override = Some(mode);
                        cx.notify();
                    }))
                    .child(label.to_owned()),
            );
        }
        rack = rack.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(div().text_xs().text_color(rgb(MUTED)).child("mode"))
                .child(mode_row),
        );

        let merges = [
            ("concat", MergeStrategy::Concat),
            ("synthesize", MergeStrategy::Synthesize),
            ("vote", MergeStrategy::Vote),
            ("best_of", MergeStrategy::BestOf),
            ("first_success", MergeStrategy::FirstSuccess),
            ("none", MergeStrategy::None),
        ];
        let mut merge_row = div().flex().flex_wrap().gap_1();
        for (label, merge) in merges {
            let selected = self
                .selected_ensemble()
                .map(|ensemble| self.merge_override.unwrap_or(ensemble.merge) == merge)
                .unwrap_or(false);
            merge_row = merge_row.child(
                div()
                    .id(SharedString::from(format!("merge-{label}")))
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(if selected { ACCENT_DIM } else { PANEL_ALT }))
                    .text_color(rgb(if selected { TEXT } else { MUTED }))
                    .text_xs()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.merge_override = Some(merge);
                        cx.notify();
                    }))
                    .child(label.to_owned()),
            );
        }
        rack = rack.child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(div().text_xs().text_color(rgb(MUTED)).child("merge"))
                .child(merge_row),
        );

        if let Some(ensemble) = self.selected_ensemble() {
            let mut members = div().flex().flex_col().gap_1();
            members = members.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_xs().text_color(rgb(MUTED)).child("members"))
                    .child(div().text_xs().text_color(rgb(MUTED)).child(format!(
                                "merge {}",
                                format!(
                                    "{:?}",
                                    self.merge_override.unwrap_or(ensemble.merge)
                                )
                                .to_ascii_lowercase()
                            ))),
            );
            if ensemble.members.is_empty() {
                members = members.child(
                    div()
                        .text_sm()
                        .text_color(rgb(MUTED))
                        .child("No enabled members."),
                );
            }
            for member in &ensemble.members {
                let pane = self.live.get(member);
                let status = pane
                    .and_then(|pane| pane.error.clone())
                    .map(|error| format!("failed: {error}"))
                    .or_else(|| pane.filter(|pane| pane.done).map(|_| "done".into()))
                    .unwrap_or_else(|| "idle".into());
                members = members.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .p_2()
                        .rounded_md()
                        .bg(rgb(PANEL_ALT))
                        .text_sm()
                        .child(div().text_color(rgb(TEXT)).child(member.clone()))
                        .child(div().text_xs().text_color(rgb(MUTED)).child(status)),
                );
            }
            rack = rack.child(members);
        }

        rack = rack.child(
            div()
                .id("live-output-scroll")
                .flex_1()
                .overflow_y_scroll()
                .flex()
                .flex_col()
                .gap_2()
                .child(div().text_xs().text_color(rgb(MUTED)).child("live outputs"))
                .children(self.live.iter().map(|(id, pane)| {
                    let body = pane.error.clone().unwrap_or_else(|| pane.content.clone());
                    div()
                        .flex()
                        .flex_col()
                        .gap_1()
                        .p_2()
                        .rounded_md()
                        .border_1()
                        .border_color(rgb(BORDER))
                        .bg(rgb(PANEL_ALT))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(if pane.error.is_some() { ERR } else { ACCENT }))
                                .child(id.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(if pane.error.is_some() { ERR } else { TEXT }))
                                .child(if body.trim().is_empty() {
                                    "…".to_owned()
                                } else {
                                    body
                                }),
                        )
                })),
        );
        rack
    }

    fn render_chat(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let mut conversation = div().flex().flex_col().gap_3();
        for line in &self.messages {
            let (name, color) = if line.role == "user" {
                ("you", ACCENT)
            } else {
                ("lightai", OK)
            };
            conversation = conversation.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(PANEL_ALT))
                    .child(div().text_xs().text_color(rgb(color)).child(name))
                    .child(div().text_sm().text_color(rgb(TEXT)).child(
                        if line.content.is_empty() {
                            "…".to_owned()
                        } else {
                            line.content.clone()
                        },
                    )),
            );
        }

        if let Some(output) = &self.final_output {
            conversation = conversation.child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_3()
                    .rounded_md()
                    .border_1()
                    .border_color(rgb(ACCENT_DIM))
                    .bg(rgb(0x082f49))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(ACCENT))
                            .child("final merged answer"),
                    )
                    .child(div().text_sm().text_color(rgb(TEXT)).child(output.clone())),
            );
        }

        let input_border = if self.input_focus.is_focused(window) {
            ACCENT
        } else {
            BORDER
        };

        div()
            .flex()
            .flex_col()
            .flex_1()
            .h_full()
            .gap_2()
            .p_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(div().text_sm().text_color(rgb(TEXT)).child("Conversation"))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(match self.status.as_str() {
                                "running" | "cancelling" => WARN,
                                "failed" | "configuration error" => ERR,
                                _ => MUTED,
                            }))
                            .child(self.status.clone()),
                    ),
            )
            .child(
                div()
                    .id("conversation-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .p_1()
                    .child(conversation),
            )
            .children(self.error.as_ref().map(|error| {
                div()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(0x450a0a))
                    .text_xs()
                    .text_color(rgb(ERR))
                    .child(error.clone())
            }))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .p_2()
                    .rounded_md()
                    .border_1()
                    .border_color(rgb(input_border))
                    .bg(rgb(PANEL_ALT))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child("message · Enter to run · Esc to cancel"),
                    )
                    .child(
                        div()
                            .id("chat-input")
                            .track_focus(&self.input_focus)
                            .min_h(px(28.))
                            .text_sm()
                            .text_color(rgb(TEXT))
                            .cursor_text()
                            .on_click(cx.listener(|this, _, window, cx| {
                                window.focus(&this.input_focus, cx);
                            }))
                            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                                this.handle_key(event, cx);
                            }))
                            .child(if self.input.is_empty() {
                                "Ask the ensemble…".to_owned()
                            } else {
                                format!("{}▌", self.input)
                            }),
                    ),
            )
    }

    fn handle_key(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        let keystroke = &event.keystroke;
        if keystroke.modifiers.control || keystroke.modifiers.platform {
            if keystroke.key == "enter" {
                self.submit(cx);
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

    fn render_trace_panel(&self) -> Div {
        let mut rows = div().flex().flex_col().gap_1();
        if self.traces.is_empty() {
            rows = rows.child(
                div()
                    .text_xs()
                    .text_color(rgb(MUTED))
                    .child("No traces yet. Run a prompt to inspect the pipeline."),
            );
        }
        for trace in self.traces.iter().rev().take(40) {
            rows = rows.child(
                div()
                    .flex()
                    .gap_3()
                    .text_xs()
                    .text_color(rgb(TEXT))
                    .child(
                        div()
                            .w(px(34.))
                            .text_color(rgb(MUTED))
                            .child(format!("#{}", trace.step)),
                    )
                    .child(
                        div()
                            .w(px(64.))
                            .text_color(rgb(ACCENT))
                            .child(trace.stage.as_str()),
                    )
                    .child(div().w(px(150.)).child(trace.module_id.clone()))
                    .child(
                        div()
                            .w(px(70.))
                            .text_color(rgb(match trace.action {
                                lightai_core::TraceAction::Error => ERR,
                                _ => MUTED,
                            }))
                            .child(format!("{:?}", trace.action).to_ascii_lowercase()),
                    )
                    .child(
                        div()
                            .w(px(70.))
                            .text_color(rgb(MUTED))
                            .child(format!("{:.1}ms", trace.latency_ms)),
                    )
                    .child(
                        div()
                            .text_color(rgb(MUTED))
                            .child(format!("{}→{} tok", trace.tokens_in, trace.tokens_out)),
                    ),
            );
        }
        div()
            .h(px(150.))
            .flex()
            .flex_col()
            .gap_1()
            .p_3()
            .bg(rgb(PANEL))
            .border_t_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child("trace timeline"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child(format!("{} events", self.traces.len())),
                    ),
            )
            .child(
                div()
                    .id("trace-scroll")
                    .flex_1()
                    .overflow_y_scroll()
                    .child(rows),
            )
    }

    fn render_header(&self, cx: &mut Context<Self>) -> Div {
        div()
            .flex()
            .items_center()
            .justify_between()
            .px_3()
            .py_2()
            .bg(rgb(PANEL))
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(div().text_lg().text_color(rgb(TEXT)).child("lightai"))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child("rust core · plugin ensembles · gpui"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .child(format!("{} plugins", self.plugins.len())),
                    )
                    .child(
                        div()
                            .id("run")
                            .px_3()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(if self.running { ACCENT_DIM } else { ACCENT }))
                            .text_xs()
                            .text_color(rgb(TEXT))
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
                            .bg(rgb(if self.running { 0x7f1d1d } else { PANEL_ALT }))
                            .text_xs()
                            .text_color(rgb(if self.running { TEXT } else { MUTED }))
                            .on_click(cx.listener(|this, _, _, cx| this.cancel_run(cx)))
                            .child("Cancel"),
                    )
                    .child(
                        div()
                            .id("reload")
                            .px_3()
                            .py_1()
                            .rounded_md()
                            .cursor_pointer()
                            .bg(rgb(PANEL_ALT))
                            .text_xs()
                            .text_color(rgb(MUTED))
                            .on_click(cx.listener(|this, _, _, cx| this.load_config(cx)))
                            .child("Reload"),
                    ),
            )
    }
}

impl Focusable for LightAiApp {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.input_focus.clone()
    }
}

impl Render for LightAiApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "escape" {
                    this.cancel_run(cx);
                }
            }))
            .child(self.render_header(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .overflow_hidden()
                    .child(self.render_sidebar(cx))
                    .child(self.render_chat(window, cx))
                    .child(self.render_ensemble_rack(cx)),
            )
            .child(self.render_trace_panel())
    }
}

fn parse_config_arg() -> PathBuf {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--config" || arg == "-c" {
            if let Some(value) = args.next() {
                return PathBuf::from(value);
            }
        } else if let Some(value) = arg.strip_prefix("--config=") {
            return PathBuf::from(value);
        }
    }
    PathBuf::from("lightai.toml")
}

fn main() {
    let config = parse_config_arg();
    application().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1280.), px(820.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            move |window, cx| {
                let view = cx.new(|cx| LightAiApp::new(cx, config.clone()));
                let focus = view.read(cx).input_focus.clone();
                window.focus(&focus, cx);
                view
            },
        )
        .detach_and_log_err(cx);
        cx.activate(true);

        let _ = Duration::from_millis(0);
    });
}
