//! Ratatui terminal interface for LightAI.
//!
//! The TUI runs the same in-process engine as the CLI and GPUI app. It shows
//! the plugin library with health dots, the active ensemble, a streaming
//! conversation, live member panes, and the Thread trace timeline.

use std::collections::BTreeMap;
use std::io::{self, Stdout};
use std::path::PathBuf;
use std::sync::{Arc, Once};
use std::time::Duration;

use crossterm::event::{Event, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures_util::StreamExt;
use lightai_core::{CombineMode, MergeStrategy, Stage, Thread, TraceAction, TraceEvent};
use lightai_engine::{EngineEvent, ModuleResponse, RunOverrides};
use lightai_runtime::LightAi;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};
use tokio_util::sync::CancellationToken;

const ACCENT: Color = Color::Cyan;
const OK: Color = Color::Green;
const WARN: Color = Color::Yellow;
const ERR: Color = Color::Red;
const MUTED: Color = Color::DarkGray;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

/// Startup options for the terminal UI.
#[derive(Debug, Clone)]
pub struct TuiOptions {
    pub config: PathBuf,
    pub overrides: RunOverrides,
    pub show_trace: bool,
}

/// Run the terminal UI until the user quits.
pub async fn run(options: TuiOptions) -> Result<(), Box<dyn std::error::Error>> {
    let ai = Arc::new(LightAi::from_config(&options.config)?);
    let _guard = TerminalGuard::new()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel();
    let mut app = App::new(ai, options);
    app.refresh_health(&ui_tx);
    let result = event_loop(&mut terminal, &mut app, &mut ui_rx, &ui_tx).await;
    restore_terminal();
    result?;
    Ok(())
}

struct TerminalGuard;

impl TerminalGuard {
    fn new() -> io::Result<Self> {
        install_panic_hook();
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(
            stdout,
            EnterAlternateScreen,
            crossterm::event::EnableBracketedPaste
        )?;
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        restore_terminal();
    }
}

fn install_panic_hook() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            previous(info);
        }));
    });
}

fn restore_terminal() {
    let _ = disable_raw_mode();
    let mut stdout = io::stdout();
    let _ = execute!(
        stdout,
        LeaveAlternateScreen,
        crossterm::event::DisableBracketedPaste,
        crossterm::cursor::Show
    );
}

async fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    app: &mut App,
    ui_rx: &mut UnboundedReceiver<UiEvent>,
    ui_tx: &UnboundedSender<UiEvent>,
) -> io::Result<()> {
    let mut events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(110));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        terminal.draw(|frame| draw(frame, app))?;
        if app.should_quit {
            break;
        }
        tokio::select! {
            maybe = events.next() => match maybe {
                Some(Ok(Event::Key(key))) => app.handle_key(key, ui_tx),
                Some(Ok(Event::Paste(text))) => app.insert_paste(&text),
                Some(Ok(_)) => {}
                Some(Err(error)) => return Err(error),
                None => break,
            },
            maybe = ui_rx.recv() => {
                if let Some(event) = maybe {
                    app.handle_ui_event(event);
                }
            }
            _ = tick.tick(), if app.running => {
                app.spinner = app.spinner.wrapping_add(1);
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct PluginInfo {
    id: String,
    stages: Vec<Stage>,
    enabled: bool,
    kind: String,
    reasoning_effort: Option<String>,
}

#[derive(Debug, Clone)]
struct EnsembleInfo {
    id: String,
    stage: Stage,
    mode: CombineMode,
    merge: MergeStrategy,
    members: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct LiveMember {
    content: String,
    error: Option<String>,
    done: bool,
    latency_ms: Option<f64>,
    tokens_out: Option<u64>,
}

#[derive(Debug, Clone)]
enum EntryKind {
    User,
    Assistant {
        module_id: Option<String>,
        latency_ms: Option<f64>,
        tokens_out: Option<u64>,
    },
    System,
    Error,
}

#[derive(Debug, Clone)]
struct TranscriptEntry {
    kind: EntryKind,
    content: String,
}

impl TranscriptEntry {
    fn user(content: &str) -> Self {
        Self {
            kind: EntryKind::User,
            content: content.to_owned(),
        }
    }

    fn assistant(
        content: &str,
        module_id: Option<String>,
        latency_ms: Option<f64>,
        tokens_out: Option<u64>,
    ) -> Self {
        Self {
            kind: EntryKind::Assistant {
                module_id,
                latency_ms,
                tokens_out,
            },
            content: content.to_owned(),
        }
    }

    fn system(content: impl Into<String>) -> Self {
        Self {
            kind: EntryKind::System,
            content: content.into(),
        }
    }

    fn error(content: impl Into<String>) -> Self {
        Self {
            kind: EntryKind::Error,
            content: content.into(),
        }
    }
}

enum UiEvent {
    Engine(EngineEvent),
    Finished {
        result: Result<(ModuleResponse, Vec<lightai_engine::MemberOutput>), String>,
        thread: Thread,
    },
    Health(Vec<(String, String)>),
}

struct App {
    config_path: PathBuf,
    ai: Arc<LightAi>,
    project_name: String,
    plugins: Vec<PluginInfo>,
    ensembles: Vec<EnsembleInfo>,
    health: BTreeMap<String, String>,
    overrides: RunOverrides,
    show_trace: bool,

    transcript: Vec<TranscriptEntry>,
    history: Vec<String>,
    history_index: Option<usize>,
    draft: String,
    input: Vec<char>,
    cursor: usize,

    thread: Option<Thread>,
    active_trace_start: usize,
    traces: Vec<TraceEvent>,
    live: BTreeMap<String, LiveMember>,

    running: bool,
    cancel: Option<CancellationToken>,
    spinner: usize,
    status: String,

    scroll: usize,
    auto_follow: bool,
    last_max_scroll: usize,

    show_help: bool,
    should_quit: bool,
}

impl App {
    fn new(ai: Arc<LightAi>, options: TuiOptions) -> Self {
        let mut app = Self {
            config_path: options.config,
            ai,
            project_name: String::new(),
            plugins: Vec::new(),
            ensembles: Vec::new(),
            health: BTreeMap::new(),
            overrides: options.overrides,
            show_trace: options.show_trace,
            transcript: Vec::new(),
            history: Vec::new(),
            history_index: None,
            draft: String::new(),
            input: Vec::new(),
            cursor: 0,
            thread: None,
            active_trace_start: 0,
            traces: Vec::new(),
            live: BTreeMap::new(),
            running: false,
            cancel: None,
            spinner: 0,
            status: "loading health…".into(),
            scroll: 0,
            auto_follow: true,
            last_max_scroll: 0,
            show_help: false,
            should_quit: false,
        };
        app.load_metadata();
        app
    }

    fn load_metadata(&mut self) {
        self.project_name = self.ai.name().to_owned();
        self.plugins = self
            .ai
            .plugins()
            .into_iter()
            .map(|manifest| PluginInfo {
                id: manifest.plugin.id,
                stages: manifest.plugin.stages,
                enabled: manifest.plugin.enabled,
                kind: manifest.backend.kind.as_str().to_owned(),
                reasoning_effort: manifest.backend.reasoning_effort,
            })
            .collect();
        self.ensembles = self
            .ai
            .ensembles()
            .iter()
            .map(|ensemble| EnsembleInfo {
                id: ensemble.ensemble.id.clone(),
                stage: ensemble.ensemble.stage,
                mode: ensemble.ensemble.mode,
                merge: ensemble.effective_merge(),
                members: ensemble.enabled_member_ids(),
            })
            .collect();
    }

    fn refresh_health(&mut self, ui_tx: &UnboundedSender<UiEvent>) {
        self.health.clear();
        if !self.running {
            self.status = "checking health…".into();
        }
        let ai = self.ai.clone();
        let tx = ui_tx.clone();
        tokio::spawn(async move {
            let health = ai.health().await;
            let statuses = health
                .into_iter()
                .map(|(id, status)| (id, status.to_string()))
                .collect();
            let _ = tx.send(UiEvent::Health(statuses));
        });
    }

    fn reload(&mut self, ui_tx: &UnboundedSender<UiEvent>) {
        match LightAi::from_config(&self.config_path) {
            Ok(next) => {
                self.ai = Arc::new(next);
                self.thread = None;
                self.traces.clear();
                self.live.clear();
                self.active_trace_start = 0;
                self.load_metadata();
                self.transcript.push(TranscriptEntry::system(format!(
                    "Reloaded {} plugins and {} ensembles from {}.",
                    self.plugins.len(),
                    self.ensembles.len(),
                    self.config_path.display()
                )));
                self.status = "reloaded".into();
                self.refresh_health(ui_tx);
            }
            Err(error) => {
                self.transcript
                    .push(TranscriptEntry::error(format!("reload failed: {error}")));
                self.status = "reload failed".into();
            }
        }
    }

    fn active_ensemble(&self) -> Option<&EnsembleInfo> {
        if let Some(id) = &self.overrides.ensemble {
            self.ensembles.iter().find(|ensemble| &ensemble.id == id)
        } else {
            self.ensembles
                .iter()
                .find(|ensemble| ensemble.stage == Stage::Process)
        }
    }

    fn effective_mode(&self) -> CombineMode {
        self.overrides
            .mode
            .or_else(|| self.active_ensemble().map(|ensemble| ensemble.mode))
            .unwrap_or_default()
    }

    fn effective_merge(&self, mode: CombineMode) -> MergeStrategy {
        if let Some(merge) = self.overrides.merge {
            return merge;
        }
        match mode {
            CombineMode::Compare => MergeStrategy::None,
            CombineMode::Race => MergeStrategy::FirstSuccess,
            _ => self
                .active_ensemble()
                .map(|ensemble| ensemble.merge)
                .unwrap_or_default(),
        }
    }

    fn handle_key(&mut self, key: KeyEvent, ui_tx: &UnboundedSender<UiEvent>) {
        if key.kind == KeyEventKind::Release {
            return;
        }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        match key.code {
            KeyCode::Char('c') if ctrl => {
                if self.running {
                    self.cancel_run();
                } else {
                    self.should_quit = true;
                }
            }
            KeyCode::Char('d') if ctrl => {
                if self.input.is_empty() {
                    self.should_quit = true;
                }
            }
            KeyCode::Char('l') if ctrl => {
                self.refresh_health(ui_tx);
            }
            KeyCode::F(1) => self.show_help = !self.show_help,
            KeyCode::F(5) => {
                if self.running {
                    self.status = "cancel the active run before reloading".into();
                } else {
                    self.reload(ui_tx);
                }
            }
            KeyCode::Esc => {
                if self.show_help {
                    self.show_help = false;
                } else if self.running {
                    self.cancel_run();
                } else {
                    self.clear_input();
                }
            }
            KeyCode::Enter => {
                if self.show_help {
                    self.show_help = false;
                } else if alt {
                    self.status = "single-line prompt: edit with arrows and Ctrl+W/Ctrl+U".into();
                } else {
                    self.submit_input(ui_tx);
                }
            }
            KeyCode::Char('u') if ctrl => {
                self.input.drain(..self.cursor);
                self.cursor = 0;
            }
            KeyCode::Char('k') if ctrl => {
                self.input.truncate(self.cursor);
            }
            KeyCode::Char('w') if ctrl => self.delete_word(),
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Char('e') if ctrl => self.cursor = self.input.len(),
            KeyCode::Backspace => {
                if self.cursor > 0 {
                    self.cursor -= 1;
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Delete => {
                if self.cursor < self.input.len() {
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => {
                if self.cursor < self.input.len() {
                    self.cursor += 1;
                }
            }
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = self.input.len(),
            KeyCode::Up => self.history_prev(),
            KeyCode::Down => self.history_next(),
            KeyCode::PageUp => self.scroll_up(8),
            KeyCode::PageDown => self.scroll_down(8),
            KeyCode::Char(ch) if !ctrl && !alt => self.insert_char(ch),
            _ => {}
        }
    }

    fn delete_word(&mut self) {
        while self.cursor > 0 && self.input[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
            self.input.remove(self.cursor);
        }
        while self.cursor > 0 && !self.input[self.cursor - 1].is_whitespace() {
            self.cursor -= 1;
            self.input.remove(self.cursor);
        }
    }

    fn insert_char(&mut self, ch: char) {
        if ch.is_control() {
            return;
        }
        self.input.insert(self.cursor, ch);
        self.cursor += 1;
    }

    fn insert_paste(&mut self, text: &str) {
        for ch in text.chars() {
            if ch == '\n' || ch == '\r' {
                self.input.insert(self.cursor, ' ');
            } else if ch.is_control() {
                continue;
            } else {
                self.input.insert(self.cursor, ch);
            }
            self.cursor += 1;
        }
    }

    fn clear_input(&mut self) {
        self.input.clear();
        self.cursor = 0;
        self.history_index = None;
        self.draft.clear();
    }

    fn set_input(&mut self, text: String) {
        self.input = text.chars().collect();
        self.cursor = self.input.len();
    }

    fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        match self.history_index {
            None => {
                self.draft = self.input.iter().collect();
                let index = self.history.len() - 1;
                let text = self.history[index].clone();
                self.set_input(text);
                self.history_index = Some(index);
            }
            Some(index) if index > 0 => {
                let index = index - 1;
                let text = self.history[index].clone();
                self.set_input(text);
                self.history_index = Some(index);
            }
            Some(_) => {}
        }
    }

    fn history_next(&mut self) {
        match self.history_index {
            Some(index) if index + 1 < self.history.len() => {
                let next = index + 1;
                let text = self.history[next].clone();
                self.set_input(text);
                self.history_index = Some(next);
            }
            Some(_) => {
                let draft = self.draft.clone();
                self.set_input(draft);
                self.history_index = None;
            }
            None => {}
        }
    }

    fn scroll_up(&mut self, lines: usize) {
        self.auto_follow = false;
        self.scroll = self.scroll.saturating_sub(lines);
    }

    fn scroll_down(&mut self, lines: usize) {
        let max = self.last_max_scroll;
        self.scroll = (self.scroll + lines).min(max);
        if self.scroll >= max {
            self.auto_follow = true;
        }
    }

    fn submit_input(&mut self, ui_tx: &UnboundedSender<UiEvent>) {
        let text: String = self.input.iter().collect();
        let trimmed = text.trim().to_owned();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.starts_with('/') {
            self.clear_input();
            self.handle_command(&trimmed, ui_tx);
            return;
        }
        if self.running {
            self.status = "run in progress · Ctrl+C or Esc to cancel".into();
            return;
        }
        self.clear_input();
        if self
            .history
            .last()
            .map(|last| last != &trimmed)
            .unwrap_or(true)
        {
            self.history.push(trimmed.clone());
        }
        self.start_run(trimmed, ui_tx);
    }

    fn start_run(&mut self, prompt: String, ui_tx: &UnboundedSender<UiEvent>) {
        self.transcript.push(TranscriptEntry::user(&prompt));
        self.live.clear();
        self.traces.clear();
        self.running = true;
        self.auto_follow = true;
        self.status = "starting…".into();
        let cancel = CancellationToken::new();
        self.cancel = Some(cancel.clone());

        let mut thread = self.thread.take().unwrap_or_default();
        self.active_trace_start = thread.traces.len();
        let overrides = self.overrides.clone();
        let ai = self.ai.clone();
        let tx = ui_tx.clone();

        tokio::spawn(async move {
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            let forward_tx = tx.clone();
            let forward = tokio::spawn(async move {
                while let Some(event) = event_rx.recv().await {
                    if forward_tx.send(UiEvent::Engine(event)).is_err() {
                        break;
                    }
                }
            });
            let result = ai
                .chat_with_events_in_thread(&mut thread, prompt, overrides, Some(event_tx), cancel)
                .await;
            let _ = forward.await;
            let result = match result {
                Ok(outcome) => Ok((outcome.response, outcome.members)),
                Err(error) => Err(error.to_string()),
            };
            let _ = tx.send(UiEvent::Finished { result, thread });
        });
    }

    fn cancel_run(&mut self) {
        if let Some(cancel) = &self.cancel {
            cancel.cancel();
            self.status = "cancelling…".into();
        }
    }

    fn handle_engine_event(&mut self, event: EngineEvent) {
        match event {
            EngineEvent::RunStarted { ensemble_id, .. } => {
                self.status = format!("running {ensemble_id}…");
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
                let entry = self.live.entry(member_id).or_default();
                entry.content = response.content;
                entry.done = true;
                entry.latency_ms = Some(response.latency_ms);
                entry.tokens_out = Some(response.tokens_out);
            }
            EngineEvent::MemberFailed {
                member_id, error, ..
            } => {
                let entry = self.live.entry(member_id).or_default();
                entry.error = Some(error);
                entry.done = true;
            }
            EngineEvent::Merged { .. }
            | EngineEvent::RunFinished { .. }
            | EngineEvent::RunFailed { .. } => {}
        }
    }

    fn handle_ui_event(&mut self, event: UiEvent) {
        match event {
            UiEvent::Engine(event) => self.handle_engine_event(event),
            UiEvent::Finished { result, thread } => {
                self.running = false;
                self.cancel = None;
                self.live.clear();
                self.update_traces(&thread);
                self.thread = Some(thread);
                match result {
                    Ok((response, members)) => {
                        self.transcript.push(TranscriptEntry::assistant(
                            &response.content,
                            Some(response.module_id.clone()),
                            Some(response.latency_ms),
                            Some(response.tokens_out),
                        ));
                        let compared = members
                            .iter()
                            .filter(|member| member.response.is_some())
                            .count();
                        self.status = if compared > 1 {
                            format!("done · {} members · {:.0}ms", compared, response.latency_ms)
                        } else {
                            format!(
                                "done · {} · {:.0}ms",
                                response.module_id, response.latency_ms
                            )
                        };
                    }
                    Err(error) => {
                        let lowered = error.to_lowercase();
                        if lowered.contains("cancel") {
                            self.transcript
                                .push(TranscriptEntry::system("Run cancelled."));
                            self.status = "cancelled".into();
                        } else {
                            self.transcript
                                .push(TranscriptEntry::error(format!("run failed: {error}")));
                            self.status = "failed".into();
                        }
                    }
                }
            }
            UiEvent::Health(statuses) => {
                self.health = statuses.into_iter().collect();
                if !self.running && self.status == "checking health…" {
                    self.status = "ready".into();
                }
            }
        }
    }

    fn update_traces(&mut self, thread: &Thread) {
        let start = self.active_trace_start.min(thread.traces.len());
        self.traces = thread.traces[start..].to_vec();
    }

    fn handle_command(&mut self, line: &str, ui_tx: &UnboundedSender<UiEvent>) {
        let mut parts = line.split_whitespace();
        let command = parts.next().unwrap_or_default();
        let argument = parts.next();

        match command {
            "/help" => self.show_help = true,
            "/clear" => {
                if self.running {
                    self.status = "cancel the active run before clearing".into();
                    return;
                }
                self.transcript.clear();
                self.thread = None;
                self.traces.clear();
                self.live.clear();
                self.auto_follow = true;
                self.status = "cleared".into();
            }
            "/reload" => {
                if self.running {
                    self.status = "cancel the active run before reloading".into();
                } else {
                    self.reload(ui_tx);
                }
            }
            "/health" => self.refresh_health(ui_tx),
            "/quit" | "/exit" => self.should_quit = true,
            "/ensemble" => match argument {
                None | Some("default") => {
                    self.overrides.ensemble = None;
                    let name = self
                        .active_ensemble()
                        .map(|ensemble| ensemble.id.clone())
                        .unwrap_or_else(|| "default".into());
                    self.status = format!("ensemble → {name}");
                }
                Some("list") => self.list_ensembles(),
                Some(id) => match self.ensembles.iter().find(|ensemble| ensemble.id == id) {
                    Some(ensemble) if ensemble.stage == Stage::Process => {
                        self.overrides.ensemble = Some(ensemble.id.clone());
                        self.status = format!("ensemble → {}", ensemble.id);
                    }
                    Some(ensemble) => {
                        self.transcript.push(TranscriptEntry::error(format!(
                            "ensemble '{}' targets the {} stage, not process",
                            ensemble.id, ensemble.stage
                        )));
                    }
                    None => {
                        self.transcript.push(TranscriptEntry::error(format!(
                            "unknown ensemble '{id}' · try /ensemble list"
                        )));
                    }
                },
            },
            "/mode" => match argument {
                None | Some("default") => {
                    self.overrides.mode = None;
                    self.status = format!("mode → default ({})", mode_name(self.effective_mode()));
                }
                Some(value) => match parse_mode(value) {
                    Some(mode) => {
                        self.overrides.mode = Some(mode);
                        self.status = format!("mode → {}", mode_name(mode));
                    }
                    None => self.transcript.push(TranscriptEntry::error(
                        "usage: /mode single|parallel|sequential|race|compare|default",
                    )),
                },
            },
            "/merge" => match argument {
                None | Some("default") => {
                    self.overrides.merge = None;
                    let mode = self.effective_mode();
                    self.status = format!(
                        "merge → default ({})",
                        merge_name(self.effective_merge(mode))
                    );
                }
                Some(value) => match parse_merge(value) {
                    Some(merge) => {
                        self.overrides.merge = Some(merge);
                        self.status = format!("merge → {}", merge_name(merge));
                    }
                    None => self.transcript.push(TranscriptEntry::error(
                        "usage: /merge concat|synthesize|vote|best_of|first_success|none|default",
                    )),
                },
            },
            "/plugins" => self.list_plugins(),
            "/ensembles" => self.list_ensembles(),
            _ => self.transcript.push(TranscriptEntry::system(format!(
                "Unknown command '{command}'. Press F1 or type /help for commands."
            ))),
        }
    }

    fn list_plugins(&mut self) {
        let mut lines = Vec::new();
        for stage in Stage::ALL {
            let mut any = false;
            for plugin in self
                .plugins
                .iter()
                .filter(|plugin| plugin.stages.contains(&stage))
            {
                if !any {
                    lines.push(format!("{}:", stage.as_str().to_ascii_uppercase()));
                    any = true;
                }
                let state = if plugin.enabled {
                    "enabled"
                } else {
                    "disabled"
                };
                let reasoning = plugin
                    .reasoning_effort
                    .as_ref()
                    .map(|effort| format!(" · reasoning={effort}"))
                    .unwrap_or_default();
                let health = self
                    .health
                    .get(&plugin.id)
                    .map(|value| format!(" · {value}"))
                    .unwrap_or_default();
                lines.push(format!(
                    "  {:<18} {:<12} {:<10}{}{}",
                    plugin.id, plugin.kind, state, reasoning, health
                ));
            }
        }
        if lines.is_empty() {
            lines.push("(no plugins)".into());
        }
        self.transcript
            .push(TranscriptEntry::system(lines.join("\n")));
    }

    fn list_ensembles(&mut self) {
        if self.ensembles.is_empty() {
            self.transcript
                .push(TranscriptEntry::system("(no ensembles)"));
            return;
        }
        let lines: Vec<String> = self
            .ensembles
            .iter()
            .map(|ensemble| {
                format!(
                    "  {:<20} {:<8} {:<10} members=[{}]",
                    ensemble.id,
                    ensemble.stage.as_str(),
                    mode_name(ensemble.mode),
                    ensemble.members.join(", ")
                )
            })
            .collect();
        self.transcript
            .push(TranscriptEntry::system(lines.join("\n")));
    }
}

fn mode_name(mode: CombineMode) -> &'static str {
    match mode {
        CombineMode::Single => "single",
        CombineMode::Parallel => "parallel",
        CombineMode::Sequential => "sequential",
        CombineMode::Race => "race",
        CombineMode::Compare => "compare",
    }
}

fn merge_name(merge: MergeStrategy) -> &'static str {
    match merge {
        MergeStrategy::Concat => "concat",
        MergeStrategy::Synthesize => "synthesize",
        MergeStrategy::Vote => "vote",
        MergeStrategy::BestOf => "best_of",
        MergeStrategy::FirstSuccess => "first_success",
        MergeStrategy::None => "none",
    }
}

fn parse_mode(value: &str) -> Option<CombineMode> {
    match value.to_ascii_lowercase().as_str() {
        "single" | "s" => Some(CombineMode::Single),
        "parallel" | "par" => Some(CombineMode::Parallel),
        "sequential" | "seq" => Some(CombineMode::Sequential),
        "race" => Some(CombineMode::Race),
        "compare" | "cmp" => Some(CombineMode::Compare),
        _ => None,
    }
}

fn parse_merge(value: &str) -> Option<MergeStrategy> {
    match value.to_ascii_lowercase().as_str() {
        "concat" => Some(MergeStrategy::Concat),
        "synthesize" | "synth" => Some(MergeStrategy::Synthesize),
        "vote" => Some(MergeStrategy::Vote),
        "best_of" | "bestof" | "best-of" => Some(MergeStrategy::BestOf),
        "first_success" | "firstsuccess" | "first-success" | "first" => {
            Some(MergeStrategy::FirstSuccess)
        }
        "none" => Some(MergeStrategy::None),
        _ => None,
    }
}

fn action_name(action: TraceAction) -> &'static str {
    match action {
        TraceAction::Run => "run",
        TraceAction::Swap => "swap",
        TraceAction::Error => "error",
    }
}

fn health_marker(plugin: &PluginInfo, health: &BTreeMap<String, String>) -> (&'static str, Color) {
    if !plugin.enabled {
        return ("○", MUTED);
    }
    match health.get(&plugin.id).map(String::as_str) {
        Some(value) if value.starts_with("healthy") => ("●", OK),
        Some(value) if value.starts_with("degraded") => ("●", WARN),
        Some(value) if value.starts_with("unreachable") => ("●", ERR),
        Some(value) if value.starts_with("disabled") => ("○", MUTED),
        _ => ("◌", WARN),
    }
}

fn draw(frame: &mut Frame, app: &mut App) {
    let area = frame.area();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(5),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(area);
    draw_header(frame, app, chunks[0]);
    draw_body(frame, app, chunks[1]);
    draw_input(frame, app, chunks[2]);
    draw_footer(frame, app, chunks[3]);
    if app.show_help {
        draw_help(frame, area);
    }
}

fn draw_header(frame: &mut Frame, app: &App, area: Rect) {
    let mode = app.effective_mode();
    let merge = app.effective_merge(mode);
    let ensemble = app
        .active_ensemble()
        .map(|ensemble| ensemble.id.as_str())
        .unwrap_or("default");
    let title = format!(
        " LightAI · {} · ensemble: {} ({}/{})",
        app.project_name,
        ensemble,
        mode_name(mode),
        merge_name(merge)
    );
    let status = if app.running {
        format!("{} {} ", SPINNER[app.spinner % SPINNER.len()], app.status)
    } else {
        format!("{} ", app.status)
    };
    let status_width = (status.chars().count() as u16 + 1).min(area.width / 2);
    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(10), Constraint::Length(status_width)])
        .split(area);
    let title_line = Line::from(Span::styled(
        truncate_chars(&title, parts[0].width as usize),
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    ));
    frame.render_widget(Paragraph::new(title_line), parts[0]);
    let status_line = Line::from(Span::styled(
        status,
        Style::default().fg(if app.running { WARN } else { MUTED }),
    ));
    frame.render_widget(
        Paragraph::new(status_line).alignment(Alignment::Right),
        parts[1],
    );
}

fn draw_body(frame: &mut Frame, app: &mut App, area: Rect) {
    let width = area.width;
    if width >= 104 {
        let parts = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Length(26),
                Constraint::Min(30),
                Constraint::Length(38),
            ])
            .split(area);
        draw_sidebar(frame, app, parts[0]);
        draw_transcript(frame, app, parts[1]);
        draw_inspector(frame, app, parts[2]);
    } else if width >= 76 {
        let parts = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Length(22), Constraint::Min(30)])
            .split(area);
        draw_sidebar(frame, app, parts[0]);
        draw_transcript(frame, app, parts[1]);
    } else {
        draw_transcript(frame, app, area);
    }
}

fn draw_sidebar(frame: &mut Frame, app: &App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(" Library ");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let width = inner.width.max(4) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::styled(
        "PLUGINS",
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )));
    for stage in Stage::ALL {
        let stage_plugins: Vec<&PluginInfo> = app
            .plugins
            .iter()
            .filter(|plugin| plugin.stages.contains(&stage))
            .collect();
        if stage_plugins.is_empty() {
            continue;
        }
        lines.push(Line::from(Span::styled(
            format!(" {}", stage.as_str().to_ascii_uppercase()),
            Style::default().fg(MUTED).add_modifier(Modifier::BOLD),
        )));
        for plugin in stage_plugins {
            let (marker, color) = health_marker(plugin, &app.health);
            let reasoning = plugin.reasoning_effort.as_ref().map(|_| " ↯").unwrap_or("");
            let text = format!(" {marker} {}{reasoning}", plugin.id);
            lines.push(Line::from(Span::styled(
                truncate_chars(&text, width),
                Style::default().fg(color),
            )));
        }
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "ENSEMBLES",
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )));
    let active_id = app
        .active_ensemble()
        .map(|ensemble| ensemble.id.clone())
        .or_else(|| app.overrides.ensemble.clone());
    for ensemble in &app.ensembles {
        let active = active_id.as_deref() == Some(ensemble.id.as_str());
        let marker = if active { "▸" } else { " " };
        let text = format!(
            "{marker} {} {}",
            ensemble.id,
            abbreviation(mode_name(ensemble.mode))
        );
        let style = if active {
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(Line::from(Span::styled(
            truncate_chars(&text, width),
            style,
        )));
    }

    frame.render_widget(Paragraph::new(lines), inner);
}

fn abbreviation(mode: &str) -> &'static str {
    match mode {
        "single" => "sgl",
        "parallel" => "par",
        "sequential" => "seq",
        "race" => "race",
        "compare" => "cmp",
        _ => "?",
    }
}

fn draw_transcript(frame: &mut Frame, app: &mut App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(" Conversation ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let width = inner.width.max(12) as usize;

    let mut lines: Vec<Line<'static>> = Vec::new();
    if app.transcript.is_empty() {
        lines.push(Line::from(Span::raw("")));
        lines.push(Line::from(Span::styled(
            "  Composable model plugins over a shared Thread.",
            Style::default().fg(MUTED),
        )));
        lines.push(Line::from(Span::styled(
            "  Type a prompt and press Enter. F1 or /help shows commands.",
            Style::default().fg(MUTED),
        )));
        lines.push(Line::from(""));
    }
    for entry in &app.transcript {
        match &entry.kind {
            EntryKind::User => push_entry(
                &mut lines,
                "you ›",
                Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
                &entry.content,
                width,
            ),
            EntryKind::Assistant {
                module_id,
                latency_ms,
                tokens_out,
            } => {
                push_entry(
                    &mut lines,
                    "lightai ›",
                    Style::default().fg(OK).add_modifier(Modifier::BOLD),
                    &entry.content,
                    width,
                );
                let mut meta = Vec::new();
                if let Some(module) = module_id {
                    meta.push(module.clone());
                }
                if let Some(latency) = latency_ms {
                    meta.push(format!("{latency:.0}ms"));
                }
                if let Some(tokens) = tokens_out {
                    meta.push(format!("{tokens} tok"));
                }
                if !meta.is_empty() {
                    lines.push(Line::from(Span::styled(
                        format!("  [{}]", meta.join(" · ")),
                        Style::default().fg(MUTED),
                    )));
                }
                lines.push(Line::from(""));
            }
            EntryKind::System => push_entry(
                &mut lines,
                "·",
                Style::default().fg(WARN),
                &entry.content,
                width,
            ),
            EntryKind::Error => push_entry(
                &mut lines,
                "!",
                Style::default().fg(ERR).add_modifier(Modifier::BOLD),
                &entry.content,
                width,
            ),
        }
    }

    if app.running {
        let streamed: Vec<String> = app
            .live
            .values()
            .map(|member| member.content.trim().to_owned())
            .filter(|content| !content.is_empty())
            .collect();
        let preview = if streamed.is_empty() {
            format!("{} thinking…", SPINNER[app.spinner % SPINNER.len()])
        } else {
            streamed.join("\n\n")
        };
        push_entry(
            &mut lines,
            "lightai ›",
            Style::default().fg(OK),
            &preview,
            width,
        );
    }

    let view_height = inner.height as usize;
    let max_scroll = lines.len().saturating_sub(view_height);
    app.last_max_scroll = max_scroll;
    if app.auto_follow {
        app.scroll = max_scroll;
    } else {
        app.scroll = app.scroll.min(max_scroll);
    }
    let start = app.scroll.min(lines.len());
    let end = (start + view_height).min(lines.len());
    let visible = lines[start..end].to_vec();
    frame.render_widget(Paragraph::new(visible), inner);
}

#[allow(clippy::too_many_arguments)]
fn draw_inspector(frame: &mut Frame, app: &App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(Color::DarkGray))
        .title(" Members / Trace ");
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let width = inner.width.max(8) as usize;

    if inner.height < 6 {
        draw_live(frame, app, inner, width);
        return;
    }
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(55),
            Constraint::Length(1),
            Constraint::Min(2),
        ])
        .split(inner);
    draw_live(frame, app, parts[0], width);
    let divider = Line::from(Span::styled(
        "─".repeat(width),
        Style::default().fg(Color::DarkGray),
    ));
    frame.render_widget(Paragraph::new(divider), parts[1]);
    draw_traces(frame, app, parts[2], width);
}

fn draw_live(frame: &mut Frame, app: &App, area: Rect, width: usize) {
    let height = area.height as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::styled(
        "LIVE MEMBERS",
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )));
    if app.live.is_empty() {
        lines.push(Line::from(Span::styled(
            " no active run",
            Style::default().fg(MUTED),
        )));
    }
    for (member_id, member) in &app.live {
        let (marker, color, state) = if let Some(error) = &member.error {
            (
                "✗",
                ERR,
                format!("failed: {}", truncate_chars(error, width.saturating_sub(8))),
            )
        } else if member.done {
            let latency = member
                .latency_ms
                .map(|value| format!(" · {value:.0}ms"))
                .unwrap_or_default();
            let tokens = member
                .tokens_out
                .map(|value| format!(" · {value} tok"))
                .unwrap_or_default();
            ("●", OK, format!("done{latency}{tokens}"))
        } else {
            (
                "◐",
                WARN,
                format!("streaming {}", SPINNER[app.spinner % SPINNER.len()]),
            )
        };
        lines.push(Line::from(vec![
            Span::styled(format!("{marker} "), Style::default().fg(color)),
            Span::styled(
                member_id.clone(),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::styled(format!(" {state}"), Style::default().fg(MUTED)),
        ]));
        if !member.content.trim().is_empty() {
            for wrapped in wrap_text(member.content.trim(), width.saturating_sub(2)) {
                lines.push(Line::from(vec![Span::raw("  "), Span::raw(wrapped)]));
            }
        }
    }
    let start = lines.len().saturating_sub(height);
    let visible = lines[start..].to_vec();
    frame.render_widget(Paragraph::new(visible), area);
}

fn draw_traces(frame: &mut Frame, app: &App, area: Rect, width: usize) {
    let height = area.height as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(Span::styled(
        "TRACE",
        Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
    )));
    if app.traces.is_empty() {
        lines.push(Line::from(Span::styled(
            if app.running {
                " waiting for steps…"
            } else {
                " no trace for this turn"
            },
            Style::default().fg(MUTED),
        )));
    }
    for event in &app.traces {
        let color = match event.action {
            TraceAction::Error => ERR,
            TraceAction::Swap => WARN,
            TraceAction::Run => Color::Reset,
        };
        let text = format!(
            "[{}] {:<8} {:<18} {:<5} {:>6.1}ms {}→{}",
            event.step,
            event.stage.as_str(),
            truncate_chars(&event.module_id, 18),
            action_name(event.action),
            event.latency_ms,
            event.tokens_in,
            event.tokens_out
        );
        lines.push(Line::from(Span::styled(
            truncate_chars(&text, width),
            Style::default().fg(color),
        )));
        if app.show_trace && !event.details.is_empty() {
            let details = format!("{:?}", event.details);
            lines.push(Line::from(Span::styled(
                truncate_chars(&format!("   {details}"), width),
                Style::default().fg(MUTED),
            )));
        }
    }
    let start = lines.len().saturating_sub(height);
    let visible = lines[start..].to_vec();
    frame.render_widget(Paragraph::new(visible), area);
}

fn draw_input(frame: &mut Frame, app: &mut App, area: Rect) {
    let border_color = if app.running { WARN } else { ACCENT };
    let title = if app.running {
        " Prompt · running "
    } else {
        " Prompt "
    };
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .title(title);
    let inner = block.inner(area);
    frame.render_widget(block, area);
    let width = inner.width.max(1) as usize;
    let cursor = app.cursor.min(app.input.len());
    let start = if cursor >= width {
        cursor + 1 - width
    } else {
        0
    };
    let end = (start + width).min(app.input.len());
    let text: String = app.input[start..end].iter().collect();
    let line = if app.input.is_empty() {
        Line::from(Span::styled(
            "Ask LightAI… (/help for commands)",
            Style::default().fg(MUTED),
        ))
    } else {
        Line::from(Span::raw(text))
    };
    frame.render_widget(Paragraph::new(line), inner);
    let column = (cursor - start).min(width.saturating_sub(1)) as u16;
    frame.set_cursor_position((inner.x + column, inner.y));
}

fn draw_footer(frame: &mut Frame, app: &App, area: Rect) {
    let hint = if app.show_help {
        "F1 close help · Enter/Esc close"
    } else if app.running {
        "Ctrl+C/Esc cancel · F1 help · PgUp/PgDn scroll · /commands"
    } else {
        "Enter send · F1 help · F5 reload · Up/Down history · PgUp/PgDn scroll · /commands"
    };
    let mode = app.effective_mode();
    let merge = app.effective_merge(mode);
    let right = format!(" {}/{} ", mode_name(mode), merge_name(merge));
    let right_width = (right.chars().count() as u16 + 1).min(area.width / 2);
    let parts = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(10), Constraint::Length(right_width)])
        .split(area);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            truncate_chars(hint, parts[0].width as usize),
            Style::default().fg(MUTED),
        ))),
        parts[0],
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(right, Style::default().fg(MUTED))))
            .alignment(Alignment::Right),
        parts[1],
    );
}

fn draw_help(frame: &mut Frame, area: Rect) {
    let width = area.width.saturating_sub(4).min(72);
    let height = area.height.saturating_sub(2).min(22);
    let popup = centered_rect(width, height, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(ACCENT))
        .title(" LightAI TUI help ");
    let lines = vec![
        Line::from(Span::styled(
            "Keys",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )),
        Line::from("  Enter          send prompt (slash commands start with /)"),
        Line::from("  Ctrl+C / Esc   cancel the active run (or quit when idle)"),
        Line::from("  F1             toggle this help"),
        Line::from("  F5             reload config, plugins, and ensembles"),
        Line::from("  Ctrl+L         refresh plugin health"),
        Line::from("  Up / Down      browse prompt history"),
        Line::from("  PgUp / PgDn    scroll the conversation"),
        Line::from("  Ctrl+U/W/K     clear line / delete word / kill to end"),
        Line::from(""),
        Line::from(Span::styled(
            "Commands",
            Style::default().fg(ACCENT).add_modifier(Modifier::BOLD),
        )),
        Line::from("  /ensemble [id|default]   pick a process ensemble"),
        Line::from("  /mode single|parallel|sequential|race|compare|default"),
        Line::from("  /merge concat|synthesize|vote|best_of|first_success|none|default"),
        Line::from("  /plugins  /ensembles  /health  /reload  /clear  /quit"),
    ];
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        popup,
    );
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    Rect::new(x, y, width, height)
}

fn push_entry(
    lines: &mut Vec<Line<'static>>,
    label: &str,
    label_style: Style,
    content: &str,
    width: usize,
) {
    let prefix = format!("{label} ");
    let prefix_width = prefix.chars().count();
    let content_width = width.saturating_sub(prefix_width).max(8);
    let wrapped = wrap_text(content, content_width);
    for (index, text) in wrapped.into_iter().enumerate() {
        if index == 0 {
            lines.push(Line::from(vec![
                Span::styled(prefix.clone(), label_style),
                Span::raw(text),
            ]));
        } else {
            lines.push(Line::from(vec![
                Span::raw(" ".repeat(prefix_width)),
                Span::raw(text),
            ]));
        }
    }
    lines.push(Line::from(""));
}

fn truncate_chars(text: &str, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= width {
        return text.to_owned();
    }
    let mut result: String = text.chars().take(width.saturating_sub(1)).collect();
    result.push('…');
    result
}

fn wrap_text(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    for line in text.split('\n') {
        lines.extend(wrap_line(line, width));
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn wrap_line(line: &str, width: usize) -> Vec<String> {
    if line.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;
    for word in line.split_whitespace() {
        let mut remaining: Vec<char> = word.chars().collect();
        loop {
            let word_len = remaining.len();
            if current_len == 0 {
                if word_len <= width {
                    current = remaining.iter().collect();
                    current_len = word_len;
                    break;
                }
                let chunk: String = remaining.drain(..width).collect();
                lines.push(chunk);
                if remaining.is_empty() {
                    break;
                }
            } else if current_len + 1 + word_len <= width {
                current.push(' ');
                current.extend(remaining.iter());
                current_len += 1 + word_len;
                break;
            } else {
                lines.push(std::mem::take(&mut current));
                current_len = 0;
            }
        }
    }
    if current_len > 0 {
        lines.push(current);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyEvent;
    use ratatui::backend::TestBackend;

    fn test_app() -> App {
        let config = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lightai.toml");
        let ai = Arc::new(LightAi::from_config(config).expect("project config"));
        App::new(
            ai,
            TuiOptions {
                config: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lightai.toml"),
                overrides: RunOverrides::default(),
                show_trace: true,
            },
        )
    }

    #[test]
    fn wraps_long_text() {
        let lines = wrap_text("alpha beta gamma delta", 10);
        assert!(lines.iter().all(|line| line.chars().count() <= 10));
        assert!(lines.len() >= 2);
        assert_eq!(wrap_text("one\n\ntwo", 20), vec!["one", "", "two"]);
    }

    #[test]
    fn input_editing_and_history() {
        let mut app = test_app();
        let (tx, _rx) = mpsc::unbounded_channel();
        app.handle_key(KeyEvent::new(KeyCode::Char('h'), KeyModifiers::NONE), &tx);
        app.handle_key(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE), &tx);
        assert_eq!(app.input.iter().collect::<String>(), "hi");
        app.handle_key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE), &tx);
        assert_eq!(app.input.iter().collect::<String>(), "h");
        app.history.push("previous".into());
        app.handle_key(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE), &tx);
        assert_eq!(app.input.iter().collect::<String>(), "previous");
        app.handle_key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &tx);
        assert_eq!(app.input.iter().collect::<String>(), "h");
    }

    #[test]
    fn slash_commands_update_overrides() {
        let mut app = test_app();
        let (tx, _rx) = mpsc::unbounded_channel();
        app.handle_command("/ensemble rwkv-low-reasoning", &tx);
        assert_eq!(
            app.overrides.ensemble.as_deref(),
            Some("rwkv-low-reasoning")
        );
        app.handle_command("/mode race", &tx);
        assert_eq!(app.overrides.mode, Some(CombineMode::Race));
        app.handle_command("/merge vote", &tx);
        assert_eq!(app.overrides.merge, Some(MergeStrategy::Vote));
        app.handle_command("/ensemble default", &tx);
        assert!(app.overrides.ensemble.is_none());
        app.handle_command("/ensemble does-not-exist", &tx);
        assert!(matches!(
            app.transcript.last().map(|entry| &entry.kind),
            Some(EntryKind::Error)
        ));
    }

    #[test]
    fn renders_layout_in_test_backend() {
        let mut app = test_app();
        app.transcript.push(TranscriptEntry::user("hello"));
        app.transcript.push(TranscriptEntry::assistant(
            "a streamed answer that is long enough to wrap across the pane",
            Some("mock_alpha".into()),
            Some(12.5),
            Some(12),
        ));
        let backend = TestBackend::new(120, 34);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| draw(frame, &mut app))
            .expect("draw succeeds");
        let buffer = terminal.backend().buffer();
        let rendered: String = buffer.content().iter().map(|cell| cell.symbol()).collect();
        assert!(rendered.contains("Conversation"));
        assert!(rendered.contains("LIVE MEMBERS"));
        assert!(rendered.contains("TRACE"));
        assert!(rendered.contains("hello"));
    }
}
