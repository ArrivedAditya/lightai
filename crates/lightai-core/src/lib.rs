//! Core types for the LightAI nervous system: the shared [`Thread`], body
//! [`Stage`]s, messages, and execution traces.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a short, unique, URL-safe identifier.
pub fn new_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0);
    let count = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut value = nanos ^ count.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value ^= u64::from(std::process::id()) << 32;
    value ^= value >> 30;
    value = value.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    format!("{:012x}", value & 0xFFFF_FFFF_FFFF)
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

/// Body stage a plugin or ensemble belongs to.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Sense,
    Reflex,
    Process,
    Move,
}

impl Stage {
    pub const ALL: [Stage; 4] = [Stage::Sense, Stage::Reflex, Stage::Process, Stage::Move];

    pub const fn as_str(self) -> &'static str {
        match self {
            Stage::Sense => "sense",
            Stage::Reflex => "reflex",
            Stage::Process => "process",
            Stage::Move => "move",
        }
    }
}

impl fmt::Display for Stage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Role of a message carried on a Thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub const fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Legacy processing modes. New code should prefer [`CombineMode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ProcessMode {
    #[default]
    Single,
    Parallel,
    Sequential,
}

/// How an ensemble combines its members.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CombineMode {
    #[default]
    Single,
    Parallel,
    Sequential,
    Race,
    Compare,
}

impl From<ProcessMode> for CombineMode {
    fn from(value: ProcessMode) -> Self {
        match value {
            ProcessMode::Single => CombineMode::Single,
            ProcessMode::Parallel => CombineMode::Parallel,
            ProcessMode::Sequential => CombineMode::Sequential,
        }
    }
}

/// How member outputs are converted into one answer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MergeStrategy {
    #[default]
    Concat,
    Synthesize,
    Vote,
    BestOf,
    FirstSuccess,
    None,
}

/// Trace action recorded for an impulse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceAction {
    Run,
    Swap,
    Error,
}

/// A single message carried on a Thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub role: Role,
    pub content: String,
    pub module_id: Option<String>,
    pub stage: Option<Stage>,
    /// Creation time as Unix seconds.
    pub created_at: u64,
}

impl Message {
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            id: new_id(),
            role,
            content: content.into(),
            module_id: None,
            stage: None,
            created_at: unix_seconds(),
        }
    }
}

/// Observability event recorded as impulses flow through the body.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceEvent {
    pub step: usize,
    pub stage: Stage,
    pub module_id: String,
    pub action: TraceAction,
    pub latency_ms: f64,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub details: Map<String, Value>,
}

/// Per-turn transient state. Conversation messages live on the Thread.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ThreadState {
    pub selected_processors: Vec<String>,
    pub process_mode: Option<ProcessMode>,
    pub reflex_triggered: Option<String>,
    pub perceptions: BTreeMap<String, String>,
    pub thoughts: BTreeMap<String, String>,
}

impl ThreadState {
    /// Clear only per-turn state, preserving the conversation.
    pub fn reset_turn(&mut self) {
        self.selected_processors.clear();
        self.process_mode = None;
        self.reflex_triggered = None;
        self.perceptions.clear();
        self.thoughts.clear();
    }
}

/// Shared context, memory, and trace bus connecting all modules.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Thread {
    pub id: String,
    pub parent_id: Option<String>,
    pub messages: Vec<Message>,
    pub state: ThreadState,
    pub traces: Vec<TraceEvent>,
}

impl Default for Thread {
    fn default() -> Self {
        Self::new()
    }
}

impl Thread {
    pub fn new() -> Self {
        Self {
            id: new_id(),
            parent_id: None,
            messages: Vec::new(),
            state: ThreadState::default(),
            traces: Vec::new(),
        }
    }

    pub fn add_message(
        &mut self,
        role: Role,
        content: impl Into<String>,
        module_id: Option<String>,
        stage: Option<Stage>,
    ) -> &Message {
        let mut message = Message::new(role, content);
        message.module_id = module_id;
        message.stage = stage;
        self.messages.push(message);
        self.messages.last().expect("message was just pushed")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_trace(
        &mut self,
        stage: Stage,
        module_id: impl Into<String>,
        action: TraceAction,
        latency_ms: f64,
        tokens_in: u64,
        tokens_out: u64,
        details: Map<String, Value>,
    ) -> &TraceEvent {
        let event = TraceEvent {
            step: self.traces.len() + 1,
            stage,
            module_id: module_id.into(),
            action,
            latency_ms,
            tokens_in,
            tokens_out,
            details,
        };
        self.traces.push(event);
        self.traces.last().expect("trace was just pushed")
    }

    pub fn latest_user_message(&self) -> &str {
        self.messages
            .iter()
            .rev()
            .find(|message| message.role == Role::User)
            .map(|message| message.content.as_str())
            .unwrap_or("")
    }

    pub fn to_prompt_messages(&self, system_prompt: Option<&str>) -> Vec<PromptMessage> {
        let mut prompt =
            Vec::with_capacity(self.messages.len() + usize::from(system_prompt.is_some()));
        if let Some(system_prompt) = system_prompt {
            prompt.push(PromptMessage {
                role: Role::System,
                content: system_prompt.to_owned(),
            });
        }
        prompt.extend(self.messages.iter().map(|message| PromptMessage {
            role: message.role,
            content: message.content.clone(),
        }));
        prompt
    }

    /// Create an isolated child thread for parallel or race execution.
    pub fn fork(&self) -> Thread {
        Thread {
            id: new_id(),
            parent_id: Some(self.id.clone()),
            messages: self.messages.clone(),
            state: self.state.clone(),
            traces: Vec::new(),
        }
    }

    /// Merge trace events from child branches back into this thread.
    pub fn merge(&mut self, branches: &[Thread]) {
        for branch in branches {
            for trace in &branch.traces {
                let mut details = trace.details.clone();
                details.insert("branch_id".into(), Value::String(branch.id.clone()));
                self.add_trace(
                    trace.stage,
                    trace.module_id.clone(),
                    trace.action,
                    trace.latency_ms,
                    trace.tokens_in,
                    trace.tokens_out,
                    details,
                );
            }
        }
    }
}

/// A chat message in the format expected by backends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptMessage {
    pub role: Role,
    pub content: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn latest_user_message_is_last_user_turn() {
        let mut thread = Thread::new();
        thread.add_message(Role::User, "first", None, None);
        thread.add_message(Role::Assistant, "reply", None, None);
        thread.add_message(Role::User, "second", None, None);
        assert_eq!(thread.latest_user_message(), "second");
    }

    #[test]
    fn traces_are_numbered_and_branch_is_preserved() {
        let mut parent = Thread::new();
        let mut branch = parent.fork();
        branch.add_trace(
            Stage::Process,
            "mock",
            TraceAction::Run,
            1.0,
            2,
            3,
            Map::new(),
        );
        parent.merge(&[branch.clone()]);
        assert_eq!(parent.traces.len(), 1);
        assert_eq!(parent.traces[0].step, 1);
        assert_eq!(parent.traces[0].details["branch_id"], json!(branch.id));
    }

    #[test]
    fn reset_turn_preserves_messages() {
        let mut thread = Thread::new();
        thread.add_message(Role::User, "hello", None, None);
        thread.state.thoughts.insert("a".into(), "b".into());
        thread.state.selected_processors.push("a".into());
        thread.state.reset_turn();
        assert_eq!(thread.messages.len(), 1);
        assert!(thread.state.thoughts.is_empty());
        assert!(thread.state.selected_processors.is_empty());
    }

    #[test]
    fn prompt_includes_system_message() {
        let mut thread = Thread::new();
        thread.add_message(Role::User, "hi", None, None);
        let prompt = thread.to_prompt_messages(Some("be nice"));
        assert_eq!(prompt.len(), 2);
        assert_eq!(prompt[0].role, Role::System);
        assert_eq!(prompt[1].content, "hi");
    }
}
