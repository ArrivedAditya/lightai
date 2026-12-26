//! Optional HTTP daemon: OpenAI-compatible chat, plugin health, ensembles, and
//! an SSE event stream for remote clients.

use std::convert::Infallible;
use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use lightai_core::MergeStrategy;
use lightai_engine::{EngineEvent, RunOverrides};
use lightai_runtime::LightAi;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{mpsc, RwLock};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use tokio_util::sync::CancellationToken;

type Shared = Arc<RwLock<LightAi>>;

#[derive(Debug, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default = "default_model")]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub ensemble: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub merge: Option<MergeStrategy>,
    #[serde(default)]
    pub plugins: Option<Vec<String>>,
}

fn default_model() -> String {
    "lightai".into()
}

#[derive(Debug, Deserialize)]
pub struct ToggleRequest {
    pub enabled: bool,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessageOut,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatMessageOut {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Serialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub members: Vec<lightai_engine::MemberOutput>,
}

/// Build the axum router.
pub fn router(ai: Shared) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/plugins", get(list_plugins))
        .route("/v1/plugins/{id}/toggle", post(toggle_plugin))
        .route("/v1/ensembles", get(list_ensembles))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/runs/stream", post(run_stream))
        .with_state(ai)
}

/// Run the daemon until shutdown.
pub async fn serve(ai: Shared, host: &str, port: u16) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    axum::serve(listener, router(ai)).await
}

async fn health(State(ai): State<Shared>) -> impl IntoResponse {
    let ai = ai.read().await;
    let health = ai.health().await;
    let healthy = health
        .values()
        .all(|status| !matches!(status, lightai_plugin::HealthStatus::Unreachable { .. }));
    let modules: std::collections::BTreeMap<String, String> = health
        .into_iter()
        .map(|(id, status)| (id, status.to_string()))
        .collect();
    Json(json!({
        "status": if healthy { "ok" } else { "degraded" },
        "modules": modules,
    }))
}

async fn list_plugins(State(ai): State<Shared>) -> impl IntoResponse {
    let ai = ai.read().await;
    let _ = ai.health().await;
    let names = ai.plugin_display_names();
    let plugins: Vec<Value> = ai
        .plugins()
        .iter()
        .map(|manifest| {
            let name = names
                .get(&manifest.plugin.id)
                .cloned()
                .unwrap_or_else(|| manifest.plugin.name.clone());
            json!({
                "id": manifest.plugin.id,
                "name": name,
                "capabilities": manifest.plugin.capabilities,
                "enabled": manifest.plugin.enabled,
                "kind": manifest.backend.kind,
                "streaming": manifest.plugin.streaming,
            })
        })
        .collect();
    Json(json!({"plugins": plugins}))
}

async fn toggle_plugin(
    State(ai): State<Shared>,
    Path(id): Path<String>,
    Json(body): Json<ToggleRequest>,
) -> impl IntoResponse {
    let mut ai = ai.write().await;
    match ai.set_plugin_enabled(&id, body.enabled) {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({"id": id, "enabled": body.enabled})),
        ),
        Err(error) => (
            StatusCode::NOT_FOUND,
            Json(json!({"error": error.to_string()})),
        ),
    }
}

async fn list_ensembles(State(ai): State<Shared>) -> impl IntoResponse {
    let ai = ai.read().await;
    Json(json!({"ensembles": ai.ensembles()}))
}

async fn chat_completions(
    State(ai): State<Shared>,
    Json(body): Json<ChatRequest>,
) -> impl IntoResponse {
    let Some(prompt) = body
        .messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .map(|message| message.content.clone())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "at least one user message is required"})),
        );
    };
    let overrides = RunOverrides {
        ensemble: body.ensemble,
        mode: body
            .mode
            .as_deref()
            .map(parse_mode)
            .transpose()
            .ok()
            .flatten(),
        merge: body.merge,
        member_ids: body.plugins,
    };
    let ai = ai.read().await;
    let result = ai.chat(prompt, None, overrides).await;
    match result {
        Ok((outcome, thread)) => {
            let tokens_in = thread.traces.iter().map(|trace| trace.tokens_in).sum();
            let tokens_out = thread.traces.iter().map(|trace| trace.tokens_out).sum();
            let response = ChatResponse {
                id: format!("chatcmpl-{}", thread.id),
                object: "chat.completion".into(),
                created: unix_now(),
                model: body.model,
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessageOut {
                        role: "assistant".into(),
                        content: outcome.response.content,
                    },
                    finish_reason: "stop".into(),
                }],
                usage: Usage {
                    prompt_tokens: tokens_in,
                    completion_tokens: tokens_out,
                    total_tokens: tokens_in + tokens_out,
                },
                members: outcome.members,
            };
            (StatusCode::OK, Json(json!(response)))
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": error.to_string()})),
        ),
    }
}

async fn run_stream(
    State(ai): State<Shared>,
    Json(body): Json<ChatRequest>,
) -> Sse<impl futures_util::stream::Stream<Item = Result<Event, Infallible>>> {
    let (sender, receiver) = mpsc::unbounded_channel::<EngineEvent>();
    let prompt = body
        .messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .map(|message| message.content.clone())
        .unwrap_or_default();
    let overrides = RunOverrides {
        ensemble: body.ensemble,
        mode: body
            .mode
            .as_deref()
            .map(parse_mode)
            .transpose()
            .ok()
            .flatten(),
        merge: body.merge,
        member_ids: body.plugins,
    };

    tokio::spawn(async move {
        let ai = ai.read().await;
        if let Err(error) = ai
            .chat_with_events(
                prompt,
                None,
                overrides,
                Some(sender.clone()),
                CancellationToken::new(),
            )
            .await
        {
            let _ = sender.send(EngineEvent::RunFailed {
                run_id: "stream".into(),
                error: error.to_string(),
            });
        }
    });

    let stream = UnboundedReceiverStream::new(receiver).map(|event| {
        let data = serde_json::to_string(&event).unwrap_or_else(|_| "{}".into());
        Ok(Event::default().event("engine").data(data))
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

fn parse_mode(value: &str) -> Result<lightai_core::CombineMode, ()> {
    match value.to_ascii_lowercase().as_str() {
        "single" => Ok(lightai_core::CombineMode::Single),
        "parallel" => Ok(lightai_core::CombineMode::Parallel),
        "sequential" => Ok(lightai_core::CombineMode::Sequential),
        "race" => Ok(lightai_core::CombineMode::Race),
        "compare" => Ok(lightai_core::CombineMode::Compare),
        _ => Err(()),
    }
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}
