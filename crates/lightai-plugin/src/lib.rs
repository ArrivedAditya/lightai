//! Model plugin interface, registry, and built-in adapters.

pub mod mock;
pub mod openai_compat;
pub mod python_sidecar;
pub mod registry;
pub mod strip_think;

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures_util::stream::{self, BoxStream, StreamExt};
use lightai_config::{BackendConfig, PluginManifest, SidecarSettings};
use lightai_core::{new_id, PromptMessage};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

pub use mock::MockPlugin;
pub use openai_compat::OpenAiCompatPlugin;
pub use python_sidecar::{resolve_command, PythonSidecarPlugin};
pub use registry::PluginRegistry;
pub use strip_think::StripThinkPlugin;

/// Errors surfaced by plugins and the registry.
#[derive(Debug, Error)]
pub enum PluginError {
    #[error("backend error: {0}")]
    Backend(String),
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),
    #[error("invalid backend response: {0}")]
    InvalidResponse(String),
    #[error("sidecar error: {0}")]
    Sidecar(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("request cancelled")]
    Cancelled,
    #[error("unsupported adapter kind: {0}")]
    UnsupportedAdapter(String),
}

/// Health of a plugin backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HealthStatus {
    Healthy,
    Degraded { reason: String },
    Unreachable { reason: String },
    Disabled,
}

impl HealthStatus {
    pub fn is_healthy(&self) -> bool {
        matches!(self, HealthStatus::Healthy | HealthStatus::Degraded { .. })
    }

    pub fn label(&self) -> &'static str {
        match self {
            HealthStatus::Healthy => "healthy",
            HealthStatus::Degraded { .. } => "degraded",
            HealthStatus::Unreachable { .. } => "unreachable",
            HealthStatus::Disabled => "disabled",
        }
    }
}

impl fmt::Display for HealthStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HealthStatus::Healthy => f.write_str("healthy"),
            HealthStatus::Degraded { reason } => write!(f, "degraded: {reason}"),
            HealthStatus::Unreachable { reason } => write!(f, "unreachable: {reason}"),
            HealthStatus::Disabled => f.write_str("disabled"),
        }
    }
}

/// Parameters for one generation call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationParams {
    pub temperature: f64,
    pub max_tokens: Option<u32>,
    pub top_p: Option<f64>,
    pub system_prompt: Option<String>,
    pub stop: Vec<String>,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            max_tokens: None,
            top_p: None,
            system_prompt: None,
            stop: Vec::new(),
        }
    }
}

/// A single generation request.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub messages: Vec<PromptMessage>,
    pub params: GenerationParams,
    pub request_id: String,
    pub cancel: CancellationToken,
}

impl GenerateRequest {
    pub fn new(messages: Vec<PromptMessage>) -> Self {
        Self {
            messages,
            params: GenerationParams::default(),
            request_id: new_id(),
            cancel: CancellationToken::new(),
        }
    }
}

/// Final output from a plugin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub content: String,
    #[serde(default)]
    pub tokens_in: u64,
    #[serde(default)]
    pub tokens_out: u64,
    #[serde(default)]
    pub latency_ms: f64,
    #[serde(default)]
    pub metadata: serde_json::Value,
}

impl GenerateResponse {
    pub fn text(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            tokens_in: 0,
            tokens_out: 0,
            latency_ms: 0.0,
            metadata: serde_json::Value::Null,
        }
    }
}

/// A streaming event from a plugin.
#[derive(Debug, Clone)]
pub enum GenerateDelta {
    Text(String),
    Done(GenerateResponse),
}

/// Uniform interface implemented by every model backend.
#[async_trait]
pub trait ModelPlugin: Send + Sync {
    fn manifest(&self) -> &PluginManifest;

    /// Model identifier reported by the backend, if known.
    fn resolved_model(&self) -> Option<String> {
        None
    }

    async fn generate(&self, request: GenerateRequest) -> Result<GenerateResponse, PluginError>;

    async fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> Result<BoxStream<'static, Result<GenerateDelta, PluginError>>, PluginError> {
        let response = self.generate(request).await?;
        Ok(Box::pin(stream::iter([Ok(GenerateDelta::Done(response))])))
    }

    async fn health(&self) -> HealthStatus;
}

/// Build a runtime plugin from a manifest.
pub fn build_plugin(
    manifest: PluginManifest,
    sidecar: &SidecarSettings,
) -> Result<Arc<dyn ModelPlugin>, PluginError> {
    let plugin: Arc<dyn ModelPlugin> = match manifest.backend.kind {
        lightai_config::AdapterKind::Mock => Arc::new(MockPlugin::new(manifest)),
        lightai_config::AdapterKind::StripThink => Arc::new(StripThinkPlugin::new(manifest)),
        lightai_config::AdapterKind::OpenAiCompat => Arc::new(OpenAiCompatPlugin::new(manifest)?),
        lightai_config::AdapterKind::PythonSidecar
        | lightai_config::AdapterKind::CactusSidecar
        | lightai_config::AdapterKind::RwkvSidecar
        | lightai_config::AdapterKind::ParadeeSidecar => {
            Arc::new(PythonSidecarPlugin::new(manifest, sidecar.clone()))
        }
    };
    Ok(plugin)
}

/// Return true when a backend requires a live process.
pub fn is_sidecar(backend: &BackendConfig) -> bool {
    matches!(
        backend.kind,
        lightai_config::AdapterKind::PythonSidecar
            | lightai_config::AdapterKind::CactusSidecar
            | lightai_config::AdapterKind::RwkvSidecar
            | lightai_config::AdapterKind::ParadeeSidecar
    )
}

/// Consume a stream into a final response, collecting text deltas.
pub async fn drain_stream(
    mut stream: BoxStream<'static, Result<GenerateDelta, PluginError>>,
) -> Result<GenerateResponse, PluginError> {
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            GenerateDelta::Text(delta) => text.push_str(&delta),
            GenerateDelta::Done(response) => return Ok(response),
        }
    }
    Ok(GenerateResponse::text(text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightai_config::PluginManifest;

    #[tokio::test]
    async fn mock_stream_yields_done() {
        let plugin = MockPlugin::new(PluginManifest::mock("mock", "hello"));
        let stream = plugin
            .generate_stream(GenerateRequest::new(vec![PromptMessage {
                role: lightai_core::Role::User,
                content: "hi".into(),
            }]))
            .await
            .unwrap();
        let response = drain_stream(stream).await.unwrap();
        assert_eq!(response.content, "hello");
    }
}
