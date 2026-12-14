//! Deterministic mock adapter for tests and offline demos.

use std::sync::Mutex;
use std::time::Instant;

use async_trait::async_trait;
use lightai_config::PluginManifest;
use lightai_core::PromptMessage;

use crate::{GenerateRequest, GenerateResponse, HealthStatus, ModelPlugin, PluginError};

/// A plugin that returns configured text without touching a network or model.
pub struct MockPlugin {
    manifest: PluginManifest,
    response: String,
    keyword_responses: Vec<(String, String)>,
    healthy: bool,
    calls: Mutex<Vec<Vec<PromptMessage>>>,
}

impl MockPlugin {
    pub fn new(manifest: PluginManifest) -> Self {
        let response = manifest
            .backend
            .mock_response
            .clone()
            .unwrap_or_else(|| format!("[{}] mock response", manifest.plugin.id));
        let keyword_responses = manifest
            .backend
            .keyword_responses
            .iter()
            .map(|(keyword, response)| (keyword.to_ascii_lowercase(), response.clone()))
            .collect();
        let healthy = manifest.backend.healthy;
        Self {
            manifest,
            response,
            keyword_responses,
            healthy,
            calls: Mutex::new(Vec::new()),
        }
    }

    pub fn calls(&self) -> Vec<Vec<PromptMessage>> {
        self.calls.lock().expect("mock call lock").clone()
    }
}

#[async_trait]
impl ModelPlugin for MockPlugin {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    async fn generate(&self, request: GenerateRequest) -> Result<GenerateResponse, PluginError> {
        if request.cancel.is_cancelled() {
            return Err(PluginError::Cancelled);
        }
        let started = Instant::now();
        self.calls
            .lock()
            .expect("mock call lock")
            .push(request.messages.clone());

        let last = request
            .messages
            .last()
            .map(|message| message.content.to_ascii_lowercase())
            .unwrap_or_default();
        let chosen = self
            .keyword_responses
            .iter()
            .find(|(keyword, _)| last.contains(keyword))
            .map(|(_, response)| response.clone())
            .unwrap_or_else(|| self.response.clone());

        let tokens_in = request
            .messages
            .iter()
            .map(|message| message.content.split_whitespace().count() as u64)
            .sum();
        let tokens_out = chosen.split_whitespace().count() as u64;

        Ok(GenerateResponse {
            content: chosen,
            tokens_in,
            tokens_out,
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            metadata: serde_json::json!({"backend": "mock"}),
        })
    }

    async fn health(&self) -> HealthStatus {
        if !self.manifest.plugin.enabled {
            HealthStatus::Disabled
        } else if self.healthy {
            HealthStatus::Healthy
        } else {
            HealthStatus::Unreachable {
                reason: "mock adapter configured unhealthy".into(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightai_config::PluginManifest;
    use lightai_core::Role;

    fn request(text: &str) -> GenerateRequest {
        GenerateRequest::new(vec![PromptMessage {
            role: Role::User,
            content: text.into(),
        }])
    }

    #[tokio::test]
    async fn returns_default_and_keyword_responses() {
        let mut manifest = PluginManifest::mock("mock", "default");
        manifest
            .backend
            .keyword_responses
            .insert("rust".into(), "systems".into());
        let plugin = MockPlugin::new(manifest);
        assert_eq!(
            plugin.generate(request("hello")).await.unwrap().content,
            "default"
        );
        assert_eq!(
            plugin
                .generate(request("write rust"))
                .await
                .unwrap()
                .content,
            "systems"
        );
        assert_eq!(plugin.calls().len(), 2);
    }
}
