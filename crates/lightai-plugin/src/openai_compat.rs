//! Adapter for any OpenAI-compatible `/v1/chat/completions` server.

use std::time::{Duration, Instant};

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::stream::BoxStream;
use futures_util::StreamExt;
use lightai_config::PluginManifest;
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION, CONTENT_TYPE};
use serde_json::{json, Map, Value};

use crate::{
    GenerateDelta, GenerateRequest, GenerateResponse, HealthStatus, ModelPlugin, PluginError,
};

/// HTTP adapter used by llama.cpp, vLLM, LM Studio, Ollama, OpenAI, and RWKV.
pub struct OpenAiCompatPlugin {
    manifest: PluginManifest,
    client: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    max_tokens: Option<u32>,
    timeout_seconds: u64,
    reasoning_effort: Option<String>,
    thinking: Option<bool>,
    reasoning_budget: Option<i64>,
}

impl OpenAiCompatPlugin {
    pub fn new(manifest: PluginManifest) -> Result<Self, PluginError> {
        let backend = &manifest.backend;
        let base_url = backend
            .base_url
            .clone()
            .ok_or_else(|| PluginError::Backend("openai_compat requires base_url".into()))?;
        let model = backend
            .model
            .clone()
            .ok_or_else(|| PluginError::Backend("openai_compat requires model".into()))?;
        let timeout_seconds = backend.timeout_seconds.unwrap_or(900);
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(timeout_seconds))
            .build()?;
        Ok(Self {
            max_tokens: manifest.defaults.max_tokens,
            api_key: backend.api_key.clone(),
            base_url: base_url.trim_end_matches('/').to_owned(),
            model,
            timeout_seconds,
            reasoning_effort: backend
                .reasoning_effort
                .as_deref()
                .map(str::trim)
                .filter(|effort| !effort.is_empty())
                .map(str::to_ascii_lowercase),
            thinking: backend.thinking,
            reasoning_budget: backend.reasoning_budget,
            client,
            manifest,
        })
    }

    fn headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = &self.api_key {
            if let Ok(value) = HeaderValue::from_str(&format!("Bearer {key}")) {
                headers.insert(AUTHORIZATION, value);
            }
        }
        headers
    }

    fn payload(&self, request: &GenerateRequest) -> Value {
        let messages: Vec<Value> = request
            .messages
            .iter()
            .map(|message| {
                json!({
                    "role": message.role.as_str(),
                    "content": message.content,
                })
            })
            .collect();

        let mut payload = Map::new();
        payload.insert("model".into(), json!(self.model));
        payload.insert("messages".into(), json!(messages));
        payload.insert("temperature".into(), json!(request.params.temperature));
        let max_tokens = request.params.max_tokens.or(self.max_tokens);
        if let Some(max_tokens) = max_tokens {
            payload.insert("max_tokens".into(), json!(max_tokens));
        }
        if let Some(top_p) = request.params.top_p {
            payload.insert("top_p".into(), json!(top_p));
        }
        if !request.params.stop.is_empty() {
            payload.insert("stop".into(), json!(request.params.stop));
        }
        if let Some(effort) = &self.reasoning_effort {
            payload.insert("reasoning_effort".into(), json!(effort));
        }
        if let Some(thinking) = self.thinking {
            payload.insert("thinking".into(), json!(thinking));
            payload.insert(
                "chat_template_kwargs".into(),
                json!({"thinking": thinking, "enable_thinking": thinking}),
            );
        }
        if let Some(budget) = self.reasoning_budget {
            payload.insert("reasoning_budget".into(), json!(budget));
        }
        Value::Object(payload)
    }

    fn chat_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url)
    }

    fn metadata(&self, reasoning: Option<&str>) -> Value {
        let mut metadata = json!({
            "backend": "openai_compat",
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
        });
        if let Some(reasoning) = reasoning.filter(|text| !text.is_empty()) {
            if let Value::Object(map) = &mut metadata {
                map.insert(
                    "reasoning_content".into(),
                    Value::String(reasoning.to_owned()),
                );
            }
        }
        metadata
    }
}

fn estimate_tokens(messages: &[lightai_core::PromptMessage]) -> u64 {
    messages
        .iter()
        .map(|message| message.content.split_whitespace().count() as u64)
        .sum()
}

#[async_trait]
impl ModelPlugin for OpenAiCompatPlugin {
    fn manifest(&self) -> &PluginManifest {
        &self.manifest
    }

    async fn generate(&self, request: GenerateRequest) -> Result<GenerateResponse, PluginError> {
        if request.cancel.is_cancelled() {
            return Err(PluginError::Cancelled);
        }
        let started = Instant::now();
        let response = tokio::select! {
            _ = request.cancel.cancelled() => return Err(PluginError::Cancelled),
            response = self
                .client
                .post(self.chat_url())
                .headers(self.headers())
                .json(&self.payload(&request))
                .send() => response?,
        };

        let status = response.status();
        let body = response.text().await?;
        if !status.is_success() {
            return Err(PluginError::Backend(format!(
                "{} returned HTTP {}: {}",
                self.model,
                status.as_u16(),
                truncate(&body, 500)
            )));
        }
        let data: Value = serde_json::from_str(&body)
            .map_err(|error| PluginError::InvalidResponse(error.to_string()))?;
        let content = data
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let tokens_in = data
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| estimate_tokens(&request.messages));
        let tokens_out = data
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| content.split_whitespace().count() as u64);
        let reasoning = data
            .pointer("/choices/0/message/reasoning_content")
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty());

        Ok(GenerateResponse {
            content,
            tokens_in,
            tokens_out,
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            metadata: self.metadata(reasoning),
        })
    }

    async fn generate_stream(
        &self,
        request: GenerateRequest,
    ) -> Result<BoxStream<'static, Result<GenerateDelta, PluginError>>, PluginError> {
        if request.cancel.is_cancelled() {
            return Err(PluginError::Cancelled);
        }
        let started = Instant::now();
        let mut payload = self.payload(&request);
        if let Value::Object(map) = &mut payload {
            map.insert("stream".into(), Value::Bool(true));
            map.insert("stream_options".into(), json!({"include_usage": true}));
        }

        let response = tokio::select! {
            _ = request.cancel.cancelled() => return Err(PluginError::Cancelled),
            response = self
                .client
                .post(self.chat_url())
                .headers(self.headers())
                .json(&payload)
                .send() => response?,
        };
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await?;
            return Err(PluginError::Backend(format!(
                "{} returned HTTP {}: {}",
                self.model,
                status.as_u16(),
                truncate(&body, 500)
            )));
        }

        let model = self.model.clone();
        let reasoning_effort = self.reasoning_effort.clone();
        let cancel = request.cancel.clone();
        let estimated_in = estimate_tokens(&request.messages);
        let mut bytes = response.bytes_stream();
        let stream = try_stream! {
            let mut buffer = String::new();
            let mut content = String::new();
            let mut reasoning = String::new();
            let mut tokens_in = 0u64;
            let mut tokens_out = 0u64;
            let mut finished = false;

            while let Some(chunk) = bytes.next().await {
                if cancel.is_cancelled() {
                    Err(PluginError::Cancelled)?;
                }
                let chunk = chunk?;
                buffer.push_str(&String::from_utf8_lossy(&chunk));

                while let Some(position) = buffer.find('\n') {
                    let line = buffer[..position].trim_end_matches('\r').to_owned();
                    buffer.drain(..=position);
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim();
                    if data.is_empty() {
                        continue;
                    }
                    if data == "[DONE]" {
                        finished = true;
                        break;
                    }
                    let Ok(value) = serde_json::from_str::<Value>(data) else {
                        continue;
                    };
                    if let Some(delta) = value
                        .pointer("/choices/0/delta/content")
                        .and_then(Value::as_str)
                    {
                        if !delta.is_empty() {
                            content.push_str(delta);
                            yield GenerateDelta::Text(delta.to_owned());
                        }
                    }
                    if let Some(delta) = value
                        .pointer("/choices/0/delta/reasoning_content")
                        .and_then(Value::as_str)
                    {
                        reasoning.push_str(delta);
                    }
                    if let Some(usage) = value.get("usage").and_then(Value::as_object) {
                        if let Some(value) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                            tokens_in = value;
                        }
                        if let Some(value) = usage.get("completion_tokens").and_then(Value::as_u64) {
                            tokens_out = value;
                        }
                    }
                }
                if finished {
                    break;
                }
            }

            if tokens_in == 0 {
                tokens_in = estimated_in;
            }
            if tokens_out == 0 {
                tokens_out = content.split_whitespace().count() as u64;
            }
            let mut metadata = json!({
                "backend": "openai_compat",
                "model": model,
                "reasoning_effort": reasoning_effort,
            });
            if !reasoning.is_empty() {
                if let Value::Object(map) = &mut metadata {
                    map.insert("reasoning_content".into(), Value::String(reasoning));
                }
            }
            yield GenerateDelta::Done(GenerateResponse {
                content,
                tokens_in,
                tokens_out,
                latency_ms: started.elapsed().as_secs_f64() * 1000.0,
                metadata,
            });
        };

        Ok(Box::pin(stream))
    }

    async fn health(&self) -> HealthStatus {
        if !self.manifest.plugin.enabled {
            return HealthStatus::Disabled;
        }
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            self.client
                .get(self.models_url())
                .headers(self.headers())
                .send(),
        )
        .await;
        match result {
            Ok(Ok(response)) if response.status().is_success() => HealthStatus::Healthy,
            Ok(Ok(response)) => HealthStatus::Unreachable {
                reason: format!("HTTP {}", response.status().as_u16()),
            },
            Ok(Err(error)) => HealthStatus::Unreachable {
                reason: error.to_string(),
            },
            Err(_) => HealthStatus::Unreachable {
                reason: format!("timed out after {}s", self.timeout_seconds.min(5)),
            },
        }
    }
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_owned()
    } else {
        let cut = text
            .char_indices()
            .nth(max)
            .map(|(index, _)| index)
            .unwrap_or(text.len());
        format!("{}…", &text[..cut])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_tokens_from_words() {
        let messages = vec![lightai_core::PromptMessage {
            role: lightai_core::Role::User,
            content: "one two three".into(),
        }];
        assert_eq!(estimate_tokens(&messages), 3);
    }

    #[test]
    fn payload_includes_reasoning_controls() {
        let mut manifest = PluginManifest::mock("rwkv", "unused");
        manifest.backend.kind = lightai_config::AdapterKind::OpenAiCompat;
        manifest.backend.base_url = Some("http://localhost:8081".into());
        manifest.backend.model = Some("rwkv7-g1m".into());
        manifest.backend.reasoning_effort = Some(" LOW ".into());
        manifest.backend.thinking = Some(true);
        manifest.backend.reasoning_budget = Some(256);
        let plugin = OpenAiCompatPlugin::new(manifest).unwrap();
        let request = GenerateRequest::new(vec![lightai_core::PromptMessage {
            role: lightai_core::Role::User,
            content: "hello".into(),
        }]);
        let payload = plugin.payload(&request);
        assert_eq!(payload["reasoning_effort"], json!("low"));
        assert_eq!(payload["thinking"], json!(true));
        assert_eq!(
            payload["chat_template_kwargs"],
            json!({"thinking": true, "enable_thinking": true})
        );
        assert_eq!(payload["reasoning_budget"], json!(256));
        assert_eq!(payload["model"], json!("rwkv7-g1m"));
    }

    #[test]
    fn metadata_records_reasoning_content() {
        let mut manifest = PluginManifest::mock("rwkv", "unused");
        manifest.backend.kind = lightai_config::AdapterKind::OpenAiCompat;
        manifest.backend.base_url = Some("http://localhost:8081".into());
        manifest.backend.model = Some("rwkv7-g1m".into());
        manifest.backend.reasoning_effort = Some("low".into());
        let plugin = OpenAiCompatPlugin::new(manifest).unwrap();
        let metadata = plugin.metadata(Some("short thought"));
        assert_eq!(metadata["reasoning_content"], json!("short thought"));
        assert_eq!(metadata["reasoning_effort"], json!("low"));
        let metadata = plugin.metadata(None);
        assert!(metadata.get("reasoning_content").is_none());
    }

    #[test]
    fn truncates_on_character_boundaries() {
        assert_eq!(truncate("abcdef", 4), "abcd…");
        assert_eq!(truncate("aéîöü", 3), "aéî…");
    }
}
