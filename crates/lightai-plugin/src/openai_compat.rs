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
        Value::Object(payload)
    }

    fn chat_url(&self) -> String {
        format!("{}/v1/chat/completions", self.base_url)
    }

    fn models_url(&self) -> String {
        format!("{}/v1/models", self.base_url)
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

        Ok(GenerateResponse {
            content,
            tokens_in,
            tokens_out,
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            metadata: json!({"backend": "openai_compat", "model": self.model}),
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
        let cancel = request.cancel.clone();
        let estimated_in = estimate_tokens(&request.messages);
        let mut bytes = response.bytes_stream();
        let stream = try_stream! {
            let mut buffer = String::new();
            let mut content = String::new();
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
            yield GenerateDelta::Done(GenerateResponse {
                content,
                tokens_in,
                tokens_out,
                latency_ms: started.elapsed().as_secs_f64() * 1000.0,
                metadata: json!({"backend": "openai_compat", "model": model}),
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
    if text.len() <= max {
        text.to_owned()
    } else {
        format!("{}…", &text[..max])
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
}
