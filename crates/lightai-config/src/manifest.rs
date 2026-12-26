//! Plugin manifests: the declarative description of a model integration.

use std::collections::BTreeMap;
use std::path::PathBuf;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_version() -> String {
    "0.1.0".to_owned()
}

fn default_true() -> bool {
    true
}

fn default_temperature() -> f64 {
    0.7
}

/// Kind of backend adapter used by a plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AdapterKind {
    /// Any `/v1/chat/completions` HTTP server.
    #[serde(rename = "openai_compat", alias = "open_ai_compat")]
    OpenAiCompat,
    /// Deterministic offline adapter.
    Mock,
    /// Deterministic formatter that strips `<think>` blocks.
    StripThink,
    /// A user-owned Python process speaking the LightAI sidecar protocol.
    PythonSidecar,
    /// Preset of `python_sidecar` for the Cactus/Needle 3 SDK.
    CactusSidecar,
    /// Preset of `python_sidecar` that uses the official `openai` Python
    /// package to talk to an RWKV-7 G1m server.
    RwkvSidecar,
    /// Preset of `python_sidecar` for Paradee 1.3 text-to-speech.
    ParadeeSidecar,
}

impl AdapterKind {
    pub const ALL: [AdapterKind; 7] = [
        AdapterKind::OpenAiCompat,
        AdapterKind::Mock,
        AdapterKind::StripThink,
        AdapterKind::PythonSidecar,
        AdapterKind::CactusSidecar,
        AdapterKind::RwkvSidecar,
        AdapterKind::ParadeeSidecar,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            AdapterKind::OpenAiCompat => "openai_compat",
            AdapterKind::Mock => "mock",
            AdapterKind::StripThink => "strip_think",
            AdapterKind::PythonSidecar => "python_sidecar",
            AdapterKind::CactusSidecar => "cactus_sidecar",
            AdapterKind::RwkvSidecar => "rwkv_sidecar",
            AdapterKind::ParadeeSidecar => "paradee_sidecar",
        }
    }

    /// Whether `[backend].base_url` is meaningful for this adapter.
    pub const fn supports_base_url(self) -> bool {
        matches!(self, AdapterKind::OpenAiCompat | AdapterKind::RwkvSidecar)
    }
}

/// Static metadata for a plugin.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PluginMeta {
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_vendor")]
    pub vendor: String,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub streaming: bool,
    #[serde(default)]
    pub tools: bool,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub icon: Option<String>,
    /// Allow a user manifest to replace a built-in plugin with this ID.
    #[serde(default)]
    pub allow_override: bool,
}

fn default_vendor() -> String {
    "local".to_owned()
}

/// Backend configuration. Kept flat so manifests and the generated settings
/// form stay simple; each adapter validates the fields it needs.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct BackendConfig {
    pub kind: AdapterKind,

    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub timeout_seconds: Option<u64>,

    // Mock adapter
    #[serde(default)]
    pub mock_response: Option<String>,
    #[serde(default)]
    pub keyword_responses: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub healthy: bool,

    // Python sidecar / Cactus
    #[serde(default)]
    pub command: Option<Vec<String>>,
    #[serde(default)]
    pub project: Option<PathBuf>,
    #[serde(default)]
    pub module: Option<String>,
    #[serde(default)]
    pub entrypoint: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub cactus_weights: Option<String>,
    #[serde(default)]
    pub cactus_mode: Option<String>,
    #[serde(default)]
    pub max_new_tokens: Option<u32>,

    // Reasoning controls (RWKV G1m thinking mode, llama.cpp, OpenAI-style APIs)
    /// Reasoning effort: `none`, `minimal`, `low`, `medium`, or `high`.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Explicit thinking toggle. `None` leaves the server default in place.
    #[serde(default)]
    pub thinking: Option<bool>,
    /// Optional token budget for reasoning/thinking.
    #[serde(default)]
    pub reasoning_budget: Option<i64>,

    // Paradee 1.3 TTS voice adapter
    #[serde(default)]
    pub paradee_voice: Option<String>,
    #[serde(default)]
    pub paradee_speed: Option<f64>,
    #[serde(default)]
    pub paradee_output_dir: Option<PathBuf>,

    /// Adapter-specific extension values.
    #[serde(default, flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl BackendConfig {
    pub fn mock() -> Self {
        Self {
            kind: AdapterKind::Mock,
            base_url: None,
            model: None,
            api_key: None,
            context_window: None,
            timeout_seconds: None,
            mock_response: None,
            keyword_responses: BTreeMap::new(),
            healthy: true,
            command: None,
            project: None,
            module: None,
            entrypoint: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            cactus_weights: None,
            cactus_mode: None,
            max_new_tokens: None,
            reasoning_effort: None,
            thinking: None,
            reasoning_budget: None,
            paradee_voice: None,
            paradee_speed: None,
            paradee_output_dir: None,
            extra: BTreeMap::new(),
        }
    }
}

/// Default generation parameters for a plugin.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GenerationDefaults {
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub stop: Vec<String>,
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            max_tokens: None,
            top_p: None,
            system_prompt: None,
            stop: Vec::new(),
        }
    }
}

/// Optional hints for the generated settings form.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct UiHints {
    #[serde(default)]
    pub secret_fields: Vec<String>,
    #[serde(default)]
    pub order: Vec<String>,
    #[serde(default)]
    pub group: Option<String>,
}

/// A complete plugin manifest.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PluginManifest {
    pub plugin: PluginMeta,
    pub backend: BackendConfig,
    #[serde(default)]
    pub defaults: GenerationDefaults,
    #[serde(default)]
    pub ui: UiHints,
    /// Manifest file this plugin was loaded from. Not serialized.
    #[serde(skip)]
    #[schemars(skip)]
    pub source_path: Option<PathBuf>,
}

impl PluginManifest {
    pub fn mock(id: impl Into<String>, response: impl Into<String>) -> Self {
        let id = id.into();
        Self {
            plugin: PluginMeta {
                id: id.clone(),
                name: id,
                version: default_version(),
                description: String::new(),
                vendor: default_vendor(),
                capabilities: Vec::new(),
                streaming: false,
                tools: false,
                priority: 0,
                enabled: true,
                icon: None,
                allow_override: true,
            },
            backend: BackendConfig {
                mock_response: Some(response.into()),
                ..BackendConfig::mock()
            },
            defaults: GenerationDefaults::default(),
            ui: UiHints::default(),
            source_path: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_manifest() {
        let text = r#"
[plugin]
id = "demo"
name = "Demo"
capabilities = ["general"]

[backend]
kind = "mock"
mock_response = "hello"
"#;
        let manifest: PluginManifest = toml::from_str(text).unwrap();
        assert_eq!(manifest.plugin.id, "demo");
        assert_eq!(manifest.backend.kind, AdapterKind::Mock);
        assert_eq!(manifest.backend.mock_response.as_deref(), Some("hello"));
        assert!(manifest.plugin.enabled);
    }
}
