//! Conversion from the frozen Python YAML configuration format.

use std::collections::BTreeMap;

use lightai_core::{CombineMode, MergeStrategy};
use serde::{Deserialize, Serialize};

use crate::ensemble::{EnsembleFile, EnsembleMember, EnsembleMeta, GenerationOverrides};
use crate::manifest::{
    AdapterKind, BackendConfig, GenerationDefaults, PluginManifest, PluginMeta, UiHints,
};

fn default_model() -> String {
    "mock-model".to_owned()
}

fn default_temperature() -> f64 {
    0.7
}

fn default_true() -> bool {
    true
}

fn default_cactus_mode() -> String {
    "complete".to_owned()
}

fn default_adapter() -> LegacyAdapter {
    LegacyAdapter::OpenaiCompat
}

fn default_timeout() -> Option<f64> {
    Some(900.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LegacyAdapter {
    OpenaiCompat,
    Cactus,
    StripThink,
    Mock,
}

/// One module entry from a legacy `lightai.*.yaml` file. Legacy `stage`
/// values are ignored: every enabled module becomes an independent plugin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyModule {
    pub id: String,
    pub name: String,
    #[serde(default = "default_adapter")]
    pub adapter: LegacyAdapter,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default)]
    pub base_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default = "default_timeout")]
    pub timeout_seconds: Option<f64>,
    #[serde(default)]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub mock_response: Option<String>,
    #[serde(default)]
    pub cactus_weights: Option<String>,
    #[serde(default = "default_cactus_mode")]
    pub cactus_mode: String,
}

/// The old top-level YAML shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LegacyConfig {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub default_process_mode: Option<CombineMode>,
    #[serde(default)]
    pub default_processor_id: Option<String>,
    #[serde(default)]
    pub modules: Vec<LegacyModule>,
}

/// Converted project pieces. The caller attaches a base directory.
#[derive(Debug, Clone)]
pub struct LegacyProject {
    pub name: String,
    pub default_mode: CombineMode,
    pub default_plugin: Option<String>,
    pub default_ensemble: Option<String>,
    pub plugins: Vec<PluginManifest>,
    pub ensembles: Vec<EnsembleFile>,
}

impl LegacyModule {
    pub fn to_manifest(&self) -> PluginManifest {
        let (kind, module, entrypoint) = match self.adapter {
            LegacyAdapter::OpenaiCompat => (AdapterKind::OpenAiCompat, None, None),
            LegacyAdapter::Cactus => (
                AdapterKind::CactusSidecar,
                Some("lightai_sidecar.adapters.cactus".to_owned()),
                Some("cactus".to_owned()),
            ),
            LegacyAdapter::StripThink => (AdapterKind::StripThink, None, None),
            LegacyAdapter::Mock => (AdapterKind::Mock, None, None),
        };

        let timeout_seconds = self
            .timeout_seconds
            .map(|value| value.max(0.0).round() as u64);
        let backend = BackendConfig {
            kind,
            base_url: self.base_url.clone(),
            model: Some(self.model.clone()),
            api_key: self.api_key.clone(),
            context_window: self.context_window,
            timeout_seconds,
            mock_response: self.mock_response.clone(),
            keyword_responses: BTreeMap::new(),
            healthy: true,
            command: None,
            project: None,
            module,
            entrypoint,
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
            cactus_weights: self.cactus_weights.clone(),
            cactus_mode: Some(self.cactus_mode.clone()),
            max_new_tokens: self.max_tokens,
            reasoning_effort: None,
            thinking: None,
            reasoning_budget: None,
            paradee_voice: None,
            paradee_speed: None,
            paradee_output_dir: None,
            extra: BTreeMap::new(),
        };

        PluginManifest {
            plugin: PluginMeta {
                id: self.id.clone(),
                name: self.name.clone(),
                version: "0.1.0".to_owned(),
                description: String::new(),
                vendor: "legacy".to_owned(),
                capabilities: self.capabilities.clone(),
                streaming: self.adapter == LegacyAdapter::OpenaiCompat,
                tools: false,
                priority: self.priority,
                enabled: self.enabled,
                icon: None,
                allow_override: true,
            },
            backend,
            defaults: GenerationDefaults {
                temperature: self.temperature,
                max_tokens: self.max_tokens,
                top_p: None,
                system_prompt: self.system_prompt.clone(),
                stop: Vec::new(),
            },
            ui: UiHints::default(),
            source_path: None,
        }
    }
}

impl LegacyConfig {
    pub fn into_project(self) -> LegacyProject {
        let mode = self.default_process_mode.unwrap_or_default();
        let mut active_modules: Vec<&LegacyModule> = self
            .modules
            .iter()
            .filter(|module| module.enabled)
            .collect();
        active_modules.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.id.cmp(&b.id)));

        let mut member_ids: Vec<String> = active_modules
            .iter()
            .map(|module| module.id.clone())
            .collect();

        if let Some(default_id) = &self.default_processor_id {
            if let Some(position) = member_ids.iter().position(|id| id == default_id) {
                let id = member_ids.remove(position);
                member_ids.insert(0, id);
            }
        }

        let merge = match mode {
            CombineMode::Parallel => MergeStrategy::Concat,
            CombineMode::Single | CombineMode::Sequential => MergeStrategy::None,
            _ => MergeStrategy::Concat,
        };

        let ensembles = if member_ids.is_empty() {
            Vec::new()
        } else {
            vec![EnsembleFile {
                ensemble: EnsembleMeta {
                    id: "default".to_owned(),
                    name: "Default".to_owned(),
                    mode,
                    merge,
                    synthesizer: None,
                    judge: None,
                    timeout_seconds: None,
                    max_parallel: None,
                    enabled: true,
                    description: "Imported from the Python reference configuration.".to_owned(),
                },
                members: member_ids
                    .into_iter()
                    .map(|plugin_id| EnsembleMember {
                        plugin_id,
                        enabled: true,
                        weight: 1.0,
                        overrides: GenerationOverrides::default(),
                    })
                    .collect(),
            }]
        };

        LegacyProject {
            name: self.name.unwrap_or_else(|| "lightai".to_owned()),
            default_mode: mode,
            default_plugin: self.default_processor_id,
            default_ensemble: if ensembles.is_empty() {
                None
            } else {
                Some("default".to_owned())
            },
            plugins: self.modules.iter().map(LegacyModule::to_manifest).collect(),
            ensembles,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lightai_core::CombineMode;

    #[test]
    fn converts_example_yaml() {
        let text = include_str!("../../../legacy/python/lightai.example.yaml");
        let config: LegacyConfig = serde_yaml::from_str(text).unwrap();
        let project = config.into_project();
        assert_eq!(project.name, "lightai-body");
        assert_eq!(project.plugins.len(), 5);
        assert_eq!(project.default_mode, CombineMode::Single);
        let ensemble = &project.ensembles[0];
        assert_eq!(ensemble.ensemble.mode, CombineMode::Single);
        assert_eq!(ensemble.members[0].plugin_id, "general");
        assert_eq!(project.default_plugin.as_deref(), Some("general"));
        let coder = project
            .plugins
            .iter()
            .find(|plugin| plugin.plugin.id == "coder")
            .unwrap();
        assert_eq!(coder.backend.kind, AdapterKind::OpenAiCompat);
        assert_eq!(
            coder.backend.base_url.as_deref(),
            Some("http://localhost:8081")
        );
    }

    #[test]
    fn cactus_maps_to_sidecar() {
        let text = include_str!("../../../legacy/python/lightai.rwkv7-needle3.yaml");
        let config: LegacyConfig = serde_yaml::from_str(text).unwrap();
        let project = config.into_project();
        let needle = project
            .plugins
            .iter()
            .find(|plugin| plugin.plugin.id == "needle3")
            .unwrap();
        assert_eq!(needle.backend.kind, AdapterKind::CactusSidecar);
        assert_eq!(
            needle.backend.module.as_deref(),
            Some("lightai_sidecar.adapters.cactus")
        );
    }
}
