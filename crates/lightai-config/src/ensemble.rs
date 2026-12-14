//! Ensemble presets: how plugins are combined at a stage.

use lightai_core::{CombineMode, MergeStrategy, Stage};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

fn default_true() -> bool {
    true
}

fn default_weight() -> f64 {
    1.0
}

fn default_process_stage() -> Stage {
    Stage::Process
}

/// How a member overrides its plugin defaults for one ensemble.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct GenerationOverrides {
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub stop: Vec<String>,
}

/// A member slot in an ensemble.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EnsembleMember {
    pub plugin_id: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default)]
    pub overrides: GenerationOverrides,
}

/// Ensemble-level settings.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EnsembleMeta {
    pub id: String,
    pub name: String,
    #[serde(default = "default_process_stage")]
    pub stage: Stage,
    #[serde(default)]
    pub mode: CombineMode,
    #[serde(default)]
    pub merge: MergeStrategy,
    #[serde(default)]
    pub synthesizer: Option<String>,
    #[serde(default)]
    pub judge: Option<String>,
    #[serde(default)]
    pub timeout_seconds: Option<u64>,
    #[serde(default)]
    pub max_parallel: Option<usize>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub description: String,
}

/// A complete ensemble preset file.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct EnsembleFile {
    pub ensemble: EnsembleMeta,
    #[serde(default)]
    pub members: Vec<EnsembleMember>,
}

impl EnsembleFile {
    pub fn enabled_member_ids(&self) -> Vec<String> {
        self.members
            .iter()
            .filter(|member| member.enabled)
            .map(|member| member.plugin_id.clone())
            .collect()
    }

    pub fn effective_merge(&self) -> MergeStrategy {
        match self.ensemble.mode {
            CombineMode::Compare => MergeStrategy::None,
            CombineMode::Race => MergeStrategy::FirstSuccess,
            _ => self.ensemble.merge,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ensemble() {
        let text = r#"
[ensemble]
id = "crew"
name = "Crew"
stage = "process"
mode = "parallel"
merge = "synthesize"
synthesizer = "voice"

[[members]]
plugin_id = "a"

[[members]]
plugin_id = "b"
enabled = false
"#;
        let file: EnsembleFile = toml::from_str(text).unwrap();
        assert_eq!(file.members.len(), 2);
        assert_eq!(file.enabled_member_ids(), vec!["a".to_owned()]);
        assert_eq!(file.effective_merge(), MergeStrategy::Synthesize);
    }
}
