//! Configuration loading for LightAI projects, plugin manifests, ensemble
//! presets, and the frozen Python YAML format.

pub mod ensemble;
pub mod graph;
pub mod legacy;
pub mod manifest;

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use lightai_core::{CombineMode, MergeStrategy};
use regex::Regex;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use ensemble::{EnsembleFile, EnsembleMember, EnsembleMeta, GenerationOverrides};
pub use graph::{GraphEdge, GraphFile, GraphMeta, GraphNode};
pub use legacy::{LegacyAdapter, LegacyConfig, LegacyModule, LegacyProject};
pub use manifest::{
    AdapterKind, BackendConfig, GenerationDefaults, PluginManifest, PluginMeta, UiHints,
};

/// Errors produced while loading or validating configuration.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to write {path}: {source}")]
    Write {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to parse TOML in {path}: {source}")]
    TomlParse {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("failed to serialize TOML: {0}")]
    TomlSerialize(#[from] toml::ser::Error),
    #[error("failed to parse YAML in {path}: {source}")]
    YamlParse {
        path: PathBuf,
        #[source]
        source: serde_yaml::Error,
    },
    #[error("failed to decode {path}: {source}")]
    Decode {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("invalid configuration: {0}")]
    Validation(String),
    #[error("unsupported configuration file: {0}")]
    Unsupported(PathBuf),
}

/// Settings used by the `python_sidecar` adapter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarSettings {
    /// Explicit interpreter path. Overrides all automatic resolution.
    #[serde(default)]
    pub python: Option<PathBuf>,
    /// User-owned `uv` project containing Python plugin dependencies.
    #[serde(default)]
    pub project: Option<PathBuf>,
    /// `uv` executable name or path.
    #[serde(default = "default_uv")]
    pub uv: String,
}

fn default_uv() -> String {
    "uv".to_owned()
}

impl Default for SidecarSettings {
    fn default() -> Self {
        Self {
            python: None,
            project: None,
            uv: default_uv(),
        }
    }
}

/// The project-level `lightai.toml` shape.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectFile {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default, alias = "default_process_ensemble")]
    pub default_ensemble: Option<String>,
    #[serde(default, alias = "default_process_mode")]
    pub default_mode: CombineMode,
    #[serde(default, alias = "default_processor_id")]
    pub default_plugin: Option<String>,
    #[serde(default = "default_plugin_dirs")]
    pub plugin_dirs: Vec<PathBuf>,
    #[serde(default = "default_ensemble_dirs")]
    pub ensemble_dirs: Vec<PathBuf>,
    #[serde(default = "default_graph_dirs")]
    pub graph_dirs: Vec<PathBuf>,
    #[serde(default)]
    pub sidecar: SidecarSettings,
}

fn default_plugin_dirs() -> Vec<PathBuf> {
    vec![PathBuf::from("plugins")]
}

fn default_ensemble_dirs() -> Vec<PathBuf> {
    vec![PathBuf::from("ensembles")]
}

fn default_graph_dirs() -> Vec<PathBuf> {
    vec![PathBuf::from("graphs")]
}

impl Default for ProjectFile {
    fn default() -> Self {
        Self {
            name: None,
            default_ensemble: None,
            default_mode: CombineMode::default(),
            default_plugin: None,
            plugin_dirs: default_plugin_dirs(),
            ensemble_dirs: default_ensemble_dirs(),
            graph_dirs: default_graph_dirs(),
            sidecar: SidecarSettings::default(),
        }
    }
}

/// A fully loaded project: plugin manifests, ensemble presets, and defaults.
#[derive(Debug, Clone)]
pub struct ProjectConfig {
    pub name: String,
    pub default_ensemble: Option<String>,
    pub default_mode: CombineMode,
    pub default_plugin: Option<String>,
    pub plugins: Vec<PluginManifest>,
    pub ensembles: Vec<EnsembleFile>,
    pub graphs: Vec<GraphFile>,
    pub plugin_dirs: Vec<PathBuf>,
    pub graph_dirs: Vec<PathBuf>,
    pub sidecar: SidecarSettings,
    pub base_dir: PathBuf,
    pub legacy: bool,
}

impl ProjectConfig {
    pub fn plugin(&self, id: &str) -> Option<&PluginManifest> {
        self.plugins
            .iter()
            .find(|manifest| manifest.plugin.id == id)
    }

    pub fn ensemble(&self, id: &str) -> Option<&EnsembleFile> {
        self.ensembles
            .iter()
            .find(|ensemble| ensemble.ensemble.id == id)
    }

    pub fn default_ensemble(&self) -> Option<&EnsembleFile> {
        if let Some(id) = &self.default_ensemble {
            return self.ensemble(id);
        }
        self.ensembles
            .iter()
            .find(|ensemble| ensemble.ensemble.enabled)
    }

    /// Validate plugin manifests and ensemble references.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let mut plugin_ids = BTreeSet::new();
        let mut ensemble_ids = BTreeSet::new();

        for manifest in &self.plugins {
            validate_manifest(manifest)?;
            if !plugin_ids.insert(manifest.plugin.id.clone()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate plugin id '{}'",
                    manifest.plugin.id
                )));
            }
        }

        for ensemble in &self.ensembles {
            validate_ensemble(ensemble, &plugin_ids)?;
            if !ensemble_ids.insert(ensemble.ensemble.id.clone()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate ensemble id '{}'",
                    ensemble.ensemble.id
                )));
            }
        }

        let mut graph_ids = BTreeSet::new();
        for graph in &self.graphs {
            graph
                .validate()
                .map_err(|error| ConfigError::Validation(format!("invalid graph: {error}")))?;
            if !graph_ids.insert(graph.graph.id.clone()) {
                return Err(ConfigError::Validation(format!(
                    "duplicate graph id '{}'",
                    graph.graph.id
                )));
            }
            for plugin_id in graph.plugin_nodes() {
                if !plugin_ids.contains(plugin_id) {
                    return Err(ConfigError::Validation(format!(
                        "graph '{}' references unknown plugin '{}'",
                        graph.graph.id, plugin_id
                    )));
                }
            }
            for node in &graph.nodes {
                if let GraphNode::Combine {
                    strategy,
                    synthesizer,
                    judge,
                    ..
                } = node
                {
                    let (role, helper) = match strategy {
                        MergeStrategy::Synthesize => ("synthesizer", synthesizer.as_deref()),
                        MergeStrategy::BestOf => ("judge", judge.as_deref()),
                        _ => continue,
                    };
                    let helper = helper.filter(|id| !id.trim().is_empty()).ok_or_else(|| {
                        ConfigError::Validation(format!(
                            "graph '{}' node '{}' uses {} but has no {}",
                            graph.graph.id,
                            node.id(),
                            match strategy {
                                MergeStrategy::Synthesize => "synthesize",
                                _ => "best_of",
                            },
                            role
                        ))
                    })?;
                    if !plugin_ids.contains(helper) {
                        return Err(ConfigError::Validation(format!(
                            "graph '{}' node '{}' references unknown {} plugin '{}'",
                            graph.graph.id,
                            node.id(),
                            role,
                            helper
                        )));
                    }
                }
            }
        }

        if let Some(default_id) = &self.default_ensemble {
            if self.ensemble(default_id).is_none() {
                return Err(ConfigError::Validation(format!(
                    "default_ensemble '{default_id}' does not exist"
                )));
            }
        }

        Ok(())
    }
}

fn validate_manifest(manifest: &PluginManifest) -> Result<(), ConfigError> {
    let id = &manifest.plugin.id;
    if id.trim().is_empty() {
        return Err(ConfigError::Validation("plugin id cannot be empty".into()));
    }
    if manifest.plugin.name.trim().is_empty() {
        return Err(ConfigError::Validation(format!(
            "plugin '{id}' has an empty name"
        )));
    }
    match manifest.backend.kind {
        AdapterKind::OpenAiCompat => {
            let base_url = manifest.backend.base_url.as_deref().unwrap_or("");
            if base_url.trim().is_empty() {
                return Err(ConfigError::Validation(format!(
                    "plugin '{id}' uses openai_compat but has no base_url"
                )));
            }
            validate_base_url(base_url).map_err(|error| prefixed_validation(id, error))?;
            if manifest
                .backend
                .model
                .as_deref()
                .unwrap_or("")
                .trim()
                .is_empty()
            {
                return Err(ConfigError::Validation(format!(
                    "plugin '{id}' uses openai_compat but has no model"
                )));
            }
        }
        AdapterKind::PythonSidecar
        | AdapterKind::CactusSidecar
        | AdapterKind::RwkvSidecar
        | AdapterKind::ParadeeSidecar => {
            if manifest.backend.kind == AdapterKind::RwkvSidecar {
                if let Some(base_url) = manifest
                    .backend
                    .base_url
                    .as_deref()
                    .filter(|url| !url.trim().is_empty())
                {
                    validate_base_url(base_url).map_err(|error| prefixed_validation(id, error))?;
                }
            }
            let has_module = manifest
                .backend
                .module
                .as_deref()
                .is_some_and(|module| !module.trim().is_empty());
            let has_command = manifest
                .backend
                .command
                .as_ref()
                .is_some_and(|command| !command.is_empty());
            let has_default_module = matches!(
                manifest.backend.kind,
                AdapterKind::CactusSidecar | AdapterKind::RwkvSidecar | AdapterKind::ParadeeSidecar
            );
            if !has_module && !has_command && !has_default_module {
                return Err(ConfigError::Validation(format!(
                    "plugin '{id}' uses a Python sidecar but has neither module nor command"
                )));
            }
            if manifest
                .backend
                .command
                .as_ref()
                .is_some_and(|command| command.iter().all(|part| part.trim().is_empty()))
            {
                return Err(ConfigError::Validation(format!(
                    "plugin '{id}' has an empty sidecar command"
                )));
            }
        }
        AdapterKind::Mock | AdapterKind::StripThink => {}
    }

    if let Some(effort) = manifest.backend.reasoning_effort.as_deref() {
        let allowed = ["none", "minimal", "low", "medium", "high"];
        if !allowed.contains(&effort.trim().to_ascii_lowercase().as_str()) {
            return Err(ConfigError::Validation(format!(
                "plugin '{id}' has invalid reasoning_effort '{effort}'; expected one of {}",
                allowed.join(", ")
            )));
        }
    }

    if let Some(speed) = manifest.backend.paradee_speed {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(ConfigError::Validation(format!(
                "plugin '{id}' has invalid paradee_speed '{speed}'; expected a positive finite number"
            )));
        }
    }

    Ok(())
}

fn prefixed_validation(id: &str, error: ConfigError) -> ConfigError {
    match error {
        ConfigError::Validation(message) => {
            ConfigError::Validation(format!("plugin '{id}' {message}"))
        }
        other => other,
    }
}

/// Validate a model endpoint URL and return it trimmed.
pub fn validate_base_url(value: &str) -> Result<String, ConfigError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::Validation("base_url cannot be empty".into()));
    }
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| {
            ConfigError::Validation("base_url must start with http:// or https://".into())
        })?;
    if rest.is_empty() || rest.starts_with('/') {
        return Err(ConfigError::Validation(
            "base_url must include a host after the scheme".into(),
        ));
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err(ConfigError::Validation(
            "base_url cannot contain whitespace or control characters".into(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Persist a plugin's `[backend].base_url` without disturbing comments or
/// unrelated fields. Legacy manifests without a source file are written to the
/// first configured plugin directory.
pub fn persist_plugin_base_url(
    manifest: &PluginManifest,
    base_url: &str,
    plugin_dirs: &[PathBuf],
) -> Result<PathBuf, ConfigError> {
    if !manifest.backend.kind.supports_base_url() {
        return Err(ConfigError::Validation(format!(
            "plugin '{}' uses '{}' which does not support base_url",
            manifest.plugin.id,
            manifest.backend.kind.as_str()
        )));
    }
    let url = validate_base_url(base_url)?;
    if let Some(path) = &manifest.source_path {
        let text = read_file(path)?;
        let mut document: toml_edit::DocumentMut = text.parse().map_err(|error| {
            ConfigError::Validation(format!(
                "failed to parse TOML in {}: {error}",
                path.display()
            ))
        })?;
        let backend = document
            .get_mut("backend")
            .and_then(toml_edit::Item::as_table_mut)
            .ok_or_else(|| {
                ConfigError::Validation(format!("{} has no [backend] table", path.display()))
            })?;
        match backend.get_mut("base_url") {
            Some(item) => {
                let decor = item.as_value().map(|value| value.decor().clone());
                let mut value = toml_edit::Value::from(url);
                if let Some(decor) = decor {
                    *value.decor_mut() = decor;
                }
                *item = toml_edit::Item::Value(value);
            }
            None => {
                backend.insert("base_url", toml_edit::value(url));
            }
        }
        fs::write(path, document.to_string()).map_err(|source| ConfigError::Write {
            path: path.clone(),
            source,
        })?;
        return Ok(path.clone());
    }

    let directory = plugin_dirs
        .first()
        .cloned()
        .unwrap_or_else(|| PathBuf::from("plugins"));
    fs::create_dir_all(&directory).map_err(|source| ConfigError::Write {
        path: directory.clone(),
        source,
    })?;
    let path = directory.join(format!("{}.toml", safe_name(&manifest.plugin.id)));
    let mut updated = manifest.clone();
    updated.backend.base_url = Some(url);
    updated.source_path = None;
    let text = toml::to_string_pretty(&updated)?;
    fs::write(&path, text).map_err(|source| ConfigError::Write {
        path: path.clone(),
        source,
    })?;
    Ok(path)
}

fn validate_ensemble(
    ensemble: &EnsembleFile,
    plugin_ids: &BTreeSet<String>,
) -> Result<(), ConfigError> {
    let id = &ensemble.ensemble.id;
    if id.trim().is_empty() {
        return Err(ConfigError::Validation(
            "ensemble id cannot be empty".into(),
        ));
    }
    if ensemble.members.is_empty() {
        return Err(ConfigError::Validation(format!(
            "ensemble '{id}' has no members"
        )));
    }
    if ensemble.ensemble.max_parallel == Some(0) {
        return Err(ConfigError::Validation(format!(
            "ensemble '{id}' max_parallel must be greater than zero"
        )));
    }

    let mut seen = BTreeSet::new();
    for member in &ensemble.members {
        if !seen.insert(member.plugin_id.clone()) {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' lists plugin '{}' more than once",
                member.plugin_id
            )));
        }
        if !plugin_ids.contains(&member.plugin_id) {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' references unknown plugin '{}'",
                member.plugin_id
            )));
        }
    }

    match ensemble.ensemble.mode {
        CombineMode::Compare if ensemble.ensemble.merge != MergeStrategy::None => {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' uses compare mode and must use merge = \"none\""
            )));
        }
        _ => {}
    }

    if ensemble.ensemble.merge == MergeStrategy::Synthesize {
        let synthesizer = ensemble.ensemble.synthesizer.as_deref().unwrap_or("");
        if synthesizer.is_empty() {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' uses synthesize but has no synthesizer"
            )));
        }
        if !plugin_ids.contains(synthesizer) {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' synthesizer '{synthesizer}' is not a registered plugin"
            )));
        }
    }

    if ensemble.ensemble.merge == MergeStrategy::BestOf {
        let judge = ensemble.ensemble.judge.as_deref().unwrap_or("");
        if judge.is_empty() {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' uses best_of but has no judge"
            )));
        }
        if !plugin_ids.contains(judge) {
            return Err(ConfigError::Validation(format!(
                "ensemble '{id}' judge '{judge}' is not a registered plugin"
            )));
        }
    }

    Ok(())
}

/// Load a project and overlay the user's XDG plugin and ensemble directories.
pub fn load_project(path: impl AsRef<Path>) -> Result<ProjectConfig, ConfigError> {
    let mut project = load_project_local(path)?;
    if let Some(root) = user_config_root() {
        let user_plugins = load_plugin_dir_if_present(&root.join("plugins"))?;
        let user_ensembles = load_dir_if_present::<EnsembleFile>(&root.join("ensembles"))?;
        merge_plugins(&mut project.plugins, user_plugins);
        merge_ensembles(&mut project.ensembles, user_ensembles);
    }
    project.validate()?;
    Ok(project)
}

/// Load a project without reading user XDG directories. Useful for tests and
/// for migrating a specific file.
pub fn load_project_local(path: impl AsRef<Path>) -> Result<ProjectConfig, ConfigError> {
    let path = path.as_ref();
    let text = read_file(path)?;
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let project = match extension.as_str() {
        "yaml" | "yml" => load_legacy(path, &text)?,
        "toml" => load_toml(path, &text)?,
        _ => return Err(ConfigError::Unsupported(path.to_path_buf())),
    };
    project.validate()?;
    Ok(project)
}

fn load_legacy(path: &Path, text: &str) -> Result<ProjectConfig, ConfigError> {
    let value: serde_yaml::Value =
        serde_yaml::from_str(text).map_err(|source| ConfigError::YamlParse {
            path: path.to_path_buf(),
            source,
        })?;
    let value = expand_yaml(value);
    let legacy: LegacyConfig =
        serde_yaml::from_value(value).map_err(|source| ConfigError::YamlParse {
            path: path.to_path_buf(),
            source,
        })?;
    let converted = legacy.into_project();
    Ok(ProjectConfig {
        name: converted.name,
        default_ensemble: converted.default_ensemble,
        default_mode: converted.default_mode,
        default_plugin: converted.default_plugin,
        plugins: converted.plugins,
        ensembles: converted.ensembles,
        graphs: Vec::new(),
        plugin_dirs: vec![parent_dir(path).join("plugins")],
        graph_dirs: vec![parent_dir(path).join("graphs")],
        sidecar: SidecarSettings::default(),
        base_dir: parent_dir(path),
        legacy: true,
    })
}

fn resolve_path_with_tilde(base_dir: &Path, path: &Path) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        resolve(base_dir, path)
    }
}

fn load_toml(path: &Path, text: &str) -> Result<ProjectConfig, ConfigError> {
    let value: toml::Value = toml::from_str(text).map_err(|source| ConfigError::TomlParse {
        path: path.to_path_buf(),
        source,
    })?;
    let value = expand_toml(value);

    if value.get("plugin").is_some() {
        let mut manifest: PluginManifest =
            value.try_into().map_err(|source| ConfigError::Decode {
                path: path.to_path_buf(),
                source,
            })?;
        manifest.source_path = Some(path.to_path_buf());
        let name = manifest.plugin.name.clone();
        let plugin_dir = parent_dir(path);
        return Ok(ProjectConfig {
            name,
            default_ensemble: None,
            default_mode: CombineMode::default(),
            default_plugin: None,
            plugins: vec![manifest],
            ensembles: Vec::new(),
            graphs: Vec::new(),
            plugin_dirs: vec![plugin_dir.clone()],
            graph_dirs: vec![plugin_dir.join("graphs")],
            sidecar: SidecarSettings::default(),
            base_dir: plugin_dir,
            legacy: false,
        });
    }

    if value.get("ensemble").is_some() {
        let ensemble: EnsembleFile = value.try_into().map_err(|source| ConfigError::Decode {
            path: path.to_path_buf(),
            source,
        })?;
        let base_dir = project_dir_for_ensemble(path);
        let plugin_dirs = vec![base_dir.join("plugins")];
        let plugins = load_plugin_dir_if_present(&plugin_dirs[0])?;
        return Ok(ProjectConfig {
            name: ensemble.ensemble.name.clone(),
            default_ensemble: Some(ensemble.ensemble.id.clone()),
            default_mode: CombineMode::default(),
            default_plugin: None,
            plugins,
            ensembles: vec![ensemble],
            graphs: Vec::new(),
            plugin_dirs,
            graph_dirs: vec![base_dir.join("graphs")],
            sidecar: SidecarSettings::default(),
            base_dir,
            legacy: false,
        });
    }

    let file: ProjectFile = value.try_into().map_err(|source| ConfigError::Decode {
        path: path.to_path_buf(),
        source,
    })?;
    let base_dir = parent_dir(path);
    let mut sidecar = file.sidecar;
    if let Some(python) = sidecar.python.take() {
        sidecar.python = Some(resolve_path_with_tilde(&base_dir, &python));
    }
    if let Some(project) = sidecar.project.take() {
        sidecar.project = Some(resolve_path_with_tilde(&base_dir, &project));
    }
    let mut plugins = Vec::new();
    let mut ensembles = Vec::new();
    let mut graphs = Vec::new();
    let plugin_dirs: Vec<PathBuf> = file
        .plugin_dirs
        .iter()
        .map(|dir| resolve(&base_dir, dir))
        .collect();
    for dir in &plugin_dirs {
        plugins.extend(load_plugin_dir_if_present(dir)?);
    }
    for manifest in &mut plugins {
        if let Some(project) = manifest.backend.project.take() {
            manifest.backend.project = Some(resolve_path_with_tilde(&base_dir, &project));
        }
    }
    for dir in &file.ensemble_dirs {
        ensembles.extend(load_dir_if_present::<EnsembleFile>(&resolve(
            &base_dir, dir,
        ))?);
    }
    let graph_dirs: Vec<PathBuf> = file
        .graph_dirs
        .iter()
        .map(|dir| resolve(&base_dir, dir))
        .collect();
    for dir in &graph_dirs {
        graphs.extend(load_graphs_in_dir(dir)?);
    }

    Ok(ProjectConfig {
        name: file.name.unwrap_or_else(|| "lightai".to_owned()),
        default_ensemble: file.default_ensemble,
        default_mode: file.default_mode,
        default_plugin: file.default_plugin,
        plugins,
        ensembles,
        graphs,
        plugin_dirs,
        graph_dirs,
        sidecar,
        base_dir,
        legacy: false,
    })
}

fn parent_dir(path: &Path) -> PathBuf {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn project_dir_for_ensemble(path: &Path) -> PathBuf {
    let parent = parent_dir(path);
    if parent.file_name().and_then(|name| name.to_str()) == Some("ensembles") {
        parent.parent().map(Path::to_path_buf).unwrap_or(parent)
    } else {
        parent
    }
}

fn resolve(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn read_file(path: &Path) -> Result<String, ConfigError> {
    fs::read_to_string(path).map_err(|source| ConfigError::Read {
        path: path.to_path_buf(),
        source,
    })
}

fn load_dir_if_present<T>(dir: &Path) -> Result<Vec<T>, ConfigError>
where
    T: for<'de> Deserialize<'de>,
{
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|source| ConfigError::Read {
            path: dir.to_path_buf(),
            source,
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
        })
        .collect();
    entries.sort();

    let mut values = Vec::with_capacity(entries.len());
    for path in entries {
        let text = read_file(&path)?;
        let value: toml::Value =
            toml::from_str(&text).map_err(|source| ConfigError::TomlParse {
                path: path.clone(),
                source,
            })?;
        let value = expand_toml(value);
        let value: T = value.try_into().map_err(|source| ConfigError::Decode {
            path: path.clone(),
            source,
        })?;
        values.push(value);
    }
    Ok(values)
}

fn load_plugin_dir_if_present(dir: &Path) -> Result<Vec<PluginManifest>, ConfigError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|source| ConfigError::Read {
            path: dir.to_path_buf(),
            source,
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
        })
        .collect();
    entries.sort();

    let mut values = Vec::with_capacity(entries.len());
    for path in entries {
        let text = read_file(&path)?;
        let value: toml::Value =
            toml::from_str(&text).map_err(|source| ConfigError::TomlParse {
                path: path.clone(),
                source,
            })?;
        let value = expand_toml(value);
        let mut manifest: PluginManifest =
            value.try_into().map_err(|source| ConfigError::Decode {
                path: path.clone(),
                source,
            })?;
        manifest.source_path = Some(path);
        values.push(manifest);
    }
    Ok(values)
}

fn load_graphs_in_dir(dir: &Path) -> Result<Vec<GraphFile>, ConfigError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|source| ConfigError::Read {
            path: dir.to_path_buf(),
            source,
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
        })
        .collect();
    entries.sort();

    let mut graphs = Vec::with_capacity(entries.len());
    for path in entries {
        let text = read_file(&path)?;
        let value: toml::Value =
            toml::from_str(&text).map_err(|source| ConfigError::TomlParse {
                path: path.clone(),
                source,
            })?;
        let value = expand_toml(value);
        let mut graph: GraphFile = value.try_into().map_err(|source| ConfigError::Decode {
            path: path.clone(),
            source,
        })?;
        graph.source_path = Some(path);
        graphs.push(graph);
    }
    Ok(graphs)
}

fn merge_plugins(target: &mut Vec<PluginManifest>, incoming: Vec<PluginManifest>) {
    for manifest in incoming {
        if let Some(existing) = target
            .iter_mut()
            .find(|existing| existing.plugin.id == manifest.plugin.id)
        {
            *existing = manifest;
        } else {
            target.push(manifest);
        }
    }
}

fn merge_ensembles(target: &mut Vec<EnsembleFile>, incoming: Vec<EnsembleFile>) {
    for ensemble in incoming {
        if let Some(existing) = target
            .iter_mut()
            .find(|existing| existing.ensemble.id == ensemble.ensemble.id)
        {
            *existing = ensemble;
        } else {
            target.push(ensemble);
        }
    }
}

fn user_config_root() -> Option<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg).join("lightai"));
        }
    }
    env::var("HOME")
        .ok()
        .filter(|home| !home.trim().is_empty())
        .map(|home| PathBuf::from(home).join(".config").join("lightai"))
}

fn env_regex() -> &'static Regex {
    static ENV_RE: OnceLock<Regex> = OnceLock::new();
    ENV_RE
        .get_or_init(|| Regex::new(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}").expect("valid env var regex"))
}

/// Expand `${ENV_VAR}` placeholders, substituting an empty string when unset.
pub fn expand_env(input: &str) -> String {
    env_regex()
        .replace_all(input, |caps: &regex::Captures<'_>| {
            env::var(&caps[1]).unwrap_or_default()
        })
        .into_owned()
}

fn expand_toml(value: toml::Value) -> toml::Value {
    match value {
        toml::Value::String(text) => toml::Value::String(expand_env(&text)),
        toml::Value::Array(values) => {
            toml::Value::Array(values.into_iter().map(expand_toml).collect())
        }
        toml::Value::Table(table) => toml::Value::Table(
            table
                .into_iter()
                .map(|(key, value)| (expand_env(&key), expand_toml(value)))
                .collect(),
        ),
        other => other,
    }
}

fn expand_yaml(value: serde_yaml::Value) -> serde_yaml::Value {
    match value {
        serde_yaml::Value::String(text) => serde_yaml::Value::String(expand_env(&text)),
        serde_yaml::Value::Sequence(values) => {
            serde_yaml::Value::Sequence(values.into_iter().map(expand_yaml).collect())
        }
        serde_yaml::Value::Mapping(mapping) => serde_yaml::Value::Mapping(
            mapping
                .into_iter()
                .map(|(key, value)| (expand_yaml(key), expand_yaml(value)))
                .collect(),
        ),
        other => other,
    }
}

/// Report from `lightai migrate`.
#[derive(Debug, Clone)]
pub struct MigrationReport {
    pub config: PathBuf,
    pub plugins: Vec<PathBuf>,
    pub ensembles: Vec<PathBuf>,
}

/// Convert a legacy YAML config into a TOML project tree.
pub fn migrate_legacy(
    source: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
) -> Result<MigrationReport, ConfigError> {
    let project = load_project_local(source)?;
    let output_dir = output_dir.as_ref();
    let plugins_dir = output_dir.join("plugins");
    let ensembles_dir = output_dir.join("ensembles");
    fs::create_dir_all(&plugins_dir).map_err(|source| ConfigError::Write {
        path: plugins_dir.clone(),
        source,
    })?;
    fs::create_dir_all(&ensembles_dir).map_err(|source| ConfigError::Write {
        path: ensembles_dir.clone(),
        source,
    })?;

    let mut plugin_paths = Vec::new();
    for manifest in &project.plugins {
        let path = plugins_dir.join(format!("{}.toml", safe_name(&manifest.plugin.id)));
        let text = toml::to_string_pretty(manifest)?;
        fs::write(&path, text).map_err(|source| ConfigError::Write {
            path: path.clone(),
            source,
        })?;
        plugin_paths.push(path);
    }

    let mut ensemble_paths = Vec::new();
    for ensemble in &project.ensembles {
        let path = ensembles_dir.join(format!("{}.toml", safe_name(&ensemble.ensemble.id)));
        let text = toml::to_string_pretty(ensemble)?;
        fs::write(&path, text).map_err(|source| ConfigError::Write {
            path: path.clone(),
            source,
        })?;
        ensemble_paths.push(path);
    }

    let project_file = ProjectFile {
        name: Some(project.name.clone()),
        default_ensemble: project.default_ensemble.clone(),
        default_mode: project.default_mode,
        default_plugin: project.default_plugin.clone(),
        plugin_dirs: default_plugin_dirs(),
        ensemble_dirs: default_ensemble_dirs(),
        graph_dirs: default_graph_dirs(),
        sidecar: project.sidecar.clone(),
    };
    let config_path = output_dir.join("lightai.toml");
    let text = toml::to_string_pretty(&project_file)?;
    fs::write(&config_path, text).map_err(|source| ConfigError::Write {
        path: config_path.clone(),
        source,
    })?;

    Ok(MigrationReport {
        config: config_path,
        plugins: plugin_paths,
        ensembles: ensemble_paths,
    })
}

fn safe_name(id: &str) -> String {
    id.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_environment() {
        env::set_var("LIGHTAI_TEST_VALUE", "expanded");
        assert_eq!(expand_env("a ${LIGHTAI_TEST_VALUE} b"), "a expanded b");
        assert_eq!(expand_env("${LIGHTAI_TEST_MISSING}"), "");
        env::remove_var("LIGHTAI_TEST_VALUE");
    }

    #[test]
    fn loads_legacy_example_without_user_config() {
        let project = load_project_local("../../legacy/python/lightai.example.yaml").unwrap();
        assert!(project.legacy);
        assert_eq!(project.plugins.len(), 5);
        assert!(project.default_ensemble().is_some());
    }

    #[test]
    fn validates_unknown_ensemble_member() {
        let manifest = PluginManifest::mock("a", "hello");
        let project = ProjectConfig {
            name: "test".into(),
            default_ensemble: Some("bad".into()),
            default_mode: CombineMode::Single,
            default_plugin: None,
            plugins: vec![manifest],
            graphs: Vec::new(),
            graph_dirs: vec![PathBuf::from("graphs")],
            plugin_dirs: vec![PathBuf::from("plugins")],
            ensembles: vec![EnsembleFile {
                ensemble: EnsembleMeta {
                    id: "bad".into(),
                    name: "Bad".into(),
                    mode: CombineMode::Parallel,
                    merge: MergeStrategy::Concat,
                    synthesizer: None,
                    judge: None,
                    timeout_seconds: None,
                    max_parallel: None,
                    enabled: true,
                    description: String::new(),
                },
                members: vec![EnsembleMember {
                    plugin_id: "missing".into(),
                    enabled: true,
                    weight: 1.0,
                    overrides: GenerationOverrides::default(),
                }],
            }],
            sidecar: SidecarSettings::default(),
            base_dir: PathBuf::from("."),
            legacy: false,
        };
        assert!(project.validate().is_err());
    }

    #[test]
    fn loads_single_manifest_file() {
        let project = load_project_local("../../plugins/rwkv7_g1m.toml").unwrap();
        assert_eq!(project.plugins.len(), 1);
        assert_eq!(project.plugins[0].plugin.id, "rwkv7_g1m");
    }

    #[test]
    fn loads_graphs_from_configured_dirs_with_source_paths() {
        let root = std::env::temp_dir().join(format!(
            "lightai-config-graphs-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let plugins_dir = root.join("plugins");
        let graphs_dir = root.join("custom").join("graphs");
        fs::create_dir_all(&plugins_dir).unwrap();
        fs::create_dir_all(&graphs_dir).unwrap();
        fs::write(
            plugins_dir.join("mock.toml"),
            r#"[plugin]
id = "mock"
name = "Mock"

[backend]
kind = "mock"
mock_response = "hello"
"#,
        )
        .unwrap();
        fs::write(
            root.join("lightai.toml"),
            r#"name = "graph-test"
plugin_dirs = ["plugins"]
graph_dirs = ["custom/graphs"]
"#,
        )
        .unwrap();
        let mut graph = GraphFile::new("flow", "Flow");
        let node = graph.add_plugin("mock", [160.0, 100.0]);
        graph.connect("input", &node, graph::PROMPT_PORT).unwrap();
        graph.connect(&node, "result", graph::INPUT_PORT).unwrap();
        graph.validate().unwrap();
        let graph_path = graphs_dir.join("flow.toml");
        fs::write(&graph_path, toml::to_string_pretty(&graph).unwrap()).unwrap();

        let project = load_project_local(root.join("lightai.toml")).unwrap();
        assert_eq!(project.graph_dirs, vec![graphs_dir]);
        assert_eq!(project.graphs.len(), 1);
        assert_eq!(project.graphs[0].graph.id, "flow");
        assert_eq!(project.graphs[0].source_path, Some(graph_path));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn writes_migrated_tree() {
        let root = std::env::temp_dir().join(format!("lightai-migrate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let report = migrate_legacy("../../legacy/python/lightai.example.yaml", &root).unwrap();
        assert!(report.config.is_file());
        assert_eq!(report.plugins.len(), 5);
        assert_eq!(report.ensembles.len(), 1);
        let project = load_project_local(&report.config).unwrap();
        assert_eq!(project.plugins.len(), 5);
        fs::remove_dir_all(root).unwrap();
    }

    fn temp_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "lightai-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn tracks_plugin_source_paths_and_persists_base_url_without_clobbering() {
        let root = temp_root("plugin-url");
        let plugins_dir = root.join("plugins");
        fs::create_dir_all(&plugins_dir).unwrap();
        let plugin_path = plugins_dir.join("local_llm.toml");
        fs::write(
            &plugin_path,
            r#"# Keep this manifest comment.
[plugin]
id = "local_llm"
name = "Local LLM"

[backend]
kind = "openai_compat"
# Keep this endpoint comment.
base_url = "http://localhost:8081" # trailing comment
model = "local-model"
timeout_seconds = 120
"#,
        )
        .unwrap();
        fs::write(
            root.join("lightai.toml"),
            "name = \"url-test\"\nplugin_dirs = [\"plugins\"]\n",
        )
        .unwrap();

        let project = load_project_local(root.join("lightai.toml")).unwrap();
        assert_eq!(project.plugin_dirs, vec![plugins_dir]);
        assert_eq!(
            project.plugins[0].source_path.as_deref(),
            Some(plugin_path.as_path())
        );

        let path = persist_plugin_base_url(
            &project.plugins[0],
            "  https://models.example/v1  ",
            &project.plugin_dirs,
        )
        .unwrap();
        assert_eq!(path, plugin_path);
        let text = fs::read_to_string(&plugin_path).unwrap();
        assert!(text.contains("# Keep this manifest comment."));
        assert!(text.contains("# Keep this endpoint comment."));
        assert!(text.contains("base_url = \"https://models.example/v1\" # trailing comment"));
        assert!(text.contains("model = \"local-model\""));
        assert!(text.contains("timeout_seconds = 120"));
        assert!(!text.contains("source_path"));

        let reloaded = load_project_local(root.join("lightai.toml")).unwrap();
        assert_eq!(
            reloaded.plugins[0].backend.base_url.as_deref(),
            Some("https://models.example/v1")
        );

        let before = fs::read_to_string(&plugin_path).unwrap();
        assert!(persist_plugin_base_url(
            &reloaded.plugins[0],
            "ftp://invalid.example",
            &reloaded.plugin_dirs
        )
        .is_err());
        assert_eq!(fs::read_to_string(&plugin_path).unwrap(), before);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn persists_url_for_manifest_without_source_and_activates_supported_kinds() {
        let root = temp_root("plugin-url-fallback");
        let plugins_dir = root.join("plugins");
        let manifest: PluginManifest = toml::from_str(
            r#"[plugin]
id = "sourceless"
name = "Sourceless"

[backend]
kind = "rwkv_sidecar"
model = "rwkv7"
"#,
        )
        .unwrap();
        assert!(manifest.source_path.is_none());

        assert!(
            persist_plugin_base_url(&manifest, "http://", std::slice::from_ref(&plugins_dir))
                .is_err()
        );
        let path = persist_plugin_base_url(
            &manifest,
            "http://localhost:9090/v1",
            std::slice::from_ref(&plugins_dir),
        )
        .unwrap();
        assert_eq!(path, plugins_dir.join("sourceless.toml"));
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("base_url = \"http://localhost:9090/v1\""));
        assert!(!text.contains("source_path"));

        let manifest: PluginManifest = toml::from_str(&text).unwrap();
        assert_eq!(
            manifest.backend.base_url.as_deref(),
            Some("http://localhost:9090/v1")
        );

        let mock = PluginManifest::mock("mock", "Mock");
        assert!(persist_plugin_base_url(&mock, "http://localhost:8081", &[plugins_dir]).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn validates_base_url_schemes_and_hosts() {
        assert_eq!(
            validate_base_url(" http://localhost:8081/v1 ").unwrap(),
            "http://localhost:8081/v1"
        );
        assert!(validate_base_url("https://models.example").is_ok());
        assert!(validate_base_url("").is_err());
        assert!(validate_base_url("localhost:8081").is_err());
        assert!(validate_base_url("http://").is_err());
        assert!(validate_base_url("http:///v1").is_err());
        assert!(validate_base_url("http://local host:8081").is_err());
    }
}
