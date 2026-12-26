//! Convenience facade shared by the CLI, daemon, and GUI.

use std::collections::BTreeMap;
use std::path::Path;

use lightai_config::{ConfigError, EnsembleFile, GraphFile, PluginManifest, ProjectConfig};
use lightai_core::{Role, Thread};
use lightai_engine::{Engine, EngineError, EngineEvent, RunOutcome, RunOverrides};
use lightai_plugin::{HealthStatus, PluginError};
use thiserror::Error;
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;

/// Errors surfaced by the runtime facade.
#[derive(Debug, Error)]
pub enum LightAiError {
    #[error(transparent)]
    Config(Box<ConfigError>),
    #[error(transparent)]
    Plugin(#[from] PluginError),
    #[error(transparent)]
    Engine(#[from] EngineError),
}

impl From<ConfigError> for LightAiError {
    fn from(error: ConfigError) -> Self {
        Self::Config(Box::new(error))
    }
}

/// A loaded LightAI application.
pub struct LightAi {
    pub project: ProjectConfig,
    pub engine: Engine,
}

impl LightAi {
    pub fn from_config(path: impl AsRef<Path>) -> Result<Self, LightAiError> {
        let project = lightai_config::load_project(path)?;
        Self::from_project(project)
    }

    pub fn from_config_local(path: impl AsRef<Path>) -> Result<Self, LightAiError> {
        let project = lightai_config::load_project_local(path)?;
        Self::from_project(project)
    }

    pub fn from_project(project: ProjectConfig) -> Result<Self, LightAiError> {
        let engine = Engine::from_project(project.clone())?;
        Ok(Self { project, engine })
    }

    pub fn name(&self) -> &str {
        &self.project.name
    }

    pub fn plugins(&self) -> Vec<PluginManifest> {
        self.engine.registry.manifests()
    }

    pub fn ensembles(&self) -> &[EnsembleFile] {
        &self.engine.ensembles
    }

    pub fn graphs(&self) -> &[GraphFile] {
        &self.engine.graphs
    }

    pub fn graph(&self, id: &str) -> Option<&GraphFile> {
        self.engine.graph(id)
    }

    pub fn plugin_display_names(&self) -> BTreeMap<String, String> {
        self.engine.plugin_display_names()
    }

    pub async fn health(&self) -> BTreeMap<String, HealthStatus> {
        self.engine.registry.health_check_all().await
    }

    pub fn set_plugin_enabled(&mut self, id: &str, enabled: bool) -> Result<(), LightAiError> {
        self.engine.registry.set_enabled(id, enabled)?;
        Ok(())
    }

    pub fn create_thread(&self) -> Thread {
        Thread::new()
    }

    /// Run one stimulus over an existing (or fresh) Thread.
    pub async fn chat(
        &self,
        prompt: impl Into<String>,
        thread: Option<Thread>,
        overrides: RunOverrides,
    ) -> Result<(RunOutcome, Thread), LightAiError> {
        self.chat_with_events(prompt, thread, overrides, None, CancellationToken::new())
            .await
    }

    /// Run with a live event stream, used by the GUI and daemon.
    pub async fn chat_with_events(
        &self,
        prompt: impl Into<String>,
        thread: Option<Thread>,
        overrides: RunOverrides,
        events: Option<UnboundedSender<EngineEvent>>,
        cancel: CancellationToken,
    ) -> Result<(RunOutcome, Thread), LightAiError> {
        let mut thread = thread.unwrap_or_default();
        let outcome = self
            .chat_with_events_in_thread(&mut thread, prompt, overrides, events, cancel)
            .await?;
        Ok((outcome, thread))
    }

    /// Run over a borrowed Thread with a live event stream. The caller keeps
    /// the Thread (and its traces) even if the run fails or is cancelled,
    /// which the terminal UI relies on.
    pub async fn chat_with_events_in_thread(
        &self,
        thread: &mut Thread,
        prompt: impl Into<String>,
        overrides: RunOverrides,
        events: Option<UnboundedSender<EngineEvent>>,
        cancel: CancellationToken,
    ) -> Result<RunOutcome, LightAiError> {
        thread.add_message(Role::User, prompt.into(), None);
        self.engine
            .run_cancellable(thread, overrides, events, cancel)
            .await
            .map_err(Into::into)
    }

    /// Run a saved or in-memory dataflow graph over a borrowed Thread.
    pub async fn graph_with_events_in_thread(
        &self,
        thread: &mut Thread,
        graph: &GraphFile,
        prompt: impl Into<String>,
        events: Option<UnboundedSender<EngineEvent>>,
        cancel: CancellationToken,
    ) -> Result<RunOutcome, LightAiError> {
        self.engine
            .run_graph_cancellable(thread, graph, prompt, events, cancel)
            .await
            .map_err(Into::into)
    }
}
